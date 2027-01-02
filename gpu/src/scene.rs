//! Convert a resolved Crust snapshot to the flat buffers the CUDA kernel reads.
use crate::{
    Result,
    renderer::{Light, Material, Portal, Settings, Surface, mtlx::Atlas},
    vec3::Vec3,
};
use crust_core::snapshot::{self, EmitterShape, Shading, Shape};
use std::path::Path;

fn vec3([x, y, z]: [f32; 3]) -> Vec3 {
    Vec3::new(x, y, z)
}

#[cfg(test)]
pub fn load(path: &Path) -> Result<(Fixture, Vec<Surface>, Vec<Vec3>)> {
    let (s, g, sky, atlas) = load_scene(path, 128)?;
    assert!(atlas.charts.is_empty());
    Ok((s, g, sky))
}

#[cfg(test)]
pub fn load_scene(path: &Path, size: u32) -> Result<(Fixture, Vec<Surface>, Vec<Vec3>, Atlas)> {
    let Scene {
        settings,
        objects,
        sky,
        atlas,
        lights,
        portals,
        ..
    } = load_full(path, size)?;
    assert!(portals.is_empty());
    assert!(lights.len() <= 1, "use load_full for multiple lights");
    let source = lights.first().copied().unwrap_or(Light {
        kind: 0,
        leaf: 0,
        light: Vec3::ZERO,
        radius: -1.,
        edge_u: Vec3::ZERO,
        edge_v: Vec3::ZERO,
        light_normal: Vec3::ZERO,
        emission: Vec3::ZERO,
    });
    Ok((Fixture { settings, source }, objects, sky, atlas))
}

/// Single-light fixtures can adjust their source independently of device parameters.
#[cfg(test)]
#[derive(Clone, Copy)]
pub(crate) struct Fixture {
    pub settings: Settings,
    pub source: Light,
}
#[cfg(test)]
impl std::ops::Deref for Fixture {
    type Target = Settings;
    fn deref(&self) -> &Settings {
        &self.settings
    }
}
#[cfg(test)]
impl std::ops::DerefMut for Fixture {
    fn deref_mut(&mut self) -> &mut Settings {
        &mut self.settings
    }
}

pub struct Scene {
    pub voxels: Vec<u32>,
    pub adaptive: crate::renderer::adaptive::Policy,
    pub settings: Settings,
    pub objects: Vec<Surface>,
    pub sky: Vec<Vec3>,
    pub atlas: Atlas,
    pub lights: Vec<Light>,
    pub portals: Vec<Portal>,
}

pub fn load_full(path: &Path, size: u32) -> Result<Scene> {
    let mut atlas = Atlas::default();
    // The CPU asset loader defaults to reducing tiles before we see them.
    // Use native resolution on the GPU unless the caller chose a smaller edge.
    let mut config = crust_core::config().clone();
    if std::env::var_os("CRUST_TEX_MAX").is_none() {
        config.tex_max = std::num::NonZeroUsize::MAX;
    }
    let scene = snapshot::from_usd(
        path,
        &crust_assets::FileAssets::with_config(config).with_deferred_texture_mips(),
    )?;
    let (width, height) = scene.settings.get_dimensions();
    let samples = scene.settings.samples_per_pixel();
    let depth = scene.settings.max_depth();
    if width == 0
        || height == 0
        || width.checked_mul(height).is_none_or(|n| n > 16_777_216)
        || !(1..=4096).contains(&samples)
        || !(1..=32).contains(&depth)
    {
        return Err("GPU limits: 1..16777216 pixels, 1..4096 samples, 1..32 path bounces".into());
    }
    let mut objects = Vec::new();
    for surface in scene.surfaces {
        let chart = match &surface.material {
            Shading::Constant(_) => None,
            Shading::MaterialX(graph) => {
                Some(atlas.bake(&graph.0, &graph.1, &surface.shape, size)?)
            }
        };
        let mut bind = |triangle| match &surface.material {
            Shading::Constant(c) => Material::from(c),
            Shading::MaterialX(_) => atlas.bind(chart.unwrap(), triangle),
        };
        let id = surface.geometry_id;
        match surface.shape {
            Shape::Mesh {
                vertices,
                indices,
                uvs,
            } => {
                let vertex = |i: u32| {
                    vertices
                        .get(i as usize)
                        .copied()
                        .map(vec3)
                        .ok_or_else(|| format!("Geometry {id}: vertex {i} out of bounds"))
                };
                objects.try_reserve(indices.len())?;
                for (prim, [i, j, k]) in indices.into_iter().enumerate() {
                    let a = vertex(i)?;
                    let b = vertex(j)?;
                    let c = vertex(k)?;
                    let material = bind(uvs.as_ref().map(|uv| ([a, b, c], uv[prim])));
                    objects.push(Surface {
                        a,
                        b,
                        c,
                        radius: 0.,
                        material,
                    });
                }
            }
            Shape::Sphere { center, radius } => {
                objects.push(Surface {
                    a: vec3(center),
                    radius,
                    material: bind(None),
                    b: Vec3::ZERO,
                    c: Vec3::ZERO,
                });
            }
        }
    }
    if objects.is_empty() && scene.vdb.is_none() && scene.fog.is_none() {
        return Err("No renderable geometry in USD scene".into());
    }
    // A one-texel white map also represents an untextured dome.
    let mut sky = vec![Vec3::new(1., 1., 1.)];
    let mut sky_width = 0;
    let mut sky_height = 0;
    let mut world_to_light = [Vec3::X, Vec3::Y, Vec3::Z];
    let mut sky_emission = Vec3::ZERO;
    if let Some(snapshot::Emitter {
        radiance,
        shape: EmitterShape::Dome {
            map,
            world_to_light: rotation,
        },
    }) = &scene.background
    {
        sky_emission = vec3(*radiance);
        world_to_light = rotation.map(vec3);
        sky_width = 1;
        sky_height = 1;
        if let Some(map) = map {
            sky_width = map.width().try_into()?;
            sky_height = map.height().try_into()?;
            sky = map.pixels().iter().map(|p| vec3(p.to_array())).collect();
        }
    }
    let mut lights = Vec::new();
    for emitter in scene.area_lights {
        let (light, radius, edge_u, edge_v, light_normal) = match emitter.shape {
            EmitterShape::Dome { .. } => unreachable!(),
            EmitterShape::Sphere { center, radius } => {
                (vec3(center), radius, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO)
            }
            EmitterShape::Rect {
                origin,
                u,
                v,
                normal,
            } => (vec3(origin), 0., vec3(u), vec3(v), vec3(normal)),
        };
        lights.push(Light {
            kind: 0,
            leaf: 0,
            light,
            radius,
            edge_u,
            edge_v,
            light_normal,
            emission: vec3(emitter.radiance),
        });
    }
    atlas.register_emitters(&objects, &mut lights)?;
    let cam = scene.camera;
    let (fog, voxels) = if let Some(v) = scene.vdb {
        crate::renderer::volume::Fog::from_vdb(v)?
    } else {
        (
            crate::renderer::volume::Fog::from_snapshot(scene.fog),
            Vec::new(),
        )
    };
    Ok(Scene {
        voxels,
        adaptive: crate::renderer::adaptive::Policy {
            min: scene.settings.min_samples_per_pixel(),
            threshold: scene.settings.variance_threshold(),
        },
        settings: Settings {
            fog,
            sampling: crate::renderer::MIS,
            rr: crate::renderer::roulette::default_mode(depth),
            rr_depth: crate::renderer::roulette::DEFAULT_DEPTH,
            sampler: match scene.settings.sampler() {
                crust_core::SamplerKind::Sobol => crate::renderer::sampler::SOBOL,
                crust_core::SamplerKind::SobolBn => crate::renderer::sampler::BLUE,
                _ => u32::MAX,
            },
            frame: scene.settings.frame() as u32,
            split: 1,
            bounded: 1,
            cutouts: atlas.has_cutouts() as u32,
            aov: 0,
            sky_emission,
            sky_pdf_scale: 0.,
            sky_width,
            sky_height,
            world_to_light,
            eye: vec3(cam.eye),
            lower_left: vec3(cam.lower_left),
            horizontal: vec3(cam.horizontal),
            vertical: vec3(cam.vertical),
            forward: vec3(cam.forward),
            near: cam.clipping[0],
            far: cam.clipping[1],
            width: width as u32,
            height: height as u32,
            samples,
            depth,
            exposure: scene.settings.exposure_scale(),
        },
        objects,
        sky,
        atlas,
        lights,
        portals: scene
            .portals
            .into_iter()
            .map(|p| Portal {
                p: vec3(p.origin),
                u: vec3(p.u),
                v: vec3(p.v),
            })
            .collect(),
    })
}
