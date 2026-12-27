//! Convert a resolved Crust snapshot to the flat buffers the CUDA kernel reads.
use crate::{
    Result,
    renderer::{Settings, Surface},
    vec3::Vec3,
};
use crust_core::snapshot::{self, EmitterShape, Shape};
use std::path::Path;

fn vec3([x, y, z]: [f32; 3]) -> Vec3 {
    Vec3::new(x, y, z)
}

pub fn load(path: &Path) -> Result<(Settings, Vec<Surface>, Vec<Vec3>)> {
    let scene = snapshot::from_usd(path, &crust_assets::FileAssets::new())?;
    let (width, height) = scene.settings.get_dimensions();
    let samples = scene.settings.samples_per_pixel();
    let depth = scene.settings.max_depth();
    if width == 0
        || height == 0
        || width.checked_mul(height).is_none_or(|n| n > 16_777_216)
        || !(1..=4096).contains(&samples)
        || !(1..=32).contains(&depth)
    {
        return Err(
            "GPU limits: 1..16777216 pixels, 1..4096 samples, 1..32 surface bounces".into(),
        );
    }
    let mut objects = Vec::new();
    for surface in scene.surfaces {
        let material = crate::renderer::Material {
            color: vec3(surface.albedo),
            f82: crate::renderer::fresnel::coefficient(
                vec3(surface.albedo),
                vec3(surface.metal_tint),
            ),
            transmissive: surface.transmissive as u32,
            diffuse_roughness: surface.diffuse_roughness,
            ior: surface.dielectric_ior.unwrap_or(0.),
            alpha: surface.specular_roughness.map_or(-1., |r| r * r),
        };
        let id = surface.geometry_id;
        match surface.shape {
            Shape::Mesh { vertices, indices } => {
                let vertex = |i: u32| {
                    vertices
                        .get(i as usize)
                        .copied()
                        .map(vec3)
                        .ok_or_else(|| format!("Geometry {id}: vertex {i} out of bounds"))
                };
                objects.try_reserve(indices.len())?;
                for [i, j, k] in indices {
                    let a = vertex(i)?;
                    objects.push(Surface {
                        a,
                        b: vertex(j)?,
                        c: vertex(k)?,
                        radius: 0.,
                        material,
                    });
                }
            }
            Shape::Sphere { center, radius } => {
                objects.push(Surface {
                    a: vec3(center),
                    radius,
                    material,
                    b: Vec3::ZERO,
                    c: Vec3::ZERO,
                });
            }
        }
    }
    if objects.is_empty() {
        return Err("No renderable geometry in USD scene".into());
    }
    // A one-texel white map also represents an untextured dome.
    let mut sky = vec![Vec3::new(1., 1., 1.)];
    let mut sky_width = 0;
    let mut sky_height = 0;
    let mut world_to_light = [Vec3::X, Vec3::Y, Vec3::Z];
    let (light, radius, edge_u, edge_v, light_normal) = match scene.light.shape {
        EmitterShape::Dome {
            map,
            world_to_light: rotation,
        } => {
            world_to_light = rotation.map(vec3);
            sky_width = 1;
            sky_height = 1;
            if let Some(map) = map {
                sky_width = map.width().try_into()?;
                sky_height = map.height().try_into()?;
                sky = map.pixels().iter().map(|p| vec3(p.to_array())).collect();
            }
            (Vec3::ZERO, 0., Vec3::ZERO, Vec3::ZERO, Vec3::ZERO)
        }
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
    let cam = scene.camera;
    Ok((
        Settings {
            bounded: 1,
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
            light,
            radius,
            edge_u,
            edge_v,
            light_normal,
            emission: vec3(scene.light.radiance),
            width: width as u32,
            height: height as u32,
            samples,
            depth,
            exposure: scene.settings.exposure_scale(),
        },
        objects,
        sky,
    ))
}
