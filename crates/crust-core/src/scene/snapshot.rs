//! Static RGB scene data for backends that build their own acceleration structure.
//! Coordinates and radiance are resolved by the normal scene import, in world space
//! and linear Rec.709 respectively. No device or renderer-specific handles escape.
use super::{hydra, usd_import};
use crate::{
    camera::Camera,
    color::Space,
    light::{AreaShape, LightKind, LightList},
    rt_world::WorldBuilder,
    tracer::RenderSettings,
};
use crust_rt::{Geometry, RayMask};
use moho::openusd::{
    tf::Token,
    usd::{PrimPredicate, Stage},
};
use std::path::Path;
mod vdb;
pub use crate::lux::blackbody_rgb;
pub use vdb::{Field, Fire, VdbVolume};

/// Affine rows map world coordinates to the box [-1,1]^3.
/// Optical coefficients are per world unit, including density scale.
pub struct HomogeneousFog {
    pub rows: [[f32; 4]; 3],
    pub sigma_s: [f32; 3],
    pub sigma_t: [f32; 3],
    pub g: f32,
}

fn export_fog(volumes: &[crate::volume::VolumeRegion]) -> Result<Option<HomogeneousFog>, String> {
    let v = match volumes {
        [] => return Ok(None),
        [v] => v,
        _ => return Err("GPU export supports only one fog region".into()),
    };
    if !v.is_homogeneous()
        || v.emission != glam::Vec3A::ZERO
        || v.mask != crate::ray::MASK_ALL
        || v.light_class != crate::light::EVERY_CLASS
    {
        return Err("GPU fog requires a homogeneous, non-emitting region without linking or visibility overrides".into());
    }
    let sigma_t = v.sigma_s + v.sigma_a;
    if !sigma_t.is_finite()
        || v.sigma_s.min_element() < 0.
        || v.sigma_a.min_element() < 0.
        || !v.g.is_finite()
        || !v.half_extent.is_finite()
        || v.half_extent.min_element() <= 0.
    {
        return Err("Invalid fog coefficients or box size".into());
    }
    let rows = std::array::from_fn(|i| (v.world_to_local.row(i) / v.half_extent[i]).to_array());
    if !rows.iter().flatten().all(|x| x.is_finite()) {
        return Err("Invalid fog transform".into());
    }
    Ok((sigma_t.max_element() > 0.).then_some(HomogeneousFog {
        rows,
        sigma_s: v.sigma_s.to_array(),
        sigma_t: sigma_t.to_array(),
        g: v.g,
    }))
}

pub struct SceneSnapshot {
    pub vdb: Option<VdbVolume>,
    pub fog: Option<HomogeneousFog>,
    pub camera: Pinhole,
    pub settings: RenderSettings,
    pub surfaces: Vec<Surface>,
    pub area_lights: Vec<Emitter>,
    pub background: Option<Emitter>,
    pub portals: Vec<Portal>,
}

/// A non-emitting sampling guide linked to the active dome, in world space.
pub struct Portal {
    pub origin: [f32; 3],
    pub u: [f32; 3],
    pub v: [f32; 3],
}

pub struct Pinhole {
    pub eye: [f32; 3],
    /// Offset from the eye to the lower left of the film.
    pub lower_left: [f32; 3],
    pub horizontal: [f32; 3],
    pub vertical: [f32; 3],
    pub forward: [f32; 3],
    pub clipping: [f32; 2],
}

pub struct Surface {
    pub geometry_id: u32,
    pub material: Shading,
    pub shape: Shape,
}

pub enum Shading {
    Constant(Constant),
    MaterialX(Box<(crust_mtlx::Program, crust_mtlx::Closures)>),
}

pub struct Constant {
    pub albedo: [f32; 3],
    pub diffuse_roughness: f32,
    /// None for matte, Some(0) for a smooth interface.
    pub specular_roughness: Option<f32>,
    pub dielectric_ior: Option<f32>,
    pub metal_tint: [f32; 3],
    pub transmissive: bool,
}

pub enum Shape {
    Mesh {
        vertices: Vec<[f32; 3]>,
        indices: Vec<[u32; 3]>,
        uvs: Option<Vec<[[f32; 2]; 3]>>,
    },
    Sphere {
        center: [f32; 3],
        radius: f32,
    },
}

pub struct Emitter {
    pub radiance: [f32; 3],
    pub shape: EmitterShape,
}

pub enum EmitterShape {
    Dome {
        world_to_light: [[f32; 3]; 3],
        map: Option<std::sync::Arc<crate::environment::EnvironmentMap>>,
    },
    Sphere {
        center: [f32; 3],
        radius: f32,
    },
    Rect {
        origin: [f32; 3],
        u: [f32; 3],
        v: [f32; 3],
        normal: [f32; 3],
    },
}

/// Resolve a static USD scene, stopping before the CPU's top-level BVH build.
pub fn from_usd(
    path: &Path,
    assets: &dyn super::AssetLoader,
) -> Result<SceneSnapshot, Box<dyn std::error::Error>> {
    match usd_import::import(
        path,
        assets,
        &crate::UsdImportOptions::default(),
        usd_import::Tweaks::default(),
        hydra::Destination::Snapshot,
    )? {
        hydra::Imported::Snapshot(result) => {
            let scene = result?;
            if scene.area_lights.is_empty()
                && scene.background.is_none()
                && !scene.vdb.as_ref().is_some_and(|v| v.fire.is_some())
                && !scene.surfaces.iter().any(
                    |s| matches!(&s.material, Shading::MaterialX(g) if !g.1.emission.is_empty()),
                )
            {
                return Err(
                    "A dome, area light, emissive surface or emissive volume is required".into(),
                );
            }
            Ok(scene)
        }
        hydra::Imported::Cpu(_) => unreachable!("snapshot destination"),
    }
}

/// Resolve the linked rectangle in the same flattened transform space as geometry.
fn read_portal(
    stage: &Stage,
    index: &dyn moho::scene_index::SceneIndex,
    path: &moho::openusd::sdf::Path,
    target: moho::openusd::sdf::Path,
) -> Result<Option<Portal>, String> {
    let portal = usd_import::prim_at(stage, target.clone());
    if portal
        .type_name()
        .map_err(|e| e.to_string())?
        .unwrap_or_default()
        .as_str()
        != "PortalLight"
    {
        return Err(format!(
            "{path}.portals: expected a PortalLight at {target}"
        ));
    }
    if !portal.is_active().map_err(|e| e.to_string())?
        || hydra::commit::prune(index, &target).is_some()
    {
        return Ok(None);
    }
    let dimension = |key: &str| -> Result<f32, String> {
        let attr = portal.attribute(key);
        if attr.has_authored_connections().map_err(|e| e.to_string())? {
            return Err(format!("{target}: connected {key} is unsupported"));
        }
        let value = attr.get::<f32>().map_err(|e| e.to_string())?.unwrap_or(1.);
        if value.is_finite() && value > 0. {
            Ok(value)
        } else {
            Err(format!("{target}: invalid {key}"))
        }
    };
    let xf = hydra::xform::world(&hydra::index::data::PrimData::at(index, &target));
    let u = xf.transform_vector3(glam::Vec3::X * dimension("inputs:width")?);
    let v = xf.transform_vector3(glam::Vec3::Y * dimension("inputs:height")?);
    let origin = xf.transform_point3(glam::Vec3::ZERO) - (u + v) * 0.5;
    let area = u.cross(v).length();
    if !origin.is_finite() || !area.is_finite() || area < 1e-7 {
        return Err(format!("{target}: degenerate portal transform"));
    }
    Ok(Some(Portal {
        origin: origin.to_array(),
        u: u.to_array(),
        v: v.to_array(),
    }))
}

// Inspect authored features before the CPU importer can substitute fallback
// materials or drop a light. This is intentionally a small, explicit subset.
pub(super) fn check_authored(
    stage: &Stage,
    index: &dyn moho::scene_index::SceneIndex,
) -> Result<(Vec<Portal>, Option<VdbVolume>), String> {
    let mut volume = None;
    let mut portals = Vec::new();
    let mut paths = Vec::new();
    stage
        .traverse(PrimPredicate::DEFAULT, |p| paths.push(p.clone()))
        .map_err(|e| e.to_string())?;
    for path in paths {
        let prim = usd_import::prim_at(stage, path.clone());
        if prim.is_instance().map_err(|e| e.to_string())? {
            return Err(format!(
                "{path}: instances are unsupported by static RGB export"
            ));
        }
        let kind = prim
            .type_name()
            .map_err(|e| e.to_string())?
            .unwrap_or_default();
        let mut graph = false;
        let mut preview = false;
        match kind.as_str() {
            "" | "Scope" | "Xform" | "NodeGraph" | "Mesh" | "Sphere" | "Camera" | "Material"
            | "RenderSettings" | "RenderProduct" | "RenderVar" | "SphereLight" | "RectLight"
            | "PortalLight" => {}
            "OpenVDBAsset" => {}
            "Volume" => {
                if hydra::commit::prune(index, &path).is_none() {
                    if volume.is_some() {
                        return Err("Only one OpenVDB volume is supported".into());
                    }
                    volume = Some(vdb::read(stage, index, &prim)?);
                }
            }
            "Cube" => {
                let ty = prim
                    .attribute("primvars:crust:volume:type")
                    .get::<Token>()
                    .map_err(|e| e.to_string())?
                    .unwrap_or_default();
                if ty.as_str() != "homogeneous" {
                    return Err(format!("{path}: GPU Cube support requires homogeneous fog"));
                }
            }
            "DomeLight" | "DomeLight_1" => {
                if hydra::commit::prune(index, &path).is_none() {
                    for target in prim
                        .relationship("portals")
                        .forwarded_targets()
                        .map_err(|e| format!("{path}.portals: {e}"))?
                    {
                        if let Some(window) = read_portal(stage, index, &path, target)? {
                            portals.push(window);
                        }
                    }
                }
            }
            "Shader" => {
                let id = prim
                    .attribute("info:id")
                    .get::<Token>()
                    .map_err(|e| e.to_string())?
                    .unwrap_or_default();
                preview = id.as_str() == "UsdPreviewSurface";
                graph = id.as_str().starts_with("ND_")
                    || matches!(id.as_str(), "UsdUVTexture" | "UsdPrimvarReader_float2");
                if !graph && !preview && id.as_str() != "crust:openpbr" {
                    return Err(format!("{path}: unsupported shader {id}"));
                }
            }
            _ => {
                return Err(format!(
                    "{path}: unsupported prim type {kind} for static RGB export"
                ));
            }
        }
        for name in prim.authored_property_names().map_err(|e| e.to_string())? {
            let key = name.as_str();
            if prim
                .attribute(name.clone())
                .num_time_samples()
                .map_err(|e| e.to_string())?
                > 0
            {
                return Err(format!(
                    "{path}: time-sampled {key} requires animation support"
                ));
            }
            if matches!(kind.as_str(), "DomeLight" | "DomeLight_1")
                && key == "inputs:texture:format"
            {
                let format = prim
                    .attribute(name.clone())
                    .get::<Token>()
                    .map_err(|e| e.to_string())?
                    .unwrap_or_default();
                if !matches!(format.as_str(), "latlong" | "automatic") {
                    return Err(format!("{path}: unsupported dome format {format}"));
                }
            }
            if key.starts_with("collection:lightLink")
                || key.starts_with("collection:shadowLink")
                || key.starts_with("inputs:shaping:")
                || (key.starts_with("inputs:texture:")
                    && !(matches!(kind.as_str(), "DomeLight" | "DomeLight_1")
                        && matches!(key, "inputs:texture:file" | "inputs:texture:format")))
                || key == "primvars:displayColor"
                || key == "primvars:displayOpacity"
            {
                return Err(format!("{path}: unsupported property {key}"));
            }
            if !graph && kind.as_str() == "Shader" && key.starts_with("inputs:") {
                if preview
                    && matches!(
                        key,
                        "inputs:diffuseColor"
                            | "inputs:metallic"
                            | "inputs:roughness"
                            | "inputs:normal"
                            | "inputs:clearcoat"
                            | "inputs:clearcoatRoughness"
                            | "inputs:ior"
                    )
                {
                    continue;
                }
                if prim
                    .attribute(name.clone())
                    .has_authored_connections()
                    .map_err(|e| e.to_string())?
                {
                    return Err(format!(
                        "{path}: connected input {key} requires texture or shader evaluation"
                    ));
                }
                if !matches!(
                    key,
                    "inputs:baseColor"
                        | "inputs:baseWeight"
                        | "inputs:baseDiffuseRoughness"
                        | "inputs:diffuseColor"
                        | "inputs:specularWeight"
                        | "inputs:specularIor"
                        | "inputs:specularColor"
                        | "inputs:transmissionWeight"
                        | "inputs:coatWeight"
                        | "inputs:coatIor"
                        | "inputs:coatRoughness"
                        | "inputs:baseMetalness"
                        | "inputs:specularRoughness"
                ) {
                    return Err(format!("{path}: unsupported material input {key}"));
                }
            }
        }
    }
    Ok((portals, volume))
}

pub(super) fn capture(
    world: &WorldBuilder,
    camera: &Camera,
    lights: &LightList,
    settings: &RenderSettings,
    working: Space,
    volumes: &[crate::volume::VolumeRegion],
    camera_path: Option<&str>,
) -> Result<SceneSnapshot, String> {
    if working != Space::LIN_REC709 {
        return Err("Static RGB export requires linear Rec.709".into());
    }
    let path = camera_path.ok_or("A USD perspective camera is required")?;
    let (w, h) = settings.get_dimensions();
    let frame = camera.frame(w, h);
    if frame.orthographic || camera.has_depth_of_field() && settings.depth_of_field() {
        return Err(format!(
            "{path}: only pinhole perspective cameras are supported"
        ));
    }
    let camera = Pinhole {
        eye: frame.origin.to_array(),
        lower_left: frame.lower_left.to_array(),
        horizontal: frame.horizontal.to_array(),
        vertical: frame.vertical.to_array(),
        forward: (-frame.w).to_array(),
        clipping: camera
            .depth_interval()
            .ok_or_else(|| format!("{path}: unsupported clipping planes"))?,
    };
    let mut background = None;
    let mut area_lights = Vec::new();
    for light in lights.lights() {
        match light {
            LightKind::Dome(dome) if background.is_none() => {
                background = Some(Emitter {
                    radiance: dome.tint.to_array(),
                    shape: EmitterShape::Dome {
                        world_to_light: dome.world_to_light.to_cols_array_2d(),
                        map: dome.map.clone(),
                    },
                })
            }
            LightKind::Area(area) => {
                if area.emitter().shaping().is_some() {
                    return Err("Shaped lights are unsupported".into());
                }
                let shape = match area.shape() {
                    AreaShape::Sphere(s) => EmitterShape::Sphere {
                        center: s.center.to_array(),
                        radius: s.radius,
                    },
                    AreaShape::Rect(r) => EmitterShape::Rect {
                        origin: r.origin.to_array(),
                        u: r.edge_u.to_array(),
                        v: r.edge_v.to_array(),
                        normal: r.normal.to_array(),
                    },
                    _ => return Err("Expected a round SphereLight or a RectLight".into()),
                };
                area_lights.push(Emitter {
                    radiance: area.emitter().color().to_array(),
                    shape,
                });
            }
            _ => return Err("Expected SphereLights, RectLights and at most one DomeLight".into()),
        }
    }
    let mut surfaces = Vec::new();
    for (id, geom) in world.receivers() {
        let mask = world.mask(id);
        if ![RayMask::CAMERA, RayMask::SHADOW, RayMask::INDIRECT]
            .iter()
            .all(|&m| mask.sees(m))
        {
            return Err(format!(
                "Geometry {id}: selective ray visibility is unsupported"
            ));
        }
        let shape = match geom {
            Geometry::Sphere { center, radius } => Shape::Sphere {
                center: center.to_array(),
                radius: *radius,
            },
            Geometry::TriangleMesh {
                vertices, indices, ..
            } => Shape::Mesh {
                vertices: vertices.clone(),
                indices: indices.clone(),
                uvs: world.snapshot_uvs(id, indices.len()),
            },
            _ => {
                return Err(format!(
                    "Geometry {id}: expected static, non-instanced triangles or spheres"
                ));
            }
        };
        if let Some(preview) = world.material(id).preview_surface() {
            surfaces.push(Surface {
                geometry_id: id,
                shape,
                material: Shading::MaterialX(Box::new(preview.snapshot_graph()?)),
            });
            continue;
        }
        if let Some((program, closures)) = world.material(id).materialx_graph() {
            surfaces.push(Surface {
                geometry_id: id,
                shape,
                material: Shading::MaterialX(Box::new((program.clone(), closures.clone()))),
            });
            continue;
        }
        let m = world
            .material(id)
            .as_openpbr()
            .ok_or_else(|| format!("Geometry {id}: expected constant material"))?;
        let dielectric =
            m.base_metalness == 0. && m.specular_ior.is_finite() && m.specular_ior >= 1.;
        let specular = (m.base_metalness == 1. || dielectric)
            && m.specular_weight == 1.
            && m.specular_roughness_anisotropy == 0.
            && (0.0..=1.0).contains(&m.specular_roughness);
        let diffuse = m.base_metalness == 0. && m.specular_weight == 0.;
        let glass = specular && dielectric && m.transmission_weight == 1.;
        let coat = diffuse
            && m.coat_weight == 1.
            && m.coat_ior.is_finite()
            && m.coat_ior >= 1.
            && (0.0..=1.0).contains(&m.coat_roughness);
        if m.coat_weight != 0. && !coat {
            return Err(format!(
                "Geometry {id}: clearcoat requires coatWeight=1 over a matte base (specularWeight=0)"
            ));
        }
        if m.transmission_weight != 0. && !glass {
            return Err(format!(
                "Geometry {id}: transmission requires transmissionWeight=1 on a dielectric with specularWeight=1"
            ));
        }
        if m.base_metalness != 1. && m.specular_color.to_array() != [1.; 3] {
            return Err(format!(
                "Geometry {id}: specularColor tint is supported on metals only"
            ));
        }
        if !(0.0..=1.0).contains(&m.base_diffuse_roughness) {
            return Err(format!(
                "Geometry {id}: baseDiffuseRoughness must be in [0,1]"
            ));
        }
        if !(specular || diffuse)
            || m.subsurface_weight != 0.
            || m.fuzz_weight != 0.
            || m.geometry_opacity != 1.
            || m.emission_luminance != 0.
            || m.base_color_ptex.is_some()
        {
            return Err(format!(
                "Geometry {id}: expected matte, isotropic metal or dielectric (baseMetalness 0 or 1, specularWeight 1, dielectric specularIor >= 1)"
            ));
        }
        surfaces.push(Surface {
            geometry_id: id,
            material: Shading::Constant(Constant {
                diffuse_roughness: m.base_diffuse_roughness,
                specular_roughness: if coat {
                    Some(m.coat_roughness)
                } else {
                    specular.then_some(m.specular_roughness)
                },
                dielectric_ior: if coat {
                    Some(m.coat_ior)
                } else {
                    (specular && dielectric).then_some(m.specular_ior)
                },
                metal_tint: m.specular_color.to_array(),
                transmissive: glass,
                albedo: (m.base_weight * m.base_color).to_array(),
            }),
            shape,
        });
    }
    Ok(SceneSnapshot {
        vdb: None,
        fog: export_fog(volumes)?,
        camera,
        settings: *settings,
        surfaces,
        area_lights,
        background,
        portals: Vec::new(),
    })
}
