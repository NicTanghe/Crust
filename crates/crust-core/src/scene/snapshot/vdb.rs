//! Resolve field relationships and the supported MaterialX volume graph while
//! the composed USD stage is alive. Grid decoding belongs to the backend.
use super::{Stage, Token, hydra, usd_import};
use moho::openusd::{sdf, usd::Prim};
use std::path::PathBuf;

pub struct Field {
    pub file: PathBuf,
    pub grid: String,
}

pub struct Fire {
    pub temperature: Field,
    pub flame: Field,
    pub gain: f32,
}

pub struct VdbVolume {
    pub density: Field,
    pub fire: Option<Fire>,
    pub sigma_s: [f32; 3],
    pub sigma_a: [f32; 3],
    pub g: f32,
    pub world_to_local: glam::Mat4,
}

fn field(stage: &Stage, volume: &Prim, name: &str) -> Result<Field, String> {
    let targets = volume
        .relationship(format!("field:{name}"))
        .forwarded_targets()
        .map_err(|e| e.to_string())?;
    let [path] = targets.as_slice() else {
        return Err(format!(
            "{}: expected one field:{name} target",
            volume.path()
        ));
    };
    let p = usd_import::prim_at(stage, path.clone());
    if p.type_name()
        .map_err(|e| e.to_string())?
        .unwrap_or_default()
        .as_str()
        != "OpenVDBAsset"
    {
        return Err(format!("{path}: expected OpenVDBAsset"));
    }
    let asset = p
        .attribute("filePath")
        .get::<sdf::AssetPath>()
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("{path}: missing filePath"))?;
    let file = asset
        .resolved_path()
        .ok_or_else(|| format!("{path}: unresolved VDB {}", asset.asset_path()))?
        .into();
    let grid = p
        .attribute("fieldName")
        .get::<Token>()
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("{path}: missing fieldName"))?
        .to_string();
    Ok(Field { file, grid })
}

fn source(stage: &Stage, p: &Prim, port: &str, id: &str) -> Result<Prim, String> {
    let links = p.attribute(port).connections().map_err(|e| e.to_string())?;
    let [link] = links.as_slice() else {
        return Err(format!(
            "{}.{port}: expected one connection to {id}",
            p.path()
        ));
    };
    let node = usd_import::prim_at(stage, link.prim_path());
    if node
        .attribute("info:id")
        .get::<Token>()
        .map_err(|e| e.to_string())?
        .unwrap_or_default()
        .as_str()
        != id
    {
        return Err(format!("{link}: expected {id}"));
    }
    Ok(node)
}

fn property(stage: &Stage, p: &Prim, port: &str) -> Result<String, String> {
    let node = source(stage, p, port, "ND_geompropvalue_float")?;
    node.attribute("inputs:geomprop")
        .get::<String>()
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("{}: missing field name", node.path()))
}

fn scalar(p: &Prim, name: &str, default: f32) -> Result<f32, String> {
    let attr = p.attribute(name);
    if attr.has_authored_connections().map_err(|e| e.to_string())? {
        return Err(format!("{}.{name}: expected constant", p.path()));
    }
    attr.get::<f32>()
        .map_err(|e| e.to_string())
        .map(|v| v.unwrap_or(default))
}

pub(super) fn read(
    stage: &Stage,
    index: &dyn moho::scene_index::SceneIndex,
    p: &Prim,
) -> Result<VdbVolume, String> {
    let xf = hydra::xform::world(&hydra::index::data::PrimData::at(index, p.path()));
    let world_to_local = xf.inverse();
    if !world_to_local.is_finite() {
        return Err(format!("{}: singular volume transform", p.path()));
    }
    let bindings = p
        .relationship("material:binding")
        .forwarded_targets()
        .map_err(|e| e.to_string())?;
    if bindings.is_empty() {
        return Ok(VdbVolume {
            density: field(stage, p, "density")?,
            fire: None,
            sigma_s: [1.; 3],
            sigma_a: [0.; 3],
            g: 0.,
            world_to_local,
        });
    }
    let [binding] = bindings.as_slice() else {
        return Err("Expected one direct volume material binding".into());
    };
    let mat = usd_import::prim_at(stage, binding.clone());
    let shader = source(stage, &mat, "outputs:mtlx:volume", "ND_volume")?;
    let vdf = source(stage, &shader, "inputs:vdf", "ND_anisotropic_vdf")?;
    let coefficient = |name: &str| -> Result<_, String> {
        let scale = source(stage, &vdf, name, "ND_multiply_vector3FA")?;
        let key = property(stage, &scale, "inputs:in2")?;
        let attr = scale.attribute("inputs:in1");
        if attr.has_authored_connections().map_err(|e| e.to_string())? {
            return Err(format!("{name}: expected constant coefficient"));
        }
        let rgb = attr
            .get::<[f32; 3]>()
            .map_err(|e| e.to_string())?
            .ok_or_else(|| format!("{name}: missing coefficient"))?;
        if !rgb.iter().all(|v| v.is_finite() && *v >= 0.) {
            return Err(format!("{name}: invalid coefficient"));
        }
        Ok((key, rgb))
    };
    let (key, sigma_s) = coefficient("inputs:scattering")?;
    let (abs_key, sigma_a) = coefficient("inputs:absorption")?;
    if key != abs_key {
        return Err("Volume scattering and absorption must use the same density field".into());
    }
    let g = scalar(&vdf, "inputs:anisotropy", 0.)?;
    if !g.is_finite() || g.abs() >= 1. {
        return Err("Invalid volume anisotropy".into());
    }
    let fire = if shader
        .attribute("inputs:edf")
        .has_authored_connections()
        .map_err(|e| e.to_string())?
    {
        let edf = source(stage, &shader, "inputs:edf", "ND_uniform_edf")?;
        let color = source(stage, &edf, "inputs:color", "ND_multiply_color3FA")?;
        let body = source(stage, &color, "inputs:in1", "ND_blackbody")?;
        let intensity = source(stage, &color, "inputs:in2", "ND_multiply_float")?;
        let gain = scalar(&intensity, "inputs:in2", 1.)?;
        if !gain.is_finite() || gain < 0. {
            return Err("Invalid volume emission gain".into());
        }
        Some(Fire {
            temperature: field(stage, p, &property(stage, &body, "inputs:temperature")?)?,
            flame: field(stage, p, &property(stage, &intensity, "inputs:in1")?)?,
            gain,
        })
    } else {
        None
    };
    Ok(VdbVolume {
        density: field(stage, p, &key)?,
        fire,
        sigma_s,
        sigma_a,
        g,
        world_to_local,
    })
}
