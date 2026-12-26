//! Narrow adapter for the CPU renderer's static guided Cornell sample.
use super::cornell::{Settings, Surface};
use crate::{Result, vec3::Vec3};
use openusd::usd::Stage;

pub(super) fn load() -> Result<(Settings, Vec<Surface>)> {
    let stage = Stage::open(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../samples/cornellbox_guided.usda"
    ))?;
    macro_rules! read {
        ($path:expr,$ty:ty) => {{
            let key = $path;
            stage
                .attribute(key.as_ref() as &str)?
                .get::<$ty>()?
                .ok_or_else(|| format!("Missing {key}"))?
        }};
    }
    let position = |path: &str| -> Result<Vec3> {
        let [x, y, z] = read!(format!("{path}.xformOp:translate"), [f64; 3]);
        Ok(Vec3::new(x as f32, y as f32, z as f32))
    };
    let material = |path: &str| -> Result<Vec3> {
        let targets = stage
            .relationship(format!("{path}.material:binding").as_str())?
            .targets()?;
        let target = targets
            .first()
            .ok_or_else(|| format!("Missing material on {path}"))?;
        let [r, g, b] = read!(format!("{target}/Surface.inputs:baseColor"), [f32; 3]);
        Ok(Vec3::new(r, g, b))
    };
    let mut surfaces = Vec::new();
    for name in [
        "floor",
        "ceiling",
        "back_wall",
        "front_wall",
        "left_wall",
        "right_wall",
        "light_shroud",
    ] {
        let path = format!("/World/Box/{name}");
        let points = read!(format!("{path}.points"), Vec<[f32; 3]>);
        let counts = read!(format!("{path}.faceVertexCounts"), Vec<i32>);
        let indices = read!(format!("{path}.faceVertexIndices"), Vec<i32>);
        if counts != [4] || indices.len() != 4 {
            return Err(format!("Expected one quad at {path}").into());
        }
        let vertex = |i: usize| -> Result<Vec3> {
            let &[x, y, z] = points
                .get(indices[i] as usize)
                .ok_or_else(|| format!("Invalid index on {path}"))?;
            Ok(Vec3::new(x, y, z))
        };
        let albedo = material(&path)?;
        let a = vertex(0)?;
        for j in 1..3 {
            surfaces.push(Surface {
                a,
                ab: vertex(j)? - a,
                ac: vertex(j + 1)? - a,
                radius: 0.,
                albedo,
            });
        }
    }
    for name in ["big_sphere", "small_sphere"] {
        let path = format!("/World/Contents/{name}");
        surfaces.push(Surface {
            a: position(&path)?,
            radius: read!(format!("{path}.radius"), f64) as f32,
            albedo: material(&path)?,
            ab: Vec3::ZERO,
            ac: Vec3::ZERO,
        });
    }
    let [r, g, b] = read!("/World/CeilingLight.inputs:color", [f32; 3]);
    let [width, height]: [i32; 2] = read!("/Render/settings.resolution", openusd::gf::Vec2i).into();
    let samples = read!("/Render/settings.crust:samplesPerPixel", i32);
    let depth = read!("/Render/settings.crust:maxDepth", i32);
    if width != height
        || !(1..=2048).contains(&width)
        || !(1..=4096).contains(&samples)
        || !(1..=32).contains(&depth)
    {
        return Err(
            "Cornell demo requires square resolution up to 2048, 1..4096 samples and depth 1..32"
                .into(),
        );
    }
    let settings = Settings {
        eye: position("/World/Cam")?,
        film: read!("/World/Cam.horizontalAperture", f32) / read!("/World/Cam.focalLength", f32),
        light: position("/World/CeilingLight")?,
        radius: read!("/World/CeilingLight.inputs:radius", f32),
        emission: Vec3::new(r, g, b) * read!("/World/CeilingLight.inputs:intensity", f32),
        size: width as u32,
        samples: samples as u32,
        depth: depth as u32,
    };
    Ok((settings, surfaces))
}
