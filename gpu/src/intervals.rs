//! A fixed USD fixture for seeing which surface a ray interval accepts.
use crate::{BLOCK_SIZE, Rgba, ray::Ray, vec3::Vec3};
use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const W: u32 = 641;
const H: u32 = 361;
const COUNT: u32 = W * H;
const RANGES: [(f32, f32); 4] = [(0., 12.), (3., 7.), (7., 12.), (3., 4.)];

#[derive(Clone, Copy, cuda_core::DeviceCopy)]
#[repr(C)]
struct Triangle {
    a: Vec3,
    ab: Vec3,
    ac: Vec3,
}

#[derive(Clone, Copy, cuda_core::DeviceCopy)]
#[repr(C)]
struct Hit {
    face: u32,
    t: f32,
    normal: Vec3,
}

// Only this fixture: static world-space triangles and one display colour per face.
fn load_fixture() -> Result<(Vec<Triangle>, Vec<Rgba>)> {
    let stage = openusd::usd::Stage::open(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/scenes/intervals.usda"
    ))?;
    let points = stage
        .attribute("/Layers.points")?
        .get::<Vec<[f32; 3]>>()?
        .ok_or("missing /Layers.points")?;
    let counts = stage
        .attribute("/Layers.faceVertexCounts")?
        .get::<Vec<i32>>()?
        .ok_or("missing face counts")?;
    let indices = stage
        .attribute("/Layers.faceVertexIndices")?
        .get::<Vec<i32>>()?
        .ok_or("missing indices")?;
    let colors = stage
        .attribute("/Layers.primvars:displayColor")?
        .get::<Vec<[f32; 3]>>()?
        .ok_or("missing displayColor")?;
    if counts != [3, 3, 3] || indices.len() != 9 || colors.len() != 3 {
        return Err("/Layers requires three triangles and three display colours".into());
    }
    let point = |i: i32| -> Result<Vec3> {
        let &[x, y, z] = points
            .get(usize::try_from(i)?)
            .ok_or("/Layers point index out of bounds")?;
        Ok(Vec3::new(x, y, z))
    };
    let mut triangles = Vec::new();
    for face in indices.chunks_exact(3) {
        let a = point(face[0])?;
        triangles.push(Triangle {
            a,
            ab: point(face[1])? - a,
            ac: point(face[2])? - a,
        });
    }
    Ok((
        triangles,
        colors
            .into_iter()
            .map(|[r, g, b]| Rgba { r, g, b, a: 1.0 })
            .collect(),
    ))
}

#[cuda_module]
mod trace {
    use super::*;

    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn closest(triangles: &[Triangle], near: f32, far: f32, mut hits: DisjointSlice<Hit>) {
        let idx = thread::index_1d();
        let i = idx.get() as u32;
        if let Some(hit) = hits.get_mut(idx) {
            // Fixed pinhole, 60 degree vertical field of view. The centre looks down -Z.
            let step = 2.0 * 0.57735026 / H as f32;
            let x = (i % W) as f32 - (W / 2) as f32;
            let y = (H / 2) as f32 - (i / W) as f32;
            let direction = Vec3::new(x * step, y * step, -1.0).normalize();
            let mut ray = Ray::new(Vec3::ZERO, direction, near, far);
            let mut face = u32::MAX;
            for j in 0..triangles.len() {
                let t = ray.triangle_distance(triangles[j].a, triangles[j].ab, triangles[j].ac);
                // Half-open interval. Shrinking the upper bound keeps the first face on ties.
                if t >= ray.t_min && t < ray.t_max {
                    ray.t_max = t;
                    face = j as u32;
                }
            }
            // Preserve the USD winding, including back-facing normals.
            let normal = if face == u32::MAX {
                Vec3::ZERO
            } else {
                let tri = triangles[face as usize];
                tri.ab.cross(tri.ac).normalize()
            };
            *hit = Hit {
                face,
                t: ray.t_max,
                normal,
            };
        }
    }
}

fn render() -> Result<(Vec<Vec<Hit>>, Vec<Rgba>)> {
    let (triangles, palette) = load_fixture()?;
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let faces = DeviceBuffer::from_host(&stream, &triangles)?;
    let mut hits = DeviceBuffer::<Hit>::zeroed(&stream, COUNT as usize)?;
    // SAFETY: this binary embeds the trace module for this kernel.
    let module = unsafe { trace::load(&ctx)? };
    let launch = module.prepare_closest(LaunchConfig1D::new(
        COUNT.div_ceil(BLOCK_SIZE),
        BLOCK_SIZE,
        0,
    ))?;
    let mut images = Vec::new();
    for range in RANGES {
        module.closest(&stream, &launch, &faces, range.0, range.1, &mut hits)?;
        images.push(hits.to_host_vec(&stream)?);
    }
    Ok((images, palette))
}

pub fn run(preview: bool) -> Result<()> {
    let mut frames = Vec::new();
    let (images, palette) = render()?;
    for (i, (range, hits)) in RANGES.into_iter().zip(images).enumerate() {
        let center = hits[(COUNT / 2) as usize];
        let result = if center.face == u32::MAX {
            "miss".into()
        } else {
            format!(
                "face {} at t = {:.2} | normal ({:.2}, {:.2}, {:.2})",
                center.face, center.t, center.normal.x, center.normal.y, center.normal.z
            )
        };
        let title = format!(
            "{} | [{}, {}) | centre: {}",
            i + 1,
            range.0,
            range.1,
            result
        );
        println!("{title}");
        if preview {
            let background = Rgba {
                r: 0.012,
                g: 0.018,
                b: 0.035,
                a: 1.0,
            };
            let pixels = hits
                .iter()
                .map(|h| palette.get(h.face as usize).copied().unwrap_or(background))
                .collect();
            let normals = hits
                .iter()
                .map(|h| {
                    if h.face == u32::MAX {
                        return background;
                    }
                    let n = h.normal;
                    Rgba {
                        r: 0.5 * (n.x + 1.),
                        g: 0.5 * (n.y + 1.),
                        b: 0.5 * (n.z + 1.),
                        a: 1.,
                    }
                })
                .collect();
            frames.push((title, [pixels, normals]));
        }
    }
    if preview {
        crate::preview::show_intervals(frames, W as usize, H as usize)?;
    }
    Ok(())
}

#[test]
fn usd_intervals_select_expected_surfaces() -> Result<()> {
    let (images, _) = render()?;
    let ray = Ray::new(Vec3::ZERO, -Vec3::Z, 0.0, f32::INFINITY);
    assert_eq!(ray.at(5.0), Vec3::new(0.0, 0.0, -5.0));
    // Analytic normals of the three planes in intervals.usda.
    let normals = [
        Vec3::new(-0.24253562, 0., 0.9701425),
        Vec3::new(0., 0.4472136, 0.8944272),
        Vec3::Z,
    ];
    for (face, distance) in [2.0, 5.0, 8.0].into_iter().enumerate() {
        let center = images[face][COUNT as usize / 2];
        assert_eq!(center.face, face as u32);
        assert!((center.normal - normals[face]).length() < 1e-6);
        assert_eq!(images[face][0].normal, Vec3::ZERO);
        assert!((center.t - distance).abs() < 1e-5);
        assert_eq!(images[face][0].face, u32::MAX);
    }
    assert!(images[2].iter().all(|h| h.face == 2 || h.face == u32::MAX));
    assert!(images[3].iter().all(|hit| hit.face == u32::MAX));
    Ok(())
}
