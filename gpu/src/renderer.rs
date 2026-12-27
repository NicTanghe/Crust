//! GPU RGB transport over a resolved Crust scene.
mod bvh;
use crate::{BLOCK_SIZE, Result, ray::Ray, vec3::Vec3};
pub(crate) use bvh::Builder;
use bvh::{Block, Node};
use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;

mod ggx;
mod transport;
#[cfg(test)]
use transport::{EPS, Pixel, random};
pub(crate) use transport::{Material, Settings, Surface};
use transport::{Sum, sphere_distance};

struct World<'a> {
    nodes: &'a [Node],
    blocks: &'a [Block],
}
impl World<'_> {
    #[inline]
    fn closest(&self, ray: &mut Ray, normal: &mut Vec3) -> u32 {
        bvh::trace(ray, self.nodes, self.blocks, normal, false)
    }
    #[inline]
    fn occluded(&self, mut ray: Ray) -> bool {
        let mut unused = Vec3::ZERO;
        bvh::trace(&mut ray, self.nodes, self.blocks, &mut unused, true) != u32::MAX
    }
}

impl Sum {
    fn average(self, samples: u64, direct: bool) -> Vec3 {
        let scale = 1.0 / samples as f64;
        let (r, g, b) = if direct {
            (self.dr, self.dg, self.db)
        } else {
            (self.r, self.g, self.b)
        };
        Vec3::new((r * scale) as f32, (g * scale) as f32, (b * scale) as f32)
    }
}

#[cuda_module]
mod kernels {
    use super::*;
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain=1,block=(256,1,1))]
    pub fn render(
        params: &[Settings],
        materials: &[Material],
        blocks: &[Block],
        nodes: &[Node],
        sky: &[Vec3],
        start: u64,
        end: u64,
        mut output: DisjointSlice<Sum>,
    ) {
        let idx = thread::index_1d();
        let i = idx.get() as u32;
        if let Some(pixel) = output.get_mut(idx) {
            let s = params[0];
            transport::integrate(
                i,
                s,
                materials,
                &World { nodes, blocks },
                sky,
                start,
                end,
                pixel,
            );
        }
    }
}

// The callback controls the lifetime of the render. The GPU buffers live
// across frames, and only displayed frames or the requested PNG are read back.
fn render_frames(
    s: Settings,
    objects: &[Surface],
    sky: &[Vec3],
    builder: Builder,
    live: bool,
    frame: impl FnMut(&[Sum], u64) -> Result<bool>,
) -> Result<()> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let params = DeviceBuffer::from_host(&stream, &[s])?;
    let environment = DeviceBuffer::from_host(&stream, sky)?;
    let start = std::time::Instant::now();
    let tree = bvh::build(objects, builder)?;
    println!(
        "BVH {builder:?} | {} primitives | {} nodes | {} leaf blocks | {} bytes excluding attributes | CPU build {:?}",
        objects.len(),
        tree.nodes.len(),
        tree.blocks.len(),
        tree.nodes.len() * 64 + tree.blocks.len() * 128,
        start.elapsed()
    );
    let nodes = DeviceBuffer::from_host(&stream, &tree.nodes)?;
    let blocks = DeviceBuffer::from_host(&stream, &tree.blocks)?;
    let attributes = DeviceBuffer::from_host(&stream, &tree.materials)?;
    drop(tree);
    let count = s.width * s.height;

    // SAFETY: this crate embeds the CUDA bundle compiled for kernels.
    let module = unsafe { kernels::load(&ctx)? };
    let launch = module.prepare_render(LaunchConfig1D::new(
        count.div_ceil(BLOCK_SIZE),
        BLOCK_SIZE,
        0,
    ))?;
    progressive(s, &stream, live, frame, |start, end, out| {
        module.render(
            &stream,
            &launch,
            &params,
            &attributes,
            &blocks,
            &nodes,
            &environment,
            start,
            end,
            out,
        )?;
        Ok(())
    })
}

fn progressive(
    s: Settings,
    stream: &cuda_core::CudaStream,
    live: bool,
    mut frame: impl FnMut(&[Sum], u64) -> Result<bool>,
    mut launch: impl FnMut(u64, u64, &mut DeviceBuffer<Sum>) -> Result<()>,
) -> Result<()> {
    let count = s.width * s.height;
    let mut out = DeviceBuffer::<Sum>::zeroed(stream, count as usize)?;
    let mut host = vec![Sum::default(); count as usize];
    let mut start = 0u64;
    let target = u64::from(s.samples);
    loop {
        let mut end = start + 8;
        if start < target {
            end = end.min(target);
        }
        launch(start, end, &mut out)?;
        start = end;
        if live || end == target {
            out.copy_to_host(stream, &mut host)?;
            if !frame(&host, end)? || !live {
                break;
            }
        }
    }
    Ok(())
}

pub fn run(
    path: &std::path::Path,
    preview: bool,
    output: Option<&str>,
    spp: Option<u32>,
    builder: Builder,
    bounded: bool,
) -> Result<()> {
    let (mut s, geometry, sky) = super::scene::load(path)?;
    s.bounded = bounded as u32;
    if let Some(count) = spp {
        if !(1..=4096).contains(&count) {
            return Err("--spp must be in 1..=4096".into());
        }
        s.samples = count;
    }
    println!(
        "CUDA | {} | {} x {} | {} spp | {} surface bounces | path guiding off",
        path.display(),
        s.width,
        s.height,
        s.samples,
        s.depth
    );
    if preview {
        println!("Live render | D toggles direct lighting | Esc stops rendering");
    }
    let mut window = if preview {
        Some(crate::preview::RenderWindow::new(
            s.width,
            s.height,
            path.file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
        )?)
    } else {
        None
    };
    render_frames(s, &geometry, &sky, builder, preview, |pixels, samples| {
        let colors = |direct| {
            pixels
                .iter()
                .map(move |p| p.average(samples, direct) * s.exposure)
        };
        if samples == u64::from(s.samples) {
            if let Some(path) = output {
                crate::preview::save_png(colors(false), s.width, s.height, path)?;
            }
        }
        if let Some(view) = &mut window {
            let direct = view.direct;
            view.update(colors(direct), samples)
        } else {
            Ok(false)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render(s: Settings, objects: &[Surface]) -> Result<Vec<Pixel>> {
        let mut pixels = Vec::new();
        render_frames(
            s,
            objects,
            &[Vec3::ZERO],
            Builder::Msah,
            false,
            |sums, n| {
                pixels = sums
                    .iter()
                    .map(|p| Pixel {
                        beauty: p.average(n, false),
                        direct: p.average(n, true),
                    })
                    .collect();
                Ok(false)
            },
        )?;
        Ok(pixels)
    }

    #[test]
    fn preview_continues_past_snapshot() -> Result<()> {
        let (mut s, objects, sky) =
            crate::scene::load(std::path::Path::new("../samples/cornellbox_guided.usda"))?;
        s.width = 16;
        s.height = 16;
        s.samples = 11;
        let reference = render(s, &objects)?;
        let mut counts = Vec::new();
        render_frames(s, &objects, &sky, Builder::Msah, true, |pixels, n| {
            counts.push(n);
            if n == 11 {
                for (p, r) in pixels.iter().zip(&reference) {
                    assert_eq!(p.average(n, false), r.beauty);
                    assert_eq!(p.average(n, true), r.direct);
                }
            }
            if n > 11 {
                assert!(
                    pixels
                        .iter()
                        .zip(&reference)
                        .any(|(p, r)| p.average(n, false) != r.beauty)
                );
            }
            Ok(n < 19)
        })?;
        assert_eq!(counts, [8, 11, 19]);
        Ok(())
    }

    #[test]
    fn rectangular_light_uses_the_imported_scene() -> Result<()> {
        let (s, surfaces, _) =
            crate::scene::load(std::path::Path::new("../samples/rectlight.usda"))?;
        assert_eq!((s.width, s.height), (64, 64));
        assert_eq!(surfaces.len(), 3);
        assert!(s.edge_u.cross(s.edge_v).length() > 0.);
        let image = render(s, &surfaces)?;
        assert!(image.iter().any(|p| p.direct.length_squared() > 0.));
        Ok(())
    }

    #[test]
    fn textured_dome_lights_the_room() -> Result<()> {
        let (mut s, objects, sky) =
            crate::scene::load(std::path::Path::new("../samples/cornellbox.usda"))?;
        assert!(s.sky_height > 1 && s.sky_width > 1);
        assert_ne!(sky.first(), sky.last());
        s.width = 32;
        s.height = 32;
        s.samples = 8;
        render_frames(s, &objects, &sky, Builder::Msah, false, |pixels, n| {
            assert!(
                pixels
                    .iter()
                    .all(|p| p.average(n, false).length_squared().is_finite())
            );
            assert!(pixels.iter().any(|p| p.b > p.r && p.dr > 0.));
            assert!(pixels.iter().any(|p| p.r > p.dr));
            Ok(false)
        })
    }

    #[test]
    fn shadow_stops_at_light() {
        let blocker = Surface {
            a: Vec3::new(-1., -1., -2.),
            b: Vec3::new(2., -1., -2.),
            c: Vec3::new(-1., 2., -2.),
            radius: 0.,
            material: Material {
                color: Vec3::ZERO,
                alpha: -1.,
            },
        };
        let ray = Ray::new(Vec3::ZERO, -Vec3::Z, EPS, 2.);
        let tree = bvh::build(&[blocker], Builder::Msah).unwrap();
        let world = World {
            nodes: &tree.nodes,
            blocks: &tree.blocks,
        };
        assert!(!world.occluded(ray));
        assert!(!world.occluded(Ray { t_max: 1.9, ..ray }));
        assert!(world.occluded(Ray { t_max: 2.1, ..ray }));
    }

    #[test]
    fn shroud_blocks_direct_light_but_bounces_reach_the_floor() -> Result<()> {
        let (mut settings, geometry, _) =
            crate::scene::load(std::path::Path::new("../samples/cornellbox_guided.usda"))?;
        settings.width = 32;
        settings.height = 32;
        settings.samples = 32;
        let pixels = render(settings, &geometry)?;
        for p in &pixels {
            for c in [p.beauty, p.direct] {
                assert!(c.x.is_finite() && c.y.is_finite() && c.z.is_finite());
            }
        }
        let floor = &pixels[30 * 32 + 16];
        assert_eq!(floor.direct, Vec3::ZERO);
        assert!(pixels.iter().any(|p| p.direct.length_squared() > 0.));
        assert!(
            pixels[30 * 32 + 13..30 * 32 + 19]
                .iter()
                .any(|p| p.beauty.length_squared() > 0.)
        );
        // Removing the two triangles of the shroud should admit direct light.
        let mut open = geometry;
        open.retain(|p| !(p.radius == 0. && p.a.y == 3. && p.b.y == 3. && p.c.y == 3.));
        assert_eq!(open.len(), 14);
        let unblocked = render(settings, &open)?;
        assert!(unblocked[30 * 32 + 16].direct.length_squared() > 0.);
        Ok(())
    }
}

#[cfg(test)]
mod reflection_tests {
    use super::*;
    #[test]
    fn cuda_mirror_sees_area_lights_and_sky() -> Result<()> {
        let (mut s, objects, _) =
            crate::scene::load(std::path::Path::new("../samples/cornellbox_mirror.usda"))?;
        let mirror = objects
            .iter()
            .find(|o| o.material.alpha == 0.)
            .expect("USD mirror");
        assert!(mirror.radius > 0.);
        s.width = 1;
        s.height = 1;
        s.samples = 1;
        s.depth = 1;
        s.eye = Vec3::ZERO;
        s.forward = -Vec3::Z;
        s.lower_left = -Vec3::Z;
        s.horizontal = Vec3::ZERO;
        s.vertical = Vec3::ZERO;
        s.near = 0.01;
        s.far = 20.;
        s.emission = Vec3::new(4., 2., 1.);
        let material = Material {
            color: Vec3::new(0.25, 0.5, 0.75),
            alpha: 0.,
        };
        let plane = Surface {
            a: Vec3::new(-4., -4., -2.),
            b: Vec3::new(4., -4., -2.),
            c: Vec3::new(0., 4., -2.),
            radius: 0.,
            material,
        };
        let ball = Surface {
            a: Vec3::new(0., 0., -3.),
            radius: 1.,
            ..plane
        };
        for shape in [plane, ball] {
            for light in 0..3 {
                s.sky_width = 0;
                s.sky_height = 0;
                match light {
                    0 => {
                        s.light = Vec3::new(0., 0., 2.);
                        s.radius = 0.5;
                    }
                    1 => {
                        s.light = Vec3::new(-1., -1., 2.);
                        s.edge_u = Vec3::X * 2.;
                        s.edge_v = Vec3::Y * 2.;
                        s.light_normal = -Vec3::Z;
                        s.radius = 0.;
                    }
                    _ => {
                        s.sky_width = 1;
                        s.sky_height = 1;
                    }
                }
                render_frames(
                    s,
                    &[shape],
                    &[Vec3::new(1., 1., 1.)],
                    Builder::Msah,
                    false,
                    |sums, n| {
                        let expected = Vec3::new(1., 1., 0.75);
                        assert_eq!(sums[0].average(n, false), expected);
                        assert_eq!(sums[0].average(n, true), expected);
                        Ok(false)
                    },
                )?;
            }
        }
        Ok(())
    }

    #[test]
    fn cuda_white_furnace_for_rough_metal() -> Result<()> {
        let (mut s, objects, _) =
            crate::scene::load(std::path::Path::new("../samples/cornellbox_roughness.usda"))?;
        for roughness in [0_f32, 0.35, 0.8] {
            assert!(
                objects
                    .iter()
                    .any(|o| o.radius > 0.
                        && (o.material.alpha - roughness * roughness).abs() < 1e-6)
            );
        }
        let white = Vec3::new(1., 1., 1.);
        let plane = Surface {
            a: Vec3::new(-4., -4., -2.),
            b: Vec3::new(4., -4., -2.),
            c: Vec3::new(0., 4., -2.),
            radius: 0.,
            material: Material {
                color: white,
                alpha: 1.,
            },
        };
        s.width = 64;
        s.height = 64;
        s.samples = 32;
        s.depth = 1;
        s.eye = Vec3::ZERO;
        s.forward = -Vec3::Z;
        s.lower_left = -Vec3::Z;
        s.horizontal = Vec3::ZERO;
        s.vertical = Vec3::ZERO;
        s.near = 0.01;
        s.far = 20.;
        s.emission = white;
        s.sky_width = 1;
        s.sky_height = 1;
        for bounded in [0, 1] {
            s.bounded = bounded;
            render_frames(s, &[plane], &[white], Builder::Msah, false, |sums, n| {
                // Normal incidence, alpha=1, F=1: integral of z/(1+z) over [0,1].
                let mean = sums.iter().map(|p| p.r).sum::<f64>() / (sums.len() as f64 * n as f64);
                assert!(
                    (mean - (1. - std::f64::consts::LN_2)).abs() < 0.004,
                    "{bounded}: {mean}"
                );
                Ok(false)
            })?;
        }
        Ok(())
    }
}
