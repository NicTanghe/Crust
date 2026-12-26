//! Diffuse transport for the shrouded sphere light in the CPU Cornell example.
use crate::{BLOCK_SIZE, Result, ray::Ray, vec3::Vec3};
use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;

#[repr(C)]
#[derive(Clone, Copy, cuda_core::DeviceCopy)]
pub(super) struct Settings {
    pub eye: Vec3,
    pub film: f32,
    pub light: Vec3,
    pub radius: f32,
    pub emission: Vec3,
    pub size: u32,
    pub samples: u32,
    pub depth: u32,
}

// Radius zero denotes a triangle. Otherwise a is the sphere centre.
#[repr(C)]
#[derive(Clone, Copy, cuda_core::DeviceCopy)]
pub(super) struct Surface {
    pub a: Vec3,
    pub radius: f32,
    pub ab: Vec3,
    pub ac: Vec3,
    pub albedo: Vec3,
}

#[repr(C)]
#[derive(Clone, Copy, cuda_core::DeviceCopy)]
struct Pixel {
    beauty: Vec3,
    direct: Vec3,
}

const EPS: f32 = 0.0001; // Scene units for this four-unit box.
#[inline]
fn sphere_distance(ray: Ray, center: Vec3, radius: f32) -> f32 {
    let delta = center - ray.origin;
    let b = delta.dot(ray.direction);
    let det = b * b - delta.length_squared() + radius * radius;
    if det < 0.0 {
        return f32::INFINITY;
    }
    let root = det.sqrt();
    if b - root >= ray.t_min {
        b - root
    } else {
        b + root
    }
}

impl Surface {
    #[inline]
    fn distance(self, ray: Ray) -> f32 {
        if self.radius > 0.0 {
            sphere_distance(ray, self.a, self.radius)
        } else {
            ray.triangle_distance(self.a, self.ab, self.ac)
        }
    }
}

#[inline]
fn occluded(ray: Ray, objects: &[Surface]) -> bool {
    for i in 0..objects.len() {
        let t = objects[i].distance(ray);
        if t >= ray.t_min && t < ray.t_max {
            return true;
        }
    }
    false
}

#[inline]
fn product(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(a.x * b.x, a.y * b.y, a.z * b.z)
}

// PCG output permutation seeded by pixel and sample.
#[inline]
fn random(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_mul(747796405).wrapping_add(2891336453);
    let word = ((*seed >> ((*seed >> 28) + 4)) ^ *seed).wrapping_mul(277803737);
    (((word >> 22) ^ word) >> 8) as f32 * (1.0 / 16777216.0)
}

#[inline]
fn around(axis: Vec3, cos: f32, seed: &mut u32) -> Vec3 {
    let helper = if axis.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
    let u = axis.cross(helper).normalize();
    let v = axis.cross(u);
    let phi = std::f32::consts::TAU * random(seed);
    axis * cos + (u * phi.cos() + v * phi.sin()) * (1. - cos * cos).sqrt()
}

// Sample the solid angle subtended by the spherical emitter. The reciprocal
// PDF is 2*pi*(1-cos_max), cancelling pi in the Lambertian BRDF.
#[inline]
fn illumination(p: Vec3, n: Vec3, s: Settings, objects: &[Surface], seed: &mut u32) -> Vec3 {
    let to_light = s.light - p;
    let d2 = to_light.length_squared();
    let span = 1. - (1. - s.radius * s.radius / d2).sqrt();
    let wi = around(to_light * (1. / d2.sqrt()), 1. - random(seed) * span, seed);
    let cosine = n.dot(wi);
    if cosine <= 0. {
        return Vec3::ZERO;
    }
    let mut shadow = Ray::new(p, wi, EPS, f32::INFINITY);
    let end = sphere_distance(shadow, s.light, s.radius);
    if end == f32::INFINITY {
        return Vec3::ZERO;
    }
    shadow.t_max = end - EPS;
    if occluded(shadow, objects) {
        Vec3::ZERO
    } else {
        s.emission * (2. * span * cosine)
    }
}

#[inline]
fn sample(i: u32, s: Settings, objects: &[Surface], seed: &mut u32) -> Pixel {
    let x = ((i % s.size) as f32 + random(seed)) / s.size as f32 - 0.5;
    let y = 0.5 - ((i / s.size) as f32 + random(seed)) / s.size as f32;
    let mut ray = Ray::new(
        s.eye,
        Vec3::new(x * s.film, y * s.film, -1.).normalize(),
        EPS,
        f32::INFINITY,
    );
    let mut result = Pixel {
        beauty: Vec3::ZERO,
        direct: Vec3::ZERO,
    };
    let mut weight = Vec3::new(1., 1., 1.);
    for depth in 0..s.depth {
        let mut id = objects.len();
        for j in 0..objects.len() {
            let t = objects[j].distance(ray);
            if t >= ray.t_min && t < ray.t_max {
                ray.t_max = t;
                id = j;
            }
        }
        // Light hits after a diffuse bounce are already covered by direct sampling.
        let light_t = sphere_distance(ray, s.light, s.radius);
        if light_t >= ray.t_min && light_t < ray.t_max {
            if depth == 0 {
                result.beauty = s.emission;
                result.direct = s.emission;
            }
            break;
        }
        if id == objects.len() {
            break;
        }
        let shape = objects[id];
        let hit = ray.at(ray.t_max);
        let mut normal = if shape.radius > 0. {
            (hit - shape.a).normalize()
        } else {
            shape.ab.cross(shape.ac).normalize()
        };
        if normal.dot(ray.direction) > 0. {
            normal = -normal;
        }
        let p = hit + normal * EPS;
        weight = product(weight, shape.albedo);
        let direct = product(weight, illumination(p, normal, s, objects, seed));
        if depth == 0 {
            result.direct = direct;
        }
        result.beauty = result.beauty + direct;
        if depth + 1 == s.depth {
            break;
        }
        // Cosine-weighted sampling cancels the diffuse cosine and PDF.
        let bounce = around(normal, random(seed).sqrt(), seed);
        ray = Ray::new(p, bounce, EPS, f32::INFINITY);
    }
    result
}

// Accumulate short f32 batches in f64 so an unattended preview keeps
// resolving faint contributions even after millions of samples.
#[repr(C)]
#[derive(Clone, Copy, Default, cuda_core::DeviceCopy)]
struct Sum {
    r: f64,
    g: f64,
    b: f64,
    dr: f64,
    dg: f64,
    db: f64,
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
        objects: &[Surface],
        start: u64,
        end: u64,
        mut output: DisjointSlice<Sum>,
    ) {
        let idx = thread::index_1d();
        let i = idx.get() as u32;
        if let Some(pixel) = output.get_mut(idx) {
            let s = params[0];
            let mut sum = Pixel {
                beauty: Vec3::ZERO,
                direct: Vec3::ZERO,
            };
            for k in start..end {
                let mut seed = i
                    ^ (k as u32).wrapping_mul(0x9e3779b9)
                    ^ ((k >> 32) as u32).wrapping_mul(0x85ebca6b);
                let path = sample(i, s, objects, &mut seed);
                sum.beauty = sum.beauty + path.beauty;
                sum.direct = sum.direct + path.direct;
            }
            pixel.r += sum.beauty.x as f64;
            pixel.g += sum.beauty.y as f64;
            pixel.b += sum.beauty.z as f64;
            pixel.dr += sum.direct.x as f64;
            pixel.dg += sum.direct.y as f64;
            pixel.db += sum.direct.z as f64;
        }
    }
}

// The callback controls the lifetime of the render. The GPU buffers live
// across frames, and only displayed frames or the requested PNG are read back.
fn render_frames(
    s: Settings,
    objects: &[Surface],
    live: bool,
    mut frame: impl FnMut(&[Sum], u64) -> Result<bool>,
) -> Result<()> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let params = DeviceBuffer::from_host(&stream, &[s])?;
    let geometry = DeviceBuffer::from_host(&stream, objects)?;
    let count = s.size * s.size;
    let mut out = DeviceBuffer::<Sum>::zeroed(&stream, count as usize)?;
    // SAFETY: this crate embeds the CUDA bundle compiled for kernels.
    let module = unsafe { kernels::load(&ctx)? };
    let launch = module.prepare_render(LaunchConfig1D::new(
        count.div_ceil(BLOCK_SIZE),
        BLOCK_SIZE,
        0,
    ))?;
    let mut host = vec![Sum::default(); count as usize];
    let mut start = 0u64;
    let target = u64::from(s.samples);
    loop {
        let mut end = start + 8;
        if start < target {
            end = end.min(target);
        }
        module.render(&stream, &launch, &params, &geometry, start, end, &mut out)?;
        start = end;
        if live || end == target {
            out.copy_to_host(&stream, &mut host)?;
            if !frame(&host, end)? || !live {
                break;
            }
        }
    }
    Ok(())
}

pub fn run(preview: bool, output: Option<&str>, spp: Option<u32>) -> Result<()> {
    let (mut s, geometry) = super::scene::load()?;
    if let Some(count) = spp {
        if !(1..=4096).contains(&count) {
            return Err("--spp must be in 1..=4096".into());
        }
        s.samples = count;
    }
    println!(
        "CUDA | cornellbox_guided.usda | {} x {} | {} spp | {} diffuse vertices | path guiding off",
        s.size, s.size, s.samples, s.depth
    );
    if preview {
        println!("Live render | D toggles direct lighting | Esc stops rendering");
    }
    let mut window = if preview {
        Some(crate::preview::CornellWindow::new(s.size)?)
    } else {
        None
    };
    render_frames(s, &geometry, preview, |pixels, samples| {
        let colors = |direct| pixels.iter().map(move |p| p.average(samples, direct));
        if samples == u64::from(s.samples) {
            if let Some(path) = output {
                crate::preview::save_cornell(colors(false), s.size, path)?;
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
        render_frames(s, objects, false, |sums, n| {
            pixels = sums
                .iter()
                .map(|p| Pixel {
                    beauty: p.average(n, false),
                    direct: p.average(n, true),
                })
                .collect();
            Ok(false)
        })?;
        Ok(pixels)
    }

    #[test]
    fn preview_continues_past_snapshot() -> Result<()> {
        let (mut s, objects) = super::super::scene::load()?;
        s.size = 16;
        s.samples = 11;
        let reference = render(s, &objects)?;
        let mut counts = Vec::new();
        render_frames(s, &objects, true, |pixels, n| {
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
    fn shadow_stops_at_light() {
        let blocker = Surface {
            a: Vec3::new(-1., -1., -2.),
            ab: Vec3::X * 3.,
            ac: Vec3::Y * 3.,
            radius: 0.,
            albedo: Vec3::ZERO,
        };
        let ray = Ray::new(Vec3::ZERO, -Vec3::Z, EPS, 2.);
        assert!(!occluded(ray, &[blocker]));
        assert!(!occluded(Ray { t_max: 1.9, ..ray }, &[blocker]));
        assert!(occluded(Ray { t_max: 2.1, ..ray }, &[blocker]));
    }

    #[test]
    fn shroud_blocks_direct_light_but_bounces_reach_the_floor() -> Result<()> {
        let (mut settings, geometry) = super::super::scene::load()?;
        settings.size = 32;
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
        open.drain(12..14);
        let unblocked = render(settings, &open)?;
        assert!(unblocked[30 * 32 + 16].direct.length_squared() > 0.);
        Ok(())
    }
}
