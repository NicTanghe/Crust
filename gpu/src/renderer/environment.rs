//! Importance sampling for lat-long domes. One alias entry per texel,
//! built once on the host. Densities below are per steradian.
use super::{
    Lights, Ray, Settings, Vec3,
    transport::{EPS, product, random, random_bits},
};
use core::f32::consts::{PI, TAU};

#[repr(C)]
#[derive(Clone, Copy, cuda_core::DeviceCopy)]
pub(crate) struct Alias {
    threshold: f32,
    other: u32,
}

#[derive(Clone, Copy)]
pub(super) struct Sky<'a> {
    pub pixels: &'a [Vec3],
    pub table: &'a [Alias],
}

#[inline]
fn luminance(rgb: Vec3) -> f32 {
    rgb.dot(Vec3::new(0.2126, 0.7152, 0.0722)).max(0.)
}

/// Walker–Vose table with exact texel solid angles, including polar rows.
pub(super) fn build(s: &mut Settings, pixels: &[Vec3]) -> crate::Result<Vec<Alias>> {
    s.sky_pdf_scale = 0.;
    let w = s.sky_width as usize;
    let h = s.sky_height as usize;
    if w == 0 || w * h == 1 || s.sampling == super::BSDF {
        return Ok(Vec::new());
    }
    if w * h != pixels.len() || pixels.len() > u32::MAX as usize {
        return Err("Invalid dome dimensions".into());
    }
    let mut weights = Vec::with_capacity(pixels.len());
    let mut total = 0.;
    let step = core::f64::consts::PI / h as f64;
    for (y, row) in pixels.chunks_exact(w).enumerate() {
        let area = core::f64::consts::TAU / w as f64
            * ((y as f64 * step).cos() - ((y + 1) as f64 * step).cos());
        for &pixel in row {
            let weight = luminance(product(s.sky_emission, pixel)) as f64 * area;
            weights.push(weight);
            total += weight;
        }
    }
    if total == 0. {
        return Ok(Vec::new());
    }
    let scale = (1. / total) as f32;
    if !scale.is_finite() || scale <= 0. {
        return Ok(Vec::new());
    }
    s.sky_pdf_scale = scale;
    let count = pixels.len();
    let mut table = vec![
        Alias {
            threshold: 1.,
            other: 0
        };
        count
    ];
    let mut small = Vec::new();
    let mut large = Vec::new();
    for (i, p) in weights.iter_mut().enumerate() {
        *p *= count as f64 / total;
        if *p < 1. {
            small.push(i as u32)
        } else {
            large.push(i as u32)
        }
    }
    while !small.is_empty() && !large.is_empty() {
        let i = small.pop().unwrap() as usize;
        let j = large.pop().unwrap();
        table[i] = Alias {
            threshold: weights[i] as f32,
            other: j,
        };
        weights[j as usize] -= 1. - weights[i];
        if weights[j as usize] < 1. {
            small.push(j)
        } else {
            large.push(j)
        }
    }
    Ok(table)
}

impl Sky<'_> {
    #[inline]
    pub fn radiance(self, s: Settings, direction: Vec3) -> Vec3 {
        let m = s.world_to_light;
        let d = m[0] * direction.x + m[1] * direction.y + m[2] * direction.z;
        let u = 0.5 - d.x.atan2(d.z) / TAU;
        let v = (d.x * d.x + d.z * d.z).sqrt().atan2(d.y) / PI;
        let x = if u >= 1. {
            0
        } else {
            ((u * s.sky_width as f32) as u32).min(s.sky_width - 1)
        };
        let y = ((v * s.sky_height as f32) as u32).min(s.sky_height - 1);
        product(
            s.sky_emission,
            self.pixels[y as usize * s.sky_width as usize + x as usize],
        )
    }

    #[inline]
    #[cfg(test)]
    fn sample_map(self, s: Settings, seed: &mut u32) -> Vec3 {
        self.map_direction(s, Default::default(), 0, seed)
    }

    #[inline]
    fn map_direction(
        self,
        s: Settings,
        seq: super::sampler::Sequence,
        domain: u32,
        seed: &mut u32,
    ) -> Vec3 {
        // Multiply-high avoids losing cells on maps larger than 2^24 pixels.
        let bin = ((random_bits(seed) as u64 * self.table.len() as u64) >> 32) as u32;
        let entry = self.table[bin as usize];
        let id = if random(seed) < entry.threshold {
            bin
        } else {
            entry.other
        };
        let row = id / s.sky_width;
        let col = id % s.sky_width;
        let (u, v) = seq.pair(domain, seed);
        let phi = TAU * (0.5 - (col as f32 + u) / s.sky_width as f32);
        // Interpolate 1-cos(theta) from the nearer pole to keep subpixel
        // variation in the first and last rows of high-resolution maps.
        let south = row >= s.sky_height.div_ceil(2);
        let y = if south { s.sky_height - 1 - row } else { row };
        let step = 0.5 * PI / s.sky_height as f32;
        let a = (y as f32 * step).sin();
        let b = ((y + 1) as f32 * step).sin();
        let z = 2. * (a * a + v * (b * b - a * a));
        let r = (z * (2. - z)).max(0.).sqrt();
        let d = Vec3::new(
            r * phi.sin(),
            if south { z - 1. } else { 1. - z },
            r * phi.cos(),
        );
        let m = s.world_to_light;
        Vec3::new(d.dot(m[0]), d.dot(m[1]), d.dot(m[2])).normalize()
    }

    /// Small, distant windows benefit from focused sampling. As they fill
    /// the receiving hemisphere the map can target bright texels directly.
    /// The projected area is a proposal heuristic, never a visibility test.
    #[inline]
    pub(super) fn map_probability(self, lights: Lights, p: Vec3, side: Vec3) -> f32 {
        if self.table.is_empty() {
            return 0.;
        }
        if lights.portals.is_empty() {
            return 1.;
        }
        let mut fraction = 0.;
        let mut reachable = false;
        for portal in lights.portals {
            let delta = portal.p + (portal.u + portal.v) * 0.5 - p;
            let extent = 0.5 * (side.dot(portal.u).abs() + side.dot(portal.v).abs());
            if side != Vec3::ZERO && delta.dot(side) + extent <= 0. {
                continue;
            }
            reachable = true;
            let d2 = delta.length_squared().max(EPS * EPS);
            let area = portal.u.cross(portal.v).dot(delta).abs() / d2.sqrt();
            fraction += area / (PI * d2 + area);
        }
        if !reachable {
            1.
        } else {
            0.2 + 0.6 * fraction.min(1.)
        }
    }

    #[inline]
    pub fn sample(
        self,
        s: Settings,
        lights: Lights,
        p: Vec3,
        q: f32,
        seq: super::sampler::Sequence,
        domain: u32,
        seed: &mut u32,
    ) -> Vec3 {
        if !self.table.is_empty() && (lights.portals.is_empty() || random(seed) < q) {
            return self.map_direction(s, seq, domain, seed);
        }
        let index =
            ((random(seed) * lights.portals.len() as f32) as usize).min(lights.portals.len() - 1);
        let portal = lights.portals[index];
        let (u, v) = seq.pair(domain, seed);
        let delta = portal.p + portal.u * u + portal.v * v - p;
        if delta.length_squared() <= EPS * EPS {
            return Vec3::ZERO;
        }
        delta.normalize()
    }

    /// The same mixture competes with BSDF samples on escaped paths.
    #[inline]
    pub fn pdf(self, s: Settings, lights: Lights, ray: Ray, q: f32, radiance: Vec3) -> f32 {
        let map = luminance(radiance) * s.sky_pdf_scale;
        if lights.portals.is_empty() {
            return map;
        }
        let portal = lights.portal_pdf(ray);
        if self.table.is_empty() {
            portal
        } else {
            q * map + (1. - q) * portal
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Result,
        renderer::{
            BSDF, Builder, LIGHT, MIS, Material, Surface, material::MATTE, mtlx::Atlas, render_lit,
        },
    };
    const WHITE: Vec3 = Vec3::new(1., 1., 1.);

    #[test]
    fn linked_portal_resolves_parent_and_local_transforms() -> Result<()> {
        let scene =
            crate::scene::load_full(std::path::Path::new("../samples/cornellbox_portal.usda"), 2)?;
        assert_eq!(scene.portals.len(), 1);
        assert!(scene.lights.is_empty());
        let w = scene.portals[0];
        assert_eq!(w.p, Vec3::new(-2., 0., 2.));
        assert_eq!(w.u, Vec3::X * 4.);
        assert_eq!(w.v, Vec3::Y * 4.);
        Ok(())
    }

    #[test]
    fn rotated_hdr_texel_and_polar_density() -> Result<()> {
        let mut s = crate::scene::load_full(std::path::Path::new("../samples/cornellbox.usda"), 2)?
            .settings;
        s.sky_width = 32;
        s.sky_height = 16;
        s.sky_emission = WHITE;
        s.world_to_light = [-Vec3::Z, Vec3::Y, Vec3::X];
        let mut pixels = vec![Vec3::ZERO; 512];
        assert!(build(&mut s, &pixels)?.is_empty());
        pixels[8 * 32 + 8] = WHITE * 5000.;
        let table = build(&mut s, &pixels)?;
        let sky = Sky {
            pixels: &pixels,
            table: &table,
        };
        let mut seed = 42;
        for _ in 0..4096 {
            let wi = sky.sample_map(s, &mut seed);
            assert!(wi.z > 0.95 && wi.y <= 0.);
            assert_eq!(sky.radiance(s, wi), WHITE * 5000.);
        }
        pixels.fill(WHITE);
        let table = build(&mut s, &pixels)?;
        let sky = Sky {
            pixels: &pixels,
            table: &table,
        };
        assert!((s.sky_pdf_scale - 1. / (4. * PI)).abs() < 1e-6);
        let mut polar = 0;
        for _ in 0..100_000 {
            if sky.sample_map(s, &mut seed).y.abs() > 0.9 {
                polar += 1;
            }
        }
        assert!((polar as f32 / 100_000. - 0.1).abs() < 0.004);
        Ok(())
    }

    #[test]
    fn mixture_tracks_apparent_window_size_and_side() {
        let table = [Alias {
            other: 0,
            threshold: 1.,
        }];
        let sky = Sky {
            pixels: &[WHITE],
            table: &table,
        };
        let portals = ["-1,-1,0,2,0,0,0,2,0".parse().unwrap()];
        let lights = Lights {
            areas: &[],
            nodes: &[],
            portals: &portals,
        };
        let near = sky.map_probability(lights, -Vec3::Z * 0.1, Vec3::Z);
        let far = sky.map_probability(lights, -Vec3::Z * 10., Vec3::Z);
        assert!(near > 0.7 && far < 0.3);
        assert_eq!(sky.map_probability(lights, -Vec3::Z, -Vec3::Z), 1.);
    }

    #[test]
    fn cuda_hdri_and_portals_preserve_radiance() -> Result<()> {
        let scene =
            crate::scene::load_full(std::path::Path::new("../samples/cornellbox_portal.usda"), 2)?;
        let mut s = scene.settings;
        s.width = 64;
        s.height = 64;
        s.samples = 64;
        s.depth = 1;
        s.eye = Vec3::ZERO;
        s.forward = -Vec3::Z;
        s.lower_left = -Vec3::Z;
        s.horizontal = Vec3::ZERO;
        s.vertical = Vec3::ZERO;
        s.near = 0.01;
        s.far = 20.;
        s.sky_width = 8;
        s.sky_height = 4;
        s.sky_emission = WHITE;
        s.world_to_light = [-Vec3::Z, Vec3::Y, Vec3::X];
        let plane = Surface {
            a: Vec3::new(-4., -4., -2.),
            b: Vec3::new(4., -4., -2.),
            c: Vec3::new(0., 4., -2.),
            radius: 0.,
            material: Material {
                kind: MATTE,
                color: WHITE,
                alpha: 0.,
                ior: 0.,
                f82: Vec3::ZERO,
                diffuse_roughness: 0.,
            },
        };
        // In this rotation the first four columns face the plane. The bright
        // back hemisphere must make no contribution to its unit Lambertian BRDF.
        let pixels: Vec<_> = (0..32)
            .map(|i| if i % 8 < 4 { WHITE } else { WHITE * 4. })
            .collect();
        for mode in [MIS, LIGHT, BSDF] {
            s.sampling = mode;
            for windows in [&[][..], scene.portals.as_slice()] {
                render_lit(
                    s,
                    &[plane],
                    &pixels,
                    &Atlas::default(),
                    &[],
                    windows,
                    Builder::Msah,
                    false,
                    |sums, n| {
                        let mean =
                            sums.iter().map(|p| p.dr).sum::<f64>() / (sums.len() as f64 * n as f64);
                        assert!(
                            (mean - 1.).abs() < 0.025,
                            "{mode}, windows {}: {mean}",
                            windows.len()
                        );
                        Ok(false)
                    },
                )?;
            }
        }
        Ok(())
    }
}
