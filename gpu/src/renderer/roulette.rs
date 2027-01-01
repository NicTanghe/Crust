//! Russian roulette for RGB path continuations. Survival is conditional on
//! the already sampled path and completed camera samples only.
use super::{Vec3, transport::random};

pub(crate) const OFF: u32 = 0;
pub(crate) const THROUGHPUT: u32 = 1;
pub(crate) const VARIANCE: u32 = 2;
pub(crate) const DEFAULT_DEPTH: u32 = 8;

/// Only enable automatic roulette when the path budget extends beyond
/// the protected bounces. Explicit mode or depth overrides bypass this gate.
pub(crate) fn default_mode(max_depth: u32) -> u32 {
    if max_depth > DEFAULT_DEPTH {
        THROUGHPUT
    } else {
        OFF
    }
}

#[inline]
pub(super) fn survive(weight: &mut Vec3, scale: f32, seed: &mut u32) -> bool {
    // The largest component protects saturated paths. The floor bounds
    // amplification of very dim survivors, without clipping any contribution.
    // Keep paths carrying at least 1/8 of the initial throughput intact.
    // More aggressive termination was noisy in indirectly lit regions.
    let p = (weight.x.max(weight.y).max(weight.z) * scale * 8.).max(0.05);
    if p >= 1. {
        return true;
    }
    if random(seed) >= p {
        return false;
    }
    *weight = *weight * (1. / p);
    true
}

#[inline]
pub(super) fn transmitted_scale(scale: f32, eta: f32, cosine: f32) -> f32 {
    // Undo the temporary radiance-mode 1/eta² factor for survival only.
    if eta > 0. && cosine < 0. {
        scale * (eta * eta)
    } else {
        scale
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn automatic_roulette_starts_at_nine_bounces() {
        assert_eq!(DEFAULT_DEPTH, 8);
        for depth in 1..=32 {
            assert_eq!(
                default_mode(depth),
                if depth >= 9 { THROUGHPUT } else { OFF }
            );
        }
    }

    #[test]
    fn compensation_preserves_rgb_and_protects_transmission() {
        let mut seed = 42;
        for v in [0.002, 0.03, 0.09, 0.25] {
            let rgb = Vec3::new(v, v * 0.25, v * 0.75);
            let mut total = Vec3::ZERO;
            let mut kept = 0;
            for _ in 0..65536 {
                let mut w = rgb;
                if survive(&mut w, 1., &mut seed) {
                    total = total + w;
                    kept += 1;
                }
            }
            assert!((kept as f32 / 65536. - (8. * v).clamp(0.05, 1.)).abs() < 0.008);
            assert!((total * (1. / 65536.) - rgb).length() < 0.009);
        }
        let scale = transmitted_scale(1., 1.5, -1.);
        assert_eq!(scale, 2.25);
        assert_eq!(transmitted_scale(scale, 1.5, 1.), scale);
        assert!((transmitted_scale(scale, 1. / 1.5, -1.) - 1.).abs() < 1e-6);
        let mut w = Vec3::X * (0.125 / 2.25);
        let before = seed;
        assert!(survive(&mut w, scale, &mut seed));
        assert_eq!(before, seed);
    }

    #[test]
    fn variance_uses_completed_samples_and_bounds_survival() {
        let mut stats = crate::renderer::Stats::default();
        for _ in 0..7 {
            stats.record(0., 0., 0.);
        }
        assert_eq!(stats.survival_boost(), 1.);
        stats.record(1., 0., 0.);
        assert_eq!(stats.survival_boost(), 2.);
        for _ in 0..64 {
            stats.record(1., 0., 0.);
        }
        assert!((1.0..1.2).contains(&stats.survival_boost()));
    }

    #[test]
    fn cuda_roulette_white_furnace() -> crate::Result<()> {
        use crate::renderer::{BSDF, Builder, Material, Surface, material::MATTE, render_frames};
        let (mut s, _, _) =
            crate::scene::load(std::path::Path::new("../samples/cornellbox_guided.usda"))?;
        let white = Vec3::new(1., 1., 1.);
        let plane = Surface {
            a: Vec3::new(-4., -4., -2.),
            b: Vec3::new(4., -4., -2.),
            c: Vec3::new(0., 4., -2.),
            radius: 0.,
            material: Material {
                kind: MATTE,
                color: Vec3::new(0.0625, 0.03125, 0.015625),
                alpha: 0.,
                ior: 0.,
                f82: Vec3::ZERO,
                diffuse_roughness: 0.,
            },
        };
        s.width = 61;
        s.height = 59;
        s.samples = 32;
        s.depth = 1;
        s.eye = Vec3::ZERO;
        s.forward = -Vec3::Z;
        s.lower_left = -Vec3::Z;
        s.horizontal = Vec3::ZERO;
        s.vertical = Vec3::ZERO;
        s.near = 0.01;
        s.far = 20.;
        s.source.radius = -1.;
        s.sky_width = 1;
        s.sky_height = 1;
        s.sky_emission = white;
        s.sampling = BSDF;
        for (mode, depth, split) in [
            (OFF, 1, 1),
            (THROUGHPUT, 2, 1),
            (THROUGHPUT, 1, 1),
            (THROUGHPUT, 1, 4),
            (VARIANCE, 1, 4),
        ] {
            s.rr = mode;
            s.rr_depth = depth;
            s.split = split;
            render_frames(s, &[plane], &[white], Builder::Msah, false, |sums, n| {
                assert_eq!(n, 32);
                let mean = sums.iter().map(|p| p.r).sum::<f64>() / (sums.len() as f64 * n as f64);
                assert!(
                    (mean - 0.0625).abs() < 0.0015,
                    "mode {mode}, split {split}, mean {mean}"
                );
                assert!(
                    sums.iter()
                        .all(|p| p.r == p.dr && p.g == p.r * 0.5 && p.b == p.r * 0.25)
                );
                assert_eq!(sums.iter().any(|p| p.r != 2.), mode != OFF && depth == 1);
                Ok(false)
            })?;
        }
        Ok(())
    }
}
