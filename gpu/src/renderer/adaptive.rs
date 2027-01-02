//! Eight independent 2x2 image tiles per warp. Only tile IDs and votes cross the bus.
#[derive(Default)]
pub(crate) struct Options {
    pub enabled: bool,
    pub min: Option<u32>,
    pub threshold: Option<f32>,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Policy {
    pub min: u32,
    pub threshold: f32,
}

impl Options {
    pub fn resolve(self, scene: Policy) -> crate::Result<Policy> {
        if !self.enabled {
            return Ok(Policy::default());
        }
        let threshold = self.threshold.unwrap_or(scene.threshold);
        if !threshold.is_finite() || threshold < 0. {
            return Err("--threshold must be finite and nonnegative".into());
        }
        if self.min.is_some_and(|n| n < 2) {
            return Err("--min-spp must be at least 2".into());
        }
        Ok(Policy {
            min: self.min.unwrap_or(scene.min).max(2),
            threshold,
        })
    }
}

#[repr(C)]
#[derive(Default, Clone, Copy, cuda_core::DeviceCopy)]
pub(super) struct Stats {
    r: f64,
    g: f64,
    b: f64,
    rgb_m2: f64,
    luma_m2: f64,
    difference: f64,
    spp: u64,
}

#[inline]
fn luma(r: f64, g: f64, b: f64) -> f64 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

// Sobol pairs stratify the first coordinate, so a plain odd/even split
// can mistake a stable gradient for persistent noise. Flip the assignment
// independently for each pair, keeping the two groups balanced.
#[inline]
fn sign(pair: u32) -> f64 {
    if openqmc::pcg::hash(pair) >> 31 == 0 {
        1.
    } else {
        -1.
    }
}

impl Stats {
    // Bounded boost from the squared coefficient of variation. Use only
    // history from complete camera samples, including all split children.
    #[inline]
    pub(super) fn survival_boost(&self) -> f32 {
        if self.spp < 8 {
            return 1.;
        }
        let energy = self.r * self.r + self.g * self.g + self.b * self.b;
        if energy <= 0. {
            return 1.;
        }
        let relative = self.rgb_m2 / ((self.spp - 1) as f64 * energy);
        1. + relative.max(0.).min(1.) as f32
    }

    #[inline]
    pub fn record(&mut self, r: f64, g: f64, b: f64) {
        self.spp += 1;
        let inv = 1. / self.spp as f64;
        let dr = r - self.r;
        let dg = g - self.g;
        let db = b - self.b;
        self.r += dr * inv;
        self.g += dg * inv;
        self.b += db * inv;
        // Trace of the RGB covariance captures even isoluminant colour noise.
        self.rgb_m2 += dr * (r - self.r) + dg * (g - self.g) + db * (b - self.b);
        self.luma_m2 += luma(dr, dg, db) * luma(r - self.r, g - self.g, b - self.b);
        let y = luma(r, g, b);
        let signed = y * sign(((self.spp - 1) >> 1) as u32);
        self.difference += if self.spp & 1 == 1 { signed } else { -signed };
    }

    #[inline]
    pub fn stable(&self, threshold: f32) -> bool {
        let n = self.spp as f64;
        let k = threshold as f64 * threshold as f64 * n * (n - 1.);
        let y = luma(self.r, self.g, self.b);
        self.spp >= 2
            && self.luma_m2 <= k * y * y
            && self.rgb_m2 <= k * (self.r * self.r + self.g * self.g + self.b * self.b)
    }

    // Half the difference of the two balanced group means, relative to their
    // overall mean. Static texture and geometric edges cancel in expectation.
    #[inline]
    pub fn residual(&self) -> f32 {
        let y = luma(self.r, self.g, self.b);
        if y == 0. {
            return 0.;
        }
        let n = self.spp as f64;
        let odd = (self.spp & 1) as f64;
        ((self.difference - odd * sign((self.spp >> 1) as u32) * y) / ((n - odd / n) * y)) as f32
    }
}

// Adjacent independent residuals have twice the variance of one pixel.
// Veto differences beyond two standard errors of that difference.
#[inline]
pub(super) fn spatial_noise(a: f32, b: f32, threshold: f32) -> bool {
    (a - b) * (a - b) > 8. * threshold * threshold
}

pub(super) fn tile_count(w: u32, h: u32) -> u32 {
    w.div_ceil(2) * h.div_ceil(2)
}

pub(super) fn tile_id(i: u32, w: u32) -> usize {
    ((i / w / 2) * w.div_ceil(2) + (i % w) / 2) as usize
}

#[inline]
pub(super) fn pixel(job: u32, active: &[u32], w: u32, h: u32) -> u32 {
    let tile = active[(job / 4) as usize];
    let cols = w.div_ceil(2);
    let x = tile % cols * 2 + job % 2;
    let y = tile / cols * 2 + job % 4 / 2;
    if x < w && y < h { y * w + x } else { u32::MAX }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn welford_colour_and_spatial_noise() {
        let mut stats = Stats::default();
        for x in [-1., 0., 1.] {
            stats.record(1e9 + x, 1e9 + x, 1e9 + x);
        }
        assert_eq!((stats.r, stats.rgb_m2, stats.spp), (1e9, 6., 3));
        assert!(!stats.stable(1e-10));
        assert!(stats.stable(1e-9));
        let mut colour = Stats::default();
        colour.record(0.7152, 0., 0.);
        colour.record(0., 0.2126, 0.);
        assert!(colour.luma_m2.abs() < 1e-20 && !colour.stable(0.05));
        let mut edge = Stats::default();
        let mut grain = Stats::default();
        for i in 0..33 {
            edge.record(42., 42., 42.);
            let v = 1. + sign(i / 2) * if i % 2 == 0 { 0.2 } else { -0.2 };
            grain.record(v, v, v);
        }
        assert!(grain.stable(0.05));
        assert!(spatial_noise(edge.residual(), grain.residual(), 0.05));
        assert!(!spatial_noise(edge.residual(), 0., 0.05));
    }

    #[test]
    fn cuda_adaptive_compaction_preserves_camera_samples() -> crate::Result<()> {
        use crate::renderer::{Builder, render_configured};
        let scene =
            crate::scene::load_full(std::path::Path::new("../samples/rectlight.usda"), 128)?;
        let mut s = scene.settings;
        s.width = 35;
        s.height = 21;
        s.samples = 17;
        let policy = Policy {
            min: 5,
            threshold: 1e-6,
        };
        for (split, mode) in [
            (1, super::super::sampler::PCG),
            (4, super::super::sampler::SOBOL),
            (4, super::super::sampler::BLUE),
        ] {
            s.sampler = mode;
            s.split = split;
            let mut reference = Vec::new();
            render_configured(
                &scene.voxels,
                s,
                &scene.objects,
                &scene.sky,
                &scene.atlas,
                &scene.lights,
                &scene.portals,
                Builder::Msah,
                false,
                Policy::default(),
                &Default::default(),
                Default::default(),
                |pixels, _, _, _| {
                    reference.extend_from_slice(pixels);
                    Ok(false)
                },
            )?;
            let mut frames = vec![];
            render_configured(
                &scene.voxels,
                s,
                &scene.objects,
                &scene.sky,
                &scene.atlas,
                &scene.lights,
                &scene.portals,
                Builder::Msah,
                true,
                policy,
                &Default::default(),
                Default::default(),
                |pixels, n, counts, done| {
                    frames.push(n);
                    assert!(!done);
                    if n == 17 {
                        assert!(counts.contains(&13) && counts.contains(&17));
                        for (i, p) in pixels.iter().enumerate() {
                            let spp = counts[tile_id(i as u32, s.width)];
                            if spp == n {
                                for direct in [true, false] {
                                    let diff =
                                        p.average(n, direct) - reference[i].average(n, direct);
                                    assert!(
                                        diff.length_squared() < 1e-8,
                                        "pixel {i}, split {split}"
                                    );
                                }
                            }
                        }
                    }
                    Ok(n < 17)
                },
            )?;
            assert_eq!(frames, [5, 13, 17]);
        }
        // A single valid lane and 31 padding lanes. Every ray misses.
        s.width = 1;
        s.height = 1;
        s.far = 0.01;
        render_configured(
            &scene.voxels,
            s,
            &scene.objects,
            &scene.sky,
            &scene.atlas,
            &scene.lights,
            &scene.portals,
            Builder::Msah,
            false,
            policy,
            &Default::default(),
            Default::default(),
            |_, n, counts, done| {
                assert!(done);
                assert_eq!(n, 13);
                assert_eq!(counts, [13]);
                Ok(false)
            },
        )
    }
}
