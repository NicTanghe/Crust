//! A bounded, branch-major queue of diffuse continuations. Each camera
//! sample owns one slot in every plane. A stream boundary separates
//! production, tracing, and reduction, so no atomic updates are needed.
use super::{
    Vec3,
    transport::{Pixel, random_bits},
};

pub(crate) const MAX_SPLIT: u32 = 8;

#[repr(C)]
#[derive(Clone, Copy, cuda_core::DeviceCopy)]
pub(crate) struct Pending {
    pub origin: Vec3,
    // Zero marks an unused entry. A continuation always starts after a hit.
    pub depth: u32,
    pub direction: Vec3,
    pub seed: u32,
    pub weight: Vec3,
    pub diameter: f32,
    pub side: Vec3,
    // Negative when there was no competing direct light sample.
    pub density: f32,
    pub rr_scale: f32,
}

impl Pending {
    pub(super) const EMPTY: Self = Self {
        origin: Vec3::ZERO,
        depth: 0,
        direction: Vec3::ZERO,
        seed: 0,
        weight: Vec3::ZERO,
        diameter: 0.,
        side: Vec3::ZERO,
        density: -1.,
        rr_scale: 1.,
    };
}

const _: () = assert!(size_of::<Pending>() == 68);

#[derive(Clone, Copy)]
pub(super) struct Branches {
    slots: *mut Pending,
    stride: u32,
    pub count: u32,
}

impl Branches {
    pub const NONE: Self = Self {
        slots: core::ptr::null_mut(),
        stride: 0,
        count: 1,
    };

    /// SAFETY: for count > 1, the caller owns the entries at offsets
    /// j * stride from slots for every j in 0..count for this launch.
    #[inline]
    pub unsafe fn new(slots: *mut Pending, stride: u32, count: u32) -> Self {
        Self {
            slots,
            stride,
            count,
        }
    }

    #[inline]
    pub fn store(self, branch: u32, ray: Pending) {
        if self.count > 1 && branch < self.count {
            // SAFETY: new guarantees exclusive ownership of these slots.
            unsafe {
                *self.slots.add((branch * self.stride) as usize) = ray;
            }
        }
    }

    #[inline]
    pub fn clear(self) {
        if self.count > 1 {
            for j in 0..self.count {
                self.store(j, Pending::EMPTY);
            }
        }
    }
}

/// Cranley–Patterson rotation of a stratified two-dimensional point set.
/// The first coordinate selects the CLTC mixture component as well as
/// sampling its radius. Keep both coordinates uniform for every branch.
#[inline]
pub(super) fn rotated(u: f32, v: f32, j: u32, n: u32) -> (f32, f32) {
    let x = u + j as f32 / n as f32;
    let y = v + j as f32 * 0.61803399;
    (x - x.floor(), y - y.floor())
}

#[inline]
pub(super) fn branch_seed(base: u32, j: u32) -> u32 {
    let mut state = base.wrapping_add(j.wrapping_mul(0x9e3779b9));
    random_bits(&mut state)
}

pub(super) fn tile_size(pixels: u32, split: u32) -> u32 {
    if split == 1 {
        return pixels;
    }
    let bytes = (size_of::<Pending>() + size_of::<Pixel>()) * split as usize;
    pixels.min((64 * 1024 * 1024 / bytes) as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Result,
        renderer::{Builder, Material, Surface, material::MATTE, render_frames, transport::EPS},
    };

    #[test]
    fn rotations_and_queue_limits() {
        for n in 2..=MAX_SPLIT {
            let mut seeds = std::collections::HashSet::new();
            for j in 0..n {
                let (x, y) = rotated(0.99999, 0.93, j, n);
                assert!((0.0..1.).contains(&x) && (0.0..1.).contains(&y));
                assert!(seeds.insert(branch_seed(123, j)));
            }
            let size = tile_size(16_777_216, n);
            let per = n as usize * (size_of::<Pending>() + size_of::<Pixel>());
            assert!(size as usize * per <= 64 * 1024 * 1024);
            assert!((size as usize + 1) * per > 64 * 1024 * 1024);
        }
    }

    #[test]
    fn cuda_split_energy_and_direct_pass() -> Result<()> {
        let (mut s, _, sky) =
            crate::scene::load(std::path::Path::new("../samples/cornellbox_guided.usda"))?;
        s.width = 61;
        s.height = 57;
        s.samples = 24;
        s.depth = 1;
        s.eye = Vec3::ZERO;
        s.forward = -Vec3::Z;
        s.lower_left = -Vec3::Z;
        s.horizontal = Vec3::ZERO;
        s.vertical = Vec3::ZERO;
        s.near = 0.01;
        s.far = 20.;
        let white = Vec3::new(1., 1., 1.);
        s.source.emission = white;
        s.source.light = Vec3::new(0.6, 0., -1.2 + EPS);
        s.source.radius = 0.4;
        for r in [0., 1.] {
            let plane = Surface {
                a: Vec3::new(-4., -4., -2.),
                b: Vec3::new(4., -4., -2.),
                c: Vec3::new(0., 4., -2.),
                radius: 0.,
                material: Material {
                    kind: MATTE,
                    color: white,
                    alpha: 0.,
                    ior: 0.,
                    f82: Vec3::ZERO,
                    diffuse_roughness: r,
                },
            };
            let mut reference = 0.;
            for split in [1, 3, 8] {
                s.split = split;
                render_frames(s, &[plane], &sky, Builder::Msah, false, |sums, n| {
                    let mean =
                        sums.iter().map(|p| p.r).sum::<f64>() / (sums.len() as f64 * n as f64);
                    assert!(sums.iter().all(|p| p.dr == p.r));
                    if split == 1 {
                        reference = if r == 0. { 0.128 } else { mean };
                    }
                    assert!(
                        reference > 0.05 && (mean - reference).abs() < 0.004,
                        "{r} {split} {mean} {reference}"
                    );
                    Ok(false)
                })?;
            }
        }
        Ok(())
    }

    #[test]
    fn cuda_constant_and_general_kernels_agree() -> Result<()> {
        use crate::renderer::render_configured;
        let mut scene = crate::scene::load_full(
            std::path::Path::new("../samples/cornellbox_guided.usda"),
            128,
        )?;
        let mut s = scene.settings;
        s.width = 35;
        s.height = 21;
        s.samples = 11;
        for split in [1, 4] {
            s.split = split;
            let mut reference = Vec::new();
            // Reserve a graph slot to force the general path without changing materials.
            for peak in [1, 0] {
                scene.atlas.peak = peak;
                render_configured(
                    s,
                    &scene.objects,
                    &scene.sky,
                    &scene.atlas,
                    &scene.lights,
                    &scene.portals,
                    Builder::Msah,
                    false,
                    Default::default(),
                    &Default::default(),
                    |pixels, n, _, _| {
                        if peak == 1 {
                            reference.extend_from_slice(pixels);
                        } else {
                            for (i, (p, r)) in pixels.iter().zip(&reference).enumerate() {
                                for direct in [true, false] {
                                    let delta = p.average(n, direct) - r.average(n, direct);
                                    assert!(
                                        delta.length_squared() < 1e-8,
                                        "split {split} pixel {i}: {delta:?}"
                                    );
                                }
                            }
                        }
                        Ok(false)
                    },
                )?;
            }
        }
        Ok(())
    }

    #[test]
    fn cuda_split_queue_keeps_indirect_light_and_replays_preview() -> Result<()> {
        let (mut s, objects, sky) =
            crate::scene::load(std::path::Path::new("../samples/cornellbox_guided.usda"))?;
        s.width = 32;
        s.height = 32;
        s.samples = 11;
        s.split = 4;
        let mut reference = Vec::new();
        render_frames(s, &objects, &sky, Builder::Msah, false, |sums, n| {
            reference = sums.iter().map(|p| p.average(n, false)).collect();
            let floor = 30 * 32 + 16;
            assert_eq!(sums[floor].dr, 0.);
            assert!(sums[floor - 3..floor + 3].iter().any(|p| p.r > 0.));
            Ok(false)
        })?;
        render_frames(s, &objects, &sky, Builder::Msah, true, |sums, n| {
            if n == 11 {
                assert!(
                    sums.iter()
                        .zip(&reference)
                        .all(|(p, r)| p.average(n, false) == *r)
                );
            }
            Ok(n < 11)
        })
    }
}
