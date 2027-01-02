//! A bounded, branch-major queue of diffuse continuations. Each camera
//! sample owns one slot in every plane. A stream boundary separates
//! production, tracing, and reduction, so no atomic updates are needed.
use super::{
    Vec3,
    transport::{Pixel, random_bits},
};

pub(crate) const MAX_SPLIT: u32 = 8;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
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

// Each field occupies a contiguous plane, indexed by branch * pixels + lane.
// Use the current tile's live extent as pitch, including a short final tile.
// Integer fields are stored directly and floats retain their exact bits.
pub(super) const PLANES: usize = 17;
const _: () = assert!(size_of::<Pending>() == PLANES * size_of::<u32>());

impl Pending {
    /// SAFETY: queue contains PLANES initialized planes of pitch words,
    /// slot < pitch, and the producer has finished writing this tile.
    #[inline(always)]
    pub unsafe fn load(queue: *const u32, pitch: u32, slot: u32) -> Self {
        // SAFETY: each field below lies in 0..PLANES.
        let read = |field: u32| unsafe { *queue.add((field * pitch + slot) as usize) };
        let depth = read(0);
        if depth == 0 {
            return Self::EMPTY;
        }
        let float = |field| f32::from_bits(read(field));
        let vector = |field: u32| Vec3::new(float(field), float(field + 1), float(field + 2));
        Self {
            depth,
            origin: vector(1),
            direction: vector(4),
            side: vector(7),
            diameter: float(10),
            weight: vector(11),
            rr_scale: float(14),
            seed: read(15),
            density: float(16),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Branches {
    slots: *mut u32,
    stride: u32,
    pub count: u32,
}

impl Branches {
    pub const NONE: Self = Self {
        slots: core::ptr::null_mut(),
        stride: 0,
        count: 1,
    };

    /// SAFETY: for count > 1, slots points to this lane in the first
    /// plane. The caller owns its column in every branch and field.
    #[inline]
    pub unsafe fn new(slots: *mut u32, stride: u32, count: u32) -> Self {
        Self {
            slots,
            stride,
            count,
        }
    }

    #[inline(always)]
    pub fn store(self, branch: u32, ray: Pending) {
        if self.count > 1 && branch < self.count {
            let pitch = self.stride * self.count;
            let slot = branch * self.stride;
            // SAFETY: new guarantees exclusive access to this lane in all planes.
            let write = |field: u32, value| unsafe {
                *self.slots.add((field * pitch + slot) as usize) = value;
            };
            let vector = |field: u32, v: Vec3| {
                write(field, v.x.to_bits());
                write(field + 1, v.y.to_bits());
                write(field + 2, v.z.to_bits());
            };
            write(0, ray.depth);
            vector(1, ray.origin);
            vector(4, ray.direction);
            vector(7, ray.side);
            write(10, ray.diameter.to_bits());
            vector(11, ray.weight);
            write(14, ray.rr_scale.to_bits());
            write(15, ray.seed);
            write(16, ray.density.to_bits());
        }
    }

    #[inline]
    pub fn clear(self) {
        if self.count > 1 {
            for j in 0..self.count {
                // SAFETY: depth is the first plane. A zero invalidates
                // the entire entry even when other fields hold old data.
                unsafe { *self.slots.add((j * self.stride) as usize) = 0 };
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
    fn queue_planes_round_trip_and_clear_reused_tiles() {
        let mut words = vec![u32::MAX; PLANES * 35 * MAX_SPLIT as usize];
        for (pixels, count) in [(35, MAX_SPLIT), (13, 3), (1, 2)] {
            let pitch = pixels * count;
            let make = |slot: u32| Pending {
                depth: slot + 1,
                origin: Vec3::new(slot as f32, -1., 2.),
                direction: Vec3::new(3., 4., 5.),
                side: Vec3::new(6., 7., 8.),
                diameter: 9.,
                weight: Vec3::new(10., 11., 12.),
                rr_scale: 13.,
                seed: u32::MAX - slot,
                density: -1.,
            };
            for i in 0..pixels {
                // SAFETY: words covers every plane and each lane owns its column.
                let branches =
                    unsafe { Branches::new(words.as_mut_ptr().add(i as usize), pixels, count) };
                for j in 0..count {
                    branches.store(j, make(j * pixels + i));
                }
            }
            for slot in 0..pitch {
                // SAFETY: all slots were written above.
                let ray = unsafe { Pending::load(words.as_ptr(), pitch, slot) };
                assert_eq!(ray, make(slot));
                assert_eq!(words[slot as usize], slot + 1);
            }
            // SAFETY: invalidate the first pixel of every branch in the tile.
            unsafe { Branches::new(words.as_mut_ptr(), pixels, count) }.clear();
            for slot in 0..pitch {
                // SAFETY: all slots are initialized, including invalidated ones.
                let ray = unsafe { Pending::load(words.as_ptr(), pitch, slot) };
                assert_eq!(
                    ray,
                    if slot % pixels == 0 {
                        Pending::EMPTY
                    } else {
                        make(slot)
                    }
                );
            }
        }
        Branches::NONE.clear();
    }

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
        compare_transport_kernels("cornellbox_guided", 0)
    }

    #[test]
    fn cuda_compact_materialx_and_general_kernels_agree() -> Result<()> {
        compare_transport_kernels("materialx_filter", 2)?;
        compare_transport_kernels("materialx_dynamic", crate::renderer::mtlx::COMPACT as u32)
    }

    fn compare_transport_kernels(name: &str, peak: u32) -> Result<()> {
        use crate::renderer::{
            mtlx, render_configured,
            tuning::{Mode, Request},
        };
        let path = format!("../samples/{name}.usda");
        let mut scene = crate::scene::load_full(std::path::Path::new(&path), 128)?;
        assert_eq!(scene.atlas.peak, peak);
        assert_eq!(scene.settings.cutouts, 0);
        assert!(scene.lights.iter().all(|l| l.kind == 0));
        assert_eq!(scene.atlas.charts.is_empty(), peak == 0);
        let mut s = scene.settings;
        s.width = 35;
        s.height = 21;
        s.samples = 11;
        for split in [1, 4] {
            s.split = split;
            let mut reference = Vec::new();
            // Inflate only the reported peak to force the same graph through render.
            let cases = [
                (true, Mode::Auto),
                (false, Mode::Auto),
                (false, Mode::Default),
                (false, Mode::TwoBlocks),
            ];
            for &(general, mode) in &cases[..if peak == 0 { 2 } else { 4 }] {
                scene.atlas.peak = if general {
                    mtlx::COMPACT as u32 + 1
                } else {
                    peak
                };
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
                    Default::default(),
                    &Default::default(),
                    Request { scene: None, mode },
                    |pixels, n, _, _| {
                        if general {
                            reference.extend_from_slice(pixels);
                        } else {
                            for (i, (p, r)) in pixels.iter().zip(&reference).enumerate() {
                                for direct in [true, false] {
                                    let delta = p.average(n, direct) - r.average(n, direct);
                                    assert!(
                                        delta.length_squared() < 1e-8,
                                        "{name} split {split} pixel {i}: {delta:?}"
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
