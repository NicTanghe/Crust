use super::{Fog, Ray, Vec3, product, random};

#[repr(C)]
#[derive(Clone, Copy, cuda_core::DeviceCopy)]
pub(super) struct Grid {
    pub half: Vec3,
    pub pages_x: u32,
    pub pages_y: u32,
    pub stride: u32,
    pub majorant: f32,
    pub bounds: u32,
    pub hierarchy: u32,
}
const ONE: Vec3 = Vec3::new(1., 1., 1.);
impl Grid {
    pub const EMPTY: Self = Self {
        half: Vec3::ZERO,
        pages_x: 0,
        pages_y: 0,
        stride: 0,
        majorant: 0.,
        bounds: 0,
        hierarchy: 0,
    };

    #[inline]
    pub(super) fn pages_z(self) -> u32 {
        ((self.half.z * 2.) as u32 >> 3) + 1
    }

    #[inline]
    fn address(self, data: &[u32], x: u32, y: u32, z: u32) -> u32 {
        let page = (x >> 3) + self.pages_x * ((y >> 3) + self.pages_y * (z >> 3));
        let base = data[page as usize];
        if base == 0 {
            return 0;
        }
        base + self.stride * ((x & 7) + 8 * ((y & 7) + 8 * (z & 7)))
    }

    #[inline]
    fn lookup<const EMIT: bool>(self, data: &[u32], p: Vec3) -> (f32, Vec3) {
        let coord = product(p + ONE, self.half);
        let x = (coord.x as u32).min((self.half.x * 2.) as u32 - 1);
        let y = (coord.y as u32).min((self.half.y * 2.) as u32 - 1);
        let z = (coord.z as u32).min((self.half.z * 2.) as u32 - 1);
        let fx = (coord.x - x as f32).clamp(0., 1.);
        let fy = (coord.y - y as f32).clamp(0., 1.);
        let fz = (coord.z - z as f32).clamp(0., 1.);
        let mut d = 0.;
        let mut e = Vec3::ZERO;
        for i in 0..8 {
            let dx = i & 1;
            let dy = (i >> 1) & 1;
            let dz = i >> 2;
            let k = self.address(data, x + dx, y + dy, z + dz) as usize;
            if k == 0 {
                continue;
            }
            let w = (if dx == 0 { 1. - fx } else { fx })
                * (if dy == 0 { 1. - fy } else { fy })
                * (if dz == 0 { 1. - fz } else { fz });
            d += w * f32::from_bits(data[k]);
            if EMIT && self.stride == 4 {
                e = e + Vec3::new(
                    f32::from_bits(data[k + 1]),
                    f32::from_bits(data[k + 2]),
                    f32::from_bits(data[k + 3]),
                ) * w;
            }
        }
        (d, e)
    }
}

impl Fog {
    #[inline]
    pub(super) fn local(self, p: Vec3) -> Vec3 {
        let row = |i: usize| {
            let [x, y, z, w] = self.rows[i];
            Vec3::new(x, y, z).dot(p) + w
        };
        Vec3::new(row(0), row(1), row(2))
    }

    /// Poisson candidates in world distance. Ratio tracking on shadow rays,
    /// weighted delta tracking on path segments. Absorption remains in the
    /// null weight. Emission is estimated before choosing the event type.
    #[inline]
    pub(in crate::renderer) fn track<const SHADOW: bool>(
        self,
        data: &[u32],
        ray: Ray,
        weight: &mut Vec3,
        seed: &mut u32,
        emission: &mut Vec3,
    ) -> Option<f32> {
        let (a, b) = self.interval(ray);
        if b <= a {
            return None;
        }
        // An explicit feature fixes the algorithm at compile time. In the
        // normal build, zero bounds select the original global tracker.
        let mut walk = if cfg!(feature = "vdb-bricks")
            || (!cfg!(feature = "vdb-global") && self.grid.bounds != 0)
        {
            Some(super::dda::Walk::new(self, ray, a, b))
        } else {
            None
        };
        let global_inv = 1. / self.grid.majorant;
        let scatter = self.sigma_s.x.max(self.sigma_s.y).max(self.sigma_s.z);
        let mut distance = 0.;
        loop {
            let tau = -(1. - random(seed)).ln();
            let inv = if let Some(cursor) = &mut walk {
                match cursor.candidate(self.grid, data, &mut distance, tau) {
                    Some(inv) => inv,
                    None => return None,
                }
            } else {
                distance += tau * global_inv;
                if distance >= b - a {
                    return None;
                }
                global_inv
            };
            let t = a + distance;
            let p = self.local(ray.at(t));
            let (density, source) = if SHADOW {
                self.grid.lookup::<false>(data, p)
            } else {
                self.grid.lookup::<true>(data, p)
            };
            let f = density * inv;
            let mut null = ONE - self.sigma_t * f;
            null = Vec3::new(null.x.max(0.), null.y.max(0.), null.z.max(0.));
            if !SHADOW {
                *emission = *emission + product(*weight, source) * inv;
                // Keep both branches reachable for chromatic extinction,
                // even if one channel scatters at the majorant rate.
                let real = scatter * f;
                if real > 0. {
                    let residual = null.x.max(null.y).max(null.z);
                    let chance = real / (real + residual);
                    if random(seed) < chance {
                        *weight = product(*weight, self.sigma_s) * (f / chance);
                        return Some(t);
                    }
                    null = null * (1. / (1. - chance));
                }
            }
            *weight = product(*weight, null);
            if *weight == Vec3::ZERO {
                return None;
            }
        }
    }

    #[inline]
    pub fn shadow(self, data: &[u32], ray: Ray, mut value: Vec3, seed: &mut u32) -> Vec3 {
        if self.grid.stride == 0 {
            return self.attenuate(ray, value);
        }
        let mut unused = Vec3::ZERO;
        self.track::<true>(data, ray, &mut value, seed, &mut unused);
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Result, scene};
    use std::path::Path;

    #[test]
    fn cornell_vdb_fields_and_world_transforms_round_trip() -> Result<()> {
        for (name, count, fire) in [("smoke", 32523, false), ("explosion", 31142, true)] {
            let path = format!("../samples/vdb/cornellbox_{name}.usda");
            let scene = scene::load_full(Path::new(&path), 128)?;
            let fog = scene.settings.fog;
            assert_eq!(fog.grid.stride, if fire { 4 } else { 1 });
            assert_eq!(fog.g, 0.25);
            let mut active = 0;
            let mut hot = 0;
            // All authored VDB voxel centers in world space after USD translation.
            for z in 0..64 {
                for y in 0..64 {
                    for x in 0..64 {
                        let p = Vec3::new(x as f32 + 0.5, y as f32 + 0.5, z as f32 + 0.5)
                            * (1. / 16.)
                            - Vec3::new(2., 0., 2.);
                        let q = fog.local(p);
                        if q.x.abs() > 1. || q.y.abs() > 1. || q.z.abs() > 1. {
                            continue;
                        }
                        let (density, emission) = fog.grid.lookup::<true>(&scene.voxels, q);
                        if density > 0.00005 {
                            active += 1;
                        }
                        if emission.x > 0.0005 {
                            assert!(emission.x > emission.z);
                            hot += 1;
                        }
                    }
                }
            }
            assert_eq!(active, count);
            assert_eq!(hot, if fire { 22012 } else { 0 });
        }
        Ok(())
    }

    #[cfg(feature = "vdb-bricks")]
    #[test]
    fn brick_bounds_cover_the_full_trilinear_stencil() -> Result<()> {
        for name in ["smoke", "explosion"] {
            let path = format!("../samples/vdb/cornellbox_{name}.usda");
            let scene = scene::load_full(Path::new(&path), 128)?;
            let fog = scene.settings.fog;
            let grid = fog.grid;
            let data = &scene.voxels;
            let extinction = fog.sigma_t.x.max(fog.sigma_t.y).max(fog.sigma_t.z);
            let mut skipped = 0;
            let mut halo = 0;
            for page in 0..grid.bounds {
                let bound = f32::from_bits(data[(grid.bounds + page) as usize]).max(0.);
                if bound == 0. {
                    skipped += 1;
                }
                if bound > 0. && data[page as usize] == 0 {
                    halo += 1;
                }
                let x = 8 * (page % grid.pages_x);
                let y = 8 * ((page / grid.pages_x) % grid.pages_y);
                let z = 8 * (page / (grid.pages_x * grid.pages_y));
                for k in z..=(z + 8).min((grid.half.z * 2.) as u32) {
                    for j in y..=(y + 8).min((grid.half.y * 2.) as u32) {
                        for i in x..=(x + 8).min((grid.half.x * 2.) as u32) {
                            let idx = grid.address(data, i, j, k) as usize;
                            if idx == 0 {
                                continue;
                            }
                            assert!(bound >= extinction * f32::from_bits(data[idx]));
                            if grid.stride == 4 && data[idx + 1] != 0 {
                                assert_eq!(bound, grid.majorant);
                            }
                        }
                    }
                }
            }
            assert!(
                skipped > 0 && halo > 0,
                "{name}: {skipped} empty, {halo} halo"
            );
        }
        Ok(())
    }

    #[test]
    fn ratio_tracking_and_emission_match_a_constant_slab() {
        let fog = Fog {
            rows: [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]],
            sigma_s: Vec3::ZERO,
            sigma_t: ONE * 0.5,
            enabled: 1,
            g: 0.,
            grid: Grid {
                half: ONE * 3.5,
                pages_x: 1,
                pages_y: 1,
                stride: 4,
                majorant: 1.,
                bounds: 1,
                hierarchy: 0,
            },
        };
        let mut data = vec![2, 1f32.to_bits()];
        for _ in 0..512 {
            data.extend([1f32.to_bits(), 2f32.to_bits(), 0, 0]);
        }
        let ray = Ray::new(-Vec3::Z * 2., Vec3::Z, 0., 10.);
        let mut seed = 734;
        let mut sum = 0f64;
        let mut glow = 0f64;
        for _ in 0..50000 {
            sum += fog.shadow(&data, ray, ONE, &mut seed).x as f64;
            let mut e = Vec3::ZERO;
            let mut w = ONE;
            assert!(
                fog.track::<false>(&data, ray, &mut w, &mut seed, &mut e)
                    .is_none()
            );
            glow += e.x as f64;
            assert_eq!(e.y, 0.);
        }
        let tr = (-1f64).exp();
        assert!((sum / 50000. - tr).abs() < 0.006);
        assert!((glow / 50000. - 4. * (1. - tr)).abs() < 0.025);
    }

    #[test]
    fn trilinear_lookup_crosses_empty_bricks() {
        let grid = Grid {
            half: Vec3::new(7.5, 3.5, 3.5),
            pages_x: 2,
            pages_y: 1,
            stride: 1,
            majorant: 1.,
            bounds: 0,
            hierarchy: 0,
        };
        let mut data = vec![0, 2];
        data.resize(514, 1f32.to_bits());
        assert_eq!(grid.lookup::<false>(&data, Vec3::ZERO).0, 0.5);
        assert_eq!(grid.lookup::<false>(&data, -Vec3::X).0, 0.);
        assert_eq!(grid.lookup::<false>(&data, Vec3::X).0, 1.);
    }

    #[test]
    fn cuda_emissive_grid_needs_no_lights_or_surface_bvh() -> Result<()> {
        let scene = scene::load_full(Path::new("../samples/vdb/cornellbox_explosion.usda"), 128)?;
        let mut settings = scene.settings;
        settings.width = 31;
        settings.height = 31;
        settings.samples = 32;
        let mut image = Vec::new();
        crate::renderer::render_configured(
            &scene.voxels,
            settings,
            &[],
            &scene.sky,
            &scene.atlas,
            &[],
            &[],
            crate::renderer::Builder::Msah,
            false,
            Default::default(),
            &Default::default(),
            Default::default(),
            |pixels, n, _, _| {
                image.extend(pixels.iter().map(|p| p.average(n, false)));
                Ok(false)
            },
        )?;
        assert_eq!(image[0], Vec3::ZERO);
        let center = image[image.len() / 2];
        assert!(center.x > center.z && center.x > 0.);
        assert!(image.iter().all(|v| v.length_squared().is_finite()));
        Ok(())
    }
}
