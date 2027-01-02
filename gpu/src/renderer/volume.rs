//! Homogeneous fog or a sparse OpenVDB medium. Ray parameters and extinction use world units.
mod auto;
mod dda;
mod import;
mod tracking;
use super::{
    bvh,
    transport::{around, product, random},
};
use crate::{ray::Ray, vec3::Vec3};
use auto::Tracker;
use tracking::Grid;

#[repr(C)]
#[derive(Clone, Copy, cuda_core::DeviceCopy)]
pub(crate) struct Fog {
    rows: [[f32; 4]; 3],
    sigma_s: Vec3,
    sigma_t: Vec3,
    pub g: f32,
    pub enabled: u32,
    grid: Grid,
}

impl Fog {
    pub(super) fn tracker(self) -> Option<&'static str> {
        if self.grid.stride == 0 {
            return None;
        }
        if self.grid.bounds != 0 {
            return Some(if self.grid.hierarchy != 0 {
                "hierarchy"
            } else {
                "brick"
            });
        }
        Some("global")
    }

    pub fn from_snapshot(source: Option<crust_core::snapshot::HomogeneousFog>) -> Self {
        if let Some(v) = source {
            let [x, y, z] = v.sigma_s;
            let [r, g, b] = v.sigma_t;
            Self {
                rows: v.rows,
                sigma_s: Vec3::new(x, y, z),
                sigma_t: Vec3::new(r, g, b),
                g: v.g,
                enabled: 1,
                grid: Grid::EMPTY,
            }
        } else {
            Self {
                rows: [[0.; 4]; 3],
                sigma_s: Vec3::ZERO,
                sigma_t: Vec3::ZERO,
                g: 0.,
                enabled: 0,
                grid: Grid::EMPTY,
            }
        }
    }

    #[inline]
    fn interval(self, ray: Ray) -> (f32, f32) {
        let (mut near, mut far) = (ray.t_min, ray.t_max);
        for i in 0..3 {
            let [x, y, z, w] = self.rows[i];
            let axis = Vec3::new(x, y, z);
            // Do not renormalize the transformed direction under nonuniform scale.
            bvh::slab(
                axis.dot(ray.origin) + w,
                bvh::inverse(axis.dot(ray.direction)),
                -1.,
                1.,
                &mut near,
                &mut far,
            );
        }
        (near, far)
    }

    #[inline]
    fn beer(self, d: f32) -> Vec3 {
        let t = self.sigma_t * -d;
        Vec3::new(t.x.exp(), t.y.exp(), t.z.exp())
    }

    #[inline]
    pub fn attenuate(self, ray: Ray, value: Vec3) -> Vec3 {
        if self.enabled == 0 {
            return value;
        }
        let (a, b) = self.interval(ray);
        if b > a {
            product(value, self.beer(b - a))
        } else {
            value
        }
    }

    /// Sample one RGB channel uniformly. Divide by the mixture density
    /// at a collision, or by its survival probability at the endpoint.
    #[inline]
    pub fn flight(self, ray: Ray, weight: &mut Vec3, seed: &mut u32) -> Option<f32> {
        let (a, b) = self.interval(ray);
        if b <= a {
            return None;
        }
        if self.sigma_s == Vec3::ZERO {
            *weight = product(*weight, self.beer(b - a));
            return None;
        }
        let channel = random(seed) * 3.;
        let t = self.sigma_t;
        let rate = if channel < 1. {
            t.x
        } else if channel < 2. {
            t.y
        } else {
            t.z
        };
        let d = if rate > 0. {
            -(1. - random(seed)).ln() / rate
        } else {
            f32::INFINITY
        };
        let collision = d < b - a;
        let tr = self.beer(d.min(b - a));
        let density = if collision {
            t.dot(tr)
        } else {
            tr.x + tr.y + tr.z
        };
        let numerator = if collision {
            product(tr, self.sigma_s)
        } else {
            tr
        };
        *weight = if density > 0. {
            product(*weight, numerator) * (3. / density)
        } else {
            Vec3::ZERO
        };
        if collision { Some(a + d) } else { None }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Phase {
    pub incoming: Vec3,
    pub g: f32,
}

impl Phase {
    #[inline]
    pub fn pdf(self, wi: Vec3) -> f32 {
        let g = self.g;
        let c = self.incoming.dot(wi).clamp(-1., 1.);
        let q = 1. + g * g - 2. * g * c;
        (1. - g * g) / (4. * std::f32::consts::PI * q * q.sqrt())
    }

    #[inline]
    pub fn sample(self, u: f32, v: f32) -> Vec3 {
        // HG inverse CDF with the common factor g cancelled, including g=0.
        let x = 2. * u - 1.;
        let g = self.g;
        let k = 1. + g * x;
        let c = (2. * x + g * (3. + x * x + g * (2. * x + g * (x * x - 1.)))) / (2. * k * k);
        around(self.incoming, c.clamp(-1., 1.), v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const WHITE: Vec3 = Vec3::new(1., 1., 1.);

    fn fog() -> Fog {
        Fog {
            rows: [[0., 0., 0.5, -1.], [0., 1., 0., 0.], [-1., 0., 0., 0.]],
            sigma_s: Vec3::new(0., 0.3, 1.),
            sigma_t: Vec3::new(0., 0.5, 1.),
            enabled: 1,
            grid: Grid::EMPTY,
            g: 0.,
        }
    }

    #[test]
    fn box_clips_world_distances_and_handles_parallel_rays() {
        let f = fog();
        let r = Ray::new(-Vec3::Z, Vec3::Z, 0., 10.);
        assert_eq!(f.interval(r), (1., 5.));
        assert_eq!(
            f.interval(Ray {
                t_min: 2.,
                t_max: 3.,
                ..r
            }),
            (2., 3.)
        );
        assert_eq!(
            f.interval(Ray {
                origin: Vec3::Z,
                ..r
            }),
            (0., 3.)
        );
        assert_eq!(
            f.attenuate(
                Ray {
                    origin: Vec3::X * 2.,
                    ..r
                },
                WHITE
            ),
            WHITE
        );
        assert_eq!(
            f.attenuate(r, WHITE),
            Vec3::new(1., (-2f32).exp(), (-4f32).exp())
        );
    }

    #[test]
    fn pure_absorption_is_deterministic() {
        let f = Fog {
            sigma_s: Vec3::ZERO,
            ..fog()
        };
        let r = Ray::new(Vec3::ZERO, Vec3::Z, 0., 2.);
        let mut seed = 42;
        let mut w = WHITE;
        assert_eq!(f.flight(r, &mut w, &mut seed), None);
        assert_eq!(seed, 42);
        assert_eq!(w, f.attenuate(r, WHITE));
    }

    #[test]
    fn rgb_flights_match_integrated_scattering_and_survival() {
        let f = fog();
        let r = Ray::new(Vec3::ZERO, Vec3::Z, 0., 2.);
        let mut seed = 7;
        let (mut scatter, mut survive) = (Vec3::ZERO, Vec3::ZERO);
        const N: usize = 100000;
        for _ in 0..N {
            let mut weight = WHITE;
            if let Some(t) = f.flight(r, &mut weight, &mut seed) {
                assert!((0.0..2.).contains(&t));
                scatter = scatter + weight;
            } else {
                survive = survive + weight;
            }
        }
        let tr = f.attenuate(r, WHITE);
        let expected = product(WHITE - tr, Vec3::new(0., 0.6, 1.));
        assert!((survive * (1. / N as f32) - tr).length() < 0.012);
        assert!((scatter * (1. / N as f32) - expected).length() < 0.012);
    }

    #[test]
    fn phase_integrates_to_one_and_samples_mean_cosine_g() {
        for g in [-0.8, 0., 0.3, 0.8] {
            let phase = Phase {
                incoming: Vec3::Z,
                g,
            };
            let (mut mean, mut mass) = (0., 0.);
            let n = 8192;
            for i in 0..n {
                let u = (i as f32 + 0.5) / n as f32;
                mean += phase.sample(u, 0.5).z;
                let c = 2. * u - 1.;
                mass += phase.pdf(around(Vec3::Z, c, 0.));
            }
            assert!((mean / n as f32 - g).abs() < 0.0001);
            assert!((mass * 4. * std::f32::consts::PI / n as f32 - 1.).abs() < 0.0001);
        }
    }

    #[test]
    fn usd_room_imports_as_four_world_units_of_fog() -> crate::Result<()> {
        let scene = crate::scene::load_full(std::path::Path::new("../samples/fog.usda"), 128)?;
        let f = scene.settings.fog;
        assert_eq!(f.enabled, 1);
        assert_eq!(f.g, 0.3);
        assert_eq!(
            f.interval(Ray::new(Vec3::new(0., 2., 8.5), -Vec3::Z, 0., 20.)),
            (6.5, 10.5)
        );
        assert!((f.sigma_t - Vec3::new(0.16, 0.165, 0.175)).length() < 1e-6);
        Ok(())
    }
}
