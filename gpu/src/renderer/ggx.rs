//! Correlated Smith GGX, shared by opaque and transmissive interfaces.
use crate::vec3::Vec3;

#[derive(Clone, Copy)]
pub(super) struct Frame {
    x: Vec3,
    y: Vec3,
    n: Vec3,
    ax: f32,
    ay: f32,
}

impl Frame {
    #[inline]
    pub(super) fn new(n: Vec3, tangent: Vec3, rotation: f32, ax: f32, ay: f32) -> Self {
        let t = tangent - n * tangent.dot(n);
        let t = if t.length_squared() > 1e-12 {
            t.normalize()
        } else {
            n.cross(if n.x.abs() < 0.9 { Vec3::X } else { Vec3::Y })
                .normalize()
        };
        let x = if rotation == 0. {
            t
        } else {
            t * rotation.cos() + n.cross(t) * rotation.sin()
        };
        let floor = if ax != ay { 1e-5 } else { 0. };
        Self {
            x,
            y: n.cross(x),
            n,
            ax: ax.max(floor),
            ay: ay.max(floor),
        }
    }

    #[inline]
    fn stretch(self, v: Vec3) -> Vec3 {
        Vec3::new(
            self.ax * v.dot(self.x),
            self.ay * v.dot(self.y),
            v.dot(self.n),
        )
    }

    /// Dupuy & Benyoub spherical cap, with Tokuyoshi & Eto equations
    /// 6–7 for opaque reflection. Both directions point away from the hit.
    #[inline]
    fn facet(self, view: Vec3, bounded: bool, u: f32, v: f32) -> (Vec3, f32, f32) {
        let incident = self.stretch(view);
        let len = incident.length();
        if len <= 0. {
            return (self.n, 0., 1.);
        }
        let i = incident * (1. / len);
        let k = self.bound(incident.z, bounded);
        let z = 1. - v - v * k * i.z;
        let r = (1. - z * z).max(0.).sqrt();
        let phi = core::f32::consts::TAU * u;
        let m = self.x * (self.ax * (i.x + r * phi.cos()))
            + self.y * (self.ay * (i.y + r * phi.sin()))
            + self.n * (i.z + z);
        (m.normalize(), len, k)
    }

    #[inline]
    fn bound(self, vz: f32, bounded: bool) -> f32 {
        if bounded {
            let a = self.ax.min(self.ay).min(1.);

            let s = 1. + (1. - vz * vz).max(0.).sqrt();
            (1. - a * a) * s * s / (s * s + a * a * vz * vz)
        } else {
            1.
        }
    }

    /// Directional VNDF density and Smith throughput for a specified light ray.
    /// Positive eta selects glass, including its stochastic Fresnel branch.
    #[inline]
    pub(super) fn evaluate(
        self,
        view: Vec3,
        out: Vec3,
        bounded: bool,
        eta: f32,
    ) -> (f32, f32, f32) {
        let vz = view.dot(self.n);
        let oz = out.dot(self.n);
        let transmit = oz < 0.;
        if vz <= 0. || oz == 0. || (transmit && eta <= 0.) {
            return (0., 0., 0.);
        }
        let sum = view + out * if transmit { eta } else { 1. };
        let len2 = sum.length_squared();
        if len2 <= 0. {
            return (0., 0., 0.);
        }
        let h = sum * (if sum.dot(self.n) < 0. { -1. } else { 1. } / len2.sqrt());
        let vh = view.dot(h);
        let oh = out.dot(h);
        if vh <= 0. || (if transmit { oh >= 0. } else { oh <= 0. }) {
            return (0., 0., 0.);
        }
        let m = Vec3::new(
            h.dot(self.x) / self.ax,
            h.dot(self.y) / self.ay,
            h.dot(self.n),
        );
        let q = m.length_squared();
        let d = 1. / (core::f32::consts::PI * self.ax * self.ay * q * q);
        let t = self.stretch(view).length();
        let k = self.bound(vz, bounded && eta == 0.);
        let g = self.smith(out, vz, oz.abs(), t, k);
        let f = if eta > 0. {
            super::fresnel::dielectric(vh, eta)
        } else {
            1.
        };
        let base = d / (t + k * vz);
        if transmit {
            // Half-vector Jacobian for refraction replaces 1/(4 |v.h|).
            (
                base * 2. * vh * (1. - f) * eta * eta * (-oh) / len2,
                g / (eta * eta),
                vh,
            )
        } else {
            (base * 0.5 * f, g, vh)
        }
    }

    /// D cancels against the VNDF density. The outgoing stretch must
    /// use both axes even for transmission through the back hemisphere.
    #[inline]
    fn smith(self, out: Vec3, vz: f32, oz: f32, t: f32, k: f32) -> f32 {
        if oz <= 0. || t == 0. {
            return 0.;
        }
        oz * (t + k * vz) / (oz * t + vz * self.stretch(out).length())
    }

    #[inline]
    pub(super) fn reflection(self, view: Vec3, bounded: bool, u: f32, v: f32) -> (Vec3, f32, f32) {
        let (h, t, k) = self.facet(view, bounded, u, v);
        let out = (-view).reflect(h).normalize();
        let weight = self.smith(out, view.dot(self.n), out.dot(self.n), t, k);
        (out, weight, view.dot(h))
    }

    #[inline]
    pub(super) fn loss(self, view: Vec3) -> f32 {
        let mu = view.dot(self.n).max(0.).min(1.);
        if self.ax == self.ay {
            return super::compensation::loss_ratio(self.ax, mu);
        }
        let a = self.ax.max(self.ay);
        let b = self.ax.min(self.ay) / a;
        let i = self.stretch(view);
        let xy = view.dot(self.x) * view.dot(self.x) + view.dot(self.y) * view.dot(self.y);
        let p = if xy > 1e-12 {
            ((i.x * i.x + i.y * i.y) / xy).sqrt() / a
        } else {
            1.
        };
        let q = mu / (mu + a * p.max(1e-8));
        let r = mu / (mu + a);
        super::anisotropic_fit::loss(
            2. * a - 1.,
            2. * b - 1.,
            2. * mu - 1.,
            2. * p - 1.,
            2. * q - 1.,
            2. * r - 1.,
        )
    }

    #[inline]
    #[cfg(test)]
    fn glass(self, view: Vec3, eta: f32, seed: &mut u32) -> (Vec3, f32) {
        self.glass_sample(view, eta, Default::default(), 0, seed)
    }
    #[inline]
    pub(super) fn glass_sample(
        self,
        view: Vec3,
        eta: f32,
        seq: super::sampler::Sequence,
        domain: u32,
        seed: &mut u32,
    ) -> (Vec3, f32) {
        use super::transport::random;
        if eta == 1. {
            return (-view, 1.);
        }
        let (h, t, _) = if self.ax > 0. {
            let (u, v) = seq.pair(domain, seed);
            self.facet(view, false, u, v)
        } else {
            (self.n, 1., 1.)
        };
        let c = view.dot(h).max(0.).min(1.);
        let (f, ct) = super::fresnel::interface(c, eta);
        let reflect = random(seed) < f;
        let out = if reflect {
            (-view).reflect(h)
        } else {
            (h * c - view) * (1. / eta) - h * ct
        }
        .normalize();
        let cosine = if reflect {
            out.dot(self.n)
        } else {
            -out.dot(self.n)
        };
        if cosine <= 0. {
            return (Vec3::ZERO, 0.);
        }
        let g = if self.ax > 0. {
            self.smith(out, view.dot(self.n), cosine, t, 1.)
        } else {
            1.
        };
        (out, if reflect { g } else { g / (eta * eta) })
    }
}
#[cfg(test)]
pub(super) fn reflection(
    view: Vec3,
    n: Vec3,
    alpha: f32,
    bounded: bool,
    u: f32,
    v: f32,
) -> (Vec3, f32, f32) {
    Frame::new(n, Vec3::ZERO, 0., alpha, alpha).reflection(view, bounded, u, v)
}
#[cfg(test)]
fn glass(view: Vec3, n: Vec3, alpha: f32, eta: f32, seed: &mut u32) -> (Vec3, f32) {
    Frame::new(n, Vec3::ZERO, 0., alpha, alpha).glass(view, eta, seed)
}
#[test]
fn cap_and_bounded_agree_at_oblique_angles() {
    for cosine in [0.01_f32, 0.4, 0.95, 1.0] {
        let view = Vec3::new((1. - cosine * cosine).sqrt(), 0., cosine);
        for alpha in [0.1, 0.64, 1.] {
            let integrate = |bounded| {
                let mut sum = 0_f64;
                let mut rejected = 0;
                for i in 0..128 {
                    for j in 0..128 {
                        let (out, w, facet_cos) = reflection(
                            view,
                            Vec3::Z,
                            alpha,
                            bounded,
                            (i as f32 + 0.5) / 128.,
                            (j as f32 + 0.5) / 128.,
                        );
                        assert!((0.0..=1.00001).contains(&w));
                        if w == 0. {
                            rejected += 1;
                        } else {
                            assert!((facet_cos - view.dot((view + out).normalize())).abs() < 1e-4);
                            assert!(out.z > 0. && (out.length_squared() - 1.).abs() < 1e-5);
                        }
                        sum += w as f64;
                    }
                }
                (sum / 16384., rejected)
            };
            let full = integrate(false);
            let tight = integrate(true);
            assert!((full.0 - tight.0).abs() < 0.002, "{full:?} {tight:?}");
            // At normal incidence the bound exactly excludes the lower hemisphere.
            if cosine == 1. {
                assert_eq!(tight.1, 0);
                if alpha == 1. {
                    assert_eq!(full.1, 8192);
                }
            }
        }
    }
}

#[test]
fn glass_snell_tir_and_rough_transmission() {
    let mut seed = 42;
    for eta in [1.333, 1.5] {
        let view = Vec3::new(0.6, 0., 0.8);
        let mut through = 0;
        for _ in 0..64 {
            let (out, w) = glass(view, Vec3::Z, 0., eta, &mut seed);
            if out.z < 0. {
                through += 1;
                assert!((out.x + 0.6 / eta).abs() < 1e-6);
                assert!((w * eta * eta - 1.).abs() < 1e-6);
            }
            let (tir, w) = glass(Vec3::new(0.8, 0., 0.6), Vec3::Z, 0., 1. / eta, &mut seed);
            assert!(tir.z > 0. && w == 1.);
        }
        assert!(through > 0);
        let mut transmitted = 0;
        let mut reflected = 0;
        for _ in 0..1024 {
            let (out, w) = glass(view, Vec3::Z, 0.3, eta, &mut seed);
            assert!((0.0..=1.00001).contains(&w));
            if w > 0. {
                assert!((out.length_squared() - 1.).abs() < 1e-5);
                if out.z < 0. {
                    transmitted += 1;
                } else {
                    reflected += 1;
                }
            }
        }
        assert!(transmitted > 0 && reflected > 0);
    }
}

#[test]
fn anisotropic_furnace_and_sampling_agreement() {
    for (ax, ay) in [(0.92, 0.12), (0.14, 0.76), (0.48, 0.04), (0.95, 0.7)] {
        for mu in [0.07_f32, 0.28, 0.76, 1.] {
            for angle in [0., 0.6, core::f32::consts::FRAC_PI_2] {
                let frame = Frame::new(Vec3::Z, Vec3::X, angle, ax, ay);
                let view = Vec3::new((1. - mu * mu).sqrt(), 0., mu);
                let energy = |bounded| {
                    let mut sum = 0_f64;
                    for i in 0..128 {
                        for j in 0..128 {
                            let (_, w, _) = frame.reflection(
                                view,
                                bounded,
                                (i as f32 + 0.5) / 128.,
                                (j as f32 + 0.5) / 128.,
                            );
                            sum += w as f64;
                        }
                    }
                    sum / 16384.
                };
                let e = energy(true);
                assert!((e - energy(false)).abs() < 0.004);
                let corrected = e * (1. + frame.loss(view) as f64);
                assert!(
                    (corrected - 1.).abs() < 0.03,
                    "{ax} {ay} {mu} {angle} {corrected}"
                );
            }
        }
    }
}

#[test]
fn rotated_glass_follows_authored_tangent() {
    let first = Frame::new(Vec3::Z, Vec3::X, 0., 0.36, 0.03);
    let rotated = Frame::new(Vec3::Z, Vec3::X, core::f32::consts::FRAC_PI_2, 0.36, 0.03);
    let mut seed = 123;
    let mut x = 0.;
    let mut y = 0.;
    for _ in 0..2048 {
        let mut copy = seed;
        let (a, w) = first.glass(Vec3::Z, 1.5, &mut seed);
        let (b, g) = rotated.glass(Vec3::Z, 1.5, &mut copy);
        assert!((w - g).abs() < 2e-5);
        assert!((Vec3::new(-a.y, a.x, a.z) - b).length() < 2e-5);
        if a.z < 0. {
            x += a.x * a.x;
            y += a.y * a.y;
        }
    }
    assert!(x > 10. * y);
}
