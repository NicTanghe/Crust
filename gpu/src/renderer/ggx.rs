//! Isotropic Smith–GGX reflection with separate Fresnel evaluation.
use crate::vec3::Vec3;

/// Dupuy & Benyoub's spherical cap, optionally tightened using
/// Tokuyoshi & Eto (2024), equations 6 and 10. Both directions point out.
#[inline]
fn facet(view: Vec3, n: Vec3, alpha: f32, bounded: bool, u: f32, v: f32) -> (Vec3, f32, f32) {
    let helper = if n.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
    let x = n.cross(helper).normalize();
    let y = n.cross(x);
    let vx = view.dot(x);
    let vy = view.dot(y);
    let vz = view.dot(n).max(0.).min(1.);
    let sin2 = vx * vx + vy * vy;
    let a2 = alpha * alpha;
    let t = (vz * vz + a2 * sin2).sqrt();
    if t == 0. {
        return (Vec3::ZERO, 0., 0.);
    }
    let k = if bounded {
        let s = 1. + sin2.sqrt();
        (1. - a2) * s * s / (s * s + a2 * vz * vz)
    } else {
        1.
    };

    let stretched = Vec3::new(alpha * vx, alpha * vy, vz) * (1. / t);
    let m = cap_normal(stretched, alpha, k, u, v);
    let h = (x * m.x + y * m.y + n * m.z).normalize();
    (h, t, k)
}

#[inline]
pub(super) fn reflection(
    view: Vec3,
    n: Vec3,
    alpha: f32,
    bounded: bool,
    u: f32,
    v: f32,
) -> (Vec3, f32, f32) {
    let (h, t, k) = facet(view, n, alpha, bounded, u, v);
    let out = (-view).reflect(h).normalize();
    let oz = out.dot(n);
    let weight = smith_weight(view.dot(n), oz, alpha, t, k);
    (out, weight, view.dot(h))
}

#[inline]
fn smith_weight(vz: f32, oz: f32, alpha: f32, t: f32, k: f32) -> f32 {
    let vz = vz.max(0.).min(1.);
    let oz = oz.min(1.);
    let a2 = alpha * alpha;
    if oz <= 0. || t == 0. {
        // Resampling these directions would bias the estimator.
        return 0.;
    }
    // Height-correlated Smith BRDF * cos / pdf. D cancels against
    // pdf = D(h) / (2 * (t + k * vz)), including the cap correction.
    let to = (oz * oz + a2 * (1. - oz * oz)).sqrt();
    oz * (t + k * vz) / (oz * t + vz * to)
}

/// Solid dielectric in air. The full cap must be sampled before Fresnel
/// selects a side. Radiance transport follows PBRT 4e, Dielectric BSDF.
#[inline]
pub(super) fn glass(view: Vec3, n: Vec3, alpha: f32, eta: f32, seed: &mut u32) -> (Vec3, f32) {
    use super::transport::random;
    if eta == 1. {
        return (-view, 1.);
    }
    let (h, t, _) = if alpha > 0. {
        facet(view, n, alpha, false, random(seed), random(seed))
    } else {
        (n, 1., 1.)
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
    let cosine = if reflect { out.dot(n) } else { -out.dot(n) };
    if cosine <= 0. {
        return (Vec3::ZERO, 0.);
    }
    // Fresnel cancels the branch probability. The transmission Jacobian
    // cancels in BSDF/pdf, leaving G2/G1 and the radiance IOR scaling.
    let g = if alpha > 0. {
        smith_weight(view.dot(n), cosine, alpha, t, 1.)
    } else {
        1.
    };
    (out, if reflect { g } else { g / (eta * eta) })
}

/// Sample the local halfway vector, before normalization. Use k=1 for
/// the full Dupuy–Benyoub distribution when sampling a glass interface.
/// The tighter cap only preserves support for opaque reflection.
#[inline]
fn cap_normal(i: Vec3, alpha: f32, k: f32, u: f32, v: f32) -> Vec3 {
    let z = (1. - v) - v * k * i.z;
    let r = (1. - z * z).max(0.).sqrt();
    let phi = std::f32::consts::TAU * u;
    Vec3::new(
        alpha * (i.x + r * phi.cos()),
        alpha * (i.y + r * phi.sin()),
        i.z + z,
    )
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
