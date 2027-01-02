//! Reflectance at a single interface. All angles use the facet normal.
use crate::vec3::Vec3;

/// OpenPBR F82-tint (Kutz et al., SIGGRAPH 2025 course notes, p. 37).
/// Precompute the RGB coefficient on upload. The correction peaks at cos=1/7.
pub(crate) fn coefficient(f0: Vec3, tint: Vec3) -> Vec3 {
    let mu = 1.0_f32 / 7.;
    let x = 1. - mu;
    let scale = 1. / (mu * x.powi(6));
    let channel = |base: f32, edge: f32| (base + (1. - base) * x.powi(5)) * (1. - edge) * scale;
    Vec3::new(
        channel(f0.x, tint.x),
        channel(f0.y, tint.y),
        channel(f0.z, tint.z),
    )
}

/// Hoffman–Lazányi correction with exponent six, evaluated per CUDA bounce.
#[inline]
pub(super) fn metal(f0: Vec3, a: Vec3, cosine: f32) -> Vec3 {
    let mu = cosine.max(0.).min(1.);
    let x = 1. - mu;
    let x2 = x * x;
    let x5 = x2 * x2 * x;
    let f = f0 + (Vec3::new(1., 1., 1.) - f0) * x5 - a * (mu * x5 * x);
    Vec3::new(
        f.x.max(0.).min(1.),
        f.y.max(0.).min(1.),
        f.z.max(0.).min(1.),
    )
}

/// Unpolarized Fresnel, where eta = transmitted IOR / incident IOR.
#[inline]
pub(super) fn dielectric(cosine: f32, eta: f32) -> f32 {
    interface(cosine, eta).0
}

/// Return reflectance and the transmitted cosine from the same Snell calculation.
#[inline]
pub(super) fn interface(cosine: f32, eta: f32) -> (f32, f32) {
    if eta == 1. {
        return (0., cosine);
    }
    let c = cosine.max(0.).min(1.);
    let sin2_t = (1. - c * c) / (eta * eta);
    if sin2_t >= 1. {
        return (1., 0.);
    }
    let t = (1. - sin2_t).sqrt();
    let parallel = (eta * c - t) / (eta * c + t);
    let perpendicular = (c - eta * t) / (c + eta * t);
    (
        0.5 * (parallel * parallel + perpendicular * perpendicular),
        t,
    )
}

/// Directional reflectance of the *whole* rough interface. Only the
/// remaining energy reaches the base. Using smooth Fresnel here would
/// send that energy to zero at grazing, even for an almost matte coat.
/// Fit to the compensated GGX integral in tools/fit_dielectric.py.
/// The specular lobe itself still uses exact Fresnel at the sampled facet.
#[inline]
pub(super) fn layer(cosine: f32, ior: f32, alpha: f32) -> f32 {
    if alpha <= 0. || ior <= 1. {
        return dielectric(cosine, ior);
    }
    let mu = cosine.clamp(0., 1.);
    let a = alpha.min(1.);
    let r = a.sqrt();
    let q = a / (a + mu);
    // Keep the fit parameters in range for very high IOR. Fresnel still
    // uses the actual IOR, including near index matching.
    let f = ((ior - 1.) / (ior + 1.)).min(3. / 7.);
    let shift = -0.13053061
        + q * (1.396624 + q * (-1.1992351 + q * 0.50620043))
        + r * (-0.39964991 + q * (1.9906854 - 1.5301204 * q) + r * (-1.3047047 + 1.0568504 * q))
        + f * (0.9973707 + 0.05296214 * q + 0.20727654 * r - 1.8828484 * f);
    let loss = 2.042576 - 1.7617342 * a - 0.7152969 * mu
        + f * (-4.3315504 + 6.4901765 * f)
        + q * (6.514255 - 4.3781576 * q);
    let effective = mu + a * shift / (r + 0.12489472);
    dielectric(effective, ior) / (1. + a * a * mu * loss.max(0.))
}

#[test]
fn interface_limits_and_oblique_incidence() {
    let f0 = Vec3::new(0.75, 0.5, 0.25);
    assert_eq!(metal(f0, Vec3::ZERO, 1.), f0);
    assert_eq!(metal(f0, Vec3::ZERO, 0.), Vec3::new(1., 1., 1.));
    assert_eq!(metal(f0, Vec3::ZERO, 0.5).y, 0.515625);
    assert!((dielectric(1., 1.5) - 0.04).abs() < 1e-6);
    assert!((dielectric(0.5, 1.5) - 0.08918671).abs() < 1e-6);
    assert_eq!(dielectric(0., 1.5), 1.);
    assert_eq!(dielectric(0., 1.), 0.);
    assert_eq!(dielectric(0.5, 1. / 1.5), 1.);
}

#[test]
fn layer_matches_integrated_ggx_reflection() {
    use super::{compensation, ggx};
    for mu in [0.01_f32, 0.12, 0.45, 1.] {
        let view = Vec3::new((1. - mu * mu).sqrt(), 0., mu);
        for eta in [1.1, 1.5, 2.2] {
            assert_eq!(layer(mu, eta, 0.), dielectric(mu, eta));
            for a in [0.025, 0.2, 0.81, 1.] {
                let mut sum = 0_f64;
                let loss = compensation::loss_ratio(a, mu);
                for i in 0..128 {
                    for j in 0..128 {
                        let (_, g, facet) = ggx::reflection(
                            view,
                            Vec3::Z,
                            a,
                            true,
                            (i as f32 + 0.5) / 128.,
                            (j as f32 + 0.5) / 128.,
                        );
                        sum += (g * compensation::scale(dielectric(facet, eta), loss)) as f64;
                    }
                }
                let integrated = (sum / 16384.) as f32;
                assert!(
                    (layer(mu, eta, a) - integrated).abs() < 0.02,
                    "mu={mu} eta={eta} alpha={a} integrated={integrated}"
                );
            }
        }
    }
}
