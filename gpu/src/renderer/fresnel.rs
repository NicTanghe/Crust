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

/// Exit attenuation for a Lambertian base under a dielectric interface.
#[inline]
pub(super) fn escape(cosine: f32, ior: f32) -> f32 {
    if ior == 0. {
        1.
    } else {
        1. - dielectric(cosine, ior)
    }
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
