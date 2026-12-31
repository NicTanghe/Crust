//! Portsmouth, Kutz & Hill, EON (arXiv:2410.18026).
//! Directions point away from the hit. BRDF values are scaled by pi.
use crate::vec3::Vec3;
use core::f32::consts::{PI, TAU};

const A: f32 = 0.5 - 2. / (3. * PI);
const B: f32 = 2. / 3. - 28. / (15. * PI);

/// Exact Fujii directional integral. Factoring out r/(1+A*r) avoids
/// cancellation in the missing-energy ratio near the Lambertian limit.
#[inline]
fn deficit(mu: f32) -> f32 {
    let s = (1. - mu * mu).max(0.).sqrt();
    let g = s * (mu.acos() - s * mu + (2. / 3.) * (mu * (1. + s + s * s) / (1. + s) - 1.));
    (A - g / PI).max(0.)
}

#[inline]
fn channel(rho: f32, ss: f32, ms: f32, avg: f32) -> f32 {
    let c = rho.max(0.).min(1.);
    c * ss + c * c * avg * ms / (1. - c * (1. - avg))
}

/// pi times the complete BRDF for direct lighting and path continuation.
#[inline]
pub(super) fn evaluate(color: Vec3, r: f32, view: Vec3, n: Vec3, light: Vec3) -> Vec3 {
    if r == 0. {
        return color;
    }
    let v = view.dot(n).max(0.).min(1.);
    let l = light.dot(n).max(0.).min(1.);
    let s = view.dot(light) - v * l;
    let angular = if s > 0. { s / v.max(l).max(1e-7) } else { s };
    let scale = 1. / (1. + A * r);
    let avg = scale * (1. + B * r);
    let ss = scale * (1. + r * angular);
    let ms = scale * r * (deficit(v) * deficit(l)) / (A - B);
    Vec3::new(
        channel(color.x, ss, ms, avg),
        channel(color.y, ss, ms, avg),
        channel(color.z, ss, ms, avg),
    )
}

#[inline]
fn cltc(view: Vec3, n: Vec3, r: f32) -> (f32, f32, f32, f32, f32, f32) {
    let mu = view.dot(n).max(0.).min(1.);
    let a =
        1. + r * (0.303392 + (-0.518982 + 0.111709 * mu) * mu + (-0.276266 + 0.335918 * mu) * r);
    let b =
        r * (-1.16407 + 1.15859 * mu + (0.150815 - 0.150105 * mu) * r) / (mu * mu * mu - 1.43545);
    let c = 1. + r * (0.20013 + (-0.506373 + 0.261777 * mu) * mu);
    let d = r * (0.540852 + (-1.01625 + 0.475392 * mu) * mu) / (-1.0743 + (0.0725628 + mu) * mu);
    let clip = 0.5 * (1. + 1. / (1. + d * d).sqrt());
    let uniform = r.powf(0.1) * (0.162925 + mu * (-0.372058 + mu * (0.538233 - 0.290822 * mu)));
    (a, b, c, d, clip, uniform)
}

#[inline]
fn axes(view: Vec3, n: Vec3) -> (Vec3, Vec3) {
    let mut side = n.cross(view);
    if side.length_squared() < 1e-12 {
        side = n.cross(if n.x.abs() < 0.9 { Vec3::X } else { Vec3::Y });
    }
    let y = side.normalize();
    let x = y.cross(n);
    (x, y)
}

#[inline]
fn clipped_pdf(wi: Vec3, a: f32, b: f32, c: f32, d: f32, clip: f32) -> f32 {
    let adj = Vec3::new(
        c * (wi.x - b * wi.z),
        (a - b * d) * wi.y,
        c * (a * wi.z - d * wi.x),
    );
    let ratio = c * (a - b * d) / adj.length_squared();
    ratio * ratio * adj.z.max(0.) / clip
}

/// Full CLTC + uniform mixture density per steradian.
#[inline]
pub(super) fn pdf(view: Vec3, n: Vec3, r: f32, light: Vec3) -> f32 {
    if n.dot(light) <= 0. {
        return 0.;
    }
    let (a, b, c, d, clip, uniform) = cltc(view, n, r);
    let (x, y) = axes(view, n);
    let wi = Vec3::new(light.dot(x), light.dot(y), light.dot(n));
    (uniform * 0.5 + (1. - uniform) * clipped_pdf(wi, a, b, c, d, clip)) / PI
}

/// Mixture of clipped linearly transformed cosine and uniform hemisphere.
/// Returns a world direction and cos(theta)/(pi * mixture PDF).
#[inline]
pub(super) fn sample(view: Vec3, n: Vec3, r: f32, u: f32, v: f32) -> (Vec3, f32) {
    let (a, b, c, d, clip, uniform) = cltc(view, n, r);
    let phi = TAU * v;
    let det = c * (a - b * d);
    let (wi, pdf) = if u < uniform {
        let z = u / uniform;
        let radius = (1. - z * z).max(0.).sqrt();
        let wi = Vec3::new(radius * phi.cos(), radius * phi.sin(), z);
        (wi, clipped_pdf(wi, a, b, c, d, clip))
    } else {
        let radius = ((u - uniform) / (1. - uniform)).sqrt();
        let y = radius * phi.sin();
        let x = -((1. - clip) * (1. - y * y).max(0.).sqrt() + clip * radius * phi.cos());
        let z = (1. - x * x - y * y).max(0.).sqrt();
        let mapped = Vec3::new(a * x + b * z, c * y, d * x + z);
        let len = mapped.length();
        (mapped * (1. / len), z * len * len * len / (clip * det))
    };
    let (x, y) = axes(view, n);
    let direction = x * wi.x + y * wi.y + n * wi.z;
    (
        direction,
        wi.z.max(0.) / (uniform * 0.5 + (1. - uniform) * pdf),
    )
}

#[test]
fn uniform_component_covers_directions_outside_cltc() {
    // Section 4, Listing 4. At grazing incidence the opposite horizon
    // receives energy even where the transformed cosine has zero density.
    let n = Vec3::Z;
    let view = Vec3::new(1., 0., 0.1).normalize();
    let (a, b, c, d, clip, uniform) = cltc(view, n, 1.);
    assert!(uniform > 0.);
    let (wi, weight) = sample(view, n, 1., uniform * 0.05, 0.5);
    // For this view the local axes coincide with the world axes.
    assert!(wi.z > 0. && evaluate(Vec3::X, 1., view, n, wi).x > 0.);
    assert_eq!(clipped_pdf(wi, a, b, c, d, clip), 0.);
    let density = pdf(view, n, 1., wi);
    assert!((density - uniform / TAU).abs() < 1e-7);
    assert!((weight * density * PI - wi.z).abs() < 1e-6);
}

#[test]
fn cltc_matches_hemisphere_integral_and_reciprocity() {
    let color = Vec3::new(1., 0.6, 0.1);
    let n = Vec3::Z;
    for r in [0.05, 0.5, 1.] {
        for mu in [0.02_f32, 0.45, 1.] {
            let view = Vec3::new((1. - mu * mu).sqrt(), 0., mu);
            let mut reference = Vec3::ZERO;
            let mut sampled = Vec3::ZERO;
            const N: usize = 192;
            for i in 0..N {
                for j in 0..N {
                    let u = (i as f32 + 0.5) / N as f32;
                    let v = (j as f32 + 0.5) / N as f32;
                    let rad = (1. - u * u).sqrt();
                    let wi = Vec3::new(rad * (TAU * v).cos(), rad * (TAU * v).sin(), u);
                    let f = evaluate(color, r, view, n, wi);
                    assert_eq!(f, evaluate(color, r, wi, n, view));
                    reference = reference + f * (2. * u);
                    let (l, w) = sample(view, n, r, u, v);
                    assert!(l.z >= 0. && w.is_finite() && (l.length_squared() - 1.).abs() < 1e-5);
                    assert!((pdf(view, n, r, l) * w * PI - l.z).abs() < 2e-5);
                    sampled = sampled + evaluate(color, r, view, n, l) * w;
                }
            }
            let scale = 1. / (N * N) as f32;
            assert!((reference.x * scale - 1.).abs() < 0.002);
            assert!(
                ((sampled - reference) * scale).length() < 0.004,
                "r={r} mu={mu} {:?} {:?}",
                sampled * scale,
                reference * scale
            );
        }
    }
}
