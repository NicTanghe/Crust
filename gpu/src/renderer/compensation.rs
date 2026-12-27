//! Turquin reflection compensation for height-correlated Smith GGX.
use crate::vec3::Vec3;

/// Fit (1-E)/E for unit Fresnel. See tools/fit_ggx.py, degree 4.
/// q resolves the grazing transition at cos(theta) ~ alpha.
#[inline]
pub(super) fn loss_ratio(alpha: f32, cosine: f32) -> f32 {
    if alpha <= 0. {
        return 0.;
    }
    let r = alpha.sqrt();
    let q = r / (r + cosine.max(0.).min(1.).sqrt());
    let p0 =
        0.00191188174 + q * (-0.256451095 + q * (1.64744579 + q * (-2.44708831 + q * 1.05467928)));
    let p1 = 0.212697208 + q * (-0.945953374 + q * (0.37402226 + q * 0.333457934));
    let p2 = -0.366949601 + q * (2.02032991 - q * 1.40992722);
    let p3 = -0.0459489295 - q * 0.480394959;
    let num = p0 + r * (p1 + r * (p2 + r * (p3 + r * 0.322929107)));
    let d0 = 1. + q * (-4.65767232 + q * (6.81319537 + q * (-1.58371918 - q * 1.2956324)));
    let d1 = -1.24216811 + q * (5.94444481 + q * (-10.08894489 + q * 4.07371602));
    let d2 = 0.37157114 + q * (-0.23600874 + q * 1.81348141);
    let d3 = -0.44936207 - q * 0.61518049;
    let den = d0 + r * (d1 + r * (d2 + r * (d3 + r * 0.26485459)));
    q * (1. - q) * num.max(0.) / den.max(1e-5)
}

/// Match Crust's BSDL reflection closure. Only a white reflector gets
/// the full 1/E multiplier. Absorbing channels lose energy at each bounce.
#[inline]
pub(super) fn scale(f: f32, loss: f32) -> f32 {
    f * (1. + f * loss)
}

#[inline]
pub(super) fn metal(f: Vec3, loss: f32) -> Vec3 {
    Vec3::new(scale(f.x, loss), scale(f.y, loss), scale(f.z, loss))
}

#[test]
fn correlated_ggx_furnace_and_absorption() {
    use super::ggx::reflection;
    for mu in [0.01_f32, 0.1, 0.42, 0.8, 1.] {
        let v = Vec3::new((1. - mu * mu).sqrt(), 0., mu);
        for alpha in [0.01, 0.1, 0.4, 0.7, 1.] {
            let loss = loss_ratio(alpha, mu);
            let mut sum = 0_f64;
            for i in 0..256 {
                for j in 0..256 {
                    sum += reflection(
                        v,
                        Vec3::Z,
                        alpha,
                        true,
                        (i as f32 + 0.5) / 256.,
                        (j as f32 + 0.5) / 256.,
                    )
                    .1 as f64;
                }
            }
            let energy = sum / 65536. * scale(1., loss) as f64;
            assert!(
                (energy - 1.).abs() < 0.006,
                "mu={mu} alpha={alpha} E={energy}"
            );
            assert_eq!(scale(0., loss), 0.);
            assert!(scale(0.5, loss) <= 0.5 * scale(1., loss));
        }
    }
}
