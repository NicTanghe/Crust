//! Translate a resolved OpenPBR surface once, then sample it on the device.
use super::{
    compensation, eon, fresnel, ggx,
    transport::{around, product, random},
};
use crate::vec3::Vec3;

// A plain integer tag keeps the device buffer valid for every bit pattern.
pub(super) const MATTE: u32 = 0;
pub(super) const METAL: u32 = 1;
pub(super) const DIELECTRIC: u32 = 2;
pub(super) const GLASS: u32 = 3;
pub(super) const OREN: u32 = 4;
pub(super) const BURLEY: u32 = 5;

#[inline]
fn burley_factor(cosine: f32, f90: f32) -> f32 {
    let x = (1. - cosine).min(1.).max(0.);
    let x2 = x * x;
    1. + (f90 - 1.) * x2 * x2 * x
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, cuda_core::DeviceCopy)]
pub(crate) struct Material {
    pub(super) kind: u32,
    pub(super) color: Vec3,
    pub(super) alpha: f32,
    pub(super) ior: f32,
    pub(super) f82: Vec3,
    pub(super) diffuse_roughness: f32,
}

impl From<&crust_core::snapshot::Constant> for Material {
    fn from(s: &crust_core::snapshot::Constant) -> Self {
        let kind = match (s.specular_roughness, s.dielectric_ior, s.transmissive) {
            (None, _, _) => MATTE,
            (_, _, true) => GLASS,
            (_, Some(_), _) => DIELECTRIC,
            _ => METAL,
        };
        let [r, g, b] = s.albedo;
        let color = Vec3::new(r, g, b);
        let [r, g, b] = s.metal_tint;
        Self {
            kind,
            color,
            alpha: s.specular_roughness.map_or(0., |r| r * r),
            ior: s.dielectric_ior.unwrap_or(0.),
            f82: if kind == METAL {
                fresnel::coefficient(color, Vec3::new(r, g, b))
            } else {
                Vec3::ZERO
            },
            diffuse_roughness: s.diffuse_roughness,
        }
    }
}

/// Preserve the BVH's primitive order while sharing identical GPU records.
pub(super) fn palette(ordered: &[Material]) -> (Vec<Material>, Vec<u32>) {
    let mut ids = std::collections::HashMap::new();
    let mut unique = Vec::new();
    let mut indices = Vec::with_capacity(ordered.len());
    for &m in ordered {
        let key = [
            m.kind,
            m.color.x.to_bits(),
            m.color.y.to_bits(),
            m.color.z.to_bits(),
            m.alpha.to_bits(),
            m.ior.to_bits(),
            m.f82.x.to_bits(),
            m.f82.y.to_bits(),
            m.f82.z.to_bits(),
            m.diffuse_roughness.to_bits(),
        ];
        let id = ids.entry(key).or_insert_with(|| {
            let id = unique.len() as u32;
            unique.push(m);
            id
        });
        indices.push(*id);
    }
    (unique, indices)
}

/// Select a closure once so NEE and continuation share its conditional PDF.
pub(super) enum Scatter {
    Diffuse(Vec3),
    Specular { frame: ggx::Frame, weight: Vec3 },
    Absorbed,
}

impl Material {
    #[inline]
    pub(super) fn scatter(
        self,
        view: Vec3,
        n: Vec3,
        frame: ggx::Frame,
        weight: Vec3,
        seed: &mut u32,
    ) -> Scatter {
        if self.kind == MATTE || self.kind == OREN || self.kind == BURLEY {
            return Scatter::Diffuse(weight);
        }
        let cos_v = view.dot(n);
        let mut probability = 1.;
        if self.kind == DIELECTRIC {
            let fv = fresnel::layer(cos_v, self.ior, self.alpha);
            // Facet Fresnel can differ from macro Fresnel. Retain support
            // for both lobes, including views near grazing incidence.
            probability = if self.alpha > 0. && self.ior != 1. {
                fv.max(0.05).min(0.95)
            } else {
                fv
            };
            if random(seed) >= probability {
                return Scatter::Diffuse(if self.alpha > 0. {
                    weight * ((1. - fv) / (1. - probability))
                } else {
                    weight
                });
            }
        }

        let weight = if self.alpha > 0. {
            weight * (1. / probability)
        } else {
            weight
        };
        Scatter::Specular { frame, weight }
    }

    #[inline]
    pub(super) fn specular_weight(
        self,
        frame: ggx::Frame,
        view: Vec3,
        weight: Vec3,
        factor: f32,
        facet_cos: f32,
    ) -> Vec3 {
        if self.kind == GLASS {
            return weight * factor;
        }
        let loss = frame.loss(view);
        if self.kind == METAL {
            let f = fresnel::metal(self.color, self.f82, facet_cos);
            product(weight, compensation::metal(f, loss)) * factor
        } else if self.alpha > 0. {
            weight * (factor * compensation::scale(fresnel::dielectric(facet_cos, self.ior), loss))
        } else {
            weight
        }
    }

    #[inline]
    pub(super) fn diffuse_pdf(self, view: Vec3, n: Vec3, light: Vec3) -> f32 {
        if self.diffuse_roughness > 0. && self.kind != OREN && self.kind != BURLEY {
            eon::pdf(view, n, self.diffuse_roughness, light)
        } else {
            n.dot(light).max(0.) / core::f32::consts::PI
        }
    }

    #[inline]
    pub(super) fn diffuse(self, view: Vec3, n: Vec3, light: Vec3) -> Vec3 {
        let r = self.diffuse_roughness;
        let v = n.dot(view).max(0.);
        let l = n.dot(light).max(0.);
        if self.kind == OREN {
            let r2 = r * r;
            let a = 1. - 0.5 * r2 / (r2 + 0.33);
            let b = 0.45 * r2 / (r2 + 0.09);
            return self.color * (a + b * (view.dot(light) - v * l).max(0.) / v.max(l).max(1e-7));
        }
        if self.kind == BURLEY {
            let f90 = 0.5 + r * (1. + view.dot(light));
            return self.color * (burley_factor(v, f90) * burley_factor(l, f90));
        }
        eon::evaluate(self.color, r, view, n, light)
    }

    #[inline]
    pub(super) fn escape(self, cosine: f32) -> f32 {
        if self.ior == 0. {
            1.
        } else {
            1. - fresnel::layer(cosine, self.ior, self.alpha)
        }
    }

    #[inline]
    pub(super) fn sample_diffuse(
        self,
        view: Vec3,
        n: Vec3,
        weight: Vec3,
        u: f32,
        v: f32,
    ) -> (Vec3, Vec3) {
        let r = self.diffuse_roughness;
        let (bounce, ratio) = if r > 0. && self.kind != OREN && self.kind != BURLEY {
            eon::sample(view, n, r, u, v)
        } else {
            (around(n, u.sqrt(), v), 1.)
        };
        let cosine = n.dot(bounce);
        let diffuse = self.diffuse(view, n, bounce);
        (
            bounce,
            product(weight, diffuse) * (ratio * self.escape(cosine)),
        )
    }
}

#[test]
fn shared_materials_keep_primitive_order_and_distinct_models() {
    let matte = Material {
        kind: MATTE,
        color: Vec3::X,
        alpha: 0.,
        ior: 0.,
        f82: Vec3::ZERO,
        diffuse_roughness: 0.,
    };
    let metal = Material {
        kind: METAL,
        ..matte
    };
    let glass = Material {
        kind: GLASS,
        ior: 1.5,
        ..matte
    };
    let dielectric = Material {
        kind: DIELECTRIC,
        ..glass
    };
    let rough = Material {
        diffuse_roughness: 0.5,
        ..matte
    };
    let tinted = Material {
        f82: Vec3::Y,
        ..metal
    };
    let input = [
        glass, matte, metal, glass, rough, tinted, dielectric, metal, matte,
    ];
    let (materials, ids) = palette(&input);
    assert_eq!(materials.len(), 6);
    assert_eq!(ids.len(), input.len());
    for (id, expected) in ids.into_iter().zip(input) {
        assert_eq!(materials[id as usize], expected);
    }
}
