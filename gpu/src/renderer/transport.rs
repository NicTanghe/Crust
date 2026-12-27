//! RGB light transport for CUDA Oxide.
use super::{World, compensation, eon, fresnel};
use crate::{ray::Ray, vec3::Vec3};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, cuda_core::DeviceCopy)]
pub(crate) struct Material {
    pub color: Vec3,
    /// Negative for diffuse, zero for mirror, otherwise GGX roughness squared.
    pub alpha: f32,
    /// Air-to-dielectric IOR, zero for matte and metal.
    pub ior: f32,
    pub f82: Vec3,
    pub transmissive: u32,
    pub diffuse_roughness: f32,
}

#[repr(C)]
#[derive(Clone, Copy, cuda_core::DeviceCopy)]
pub(crate) struct Settings {
    pub bounded: u32,
    pub sky_width: u32,
    pub sky_height: u32,
    pub world_to_light: [Vec3; 3],
    pub eye: Vec3,
    pub lower_left: Vec3,
    pub horizontal: Vec3,
    pub vertical: Vec3,
    pub forward: Vec3,
    pub near: f32,
    pub far: f32,
    pub light: Vec3,
    pub radius: f32,
    pub emission: Vec3,
    pub width: u32,
    pub height: u32,
    pub exposure: f32,
    pub edge_u: Vec3,
    pub edge_v: Vec3,
    pub light_normal: Vec3,
    pub samples: u32,
    pub depth: u32,
}

// Keep original vertices for exact sharing in each local index buffer.
#[repr(C)]
#[derive(Clone, Copy, cuda_core::DeviceCopy)]
pub(crate) struct Surface {
    pub a: Vec3,
    pub radius: f32,
    pub b: Vec3,
    pub c: Vec3,
    pub material: Material,
}

#[repr(C)]
#[derive(Clone, Copy, cuda_core::DeviceCopy)]
pub(super) struct Pixel {
    pub beauty: Vec3,
    pub direct: Vec3,
}

pub(super) const EPS: f32 = 0.0001; // Scene units for this four-unit box.
#[inline]
pub(super) fn sphere_distance(ray: Ray, center: Vec3, radius: f32) -> f32 {
    let delta = center - ray.origin;
    let b = delta.dot(ray.direction);
    let det = b * b - delta.length_squared() + radius * radius;
    if det < 0.0 {
        return f32::INFINITY;
    }
    let root = det.sqrt();
    if b - root >= ray.t_min {
        b - root
    } else {
        b + root
    }
}

#[inline]
fn product(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(a.x * b.x, a.y * b.y, a.z * b.z)
}

// PCG output permutation seeded by pixel and sample.
#[inline]
pub(super) fn random(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_mul(747796405).wrapping_add(2891336453);
    let word = ((*seed >> ((*seed >> 28) + 4)) ^ *seed).wrapping_mul(277803737);
    (((word >> 22) ^ word) >> 8) as f32 * (1.0 / 16777216.0)
}

#[inline]
fn around(axis: Vec3, cos: f32, seed: &mut u32) -> Vec3 {
    let helper = if axis.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
    let u = axis.cross(helper).normalize();
    let v = axis.cross(u);
    let phi = std::f32::consts::TAU * random(seed);
    axis * cos + (u * phi.cos() + v * phi.sin()) * (1. - cos * cos).sqrt()
}

// Sample the solid angle subtended by the spherical emitter. The reciprocal
// PDF is 2*pi*(1-cos_max), cancelling pi in the Lambertian BRDF.
#[inline]
fn illumination(
    p: Vec3,
    n: Vec3,
    material: Material,
    view: Vec3,
    s: Settings,
    world: &World<'_>,
    seed: &mut u32,
) -> Vec3 {
    if s.radius == 0. {
        // Uniform surface sample on a rectangular emitter, converted to solid angle.
        let delta = s.light + s.edge_u * random(seed) + s.edge_v * random(seed) - p;
        let d2 = delta.length_squared();
        if d2 <= EPS * EPS {
            return Vec3::ZERO;
        }
        let d = d2.sqrt();
        let wi = delta * (1. / d);
        let receive = n.dot(wi);
        let emit = -s.light_normal.dot(wi);
        if receive <= 0. || emit <= 0. || world.occluded(Ray::new(p, wi, EPS, d - EPS)) {
            return Vec3::ZERO;
        }
        let area = s.edge_u.cross(s.edge_v).length();
        return product(
            s.emission,
            eon::evaluate(material.color, material.diffuse_roughness, view, n, wi),
        ) * (receive * fresnel::escape(receive, material.ior) * emit * area
            / (std::f32::consts::PI * d2));
    }
    let to_light = s.light - p;
    let d2 = to_light.length_squared();
    if d2 <= s.radius * s.radius {
        return Vec3::ZERO;
    }
    let ratio = s.radius * s.radius / d2;
    let span = ratio / (1. + (1. - ratio).sqrt());
    let wi = around(to_light * (1. / d2.sqrt()), 1. - random(seed) * span, seed);
    let cosine = n.dot(wi);
    if cosine <= 0. {
        return Vec3::ZERO;
    }
    let mut shadow = Ray::new(p, wi, EPS, f32::INFINITY);
    let end = sphere_distance(shadow, s.light, s.radius);
    if end == f32::INFINITY {
        return Vec3::ZERO;
    }
    shadow.t_max = end - EPS;
    if world.occluded(shadow) {
        Vec3::ZERO
    } else {
        product(
            s.emission,
            eon::evaluate(material.color, material.diffuse_roughness, view, n, wi),
        ) * (2. * span * cosine * fresnel::escape(cosine, material.ior))
    }
}

#[inline]
fn environment(s: Settings, sky: &[Vec3], direction: Vec3) -> Vec3 {
    let m = s.world_to_light;
    let d = m[0] * direction.x + m[1] * direction.y + m[2] * direction.z;
    // Same lat-long convention as crust_core::EnvironmentMap.
    let u = 0.5 - d.x.atan2(d.z) / std::f32::consts::TAU;
    let v = d.y.max(-1.).min(1.).acos() / std::f32::consts::PI;
    let x = if u >= 1. {
        0
    } else {
        ((u * s.sky_width as f32) as u32).min(s.sky_width - 1)
    };
    let y = ((v * s.sky_height as f32) as u32).min(s.sky_height - 1);
    product(
        s.emission,
        sky[y as usize * s.sky_width as usize + x as usize],
    )
}

#[inline]
fn sample(
    i: u32,
    s: Settings,
    materials: &[Material],
    world: &World<'_>,
    sky: &[Vec3],
    seed: &mut u32,
) -> Pixel {
    let x = ((i % s.width) as f32 + random(seed)) / s.width as f32;
    let y = 1. - ((i / s.width) as f32 + random(seed)) / s.height as f32;
    let direction = (s.lower_left + s.horizontal * x + s.vertical * y).normalize();
    // USD clipping is measured along the optical axis, not along oblique rays.
    let cosine = direction.dot(s.forward);
    let mut ray = Ray::new(s.eye, direction, s.near / cosine, s.far / cosine);
    let mut result = Pixel {
        beauty: Vec3::ZERO,
        direct: Vec3::ZERO,
    };
    let mut weight = Vec3::new(1., 1., 1.);
    // Diffuse next-event estimation already accounts for emitter hits.
    // Camera and specular rays still need to see the light directly.
    let mut count_emitter = true;
    let dome = s.sky_width > 0;
    for depth in 0..=s.depth {
        let mut normal = Vec3::ZERO;
        let id = world.closest(&mut ray, &mut normal);
        if dome {
            if id == u32::MAX {
                result.beauty = product(weight, environment(s, sky, ray.direction));
                if depth <= 1 {
                    result.direct = result.beauty;
                }
                break;
            }
        } else {
            // Light hits after a diffuse bounce are already covered by direct sampling.
            let light_t = if s.radius > 0. {
                sphere_distance(ray, s.light, s.radius)
            } else {
                let a = ray.triangle_distance(s.light, s.edge_u, s.edge_v);
                let b = ray.triangle_distance(s.light + s.edge_u + s.edge_v, -s.edge_u, -s.edge_v);
                a.min(b)
            };
            if light_t >= ray.t_min && light_t < ray.t_max {
                if count_emitter && (s.radius > 0. || s.light_normal.dot(ray.direction) < 0.) {
                    let emission = product(weight, s.emission);
                    result.beauty = result.beauty + emission;
                    if depth <= 1 {
                        result.direct = emission;
                    }
                }
                break;
            }
            if id == u32::MAX {
                break;
            }
        }
        if depth == s.depth {
            break;
        }
        let hit = ray.at(ray.t_max);
        normal = normal.normalize();
        let exiting = normal.dot(ray.direction) > 0.;
        if exiting {
            normal = -normal;
        }
        let p = hit + normal * EPS;
        let material = materials[id as usize];
        let view = -ray.direction;
        if material.transmissive != 0 {
            let eta = if exiting {
                1. / material.ior
            } else {
                material.ior
            };
            let (bounce, factor) = super::ggx::glass(view, normal, material.alpha, eta, seed);
            if factor <= 0. {
                break;
            }
            weight = weight * factor;
            count_emitter = true;
            let origin = if bounce.dot(normal) > 0. {
                p
            } else {
                hit - normal * EPS
            };
            ray = Ray::new(origin, bounce, EPS, f32::INFINITY);
            continue;
        }
        let cos_v = view.dot(normal);
        let dielectric = material.ior > 0.;
        let fv = if dielectric {
            fresnel::dielectric(cos_v, material.ior)
        } else {
            0.
        };
        // Choose one lobe. On rough surfaces the sampled facet can have
        // different Fresnel, so retain support for both lobes at grazing.
        let probability = if dielectric && material.alpha > 0. && material.ior != 1. {
            fv.max(0.05).min(0.95)
        } else {
            fv
        };
        count_emitter = material.alpha >= 0. && (!dielectric || random(seed) < probability);
        if count_emitter {
            let (bounce, factor, facet_cos) = if material.alpha > 0. {
                super::ggx::reflection(
                    view,
                    normal,
                    material.alpha,
                    s.bounded != 0,
                    random(seed),
                    random(seed),
                )
            } else {
                (ray.direction.reflect(normal).normalize(), 1., cos_v)
            };
            if factor <= 0. {
                break;
            }
            let loss = compensation::loss_ratio(material.alpha, cos_v);
            if dielectric {
                // For smooth dielectrics the Fresnel factor cancels the lobe probability.
                if material.alpha > 0. {
                    weight = weight
                        * (factor
                            * compensation::scale(
                                fresnel::dielectric(facet_cos, material.ior),
                                loss,
                            )
                            / probability);
                }
            } else {
                weight = product(
                    weight,
                    compensation::metal(
                        fresnel::metal(material.color, material.f82, facet_cos),
                        loss,
                    ),
                ) * factor;
            }
            ray = Ray::new(p, bounce, EPS, f32::INFINITY);
            continue;
        }
        if dielectric && material.alpha > 0. {
            weight = weight * ((1. - fv) / (1. - probability));
        }
        if !dome {
            let direct = product(
                weight,
                illumination(p, normal, material, view, s, world, seed),
            );
            if depth == 0 {
                result.direct = direct;
            }
            result.beauty = result.beauty + direct;
            if depth + 1 == s.depth {
                break;
            }
        }
        let r = material.diffuse_roughness;
        let (bounce, ratio) = if r > 0. {
            eon::sample(view, normal, r, random(seed), random(seed))
        } else {
            (around(normal, random(seed).sqrt(), seed), 1.)
        };
        let cosine = normal.dot(bounce);
        if cosine <= 0. {
            break;
        }
        let diffuse = eon::evaluate(material.color, r, view, normal, bounce);
        weight = product(weight, diffuse) * (ratio * fresnel::escape(cosine, material.ior));
        ray = Ray::new(p, bounce, EPS, f32::INFINITY);
    }
    result
}

// Accumulate short f32 batches in f64 so an unattended preview keeps
// resolving faint contributions even after millions of samples.
#[repr(C)]
#[derive(Clone, Copy, Default, cuda_core::DeviceCopy)]
pub(super) struct Sum {
    pub r: f64,
    pub g: f64,
    pub b: f64,
    pub dr: f64,
    pub dg: f64,
    pub db: f64,
}

#[inline]
pub(super) fn integrate(
    i: u32,
    s: Settings,
    materials: &[Material],
    world: &World<'_>,
    sky: &[Vec3],
    start: u64,
    end: u64,
    pixel: &mut Sum,
) {
    let mut sum = Pixel {
        beauty: Vec3::ZERO,
        direct: Vec3::ZERO,
    };
    for k in start..end {
        let mut seed =
            i ^ (k as u32).wrapping_mul(0x9e3779b9) ^ ((k >> 32) as u32).wrapping_mul(0x85ebca6b);
        let path = sample(i, s, materials, world, sky, &mut seed);
        sum.beauty = sum.beauty + path.beauty;
        sum.direct = sum.direct + path.direct;
    }
    pixel.r += sum.beauty.x as f64;
    pixel.g += sum.beauty.y as f64;
    pixel.b += sum.beauty.z as f64;
    pixel.dr += sum.direct.x as f64;
    pixel.dg += sum.direct.y as f64;
    pixel.db += sum.direct.z as f64;
}
