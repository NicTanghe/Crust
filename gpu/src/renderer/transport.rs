//! RGB light transport for CUDA Oxide.
use super::{
    Light, Lights, Material, World,
    material::Scatter,
    mtlx::{GRAPH, Maps},
};
use crate::{ray::Ray, vec3::Vec3};

#[repr(C)]
#[derive(Clone, Copy, cuda_core::DeviceCopy)]
pub(crate) struct Settings {
    pub sampling: u32,
    pub bounded: u32,
    pub cutouts: u32,
    pub aov: u32,
    pub sky_emission: Vec3,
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
    pub width: u32,
    pub height: u32,
    pub exposure: f32,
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
pub(super) fn product(a: Vec3, b: Vec3) -> Vec3 {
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
pub(super) fn around(axis: Vec3, cos: f32, seed: &mut u32) -> Vec3 {
    let helper = if axis.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
    let u = axis.cross(helper).normalize();
    let v = axis.cross(u);
    let phi = std::f32::consts::TAU * random(seed);
    axis * cos + (u * phi.cos() + v * phi.sin()) * (1. - cos * cos).sqrt()
}

#[derive(Clone, Copy)]
struct Visibility<'a> {
    world: &'a World<'a>,
    maps: Maps<'a>,
    materials: &'a [Material],
    ids: &'a [u32],
    cutouts: bool,
    diameter: f32,
    spread: f32,
}

impl Visibility<'_> {
    #[inline]
    fn trace(self, ray: &mut Ray, normal: &mut Vec3, seed: &mut u32, any: bool) -> u32 {
        let view = -ray.direction;
        super::bvh::trace_with(
            ray,
            self.world.nodes,
            self.world.blocks,
            normal,
            any,
            seed,
            |id, p, t, n, rng| {
                let kind = self.materials[self.ids[id as usize] as usize].kind;
                self.maps
                    .present(kind, p, view, n, self.diameter + self.spread * t, rng)
            },
        )
    }

    #[inline]
    fn closest(self, ray: &mut Ray, normal: &mut Vec3, seed: &mut u32) -> u32 {
        if self.cutouts {
            self.trace(ray, normal, seed, false)
        } else {
            self.world.closest(ray, normal)
        }
    }

    #[inline]
    fn blocked(self, mut ray: Ray, seed: &mut u32) -> bool {
        if !self.cutouts {
            return self.world.occluded(ray);
        }
        let mut normal = Vec3::ZERO;
        self.trace(&mut ray, &mut normal, seed, true) != u32::MAX
    }
}

pub(crate) const MIS: u32 = 0;
pub(crate) const LIGHT: u32 = 1;
pub(crate) const BSDF: u32 = 2;

/// One sample per technique. Form the ratio with the larger PDF below
/// the fraction bar so a concentrated glossy lobe cannot overflow.
#[inline]
fn power(a: f32, b: f32) -> f32 {
    if b <= 0. {
        return 1.;
    }
    if a >= b {
        let r = b / a;
        1. / (1. + r * r)
    } else {
        let r = a / b;
        r * r / (1. + r * r)
    }
}

#[inline]
fn sphere_span(r: f32, d2: f32) -> f32 {
    let ratio = r * r / d2;
    ratio / (1. + (1. - ratio).max(0.).sqrt())
}

/// Joint light density per steradian, shared by NEE and emitter hits.
/// Include the selection PMF from the same receiver on both paths.
#[inline]
fn light_pdf(s: Light, p: Vec3, wi: Vec3, d: f32, selection: f32) -> f32 {
    if s.radius > 0. {
        let d2 = (s.light - p).length_squared();
        if d2 <= s.radius * s.radius {
            return 0.;
        }
        return selection / (core::f32::consts::TAU * sphere_span(s.radius, d2));
    }
    let projected = -s.light_normal.dot(wi) * s.edge_u.cross(s.edge_v).length();
    if projected <= 0. {
        return 0.;
    }
    selection * d * d / projected
}

#[derive(Clone, Copy)]
struct Lobe {
    material: Material,
    view: Vec3,
    n: Vec3,
    frame: super::ggx::Frame,
    glossy: bool,
    eta: f32,
    bounded: bool,
}

impl Lobe {
    #[inline]
    fn pdf(self, wi: Vec3) -> f32 {
        if self.glossy {
            self.frame.evaluate(self.view, wi, self.bounded, self.eta).0
        } else {
            self.material.diffuse_pdf(self.view, self.n, wi)
        }
    }

    /// BSDF times absolute cosine, and the matching conditional density.
    #[inline]
    fn eval(self, wi: Vec3, weight: Vec3) -> (Vec3, f32) {
        if self.glossy {
            let (pdf, g, c) = self.frame.evaluate(self.view, wi, self.bounded, self.eta);
            if pdf <= 0. {
                return (Vec3::ZERO, 0.);
            }
            (
                self.material
                    .specular_weight(self.frame, self.view, weight, g, c)
                    * pdf,
                pdf,
            )
        } else {
            let cos = self.n.dot(wi).max(0.);
            let f = self.material.diffuse(self.view, self.n, wi);
            (
                product(weight, f) * (cos * self.material.escape(cos) / core::f32::consts::PI),
                self.pdf(wi),
            )
        }
    }

    #[inline]
    fn sample(self, weight: Vec3, seed: &mut u32) -> (Vec3, Vec3) {
        if !self.glossy {
            return self
                .material
                .sample_diffuse(self.view, self.n, weight, seed);
        }
        if self.eta > 0. {
            let (out, g) = self.frame.glass(self.view, self.eta, seed);
            return (out, weight * g);
        }
        let (out, g, c) = if self.material.alpha > 0. {
            self.frame
                .reflection(self.view, self.bounded, random(seed), random(seed))
        } else {
            (
                (-self.view).reflect(self.n).normalize(),
                1.,
                self.view.dot(self.n),
            )
        };
        (
            out,
            self.material
                .specular_weight(self.frame, self.view, weight, g, c),
        )
    }
}

#[inline]
fn illumination(
    p: Vec3,
    side: Vec3,
    lobe: Lobe,
    weight: Vec3,
    settings: Settings,
    lights: Lights,
    sky: &[Vec3],
    visibility: Visibility<'_>,
    seed: &mut u32,
) -> Vec3 {
    let mut total = Vec3::ZERO;
    if !lights.portals.is_empty() {
        let index =
            ((random(seed) * lights.portals.len() as f32) as usize).min(lights.portals.len() - 1);
        let portal = lights.portals[index];
        let delta = portal.p + portal.u * random(seed) + portal.v * random(seed) - p;
        if delta.length_squared() > EPS * EPS && side.dot(delta) > 0. {
            let wi = delta.normalize();
            let ray = Ray::new(p, wi, EPS, f32::INFINITY);
            let density = lights.portal_pdf(ray);
            if density > 0.
                && lights.hit(ray, u32::MAX, true).0 == u32::MAX
                && !visibility.blocked(ray, seed)
            {
                let (f, bsdf) = lobe.eval(wi, weight);
                let w = if settings.sampling == MIS {
                    power(density, bsdf)
                } else {
                    1.
                };
                total = product(environment(settings, sky, wi), f) * (w / density);
            }
        }
    }
    if lights.areas.is_empty() {
        return total;
    }
    let u = if lights.areas.len() > 1 {
        random(seed)
    } else {
        0.
    };
    let (id, pmf) = lights.select(p, side, u, u32::MAX);
    if pmf <= 0. {
        return total;
    }
    let s = lights.areas[id as usize];
    let (wi, d) = if s.radius == 0. {
        let delta = s.light + s.edge_u * random(seed) + s.edge_v * random(seed) - p;
        let d = delta.length();
        if d <= EPS {
            return total;
        }
        (delta * (1. / d), d)
    } else {
        let delta = s.light - p;
        let d2 = delta.length_squared();
        if d2 <= s.radius * s.radius {
            return total;
        }
        let span = sphere_span(s.radius, d2);
        let wi = around(delta * (1. / d2.sqrt()), 1. - random(seed) * span, seed);
        let d = sphere_distance(Ray::new(p, wi, EPS, f32::INFINITY), s.light, s.radius);
        if d < EPS || d == f32::INFINITY {
            return total;
        }
        (wi, d)
    };
    if side.dot(wi) <= 0. {
        return total;
    }
    let light = light_pdf(s, p, wi, d, pmf);
    if light <= 0. {
        return total;
    }
    let (f, bsdf) = lobe.eval(wi, weight);
    let shadow = Ray::new(p, wi, EPS, d - EPS);
    if f == Vec3::ZERO
        || lights.hit(shadow, id, true).0 != u32::MAX
        || visibility.blocked(shadow, seed)
    {
        return total;
    }
    let w = if settings.sampling == MIS {
        power(light, bsdf)
    } else {
        1.
    };
    total + product(s.emission, f) * (w / light)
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
        s.sky_emission,
        sky[y as usize * s.sky_width as usize + x as usize],
    )
}

#[inline(always)]
fn sample(
    i: u32,
    s: Settings,
    materials: &[Material],
    material_ids: &[u32],
    maps: Maps<'_>,
    world: &World<'_>,
    sky: &[Vec3],
    lights: Lights,
    seed: &mut u32,
) -> Pixel {
    let x = ((i % s.width) as f32 + random(seed)) / s.width as f32;
    let y = 1. - ((i / s.width) as f32 + random(seed)) / s.height as f32;
    let plane = s.lower_left + s.horizontal * x + s.vertical * y;
    let direction = plane.normalize();
    let mut diameter = 0.;
    let mut spread = if maps.tiles.is_empty() {
        0.
    } else {
        0.5 * (s.horizontal.length() / s.width as f32 + s.vertical.length() / s.height as f32)
            / plane.length()
    };
    // USD clipping is measured along the optical axis, not along oblique rays.
    let cosine = direction.dot(s.forward);
    let mut ray = Ray::new(s.eye, direction, s.near / cosine, s.far / cosine);
    let mut result = Pixel {
        beauty: Vec3::ZERO,
        direct: Vec3::ZERO,
    };
    let mut weight = Vec3::new(1., 1., 1.);
    let mut previous_pdf = 0.;
    let mut compete = false;
    let mut previous_side = Vec3::ZERO;
    let dome = s.sky_width > 0;
    for depth in 0..=s.depth {
        let mut normal = Vec3::ZERO;
        let visibility = Visibility {
            world,
            maps,
            materials,
            ids: material_ids,
            cutouts: s.cutouts != 0,
            diameter,
            spread,
        };
        let id = visibility.closest(&mut ray, &mut normal, seed);
        let data_pass = s.aov >= 1 && s.aov <= 3;
        let primary_light = depth == 0 && (data_pass || s.aov == 4 || s.aov == 5);
        let (source, leaf, light_t) = lights.hit(ray, u32::MAX, false);
        if source != u32::MAX {
            let area = lights.areas[source as usize];
            if !primary_light && (area.radius > 0. || area.light_normal.dot(ray.direction) < 0.) {
                let w = if compete {
                    let pmf = lights.select(ray.origin, previous_side, 0., leaf).1;
                    let light = light_pdf(area, ray.origin, ray.direction, light_t, pmf);
                    if light <= 0. {
                        1.
                    } else if s.sampling == LIGHT {
                        0.
                    } else {
                        power(previous_pdf, light)
                    }
                } else {
                    1.
                };
                let emission = product(weight, area.emission) * w;
                result.beauty = result.beauty + emission;
                if depth <= 1 {
                    result.direct = result.direct + emission;
                }
            }
            break;
        }
        if id == u32::MAX {
            if dome && !primary_light {
                let pdf = if compete { lights.portal_pdf(ray) } else { 0. };
                let w = if pdf <= 0. {
                    1.
                } else if s.sampling == LIGHT {
                    0.
                } else {
                    power(previous_pdf, pdf)
                };
                let env = product(weight, environment(s, sky, ray.direction)) * w;
                result.beauty = result.beauty + env;
                if depth <= 1 {
                    result.direct = result.direct + env;
                }
            }
            break;
        }
        if depth == s.depth {
            break;
        }
        diameter += spread * ray.t_max;
        let hit = ray.at(ray.t_max);
        normal = normal.normalize();
        let exiting = normal.dot(ray.direction) > 0.;
        if exiting {
            normal = -normal;
        }
        let p = hit + normal * EPS;
        let mut material = materials[material_ids[id as usize] as usize];
        let view = -ray.direction;
        let geom = normal;
        let mut debug = Vec3::ZERO;
        let event = if material.kind >= GRAPH {
            maps.scatter(
                &mut material,
                hit,
                diameter,
                view,
                &mut normal,
                exiting,
                weight,
                seed,
                s.aov,
                &mut debug,
            )
        } else {
            if s.aov == 1 {
                debug = material.color;
            }
            if s.aov == 2 {
                debug = (normal + Vec3::new(1., 1., 1.)) * 0.5;
            }
            material.scatter(
                view,
                normal,
                super::ggx::Frame::new(normal, Vec3::ZERO, 0., material.alpha, material.alpha),
                weight,
                seed,
            )
        };
        if data_pass {
            result.beauty = debug;
            result.direct = debug;
            break;
        }
        let (glossy, frame, next) = match event {
            Scatter::Absorbed => break,
            Scatter::Specular { frame, weight } => (true, frame, weight),
            Scatter::Diffuse(w) => (
                false,
                super::ggx::Frame::new(normal, Vec3::ZERO, 0., 0., 0.),
                w,
            ),
        };
        if depth == 0 && ((glossy && s.aov == 4) || (!glossy && s.aov == 5)) {
            break;
        }
        let eta = if material.kind == super::material::GLASS {
            if exiting {
                1. / material.ior
            } else {
                material.ior
            }
        } else {
            0.
        };
        let lobe = Lobe {
            material,
            view,
            n: normal,
            frame,
            glossy,
            eta,
            bounded: s.bounded != 0,
        };
        let delta = glossy && (material.alpha == 0. || eta == 1.);
        compete = (!lights.areas.is_empty() || !lights.portals.is_empty())
            && !delta
            && s.sampling != BSDF;
        spread = if glossy {
            (spread + material.alpha).min(1.)
        } else {
            1.
        };
        if compete {
            let shadow = Visibility {
                diameter,
                spread,
                ..visibility
            };
            let mut direct = illumination(p, geom, lobe, next, s, lights, sky, shadow, seed);
            if eta > 0. {
                // Refraction starts on the opposite side of the geometric surface.
                direct = direct
                    + illumination(
                        hit - geom * EPS,
                        -geom,
                        lobe,
                        next,
                        s,
                        lights,
                        sky,
                        shadow,
                        seed,
                    );
            }
            if depth == 0 {
                result.direct = direct;
            }
            result.beauty = result.beauty + direct;
            if s.sampling == LIGHT && !dome && depth + 1 == s.depth {
                break;
            }
        }
        let (bounce, next) = lobe.sample(next, seed);
        if next == Vec3::ZERO || (eta == 0. && (geom.dot(bounce) <= 0. || normal.dot(bounce) <= 0.))
        {
            break;
        }
        previous_pdf = if compete && s.sampling == MIS {
            lobe.pdf(bounce)
        } else {
            0.
        };
        weight = next;
        previous_side = if geom.dot(bounce) >= 0. { geom } else { -geom };
        let origin = if geom.dot(bounce) >= 0. {
            p
        } else {
            hit - geom * EPS
        };
        ray = Ray::new(origin, bounce, EPS, f32::INFINITY);
    }
    if s.aov == 6 {
        result.beauty = result.direct;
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
    material_ids: &[u32],
    maps: Maps<'_>,
    world: &World<'_>,
    sky: &[Vec3],
    lights: Lights,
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
        let path = sample(
            i,
            s,
            materials,
            material_ids,
            maps,
            world,
            sky,
            lights,
            &mut seed,
        );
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
