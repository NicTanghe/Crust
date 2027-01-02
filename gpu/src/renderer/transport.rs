//! RGB light transport for CUDA Oxide.
use super::{
    Light, Lights, Material, World,
    environment::Sky,
    material::Scatter,
    mtlx::{GRAPH, Maps},
    sampler::Sequence,
    split::{self, Branches, Pending},
};
use crate::{ray::Ray, vec3::Vec3};

#[repr(C)]
#[derive(Clone, Copy, cuda_core::DeviceCopy)]
pub(crate) struct Settings {
    pub fog: super::volume::Fog,
    pub sampling: u32,
    pub rr: u32,
    pub rr_depth: u32,
    pub sampler: u32,
    pub frame: u32,
    pub split: u32,
    pub bounded: u32,
    pub cutouts: u32,
    pub aov: u32,
    pub sky_emission: Vec3,
    pub sky_pdf_scale: f32,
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
pub(crate) struct Pixel {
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
pub(super) fn random_bits(seed: &mut u32) -> u32 {
    *seed = seed.wrapping_mul(747796405).wrapping_add(2891336453);
    let word = ((*seed >> ((*seed >> 28) + 4)) ^ *seed).wrapping_mul(277803737);
    (word >> 22) ^ word
}

#[inline]
pub(super) fn random(seed: &mut u32) -> f32 {
    (random_bits(seed) >> 8) as f32 * (1.0 / 16777216.0)
}

#[inline]
pub(super) fn around(axis: Vec3, cos: f32, azimuth: f32) -> Vec3 {
    let helper = if axis.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
    let u = axis.cross(helper).normalize();
    let v = axis.cross(u);
    let phi = std::f32::consts::TAU * azimuth;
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
    fn blocked<const ANALYTIC: bool>(self, mut ray: Ray, seed: &mut u32) -> bool {
        if ANALYTIC || !self.cutouts {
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
            return if s.kind != 0 {
                selection / (4. * core::f32::consts::PI)
            } else {
                0.
            };
        }
        // A ray may reach the far side through a cutout. The cone sampler
        // only proposes the near surface, so that hit has no competitor.
        if s.kind != 0 && d > (s.light - p).dot(wi) {
            return 0.;
        }
        return selection / (core::f32::consts::TAU * sphere_span(s.radius, d2));
    }
    let projected = -s.light_normal.dot(wi) * s.edge_u.cross(s.edge_v).length();
    let projected = if s.kind != 0 {
        0.5 * projected.abs()
    } else {
        projected
    };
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
    fn sample(self, weight: Vec3, seq: Sequence, domain: u32, seed: &mut u32) -> (Vec3, Vec3) {
        if !self.glossy {
            let (u, v) = seq.pair(domain, seed);
            return self
                .material
                .sample_diffuse(self.view, self.n, weight, u, v);
        }
        if self.eta > 0. {
            let (out, g) = self
                .frame
                .glass_sample(self.view, self.eta, seq, domain, seed);
            return (out, weight * g);
        }
        let (out, g, c) = if self.material.alpha > 0. {
            let (u, v) = seq.pair(domain, seed);
            self.frame.reflection(self.view, self.bounded, u, v)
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

// A zero side marks a full-sphere medium vertex, including light-tree
// selection and the competing PDF replayed at a subsequent emitter hit.
trait Response: Copy {
    fn response(self, wi: Vec3, weight: Vec3) -> (Vec3, f32);
}
impl Response for Lobe {
    #[inline]
    fn response(self, wi: Vec3, weight: Vec3) -> (Vec3, f32) {
        self.eval(wi, weight)
    }
}
impl Response for super::volume::Phase {
    #[inline]
    fn response(self, wi: Vec3, weight: Vec3) -> (Vec3, f32) {
        let pdf = self.pdf(wi);
        (weight * pdf, pdf)
    }
}

#[inline]
fn illumination<const ANALYTIC: bool>(
    p: Vec3,
    side: Vec3,
    lobe: impl Response,
    weight: Vec3,
    settings: Settings,
    lights: Lights,
    sky: Sky<'_>,
    visibility: Visibility<'_>,
    bsdf_samples: f32,
    seq: Sequence,
    domain: u32,
    seed: &mut u32,
) -> Vec3 {
    let mut total = Vec3::ZERO;
    if !sky.table.is_empty() || !lights.portals.is_empty() {
        let q = sky.map_probability(lights, p, side);
        let wi = sky.sample(settings, lights, p, q, seq, domain, seed);
        if side == Vec3::ZERO || side.dot(wi) > 0. {
            let ray = Ray::new(p, wi, EPS, f32::INFINITY);
            let radiance = sky.radiance(settings, wi);
            let density = sky.pdf(settings, lights, ray, q, radiance);
            if density > 0.
                && lights.hit(ray, u32::MAX, true).0 == u32::MAX
                && !visibility.blocked::<ANALYTIC>(ray, seed)
            {
                let (f, bsdf) = lobe.response(wi, weight);
                let w = if settings.sampling == MIS {
                    power(density, bsdf_samples * bsdf)
                } else {
                    1.
                };
                total = settings.fog.shadow(
                    visibility.world.voxels,
                    ray,
                    product(radiance, f) * (w / density),
                    seed,
                );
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
    let (mut u, mut v) = seq.pair(domain + 1, seed);
    let (wi, d) = if s.radius == 0. {
        if s.kind != 0 && u + v > 1. {
            u = 1. - u;
            v = 1. - v;
        }
        let delta = s.light + s.edge_u * u + s.edge_v * v - p;
        let d = delta.length();
        if d <= EPS {
            return total;
        }
        (delta * (1. / d), d)
    } else {
        let delta = s.light - p;
        let d2 = delta.length_squared();
        let wi = if d2 <= s.radius * s.radius {
            if s.kind == 0 {
                return total;
            }
            around(Vec3::Z, 1. - 2. * u, v)
        } else {
            let span = sphere_span(s.radius, d2);
            around(delta * (1. / d2.sqrt()), 1. - u * span, v)
        };
        let d = sphere_distance(Ray::new(p, wi, EPS, f32::INFINITY), s.light, s.radius);
        if d < EPS || d == f32::INFINITY {
            return total;
        }
        (wi, d)
    };
    if side != Vec3::ZERO && side.dot(wi) <= 0. {
        return total;
    }
    let light = light_pdf(s, p, wi, d, pmf);
    if light <= 0. {
        return total;
    }
    let (f, bsdf) = lobe.response(wi, weight);
    let shadow = Ray::new(p, wi, EPS, d - EPS);
    if f == Vec3::ZERO
        || lights.hit(shadow, id, true).0 != u32::MAX
        || visibility.blocked::<ANALYTIC>(shadow, seed)
    {
        return total;
    }
    let w = if settings.sampling == MIS {
        power(light, bsdf_samples * bsdf)
    } else {
        1.
    };
    let radiance = if ANALYTIC || s.kind == 0 {
        s.emission
    } else {
        let point = p + wi * d;
        let outward = if s.radius > 0. {
            (point - s.light).normalize()
        } else {
            s.light_normal
        };
        let diameter = visibility.diameter + visibility.spread * d;
        if !visibility
            .maps
            .present(s.kind, point, -wi, outward, diameter, seed)
        {
            return total;
        }
        visibility
            .maps
            .emitted(s.kind, point, outward, -wi, diameter)
    };
    total
        + settings.fog.shadow(
            visibility.world.voxels,
            Ray::new(p, wi, 0., d),
            product(radiance, f) * (w / light),
            seed,
        )
}

#[inline(always)]
pub(super) fn sample<const ANALYTIC: bool, const SLOTS: usize>(
    i: u32,
    s: Settings,
    materials: &[Material],
    material_ids: &[u32],
    maps: Maps<'_>,
    world: &World<'_>,
    sky: Sky<'_>,
    lights: Lights,
    seq: Sequence,
    survival_boost: f32,
    seed: &mut u32,
    resume: Pending,
    branches: Branches,
) -> Pixel {
    let (mut ray, mut spread) = if resume.depth == 0 {
        let (jx, jy) = seq.pair(0, seed);
        let x = ((i % s.width) as f32 + jx) / s.width as f32;
        let y = 1. - ((i / s.width) as f32 + jy) / s.height as f32;
        let plane = s.lower_left + s.horizontal * x + s.vertical * y;
        let direction = plane.normalize();
        let spread = if maps.tiles.is_empty() {
            0.
        } else {
            0.5 * (s.horizontal.length() / s.width as f32 + s.vertical.length() / s.height as f32)
                / plane.length()
        };
        // USD clipping is measured along the optical axis, not along oblique rays.
        let cosine = direction.dot(s.forward);
        (
            Ray::new(s.eye, direction, s.near / cosine, s.far / cosine),
            spread,
        )
    } else {
        (
            Ray::new(resume.origin, resume.direction, EPS, f32::INFINITY),
            1.,
        )
    };
    let mut diameter = resume.diameter;
    let mut result = Pixel {
        beauty: Vec3::ZERO,
        direct: Vec3::ZERO,
    };
    let mut weight = if resume.depth == 0 {
        Vec3::new(1., 1., 1.)
    } else {
        resume.weight
    };
    // Carry a single probability scale across the queue. Split children
    // inherit the same pixel history and all prior eta corrections.
    let mut rr_scale = if resume.depth == 0 {
        survival_boost
    } else {
        resume.rr_scale
    };
    let mut previous_pdf = resume.density;
    let mut compete = resume.density >= 0.;
    let mut previous_side = resume.side;
    let dome = s.sky_width > 0;
    for depth in resume.depth..=s.depth {
        // Test a continuation exactly once, including a resumed split ray.
        // Leave the two MIS densities unchanged: survivors already carry 1/p.
        if s.rr != super::roulette::OFF
            && depth >= s.rr_depth
            && !super::roulette::survive(&mut weight, rr_scale, seed)
        {
            break;
        }
        let mut normal = Vec3::ZERO;
        let visibility = Visibility {
            world,
            maps,
            materials,
            ids: material_ids,
            cutouts: !ANALYTIC && s.cutouts != 0,
            diameter,
            spread,
        };
        let id = visibility.closest(&mut ray, &mut normal, seed);
        let data_pass = s.aov >= 1 && s.aov <= 3;
        let primary_light = depth == 0 && (data_pass || s.aov == 4 || s.aov == 5);
        let (source, leaf, light_t) = lights.hit(ray, u32::MAX, false);
        if s.fog.enabled != 0 && !data_pass {
            let segment = Ray {
                t_max: light_t,
                ..ray
            };
            let event = if world.voxels.is_empty() {
                s.fog.flight(segment, &mut weight, seed)
            } else {
                let mut glow = Vec3::ZERO;
                let collision =
                    s.fog
                        .track::<false>(world.voxels, segment, &mut weight, seed, &mut glow);
                if !primary_light {
                    result.beauty = result.beauty + glow;
                    if depth <= 1 {
                        result.direct = result.direct + glow;
                    }
                }
                collision
            };
            if weight == Vec3::ZERO {
                break;
            }
            if let Some(t) = event {
                if depth == s.depth || (depth == 0 && (s.aov == 4 || s.aov == 5)) {
                    break;
                }
                diameter += spread * t;
                spread = 1.;
                let p = ray.at(t);
                let phase = super::volume::Phase {
                    incoming: ray.direction,
                    g: s.fog.g,
                };
                let domain = 1 + depth * 5;
                compete = s.sampling != BSDF
                    && (!lights.areas.is_empty()
                        || !lights.portals.is_empty()
                        || !sky.table.is_empty());
                if compete {
                    let shadow = Visibility {
                        diameter,
                        spread,
                        ..visibility
                    };
                    let direct = illumination::<ANALYTIC>(
                        p,
                        Vec3::ZERO,
                        phase,
                        weight,
                        s,
                        lights,
                        sky,
                        shadow,
                        1.,
                        seq,
                        domain,
                        seed,
                    );
                    result.beauty = result.beauty + direct;
                    if depth == 0 {
                        result.direct = result.direct + direct;
                    }
                }
                let (u, v) = seq.pair(domain + 4, seed);
                let out = phase.sample(u, v);
                previous_pdf = if compete && s.sampling == MIS {
                    phase.pdf(out)
                } else {
                    0.
                };
                previous_side = Vec3::ZERO;
                ray = Ray::new(p, out, 0., f32::INFINITY);
                continue;
            }
        }
        let kind = if id == u32::MAX {
            0
        } else {
            materials[material_ids[id as usize] as usize].kind
        };
        let emitter = if ANALYTIC || source != u32::MAX {
            source
        } else {
            maps.source(kind)
        };
        if emitter != u32::MAX && !primary_light {
            let area = lights.areas[emitter as usize];
            let geometry = !ANALYTIC && area.kind != 0;
            if geometry || area.radius > 0. || area.light_normal.dot(ray.direction) < 0. {
                let t = if geometry { ray.t_max } else { light_t };
                let w = if compete {
                    let target = if geometry { area.leaf } else { leaf };
                    let pmf = lights.select(ray.origin, previous_side, 0., target).1;
                    let pdf = light_pdf(area, ray.origin, ray.direction, t, pmf);
                    if pdf <= 0. {
                        1.
                    } else if s.sampling == LIGHT {
                        0.
                    } else {
                        power(previous_pdf, pdf)
                    }
                } else {
                    1.
                };
                let radiance = if geometry {
                    maps.emitted(
                        kind,
                        ray.at(t),
                        normal.normalize(),
                        -ray.direction,
                        diameter + spread * t,
                    )
                } else {
                    area.emission
                };
                let emission = product(weight, radiance) * w;
                result.beauty = result.beauty + emission;
                if depth <= 1 {
                    result.direct = result.direct + emission;
                }
            }
        }
        // Analytic lights terminate a path. An EDF can also have a BSDF.
        if source != u32::MAX {
            break;
        }
        if id == u32::MAX {
            if dome && !primary_light {
                let radiance = sky.radiance(s, ray.direction);
                let pdf = if compete {
                    sky.pdf(
                        s,
                        lights,
                        ray,
                        sky.map_probability(lights, ray.origin, previous_side),
                        radiance,
                    )
                } else {
                    0.
                };
                let w = if pdf <= 0. {
                    1.
                } else if s.sampling == LIGHT {
                    0.
                } else {
                    power(previous_pdf, pdf)
                };
                let env = product(weight, radiance) * w;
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
        let event = if SLOTS != 0 && material.kind >= GRAPH {
            maps.scatter::<SLOTS>(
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
        compete = (!lights.areas.is_empty() || !lights.portals.is_empty() || !sky.table.is_empty())
            && !delta
            && s.sampling != BSDF;
        spread = if glossy {
            (spread + material.alpha).min(1.)
        } else {
            1.
        };
        // Only the first diffuse event in the first two vertices splits.
        // NEE is shared. The power heuristic compares n_i * p_i for each
        // technique, while the actual BSDF throughput is averaged over n_i.
        let n = if !glossy && depth < 2 {
            branches.count
        } else {
            1
        };
        // Independent, stable domains for sky, area, transmission side and BSDF.
        let domain = 1 + depth * 5;
        if compete {
            let shadow = Visibility {
                diameter,
                spread,
                ..visibility
            };
            let mut direct = illumination::<ANALYTIC>(
                p, geom, lobe, next, s, lights, sky, shadow, n as f32, seq, domain, seed,
            );
            if eta > 0. {
                // Refraction starts on the opposite side of the geometric surface.
                direct = direct
                    + illumination::<ANALYTIC>(
                        hit - geom * EPS,
                        -geom,
                        lobe,
                        next,
                        s,
                        lights,
                        sky,
                        shadow,
                        n as f32,
                        seq,
                        domain + 2,
                        seed,
                    );
            }
            if depth == 0 {
                result.direct = result.direct + direct;
            }
            result.beauty = result.beauty + direct;
            if s.sampling == LIGHT && !dome && depth + 1 == s.depth {
                break;
            }
        }
        if n > 1 {
            let (u, v) = seq.pair(domain + 4, seed);
            let base = random_bits(seed);
            for j in 0..n {
                let (x, y) = split::rotated(u, v, j, n);
                let (out, throughput) = material.sample_diffuse(view, normal, next, x, y);
                if throughput != Vec3::ZERO && geom.dot(out) > 0. && normal.dot(out) > 0. {
                    let density = if !compete {
                        -1.
                    } else if s.sampling == MIS {
                        n as f32 * lobe.pdf(out)
                    } else {
                        0.
                    };
                    branches.store(
                        j,
                        Pending {
                            origin: p,
                            depth: depth + 1,
                            direction: out,
                            seed: split::branch_seed(base, j),
                            weight: throughput * (1. / n as f32),
                            diameter,
                            side: geom,
                            density,
                            // Undo branch averaging for survival probability only.
                            rr_scale: rr_scale * n as f32,
                        },
                    );
                }
            }
            break;
        }
        let (bounce, next) = lobe.sample(next, seq, domain + 4, seed);
        if next == Vec3::ZERO || (eta == 0. && (geom.dot(bounce) <= 0. || normal.dot(bounce) <= 0.))
        {
            break;
        }
        previous_pdf = if compete && s.sampling == MIS {
            lobe.pdf(bounce)
        } else {
            0.
        };
        rr_scale = super::roulette::transmitted_scale(rr_scale, eta, normal.dot(bounce));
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
pub(super) fn integrate<const ANALYTIC: bool, const SLOTS: usize>(
    i: u32,
    samples: &[u32],
    survival_boost: f32,
    branch: u32,
    s: Settings,
    materials: &[Material],
    material_ids: &[u32],
    maps: Maps<'_>,
    world: &World<'_>,
    sky: Sky<'_>,
    lights: Lights,
    start: u64,
    end: u64,
    resume: Pending,
    branches: Branches,
) -> Pixel {
    let mut sum = Pixel {
        beauty: Vec3::ZERO,
        direct: Vec3::ZERO,
    };
    for k in start..end {
        let mut seed = if resume.depth == 0 {
            i ^ s.frame.wrapping_mul(0x632be5ab)
                ^ (k as u32).wrapping_mul(0x9e3779b9)
                ^ ((k >> 32) as u32).wrapping_mul(0x85ebca6b)
        } else {
            resume.seed
        };
        let path = sample::<ANALYTIC, SLOTS>(
            i,
            s,
            materials,
            material_ids,
            maps,
            world,
            sky,
            lights,
            Sequence::new(samples, i % s.width, i / s.width, s.frame, k, branch),
            survival_boost,
            &mut seed,
            resume,
            branches,
        );
        sum.beauty = sum.beauty + path.beauty;
        sum.direct = sum.direct + path.direct;
    }
    sum
}

impl Sum {
    #[inline]
    pub(super) fn add(&mut self, sum: Pixel) {
        self.r += sum.beauty.x as f64;
        self.g += sum.beauty.y as f64;
        self.b += sum.beauty.z as f64;
        self.dr += sum.direct.x as f64;
        self.dg += sum.direct.y as f64;
        self.db += sum.direct.z as f64;
    }
}
