//! Host-built light tree. The same preorder supports importance sampling,
//! reverse PMF queries and stackless visibility traversal.
use super::{
    Ray, Vec3, bvh,
    transport::{EPS, sphere_distance},
};
use crust_core::{LightBounds, LightTree, Vec3A};

#[repr(C)]
#[derive(Clone, Copy, cuda_core::DeviceCopy)]
pub(crate) struct Light {
    // Zero for an analytic light, otherwise a MaterialX chart in the geometry BVH.
    pub kind: u32,
    pub leaf: u32,
    pub light: Vec3,
    pub radius: f32,
    pub edge_u: Vec3,
    pub edge_v: Vec3,
    pub light_normal: Vec3,
    pub emission: Vec3,
}

impl Light {
    fn bounds(self) -> LightBounds {
        let v = |p: Vec3| Vec3A::new(p.x, p.y, p.z);
        let p = v(self.light);
        let (min, max, w, cos_theta_o, area) = if self.radius > 0. {
            let r = Vec3A::splat(self.radius);
            (
                p - r,
                p + r,
                Vec3A::Z,
                -1.,
                4. * core::f32::consts::PI * self.radius * self.radius,
            )
        } else {
            let u = v(self.edge_u);
            let d = v(self.edge_v);
            if self.kind != 0 {
                (
                    p.min(p + u).min(p + d),
                    p.max(p + u).max(p + d),
                    Vec3A::Z,
                    -1.,
                    u.cross(d).length(),
                )
            } else {
                (
                    p + u.min(Vec3A::ZERO) + d.min(Vec3A::ZERO),
                    p + u.max(Vec3A::ZERO) + d.max(Vec3A::ZERO),
                    v(self.light_normal),
                    1.,
                    u.cross(d).length(),
                )
            }
        };
        let y = self.emission.dot(Vec3::new(0.2126, 0.7152, 0.0722));
        LightBounds {
            min,
            max,
            w,
            cos_theta_o,
            phi: y.max(0.) * area * core::f32::consts::PI,
            cos_theta_e: 0.,
            two_sided: false,
        }
    }

    #[inline]
    fn distance(self, ray: Ray) -> f32 {
        if self.kind != 0 {
            return f32::INFINITY;
        }
        if self.radius > 0. {
            return sphere_distance(ray, self.light, self.radius);
        }
        ray.triangle_distance(self.light, self.edge_u, self.edge_v)
            .min(ray.triangle_distance(
                self.light + self.edge_u + self.edge_v,
                -self.edge_u,
                -self.edge_v,
            ))
    }
}

#[repr(C)]
#[derive(Clone, Copy, cuda_core::DeviceCopy)]
pub(crate) struct LightNode {
    lo: Vec3,
    phi: f32,
    hi: Vec3,
    cone: f32,
    axis: Vec3,
    index: u32,
    end: u32,
    radius: f32,
    analytic: u32,
}

pub(super) fn build(lights: &[Light]) -> Vec<LightNode> {
    let bounds: Vec<_> = lights
        .iter()
        .enumerate()
        .map(|(i, l)| (i, l.bounds()))
        .collect();
    let Some(tree) = LightTree::build(lights.len(), &bounds) else {
        return Vec::new();
    };
    let v = |p: Vec3A| Vec3::new(p.x, p.y, p.z);
    let mut nodes: Vec<_> = tree
        .preorder()
        .map(|(b, leaf, index)| LightNode {
            lo: v(b.min),
            hi: v(b.max),
            phi: b.phi,
            axis: v(b.w),
            cone: b.cos_theta_o,
            radius: 0.5 * (b.max - b.min).length(),
            index,
            end: if leaf { 1 } else { 0 },
            analytic: (leaf && lights[index as usize].kind == 0) as u32,
        })
        .collect();
    // An interior index points to its right child. Each subtree occupies
    // [node, end), so a hit leaf is also its own reverse lookup key.
    for i in (0..nodes.len()).rev() {
        nodes[i].end = if nodes[i].end == 1 {
            i as u32 + 1
        } else {
            let right = nodes[nodes[i].index as usize];
            nodes[i].analytic = nodes[i + 1].analytic | right.analytic;
            right.end
        };
    }
    nodes
}

#[inline]
fn cos_difference(a: f32, b: f32) -> f32 {
    if a >= b {
        1.
    } else {
        a * b + ((1. - a * a).max(0.) * (1. - b * b).max(0.)).sqrt()
    }
}

impl LightNode {
    #[inline]
    fn importance(self, p: Vec3, side: Vec3) -> f32 {
        let delta = p - (self.lo + self.hi) * 0.5;
        let d2 = delta.length_squared();
        let base = self.phi / d2.max(self.radius).max(1e-20);
        if d2 <= self.radius * self.radius {
            return base;
        }
        let wi = delta * (1. / d2.sqrt());
        let bound = (1. - self.radius * self.radius / d2).max(0.).sqrt();
        let emit = cos_difference(cos_difference(self.axis.dot(wi), self.cone), bound);
        let receive = if side == Vec3::ZERO {
            1.
        } else {
            cos_difference(-side.dot(wi), bound)
        };
        base * emit.max(0.) * receive.max(0.)
    }

    #[inline]
    fn intersects(self, ray: Ray, inv: Vec3) -> bool {
        let mut a = ray.t_min;
        let mut b = ray.t_max;
        bvh::slab(
            ray.origin.x,
            inv.x,
            self.lo.x - EPS,
            self.hi.x + EPS,
            &mut a,
            &mut b,
        );
        bvh::slab(
            ray.origin.y,
            inv.y,
            self.lo.y - EPS,
            self.hi.y + EPS,
            &mut a,
            &mut b,
        );
        bvh::slab(
            ray.origin.z,
            inv.z,
            self.lo.z - EPS,
            self.hi.z + EPS,
            &mut a,
            &mut b,
        );
        a <= b && a < ray.t_max
    }
}

#[derive(Clone, Copy)]
pub(super) struct Lights<'a> {
    pub areas: &'a [Light],
    pub nodes: &'a [LightNode],
    pub portals: &'a [Portal],
}

impl Lights<'_> {
    /// A target of MAX samples a new light. Otherwise replay the same walk
    /// for the leaf reached by a BSDF ray, with identical receiver inputs.
    #[inline]
    pub fn select(self, p: Vec3, side: Vec3, mut u: f32, target: u32) -> (u32, f32) {
        if self.areas.len() == 1 {
            return (0, 1.);
        }
        let mut i = 0;
        let mut pmf = 1.;
        loop {
            let n = self.nodes[i as usize];
            if n.end == i + 1 {
                return (n.index, pmf);
            }
            let left = self.nodes[(i + 1) as usize];
            let right = self.nodes[n.index as usize];
            let a = left.importance(p, side);
            let b = right.importance(p, side);
            let prob = if a + b > 0. { a / (a + b) } else { 0.5 };
            let first = if target == u32::MAX {
                u < prob
            } else {
                target < n.index
            };
            let q = if first { prob } else { 1. - prob };
            if q <= 0. {
                return (0, 0.);
            }
            pmf *= q;
            if target == u32::MAX {
                u = ((if first { u } else { u - prob }) / q).min(0.99999994);
            }
            i = if first { i + 1 } else { n.index };
        }
    }

    /// The selected source is excluded from shadow tests. Other emitters
    /// can block it, including the back of a one-sided rectangle.
    #[inline]
    pub fn hit(self, mut ray: Ray, skip: u32, any: bool) -> (u32, u32, f32) {
        let mut id = u32::MAX;
        let mut leaf = 0;
        if self.areas.len() == 1 && skip != 0 {
            let t = self.areas[0].distance(ray);
            if t >= ray.t_min && t < ray.t_max {
                return (0, 0, t);
            }
        }
        let v = ray.direction;
        let inv = Vec3::new(bvh::inverse(v.x), bvh::inverse(v.y), bvh::inverse(v.z));
        let mut i = 0;
        while (i as usize) < self.nodes.len() {
            let n = self.nodes[i as usize];
            // The geometry BVH already handles visibility and stochastic
            // coverage for emissive surfaces. Skip entire mesh subtrees.
            if n.analytic == 0 {
                i = n.end;
                continue;
            }
            if n.end != i + 1 {
                i = if n.intersects(ray, inv) { i + 1 } else { n.end };
                continue;
            }
            if n.index != skip {
                let t = self.areas[n.index as usize].distance(ray);
                if t >= ray.t_min && t < ray.t_max {
                    if any {
                        return (n.index, i, t);
                    }
                    id = n.index;
                    leaf = i;
                    ray.t_max = t;
                }
            }
            i += 1;
        }
        (id, leaf, ray.t_max)
    }

    /// Uniform mixture over rectangles. Overlapping portals all contribute
    /// density for a given direction, even when only one was sampled.
    #[inline]
    pub fn portal_pdf(self, ray: Ray) -> f32 {
        if self.portals.is_empty() {
            return 0.;
        }
        let mut sum = 0.;
        for portal in self.portals {
            let d = ray
                .triangle_distance(portal.p, portal.u, portal.v)
                .min(ray.triangle_distance(portal.p + portal.u + portal.v, -portal.u, -portal.v));
            if d >= ray.t_min && d < f32::INFINITY {
                sum += d * d / portal.u.cross(portal.v).dot(ray.direction).abs();
            }
        }
        sum / self.portals.len() as f32
    }
}

/// Retain the preorder index for reverse MIS queries on geometry hits.
pub(super) fn set_leaves(areas: &mut [Light], nodes: &[LightNode]) {
    for (i, n) in nodes.iter().enumerate() {
        if n.end == i as u32 + 1 {
            areas[n.index as usize].leaf = i as u32;
        }
    }
}

/// A non-emitting, two-sided world-space window for sampling the dome.
#[repr(C)]
#[derive(Clone, Copy, cuda_core::DeviceCopy)]
pub(crate) struct Portal {
    pub p: Vec3,
    pub u: Vec3,
    pub v: Vec3,
}

impl std::str::FromStr for Portal {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        let values = s
            .split(',')
            .map(|x| x.trim().parse::<f32>())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;
        if values.len() != 9 || !values.iter().all(|x| x.is_finite()) {
            return Err("--portal expects x,y,z,ux,uy,uz,vx,vy,vz".into());
        }
        let v = |i: usize| Vec3::new(values[i], values[i + 1], values[i + 2]);
        let portal = Self {
            p: v(0),
            u: v(3),
            v: v(6),
        };
        let area = portal.u.cross(portal.v).length();
        if area < 1e-7 || !area.is_finite() {
            return Err("Degenerate portal".into());
        }
        Ok(portal)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Result,
        renderer::{
            BSDF, Builder, LIGHT, MIS, Material, Surface, material::MATTE, mtlx::Atlas, render_lit,
        },
    };
    const WHITE: Vec3 = Vec3::new(1., 1., 1.);
    fn sphere(p: Vec3, r: f32, c: Vec3) -> Light {
        Light {
            kind: 0,
            leaf: 0,
            light: p,
            radius: r,
            emission: c,
            edge_u: Vec3::ZERO,
            edge_v: Vec3::ZERO,
            light_normal: Vec3::ZERO,
        }
    }

    #[test]
    fn tree_replays_selection_and_finds_nearest_blocker() {
        let areas: Vec<_> = (0..257)
            .map(|i| {
                sphere(
                    Vec3::new(
                        (i % 17) as f32 - 8.,
                        (i / 17) as f32 - 7.,
                        2. + (i % 5) as f32,
                    ),
                    0.2,
                    WHITE,
                )
            })
            .collect();
        let nodes = build(&areas);
        let lights = Lights {
            areas: &areas,
            nodes: &nodes,
            portals: &[],
        };
        let mut sum = 0.;
        let mut leaves = vec![0; areas.len()];
        for (i, n) in nodes.iter().enumerate() {
            if n.end == i as u32 + 1 {
                leaves[n.index as usize] = i as u32;
                let (id, pmf) = lights.select(Vec3::ZERO, Vec3::Z, 0., i as u32);
                assert_eq!(id, n.index);
                sum += pmf;
            }
        }
        assert!((sum - 1.).abs() < 1e-5);
        for i in 0..4096 {
            let (id, p) = lights.select(Vec3::ZERO, Vec3::Z, i as f32 / 4096., u32::MAX);
            assert_eq!(
                lights.select(Vec3::ZERO, Vec3::Z, 0., leaves[id as usize]),
                (id, p)
            );
        }
        for area in &areas {
            let ray = Ray::new(Vec3::ZERO, area.light.normalize(), EPS, f32::INFINITY);
            let mut reference = f32::INFINITY;
            for a in &areas {
                let t = a.distance(ray);
                if t >= EPS {
                    reference = reference.min(t);
                }
            }
            assert_eq!(lights.hit(ray, u32::MAX, false).2, reference);
        }
        let pair = [
            sphere(Vec3::Z * 4., 0.4, WHITE),
            sphere(Vec3::Z * 2., 0.2, WHITE),
        ];
        let nodes = build(&pair);
        let pair = Lights {
            areas: &pair,
            nodes: &nodes,
            portals: &[],
        };
        let ray = Ray::new(Vec3::ZERO, Vec3::Z, EPS, 3.6);
        assert_eq!(pair.hit(ray, 0, true).0, 1);
        assert_eq!(pair.hit(ray, 1, true).0, u32::MAX);
    }

    #[test]
    fn cuda_multiple_lights_and_overlapping_portals() -> Result<()> {
        let scene = crate::scene::load_full(
            std::path::Path::new("../samples/materialx_light_tree.usda"),
            2,
        )?;
        assert_eq!(scene.lights.len(), 3);
        assert_eq!(scene.lights.iter().filter(|l| l.radius == 0.).count(), 1);
        let mut s = scene.settings;
        s.width = 64;
        s.height = 64;
        s.samples = 48;
        s.depth = 1;
        s.eye = Vec3::ZERO;
        s.forward = -Vec3::Z;
        s.lower_left = -Vec3::Z;
        s.horizontal = Vec3::ZERO;
        s.vertical = Vec3::ZERO;
        s.near = 0.01;
        s.far = 20.;
        let plane = Surface {
            a: Vec3::new(-4., -4., -2.),
            b: Vec3::new(4., -4., -2.),
            c: Vec3::new(0., 4., -2.),
            radius: 0.,
            material: Material {
                kind: MATTE,
                color: WHITE,
                alpha: 0.,
                ior: 0.,
                f82: Vec3::ZERO,
                diffuse_roughness: 0.,
            },
        };
        let sources = [
            sphere(Vec3::new(-0.6, 0., -1.2 + EPS), 0.35, Vec3::X),
            sphere(Vec3::new(0.6, 0., -1.2 + EPS), 0.25, Vec3::Y),
            sphere(Vec3::new(0., 0.6, -1.2 + EPS), 0.3, Vec3::Z),
        ];
        let portal: Portal = "-1,-1,-1,2,0,0,0,2,0".parse()?;
        let windows = [portal, portal];
        for mode in [MIS, LIGHT, BSDF] {
            s.sampling = mode;
            for dome in [false, true] {
                s.sky_width = dome as u32;
                s.sky_height = s.sky_width;
                s.sky_emission = WHITE;
                let (areas, portals, expected) = if dome {
                    (&[][..], &windows[..], WHITE)
                } else {
                    (
                        &sources[..],
                        &[][..],
                        Vec3::new(0.35 * 0.35, 0.25 * 0.25, 0.3 * 0.3) * 0.8,
                    )
                };
                render_lit(
                    s,
                    &[plane],
                    &[WHITE],
                    &Atlas::default(),
                    areas,
                    portals,
                    Builder::Msah,
                    false,
                    |sums, n| {
                        let mut sum = Vec3::ZERO;
                        for p in sums {
                            sum = sum + p.average(n, false);
                        }
                        let mean = sum * (1. / sums.len() as f32);
                        assert!(
                            (mean - expected).length() < 0.006,
                            "mode {mode}, dome {dome}: {mean:?} vs {expected:?}"
                        );
                        Ok(false)
                    },
                )?;
            }
        }
        Ok(())
    }
}
