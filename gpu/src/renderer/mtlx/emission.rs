//! Compile only the EDF dependencies so light samples never run the BSDF.
use super::*;
use crate::{
    Result,
    renderer::{Light, Surface},
};
use crust_core::Vec3A;
use crust_core::mtlx::{Closures, Program, ShadeCtx};

#[repr(C)]
#[derive(Clone, Copy, cuda_core::DeviceCopy)]
pub(crate) struct Term {
    color: u32,
    weight: u32,
    normal: u32,
    grazing: u32,
    exponent: u32,
}

#[repr(C)]
#[derive(Clone, Copy, cuda_core::DeviceCopy)]
pub(super) struct Edf {
    first: u32,
    count: u32,
    terms: u32,
    len: u32,
    // Exact radiance for constant EDFs, selection estimate for varying ones.
    estimate: Vec3,
}

#[inline]
fn clean(v: Vec3) -> Vec3 {
    let f = |x: f32| if x >= 0. && x < f32::INFINITY { x } else { 0. };
    Vec3::new(f(v.x), f(v.y), f(v.z))
}

impl Term {
    #[inline]
    fn eval(self, read: impl Fn(u32) -> Vec3, cos: f32) -> Vec3 {
        let mut r = product(clean(read(self.color)), clean(read(self.weight)));
        if self.exponent != u32::MAX {
            let k = (1. - cos)
                .max(0.)
                .min(1.)
                .powf(read(self.exponent).x.max(0.));
            r = product(
                r,
                clean(read(self.normal)) * (1. - k) + clean(read(self.grazing)) * k,
            );
        }
        clean(r)
    }
}

impl Atlas {
    pub(super) fn edf(&mut self, program: &Program, closures: &Closures) -> Result<Edf> {
        if closures.emission.is_empty() {
            return Ok(Edf::EMPTY);
        }
        let mut only = Closures {
            emission: closures.emission.clone(),
            ..Default::default()
        };
        let mut roots = Vec::new();
        only.for_each_slot(|s| roots.push(*s));
        let (p, map) = program.optimize(&roots);
        roots.clear();
        only.for_each_slot(|s| {
            *s = map[*s as usize].unwrap();
            roots.push(*s);
        });
        let mut terms: Vec<_> = only
            .emission
            .iter()
            .map(|e| Term {
                color: e.color,
                weight: e.weight,
                normal: e.falloff.map_or(0, |f| f.color0),
                grazing: e.falloff.map_or(0, |f| f.color90),
                exponent: e.falloff.map_or(u32::MAX, |f| f.exponent),
            })
            .collect();
        let constant = p.ops.is_empty() && terms.iter().all(|e| e.exponent == u32::MAX);
        let mut slots = Vec::new();
        let mut estimate = Vec3::ZERO;
        // A small stratified estimate sets the tree weight only. Evaluate
        // actual radiance at the sampled point on both sides of MIS.
        let steps = if constant { 1 } else { 4 };
        for i in 0..steps {
            let uv = (
                (i as f32 + 0.5) / steps as f32,
                ((i * 3 % steps) as f32 + 0.5) / steps as f32,
            );
            p.eval(
                &ShadeCtx {
                    uv,
                    normal: Vec3A::Z,
                    tangent: Vec3A::X,
                    view: -Vec3A::Z,
                    position: Vec3A::ZERO,
                    uv_width: 0.,
                    curve: None,
                    primvars: &[],
                },
                &mut slots,
            );
            for &term in &terms {
                estimate = estimate
                    + term.eval(
                        |id| {
                            let v = slots[id as usize].rgb();
                            Vec3::new(v.x, v.y, v.z)
                        },
                        uv.0,
                    ) * (1. / steps as f32);
            }
        }
        if constant {
            return Ok(Edf {
                estimate,
                ..Edf::EMPTY
            });
        }
        let (first, count, regs) = self.compile(&p, &Closures::default(), &roots)?;
        if count == 0 {
            return Err("Emission requires a native MaterialX graph".into());
        }
        for e in &mut terms {
            e.color = regs[e.color as usize];
            e.weight = regs[e.weight as usize];
            if e.exponent != u32::MAX {
                e.normal = regs[e.normal as usize];
                e.grazing = regs[e.grazing as usize];
                e.exponent = regs[e.exponent as usize];
            }
        }
        let start = self.terms.len() as u32;
        self.terms.extend_from_slice(&terms);
        Ok(Edf {
            first,
            count,
            terms: start,
            len: terms.len() as u32,
            estimate: if estimate == Vec3::ZERO {
                WHITE
            } else {
                estimate
            },
        })
    }

    pub(crate) fn register_emitters(
        &mut self,
        objects: &[Surface],
        lights: &mut Vec<Light>,
    ) -> Result<()> {
        for obj in objects {
            let kind = obj.material.kind;
            if kind < GRAPH {
                continue;
            }
            let chart = &mut self.charts[(kind - GRAPH) as usize];
            let emission = chart.edf.estimate;
            if emission == Vec3::ZERO {
                continue;
            }
            let (edge_u, edge_v, light_normal) = if obj.radius > 0. {
                (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO)
            } else {
                let u = obj.b - obj.a;
                let v = obj.c - obj.a;
                let Some(n) = u.cross(v).try_normalize() else {
                    continue;
                };
                (u, v, n)
            };
            chart.source = lights.len().try_into()?;
            lights.push(Light {
                kind,
                leaf: 0,
                light: obj.a,
                radius: obj.radius,
                edge_u,
                edge_v,
                light_normal,
                emission,
            });
        }
        Ok(())
    }
}

impl Maps<'_> {
    #[inline]
    pub(in crate::renderer) fn source(self, kind: u32) -> u32 {
        if kind < GRAPH {
            u32::MAX
        } else {
            self.charts[(kind - GRAPH) as usize].source
        }
    }

    #[inline]
    pub(in crate::renderer) fn emitted(
        self,
        kind: u32,
        hit: Vec3,
        outward: Vec3,
        view: Vec3,
        diameter: f32,
    ) -> Vec3 {
        let mut chart = self.charts[(kind - GRAPH) as usize];
        let edf = chart.edf;
        if edf.count == 0 {
            return edf.estimate;
        }
        let (u, v, t) = chart.coordinates(hit, outward);
        let footprint = chart.footprint(outward, t, view, diameter);
        chart.first = edf.first;
        chart.count = edf.count;
        let mut slots = Slots::<{ LOCAL as usize }>::new(self.spill);
        let n = if view.dot(outward) < 0. {
            -outward
        } else {
            outward
        };
        self.evaluate(chart, &mut slots, hit, view, n, t, u, v, footprint);
        let mut sum = Vec3::ZERO;
        for i in 0..edf.len {
            let term = self.terms[(edf.terms + i) as usize];
            sum = sum + term.eval(|id| slots.read(id).rgb(), n.dot(view));
        }
        sum
    }
}

impl Edf {
    const EMPTY: Self = Self {
        first: 0,
        count: 0,
        terms: 0,
        len: 0,
        estimate: Vec3::ZERO,
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer::{BSDF, Builder, LIGHT, MIS, render_lit};

    #[test]
    fn cuda_emissive_geometry_agrees_across_sampling_modes() -> Result<()> {
        let scene = crate::scene::load_full(
            std::path::Path::new("../samples/materialx_emission.usda"),
            8,
        )?;
        let mut s = scene.settings;
        assert_eq!(s.sky_width, 0);
        assert_eq!(scene.lights.len(), 3);
        assert!(scene.lights.iter().all(|l| l.kind >= GRAPH));
        assert_eq!(scene.lights.iter().filter(|l| l.radius > 0.).count(), 1);
        assert!(!scene.atlas.terms.is_empty());
        // Keep only the two panel triangles and the striped sphere above
        // a white receiver. All pixels sample the same point on the plane.
        let mut objects: Vec<_> = scene
            .objects
            .iter()
            .copied()
            .filter(|o| scene.lights.iter().any(|l| l.kind == o.material.kind))
            .collect();
        assert_eq!(objects.len(), 3);
        objects.push(Surface {
            a: Vec3::new(-5., 0., -5.),
            b: Vec3::new(0., 0., 5.),
            c: Vec3::new(5., 0., -5.),
            radius: 0.,
            material: Material {
                kind: MATTE,
                color: WHITE,
                alpha: 0.,
                ior: 0.,
                f82: Vec3::ZERO,
                diffuse_roughness: 0.,
            },
        });
        s.eye = Vec3::Y;
        s.forward = -Vec3::Y;
        s.lower_left = s.forward;
        s.horizontal = Vec3::ZERO;
        s.vertical = Vec3::ZERO;
        s.near = 0.01;
        s.far = 20.;
        s.width = 64;
        s.height = 64;
        s.samples = 96;
        s.depth = 1;
        let mut means = [Vec3::ZERO; 3];
        for mode in [MIS, LIGHT, BSDF] {
            s.sampling = mode;
            render_lit(
                s,
                &objects,
                &scene.sky,
                &scene.atlas,
                &scene.lights,
                &[],
                Builder::Msah,
                false,
                |sums, n| {
                    let mut total = Vec3::ZERO;
                    for p in sums {
                        let direct = p.average(n, true);
                        assert_eq!(direct, p.average(n, false));
                        total = total + direct;
                    }
                    means[mode as usize] = total * (1. / sums.len() as f32);
                    Ok(false)
                },
            )?;
        }
        let reference = means[BSDF as usize];
        assert!(reference.x > 0.5 && reference.z > 0.22, "{means:?}");
        for mean in means {
            assert!((mean - reference).length() < 0.035, "{means:?}");
        }
        // Hit the panel directly. Its EDF is unclamped and has no BSDF.
        s.eye = Vec3::new(-0.4, 1., 0.2);
        s.forward = Vec3::Y;
        s.lower_left = s.forward;
        s.samples = 1;
        render_lit(
            s,
            &objects,
            &scene.sky,
            &scene.atlas,
            &scene.lights,
            &[],
            Builder::Msah,
            false,
            |sums, n| {
                assert_eq!(sums[0].average(n, false), Vec3::new(10., 5., 1.5));
                Ok(false)
            },
        )?;
        Ok(())
    }
}
