//! Evaluate only the MaterialX nodes needed to decide surface presence.
use super::*;
use crate::Result;
use crust_core::mtlx::{Closures, Program};

#[derive(Clone, Copy, cuda_core::DeviceCopy)]
#[repr(C)]
pub(super) struct Coverage {
    first: u32,
    count: u32,
    slot: u32,
    constant: f32,
    cells: u32,
    edge: f32,
}

impl Atlas {
    pub(super) fn coverage(&mut self, program: &Program, root: Option<u32>) -> Result<Coverage> {
        let mut coverage = Coverage {
            first: 0,
            cells: 0,
            edge: 0.,
            count: 0,
            slot: 0,
            constant: 1.,
        };
        if let Some(slot) = root {
            let (mask, remap) = program.optimize(&[slot]);
            let output = remap[slot as usize].ok_or("Missing opacity output")?;
            if let Some(value) = mask.consts.get(output as usize) {
                let x = value.x();
                if x.is_finite() {
                    coverage.constant = x.clamp(0., 1.);
                }
            } else {
                let (first, count, registers) =
                    self.compile(&mask, &Closures::default(), &[output])?;
                if count == 0 {
                    return Err("Opacity requires a supported native MaterialX graph".into());
                }
                let (cells, edge) = self.micromap(&mask, output, first, count);
                coverage = Coverage {
                    cells,
                    edge,
                    first,
                    count,
                    slot: registers[output as usize],
                    constant: 1.,
                };
            }
        }
        Ok(coverage)
    }

    pub(crate) fn has_cutouts(&self) -> bool {
        self.charts
            .iter()
            .any(|c| c.coverage.count != 0 || c.coverage.constant < 1.)
    }
}

impl Maps<'_> {
    #[inline]
    pub(in crate::renderer) fn present(
        self,
        kind: u32,
        hit: Vec3,
        view: Vec3,
        normal: Vec3,
        diameter: f32,
        seed: &mut u32,
    ) -> bool {
        if kind < GRAPH {
            return true;
        }
        let mut chart = self.charts[(kind - GRAPH) as usize];
        let mask = chart.coverage;
        let opacity = if mask.count == 0 {
            mask.constant
        } else {
            let outward = normal.normalize();
            let n = if outward.dot(view) < 0. {
                -outward
            } else {
                outward
            };
            let (u, v, t) = chart.coordinates(hit, outward);
            let footprint = chart.footprint(outward, t, view, diameter);
            if mask.cells != 0 && footprint.level_zero(mask.edge) {
                let state = self.cell(mask.cells, u, v);
                if state != 0 {
                    return state == 2;
                }
            }
            chart.first = mask.first;
            chart.count = mask.count;
            let mut slots = Slots::<{ LOCAL as usize }>::new(self.spill);
            self.evaluate(chart, &mut slots, hit, view, n, t, u, v, footprint);
            slots.read(mask.slot).0[0]
        };
        // A mask consumes no random numbers. Fractional coverage samples
        // a binary surface, so surviving paths retain their full weight.
        !opacity.is_finite() || opacity >= 1. || (opacity > 0. && random(seed) < opacity)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        renderer::{Builder, Surface, render_scene},
        scene,
    };
    use std::path::Path;

    fn render(s: crate::scene::Fixture, objects: &[Surface], maps: &Atlas) -> Result<Vec<Vec3>> {
        let mut pixels = Vec::new();
        render_scene(s, objects, &[], maps, Builder::Msah, false, |sums, n| {
            pixels = sums.iter().map(|p| p.average(n, false)).collect();
            Ok(false)
        })?;
        Ok(pixels)
    }

    #[test]
    fn cuda_mask_and_fractional_visibility() -> Result<()> {
        let (mut s, objects, _, maps) =
            scene::load_scene(Path::new("../samples/materialx_cutout.usda"), 64)?;
        assert_eq!(s.cutouts, 1);
        s.sky_width = 0;
        s.source.radius = -1.;
        s.aov = 1;
        s.width = 160;
        s.height = 80;
        s.samples = 4;
        s.depth = 1;
        let pixels = render(s, &objects, &maps)?;
        // Adjacent cell centres on the glTF card, above the horizon.
        let hole = pixels[22 * 160 + 6];
        let solid = pixels[22 * 160 + 11];
        assert_eq!(hole, Vec3::ZERO);
        assert!(
            (solid - Vec3::new(0.25, 0.55, 0.15)).length() < 1e-4,
            "{solid:?}"
        );

        let ghost = objects
            .iter()
            .find(|p| p.radius > 0. && p.a.x.abs() < 0.1)
            .unwrap();
        // Both intersections are tested independently. The miss probability
        // through a closed sphere is (1 - 0.4)^2.
        s.eye = ghost.a + Vec3::Z * 3.;
        s.forward = -Vec3::Z;
        s.lower_left = s.forward;
        s.horizontal = Vec3::ZERO;
        s.vertical = Vec3::ZERO;
        s.width = 128;
        s.height = 64;
        let pixels = render(s, &[*ghost], &maps)?;
        let coverage = pixels.iter().map(|p| p.x).sum::<f32>() / (0.8 * pixels.len() as f32);
        assert!((coverage - 0.64).abs() < 0.015, "coverage {coverage}");
        Ok(())
    }

    #[test]
    fn cuda_shadow_transmittance_and_depth_budget() -> Result<()> {
        let (mut s, objects, _, mut maps) =
            scene::load_scene(Path::new("../samples/materialx_cutout.usda"), 64)?;
        let mut ghost = *objects
            .iter()
            .find(|p| p.radius > 0. && p.a.x.abs() < 0.1)
            .unwrap();
        let chart = (ghost.material.kind - GRAPH) as usize;
        let mut matte = *objects.iter().find(|p| p.material.kind < GRAPH).unwrap();
        matte.material.kind = MATTE;
        matte.material.ior = 0.;
        matte.material.color = WHITE;
        matte.a = Vec3::new(-4., -4., 0.);
        matte.b = Vec3::new(4., -4., 0.);
        matte.c = Vec3::new(0., 4., 0.);
        s.sky_width = 0;
        s.depth = 1;
        s.eye = Vec3::Z * 3.;
        s.lower_left = -Vec3::Z;
        s.forward = -Vec3::Z;
        s.horizontal = Vec3::ZERO;
        s.vertical = Vec3::ZERO;
        s.width = 128;
        s.height = 64;
        s.samples = 4;
        s.aov = 6;
        s.source.light = Vec3::new(2., 0., 2.);
        s.source.radius = 0.1;
        ghost.a = s.source.light * 0.5;
        ghost.radius = 0.4;
        let mean = |surfaces: &[Surface], maps: &Atlas| -> Result<f32> {
            let pixels = render(s, surfaces, maps)?;
            Ok(pixels.iter().map(|p| p.x).sum::<f32>() / pixels.len() as f32)
        };
        let open = mean(&[matte], &maps)?;
        assert!(open > 0.);
        let transmission = mean(&[matte, ghost], &maps)? / open;
        assert!(
            (transmission - 0.36).abs() < 0.015,
            "shadow transmission {transmission}"
        );
        maps.charts[chart].coverage.constant = 1.;
        assert_eq!(mean(&[matte, ghost], &maps)?, 0.);
        // At depth one, two skipped hits must leave the receiver visible
        // and preserve the RNG sequence of the unobstructed path.
        maps.charts[chart].coverage.constant = 0.;
        ghost.a = Vec3::Z * 1.5;
        assert_eq!(mean(&[ghost, matte], &maps)?, open);
        Ok(())
    }
    #[test]
    fn cuda_alpha_image_uses_mip_coverage() -> Result<()> {
        use crust_core::{
            mtlx::Op,
            snapshot::{self, Shading},
        };
        let file = Path::new("../samples/materialx_filter.usda");
        let (mut s, objects, _, mut maps) = scene::load_scene(file, 2)?;
        let source = snapshot::from_usd(file, &crust_assets::FileAssets::new())?;
        let Shading::MaterialX(graph) = &source.surfaces[0].material else {
            panic!("missing graph")
        };
        let mut program = graph.0.clone();
        let image = program
            .ops
            .iter_mut()
            .position(|op| {
                if let Op::Texture { arity, .. } = op {
                    *arity = 4;
                    true
                } else {
                    false
                }
            })
            .unwrap()
            + program.consts.len();
        program.ops.push(Op::Extract {
            a: image as u32,
            index: 3,
        });
        let coverage = maps.coverage(&program, Some(program.len() as u32 - 1))?;
        for chart in &mut maps.charts {
            chart.coverage = coverage;
        }
        // Alternate opaque and transparent rows. The far end of this grazing
        // plane must converge to half coverage from a single mip lookup.
        for tile in &maps.tiles {
            for y in 0..tile.height {
                for x in 0..tile.width {
                    maps.texels[(tile.offset + y * tile.width + x) as usize].0[3] = (y % 2) as f32;
                }
            }
        }
        s.cutouts = 1;
        s.aov = 2;
        s.samples = 1;
        s.source.radius = -1.;
        s.sky_width = 0;
        let pixels = render(s, &objects, &maps)?;
        let distant = &pixels[106 * 640..115 * 640];
        let fraction = distant.iter().map(|p| p.y).sum::<f32>() / distant.len() as f32;
        assert!((fraction - 0.5).abs() < 0.04, "alpha coverage {fraction}");
        Ok(())
    }

    #[test]
    fn cuda_large_graph_spills_and_reloads_live_values() -> Result<()> {
        use crust_core::mtlx::{BinOp, CmpOp, Op, Val};
        let (mut s, objects, _, mut maps) =
            scene::load_scene(Path::new("../samples/materialx_dynamic.usda"), 2)?;
        let mut p = Program::default();
        p.consts = (1..=64).map(|i| Val::float(i as f32)).collect();
        p.consts.push(Val::float(0.));
        p.ops.push(Op::Position);
        p.ops.push(Op::Extract { a: 65, index: 0 });
        for b in 0..64 {
            p.ops.push(Op::Binary {
                op: BinOp::Mul,
                a: 66,
                b,
            });
        }
        let mut sum = 67;
        for b in 68..131 {
            p.ops.push(Op::Binary {
                op: BinOp::Add,
                a: sum,
                b,
            });
            sum = p.len() as u32 - 1;
        }
        p.ops.push(Op::Select {
            cmp: CmpOp::Greater,
            value1: sum,
            value2: 64,
            in1: 0,
            in2: 64,
        });
        let coverage = maps.coverage(&p, Some(p.len() as u32 - 1))?;
        assert!(maps.peak > 48);
        for chart in &mut maps.charts {
            chart.coverage = coverage;
        }
        s.cutouts = 1;
        s.aov = 2;
        s.samples = 1;
        s.sky_width = 0;
        s.source.radius = -1.;
        let image = render(s, &objects, &maps)?;
        for y in [60, 180, 300] {
            assert_eq!(image[y * 640 + 130], Vec3::ZERO);
            assert_eq!(image[y * 640 + 510], Vec3::new(0.5, 0.5, 1.));
        }
        Ok(())
    }

    #[test]
    fn cuda_micromap_matches_exact_checker() -> Result<()> {
        let (mut s, objects, _, mut maps) =
            scene::load_scene(Path::new("../samples/materialx_cutout.usda"), 2)?;
        assert!(
            maps.cells.iter().any(|b| b & 0x55555555 != 0),
            "no transparent cells"
        );
        assert!(
            maps.cells.iter().any(|b| b & 0xaaaaaaaa != 0),
            "no opaque cells"
        );
        s.sky_width = 0;
        s.source.radius = -1.;
        s.aov = 1;
        s.width = 320;
        s.height = 160;
        s.samples = 2;
        let accelerated = render(s, &objects, &maps)?;
        for chart in &mut maps.charts {
            chart.coverage.cells = 0;
        }
        let reference = render(s, &objects, &maps)?;
        assert!(accelerated == reference);
        Ok(())
    }
}
