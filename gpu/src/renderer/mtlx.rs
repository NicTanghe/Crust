//! Evaluate MaterialX patterns and shade the selected
//! closure at each hit, including view-dependent reflection and refraction.
use super::{
    Material,
    material::{DIELECTRIC, GLASS, MATTE, METAL, Scatter},
    transport::{product, random},
};
use crate::vec3::Vec3;
mod allocate;
mod bake;
mod compile;
mod emission;
pub(crate) use emission::Term;
pub(super) mod filter;
mod micromap;
mod opacity;
mod program;
mod resident;
use program::{Bindings, Slots};
pub(crate) use program::{Instruction, Tile, Value};
pub(super) use program::{LOCAL, Spill};
pub(super) const COMPACT: usize = 4;

pub(crate) const GRAPH: u32 = 16;
const MIX: u32 = 10;
const LAYER: u32 = 6;
const MULTIPLY: u32 = 7;
const ADD: u32 = 8;
const EMPTY: u32 = 9;
const WHITE: Vec3 = Vec3::new(1., 1., 1.);

#[derive(Default)]
pub(crate) struct Atlas {
    pub charts: Vec<Chart>,
    pub terms: Vec<Term>,
    pub nodes: Vec<Node>,
    pub values: Vec<Param>,
    pub code: Vec<Instruction>,
    // Sampled fallback tiles form the prefix. Native tiles follow in the
    // device atlas, and keep their original decoder storage alive until upload.
    pub texels: Vec<Value>,
    native: std::collections::BTreeMap<usize, crust_core::TextureRef>,
    native_count: usize,
    pub tiles: Vec<Tile>,
    pub cells: Vec<u32>,
    pub peak: u32,
    images: std::collections::HashMap<usize, (u32, u32)>,
}

impl Atlas {
    pub(super) fn texel_count(&self) -> usize {
        self.texels.len() + self.native_count
    }
}

#[repr(C)]
#[derive(Clone, Copy, cuda_core::DeviceCopy)]
pub(crate) struct Chart {
    coverage: opacity::Coverage,
    edf: emission::Edf,
    source: u32,
    origin: Vec3,
    du: Vec3,
    dv: Vec3,
    tangent: Vec3,
    u: f32,
    v: f32,
    start_u: f32,
    start_v: f32,
    width: u32,
    height: u32,
    resolution: u32,
    root: u32,
    radius: f32,
    first: u32,
    count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, cuda_core::DeviceCopy)]
pub(crate) struct Node {
    kind: u32,
    a: u32,
    b: u32,
    offset: u32,
    bindings: Bindings,
}

#[repr(C)]
#[derive(Clone, Copy, cuda_core::DeviceCopy)]
pub(crate) struct Param {
    color: Vec3,
    normal: Vec3,
    f82: Vec3,
    alpha: f32,
    alpha_y: f32,
    rotation: f32,
    tangent: Vec3,
    ior: f32,
    weight: f32,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Maps<'a> {
    pub charts: &'a [Chart],
    pub terms: &'a [Term],
    pub nodes: &'a [Node],
    pub values: &'a [Param],
    pub code: &'a [Instruction],
    pub texels: &'a [Value],
    pub tiles: &'a [Tile],
    pub cells: &'a [u32],
    pub spill: Spill,
}

impl Param {
    #[inline]
    fn frame(self, t: Vec3) -> super::ggx::Frame {
        let tangent = if self.tangent.length_squared() > 1e-12 {
            self.tangent
        } else {
            t
        };
        super::ggx::Frame::new(
            self.normal,
            tangent,
            self.rotation,
            self.alpha,
            self.alpha_y,
        )
    }
    #[inline]
    fn lerp(self, b: Self, t: f32) -> Self {
        let s = 1. - t;
        Self {
            color: self.color * s + b.color * t,
            normal: self.normal * s + b.normal * t,
            f82: self.f82 * s + b.f82 * t,
            alpha: self.alpha * s + b.alpha * t,
            alpha_y: self.alpha_y * s + b.alpha_y * t,
            tangent: self.tangent * s + b.tangent * t,
            rotation: self.rotation * s + b.rotation * t,
            ior: self.ior * s + b.ior * t,
            weight: self.weight * s + b.weight * t,
        }
    }
}

impl Chart {
    #[inline]
    fn coordinates(self, p: Vec3, n: Vec3) -> (f32, f32, Vec3) {
        if self.radius > 0. {
            let t = Vec3::new(-n.z, 0., n.x);
            return (
                0.5 + n.z.atan2(n.x) / core::f32::consts::TAU,
                0.5 + n.y.max(-1.).min(1.).asin() / core::f32::consts::PI,
                if t.length_squared() > 1e-12 {
                    t.normalize()
                } else {
                    Vec3::X
                },
            );
        }
        let d = p - self.origin;
        (
            self.u + self.du.dot(d),
            self.v + self.dv.dot(d),
            self.tangent,
        )
    }
    #[inline]
    fn read(self, values: &[Param], offset: u32, u: f32, v: f32) -> Param {
        if self.resolution == 1 {
            return values[offset as usize];
        }
        let x = ((u - self.start_u) * self.resolution as f32 - 0.5)
            .max(0.)
            .min((self.width - 1) as f32);
        let y = ((v - self.start_v) * self.resolution as f32 - 0.5)
            .max(0.)
            .min((self.height - 1) as f32);
        let i = x as u32;
        let j = y as u32;
        let a = offset + j * self.width;
        let b = offset + (j + 1).min(self.height - 1) * self.width;
        let k = (i + 1).min(self.width - 1);
        let t = x - i as f32;
        let top = values[(a + i) as usize].lerp(values[(a + k) as usize], t);
        let bottom = values[(b + i) as usize].lerp(values[(b + k) as usize], t);
        top.lerp(bottom, y - j as f32)
    }
}

/// Keep geometric normals for offsets and hemisphere tests.
#[inline]
fn mapped(n: Vec3, t: Vec3, local: Vec3, view: Vec3) -> Vec3 {
    if t.length_squared() < 1e-12 {
        return n;
    }
    let v = t * local.x + n.cross(t) * local.y + n * local.z;
    if v.dot(n) > 0. && v.dot(view) > 0. && v.length_squared() > 1e-12 {
        v.normalize()
    } else {
        n
    }
}

impl Maps<'_> {
    #[inline(always)]
    pub(super) fn scatter<const N: usize>(
        self,
        material: &mut Material,
        hit: Vec3,
        diameter: f32,
        view: Vec3,
        n: &mut Vec3,
        exiting: bool,
        mut weight: Vec3,
        seed: &mut u32,
        aov: u32,
        debug: &mut Vec3,
    ) -> Scatter {
        let chart = self.charts[(material.kind - GRAPH) as usize];
        let geom = *n;
        let (u, v, t) = chart.coordinates(hit, if exiting { -geom } else { geom });
        let mut slots = Slots::<N>::new(self.spill);
        let footprint = chart.footprint(if exiting { -geom } else { geom }, t, view, diameter);
        self.evaluate(chart, &mut slots, hit, view, geom, t, u, v, footprint);
        let mut id = chart.root;
        let mut coat = 0.;
        let mut coat_alpha = 0.;
        let read = |node: Node, slots: &Slots<N>| {
            let mut p = chart.read(self.values, node.offset, u, v);
            if chart.count > 0 {
                p = node.bindings.apply(p, slots, node.kind == MULTIPLY, geom);
                if p.normal.dot(geom) > 0. && p.normal.dot(view) > 0. {
                    p.normal = p.normal.normalize();
                } else {
                    p.normal = geom;
                }
            } else {
                p.normal = mapped(geom, t, p.normal, view);
            }
            p
        };
        loop {
            let node = self.nodes[id as usize];
            if node.kind == EMPTY {
                return Scatter::Absorbed;
            }
            if node.kind == ADD {
                weight = weight * 2.;
                id = if random(seed) < 0.5 { node.a } else { node.b };
                continue;
            }
            if node.kind == LAYER {
                let top = self.nodes[node.a as usize];
                let p = read(top, &slots);
                let shading = p.normal;
                // A partially covered interface passes uncovered paths unchanged.
                if aov != 1 && aov != 2 && aov != 3 && (p.weight >= 1. || random(seed) < p.weight) {
                    let interface = Material {
                        kind: DIELECTRIC,
                        ior: p.ior,
                        alpha: p.alpha.max(p.alpha_y),
                        color: Vec3::ZERO,
                        f82: Vec3::ZERO,
                        diffuse_roughness: 0.,
                    };
                    match interface.scatter(view, shading, p.frame(t), weight, seed) {
                        Scatter::Diffuse(w) => {
                            weight = w;
                            coat = p.ior;
                            coat_alpha = interface.alpha;
                        }
                        Scatter::Specular { frame, weight: w } => {
                            *material = interface;
                            *n = shading;
                            return Scatter::Specular {
                                frame,
                                weight: if top.kind == METAL {
                                    w
                                } else {
                                    product(w, p.color)
                                },
                            };
                        }
                        Scatter::Absorbed => return Scatter::Absorbed,
                    }
                }
                id = node.b;
                continue;
            }
            let p = read(node, &slots);
            if node.kind == MIX {
                id = if random(seed) < p.weight {
                    node.a
                } else {
                    node.b
                };
                continue;
            }
            if node.kind == MULTIPLY {
                weight = product(weight, p.color);
                id = node.a;
                continue;
            }
            *n = p.normal;
            // The diffuse lobe keeps its own roughness. Its exit
            // attenuation uses the same interface as the entry event.
            let diffuse = matches!(
                node.kind,
                MATTE | super::material::OREN | super::material::BURLEY
            );
            *material = Material {
                kind: node.kind,
                color: p.color,
                alpha: if diffuse {
                    coat_alpha
                } else {
                    p.alpha.max(p.alpha_y)
                },
                ior: if diffuse { coat } else { p.ior },
                f82: p.f82,
                diffuse_roughness: p.alpha,
            };
            if aov == 1 {
                *debug = product(weight, p.color) * p.weight;
            }
            if aov == 2 {
                *debug = (*n + WHITE) * 0.5;
            }
            if aov == 3 {
                *debug = Vec3::new(u - u.floor(), v - v.floor(), 0.);
            }
            if aov >= 1 && aov <= 3 {
                return Scatter::Absorbed;
            }
            weight = weight * p.weight;
            if node.kind == DIELECTRIC {
                material.color = Vec3::ZERO;
                weight = product(weight, p.color);
            }
            return material.scatter(view, *n, p.frame(t), weight, seed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Result,
        renderer::{Builder, render_scene},
        scene,
    };
    use std::path::Path;

    fn render(path: &str, pass: u32) -> Result<Vec<Vec3>> {
        let (mut s, objects, sky, maps) = scene::load_scene(Path::new(path), 64)?;
        s.aov = pass;
        s.width = 160;
        s.height = if path.contains("inline") { 80 } else { 90 };
        s.samples = 8;
        let mut pixels = Vec::new();
        render_scene(s, &objects, &sky, &maps, Builder::Msah, false, |sums, n| {
            pixels = sums.iter().map(|p| p.average(n, false)).collect();
            Ok(false)
        })?;
        assert!(pixels.iter().all(|p| p.length_squared().is_finite()));
        Ok(pixels)
    }

    #[test]
    fn cuda_anisotropic_coat_metal_and_glass() -> Result<()> {
        let file = "../samples/materialx_anisotropic.usda";
        let (_, _, _, atlas) = scene::load_scene(Path::new(file), 2)?;
        for kind in [METAL, DIELECTRIC, GLASS] {
            let node = atlas.nodes.iter().find(|node| node.kind == kind).unwrap();
            let p = atlas.values[node.offset as usize];
            assert!((p.alpha - p.alpha_y).abs() > 0.05);
            if kind == METAL {
                assert!(p.rotation.abs() > 0.5);
            } else {
                assert_eq!(p.tangent, Vec3::X);
            }
        }
        let pixels = render(file, 0)?;
        for x in [32, 80, 128] {
            assert!(pixels[45 * 160 + x].length_squared() > 0.);
        }
        Ok(())
    }

    #[test]
    fn cuda_world_space_pattern_matches_materialx_interpreter() -> Result<()> {
        use crust_core::{
            Vec3A,
            mtlx::{Bsdf, Closure, ShadeCtx},
            snapshot::{self, Shading},
        };
        let file = Path::new("../samples/materialx_dynamic.usda");
        let (mut s, objects, sky, maps) = scene::load_scene(file, 2)?;
        assert!(maps.texels.is_empty());
        assert_eq!(maps.values.len(), 1);
        assert!(maps.charts.iter().all(|c| c.count > 0 && c.resolution == 1));
        s.aov = 1;
        s.width = 160;
        s.height = 90;
        s.samples = 1;
        let source = snapshot::from_usd(file, &crust_assets::FileAssets::new())?;
        let Shading::MaterialX(graph) = &source.surfaces[0].material else {
            panic!("missing graph")
        };
        let Closure::Leaf(l) = &graph.1.nodes[graph.1.root.unwrap() as usize] else {
            panic!("missing leaf")
        };
        let Bsdf::Diffuse { color, .. } = l.bsdf else {
            panic!("expected diffuse")
        };
        let to_cpu = |p: Vec3| Vec3A::new(p.x, p.y, p.z);
        let mut slots = Vec::new();
        use crate::renderer::sampler;
        for mode in [sampler::PCG, sampler::SOBOL, sampler::BLUE] {
            s.sampler = mode;
            let mut pixels = Vec::new();
            render_scene(s, &objects, &sky, &maps, Builder::Msah, false, |sums, n| {
                pixels = sums.iter().map(|p| p.average(n, false)).collect();
                Ok(false)
            })?;
            // Recreate the first camera sample on the fixture's z=0 plane.
            for y in (10..80).step_by(7) {
                for x in (10..150).step_by(5) {
                    let i = y * s.width + x;
                    let [jx, jy] = match mode {
                        sampler::SOBOL => {
                            openqmc::SobolSampler::new(x as i32, y as i32, s.frame as i32, 0)
                                .new_domain(0)
                                .draw_sample_f32::<2>()
                        }
                        sampler::BLUE => {
                            openqmc::SobolBnSampler::new(x as i32, y as i32, s.frame as i32, 0)
                                .new_domain(0)
                                .draw_sample_f32::<2>()
                        }
                        _ => {
                            let mut seed = i ^ s.frame.wrapping_mul(0x632be5ab);
                            [random(&mut seed), random(&mut seed)]
                        }
                    };
                    let u = (x as f32 + jx) / s.width as f32;
                    let v = 1. - (y as f32 + jy) / s.height as f32;
                    let ray = (s.lower_left + s.horizontal * u + s.vertical * v).normalize();
                    let hit = s.eye + ray * (-s.eye.z / ray.z);
                    graph.0.eval(
                        &ShadeCtx {
                            uv: (0., 0.),
                            normal: Vec3A::Z,
                            tangent: Vec3A::ZERO,
                            position: to_cpu(hit),
                            view: to_cpu(ray),
                            uv_width: 0.,
                            curve: None,
                            primvars: &[],
                        },
                        &mut slots,
                    );
                    let reference = slots[color as usize].rgb();
                    let actual = to_cpu(pixels[i as usize]);
                    assert!(
                        (actual - reference).length() < 0.0002,
                        "mode {mode} ({x},{y}) got {actual:?}, expected {reference:?}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn inline_openpbr_wins_over_preview_fallback() -> Result<()> {
        let p = render("../samples/materialx_inline.usda", 1)?;
        let center = p[45 * 160 + 80];
        assert!(
            (center - Vec3::new(0.06, 0.6, 0.45)).length() < 1e-4,
            "{center:?}"
        );
        Ok(())
    }

    #[test]
    fn cuda_receding_checker_converges_to_tile_mean() -> Result<()> {
        let file = Path::new("../samples/materialx_filter.usda");
        let (mut s, objects, sky, maps) = scene::load_scene(file, 2)?;
        s.aov = 1;
        s.samples = 1;
        let mut pixels = Vec::new();
        render_scene(s, &objects, &sky, &maps, Builder::Msah, false, |sums, n| {
            pixels = sums.iter().map(|p| p.average(n, false)).collect();
            Ok(false)
        })?;
        let mean =
            maps.texels.iter().map(|p| p.0[0] as f64).sum::<f64>() / maps.texels.len() as f64;
        let deviation = |row: usize| {
            pixels[row * 640..(row + 1) * 640]
                .iter()
                .map(|p| (p.x as f64 - mean).abs())
                .sum::<f64>()
                / 640.
        };
        let config = crust_core::config();
        if config.tex_mip && config.ray_cones {
            assert!(deviation(110) < 0.005, "distant error {}", deviation(110));
        }
        assert!(
            deviation(340) > 0.025,
            "foreground contrast {}",
            deviation(340)
        );
        Ok(())
    }

    #[test]
    fn cuda_usd_preview_textured_inputs() -> Result<()> {
        let path = "../samples/usdpreview_textured.usda";
        let (_, _, _, atlas) = scene::load_scene(Path::new(path), 2)?;
        assert_eq!(atlas.tiles.len(), 7);
        assert!(atlas.charts.iter().all(|c| c.resolution == 1));
        let albedo = render(path, 1)?;
        // A single UV can hit a white stripe. Compare the mean colour of
        // each UDIM interior away from the seam and geometry edges.
        let chroma = |x: usize| {
            (13..38)
                .flat_map(|y| (x..x + 24).map(move |j| y * 160 + j))
                .map(|i| albedo[i].x - albedo[i].z)
                .sum::<f32>()
                / 600.
        };
        assert!(chroma(17) > 0.1 && chroma(49) < -0.1);
        let normals = render(path, 2)?;
        assert!((52..79).any(|y| (88..143).any(|x| (normals[y * 160 + x].x - 0.5).abs() > 0.03)));
        let spec = render(path, 5)?;
        let mean = |x: usize| {
            (52..79)
                .flat_map(|y| (x..x + 8).map(move |j| y * 160 + j))
                .map(|i| spec[i].x)
                .sum::<f32>()
                / 216.
        };
        // The inverted mirror repeats symmetrically across the lower left quad.
        assert!(mean(16) > mean(41) * 2. && mean(67) > mean(41) * 2.);
        Ok(())
    }

    #[test]
    fn external_graph_uv_tiles_normal_map_and_passes() -> Result<()> {
        let file = "../samples/materialx_basic.usda";
        let (_, _, _, atlas) = scene::load_scene(Path::new(file), 2)?;
        assert_eq!(atlas.tiles.len(), 5);
        assert!(atlas.charts.iter().all(|c| c.resolution == 1));
        assert!(atlas.code.iter().any(|op| op.kind == program::IMAGE));
        let a = render(file, 1)?;
        let left = 20 * 160 + 45;
        let right = 20 * 160 + 102;
        assert!(
            a[left].x > a[left].z * 2. && a[right].z > a[right].x * 2.,
            "{:?} {:?}",
            a[left],
            a[right]
        );
        let uv = render(file, 3)?;
        assert!(uv[left].x < uv[left + 12].x && uv[left].y > uv[left + 12 * 160].y);
        let normals = render(file, 2)?;
        assert!(
            normals[15 * 160..35 * 160]
                .iter()
                .any(|n| n.z > 0.9 && (n.x - 0.5).abs() > 0.03)
        );
        let beauty = render(file, 0)?;
        let diffuse = render(file, 4)?;
        let specular = render(file, 5)?;
        assert!(specular.iter().any(|p| p.length_squared() > 0.01));
        assert!(diffuse[left].x > 0.);
        for i in [left, right, 72 * 160 + 35, 72 * 160 + 100] {
            assert!((beauty[i] - diffuse[i] - specular[i]).length() < 1e-4);
        }
        Ok(())
    }
}
