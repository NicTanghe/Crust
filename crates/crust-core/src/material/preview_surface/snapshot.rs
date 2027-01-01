//! Map resolved USD preview inputs to the same program and closure nodes
//! as MaterialX. File resolution, colour management and UDIMs stay in Hydra.
use super::{PreviewSurface, Target, TexOutput, UvInput, Wrap};
use crust_mtlx::{
    BinOp, Bsdf, Closure, Closures, DiffuseModel, Leaf, Op, Program, ScatterMode, UnOp, Val,
};

#[derive(Default)]
struct Graph(Program);
impl Graph {
    fn push(&mut self, op: Op) -> u32 {
        let id = self.0.len() as u32;
        self.0.ops.push(op);
        id
    }
    fn scalar(&mut self, v: f32) -> u32 {
        self.push(Op::Const(Val::float(v)))
    }
    fn binary(&mut self, op: BinOp, a: u32, b: u32) -> u32 {
        self.push(Op::Binary { op, a, b })
    }

    fn coord(&mut self, input: &UvInput) -> Result<Option<u32>, String> {
        if input.tiled || input.wrap == [Wrap::Repeat; 2] {
            return Ok(None);
        }
        let uv = self.push(Op::TexCoord { shift: [0.; 2] });
        let mut axes = [0; 2];
        for (index, mode) in input.wrap.iter().enumerate() {
            let x = self.push(Op::Extract { a: uv, index });
            axes[index] = match mode {
                Wrap::Repeat => x,
                Wrap::Black => {
                    return Err("UsdUVTexture black wrap is unsupported in snapshots".into());
                }
                Wrap::Clamp | Wrap::Mirror => {
                    let a = if *mode == Wrap::Mirror {
                        // Triangle wave 1 - abs(2 * fract(x/2) - 1), including negative UVs.
                        let two = self.scalar(2.);
                        let one = self.scalar(1.);
                        let half = self.binary(BinOp::Div, x, two);
                        let floor = self.push(Op::Unary {
                            op: UnOp::Floor,
                            a: half,
                        });
                        let even = self.binary(BinOp::Mul, floor, two);
                        let phase = self.binary(BinOp::Sub, x, even);
                        let centered = self.binary(BinOp::Sub, phase, one);
                        let abs = self.push(Op::Unary {
                            op: UnOp::Abs,
                            a: centered,
                        });
                        self.binary(BinOp::Sub, one, abs)
                    } else {
                        x
                    };
                    let low = self.scalar(0.);
                    let high = self.scalar(1. - f32::EPSILON);
                    self.push(Op::Clamp { a, low, high })
                }
            };
        }
        Ok(Some(self.push(Op::Combine2 {
            a: axes[0],
            b: axes[1],
        })))
    }

    fn image(&mut self, input: &UvInput, colour: bool) -> Result<u32, String> {
        let value = |[r, g, b, a]: [f32; 4]| Val::vec4(r, g, b, a);
        let fallback = value(input.fallback);
        let sample = if let Some(tex) = &input.tex {
            let coord = self.coord(input)?;
            let mut s = self.push(Op::Texture {
                tex: Some(tex.clone()),
                fallback,
                scale: [1.; 2],
                offset: [0.; 2],
                arity: 4,
                shift: [0.; 2],
                coord,
            });
            if input.scale != [1.; 4] {
                let k = self.push(Op::Const(value(input.scale)));
                s = self.binary(BinOp::Mul, s, k);
            }
            if input.bias != [0.; 4] {
                let b = self.push(Op::Const(value(input.bias)));
                s = self.binary(BinOp::Add, s, b);
            }
            s
        } else {
            self.push(Op::Const(fallback))
        };
        let index = match input.output {
            TexOutput::Rgb if colour => return Ok(sample),
            TexOutput::R | TexOutput::Rgb => 0,
            TexOutput::G => 1,
            TexOutput::B => 2,
            TexOutput::A => 3,
        };
        Ok(self.push(Op::Extract { a: sample, index }))
    }
}

impl PreviewSurface {
    pub(crate) fn snapshot_graph(&self) -> Result<(Program, Closures), String> {
        let m = &self.base;
        if self.cutout.is_some()
            || m.transmission_weight != 0.
            || m.emission_luminance != 0.
            || m.base_color_ptex.is_some()
        {
            return Err(format!(
                "{}: expected an opaque UV preview surface",
                self.name
            ));
        }
        let mut g = Graph::default();
        let zero = g.scalar(0.);
        let one = g.scalar(1.);
        let white = g.push(Op::Const(Val::vec3(1., 1., 1.)));
        let [r, green, b] = m.base_color.to_array();
        let mut color = g.push(Op::Const(Val::vec3(r, green, b)));
        let mut rough = g.scalar(m.specular_roughness);
        let mut metal = g.scalar(m.base_metalness);
        let mut coat = g.scalar(m.coat_weight);
        let mut coat_rough = g.scalar(m.coat_roughness);
        let ior = g.scalar(m.specular_ior);
        let mut metallic = m.base_metalness > 0.;
        let mut coated = m.coat_weight > 0.;
        for (target, input) in &self.inputs {
            let a = g.image(input, target.is_colour())?;
            let s = g.push(Op::Clamp {
                a,
                low: zero,
                high: one,
            });
            match target {
                Target::DiffuseColor => color = s,
                Target::Metallic => {
                    metal = s;
                    metallic = true;
                }
                Target::Roughness => rough = s,
                Target::Clearcoat => {
                    coat = s;
                    coated = true;
                }
                Target::ClearcoatRoughness => coat_rough = s,
                _ => {
                    return Err(format!(
                        "{}: unsupported preview texture {target:?}",
                        self.name
                    ));
                }
            }
        }
        let normal = if let Some(input) = &self.normal {
            // USD outputs signed tangent-space XYZ. NormalMap expects encoded RGB.
            let signed = g.image(input, true)?;
            let shifted = g.binary(BinOp::Add, signed, one);
            let half = g.scalar(0.5);
            let a = g.binary(BinOp::Mul, shifted, half);
            Some(g.push(Op::NormalMap { a, scale: one }))
        } else {
            None
        };
        let leaf = |bsdf, weight| {
            Closure::Leaf(Leaf {
                bsdf,
                weight,
                normal,
                tangent: None,
                rotation: None,
            })
        };
        let dielectric = |ior, roughness| Bsdf::Dielectric {
            tint: white,
            ior,
            roughness,
            mode: ScatterMode::R,
            thin_film: None,
            abbe: None,
        };
        let mut nodes = vec![
            leaf(
                Bsdf::Diffuse {
                    model: DiffuseModel::Eon,
                    color,
                    roughness: zero,
                },
                one,
            ),
            leaf(dielectric(ior, rough), one),
            Closure::Layer { top: 1, base: 0 },
        ];
        let mut root = 2;
        if metallic {
            let exponent = g.scalar(5.);
            nodes.push(leaf(
                Bsdf::Schlick {
                    color0: color,
                    color82: white,
                    color90: white,
                    exponent,
                    roughness: rough,
                    mode: ScatterMode::R,
                    thin_film: None,
                },
                one,
            ));
            nodes.push(Closure::Mix {
                fg: 3,
                bg: root,
                mix: metal,
            });
            root = 4;
        }
        if coated {
            let top = nodes.len() as u32;
            nodes.push(leaf(dielectric(g.scalar(m.coat_ior), coat_rough), coat));
            nodes.push(Closure::Layer { top, base: root });
            root = top + 1;
        }
        Ok((
            g.0,
            Closures {
                nodes,
                root: Some(root),
                ..Default::default()
            },
        ))
    }
}
