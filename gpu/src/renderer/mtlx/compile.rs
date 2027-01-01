//! Lower crust-mtlx slots directly to device instructions. An unsupported
//! static program can still use the UV baker. Never bake a world-space input.
use super::{program::*, *};
use crate::Result;
use crust_core::mtlx::{BinOp, Bsdf, Closure, Closures, Op, Program, TextureRef};
use std::sync::Arc;

/// Track axis-aligned texture coordinate scaling through common connected
/// multiply/add nodes. The VM still computes the coordinate itself.
fn uv_scale(p: &Program, slot: u32) -> Option<[f32; 2]> {
    let n = p.consts.len();
    if (slot as usize) < n {
        return Some([0.; 2]);
    }
    match p.ops[slot as usize - n] {
        Op::TexCoord { .. } => Some([1.; 2]),
        Op::Binary { op, a, b } => {
            let (mut scale, c, reverse) = if (b as usize) < n {
                (uv_scale(p, a)?, p.consts[b as usize], false)
            } else if (a as usize) < n {
                (uv_scale(p, b)?, p.consts[a as usize], true)
            } else {
                return None;
            };
            for i in 0..2 {
                let x = c.v[if c.arity == 1 { 0 } else { i }];
                scale[i] *= match op {
                    BinOp::Add => 1.,
                    BinOp::Sub => {
                        if reverse {
                            -1.
                        } else {
                            1.
                        }
                    }
                    BinOp::Mul => x,
                    BinOp::Div if !reverse => {
                        if x.abs() > 1e-20 {
                            1. / x
                        } else {
                            0.
                        }
                    }
                    _ => return None,
                };
            }
            Some(scale)
        }
        _ => None,
    }
}

impl Atlas {
    pub(super) fn upload_image(&mut self, tex: &TextureRef) -> Result<(u32, u32)> {
        let key = Arc::as_ptr(&tex.0) as *const () as usize;
        if let Some(&range) = self.images.get(&key) {
            return Ok(range);
        }
        let start = self.tiles.len() as u32;
        for (number, width, height) in tex.0.image_tiles() {
            let count = width.checked_mul(height).ok_or("Texture size overflow")?;
            if count == 0 || count > u32::MAX as usize - self.texel_count() {
                return Err("Invalid tile size or texture atlas exceeds 32-bit texel offsets. Set CRUST_TEX_MAX to a smaller edge".into());
            }
            // On power-of-two grids the point samples land exactly at
            // texel centres. Preserve the sampler for rounded UVs, streamed
            // sources, colour matrices and small images below launch cost.
            let from_file = tex.0.mip_size(number, 0) == Some((width, height));
            let offset = if from_file
                || (count >= 16_384
                    && width.is_power_of_two()
                    && height.is_power_of_two()
                    && tex.0.image_pixels(number).is_some())
            {
                let offset = self.native_count as u32;
                self.native_count += count;
                self.native.insert(self.tiles.len(), tex.clone());
                offset
            } else {
                let tile = number.saturating_sub(1001);
                let offset = self.texels.len() as u32;
                self.texels.try_reserve(count)?;
                for y in 0..height {
                    let v = (tile / 10) as f32 + (y as f32 + 0.5) / height as f32;
                    for x in 0..width {
                        let u = (tile % 10) as f32 + (x as f32 + 0.5) / width as f32;
                        self.texels.push(Value(tex.eval(u, v, 0.)));
                    }
                }
                offset
            };
            self.tiles.push(Tile {
                format: 0,
                number,
                next: 0,
                width: width as u32,
                height: height as u32,
                offset,
            });
        }
        let range = (start, self.tiles.len() as u32);
        self.images.insert(key, range);
        Ok(range)
    }

    pub(super) fn compile(
        &mut self,
        p: &Program,
        c: &Closures,
        outputs: &[u32],
    ) -> Result<(u32, u32, Vec<u32>)> {
        if !p.is_well_formed() {
            return Err("Invalid MaterialX operands".into());
        }
        let dynamic = |s: u32| s as usize >= p.consts.len();
        if p.ops.is_empty() && outputs.is_empty() {
            return Ok((0, 0, vec![]));
        }
        let fallback = |reason: &str| -> Result<(u32, u32, Vec<u32>)> {
            if p.ops
                .iter()
                .any(|op| matches!(op, Op::Normal | Op::Position | Op::ViewDirection))
            {
                return Err(
                    format!("Cannot bake a world-dependent MaterialX graph: {reason}").into(),
                );
            }
            eprintln!("MaterialX UV bake fallback: {reason}");
            Ok((0, 0, vec![]))
        };

        if c.thin_walled.is_some_and(dynamic) {
            return fallback("varying thin walls");
        }
        for node in &c.nodes {
            if let Closure::Leaf(l) = node {
                match l.bsdf {
                    Bsdf::Conductor {
                        ior, extinction, ..
                    } if dynamic(ior) || dynamic(extinction) => {
                        return fallback("varying complex IOR");
                    }
                    Bsdf::Schlick {
                        color90, exponent, ..
                    } if dynamic(color90) || dynamic(exponent) => {
                        return fallback("varying F90 or exponent");
                    }
                    _ => {}
                }
            }
        }
        let mut code: Vec<Instruction> = p
            .consts
            .iter()
            .map(|v| Instruction {
                kind: CONSTANT,
                data: Value(v.v),
                lanes: v.arity as u32,
                ..Default::default()
            })
            .collect();
        for op in &p.ops {
            let mut ins = Instruction::default();
            let mut idx = 0;
            op.clone().for_each_operand(|s| {
                ins.args[idx] = *s;
                let width = code[*s as usize].lanes;
                if idx == 0 {
                    ins.input_lanes = width;
                }
                ins.lanes = ins.lanes.max(width);
                idx += 1;
            });
            ins.kind = match op {
                Op::Const(v) => {
                    ins.data = Value(v.v);
                    ins.lanes = v.arity as u32;
                    CONSTANT
                }
                Op::Position => {
                    ins.lanes = 3;
                    POSITION
                }
                Op::ViewDirection => {
                    ins.lanes = 3;
                    VIEW
                }
                Op::Normal => {
                    ins.lanes = 3;
                    NORMAL
                }
                Op::TexCoord { shift } if *shift == [0.; 2] => {
                    ins.lanes = 2;
                    UV
                }
                Op::Texture {
                    tex: Some(tex),
                    scale,
                    offset,
                    arity,
                    coord,
                    shift,
                    ..
                } if *shift == [0.; 2] => {
                    if tex.0.image_tiles().is_empty() {
                        return fallback("texture has no discrete tiles");
                    }
                    ins.aux = coord.is_some() as u32;
                    // Image arguments 3 and 4 carry the signed UV derivatives.
                    let [du, dv] = coord.and_then(|s| uv_scale(p, s)).unwrap_or([1.; 2]);
                    ins.args[3] = (du * scale[0]).to_bits();
                    ins.args[4] = (dv * scale[1]).to_bits();
                    ins.data = Value([scale[0], scale[1], offset[0], offset[1]]);
                    ins.lanes = *arity as u32;
                    IMAGE
                }
                Op::NormalMap { .. } => {
                    ins.lanes = 3;
                    NORMAL_MAP
                }
                Op::Unary { op, .. } => {
                    ins.aux = *op as u32;
                    UNARY
                }
                Op::Binary { op, .. } => {
                    ins.aux = *op as u32;
                    BINARY
                }
                Op::Mix { .. } => MIX_VALUE,
                Op::Clamp { .. } => CLAMP,
                Op::Contrast { .. } => CONTRAST,
                Op::Remap { .. } => REMAP,
                Op::Invert { .. } => INVERT,
                Op::Convert { arity, .. } => {
                    ins.lanes = *arity as u32;
                    CONVERT
                }
                Op::Extract { index, .. } => {
                    ins.lanes = 1;
                    ins.aux = (*index).min(3) as u32;
                    EXTRACT
                }
                Op::Combine3 { .. } => {
                    ins.lanes = 3;
                    COMBINE3
                }
                Op::Combine2 { b, .. } => {
                    ins.lanes = (ins.input_lanes + code[*b as usize].lanes).min(4);
                    COMBINE2
                }
                Op::DotProduct { .. } => {
                    ins.input_lanes = ins.lanes;
                    ins.lanes = 1;
                    DOT
                }
                Op::Luminance { .. } => {
                    ins.lanes = ins.input_lanes;
                    ins.input_lanes = 3;
                    LUMA
                }
                Op::Smoothstep { .. } => SMOOTH,
                Op::Select { cmp, in1, in2, .. } => {
                    ins.aux = *cmp as u32;
                    let a = code[*in1 as usize].lanes;
                    let b = code[*in2 as usize].lanes;
                    if a != b && a.min(b) > 1 {
                        return fallback("mixed vector branch widths");
                    }
                    ins.lanes = a.max(b);
                    SELECT
                }
                _ => return fallback(&format!("{op:?}")),
            };
            if !(1..=4).contains(&ins.lanes) {
                return Err("Invalid MaterialX value width".into());
            }
            code.push(ins);
        }
        for (i, op) in p.ops.iter().enumerate() {
            if let Op::Texture { tex: Some(tex), .. } = op {
                let ins = &mut code[p.consts.len() + i];
                (ins.args[1], ins.args[2]) = self.upload_image(tex)?;
            }
        }
        let mut roots = Vec::new();
        roots.extend_from_slice(outputs);
        for node in &c.nodes {
            bindings(node, p.consts.len()).visit(|r| roots.push(*r - 1));
        }
        Ok(self.allocate(code, &roots))
    }
}

pub(super) fn bindings(node: &Closure, constants: usize) -> Bindings {
    let mut b = Bindings::default();
    let reg = |s: u32| if (s as usize) < constants { 0 } else { s + 1 };
    match node {
        Closure::Mix { mix, .. } => b.weight = reg(*mix),
        Closure::Multiply { weight, .. } => b.color = reg(*weight),
        Closure::Leaf(l) => {
            b.weight = reg(l.weight);
            b.tangent = l.tangent.map_or(0, reg);
            b.rotation = l.rotation.map_or(0, reg);
            b.normal = l.normal.map_or(0, |s| s + 1);
            match l.bsdf {
                Bsdf::Diffuse {
                    color, roughness, ..
                } => {
                    b.color = reg(color);
                    b.rough = reg(roughness);
                }
                Bsdf::Dielectric {
                    tint,
                    ior,
                    roughness,
                    ..
                } => {
                    b.color = reg(tint);
                    b.ior = reg(ior);
                    b.rough = reg(roughness);
                }
                Bsdf::Schlick {
                    color0,
                    color82,
                    roughness,
                    ..
                } => {
                    b.color = reg(color0);
                    if b.color != 0 || reg(color82) != 0 {
                        b.tint = color82 + 1;
                    }
                    b.rough = reg(roughness);
                }
                Bsdf::Conductor { roughness, .. } => b.rough = reg(roughness),
                _ => {}
            }
        }
        _ => {}
    }
    b
}
