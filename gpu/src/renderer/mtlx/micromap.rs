//! Conservative, two-bit UV opacity cells shared by triangles of one surface.
//! 00 is unknown, 01 is absent and 10 is present. Never infer coverage from
//! point samples. Interval tests must hold across the entire cell.
use super::*;
use crust_core::mtlx::{BinOp, CmpOp, Op, Program, UnOp};

const SIZE: u32 = 32;
const WORDS: usize = (SIZE * SIZE / 16) as usize;
#[derive(Clone, Copy, Default)]
struct Range(f32, f32);
type Bounds = [Range; 4];
impl Range {
    fn point(x: f32) -> Self {
        Self(x, x)
    }
    fn pad(self) -> Self {
        let d = 2e-6 * (1. + self.0.abs().max(self.1.abs()));
        Self(self.0 - d, self.1 + d)
    }
    fn product(self, b: Self) -> Self {
        let v = [self.0 * b.0, self.0 * b.1, self.1 * b.0, self.1 * b.1];
        Self(
            v.into_iter().fold(f32::INFINITY, f32::min),
            v.into_iter().fold(f32::NEG_INFINITY, f32::max),
        )
        .pad()
    }
    fn sine(self) -> Self {
        // |d sin(x)/dx| <= 1, including intervals spanning an extremum.
        let mid = 0.5 * (self.0 + self.1);
        let half = 0.5 * (self.1 - self.0);
        Self(mid.sin() - half, mid.sin() + half).pad()
    }
}

fn image_bounds(atlas: &Atlas, op: Instruction, u: Range, v: Range) -> Option<Bounds> {
    // Only the interior of a single tile, with every bilinear neighbour
    // included. Border cells and transformed image nodes use the VM.
    if op.aux != 0 || op.data.0 != [1., 1., 0., 0.] {
        return None;
    }
    let id = (op.args[1] as usize..op.args[2] as usize)
        .find(|&i| matches!(atlas.tiles[i].number, 0 | 1001))?;
    let tile = &atlas.tiles[id];
    let native = atlas.native.get(&id);
    let axis = |p: Range, n: u32| {
        let lo = (p.0 * n as f32 - 0.5).floor() as i32;
        let hi = (p.1 * n as f32 - 0.5).floor() as i32 + 1;
        (lo >= 0 && hi < n as i32).then_some(lo as u32..=hi as u32)
    };
    let cols = axis(u, tile.width)?;
    let rows = axis(v, tile.height)?;
    let mut result = [Range(f32::INFINITY, f32::NEG_INFINITY); 4];
    for y in rows {
        for x in cols.clone() {
            let rgba = if let Some(texture) = native {
                texture.eval(
                    (x as f32 + 0.5) / tile.width as f32,
                    (y as f32 + 0.5) / tile.height as f32,
                    0.,
                )
            } else {
                atlas.texels[(tile.offset + y * tile.width + x) as usize].0
            };
            for (r, value) in result.iter_mut().zip(rgba) {
                if !value.is_finite() {
                    return None;
                }
                r.0 = r.0.min(value);
                r.1 = r.1.max(value);
            }
        }
    }
    for r in &mut result {
        if r.0 != r.1 {
            *r = r.pad();
        }
    }
    if op.lanes == 1 {
        result = [result[0]; 4];
    }
    Some(result)
}

fn classify(
    atlas: &Atlas,
    p: &Program,
    images: &[Instruction],
    slot: u32,
    cell: u32,
    values: &mut Vec<Bounds>,
) -> Option<u32> {
    let axis = |i: u32| Range(i as f32 / SIZE as f32, (i + 1) as f32 / SIZE as f32).pad();
    let (u, v) = (axis(cell % SIZE), axis(cell / SIZE));
    values.clear();
    values.extend(p.consts.iter().map(|c| c.v.map(Range::point)));
    let mut tex = images.iter();
    for op in &p.ops {
        let g = |s: u32| values[s as usize];
        let val = match *op {
            Op::TexCoord { shift } if shift == [0.; 2] => {
                [u, v, Range::default(), Range::default()]
            }
            Op::Texture { .. } => image_bounds(atlas, *tex.next()?, u, v)?,
            Op::Extract { a, index } => [g(a)[index.min(3)]; 4],
            Op::Unary { a, op: UnOp::Sin } => g(a).map(Range::sine),
            Op::Binary {
                a,
                b,
                op: BinOp::Mul,
            } => std::array::from_fn(|i| g(a)[i].product(g(b)[i])),
            Op::Binary {
                a,
                b,
                op: BinOp::Sub,
            } => std::array::from_fn(|i| {
                let (x, y) = (g(a)[i], g(b)[i]);
                Range(x.0 - y.1, x.1 - y.0).pad()
            }),
            Op::Unary { a, op: UnOp::Sign } => g(a).map(|x| {
                if x.0 > 0. {
                    Range::point(1.)
                } else if x.1 < 0. {
                    Range::point(-1.)
                } else {
                    Range(-1., 1.)
                }
            }),
            Op::Binary {
                a,
                b,
                op: BinOp::Max,
            } => std::array::from_fn(|i| {
                let (x, y) = (g(a)[i], g(b)[i]);
                Range(x.0.max(y.0), x.1.max(y.1))
            }),
            Op::Mix { fg, bg, m } => std::array::from_fn(|i| {
                let t = g(m)[i];
                if t.0 == 0. && t.1 == 0. {
                    g(bg)[i]
                } else if t.0 == 1. && t.1 == 1. {
                    g(fg)[i]
                } else {
                    Range(f32::NEG_INFINITY, f32::INFINITY)
                }
            }),
            Op::Select {
                cmp,
                value1,
                value2,
                in1,
                in2,
            } => {
                let (x, y) = (g(value1)[0], g(value2)[0]);
                if cmp == CmpOp::Equal {
                    return None;
                }
                if x.0 > y.1 {
                    g(in1)
                } else if x.1 < y.0 {
                    g(in2)
                } else {
                    return None;
                }
            }
            _ => return None,
        };
        if val.iter().any(|r| !r.0.is_finite() || !r.1.is_finite()) {
            return None;
        }
        values.push(val);
    }
    let r = values[slot as usize][0];
    Some(if r.1 <= 0. {
        1
    } else if r.0 >= 1. {
        2
    } else {
        0
    })
}

impl Atlas {
    pub(super) fn micromap(
        &mut self,
        p: &Program,
        root: u32,
        first: u32,
        count: u32,
    ) -> (u32, f32) {
        if p.len() > 256 || !p.reads_chart() {
            return (0, 0.);
        }
        let images: Vec<_> = self.code[first as usize..(first + count) as usize]
            .iter()
            .copied()
            .filter(|o| o.kind == program::IMAGE)
            .collect();
        if images.len()
            != p.ops
                .iter()
                .filter(|o| matches!(o, Op::Texture { .. }))
                .count()
        {
            return (0, 0.);
        }
        let mut edge = 0;
        for image in &images {
            for tile in &self.tiles[image.args[1] as usize..image.args[2] as usize] {
                edge = edge.max(tile.width.max(tile.height));
            }
        }
        let mut bits = [0u32; WORDS];
        let mut values = Vec::with_capacity(p.len());
        for i in 0..SIZE * SIZE {
            let state = classify(self, p, &images, root, i, &mut values).unwrap_or(0);
            bits[(i / 16) as usize] |= state << (2 * (i % 16));
        }
        if bits.iter().all(|&b| b == 0) {
            return (0, 0.);
        }
        let at = self.cells.len() as u32 + 1;
        self.cells.extend(bits);
        (at, edge as f32)
    }
}
impl Maps<'_> {
    #[inline]
    pub(super) fn cell(self, start: u32, u: f32, v: f32) -> u32 {
        if start == 0 || !(u >= 0. && u < 1. && v >= 0. && v < 1.) {
            return 0;
        }
        let i = (v * SIZE as f32) as u32 * SIZE + (u * SIZE as f32) as u32;
        (self.cells[(start - 1 + i / 16) as usize] >> (2 * (i % 16))) & 3
    }
}
