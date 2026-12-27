//! CUDA interpreter for the optimized, topologically sorted MaterialX program.
//! The importer validates slot counts and operand ordering before upload.
use super::*;
use crust_core::mtlx::{BinOp, CmpOp, UnOp};

pub(super) const LIMIT: usize = 48;
pub(super) type Slots = [Value; LIMIT];

#[repr(C)]
#[derive(Clone, Copy, Default, cuda_core::DeviceCopy)]
pub(crate) struct Value(pub [f32; 4]);

impl Value {
    #[inline]
    fn xyz(v: Vec3) -> Self {
        Self([v.x, v.y, v.z, 0.])
    }
    #[inline]
    fn rgb(self) -> Vec3 {
        Vec3::new(self.0[0], self.0[1], self.0[2])
    }
    #[inline]
    fn blend(self, b: Self, t: f32) -> Self {
        let mut v = self;
        for i in 0..4 {
            v.0[i] += t * (b.0[i] - self.0[i]);
        }
        v
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default, cuda_core::DeviceCopy)]
pub(crate) struct Instruction {
    pub kind: u32,
    pub args: [u32; 5],
    pub data: Value,
    pub aux: u32,
    pub lanes: u32,
    pub input_lanes: u32,
}

#[repr(C)]
#[derive(Clone, Copy, cuda_core::DeviceCopy)]
pub(crate) struct Tile {
    pub number: u32,
    pub width: u32,
    pub height: u32,
    pub offset: u32,
}

pub(super) const CONSTANT: u32 = 0;
pub(super) const UV: u32 = 1;
pub(super) const POSITION: u32 = 2;
pub(super) const NORMAL: u32 = 3;
pub(super) const VIEW: u32 = 4;
pub(super) const IMAGE: u32 = 5;
pub(super) const NORMAL_MAP: u32 = 6;
pub(super) const BINARY: u32 = 7;
pub(super) const UNARY: u32 = 8;
pub(super) const MIX_VALUE: u32 = 9;
pub(super) const CLAMP: u32 = 10;
pub(super) const CONTRAST: u32 = 11;
pub(super) const INVERT: u32 = 12;
pub(super) const CONVERT: u32 = 13;
pub(super) const EXTRACT: u32 = 14;
pub(super) const COMBINE3: u32 = 15;
pub(super) const COMBINE2: u32 = 16;
pub(super) const DOT: u32 = 17;
pub(super) const LUMA: u32 = 18;
pub(super) const SMOOTH: u32 = 19;
pub(super) const SELECT: u32 = 20;
pub(super) const REMAP: u32 = 21;

#[inline]
fn binary(op: u32, x: f32, y: f32) -> f32 {
    if op == BinOp::Add as u32 {
        x + y
    } else if op == BinOp::Sub as u32 {
        x - y
    } else if op == BinOp::Mul as u32 {
        x * y
    } else if op == BinOp::Div as u32 {
        if y.abs() > 1e-20 { x / y } else { 0. }
    } else if op == BinOp::Min as u32 {
        x.min(y)
    } else if op == BinOp::Max as u32 {
        x.max(y)
    } else if op == BinOp::Modulo as u32 {
        if y == 0. { x } else { x - y * (x / y).floor() }
    } else if y == 0. {
        1.
    } else if x == 0. || (x < 0. && y != y.floor()) {
        0.
    } else {
        x.powf(y).max(-f32::MAX).min(f32::MAX)
    }
}
#[inline]
fn unary(op: u32, x: f32) -> f32 {
    if op == UnOp::Abs as u32 {
        x.abs()
    } else if op == UnOp::Ln as u32 {
        x.max(f32::MIN_POSITIVE).ln()
    } else if op == UnOp::Exp as u32 {
        x.max(-88.).min(88.).exp()
    } else if op == UnOp::Sin as u32 {
        x.sin()
    } else if op == UnOp::Cos as u32 {
        x.cos()
    } else if op == UnOp::Asin as u32 {
        x.max(-1.).min(1.).asin()
    } else if op == UnOp::Acos as u32 {
        x.max(-1.).min(1.).acos()
    } else if op == UnOp::Sqrt as u32 {
        x.max(0.).sqrt()
    } else if op == UnOp::Floor as u32 {
        x.floor()
    } else if op == UnOp::Ceil as u32 {
        x.ceil()
    } else if x > 0. {
        1.
    } else if x < 0. {
        -1.
    } else {
        0.
    }
}
impl Maps<'_> {
    #[inline]
    fn image(self, op: Instruction, u: f32, v: f32) -> Value {
        let [sx, sy, ox, oy] = op.data.0;
        let (u, v) = (u * sx + ox, v * sy + oy);
        let black = Value([0., 0., 0., 1.]);
        if !u.is_finite() || !v.is_finite() {
            return black;
        }
        let (tu, tv) = (u.floor(), v.floor());
        for i in op.args[1]..op.args[2] {
            let tile = self.tiles[i as usize];
            if tile.number != 0 {
                if tu < 0. || tv < 0. || tu >= 10. || tv >= 10. {
                    return black;
                }
                if tile.number != 1001 + tu as u32 + 10 * tv as u32 {
                    continue;
                }
            }
            let w = tile.width;
            let h = tile.height;
            let x = ((u - tu) * w as f32 - 0.5).max(0.).min((w - 1) as f32);
            let y = ((v - tv) * h as f32 - 0.5).max(0.).min((h - 1) as f32);
            let a = tile.offset + y as u32 * w;
            let b = tile.offset + (y as u32 + 1).min(h - 1) * w;
            let j = x as u32;
            let k = (j + 1).min(w - 1);
            let t = x - j as f32;
            let p = self.texels;
            let low = p[(a + j) as usize].blend(p[(a + k) as usize], t);
            let high = p[(b + j) as usize].blend(p[(b + k) as usize], t);
            return low.blend(high, y - y.floor());
        }
        black
    }

    #[inline(always)]
    pub(super) fn evaluate(
        self,
        chart: Chart,
        slots: &mut Slots,
        hit: Vec3,
        view: Vec3,
        n: Vec3,
        t: Vec3,
        u: f32,
        v: f32,
    ) {
        for i in 0..chart.count {
            let op = self.code[(chart.first + i) as usize];
            let [a, b, c, d, e] = op.args;
            let x = slots[a as usize];
            let mut out = match op.kind {
                CONSTANT => op.data,
                UV => Value([u, v, 0., 0.]),
                POSITION => Value::xyz(hit),
                NORMAL => Value::xyz(n),
                VIEW => Value::xyz(-view),
                IMAGE => {
                    if op.aux == 0 {
                        self.image(op, u, v)
                    } else {
                        self.image(op, x.0[0], x.0[1])
                    }
                }
                NORMAL_MAP => {
                    let scale = slots[b as usize].0;
                    let enc = x.rgb() * 2. - WHITE;
                    let local = Vec3::new(enc.x * scale[0], enc.y * scale[1], enc.z.max(1e-4));
                    Value::xyz(mapped(n, t, local, n))
                }
                EXTRACT => Value([x.0[op.aux as usize]; 4]),
                COMBINE3 => Value([x.0[0], slots[b as usize].0[0], slots[c as usize].0[0], 0.]),
                COMBINE2 => {
                    let mut z = Value([0.; 4]);
                    for j in 0..op.lanes {
                        z.0[j as usize] = if j < op.input_lanes {
                            x.0[j as usize]
                        } else {
                            slots[b as usize].0[(j - op.input_lanes) as usize]
                        };
                    }
                    z
                }
                DOT | LUMA => {
                    let mut sum = 0.;
                    for j in 0..op.input_lanes {
                        sum += x.0[j as usize] * slots[b as usize].0[j as usize];
                    }
                    Value([sum, sum, sum, if op.kind == LUMA { x.0[3] } else { sum }])
                }
                SELECT => {
                    let y = slots[b as usize].0[0];
                    let take = if op.aux == CmpOp::Greater as u32 {
                        x.0[0] > y
                    } else if op.aux == CmpOp::GreaterEq as u32 {
                        x.0[0] >= y
                    } else {
                        x.0[0] == y
                    };
                    slots[if take { c } else { d } as usize]
                }
                UNARY if op.aux == UnOp::Normalize as u32 => {
                    let mut sum = 0.;
                    for j in 0..op.lanes {
                        sum += x.0[j as usize] * x.0[j as usize];
                    }
                    let mut z = x;
                    if sum > 1e-40 {
                        let inv = 1. / sum.sqrt();
                        for j in 0..op.lanes {
                            z.0[j as usize] *= inv;
                        }
                    }
                    z
                }
                _ => {
                    let mut z = Value([0.; 4]);
                    for j in 0..op.lanes as usize {
                        let (x, y, w) = (x.0[j], slots[b as usize].0[j], slots[c as usize].0[j]);
                        z.0[j] = match op.kind {
                            UNARY => unary(op.aux, x),
                            BINARY => binary(op.aux, x, y),
                            MIX_VALUE => y * (1. - w) + x * w,
                            CLAMP => x.min(w).max(y),
                            INVERT => y - x,
                            CONTRAST => (x - w) * y + w,
                            CONVERT => {
                                if op.input_lanes == 1 || j < op.input_lanes as usize {
                                    x
                                } else if j == 3 {
                                    1.
                                } else {
                                    0.
                                }
                            }
                            SMOOTH => {
                                if x < y {
                                    0.
                                } else if x >= w {
                                    1.
                                } else {
                                    let t = (x - y) / (w - y);
                                    t * t * (3. - 2. * t)
                                }
                            }
                            REMAP => {
                                let low = slots[d as usize].0[j];
                                low + (slots[e as usize].0[j] - low)
                                    * binary(BinOp::Div as u32, x - y, w - y)
                            }
                            _ => 0.,
                        };
                    }
                    z
                }
            };
            if op.lanes == 1 {
                out = Value([out.0[0]; 4]);
            }
            slots[i as usize] = out;
        }
    }
}

// Zero means the uploaded constant parameter is already final.
#[repr(C)]
#[derive(Clone, Copy, Default, cuda_core::DeviceCopy)]
pub(super) struct Bindings {
    pub color: u32,
    pub rough: u32,
    pub weight: u32,
    pub normal: u32,
    pub ior: u32,
    pub tint: u32,
}

impl Bindings {
    #[inline]
    pub(super) fn apply(self, mut p: Param, slots: &Slots, multiply: bool, n: Vec3) -> Param {
        if self.color != 0 {
            p.color = slots[(self.color - 1) as usize].rgb();
            if multiply {
                let c = p.color;
                p.color = Vec3::new(
                    c.x.max(0.).min(1.),
                    c.y.max(0.).min(1.),
                    c.z.max(0.).min(1.),
                );
            }
        }
        if self.rough != 0 {
            p.alpha = slots[(self.rough - 1) as usize].0[0].max(0.).min(1.);
        }
        if self.weight != 0 {
            p.weight = slots[(self.weight - 1) as usize].0[0].max(0.).min(1.);
        }
        if self.ior != 0 {
            p.ior = slots[(self.ior - 1) as usize].0[0].max(1.);
        }
        if self.tint != 0 {
            p.f82 =
                super::super::fresnel::coefficient(p.color, slots[(self.tint - 1) as usize].rgb());
        }
        p.normal = if self.normal == 0 {
            n
        } else {
            slots[(self.normal - 1) as usize].rgb()
        };
        p
    }
}
