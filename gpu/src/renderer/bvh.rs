//! Haydel et al. (HPG 2026), sections 3–4. A merged group keeps all its
//! parent boxes but has exactly one destination and one traversal entry.
#[cfg(test)]
use super::sphere_distance;
use super::{Ray, Surface, Vec3};
mod build;
pub(crate) use build::Builder;
pub(super) use build::build;
mod trace;
pub(super) use trace::{inverse, slab, trace, trace_with};

#[repr(C)]
#[derive(Clone, Copy, cuda_core::DeviceCopy)]
pub(crate) struct Node {
    child: u32,
    leaf: u32,
    frame: [u32; 3],
    interior: u8,
    merged: u8,
    planes: [u8; 42],
}

// Low 4 bits of count encode triangle count. A sphere is a singleton with
// a sentinel count and its centre and radius in the first two vertex slots.
#[repr(C)]
#[derive(Clone, Copy, cuda_core::DeviceCopy)]
pub(crate) struct Block {
    base: u32,
    count: u32,
    // One word per corner, one four-bit vertex index per triangle.
    // Traversal can load all three words once before the triangle loop.
    indices: [u32; 3],
    vertices: [Vec3; 9],
}
const _: () = {
    assert!(size_of::<Node>() == 64);
    assert!(size_of::<Block>() == 128);
};
const SPHERE: u32 = 256;
impl Block {
    const EMPTY: Self = Self {
        base: 0,
        count: 0,
        indices: [0; 3],
        vertices: [Vec3::ZERO; 9],
    };
    #[inline]
    fn len(&self) -> u32 {
        self.count & 15
    }
    #[inline]
    fn triangle(&self, indices: [u32; 3], triangle: u32) -> [Vec3; 3] {
        let shift = triangle * 4;
        let a = ((indices[0] >> shift) & 15) as usize;
        let b = ((indices[1] >> shift) & 15) as usize;
        let c = ((indices[2] >> shift) & 15) as usize;
        // Check all three local indices together before fetching vertices.
        assert!((a < 9) & (b < 9) & (c < 9));
        [self.vertices[a], self.vertices[b], self.vertices[c]]
    }
    #[inline]
    fn push(&mut self, s: Surface) -> bool {
        if self.len() == 8 || self.count >= SPHERE {
            return false;
        }
        if s.radius > 0. {
            if self.count != 0 {
                return false;
            }
            self.vertices[0] = s.a;
            self.vertices[1].x = s.radius;
            self.count = SPHERE + 1;
            return true;
        }
        let mut size = self.count >> 4;
        for k in 0..3 {
            let p = if k == 0 {
                s.a
            } else if k == 1 {
                s.b
            } else {
                s.c
            };
            let mut j = 0;
            while j < size {
                let v = self.vertices[j as usize];
                if v.x == p.x && v.y == p.y && v.z == p.z {
                    break;
                }
                j += 1;
            }
            if j == 9 {
                return false;
            }
            if j == size {
                self.vertices[j as usize] = p;
                size += 1;
            }
            self.indices[k] |= j << (self.len() * 4);
        }
        self.count = (size << 4) + (self.len() + 1);
        true
    }
}

#[inline]
fn component(v: Vec3, axis: usize) -> f32 {
    if axis == 0 {
        v.x
    } else if axis == 1 {
        v.y
    } else {
        v.z
    }
}
#[inline]
fn anchor(frame: u32) -> f32 {
    f32::from_bits(frame & !255)
}
#[inline]
fn step(frame: u32) -> f32 {
    f32::from_bits((frame & 255) << 23)
}

#[cfg(test)]
mod tests;
