use super::*;

const LEAF: u32 = 1 << 31;
const STACK: usize = 64;

#[inline]
pub(in crate::renderer) fn inverse(d: f32) -> f32 {
    // Zero denotes a parallel slab. Avoid 0 * infinity on its boundary.
    if d == 0. {
        0.
    } else {
        (1. / d).max(f32::MIN).min(f32::MAX)
    }
}

#[inline]
pub(in crate::renderer) fn slab(p: f32, inv: f32, lo: f32, hi: f32, near: &mut f32, far: &mut f32) {
    if inv == 0. {
        if p < lo || p > hi {
            *near = f32::INFINITY;
        }
    } else {
        let a = (lo - p) * inv;
        let b = (hi - p) * inv;
        *near = near.max(a.min(b));
        *far = far.min(a.max(b));
    }
}

#[inline]
fn entry(node: &Node, i: usize, r: Ray, inv: Vec3) -> f32 {
    let mut near = r.t_min;
    let mut far = r.t_max;
    for axis in 0..3 {
        let f = node.frame[axis];
        let k = i * 6 + axis * 2;
        let lo = anchor(f) + step(f) * node.planes[k] as f32;
        let hi = anchor(f) + step(f) * node.planes[k + 1] as f32;
        slab(
            component(r.origin, axis),
            component(inv, axis),
            lo,
            hi,
            &mut near,
            &mut far,
        );
    }
    if near <= far && near < r.t_max {
        near
    } else {
        f32::INFINITY
    }
}

#[inline]
fn intersect(
    block: &Block,
    ray: &mut Ray,
    normal: &mut Vec3,
    any: bool,
    seed: &mut u32,
    accept: &impl Fn(u32, Vec3, f32, Vec3, &mut u32) -> bool,
) -> u32 {
    if block.count >= SPHERE {
        let center = block.vertices[0];
        let radius = block.vertices[1].x;
        let delta = center - ray.origin;
        let b = delta.dot(ray.direction);
        let det = b * b - delta.length_squared() + radius * radius;
        if det < 0. {
            return u32::MAX;
        }
        let root = det.sqrt();
        let mut t = b - root;
        loop {
            if t >= ray.t_min && t < ray.t_max {
                let p = ray.at(t);
                if accept(block.base, p, t, p - center, seed) {
                    ray.t_max = t;
                    if !any {
                        *normal = p - center;
                    }
                    return block.base;
                }
            }
            if t >= b + root {
                break;
            }
            t = b + root;
        }
        return u32::MAX;
    }
    let mut hit = u32::MAX;
    let indices = block.indices;
    for i in 0..block.len() {
        let [a, b, c] = block.triangle(indices, i);
        let ab = b - a;
        let ac = c - a;
        let t = ray.triangle_distance(a, ab, ac);
        if t >= ray.t_min
            && t < ray.t_max
            && accept(block.base + i, ray.at(t), t, ab.cross(ac), seed)
        {
            ray.t_max = t;
            hit = block.base + i;
            if any {
                return hit;
            }
            *normal = ab.cross(ac);
        }
    }
    hit
}

#[inline]
pub(in crate::renderer) fn trace(
    ray: &mut Ray,
    nodes: &[Node],
    blocks: &[Block],
    normal: &mut Vec3,
    any: bool,
) -> u32 {
    trace_with(ray, nodes, blocks, normal, any, &mut 0, |_, _, _, _, _| {
        true
    })
}

// Only an accepted candidate shortens the search interval. An any-hit
// shadow query returns immediately on the first accepted surface.
#[inline]
pub(in crate::renderer) fn trace_with(
    ray: &mut Ray,
    nodes: &[Node],
    blocks: &[Block],
    normal: &mut Vec3,
    any: bool,
    seed: &mut u32,
    accept: impl Fn(u32, Vec3, f32, Vec3, &mut u32) -> bool,
) -> u32 {
    // A standalone VDB needs no surface BVH.
    if nodes.is_empty() {
        return u32::MAX;
    }
    let original_max = ray.t_max;
    let initial_seed = *seed;
    let d = ray.direction;
    let inv = Vec3::new(inverse(d.x), inverse(d.y), inverse(d.z));
    // Only the prefix 0..len is live. Avoid clearing 512 bytes of local
    // memory on every camera, continuation and shadow query.
    let mut stack = [core::mem::MaybeUninit::<(u32, f32)>::uninit(); STACK];
    stack[0].write((0, ray.t_min));
    let mut len = 1usize;
    let mut hit = u32::MAX;
    while len > 0 {
        len -= 1;
        // SAFETY: the root and every pushed child are written before len grows.
        let (id, distance) = unsafe { stack[len].assume_init() };
        if distance >= ray.t_max {
            continue;
        }
        if id & LEAF != 0 {
            let h = intersect(
                &blocks[(id & !LEAF) as usize],
                ray,
                normal,
                any,
                seed,
                &accept,
            );
            if h != u32::MAX {
                if any {
                    return h;
                }
                hit = h;
            }
            continue;
        }
        let node = &nodes[id as usize];
        let mut child = node.child;
        let mut leaf = node.leaf;
        let start = len;
        let mut i = 0usize;
        while i < 7 && node.planes[i * 6] <= node.planes[i * 6 + 1] {
            let interior = node.interior & (1 << i) != 0;
            let mut t = entry(node, i, *ray, inv);
            i += 1;
            while i < 7 && node.merged & (1 << i) != 0 {
                t = t.min(entry(node, i, *ray, inv));
                i += 1;
            }
            let target = if interior {
                child += 1;
                child - 1
            } else {
                leaf += 1;
                (leaf - 1) | LEAF
            };
            if t == f32::INFINITY {
                continue;
            }
            if len == STACK {
                // Very deep overlapping trees must never lose a subtree.
                // Restart the entire query so rejected fractional hits
                // cannot receive a second chance on overflow.
                ray.t_max = original_max;
                *seed = initial_seed;
                hit = u32::MAX;
                for j in 0..blocks.len() {
                    let h = intersect(&blocks[j], ray, normal, any, seed, &accept);
                    if h != u32::MAX {
                        if any {
                            return h;
                        }
                        hit = h;
                    }
                }
                return hit;
            }
            let mut j = len;
            while j > start {
                // SAFETY: j - 1 is in the initialized prefix, below the insertion slot.
                let previous = unsafe { stack[j - 1].assume_init() };
                if !(previous.1 < t) {
                    break;
                }
                stack[j].write(previous);
                j -= 1;
            }
            stack[j].write((target, t));
            len += 1;
        }
    }
    hit
}
