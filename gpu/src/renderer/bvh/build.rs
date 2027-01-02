//! CPU construction for static geometry. Only packed blocks and reordered
//! attributes survive the upload to the CUDA renderer.
use super::*;
use crate::Result;

#[derive(Clone, Copy, Debug, Default)]
pub(crate) enum Builder {
    #[default]
    Msah,
    Greedy,
    Unmerged,
}

#[derive(Default)]
pub(crate) struct Tree {
    pub nodes: Vec<Node>,
    pub blocks: Vec<Block>,
    pub materials: Vec<super::super::Material>,
}
#[derive(Clone, Copy)]
struct Bounds {
    lo: Vec3,
    hi: Vec3,
}
impl Bounds {
    const EMPTY: Self = Self {
        lo: Vec3::new(f32::MAX, f32::MAX, f32::MAX),
        hi: Vec3::new(f32::MIN, f32::MIN, f32::MIN),
    };
    #[inline]
    fn extend(&mut self, p: Vec3) {
        self.lo = Vec3::new(self.lo.x.min(p.x), self.lo.y.min(p.y), self.lo.z.min(p.z));
        self.hi = Vec3::new(self.hi.x.max(p.x), self.hi.y.max(p.y), self.hi.z.max(p.z));
    }
    #[inline]
    fn union(&mut self, b: Self) {
        self.extend(b.lo);
        self.extend(b.hi);
    }
    #[inline]
    fn area(self) -> f64 {
        let d = self.hi - self.lo;
        let (x, y, z) = (d.x as f64, d.y as f64, d.z as f64);
        2. * (x * y + y * z + x * z)
    }
}
#[inline]
fn bounds(s: Surface) -> Bounds {
    let v = Vec3::new(s.radius, s.radius, s.radius);
    let mut b = Bounds {
        lo: s.a - v,
        hi: s.a + v,
    };
    if s.radius == 0. {
        b.extend(s.b);
        b.extend(s.c);
    }
    b
}
#[inline]
fn center(s: Surface) -> Vec3 {
    if s.radius > 0. {
        s.a
    } else {
        (s.a + s.b + s.c) * (1. / 3.)
    }
}
const BINS: usize = 12;
#[inline]
fn bin(v: f32, min: f32, scale: f32) -> usize {
    (((v - min) * scale) as usize).min(BINS - 1)
}

// Twelve centroid bins per axis. Switch to balanced splits at depth 32
// to bound recursion for pathological distributions.
#[inline]
fn partition(items: &mut [Surface], node: &mut Binary, depth: u32) -> usize {
    let mut centroids = Bounds::EMPTY;
    node.bounds = Bounds::EMPTY;
    for &item in items.iter() {
        node.bounds.union(bounds(item));
        centroids.extend(center(item));
    }
    let mut best = f64::INFINITY;
    let mut axis = 0;
    let mut plane = 0;
    let mut scale = 0.;
    let mut offset = 0.;
    if items.len() > 2 && depth < 32 {
        for a in 0..3 {
            let min = component(centroids.lo, a);
            let d = component(centroids.hi, a) - min;
            if d <= 1e-20 {
                continue;
            }
            let mul = BINS as f32 / d;
            let mut boxes = [Bounds::EMPTY; BINS];
            let mut counts = [0u32; BINS];
            for &s in items.iter() {
                let k = bin(component(center(s), a), min, mul);
                counts[k] += 1;
                boxes[k].union(bounds(s));
            }
            let mut prefix = [0f64; BINS];
            let mut l = Bounds::EMPTY;
            let mut n = 0;
            for k in 0..BINS {
                if counts[k] > 0 {
                    l.union(boxes[k]);
                    n += counts[k];
                }
                prefix[k] = l.area() * n as f64;
            }
            let mut r = Bounds::EMPTY;
            n = 0;
            for j in 1..BINS {
                let k = BINS - j;
                if counts[k] > 0 {
                    r.union(boxes[k]);
                    n += counts[k];
                }
                let cost = prefix[k - 1] + r.area() * n as f64;
                if cost < best && n > 0 && n < node.count {
                    best = cost;
                    axis = a;
                    plane = k;
                    scale = mul;
                    offset = min;
                }
            }
        }
    }
    let mut mid = 0;
    if plane > 0 {
        for i in 0..items.len() {
            if bin(component(center(items[i]), axis), offset, scale) < plane {
                items.swap(mid, i);
                mid += 1;
            }
        }
    }
    if mid == 0 || mid == items.len() {
        items.len() / 2
    } else {
        mid
    }
}

#[derive(Clone, Copy)]
struct Binary {
    bounds: Bounds,
    first: u32,
    count: u32,
    left: u32,
    // Minimum area-weighted bytes for an exact forest of k roots.
    cost: [f64; 8],
    left_width: [u8; 8],
    width: u8,
}
impl Binary {
    #[inline]
    fn range(first: u32, count: u32) -> Self {
        Self {
            first,
            count,
            left: 0,
            bounds: Bounds::EMPTY,
            cost: [f64::INFINITY; 8],
            left_width: [0; 8],
            width: 0,
        }
    }
    #[inline]
    fn append(&self, block: &mut Block, items: &[Surface]) -> bool {
        if self.count + block.len() > 8 {
            return false;
        }
        for j in self.first..self.first + self.count {
            if !block.push(items[j as usize]) {
                return false;
            }
        }
        true
    }
}

// Children are solved before the parent. Costs omit the common root-area divisor.
#[inline]
fn solve(node: &mut Binary, tree: &[Binary], items: &[Surface], greedy: bool) {
    let area = node.bounds.area();
    let mut test = Block::EMPTY;
    if node.append(&mut test, items) {
        node.cost[1] = 128. * area;
    }
    if node.count == 1 {
        return;
    }
    let l = &tree[node.left as usize];
    let r = &tree[node.left as usize + 1];
    if greedy {
        if node.count > 8 || l.width != 0 || r.width != 0 || node.cost[1] == f64::INFINITY {
            node.width = 2;
        }
        return;
    }
    for k in 2..8 {
        for a in 1..k {
            let cost = l.cost[a] + r.cost[k - a];
            if cost < node.cost[k] {
                node.cost[k] = cost;
                node.left_width[k] = a as u8;
            }
        }
        let cost = node.cost[k] + 64. * area;
        if cost < node.cost[1] {
            node.cost[1] = cost;
            node.width = k as u8;
        }
    }
}

// Each work item describes the children of one physical wide block.
#[derive(Clone, Copy)]
struct Wide {
    ids: [u32; 7],
    len: usize,
}
impl Wide {
    const EMPTY: Self = Self {
        ids: [0; 7],
        len: 0,
    };
    #[inline]
    fn add(&mut self, id: u32) {
        self.ids[self.len] = id;
        self.len += 1;
    }
    #[inline]
    fn expand(&mut self, id: u32, tree: &[Binary], greedy: bool) {
        let start = self.len;
        let mut widths = [0usize; 7];
        widths[start] = tree[id as usize].width as usize;
        self.add(id);
        while self.len < 7 {
            let mut pos = 7;
            let mut largest = -1.;
            for j in start..self.len {
                let n = &tree[self.ids[j] as usize];
                if greedy {
                    if n.width != 0 && n.bounds.area() > largest {
                        pos = j;
                        largest = n.bounds.area();
                    }
                } else if widths[j] > 1 {
                    pos = j;
                    break;
                }
            }
            if pos == 7 {
                break;
            }
            let n = &tree[self.ids[pos] as usize];
            let k = widths[pos];
            let a = n.left_width[k] as usize;
            let mut j = self.len;
            while j > pos + 1 {
                self.ids[j] = self.ids[j - 1];
                widths[j] = widths[j - 1];
                j -= 1;
            }
            self.ids[pos] = n.left;
            self.ids[pos + 1] = n.left + 1;
            widths[pos] = a;
            widths[pos + 1] = k - a;
            self.len += 1;
        }
    }
}

#[inline]
fn frame(lo: f32, hi: f32) -> u32 {
    // Drop eight mantissa bits toward -infinity. Pad before rounding so
    // reconstruction also encloses zero-thickness boxes and shared edges.
    let pad = lo.abs().max(hi.abs()).max(1.) * 1e-6;
    let x = lo - pad;
    let bits = if x < 0. {
        x.to_bits() + 255
    } else {
        x.to_bits()
    } & !255;
    let span = (hi + pad) - anchor(bits);
    let mut exp = ((span / 255.).to_bits() >> 23).max(1);
    while step(exp) * 255. < span {
        exp += 1;
    }
    bits | exp
}

#[inline]
fn encode(w: Wide, tree: &[Binary]) -> Node {
    let mut node = Node {
        child: 0,
        leaf: 0,
        frame: [0; 3],
        interior: 0,
        merged: 0,
        planes: [0; 42],
    };
    let mut total = Bounds::EMPTY;
    for i in 0..w.len {
        total.union(tree[w.ids[i] as usize].bounds);
    }
    for a in 0..3 {
        let f = frame(component(total.lo, a), component(total.hi, a));
        node.frame[a] = f;
        let x = anchor(f);
        let d = step(f);
        for i in 0..w.len {
            let b = tree[w.ids[i] as usize].bounds;
            let lo = component(b.lo, a);
            let hi = component(b.hi, a);
            let mut l = (((lo - x) / d) as u32).min(255);
            let mut h = (((hi - x) / d) as u32).min(255);
            if l > 0 && x + d * l as f32 > lo {
                l -= 1;
            }
            if h < 255 && x + d * (h as f32) < hi {
                h += 1;
            }
            node.planes[i * 6 + a * 2] = l as u8;
            node.planes[i * 6 + a * 2 + 1] = h as u8;
        }
    }
    // A reversed X interval marks unused slots without a separate count.
    for i in w.len..7 {
        node.planes[i * 6] = 255;
    }
    node
}

fn binary(tree: &mut Vec<Binary>, items: &mut [Surface], id: usize, depth: u32, greedy: bool) {
    let mut node = tree[id];
    let begin = node.first as usize;
    let mid = partition(
        &mut items[begin..begin + node.count as usize],
        &mut node,
        depth,
    ) as u32;
    if node.count > 1 {
        let left = tree.len();
        node.left = left as u32;
        tree.push(Binary::range(node.first, mid));
        tree.push(Binary::range(node.first + mid, node.count - mid));
        binary(tree, items, left, depth + 1, greedy);
        binary(tree, items, left + 1, depth + 1, greedy);
    }
    solve(&mut node, tree, items, greedy);
    tree[id] = node;
}

pub(in crate::renderer) fn build(input: &[Surface], mode: Builder) -> Result<Tree> {
    if input.is_empty() {
        return Ok(Tree::default());
    }
    if input.len() > i32::MAX as usize {
        return Err("BVH supports at most 2147483647 primitives".into());
    }
    for s in input {
        // Leave headroom for point sums, sphere extents and frame padding.
        for v in [
            s.a.x, s.a.y, s.a.z, s.b.x, s.b.y, s.b.z, s.c.x, s.c.y, s.c.z, s.radius,
        ] {
            if !v.is_finite() || v.abs() > f32::MAX / 16. {
                return Err("geometry exceeds the supported BVH coordinate range".into());
            }
        }
    }
    let greedy = matches!(mode, Builder::Greedy);
    let merge = !matches!(mode, Builder::Unmerged);
    let mut items = input.to_vec();
    let mut tree = Vec::new();
    tree.try_reserve_exact(2 * items.len() - 1)?;
    tree.push(Binary::range(0, items.len() as u32));
    binary(&mut tree, &mut items, 0, 0, greedy);
    let mut root = Wide::EMPTY;
    if tree[0].width == 0 {
        root.add(0);
    } else {
        root.expand(0, &tree, greedy);
    }
    let mut queue = vec![root];
    let mut out = Tree {
        nodes: vec![],
        blocks: vec![],
        materials: Vec::with_capacity(items.len()),
    };
    while out.nodes.len() < queue.len() {
        let w = queue[out.nodes.len()];
        let mut sorted = Wide::EMPTY;
        // Put siblings of the same kind together for consecutive merging.
        for leaf in [false, true] {
            for &id in &w.ids[..w.len] {
                if (tree[id as usize].width == 0) == leaf {
                    sorted.add(id);
                }
            }
        }
        let mut node = encode(sorted, &tree);
        node.child = queue.len() as u32;
        node.leaf = out.blocks.len() as u32;
        for (i, &id) in sorted.ids[..sorted.len].iter().enumerate() {
            let n = &tree[id as usize];
            if n.width != 0 {
                node.interior |= 1 << i;
                let mut next = Wide::EMPTY;
                next.expand(id, &tree, greedy);
                if merge
                    && queue.len() > node.child as usize
                    && queue.last().unwrap().len + next.len <= 7
                {
                    node.merged |= 1 << i;
                    let previous = queue.last_mut().unwrap();
                    for &index in &next.ids[..next.len] {
                        previous.add(index);
                    }
                } else {
                    queue.push(next);
                }
            } else {
                // Commit only a successful trial, as a tenth distinct vertex
                // can invalidate a candidate even when triangle count fits.
                let mut packed = false;
                if merge && !greedy && out.blocks.len() > node.leaf as usize {
                    let previous = out.blocks.last_mut().unwrap();
                    let mut trial = *previous;
                    if n.append(&mut trial, &items) {
                        *previous = trial;
                        node.merged |= 1 << i;
                        packed = true;
                    }
                }
                if !packed {
                    let mut block = Block::EMPTY;
                    block.base = out.materials.len() as u32;
                    if !n.append(&mut block, &items) {
                        return Err("invalid BVH leaf packing".into());
                    }
                    out.blocks.push(block);
                }
                for j in n.first..n.first + n.count {
                    out.materials.push(items[j as usize].material);
                }
            }
        }
        out.nodes.push(node);
    }
    assert_eq!(out.materials.len(), input.len());
    Ok(out)
}
