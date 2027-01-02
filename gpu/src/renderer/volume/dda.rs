//! Piecewise constant extinction bounds on 8-voxel intervals. Traverse in
//! brick coordinates but keep the parameter in world distance from entry.
use super::{Fog, Ray, Vec3, product};

#[derive(Clone, Copy)]
struct Axis {
    cell: u32,
    step: i32,
    next: f32,
    delta: f32,
}

impl Axis {
    #[inline]
    fn new(pos: f32, dir: f32, size: u32) -> Self {
        let cell = (pos as u32).min(size - 1);
        if dir == 0. {
            return Self {
                cell,
                step: 0,
                next: f32::INFINITY,
                delta: f32::INFINITY,
            };
        }
        let positive = dir > 0.;
        let plane = cell + positive as u32;
        Self {
            cell,
            step: if positive { 1 } else { -1 },
            next: ((plane as f32 - pos) / dir).max(0.),
            delta: 1. / dir.abs(),
        }
    }

    // Number of internal planes before reaching the far face of
    // the aligned empty node, measured in the direction of travel.
    #[inline]
    fn internal(self, mask: u32) -> u32 {
        if self.step > 0 {
            !self.cell & mask
        } else {
            self.cell & mask
        }
    }

    #[inline]
    fn exit(self, mask: u32) -> f32 {
        if self.step == 0 {
            return f32::INFINITY;
        }
        self.next + self.delta * self.internal(mask) as f32
    }

    #[inline]
    fn jump(&mut self, stop: f32, mask: u32, size: u32) {
        if self.next > stop {
            return;
        }
        let inner = self.internal(mask);
        // Force the limiting axis through the face even if division
        // rounds down. Other axes must stay inside the empty node.
        let count = if self.exit(mask) <= stop {
            inner + 1
        } else {
            (1 + ((stop - self.next) / self.delta) as u32).min(inner)
        };
        let cell = self.cell.wrapping_add((self.step * count as i32) as u32);
        if cell >= size {
            self.cell = if self.step > 0 { size - 1 } else { 0 };
            self.next = f32::INFINITY;
        } else {
            self.cell = cell;
            self.next += self.delta * count as f32;
        }
    }

    #[inline]
    fn advance(&mut self, end: f32, size: u32) {
        if self.next <= end {
            let cell = self.cell.wrapping_add(self.step as u32);
            // The analytic slab exit can round past the last brick face.
            // Extend that last cell through the residual segment.
            if cell >= size {
                self.next = f32::INFINITY;
            } else {
                self.cell = cell;
                self.next += self.delta;
            }
        }
    }
}

pub(super) struct Walk {
    x: Axis,
    y: Axis,
    z: Axis,
    end: f32,
}

impl Walk {
    #[inline]
    pub fn new(fog: Fog, ray: Ray, a: f32, b: f32) -> Self {
        let grid = fog.grid;
        let scale = grid.half * 0.125;
        let pos = product(fog.local(ray.at(a)) + Vec3::new(1., 1., 1.), scale);
        let direction = |i: usize| {
            let [x, y, z, _] = fog.rows[i];
            Vec3::new(x, y, z).dot(ray.direction)
        };
        Self {
            x: Axis::new(pos.x, direction(0) * scale.x, grid.pages_x),
            y: Axis::new(pos.y, direction(1) * scale.y, grid.pages_y),
            z: Axis::new(pos.z, direction(2) * scale.z, grid.pages_z()),
            end: b - a,
        }
    }

    /// Consume optical depth across boundaries, including exact edge and
    /// corner ties. Empty cells consume neither depth nor random numbers.
    #[inline]
    pub fn candidate(
        &mut self,
        grid: super::Grid,
        data: &[u32],
        distance: &mut f32,
        mut tau: f32,
    ) -> Option<f32> {
        loop {
            if tau >= grid.majorant * (self.end - *distance) {
                return None;
            }
            let stop = self.x.next.min(self.y.next).min(self.z.next).min(self.end);
            let page = self.x.cell + grid.pages_x * (self.y.cell + grid.pages_y * self.z.cell);
            let word = data[(grid.bounds + page) as usize];
            if (cfg!(feature = "vdb-hierarchy") || !cfg!(feature = "vdb-bricks")) && word >> 31 != 0
            {
                let mask = word & 0x7fff_ffff;
                let exit = self
                    .x
                    .exit(mask)
                    .min(self.y.exit(mask))
                    .min(self.z.exit(mask));
                if exit >= self.end {
                    return None;
                }
                *distance = exit;
                self.x.jump(exit, mask, grid.pages_x);
                self.y.jump(exit, mask, grid.pages_y);
                self.z.jump(exit, mask, grid.pages_z());
                continue;
            }
            let rate = f32::from_bits(word);
            let depth = rate * (stop - *distance).max(0.);
            if tau < depth {
                let inv = 1. / rate;
                *distance += tau * inv;
                return Some(inv);
            }
            if stop >= self.end {
                return None;
            }
            tau -= depth;
            *distance = stop;
            self.x.advance(stop, grid.pages_x);
            self.y.advance(stop, grid.pages_y);
            self.z.advance(stop, grid.pages_z());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::Grid;
    use super::*;

    fn grid() -> Grid {
        Grid {
            half: Vec3::new(11.5, 3.5, 3.5),
            pages_x: 3,
            pages_y: 1,
            stride: 1,
            majorant: 2.,
            bounds: 3,
            hierarchy: 0,
        }
    }

    fn traverse(origin: f32, dir: f32) -> Walk {
        Walk {
            x: Axis::new(origin, dir, 3),
            y: Axis::new(0.5, 0., 1),
            z: Axis::new(0., 0., 1),
            end: 6.,
        }
    }

    #[test]
    fn optical_depth_survives_gaps_and_multiple_candidates() {
        let data = [0, 0, 0, 1f32.to_bits(), 0, 2f32.to_bits()];
        let mut walk = traverse(0., 0.5);
        let mut t = 0.;
        assert_eq!(walk.candidate(grid(), &data, &mut t, 1.), Some(1.));
        assert_eq!(t, 1.);
        assert_eq!(walk.candidate(grid(), &data, &mut t, 2.), Some(0.5));
        assert_eq!(t, 4.5);
        assert_eq!(walk.candidate(grid(), &data, &mut t, 3.), None);
        let mut reverse = traverse(3., -0.5);
        let mut t = 0.;
        assert_eq!(reverse.candidate(grid(), &data, &mut t, 5.), Some(1.));
        assert_eq!(t, 5.);
        let mut face = traverse(2., -0.5);
        let mut t = 0.;
        assert_eq!(face.candidate(grid(), &data, &mut t, 0.5), Some(1.));
        assert_eq!(t, 2.5);
    }

    #[test]
    fn corner_crossings_skip_zero_length_neighbors() {
        let mut g = grid();
        g.pages_x = 2;
        g.pages_y = 2;
        g.half = Vec3::new(7.5, 7.5, 7.5);
        g.bounds = 8;
        let mut data = [0; 16];
        data[15] = 2f32.to_bits();
        let axis = Axis::new(0., 1., 2);
        let mut walk = Walk {
            x: axis,
            y: axis,
            z: axis,
            end: 1.75,
        };
        let mut t = 0.;
        assert_eq!(walk.candidate(g, &data, &mut t, 0.5), Some(0.5));
        assert_eq!(t, 1.25);
        assert_eq!(walk.candidate(g, &data, &mut t, 1.), None);
    }

    #[cfg(any(feature = "vdb-hierarchy", not(feature = "vdb-bricks")))]
    #[test]
    fn hierarchical_jumps_match_individual_brick_crossings() {
        use super::super::import::mark_empty_nodes;
        let [nx, ny, nz] = [17, 11, 9];
        let count = nx * ny * nz;
        let g = Grid {
            half: Vec3::new(67.5, 43.5, 35.5),
            pages_x: nx,
            pages_y: ny,
            stride: 1,
            majorant: 2.,
            bounds: count,
            hierarchy: 1,
        };
        let mut flat = vec![0; (count * 2) as usize];
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    if x == 8 || (y == 9 && z == 7) {
                        flat[(count + x + nx * (y + ny * z)) as usize] = 2f32.to_bits();
                    }
                }
            }
        }
        let mut packed = flat.clone();
        let bounds = &mut packed[count as usize..];
        mark_empty_nodes(bounds, [nx, ny, nz]);
        assert_eq!(bounds[0], 0x8000_0007);
        assert_eq!(bounds[8], 2f32.to_bits());
        assert_eq!(bounds[16], 0x8000_0007);
        for sign in [-1., 1.] {
            for (dy, dz) in [
                (0., 0.),
                (1., 1.),
                (-0.25, 0.125),
                (0.671, -0.032),
                (-0.37, -0.41),
            ] {
                for i in 0..100 {
                    let start = Walk {
                        x: Axis::new(if sign > 0. { 0. } else { 16.875 }, sign, nx),
                        y: Axis::new(if dy < 0. { 10.875 } else { 0. }, dy, ny),
                        z: Axis::new(if dz < 0. { 8.875 } else { 0. }, dz, nz),
                        end: 16.875f32.min(10.875 / dy.abs()).min(8.875 / dz.abs()),
                    };
                    let run = |data: &[u32]| {
                        let mut walk = Walk { ..start };
                        let mut t = 0.;
                        let result = walk.candidate(g, data, &mut t, i as f32 * 0.03125);
                        result.map(|inv| (inv, t))
                    };
                    let a = run(&flat);
                    let b = run(&packed);
                    assert_eq!(a.is_some(), b.is_some());
                    if let (Some((ai, at)), Some((bi, bt))) = (a, b) {
                        assert_eq!(ai, bi);
                        assert!((at - bt).abs() < 1e-4);
                    }
                }
            }
        }
    }
}
