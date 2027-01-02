//! Select the tracking policy once while importing the density grid.
use crust_core::snapshot::VdbVolume;
use glam::{Mat4, Vec3};
use vdb::FloatGrid;

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Tracker {
    Global,
    Brick,
    Hierarchy,
}
use Tracker::*;

// 4V/S is the mean chord of a convex body under isotropic incidence.
// Using transformed edges preserves the world distance under scale and shear.
fn mean_chord(dims: [u32; 3], world_to_index: Mat4) -> f32 {
    let m = world_to_index.inverse();
    let [x, y, z] = [m.x_axis, m.y_axis, m.z_axis];
    let a = x.truncate() * (dims[0] - 1) as f32;
    let b = y.truncate() * (dims[1] - 1) as f32;
    let c = z.truncate() * (dims[2] - 1) as f32;
    let ab = a.cross(b);
    2. * ab.dot(c).abs() / (ab.length() + b.cross(c).length() + c.cross(a).length())
}

// Conservative starting thresholds, not a hardware-independent cost model.
// Thin plumes benefit little from avoiding null events. Large, mostly empty
// grids can amortize the extra arithmetic of jumping multiple brick faces.
const MIN_DEPTH: f32 = 16.;
fn choose(dims: [u32; 3], active: u64, depth: f32) -> Tracker {
    if !depth.is_finite() || depth < MIN_DEPTH || active == 0 {
        return Global;
    }
    let cells = dims.into_iter().map(|n| n as f64).product::<f64>();
    let occupancy = active as f64 / cells;
    let longest = dims.into_iter().max().unwrap().div_ceil(8);
    if longest >= 32 && occupancy < 0.06 {
        Hierarchy
    } else {
        Brick
    }
}

pub(super) fn select(
    dims: [u32; 3],
    world_to_index: Mat4,
    v: &VdbVolume,
    grid: &FloatGrid,
) -> Tracker {
    if cfg!(feature = "vdb-hierarchy") {
        return Hierarchy;
    }
    if cfg!(feature = "vdb-bricks") {
        return Brick;
    }
    if cfg!(feature = "vdb-global") || v.fire.is_some() {
        return Global;
    }
    let sigma = (Vec3::from_array(v.sigma_s) + Vec3::from_array(v.sigma_a)).max_element();
    let scale = sigma * mean_chord(dims, world_to_index);
    // Stop at the first qualifying density. Later peaks cannot change the choice.
    for item in grid.tree().iter_values_on() {
        let depth = item.value * scale;
        if depth >= MIN_DEPTH {
            return choose(dims, grid.active_voxel_count(), depth);
        }
    }
    Global
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selector_uses_density_extent_and_occupancy() {
        assert_eq!(choose([462; 3], 1866496, 3.), Global);
        assert_eq!(choose([462; 3], 1866496, 58.), Hierarchy);
        assert_eq!(choose([49, 66, 44], 32523, 48.), Brick);
        assert_eq!(choose([462; 3], 32000000, 58.), Brick);
        assert_eq!(choose([64; 3], 500, 48.), Brick);
        assert_eq!(choose([512; 3], 0, 48.), Global);
    }

    #[test]
    fn chord_uses_world_space_and_nonuniform_scale() {
        let m = Mat4::from_scale(Vec3::new(4., 2., 1.));
        assert!((mean_chord([9; 3], m) - 16. / 7.).abs() < 1e-5);
        assert!((mean_chord([9; 3], Mat4::IDENTITY) - 16. / 3.).abs() < 1e-5);
    }
}
