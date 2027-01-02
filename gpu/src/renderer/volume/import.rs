//! CPU conversion from OpenVDB trees to a CUDA brick directory and payload.
use super::{Fog, Grid};
use crate::{Result, vec3::Vec3};
use crust_core::snapshot::{Field, VdbVolume, blackbody_rgb};
use glam::{Mat4, Vec3 as V};
use vdb::{AnyGrid, FloatGrid, Vec3d};

fn read(f: &Field) -> Result<FloatGrid> {
    let file = vdb::io::File::open(&f.file).map_err(|e| format!("{}: {e}", f.file.display()))?;
    let AnyGrid::Float(grid) = file
        .read_grid(&f.grid)
        .map_err(|e| format!("{} [{}]: {e}", f.file.display(), f.grid))?
    else {
        return Err(format!("{}: expected a scalar float grid", f.grid).into());
    };
    if *grid.background() != 0. || !grid.transform().is_linear() {
        return Err(format!("{}: expected zero background and affine transform", f.grid).into());
    }
    Ok(grid)
}

fn index_transform(grid: &FloatGrid) -> Mat4 {
    let point = |x, y, z| glam::DVec3::from_array(grid.world_to_index(Vec3d::new(x, y, z)).0);
    let o = point(0., 0., 0.);
    glam::DMat4::from_cols(
        (point(1., 0., 0.) - o).extend(0.),
        (point(0., 1., 0.) - o).extend(0.),
        (point(0., 0., 1.) - o).extend(0.),
        o.extend(1.),
    )
    .as_mat4()
}

impl Fog {
    pub fn from_vdb(v: VdbVolume) -> Result<(Self, Vec<u32>)> {
        let density = read(&v.density)?;
        let transform = index_transform(&density);
        let mut bbox = density.eval_active_voxel_bbox();
        let fire = if let Some(f) = v.fire {
            let temp = read(&f.temperature)?;
            let flame = read(&f.flame)?;
            if index_transform(&temp) != transform || index_transform(&flame) != transform {
                return Err("OpenVDB density, temperature and flame must share a transform".into());
            }
            let other = flame.eval_active_voxel_bbox();
            if !other.is_empty() {
                for i in 0..3 {
                    bbox.min.0[i] = bbox.min.0[i].min(other.min.0[i]);
                    bbox.max.0[i] = bbox.max.0[i].max(other.max.0[i]);
                }
            }
            Some((temp, flame, f.gain))
        } else {
            None
        };
        if bbox.is_empty() {
            return Ok((Self::from_snapshot(None), Vec::new()));
        }
        let mut dims = [0u32; 3];
        let mut origin = [0i32; 3];
        for i in 0..3 {
            // Reserve a one-voxel zero border for trilinear reconstruction.
            origin[i] = bbox.min.0[i]
                .checked_sub(1)
                .ok_or("VDB coordinate overflow")?;
            dims[i] = (i64::from(bbox.max.0[i]) - i64::from(origin[i]) + 2).try_into()?;
        }
        // The device uses f32 for local voxel coordinates and interpolation.
        if dims.iter().any(|&n| n > 1 << 24) {
            return Err("VDB extent exceeds f32 voxel precision".into());
        }
        let pages = dims.map(|n| n.div_ceil(8));
        let count = pages
            .into_iter()
            .try_fold(1u32, u32::checked_mul)
            .ok_or("VDB brick directory exceeds u32")?;
        let stride = if fire.is_some() { 4 } else { 1 };
        let mut data = Vec::<u32>::new();
        data.try_reserve_exact(count as usize)?;
        data.resize(count as usize, 0);
        let mut max_density = 0f32;
        // Directory entries are word offsets. Zero is the empty brick.
        let mut insert = |key: vdb::Coord, values: &[f32]| -> Result<()> {
            let [x, y, z] = std::array::from_fn(|i| key.0[i].abs_diff(origin[i]));
            let page = ((x >> 3) + pages[0] * ((y >> 3) + pages[1] * (z >> 3))) as usize;
            if data[page] == 0 {
                let end = data.len() + 512 * stride;
                if end > u32::MAX as usize {
                    return Err("VDB buffer exceeds 32-bit addressing".into());
                }
                data[page] = data.len() as u32;
                data.resize(end, 0);
            }
            let local = (x & 7) + 8 * ((y & 7) + 8 * (z & 7));
            let offset =
                data[page] as usize + stride * local as usize + usize::from(values.len() == 3);
            for (i, &value) in values.iter().enumerate() {
                if !value.is_finite() || value < 0. {
                    return Err("Expected finite nonnegative VDB coefficients".into());
                }
                data[offset + i] = value.to_bits();
            }
            Ok(())
        };
        for item in density.tree().iter_values_on() {
            if item.value == 0. {
                continue;
            }
            max_density = max_density.max(item.value);
            for key in item.bbox.iter() {
                insert(key, &[item.value])?;
            }
        }
        if let Some((temp, flame, gain)) = fire {
            for item in flame.tree().iter_values_on() {
                if item.value == 0. {
                    continue;
                }
                for key in item.bbox.iter() {
                    let k = temp.tree().get_value(&key);
                    if !k.is_finite() || k <= 0. {
                        return Err("Active flames need a positive temperature in Kelvin".into());
                    }
                    let rgb = blackbody_rgb(k).max(glam::Vec3A::ZERO) * (gain * item.value);
                    insert(key, &rgb.to_array())?;
                }
            }
        }
        let half = V::from_array(dims.map(|n| (n - 1) as f32 * 0.5));
        let center = V::from_array(origin.map(|i| i as f32)) + half;
        let m = Mat4::from_scale(half.recip())
            * Mat4::from_translation(-center)
            * transform
            * v.world_to_local;
        let rows = std::array::from_fn(|i| m.row(i).to_array());
        let s = V::from_array(v.sigma_s);
        let t = s + V::from_array(v.sigma_a);
        let majorant = (max_density * t.max_element()).max(if stride == 4 { 1. } else { 0. });
        if !majorant.is_finite() || !m.is_finite() || m.determinant() == 0. {
            return Err("Invalid VDB transform or extinction".into());
        }
        if majorant == 0. {
            return Ok((Self::from_snapshot(None), Vec::new()));
        }
        let vec = |a: V| Vec3::new(a.x, a.y, a.z);
        eprintln!(
            "OpenVDB | {:?} | {} occupied bricks | {} bytes | majorant {}",
            dims,
            (data.len() - count as usize) / (512 * stride),
            data.len() * 4,
            majorant
        );
        Ok((
            Self {
                rows,
                sigma_s: vec(s),
                sigma_t: vec(t),
                g: v.g,
                enabled: 1,
                grid: Grid {
                    half: vec(half),
                    pages_x: pages[0],
                    pages_y: pages[1],
                    stride: stride as u32,
                    majorant,
                },
            },
            data,
        ))
    }
}
