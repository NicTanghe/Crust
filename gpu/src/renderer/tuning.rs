//! Choose launch bounds once per compact MaterialX scene using real CUDA work.
use super::{Atlas, Builder, Pixel, Profile, Settings, adaptive};
use crate::Result;
use cuda_core::{CudaStream, DeviceBuffer};
use std::{
    collections::hash_map::DefaultHasher,
    fs,
    hash::{Hash, Hasher},
    path::{Path, PathBuf},
};

#[derive(Default, Clone, Copy, PartialEq)]
pub(crate) enum Mode {
    #[default]
    Auto,
    Retune,
    Default,
    TwoBlocks,
}

#[derive(Default)]
pub(super) struct Request<'a> {
    pub scene: Option<&'a Path>,
    pub mode: Mode,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Kernel {
    Default,
    TwoBlocks,
}

impl Kernel {
    pub fn name(self) -> &'static str {
        match self {
            Self::Default => "render_mtlx",
            Self::TwoBlocks => "render_mtlx_128",
        }
    }
}

fn cache_path(
    scene: &Path,
    gpu: &str,
    s: Settings,
    builder: Builder,
    atlas: &Atlas,
    counts: [usize; 3],
    track: bool,
) -> Option<PathBuf> {
    let dir = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))?;
    let mut key = DefaultHasher::new();
    scene.canonicalize().ok()?.hash(&mut key);
    fs::metadata(scene).ok()?.modified().ok()?.hash(&mut key);
    fs::metadata(std::env::current_exe().ok()?)
        .ok()?
        .modified()
        .ok()?
        .hash(&mut key);
    gpu.hash(&mut key);
    format!("{builder:?}").hash(&mut key);
    counts.hash(&mut key);
    track.hash(&mut key);
    [
        s.width,
        s.height,
        s.depth,
        s.sampler,
        s.sampling,
        s.rr,
        s.rr_depth,
        s.split,
        s.aov,
        s.bounded,
        s.frame,
        s.sky_width,
        s.sky_height,
    ]
    .hash(&mut key);
    for v in [s.eye, s.lower_left, s.horizontal, s.vertical] {
        [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()].hash(&mut key);
    }
    [
        atlas.nodes.len(),
        atlas.code.len(),
        atlas.texel_count(),
        atlas.values.len(),
    ]
    .hash(&mut key);
    for op in &atlas.code {
        op.kind.hash(&mut key);
    }
    let cfg = crust_core::config();
    (cfg.tex_mip, cfg.ray_cones).hash(&mut key);
    Some(
        dir.join("crust/mtlx")
            .join(format!("{:016x}", key.finish())),
    )
}

fn cached(path: &Path) -> Option<Kernel> {
    match fs::read_to_string(path).ok()?.as_str() {
        "render_mtlx" => Some(Kernel::Default),
        "render_mtlx_128" => Some(Kernel::TwoBlocks),
        _ => None,
    }
}

// Spread contiguous groups of 2x2 tiles across the view. Keep neighboring
// rays together so that texture and BVH accesses resemble a normal launch.
fn probe_tiles(total: u32, limit: u32) -> Vec<u32> {
    let n = total.min(limit);
    let groups = n.div_ceil(128);
    (0..n)
        .map(|i| {
            let skip =
                (u64::from(total - n) * u64::from(2 * (i / 128) + 1)) / u64::from(2 * groups);
            i + skip as u32
        })
        .collect()
}

fn winner(mut ratios: [f32; 3]) -> Kernel {
    ratios.sort_by(f32::total_cmp);
    // Keep the original kernel for ties and differences within timing noise.
    if ratios[1] < 0.97 {
        Kernel::TwoBlocks
    } else {
        Kernel::Default
    }
}

pub(super) fn select(
    request: Request<'_>,
    stream: &CudaStream,
    profile: &Profile,
    s: Settings,
    builder: Builder,
    atlas: &Atlas,
    counts: [usize; 3],
    track: bool,
    capacity: u32,
    mut launch: impl FnMut(Kernel, u64, &DeviceBuffer<u32>, &mut DeviceBuffer<Pixel>) -> Result<()>,
) -> Result<Kernel> {
    match request.mode {
        Mode::Default => return Ok(Kernel::Default),
        Mode::TwoBlocks => return Ok(Kernel::TwoBlocks),
        _ => {}
    }
    if capacity < 4 {
        return Ok(Kernel::Default);
    }
    let path = request.scene.and_then(|scene| {
        let ctx = stream.context();
        let gpu = format!(
            "{} {:?} {}",
            ctx.device_name().ok()?,
            ctx.compute_capability().ok()?,
            ctx.ordinal()
        );
        cache_path(scene, &gpu, s, builder, atlas, counts, track)
    });
    if request.mode == Mode::Auto
        && let Some(kernel) = path.as_deref().and_then(cached)
    {
        if profile.enabled() {
            println!("MaterialX selection | cache hit");
        }
        return Ok(kernel);
    }
    let t = profile.stamp();
    // Give both variants enough work to demonstrate occupancy. Split
    // continuations already multiply the number of blocks in the second pass.
    let sms = stream.context().multiprocessor_count()?;
    let blocks_per_sm = 6_u32.div_ceil(s.split).max(2);
    let pixels = (sms * crate::BLOCK_SIZE * blocks_per_sm).min(capacity);
    let ids = probe_tiles(adaptive::tile_count(s.width, s.height), pixels / 4);
    let active = DeviceBuffer::from_host(stream, &ids)?;
    let planes = if s.split > 1 { s.split + 1 } else { 1 };
    let mut scratch = DeviceBuffer::zeroed(stream, ids.len() * 4 * planes as usize)?;
    let start = stream.context().new_event()?;
    let end = stream.context().new_event()?;
    use Kernel::{Default, TwoBlocks};
    // Warm both entry points before recording timings. No merge or accumulation.
    for variant in [Default, TwoBlocks] {
        launch(variant, 0, &active, &mut scratch)?;
    }
    let mut ratios = [1.; 3];
    for (i, ratio) in ratios.iter_mut().enumerate() {
        let mut ms = [0.; 2];
        for j in [i % 2, 1 - i % 2] {
            start.record(stream)?;
            launch([Default, TwoBlocks][j], i as u64 + 1, &active, &mut scratch)?;
            end.record(stream)?;
            end.synchronize()?;
            ms[j] = start.elapsed_time(&end)?;
        }
        if ms[0] > 0. && ms[1] > 0. {
            *ratio = ms[1] / ms[0];
        }
    }
    let choice = winner(ratios);
    profile.finish("mtlx_tuning", t, 0);
    if profile.enabled() {
        println!(
            "MaterialX selection | {} pixels | 128/default time ratios {ratios:.3?}",
            ids.len() * 4
        );
    }
    if let Some(path) = path {
        // A missing or unwritable cache must never prevent rendering.
        let _ = store(&path, choice);
    }
    Ok(choice)
}

fn store(path: &Path, choice: Kernel) -> std::io::Result<()> {
    use std::io::Write;
    fs::create_dir_all(path.parent().unwrap())?;
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    let mut file = fs::File::create_new(&tmp)?;
    let result = file
        .write_all(choice.name().as_bytes())
        .and_then(|_| fs::rename(&tmp, path));
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_tiles_cover_view_without_duplicates() {
        for (total, limit) in [(7, 100), (65535, 4096), (9999, 513), (1, 0)] {
            let ids = probe_tiles(total, limit);
            assert_eq!(ids.len(), total.min(limit) as usize);
            assert!(ids.windows(2).all(|p| p[0] < p[1]));
            assert!(ids.iter().all(|i| *i < total));
        }
    }

    #[test]
    fn median_ignores_outliers_and_preserves_close_calls() {
        assert_eq!(winner([0.6, 3.2, 0.7]), Kernel::TwoBlocks);
        assert_eq!(winner([0.8, 0.99, 1.1]), Kernel::Default);
    }

    #[test]
    fn cache_misses_on_invalid_data_and_refreshes() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("crust-tuning-{}", std::process::id()));
        let path = dir.join("test");
        store(&path, Kernel::Default)?;
        assert_eq!(cached(&path), Some(Kernel::Default));
        store(&path, Kernel::TwoBlocks)?;
        assert_eq!(cached(&path), Some(Kernel::TwoBlocks));
        fs::write(&path, "invalid")?;
        assert_eq!(cached(&path), None);
        fs::remove_file(path)?;
        fs::remove_dir(dir)?;
        Ok(())
    }
}
