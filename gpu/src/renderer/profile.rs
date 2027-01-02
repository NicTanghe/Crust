//! Optional host spans and same-stream CUDA event pairs. Keep events until
//! a transfer boundary, or recycle a bounded batch during long renders.
use crate::Result;
use cuda_core::{CudaEvent, CudaStream, DeviceBuffer, DeviceCopy};
use serde_json::{Value, json};
use std::{cell::RefCell, collections::BTreeMap, time::Instant};

#[derive(Default)]
struct Metric {
    count: u64,
    ms: f64,
    bytes: u64,
}

impl Metric {
    fn add(&mut self, ms: f64, bytes: usize) {
        self.count += 1;
        self.ms += ms;
        self.bytes += bytes as u64;
    }
}

type Metrics = BTreeMap<&'static str, Metric>;

struct Pair {
    start: CudaEvent,
    end: CudaEvent,
    name: &'static str,
}

#[derive(Default)]
struct State {
    device: String,
    transport: &'static str,
    host: Metrics,
    kernels: Metrics,
    pool: Vec<Pair>,
    pending: usize,
    buffers: BTreeMap<&'static str, usize>,
    samples: u64,
}

#[derive(Default)]
pub(crate) struct Profile {
    start: Option<Instant>,
    state: RefCell<State>,
}

impl Profile {
    pub fn new(enabled: bool) -> Self {
        Self {
            start: enabled.then(Instant::now),
            ..Self::default()
        }
    }

    pub fn enabled(&self) -> bool {
        self.start.is_some()
    }

    pub fn device(&self, stream: &CudaStream) -> Result<()> {
        if self.enabled() {
            let ctx = stream.context();
            let (major, minor) = ctx.compute_capability()?;
            self.state.borrow_mut().device = format!("{} (sm_{major}{minor})", ctx.device_name()?);
        }
        Ok(())
    }

    pub fn transport(&self, name: &'static str) {
        self.state.borrow_mut().transport = name;
    }

    pub fn stamp(&self) -> Option<Instant> {
        self.enabled().then(Instant::now)
    }

    pub fn finish(&self, name: &'static str, start: Option<Instant>, bytes: usize) {
        if let Some(start) = start {
            self.state
                .borrow_mut()
                .host
                .entry(name)
                .or_default()
                .add(start.elapsed().as_secs_f64() * 1000., bytes);
        }
    }

    pub fn upload<T: DeviceCopy>(
        &self,
        stream: &CudaStream,
        data: &[T],
    ) -> Result<DeviceBuffer<T>> {
        let start = self.stamp();
        let buffer = DeviceBuffer::from_host(stream, data)?;
        if !data.is_empty() {
            self.finish("scene_upload", start, size_of_val(data));
        }
        Ok(buffer)
    }

    pub fn buffers(&self, name: &'static str, bytes: usize) {
        if self.enabled() {
            self.state.borrow_mut().buffers.insert(name, bytes);
        }
    }

    pub fn samples(&self, count: u64) {
        self.state.borrow_mut().samples = count;
    }

    pub fn kernel(
        &self,
        stream: &CudaStream,
        name: &'static str,
        launch: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        if !self.enabled() {
            return launch();
        }
        let mut state = self.state.borrow_mut();
        if state.pending == 256 {
            state.collect()?;
        }
        let index = state.pending;
        if index == state.pool.len() {
            state.pool.push(Pair {
                start: stream.context().new_event()?,
                end: stream.context().new_event()?,
                name,
            });
        }
        let pair = &mut state.pool[index];
        pair.name = name;
        pair.start.record(stream)?;
        launch()?;
        pair.end.record(stream)?;
        state.pending += 1;
        Ok(())
    }

    pub fn collect(&self) -> Result<()> {
        if self.enabled() {
            self.state.borrow_mut().collect()?;
        }
        Ok(())
    }

    pub fn report(
        &self,
        path: Option<&str>,
        scene: &std::path::Path,
        settings: &super::Settings,
        sampler: &str,
        policy: super::Policy,
    ) -> Result<()> {
        let (width, height) = (settings.width, settings.height);
        let Some(start) = self.start else {
            return Ok(());
        };
        self.collect()?;
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        let state = self.state.borrow();
        let kernel_ms: f64 = state.kernels.values().map(|m| m.ms).sum();
        let buffers: usize = state.buffers.values().sum();
        println!("\nCUDA profile | {} | {width} x {height}", state.device);
        println!(
            "{:<23} {:>9} {:>12} {:>12} {:>12}",
            "Stage", "Calls", "Total ms", "Mean ms", "MiB"
        );
        let print_metrics = |metrics: &Metrics| {
            let mut rows = serde_json::Map::new();
            for (&name, m) in metrics {
                let mean = m.ms / m.count as f64;
                println!(
                    "{name:<23} {:>9} {:>12.3} {mean:>12.3} {:>12.3}",
                    m.count,
                    m.ms,
                    m.bytes as f64 / 1048576.
                );
                rows.insert(
                    name.to_string(),
                    json!({"calls":m.count,"total_ms":m.ms,"mean_ms":mean,"bytes":m.bytes}),
                );
            }
            Value::Object(rows)
        };
        println!("CUDA events");
        let kernels = print_metrics(&state.kernels);
        println!("Host wall time");
        let host = print_metrics(&state.host);
        println!(
            "Kernel total {kernel_ms:.3} ms | end to end {elapsed:.3} ms | {} camera samples | {:.2} MiB render buffers",
            state.samples,
            buffers as f64 / 1048576.
        );
        if let Some(path) = path {
            let data = json!({
                "vdb_tracker":settings.fog.tracker(),
                "transport_kernel":state.transport,"scene":scene,"device":state.device,"width":width,"height":height,
                "args":std::env::args().skip(1).collect::<Vec<_>>(),
                "target_spp":settings.samples,"max_depth":settings.depth,"sampler":sampler,
                "adaptive_threshold":policy.threshold,"min_spp":policy.min,
                "wall_ms":elapsed,"kernel_ms":kernel_ms,"camera_samples":state.samples,
                "buffers_bytes":state.buffers,"render_buffer_bytes":buffers,
                "kernels":kernels,"host":host
            });
            std::fs::write(path, serde_json::to_string_pretty(&data)?)?;
            println!("Saved {path}");
        }
        Ok(())
    }
}

impl State {
    fn collect(&mut self) -> Result<()> {
        if self.pending == 0 {
            return Ok(());
        }
        // All launches use one stream. Waiting on its last marker covers
        // earlier pairs without a device-wide or per-launch synchronization.
        self.pool[self.pending - 1].end.synchronize()?;
        for pair in &self.pool[..self.pending] {
            let ms = pair.start.elapsed_time(&pair.end)?;
            self.kernels.entry(pair.name).or_default().add(ms as f64, 0);
        }
        self.pending = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer::{Builder, render_configured};

    #[test]
    fn cuda_profile_reuses_events_and_preserves_output() -> Result<()> {
        let scene =
            crate::scene::load_full(std::path::Path::new("../samples/rectlight.usda"), 128)?;
        let mut s = scene.settings;
        s.width = 13;
        s.height = 9;
        s.samples = 90;
        s.split = 4;
        let render = |profile: &Profile| -> Result<Vec<_>> {
            let mut image = Vec::new();
            render_configured(
                &scene.voxels,
                s,
                &scene.objects,
                &scene.sky,
                &scene.atlas,
                &scene.lights,
                &scene.portals,
                Builder::Msah,
                false,
                Default::default(),
                profile,
                Default::default(),
                |pixels, n, _, _| {
                    image.extend(pixels.iter().map(|p| {
                        let c = p.average(n, false);
                        [c.x, c.y, c.z]
                    }));
                    Ok(false)
                },
            )?;
            Ok(image)
        };
        let off = Profile::default();
        let on = Profile::new(true);
        assert_eq!(render(&off)?, render(&on)?);
        assert!(off.state.borrow().pool.is_empty());
        let state = on.state.borrow();
        assert_eq!(state.pending, 0);
        assert_eq!(state.samples, 13 * 9 * 90);
        for name in ["camera_paths", "split_paths", "merge_rays"] {
            assert_eq!(state.kernels[name].count, 90);
            assert!(state.kernels[name].ms > 0.);
        }
        assert_eq!(
            state.host["image_readback"].bytes,
            state.buffers["accumulation"] as u64
        );
        Ok(())
    }
}
