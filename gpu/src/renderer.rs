//! GPU RGB transport over a resolved Crust scene.
pub(crate) mod adaptive;
use adaptive::{Policy, Stats};
mod anisotropic_fit;
mod bvh;
mod compensation;
mod environment;
mod eon;
use crate::{BLOCK_SIZE, Result, ray::Ray, vec3::Vec3};
pub(crate) use bvh::Builder;
use bvh::{Block, Node};
use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;
use environment::{Alias, Sky};

mod fresnel;
mod lights;
mod material;
pub(crate) use lights::{Light, Portal};
use lights::{LightNode, Lights};
pub(crate) mod mtlx;
pub(crate) use material::Material;
use mtlx::{Atlas, Chart, Instruction, Maps, Node as GraphNode, Param, Tile, Value};
mod ggx;
mod output;
mod profile;
use profile::Profile;
pub(crate) mod roulette;
pub(crate) mod sampler;
mod split;
mod transport;
mod tuning;
pub(crate) mod volume;
pub(crate) use split::MAX_SPLIT;
use split::{Branches, Pending};
#[cfg(test)]
use transport::sphere_distance;
pub(crate) use transport::{BSDF, LIGHT, MIS, Settings, Surface};
#[cfg(test)]
use transport::{EPS, random};
use transport::{Pixel, Sum};
use tuning::Kernel;
pub(crate) use tuning::Mode as MtlxMode;

struct World<'a> {
    voxels: &'a [u32],
    nodes: &'a [Node],
    blocks: &'a [Block],
}
impl World<'_> {
    #[inline]
    fn closest(&self, ray: &mut Ray, normal: &mut Vec3) -> u32 {
        bvh::trace(ray, self.nodes, self.blocks, normal, false)
    }
    #[inline]
    fn occluded(&self, mut ray: Ray) -> bool {
        let mut unused = Vec3::ZERO;
        bvh::trace(&mut ray, self.nodes, self.blocks, &mut unused, true) != u32::MAX
    }
}

impl Sum {
    fn average(self, samples: u64, direct: bool) -> Vec3 {
        let scale = 1.0 / samples as f64;
        let (r, g, b) = if direct {
            (self.dr, self.dg, self.db)
        } else {
            (self.r, self.g, self.b)
        };
        Vec3::new((r * scale) as f32, (g * scale) as f32, (b * scale) as f32)
    }
}

#[cuda_module]
mod kernels {
    use super::*;
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain=1,block=(256,1,1))]
    pub fn pack_texture(
        bytes: &[u8],
        width: u32,
        rows: u32,
        channels: u32,
        mut output: DisjointSlice<u32>,
    ) {
        let idx = thread::index_1d();
        let i = idx.get() as u32;
        if let Some(pixel) = output.get_mut(idx) {
            let p = (((rows - 1 - i / width) * width + i % width) * channels) as usize;
            let a = if channels == 4 { bytes[p + 3] } else { 255 };
            *pixel = bytes[p] as u32
                | ((bytes[p + 1] as u32) << 8)
                | ((bytes[p + 2] as u32) << 16)
                | ((a as u32) << 24);
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain=1,block=(256,1,1))]
    pub fn unpack_texture(
        floats: &[f32],
        width: u32,
        rows: u32,
        channels: u32,
        mut output: DisjointSlice<Value>,
    ) {
        let idx = thread::index_1d();
        let i = idx.get() as u32;
        if let Some(pixel) = output.get_mut(idx) {
            let p = (((rows - 1 - i / width) * width + i % width) * channels) as usize;
            *pixel = Value([
                floats[p],
                floats[p + 1],
                floats[p + 2],
                if channels == 4 { floats[p + 3] } else { 1. },
            ]);
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain=1,block=(256,1,1))]
    pub fn reduce(
        input: &[Value],
        width: u32,
        height: u32,
        format: u32,
        mut output: DisjointSlice<Value>,
    ) {
        let idx = thread::index_1d();
        let i = idx.get() as u32;
        if let Some(pixel) = output.get_mut(idx) {
            *pixel = mtlx::filter::reduce_pixel(input, width, height, format, i);
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain=1,block=(256,1,1))]
    pub fn merge_rays(
        partial: &[Pixel],
        base: u32,
        pixels: u32,
        split: u32,
        mut output: DisjointSlice<Sum>,
    ) {
        let i = thread::index_1d().get() as u32;
        if i >= pixels {
            return;
        }
        // SAFETY: the tile is within output and every lane owns one pixel.
        let sum = unsafe { &mut *output.as_mut_ptr().add((base + i) as usize) };
        for j in 0..split {
            sum.add(partial[(j * pixels + i) as usize]);
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain=1,block=(256,1,1))]
    pub fn adaptive_merge(
        partial: &[Pixel],
        active: &[u32],
        base: u32,
        pixels: u32,
        branches: u32,
        width: u32,
        height: u32,
        check: u32,
        threshold: f32,
        mut output: DisjointSlice<Sum>,
        mut stats: DisjointSlice<Stats>,
        mut flags: DisjointSlice<u32>,
    ) {
        use cuda_device::warp;
        let i = thread::index_1d().get() as u32;
        // Keep the entire last warp participating, including padded lanes.
        if i / 32 >= pixels.div_ceil(32) {
            return;
        }
        let job = base + i;
        let index = if i < pixels {
            adaptive::pixel(job, active, width, height)
        } else {
            u32::MAX
        };
        let valid = index != u32::MAX;
        let mut busy = false;
        let mut residual = 0.;
        if valid {
            // SAFETY: active tile IDs are unique. Each valid lane owns a
            // different image index in both full-resolution buffers.
            let (sum, state) = unsafe {
                (
                    &mut *output.as_mut_ptr().add(index as usize),
                    &mut *stats.as_mut_ptr().add(index as usize),
                )
            };
            let (mut r, mut g, mut b) = (0., 0., 0.);
            for plane in 0..=branches {
                let p = partial[(plane * pixels + i) as usize];
                sum.add(p);
                r += p.beauty.x as f64;
                g += p.beauty.y as f64;
                b += p.beauty.z as f64;
            }
            state.record(r, g, b);
            if check != 0 {
                busy = !state.stable(threshold);
                residual = state.residual();
            }
        }
        if check == 0 {
            return;
        }
        let mask = u32::MAX;
        let valid_lanes = warp::ballot_sync(mask, valid);
        let lane = i % 32;
        for offset in [1u32, 2] {
            let neighbor = warp::shuffle_xor_f32_sync(mask, residual, offset);
            if valid && valid_lanes & (1 << (lane ^ offset)) != 0 {
                busy |= adaptive::spatial_noise(residual, neighbor, threshold);
            }
        }
        let votes = warp::ballot_sync(mask, busy);
        if i % 32 == 0 {
            // SAFETY: each 32-aligned chunk writes distinct warp masks.
            unsafe {
                *flags.as_mut_ptr().add((job / 32) as usize) = votes;
            }
        }
    }

    // One queued continuation per lane. No graph interpreter, spill storage
    // or camera accumulation is needed for constant-material scenes.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain=1,block=(256,1,1))]
    pub fn resume_constant(
        params: &[Settings],
        samples: &[u32],
        materials: &[Material],
        material_ids: &[u32],
        blocks: &[Block],
        nodes: &[Node],
        sky: &[Vec3],
        aliases: &[Alias],
        voxels: &[u32],
        areas: &[Light],
        light_nodes: &[LightNode],
        portals: &[Portal],
        start: u64,
        base: u32,
        pixels: u32,
        active: &[u32],
        queue: &[u32],
        mut partial: DisjointSlice<Pixel>,
    ) {
        let idx = thread::index_1d();
        let i = idx.get() as u32;
        let s = params[0];
        if i >= pixels * s.split {
            return;
        }
        // SAFETY: the queue contains all planes for pixels * split slots.
        // The camera launch set every depth and populated all live rays.
        let resume = unsafe { Pending::load(queue.as_ptr(), pixels * s.split, i) };
        let job = base + i % pixels;
        let index = if active.is_empty() {
            job
        } else {
            adaptive::pixel(job, active, s.width, s.height)
        };
        if let Some(slot) = partial.get_mut(idx) {
            *slot = if resume.depth == 0 || index == u32::MAX {
                Pixel {
                    beauty: Vec3::ZERO,
                    direct: Vec3::ZERO,
                }
            } else {
                let seq = sampler::Sequence::new(
                    samples,
                    index % s.width,
                    index / s.width,
                    s.frame,
                    start,
                    1 + i / pixels,
                );
                let mut seed = resume.seed;
                transport::sample::<true, 0>(
                    index,
                    s,
                    materials,
                    material_ids,
                    Maps::default(),
                    &World {
                        nodes,
                        blocks,
                        voxels,
                    },
                    Sky {
                        pixels: sky,
                        table: aliases,
                    },
                    Lights {
                        areas,
                        nodes: light_nodes,
                        portals,
                    },
                    seq,
                    1.,
                    &mut seed,
                    resume,
                    Branches::NONE,
                )
            };
        }
    }

    // Keep two blocks resident on sm_86. Without this hint the SoA
    // stores raised register usage even when splitting was disabled.
    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain=1,block=(256,1,1))]
    pub fn render_constant(
        params: &[Settings],
        samples: &[u32],
        history: &[Stats],
        materials: &[Material],
        material_ids: &[u32],
        blocks: &[Block],
        nodes: &[Node],
        sky: &[Vec3],
        aliases: &[Alias],
        voxels: &[u32],
        areas: &[Light],
        light_nodes: &[LightNode],
        portals: &[Portal],
        start: u64,
        end: u64,
        workers: u32,
        base: u32,
        jobs: u32,
        active: &[u32],
        queue: DisjointSlice<u32>,
        partial: DisjointSlice<Pixel>,
        output: DisjointSlice<Sum>,
    ) {
        trace_jobs::<true, 0>(
            thread::index_1d().get() as u32,
            params,
            samples,
            history,
            materials,
            material_ids,
            blocks,
            nodes,
            sky,
            aliases,
            voxels,
            areas,
            light_nodes,
            portals,
            start,
            end,
            workers,
            base,
            jobs,
            0,
            active,
            queue,
            partial,
            output,
            Maps::default(),
        );
    }

    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain=1,block=(256,1,1))]
    pub fn render_mtlx(
        params: &[Settings],
        samples: &[u32],
        history: &[Stats],
        materials: &[Material],
        material_ids: &[u32],
        blocks: &[Block],
        nodes: &[Node],
        sky: &[Vec3],
        aliases: &[Alias],
        voxels: &[u32],
        areas: &[Light],
        light_nodes: &[LightNode],
        portals: &[Portal],
        charts: &[Chart],
        graph: &[GraphNode],
        values: &[Param],
        code: &[Instruction],
        tiles: &[Tile],
        texels: &[Value],
        start: u64,
        end: u64,
        workers: u32,
        base: u32,
        jobs: u32,
        resuming: u32,
        active: &[u32],
        queue: DisjointSlice<u32>,
        partial: DisjointSlice<Pixel>,
        output: DisjointSlice<Sum>,
    ) {
        let lane = thread::index_1d().get() as u32;
        if lane >= workers {
            return;
        }
        trace_jobs::<true, { mtlx::COMPACT }>(
            lane,
            params,
            samples,
            history,
            materials,
            material_ids,
            blocks,
            nodes,
            sky,
            aliases,
            voxels,
            areas,
            light_nodes,
            portals,
            start,
            end,
            workers,
            base,
            jobs,
            resuming,
            active,
            queue,
            partial,
            output,
            Maps {
                charts,
                nodes: graph,
                values,
                code,
                tiles,
                texels,
                ..Maps::default()
            },
        );
    }

    #[kernel]
    #[launch_bounds(256, 2)]
    #[launch_contract(domain=1,block=(256,1,1))]
    pub fn render_mtlx_128(
        params: &[Settings],
        samples: &[u32],
        history: &[Stats],
        materials: &[Material],
        material_ids: &[u32],
        blocks: &[Block],
        nodes: &[Node],
        sky: &[Vec3],
        aliases: &[Alias],
        voxels: &[u32],
        areas: &[Light],
        light_nodes: &[LightNode],
        portals: &[Portal],
        charts: &[Chart],
        graph: &[GraphNode],
        values: &[Param],
        code: &[Instruction],
        tiles: &[Tile],
        texels: &[Value],
        start: u64,
        end: u64,
        workers: u32,
        base: u32,
        jobs: u32,
        resuming: u32,
        active: &[u32],
        queue: DisjointSlice<u32>,
        partial: DisjointSlice<Pixel>,
        output: DisjointSlice<Sum>,
    ) {
        let lane = thread::index_1d().get() as u32;
        if lane >= workers {
            return;
        }
        trace_jobs::<true, { mtlx::COMPACT }>(
            lane,
            params,
            samples,
            history,
            materials,
            material_ids,
            blocks,
            nodes,
            sky,
            aliases,
            voxels,
            areas,
            light_nodes,
            portals,
            start,
            end,
            workers,
            base,
            jobs,
            resuming,
            active,
            queue,
            partial,
            output,
            Maps {
                charts,
                nodes: graph,
                values,
                code,
                tiles,
                texels,
                ..Maps::default()
            },
        );
    }

    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain=1,block=(256,1,1))]
    pub fn render(
        params: &[Settings],
        samples: &[u32],
        history: &[Stats],
        materials: &[Material],
        material_ids: &[u32],
        blocks: &[Block],
        nodes: &[Node],
        sky: &[Vec3],
        aliases: &[Alias],
        voxels: &[u32],
        areas: &[Light],
        light_nodes: &[LightNode],
        portals: &[Portal],
        charts: &[Chart],
        terms: &[mtlx::Term],
        graph: &[GraphNode],
        values: &[Param],
        code: &[Instruction],
        tiles: &[Tile],
        cells: &[u32],
        texels: &[Value],
        start: u64,
        end: u64,
        mut scratch: DisjointSlice<Value>,
        workers: u32,
        base: u32,
        jobs: u32,
        resuming: u32,
        active: &[u32],
        queue: DisjointSlice<u32>,
        partial: DisjointSlice<Pixel>,
        output: DisjointSlice<Sum>,
    ) {
        let lane = thread::index_1d().get() as u32;
        if lane >= workers {
            return;
        }
        let stride = scratch.len() as u32 / workers;
        let spill = if stride == 0 {
            mtlx::Spill::default()
        } else {
            // SAFETY: lane < workers and stride is the quotient of the
            // allocation size by workers. No other lane uses these values.
            unsafe { mtlx::Spill::new(scratch.as_mut_ptr().add((lane * stride) as usize), stride) }
        };

        trace_jobs::<false, { mtlx::LOCAL as usize }>(
            lane,
            params,
            samples,
            history,
            materials,
            material_ids,
            blocks,
            nodes,
            sky,
            aliases,
            voxels,
            areas,
            light_nodes,
            portals,
            start,
            end,
            workers,
            base,
            jobs,
            resuming,
            active,
            queue,
            partial,
            output,
            Maps {
                charts,
                terms,
                spill,
                nodes: graph,
                values,
                code,
                tiles,
                cells,
                texels,
            },
        );
    }
}

#[inline(always)]
fn trace_jobs<const ANALYTIC: bool, const SLOTS: usize>(
    lane: u32,
    params: &[Settings],
    samples: &[u32],
    history: &[Stats],
    materials: &[Material],
    material_ids: &[u32],
    blocks: &[Block],
    nodes: &[Node],
    sky: &[Vec3],
    aliases: &[Alias],
    voxels: &[u32],
    areas: &[Light],
    light_nodes: &[LightNode],
    portals: &[Portal],
    start: u64,
    end: u64,
    workers: u32,
    base: u32,
    jobs: u32,
    resuming: u32,
    active: &[u32],
    mut queue: DisjointSlice<u32>,
    mut partial: DisjointSlice<Pixel>,
    mut output: DisjointSlice<Sum>,
    maps: Maps<'_>,
) {
    if lane >= workers {
        return;
    }
    let mut i = lane;
    let s = params[0];
    while i < jobs {
        let child = resuming != 0;
        let n = if child { 1 } else { s.split };
        // SAFETY: camera lanes own disjoint columns of a jobs * split
        // queue. Child lanes consume one element each in the next launch.
        // With splitting disabled no queue pointer is dereferenced.
        let (resume, branches) = unsafe {
            let ptr = queue.as_mut_ptr();
            let ray = if child {
                Pending::load(ptr, jobs, i)
            } else {
                Pending::EMPTY
            };
            let start = if n > 1 { ptr.add(i as usize) } else { ptr };
            (ray, Branches::new(start, jobs, n))
        };
        branches.clear();
        let (job, branch) = if child {
            let pixels = jobs / s.split;
            (base + i % pixels, 1 + i / pixels)
        } else {
            (base + i, 0)
        };
        let index = if active.is_empty() {
            job
        } else {
            adaptive::pixel(job, active, s.width, s.height)
        };
        if index == u32::MAX {
            i += workers;
            continue;
        }
        let result = if child && resume.depth == 0 {
            Pixel {
                beauty: Vec3::ZERO,
                direct: Vec3::ZERO,
            }
        } else {
            transport::integrate::<ANALYTIC, SLOTS>(
                index,
                samples,
                if !child && s.rr == roulette::VARIANCE {
                    history[index as usize].survival_boost()
                } else {
                    1.
                },
                branch,
                s,
                materials,
                material_ids,
                maps,
                &World {
                    nodes,
                    blocks,
                    voxels,
                },
                Sky {
                    pixels: sky,
                    table: aliases,
                },
                Lights {
                    areas,
                    nodes: light_nodes,
                    portals,
                },
                start,
                end,
                resume,
                branches,
            )
        };
        // SAFETY: grid-stride iteration assigns every job to one lane.
        // Child jobs are bounded by partial.len(), camera jobs by the tile.
        unsafe {
            if child {
                *partial.as_mut_ptr().add(i as usize) = result;
            } else if !active.is_empty() {
                // Adaptive launches reserve one extra plane after the queue.
                let offset = if s.split > 1 { s.split * jobs } else { 0 };
                *partial.as_mut_ptr().add((offset + i) as usize) = result;
            } else {
                (*output.as_mut_ptr().add((base + i) as usize)).add(result);
            }
        }
        i += workers;
    }
}

// The callback controls the lifetime of the render. The GPU buffers live
// across frames, and only displayed frames or the requested snapshot are read back.
#[cfg(test)]
fn render_frames(
    s: crate::scene::Fixture,
    objects: &[Surface],
    sky: &[Vec3],
    builder: Builder,
    live: bool,
    frame: impl FnMut(&[Sum], u64) -> Result<bool>,
) -> Result<()> {
    render_scene(s, objects, sky, &Atlas::default(), builder, live, frame)
}

#[cfg(test)]
fn render_scene(
    s: crate::scene::Fixture,
    objects: &[Surface],
    sky: &[Vec3],
    atlas: &Atlas,
    builder: Builder,
    live: bool,
    frame: impl FnMut(&[Sum], u64) -> Result<bool>,
) -> Result<()> {
    let areas = if s.source.radius < 0. {
        &[][..]
    } else {
        std::slice::from_ref(&s.source)
    };
    render_lit(
        s.settings,
        objects,
        sky,
        atlas,
        areas,
        &[],
        builder,
        live,
        frame,
    )
}

#[cfg(test)]
fn render_lit(
    s: Settings,
    objects: &[Surface],
    sky: &[Vec3],
    atlas: &Atlas,
    areas: &[Light],
    portals: &[Portal],
    builder: Builder,
    live: bool,
    mut frame: impl FnMut(&[Sum], u64) -> Result<bool>,
) -> Result<()> {
    render_configured(
        &[],
        s,
        objects,
        sky,
        atlas,
        areas,
        portals,
        builder,
        live,
        Policy::default(),
        &Profile::default(),
        Default::default(),
        |pixels, n, _, _| frame(pixels, n),
    )
}

fn render_configured(
    voxels: &[u32],
    mut s: Settings,
    objects: &[Surface],
    sky: &[Vec3],
    atlas: &Atlas,
    areas: &[Light],
    portals: &[Portal],
    builder: Builder,
    live: bool,
    policy: Policy,
    profile: &Profile,
    tuning: tuning::Request<'_>,
    frame: impl FnMut(&[Sum], u64, &[u64], bool) -> Result<bool>,
) -> Result<()> {
    if !portals.is_empty() && s.sky_width == 0 {
        return Err("--portal requires a DomeLight".into());
    }
    if !(1..=MAX_SPLIT).contains(&s.split) {
        return Err("Invalid ray split count".into());
    }
    if (1..=3).contains(&s.aov) {
        s.split = 1;
    }
    let t = profile.stamp();
    let scene_counts = [objects.len(), areas.len(), portals.len()];
    let constant_lights = areas.iter().all(|light| light.kind == 0);
    let light_nodes = lights::build(areas);
    let host_aliases = environment::build(&mut s, sky)?;
    println!(
        "Lighting | {} area lights | {} tree nodes | {} portals | {} HDRI alias entries",
        areas.len(),
        light_nodes.len(),
        portals.len(),
        host_aliases.len()
    );
    profile.finish("lights", t, 0);
    let t = profile.stamp();
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    profile.finish("cuda_context", t, 0);
    profile.device(&stream)?;
    let params = profile.upload(&stream, &[s])?;
    let samples = profile.upload(&stream, &sampler::tables(s.sampler))?;
    let terms = profile.upload(&stream, &atlas.terms)?;
    let charts = profile.upload(&stream, &atlas.charts)?;
    let graph = profile.upload(&stream, &atlas.nodes)?;
    let cells = profile.upload(&stream, &atlas.cells)?;
    let code = profile.upload(&stream, &atlas.code)?;

    let mut sources = areas.to_vec();
    lights::set_leaves(&mut sources, &light_nodes);
    let areas = profile.upload(&stream, &sources)?;
    drop(sources);
    let light_nodes = profile.upload(&stream, &light_nodes)?;
    let portals = profile.upload(&stream, portals)?;
    let aliases = profile.upload(&stream, &host_aliases)?;
    drop(host_aliases);
    let volume_data = profile.upload(&stream, voxels)?;
    let environment = profile.upload(&stream, sky)?;
    let start = std::time::Instant::now();
    let tree = bvh::build(objects, builder)?;
    profile.finish("bvh_build", Some(start).filter(|_| profile.enabled()), 0);
    println!(
        "BVH {builder:?} | {} primitives | {} nodes | {} leaf blocks | {} bytes excluding attributes | CPU build {:?}",
        objects.len(),
        tree.nodes.len(),
        tree.blocks.len(),
        tree.nodes.len() * 64 + tree.blocks.len() * 128,
        start.elapsed()
    );
    let nodes = profile.upload(&stream, &tree.nodes)?;
    let blocks = profile.upload(&stream, &tree.blocks)?;
    let (palette, ids) = material::palette(&tree.materials);
    println!(
        "{} shared materials | {} bytes including primitive indices",
        palette.len(),
        size_of_val(palette.as_slice()) + size_of_val(ids.as_slice())
    );
    // Both specializations omit opacity and mesh emitter evaluation.
    let analytic = s.cutouts == 0 && constant_lights;
    let compact = analytic && !atlas.charts.is_empty() && atlas.peak <= mtlx::COMPACT as u32;
    let specialize = analytic
        && atlas.charts.is_empty()
        && atlas.peak == 0
        && palette.iter().all(|m| m.kind < mtlx::GRAPH);
    let attributes = profile.upload(&stream, &palette)?;
    let material_ids = profile.upload(&stream, &ids)?;
    drop((palette, ids));
    drop(tree);
    let count = s.width * s.height;

    // SAFETY: this crate embeds the CUDA bundle compiled for kernels.
    let t = profile.stamp();
    let module = unsafe { kernels::load(&ctx)? };
    profile.finish("module_load", t, 0);
    let overflow = atlas.peak.saturating_sub(mtlx::LOCAL);
    // Keep both the continuation queue and MaterialX scratch bounded.
    let adaptive = policy.threshold > 0.;
    let track = adaptive || s.rr == roulette::VARIANCE;
    let branches = if s.split > 1 { s.split } else { 0 };
    let tile = if track {
        let bytes =
            size_of::<Pixel>() + branches as usize * (size_of::<Pixel>() + size_of::<Pending>());
        (adaptive::tile_count(s.width, s.height) * 4)
            .min((64 * 1024 * 1024 / bytes) as u32 / 32 * 32)
    } else {
        split::tile_size(count, s.split)
    };
    let mut stats = DeviceBuffer::<Stats>::zeroed(&stream, if track { count as usize } else { 0 })?;
    let capacity = tile * s.split;
    let entries = if s.split > 1 { capacity as usize } else { 0 };
    let mut queue = DeviceBuffer::<u32>::zeroed(&stream, entries * split::PLANES)?;
    let mut partial =
        DeviceBuffer::<Pixel>::zeroed(&stream, entries + if track { tile as usize } else { 0 })?;
    if entries > 0 {
        println!(
            "Indirect splitting | {} branches | {} queued rays | {} bytes",
            s.split,
            entries,
            entries * (size_of::<Pending>() + size_of::<Pixel>())
        );
    }
    let workers = if overflow == 0 {
        capacity
    } else {
        capacity.min((4_194_304 / overflow).max(1))
    };
    let mut scratch = DeviceBuffer::<Value>::zeroed(&stream, (overflow * workers) as usize)?;
    profile.buffers(
        "queue_and_partials",
        queue.num_bytes() + partial.num_bytes(),
    );
    profile.buffers("material_scratch", scratch.num_bytes());
    profile.buffers("statistics", stats.num_bytes());
    // Scene, queue and scratch allocations are now reflected in free VRAM.
    // progressive() still needs the accumulation buffer, active tiles and flags.
    let tile_count = if track {
        adaptive::tile_count(s.width, s.height) as usize
    } else {
        0
    };
    let frame_bytes = count as usize * size_of::<Sum>()
        + (tile_count + tile_count.div_ceil(8)) * size_of::<u32>();
    let config = crust_core::config();
    let (texels, tiles) = mtlx::filter::upload(
        &stream,
        &module,
        atlas,
        config.tex_mip && config.ray_cones,
        frame_bytes,
        profile,
    )?;
    let values = profile.upload(&stream, &atlas.values)?;
    profile.collect()?;
    if profile.enabled() {
        profile.buffers(
            "scene",
            params.num_bytes()
                + samples.num_bytes()
                + terms.num_bytes()
                + charts.num_bytes()
                + graph.num_bytes()
                + values.num_bytes()
                + cells.num_bytes()
                + code.num_bytes()
                + areas.num_bytes()
                + light_nodes.num_bytes()
                + portals.num_bytes()
                + volume_data.num_bytes()
                + aliases.num_bytes()
                + environment.num_bytes()
                + nodes.num_bytes()
                + blocks.num_bytes()
                + attributes.num_bytes()
                + material_ids.num_bytes(),
        );
        profile.buffers("textures", texels.num_bytes() + tiles.num_bytes());
    }
    let grid = |n: u32| LaunchConfig1D::new(n.div_ceil(BLOCK_SIZE), BLOCK_SIZE, 0);
    // Keep both launch bounds on the same transport implementation and ABI.
    macro_rules! compact_launch {
        ($entry:ident, $prepared:expr, $history:expr, $start:expr, $end:expr,
         $base:expr, $jobs:expr, $child:expr, $active:expr, $partial:expr, $out:expr) => {
            module.$entry(
                &stream,
                $prepared,
                &params,
                &samples,
                $history,
                &attributes,
                &material_ids,
                &blocks,
                &nodes,
                &environment,
                &aliases,
                &volume_data,
                &areas,
                &light_nodes,
                &portals,
                &charts,
                &graph,
                &values,
                &code,
                &tiles,
                &texels,
                $start,
                $end,
                workers,
                $base,
                $jobs,
                $child as u32,
                $active,
                &mut queue,
                $partial,
                $out,
            )?
        };
    }
    let choice = if compact {
        // Nonempty active lists route camera and continuation results into
        // scratch. Probes reuse the queue before the first real camera pass.
        let mut unused = DeviceBuffer::<Sum>::zeroed(&stream, 0)?;
        Some(tuning::select(
            tuning,
            &stream,
            profile,
            s,
            builder,
            atlas,
            scene_counts,
            track,
            tile,
            |variant, sample, ids, scratch| {
                let pixels = ids.len() as u32 * 4;
                for child in [false, true] {
                    if child && s.split == 1 {
                        break;
                    }
                    let n = if child { pixels * s.split } else { pixels };
                    match variant {
                        Kernel::Default => compact_launch!(
                            render_mtlx,
                            &module.prepare_render_mtlx(grid(n))?,
                            &stats,
                            sample,
                            sample + 1,
                            0,
                            n,
                            child,
                            ids,
                            &mut *scratch,
                            &mut unused
                        ),
                        Kernel::TwoBlocks => compact_launch!(
                            render_mtlx_128,
                            &module.prepare_render_mtlx_128(grid(n))?,
                            &stats,
                            sample,
                            sample + 1,
                            0,
                            n,
                            child,
                            ids,
                            &mut *scratch,
                            &mut unused
                        ),
                    }
                }
                Ok(())
            },
        )?)
    } else {
        None
    };
    if profile.enabled() {
        let kernel = if specialize {
            "render_constant"
        } else {
            choice.map_or("render", Kernel::name)
        };
        profile.transport(kernel);
        println!("Transport kernel | {kernel}");
    }
    progressive(
        s,
        &stream,
        live,
        policy,
        profile,
        frame,
        |start, end, out, active, flags| {
            let jobs = if track {
                active.len() as u32 * 4
            } else {
                count
            };
            let chunk = jobs.min(tile);
            let primary = module.prepare_render(grid(chunk.min(workers)))?;
            let secondary = module.prepare_render(grid((chunk * s.split).min(workers)))?;
            let mtlx_128 = if choice == Some(Kernel::TwoBlocks) {
                Some((
                    module.prepare_render_mtlx_128(grid(chunk))?,
                    module.prepare_render_mtlx_128(grid(chunk * s.split))?,
                ))
            } else {
                None
            };
            let mtlx = if choice == Some(Kernel::Default) {
                Some((
                    module.prepare_render_mtlx(grid(chunk))?,
                    module.prepare_render_mtlx(grid(chunk * s.split))?,
                ))
            } else {
                None
            };
            let constant = if specialize {
                Some((
                    module.prepare_render_constant(grid(chunk))?,
                    module.prepare_resume_constant(grid(chunk * s.split))?,
                ))
            } else {
                None
            };
            let merge = module.prepare_merge_rays(grid(chunk))?;
            let update = module.prepare_adaptive_merge(grid(chunk))?;
            let mut launch = |start: u64,
                              end: u64,
                              base: u32,
                              jobs: u32,
                              child: bool,
                              history: &DeviceBuffer<Stats>,
                              partial: &mut DeviceBuffer<Pixel>,
                              out: &mut DeviceBuffer<Sum>|
             -> Result<()> {
                profile.kernel(
                    &stream,
                    if child { "split_paths" } else { "camera_paths" },
                    || {
                        if let Some((camera, split)) = &constant {
                            if child {
                                module.resume_constant(
                                    &stream,
                                    split,
                                    &params,
                                    &samples,
                                    &attributes,
                                    &material_ids,
                                    &blocks,
                                    &nodes,
                                    &environment,
                                    &aliases,
                                    &volume_data,
                                    &areas,
                                    &light_nodes,
                                    &portals,
                                    start,
                                    base,
                                    jobs / s.split,
                                    active,
                                    &queue,
                                    partial,
                                )?;
                                return Ok(());
                            }
                            module.render_constant(
                                &stream,
                                camera,
                                &params,
                                &samples,
                                history,
                                &attributes,
                                &material_ids,
                                &blocks,
                                &nodes,
                                &environment,
                                &aliases,
                                &volume_data,
                                &areas,
                                &light_nodes,
                                &portals,
                                start,
                                end,
                                workers,
                                base,
                                jobs,
                                active,
                                &mut queue,
                                partial,
                                out,
                            )?;
                            return Ok(());
                        }
                        if let Some((primary, secondary)) = &mtlx {
                            compact_launch!(
                                render_mtlx,
                                if child { secondary } else { primary },
                                history,
                                start,
                                end,
                                base,
                                jobs,
                                child,
                                active,
                                partial,
                                out
                            );
                            return Ok(());
                        }
                        if let Some((primary, secondary)) = &mtlx_128 {
                            compact_launch!(
                                render_mtlx_128,
                                if child { secondary } else { primary },
                                history,
                                start,
                                end,
                                base,
                                jobs,
                                child,
                                active,
                                partial,
                                out
                            );
                            return Ok(());
                        }
                        module.render(
                            &stream,
                            if child { &secondary } else { &primary },
                            &params,
                            &samples,
                            history,
                            &attributes,
                            &material_ids,
                            &blocks,
                            &nodes,
                            &environment,
                            &aliases,
                            &volume_data,
                            &areas,
                            &light_nodes,
                            &portals,
                            &charts,
                            &terms,
                            &graph,
                            &values,
                            &code,
                            &tiles,
                            &cells,
                            &texels,
                            start,
                            end,
                            &mut scratch,
                            workers,
                            base,
                            jobs,
                            child as u32,
                            active,
                            &mut queue,
                            partial,
                            out,
                        )?;
                        Ok(())
                    },
                )
            };
            if !track && s.split == 1 {
                return launch(start, end, 0, count, false, &stats, &mut partial, out);
            }
            for sample in start..end {
                for base in (0..jobs).step_by(tile as usize) {
                    let pixels = tile.min(jobs - base);
                    launch(
                        sample,
                        sample + 1,
                        base,
                        pixels,
                        false,
                        &stats,
                        &mut partial,
                        out,
                    )?;
                    if branches > 0 {
                        launch(
                            sample,
                            sample + 1,
                            base,
                            pixels * s.split,
                            true,
                            &stats,
                            &mut partial,
                            out,
                        )?;
                    }
                    if track {
                        profile.kernel(&stream, "adaptive_merge", || {
                            module.adaptive_merge(
                                &stream,
                                &update,
                                &partial,
                                active,
                                base,
                                pixels,
                                branches,
                                s.width,
                                s.height,
                                (adaptive && sample + 1 == end && end >= policy.min as u64) as u32,
                                policy.threshold,
                                out,
                                &mut stats,
                                flags,
                            )?;
                            Ok(())
                        })?;
                    } else {
                        profile.kernel(&stream, "merge_rays", || {
                            module.merge_rays(
                                &stream, &merge, &partial, base, pixels, s.split, out,
                            )?;
                            Ok(())
                        })?;
                    }
                }
            }
            Ok(())
        },
    )
}

fn progressive(
    s: Settings,
    stream: &cuda_core::CudaStream,
    live: bool,
    policy: Policy,
    profile: &Profile,
    mut frame: impl FnMut(&[Sum], u64, &[u64], bool) -> Result<bool>,
    mut launch: impl FnMut(
        u64,
        u64,
        &mut DeviceBuffer<Sum>,
        &DeviceBuffer<u32>,
        &mut DeviceBuffer<u32>,
    ) -> Result<()>,
) -> Result<()> {
    let count = s.width * s.height;
    let mut out = DeviceBuffer::<Sum>::zeroed(stream, count as usize)?;
    let mut host = vec![Sum::default(); count as usize];
    let adaptive = policy.threshold > 0.;
    let track = adaptive || s.rr == roulette::VARIANCE;
    let tiles = if track {
        adaptive::tile_count(s.width, s.height)
    } else {
        0
    };
    let mut ids: Vec<_> = (0..tiles).collect();
    let mut counts = vec![0u64; if adaptive { ids.len() } else { 0 }];
    let mut passed_at = vec![0u64; counts.len()];
    let t = profile.stamp();
    let mut active = DeviceBuffer::from_host(stream, &ids)?;
    if !ids.is_empty() {
        profile.finish("tile_upload", t, active.num_bytes());
    }
    let mut flags = DeviceBuffer::<u32>::zeroed(stream, ids.len().div_ceil(8))?;
    profile.buffers("accumulation", out.num_bytes());
    profile.buffers("tile_lists", active.num_bytes() + flags.num_bytes());
    let mut start = 0u64;
    let target = u64::from(s.samples);
    let floor = u64::from(policy.min);
    loop {
        let mut end = start + 8;
        if start < target {
            end = end.min(target);
        }
        if adaptive && start < floor {
            end = end.min(floor);
        }
        launch(start, end, &mut out, &active, &mut flags)?;
        start = end;
        if adaptive {
            for &id in &ids {
                counts[id as usize] = end;
            }
        }
        if adaptive && end >= floor {
            profile.collect()?;
            let t = profile.stamp();
            let votes = flags.to_host_vec(stream)?;
            profile.finish("vote_readback", t, flags.num_bytes());
            let t = profile.stamp();
            let mut slot = 0;
            ids.retain(|&id| {
                let busy = votes[slot / 8] & (15 << (4 * (slot % 8))) != 0;
                slot += 1;
                let first = &mut passed_at[id as usize];
                if busy {
                    *first = 0;
                } else if *first == 0 {
                    *first = end;
                }
                // A short batch at a snapshot boundary cannot confirm a tile early.
                *first == 0 || end - *first < 8
            });
            profile.finish("tile_compaction", t, 0);
            if !ids.is_empty() && ids.len() != active.len() && (live || end < target) {
                let t = profile.stamp();
                active = DeviceBuffer::from_host(stream, &ids)?;
                profile.finish("tile_upload", t, active.num_bytes());
                flags = DeviceBuffer::zeroed(stream, ids.len().div_ceil(8))?;
            }
        }
        let done = adaptive && ids.is_empty();
        if live || end == target || done {
            profile.collect()?;
            let t = profile.stamp();
            out.copy_to_host(stream, &mut host)?;
            profile.finish("image_readback", t, out.num_bytes());
            if frame(&host, end, &counts, done)? && live && !done {
                continue;
            }
            if profile.enabled() {
                let total = if counts.is_empty() {
                    end * count as u64
                } else {
                    (0..count)
                        .map(|i| counts[adaptive::tile_id(i, s.width)])
                        .sum()
                };
                profile.samples(total);
            }
            break;
        }
    }
    Ok(())
}

pub fn run(
    path: &std::path::Path,
    preview: bool,
    profiling: bool,
    profile_json: Option<&str>,
    output: Option<&str>,
    spp: Option<u32>,
    options: adaptive::Options,
    rr: Option<u32>,
    rr_depth: Option<u32>,
    builder: Builder,
    bounded: bool,
    sampler_override: Option<u32>,
    sampling: u32,
    split: u32,
    aov: u32,
    bake_size: u32,
    portals: &[Portal],
    mode: MtlxMode,
) -> Result<()> {
    let profile = Profile::new(profiling);
    let output = output.map(output::Output::parse).transpose()?;
    let t = profile.stamp();
    let crate::scene::Scene {
        voxels,
        settings: mut s,
        adaptive: defaults,
        objects: geometry,
        sky,
        atlas,
        lights: areas,
        portals: mut windows,
    } = super::scene::load_full(path, bake_size)?;
    profile.finish("usd_import", t, 0);
    if let Some(depth) = rr_depth {
        s.rr_depth = depth;
        s.rr = roulette::THROUGHPUT;
    }
    if let Some(mode) = rr {
        s.rr = mode;
    }
    match s.rr {
        roulette::OFF => println!("Russian roulette | off"),
        mode => println!(
            "Russian roulette | {} | after {} bounces",
            if mode == roulette::VARIANCE {
                "variance"
            } else {
                "throughput"
            },
            s.rr_depth
        ),
    }
    let policy = options.resolve(defaults)?;
    if policy.threshold > 0. {
        println!(
            "Adaptive | minimum {} spp | relative error {} | 2x2 tiles",
            policy.min, policy.threshold
        );
    }
    windows.extend_from_slice(portals);
    s.sampler = sampler_override.unwrap_or(s.sampler);
    let name = match s.sampler {
        sampler::PCG => "pcg",
        sampler::SOBOL => "sobol",
        sampler::BLUE => "sobolBn",
        _ => return Err("unsupported USD sampler, choose --sampler pcg, sobol or sobolBn".into()),
    };
    println!("Sampler | {name} | frame {}", s.frame as i32);
    s.sampling = sampling;
    s.split = split;
    s.aov = aov;
    if !atlas.charts.is_empty() {
        println!(
            "MaterialX | {} UV charts | {} closure nodes | {} parameter samples | {} CUDA instructions | {} texture tiles | {} peak live slots | {} micromap bytes",
            atlas.charts.len(),
            atlas.nodes.len(),
            atlas.values.len(),
            atlas.code.len(),
            atlas.tiles.len(),
            atlas.peak,
            size_of_val(atlas.cells.as_slice())
        );
    }
    s.bounded = bounded as u32;
    if let Some(count) = spp {
        if !(1..=4096).contains(&count) {
            return Err("--spp must be in 1..=4096".into());
        }
        s.samples = count;
    }
    println!(
        "CUDA | {} | {} x {} | {} spp | {} path bounces | path guiding off",
        path.display(),
        s.width,
        s.height,
        s.samples,
        s.depth
    );
    if preview && aov == 0 {
        println!("Live render | D toggles direct lighting | Esc stops rendering");
    }
    let mut window = if preview {
        println!("Preparing CUDA and rendering the first frame…");
        Some(crate::preview::RenderWindow::new(
            s.width,
            s.height,
            path.file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
            aov,
        )?)
    } else {
        None
    };
    render_configured(
        &voxels,
        s,
        &geometry,
        &sky,
        &atlas,
        &areas,
        &windows,
        builder,
        preview,
        policy,
        &profile,
        tuning::Request {
            scene: Some(path),
            mode,
        },
        |pixels, samples, counts, done| {
            let divisor = |i: usize| {
                if counts.is_empty() {
                    samples
                } else {
                    counts[adaptive::tile_id(i as u32, s.width)]
                }
            };
            let label = if let Some(min) = counts.iter().min() {
                if done || samples == s.samples as u64 {
                    let total: u64 = (0..pixels.len()).map(divisor).sum();
                    println!(
                        "Adaptive | {min}–{samples} spp | {:.2} mean spp | {}",
                        total as f64 / pixels.len() as f64,
                        if done { "converged" } else { "snapshot" }
                    );
                }
                format!("{min}–{samples}{}", if done { " (converged)" } else { "" })
            } else {
                samples.to_string()
            };
            let exposure = if (1..=3).contains(&aov) {
                1.
            } else {
                s.exposure
            };
            let pixel = |i: usize, direct| pixels[i].average(divisor(i), direct) * exposure;
            let colors = |direct| (0..pixels.len()).map(move |i| pixel(i, direct));
            if samples == u64::from(s.samples) || (done && samples < u64::from(s.samples)) {
                if let Some(output) = output {
                    let t = profile.stamp();
                    output.save(s.width, s.height, aov, |i| pixel(i, false))?;
                    profile.finish("image_output", t, 0);
                }
            }
            if let Some(view) = &mut window {
                loop {
                    let t = profile.stamp();
                    let open = view.update(colors(view.direct), &label)?;
                    profile.finish("preview", t, 0);
                    if !done || !open {
                        return Ok(open);
                    }
                }
            } else {
                Ok(false)
            }
        },
    )?;
    profile.report(profile_json, path, &s, name, policy)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render(s: crate::scene::Fixture, objects: &[Surface]) -> Result<Vec<Pixel>> {
        let mut pixels = Vec::new();
        render_frames(
            s,
            objects,
            &[Vec3::ZERO],
            Builder::Msah,
            false,
            |sums, n| {
                pixels = sums
                    .iter()
                    .map(|p| Pixel {
                        beauty: p.average(n, false),
                        direct: p.average(n, true),
                    })
                    .collect();
                Ok(false)
            },
        )?;
        Ok(pixels)
    }

    #[test]
    fn cuda_mis_matches_area_light_and_bsdf_estimators() -> Result<()> {
        let (mut s, _, _) =
            crate::scene::load(std::path::Path::new("../samples/cornellbox_guided.usda"))?;
        s.width = 64;
        s.height = 64;
        s.samples = 48;
        s.depth = 1;
        s.eye = Vec3::ZERO;
        s.forward = -Vec3::Z;
        s.lower_left = -Vec3::Z;
        s.horizontal = Vec3::ZERO;
        s.vertical = Vec3::ZERO;
        s.near = 0.01;
        s.far = 20.;
        s.sky_width = 0;
        s.sky_height = 0;
        let white = Vec3::new(1., 1., 1.);
        s.source.emission = white;
        s.source.edge_u = Vec3::X * 0.8;
        s.source.edge_v = -Vec3::Y * 0.8;
        s.source.light_normal = -Vec3::Z;
        for (kind, r, radius, bounded) in [
            (material::MATTE, 0., 0.4, 1),
            (material::MATTE, 1., 0., 1),
            (material::METAL, 0.5, 0.4, 1),
            (material::METAL, 0.5, 0., 0),
            (material::GLASS, 0.6, 0., 1),
        ] {
            s.bounded = bounded;
            s.source.radius = radius;
            s.source.light = if radius > 0. {
                Vec3::new(0.6, 0., -1.2 + EPS)
            } else if kind == material::GLASS {
                s.source.light_normal = Vec3::Z;
                s.source.edge_v = Vec3::Y * 0.8;
                Vec3::new(-0.4, -0.4, -3.)
            } else {
                Vec3::new(0.2, 0.4, -1.2)
            };
            let plane = Surface {
                a: Vec3::new(-4., -4., -2.),
                b: Vec3::new(4., -4., -2.),
                c: Vec3::new(0., 4., -2.),
                radius: 0.,
                material: Material {
                    kind,
                    color: white,
                    alpha: r,
                    ior: if kind == material::GLASS { 1.5 } else { 0. },
                    f82: Vec3::ZERO,
                    diffuse_roughness: r,
                },
            };
            let mut means = [0.; 3];
            for mode in [MIS, LIGHT, BSDF] {
                s.sampling = mode;
                let pixels = render(s, &[plane])?;
                assert!(
                    pixels
                        .iter()
                        .all(|p| p.beauty == p.direct && p.beauty.x.is_finite())
                );
                means[mode as usize] =
                    pixels.iter().map(|p| p.beauty.x as f64).sum::<f64>() / pixels.len() as f64;
            }
            // Unit Lambertian plane, sphere at distance one with cos(theta)=0.8.
            let expected = if r == 0. { 0.8 * 0.4 * 0.4 } else { means[1] };
            assert!(
                expected > 0.01 && means.iter().all(|x| (x - expected).abs() < 0.004),
                "{kind} {r}: {means:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn preview_continues_past_snapshot() -> Result<()> {
        let (mut s, objects, sky) =
            crate::scene::load(std::path::Path::new("../samples/cornellbox_guided.usda"))?;
        s.width = 16;
        s.height = 16;
        s.samples = 11;
        let reference = render(s, &objects)?;
        let mut counts = Vec::new();
        render_frames(s, &objects, &sky, Builder::Msah, true, |pixels, n| {
            counts.push(n);
            if n == 11 {
                for (p, r) in pixels.iter().zip(&reference) {
                    assert_eq!(p.average(n, false), r.beauty);
                    assert_eq!(p.average(n, true), r.direct);
                }
            }
            if n > 11 {
                assert!(
                    pixels
                        .iter()
                        .zip(&reference)
                        .any(|(p, r)| p.average(n, false) != r.beauty)
                );
            }
            Ok(n < 19)
        })?;
        assert_eq!(counts, [8, 11, 19]);
        Ok(())
    }

    #[test]
    fn rectangular_light_uses_the_imported_scene() -> Result<()> {
        let (s, surfaces, _) =
            crate::scene::load(std::path::Path::new("../samples/rectlight.usda"))?;
        assert_eq!((s.width, s.height), (64, 64));
        assert_eq!(surfaces.len(), 3);
        assert!(s.source.edge_u.cross(s.source.edge_v).length() > 0.);
        let image = render(s, &surfaces)?;
        assert!(image.iter().any(|p| p.direct.length_squared() > 0.));
        Ok(())
    }

    #[test]
    fn textured_dome_lights_the_room() -> Result<()> {
        let (mut s, objects, sky) =
            crate::scene::load(std::path::Path::new("../samples/cornellbox.usda"))?;
        assert!(s.sky_height > 1 && s.sky_width > 1);
        assert_ne!(sky.first(), sky.last());
        s.width = 32;
        s.height = 32;
        s.samples = 8;
        render_frames(s, &objects, &sky, Builder::Msah, false, |pixels, n| {
            assert!(
                pixels
                    .iter()
                    .all(|p| p.average(n, false).length_squared().is_finite())
            );
            assert!(pixels.iter().any(|p| p.b > p.r && p.dr > 0.));
            assert!(pixels.iter().any(|p| p.r > p.dr));
            Ok(false)
        })
    }

    #[test]
    fn shadow_stops_at_light() {
        let blocker = Surface {
            a: Vec3::new(-1., -1., -2.),
            b: Vec3::new(2., -1., -2.),
            c: Vec3::new(-1., 2., -2.),
            radius: 0.,
            material: Material {
                color: Vec3::ZERO,
                ior: 0.,
                f82: Vec3::ZERO,
                kind: material::MATTE,
                diffuse_roughness: 0.,
                alpha: 0.,
            },
        };
        let ray = Ray::new(Vec3::ZERO, -Vec3::Z, EPS, 2.);
        let tree = bvh::build(&[blocker], Builder::Msah).unwrap();
        let world = World {
            voxels: &[],
            nodes: &tree.nodes,
            blocks: &tree.blocks,
        };
        assert!(!world.occluded(ray));
        assert!(!world.occluded(Ray { t_max: 1.9, ..ray }));
        assert!(world.occluded(Ray { t_max: 2.1, ..ray }));
    }

    #[test]
    fn shroud_blocks_direct_light_but_bounces_reach_the_floor() -> Result<()> {
        let (mut settings, geometry, _) =
            crate::scene::load(std::path::Path::new("../samples/cornellbox_guided.usda"))?;
        settings.width = 32;
        settings.height = 32;
        settings.samples = 32;
        let pixels = render(settings, &geometry)?;
        for p in &pixels {
            for c in [p.beauty, p.direct] {
                assert!(c.x.is_finite() && c.y.is_finite() && c.z.is_finite());
            }
        }
        let floor = &pixels[30 * 32 + 16];
        assert_eq!(floor.direct, Vec3::ZERO);
        assert!(pixels.iter().any(|p| p.direct.length_squared() > 0.));
        assert!(
            pixels[30 * 32 + 13..30 * 32 + 19]
                .iter()
                .any(|p| p.beauty.length_squared() > 0.)
        );
        // Removing the two triangles of the shroud should admit direct light.
        let mut open = geometry;
        open.retain(|p| !(p.radius == 0. && p.a.y == 3. && p.b.y == 3. && p.c.y == 3.));
        assert_eq!(open.len(), 14);
        let unblocked = render(settings, &open)?;
        assert!(unblocked[30 * 32 + 16].direct.length_squared() > 0.);
        Ok(())
    }
}

#[cfg(test)]
mod reflection_tests {
    use super::*;
    #[test]
    fn cuda_mirror_sees_area_lights_and_sky() -> Result<()> {
        let (mut s, objects, _) =
            crate::scene::load(std::path::Path::new("../samples/cornellbox_mirror.usda"))?;
        let mirror = objects
            .iter()
            .find(|o| o.material.kind == material::METAL && o.material.alpha == 0.)
            .expect("USD mirror");
        assert!(mirror.radius > 0.);
        s.width = 1;
        s.height = 1;
        s.samples = 1;
        s.depth = 1;
        s.eye = Vec3::ZERO;
        s.forward = -Vec3::Z;
        s.lower_left = -Vec3::Z;
        s.horizontal = Vec3::ZERO;
        s.vertical = Vec3::ZERO;
        s.near = 0.01;
        s.far = 20.;
        s.source.emission = Vec3::new(4., 2., 1.);
        let material = Material {
            color: Vec3::new(0.25, 0.5, 0.75),
            ior: 0.,
            f82: Vec3::ZERO,
            kind: material::METAL,
            diffuse_roughness: 0.,
            alpha: 0.,
        };
        let plane = Surface {
            a: Vec3::new(-4., -4., -2.),
            b: Vec3::new(4., -4., -2.),
            c: Vec3::new(0., 4., -2.),
            radius: 0.,
            material,
        };
        let ball = Surface {
            a: Vec3::new(0., 0., -3.),
            radius: 1.,
            ..plane
        };
        for shape in [plane, ball] {
            for light in 0..3 {
                s.sky_width = 0;
                s.sky_height = 0;
                match light {
                    0 => {
                        s.source.light = Vec3::new(0., 0., 2.);
                        s.source.radius = 0.5;
                    }
                    1 => {
                        s.source.light = Vec3::new(-1., -1., 2.);
                        s.source.edge_u = Vec3::X * 2.;
                        s.source.edge_v = Vec3::Y * 2.;
                        s.source.light_normal = -Vec3::Z;
                        s.source.radius = 0.;
                    }
                    _ => {
                        s.sky_width = 1;
                        s.sky_height = 1;
                        s.source.radius = -1.;
                        s.sky_emission = s.source.emission;
                    }
                }
                render_frames(
                    s,
                    &[shape],
                    &[Vec3::new(1., 1., 1.)],
                    Builder::Msah,
                    false,
                    |sums, n| {
                        let expected = Vec3::new(1., 1., 0.75);
                        assert_eq!(sums[0].average(n, false), expected);
                        assert_eq!(sums[0].average(n, true), expected);
                        Ok(false)
                    },
                )?;
            }
        }
        Ok(())
    }

    #[test]
    fn cuda_white_furnace_for_rough_metal_and_diffuse() -> Result<()> {
        let (mut s, objects, _) =
            crate::scene::load(std::path::Path::new("../samples/cornellbox_roughness.usda"))?;
        for roughness in [0_f32, 0.35, 0.8] {
            assert!(
                objects
                    .iter()
                    .any(|o| o.radius > 0.
                        && (o.material.alpha - roughness * roughness).abs() < 1e-6)
            );
        }
        let white = Vec3::new(1., 1., 1.);
        let plane = Surface {
            a: Vec3::new(-4., -4., -2.),
            b: Vec3::new(4., -4., -2.),
            c: Vec3::new(0., 4., -2.),
            radius: 0.,
            material: Material {
                color: white,
                ior: 0.,
                f82: Vec3::ZERO,
                kind: material::METAL,
                diffuse_roughness: 0.,
                alpha: 1.,
            },
        };
        s.width = 64;
        s.height = 64;
        s.samples = 32;
        s.depth = 1;
        s.eye = Vec3::ZERO;
        s.forward = -Vec3::Z;
        s.lower_left = -Vec3::Z;
        s.horizontal = Vec3::ZERO;
        s.vertical = Vec3::ZERO;
        s.near = 0.01;
        s.far = 20.;
        s.source.emission = white;
        s.sky_width = 1;
        s.sky_height = 1;
        s.source.radius = -1.;
        s.sky_emission = s.source.emission;
        for bounded in [0, 1] {
            s.bounded = bounded;
            render_frames(s, &[plane], &[white], Builder::Msah, false, |sums, n| {
                // Compensation restores the missing energy (single scattering gives 1-ln 2).
                let mean = sums.iter().map(|p| p.r).sum::<f64>() / (sums.len() as f64 * n as f64);
                assert!((mean - 1.).abs() < 0.008, "{bounded}: {mean}");
                Ok(false)
            })?;
        }
        let (_, objects, _) = crate::scene::load(std::path::Path::new(
            "../samples/cornellbox_compensation.usda",
        ))?;
        let matte = objects
            .iter()
            .find(|o| o.radius > 0. && o.material.kind == material::MATTE)
            .unwrap();
        assert_eq!(matte.material.diffuse_roughness, 1.);
        let diffuse = Surface {
            material: Material {
                color: white,
                ..matte.material
            },
            ..plane
        };
        render_frames(s, &[diffuse], &[white], Builder::Msah, false, |sums, n| {
            let mean = sums.iter().map(|p| p.r).sum::<f64>() / (sums.len() as f64 * n as f64);
            assert!((mean - 1.).abs() < 0.005, "EON: {mean}");
            Ok(false)
        })?;
        Ok(())
    }

    #[test]
    fn cuda_dielectric_reflects_more_at_grazing_angles() -> Result<()> {
        let (mut s, objects, _) =
            crate::scene::load(std::path::Path::new("../samples/cornellbox_fresnel.usda"))?;
        let smooth = objects
            .iter()
            .find(|o| {
                o.radius > 0. && o.material.kind == material::DIELECTRIC && o.material.alpha == 0.
            })
            .unwrap();
        assert_eq!(smooth.material.ior, 1.5);
        assert!(
            objects
                .iter()
                .any(|o| o.material.ior == 1.5 && (o.material.alpha - 0.16).abs() < 1e-6)
        );
        // A black base isolates the interface reflection under a uniform white dome.
        let plane = Surface {
            a: Vec3::new(-32., -32., -2.),
            b: Vec3::new(32., -32., -2.),
            c: Vec3::new(0., 32., -2.),
            radius: 0.,
            material: Material {
                color: Vec3::ZERO,
                ..smooth.material
            },
        };
        s.width = 64;
        s.height = 64;
        s.samples = 32;
        s.depth = 1;
        s.eye = Vec3::ZERO;
        s.horizontal = Vec3::ZERO;
        s.vertical = Vec3::ZERO;
        s.near = 0.01;
        s.far = 20.;
        s.source.emission = Vec3::new(1., 1., 1.);
        s.sky_width = 1;
        s.sky_height = 1;
        s.source.radius = -1.;
        s.sky_emission = s.source.emission;
        for (cosine, expected) in [(1_f32, 0.04), (0.5, 0.08918671), (0.2, 0.338894)] {
            s.forward = Vec3::new((1. - cosine * cosine).sqrt(), 0., -cosine);
            s.lower_left = s.forward;
            render_frames(
                s,
                &[plane],
                &[s.source.emission],
                Builder::Msah,
                false,
                |sums, n| {
                    let mean =
                        sums.iter().map(|p| p.r).sum::<f64>() / (sums.len() as f64 * n as f64);
                    assert!((mean - expected).abs() < 0.005, "{cosine}: {mean}");
                    Ok(false)
                },
            )?;
        }
        Ok(())
    }

    #[test]
    fn cuda_rough_white_sphere_keeps_its_grazing_brightness() -> Result<()> {
        let (mut s, _, _) =
            crate::scene::load(std::path::Path::new("../samples/cornellbox_fresnel.usda"))?;
        let white = Vec3::new(1., 1., 1.);
        let sphere = Surface {
            a: Vec3::ZERO,
            b: Vec3::ZERO,
            c: Vec3::ZERO,
            radius: 1.,
            material: Material {
                kind: material::DIELECTRIC,
                color: white,
                ior: 1.5,
                alpha: 0.81,
                f82: Vec3::ZERO,
                diffuse_roughness: 0.,
            },
        };
        s.width = 128;
        s.height = 128;
        s.samples = 128;
        s.depth = 2;
        s.eye = Vec3::Z * 2.4;
        s.forward = -Vec3::Z;
        s.lower_left = Vec3::new(-0.5, -0.5, -1.);
        s.horizontal = Vec3::X;
        s.vertical = Vec3::Y;
        s.near = 0.01;
        s.far = 20.;
        s.source.radius = -1.;
        s.sky_width = 1;
        s.sky_height = 1;
        s.sky_emission = white;
        render_frames(s, &[sphere], &[white], Builder::Msah, false, |sums, n| {
            // Projected sphere radius is 58.67 pixels. Keep the outer
            // annulus fully inside the silhouette to exclude sky samples.
            let mean = |lo: f32, hi: f32| {
                let mut total = 0.;
                let mut count = 0;
                for (i, p) in sums.iter().enumerate() {
                    let x = (i % 128) as f32 - 63.5;
                    let y = (i / 128) as f32 - 63.5;
                    if (lo * lo..hi * hi).contains(&(x * x + y * y)) {
                        total += p.r;
                        count += 1;
                    }
                }
                total / (count as f64 * n as f64)
            };
            let center = mean(0., 20.);
            let rim = mean(56., 57.9);
            assert!(
                center > 0.9 && (rim - center).abs() < 0.035,
                "center={center}, rim={rim}"
            );
            Ok(false)
        })?;
        Ok(())
    }

    #[test]
    fn cuda_f82_matches_cpu_at_multiple_angles() -> Result<()> {
        let (mut s, objects, _) = crate::scene::load(std::path::Path::new(
            "../samples/cornellbox_interfaces.usda",
        ))?;
        let metal = objects
            .iter()
            .find(|o| o.radius > 0. && o.material.kind == material::METAL)
            .unwrap()
            .material;
        assert!(
            objects
                .iter()
                .any(|o| o.material.kind == material::GLASS && o.material.ior == 1.5)
        );
        assert!(
            objects
                .iter()
                .any(|o| o.material.kind == material::DIELECTRIC
                    && o.material.ior == 1.6
                    && (o.material.alpha - 0.0225).abs() < 1e-6)
        );
        // A smooth plane isolates F(view·normal) from GGX sampling.
        let plane = Surface {
            a: Vec3::new(-128., -128., -2.),
            b: Vec3::new(128., -128., -2.),
            c: Vec3::new(0., 128., -2.),
            radius: 0.,
            material: Material { alpha: 0., ..metal },
        };
        s.width = 1;
        s.height = 1;
        s.samples = 1;
        s.depth = 1;
        s.eye = Vec3::ZERO;
        s.horizontal = Vec3::ZERO;
        s.vertical = Vec3::ZERO;
        s.near = 0.01;
        s.far = 100.;
        s.source.emission = Vec3::new(1., 1., 1.);
        s.sky_width = 1;
        s.sky_height = 1;
        s.source.radius = -1.;
        s.sky_emission = s.source.emission;
        // Reference values from crust-core material/brdf.rs fresnel_f82_tint,
        // with F0=(0.9,0.55,0.25), tint=(0.94,0.82,0.68).
        for (c, expected) in [
            (1_f32, Vec3::new(0.9, 0.55, 0.25)),
            (0.5, Vec3::new(0.8952955, 0.5452423, 0.24709289)),
            (0.25, Vec3::new(0.87913907, 0.5496001, 0.2779377)),
            (1. / 7., Vec3::new(0.8894904, 0.6217232, 0.4059589)),
            (0.04, Vec3::new(0.9501589, 0.8414916, 0.75594765)),
        ] {
            s.forward = Vec3::new((1. - c * c).sqrt(), 0., -c);
            s.lower_left = s.forward;
            render_frames(
                s,
                &[plane],
                &[s.source.emission],
                Builder::Msah,
                false,
                |sums, n| {
                    let rgb = sums[0].average(n, false);
                    assert!((rgb - expected).length() < 2e-6, "{c}: {rgb:?}");
                    Ok(false)
                },
            )?;
        }
        Ok(())
    }
}
