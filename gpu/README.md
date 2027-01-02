# gpu

Experimental cuda-oxide renderer for Crust.

## Rendering roadmap

Complete and validate the RGB renderer end to end, from USD import through
light transport to image output, before starting any spectral rendering work.
Use RGB directly for materials and lighting. Defer spectral abstractions and
mode selection until the RGB renderer is working.

| Feature | Status |
|---|---|
| Isotropic and anisotropic GGX, bounded and spherical-cap VNDF sampling | Implemented for the supported MaterialX reflection and RT closures |
| F82 metal and exact dielectric Fresnel | Implemented |
| Smooth and rough refraction, including total internal reflection | Implemented for closed surfaces in air |
| EON rough diffuse and CLTC sampling | Implemented |
| Direct lighting MIS | Power heuristic for area lights, lat-long HDRIs, portals and BSDF samples |
| Sample sequences | OpenQMC Owen-scrambled Sobol, blue-noise Sobol and PCG |
| [Russian roulette](https://github.com/NicTanghe/Crust/issues/5) | Throughput for max depth 9+, optional variance guidance. Firefly clamping remains separate. |
| [Adaptive sampling](https://github.com/NicTanghe/Crust/issues/2) | GPU Welford variance and warp votes with CPU tile compaction |
| [Indirect ray splitting](https://github.com/NicTanghe/Crust/issues/3) | Optional early diffuse split with rotated samples and a bounded CUDA queue. |
| [Multiple lights, light tree and portals](https://github.com/NicTanghe/Crust/issues/4) | CPU-built light tree, iterative GPU traversal and USD DomeLight portal relationships. |
| GGX multiple-scattering energy compensation | Implemented for opaque reflections |
| Multiple scattering inside rough glass | Planned |
| Material system | MaterialX subset, constant OpenPBR and opaque textured USD preview materials |
| MaterialX emission | Two-sided triangle and sphere emitters with light-tree sampling and MIS |
| MaterialX opacity | Any-hit traversal and conservative software opacity micromaps |
| MaterialX graph evaluation | Last-use slot allocation, common expression reuse and GPU spill storage |
| AOVs | Beauty, direct, albedo, normal, UV, diffuse and specular |
| [CUDA profiling](#cuda-profiling) | Optional kernel and host timings, transfer sizes and JSON reports |
| Image output | Linear float32 OpenEXR or 8-bit PNG, one RGB pass per file |
| Specialised GPU shader compilation | Later. Compile frequently used MaterialX graphs into dedicated GPU code and retain the interpreter for other graphs. |
| Spectral rendering | After RGB validation |
| Dispersion from wavelength-dependent refractive indices | Planned for the spectral renderer |

### Offline rendering priorities

| Work | Priority |
|---|---|
| OIIO metadata, duplicate and constant tiles, grey and grey-alpha storage | Implemented for compatible tiled textures |
| RGB volume transport and OpenVDB density grids | One homogeneous fog box or one transformed OpenVDB volume, including smoke and emissive fire. |
| Software virtual texturing, page tables and GPU page caches with eviction | Deferred. Probably little benefit for offline scenes that fit in VRAM. |
| Demand-driven GPU texture streaming, asynchronous uploads and prefetching | Deferred for the same reason. Revisit when production scenes exceed VRAM. |
| Out-of-core fallbacks using managed memory or sparse CUDA textures | Deferred. Benchmark capacity and final-frame time on an oversized scene first. |
| Hardware texture filtering investigation | Low priority until profiles show filtering dominates offline rendering. |

The CPU tile cache remains active. GPU volume work can proceed independently
of these deferred texture experiments.

## Setup

```bash
cargo oxide doctor
```

Fix anything doctor reports before building.

The Rust renderer lives under `src/`. CUDA Oxide compiles the
[integrator](src/renderer/transport.rs) and [BVH traversal](src/renderer/bvh/trace.rs)
for the GPU.
Crust reads USD with the Rust `openusd` crate through Moho. CUDA Oxide writes
intermediate LLVM IR (`.ll`) and PTX to `target/oxide/` during compilation.
You can ignore those files.

## Render a USD scene

From `gpu/`, pass a USD path to the standalone renderer.

```bash
cargo oxide run -- -i ../samples/cornellbox_mirror.usda --preview
cargo oxide run -- -i ../samples/cornellbox.usda --preview
cargo oxide run -- -i ../samples/cornellbox_guided.usda --preview
cargo oxide run -- -i ../samples/rectlight.usda --spp 1024 -o rectlight.png
```

The [Crust importer](../crates/crust-core/src/scene/snapshot.rs) resolves
geometry, material bindings, camera framing, lighting and settings. It exports
the scene before the top-level CPU BVH build. The [GPU adapter](src/scene.rs)
packs that data into flat buffers. No sample-specific prim names are required.

The initial subset covers static, non-instanced triangle meshes with flat
normals, analytic spheres, matte, isotropic metal, clearcoat and dielectric materials, multiple round SphereLights and RectLights
with an optional DomeLight, or a dome alone, a perspective pinhole camera and linear Rec.709.
The GPU traverses the same bounding volume hierarchy for camera, bounce and
shadow rays. Shadow rays stop at the first blocker before the sampled light.
The standard Cornell scene uses a lat-long EXR dome. The renderer importance
samples its bright regions and evaluates the sky on escaping rays.
The renderer does not implement CPU path guiding, motion
blur, overlapping volumes or arbitrary shader graphs. It uses a fixed
ray offset suited to unit-scale geometry. For lighting passes, PNG and preview share Reinhard
tone mapping and sRGB encoding.

With fixed sampling and `--preview`, the window updates every eight samples and continues until
you press **Esc** or close it. The title shows the accumulated samples per pixel.
With `--output` it saves one RGB PNG or EXR at the requested sample count and
continues refining the preview. Closing early skips the snapshot. Without
`--preview` the render stops at the requested count.

Press **D** to compare direct light with the full RGB render. In the guided scene, the panel
below the ceiling light blocks most direct paths. The room becomes visible
as light bounces off the ceiling and walls. Press **Esc** to close.

The sample count and maximum depth come from USD. Use `--spp` to override
the sample count. Current limits are 16,777,216 pixels, 1–4096 samples for
a finite render and 1–32 path bounces, counting both surface and medium scattering.

## Homogeneous fog

From `gpu/`, render the existing [fog room](../samples/fog.usda) with

```fish
cargo oxide run -- -i ../samples/fog.usda --sampler sobolBn --spp 256 --preview -o target/fog.exr
```

Author one transformed USD Cube with `primvars:crust:volume:type = "homogeneous"`.
The importer folds `densityScale` into RGB `sigmaS` and `sigmaA` per world unit.
Positive `anisotropy` scatters forward. The GPU samples free flights and
Henyey–Greenstein directions, combines light and phase sampling through MIS,
and applies analytic Beer–Lambert attenuation to shadow rays. Pure absorption
is deterministic. Splitting applies only at eligible diffuse surfaces.

Geometry AOVs see through fog. Paths whose first interaction is in the medium
contribute to beauty but neither first-surface diffuse nor specular passes.
Homogeneous emission, volume linking and procedural smoke remain unsupported. See the [fog validation report](reports/homogeneous-fog.md).

## OpenVDB smoke and fire

Render the two static Cornell fixtures from `gpu/`. Keep the VDBs beside
the USD files so that relative asset paths resolve.

```fish
cargo oxide run -- -i ../samples/vdb/cornellbox_smoke.usda --sampler sobolBn --spp 256 -o target/smoke.exr
cargo oxide run -- -i ../samples/vdb/cornellbox_explosion.usda --sampler sobolBn --spp 256 -o target/explosion.exr
```

Add `--preview` for continuous refinement. Only regenerating the fixtures
with `hython ../scripts/gen_vdb_fixtures.py` requires Houdini. The renderer
uses the Rust reader `OpenVDB-rs` and resolves USD field relationships and
grid names during import. A bare Volume with a density field defaults to
unit isotropic scattering. For a direct material binding, follow the
[explosion graph](../samples/vdb/cornellbox_explosion.usda). The supported
MaterialX subset multiplies constant scattering and absorption vectors by
the same density field and feeds an anisotropic VDF. The optional uniform
EDF uses blackbody colour times a flame field and scalar gain. Crust bakes
linear Rec.709 emission at voxel centers before filtering. The blackbody
conversion uses Crust's unit-luminance approximation (1,000–15,000 K).

CUDA samples trilinearly from occupied 8×8×8 bricks with a dense directory.
Path segments use weighted delta tracking, shadow rays use ratio tracking,
and emissive voxels contribute at tracking candidates. The default build chooses
global tracking, flat brick tracking or hierarchical empty-space skipping
during import. It uses global tracking for emissive volumes. Dense smoke
can benefit from brick bounds, especially when high-density regions are
widely separated. The OpenVDB log and the `vdb_tracker` profile field show
the selected tracker.

See the [selection report](reports/vdb-auto.md) for the heuristic and
measurements. To force a tracker at compile time, pass one of
`--features vdb-global`, `--features vdb-bricks` or
`--features vdb-hierarchy` before the argument separator. For example,

```fish
cargo oxide run --features vdb-global -- -i ../samples/vdb/cornellbox_smoke.usda --preview
```

Volume emission is discovered along paths and has no separate light sampler.

Use one static Volume, zero-background float grids sharing an affine
index transform, and a transform on the Volume. Independent field transforms,
animation, arbitrary MaterialX graphs, overlapping volumes, and mixing a
homogeneous box with a VDB are outside this subset. The packed grid must
fit in GPU memory and use fewer than 2^32 words.

## CUDA profiling

From `gpu/`, use `--profile` for terminal output. Use `--profile-json` to
also save the timings, device, arguments, camera sample count and buffer sizes.

```bash
cargo oxide run -- -i ../samples/rectlight.usda --spp 4 --split 4 --profile-json target/profile.json
```

- CUDA events measure elapsed time on the render stream. The report separates
  camera paths from split continuations. Calls count launches. One launch can
  process several samples or part of an image.
- Host times cover selected stages, including allocation during uploads and
  image encoding during output. MiB counts transferred data. Render buffer
  sizes describe explicit allocations and exclude driver memory and JIT code.
- End-to-end time includes scene loading, CUDA setup, any JIT compilation,
  rendering, readback and output. Preview reports when the window closes and
  includes time spent waiting for the user. Use headless runs for comparisons.
- Event recording adds overhead. The profiler waits at readbacks, after mipmap
  generation and every 256 pending launches. Run once to warm the driver cache,
  then repeat with the GPU idle. Check throughput separately with profiling off.

For an independent kernel timeline, run the built executable with Nsight Systems.
Choose a fresh output name for each capture.

```bash
/usr/local/cuda/bin/nsys profile --trace=cuda --sample=none --cpuctxsw=none \
  --output=target/crust-trace target/release/crust-gpu \
  -i ../samples/rectlight.usda --spp 4 --split 4
/usr/local/cuda/bin/nsys stats --report cuda_gpu_kern_sum target/crust-trace.nsys-rep
```

For occupancy and hardware counters use Nsight Compute where the driver allows
counter access. The built-in event profiler needs no counter permissions.

```bash
/usr/local/cuda/bin/ncu --set basic --kernel-name resume_constant --launch-count 1 \
  target/release/crust-gpu -i ../samples/cornellbox_guided.usda --spp 4 --split 4
```

Constant-material scenes with analytic lights use `render_constant` for camera
rays and `resume_constant` for queued split rays. The latter runs one path per
lane and skips camera setup. Both compile out MaterialX evaluation.

Opaque MaterialX scenes with analytic lights and at most four live graph
values use either `render_mtlx` or `render_mtlx_128` for both passes. The limit counts simultaneous
values after slot allocation, so a longer program can still qualify.
Cutouts, geometry lights and larger graphs use the general `render` kernel.
Check the transport kernel printed by `--profile` before selecting
an Nsight filter. Compare linear EXRs with a numerical tolerance because
different kernel builds can round floating-point operations differently.

### Automatic MaterialX kernel selection

For eligible scenes, `--mtlx-kernel auto` selects the launch bounds once before
the first frame. The original kernel uses 256 threads per block. The second
requests at least two resident blocks per multiprocessor. On the RTX 3070
these compiled to 255 and 128 registers per thread. Allocation can vary by GPU.
See the [texture and register benchmark](reports/materialx-registers.md).

On a cache miss the renderer warms both kernels, then times three pairs of
camera and optional continuation launches on the same distributed 2×2 tiles.
It chooses the two-block variant when the median time ratio is below 0.97.
Probes use separate result storage and never enter accumulation, adaptive
statistics or reported sample counts. Frames smaller than four pixels use
the original kernel. The profiler records the selected `transport_kernel`
and reports tuning separately as host time under `mtlx_tuning`.

Choices are stored under `$XDG_CACHE_HOME/crust/mtlx` or `~/.cache/crust/mtlx`.
The key includes the scene path and modification time, executable timestamp,
GPU model and ordinal, camera, transport settings and graph sizes. Changing
referenced layers or textures in place may leave the key unchanged. Use
`--mtlx-kernel retune` to refresh it. An unwritable cache only disables reuse.

Use `--mtlx-kernel default` or `--mtlx-kernel 128` to bypass tuning and its
cache for comparisons and Nsight captures. The switches only affect compact
MaterialX scenes. For example, from `gpu/` run

```fish
cargo oxide run -- -i ../samples/materialx_basic.usda --split 4 --profile --mtlx-kernel retune
cargo oxide run -- -i ../samples/materialx_basic.usda --split 4 --profile
```

### Register pressure sweep

Run from `gpu/` with the CUDA Toolkit installed. The default target is the
RTX 3070 (`sm_86`). After `cargo oxide test`, touch the binary source to make
Cargo regenerate release PTX even when the release executable is up to date.

```bash
touch src/main.rs
cargo oxide build --arch sm_86
python3 tools/bench_registers.py --kernel resume_constant --arch sm_86 --caps 192 128 96 80
python3 tools/bench_registers.py --kernel render_mtlx --arch sm_86 --caps 128 80 --occupancy
```

The script assembles the default kernel and temporary copies with a register
limit on the selected kernel (default `render`). It checks the allocated count
and prints a Markdown table.
Forced caps replace any minimum-block hint in the temporary PTX copy.
Stack bytes refer to the entry point. Spill bytes sum the static compiler
reports for the entry and its device functions. These counts do not measure
runtime traffic or predict elapsed time. The executable stays unchanged.
Benchmark a compiled candidate against the baseline and compare linear EXR
pixels before adopting a limit.

On Linux, `--occupancy` loads each temporary cubin on CUDA device 0 using
the NVIDIA driver. Use the device's native architecture. The extra columns
report the maximum resident blocks per SM and theoretical occupancy for
the compiled block size with zero dynamic shared memory. Use Nsight Compute
to measure achieved occupancy during rendering. Without this flag the
sweep stays offline.

## MaterialX and render passes

```bash
cargo oxide run -- -i ../samples/usdpreview_textured.usda --sampler sobolBn --split 8 --spp 256 --preview -o target/beauty.exr
cargo oxide run -- -i ../samples/materialx_dynamic.usda --aov albedo --preview
cargo oxide run -- -i ../samples/materialx_basic.usda --preview
cargo oxide run -- -i ../samples/materialx_basic.usda --aov normal --spp 8 -o normal.png
cargo oxide run -- -i ../samples/materialx_inline.usda --aov albedo --preview
```

The GPU importer prefers a bound MaterialX surface over the universal preview
surface. The [inline sample](../samples/materialx_inline.usda) should show a
mint sphere where the preview fallback would give red. The [external document
sample](../samples/materialx_basic.usda) exercises UV tiles, image textures,
normal maps, metal and lacquer.

The [USD preview sample](../samples/usdpreview_textured.usda) uses the same
GPU interpreter. Look for red and blue UDIM tiles, an EXR checker with a
roughness ramp, a mirrored metal mask (clearest in the specular pass), and
a normal map under clearcoat. The importer supports opaque `UsdPreviewSurface`
inputs connected through `UsdUVTexture` and `UsdPrimvarReader_float2`.
It reuses the USD loader's colour spaces, channel selection, scale and bias.
Preview cutouts, transmission, textured IOR, emission and black wrap remain
unsupported in this path.

The [dynamic sample](../samples/materialx_dynamic.mtlx) builds rings from
world position and blends turquoise toward orange using the incoming ray
and the surface normal. It has no UVs or image textures. Move the camera in
the USD file to see the tint change while the rings stay fixed on the panel.

Crust's Rust MaterialX compiler folds constants on the CPU. The [GPU importer](src/renderer/mtlx/compile.rs)
turns the optimized graph into instructions. The [CUDA interpreter](src/renderer/mtlx/program.rs)
runs at each hit, before sampling a closure. It supports position, normal,
view direction, UVs, image lookups, normal maps, unary and binary math,
dot products, mix, clamp, contrast, remap, invert, channel operations,
luminance, smoothstep and comparisons. Fully constant materials bypass the
interpreter. The render log reports instruction and tile counts.

The [slot allocator](src/renderer/mtlx/allocate.rs) combines identical
instructions, removes unused expressions, delays constant loads and reuses
a slot after its final read. Outputs remain live until shading consumes them.
There is no fixed 48-instruction or 48-value limit. The first 24 live values
use thread-local storage. Extra values use a private range of GPU scratch
memory. The renderer reuses workers across pixels to keep scratch within
64 MiB for ordinary graphs. These are interpreter slots. The CUDA compiler
controls physical registers.

Unsupported operations such as cell noise or height-to-normal
can use the [UV baker](src/renderer/mtlx/bake.rs) if independent of world-space
inputs. The importer logs this fallback and rejects incompatible dynamic graphs.
Only the fallback uses `--bake-size` (2–4096 texels per tile edge, default 128).
Its parameters share the available VRAM with native textures.

Supported combinations include mix, add, multiply and approximate dielectric
layers over diffuse or metal. Diffuse models include EON, Oren–Nayar and
Burley. GGX supports independent tangent and bitangent roughness.
A combined reflection/transmission dielectric is supported for closed glass.
Separate transmission-only lobes, thin walls,
thin films, surface-bound interior volumes, hair, sheen, subsurface and arbitrary
primvar inputs are outside this subset.

Choose one pass per run with `--aov`. Each can be previewed or saved as RGB PNG or EXR.

| Pass | Output |
|---|---|
| `beauty` (default), `direct` | Full render or direct lighting |
| `albedo` | Base colour without exposure, sRGB encoded for display only |
| `normal` | World-space shading normal remapped from [−1, 1] to [0, 1] |
| `uv` | Fractional MaterialX U and V in red and green |
| `diffuse`, `specular` | Lighting split by first scattering event, with glass in specular |

The last two passes exclude directly visible emitters and background.
Combine contributions in linear space before tone mapping. Adding the two
display PNGs will give an incorrect result. Mixed materials can need multiple
samples even for the diagnostic passes.

## Linear OpenEXR output

```bash
cargo oxide run -- -i ../samples/cornellbox_guided.usda --sampler sobolBn --split 4 --spp 256 -o target/beauty.exr
```

The suffix selects the format. EXR writes RGB as 32-bit floats with
lossless ZIP16 scanline compression. Lighting passes include the camera's
linear exposure scale in Rec.709. The EXR writer skips Reinhard tone mapping,
sRGB conversion and clipping. Diagnostic passes keep their existing values
without exposure, including the normal remap described above. The preview
keeps its display transform, even when saving EXR. Both formats divide by
each pixel's actual sample count. Each run writes only the requested file.

Use `--linear` in the benchmark tool to measure linear RGB RMSE with
`crust diff`. Build the CPU CLI once from the repository root with
`cargo build --release --bin crust` or put it on PATH. From `gpu/` with
a current GPU release binary, run

```bash
python3 tools/bench_adaptive.py ../samples/rectlight.usda --linear --spp 64 --runs 3
```

Use `--reference path/to/reference.exr` for an existing reference with
matching dimensions, exposure and pass. The timing includes file output.
The separate roulette sweep keeps its PNG metrics for resumable runs.

## MaterialX opacity and cutouts

```bash
cargo oxide run -- -i ../samples/materialx_cutout.usda --preview
cargo oxide run -- -i ../samples/materialx_cutout.usda --aov albedo --preview
```

The [sample](../samples/materialx_cutout.mtlx) has a glTF checker mask,
an OpenPBR sphere with 40% coverage and a rotated brushed conductor. Use
the albedo pass to see the holes without lighting noise. The center sphere
tests coverage independently on entry and exit, so about 36% of rays pass
straight through both surfaces (0.6 × 0.6).

The [visibility code](src/renderer/mtlx/opacity.rs) compiles a separate
MaterialX program containing only the operations needed for opacity.
Image inputs use the same mip filtering as shading. Opacity must fit the
native interpreter. Binary values accept or reject a hit deterministically.
Fractional values give the probability that a surface is present. A rejected
hit leaves direction, throughput and bounce budget unchanged. [BVH traversal](src/renderer/bvh/trace.rs)
checks opacity before shortening the ray interval. Rejected hits leave the
stack intact, including when a sphere's far side still needs testing. Shadow
rays stop at the first accepted surface. Opaque scenes skip opacity checks.
This controls visibility within an RGB render. PNG output remains RGB.

The [software micromap](src/renderer/mtlx/micromap.rs) packs 32×32
two-bit cells per eligible unit UV chart, shared across the surface's
triangles. It marks a cell transparent or opaque only when interval
evaluation proves that result across the cell. Supported patterns include
the checker mask and direct image lookups with their bilinear neighbours.
Fractional cells, coordinates outside [0,1), unsupported operations and
image footprints that may require mip filtering use the exact opacity program.
This optimization runs entirely in software and needs no OptiX headers.

## Anisotropic GGX

```bash
cargo oxide run -- -i ../samples/materialx_anisotropic.usda --preview
```

The [example](../samples/materialx_anisotropic.mtlx) shows a rotated gold
conductor, a blue diffuse base under a rough dielectric coat and solid
glass. The GPU uses the authored MaterialX tangent when available, otherwise
the UV tangent or a stable perpendicular. It projects the tangent against
the shading normal and applies the authored rotation. The two roughness
components are GGX alpha values. The shared [frame](src/renderer/ggx.rs)
uses the smaller axis for the [bounded reflection cap](https://yusuketokuyoshi.com/papers/2023/Bounded_VNDF_Sampling_for_Smith-GGX_Reflections.pdf#page=3)
and the full cap for combined reflection/transmission (`scatter_mode=RT`).
Neutral glTF coating F0 converts to a dielectric IOR.

Opaque anisotropic reflections use the existing Turquin correction with
a [directional albedo fit](tools/fit_anisotropic.py) that includes both axes
and the viewing azimuth. Equal axes retain the isotropic fit. Across 3,000
held-out cases the unit-reflector energy error was 0.43% RMS and 3.45%
maximum against numerical integration. These are sampled estimates.
The fit is for opaque reflection only. Rough glass retains single scattering.
Reproduce the coefficients from `gpu/` with NumPy installed using
`OPENBLAS_NUM_THREADS=1 python tools/fit_anisotropic.py` followed by
`cargo fmt`.

## GPU texture filtering

Compare the [receding checkerboard](../samples/materialx_filter.usda) at one
sample per pixel. The MaterialX graph scales the mesh UVs by 320 and 192.
Look for stable colour near the horizon and distinct checks in the foreground.

```bash
cargo oxide run -- -i ../samples/materialx_filter.usda --aov albedo --spp 1 -o filtered.png
CRUST_TEX_MIP=0 cargo oxide run -- -i ../samples/materialx_filter.usda --aov albedo --spp 1 -o bilinear.png
```

For production MaterialX textures, use **tiled, mipmapped OpenEXR or
`.tx`**. Reference the file directly, for example `base.tx` or
`base.<UDIM>.tx`. With the default `CRUST_TEX_STREAM=1`, Crust identifies
TIFF and OpenEXR containers by their file signatures and reads each
compatible UDIM pyramid in batches. The GPU uses the authored levels, so
the file's reduction filter affects the result. Set the image colour space
to match the stored data. Use raw for masks and normals.

The streaming cache stores 8-bit TIFF samples as bytes. Wider TIFF samples
and OpenEXR samples pass through half precision. Compatible raw byte
pyramids use RGBA8 on the GPU and compatible half pyramids use RGBA16F.
Gamut conversion and incompatible mip chains keep RGBA32F storage.
For full FLOAT input precision, use an `.exr` with `CRUST_TEX_STREAM=0`
to preload level zero and let CUDA generate the mipmaps. Keep streaming
enabled for `.tx`.

The GPU importer reads optional `oiio:SHA-1` and `oiio:ConstantColor`
from TIFF ImageDescription or OpenEXR attributes. Matching hashes group
candidate tiles. Before sharing storage, Crust compares working-space
RGBA values across every level that will be uploaded. It checks constant
tags the same way and stores one decoded float texel per distinct verified
constant. Each UDIM retains its own number. Files without these tags still
load normally. Verification can add CPU reads. The JSON profile records
that time as `texture_metadata_check`.

Compatible greyscale (Y) and greyscale with alpha (YA) pyramids use one
or two channels at 8-bit or half precision. The sampler replicates Y to
RGB and preserves alpha. Inputs needing a gamut transform or a regenerated
mip chain retain the existing full-colour path.

The GPU layout halves each axis, rounding up to the next integer and stopping
at 1×1. Incomplete chains, incompatible dimensions and inputs requiring a
transfer curve fall back to CUDA mip generation. `CRUST_TEX_MIP=0` skips
all lower levels. In the JSON profile, `texture_base_read` and
`texture_mip_read` time the CPU reads and conversion into upload buffers.
The `mipmap` kernel measures only GPU-generated reductions.

Large preloaded power-of-two tiles (at least 16,384 texels) with supported byte or
float layouts upload in row batches. CUDA packs byte images into RGBA8
with a 256-entry RGB transfer table per tile. The sampler decodes each
neighbour before filtering in linear float. Preloaded float images and
CUDA-generated mip levels retain RGBA32F precision.
Other layouts, including byte maps needing a gamut matrix, use CPU sampling.
Filtered CPU bakes build their CPU mipmaps on first use. See the
[texture import measurements](reports/texture-import.md).

For tiles without usable embedded levels, a [CUDA kernel](src/renderer/mtlx/filter.rs)
builds a linear RGBA mip pyramid down to 1×1. Each generated level
uses area-weighted box filtering, including odd and single-pixel axes.
The GPU importer preserves native texture sizes by default. To limit the
preloaded tile edge for a render, set `CRUST_TEX_MAX` explicitly. For example,
`env CRUST_TEX_MAX=2048 cargo oxide run -- -i scene.usda` limits tiles to 2K.
The CPU renderer retains its own default.

After allocating geometry and path queues, Crust checks free memory on the
current CUDA device. It reserves the accumulation buffer and tile lists,
then leaves 2% of the remainder for the driver and desktop. The MaterialX
budget covers texture data, mipmaps, upload scratch space, tile descriptors
and baked parameters.
Five 4096×4096 tiles with mipmaps need about 1.67 GiB at RGBA32F,
747 MiB for preloaded byte images with generated float mips, or 427 MiB
for raw RGBA8 pyramids. If the scene
exceeds the budget, the error shows required and available memory. Lower
`CRUST_TEX_MAX` for images or `--bake-size` for the UV fallback. Preloaded textures
must also fit in host RAM during import. The complete atlas remains resident
in VRAM during rendering. On-demand GPU streaming is [deferred](#offline-rendering-priorities).

A ray cone grows from the camera pixel and widens with surface roughness
and diffuse bounces. The renderer projects it onto triangle or sphere UVs.
Magnification uses level-zero bilinear filtering. Minification blends
adjacent mip levels and takes up to eight samples along elongated footprints.
Periodic images wrap across seams. UDIM tiles filter independently.

Both `CRUST_TEX_MIP=0` and `CRUST_RAY_CONES=0` select level-zero bilinear
filtering. The footprint includes image tiling and connected UV scaling
and translation by constants. More complex coordinate graphs use the
underlying chart footprint. The filter applies to native MaterialX images.
Procedural nodes, fallback parameter grids and environment lighting retain
their own sampling paths.

## Constant GPU materials

[Material conversion and sampling](src/renderer/material.rs) handles four
surface types. The USD importer resolves clearcoat over matte to a dielectric
interface. The [path tracer](src/renderer/transport.rs) handles visibility,
emitter hits, direct lighting and path continuation.

| Surface | OpenPBR inputs | Sampling |
|---|---|---|
| Matte | `baseMetalness=0`, `specularWeight=0` | Lambert or EON |
| Metal | `baseMetalness=1`, `specularWeight=1` | F82 mirror or rough GGX |
| Opaque dielectric | `baseMetalness=0`, `specularWeight=1` | Fresnel reflection or diffuse base |
| Glass | Dielectric with `transmissionWeight=1` | Fresnel reflection or transmission |

After BVH construction, identical material records share a GPU table entry.
A 32-bit index per primitive preserves the BVH's hit order. MaterialX also stores per-primitive UV data, closure nodes, instructions, image tiles and parameters.
Scenes with all unique materials pay for the extra index without saving space.

## Multiple lights and dome portals

The [three-light example](../samples/materialx_light_tree.usda) adds a warm
panel and a cool sphere to the ceiling light in the anisotropic scene.

```sh
cargo oxide run -- -i ../samples/materialx_light_tree.usda --preview
```

The [static scene snapshot](../crates/crust-core/src/scene/snapshot.rs) stores
analytic lights in `area_lights` and the optional dome in `background`.
The GPU adapter adds emissive MaterialX geometry to the finite light list.
With two or more area lights, the GPU adapter uses the existing
[CPU light tree builder](../crates/crust-core/src/light/tree.rs) and uploads
a flat array of bounds, flux, orientation cones and child indices. The
[GPU walk](src/renderer/lights.rs) selects one light per receiving side.
When a BSDF ray hits a light, its leaf index identifies each branch to
replay from the original receiver. Both paths use the same product of
branch probabilities. Subtree end indices let visibility rays skip missed
bounds without a stack. Other emitters can block the selected source.

### Emissive MaterialX meshes and spheres

```sh
cargo oxide run -- -i ../samples/materialx_emission.usda --preview
```

The [scene](../samples/materialx_emission.usda) has no analytic lights or
dome. Its [MaterialX graph](../samples/materialx_emission.mtlx) pairs a
warm panel using only a uniform EDF with a glossy sphere whose emission
varies with world position. An EDF describes emitted radiance. A surface
can also have a BSDF that reflects or transmits incoming light.

The [emission evaluator](src/renderer/mtlx/emission.rs) sums weighted EDF
terms, including RGB weights and generalized Schlick falloff. It folds
constant emission on the host. Varying emission requires a supported
native MaterialX graph and uses the same texture filtering and opacity
rules as other surfaces. Volume emission is unsupported.

Each emissive triangle or sphere gets a light-tree leaf. The GPU samples
triangles uniformly by area and spheres by solid angle. Geometry emits on
both sides and remains in the geometry BVH for visibility and shading.
The renderer adds emitted light before continuing through the BSDF, even
when a ray reaches an emitter at the last allowed bounce. The direct AOV
includes emission visible to the camera or reached after one scatter.

For varying EDFs the tree uses four probes per material as a brightness
estimate, with a nonzero fallback for dark probes. Spatial patterns can
make this estimate inaccurate. It affects how often a light is chosen.
Both MIS paths evaluate the actual radiance at the sampled position.

### USD portals and HDRI importance sampling

The [Cornell portal example](../samples/cornellbox_portal.usda) links the
sky to the open front of the room. Run it without extra flags.

```sh
cargo oxide run -- -i ../samples/cornellbox_portal.usda --preview
```

Author the [USD dome relationship](https://openusd.org/release/api/class_usd_lux_dome_light.html)
as `rel portals = [</scene/Opening/Window>]`. Each linked [PortalLight](https://openusd.org/release/api/class_usd_lux_portal_light.html)
defines a rectangle centred in its local XY plane. The snapshot reads
`inputs:width` and `inputs:height` (both default to one) and applies the
composed world transform, including parent transforms. Unlinked portals
do not guide sampling. The static importer rejects animated attributes
and connected dimensions. The renderer supports one dome.

To add a portal without editing the USD file, pass its world-space corner
and two edge vectors. Repeated flags add windows alongside any authored ones.
The following command gives the same opening on the original Cornell scene.

```sh
cargo oxide run -- -i ../samples/cornellbox.usda --portal -2,0,2,4,0,0,0,4,0 --preview
```

Portals are invisible, two-sided sampling guides. They add no emission and
cannot cut through geometry. Shadow rays must reach the sky beyond the window.
The GPU sums the probability densities of all overlapping windows, so the
cost of evaluating the portal density grows linearly with their count.

For a textured dome, the [environment sampler](src/renderer/environment.rs)
builds a Walker–Vose alias table once on the CPU and uploads eight bytes per
texel. Each texel gets probability proportional to tinted linear Rec.709
luminance times its solid angle. The GPU picks a texel in constant time
and samples uniformly in azimuth and cosine of polar angle inside it.
Black maps and single-texel skies skip the table.

When both proposals are available, the mixture adapts to the apparent size
of the portals at the shading point. Small openings favour portal sampling.
As the projected openings grow, the probability of sampling the HDRI
increases from 20% toward 80%. If all portals lie behind the receiving
side, the HDRI gets the entire probability. The portal branch selects a
window uniformly. This geometric heuristic does not track sample variance.
Both explicit samples and escaping BSDF rays use the full mixture density
in MIS. With only one proposal it receives the entire sampling probability.
`--sampling bsdf` bypasses both and skips the table upload.

## Direct lighting and multiple importance sampling

Compare the same MaterialX scene at equal sample counts. Add `--preview`
to any command for continuous accumulation.

```sh
cargo oxide run -- -i ../samples/materialx_anisotropic.usda --sampling mis   --spp 16 -o target/mis.png
cargo oxide run -- -i ../samples/materialx_anisotropic.usda --sampling light --spp 16 -o target/light.png
cargo oxide run -- -i ../samples/materialx_anisotropic.usda --sampling bsdf  --spp 16 -o target/bsdf.png
```

[Transport](src/renderer/transport.rs) defaults to `mis`. After selecting a
material lobe, the GPU selects and samples an area light when available and continues the BSDF path.
Both use the same conditional lobe and compare densities per steradian.
The power heuristic uses `(n p)² / ((n p)² + (m q)²)` when both techniques
can reach the emitter. Here `n` and `m` count samples from each technique. The light density includes the probability of choosing that emitter.
Rectangles use area converted to solid angle and spheres use a uniform cone.
Rough glass includes Fresnel branch probabilities and the transmission Jacobian.

**EON sampling requirement.** Keep the [Section 4, Listing 4 mixture](https://jcgt.org/published/0014/01/06/paper.pdf)
of clipped linearly transformed cosine (CLTC) and uniform hemisphere sampling
for rough EON. CLTC alone misses some directions where EON reflects light.
Both ordinary and split rays must use the full mixture density for throughput
and for the BSDF PDF in light MIS. This internal mixture stays active even
with `--sampling bsdf`. PCG, Sobol and blue-noise Sobol supply the two input
numbers to [the same direction sampler](src/renderer/eon.rs). At zero
roughness the distribution reduces to cosine sampling.

`light` uses explicit samples for direct area and environment lighting while continuing BSDF
paths for indirect illumination. `bsdf` skips explicit light samples.
Camera rays, delta events and directions with zero competing light density keep full weight.
The direct AOV includes both weighted contributions at the first bounce.

## Sample sequences

```bash
cargo oxide run -- -i ../samples/cornellbox_guided.usda --sampler sobolBn --split 4 --preview
```

`--sampler` controls sample placement. `--sampling` still selects the light,
BSDF or MIS estimator. The GPU follows USD `crust:sampler` and `crust:frame`.
An explicit CLI sampler overrides USD, including unsupported lattice and PMJ
settings.

| Sampler | Behaviour |
|---|---|
| `sobol` | Default when USD omits the sampler. Owen-scrambled Sobol with a separate scramble per pixel. |
| `sobolBn` | Uses OpenQMC's 256×256 blue-noise ranking and scrambling tables to distribute error across pixels. |
| `pcg` | Sequential random draws, matching the original GPU sequence at frame zero. |

[CUDA sequence generation](src/renderer/sampler.rs) uses the same OpenQMC
crate as the CPU renderer. The host uploads 2 KiB of direction data for
Sobol and an additional 512 KiB for blue noise. The GPU computes pairs
on demand for subpixel positions, area light positions, sky texel jitter,
portal positions, diffuse scattering and GGX facet directions. Each bounce
and split continuation gets distinct domains. Adaptive compaction preserves
the original pixel ID. Every 65,536 samples a new pattern starts.

Discrete choices such as opacity, lobe selection, Fresnel branching and
HDRI alias selection still use PCG. The two renderers can use different
dimensions for transport. Blue noise changes the spatial distribution of
error and may help at low sample counts. It does not filter the image.

## Russian roulette

[Russian roulette](src/renderer/roulette.rs) defaults to off when USD
`crust:maxDepth` is 8 or less. At 9 or more, throughput roulette starts
after eight scattering events. An explicit `--rr` overrides the automatic
mode. Setting `--rr-depth` alone selects throughput roulette at the requested
depth (1–32), even for short paths. The USD maximum depth still
caps every path. Roulette preserves the expected contribution of the
depth-limited estimator by dividing surviving weights by their probability.
Individual renders can be noisier.

```bash
cargo oxide run -- -i ../samples/cornellbox_guided.usda --sampler sobolBn --split 4 --preview
cargo oxide run -- -i ../samples/cornellbox_guided.usda --rr off --spp 256 -o target/off.png
cargo oxide run -- -i ../samples/cornellbox_guided.usda --rr variance --rr-depth 4 --adaptive --preview
```

- `--rr throughput` uses the largest RGB component of the path weight.
  Paths at or above 1/8 survive. Below that, survival is eight times the
  corrected weight with a 5% floor. This conservative rule limits added noise.
- `--rr variance` also uses the previous complete camera samples. After
  eight samples, the ratio of summed channel variances to squared mean RGB
  length can raise the survival probability by up to a factor of two, capped
  at one. This uses the same Welford buffers as adaptive sampling. Without
  `--adaptive` it still tracks history but never retires tiles.
- `--rr off` disables the survival test. Other material and depth limits
  still apply.

The survival decision compensates for refraction and branch averaging.
Each split ray gets a separate draw. The current hit's explicit lighting
is already accumulated before testing the next ray. No firefly clamping
is applied. The EON mixture and light MIS densities stay unchanged.

### Full roulette sweep

From `gpu/`, run the [issue #7](https://github.com/NicTanghe/Crust/issues/7)
Cornell batch with Python 3.10+, FFmpeg and CUDA Oxide available.

```bash
python3 tools/bench_roulette.py
```

The script builds the renderer, then compares off, throughput and variance
at maximum depths 8, 9, 10, 11, 12, 16, 24 and 32 with roulette start depths
3, 5, 6, 8 and 10. Defaults are 128×128, 256 SPP, four split rays and five
timed runs per setting after warmup. Override with `--size`, `--spp`,
`--split` and `--runs`. Each maximum depth gets its own 4096-SPP reference
using PCG on frame 17 of the static fixture with roulette off.

The terminal and Markdown tables highlight the lowest median time and
lowest display RGB error separately. Each run creates a new directory under
`target/rr-sweep-*/` with scene copies, PNGs, `runs.csv` and `report.md`.
The CSV updates after each timed render and the report after each complete
combination. To resume, substitute the directory printed by your run below.

```bash
python3 tools/bench_roulette.py --resume target/rr-sweep-XXXXXXXX --dry-run
python3 tools/bench_roulette.py --resume target/rr-sweep-XXXXXXXX
```

Resume recovers the dimensions, SPP, split and run count from the report,
skips timings already in the CSV and reuses valid reference PNGs. Keep the
same release executable and scene for comparable results. Older sweeps only
saved complete combinations, so an interrupted combination restarts.
The script leaves renderer defaults unchanged.

## Adaptive sampling

```bash
cargo oxide run -- -i ../samples/rectlight.usda --adaptive --spp 64 -o rectlight.png
cargo oxide run -- -i ../samples/cornellbox_guided.usda --min-spp 32 --threshold 0.05 --split 4 --preview
```

Fixed sampling remains the default. `--adaptive` reads `crust:minSamplesPerPixel`
and `crust:varianceThreshold` from USD. Either CLI override enables adaptive
sampling. Use a minimum of at least two samples. A threshold of zero disables
early stopping. The headless sample cap takes precedence over the minimum.

Each warp votes on eight independent 2×2 tiles. The GPU tracks both
luminance and RGB variation using [Welford’s algorithm](src/renderer/adaptive.rs).
The RGB check compares the combined channel standard error with the length
of the mean RGB vector. One camera sample includes all its split branches.

At the minimum and after each subsequent batch of up to eight samples,
each valid pixel must meet both error targets. An additional spatial check
compares two sample groups between horizontal and vertical neighbours
inside the tile. Each pair sends one sample to each group in a shuffled
order so Sobol stratification does not separate the groups systematically. This helps detect grain without treating a
stable colour edge as noise. A failed check resets the tile. Retirement
requires passing again at least eight samples after the first success.

The preview and saved image use the actual sample count for each tile. A live
preview can continue past the requested snapshot. If all tiles converge first,
the renderer saves the snapshot early and keeps the window open without
tracing more rays. Toggling direct lighting in a beauty preview keeps the
beauty sampling decisions.

Rare bright paths can still go unseen. Raise the minimum for those scenes.
A 0.05 threshold targets 5% relative standard error and can leave visible
grain. Adaptive mode adds 56 bytes of GPU statistics per pixel, a bounded
sample buffer and extra launches. On uniformly noisy scenes or with a
strict threshold, fixed sampling can be faster.

### Timing adaptive sampling

Run from `gpu/` with a current release executable and FFmpeg on PATH.
The following makes a smaller copy of the Cornell scene for a quick test.

```bash
sed 's/(512, 512)/(128, 128)/' ../samples/cornellbox_guided.usda > target/grain-check.usda
python3 tools/bench_adaptive.py target/grain-check.usda --spp 512 --split 4
python3 tools/bench_adaptive.py ../samples/cornellbox_guided.usda --spp 64 --min-spp 8 --threshold 0.01 --split 4 --timing-only
```

Use `--roulette` to compare off, throughput and variance with blue-noise
Sobol at fixed SPP. The automatic reference for this comparison uses
roulette off. Use `--rr-depth` to vary the first eligible bounce.
To measure where the extra work of roulette pays off, compare a short
path limit with a deeper copy of the same static fixture.

```bash
sed 's/crust:maxDepth = 8/crust:maxDepth = 24/' target/grain-check.usda > target/grain-deep.usda
for scene in target/grain-check.usda target/grain-deep.usda; do
    python3 tools/bench_adaptive.py "$scene" --roulette --split 4 --spp 256
done
```


Use `--samplers` to benchmark PCG, Sobol and blue-noise Sobol at fixed
SPP instead. Use `--reference path/to/image.png` to reuse a reference PNG
with the same dimensions, camera and scene. A different `crust:frame` on
a static scene avoids sharing the same initial samples.

Optionally add `--previous path/to/older-binary` to include another adaptive
implementation. The script warms each mode, rotates the order across three
runs and reports median elapsed time including startup and PNG output.
RGB root mean square error uses 8-bit display values against a fixed
4096-sample render. The reference shares the initial random samples and
still contains noise, so this is a comparison metric, not ground truth.

## Indirect ray splitting

```sh
cargo oxide run -- -i ../samples/cornellbox_guided.usda --split 4 --preview
```

`--split 1` is the default. Values 2–8 split the first diffuse event if
it occurs at either of the first two surface hits. A reflection or refraction
can precede that event. Later bounces continue with one ray per branch.
The sample count in the window and `--spp` always refer to camera samples.
Albedo, normal and UV passes skip splitting.

Each camera path shares its prefix and explicit light samples. A random
Cranley–Patterson rotation shifts a stratified set of direction samples.
The GPU reuses the diffuse sampler, including the EON CLTC mixture, and
gives each branch its own random stream for later scattering. With four
branches, each carries one quarter of the sampled throughput. MIS compares
four times the BSDF density with the light density at that vertex only.

The [continuation queue](src/renderer/split.rs) uses a structure of arrays.
Each of the 17 scalar fields occupies one contiguous plane in a single
allocation. Within a plane, neighboring lanes access neighboring pixels
of the same branch. The layout costs 68 bytes per queued ray. A zero depth
marks an unused slot, so clearing the queue only writes the depth plane.

CUDA launches on one stream produce rays, trace each continuation and sum
the results in a fixed order. The queue and result buffers use at most
64 MiB combined. Larger images run in tiles. A single-ray render allocates
no queue storage. The constant-material camera kernel requests two blocks
per multiprocessor to keep the queue writes from increasing register pressure
on unsplit paths.

Splitting can reduce indirect noise at a fixed camera sample count.
It also costs extra work and does not add camera samples at silhouettes.
For a time budget, compare against raising `--spp` on your scene.

## Mirror reflections

[The mirror example](../samples/cornellbox_mirror.usda) layers edits over
the existing guided Cornell scene. Its large sphere is a perfect mirror
and its small sphere stays diffuse. On a `crust:openpbr` shader set
`inputs:baseMetalness = 1`, `inputs:specularWeight = 1` and
`inputs:specularRoughness = 0`. Base colour times base weight sets the
normal-incidence RGB reflectance. OpenPBR F82-tint approaches white at grazing angles.

At a mirror the renderer follows one reflected direction. A light hit on
that path contributes its emission, including when the mirror used the
last surface bounce. Smooth reflections retain full weight because a light sample cannot reproduce a delta event.
Direct view includes the light seen in a single reflection.

## Rough metals

```sh
cargo oxide run -- -i ../samples/cornellbox_roughness.usda --preview
cargo oxide run -- -i ../samples/cornellbox_roughness.usda --vndf cap --preview
```

The spheres use OpenPBR specular roughness 0, 0.35 and 0.8 from left to right.
Zero keeps the mirror path. Positive values use GGX alpha = roughness².
The [sampler](src/renderer/ggx.rs) uses [bounded VNDF](https://gpuopen.com/download/Bounded_VNDF_Sampling_for_the_Smith-GGX_BRDF.pdf)
for rough opaque reflections by default. The optional `--vndf cap` selects
[full spherical caps](https://arxiv.org/abs/2306.05044) for comparison.
Both sample the same height-correlated Smith–GGX reflection lobe.
Both samplers compete with explicit area-light samples under MIS.

Rough glass paths sample the full cap before choosing reflection or
transmission. Backfacing mapped normals fall back to the geometric normal.
This approximation can affect grazing angles.

## Multiple-scattering compensation

```sh
cargo oxide run -- -i ../samples/cornellbox_compensation.usda --preview
```

The left sphere is rough diffuse, the center is metal and the right is an
opaque dielectric. All active roughness values are one.

- Set `inputs:baseDiffuseRoughness` to a value in (0, 1] for [EON](src/renderer/eon.rs).
  Zero retains Lambertian shading. The GPU uses the exact Fujii directional
  integral and the [authors' CLTC and uniform mixture](https://github.com/portsmouth/EON-diffuse)
  for indirect paths. Direct lighting evaluates the same BRDF.
- For opaque metals, dielectric specular and clearcoat, [Turquin scaling](src/renderer/compensation.rs)
  multiplies each Fresnel channel by `1 + F * (1-E)/E`. Here E is the
  directional albedo for unit reflectance. The correction reuses the sampled
  GGX direction. It is approximate and view-dependent, so strict reciprocity
  is lost. Glass retains single scattering for both reflection and refraction.
- The [offline fit](tools/fit_ggx.py) adapts the [Sforza and Pellacini approach](https://github.com/dsforza96/energy-preservation)
  to height-correlated Smith masking. It fits the missing-to-retained energy
  ratio with a degree-four rational function of roughness and a transformed
  view cosine. The renderer uses 29 coefficients, with no texture lookup.
  On the script's 40 by 40 validation grid the maximum absolute error in
  compensated white reflectance was 0.00293 or less. This is a sampled
  estimate for the white GGX lobe, not an error bound on complete materials.

## Fresnel reflection

```sh
cargo oxide run -- -i ../samples/cornellbox_fresnel.usda --preview
```

All three spheres have the same blue base. The left sphere is matte.
The middle and right spheres have a dielectric interface with IOR 1.5
and roughness 0 and 0.4 respectively. Use `inputs:baseMetalness = 0`,
`inputs:specularWeight = 1` and `inputs:specularIor = 1.5` for this interface.

The [Fresnel functions](src/renderer/fresnel.rs) use the angle to the sampled
facet for GGX reflection. Dielectrics use exact unpolarized Fresnel from air.
For a diffuse base under rough GGX, both entry and exit use the fraction
of energy left after integrating reflection over the microfacets. Applying
smooth-interface Fresnel here darkened the silhouettes of rough objects.
The [offline fit](tools/fit_dielectric.py) approximates that directional
reflectance without a texture lookup. It covers isotropic GGX with IOR
1.05–2.5. Anisotropic layers use the larger alpha for this approximation.
Smooth interfaces keep exact Fresnel. Each bounce samples one lobe with
probability correction. Fractional metalness, fractional specular weight
and internal scattering between layers are unsupported.

### Metal, glass and clearcoat

```sh
cargo oxide run -- -i ../samples/cornellbox_interfaces.usda --preview
```

The left metal uses the [OpenPBR F82-tint model](https://blog.selfshadow.com/publications/s2025-shading-course/openpbr/s2025_pbs_openpbr_notes_v1.3.pdf#page=37).
The host precomputes the RGB correction coefficient from base reflectance and
`inputs:specularColor`. The GPU evaluates the correction at the sampled facet.
At cosine 1/7 the tint multiplies the Schlick value. A white tint recovers
ordinary Schlick, so author a nonwhite tint when a grazing dip is desired.

The center sphere uses `inputs:transmissionWeight = 1` on a dielectric with
`inputs:specularIor = 1.5`. For water use 1.333. The [glass implementation](src/renderer/ggx.rs)
uses [radiance-mode refraction](https://www.pbr-book.org/4ed/Reflection_Models/Dielectric_BSDF),
including total internal reflection. Use closed surfaces with outward normals
in air. Nested media, absorption and dispersion are unsupported. Direct shadow
rays still treat glass as a blocker. Refracted illumination relies on sampled
paths and can be noisy.

The right sphere uses a single untinted clearcoat over a matte base.
Set `inputs:specularWeight = 0`, `inputs:coatWeight = 1`, `inputs:coatIor = 1.6`
and `inputs:coatRoughness = 0.15`. The coat uses the same exact dielectric
interface and approximate diffuse attenuation as the opaque dielectric.
Additional stacked lobes and partial coating are unsupported.

## BVH construction and traversal

The [Rust builder](src/renderer/bvh/build.rs) runs once per scene load on the
CPU. It builds a binary tree with 12-bin SAH splits and one primitive per leaf.
It then converts the tree into the seven-way layout from
[Haydel et al., HPG 2026](https://doi.org/10.1145/3820018), sections 3 and 4.
The GPU renderer has a separate builder because the CPU renderer builds
SIMD packet leaves and can duplicate primitive references during spatial splits.

| CLI option | Construction |
| --- | --- |
| `--bvh msah` (default) | Dynamic programming with memory costs, then internal and leaf merging |
| `--bvh greedy` | Pack leaves bottom up, expand the largest child first, merge internal nodes |
| `--bvh unmerged` | Same dynamic programming as `msah`, without either merge pass |

The [block layout](src/renderer/bvh.rs) uses 64-byte nodes with quantized
boxes and 128-byte leaves holding up to eight triangles sharing up to nine
vertices. Each of the three triangle corners has one 32-bit word containing
eight four-bit vertex indices. The traversal loop uses the same shift for
all three corners of a triangle and reuses the words across the leaf.
Crust stores an analytic sphere in its own leaf. Albedo is stored
separately. The reported byte count covers nodes and primitive blocks only.

The [CUDA traversal](src/renderer/bvh/trace.rs) tests each original box
in a merged group and queues the shared destination once at the nearest
entry distance. The per-ray stack holds 64 pending destinations. An overflow
falls back to scanning all primitive blocks for that ray. This is software
traversal in Rust CUDA. The paper evaluates custom hardware in a simulator.

```bash
cargo oxide run -- -i ../samples/cornellbox.usda --bvh msah --preview
cargo oxide run -- -i ../samples/cornellbox.usda --bvh greedy --spp 8 -o greedy.png
```

## Gradient and ray interval checks

```bash
cargo oxide run
```

Add `-- --preview` to see the gradient. For the USD ray interval demo, run

```bash
cargo oxide run -- --intervals --preview
```

The camera looks down −Z from the origin. Keys 1–4 select precomputed GPU
renders of [three overlapping triangles](scenes/intervals.usda). Press **N** to toggle
between USD colours and world-space geometric normals. The front two triangles
are tilted, while the rear triangle faces straight towards the camera. The
GPU computes the normal from vertex winding. The preview maps X, Y and Z
from [−1, 1] to [0, 1] as red, green and blue. Press Esc to close. Omit `--preview` to print the centre hits without opening a window.

| Key | Accepted ray distance | Centre pixel |
| --- | --- | --- |
| 1 | 0 ≤ t < 12 | Red at 2 |
| 2 | 3 ≤ t < 7 | Green at 5 |
| 3 | 7 ≤ t < 12 | Blue at 8 |
| 4 | 3 ≤ t < 4 | Background |

The host reads only the fixture's world-space mesh and uniform face colours
using OpenUSD. The GPU generates a normalized ray per pixel and finds the
closest accepted triangle. The host maps face IDs to display colours.
The full Crust scene importer, authored cameras and shading are outside this demo.

Run `cargo oxide test` for the renderer and kernel tests. The BVH tests compare
closest hits and shadow visibility on the CPU and GPU with a linear search
over 2,000 deterministic rays for each builder.
