# gpu

Experimental cuda-oxide renderer for Crust.

## Rendering roadmap

Complete and validate the RGB renderer end to end, from USD import through
light transport to image output, before starting any spectral rendering work.
Use RGB directly for materials and lighting. Defer spectral abstractions and
mode selection until the RGB renderer is working.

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
normals, analytic spheres, opaque diffuse and isotropic metal materials, one light
(round SphereLight, RectLight or DomeLight), a perspective pinhole camera and linear Rec.709.
The GPU traverses the same bounding volume hierarchy for camera, bounce and
shadow rays. Shadow rays stop at the first blocker before the sampled light.
The standard Cornell scene uses a lat-long EXR dome. The renderer samples
the sky when a camera ray or scattered ray escapes the room.
It does not importance sample bright spots in environment maps.
The renderer does not implement CPU path guiding, adaptive sampling, motion
blur, material textures, volumes, AOVs or arbitrary shader graphs. It uses a fixed
ray offset suited to unit-scale geometry. PNG and preview share Reinhard
tone mapping and sRGB encoding.

With `--preview`, the window updates every eight samples and continues until
you press **Esc** or close it. The title shows the accumulated samples per pixel.
With `--output` it saves one RGB PNG at the requested sample count and
continues refining the preview. Closing early skips the snapshot. Without
`--preview` the render stops at the requested count.

Press **D** to compare direct light with the full RGB render. In the guided scene, the panel
below the ceiling light blocks most direct paths. The room becomes visible
as light bounces off the ceiling and walls. Press **Esc** to close.

The sample count and maximum depth come from USD. Use `--spp` to override
the sample count. Current limits are 16,777,216 pixels, 1–4096 samples for
a finite render and 1–32 surface bounces.

## Mirror reflections

[The mirror example](../samples/cornellbox_mirror.usda) layers edits over
the existing guided Cornell scene. Its large sphere is a perfect mirror
and its small sphere stays diffuse. On a `crust:openpbr` shader set
`inputs:baseMetalness = 1`, `inputs:specularWeight = 1` and
`inputs:specularRoughness = 0`. Base colour times base weight tints the
reflection. This is an idealized metal with constant reflectance. Mixed materials, Fresnel and transmission are unsupported.

At a mirror the renderer follows one reflected direction. A light hit on
that path contributes its emission, including when the mirror used the
last surface bounce. Diffuse events keep their existing area-light sampling.
Direct view includes the light seen in a single reflection.

## Rough metals

```sh
cargo oxide run -- -i ../samples/cornellbox_roughness.usda --preview
cargo oxide run -- -i ../samples/cornellbox_roughness.usda --vndf cap --preview
```

The spheres use OpenPBR specular roughness 0, 0.35 and 0.8 from left to right.
Zero keeps the mirror path. Positive values use GGX alpha = roughness².
The [sampler](src/renderer/ggx.rs) uses [bounded VNDF](https://gpuopen.com/download/Bounded_VNDF_Sampling_for_the_Smith-GGX_BRDF.pdf)
for opaque metal reflections by default. The optional `--vndf cap` selects
[full spherical caps](https://arxiv.org/abs/2306.05044) for comparison.
Both target the same height-correlated, single-scattering Smith–GGX model.
Metal paths sample the BRDF alone, so small emitters can remain noisy.
Multiple scattering and energy compensation are pending.

Future glass paths must sample the full cap before choosing reflection or
transmission. Current normals are geometric. Revisit [backfacing shading
normals](https://gpuopen.com/download/Unbiased_VNDF_Sampling_for_Backfacing_Shading_Normals.pdf)
when adding normal maps.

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
vertices. Crust stores an analytic sphere in its own leaf. Albedo is stored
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
