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

## Cornell example

From `gpu/`, run the CPU renderer's [guided Cornell scene](../samples/cornellbox_guided.usda).

```bash
cargo oxide run -- --example cornell --preview
cargo oxide run -- --example cornell --spp 1024 --output cornell.png
```

With `--preview`, the window updates every eight samples and continues until
you press **Esc** or close it. The title shows the accumulated samples per pixel.
With `--output` it saves one diffuse PNG at the requested sample count and
continues refining the preview. Closing early skips the snapshot. Without
`--preview` the render stops at the requested count.

Press **D** to compare direct light with the full diffuse render. The panel
below the ceiling light blocks most direct paths. The room becomes visible
as light bounces off the ceiling and walls. Press **Esc** to close.

The [sample adapter](src/examples/scene.rs) reads the named quads, translated
spheres, diffuse material bindings, pinhole camera, sphere light and render
settings directly from this USD file. It assumes this sample's static transforms
and square aperture. The authored camera crops both spheres. This adapter does
not implement arbitrary USD import, adaptive sampling or CPU path guiding.

The GPU traces bounded shadow rays to the spherical emitter and samples
cosine-weighted diffuse bounces. Defaults come from the scene (512 × 512,
64 samples and up to eight surface vertices). Override samples with
`--spp 1` through `--spp 4096`. The preview and PNG use the same per-channel
Reinhard mapping and sRGB encoding.

## Main program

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

Run `cargo oxide test` to check the gradient, vector math, USD intervals and shadow visibility.
