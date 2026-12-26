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

## Run

```bash
cargo oxide run
```

Add `-- --preview` to see the gradient. For the USD ray interval demo, run

```bash
cargo oxide run -- --intervals --preview
```

The camera looks down −Z from the origin. Keys 1–4 select precomputed GPU
renders of [three overlapping triangles](scenes/intervals.usda). Press Esc to
close. Omit `--preview` to print the centre hits without opening a window.

| Key | Accepted ray distance | Centre pixel |
| --- | --- | --- |
| 1 | 0 ≤ t < 12 | Red at 2 |
| 2 | 3 ≤ t < 7 | Green at 5 |
| 3 | 6 ≤ t < 12 | Blue at 8 |
| 4 | 3 ≤ t < 4 | Background |

The host reads only the fixture's world-space mesh and uniform face colours
using OpenUSD. The GPU generates a normalized ray per pixel and finds the
closest accepted triangle. The host maps face IDs to display colours.
The full Crust scene importer, authored cameras and shading are outside this demo.

Run `cargo oxide test` to check the gradient, vector math and USD intervals.
