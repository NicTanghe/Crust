# Hierarchical OpenVDB empty-space skipping

The optional `vdb-hierarchy` build includes `vdb-bricks`. The loader
combines fully empty groups of 2³, 4³, 8³ and larger aligned bricks after
building the filtering and flame bounds. Each empty brick stores its
largest empty ancestor's side length minus one in the unused bits of
its zero bound, marked with the sign bit. The lookup takes one read and
uses the same device buffer size as flat brick tracking.

Path and shadow rays jump to the first exit face of the empty cube. The
walk advances all three axes and retains the remaining optical depth.
The original 8³ rates still apply wherever the medium can contribute.

## RTX 3070 measurements

Median kernel time in milliseconds across three frames at 512 × 512,
32 spp, Sobol blue noise and eight bounces. The flat build is from
`22f01744`. See [the initial comparison](vdb-tracking.md) for the sampling
and noise methodology. These are short sequential runs with no clock lock.
Small timing differences may be run-to-run variation.

| Fixture | Flat bricks | Hierarchy | Change vs flat | Mean Y | Noise |
|---|---:|---:|---:|---:|---:|
| smoke-64 | 494.5 | 515.3 | +4.2% | 0.551574 | 0.07441 |
| explosion-64 | 1121.1 | 1137.8 | +1.5% | 0.395261 | 0.073733 |
| smoke-256 | 534.0 | 585.1 | +9.6% | 0.551702 | 0.076137 |
| explosion-256 | 1180.6 | 1223.5 | +3.6% | 0.393479 | 0.075746 |
| smoke-512 | 621.8 | 687.9 | +10.6% | 0.551742 | 0.076734 |
| explosion-512 | 1325.0 | 1349.9 | +1.9% | 0.393491 | 0.076516 |
| dense-64 | 1814.9 | 1880.7 | +3.6% | 0.34008 | 0.113267 |
| sparse-512 | 409.0 | 337.3 | -17.5% | 0.580163 | 0.023004 |
| sparse-dense-512 | 915.4 | 713.2 | -22.1% | 0.567266 | 0.022788 |

Keep global tracking as the default. Consider the hierarchy when dense
regions are widely separated. The sparse fixture has eight puffs with
1,866,496 active voxels in a 512³ source grid. At ordinary extinction,
global tracking took 331 ms and the hierarchy took 337 ms. With scattering
and absorption multiplied by 20, global took 2,455 ms and the hierarchy
took **713 ms**. End-to-end time for that dense case fell from 2,754 ms
to 1,020 ms. Flat bricks took 1,219 ms end to end.

Mean luminance and noise matched between both brick builds to six decimal
places for every row. Pixel values did differ. The largest mean absolute
RGB difference across the three frames of any case was 2.44 × 10⁻⁷,
with an isolated maximum channel difference of 0.142 on the 512³
explosion. A jump changes floating-point rounding compared with repeated
single steps. The test comparing candidate distances covers 1,000 cases,
including reverse rays, parallel axes, corners and clipped edge nodes.
Compute Sanitizer reported zero errors for the sparse fixture at 2 spp.

## Reproduce from gpu/ in fish

Generate the regular grids using the [original procedure](vdb-tracking.md).
Use a separate directory for the sparse fixtures. Each benchmark mode
labels the current executable, so rebuild before changing modes.

```fish
hython ../scripts/gen_vdb_fixtures.py --size 512 --sparse-only --out target/sparse/512

cargo oxide build --arch sm_86
python3 tools/bench_vdb.py --root target/sparse --sparse-only --mode global

cargo oxide build --arch sm_86 --features vdb-bricks
python3 tools/bench_vdb.py --mode brick
python3 tools/bench_vdb.py --root target/sparse --sparse-only --mode brick

cargo oxide build --arch sm_86 --features vdb-hierarchy
python3 tools/bench_vdb.py --mode hierarchy
python3 tools/bench_vdb.py --root target/sparse --sparse-only --mode hierarchy

python3 tools/bench_vdb.py --report
python3 tools/bench_vdb.py --root target/sparse --sparse-only --report
cargo oxide test -- --features vdb-hierarchy
```
