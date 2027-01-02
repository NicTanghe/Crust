# OpenVDB tracking on the RTX 3070

Keep global tracking as the default. On the 512³ smoke and explosion
fixtures, walking every crossed brick cost 18% and 23% more GPU time
respectively than the default build. On the 64³ dense smoke stress test,
brick tracking cut GPU time by **33%**, from 3.25 s to 2.17 s. At fixed
spp its noise increased by 4.1%. Assuming variance falls inversely with
sample count, matching the original noise would take about 2.35 s of
GPU time. That estimate assumes the same cost per sample.

For the six regular scenes the mean luminance difference stayed below
0.03%. For dense smoke it was +0.19%. No exposure adjustments were made.

## Timings and image measurements

Baseline is the original global tracker at `39dc6a2a`. Global is the
current default build. Brick enables `vdb-bricks`. A prototype that
selected the algorithm inside the CUDA kernel slowed even global tracking
by 10–18% on the regular fixtures, so the two builds compile separately.

| Source | Baseline ms | Global ms | Brick ms | Brick time change vs global | Global wall ms | Brick wall ms |
|---|---:|---:|---:|---:|---:|---:|
| smoke-64 | 485.2 | 483.9 | 483.8 | 0.0% | 717 | 720 |
| explosion-64 | 1122.0 | 1135.7 | 1098.2 | -3.3% | 1379 | 1337 |
| smoke-256 | 532.8 | 538.2 | 523.5 | -2.7% | 856 | 836 |
| explosion-256 | 1172.5 | 1196.9 | 1176.7 | -1.7% | 1642 | 1640 |
| smoke-512 | 548.1 | 535.5 | 633.5 | +18.3% | 1262 | 1415 |
| explosion-512 | 1197.2 | 1176.0 | 1446.7 | +23.0% | 3037 | 3508 |
| dense-64 | 3298.4 | 3247.6 | 2167.6 | -33.3% | 3486 | 2433 |

Each pair below lists global first, then brick.

| Source | Buffers MiB | Extra KiB | Import ms | Mean Y | Noise |
|---|---:|---:|---:|---:|---:|
| smoke-64 | 12.817 / 12.818 | 1.5 | 14.4 / 13.9 | 0.551699 / 0.551574 | 0.073303 / 0.074410 |
| explosion-64 | 13.676 / 13.677 | 1.2 | 18.4 / 18.3 | 0.395212 / 0.395261 | 0.073712 / 0.073733 |
| smoke-256 | 23.227 / 23.296 | 70.9 | 78.3 / 83.7 | 0.551597 / 0.551702 | 0.073221 / 0.076137 |
| explosion-256 | 55.214 / 55.268 | 55.7 | 224.6 / 240.8 | 0.393453 / 0.393479 | 0.075436 / 0.075746 |
| smoke-512 | 86.917 / 87.429 | 524.1 | 507.0 / 568.2 | 0.551592 / 0.551742 | 0.073301 / 0.076734 |
| explosion-512 | 304.383 / 304.810 | 437.3 | 1583.8 / 1767.3 | 0.393434 / 0.393491 | 0.075612 / 0.076516 |
| dense-64 | 12.817 / 12.818 | 1.5 | 14.0 / 15.2 | 0.339443 / 0.340080 | 0.108811 / 0.113267 |

## Method

The final comparison ran sequentially after the test suites finished.
An earlier run measured 1.80 s for dense smoke with bricks. The size of
the speedup varied, so treat small differences as inconclusive.

The GPU was a GeForce RTX 3070 (sm_86) with CUDA 13.2. Each row uses
three separate 512 × 512 renders at 32 spp, eight path bounces, Sobol
blue noise and USD frame indices 0, 1, 2. Times are medians. Kernel time
comes from CUDA events. Wall time includes USD import. The memory column
counts the renderer's explicit GPU buffers, excluding driver allocations,
CUDA context and any temporary allocations outside those buffers.

Resolution refers to the source grids. The loader crops to the active
region plus a filtering border. The same analytic plumes occupy the same
world space at every resolution. Dense smoke multiplies the 64³ smoke
material's scattering and absorption by 20, keeping its albedo fixed.
This synthetic case tests how many null events the walk can avoid.

Mean Y averages linear Rec.709 luminance across all frames and pixels.
Noise is the square root of the mean per-pixel sample variance across
frames. Three frames give a rough comparison. Agreement in mean brightness
alone cannot establish unbiasedness or exclude localized artifacts.

## How it works

The experimental build stores one extra float per 8³ directory entry.
Each bound includes all voxels reachable by trilinear filtering across
faces, edges and corners. Bricks touched by flame retain the global
sampling rate so emission can contribute even with zero extinction.
The DDA walks brick boundaries in world ray distance for both path and
shadow rays. Unused optical depth carries across boundaries. Empty bricks
consume no optical depth or random numbers.

## Reproduce from gpu/ in fish

Use Houdini's hython for the two larger fixtures. The report command
requires Python with NumPy and OpenEXR. The harness overwrites earlier
renders for the same mode. To include a historical build, run it with
`--mode baseline --binary /path/to/old/crust-gpu` before reporting.

```fish
for n in 256 512
    hython ../scripts/gen_vdb_fixtures.py --size $n --out target/dda/$n
end
cargo oxide build --arch sm_86
python3 tools/bench_vdb.py --mode global
cargo oxide build --arch sm_86 --features vdb-bricks
python3 tools/bench_vdb.py --mode brick
python3 tools/bench_vdb.py --report
cargo oxide test -- --features vdb-bricks
```

## Verification

All 21 default EXRs matched the baseline byte for byte. The default suite
passed 85 tests and the feature build passed 88. The added tests cover
forward and reverse traversal, exact face and corner crossings, gaps,
multiple candidates and bounds over the complete filtering stencil.
Both builds also ran the analytic slab and CUDA emission tests.
Compute Sanitizer reported zero errors on the feature build with the
following command.

```fish
compute-sanitizer --tool memcheck --error-exitcode 86 \
    target/release/crust-gpu -i ../samples/vdb/cornellbox_explosion.usda \
    --spp 2 -o target/dda/check.exr
```
