# Automatic OpenVDB tracker selection

Ordinary `cargo oxide run` selects one tracker per volume. Selection happens
inside the renderer, with no companion programs or scene reloads. The
existing [flat brick](vdb-tracking.md) and [hierarchy](vdb-hierarchy.md)
reports describe earlier builds where global tracking was the default.

## Selection rule

Before packing the density grid the CPU checks active density values.
It estimates how many candidate events the global tracker would generate
on a representative line through the volume. It multiplies these values.

- The density being checked
- The largest RGB extinction coefficient at unit density
- The mean chord length of the transformed grid bounds, including the
  filtering border, computed as four times volume divided by surface area

This uses world units even for nonuniform scales and shear. The estimate
counts potential events over that length at the sampled rate. The largest
value determines whether the global tracker crosses the threshold. This
heuristic cannot predict actual camera paths or convergence.

| Condition | Tracker |
|---|---|
| Emission graph present, or estimated count below 16 | Global |
| Count at least 16, longest axis at least 32 bricks and active voxels below 6% | Hierarchy |
| Other cases at or above 16 | Flat bricks |

The active fraction uses the cropped, padded voxel dimensions. Active
values can include authored zeroes. The thresholds are provisional choices
from the [brick](vdb-tracking.md) and [hierarchy](vdb-hierarchy.md) trials.
They have not been optimized across GPUs or production caches. The
emission rule is conservative because flame regions retain the global
sampling rate. There is no change to homogeneous fog or surface tracing.

## Implementation

Selection scans active density values until one qualifies for brick
tracking or the scan ends. The loader allocates the extra bound table only
for brick tracking. The hierarchical variant marks empty regions in that
table. Both camera and shadow rays use the same choice. The log and JSON
profile identify the tracker. Without a packed grid, `vdb_tracker` is null.

The features `vdb-global`, `vdb-bricks` and `vdb-hierarchy` force a single
choice for comparison. If combined, hierarchy takes priority over flat
bricks, then global. These overrides also apply to emissive volumes.

## Measurements on the RTX 3070

Medians over frames 0, 1 and 2 at 512 × 512, 32 spp and eight bounces
with Sobol blue noise. Each frame ran in a separate process after warming
the CUDA builds. The global and specialized reference timings come from
the earlier separate executables on the same machine. They are indicative,
without clock locking or interleaved runs. The two dense cases use 20×
scattering and absorption.

| Scene | Selected | Auto GPU ms | Global reference GPU ms | Selected reference GPU ms | Auto process ms |
|---|---|---:|---:|---:|---:|
| dense-64 | brick | 1970.4 | 3411.8 | 1893.1 | 2352.2 |
| explosion-256 | global | 1400.2 | 1196.9 | 1196.9 | 2004.0 |
| explosion-512 | global | 1357.5 | 1176.0 | 1176.0 | 3394.1 |
| explosion-64 | global | 1297.8 | 1135.7 | 1135.7 | 1674.7 |
| smoke-256 | global | 691.0 | 538.2 | 538.2 | 1157.6 |
| smoke-512 | global | 657.4 | 535.5 | 535.5 | 1549.5 |
| smoke-64 | global | 591.1 | 483.9 | 483.9 | 998.6 |
| sparse-512 | global | 399.8 | 339.3 | 339.3 | 848.0 |
| sparse-dense-512 | hierarchy | 802.3 | 2531.4 | 738.6 | 1222.0 |

The automatic build reduced GPU time by 42% on dense smoke and 68% on
dense separated puffs versus the global reference. For ordinary smoke
and explosions the combined kernel took 14–28% longer than the specialized
global build, even though it selected global tracking. For a known workload,
benchmark the forced feature before committing a long batch.

All 27 automatic EXRs matched their selected reference EXRs byte for byte.
The default suite passed 90 tests. Compute Sanitizer reported zero errors
on the dense separated puffs at 2 spp.

## Reproduce from gpu/ in fish

Use the [standard grid generation instructions](vdb-tracking.md) for
256³ and 512³ smoke and explosion. Keep the sparse grids in their own
directory. This example targets the RTX 3070.

```fish
hython ../scripts/gen_vdb_fixtures.py --size 512 --sparse-only --out target/sparse/512
cargo oxide test
cargo oxide build --arch sm_86
python3 tools/bench_vdb.py --mode auto
python3 tools/bench_vdb.py --root target/sparse --sparse-only --mode auto
python3 tools/bench_vdb.py --report
python3 tools/bench_vdb.py --root target/sparse --sparse-only --report
```

For a forced comparison rebuild with `cargo oxide build --arch sm_86
--features vdb-global` and use `--mode global`. Likewise use
`vdb-bricks` with `--mode brick` or `vdb-hierarchy` with `--mode hierarchy`.
Rebuild without flags to restore automatic selection.

The report needs NumPy and OpenEXR. The harness overwrites earlier runs
under the same mode. The mode labels the executable, while the tracker
comes from the actual renderer. Older profiles without a tracker report
`unknown`. Process time includes startup and teardown.
