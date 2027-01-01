# MaterialX texture resolution and register allocation

The dense scene used 768×432 output, 8 bounces, 69,254 primitives and 256 area lights. Both scenes used an RTX 3070 and Sobol blue noise. The Basic control uses the sample’s original 640×360 framing and material bindings. Each scene keeps its geometry and UVs fixed across resolutions. The five synthetic RGB maps were regenerated from the same functions at each resolution. They cover two UDIM color tiles, two normal tiles, and a metal mask. This tests higher source resolution on the same shot, with fixed output dimensions.

The renderer imports textures as four 32-bit floats per texel. The texture totals include all mip levels and five tile descriptors. The benchmark verified the allocation size and the number of mipmap launches in every profile. CRUST_TEX_MAX was set to each tile edge. The previous 512 MiB limit rejected the five 4K maps. Temporary 4K binaries raised both host allocation checks to 2048 MiB. Each variant's GPU PTX matched its original byte for byte.

Each row uses six timed runs per variant after a warm-up, alternating which binary ran first. Median GPU times include mip generation. Positive savings mean lower GPU time at 128 registers. EXRs are compared for the first measured pair per row.

| Scene | Edge | Split | SPP | Texture MiB | 255 regs (ms) | 128 regs (ms) | Time saved | EXR identical |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Basic | 264 | 4 | 64 | 7.09 | **145.02** | 163.94 | -13.0% | True |
| Basic | 2048 | 4 | 64 | 426.67 | **141.70** | 162.20 | -14.5% | True |
| Basic | 4096 | 4 | 64 | 1706.67 | **148.73** | 174.26 | -17.2% | True |
| Dense | 264 | 4 | 8 | 7.09 | 1327.43 | **784.57** | 40.9% | True |
| Dense | 264 | 1 | 16 | 7.09 | 724.92 | **431.38** | 40.5% | True |
| Dense | 2048 | 4 | 8 | 426.67 | 1348.66 | **802.49** | 40.5% | True |
| Dense | 2048 | 1 | 16 | 426.67 | 742.31 | **440.91** | 40.6% | True |
| Dense | 4096 | 4 | 8 | 1706.67 | 1340.42 | **789.31** | 41.1% | True |
| Dense | 4096 | 1 | 16 | 1706.67 | 745.61 | **451.11** | 39.5% | True |

## Median costs in milliseconds

Each process loads the scene from scratch. Import includes USD and material processing. Scene upload includes other scene data. Mipmap time is part of GPU time. Only the first timed pair writes images.

| Scene | Edge | Split | Registers | Import | Scene upload | Mipmap | Total wall |
|---:|---:|---:|---:|---:|---:|---:|
| Basic | 264 | 4 | 255 | 33.93 | 1.80 | 0.31 | 394.81 |
| Basic | 264 | 4 | 128 | 34.55 | 2.21 | 0.31 | 422.48 |
| Basic | 2048 | 4 | 255 | 1285.96 | 56.58 | 1.82 | 1684.99 |
| Basic | 2048 | 4 | 128 | 1291.11 | 56.57 | 1.83 | 1710.20 |
| Basic | 4096 | 4 | 255 | 5158.37 | 222.78 | 7.29 | 5860.20 |
| Basic | 4096 | 4 | 128 | 5154.36 | 226.97 | 7.79 | 5860.59 |
| Dense | 264 | 4 | 255 | 280.77 | 5.24 | 0.31 | 1922.99 |
| Dense | 264 | 4 | 128 | 280.39 | 5.31 | 0.31 | 1378.44 |
| Dense | 264 | 1 | 255 | 281.73 | 5.65 | 0.31 | 1318.83 |
| Dense | 264 | 1 | 128 | 279.50 | 5.40 | 0.31 | 1024.06 |
| Dense | 2048 | 4 | 255 | 1527.88 | 59.95 | 1.86 | 3224.38 |
| Dense | 2048 | 4 | 128 | 1535.51 | 59.74 | 1.84 | 2685.89 |
| Dense | 2048 | 1 | 255 | 1520.25 | 59.90 | 1.84 | 2597.44 |
| Dense | 2048 | 1 | 128 | 1525.20 | 59.89 | 1.85 | 2312.08 |
| Dense | 4096 | 4 | 255 | 5346.16 | 224.81 | 6.65 | 7340.25 |
| Dense | 4096 | 4 | 128 | 5344.24 | 224.53 | 7.01 | 6818.02 |
| Dense | 4096 | 1 | 255 | 5368.55 | 225.34 | 6.95 | 6777.21 |
| Dense | 4096 | 1 | 128 | 5380.58 | 226.46 | 6.91 | 6450.71 |

## Individual GPU times in milliseconds

Base uses 255 registers. Two uses 128.

- Basic, 264, split 4, base — 142.78, 145.31, 144.72, 150.96, 151.43, 142.66
- Basic, 264, split 4, two — 165.45, 162.67, 160.80, 163.01, 164.87, 171.24
- Basic, 2048, split 4, base — 141.58, 141.81, 143.15, 140.08, 140.72, 149.64
- Basic, 2048, split 4, two — 167.80, 160.96, 158.23, 160.46, 166.79, 163.43
- Basic, 4096, split 4, base — 144.84, 144.33, 151.29, 146.16, 159.99, 152.03
- Basic, 4096, split 4, two — 179.82, 167.75, 173.29, 177.93, 171.83, 175.23
- Dense, 264, split 4, base — 1320.20, 1325.16, 1341.38, 1327.89, 1326.96, 1351.38
- Dense, 264, split 4, two — 775.83, 790.91, 792.19, 787.87, 781.26, 777.83
- Dense, 264, split 1, base — 740.28, 718.58, 727.71, 725.00, 724.85, 720.41
- Dense, 264, split 1, two — 431.44, 431.33, 429.49, 428.57, 432.44, 431.94
- Dense, 2048, split 4, base — 1348.74, 1343.18, 1345.44, 1348.58, 1365.73, 1356.11
- Dense, 2048, split 4, two — 794.05, 805.69, 803.38, 801.61, 808.78, 799.78
- Dense, 2048, split 1, base — 770.06, 727.62, 733.67, 740.55, 744.07, 750.49
- Dense, 2048, split 1, two — 436.67, 447.34, 438.93, 421.08, 455.73, 442.89
- Dense, 4096, split 4, base — 1342.22, 1335.36, 1325.69, 1338.62, 1404.29, 1360.45
- Dense, 4096, split 4, two — 781.76, 781.62, 793.43, 785.18, 827.90, 799.91
- Dense, 4096, split 1, base — 734.91, 747.49, 753.22, 744.31, 721.09, 746.90
- Dense, 4096, split 1, two — 427.88, 457.73, 453.89, 443.13, 454.57, 448.33

## Native-resolution verification

The updated GPU loader also rendered Basic with the 4096² textures without CRUST_TEX_MAX. It reported 1706.7 MiB required, 4663.1 MiB available after frame reservations and headroom, and 7839.1 MiB total. The EXR matched the 255-register 4K benchmark output byte for byte. With CRUST_TEX_MAX=1024, the allocation fell to 106.7 MiB.

The synthetic textures and scene wrappers are local benchmark fixtures under `gpu/target` and are excluded from Git. To compare the two kernels with the smaller bundled Basic textures, run from `gpu/`

```fish
for variant in default 128
    cargo oxide run -- -i ../samples/materialx_basic.usda --spp 64 --split 4 --sampler sobolBn --profile --mtlx-kernel $variant
end
```

## Earlier launch bounds sweep on RTX 3070

The default `render_mtlx` launch uses 256 threads per block. Rebuilding with
minimums of two and three resident blocks per SM raised theoretical occupancy
from 16.7% to 33.3% and 50%, respectively. Static spill loads across the
kernel and its helpers increased from 284 to 2,048 and 3,732 bytes.

Median CUDA event times in ms for the `materialx_*.usda` samples on CUDA
13.2, using `--sampler sobolBn` and the indicated `--split`. Each build was
warmed up and runs were interleaved. The table uses six runs per build for
the three-way comparisons and four for the two-way comparisons.

| Scene | SPP | Split | Default (255 regs) | 2 blocks (128 regs) | 3 blocks (80 regs) |
|---|---:|---:|---:|---:|---:|
| Filter | 64 | 4 | **115.62** | 155.72 | 191.42 |
| Dynamic | 64 | 4 | **142.44** | 187.32 | 240.18 |
| Basic | 64 | 4 | **128.46** | 152.69 | 189.12 |
| Anisotropic | 8 | 4 | 448.05 | **368.44** | 444.01 |
| Filter | 128 | 1 | **50.08** | 87.11 | 122.66 |
| Inline | 16 | 4 | 756.61 | **537.53** | — |
| Anisotropic | 8 | 1 | 110.96 | **95.10** | — |
| Inline | 16 | 1 | 175.16 | **129.15** | — |

The saved EXRs matched byte for byte within each row. The dense textured results above show why the renderer measures both variants instead of selecting by instruction count.

## Automatic selection check

The combined binary contains both compact MaterialX kernels. On the RTX 3070,
`ptxas` reported 255 registers for `render_mtlx` and 128 for `render_mtlx_128`.
A fixed 16,384-pixel trial missed the faster variant for the dense scene
without splitting. The revised probe scales with the multiprocessor count
and split factor. It sampled 23,552 pixels with four branches and 70,656
without splitting on this GPU.

These are single checks of the selector and subsequent cache hits. Tuning
time is a separate host span that includes scratch allocation and GPU waits.
Cached GPU time covers rendering and mipmap generation. The six-run medians
above provide the reference for which variant was faster.

| Scene | Tile edge | Split | Selected registers | Tuning time (ms) | Cached GPU time (ms) |
|---|---:|---:|---:|---:|---:|
| Basic | 264 | 4 | 255 | 7.31 | 150.61 |
| Dense | 264 | 4 | 128 | 100.96 | 803.72 |
| Dense | 264 | 1 | 128 | 78.47 | 446.08 |
| Basic | 4096 | 4 | 255 | 5.33 | 153.73 |
| Dense | 4096 | 4 | 128 | 101.46 | 811.51 |

All five cache hits skipped the probe, and the fresh and cached EXRs matched
their corresponding reference files byte for byte. Tuning can cost more
than the savings on a short render. Use `--mtlx-kernel default` or
`--mtlx-kernel 128` to skip it for a known workload.
