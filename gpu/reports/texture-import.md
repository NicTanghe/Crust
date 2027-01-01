# MaterialX texture import on RTX 3070

The Basic 4K scene loaded and rendered in **1.02 s** with the optimized
PNG importer, down from 5.72 s at `cc44213f`. Faster import and transfer
outweighed the extra GPU work to unpack the textures.

## Warm process launches

Each cell is the median in milliseconds of three separate launches with
warm filesystem and CUDA compilation caches. Each round ran both reference
scenes, then both optimized PNG scenes. Import includes USD and
material processing. Upload includes other scene data. GPU time includes
unpacking and mip construction. Wall time comes from the renderer profile.

| Scene | Input | Import | Upload | GPU | Wall |
|---|---|---:|---:|---:|---:|
| Basic | Previous PNG | 5117 | 231 | **19.9** | 5721 |
| Basic | PNG | **699** | **71** | 27.6 | **1018** |
| Dense | Previous PNG | 5343 | 242 | **698.3** | 6712 |
| Dense | PNG | **932** | **75** | 714.8 | **2035** |

Basic scene transfers fell from 1,342,708,200 to 252,194,280 bytes.
The final texture allocation stayed at 1,789,569,780 bytes for all runs.
The new path launches 80 unpack batches for five 4096² RGB8 textures.
The first run of a newly built CUDA bundle can also incur a substantial JIT
cost, around 19 seconds on this machine.

## Setup and checks

Used the [register comparison scenes](materialx-registers.md) with two
colour UDIMs, two normal UDIMs and one metal mask. Basic renders at
640×360 and Dense at 768×432. With the local benchmark fixtures in place, run from gpu/ using Fish.

```fish
for scene in basic4096 tex4096
    target/release/crust-gpu -i target/$scene.usda --split 4 --mtlx-kernel default --sampler sobolBn --spp 4 --profile-json target/$scene.json -o target/$scene.exr
end
```

All measured 4K EXRs matched the corresponding reference PNG render byte
for byte. The 2048 PNG render also matched with mipmaps disabled.

## Tiled OpenEXR mip reuse

A separate test used the MaterialX filter scene with one 2048² raw RGB
HALF OpenEXR, ZIP compression, 64×64 tiles and 12 levels. The source was
the synthetic 2K base colour tile converted with OpenImageIO's `-otex`.
The control included the PNG upload optimizations above and sampled the
streaming reader one texel at a time. Both versions ran with
`--spp 1 --aov albedo --mtlx-kernel default`. Each column shows the median
of three warm launches per version, control first. Times are milliseconds.

| Path | USD import | Base read | Lower mip reads | Upload | GPU reductions | Wall |
|---|---:|---:|---:|---:|---:|---:|
| Point sampling | 747.5 | Included in import | None | **12.1** | 11 | 993.1 |
| Batched EXR | **9.1** | 136.7 | 50.2 | 17.1 | **0** | **446.1** |

Most savings came from reading whole tile regions. Uploading the authored
levels transferred 21.3 MiB more data for this map. The original reductions
took only 0.37 ms in the comparison run. Reusing the file's filter and
avoiding per-texel cache lookups are separate effects.

With mipmaps disabled the EXRs matched byte for byte. With filtering enabled
the authored levels changed the albedo render slightly compared with CUDA
box reduction (linear RGB RMSE 0.0000374, maximum absolute error 0.000210).
Compute Sanitizer memcheck reported zero errors for the new path.

## MaterialX .tx validation

The same 2048² filter scene used explicit `.tx` filenames with 64×64
tiles and 12 levels. Each row represents a release render with mipmaps
enabled. The level-zero comparison used separate runs with mipmaps off,
before and after enabling batched 8-bit TIFF reads.

| Container | Samples | Binding | Lower levels read | CUDA reductions | Level zero identical |
|---|---|---|---:|---:|---|
| OpenEXR | HALF | Raw | 11 | 0 | Yes |
| TIFF | UINT8 | Raw | 11 | 0 | Yes |
| TIFF | UINT16 | Raw | 11 | 0 | Yes |
| TIFF | FLOAT | Raw | 11 | 0 | Yes |
| TIFF | UINT8 | sRGB | 0 | 11 | Yes |

The filtered OpenEXR render was byte-identical with either filename
extension. The sRGB binding decoded level zero before CUDA filtering.
The TIFF writer promoted HALF to FLOAT, so the HALF check used OpenEXR.
