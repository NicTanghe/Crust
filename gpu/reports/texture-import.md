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

## Packed GPU storage and USD preview materials

RTX 3070, three warm runs of each variant with alternating order. The
control included the new USD preview graph translation and stored every
texture as RGBA32F. Both used the same five 4096² PNG maps and the
`--split 4 --mtlx-kernel default --sampler sobolBn --spp 4` settings above.
Times in milliseconds are medians. Kernel time includes texture setup.

| Scene | Storage | Texture MiB | GPU ms | Wall ms |
|---|---|---:|---:|---:|
| Basic | RGBA32F | 1706.67 | 24.92 | 1028.55 |
| Basic | RGBA8 base, float mips | **746.67** | **18.74** | **994.49** |
| Dense | RGBA32F | 1706.67 | **669.00** | 2035.56 |
| Dense | RGBA8 base, float mips | **746.67** | 694.79 | **2025.74** |

The packed allocation saved 960 MiB in each scene. Dense GPU time
increased by 3.9% in this run. The small wall-time change is within the
observed run-to-run variation. Every pair of EXRs matched byte for byte.

With authored 2048² pyramids, raw UINT8 TIFF used 21.33 MiB, and the half
cache path for OpenEXR, UINT16 TIFF and FLOAT TIFF used 42.67 MiB. The
sRGB TIFF binding retained 85.33 MiB of linear float storage. All five
albedo renders matched the control using the same Sobol blue-noise sampler.
Memcheck reported zero errors for the packed PNG, raw TIFF and HALF EXR paths.

The [textured USD preview scene](../../samples/usdpreview_textured.usda)
also matched the control at 256 spp, split 8 and Sobol blue noise.
The sample's small textures stay on the original float path. Its CUDA
regression checks the two UDIM colours, mirrored metal mask and normal map.

## OIIO metadata and greyscale storage

Compared the previous packed renderer at `80a8d524` with the optimized
build on the RTX 3070. The filter scene used two albedo samples per pixel
with `--mtlx-kernel default` and raw colour bindings. OpenImageIO generated
64×64 tiles. The Y and YA files used channels from the same 2048² colour
map. Each duplicate test referenced two identical 2048² UDIMs with separate
numbers. Constant files were 256². Profile sizes include tile descriptors.

| Texture | Previous | Optimized |
|---|---:|---:|
| UINT8 TIFF Y | 21.33 MiB | **5.33 MiB** |
| UINT8 TIFF YA | 21.33 MiB | **10.67 MiB** |
| HALF EXR Y | 42.67 MiB | **10.67 MiB** |
| HALF EXR YA | 42.67 MiB | **21.33 MiB** |
| Constant UINT8 TIFF | 349,560 B | **40 B** |
| Constant HALF EXR | 699,080 B | **40 B** |
| Two identical UINT8 TIFF UDIMs | 42.67 MiB | **21.33 MiB** |
| Two identical HALF EXR UDIMs | 85.33 MiB | **42.67 MiB** |

All eight output EXRs were byte-identical to their controls. Compute
Sanitizer memcheck reported zero errors for each case. This is a storage
comparison. Verification reads the candidate files and can repeat work
if the CPU tile cache evicts data before upload. The two duplicate tests
spent about 190 ms (TIFF) and 368 ms (EXR) on verification in a single run.
