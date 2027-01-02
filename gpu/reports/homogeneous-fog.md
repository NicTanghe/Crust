# Homogeneous fog validation

RTX 3070, CUDA Oxide, 320 × 180, 16 path bounces. Values are arithmetic
means over all pixels in the linear RGB EXR, including black pixels.
These checks measure integrated brightness. They cannot establish pixel parity.

## Sampling consistency

Run from `gpu/` after building the release binary with `cargo oxide build`.

```fish
for mode in light bsdf mis
    target/release/crust-gpu -i ../samples/fog.usda --sampler sobol \
        --spp 2048 --sampling $mode -o target/$mode.exr
end
```

| Sampling | Red | Green | Blue |
|---|---:|---:|---:|
| Light | 0.225504 | 0.220510 | 0.211031 |
| BSDF / phase | 0.225513 | 0.220514 | 0.211025 |
| MIS | 0.225474 | 0.220475 | 0.210985 |

The largest spread across modes is below 0.03% of the corresponding MIS mean.
The CUDA test suite also checks box clipping, the imported USD transform,
absorption, free-flight weights, phase normalization and mean cosine.

## CPU comparison

The GPU sees the rectangular emitter directly in the original sample.
The CPU hides it from the camera by default. For this comparison only,
add `custom bool crust:light:cameraVisible = true` to the RectLight in a
temporary copy. For the clear control also remove the Fog Cube.
Use 1,024 samples on both renderers, with `--variance-threshold 0` and
`--indirect-clamp 0` on the CPU and default MIS on the GPU.

| Scene | Renderer | Red | Green | Blue |
|---|---|---:|---:|---:|
| Fog | CPU | 0.219751 | 0.215019 | 0.206020 |
| Fog | GPU | 0.225460 | 0.220462 | 0.210973 |
| Clear | CPU | 0.215816 | 0.215816 | 0.215816 |
| Clear | GPU | 0.222512 | 0.222512 | 0.222512 |

GPU means are 2.4–2.6% higher with fog and 3.1% higher without fog.
The residual needs investigation before using CPU images as exact references.
The repository sample remains unchanged.

## Regression checks

The guided Cornell EXR at 4 spp with `--sampler sobolBn` matched the pre-fog
binary byte for byte. Compute Sanitizer memcheck reported zero errors for
`fog.usda --spp 2 --split 2`.
