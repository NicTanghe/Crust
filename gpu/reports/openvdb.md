# OpenVDB validation

The two [Cornell USD fixtures](../../samples/vdb/) use 64³ source grids.
Houdini 22.0.544 wrote the float grids with Blosc compression. Its generator
checks every voxel after a round trip. Both USD stages passed usdchecker.
The Rust importer uses OpenVDB-rs 0.1.0, with only the read feature enabled.

| Scene | Density voxels | Temperature voxels | Flame voxels | Occupied GPU bricks | Packed bytes |
|---|---:|---:|---:|---:|---:|
| Smoke | 32,523 | — | — | 160 | 329,192 |
| Explosion | 31,142 | 31,142 | 22,012 | 150 | 1,229,976 |

Bytes include the directory and all allocated bricks. Each occupied brick
stores 512 samples. Smoke uses one float per sample. Fire stores density and
three floats of precomputed emission. CUDA uses the USD and VDB transforms
to look up this buffer in world space.

## Reproduction

Use the [OpenVDB commands](../README.md#openvdb-smoke-and-fire) from
`gpu/`. Both fixtures rendered at 512 × 512 with 256 spp, Sobol blue noise
and eight path bounces on an RTX 3070. A separate copy of the explosion
with the box, both spheres and the ceiling light removed rendered against
black with a 33-degree Y rotation and nonuniform scale (0.7, 1, 1.3).

For the memory check, run the following after building the release binary.

```fish
compute-sanitizer --tool memcheck --error-exitcode 86 \
    target/release/crust-gpu -i ../samples/vdb/cornellbox_explosion.usda \
    --spp 2 --split 2 -o target/vdb-check.exr
```

Memcheck reported zero errors. The clear guided Cornell control at 4 spp
with `--sampler sobolBn` was byte-identical to the pre-volume EXR.
The slab test checks transmission against exp(−1) and integrated emission
against 4 × (1 − exp(−1)). The scene renders are visual checks. No independent
reference render or performance benchmark was used.

## Sphere silhouette regression

To isolate the rim in the smoke fixture, render at 512 × 512 with 512 spp
and `--sampler sobolBn`. For the clear control, remove only the Volume prim.
For the zero-extinction control, leave the VDB connected and set both
`inputs:in1` vectors in Scatter and Absorb to zero. The zero-extinction
and clear controls produced byte-identical EXRs before the shading fix.

The table compares mean linear Rec.709 luminance in two bands inside the
right sphere. Distance uses the perpendicular distance from the sphere
center to each pixel-center ray, subtracted from the radius and converted
to pixels at the center's camera depth.

| Scene | Shading | 0.5–1 px inside | 3–5 px inside |
|---|---|---:|---:|
| Smoke | Smooth-interface attenuation | 0.179 | 0.237 |
| Smoke | Rough-interface attenuation | 0.295 | 0.290 |
| Clear | Smooth-interface attenuation | 0.226 | 0.293 |
| Clear | Rough-interface attenuation | 0.375 | 0.359 |

The rim was present with and without the density grid. The correction
changes indirect lighting too, since the walls use the same rough
dielectric model. It leaves medium tracking and the USD materials alone.
A separate white sphere under a unit white dome now measures about 0.974
across the silhouette and interior. The residual energy loss is consistent
with the layer model omitting repeated reflections inside the coating.
