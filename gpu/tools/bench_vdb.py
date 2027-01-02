"""Measure CUDA volume tracking using matched USD frame seeds.

Use --mode to label each executable. Use --report with numpy and OpenEXR installed.
"""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import time

CASES = [(size, name) for size in (64, 256, 512) for name in ("smoke", "explosion")]


def cases(args):
    if args.sparse_only:
        return [(512, "sparse"), (512, "sparse-dense")]
    dense = [(64, "dense")]
    return dense if args.dense_only else CASES + dense


def render(args):
    out = args.root / args.mode
    out.mkdir(parents=True, exist_ok=True)
    for size, name in cases(args):
        folder = Path("../samples/vdb") if size == 64 else args.root / str(size)
        source = "smoke" if name == "dense" else name.removesuffix("-dense")
        stage = (folder / f"cornellbox_{source}.usda").read_text()
        asset = (folder / f"{source}.vdb").resolve()
        stage = stage.replace(f"@./{source}.vdb@", f"@{asset}@")
        if name in ("dense", "sparse-dense"):
            for old, new in [("(0.8, 0.85, 0.9)", "(16, 17, 18)"),
                             ("(0.4, 0.35, 0.3)", "(8, 7, 6)")]:
                assert old in stage
                stage = stage.replace(old, new)
        for frame in range(args.frames):
            stem = out / f"{name}-{size}-{frame}"
            assert "int crust:frame = 0" in stage
            scene = stem.with_suffix(".usda")
            scene.write_text(stage.replace("int crust:frame = 0", f"int crust:frame = {frame}"))
            cmd = [str(args.binary.resolve()), "-i", str(scene), "--spp", str(args.spp),
                   "--sampler", "sobolBn", "--profile-json", str(stem.with_suffix(".json")),
                   "-o", str(stem.with_suffix(".exr"))]
            print(stem, flush=True)
            # A failed rerun must never leave a stale render in a report.
            stem.with_suffix(".json").unlink(missing_ok=True)
            stem.with_suffix(".exr").unlink(missing_ok=True)
            stem.with_suffix(".ms").unlink(missing_ok=True)
            with stem.with_suffix(".log").open("w") as log:
                start = time.perf_counter()
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
                elapsed = (time.perf_counter() - start) * 1000
            # Include the parent process and any handoff to a specialized build.
            stem.with_suffix(".ms").write_text(str(elapsed))


def report(args):
    import numpy as np
    import OpenEXR

    print("case,mode,kernel_ms,wall_ms,import_ms,buffers_bytes,mean_Y,noise_Y,tracker,process_ms")
    for size, name in cases(args):
        for mode in ("baseline", "global", "brick", "hierarchy", "auto"):
            directory = args.root / mode
            if not (directory / f"{name}-{size}-0.json").exists():
                continue
            if any(not (directory / f"{name}-{size}-{frame}.{ext}").exists()
                   for frame in range(args.frames) for ext in ("json", "exr")):
                raise ValueError(f"Incomplete run for {name}-{size} in {directory}")
            timings, images, elapsed, trackers = [], [], [], set()
            for frame in range(args.frames):
                stem = directory / f"{name}-{size}-{frame}"
                p = json.loads(stem.with_suffix(".json").read_text())
                assert p["target_spp"] == args.spp
                trackers.add(p.get("vdb_tracker", "unknown") or "none")
                if stem.with_suffix(".ms").exists():
                    elapsed.append(float(stem.with_suffix(".ms").read_text()))
                timings.append([p["kernel_ms"], p["wall_ms"], p["host"]["usd_import"]["total_ms"], p["render_buffer_bytes"]])
                with OpenEXR.File(str(stem.with_suffix(".exr"))) as exr:
                    rgb = exr.channels()["RGB"].pixels
                    images.append(rgb @ np.array([.2126, .7152, .0722]))
            assert np.isfinite(images).all()
            ms = [round(statistics.median(x), 3) for x in zip(*timings)]
            print(f"{name}-{size}", directory.name, *ms, round(np.mean(images), 6),
                  round(np.sqrt(np.var(images, axis=0, ddof=1).mean()), 6),
                  "+".join(sorted(trackers)),
                  round(statistics.median(elapsed), 3) if len(elapsed) == args.frames else "",
                  sep=",")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("target/dda"))
    parser.add_argument("--mode", choices=["baseline", "global", "brick", "hierarchy", "auto"], default="brick")
    parser.add_argument("--binary", type=Path, default=Path("target/release/crust-gpu"))
    parser.add_argument("--spp", type=int, default=32)
    parser.add_argument("--frames", type=int, default=3)
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--dense-only", action="store_true")
    subset.add_argument("--sparse-only", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.frames < 2:
        parser.error("noise measurement requires at least two frames")
    (report if args.report else render)(args)
