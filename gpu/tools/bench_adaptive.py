"""Time warmed release builds and compare display PNG or linear EXR against a fixed-SPP reference."""

import argparse
import json
import math
import re
import shutil
import statistics
import subprocess
import time
from pathlib import Path


def rgb(path):
    return subprocess.check_output([
        "ffmpeg", "-loglevel", "error", "-i", path, "-f", "rawvideo",
        "-pix_fmt", "rgb24", "-",
    ])


def linear_rmse(crust, reference, image):
    # crust diff returns 1 for a successful comparison of different images.
    result = subprocess.run(
        [crust, "diff", reference, image, "--json", "-"], stdout=subprocess.PIPE
    )
    if result.returncode not in (0, 1):
        result.check_returncode()
    report = json.loads(result.stdout)
    if not report["resolution_match"]:
        raise SystemExit(f"Reference and render dimensions differ for {image}")
    error = (report.get("beauty") or {}).get("rmse")
    if error is None or not math.isfinite(error):
        raise SystemExit(f"No finite RGB RMSE for {image}")
    return error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--linear", action="store_true", help="write float EXRs and compare linear RGB using crust diff")
    parser.add_argument("--timing-only", action="store_true", help="skip the reference render")
    compare = parser.add_mutually_exclusive_group()
    compare.add_argument("--previous", type=Path)
    compare.add_argument("--samplers", action="store_true", help="compare fixed PCG, Sobol and blue-noise Sobol")
    compare.add_argument("--roulette", action="store_true", help="compare roulette policies with blue-noise Sobol")
    parser.add_argument("--rr-depth", type=int, default=8)
    parser.add_argument("--reference", type=Path, help="existing high-sample reference matching the output format")
    parser.add_argument("--spp", type=int, default=512)
    parser.add_argument("--split", type=int, default=4)
    parser.add_argument("--min-spp", type=int, default=32)
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    suffix = ".exr" if args.linear else ".png"
    if args.reference and args.reference.suffix.lower() != suffix:
        parser.error(f"Expected a {suffix} reference")
    crust = Path(__file__).resolve().parents[2] / "target/release/crust"
    if args.linear and not args.timing_only and not crust.is_file():
        crust = shutil.which("crust")
        if not crust:
            parser.error("Build crust in the repository root with cargo build --release --bin crust")
    binary = Path("target/release/crust-gpu")
    if args.linear and ".exr" not in subprocess.check_output([binary, "--help"], text=True):
        parser.error("Rebuild crust-gpu with EXR support using cargo oxide run -- --help")
    folder = Path("target/bench-samplers" if args.samplers else "target/bench-adaptive")
    if args.roulette:
        folder = Path("target/bench-roulette")
    folder.mkdir(exist_ok=True)
    modes = {"fixed": binary, "adaptive": binary}
    if args.samplers:
        modes = {name: binary for name in ("pcg", "sobol", "sobolBn")}
    if args.roulette:
        modes = {name: binary for name in ("off", "throughput", "variance")}
    if args.previous:
        modes["previous"] = args.previous
    timings = {name: [] for name in modes}

    def render(name, spp):
        cmd = [modes.get(name, binary), "-i", args.scene, "--split", str(args.split),
               "--spp", str(spp), "-o", folder / f"{name}{suffix}"]
        if args.roulette:
            cmd += ["--sampler", "sobolBn", "--rr", "off" if name == "reference" else name,
                    "--rr-depth", str(args.rr_depth)]
        elif args.samplers:
            cmd += ["--sampler", "pcg" if name == "reference" else name]
        elif name not in ("fixed", "reference"):
            cmd += ["--min-spp", str(args.min_spp), "--threshold", str(args.threshold)]
        start = time.perf_counter()
        log = subprocess.check_output(cmd, text=True)
        elapsed = time.perf_counter() - start
        mean = re.search(r"([0-9.]+) mean spp", log)
        print(name, f"{elapsed:.3f}s", mean[1] if mean else spp, "mean spp", flush=True)
        return elapsed

    names = list(modes)
    for name in names:
        render(name, 8)
    for _ in range(args.runs):
        for name in names:
            timings[name].append(render(name, args.spp))
        names = names[1:] + names[:1]
    if args.timing_only:
        for name, times in timings.items():
            print(name, f"median {statistics.median(times):.3f}s")
        return
    if not args.reference:
        render("reference", 4096)
    reference = args.reference or folder / f"reference{suffix}"
    if args.linear:
        for name, times in timings.items():
            error = linear_rmse(crust, reference, folder / f"{name}{suffix}")
            print(f"{name} median {statistics.median(times):.3f}s, linear RGB RMSE {error:.6g}")
        return
    ref = rgb(reference)
    for name, times in timings.items():
        data = rgb(folder / f"{name}{suffix}")
        mse = sum((x - y) ** 2 for x, y in zip(data, ref, strict=True)) / len(ref)
        print(name, f"median {statistics.median(times):.3f}s, RGB RMSE {math.sqrt(mse):.3f}")


if __name__ == "__main__":
    main()
