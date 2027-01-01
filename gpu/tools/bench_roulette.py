"""Run the Cornell Russian roulette sweep from Crust issue #7."""

import argparse
import csv
import fcntl
import io
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from bench_adaptive import rgb

GPU = Path(__file__).resolve().parents[1]
BINARY = GPU / "target/release/crust-gpu"
SCENE = GPU.parent / "samples/cornellbox_guided.usda"
DEPTHS = (8, 9, 10, 11, 12, 16, 24, 32)
STARTS = (3, 5, 6, 8, 10)
MODES = ("off", "throughput", "variance")


def progress(message):
    print(message, file=sys.stderr, flush=True)


def render(scene, output, spp, split, mode, start, sampler="sobolBn"):
    cmd = [
        BINARY, "-i", scene, "--sampler", sampler, "--split", str(split),
        "--rr", mode, "--rr-depth", str(start), "--spp", str(spp), "-o", output,
    ]
    before = time.perf_counter()
    subprocess.run(cmd, cwd=GPU, stdout=subprocess.DEVNULL, check=True)
    return time.perf_counter() - before


HEADER = ("max_depth", "rr_depth", "mode", "run", "seconds", "rgb_rmse")


def save(path, text):
    # Ctrl-C must leave either the previous complete file or the new one.
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def checkpoint(out, records):
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(HEADER)
    for key, values in records.items():
        writer.writerow((*key, *values))
    save(out / "runs.csv", buf.getvalue())


def load(out, args):
    # Original runs predate resume support. Recover settings from their report.
    report_text = (out / "report.md").read_text(encoding="utf-8")
    match = re.search(
        r"(\d+)×\1 · (\d+) SPP · split (\d+) · sobolBn · median of (\d+) runs",
        report_text,
    )
    if not match:
        raise SystemExit("Cannot recover sweep settings from report.md")
    for name, value in zip(("size", "spp", "split", "runs"), map(int, match.groups())):
        if getattr(args, name) not in (None, value):
            raise SystemExit(f"--{name} conflicts with the saved value {value}")
        setattr(args, name, value)

    records = {}
    with (out / "runs.csv").open(newline="") as file:
        reader = csv.reader(file)
        if tuple(next(reader, [])) != HEADER:
            raise SystemExit("Unexpected runs.csv header")
        for d, start, mode, run, elapsed, error in reader:
            key = (int(d), int(start), mode, int(run))
            t, e = float(elapsed), float(error)
            if (key in records or key[0] not in DEPTHS or key[1] not in STARTS
                    or mode not in MODES or not 1 <= key[3] <= args.runs
                    or not 0 < t < math.inf or not 0 <= e < math.inf):
                raise SystemExit(f"Invalid or duplicate runs.csv entry {key}")
            records[key] = (t, e)
    return records


def schedule(depth, start, runs):
    for i in range(runs):
        offset = i % len(MODES)
        for mode in MODES[offset:] + MODES[:offset]:
            yield depth, start, mode, i + 1


def completed(records, runs):
    results = []
    for depth in DEPTHS:
        for start in STARTS:
            times = {mode: [] for mode in MODES}
            errors = {}
            for key in schedule(depth, start, runs):
                if key not in records:
                    break
                elapsed, error = records[key]
                times[key[2]].append(elapsed)
                errors[key[2]] = error
            else:
                results.append((depth, start, times, errors))
    return results


def measure(scene, folder, keys, ref, args, records):
    # Warm up only unfinished modes and never overwrite a measured image.
    for mode in dict.fromkeys(key[2] for key in keys):
        render(scene, folder / "warmup.png", 8, args.split, mode, keys[0][1])
    errors = {}
    for key in keys:
        _, start, mode, run = key
        progress(f"  {mode} {run}/{args.runs}")
        image = folder / f"start-{start}-{mode}.png"
        elapsed = render(scene, image, args.spp, args.split, mode, start)
        # Repetitions use identical seeds. Decode once per mode outside timing.
        if mode not in errors:
            pixels = rgb(image)
            mse = sum((x - y) ** 2 for x, y in zip(pixels, ref, strict=True)) / len(ref)
            errors[mode] = math.sqrt(mse)
        records[key] = (elapsed, errors[mode])
        checkpoint(folder.parent, records)


def row(*cells):
    return "| " + " | ".join(map(str, cells)) + " |"


def winners(values):
    # Mark ties at the precision shown in the report.
    cells = [f"{values[mode]:.3f}" for mode in MODES]
    best = min(map(float, cells))
    return [f"**{v}**" if float(v) == best else v for v in cells]


def report(results, args):
    lines = [
        "# Cornell box · Russian roulette",
        "",
        f"{args.size}×{args.size} · {args.spp} SPP · split {args.split} · "
        f"sobolBn · median of {args.runs} runs per setting · "
        f"{len(results)}/{len(DEPTHS)*len(STARTS)} combinations complete",
        "",
        "Bold marks the fastest median and lowest RGB RMSE separately in each row. "
        "Positive savings mean less time than off. Error uses an independent "
        "4,096-SPP PCG reference at each maximum depth, measured in 8-bit RGB.",
        "",
        "## Time by maximum depth",
        "",
        "The summary pools all off runs at each depth and shows the fastest tested "
        "start for each roulette mode. Savings compare the fastest mode with off.",
        "",
        row("Max depth", "Off (s)", "Best throughput (s)", "Start", "Best variance (s)", "Start", "Time saved"),
        row(*(["---:"] * 7)),
    ]
    for depth in DEPTHS:
        group = [r for r in results if r[0] == depth]
        if len(group) != len(STARTS):
            continue
        # The off control has no start depth. Pool its raw runs.
        best = {"off": statistics.median(t for _, _, times, _ in group for t in times["off"])}
        starts = {}
        for mode in MODES[1:]:
            best[mode], starts[mode] = min(
                (statistics.median(times[mode]), start) for _, start, times, _ in group
            )
        off, throughput, variance = winners(best)
        saved = 100 * (1 - min(best.values()) / best["off"])
        lines.append(row(depth, off, throughput, starts["throughput"], variance, starts["variance"], f"{saved:.1f}%"))

    lines.extend([
        "",
        "## All settings",
        "",
        "Start counts completed bounces. Starts at or above the scene limit are boundary controls.",
        "",
        row("Max", "Start", "Off (s)", "Throughput (s)", "Variance (s)",
            "Off RMSE", "Throughput RMSE", "Variance RMSE"),
        row(*(["---:"] * 8)),
    ])
    for depth, start, times, errors in results:
        medians = {mode: statistics.median(times[mode]) for mode in MODES}
        lines.append(row(depth, start, *winners(medians), *winners(errors)))
    return "\n".join(lines) + "\n"


def terminal(markdown):
    """Align the table columns before applying terminal emphasis."""
    for block in markdown.strip().split("\n\n"):
        if not block.startswith("|"):
            print(block, end="\n\n")
            continue
        rows = [[cell.strip() for cell in line.strip("|").split("|")]
                for line in block.splitlines()]
        widths = [max(len(cell.strip("*")) for cell in col) for col in zip(*rows, strict=True)]
        for index, cells in enumerate(rows):
            if index == 1:
                print("-+-".join("-" * w for w in widths))
                continue
            fields = []
            for cell, width in zip(cells, widths, strict=True):
                value = cell.strip("*").rjust(width)
                fields.append(f"\033[1m{value}\033[0m" if cell.startswith("**") else value)
            print(" | ".join(fields))
        print()


def sweep(out, args):
    records = load(out, args) if args.resume else {}
    if not args.resume:
        args.runs, args.size, args.spp, args.split = (
            default if value is None else value
            for value, default in zip((args.runs, args.size, args.spp, args.split), (5, 128, 256, 4))
        )
    if args.runs < 1 or not 1 <= args.split <= 8 or not 1 <= args.spp <= 4096 or not 1 <= args.size <= 4096:
        raise SystemExit("Expected positive runs, split 1–8 and size and SPP 1–4096")

    source = SCENE.read_text()
    for field in ("(512, 512)", "crust:maxDepth = 8", "crust:frame = 0"):
        if source.count(field) != 1:
            raise SystemExit(f"Expected exactly one {field!r} in {SCENE}")
    source = source.replace("(512, 512)", f"({args.size}, {args.size})")
    pending = {}
    scenes = {}
    for depth in DEPTHS:
        folder = out / f"depth-{depth}"
        text = source.replace("crust:maxDepth = 8", f"crust:maxDepth = {depth}")
        scenes[depth] = {
            folder / "scene.usda": text,
            folder / "reference.usda": text.replace("crust:frame = 0", "crust:frame = 17"),
        }
        for path, content in scenes[depth].items():
            if path.exists() and path.read_text() != content:
                raise SystemExit(f"Scene differs from saved sweep: {path}")
        for start in STARTS:
            missing = [k for k in schedule(depth, start, args.runs) if k not in records]
            if missing:
                pending[depth, start] = missing

    results = completed(records, args.runs)
    markdown = report(results, args)
    progress(f"{out} · {args.size}×{args.size} · {args.spp} SPP · split {args.split} · {args.runs} runs")
    progress(f"{len(records)} timings saved, {sum(map(len, pending.values()))} remaining")
    if pending:
        depth, start = next(iter(pending))
        progress(f"Next combination: max {depth}, start {start}")
    if args.dry_run:
        return
    if pending and not shutil.which("ffmpeg"):
        raise SystemExit("FFmpeg is required for PNG comparisons")
    if not args.resume:
        checkpoint(out, records)
    save(out / "report.md", markdown)
    if pending and (not args.resume or not BINARY.is_file()):
        subprocess.run(["cargo", "oxide", "run", "--", "--help"], cwd=GPU,
                       stdout=subprocess.DEVNULL, check=True)

    for depth in DEPTHS:
        if not any((depth, start) in pending for start in STARTS):
            continue
        folder = out / f"depth-{depth}"
        folder.mkdir(exist_ok=True)
        for path, content in scenes[depth].items():
            if not path.exists():
                save(path, content)
        image = folder / "reference.png"
        ref = None
        if image.is_file():
            try:
                ref = rgb(image)
            except subprocess.CalledProcessError:
                progress(f"Could not decode {image}, regenerating")
        if not ref or len(ref) != args.size * args.size * 3:
            progress(f"Rendering reference for maximum depth {depth}")
            temp = folder / "reference.tmp.png"
            render(folder / "reference.usda", temp, 4096, args.split, "off", 8, "pcg")
            ref = rgb(temp)
            temp.replace(image)
        else:
            progress(f"Reusing {image}")
        for start in STARTS:
            keys = pending.get((depth, start))
            if not keys:
                continue
            progress(f"[{len(results)+1}/{len(DEPTHS)*len(STARTS)}] max {depth}, start {start}")
            measure(folder / "scene.usda", folder, keys, ref, args, records)
            results = completed(records, args.runs)
            markdown = report(results, args)
            save(out / "report.md", markdown)
    if sys.stdout.isatty():
        terminal(markdown)
    else:
        print(markdown, end="")
    progress(f"Saved {out / 'report.md'} and {out / 'runs.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path, metavar="DIRECTORY", help="continue an existing sweep")
    parser.add_argument("--dry-run", action="store_true", help="inspect a saved sweep without rendering")
    parser.add_argument("--runs", type=int)
    parser.add_argument("--size", type=int)
    parser.add_argument("--spp", type=int)
    parser.add_argument("--split", type=int)
    args = parser.parse_args()
    if args.resume:
        out = args.resume.resolve()
        if not out.is_dir():
            parser.error(f"Missing sweep directory {out}")
    elif args.dry_run:
        parser.error("--dry-run requires --resume")
    else:
        (GPU / "target").mkdir(exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="rr-sweep-", dir=GPU / "target"))
    # Lock the directory itself, so inspection does not create files.
    fd = os.open(out, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Sweep already running in {out}")
        sweep(out, args)
    except KeyboardInterrupt:
        progress(f"Stopped. Resume with python3 tools/bench_roulette.py --resume {out}")
        raise SystemExit(130)
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
