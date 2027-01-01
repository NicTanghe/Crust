#!/usr/bin/env python3
"""Compare offline register allocation for Crust's render kernel."""
import argparse
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def measure(assembler, ptx, arch, cap, output, kernel):
    cmd = [assembler, "-v", f"-arch={arch}", "-o", str(output)]
    if cap:
        # Scope the limit to the selected kernel. Global --maxrregcount can be ignored
        # when PTX specifies the kernel launch dimensions.
        # A forced cap replaces the minimum-block hint in the temporary
        # copy only. Preserve the required block shape in either case.
        source, matches = re.subn(
            rf"(?m)^([ \t]*\.reqntid[^\n]*?)(?:\n[ \t]*\.minnctapersm \d+)?[ \t]*// @{kernel}[ \t]*$",
            rf"\g<1>\n.maxnreg {cap}",
            ptx.read_text(),
        )
        if matches != 1:
            raise SystemExit(f"Expected one {kernel} launch directive in the generated PTX")
        ptx = output.with_suffix(".ptx")
        ptx.write_text(source)
    result = subprocess.run(cmd + [str(ptx)], capture_output=True, text=True)
    log = result.stdout + result.stderr
    if result.returncode:
        raise SystemExit(log)
    # Include helper functions compiled for this entry point. Most spill
    # instructions can be in integrate() rather than the entry itself.
    section = log.partition(f"Compiling entry function '{kernel}'")[2]
    section = section.partition("Compiling entry function")[0]
    used = re.search(r"Used (\d+) registers", section)
    usage = re.findall(
        r"(\d+) bytes stack frame,\s*(\d+) bytes spill stores,\s*(\d+) bytes spill loads",
        section,
    )
    if not used or not usage or f"Function properties for {kernel}" not in section:
        raise SystemExit(f"Could not read {kernel} resource usage from ptxas:\n{log}")
    registers = int(used[1])
    if cap and registers > cap:
        raise SystemExit(f"ptxas ignored cap {cap}, allocated {registers} registers")
    stores = sum(int(row[1]) for row in usage)
    loads = sum(int(row[2]) for row in usage)
    return registers, int(usage[0][0]), stores, loads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", choices=["render", "render_mtlx", "render_constant", "resume_constant"], default="render")
    parser.add_argument("--arch", default="sm_86", help="Target architecture (default RTX 3070)")
    parser.add_argument("--caps", nargs="+", type=int, default=[192, 128, 96, 80])
    args = parser.parse_args()
    if any(not 1 <= c <= 255 for c in args.caps):
        parser.error("register caps must be in 1..255")
    ptx = ROOT / "target/oxide/crust_gpu.ptx"
    if not ptx.is_file():
        parser.error("run cargo oxide build from gpu/ first")
    # cargo oxide test writes its own kernel bundle to the same PTX path.
    if ".entry query(" in ptx.read_text():
        parser.error("test PTX found. Run touch src/main.rs && cargo oxide build from gpu/")
    assembler = shutil.which("ptxas") or "/usr/local/cuda/bin/ptxas"
    if not Path(assembler).is_file():
        parser.error("add the CUDA Toolkit bin directory to PATH")
    print(f"Offline ptxas resource usage for {args.kernel} on {args.arch}\n")
    print("| Cap | Registers/thread | Stack bytes | Spill store bytes | Spill load bytes |")
    print("|---|---:|---:|---:|---:|")
    with tempfile.TemporaryDirectory() as tmp:
        for cap in [None, *dict.fromkeys(args.caps)]:
            row = measure(assembler, ptx, args.arch, cap, Path(tmp) / "test.cubin", args.kernel)
            print("| " + " | ".join(map(str, [cap or "Default", *row])) + " |", flush=True)


if __name__ == "__main__":
    main()
