#!/usr/bin/env python3
"""Compare offline register allocation for Crust's render kernel."""
import argparse
from contextlib import contextmanager, nullcontext
import ctypes as ct
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def occupancy(arch, kernel, ptx):
    """Query the driver's residency limit for each assembled kernel on device 0."""
    try:
        cuda = ct.CDLL("libcuda.so.1")
    except OSError as error:
        raise SystemExit(f"--occupancy requires the NVIDIA driver: {error}") from error

    def call(fn, *args):
        status = fn(*args)
        if status:
            raise SystemExit(f"{fn.__name__} returned CUDA error {status}")

    def attribute(index):
        value = ct.c_int()
        call(cuda.cuDeviceGetAttribute, ct.byref(value), index, device)
        return value.value

    # These transport kernels launch with zero dynamic shared memory.
    shape = re.search(
        rf"(?m)^\.reqntid (\d+), 1, 1(?:\n\.minnctapersm \d+)?[ \t]*// @{kernel}$",
        ptx.read_text(),
    )
    if not shape:
        raise SystemExit(f"Cannot determine the 1D block size for {kernel}")
    threads = int(shape[1])
    call(cuda.cuInit, 0)
    device = ct.c_int()
    call(cuda.cuDeviceGet, ct.byref(device), 0)
    # CUdevice_attribute values from cuda.h.
    native = f"sm_{attribute(75)}{attribute(76)}"
    if arch != native:
        raise SystemExit(f"--occupancy requires --arch {native} for CUDA device 0")
    max_threads = attribute(39)  # MAX_THREADS_PER_MULTIPROCESSOR

    def query(path):
        module, function, blocks = ct.c_void_p(), ct.c_void_p(), ct.c_int()
        call(cuda.cuModuleLoad, ct.byref(module), bytes(path))
        try:
            call(cuda.cuModuleGetFunction, ct.byref(function), module, kernel.encode())
            call(cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor,
                 ct.byref(blocks), function, threads, ct.c_size_t(0))
            return blocks.value, f"{blocks.value * threads / max_threads:.1%}"
        finally:
            call(cuda.cuModuleUnload, module)

    context = ct.c_void_p()
    call(cuda.cuDevicePrimaryCtxRetain, ct.byref(context), device)
    try:
        call(cuda.cuCtxPushCurrent_v2, context)
        try:
            yield query
        finally:
            call(cuda.cuCtxPopCurrent_v2, ct.byref(context))
    finally:
        call(cuda.cuDevicePrimaryCtxRelease_v2, device)


def measure(assembler, ptx, arch, cap, output, kernel):
    cmd = [assembler, "-v", "-e", kernel, f"-arch={arch}", "-o", str(output)]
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
    parser.add_argument("--kernel", choices=["render", "render_mtlx", "render_mtlx_128", "render_constant", "resume_constant"], default="render")
    parser.add_argument("--arch", default="sm_86", help="Target architecture (default RTX 3070)")
    parser.add_argument("--caps", nargs="+", type=int, default=[192, 128, 96, 80])
    parser.add_argument("--occupancy", action="store_true",
                        help="Query theoretical occupancy on CUDA device 0 (Linux)")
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
    probe = occupancy(args.arch, args.kernel, ptx) if args.occupancy else nullcontext()
    with tempfile.TemporaryDirectory() as tmp, probe as query:
        output = Path(tmp) / "test.cubin"
        print(f"ptxas resource usage for {args.kernel} on {args.arch}\n")
        columns = ["Cap", "Registers/thread", "Stack bytes", "Spill store bytes", "Spill load bytes"]
        if query:
            columns.extend(["Blocks/SM", "Theoretical occupancy"])
        print("| " + " | ".join(columns) + " |")
        print("|---|" + "---:|" * (len(columns) - 1))
        for cap in [None, *dict.fromkeys(args.caps)]:
            row = measure(assembler, ptx, args.arch, cap, output, args.kernel)
            if query:
                row += query(output)
            print("| " + " | ".join(map(str, [cap or "Default", *row])) + " |", flush=True)


if __name__ == "__main__":
    main()
