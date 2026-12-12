"""Reads the heap samples that memheap.so writes, and shows where the engine's memory is.

    python memheap.py ENGINE FILE.heap [EARLIER.heap]   [--top 25] [--depth 6]

Without EARLIER: the call stacks that hold the most live memory in FILE.
With EARLIER: the call stacks whose live memory grew most between the two files, which is the
place to look for a leak (a cache that is still filling up shows too, but it stops growing).

The numbers are estimates: TCMalloc samples one block in every <period> bytes of allocation,
and a sampled block stands for (period / its size) blocks of that size.
"""
import argparse
import bisect
import collections
import math
import re
import subprocess

LINE = re.compile(r"^\s*(\d+):\s*(\d+)\s*\[\s*\d+:\s*\d+\]\s*@((?:\s+0x[0-9a-f]+)+)")
# Frames that only hand memory out, so they never say who wanted it: the allocator, the C++ runtime, and
# the allocator templates of the standard library (in the engine's own code).
RUNTIME_LIBS = ("libtcmalloc", "libstdc++", "libc.so", "libgcc_s")
ALLOCATOR_FUNCTIONS = ("tc_", "operator new", "operator delete", "__gnu_cxx::new_allocator", "std::allocator",
                       "std::__new_allocator", "std::allocator_traits", "__libc_")


def read_symbols(engine):
    """Sorted (address, name) of the functions of the engine, from nm."""
    out = subprocess.run(["nm", "-C", "--defined-only", "-n", engine], capture_output=True, text=True,
                         errors="replace").stdout
    addresses, names = [], []
    for line in out.splitlines():
        parts = line.split(" ", 2)
        if len(parts) == 3 and parts[1] in "tTwW":
            addresses.append(int(parts[0], 16))
            names.append(parts[2])
    return addresses, names


def read_sample(path):
    """-> (period, [(count, bytes, [addresses])], [(start, end, offset, file)])"""
    text = open(path, errors="replace").read()
    period = int(re.search(r"heap_v2/(\d+)", text).group(1))
    stacks, maps = [], []
    in_maps = False
    for line in text.splitlines():
        if line.startswith("MAPPED_LIBRARIES"):
            in_maps = True
            continue
        if in_maps:
            parts = line.split(None, 5)
            if len(parts) == 6 and "-" in parts[0]:
                a, b = parts[0].split("-")
                maps.append((int(a, 16), int(b, 16), int(parts[2], 16), parts[5].strip()))
            continue
        m = LINE.match(line)
        if m:
            stacks.append((int(m.group(1)), int(m.group(2)), [int(x, 16) for x in m.group(3).split()]))
    return period, stacks, maps


def estimate(count, size_sum, period):
    """Live bytes that the sampled blocks stand for."""
    size = size_sum / count
    return count * size / (1.0 - math.exp(-size / period))


def frame_name(address, maps, symbols, engine):
    for start, end, offset, path in maps:
        if start <= address < end:
            if path == engine or path.endswith("/" + engine.rsplit("/", 1)[-1]):
                base = start - offset
                k = bisect.bisect_right(symbols[0], address - 1 - base) - 1
                return symbols[1][k] if k >= 0 else "?"
            return "[" + path.rsplit("/", 1)[-1] + "]"
    return "?"


def hands_out_memory(name):
    if name.startswith("["):
        return any(lib in name for lib in RUNTIME_LIBS)
    return name.startswith(ALLOCATOR_FUNCTIONS)


def stack_key(stack, maps, symbols, engine, depth):
    names = [frame_name(a, maps, symbols, engine) for a in stack]
    names = [n for n in names if not hands_out_memory(n)] or names
    return tuple(n[:110] for n in names[:depth])


def totals(path, symbols, engine, depth):
    period, stacks, maps = read_sample(path)
    result = collections.Counter()
    for count, size_sum, stack in stacks:
        result[stack_key(stack, maps, symbols, engine, depth)] += estimate(count, size_sum, period)
    return result


def show(key, value, extra=""):
    print(f"{value / 2**20:9.1f} MB{extra}  " + "\n               <- ".join(key))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine")
    ap.add_argument("heap")
    ap.add_argument("earlier", nargs="?")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--depth", type=int, default=6)
    args = ap.parse_args()
    symbols = read_symbols(args.engine)
    now = totals(args.heap, symbols, args.engine, args.depth)
    print(f"{args.heap}: {sum(now.values()) / 2**30:.2f} GB live in the sampled blocks")
    if args.earlier is None:
        for key, value in now.most_common(args.top):
            show(key, value)
        return
    before = totals(args.earlier, symbols, args.engine, args.depth)
    print(f"{args.earlier}: {sum(before.values()) / 2**30:.2f} GB")
    grown = sorted(((now[k] - before.get(k, 0.0), k) for k in now), reverse=True)
    for delta, key in grown[:args.top]:
        show(key, delta, f"  (now {now[key] / 2**20:.1f} MB)")


if __name__ == "__main__":
    main()
