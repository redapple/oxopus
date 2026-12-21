#!/usr/bin/env python3
"""Per-instruction sample counts for one function from `perf script -F ip,sym,symoff` output.

usage: perf_asm.py BINARY PERF_SCRIPT_TXT SYMBOL_REGEX [--min N]

Prints the function's disassembly (objdump, or $OBJDUMP) with the samples that landed on each
instruction, then the 30 hottest instructions. Samples skid to the instruction after a stall, so
read a hot instruction together with the one before it.
"""
import collections
import os
import re
import subprocess
import sys


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    binary, txt, pat = sys.argv[1:4]
    min_n = int(sys.argv[sys.argv.index("--min") + 1]) if "--min" in sys.argv else 1
    rx = re.compile(pat)
    line_re = re.compile(r"^\s*([0-9a-f]+)\s+(.+)\+0x([0-9a-f]+)\s*$")
    counts = collections.Counter()
    sym = None
    for line in open(txt, errors="replace"):
        m = line_re.match(line)
        if not m or not rx.search(m.group(2)):
            continue
        sym = sym or m.group(2)
        if m.group(2) == sym:
            counts[int(m.group(3), 16)] += 1
    if not sym:
        print(f"no samples in a symbol matching {pat!r}")
        return
    nm = subprocess.run([os.environ.get("NM", "nm"), "-S", binary], capture_output=True, text=True).stdout
    start = size = None
    for l in nm.splitlines():
        c = l.split()
        if len(c) == 4 and c[3] == sym:
            start, size = int(c[0], 16), int(c[1], 16)
    if start is None:
        print(f"{sym} not found by nm")
        return
    counts = collections.Counter({start + o: n for o, n in counts.items()})
    objdump = os.environ.get("OBJDUMP", "objdump")
    dis = subprocess.run([objdump, "-d", "--no-show-raw-insn", f"--start-address={start:#x}",
                          f"--stop-address={start + size:#x}", binary], capture_output=True, text=True).stdout
    total = sum(counts.values())
    print(f"{sym}: {total} samples")
    rows = []
    for line in dis.splitlines():
        m = re.match(r"\s+([0-9a-f]+):\t(.*)", line)
        if m:
            a = int(m.group(1), 16)
            rows.append((a, counts.get(a, 0), m.group(2).replace("\t", " ")))
    for a, n, ins in rows:
        if n >= min_n:
            print(f"{n:6} {100.0 * n / total:5.1f}%  {a:x}  {ins[:90]}")
    print("== hottest (with the instruction before)")
    order = sorted(range(len(rows)), key=lambda i: -rows[i][1])[:30]
    for i in order:
        a, n, ins = rows[i]
        prev = rows[i - 1][2][:60] if i else ""
        print(f"{n:6} {100.0 * n / total:5.1f}%  {a:x}  {ins[:60]:60}  <- {prev}")


if __name__ == "__main__":
    main()
