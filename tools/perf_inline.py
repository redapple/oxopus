#!/usr/bin/env python3
"""Inline-aware split of a perf profile (PLAN.md phase 9, round 8, step 1).

perf attributes every sample to the out-of-line symbol, so a function that inlines most of
its callees (`encode_frame`) shows up as one opaque number. This symbolizes each sample
address with its inline chain (llvm-symbolizer, needs line tables) and reports, for the
samples inside SYMBOL:

  - by callee: the function inlined directly into SYMBOL (and the SYMBOL line it is called
    from), i.e. what an un-inlined build would show as children;
  - by callee > callee: one level further down;
  - by leaf: the innermost oxopus function (std/core frames skipped);
  - by line: the innermost oxopus source line.

Usage:
  perf script -i x.data -F ip,sym,symoff > x.txt
  python3 -I tools/perf_inline.py BINARY x.txt [SYMBOL_REGEX] [--top N]

The binary must be the one perf ran, built with line tables (`--profile profiling`, or
`CARGO_PROFILE_RELEASE_DEBUG=line-tables-only` plus `CARGO_PROFILE_RELEASE_STRIP=none`).
"""
import collections
import json
import os
import re
import shutil
import subprocess
import sys


def symbolizer():
    for c in ("llvm-symbolizer", "llvm-symbolizer-18", "llvm-symbolizer-19", "llvm-symbolizer-17"):
        if shutil.which(c):
            return c
    sys.exit("llvm-symbolizer not found (apt install llvm)")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    top = 40
    if "--top" in sys.argv:
        top = int(sys.argv[sys.argv.index("--top") + 1])
        args = [a for a in args if a != str(top)]
    if len(args) < 2:
        sys.exit(__doc__)
    binary, script = args[0], args[1]
    pat = re.compile(args[2] if len(args) > 2 else r"encode_frame")

    # file addresses of all text symbols by (mangled or demangled) name, to turn runtime IPs into
    # file addresses (PIE bias); perf prints either form depending on its demangler. A pattern
    # matches perf's name or the demangled name of the same address.
    addr, demangled = {}, {}
    for flags in ([], ["-C"]):
        nm = subprocess.run(["nm", *flags, binary], capture_output=True, text=True, check=True).stdout
        for l in nm.splitlines():
            c = l.split(None, 2)
            if len(c) == 3 and c[1] in "tTwW":
                addr.setdefault(c[2], int(c[0], 16))
                if flags:
                    demangled.setdefault(int(c[0], 16), c[2])
    if not any(pat.search(n) or pat.search(demangled.get(a, "")) for n, a in addr.items()):
        sys.exit(f"no symbol matching {pat.pattern} in {binary}")

    def wanted(sym):
        return bool(pat.search(sym) or (sym in addr and pat.search(demangled.get(addr[sym], ""))))

    line_re = re.compile(r"^\s*([0-9a-f]+)\s+(.+)\+0x([0-9a-f]+)\s*$")
    ips = collections.Counter()
    bias = None
    total = 0
    for l in open(script):
        m = line_re.match(l)
        if not m:
            continue
        total += 1
        ip, sym, off = int(m.group(1), 16), m.group(2), int(m.group(3), 16)
        if not wanted(sym):
            continue
        if bias is None and sym in addr:
            bias = ip - off - addr[sym]
        ips[ip] += 1
    if bias is None:
        sys.exit(f"perf's symbol names for {pat.pattern} not found by nm")
    ips = collections.Counter({ip - bias: c for ip, c in ips.items()})
    if not ips:
        sys.exit(f"no samples in a symbol matching {pat.pattern} ({total} samples read)")
    n = sum(ips.values())

    addrs = sorted(ips)
    out = subprocess.run([symbolizer(), "--output-style=JSON", "--inlines", "--demangle", "-e", binary],
                         input="".join(f"0x{a:x}\n" for a in addrs), capture_output=True, text=True, check=True).stdout
    chains = {}
    for a, l in zip(addrs, (l for l in out.splitlines() if l.strip())):
        frames = json.loads(l)["Symbol"]  # innermost first
        chains[a] = [(f["FunctionName"], os.path.basename(f["FileName"]) if f["FileName"] else "?", f["Line"],
                      "/rustc/" not in f["FileName"] and "/library/" not in f["FileName"]) for f in frames]

    def ours(f):
        return f[3]

    def short(name):
        name = re.sub(r"<oxopus::(\w+::)*(\w+)(<[^>]*>)?>::", r"\2::", name)
        return re.sub(r"\boxopus::", "", name)

    callee, callee2, leaf, line = (collections.Counter() for _ in range(4))
    for a, c in ips.items():
        ch = chains[a]
        outer = ch[-1]
        if len(ch) == 1:
            callee[f"(self) {outer[1]}:{outer[2]}"] += c
        else:
            child = ch[-2]
            callee[f"{short(child[0])}   <- {outer[1]}:{outer[2]}"] += c
            own = [f for f in ch[:-1] if ours(f)]
            sub = short(own[-2][0]) if len(own) > 1 else "(self)"
            callee2[f"{short(child[0])} > {sub}"] += c
        inner = next((f for f in ch if ours(f)), ch[0])
        leaf[short(inner[0])] += c
        line[f"{inner[1]}:{inner[2]}  {short(inner[0])}"] += c

    print(f"{n} samples in {pat.pattern} ({100 * n / max(total, 1):.1f}% of {total})")
    for title, cnt in (("by callee inlined into the symbol (<- call site)", callee),
                       ("by callee > its inlined callee", callee2),
                       ("by innermost oxopus function", leaf),
                       ("by innermost oxopus line", line)):
        print(f"\n== {title}")
        acc = 0
        for k, v in cnt.most_common(top):
            acc += v
            print(f"{v:7d} {100 * v / n:5.1f}% {100 * acc / n:5.1f}%  {k[:140]}")


if __name__ == "__main__":
    main()
