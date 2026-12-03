#!/usr/bin/env python3
"""Compare two OPUS_DBG traces (C reference vs oxopus) tag by tag.

    tools/trace_cmp.py ref.trace oxopus.trace [--ignore tag,tag]

Each line is `tag: v v v ...`. Lines are grouped by tag (order of
occurrence within a tag is kept, order between tags is ignored, since the two
implementations need not print in the same order). Reports the first
differing occurrence per tag (frame index, element index, both values) and
exits 1 on any difference. Float dumps are hex bit patterns, so there is no
tolerance: a one-ulp difference is reported.
"""
import sys
from collections import defaultdict


def load(path):
    d = defaultdict(list)
    with open(path, errors="replace") as f:
        for line in f:
            tag, sep, rest = line.partition(":")
            if sep and tag.replace("_", "").isalnum():
                d[tag].append(rest.split())
    return d


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    ign = set()
    if "--ignore" in sys.argv:
        ign = set(sys.argv[sys.argv.index("--ignore") + 1].split(","))
        args = [a for a in args if a not in ign and "," not in a]
    a, b = load(args[0]), load(args[1])
    bad = 0
    for tag in sorted(set(a) | set(b)):
        if tag in ign:
            continue
        x, y = a.get(tag), b.get(tag)
        if x is None or y is None:
            print(f"{tag}: only in {'reference' if y is None else 'oxopus'} ({len(x or y)} lines)")
            bad += 1
            continue
        for i in range(min(len(x), len(y))):
            if x[i] != y[i]:
                j = next((k for k in range(min(len(x[i]), len(y[i]))) if x[i][k] != y[i][k]), min(len(x[i]), len(y[i])))
                print(f"{tag}: first diff at occurrence {i}, element {j}: ref={x[i][j:j+1]} oxopus={y[i][j:j+1]}"
                      f" (lengths {len(x[i])}/{len(y[i])})")
                bad += 1
                break
        else:
            if len(x) != len(y):
                print(f"{tag}: {len(x)} occurrences in reference, {len(y)} in oxopus")
                bad += 1
    print("trace: identical" if not bad else f"trace: {bad} tag(s) differ")
    sys.exit(1 if bad else 0)


main()
