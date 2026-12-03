#!/usr/bin/env python3
"""Synthetic test signals for encoder/decoder sweeps (pure Python, no numpy).

    tools/gen_signals.py [outdir]        # default: corpus/syn

Writes 48 kHz interleaved f32le files, `<name>_m.f32` (mono) and
`<name>_s.f32` (stereo, independent channels where the signal is random).
Fixed seeds: the output is a pure function of this file (and libm's sin/exp
for the tonal signals, which only matters at the last ulp).

Parity inputs (every file is valid for comparing against libopus):
  silence, dc, square_full, clip2 (amplitude 2.0), white, pink, sweep,
  impulses, tone_m90 (-90 dBFS), denormal (1e-40 range noise), burst
  (1 s silence -> loud transient -> silence)
Stereo-only: lr_same (L=R), lr_neg (L=-R), hard_left (R=0)
Robustness only (not for parity; libopus behaviour is undefined or
implementation specific): bad_nan, bad_inf, bad_huge
"""
import array
import math
import os
import random
import sys

FS = 48000
N = FS * 3  # 3 s


def pink(rng, n):
    # Paul Kellet's economy pink filter
    b0 = b1 = b2 = 0.0
    out = []
    for _ in range(n):
        w = rng.uniform(-1, 1)
        b0 = 0.99765 * b0 + w * 0.0990460
        b1 = 0.96300 * b1 + w * 0.2965164
        b2 = 0.57000 * b2 + w * 1.0526913
        out.append((b0 + b1 + b2 + w * 0.1848) * 0.11)
    return out


def sweep(n):
    f0, f1 = 20.0, 24000.0
    k = math.log(f1 / f0)
    T = n / FS
    out = []
    for i in range(n):
        t = i / FS
        ph = 2 * math.pi * f0 * T / k * (math.exp(k * t / T) - 1)
        out.append(0.5 * math.sin(ph))
    return out


def mono_signals(seed):
    r = random.Random(seed)
    s = {}
    s["silence"] = [0.0] * N
    s["dc"] = [0.25] * N
    s["square_full"] = [0.988 if (i // 50) % 2 == 0 else -0.988 for i in range(N)]  # -0.1 dBFS
    s["clip2"] = [2.0 * math.sin(2 * math.pi * 997 * i / FS) for i in range(N)]
    s["white"] = [r.uniform(-0.5, 0.5) for _ in range(N)]
    s["pink"] = pink(r, N)
    s["sweep"] = sweep(N)
    s["impulses"] = [0.9 if i % 4800 == 0 else 0.0 for i in range(N)]
    s["tone_m90"] = [3.16e-5 * math.sin(2 * math.pi * 1000 * i / FS) for i in range(N)]
    s["denormal"] = [r.uniform(-1, 1) * 1e-40 for _ in range(N)]
    burst = [0.0] * N
    for i in range(FS, FS + 2400):  # 50 ms of loud noise
        burst[i] = r.uniform(-0.9, 0.9)
    s["burst"] = burst
    return s


def write(path, chans):
    n = len(chans[0])
    a = array.array("f", [0.0]) * (n * len(chans))
    for c, x in enumerate(chans):
        a[c::len(chans)] = array.array("f", x)
    if sys.byteorder != "little":
        a.byteswap()
    with open(path, "wb") as f:
        a.tofile(f)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "corpus", "syn")
    os.makedirs(out, exist_ok=True)
    left = mono_signals(1)
    right = mono_signals(2)
    for name in left:
        write(os.path.join(out, f"{name}_m.f32"), [left[name]])
        write(os.path.join(out, f"{name}_s.f32"), [left[name], right[name]])
    p = lambda n: os.path.join(out, n)
    write(p("lr_same_s.f32"), [left["pink"], left["pink"]])
    write(p("lr_neg_s.f32"), [left["pink"], [-x for x in left["pink"]]])
    write(p("hard_left_s.f32"), [left["pink"], [0.0] * N])
    # robustness-only inputs
    for name, v in (("bad_nan", float("nan")), ("bad_inf", float("inf")), ("bad_huge", 3.0e38)):
        x = list(left["pink"][:FS])
        for i in range(1000, FS, 997):
            x[i] = v
        write(p(f"{name}_m.f32"), [x])


if __name__ == "__main__":
    main()
