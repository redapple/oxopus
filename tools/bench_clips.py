#!/usr/bin/env python3
"""Clips for arm-bench.yml and x86-bench.yml that the music and speech ones do not cover:
bench_clips.py music_s.f32 [outdir]

Cut from the stereo music clip (48 kHz f32le, 25 s or more), 15 s each:
  silence_s.f32  1 s of music, then digital silence. Filter states and `dc_reject`'s 1e-30 decay
                 to where products are denormal, which x86 computes in microcode.
  fade_s.f32     fade-out, 0 to -100 dB in 14 s, then digital silence
  quiet_s.f32    60 dB down
The last two are rounded to 16 bits without dither, as such passages come out of a 16-bit file.
"""
import array, os, sys

RATE = 48000
START, LEN = 10 * RATE, 15 * RATE  # frames


def save(path, a):
    with open(path, "wb") as f:
        f.write(array.array("f", a).tobytes())


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    assert sys.byteorder == "little"
    a = array.array("f")
    with open(sys.argv[1], "rb") as f:
        a.frombytes(f.read())
    a = a[2 * START : 2 * (START + LEN)]
    if len(a) != 2 * LEN:
        sys.exit("music clip too short")
    if max(map(abs, a[: 2 * RATE])) < 0.01:
        sys.exit("the cut starts in silence")
    out = sys.argv[2] if len(sys.argv) > 2 else "."

    def scaled(gain):
        """Frame i times gain(i), in steps of 2^-15."""
        g = [gain(i) * 32768.0 for i in range(LEN)]
        return (round(v * g[i >> 1]) / 32768.0 for i, v in enumerate(a))

    save(os.path.join(out, "silence_s.f32"), a[: 2 * RATE].tolist() + [0.0] * (2 * (LEN - RATE)))
    end = 14 * RATE
    save(os.path.join(out, "fade_s.f32"), scaled(lambda i: 10 ** (-5 * i / end) if i < end else 0.0))
    save(os.path.join(out, "quiet_s.f32"), scaled(lambda i: 1e-3))


main()
