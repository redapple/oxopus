#!/usr/bin/env python3
"""Stand-in for the test corpus on CI runners: ci_corpus.py music_s.f32 speech_m.f32 [corpus-dir]

The corpus (tools/fetch_corpus.sh) comes from a private repository and must not get into public
caches or artifacts. This cuts the two clips of the CI-only release (30 s of stereo music, 60 s of
mono speech, 48 kHz f32le) into corpus/f32 files under the names that tools/enc_sweep.py asks for,
so its matrices apply. The names do not say what is in the files.
"""
import array, os, sys

RATE = 48000


def load(path):
    a = array.array("f")
    with open(path, "rb") as f:
        a.frombytes(f.read())
    return a


def save(path, a):
    with open(path, "wb") as f:
        f.write(array.array("f", a).tobytes())


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    assert sys.byteorder == "little"
    music, speech = load(sys.argv[1]), load(sys.argv[2])
    out = os.path.join(sys.argv[3] if len(sys.argv) > 3 else "corpus", "f32")
    os.makedirs(out, exist_ok=True)
    n = 10 * RATE
    for i, name in enumerate(("sqam_69_abba", "sqam_60_piano_schubert", "sqam_27_castanets")):
        s = music[2 * n * i : 2 * n * (i + 1)]
        assert len(s) == 2 * n, "music clip too short"
        save(os.path.join(out, name + "_s.f32"), s)
        save(os.path.join(out, name + "_m.f32"), [0.5 * (a + b) for a, b in zip(s[::2], s[1::2])])
    n = 15 * RATE
    for i in range(4):
        m = speech[n * i : n * (i + 1)]
        assert len(m) == n, "speech clip too short"
        save(os.path.join(out, f"speech_0{i + 1}_m.f32"), m)
        s = array.array("f", bytes(8 * n))
        s[::2] = s[1::2] = m
        save(os.path.join(out, f"speech_0{i + 1}_s.f32"), s)
    print(f"{out}: {len(os.listdir(out))} files")


main()
