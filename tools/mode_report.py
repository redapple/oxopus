#!/usr/bin/env python3
"""Which (item, bitrate) pairs libopus codes as SILK or hybrid with OPUS_APPLICATION_AUDIO.

    tools/mode_report.py [out.md] [--ms 20] [--cx 10] [--mode vbr] [-j N]

Runs the reference encoder (references/bin/enc_ref, app=audio) over every
corpus/f32 item, mono (_m) and stereo (_s), at opusenc-like settings, and counts
the TOC configs of the output: 0-11 SILK, 12-15 hybrid, 16-31 CELT. Writes a
Markdown table (Phase 8's target list); pairs that are all CELT are what Phase 6
already covers byte for byte.
"""
import argparse, os, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENC_REF = os.path.join(ROOT, "references", "bin", "enc_ref")
F32 = os.path.join(ROOT, "corpus", "f32")
RATES = (8000, 12000, 16000, 24000, 32000, 48000, 64000, 96000, 128000, 160000, 256000)


def count(path):
    silk = hyb = celt = 0
    with open(path, "rb") as f:
        d = f.read()
    i = 0
    while i + 4 <= len(d):
        n = struct.unpack_from("<I", d, i)[0]
        i += 4
        if n:
            cfg = d[i] >> 3
            if cfg < 12:
                silk += 1
            elif cfg < 16:
                hyb += 1
            else:
                celt += 1
        i += n
    return silk, hyb, celt


def run(job, a):
    item, ch, br = job
    inp = os.path.join(F32, f"{item}_{'m' if ch == 1 else 's'}.f32")
    with tempfile.NamedTemporaryFile(suffix=".pkts") as t:
        args = [ENC_REF, inp, t.name, str(ch), str(br), str(a.cx), a.ms] + ([a.mode] if a.mode != "cbr" else []) + ["app=audio"]
        r = subprocess.run(args, capture_output=True)
        if r.returncode:
            return job, None
        return job, count(t.name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", nargs="?", default="-")
    p.add_argument("--ms", default="20")
    p.add_argument("--cx", type=int, default=10)
    p.add_argument("--mode", default="vbr", choices=("cbr", "vbr", "cvbr"))
    p.add_argument("-j", type=int, default=os.cpu_count())
    a = p.parse_args()
    items = sorted({f[:-6] for f in os.listdir(F32) if f.endswith("_m.f32") and "speech_long" not in f})
    jobs = [(it, ch, br) for it in items for ch in (1, 2) for br in RATES]
    with ThreadPoolExecutor(a.j) as ex:
        res = dict(ex.map(lambda j: run(j, a), jobs))

    def cell(c):
        if c is None:
            return "err"
        s, h, e = c
        tot = s + h + e
        if s + h == 0:
            return "·"
        parts = []
        if s:
            parts.append(f"S{100 * s / tot:.0f}")
        if h:
            parts.append(f"H{100 * h / tot:.0f}")
        return " ".join(parts)

    out = [f"# SILK/hybrid frames chosen by libopus 1.6.1 (OPUS_APPLICATION_AUDIO)\n",
           f"Settings: {a.ms} ms frames, complexity {a.cx}, {a.mode.upper()}, full corpus items "
           f"(`tools/mode_report.py`). Cells give the share of SILK (S) and hybrid (H) packets in "
           f"percent; `·` means all packets are CELT, which Phase 6 already matches byte for byte.\n"]
    for ch in (1, 2):
        out.append(f"\n## {'Mono' if ch == 1 else 'Stereo'}\n")
        out.append("| item | " + " | ".join(f"{br // 1000}k" for br in RATES) + " |")
        out.append("|---|" + "---|" * len(RATES))
        for it in items:
            out.append(f"| {it} | " + " | ".join(cell(res[(it, ch, br)]) for br in RATES) + " |")
    # summary: highest bitrate at which each class still sees non-CELT frames
    out.append("\n## Highest bitrate with any SILK/hybrid packet\n")
    for ch in (1, 2):
        m = [br for (it, c, br), v in res.items() if c == ch and v and v[0] + v[1] > 0]
        out.append(f"- {'mono' if ch == 1 else 'stereo'}: {max(m) // 1000 if m else 0} kb/s")
    text = "\n".join(out) + "\n"
    if a.out == "-":
        sys.stdout.write(text)
    else:
        open(a.out, "w").write(text)


main()
