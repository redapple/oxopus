#!/usr/bin/env python3
"""SILK-layer parity sweep: `silkunit encode` (oxopus) vs `tools/silk_ref.c` (libopus
silk_Encode called directly, no Opus top level), byte for byte. See docs/FIXED_SILK_PLAN.md.

Use through `tools/enc_sweep.sh silk-fix [options]` (it builds first), or directly:

  silk_sweep.py [--ref fix|flt|stock] [--quick] [--sample N] [--seed K] [--secs S] [--jobs N]

  --ref fix    (default) oxopus with OXOPUS_SILK_FIXED=1 vs silk_ref_fix: the plain-C
               OPUS_FIXED_POINT build of libopus 1.6.1, the contract of the fixed SILK analysis
  --ref flt    oxopus's default float analysis vs silk_ref_flt (plain-C float build): checks
               the harness itself, must be 0 differences today
  --ref stock  C vs C: silk_ref_fix vs silk_ref_fix_stock (the fixed build with its run-time
               SSE4.1/AVX2/NEON integer kernels); 0 differences means one reference serves both
  --quick      a ~300-config subset (CI), the same one every run

OXOPUS_SILKUNIT picks the silkunit binary and OXOPUS_SWEEP_EMU a runner for it (e.g. an aarch64
build under "qemu-aarch64 -L /usr/aarch64-linux-gnu", for the NEON kernels).

Matrix: speech_01-04, sqam_27_castanets, pink (first S s, default 3), int16 at 48 kHz,
mono and stereo, internal 8/12/16 kHz, 10/20/40/60 ms, 6/12/24/40 kb/s, complexity
0/2/5/8/10, CBR and VBR. Inputs are converted once to int16 under corpus/s16.
"""
import array
import concurrent.futures as cf
import itertools
import os
import random
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = os.path.join(ROOT, "corpus")
BIN = os.path.join(ROOT, "references", "bin")
SILKUNIT = os.environ.get("OXOPUS_SILKUNIT") or os.path.join(ROOT, "target", "release", "silkunit")
EMU = os.environ.get("OXOPUS_SWEEP_EMU", "").split()
NAMES = ["speech_01", "speech_02", "speech_03", "speech_04", "sqam_27_castanets", "pink"]


def die(msg):
    print(msg, file=sys.stderr)
    sys.exit(2)


def s16_input(name, ch, secs):
    sfx = "m" if ch == 1 else "s"
    src = next((p for p in (os.path.join(CORPUS, d, f"{name}_{sfx}.f32") for d in ("f32", "syn")) if os.path.exists(p)), None)
    if not src:
        return None
    d = os.path.join(CORPUS, "s16")
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, f"{name}_{sfx}_{secs}s.s16")
    if not os.path.exists(out):
        a = array.array("f")
        with open(src, "rb") as f:
            a.frombytes(f.read(secs * 48000 * ch * 4 if secs else -1))
        s = array.array("h", (max(-32768, min(32767, round(v * 32768))) for v in a))
        with open(out + ".tmp", "wb") as g:
            g.write(s.tobytes())
        os.replace(out + ".tmp", out)
    return out


def run(cmd, inp, env=None, emu=()):
    with open(inp, "rb") as f:
        p = subprocess.run(list(emu) + cmd, stdin=f, capture_output=True, env=env)
    return p.returncode, p.stdout, p.stderr.decode(errors="replace").strip()


def records(d):
    out, o = [], 0
    while o + 8 <= len(d):
        n = int.from_bytes(d[o + 4:o + 8], "little")
        out.append(d[o:o + 8 + n])
        o += 8 + n
    return out


def check(job):
    inp, args, ref = job
    a = [str(x) for x in args]
    if ref == "stock":
        left, right, env = [os.path.join(BIN, "silk_ref_fix")], [os.path.join(BIN, "silk_ref_fix_stock")], None
    else:
        left = [os.path.join(BIN, "silk_ref_" + ref)]
        right = [SILKUNIT, "encode"]
        env = dict(os.environ, OXOPUS_SILK_FIXED="1" if ref == "fix" else "0")
    rc1, c, e1 = run(left + a, inp)
    # OXOPUS_SWEEP_EMU (e.g. qemu-aarch64) runs only oxopus; the C references are native
    rc2, r, e2 = run(right + a, inp, env, EMU if ref != "stock" else ())
    tag = f"{os.path.basename(inp)} {' '.join(a)}"
    if rc1 or rc2:
        return False, f"FAIL {tag}: exit {rc1}/{rc2} {e1} {e2}".strip()
    if c == r:
        return True, None
    pc, pr = records(c), records(r)
    k = next((i for i in range(min(len(pc), len(pr))) if pc[i] != pr[i]), min(len(pc), len(pr)))
    return False, f"FAIL {tag}: {len(pc)} vs {len(pr)} packets, first difference in packet {k}"


def main():
    argv = sys.argv[1:]

    def opt(name, default, conv=int):
        if name in argv:
            i = argv.index(name)
            return conv(argv[i + 1])
        return default

    ref = opt("--ref", "fix", str)
    if ref not in ("fix", "flt", "stock"):
        die(__doc__)
    secs, jobs = opt("--secs", 3), opt("--jobs", os.cpu_count() or 2)
    sample, seed = opt("--sample", 0), opt("--seed", 1)
    if "--quick" in argv and not sample:
        sample = 300
    need = ["silk_ref_fix", "silk_ref_fix_stock"] if ref == "stock" else ["silk_ref_" + ref]
    for b in need:
        if not os.path.exists(os.path.join(BIN, b)):
            die(f"missing references/bin/{b} (run tools/setup_references.sh)")
    if ref != "stock" and not os.path.exists(SILKUNIT):
        die(f"missing {SILKUNIT} (cargo build --release --features devtools --bin silkunit)")
    jobs_l = []
    for ch in (1, 2):
        for name in NAMES:
            inp = s16_input(name, ch, secs)
            if not inp:
                continue
            for fs, ms, br, cx, cbr in itertools.product((8, 12, 16), (10, 20, 40, 60), (6000, 12000, 24000, 40000), (0, 2, 5, 8, 10), (0, 1)):
                jobs_l.append((inp, (fs, ms, cx, br, cbr, ch), ref))
    if not jobs_l:
        die("no inputs: run tools/fetch_corpus.sh (or tools/gen_signals.py for pink only)")
    if sample and sample < len(jobs_l):
        jobs_l = random.Random(seed).sample(jobs_l, sample)
    print(f"silk-fix --ref {ref}: {len(jobs_l)} configs")
    bad = 0
    with cf.ThreadPoolExecutor(jobs) as ex:
        for ok, msg in ex.map(check, jobs_l):
            if not ok:
                bad += 1
                if bad <= 20:
                    print(msg)
    print(f"{len(jobs_l) - bad}/{len(jobs_l)} equal" + ("" if not bad else f", {bad} differ"))
    sys.exit(1 if bad else 0)


main()
