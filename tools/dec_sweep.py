#!/usr/bin/env python3
"""Decoder parity sweep: oxopus `decode` vs libopus `refdec`, sample for sample.

    tools/dec_sweep.sh [--sample N] [--secs S] [--jobs N] [--seed K]

Each input of corpus/f32 and corpus/syn is encoded by libopus (references/bin/enc_ref) in every
coding mode, frame size and a range of rates, then decoded by plain-C libopus and by oxopus, with
SIMD and with OXOPUS_NO_SIMD=1. The f32 output must be the same bytes.
"""
import concurrent.futures as cf
import os, random, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = os.path.join(ROOT, "corpus")
BIN = os.path.join(ROOT, "references", "bin")
DECODE = os.path.join(ROOT, "target", "release", "decode")

# bitrate, frame ms, rate mode, options of enc_ref
CASES = [
    # CELT
    ("24000", "2.5", "cbr", ""), ("64000", "2.5", "vbr", ""), ("96000", "5", "vbr", ""), ("128000", "10", "cvbr", ""),
    ("32000", "20", "vbr", ""), ("64000", "20", "vbr", ""), ("128000", "20", "cvbr", ""), ("256000", "20", "vbr", ""),
    ("510000", "20", "cbr", ""), ("48000", "20", "vbr", "bw=swb"), ("24000", "10", "vbr", "bw=wb"), ("64000", "20", "vbr", "fcsw=7"),
    # what the encoder chooses by itself
    ("12000", "20", "vbr", "app=audio"), ("24000", "20", "vbr", "app=audio"), ("40000", "20", "vbr", "app=audio"),
    ("16000", "20", "vbr", "app=audio brsw=7:64000"),
    # SILK
    ("10000", "10", "vbr", "app=audio force=silk bw=nb"), ("14000", "20", "vbr", "app=audio force=silk bw=mb"),
    ("20000", "20", "vbr", "app=audio force=silk bw=wb"), ("24000", "60", "cbr", "app=audio force=silk bw=wb"),
    ("24000", "40", "vbr", "app=audio force=silk bw=wb fcsw=7"),
    # hybrid, and switches between the modes
    ("28000", "20", "vbr", "app=audio force=hybrid bw=swb"), ("32000", "10", "cbr", "app=audio force=hybrid bw=fb"),
    ("48000", "20", "vbr", "app=audio force=hybrid bw=fb fcsw=5"),
    ("32000", "20", "vbr", "app=audio force=silk bw=wb fmsw=3"), ("48000", "20", "vbr", "app=audio force=hybrid bw=fb fmsw=3"),
]


def run(cmd, **env):
    r = subprocess.run(cmd, capture_output=True, env={**os.environ, **env}, timeout=1800)
    return r.returncode, r.stderr.decode(errors="replace")[-300:]


def one(job, secs):
    inp, ch, (br, ms, mode, extra) = job
    name = f"{os.path.basename(inp)[:-4]} {br} {ms} ms {mode} {extra}".rstrip()
    with tempfile.TemporaryDirectory() as d:
        pcm, pkts, ref, ours = (os.path.join(d, n) for n in ("in.f32", "a.pkts", "ref.f32", "ours.f32"))
        with open(inp, "rb") as f, open(pcm, "wb") as g:
            g.write(f.read(secs * 48000 * ch * 4))
        code, err = run([os.path.join(BIN, "enc_ref"), pcm, pkts, str(ch), br, "10", ms] + ([] if mode == "cbr" else [mode]) + extra.split())
        if code:
            return 0, [f"FAIL {name}: enc_ref exit {code}: {err}"]
        code, err = run([os.path.join(BIN, "refdec"), pkts, ref])
        want = open(ref, "rb").read()
        if code or not want:
            return 0, [f"FAIL {name}: refdec exit {code}, {len(want)} bytes: {err}"]
        bad = []
        for simd in ("", "1"):
            tag = name + (" [scalar]" if simd else "")
            if os.path.exists(ours):
                os.remove(ours)
            env = {"OXOPUS_NO_SIMD": simd} if simd else {}
            code, err = run([DECODE, "--raw", pkts, ours], **env)
            got = open(ours, "rb").read() if os.path.exists(ours) else b""
            if code:
                bad.append(f"FAIL {tag}: decode exit {code}: {err}")
            elif got != want:
                at = next((i for i in range(0, min(len(got), len(want)), 4) if got[i:i + 4] != want[i:i + 4]), min(len(got), len(want)))
                bad.append(f"FAIL {tag}: {len(got)} bytes for {len(want)}, first difference at {at / 384000:.3f} s")
        return 2 * len(want), bad


def main():
    a = sys.argv[1:]

    def opt(name, default):
        if name not in a:
            return default
        i = a.index(name)
        v = int(a[i + 1])
        del a[i:i + 2]
        return v

    sample, secs, jobs, seed = opt("--sample", 0), opt("--secs", 10), opt("--jobs", os.cpu_count()), opt("--seed", 1)
    if a:
        sys.exit(__doc__)
    work = []
    for sub in ("f32", "syn"):
        d = os.path.join(CORPUS, sub)
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            if f.endswith(("_m.f32", "_s.f32")) and not f.startswith("bad_"):
                work += [(os.path.join(d, f), 1 if f.endswith("_m.f32") else 2, c) for c in CASES]
    if not work:
        sys.exit("no corpus: run tools/fetch_corpus.sh or tools/gen_signals.py")
    if sample and sample < len(work):
        work = random.Random(seed).sample(work, sample)
    t0, total, fails = time.time(), 0, 0
    print(f"== {len(work)} streams, SIMD and scalar", flush=True)
    with cf.ThreadPoolExecutor(jobs) as ex:
        for i, (n, bad) in enumerate(ex.map(lambda w: one(w, secs), work), 1):
            total += n
            fails += len(bad)
            for b in bad:
                print(b, flush=True)
            if i % 200 == 0:
                print(f"   {i}/{len(work)} ({fails} failures)", flush=True)
    print(f"{len(work)} streams, {total / 1e9:.2f} GB compared, {fails} failures, {time.time() - t0:.0f} s")
    sys.exit(1 if fails else 0)


main()
