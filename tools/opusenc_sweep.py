#!/usr/bin/env python3
"""oxenc vs opusenc, file for file (Phase 7).

    tools/opusenc_sweep.sh [quick|full] [-j N] [--items a,b] [--keep]

Inputs (made once in corpus/opusenc/): every SQAM original (44.1 kHz stereo
16-bit), its mono version ((L+R)>>1), and 48 kHz versions of both (16-bit,
from corpus/f32). Each goes through opusenc (references/bin/opusenc) and oxenc
with --serial 1 and the same flags. All pages except page 1 (OpusTags, where
oxenc names itself) must be identical.

oxenc exits with 3 when libopus would code a SILK or hybrid frame (Phase 8).
That counts as "unsupported" only if opusenc's file does contain such a frame;
otherwise it is a failure.

On a mismatch the report says where the first difference is: OpusHead, a page
header (flags, granule, sequence, lacing) or a packet (index in the stream).
"""
import argparse, hashlib, itertools, os, struct, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OPUSENC = os.path.join(ROOT, "references", "bin", "opusenc")
OXENC = os.path.join(ROOT, "target", "release", "oxenc")
CORPUS = os.path.join(ROOT, "corpus")
WORK = os.path.join(CORPUS, "opusenc")
CACHE = os.path.join(CORPUS, "refcache", "opusenc")


def wav_bytes(pcm, rate, ch):
    """16-bit PCM WAV (int16 interleaved array)."""
    data = pcm.astype("<i2").tobytes()
    fmt = struct.pack("<HHIIHH", 1, ch, rate, rate * ch * 2, ch * 2, 16)
    return b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", len(data)) + data


def read_wav16(path):
    d = open(path, "rb").read()
    i = 12
    rate = ch = None
    while i < len(d):
        cid, n = d[i:i + 4], struct.unpack_from("<I", d, i + 4)[0]
        if cid == b"fmt ":
            ch, rate = struct.unpack_from("<HI", d, i + 10)
        if cid == b"data":
            return np.frombuffer(d[i + 8:i + 8 + n], dtype="<i2"), rate, ch
        i += 8 + n + (n & 1)
    raise ValueError(path)


def make_inputs(items):
    os.makedirs(WORK, exist_ok=True)
    out = []
    for it in items:
        orig = os.path.join(CORPUS, "orig", it + ".wav")
        if it.startswith("speech_"):
            # 16 kHz mono originals: the 16 kHz file itself plus 48 kHz mono/stereo versions
            names = {f"{it}_16m": None, f"{it}_48s": None, f"{it}_48m": None}
            if not all(os.path.exists(os.path.join(WORK, n + ".wav")) for n in names):
                x, rate, ch = read_wav16(orig)
                assert rate == 16000 and ch == 1, (orig, rate, ch)
                open(os.path.join(WORK, f"{it}_16m.wav"), "wb").write(wav_bytes(x.reshape(-1), 16000, 1))
                for sfx, c in (("s", 2), ("m", 1)):
                    f48 = np.fromfile(os.path.join(CORPUS, "f32", f"{it}_{sfx}.f32"), dtype="<f4")
                    pcm = np.clip(np.round(f48 * 32768), -32768, 32767).astype(np.int32)
                    open(os.path.join(WORK, f"{it}_48{sfx}.wav"), "wb").write(wav_bytes(pcm.reshape(-1), 48000, c))
            out += [os.path.join(WORK, n + ".wav") for n in names]
            continue
        names = {f"{it}_441s": None, f"{it}_441m": None, f"{it}_48s": None, f"{it}_48m": None}
        if not all(os.path.exists(os.path.join(WORK, n + ".wav")) for n in names):
            x, rate, ch = read_wav16(orig)
            assert rate == 44100 and ch == 2, (orig, rate, ch)
            s = x.reshape(-1, 2).astype(np.int32)
            m = (s[:, 0] + s[:, 1]) >> 1
            f48 = np.fromfile(os.path.join(CORPUS, "f32", it + "_s.f32"), dtype="<f4")
            s48 = np.clip(np.round(f48 * 32768), -32768, 32767).astype(np.int32).reshape(-1, 2)
            m48 = (s48[:, 0] + s48[:, 1]) >> 1
            for n, pcm, r, c in ((f"{it}_441s", s, 44100, 2), (f"{it}_441m", m, 44100, 1), (f"{it}_48s", s48, 48000, 2), (f"{it}_48m", m48, 48000, 1)):
                open(os.path.join(WORK, n + ".wav"), "wb").write(wav_bytes(pcm.reshape(-1), r, c))
        out += [os.path.join(WORK, n + ".wav") for n in names]
    return out


def pages(data):
    out, i = [], 0
    while i < len(data):
        if data[i:i + 4] != b"OggS":
            raise ValueError(f"bad page at {i}")
        ns = data[i + 26]
        n = 27 + ns + sum(data[i + 27:i + 27 + ns])
        out.append(data[i:i + n])
        i += n
    return out


def packets(pgs):
    out, cur = [], b""
    for pg in pgs:
        ns = pg[26]
        p = 27 + ns
        for l in pg[27:27 + ns]:
            cur += pg[p:p + l]
            p += l
            if l < 255:
                out.append(cur)
                cur = b""
    return out


def where(a, b):
    """Describe the first difference between two files (pages != 1)."""
    pa, pb = pages(a), pages(b)
    if pa[0] != pb[0]:
        return "OpusHead page"
    ka, kb = packets(pa[2:]), packets(pb[2:])
    k = next((i for i in range(min(len(ka), len(kb))) if ka[i] != kb[i]), None)
    if k is not None:
        return f"packet {k} ({len(ka)} vs {len(kb)} packets)"
    if len(ka) != len(kb):
        return f"packet count {len(ka)} vs {len(kb)}"
    j = next(i for i in range(2, max(len(pa), len(pb))) if i >= len(pa) or i >= len(pb) or pa[i] != pb[i])
    if j >= len(pa) or j >= len(pb):
        return f"page count {len(pa)} vs {len(pb)}"
    h = lambda p: (p[5], struct.unpack_from("<q", p, 6)[0], struct.unpack_from("<I", p, 18)[0], p[26])
    return f"page {j} header (flags, granule, seq, segments) {h(pa[j])} vs {h(pb[j])}"


def has_non_celt(data):
    return any(p and p[0] >> 3 < 16 and len(p) > 1 for p in packets(pages(data)[2:]))


def flags(br, mode, cx):
    return ["--quiet", "--serial", "1", "--bitrate", str(br), {"vbr": "--vbr", "cvbr": "--cvbr", "cbr": "--hard-cbr"}[mode], "--comp", str(cx)]


def ref_file(inp, fl):
    key = hashlib.sha1((open(OPUSENC, "rb").read(64) + inp.encode() + str(os.path.getsize(inp)).encode() + " ".join(fl).encode())).hexdigest()[:20]
    path = os.path.join(CACHE, key + ".opus")
    if not os.path.exists(path):
        tmp = path + f".{os.getpid()}.tmp"
        r = subprocess.run([OPUSENC] + fl + [inp, tmp], capture_output=True)
        if r.returncode:
            raise RuntimeError(f"opusenc failed: {r.stderr.decode()[:200]}")
        os.replace(tmp, path)
    return path


def run(cfg, keep):
    inp, br, mode, cx = cfg
    fl = flags(br, mode, cx)
    ref = open(ref_file(inp, fl), "rb").read()
    with tempfile.NamedTemporaryFile(suffix=".opus", delete=False) as t:
        out = t.name
    try:
        r = subprocess.run([OXENC] + fl + [inp, out], capture_output=True)
        if r.returncode == 3:
            return ("unsupported", "") if has_non_celt(ref) else ("fail", "oxenc Unsupported but opusenc's file is all CELT")
        if r.returncode:
            return "fail", f"oxenc exit {r.returncode}: {r.stderr.decode()[:200]}"
        ox = open(out, "rb").read()
        pr, po = pages(ref), pages(ox)
        if len(pr) == len(po) and all(pr[i] == po[i] for i in range(len(pr)) if i != 1):
            return "ok", ""
        if keep:
            os.replace(out, os.path.join(WORK, "fail_" + os.path.basename(inp)[:-4] + f"_{br}_{mode}_c{cx}.opus"))
        return "fail", where(ref, ox)
    finally:
        if os.path.exists(out):
            os.remove(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", nargs="?", default="full", choices=("quick", "full"))
    ap.add_argument("-j", type=int, default=os.cpu_count())
    ap.add_argument("--items")
    ap.add_argument("--keep", action="store_true", help="keep failing oxenc files in corpus/opusenc/")
    a = ap.parse_args()
    os.makedirs(CACHE, exist_ok=True)
    items = sorted(f[:-4] for f in os.listdir(os.path.join(CORPUS, "orig")) if f.startswith(("sqam_", "speech_")) and f.endswith(".wav"))
    if not a.items:
        items = [i for i in items if i != "speech_long"]
    if a.items:
        items = [i for i in items if any(s in i for s in a.items.split(","))]
    if a.kind == "quick":
        items = [i for i in items if i.startswith(("sqam_11", "speech_01"))]
        matrix = list(itertools.product((32, 64, 128), ("vbr", "cbr"), (10,)))
    else:
        matrix = list(itertools.product((24, 32, 40, 48, 64, 96, 128, 192), ("vbr", "cvbr", "cbr"), (0, 5, 10)))
    inputs = make_inputs(items)
    cfgs = [(inp, br, mode, cx) for inp in inputs for br, mode, cx in matrix]
    t0 = time.time()
    counts = {"ok": 0, "fail": 0, "unsupported": 0}
    unsupported = []
    with ThreadPoolExecutor(a.j) as ex:
        for cfg, (st, msg) in zip(cfgs, ex.map(lambda c: run(c, a.keep), cfgs)):
            counts[st] += 1
            name = f"{os.path.basename(cfg[0])[:-4]} {cfg[1]}k {cfg[2]} c{cfg[3]}"
            if st == "fail":
                print(f"FAIL {name}: {msg}", flush=True)
            elif st == "unsupported":
                unsupported.append(name)
    for u in unsupported:
        print(f"unsupported (SILK/hybrid in opusenc's file): {u}")
    print(f"{len(cfgs)} configs, {counts['fail']} failures, {counts['unsupported']} unsupported, {time.time() - t0:.0f} s")
    sys.exit(1 if counts["fail"] else 0)


main()
