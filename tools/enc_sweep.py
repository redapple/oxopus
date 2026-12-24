#!/usr/bin/env python3
"""Encoder parity sweeps: oxopus `encpkts` vs libopus `enc_ref`, byte for byte.

Use through tools/enc_sweep.sh (it builds first). Modes:

  quick            ~2 min: 2 music + 2 synthetic inputs (first 10 s), c0/c5/c10,
                   2.5 and 20 ms, 24/64/128 kb/s, CBR/VBR/CVBR, mono + stereo
  full             release gate: every corpus item (first 20 s) x c0-c10 x
                   2.5/5/10/20 ms x 10 bitrates x 3 rate modes x mono/stereo,
                   plus the 12 min speech drift files whole
  api              API edge cases (synthetic inputs): bitrate auto/max/clamped, tiny
                   and huge output buffers (max=), lsb_depth 8..24; all rate modes
  bw               forced bandwidth (bw=nb|wb|swb, CELT end band 13/17/19) and stereo coded as
                   mono (fc=1): 4
                   inputs x mono/stereo x c0/c5/c10 x 2.5-20 ms x 6 bitrates x 3 modes
  audio            OPUS_APPLICATION_AUDIO with every automatic decision (channels, mode,
                   bandwidth) on real music; whole packet streams compared
  rates            AUDIO on speech with the bitrate alternating between two values every 7 or
                   25 frames (brsw=N:RATE): SILK internal-rate switches NB/MB/WB (low-pass
                   fade, buffer resampling, redundancy frame, prefill=2), mode and channel changes
  silk-st          forced SILK-only, stereo input (S4): fc=1/2/auto, nb/mb/wb, 10-60 ms, rates, max=/lsb= edges
  trans            mode switches CELT <-> SILK/hybrid mid-stream (Phase 8 S6, fmsw=N flips the forced mode every N frames): redundancy frames, resets, prefill
  hybrid           forced hybrid (Phase 8 S5): bw=swb|fb, 10/20 ms, mono and stereo (fc=1/2/auto), rates, max=/lsb= edges
  silk             forced SILK-only (Phase 8 S2): mono, bw=nb|mb|wb, 10/20/40/60 ms, whole packets compared
  audio-api        AUDIO at the API edges: bitrate auto/max/clamped, max_data_bytes, lsb_depth
  audio-music      AUDIO on every SQAM item, full length, 10/20 ms, stereo 64-160 kb/s, mono 48-96 kb/s
  one IN CH BR CX MS [cbr|vbr|cvbr] [max=N] [lsb=N] [bw=..] [app=..]    a single config with diagnostics
  robust [--long]  no-reference checks on the bad_* inputs (and an 11 h stream
                   with --long): no panic, packet sizes in bounds, CBR sizes
                   constant, every packet decodes; also reports whether libopus
                   produces the same bytes

Options: --part K/N (every Nth config from K), --scalar (OXOPUS_NO_SIMD=1), --both (SIMD then scalar), --sample N
(deterministic random subset of the matrix), --secs S (input cap, 0 = whole),
--jobs N, --no-cache (recompute libopus packets, keep only those that differ), --seed K,
--stock-arm (stock arm64 mode, OXOPUS_STOCK=1 on aarch64, against enc_ref_arm: clang-default libopus
for arm64, which fuses multiply-adds), --stock (the encoder's stock x86 mode, OXOPUS_STOCK=1, against enc_ref_stock: libopus
with its x86 SIMD; needs an AVX2+FMA CPU).

Reference packets are cached in corpus/refcache keyed by input, arguments and
the enc_ref binary; they come from libopus only. On a mismatch the config, the
first differing packet and byte, and ready-to-paste trace commands are printed
and the artifacts are kept in target/sweep-fail/.
"""
import concurrent.futures as cf
import hashlib
import itertools
import os
import random
import struct
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = os.path.join(ROOT, "corpus")
BIN = os.path.join(ROOT, "references", "bin")
ENC_REF = os.path.join(BIN, "enc_ref")
ENCPKTS = os.environ.get("OXOPUS_ENCPKTS") or os.path.join(ROOT, "target", "release", "encpkts")
# command prefix for both encoders, e.g. "qemu-aarch64 -L /usr/aarch64-linux-gnu"
EMU = os.environ.get("OXOPUS_SWEEP_EMU", "").split()
# libopus's own prefix if different (e.g. "" to run x86 enc_ref natively against an emulated
# aarch64 oxopus in exact mode: plain-C float gives the same packets on both)
EMU_REF = os.environ.get("OXOPUS_SWEEP_EMU_REF", os.environ.get("OXOPUS_SWEEP_EMU", "")).split()
FAILDIR = os.path.join(ROOT, "target", "sweep-fail")
MODES = ("cbr", "vbr", "cvbr")
STOCK = False


def die(msg):
    print(msg, file=sys.stderr)
    sys.exit(2)


def read_pkts(path):
    d = open(path, "rb").read()
    out, o = [], 0
    while o + 4 <= len(d):
        n = struct.unpack_from("<I", d, o)[0]
        out.append(d[o + 4:o + 4 + n])
        o += 4 + n
    return out


def sha(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def truncated(path, ch, secs):
    """First `secs` seconds of a 48 kHz f32 file, cached under corpus/trunc."""
    if not secs:
        return path
    nbytes = secs * 48000 * ch * 4
    if os.path.getsize(path) <= nbytes:
        return path
    d = os.path.join(CORPUS, "trunc")
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, f"{os.path.basename(path)[:-4]}_{secs}s.f32")
    if not os.path.exists(out) or os.path.getsize(out) != nbytes:
        with open(path, "rb") as f, open(out + ".tmp", "wb") as g:
            g.write(f.read(nbytes))
        os.replace(out + ".tmp", out)
    return out


class Cfg:
    def __init__(self, inp, ch, br, cx, ms, mode, extra=()):
        self.inp, self.ch, self.br, self.cx, self.ms, self.mode = inp, ch, br, cx, ms, mode
        self.extra = list(extra)  # "max=BYTES", "lsb=BITS"

    def args(self):
        a = [str(self.ch), str(self.br), str(self.cx), str(self.ms)]
        return a + ([] if self.mode == "cbr" else [self.mode]) + self.extra

    def name(self):
        x = "".join("_" + e.replace("=", "") for e in self.extra)
        return f"{os.path.basename(self.inp)[:-4]}_ch{self.ch}_c{self.cx}_{self.ms}ms_{self.br}_{self.mode}{x}"

    def fs(self):
        return int(48000 * float(self.ms) / 1000.0 + 0.5)


_ref_id = None


def ref_packets(c, use_cache):
    global _ref_id
    if _ref_id is None:
        _ref_id = sha(ENC_REF)[:12]
    st = os.stat(c.inp)
    key = hashlib.sha1(f"{c.inp}|{st.st_size}|{st.st_mtime_ns}|{c.args()}|{_ref_id}".encode()).hexdigest()
    d = os.path.join(CORPUS, "refcache")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, key + ".pkts")
    if use_cache and os.path.exists(p):
        return p, True
    r = subprocess.run(EMU_REF + [ENC_REF, c.inp, p + ".tmp"] + c.args(), capture_output=True, timeout=1800)
    if r.returncode != 0:
        return None, False
    os.replace(p + ".tmp", p)
    return p, True


def trace_cmds(c, ref, ours):
    m = "" if c.mode == "cbr" else " " + c.mode
    vbr = "" if c.mode == "cbr" else f"VBR={c.mode} "
    return (f"  OPUS_DBG=1 {BIN}/enc_ref_trace {c.inp} /dev/null {' '.join(c.args())} > /tmp/c.out 2> /tmp/c.trace\n"
            f"  OXOPUS_DBG=1 CH={c.ch} CX={c.cx} {vbr}{ROOT}/target/release/encdbg {c.inp} 0 0 /dev/null {c.fs()} {c.br} 2> /tmp/r.trace\n"
            f"  {ROOT}/tools/trace_cmp.py /tmp/c.trace /tmp/r.trace")


def has_frame_data(p):
    """False for the TOC-only "PLC" packets (also padded ones) that libopus emits
    when there is no room to code anything; their TOC keeps the previous mode
    (HYBRID before the first coded frame), which oxopus reproduces."""
    code = p[0] & 3
    if code != 3:
        return len(p) > 1
    if len(p) < 2:
        return False
    m, i, pad = p[1] & 0x3F, 2, 0
    if p[1] & 0x40:
        while i < len(p):
            pad += p[i] - 1 if p[i] == 255 else p[i]
            i += 1
            if p[i - 1] != 255:
                break
    if p[1] & 0x80:  # VBR frame lengths: any non-zero length is data
        return len(p) - i - pad > 0
    return m > 0 and len(p) - i - pad > 0


def run_one(c, scalar, use_cache):
    env = dict(os.environ)
    if scalar:
        env["OXOPUS_NO_SIMD"] = "1"
    if STOCK:
        env["OXOPUS_STOCK"] = "1"
    ref, _ = ref_packets(c, use_cache)
    if ref is None:
        return "skip", f"{c.name()}: libopus rejected the config"
    tag = c.name() + ("_scalar" if scalar else "")
    ours = os.path.join(FAILDIR, tag + ".ours.pkts")
    os.makedirs(FAILDIR, exist_ok=True)
    r = subprocess.run(EMU + [ENCPKTS, c.inp, ours] + c.args(), capture_output=True, env=env, timeout=1800)
    if r.returncode == 3 and ("app=audio" in c.extra or any(e.startswith("brsw=") for e in c.extra)):
        # SILK may switch its internal rate mid-stream (not ported yet): the
        # packets before that frame must still be identical
        pa = read_pkts(ref)
        pb = read_pkts(ours) if os.path.exists(ours) else []
        if pb != pa[:len(pb)]:
            return "fail", f"FAIL {tag}: exit 3 after {len(pb)} packets, which differ from libopus's"
        os.remove(ours) if os.path.exists(ours) else None
        return "ok", f"unsupported after packet {len(pb)}"
    if r.returncode != 0:
        return "fail", f"FAIL {tag}: encpkts exit {r.returncode}: {r.stderr.decode(errors='replace')[-300:]}"
    a, b = open(ref, "rb").read(), open(ours, "rb").read()
    if a == b:
        os.remove(ours)
        if not use_cache:
            os.remove(ref)  # a full sweep's reference packets are several GB
        return "ok", ""
    pa, pb = read_pkts(ref), read_pkts(ours)
    idx = next((i for i in range(min(len(pa), len(pb))) if pa[i] != pb[i]), min(len(pa), len(pb)))
    off = ""
    if idx < min(len(pa), len(pb)):
        x, y = pa[idx], pb[idx]
        o = next((k for k in range(min(len(x), len(y))) if x[k] != y[k]), min(len(x), len(y)))
        off = f", byte {o} (ref {len(x)} B, oxopus {len(y)} B)"
    msg = (f"FAIL {tag}{' [scalar]' if scalar else ''}: packets {len(pa)}/{len(pb)}, first difference at packet {idx}{off}\n"
           f"  config: in={c.inp} ch={c.ch} br={c.br} cx={c.cx} ms={c.ms} mode={c.mode}\n"
           f"  reference: {ref}\n  oxopus:    {ours}\n" + trace_cmds(c, ref, ours))
    return "fail", msg


def music_inputs(names, ch, secs):
    out = []
    for n in names:
        p = os.path.join(CORPUS, "f32", f"{n}_{'m' if ch == 1 else 's'}.f32")
        if not os.path.exists(p):
            p = os.path.join(CORPUS, "syn", f"{n}_{'m' if ch == 1 else 's'}.f32")
        if os.path.exists(p):
            out.append(truncated(p, ch, secs))
    return out


def build_matrix(kind, secs):
    cfgs = []
    if kind == "api":
        names = ["burst", "sweep", "white", "pink"]
        for ch in (1, 2):
            for inp in music_inputs(names, ch, secs):
                for cx, ms, mode in itertools.product((0, 5, 10), ("2.5", "5", "10", "20"), MODES):
                    for br in ("auto", "max", 1, 400, 500, 6000, 9000, 12000, 300000, 600000):
                        cfgs.append(Cfg(inp, ch, br, cx, ms, mode))
                    for mx in (1, 2, 3, 4, 5, 8, 20, 60, 130, 400, 1275, 1276, 1277, 3000, 7650, 9999):
                        for br in (64000, "max"):
                            cfgs.append(Cfg(inp, ch, br, cx, ms, mode, [f"max={mx}"]))
                    for lsb in (8, 12, 16, 20, 24):
                        cfgs.append(Cfg(inp, ch, 64000, cx, ms, mode, [f"lsb={lsb}"]))
        return cfgs
    if kind == "bw":
        names = ["sqam_27_castanets", "sqam_69_abba", "burst", "sweep"]
        for ch in (1, 2):
            for inp in music_inputs(names, ch, secs):
                for cx, ms, br, mode, bw in itertools.product((0, 5, 10), ("2.5", "5", "10", "20"),
                                                           (12000, 24000, 48000, 64000, 128000, 256000), MODES, ("nb", "wb", "swb")):
                    cfgs.append(Cfg(inp, ch, br, cx, ms, mode, [f"bw={bw}"]))
                if ch == 2:  # stereo input coded as mono (fc=1), with and without a forced bandwidth
                    for cx, ms, br, mode, bw in itertools.product((0, 5, 10), ("2.5", "5", "10", "20"),
                                                               (12000, 24000, 64000, 128000), MODES, ("fb", "wb", "swb")):
                        cfgs.append(Cfg(inp, ch, br, cx, ms, mode, ["fc=1", f"bw={bw}"]))
                # AUDIO application (delay buffer) with the decisions forced to what the CELT-only path needs
                for cx, ms, br, mode, bw in itertools.product((0, 5, 10), ("2.5", "5", "10", "20"),
                                                           (12000, 64000, 128000), MODES, ("nb", "swb", "fb")):
                    for fc in (("fc=1", "fc=2") if ch == 2 else ("",)):
                        cfgs.append(Cfg(inp, ch, br, cx, ms, mode, ["app=audio", "force=celt", f"bw={bw}"] + ([fc] if fc else [])))
        return cfgs
    if kind == "audio":
        names = ["sqam_27_castanets", "sqam_69_abba", "sqam_60_piano_schubert", "sqam_31_cymbal", "sqam_63_soloists_verdi", "burst", "sweep"]
        for ch in (1, 2):
            for inp in music_inputs(names, ch, secs):
                for cx, ms, br, mode in itertools.product((0, 3, 7, 10), ("2.5", "5", "10", "20"),
                                                       (8000, 16000, 24000, 32000, 48000, 64000, 96000, 128000, 256000, 510000), MODES):
                    cfgs.append(Cfg(inp, ch, br, cx, ms, mode, ["app=audio"]))
        return cfgs
    if kind == "silk-st":
        # Phase 8 S4: stereo input, forced SILK-only; fc=2 codes two channels, fc=1 downmixes,
        # "" lets the Opus layer decide
        names = ["speech_01", "speech_02", "speech_03", "sqam_69_abba", "sqam_60_piano_schubert", "sqam_27_castanets", "burst", "sweep", "pink",
                 "hard_left", "lr_neg", "lr_same", "silence", "clip2"]
        small = ["speech_01", "sqam_69_abba", "hard_left", "burst"]
        for inp in music_inputs(names, 2, secs):
            for bw, cx, ms, br, mode, fc in itertools.product(("nb", "mb", "wb"), (0, 5, 10), ("10", "20", "40", "60"),
                                                             (6000, 12000, 24000, 40000, 64000, "auto", "max"), MODES, ("fc=2", "fc=1", "")):
                cfgs.append(Cfg(inp, 2, br, cx, ms, mode, ["app=audio", "force=silk", f"bw={bw}"] + ([fc] if fc else [])))
        for inp in music_inputs(small, 2, secs):
            # channel-count and bitrate changes inside the file (toMono delay, side-state reset, mid-only frames)
            for bw, cx, ms, br, mode, sw in itertools.product(("nb", "wb"), (0, 5, 10), ("10", "20", "40", "60"), (6000, 12000, 24000, 64000), MODES,
                                                             ("fcsw=7", "fcsw=1", "fcsw=13 brsw=5:9000", "fcsw=3 brsw=4:40000", "brsw=9:7000")):
                cfgs.append(Cfg(inp, 2, br, cx, ms, mode, ["app=audio", "force=silk", f"bw={bw}"] + sw.split()))
            for bw, cx, ms, mode in itertools.product(("nb", "wb"), (0, 5, 10), ("10", "20", "40", "60"), MODES):
                for mx in (1, 3, 8, 20, 400, 1277):
                    for br in (24000, "max"):
                        cfgs.append(Cfg(inp, 2, br, cx, ms, mode, ["app=audio", "force=silk", f"bw={bw}", f"max={mx}", "fc=2"]))
                for lsb in (8, 16, 24):
                    cfgs.append(Cfg(inp, 2, 32000, cx, ms, mode, ["app=audio", "force=silk", f"bw={bw}", f"lsb={lsb}", "fc=2"]))
        return cfgs
    if kind == "hybrid":
        # Phase 8 S5: forced hybrid (SILK 0-8 kHz + CELT bands 17.. on one range coder)
        names = ["speech_01", "speech_02", "speech_03", "sqam_69_abba", "sqam_60_piano_schubert", "sqam_27_castanets", "burst", "sweep", "pink"]
        small = ["speech_01", "sqam_69_abba", "burst"]
        rates = (8000, 12000, 16000, 24000, 32000, 48000, 64000, 96000, "auto", "max")
        for ch in (1, 2):
            for inp in music_inputs(names, ch, secs):
                for bw, cx, ms, br, mode in itertools.product(("swb", "fb"), (0, 2, 5, 10), ("10", "20"), rates, MODES):
                    for fc in (("",) if ch == 1 else ("fc=2", "fc=1", "")):
                        cfgs.append(Cfg(inp, ch, br, cx, ms, mode, ["app=audio", "force=hybrid", f"bw={bw}"] + ([fc] if fc else [])))
            for inp in music_inputs(small, ch, secs):
                for bw, cx, ms, mode in itertools.product(("swb", "fb"), (0, 5, 10), ("10", "20"), MODES):
                    for mx in (1, 3, 8, 20, 60, 400, 1277):
                        for br in (24000, "max"):
                            cfgs.append(Cfg(inp, ch, br, cx, ms, mode, ["app=audio", "force=hybrid", f"bw={bw}", f"max={mx}"] + (["fc=2"] if ch == 2 else [])))
                    for lsb in (8, 16, 24):
                        cfgs.append(Cfg(inp, ch, 32000, cx, ms, mode, ["app=audio", "force=hybrid", f"bw={bw}", f"lsb={lsb}"] + (["fc=2"] if ch == 2 else [])))
                if ch == 2:
                    # channel-count and bitrate changes inside the file
                    for bw, cx, ms, br, mode, sw in itertools.product(("swb", "fb"), (0, 5, 10), ("10", "20"), (12000, 24000, 64000), MODES,
                                                                     ("fcsw=7", "fcsw=1", "fcsw=13 brsw=5:9000", "brsw=9:7000")):
                        cfgs.append(Cfg(inp, 2, br, cx, ms, mode, ["app=audio", "force=hybrid", f"bw={bw}"] + sw.split()))
        return cfgs
    if kind == "trans":
        # Phase 8 S6: the forced mode alternates between SILK-only/hybrid and CELT every N frames; a
        # switch to CELT of a >= 10 ms frame is delayed one frame (redundancy frame), a switch away
        # from CELT codes a CELT redundancy frame first and resets/primes the SILK and CELT states
        names = ["speech_01", "speech_02", "sqam_69_abba", "sqam_60_piano_schubert", "sqam_27_castanets", "burst", "sweep"]
        small = ["speech_01", "sqam_69_abba", "burst"]
        rates = (12000, 24000, 32000, 48000, 64000, 96000, "auto", "max")
        for ch in (1, 2):
            for inp in music_inputs(names, ch, secs):
                for (force, bw), cx, ms, br, mode, n in itertools.product((("silk", "wb"), ("silk", "nb"), ("hybrid", "swb"), ("hybrid", "fb")), (0, 5, 10), ("10", "20"),
                                                                       rates, MODES, (1, 2, 3, 5)):
                    for fc in (("",) if ch == 1 else ("fc=2", "fc=1", "")):
                        cfgs.append(Cfg(inp, ch, br, cx, ms, mode, ["app=audio", f"force={force}", f"bw={bw}", f"fmsw={n}"] + ([fc] if fc else [])))
            for inp in music_inputs(small, ch, secs):
                for (force, bw), cx, ms, mode in itertools.product((("silk", "wb"), ("hybrid", "swb"), ("hybrid", "fb")), (0, 5, 10), ("10", "20"), MODES):
                    for mx in (1, 3, 8, 20, 40, 60, 400, 1277):
                        for br in (24000, "max"):
                            cfgs.append(Cfg(inp, ch, br, cx, ms, mode, ["app=audio", f"force={force}", f"bw={bw}", f"max={mx}", "fmsw=3"] + (["fc=2"] if ch == 2 else [])))
                    for lsb in (8, 16, 24):
                        cfgs.append(Cfg(inp, ch, 32000, cx, ms, mode, ["app=audio", f"force={force}", f"bw={bw}", f"lsb={lsb}", "fmsw=3"] + (["fc=2"] if ch == 2 else [])))
                if ch == 2:
                    # channel-count and bitrate changes together with the mode switches
                    for (force, bw), cx, ms, br, mode, sw in itertools.product((("silk", "wb"), ("hybrid", "swb")), (0, 5, 10), ("10", "20"), (12000, 24000, 64000), MODES,
                                                                              ("fcsw=7", "fcsw=2", "fcsw=13 brsw=5:9000", "brsw=9:7000")):
                        cfgs.append(Cfg(inp, 2, br, cx, ms, mode, ["app=audio", f"force={force}", f"bw={bw}", "fmsw=3"] + sw.split()))
        return cfgs
    if kind == "silk":
        # Phase 8 S2: forced SILK-only, mono, explicit bandwidth, 10/20 ms
        names = ["speech_01", "speech_02", "speech_03", "speech_04", "sqam_69_abba", "sqam_27_castanets", "burst", "sweep", "pink"]
        for inp in music_inputs(names, 1, secs):
            for bw, cx, ms, br, mode in itertools.product(("nb", "mb", "wb"), (0, 1, 2, 5, 7, 10), ("10", "20", "40", "60"),
                                                         (6000, 12000, 24000, 40000, "auto", "max"), MODES):
                cfgs.append(Cfg(inp, 1, br, cx, ms, mode, ["app=audio", "force=silk", f"bw={bw}"]))
            for bw, cx, ms, mode in itertools.product(("nb", "wb"), (0, 3, 10), ("10", "20", "40", "60"), MODES):
                for mx in (1, 2, 3, 5, 8, 12, 20, 60, 400, 1275, 1277):
                    for br in (24000, "max"):
                        cfgs.append(Cfg(inp, 1, br, cx, ms, mode, ["app=audio", "force=silk", f"bw={bw}", f"max={mx}"]))
                for lsb in (8, 16, 24):
                    cfgs.append(Cfg(inp, 1, 24000, cx, ms, mode, ["app=audio", "force=silk", f"bw={bw}", f"lsb={lsb}"]))
        return cfgs
    if kind == "audio-api":
        # AUDIO application at the API edges: bitrate auto/max/clamped, tiny and huge
        # max_data_bytes, lsb_depth (analysis noise floor and silence threshold)
        names = ["burst", "sweep", "white", "pink", "sqam_31_cymbal"]
        for ch in (1, 2):
            for inp in music_inputs(names, ch, secs):
                for cx, ms, mode in itertools.product((0, 5, 10), ("2.5", "10", "20"), MODES):
                    for br in ("auto", "max", 400, 6000, 9000, 300000, 600000):
                        cfgs.append(Cfg(inp, ch, br, cx, ms, mode, ["app=audio"]))
                    for mx in (1, 2, 3, 8, 20, 60, 130, 400, 1275, 1277, 3000):
                        for br in (96000, "max"):
                            cfgs.append(Cfg(inp, ch, br, cx, ms, mode, ["app=audio", f"max={mx}"]))
                    for lsb in (8, 12, 16, 20, 24):
                        for br in (64000, 128000):
                            cfgs.append(Cfg(inp, ch, br, cx, ms, mode, ["app=audio", f"lsb={lsb}"]))
        return cfgs
    if kind == "rates":
        names = sorted(f[:-6] for f in os.listdir(os.path.join(CORPUS, "f32")) if f.startswith("speech_") and f.endswith("_m.f32") and "long" not in f)
        for ch in (1, 2):
            for inp in music_inputs(names, ch, secs):
                for (lo, hi), ms, cx, n, mode in itertools.product(((8000, 40000), (6000, 24000), (12000, 32000), (10000, 64000), (16000, 20000)), ("10", "20"), (0, 5, 10), (7, 25), MODES):
                    cfgs.append(Cfg(inp, ch, lo, cx, ms, mode, ["app=audio", f"brsw={n}:{hi}"]))
        return cfgs
    if kind == "audio-music":
        # opusenc's range on every music item, full length: 10 and 20 ms, stereo 64-128 kb/s
        names = sorted(f[:-6] for f in os.listdir(os.path.join(CORPUS, "f32")) if f.startswith("sqam_") and f.endswith("_m.f32"))
        for ch, rates in ((2, (64000, 80000, 96000, 112000, 128000, 160000)), (1, (48000, 64000, 96000))):
            for inp in music_inputs(names, ch, secs):
                for cx, ms, br, mode in itertools.product((0, 5, 8, 10), ("10", "20"), rates, MODES):
                    cfgs.append(Cfg(inp, ch, br, cx, ms, mode, ["app=audio"]))
        return cfgs
    if kind == "quick":
        names = ["sqam_27_castanets", "sqam_69_abba", "burst", "sweep"]
        for ch in (1, 2):
            for inp in music_inputs(names, ch, secs):
                for cx, ms, br, mode in itertools.product((0, 5, 10), ("2.5", "20"), (24000, 64000, 128000), MODES):
                    cfgs.append(Cfg(inp, ch, br, cx, ms, mode))
    else:
        f32 = sorted(f[:-6] for f in os.listdir(os.path.join(CORPUS, "f32")) if f.endswith("_m.f32") and "speech_long" not in f)
        syn = sorted(f[:-6] for f in os.listdir(os.path.join(CORPUS, "syn")) if f.endswith("_m.f32") and not f.startswith("bad_"))
        stereo_only = ["lr_same", "lr_neg", "hard_left"]
        for ch in (1, 2):
            names = f32 + syn + (stereo_only if ch == 2 else [])
            for inp in music_inputs(names, ch, secs):
                for cx, ms, br, mode in itertools.product(range(11), ("2.5", "5", "10", "20"),
                                                          (12000, 24000, 32000, 48000, 64000, 96000, 128000, 192000, 256000, 510000), MODES):
                    cfgs.append(Cfg(inp, ch, br, cx, ms, mode))
        for ch in (1, 2):  # drift: 12 minutes, whole file
            p = os.path.join(CORPUS, "f32", f"speech_long_{'m' if ch == 1 else 's'}.f32")
            if os.path.exists(p):
                cfgs.append(Cfg(p, ch, 64000, 10, "20", "cvbr"))
                cfgs.append(Cfg(p, ch, 32000, 5, "20", "vbr"))
    return cfgs


def sweep(cfgs, scalar_modes, jobs, use_cache):
    total_fail = total = skipped = 0
    t0 = time.time()
    if os.path.isdir(FAILDIR):  # artifacts of earlier runs
        for f in os.listdir(FAILDIR):
            os.remove(os.path.join(FAILDIR, f))
    partial = 0
    for scalar in scalar_modes:
        print(f"== {len(cfgs)} configs, {'scalar' if scalar else 'SIMD'}", flush=True)
        with cf.ThreadPoolExecutor(jobs) as ex:
            futs = [ex.submit(run_one, c, scalar, use_cache) for c in cfgs]
            done = 0
            for f in cf.as_completed(futs):
                st, msg = f.result()
                done += 1
                total += 1
                if st == "fail":
                    total_fail += 1
                    print(msg, flush=True)
                elif st == "skip":
                    skipped += 1
                elif msg.startswith("unsupported"):
                    partial += 1
                if done % 500 == 0:
                    print(f"   {done}/{len(cfgs)} ({total_fail} failures)", flush=True)
    print(f"{total} configs, {total_fail} failures, {skipped} skipped (libopus rejected), {partial} stopped at Unsupported, {time.time() - t0:.0f} s")
    return total_fail


def robust(long_run, jobs):
    bad = 0
    syn = os.path.join(CORPUS, "syn")
    inputs = sorted(os.path.join(syn, f) for f in os.listdir(syn) if f.startswith("bad_") and f.endswith("_m.f32"))
    bench = os.path.join(ROOT, "target", "release", "bench")  # panics on any decode error
    tmp = os.path.join(ROOT, "target", "robust")
    os.makedirs(tmp, exist_ok=True)

    def check(inp, ch, br, cx, ms, mode):
        c = Cfg(inp, ch, br, cx, ms, mode)
        name = c.name()
        out = os.path.join(tmp, name + ".pkts")
        r = subprocess.run([ENCPKTS, inp, out] + c.args(), capture_output=True, timeout=1800)
        if r.returncode != 0:
            return f"FAIL {name}: encpkts exit {r.returncode} {r.stderr.decode(errors='replace')[-200:]!r}"
        pk = read_pkts(out)
        if not pk:
            return f"FAIL {name}: no packets"
        sizes = {len(p) for p in pk}
        if min(sizes) < 1 or max(sizes) > 1275:
            return f"FAIL {name}: packet size out of bounds {min(sizes)}..{max(sizes)}"
        if mode == "cbr" and len(sizes) != 1:
            return f"FAIL {name}: CBR packet sizes vary: {sorted(sizes)[:5]}"
        d = subprocess.run([bench, out, "1"], capture_output=True, timeout=1800)
        if d.returncode != 0:
            return f"FAIL {name}: decoder rejected our packets: {d.stderr.decode(errors='replace')[-200:]!r}"
        # parity is informational: libopus behaviour on NaN/Inf is implementation specific
        ref, _ = ref_packets(c, True)
        par = "libopus rejected" if ref is None else ("same bytes as libopus" if open(ref, "rb").read() == open(out, "rb").read() else "differs from libopus")
        return f"ok   {name}: {len(pk)} packets, sizes {min(sizes)}..{max(sizes)}, {par}"

    jobs_l = [(i, 1, br, cx, "20", m) for i in inputs for br in (24000, 64000) for cx in (0, 10) for m in MODES]
    with cf.ThreadPoolExecutor(jobs) as ex:
        for f in ex.map(lambda a: check(*a), jobs_l):
            print(f)
            bad += f.startswith("FAIL")
    if long_run:
        print("== 11 h stereo stream (corpus looped), c5 VBR 64k, 20 ms")
        src = os.path.join(CORPUS, "f32", "speech_long_s.f32")
        out = os.path.join(tmp, "long11h.pkts")
        env = dict(os.environ, ENCPKTS_HOURS="11")
        t = time.time()
        r = subprocess.run([ENCPKTS, src, out, "2", "64000", "5", "20", "vbr"], capture_output=True, env=env)
        if r.returncode != 0:
            print("FAIL 11h: encpkts exit", r.returncode, r.stderr.decode(errors="replace")[-300:])
            bad += 1
        else:
            pk = read_pkts(out)
            sizes = [len(p) for p in pk]
            expect = 11 * 3600 * 50
            ok = min(sizes) >= 1 and max(sizes) <= 1275 and len(pk) == expect
            print(("ok   " if ok else "FAIL ") + f"11h: {len(pk)} packets (expected {expect}), sizes {min(sizes)}..{max(sizes)}, {time.time() - t:.0f} s")
            bad += not ok
            d = subprocess.run([bench, out, "1"], capture_output=True)
            print(("ok   " if d.returncode == 0 else "FAIL ") + "11h: decode " + d.stdout.decode(errors="replace").strip()[-120:])
            bad += d.returncode != 0
            os.remove(out)
    print(f"robust: {bad} failures")
    return bad


def main():
    a = sys.argv[1:]
    if not a:
        die(__doc__)

    def opt(name, default=None, cast=str):
        if name in a:
            i = a.index(name)
            v = cast(a[i + 1])
            del a[i:i + 2]
            return v
        return default

    def flag(name):
        if name in a:
            a.remove(name)
            return True
        return False

    scalar, both, nocache = flag("--scalar"), flag("--both"), flag("--no-cache")
    global ENC_REF, STOCK
    if flag("--stock"):
        STOCK, ENC_REF = True, os.path.join(BIN, "enc_ref_stock")
    if flag("--stock-arm"):
        # stock arm64 mode against clang-default libopus (references/bin/enc_ref_arm, see
        # tools/setup_arm_refs.sh); on x86 run both under qemu with OXOPUS_SWEEP_EMU and
        # OXOPUS_ENCPKTS pointing at an aarch64 encpkts
        STOCK, ENC_REF = True, os.path.join(BIN, "enc_ref_arm")
    sample, seed = opt("--sample", 0, int), opt("--seed", 1, int)
    secs, jobs = opt("--secs", None, int), opt("--jobs", os.cpu_count(), int)
    long_run = flag("--long")
    kind = a[0]
    for p in (ENC_REF, ENCPKTS):
        if not os.path.exists(p):
            die(f"missing {p} (run tools/setup_references.sh and cargo build --release)")
    if kind == "robust":
        sys.exit(1 if robust(long_run, jobs) else 0)
    if kind == "one":
        inp, ch, br, cx, ms = a[1], int(a[2]), a[3], int(a[4]), a[5]
        rest = a[6:]
        mode = next((x for x in rest if x in MODES), "cbr")
        cfgs = [Cfg(os.path.abspath(inp), ch, br, cx, ms, mode, [x for x in rest if "=" in x])]
    elif kind in ("quick", "full", "api", "bw", "audio", "audio-api", "audio-music", "rates", "silk", "silk-st", "hybrid", "trans"):
        # quick works with synthetic inputs alone (CI); full needs the real corpus
        need = "syn" if kind in ("quick", "api", "bw") else "f32"
        if not os.path.isdir(os.path.join(CORPUS, need)):
            die("no corpus: run tools/fetch_corpus.sh" + (" or tools/gen_signals.py" if kind == "quick" else ""))
        cfgs = build_matrix(kind, secs if secs is not None else (10 if kind == "quick" else 3 if kind in ("api", "bw", "audio-api", "silk", "silk-st", "hybrid", "trans") else 0 if kind in ("audio-music", "rates") else 20))
    else:
        die(__doc__)
    part = opt("--part", "", str)
    if part:  # --part K/N: every Nth config starting at K (K from 0), to run a big sweep in segments
        k, n = (int(v) for v in part.split("/"))
        cfgs = cfgs[k::n]
    if sample and sample < len(cfgs):
        cfgs = random.Random(seed).sample(cfgs, sample)
    modes = [False, True] if both else [scalar]
    sys.exit(1 if sweep(cfgs, modes, jobs, not nocache) else 0)


main()
