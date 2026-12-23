#!/usr/bin/env bash
# libopus vs oxopus vs opus1 (decode and encode wall time), alternating runs pinned to one core (H2H_CPU, default 1).
#   tools/head2head.sh [rounds]        (default 5; needs tools/setup_references.sh and tools/fetch_corpus.sh done)
# Columns: libopus = plain C build (oxopus exact mode's reference), stock = CMake-default build with its
# x86 SIMD / NEON (what oxopus fast mode reproduces on x86-64), oxopus, oxfast = oxopus in fast mode, opus1.
# Streams: 60 s of the SQAM tracks (stereo) and of the long LibriSpeech file (mono), encoded by plain-C
# libopus (references/bin/app_bench); the same inputs are then encoded by every encoder. Prints the
# minimum and the median over the rounds. Instruction counts (valgrind --tool=callgrind) are a better
# guide than wall time on a noisy VM, but plain-C memset shows up inflated there: callgrind counts every
# iteration of `rep stosb`, which is one cheap instruction in reality.
set -euo pipefail
export LC_ALL=C # decimal points, whatever the user's locale
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
R="${1:-5}"
W="$ROOT/corpus/h2h"; mkdir -p "$W"
B="$ROOT/references/bin"; F="$ROOT/corpus/f32"
(cd "$ROOT/tools/cmp_opus1" && cargo build --release -q)
C="$ROOT/tools/cmp_opus1/target/release/cmp_opus1"
tool() { # binary source libopus_build: built here if missing
  [ -x "$B/$1" ] && return 0
  local L="$ROOT/references/$3/libopus.a"
  [ -f "$L" ] || { echo "run tools/setup_references.sh first (no $L)" >&2; exit 1; }
  mkdir -p "$B"
  gcc -O2 -I"$ROOT/references/opus/include" "$ROOT/tools/$2" "$L" -lm -o "$B/$1"
}
tool app_bench app_bench.c build-opus-c
tool app_bench_stock app_bench.c build-opus-stock
tool bench_libopus bench_libopus.c build-opus-c
tool bench_libopus_stock bench_libopus.c build-opus-stock
pin() { if command -v taskset >/dev/null; then taskset -c "${H2H_CPU:-1}" "$@"; else "$@"; fi; }
cd "$W"
if [ ! -f .inputs ]; then
  cat "$F"/sqam_*_s.f32 > music_s.f32
  head -c $((60*48000*8)) music_s.f32 > e_music_s.f32
  head -c $((300*48000*4)) "$F/speech_long_m.f32" > speech_m.f32
  head -c $((300*48000*8)) "$F/speech_long_s.f32" > speech_s.f32
  head -c $((60*48000*4)) speech_m.f32 > e_speech_m.f32
  touch .inputs
fi
mk() { # name in ch bitrate mode
  [ -f "s_$1.pkts" ] || { "$B/app_bench" "$2" "$3" "$4" 10 audio "$5" 1 "$1.pkts" >/dev/null
    python3 - "$1" <<'PY'
import struct, sys
n = sys.argv[1]; d = open(n + ".pkts", "rb").read(); i = k = 0; out = bytearray()
while i < len(d) and k < 3000:
    m = struct.unpack("<I", d[i:i+4])[0]; out += d[i:i+4+m]; i += 4 + m; k += 1
open("s_" + n + ".pkts", "wb").write(out)
PY
  }; }
mk music_128k music_s.f32 2 128000 cvbr; mk music_64k music_s.f32 2 64000 vbr
mk speech_hyb_32k speech_s.f32 2 32000 vbr; mk speech_m_24k speech_m.f32 1 24000 vbr; mk speech_m_12k speech_m.f32 1 12000 vbr
: > dec.log; : > enc.log
for r in $(seq "$R"); do
  for f in music_128k music_64k speech_hyb_32k speech_m_24k speech_m_12k; do
    echo "$f $(pin "$B/bench_libopus" s_$f.pkts 5 libopus)" >> dec.log
    echo "$f $(pin "$B/bench_libopus_stock" s_$f.pkts 5 stock)" >> dec.log
    for d in oxopus opus1; do echo "$f $(pin "$C" dec $d s_$f.pkts 5)" >> dec.log; done
    echo "$f $(OXOPUS_FAST=1 pin "$C" dec oxopus s_$f.pkts 5 | sed s/^oxopus/oxfast/)" >> dec.log
  done
  while read -r in ch br cx mode tag; do
    echo "$tag libopus $(pin "$B/app_bench" $in $ch $br $cx audio $mode 2)" >> enc.log
    echo "$tag stock $(pin "$B/app_bench_stock" $in $ch $br $cx audio $mode 2)" >> enc.log
    for d in oxopus opus1; do echo "$tag $(pin "$C" enc $d $in $ch $br $cx $mode 2)" >> enc.log; done
    echo "$tag $(OXOPUS_FAST=1 pin "$C" enc oxopus $in $ch $br $cx $mode 2 | sed s/^oxopus/oxfast/)" >> enc.log
  done <<LIST
e_music_s.f32 2 128000 10 cvbr music_128k_c10
e_music_s.f32 2 64000 10 vbr music_64k_c10
e_music_s.f32 2 128000 5 cvbr music_128k_c5
e_speech_m.f32 1 24000 10 vbr speech_24k_c10
e_speech_m.f32 1 12000 10 vbr speech_12k_c10
LIST
done
python3 - <<'PY'
import re, collections, statistics as st
cols = ("libopus", "stock", "oxopus", "oxfast", "opus1")
for title, log in (("decode", "dec.log"), ("encode", "enc.log")):
    s = collections.defaultdict(list)
    for l in open(log):
        m = re.match(r"(\S+) (libopus|stock|oxopus|oxfast|opus1)\s+([\d.]+) ms", l)
        if m: s[(m[1], m[2])].append(float(m[3]))
    for name, pick in (("min", min), ("median", st.median)):
        print(f"{title} (ms, {name})".ljust(24) + "".join(f"{c:>9}" for c in cols))
        for t in dict.fromkeys(k[0] for k in s):
            print(f"  {t:22}" + "".join(f"{pick(s[(t, c)]):9.1f}" for c in cols))
PY
