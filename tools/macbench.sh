#!/bin/bash
# oxopus vs libopus vs opus1: speed on this machine.
#   bash tools/macbench.sh song1.flac song2.flac ...     (a few minutes of music in total is plenty)
# Needs: Xcode Command Line Tools and Rust (rustup). No Homebrew.
# Times the checkout this script is in. Downloads and outputs go in ~/oxopus-bench
# (opus1 and oxopus binaries in the usual target/ directories); the report is ~/oxopus-bench/results.txt
set -eo pipefail
[ $# -ge 1 ] || { echo "usage: bash tools/macbench.sh audiofile..." >&2; exit 1; }
for t in git cc python3 cargo rustup; do
  command -v $t >/dev/null || { echo "missing: $t (see the install steps)" >&2; exit 1; }
done
ROUNDS=${ROUNDS:-7}
OX="$(cd "$(dirname "$0")/.." && pwd)"
W="$HOME/oxopus-bench"; mkdir -p "$W/bin" "$W/data"

echo "== converting audio to 48 kHz stereo float"
: > "$W/data/in.f32"
for f in "$@"; do
  if command -v afconvert >/dev/null; then
    afconvert -f WAVE -d LEF32@48000 -c 2 "$f" "$W/data/tmp.wav"
    python3 -I - "$W/data/tmp.wav" >> "$W/data/in.f32" <<'PY'
import struct, sys
d = open(sys.argv[1], "rb").read(); i = 12
while i + 8 <= len(d):
    n = struct.unpack_from("<I", d, i + 4)[0]
    if d[i:i+4] == b"data":
        sys.stdout.buffer.write(d[i+8:i+8+n]); break
    i += 8 + n + (n & 1)
PY
  else
    ffmpeg -nostdin -loglevel error -i "$f" -ar 48000 -ac 2 -f f32le - >> "$W/data/in.f32"
  fi
done
rm -f "$W/data/tmp.wav"

echo "== fetching and building (first run takes a few minutes)"
rustup update stable >/dev/null
# CMake on macOS does not presume NEON by itself, which leaves kernels in plain C
L="$W/opus-build-neon/libopus.a"
if [ ! -f "$L" ]; then
  [ -d "$W/opus" ] || git clone -q --depth 1 --branch v1.6.1 https://github.com/xiph/opus.git "$W/opus"
  CMAKE=cmake
  if ! command -v cmake >/dev/null; then  # private copy, nothing installed system-wide
    python3 -m venv "$W/venv" && "$W/venv/bin/pip" install -q cmake
    CMAKE="$W/venv/bin/cmake"
  fi
  "$CMAKE" -S "$W/opus" -B "$W/opus-build-neon" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DOPUS_BUILD_PROGRAMS=OFF -DOPUS_BUILD_TESTING=OFF -DOPUS_PRESUME_NEON=ON >/dev/null
  "$CMAKE" --build "$W/opus-build-neon" --target opus -j4 >/dev/null
fi
for p in app_bench:libopus_enc bench_libopus:libopus_dec; do
  cc -O2 -I"$W/opus/include" "$OX/tools/${p%:*}.c" "$L" -lm -o "$W/bin/${p#*:}"
done
(cd "$OX" && cargo +stable build -q --release --features devtools --bin appbench --bin bench)
(cd "$OX/tools/cmp_opus1" && cargo +stable build -q --release)
OXE="$OX/target/release/appbench"; OXD="$OX/target/release/bench"
O1="$OX/tools/cmp_opus1/target/release/cmp_opus1"

echo "== timing ($ROUNDS rounds): plug in, turn Low Power Mode off, leave the laptop alone"
cd "$W/data"; : > times.log
log() { echo "$1 $2 $3 $(echo "$4" | grep -oE '[0-9.]+ ms' | head -1)" >> times.log; }
CFG="128k:128000:cvbr 96k:96000:vbr 64k:64000:vbr"
for c in $CFG; do
  IFS=: read -r tag br mode <<< "$c"
  "$W/bin/libopus_enc" in.f32 2 $br 10 audio $mode 1 ref_$tag.pkts >/dev/null
done
for r in $(seq $ROUNDS); do
  echo "   round $r"
  for c in $CFG; do
    IFS=: read -r tag br mode <<< "$c"
    a="in.f32 2 $br 10 audio $mode 3"
    log enc $tag libopus      "$("$W/bin/libopus_enc" $a)"
    log enc $tag oxopus       "$("$OXE" $a)"
    log enc $tag oxopus-stock "$(OXOPUS_STOCK=1 "$OXE" $a)"
    log enc $tag oxopus-fast  "$(OXOPUS_FAST=1 "$OXE" $a)"
    log enc $tag opus1        "$("$O1" enc opus1 in.f32 2 $br 10 $mode 3)"
    log dec $tag libopus      "$("$W/bin/libopus_dec" ref_$tag.pkts 5)"
    log dec $tag oxopus       "$("$OXD" ref_$tag.pkts 5)"
    log dec $tag oxopus-fast  "$(OXOPUS_FAST=1 "$OXD" ref_$tag.pkts 5)"
    log dec $tag opus1        "$("$O1" dec opus1 ref_$tag.pkts 5)"
  done
done

{
  echo "date: $(date -u +%F)"
  echo "cpu: $(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m)"
  echo "os: $(sw_vers -productVersion 2>/dev/null || uname -sr)"
  echo "cc: $(cc --version | head -1)"
  echo "rust: $(rustc +stable --version)"
  echo "oxopus: $(git -C "$OX" rev-parse --short HEAD)"
  echo "audio: $(($(wc -c < in.f32) / 384000)) s"
  for c in $CFG; do
    tag=${c%%:*}; br=$(echo $c | cut -d: -f2); mode=${c##*:}
    OXOPUS_STOCK=1 "$OXE" in.f32 2 $br 10 audio $mode 1 ox.pkts >/dev/null
    cmp -s ox.pkts ref_$tag.pkts && s=yes || s=no
    echo "$tag: oxopus-stock packets identical to this libopus: $s"
  done
  python3 -I - <<'PY'
import collections, statistics as st
s = collections.defaultdict(list)
for l in open("times.log"):
    op, tag, codec, ms, _ = l.split()
    s[op, tag, codec].append(float(ms))
last = None
for (op, tag, codec), v in sorted(s.items(), key=lambda kv: (kv[0][0] != "enc", -int(kv[0][1][:-1]))):
    if (op, tag) != last:
        print(f"\n{'encode' if op == 'enc' else 'decode'} {tag}   median ms (min)   speed vs libopus")
        last = (op, tag)
    m = st.median(v)
    print(f"  {codec:13} {m:9.1f} ({min(v):.1f})   {st.median(s[op, tag, 'libopus']) / m:.2f}x")
PY
} | tee "$W/results.txt"
echo; echo "Send back: $W/results.txt"
