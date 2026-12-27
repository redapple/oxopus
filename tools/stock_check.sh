#!/bin/bash
# Which packets differ between oxopus stock mode and a default CMake build of libopus 1.6.1 (arm64)?
#   bash tools/stock_check.sh [file.f32 ...]      (48 kHz stereo f32le; default: ~/oxopus-bench/data/in.f32)
# Also checks, as a control, oxopus exact mode against plain-C libopus, and builds libopus
# a second way (-ffp-contract=off) to see whether multiply-add fusing is involved.
set -eo pipefail
OX="$(cd "$(dirname "$0")/.." && pwd)"
W="${STOCK_CHECK_DIR:-$HOME/oxopus-bench}"; mkdir -p "$W/bin" "$W/check"
[ $# -ge 1 ] || set -- "$W/data/in.f32"
[ -d "$W/opus" ] || git clone -q --depth 1 --branch v1.6.1 https://github.com/xiph/opus.git "$W/opus"
CMAKE=cmake
if ! command -v cmake >/dev/null; then
  [ -x "$W/venv/bin/cmake" ] || { python3 -m venv "$W/venv" && "$W/venv/bin/pip" install -q cmake; }
  CMAKE="$W/venv/bin/cmake"
fi
build() { # name extra-cmake-args...
  local n=$1; shift
  "$CMAKE" -S "$W/opus" -B "$W/check/$n" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DOPUS_BUILD_PROGRAMS=OFF -DOPUS_BUILD_TESTING=OFF "$@" >/dev/null
  "$CMAKE" --build "$W/check/$n" --target opus -j4 >/dev/null
  cc -O2 -I"$W/opus/include" "$OX/tools/app_bench.c" "$W/check/$n/libopus.a" -lm -o "$W/bin/ref_$n"
}
build default
build neon -DOPUS_PRESUME_NEON=ON
build nofuse -DCMAKE_C_FLAGS=-ffp-contract=off
build plain -DOPUS_DISABLE_INTRINSICS=ON -DOPUS_FLOAT_APPROX=OFF -DCMAKE_C_FLAGS=-ffp-contract=off
(cd "$OX" && cargo build -q --release --features devtools --bin appbench)

cc --version | head -1
echo "oxopus: $(git -C "$OX" rev-parse --short HEAD)   arch: $(uname -m) $(uname -s)"
grep -E 'C_FLAGS|C_DEFINES' "$W/check/default/CMakeFiles/opus.dir/flags.make" 2>/dev/null || true

cat > "$W/check/diff.py" <<'PY'
import struct, sys
def packets(path):
    d = open(path, "rb").read(); i = 0; out = []
    while i < len(d):
        n = struct.unpack_from("<I", d, i)[0]; out.append(d[i+4:i+4+n]); i += 4 + n
    return out
a, b = packets(sys.argv[1]), packets(sys.argv[2])
bad = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
if not bad and len(a) == len(b):
    print(f"same ({len(a)} packets)")
else:
    i = bad[0] if bad else min(len(a), len(b))
    x, y = (p[i] if i < len(p) else b"" for p in (a, b))
    byte = next((k for k, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
    print(f"DIFF {len(bad)}/{len(a)} packets, first #{i} ({i / 50:.2f} s): sizes {len(x)}/{len(y)}, byte {byte}, TOC {x[:1].hex()}/{y[:1].hex()}")
PY
APP="$OX/target/release/appbench"
cd "$W/check"
FIRST="$1"
for f in "$@"; do
  for c in 128000:cvbr 96000:vbr 64000:vbr; do
    br=${c%:*}; mode=${c#*:}
    echo "== $(basename "$f") $br $mode"
    for v in default neon nofuse plain; do "$W/bin/ref_$v" "$f" 2 $br 10 audio $mode 1 $v.pkts >/dev/null; done
    OXOPUS_STOCK=1 "$APP" "$f" 2 $br 10 audio $mode 1 stock.pkts >/dev/null
    "$APP" "$f" 2 $br 10 audio $mode 1 exact.pkts >/dev/null
    for p in "stock default" "stock neon" "stock nofuse" "exact plain"; do
      set -- $p
      printf '  oxopus %-5s vs libopus %-7s: ' $1 $2; python3 -I diff.py $2.pkts $1.pkts
    done
  done
done

echo "== libopus encode speed, first file, 128k cvbr (best of 5)"
for v in default neon; do printf '  %-8s ' $v; "$W/bin/ref_$v" "$FIRST" 2 128000 10 audio cvbr 5; done
grep C_DEFINES "$W/check/neon/CMakeFiles/opus.dir/flags.make"
