#!/bin/bash
# Compares SILK encoder functions with plain-C libopus on random/real input.
#   tools/silk_unit.sh [NAME...]     (default: all)
# C side: tools/silk_unit.c (built here against references/build-opus-c);
# Rust side: target/release/silkunit.
set -e
cd "$(dirname "$0")/.."
R=references/opus
gcc -O2 -w -DUSE_ALLOCA -I$R/silk -I$R/silk/float -I$R/celt -I$R/include -I$R tools/silk_unit.c \
  references/install/lib/libopus.a -lm -o /tmp/silk_unit_c
cargo build --release --features devtools --bin silkunit >/dev/null 2>&1 || cargo build --release --features devtools --bin silkunit
T=$(mktemp -d); trap 'rm -rf $T' EXIT
python3 - "$T" <<'PY'
import sys, struct, random, os
t = sys.argv[1]
random.seed(1)
# noise + chirps + clipping, 48 kHz int16, 4 s
n = 48000 * 4; out = []
import math
for i in range(n):
    v = 9000 * math.sin(2 * math.pi * (100 + i * 0.05) * i / 48000) + random.gauss(0, 3000)
    if i > 3 * 48000: v *= 4
    out.append(max(-32768, min(32767, int(v))))
open(os.path.join(t, "s16"), "wb").write(struct.pack("<%dh" % n, *out))
PY
[ -f corpus/f32/speech_01_m.f32 ] && python3 -c "
import sys,struct;import array
a=array.array('f',open('corpus/f32/speech_01_m.f32','rb').read())
open('$T/speech','wb').write(struct.pack('<%dh'%len(a),*[max(-32768,min(32767,int(round(v*32768)))) for v in a]))"
# stereo inputs (interleaved L/R int16): panned, decorrelated, independent, near-mono with noise
python3 - "$T" <<'PY'
import sys, struct, random, os
t = sys.argv[1]
for name, src in (("s16", "s16"), ("speech", "speech")):
    f = os.path.join(t, src)
    if not os.path.exists(f): continue
    d = open(f, "rb").read(); n = len(d) // 2; x = struct.unpack("<%dh" % n, d)
    random.seed(2)
    sat = lambda v: max(-32768, min(32767, int(v)))
    out = {"pan": [], "dec": [], "ind": [], "near": []}
    for i, v in enumerate(x):
        a = x[i - 37] if i >= 37 else 0
        out["pan"] += [v, sat(v * 0.4)]
        out["dec"] += [v, sat(0.5 * a + 0.5 * random.gauss(0, 2000))]
        out["ind"] += [v, sat(random.gauss(0, 3000))]
        out["near"] += [v, sat(v + random.gauss(0, 40))]
    for k, o in out.items():
        open(os.path.join(t, "st_%s_%s" % (name, k)), "wb").write(struct.pack("<%dh" % len(o), *o))
PY
fail=0
check() { # name args... ; input file in $IN
  if /tmp/silk_unit_c "$@" < "$IN" > $T/c && ./target/release/silkunit "$@" < "$IN" > $T/r && cmp -s $T/c $T/r; then
    echo "ok   $* ($(basename $IN), $(stat -c %s $T/c) bytes)"
  else
    echo "FAIL $* ($(basename $IN)): $(cmp $T/c $T/r 2>&1 | head -1)"; fail=1
  fi
}
want() { [ -z "$SEL" ] || [[ " $SEL " == *" $1 "* ]]; }
SEL="$*"
for IN in $T/s16 $T/speech; do
  [ -f "$IN" ] || continue
  if want resample; then for hz in 16000 12000 8000; do check resample $hz; done; fi
  if want pitch; then for fs in 16 12 8; do for nb in 4 2; do for cx in 0 1 2; do check pitch $fs $nb $cx 0.7 0.3; done; done; done; fi
  if want lpc; then for cfg in "16 80 4" "10 60 4" "10 40 4" "16 80 2" "10 40 2"; do for mi in 0.01 0.0001 0.3; do check lpc $cfg 1 $mi; done; done; check lpc 16 80 4 0 0.01; fi
  if want nlsf; then for fs in 16 12 8; do for nb in 4 2; do for sv in 2 4 8 16; do check nlsf $fs $nb $sv; done; done; done; fi
  if want predcoef; then for fs in 16 12 8; do for nb in 4 2; do check predcoef $fs $nb 8 0 0; check predcoef $fs $nb 4 15 1; done; done; check predcoef 16 4 16 7 0; fi
  if want chain; then for cfg in "16 20 10 24000" "16 20 5 16000" "16 10 10 20000" "16 20 0 12000" "12 20 8 16000" "12 10 3 12000" "8 20 2 10000" "8 10 6 8000"; do check chain $cfg; check chain $cfg 1; done; fi
  if want vad; then for fs in 16 12 8; do for ms in 10 20; do check vad $fs $ms; done; done; fi
done

if want stereo; then
  for IN in $T/st_*; do
    for cfg in "16 20 24000 200 0" "16 20 12000 120 1" "16 10 20000 256 0" "12 20 16000 256 0" "8 20 10000 30 1" "16 20 64000 256 0" "16 20 9000 256 0" "8 10 7000 256 0"; do check stereo $cfg; done
  done
fi

# silkenc: whole mono silk_Encode incl. rate loop; takes f32 input
if want silkenc && [ -f corpus/f32/speech_01_m.f32 ]; then
  IN=corpus/f32/speech_01_m.f32
  for cfg in "16 20 10 24000 0" "16 20 10 24000 1" "16 10 5 20000 0" "16 40 2 16000 0" "16 60 0 16000 1" "12 20 8 16000 0" "12 10 3 12000 1" "8 20 2 10000 0" "8 40 6 8000 1"; do check silkenc $cfg; done
fi
exit $fail
