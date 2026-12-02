#!/usr/bin/env bash
# Usage: tools/compare.sh file.pkts [reps]
# Prints decode-only time (best of reps) for celtdec, opus-rs, oxideav-opus,
# FFmpeg (if built) and plain-C libopus, then each Rust decoder's accuracy
# against libopus (exact-sample share and SNR).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/references/bin"
CMP="$ROOT/tools/cmp/target/release/cmp"
f="$1"; reps="${2:-10}"
[ -x "$CMP" ] && [ -x "$BIN/refdec" ] || { echo "run tools/setup_references.sh first" >&2; exit 1; }
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT

echo "== speed ($(basename "$f"), best of $reps)"
for d in celtdec opusrs oxideav; do "$CMP" "$d" "$f" "$reps"; done
[ -x "$BIN/bench_ffmpeg" ] && "$BIN/bench_ffmpeg" "$f" "$reps"
"$BIN/bench_libopus" "$f" "$reps" Cref

echo "== accuracy vs plain-C libopus"
"$BIN/refdec" "$f" "$tmp/ref.f32"
for d in celtdec opusrs oxideav; do
  "$CMP" "$d" "$f" 1 "$tmp/$d.f32" >/dev/null
  printf '%-8s ' "$d"; "$BIN/snr" "$tmp/$d.f32" "$tmp/ref.f32"
done
