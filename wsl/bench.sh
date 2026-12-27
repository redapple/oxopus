#!/usr/bin/env bash
# Codec benchmark, same steps as the Windows and Android apps.
# Usage: ./bench.sh [--keep] file.flac [kbps=128] [cbr|vbr|cvbr] [audio|rld]
#   --keep  also write each codec's decoded output as WAV next to the FLAC, to listen to
#   CPU=n   which CPU to time on (default 2); REPS=n rounds (default 5)
set -euo pipefail
export LC_ALL=C
keep=0
[ "${1:-}" = --keep ] && { keep=1; shift; }
[ $# -ge 1 ] || { sed -n '3,5p' "$0" | cut -c3-; exit 2; }
BIN="$(cd "$(dirname "$0")" && pwd)/bin"
input="$(realpath "$1")"
kbps="${2:-128}"; mode="${3:-cbr}"; app="${4:-audio}"
rate=$((kbps * 1000)); REPS="${REPS:-5}"; CPU="${CPU:-2}"
[ "$CPU" -lt "$(nproc)" ] || CPU=0
pin=(); command -v taskset >/dev/null && pin=(taskset -c "$CPU")
# the user's own environment must not change what is measured
unset OXOPUS_FAST OXOPUS_STOCK OXOPUS_SILK_FIXED OXOPUS_NO_SIMD OPUS_APP
work="$(mktemp -d)"; trap 'rm -rf "$work"' EXIT
report="$PWD/opus-bench.log"
exec > >(tee "$report") 2>&1
cd "$work"
cp "$input" in.flac   # reading from /mnt/c is slow and must not be timed

ms() { grep -oE '[0-9.]+ ms' <<<"$1" | head -1 | cut -d' ' -f1; }
declare -A best size
keep_best() { local v; v=$(ms "$2"); if [ -z "${best[$1]:-}" ] || awk "BEGIN{exit !($v < ${best[$1]})}"; then best[$1]=$v; fi; }
row() { awk -v n="$1" -v t="$2" -v s="$seconds" -v x="${3:-}" 'BEGIN{printf "%-12s %9.1f ms %6.0fx  %s\n", n, t, s*1000/t, x}'; }

echo "$(sed -n 's/^model name[^:]*: //p' /proc/cpuinfo | head -1), $(nproc) CPUs, $(uname -r), timed on CPU $CPU"
"$BIN/ffmpeg" -y -v error -i in.flac -ac 2 -ar 48000 -f f32le in.f32
seconds=$(awk -v b="$(stat -c %s in.f32)" 'BEGIN{printf "%.1f", b/384000}')
echo "$seconds s of audio, $kbps kb/s, ${mode^^}, $app, complexity 10, 20 ms"

echo; echo "FLAC DECODE (your file, best of $REPS rounds, interleaved)"
declare -A samples
for ((i = 0; i < REPS; i++)); do
  for n in libflac oxopus; do
    r=$("${pin[@]}" "$BIN/dec_flac_$n" in.flac 1); keep_best "flac_$n" "$r"; samples[$n]="${r#* ms  }"
  done
done
row libflac "${best[flac_libflac]}"; row oxopus "${best[flac_oxopus]}"
echo "oxopus = libflac samples: $([ "${samples[oxopus]}" = "${samples[libflac]}" ] && echo True || echo False)"

# the decoders' input: what libopus as usually built (SIMD) produces
"$BIN/enc_opus_simd" in.f32 2 $rate 10 "$app" "$mode" 1 ref.pkts >/dev/null

echo; echo "ENCODE (best of $REPS rounds, interleaved)"
encoders=(opus_c opus_simd oxopus oxopus_fast opus1)
for ((i = 1; i <= REPS; i++)); do
  echo "round $i/$REPS ..."
  for n in "${encoders[@]}"; do
    a=(in.f32 2 $rate 10 "$app" "$mode" 1 "$n.pkts")
    case $n in
      opus1) r=$(OPUS_APP=$app "${pin[@]}" "$BIN/cmp_opus1" enc opus1 in.f32 2 $rate 10 "$mode" 1 opus1.pkts) ;;
      oxopus_fast) r=$(OXOPUS_FAST=1 "${pin[@]}" "$BIN/enc_oxopus" "${a[@]}") ;;
      *) r=$("${pin[@]}" "$BIN/enc_$n" "${a[@]}") ;;
    esac
    keep_best "enc_$n" "$r"; size[$n]="${r##*x }"
  done
  sleep 1
done
for n in "${encoders[@]}"; do row "$n" "${best[enc_$n]}" "${size[$n]}"; done

echo; echo "DECODE (same libopus packets, best of $REPS rounds, interleaved)"
decoders=(opus_c opus_simd oxopus oxopus_fast opus1 ffmpeg)
for ((i = 0; i < REPS; i++)); do
  for n in "${decoders[@]}"; do
    case $n in
      opus1) r=$("${pin[@]}" "$BIN/cmp_opus1" dec opus1 ref.pkts 1)
             # the opus1 harness counts refused packets instead of failing
             [[ $r == *errs=0 ]] || { echo "opus1: $r"; exit 1; } ;;
      oxopus_fast) r=$(OXOPUS_FAST=1 "${pin[@]}" "$BIN/dec_oxopus" ref.pkts 1) ;;
      *) r=$("${pin[@]}" "$BIN/dec_$n" ref.pkts 1) ;;
    esac
    keep_best "dec_$n" "$r"
  done
  sleep 1
done
for n in "${decoders[@]}"; do row "$n" "${best[dec_$n]}"; done

same() { echo "$1 = $2 packets: $(cmp -s "$1.pkts" "$2.pkts" && echo True || echo False)"; }
echo; same oxopus opus_c; same oxopus_fast opus_simd; same opus1 opus_c; same opus1 opus_simd

echo; echo "FFMPEG ENCODE (experimental encoder, 1 run, may be slow)"
r=$("${pin[@]}" "$BIN/enc_ffmpeg" in.f32 2 $rate 1 ffmpeg.pkts 2>/dev/null)
echo "ffmpeg       $r"

if [ $keep = 1 ]; then
  dir="${input%.*}-bench-${kbps}k"; mkdir -p "$dir"
  cp in.flac "$dir/original.flac"
  for n in "${encoders[@]}" ffmpeg; do
    "$BIN/refdec" $n.pkts $n.f32 >/dev/null
    "$BIN/ffmpeg" -y -v error -f f32le -ar 48000 -ch_layout stereo -i $n.f32 -c:a pcm_s16le "$dir/$n.wav"
  done
  echo; echo "WAV files in: $dir"
fi
echo; echo "Done. Log saved to $report"
