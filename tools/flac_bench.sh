#!/usr/bin/env bash
# Encode and decode speed on your own music: libopus (plain C and stock x86), oxopus (exact and fast)
# and opus1, on a slice of every FLAC in a directory. Runs are pinned to one core and alternated per
# track; each time is the minimum over the rounds. oxopus exact packets are also checked against
# plain-C libopus (the bit-exact contract) on every track and config.
#   tools/flac_bench.sh DIR [seconds] [rounds]      (defaults 30 s per track, 3 rounds)
# Env:
#   FB_CONFIGS  encoder configs, ';'-separated "bitrate complexity mode" (default "128000 10 cvbr;64000 10 vbr")
#   FB_OFFSET   where the slice starts in each track, seconds (default 30; tracks too short start at 0)
#   FB_INSTR=1  also count user-space instructions per run with perf stat (needs perf_event_paranoid <= 2)
#   H2H_CPU     core to pin to (default 1; pick a P-core on hybrid CPUs)
# Needs ffmpeg, tools/setup_references.sh done (references/bin), python3. Output: corpus/flac/results.csv
# and a summary table. Slices are cached in corpus/flac (delete the directory to redo them).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIR="${1:?usage: tools/flac_bench.sh DIR [seconds] [rounds]}"
DIR="$(cd "$DIR" && pwd)"
S="${2:-30}"; R="${3:-3}"; OFF="${FB_OFFSET:-30}"
CONFIGS="${FB_CONFIGS:-128000 10 cvbr;64000 10 vbr}"
W="$ROOT/corpus/flac"; mkdir -p "$W"
B="$ROOT/references/bin"
# build the libopus harnesses that are missing (plain C and stock x86 libraries from setup_references.sh)
REF="$ROOT/references"
for b in app_bench bench_libopus app_bench_stock bench_libopus_stock; do
  [ -x "$B/$b" ] && continue
  case $b in *_stock) lib="$REF/build-opus-stock/libopus.a" ;; *) lib="$REF/build-opus-c/libopus.a" ;; esac
  [ -f "$lib" ] || { echo "missing $lib: run tools/setup_references.sh" >&2; exit 1; }
  gcc -O2 -I"$REF/opus/include" "$ROOT/tools/${b%_stock}.c" "$lib" -lm -o "$B/$b"
done
command -v ffmpeg >/dev/null || { echo "needs ffmpeg" >&2; exit 1; }
(cd "$ROOT" && cargo build --release -q --features devtools --bin appbench --bin bench)
(cd "$ROOT/tools/cmp_opus1" && cargo build --release -q)
AB="$ROOT/target/release/appbench"; DB="$ROOT/target/release/bench"
C="$ROOT/tools/cmp_opus1/target/release/cmp_opus1"
pin() { if command -v taskset >/dev/null; then taskset -c "${H2H_CPU:-1}" "$@"; else "$@"; fi; }

PERF=""; EV=""
if [ "${FB_INSTR:-0}" = 1 ]; then
  PERF="$(command -v perf || ls /usr/lib/linux-tools/*/perf 2>/dev/null | tail -1 || true)"
  [ -n "$PERF" ] || { echo "FB_INSTR=1 but no perf found" >&2; exit 1; }
  if "$PERF" list 2>/dev/null | grep -q cpu_core/; then EV="cpu_core/instructions/u"; else EV="instructions:u"; fi
fi

# 1. slices: 48 kHz stereo f32, same samples for every codec
stamp="$S $OFF"
if [ "$(cat "$W/.slices" 2>/dev/null)" != "$stamp" ]; then
  rm -f "$W"/t*.f32 "$W/names.txt"
  i=0
  while IFS= read -r -d '' f; do
    i=$((i + 1)); o="$W/t$(printf %03d $i).f32"
    ffmpeg -v error -nostdin -ss "$OFF" -t "$S" -i "$f" -ar 48000 -ac 2 -f f32le -y "$o" || true
    # shorter than the offset plus one second: take the start instead
    if [ ! -s "$o" ] || [ "$(stat -c %s "$o")" -lt $((48000 * 8)) ]; then
      ffmpeg -v error -nostdin -t "$S" -i "$f" -ar 48000 -ac 2 -f f32le -y "$o"
    fi
    printf 't%03d\t%s\n' "$i" "$(basename "$f")" >> "$W/names.txt"
  done < <(find "$DIR" -maxdepth 2 -type f -iname '*.flac' -print0 | sort -z)
  [ "$i" -gt 0 ] || { echo "no .flac files in $DIR" >&2; exit 1; }
  echo "$stamp" > "$W/.slices"
  echo "sliced $i tracks (${S} s from ${OFF} s)"
fi

# run TAG TRACK CONFIG OP CMD...: appends "track,config,op,codec,ms,instr" to the CSV
CSV="$W/results.csv"; echo "track,config,op,codec,ms,instr" > "$CSV"
run() {
  local tag="$1" t="$2" cfg="$3" op="$4"; shift 4
  local out ins=""
  if [ -n "$PERF" ]; then
    out="$(pin "$PERF" stat -x, -e "$EV" -o "$W/.perf" "$@")"
    ins="$(grep -E "instructions" "$W/.perf" | head -1 | cut -d, -f1)"
  else
    out="$(pin "$@")"
  fi
  local ms; ms="$(grep -oE '[0-9.]+ ms' <<<"$out" | head -1 | cut -d' ' -f1)"
  echo "$t,$cfg,$op,$tag,$ms,$ins" >> "$CSV"
}

tracks=("$W"/t*.f32); nt=${#tracks[@]}
IFS=';' read -ra CFG <<<"$CONFIGS"
mism=0
for r in $(seq "$R"); do
  k=0
  for f in "${tracks[@]}"; do
    k=$((k + 1)); t="$(basename "$f" .f32)"
    printf '\rround %d/%d  track %d/%d ' "$r" "$R" "$k" "$nt" >&2
    for cfg in "${CFG[@]}"; do
      read -r br cx mode <<<"$cfg"; cn="${br}_c${cx}_${mode}"
      p_ref="$W/.ref.pkts"; p_ox="$W/.ox.pkts"
      encs=(libopus libopus_stock oxopus oxfast opus1)
      # rotate the order per track and round so no codec always runs first or warm
      rot=$(((k + r) % ${#encs[@]}))
      for e in "${encs[@]:$rot}" "${encs[@]:0:$rot}"; do
        case $e in
          libopus) run $e "$t" "$cn" enc "$B/app_bench" "$f" 2 "$br" "$cx" audio "$mode" 1 "$p_ref" ;;
          libopus_stock) run $e "$t" "$cn" enc "$B/app_bench_stock" "$f" 2 "$br" "$cx" audio "$mode" 1 ;;
          oxopus) run $e "$t" "$cn" enc "$AB" "$f" 2 "$br" "$cx" audio "$mode" 1 "$p_ox" ;;
          oxfast) OXOPUS_FAST=1 run $e "$t" "$cn" enc "$AB" "$f" 2 "$br" "$cx" audio "$mode" 1 ;;
          opus1) run $e "$t" "$cn" enc "$C" enc opus1 "$f" 2 "$br" "$cx" "$mode" 1 ;;
        esac
      done
      if [ "$r" = 1 ]; then
        cmp -s "$p_ref" "$p_ox" || { mism=$((mism + 1)); echo "packets differ: $t $cn" >> "$W/mismatch.txt"; }
        cp "$p_ref" "$W/$t.$cn.pkts"
      fi
      # decode the libopus stream of this config
      decs=(libopus libopus_stock oxopus oxfast opus1)
      for d in "${decs[@]:$rot}" "${decs[@]:0:$rot}"; do
        pk="$W/$t.$cn.pkts"
        case $d in
          libopus) run $d "$t" "$cn" dec "$B/bench_libopus" "$pk" 1 ;;
          libopus_stock) run $d "$t" "$cn" dec "$B/bench_libopus_stock" "$pk" 1 ;;
          oxopus) run $d "$t" "$cn" dec "$DB" "$pk" 1 ;;
          oxfast) OXOPUS_FAST=1 run $d "$t" "$cn" dec "$DB" "$pk" 1 ;;
          opus1) run $d "$t" "$cn" dec "$C" dec opus1 "$pk" 1 ;;
        esac
      done
    done
  done
done
echo >&2
[ "$R" -ge 1 ] && echo "bit-exact check (oxopus vs plain-C libopus packets): $((nt * ${#CFG[@]} - mism)) / $((nt * ${#CFG[@]})) identical"
[ "$mism" -eq 0 ] || echo "  see $W/mismatch.txt"

python3 - "$CSV" "$W/names.txt" <<'PY'
import csv, sys, collections, statistics as st
rows = list(csv.DictReader(open(sys.argv[1])))
names = dict(l.rstrip("\n").split("\t", 1) for l in open(sys.argv[2]))
best = {}   # (op, config, codec, track) -> (min ms, instructions of that run)
for r in rows:
    if not r["ms"]:
        continue
    k = (r["op"], r["config"], r["codec"], r["track"])
    ms, ins = float(r["ms"]), (int(r["instr"]) if r["instr"].isdigit() else None)
    if k not in best or ms < best[k][0]:
        best[k] = (ms, ins)
codecs = ["libopus", "libopus_stock", "oxopus", "oxfast", "opus1"]
for op in ("enc", "dec"):
    for cfg in sorted({k[1] for k in best if k[0] == op}, reverse=True):
        tracks = sorted({k[3] for k in best if k[0] == op and k[1] == cfg})
        tracks = [t for t in tracks if all((op, cfg, c, t) in best for c in codecs)]
        if not tracks:
            continue
        print(f"\n{'encode' if op == 'enc' else 'decode'} {cfg}, {len(tracks)} tracks")
        tot = {c: sum(best[(op, cfg, c, t)][0] for t in tracks) for c in codecs}
        ins = {c: [best[(op, cfg, c, t)][1] for t in tracks] for c in codecs}
        has_ins = all(v is not None for c in codecs for v in ins[c])
        hdr = f"  {'codec':14} {'total s':>8} {'vs libopus':>10} {'vs opus1':>9}   per-track vs opus1 (p10 / median / p90)"
        print(hdr + ("   Ginstr" if has_ins else ""))
        for c in codecs:
            rat = sorted(best[(op, cfg, c, t)][0] / best[(op, cfg, "opus1", t)][0] for t in tracks)
            q = lambda p: rat[min(len(rat) - 1, int(p * len(rat)))]
            line = (f"  {c:14} {tot[c] / 1e3:8.2f} {tot[c] / tot['libopus']:10.3f} {tot[c] / tot['opus1']:9.3f}"
                    f"   {q(0.1):.3f} / {st.median(rat):.3f} / {q(0.9):.3f}")
            if has_ins:
                line += f"   {sum(ins[c]) / 1e9:7.1f}"
            print(line)
        # tracks where oxopus trails opus1 the most
        worst = sorted(tracks, key=lambda t: best[(op, cfg, "opus1", t)][0] / best[(op, cfg, "oxopus", t)][0])[:3]
        print("  oxopus slowest vs opus1: " + ", ".join(
            f"{names.get(t, t)} ({best[(op, cfg, 'oxopus', t)][0] / best[(op, cfg, 'opus1', t)][0]:.2f})" for t in worst))
PY
