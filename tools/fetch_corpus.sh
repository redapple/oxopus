#!/usr/bin/env bash
# Builds the test corpus into ./corpus (gitignored). Idempotent: existing
# outputs are kept, so a second run only verifies checksums.
#
#   corpus/orig/*.wav   originals (input for opusenc parity)
#   corpus/f32/*.f32    48 kHz interleaved f32le, <name>_m (mono) and <name>_s (stereo)
#                       (input for enc_ref / enc_sweep)
#   corpus/syn/*.f32    synthetic signals from tools/gen_signals.py
#
# Sources: the archives below (LibriSpeech dev-clean, EBU SQAM zip) are taken
# from the private repo github.com/redapple/oxopus-assets (src/<set>/*.partNN,
# split under 100 MB, rejoined and checked against tools/corpus.sha256).
# OXOPUS_ASSETS_DIR=/path uses an existing checkout instead of cloning
# (OXOPUS_ASSETS_URL overrides the clone URL). If the repo is unreachable the
# original URLs are the fallback (openslr.org; SQAM by hand, see below).
#
# Speech: LibriSpeech dev-clean (openslr.org/12): 6 utterances (first six
# speakers in sorted order) plus a >10 min concatenation of the first 120
# utterances, for drift tests.
# Music: EBU SQAM (tech.ebu.ch refuses automated downloads, HTTP 403 as of
# 2026-12-03, so the zip is downloaded by hand: OXOPUS_SQAM_ZIP=...), plus any
# local tracks: OXOPUS_MUSIC_DIR=/path/to/tracks. Any file ffmpeg can read
# works; at most the first 60 s of each is used (original sample rate kept).
#
# Conversions use ffmpeg (-bitexact, fixed resampler settings); the PCM
# conversion is never done by oxopus itself. Needs ffmpeg, curl, tar, python3.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
C="$ROOT/corpus"
mkdir -p "$C/dl" "$C/orig" "$C/f32" "$C/syn"
FF=(ffmpeg -nostdin -loglevel error -y -bitexact)

# --- source archives from oxopus-assets ------------------------------------------
ASSETS_URL="${OXOPUS_ASSETS_URL:-https://github.com/redapple/oxopus-assets}"
ASSETS_DIR="${OXOPUS_ASSETS_DIR:-$C/dl/assets}"
fetch_asset() { # dest-file set-dir: rejoin src/<set-dir>/<name>.partNN; fails if unavailable
  local dest="$1" name; name="$(basename "$1")"
  [ -f "$dest" ] && return 0
  if [ ! -d "$ASSETS_DIR/src" ]; then
    rm -rf "$ASSETS_DIR"
    GIT_TERMINAL_PROMPT=0 git clone -q --depth 1 "$ASSETS_URL" "$ASSETS_DIR" 2>/dev/null \
      || { echo "note: $ASSETS_URL not reachable" >&2; return 1; }
  fi
  ls "$ASSETS_DIR/src/$2/$name".part* >/dev/null 2>&1 || return 1
  cat "$ASSETS_DIR/src/$2/$name".part* > "$dest.tmp" && mv "$dest.tmp" "$dest"
}

# --- LibriSpeech -----------------------------------------------------------
# OXOPUS_SKIP_SPEECH=1 skips this part (e.g. when www.openslr.org is not reachable).
LS_URL=https://www.openslr.org/resources/12/dev-clean.tar.gz
LS_TGZ="$C/dl/dev-clean.tar.gz"
LS_SUM=$(awk '$2=="dev-clean.tar.gz"{print $1}' "$ROOT/tools/corpus.sha256")
if [ -z "${OXOPUS_SKIP_SPEECH:-}" ] && [ ! -f "$C/orig/speech_long.wav" ]; then
  [ -f "$LS_TGZ" ] || fetch_asset "$LS_TGZ" librispeech || curl -fL --retry 3 "$LS_URL" -o "$LS_TGZ" || { echo "FAILED host: www.openslr.org" >&2; exit 1; }
  if [ -n "$LS_SUM" ]; then echo "$LS_SUM  $LS_TGZ" | sha256sum -c --quiet - || { echo "checksum mismatch: $LS_TGZ" >&2; exit 1; }
  else echo "note: no checksum pinned for dev-clean.tar.gz; got $(sha256sum "$LS_TGZ" | cut -d' ' -f1)" >&2; fi
  tar -tzf "$LS_TGZ" | grep '\.flac$' | LC_ALL=C sort > "$C/dl/flac.list"
  # one utterance per speaker for the first six speakers, then the first 120 overall
  awk -F/ '!seen[$3]++ { print }' "$C/dl/flac.list" | head -6 > "$C/dl/pick.list"
  head -120 "$C/dl/flac.list" >> "$C/dl/pick.list"
  sort -u "$C/dl/pick.list" > "$C/dl/extract.list"
  mkdir -p "$C/dl/ls" && tar -xzf "$LS_TGZ" -C "$C/dl/ls" -T "$C/dl/extract.list"
  i=0
  awk -F/ '!seen[$3]++ { print }' "$C/dl/flac.list" | head -6 | while read -r f; do
    i=$((i+1)); "${FF[@]}" -i "$C/dl/ls/$f" -c:a pcm_s16le "$C/orig/speech_0$i.wav"
  done
  : > "$C/dl/concat.txt"
  head -120 "$C/dl/flac.list" | while read -r f; do echo "file '$C/dl/ls/$f'" >> "$C/dl/concat.txt"; done
  "${FF[@]}" -f concat -safe 0 -i "$C/dl/concat.txt" -c:a pcm_s16le "$C/orig/speech_long.wav"
  rm -rf "$C/dl/ls"
fi

# --- music (SQAM zip and/or local files) -------------------------------------
# SQAM: normally rejoined from oxopus-assets; otherwise MANUAL DOWNLOAD. Get TECH3253_SQAM_FLAC.zip from tech.ebu.ch
# (https://tech.ebu.ch/publications/sqamcd) and put it at
# corpus/dl/TECH3253_SQAM_FLAC.zip, or point OXOPUS_SQAM_ZIP at it.
# Items (track numbers, titles from the FLAC tags): 11 double-bass, 27 castanets,
# 31 cymbal, 35 glockenspiel, 40 harpsichord, 60 piano (Schubert), 63 soloists
# (Verdi), 65 orchestra (R. Strauss), 69 ABBA, 70 Eddie Rabbitt (pop). EBU SQAM
# is "not for commercial use": the corpus stays out of git.
SQAM_ZIP="${OXOPUS_SQAM_ZIP:-$C/dl/TECH3253_SQAM_FLAC.zip}"
SQAM_ITEMS="11:doublebass 27:castanets 31:cymbal 35:glockenspiel 40:harpsichord 60:piano_schubert 63:soloists_verdi 65:orchestra_strauss 69:abba 70:eddie_rabbitt"
[ -f "$SQAM_ZIP" ] || fetch_asset "$SQAM_ZIP" sqam || true
SQAM_SUM=$(awk '$2=="TECH3253_SQAM_FLAC.zip"{print $1}' "$ROOT/tools/corpus.sha256")
if [ -f "$SQAM_ZIP" ] && [ -n "$SQAM_SUM" ]; then
  echo "$SQAM_SUM  $SQAM_ZIP" | sha256sum -c --quiet - || { echo "checksum mismatch: $SQAM_ZIP" >&2; exit 1; }
fi
if [ -f "$SQAM_ZIP" ] && [ ! -d "$C/dl/sqam" ]; then
  python3 -I -c "import zipfile,sys;zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$SQAM_ZIP" "$C/dl/sqam"
fi
add_music() { # file
  local out="$C/orig/music_$(basename "${1%.*}" | tr -c 'A-Za-z0-9\n' _).wav"
  [ -f "$out" ] || "${FF[@]}" -i "$1" -t 60 -c:a pcm_s16le "$out"
}
if [ -n "${OXOPUS_MUSIC_DIR:-}" ]; then
  while IFS= read -r f; do add_music "$f"; done < <(find "$OXOPUS_MUSIC_DIR" -type f \( -name '*.wav' -o -name '*.flac' -o -name '*.mp3' -o -name '*.opus' -o -name '*.ogg' -o -name '*.m4a' \) | LC_ALL=C sort)
fi
if [ -d "$C/dl/sqam" ]; then
  for it in $SQAM_ITEMS; do
    out="$C/orig/sqam_${it%%:*}_${it#*:}.wav"
    [ -f "$out" ] || "${FF[@]}" -i "$C/dl/sqam/${it%%:*}.flac" -t 60 -c:a pcm_s16le "$out"
  done
fi
if [ -z "$(find "$C/orig" \( -name "music_*.wav" -o -name "sqam_*.wav" \) -print -quit)" ]; then
  cat >&2 <<MSG
warning: no music in corpus/orig. Download the EBU SQAM FLAC set by hand (the
site blocks scripts): https://tech.ebu.ch/publications/sqamcd -> "SQAM FLAC",
save it as corpus/dl/TECH3253_SQAM_FLAC.zip (or set OXOPUS_SQAM_ZIP=...), or set
OXOPUS_MUSIC_DIR to a folder of your own tracks, then rerun this script.
MSG
fi

# --- f32 versions of every original -------------------------------------------
for w in "$C"/orig/*.wav; do
  n="$(basename "${w%.wav}")"
  [ -f "$C/f32/${n}_m.f32" ] || "${FF[@]}" -i "$w" -ar 48000 -ac 1 -af aresample=resampler=swr:filter_size=32 -f f32le "$C/f32/${n}_m.f32"
  [ -f "$C/f32/${n}_s.f32" ] || "${FF[@]}" -i "$w" -ar 48000 -ac 2 -af aresample=resampler=swr:filter_size=32 -f f32le "$C/f32/${n}_s.f32"
done

# --- synthetic signals ----------------------------------------------------------
[ -f "$C/syn/white_s.f32" ] || python3 -I "$ROOT/tools/gen_signals.py" "$C/syn"

# --- verify pinned checksums of the files we have ------------------------------------
# (orig/*.wav are lossless decodes of the downloads, so they are reproducible;
# f32 files depend on the ffmpeg resampler version and are not pinned)
( cd "$C" && grep -Ev ' (dev-clean.tar.gz|TECH3253_SQAM_FLAC.zip)$' "$ROOT/tools/corpus.sha256" | while read -r sum f; do
    [ -f "$f" ] && echo "$sum  $f"; done > "$C/dl/present.sha256"
  [ ! -s "$C/dl/present.sha256" ] || sha256sum -c --quiet "$C/dl/present.sha256" ) || { echo "corpus checksum mismatch" >&2; exit 1; }
echo "corpus: $(ls "$C/orig" | wc -l) originals, $(ls "$C/f32" | wc -l) f32, $(ls "$C/syn" | wc -l) synthetic"
