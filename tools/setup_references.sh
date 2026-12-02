#!/usr/bin/env bash
# Clones the reference decoders into ./references (gitignored) at pinned
# commits and builds the comparison tools into ./references/bin.
#
#   libopus   plain C float build (-DOPUS_DISABLE_INTRINSICS=ON): the bit-exact reference
#   opus-rs, oxideav-opus: other pure-Rust decoders (tools/cmp)
#
# Needs git, cmake, a C compiler and cargo. FFmpeg's decoder is benchmarked
# too if libavcodec/libavutil dev headers are found by pkg-config.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REF="$ROOT/references"
BIN="$REF/bin"
mkdir -p "$REF" "$BIN"

clone() { # name url commit
  if [ ! -d "$REF/$1/.git" ]; then git clone -q "$2" "$REF/$1"; fi
  git -C "$REF/$1" fetch -q --tags origin
  git -C "$REF/$1" checkout -q "$3"
  echo "$1 @ $(git -C "$REF/$1" rev-parse --short HEAD)"
}
clone opus          https://github.com/xiph/opus.git              v1.6.1
clone opus-rs       https://github.com/restsend/opus-rs.git       91f7e8651f6a758b8a2e892b8641b6b2f53a220c
clone oxideav-opus  https://github.com/OxideAV/oxideav-opus.git   21b95834607862c92a65854b25d72ca5e5ae0f96

# libopus, plain C float build
cmake -S "$REF/opus" -B "$REF/build-opus-c" -DCMAKE_BUILD_TYPE=Release \
  -DOPUS_DISABLE_INTRINSICS=ON -DOPUS_FLOAT_APPROX=OFF -DBUILD_SHARED_LIBS=OFF \
  -DOPUS_BUILD_PROGRAMS=OFF -DOPUS_BUILD_TESTING=OFF >/dev/null
cmake --build "$REF/build-opus-c" --target opus -j"$(nproc)" >/dev/null
LIBOPUS="$REF/build-opus-c/libopus.a"
CFLAGS=(-O2 -I"$REF/opus/include")

gcc "${CFLAGS[@]}" "$ROOT/tools/refdec.c"        "$LIBOPUS" -lm -o "$BIN/refdec"
gcc "${CFLAGS[@]}" "$ROOT/tools/bench_libopus.c" "$LIBOPUS" -lm -o "$BIN/bench_libopus" 2>/dev/null
gcc -O2 "$ROOT/tools/snr.c" -lm -o "$BIN/snr"

if pkg-config --exists libavcodec libavutil 2>/dev/null; then
  gcc -O2 "$ROOT/tools/bench_ffmpeg.c" $(pkg-config --cflags --libs libavcodec libavutil) -o "$BIN/bench_ffmpeg"
  echo "ffmpeg: $(pkg-config --modversion libavcodec) (libavcodec)"
else
  echo "ffmpeg: libavcodec/libavutil dev headers not found, skipping bench_ffmpeg"
fi

cargo build --release --manifest-path "$ROOT/tools/cmp/Cargo.toml"
echo "done: tools in $BIN, Rust comparison in tools/cmp/target/release/cmp"
