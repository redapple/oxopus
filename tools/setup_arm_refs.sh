#!/usr/bin/env bash
# References of the encoder's stock arm64 mode: libopus 1.6.1 built with clang and CMake's
# defaults (-ffp-contract=on, so `a * b + c` inside one expression becomes an FMA, plus libopus's
# NEON intrinsics; no FLOAT_APPROX), as an app building it with the NDK and CMake gets by default.
# Other builds give other packets: `configure` turns FLOAT_APPROX on for arm64 (Debian packages
# use it), and Android's own system libopus is fixed-point. On an x86 host it
# cross-compiles (clang --target=aarch64-linux-gnu, needs the aarch64 glibc of gcc-aarch64-linux-gnu)
# and the binaries run under qemu-aarch64; on arm64 it builds natively.
#   references/bin/enc_ref_arm        tools/enc_ref.c       (enc_sweep.py --stock-arm)
#   references/bin/enc_ref_arm_trace  the same with tools/libopus-trace.patch (OPUS_DBG=1)
#   references/bin/app_bench_arm      tools/app_bench.c
# NEON is presumed (OPUS_PRESUME_NEON=ON): run-time detection reads /proc/cpuinfo, which under
# qemu describes the host; on arm64 hardware it picks the same NEON kernels.
# Needs tools/setup_references.sh first (the libopus checkout), cmake and clang.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REF="$ROOT/references"; BIN="$REF/bin"
[ -d "$REF/opus/.git" ] || { echo "run tools/setup_references.sh first" >&2; exit 1; }
if [ "$(uname -m)" = aarch64 ]; then
  CROSS=(); CC=(clang)
else
  CROSS=(-DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 -DCMAKE_C_COMPILER_TARGET=aarch64-linux-gnu)
  CC=(clang --target=aarch64-linux-gnu --gcc-toolchain=/usr)
fi
build() { # src build-dir extra-cflags
  cmake -S "$1" -B "$2" "${CROSS[@]}" -DCMAKE_C_COMPILER=clang "-DCMAKE_C_FLAGS=${CC[*]:1} $3" \
    -DCMAKE_BUILD_TYPE=Release -DOPUS_PRESUME_NEON=ON -DBUILD_SHARED_LIBS=OFF \
    -DOPUS_BUILD_PROGRAMS=OFF -DOPUS_BUILD_TESTING=OFF >/dev/null
  cmake --build "$2" --target opus -j"$(nproc)" >/dev/null
}
build "$REF/opus" "$REF/build-opus-arm" ""
TR="$REF/src-opus-arm-trace"
if [ ! -f "$TR/.patched" ]; then
  rm -rf "$TR"; mkdir -p "$TR"
  git -C "$REF/opus" archive HEAD | tar -x -C "$TR"
  patch -s -p1 -d "$TR" < "$ROOT/tools/libopus-trace.patch"
  touch "$TR/.patched"
fi
build "$TR" "$REF/build-opus-arm-trace" "-include stdio.h" # the patch's printf; clang rejects implicit declarations
mkdir -p "$BIN"
"${CC[@]}" -O2 -I"$REF/opus/include" "$ROOT/tools/enc_ref.c" "$REF/build-opus-arm/libopus.a" -lm -o "$BIN/enc_ref_arm"
"${CC[@]}" -O2 -I"$REF/opus/include" "$ROOT/tools/enc_ref.c" "$REF/build-opus-arm-trace/libopus.a" -lm -o "$BIN/enc_ref_arm_trace"
"${CC[@]}" -O2 -I"$REF/opus/include" "$ROOT/tools/app_bench.c" "$REF/build-opus-arm/libopus.a" -lm -o "$BIN/app_bench_arm"
echo "built $BIN/enc_ref_arm, enc_ref_arm_trace, app_bench_arm"
