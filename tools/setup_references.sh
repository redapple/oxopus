#!/usr/bin/env bash
# Clones the reference decoders into ./references (gitignored) at pinned
# commits and builds the comparison tools into ./references/bin.
#
#   libopus   plain C float build (-DOPUS_DISABLE_INTRINSICS=ON, -ffp-contract=off: gcc and
#             clang fuse multiply-adds by default on aarch64): the bit-exact reference
#   opus-rs, oxideav-opus: other pure-Rust decoders (tools/cmp)
#   opusenc, opusdec: opus-tools 0.2 + libopusenc 0.3 + opusfile 0.12 + libogg
#                     1.3.5 (release tarballs, sha256 pinned below), linked
#                     statically against the SAME plain-C libopus, so that
#                     `opusenc` output is the byte-for-byte reference.
#   enc_ref, enc_bench: encoder harnesses over the plain-C libopus
#   silk_ref_flt, silk_ref_fix, silk_ref_fix_stock: silk_Encode alone (tools/silk_ref.c) over
#             the float build and the fixed-point builds (docs/FIXED_SILK_PLAN.md)
#
# Pinned versions: libopus v1.6.1 (22244de5a79b), opus-tools 0.2,
# libopusenc 0.3, opusfile 0.12, libogg 1.3.5. Re-running is cheap: every
# step is skipped when its stamp file matches.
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

# libopus, plain C float build (also installed to $PFX for the xiph tools)
PFX="$REF/install"
OPUS_REV="$(git -C "$REF/opus" rev-parse HEAD)"
# a moved/renamed checkout leaves a CMake cache pointing at the old path
if [ -f "$REF/build-opus-c/CMakeCache.txt" ] && ! grep -q "^CMAKE_HOME_DIRECTORY:INTERNAL=$REF/opus\$" "$REF/build-opus-c/CMakeCache.txt"; then
  rm -rf "$REF/build-opus-c"
fi
if [ "$(cat "$REF/build-opus-c/.stamp" 2>/dev/null)" != "$OPUS_REV" ]; then
  cmake -S "$REF/opus" -B "$REF/build-opus-c" -DCMAKE_BUILD_TYPE=Release \
    -DOPUS_DISABLE_INTRINSICS=ON -DOPUS_FLOAT_APPROX=OFF -DBUILD_SHARED_LIBS=OFF \
    -DCMAKE_C_FLAGS=-ffp-contract=off \
    -DOPUS_BUILD_PROGRAMS=OFF -DOPUS_BUILD_TESTING=OFF -DCMAKE_INSTALL_PREFIX="$PFX" >/dev/null
  cmake --build "$REF/build-opus-c" --target opus -j"$(nproc)" >/dev/null
  cmake --install "$REF/build-opus-c" >/dev/null
  echo "$OPUS_REV" > "$REF/build-opus-c/.stamp"
fi
LIBOPUS="$REF/build-opus-c/libopus.a"
# the same revision with CMake defaults (SSE presumed, AVX2/FMA at run time): the
# reference of the encoder's stock x86 mode (enc_ref_stock, enc_sweep.sh --stock)
if [ -f "$REF/build-opus-stock/CMakeCache.txt" ] && ! grep -q "^CMAKE_HOME_DIRECTORY:INTERNAL=$REF/opus\$" "$REF/build-opus-stock/CMakeCache.txt"; then
  rm -rf "$REF/build-opus-stock"
fi
if [ "$(cat "$REF/build-opus-stock/.stamp" 2>/dev/null)" != "$OPUS_REV" ]; then
  cmake -S "$REF/opus" -B "$REF/build-opus-stock" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DOPUS_BUILD_PROGRAMS=OFF -DOPUS_BUILD_TESTING=OFF >/dev/null
  cmake --build "$REF/build-opus-stock" --target opus -j"$(nproc)" >/dev/null
  echo "$OPUS_REV" > "$REF/build-opus-stock/.stamp"
fi
LIBOPUS_STOCK="$REF/build-opus-stock/libopus.a"
# the same revision built fixed-point (OPUS_FIXED_POINT, no ENABLE_RES24 under CMake, so
# opus_res is int16): the reference of the fixed SILK analysis (docs/FIXED_SILK_PLAN.md),
# plain C (build-opus-fix, the contract) and with CMake defaults (build-opus-fix-stock: its
# integer SSE4.1/AVX2/NEON kernels, which give the same bits; silk_sweep.py --ref stock)
FIX_BUILDS=("fix:-DOPUS_DISABLE_INTRINSICS=ON -DCMAKE_C_FLAGS=-ffp-contract=off")
# not on arm64: 1.6.1's CMake build leaves out the assembly that this one calls (celt_pitch_xcorr_neon)
[ "$(uname -m)" = aarch64 ] || FIX_BUILDS+=("fix-stock:")
for v in "${FIX_BUILDS[@]}"; do
  n="${v%%:*}"; read -r -a extra <<< "${v#*:}"
  if [ -f "$REF/build-opus-$n/CMakeCache.txt" ] && ! grep -q "^CMAKE_HOME_DIRECTORY:INTERNAL=$REF/opus\$" "$REF/build-opus-$n/CMakeCache.txt"; then
    rm -rf "$REF/build-opus-$n"
  fi
  if [ "$(cat "$REF/build-opus-$n/.stamp" 2>/dev/null)" != "$OPUS_REV" ]; then
    cmake -S "$REF/opus" -B "$REF/build-opus-$n" -DCMAKE_BUILD_TYPE=Release -DOPUS_FIXED_POINT=ON \
      -DBUILD_SHARED_LIBS=OFF -DOPUS_BUILD_PROGRAMS=OFF -DOPUS_BUILD_TESTING=OFF "${extra[@]}" >/dev/null
    cmake --build "$REF/build-opus-$n" --target opus -j"$(nproc)" >/dev/null
    echo "$OPUS_REV" > "$REF/build-opus-$n/.stamp"
  fi
done

# xiph release tarballs: name url sha256, built static into $PFX
tarball() {
  local name="$1" url="$2" sum="$3" f="$REF/dl/$(basename "$2")"
  mkdir -p "$REF/dl"
  [ -f "$f" ] || curl -fsSL "$url" -o "$f"
  echo "$sum  $f" | sha256sum -c --quiet - || { echo "checksum mismatch: $f" >&2; exit 1; }
  [ -d "$REF/src-$name" ] || { mkdir -p "$REF/src-$name"; tar -xf "$f" -C "$REF/src-$name" --strip-components=1; }
}
build_autotools() { # name url sha256 [configure args...]
  local name="$1" url="$2" sum="$3"; shift 3
  [ -f "$REF/src-$name/.built" ] && return 0
  tarball "$name" "$url" "$sum"
  ( cd "$REF/src-$name" && PKG_CONFIG_PATH="$PFX/lib/pkgconfig:$PFX/lib64/pkgconfig" \
      CPPFLAGS="-D__opus_check_int=opus_check_int -D__opus_check_int_ptr=opus_check_int_ptr -D__opus_check_uint_ptr=opus_check_uint_ptr -D__opus_check_uint8_ptr=opus_check_uint8_ptr -D__opus_check_val16_ptr=opus_check_val16_ptr -D__opus_check_void_ptr=opus_check_void_ptr" LIBS=-lm ./configure -q --prefix="$PFX" --disable-shared --enable-static "$@" >/dev/null &&
    make -s clean >/dev/null; make -s -j"$(nproc)" >/dev/null && make -s install >/dev/null && touch .built )
  echo "built $name"
}
X=https://downloads.xiph.org/releases
build_autotools libogg     $X/ogg/libogg-1.3.5.tar.gz         0eb4b4b9420a0f51db142ba3f9c64b333f826532dc0f48c6410ae51f4799b664
build_autotools opusfile   $X/opus/opusfile-0.12.tar.gz       118d8601c12dd6a44f52423e68ca9083cc9f2bfe72da7a8c1acb22a80ae3550b --disable-http --disable-doc
build_autotools libopusenc $X/opus/libopusenc-0.3.tar.gz      f616d3aff9b2034547894ccb8ab56c36cf1a4acb0d922c5d7119f97bbe58642c --disable-doc
build_autotools opus-tools $X/opus/opus-tools-0.2.tar.gz      b4e56cb00d3e509acfba9a9b627ffd8273b876b4e2408642259f6da28fa0ff86 --without-flac
cp "$PFX/bin/opusenc" "$PFX/bin/opusdec" "$BIN/"
CFLAGS=(-O2 -I"$REF/opus/include")

# Instrumented libopus (same plain-C flags): tools/libopus-trace.patch makes the
# CELT encoder and analysis print intermediate values when OPUS_DBG is set.
# Compare with the Rust side (OXOPUS_DBG=1 encdbg/andump) using tools/trace_cmp.py.
TSTAMP="$OPUS_REV $(sha256sum "$ROOT/tools/libopus-trace.patch" | cut -d' ' -f1)"
if [ "$(cat "$REF/build-opus-trace/.stamp" 2>/dev/null)" != "$TSTAMP" ]; then
  rm -rf "$REF/src-opus-trace" "$REF/build-opus-trace"
  mkdir -p "$REF/src-opus-trace" && git -C "$REF/opus" archive HEAD | tar -x -C "$REF/src-opus-trace"
  patch -s -p1 -d "$REF/src-opus-trace" < "$ROOT/tools/libopus-trace.patch"
  cmake -S "$REF/src-opus-trace" -B "$REF/build-opus-trace" -DCMAKE_BUILD_TYPE=Release \
    -DOPUS_DISABLE_INTRINSICS=ON -DOPUS_FLOAT_APPROX=OFF -DBUILD_SHARED_LIBS=OFF \
    -DOPUS_BUILD_PROGRAMS=OFF -DOPUS_BUILD_TESTING=OFF >/dev/null
  cmake --build "$REF/build-opus-trace" --target opus -j"$(nproc)" >/dev/null
  echo "$TSTAMP" > "$REF/build-opus-trace/.stamp"
fi
LIBOPUS_TRACE="$REF/build-opus-trace/libopus.a"

gcc "${CFLAGS[@]}" "$ROOT/tools/refdec.c"        "$LIBOPUS" -lm -o "$BIN/refdec"
gcc "${CFLAGS[@]}" "$ROOT/tools/bench_libopus.c" "$LIBOPUS" -lm -o "$BIN/bench_libopus" 2>/dev/null
gcc "${CFLAGS[@]}" "$ROOT/tools/app_bench.c"     "$LIBOPUS" -lm -o "$BIN/app_bench"
gcc "${CFLAGS[@]}" "$ROOT/tools/enc_ref.c"       "$LIBOPUS" -lm -o "$BIN/enc_ref"
gcc "${CFLAGS[@]}" "$ROOT/tools/enc_ref.c"       "$LIBOPUS_STOCK" -lm -o "$BIN/enc_ref_stock"
gcc "${CFLAGS[@]}" "$ROOT/tools/enc_ref.c"       "$LIBOPUS_TRACE" -lm -o "$BIN/enc_ref_trace"
gcc "${CFLAGS[@]}" "$ROOT/tools/enc_bench.c"     "$LIBOPUS" -lm -o "$BIN/enc_bench"
gcc -O2 "$ROOT/tools/snr.c" -lm -o "$BIN/snr"
# SILK layer alone (silk_Encode, no Opus top level): tools/silk_ref.c, tools/silk_sweep.py
O="$REF/opus"; SILK_INC=(-O2 -w -DUSE_ALLOCA -I"$O/silk" -I"$O/celt" -I"$O/include" -I"$O")
gcc "${SILK_INC[@]}" -I"$O/silk/float" "$ROOT/tools/silk_ref.c" "$LIBOPUS" -lm -o "$BIN/silk_ref_flt"
gcc "${SILK_INC[@]}" -I"$O/silk/fixed" -DFIXED_POINT=1 "$ROOT/tools/silk_ref.c" "$REF/build-opus-fix/libopus.a" -lm -o "$BIN/silk_ref_fix"
[ "$(uname -m)" = aarch64 ] || gcc "${SILK_INC[@]}" -I"$O/silk/fixed" -DFIXED_POINT=1 -DSTOCK "$ROOT/tools/silk_ref.c" "$REF/build-opus-fix-stock/libopus.a" -lm -o "$BIN/silk_ref_fix_stock"

if pkg-config --exists libavcodec libavutil 2>/dev/null; then
  gcc -O2 "$ROOT/tools/bench_ffmpeg.c" $(pkg-config --cflags --libs libavcodec libavutil) -o "$BIN/bench_ffmpeg"
  echo "ffmpeg: $(pkg-config --modversion libavcodec) (libavcodec)"
else
  echo "ffmpeg: libavcodec/libavutil dev headers not found, skipping bench_ffmpeg"
fi

cargo build --release --manifest-path "$ROOT/tools/cmp/Cargo.toml"
echo "done: tools in $BIN, Rust comparison in tools/cmp/target/release/cmp"
