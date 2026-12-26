#!/usr/bin/env bash
# Cross-builds the benchmark executables for arm64 Android into jniLibs.
# They are named lib*.so so that Android installs them as executable files.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
: "${ANDROID_NDK_HOME:?set ANDROID_NDK_HOME}"
API=29
TC="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin"
CC="$TC/aarch64-linux-android$API-clang"
W="$ROOT/android/native/work"
OUT="$ROOT/android/app/src/main/jniLibs/arm64-v8a"
mkdir -p "$W" "$OUT"

[ -d "$W/opus" ] || git clone -q --depth 1 -b v1.6.1 https://github.com/xiph/opus.git "$W/opus"
for v in neon c approx; do
  # approx: the reference for opus1, whose CELT packets and samples are those of a FLOAT_APPROX build
  # (its SILK encoder is a port of the fixed-point one: speech packets match no float build)
  fa=OFF; [ $v = approx ] && fa=ON
  extra=(); # the exactness reference: no intrinsics, and no fused multiply-adds, which
  # clang forms by default on arm64 and oxopus never does
  [ $v = c ] && extra=(-DOPUS_DISABLE_INTRINSICS=ON -DCMAKE_C_FLAGS=-ffp-contract=off)
  cmake -S "$W/opus" -B "$W/opus-$v" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-$API -DOPUS_FLOAT_APPROX=$fa \
    -DBUILD_SHARED_LIBS=OFF -DOPUS_BUILD_PROGRAMS=OFF -DOPUS_BUILD_TESTING=OFF "${extra[@]}"
  cmake --build "$W/opus-$v" --target opus -j"$(nproc)"
  I="$W/opus/include"; L="$W/opus-$v/libopus.a"
  "$CC" -O2 -I"$I" "$ROOT/tools/app_bench.c" "$L" -lm -o "$OUT/libenc_opus_$v.so"
  "$CC" -O2 -I"$I" "$ROOT/tools/bench_libopus.c" "$L" -lm -o "$OUT/libdec_opus_$v.so"
done
"$CC" -O2 -I"$W/opus/include" "$ROOT/tools/refdec.c" "$W/opus-neon/libopus.a" -lm -o "$OUT/librefdec.so"
"$CC" -O2 -I"$W/opus/include" "$ROOT/tools/refdec.c" "$W/opus-approx/libopus.a" -lm -o "$OUT/librefdec_approx.so"

# libFLAC, the reference for the FLAC decode timing (its default CMake Release build, NEON included)
[ -d "$W/flac" ] || git clone -q --depth 1 -b 1.5.0 https://github.com/xiph/flac.git "$W/flac"
cmake -S "$W/flac" -B "$W/flac-build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-$API -DBUILD_SHARED_LIBS=OFF -DWITH_OGG=OFF \
  -DBUILD_CXXLIBS=OFF -DBUILD_PROGRAMS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF -DBUILD_DOCS=OFF \
  -DINSTALL_MANPAGES=OFF
cmake --build "$W/flac-build" --target FLAC -j"$(nproc)"
"$CC" -O2 -DFLAC__NO_DLL -I"$W/flac/include" "$ROOT/tools/flac_bench.c" "$W/flac-build/src/libFLAC/libFLAC.a" -lm -o "$OUT/libdec_flac_libflac.so"

[ -d "$W/ffmpeg" ] || git clone -q --depth 1 -b n7.1 https://github.com/FFmpeg/FFmpeg.git "$W/ffmpeg"
( cd "$W/ffmpeg"
  ./configure --prefix="$W/ff" --target-os=android --arch=aarch64 --enable-cross-compile \
    --cc="$CC" --ar="$TC/llvm-ar" --ranlib="$TC/llvm-ranlib" --nm="$TC/llvm-nm" --strip="$TC/llvm-strip" \
    --disable-everything --disable-autodetect --disable-doc --disable-ffprobe --disable-ffplay \
    --disable-network --enable-static --disable-shared \
    --enable-protocol=file --enable-demuxer=flac --enable-parser=flac --enable-decoder=flac,opus \
    --enable-encoder=opus,pcm_f32le --enable-muxer=pcm_f32le --enable-filter=aresample,aformat,anull,atrim
  make -j"$(nproc)" && make install )
cp "$W/ff/bin/ffmpeg" "$OUT/libffmpeg_cli.so"
FFL=(-I"$W/ff/include" -L"$W/ff/lib" -lavcodec -lswresample -lavutil -lm)
"$CC" -O2 "$ROOT/android/native/ff_enc.c" "${FFL[@]}" -o "$OUT/libenc_ffmpeg.so"
"$CC" -O2 "$ROOT/tools/bench_ffmpeg.c" "${FFL[@]}" -o "$OUT/libdec_ffmpeg.so"

( cd "$ROOT"
  CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$CC" cargo build --release --target aarch64-linux-android --features devtools --bin appbench --bin bench --bin flacbench )
cp "$ROOT/target/aarch64-linux-android/release/appbench" "$OUT/libenc_oxopus.so"
cp "$ROOT/target/aarch64-linux-android/release/bench" "$OUT/libdec_oxopus.so"
cp "$ROOT/target/aarch64-linux-android/release/flacbench" "$OUT/libdec_flac_oxopus.so"

( cd "$ROOT/tools/cmp_opus1"   # standalone crate: oxopus vs opus1 harness, needs Rust 1.98
  CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$CC" cargo build --release --locked --target aarch64-linux-android )
cp "$ROOT/tools/cmp_opus1/target/aarch64-linux-android/release/cmp_opus1" "$OUT/libcmp_opus1.so"
