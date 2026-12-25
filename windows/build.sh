#!/usr/bin/env bash
# Cross-builds the Windows x86-64 benchmark (window + one program per codec) on Linux with MinGW-w64.
# Needs: mingw-w64 nasm cmake mono-devel, rustup target x86_64-pc-windows-gnu.
# Output: windows/out/opus-bench/ and windows/out/opus-bench-windows.zip
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
H=x86_64-w64-mingw32
CC=$H-gcc
W="$ROOT/windows/work"
OUT="$ROOT/windows/out/opus-bench"
mkdir -p "$W" "$OUT/bin"
printf 'set(CMAKE_SYSTEM_NAME Windows)\nset(CMAKE_SYSTEM_PROCESSOR AMD64)\nset(CMAKE_C_COMPILER %s)\nset(CMAKE_RC_COMPILER %s)\nset(CMAKE_CXX_COMPILER %s)\n' "$CC" "$H-windres" "$H-g++" > "$W/mingw.cmake"
# GCC on Win64 may spill AVX registers to a 16-byte aligned stack (GCC bug 54412)
SAFE="-Wa,-muse-unaligned-vector-move"
CFL=(-O2 "$SAFE" -static)
# clock_gettime (used by the timing harnesses) is in winpthreads; libraries go after the sources
CLOCK=-lpthread

[ -d "$W/opus" ] || git clone -q --depth 1 -b v1.6.1 https://github.com/xiph/opus.git "$W/opus"
for v in simd c; do
  extra=(-DCMAKE_C_FLAGS="$SAFE")
  [ $v = c ] && extra=(-DOPUS_DISABLE_INTRINSICS=ON -DCMAKE_C_FLAGS="-ffp-contract=off $SAFE")
  cmake -S "$W/opus" -B "$W/opus-$v" -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE="$W/mingw.cmake" \
    -DOPUS_FLOAT_APPROX=OFF -DBUILD_SHARED_LIBS=OFF -DOPUS_BUILD_PROGRAMS=OFF -DOPUS_BUILD_TESTING=OFF \
    -DOPUS_FORTIFY_SOURCE=OFF -DOPUS_STACK_PROTECTOR=OFF "${extra[@]}" >/dev/null
  cmake --build "$W/opus-$v" --target opus -j"$(nproc)" >/dev/null
  I="$W/opus/include"; L="$W/opus-$v/libopus.a"
  $CC "${CFL[@]}" -I"$I" "$ROOT/tools/app_bench.c" "$L" -lm $CLOCK -o "$OUT/bin/enc_opus_$v.exe"
  $CC "${CFL[@]}" -I"$I" "$ROOT/tools/bench_libopus.c" "$L" -lm $CLOCK -o "$OUT/bin/dec_opus_$v.exe"
done
$CC "${CFL[@]}" -I"$W/opus/include" "$ROOT/tools/refdec.c" "$W/opus-simd/libopus.a" -lm $CLOCK -o "$OUT/bin/refdec.exe"

[ -d "$W/flac" ] || git clone -q --depth 1 -b 1.5.0 https://github.com/xiph/flac.git "$W/flac"
cmake -S "$W/flac" -B "$W/flac-build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE="$W/mingw.cmake" \
  -DCMAKE_C_FLAGS="$SAFE" -DBUILD_SHARED_LIBS=OFF -DWITH_OGG=OFF -DBUILD_CXXLIBS=OFF -DBUILD_PROGRAMS=OFF \
  -DBUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF -DBUILD_DOCS=OFF -DINSTALL_MANPAGES=OFF -DWITH_STACK_PROTECTOR=OFF \
  -DWITH_FORTIFY_SOURCE=OFF >/dev/null
cmake --build "$W/flac-build" --target FLAC -j"$(nproc)" >/dev/null
$CC "${CFL[@]}" -DFLAC__NO_DLL -I"$W/flac/include" "$ROOT/tools/flac_bench.c" "$W/flac-build/src/libFLAC/libFLAC.a" -lm $CLOCK -o "$OUT/bin/dec_flac_libflac.exe"

[ -d "$W/ffmpeg" ] || git clone -q --depth 1 -b n7.1 https://github.com/FFmpeg/FFmpeg.git "$W/ffmpeg"
( cd "$W/ffmpeg"
  ./configure --prefix="$W/ff" --target-os=mingw32 --arch=x86_64 --cross-prefix=$H- --enable-cross-compile \
    --extra-cflags="$SAFE" --extra-ldflags=-static \
    --disable-everything --disable-autodetect --disable-doc --disable-ffprobe --disable-ffplay \
    --disable-network --enable-static --disable-shared \
    --enable-protocol=file --enable-demuxer=flac,wav --enable-parser=flac --enable-decoder=flac,opus,pcm_s16le,pcm_s24le,pcm_f32le \
    --enable-encoder=opus,pcm_f32le --enable-muxer=pcm_f32le --enable-filter=aresample,aformat,anull,atrim >/dev/null
  make -j"$(nproc)" >/dev/null 2>"$W/ffmpeg.log" && make install >/dev/null )
cp "$W/ff/bin/ffmpeg.exe" "$OUT/bin/ffmpeg.exe"
FFL=(-I"$W/ff/include" -L"$W/ff/lib" -lavcodec -lswresample -lavutil -lbcrypt -lm -lpthread)
$CC "${CFL[@]}" "$ROOT/android/native/ff_enc.c" "${FFL[@]}" -o "$OUT/bin/enc_ffmpeg.exe"
$CC "${CFL[@]}" "$ROOT/tools/bench_ffmpeg.c" "${FFL[@]}" -o "$OUT/bin/dec_ffmpeg.exe"

( cd "$ROOT"
  cargo build -q --release --target x86_64-pc-windows-gnu --features devtools --bin appbench --bin bench --bin flacbench )
R="$ROOT/target/x86_64-pc-windows-gnu/release"
cp "$R/appbench.exe" "$OUT/bin/enc_oxopus.exe"
cp "$R/bench.exe" "$OUT/bin/dec_oxopus.exe"
cp "$R/flacbench.exe" "$OUT/bin/dec_flac_oxopus.exe"
( cd "$ROOT/tools/cmp_opus1"
  cargo build -q --release --locked --target x86_64-pc-windows-gnu )
cp "$ROOT/tools/cmp_opus1/target/x86_64-pc-windows-gnu/release/cmp_opus1.exe" "$OUT/bin/"

# compiled against the .NET Framework 4.8 API, not Mono's, which has methods Windows lacks
API=/usr/lib/mono/4.8-api
mcs -nologo -optimize+ -target:winexe -platform:x64 -noconfig -nostdlib \
  -r:$API/mscorlib.dll -r:$API/System.dll -r:$API/System.Core.dll -r:$API/System.Windows.Forms.dll -r:$API/System.Drawing.dll \
  -out:"$OUT/opus-bench.exe" "$ROOT/windows/OpusBench.cs"
cp "$ROOT/windows/README.txt" "$ROOT/LICENSE" "$ROOT/NOTICE" "$OUT/"
cp "$W/opus/COPYING" "$OUT/COPYING.libopus"; cp "$W/flac/COPYING.Xiph" "$OUT/COPYING.libflac"
cp "$W/ffmpeg/COPYING.LGPLv2.1" "$OUT/COPYING.ffmpeg"
( cd "$OUT/.." && rm -f opus-bench-windows.zip && zip -qr opus-bench-windows.zip opus-bench )
ls -lh "$OUT" "$OUT/bin" "$OUT/../opus-bench-windows.zip"
