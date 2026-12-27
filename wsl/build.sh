#!/usr/bin/env bash
# Builds the codec benchmark for x86-64 Linux / WSL as static programs, plus wsl/bench.sh.
# Needs: gcc g++ cmake nasm make git, Rust. Output: wsl/out/opus-bench-wsl.tar.gz
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
W="$ROOT/wsl/work"
OUT="$ROOT/wsl/out/opus-bench"
mkdir -p "$W" "$OUT/bin"
CC=gcc
CFL=(-O2 -static)

[ -d "$W/opus" ] || git clone -q --depth 1 -b v1.6.1 https://github.com/xiph/opus.git "$W/opus"
for v in simd c; do
  extra=()
  [ $v = c ] && extra=(-DOPUS_DISABLE_INTRINSICS=ON -DCMAKE_C_FLAGS=-ffp-contract=off)
  cmake -S "$W/opus" -B "$W/opus-$v" -DCMAKE_BUILD_TYPE=Release -DOPUS_FLOAT_APPROX=OFF -DBUILD_SHARED_LIBS=OFF \
    -DOPUS_BUILD_PROGRAMS=OFF -DOPUS_BUILD_TESTING=OFF "${extra[@]}" >/dev/null
  cmake --build "$W/opus-$v" --target opus -j"$(nproc)" >/dev/null
  $CC "${CFL[@]}" -I"$W/opus/include" "$ROOT/tools/app_bench.c" "$W/opus-$v/libopus.a" -lm -o "$OUT/bin/enc_opus_$v"
  $CC "${CFL[@]}" -I"$W/opus/include" "$ROOT/tools/bench_libopus.c" "$W/opus-$v/libopus.a" -lm -o "$OUT/bin/dec_opus_$v"
done
$CC "${CFL[@]}" -I"$W/opus/include" "$ROOT/tools/refdec.c" "$W/opus-simd/libopus.a" -lm -o "$OUT/bin/refdec"

[ -d "$W/flac" ] || git clone -q --depth 1 -b 1.5.0 https://github.com/xiph/flac.git "$W/flac"
cmake -S "$W/flac" -B "$W/flac-build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DWITH_OGG=OFF \
  -DBUILD_CXXLIBS=OFF -DBUILD_PROGRAMS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF -DBUILD_DOCS=OFF \
  -DINSTALL_MANPAGES=OFF >/dev/null
cmake --build "$W/flac-build" --target FLAC -j"$(nproc)" >/dev/null
$CC "${CFL[@]}" -DFLAC__NO_DLL -I"$W/flac/include" "$ROOT/tools/flac_bench.c" "$W/flac-build/src/libFLAC/libFLAC.a" -lm -o "$OUT/bin/dec_flac_libflac"

[ -d "$W/ffmpeg" ] || git clone -q --depth 1 -b n7.1 https://github.com/FFmpeg/FFmpeg.git "$W/ffmpeg"
( cd "$W/ffmpeg"
  ./configure --prefix="$W/ff" --extra-ldflags=-static --disable-everything --disable-autodetect --disable-doc \
    --disable-ffprobe --disable-ffplay --disable-network --enable-static --disable-shared \
    --enable-protocol=file --enable-demuxer=flac,wav,pcm_f32le --enable-parser=flac \
    --enable-decoder=flac,opus,pcm_s16le,pcm_s24le,pcm_f32le --enable-encoder=opus,pcm_f32le,pcm_s16le \
    --enable-muxer=pcm_f32le,wav --enable-filter=aresample,aformat,anull,atrim >/dev/null
  make -j"$(nproc)" >/dev/null 2>"$W/ffmpeg.log" && make install >/dev/null )
cp "$W/ff/bin/ffmpeg" "$OUT/bin/"
FFL=(-I"$W/ff/include" -L"$W/ff/lib" -lavcodec -lswresample -lavutil -lm -lpthread)
$CC "${CFL[@]}" "$ROOT/android/native/ff_enc.c" "${FFL[@]}" -o "$OUT/bin/enc_ffmpeg"
$CC "${CFL[@]}" "$ROOT/tools/bench_ffmpeg.c" "${FFL[@]}" -o "$OUT/bin/dec_ffmpeg"

T=x86_64-unknown-linux-gnu
( cd "$ROOT"
  RUSTFLAGS="-C target-feature=+crt-static" cargo build -q --release --target $T --features devtools \
    --bin appbench --bin bench --bin flacbench )
cp "$ROOT/target/$T/release/appbench" "$OUT/bin/enc_oxopus"
cp "$ROOT/target/$T/release/bench" "$OUT/bin/dec_oxopus"
cp "$ROOT/target/$T/release/flacbench" "$OUT/bin/dec_flac_oxopus"
( cd "$ROOT/tools/cmp_opus1"
  RUSTFLAGS="-C target-feature=+crt-static" cargo build -q --release --locked --target $T )
cp "$ROOT/tools/cmp_opus1/target/$T/release/cmp_opus1" "$OUT/bin/"

cp "$ROOT/wsl/bench.sh" "$ROOT/LICENSE" "$ROOT/NOTICE" "$OUT/"
cp "$W/opus/COPYING" "$OUT/COPYING.libopus"; cp "$W/flac/COPYING.Xiph" "$OUT/COPYING.libflac"
cp "$W/ffmpeg/COPYING.LGPLv2.1" "$OUT/COPYING.ffmpeg"
tar -C "$OUT/.." -czf "$OUT/../opus-bench-wsl.tar.gz" opus-bench
ls -lh "$OUT/bin" "$OUT/../opus-bench-wsl.tar.gz"
