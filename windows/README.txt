Opus bench for Windows (x86-64)

1. Unzip the whole folder, keeping bin\ next to opus-bench.exe.
2. Run opus-bench.exe. Windows may warn that it is from an unknown publisher:
   it is not signed ("More info", then "Run anyway").
3. Set the bitrate, then choose a FLAC file (or drop it on the window).
   A 1-3 minute track is a good start.
4. "Copy log" copies the results.

What runs (each as its own program in bin\):
  opus_c      libopus 1.6.1, plain C, no intrinsics (oxopus's exactness reference)
  opus_simd   libopus 1.6.1 with SSE/AVX2, CMake defaults
  oxopus      exact mode: same packets as opus_c
  oxopus_fast fast preset: encoder packets as opus_simd; decoder uses FMA
  opus1       the Rust port redapple/opus1, pinned commit
  ffmpeg      FFmpeg 7.1 native Opus (encoder is experimental, CELT only)
  libflac     libFLAC 1.5.0, against oxopus's FLAC decoder

The C parts are built with MinGW-w64 GCC, the Rust parts (oxopus, opus1) with MSVC.

The programs other than oxopus keep their own licences (COPYING.* files).
FFmpeg is LGPL 2.1+, built from the unmodified n7.1 tag of github.com/FFmpeg/FFmpeg.
