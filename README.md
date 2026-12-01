# celtdec

A contained, CELT-only Opus decoder in Rust, written as an exercise in building
a decoder as fast as FFmpeg's native one for offline music decoding.

Scope: CELT-only packets (TOC configs 16–31), mono or stereo, all frame sizes.
Out of scope: SILK, hybrid, packet-loss concealment, multistream.

## Status

- [x] Milestone 1: Ogg demux, packet framing, range decoder, CELT frame prefix
      (silence, postfilter, transient, intra, coarse energy, tf_res, spread).
      Symbol-for-symbol identical to libopus on 4 music tracks at 64/128 kbps
      and on 28k random CELT payloads.
- [x] Milestone 2: full scalar CELT decode. **Bit-exact** with libopus built as
      pure C (`-DOPUS_DISABLE_INTRINSICS=ON`, no `FLOAT_APPROX`) on real music
      (64–510 kbps, 2.5–60 ms frames, NB/WB/SWB/FB, mono and stereo, packet
      codes 0–3) and on 24k random packets. `unsafe` is confined to `bands.rs`
      (which keeps libopus's buffer aliasing on purpose) and one f32-to-complex
      slice cast in `mdct.rs`.
- [x] Milestone 3: AVX2 (runtime-detected, still bit-exact): 1.3× faster than
      libopus pure C, slightly faster than libopus with the redapple AVX2
      series, ~5% behind FFmpeg's decoder.

## Speed (decode only, one core, Xeon @ 2.3 GHz, shared machine ±3%)

**11 full tracks, ~56 min of music** (rock, electronic, pop, hip-hop),
encoded with libopus at complexity 10; total decode time, best of 3 per track:

| decoder | 64 kbps | 128 kbps | bit-exact with libopus |
|---|---|---|---|
| celtdec, AVX2, fast mode (`set_fast(true)`) | 3374 ms | 4931 ms | no (139–142 dB SNR, ≤ 1 LSB at 16 bit on 0.02–0.08% of samples) |
| FFmpeg native (libavcodec master) | 3418 ms | 4953 ms | no (≈53 dB SNR) |
| celtdec, AVX2 (default) | 3615 ms | 5178 ms | **yes, all 22 decodes** |
| libopus pure C | 4620 ms | 6214 ms | reference |

Fast mode and FFmpeg are on par (within measurement noise; each wins on
about half the tracks). Exact mode is 4–5% behind FFmpeg and 1.2–1.3×
faster than libopus pure C.

**One 40 s mix looped to 400 s, 64 kbps** (best of 10, interleaved). This
single input flatters fast mode; prefer the table above:

| decoder | time | × realtime | bit-exact with libopus |
|---|---|---|---|
| celtdec, AVX2, fast mode | ~371 ms | ~1080× | no |
| FFmpeg native | ~381 ms | ~1050× | no |
| celtdec, AVX2 (default) | ~398–403 ms | ~1000× | yes |
| libopus + redapple AVX2 series | ~416–418 ms | ~960× | yes (vs its own scalar) |
| celtdec, scalar (`CELTDEC_NO_SIMD=1`) | ~501 ms | ~800× | yes |
| libopus pure C | ~519–527 ms | ~765× | reference |

All SIMD in celtdec keeps output bit-identical: each vector lane performs the
same float operations, in the same order, as the scalar code (no FMA).
Vectorised: FFT butterflies, IMDCT rotations and TDAC mirror, comb
postfilter, spreading rotations with stride ≥ 4, band scaling.

What remains is mostly serial by construction: CWRS pulse decoding
(each dimension depends on the previous one), the stride-1 spreading
rotation and the de-emphasis IIR. Together they are ~40% of the cycles.
Evaluating those two recurrences as blocked parallel scans was tried first
and gained only ~1%; FMA (below) is what pays off.

**Fast mode** (`CeltDecoder::set_fast(true)`, needs AVX2 + FMA) drops
bit-exactness the way FFmpeg does: the spreading rotation and de-emphasis
recurrences use fused multiply-adds, halving their per-step latency. That is
5–10% faster than exact mode and on par with FFmpeg, at ~140 dB SNR against
libopus (FFmpeg's decoder: ~53 dB). `cargo test` checks it stays > 120 dB.

CWRS pulse decoding was also tried in a branch-free form (the codebook-size
table is monotonic, so each magnitude search becomes an AVX2 compare +
popcount over a transposed column or the contiguous row). Pulse vectors were
identical to the scalar walk on every (n, k) CELT can request, but decoding
was 1–3% slower in all three variants (full, zero-test + count, count only
when pulses ≥ dimensions): on music at 64 kbps vectors are short and dense
(n ≈ 14.5, k ≈ 8.9, 36% non-zero), so the extra compare/movemask/popcount
latency on the per-dimension dependency chain costs more than the branch
mispredictions it removes. Zero-run skipping was ruled out for the same
reason (runs average under two dimensions).

Measured with `tools/bench_ffmpeg.c`, `tools/bench_libopus.c` and
`cargo run --release --bin bench`.

## SILK (mono, SILK-only)

`src/silk.rs` is a bit-exact port of the libopus SILK decoder (fixed-point, so
exactness is straightforward): NB/MB/WB, 10/20/40/60 ms frames, LBRR parsed and
skipped, and the 5 ms CELT redundancy frames encoders emit around SILK
bandwidth switches. Output is resampled to 48 kHz exactly as libopus does.

Verified bit-identical to plain-C libopus on 252 generated streams (6 sources x
NB/MB/WB x bitrates x frame sizes, plus FEC/DTX variants), on the "I Have a
Dream" speech at several configs, and on ~120k fuzzed packets. Regression
streams live in `tests/data/silk_*.pkts`.

Speed on 987 s of speech (one core, best of 5): WB 20 ms 613 ms (1611x
realtime), MB 20 ms 476 ms, NB 60 ms 373 ms; plain-C libopus takes 684 / 502 /
389 ms. The resampler FIR uses SSE2 `pmaddwd` and the LPC synthesis is unrolled
per order; both stay exact.

Not implemented: PLC/CNG (frames of 1 byte or less decode to silence where
libopus conceals), stereo SILK, hybrid, CELT<->SILK mode switches (these
return `Unsupported`).

## Layout

- `range.rs`: range decoder; `celt.rs`: frame prefix; `rate.rs`: allocation;
  `vq.rs`: PVQ/CWRS; `bands.rs`: band decoding; `mdct.rs`: kiss FFT + IMDCT;
  `decoder.rs`: frame loop, postfilter, de-emphasis; `fft_avx2.rs`: AVX2 kernels
  (runtime-detected; `CELTDEC_NO_SIMD=1` forces the scalar path).
- `modes.rs`, `pvq_table.rs`: tables generated from libopus sources.
- Frames of ≤ 1 byte (lost packets) decode as silence; libopus would run PLC.

## Checking against libopus

`cargo test` checks bit-exactness on three synthetic fixtures. For other
files: `decode file.opus out.f32`, then `tools/refdec packets.bin ref.f32`
(libopus) and `tools/cmp.py out.f32 ref.f32`.

`dump file.opus packets.bin` prints one line per frame and writes
length-prefixed packets. The instrumented libopus harness prints the same
format with `OPUS_DUMP=1`; the outputs must be byte-identical.
