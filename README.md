# oxopus

A contained Opus decoder and CELT encoder in Rust, both bit-exact with libopus
(plain C, float build): the decoder's output samples and the encoder's packets
are identical to libopus. Started as an exercise in building a decoder as fast
as FFmpeg's native one for offline decoding; the encoder is faster than plain-C
and stock (SIMD) libopus on music at the same settings, still behind libopus
with the redapple AVX2 series and behind stock libopus on speech (see
[Against stock libopus](#against-stock-libopus-and-the-redapple-avx2-series-2026-12-05)).

Decoder scope: all three Opus modes (CELT, SILK, hybrid), mono or stereo, all
frame sizes, including mode switches as libopus encoders produce them.
Encoder scope: CELT only, mono or stereo, 2.5-20 ms, complexity 0-10,
CBR/VBR/CVBR (see [Encoder](#encoder)).
Out of scope: packet-loss concealment (PLC/CNG/DTX), multistream.

## Status

- [x] Milestone 1: Ogg demux, packet framing, range decoder, CELT frame prefix
      (silence, postfilter, transient, intra, coarse energy, tf_res, spread).
      Symbol-for-symbol identical to libopus on 4 music tracks at 64/128 kbps
      and on 28k random CELT payloads.
- [x] Milestone 2: full scalar CELT decode. **Bit-exact** with libopus built as
      pure C (`-DOPUS_DISABLE_INTRINSICS=ON`, no `FLOAT_APPROX`) on real music
      (64–510 kbps, 2.5–60 ms frames, NB/WB/SWB/FB, mono and stereo, packet
      codes 0–3) and on 24k random packets. The scalar code keeps `unsafe` to `bands.rs`
      (which keeps libopus's buffer aliasing on purpose), one f32-to-complex
      slice cast in `mdct.rs` and the CWRS table lookups in `vq.rs`; the
      AVX2 modules (`fft_avx2.rs`, parts of `silk.rs`) are `unsafe` throughout.
- [x] Milestone 3: AVX2 (runtime-detected, still bit-exact): 1.3× faster than
      libopus pure C, slightly faster than libopus with the redapple AVX2
      series, ~5% behind FFmpeg's decoder.

## Speed (decode only, one core, Xeon @ 2.3 GHz, shared machine ±3%)

**11 full tracks, ~56 min of music** (rock, electronic, pop, hip-hop),
encoded with libopus at complexity 10; total decode time, best of 3 per track:

| decoder | 64 kbps | 128 kbps | bit-exact with libopus |
|---|---|---|---|
| oxopus, AVX2, fast mode (`set_fast(true)`) | 3374 ms | 4931 ms | no (139–142 dB SNR, ≤ 1 LSB at 16 bit on 0.02–0.08% of samples) |
| FFmpeg native (libavcodec master) | 3418 ms | 4953 ms | no (≈53 dB SNR) |
| oxopus, AVX2 (default) | 3615 ms | 5178 ms | **yes, all 22 decodes** |
| libopus pure C | 4620 ms | 6214 ms | reference |

Fast mode and FFmpeg are on par (within measurement noise; each wins on
about half the tracks). Exact mode is 4–5% behind FFmpeg and 1.2–1.3×
faster than libopus pure C.

**One 40 s mix looped to 400 s, 64 kbps** (best of 10, interleaved). This
single input flatters fast mode; prefer the table above:

| decoder | time | × realtime | bit-exact with libopus |
|---|---|---|---|
| oxopus, AVX2, fast mode | ~371 ms | ~1080× | no |
| FFmpeg native | ~381 ms | ~1050× | no |
| oxopus, AVX2 (default) | ~398–403 ms | ~1000× | yes |
| libopus + redapple AVX2 series | ~416–418 ms | ~960× | yes (vs its own scalar) |
| oxopus, scalar (`OXOPUS_NO_SIMD=1`) | ~501 ms | ~800× | yes |
| libopus pure C | ~519–527 ms | ~765× | reference |

All SIMD in oxopus keeps output bit-identical: each vector lane performs the
same float operations, in the same order, as the scalar code (no FMA).
Vectorised: FFT butterflies, IMDCT rotations and TDAC mirror, comb
postfilter, spreading rotations with stride ≥ 4, band scaling.

Mono frames are synthesized once (IMDCT and postfilter on one channel, then
copied) while both channels' state is identical, about 10% faster on mono
CELT and still bit-exact; after a stereo frame the full two-channel path runs
until the next reset.

What remains is mostly serial by construction: CWRS pulse decoding
(each dimension depends on the previous one), the stride-1 spreading
rotation and the de-emphasis IIR. Together they are ~40% of the cycles.
Evaluating those two recurrences as blocked parallel scans was tried first
and gained only ~1%; FMA (below) is what pays off.

**Fast mode** (`OpusDecoder::set_fast(true)`, needs AVX2 + FMA) drops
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

### Against stock libopus and the redapple AVX2 series (2026-12-05)

Same Xeon @ 2.3 GHz, one core, gcc 13, best of 3 rounds x 5 (decoder) or
2 rounds x 2 (encoder), interleaved. Inputs: the 10 EBU SQAM stereo items
concatenated (483 s) and 120 s of LibriSpeech (mono). Streams and encodes
use `OPUS_APPLICATION_AUDIO`, VBR, 20 ms (opusenc's defaults).

libopus builds (all static, CMake Release):

- **plain C**: v1.6.1, `-DOPUS_DISABLE_INTRINSICS=ON` (oxopus's reference);
- **stock**: redapple/opus `main` at the AVX2 series' merge base
  (v1.6.1-106), CMake defaults: SSE/SSE4.1/AVX2 kernels with run-time
  detection, as distributions ship it;
- **+AVX2**: redapple/opus `avx2-denorm` (the 14-commit series), same flags;
- **+AVX2 -march=v3**: the same with `-march=x86-64-v3 -ffp-contract=off`;
- **+AVX2 fast-math**: `-march=x86-64-v3 -ffast-math -DOPUS_FLOAT_APPROX=ON`
  (FMA contraction, reassociation, approximate exp/log), as a ceiling for
  what dropping exactness buys at the compiler level.

`oxopus v3` is built with `RUSTFLAGS="-C target-cpu=x86-64-v3"`; Rust never
contracts to FMA on its own, so it stays bit-exact (checked).

**Decoder** (ms; m64/m128: SQAM at 64/128 kb/s stereo, all CELT;
s24: speech at 24 kb/s mono, SILK and hybrid):

| decoder | m64 | m128 | s24 | output vs plain-C libopus |
|---|---:|---:|---:|---|
| oxopus fast mode | **428** | **637** | 87 | 141.5 dB (m64), 155 dB (s24) |
| oxopus v3, fast mode | 433 | 640 | 85 | same |
| libopus +AVX2 fast-math | 444 | 640 | 120 | not exact |
| oxopus | 448 | 659 | 88 | **identical** |
| oxopus v3 | 449 | 656 | **85** | **identical** |
| libopus +AVX2 -march=v3 | 450 | 657 | 126 | 143.2 dB |
| libopus +AVX2 | 464 | 674 | 126 | 143.2 dB |
| FFmpeg 6.1 native (Ubuntu) | 524 | 716 | 123 | ≈ 53 dB |
| libopus stock | 557 | 766 | 147 | 143.2 dB |
| libopus plain C | 569 | 779 | 144 | reference |

The stock libopus decoder is itself not bit-exact with the plain-C build
(143 dB, from its SSE kernels); the AVX2 series does not change its output.
On CELT, oxopus, the AVX2 libopus and all fast-math variants land within
3-5% of each other. On SILK/hybrid oxopus is 1.4-1.5x faster than every
libopus build: the SILK decoder is fixed point, so exactness costs nothing
there.

**Encoder** (ms; stereo SQAM, speech mono):

| encoder | 64 kb/s c10 | 128 kb/s c5 | speech 24 kb/s c10 | packets |
|---|---:|---:|---:|---|
| libopus +AVX2 fast-math | **1543** | **1342** | 828 | differ from all others |
| libopus +AVX2 -march=v3 | 1650 | 1457 | 805 | = stock |
| libopus +AVX2 | 1728 | 1495 | **802** | = stock |
| oxopus (after the 2026-12-05 encoder round) | 2031 | 1894 | 1055 | **= plain C** |
| libopus stock | 2377 | 1962 | 878 | differ from plain C |
| oxopus (before) | 2534 | 2223 | 1186 | **= plain C** |
| oxopus v3 (before) | 2544 | 2360 | 1071 | = plain C |
| libopus plain C | 2929 | 2685 | 1257 | reference |

Before the encoder round below, oxopus was 1.15-1.2x faster than plain-C
libopus, 7-13% slower than stock libopus, and the AVX2 series was 1.47x faster
than oxopus at c10. callgrind at 64 kb/s c10 (15 s): 907 M instructions for
oxopus vs 571 M for the AVX2 libopus, but `perf` showed that the instruction
counts misled: per-frame `calloc`/`memset` and the transforms were ~1% and ~3%
of the wall time, while the PVQ search, the tonality analysis and a software
`rintf` were the real costs.

**Encoder round, 2026-12-05** (all bit-exact; second interleaved run, best of
2x2, oxopus "after" row above): 64 kb/s c10 2556 -> 2031 ms (-21%), 128 kb/s
c5 2237 -> 1894 ms (-15%), speech 1154 -> 1055 ms (-9%). oxopus is now ahead
of stock libopus on music (but not on speech), and the AVX2 libopus leads by
1.15-1.25x on music and 1.28x on speech. What changed:

- PVQ search (`op_pvq_search`): the AVX2 scan runs on padded scratch
  (`x = 0, y = +inf` past the band, a lane that can never win), so every band
  of 4+ coefficients uses whole 8-lane blocks, and a block with a hit is no
  longer replayed scalar: the remaining lanes are re-tested in vector form
  against each new best. Sign restore and `bits2pulses` are branch-free.
- Tonality analysis: the per-bin phase/tonality loop eight bins at a time
  (`tonality_bins_avx2`; both `fast_atan2f` branches evaluated and blended,
  `cvtps2dq` for `float2int`, a block that overflows falls back to scalar).
- `float2int`/SILK `float2int` through `cvtss2si` (`mathops::lrint`) instead
  of `round_ties_even`, which is a software `rintf` call on baseline x86-64
  (2% of the encode at c10).
- Frame-level checks: NaN-aware AVX2 `maxabs` (scalar fallback on NaN), the
  "ridiculous signal" sum of squares decided lane-wise unless within 1% of the
  threshold, stereo `dc_reject` with both channels in lock-step.
- `pitch_downsample` and `celt_fir5` 8 outputs per step (the FIR reads only
  inputs), a libm `floor` call removed from `transient_analysis`, and the theta
  RDO reuses the first trial's `stereo_itheta` (same restored X/Y).

Not kept: an AVX2 `short_prediction` for the SILK NSQ (exact, but no faster
with the per-call coefficient setup). The SILK gap is the delayed-decision NSQ
(`SilkEncoder::encode` is 45% of a speech encode): libopus's
`NSQ_del_dec_avx2` runs its 4 states in lanes; porting it is the next item.

**Where the AVX2 libopus lead comes from (2026-12-05).** A libopus build
with the redapple AVX2 series but with the stock SSE kernels that change the
float summation order routed back to C (`op_pvq_search`, `celt_inner_prod`,
`dual_inner_prod`, `celt_pitch_xcorr`/`xcorr_kernel`, `comb_filter_const`,
`celt_fir`, `silk_inner_product_FLP`; header `#undef`s) encodes packets
identical to plain C of the same revision, so it is the fastest *exact*
libopus. Full SQAM / 120 s speech, ms:

| encoder | 64 kb/s c10 | 128 kb/s c5 | speech 24 kb/s | speech 16 kb/s |
|---|---:|---:|---:|---:|
| libopus +AVX2 (stock kernels) | 1689 | 1464 | 797 | 769 |
| **oxopus (now)** | **2033** | **1826** | **857** | **834** |
| libopus +AVX2, exact kernels only | 2246 | 2107 | 821 | 813 |
| libopus stock | 2326 | 1907 | 859 | 841 |
| oxopus (encoder round 3) | 2017 | 1828 | 1047 | 1015 |

- **Music: the whole lead is the non-exact kernels.** Restoring them one at a
  time on the 100 s mix at c10 (exact 467 ms -> AVX2 344 ms): the
  `rcpps`/`rsqrtps` PVQ search -43 ms, the reordered AVX2 pitch
  cross-correlation -34, 4-lane `celt_inner_prod` -22, `dual_inner_prod` -16,
  `comb_filter_const` 0. oxopus is 10-15% faster than the exact libopus; the
  remaining 1.2x is the price of plain-C exactness.
- **Speech: the lead was reachable.** The exact libopus is within 3% of the
  AVX2 one; the difference with oxopus was the delayed-decision NSQ, now done
  as libopus's `NSQ_del_dec_avx2` does it (3-4 states in lanes, `DdLanes` in
  `silk_enc/nsq.rs`): per-state steps as 4-lane loops, `silk_SMLAWB` through
  `_mm256_mul_epi32` with `coef << 16` (the high dword of the product is the
  exact `>> 16`), and the warped AR chain kept in the low dwords of 64-bit
  lanes so a tap is sub, mul, shift, add. Plus the warped autocorrelation
  specialised per shaping order. Speech 1047 -> 857 ms (-18%), now 4% behind
  the exact libopus and 1.08x behind the AVX2 one.

**Stock x86 mode: libopus + AVX2 speed (2026-12-05).** The music lead above
comes from four stock kernels that change the float order. The encoder can
run them too: `OpusEncoder::set_stock_x86_kernels(true)` (off by default;
`OXOPUS_STOCK=1` for `appbench`/`encpkts`) ports instruction for instruction
the float kernels a **stock x86-64 libopus** dispatches to on an AVX2+FMA CPU:
`celt_inner_prod_sse`, `dual_inner_prod_sse`, `celt_pitch_xcorr_avx2` (FMA),
`comb_filter_const_sse`, `op_pvq_search_sse2` (`rcpps`/`rsqrtps`) and
`silk_inner_product_FLP_avx2` (FMA), plus the roundings where libopus's
`NSQ_del_dec_avx2` differs from its own C version (64-bit
`silk_sar_round_smulww` for the output samples, add-then-shift rounding; found
when one mono NB SILK config at maximum bitrate diverged). Packets are then
identical to that stock libopus on the same CPU (`tools/enc_sweep.sh <kind>
--stock`, against `references/bin/enc_ref_stock`). They are not plain-C
packets: `rsqrtps`/`rcpps` estimates are implementation-defined, so even stock
libopus can differ between CPU vendors.

100 s SQAM mix and 60 s speech, ms, best of 3x3 interleaved:

| encoder | 64 kb/s c10 | 128 kb/s c5 | speech 24 kb/s c10 |
|---|---:|---:|---:|
| oxopus, stock x86 mode | 339 | **296** | |
| libopus + redapple AVX2 series | **335** | 298 | **406** |
| oxopus (plain-C exact) | 386 | 349 | 427 |
| stock libopus 1.6.1 | 474 | 392 | 440 |

**Full-set check at 128 kb/s c5 (2026-12-05).** On the whole 483 s SQAM set
stock mode first trailed the AVX2 libopus by 5% (1590 vs 1513 ms). Matching
libopus's hot loops by instruction pattern against oxopus's profile put the
difference in `tone_detect`: ~116 ms vs ~81 ms. Three quarters of the frames
retry `tone_lpc` with longer delays (a quarter go to 16 or 32), and oxopus's
one-pass 11-chain retry was slower than libopus's average 3.1 short passes.
`tone_sums_avx2` now computes every delay at once from eight running sums
`x[i] * x[i + off]`, `off` in {0, 1, 2, 4, 8, 16, 32, 64}, one AVX2 lane each,
read at each delay's end (`r02` of delay d and `r01` of delay 2d are the same
sum stopped at different points): bit-identical, both modes. Side by side:
c5 128 kb/s 1578 vs 1575 ms, c10 64 kb/s 1760 vs 1780 ms. Left: the forward
MDCT/FFT (~90 vs ~65 ms) and libc copies (~59 vs ~23 ms); band coding and pitch
are already faster than libopus's.

Stock mode is level with the AVX2 libopus (within the noise of this shared
machine). Getting there also needed fixes that help both modes: a per-frame
copy of the input made only for the debug trace, the prefilter's four
`before`/`after` |x| sums run side by side (each still sequential), fixed
buffers instead of `Vec` pushes in `transient_analysis`, and an in-place
preemphasis (`x[i] - coef * x[i-1]` has no recurrence).

Packets are not portable across libopus builds either: stock libopus
encodes different bytes from plain C (the SSE inner products sum in four
lanes, `op_pvq_search_sse2` uses `rcpps`/`rsqrtps` approximations), and
the same stock library built without its AVX2 kernels (`-DOPUS_X86_MAY_HAVE_AVX2=OFF`)
diverges from the AVX2-dispatched one after 1905 frames of a 60 s item.
Plain C is the only libopus output that is the same on every CPU. Quality
is unaffected: on a 60 s SQAM excerpt at 64 kb/s, plain C, stock and
fast-math encodes give 25.05, 25.12 and 25.12 dB waveform SNR.

Encoder timings: `tools/app_bench.c` (libopus) and `cargo run --release --bin
appbench` (same arguments, same `.pkts` output, so the packets can be
`cmp`ed).

## SILK and hybrid

`src/silk.rs` is a bit-exact port of the libopus SILK decoder (fixed-point, so
exactness is straightforward): NB/MB/WB, 10/20/40/60 ms, mono and stereo
(predictor decoding, mid-only frames, MS->LR), LBRR parsed and skipped, and the
same 48 kHz resampler as libopus. Hybrid frames run SILK and then CELT from
band 17 on the same range decoder (`special_hybrid_folding`, accumulate
de-emphasis). `decode_opus_frame()` in `src/decoder.rs` follows
`opus_decode_frame()`: CELT redundancy frames, CELT/SILK state resets, the
hybrid->SILK fade-out frame.

Verified bit-identical to plain-C libopus on:
- 180 forced-hybrid streams (BBC radio and speech, mono/stereo, SWB/FB,
  10/20 ms, 16–64 kbps);
- 252 mono and 76 stereo SILK-only streams (all bandwidths and frame sizes,
  FEC, bandwidth switches), plus ~120k fuzzed mono packets;
- auto-mode encodes with real mode switching: 60 min BBC Radio 6 Music
  podcast at 8–48 kbps, mono and stereo, 10–60 ms, FEC (several hundred
  CELT<->hybrid and SILK<->hybrid switches), and FFmpeg's own libopus encode
  of the same hour at 32 kbps.

Regression streams: `tests/data/silk_*.pkts`, `tests/data/hyb_*.pkts`.

Speed (one core, best of 5; 10 min of the BBC podcast, 987 s for the speech):

| stream | oxopus | libopus C | libopus SIMD | FFmpeg |
|---|---|---|---|---|
| hybrid stereo FB 20 ms 32k | 775 ms | 1168 ms | 1191 ms | 904 ms |
| hybrid stereo FB 10 ms 48k | 912 ms | 1309 ms | 1395 ms | 1061 ms |
| hybrid mono SWB 20 ms 24k | 502 ms | 772 ms | 788 ms | 595 ms |
| SILK stereo WB 20 ms 24k | 504 ms | 694 ms | 680 ms | 681 ms |
| SILK mono WB 20 ms 24k (speech) | 534 ms | 689 ms | 684 ms | 815 ms |
| SILK mono NB 60 ms 10k (speech) | 300 ms | 387 ms | 378 ms | 384 ms |
| FFmpeg-encoded 32k (83% CELT, 17% hybrid) | 607 ms | 760 ms | 878 ms | 527 ms |

SILK SIMD (AVX2, runtime-detected, integer-exact): the resampler's polyphase
FIR computes 8 outputs per iteration; the LPC synthesis sums taps 2..15 in
vector lanes using (s*a)>>16 = (s>>16)*a + (((s&0xFFFF)*a)>>16) and keeps the
two newest taps scalar, off the recurrence's critical path; the stereo
channels' 2x upsampler IIRs run interleaved.

Not implemented: PLC/CNG (frames of 1 byte or less decode to silence where
libopus conceals), and mode switches *without* a redundancy frame, which
libopus handles by running PLC (returns `Unsupported`; libopus encoders always
send redundancy, so this only shows up after packet loss).

### Second machine, Ubuntu FFmpeg 6.1 (2026-12-02)

Core i7-1370P (13th gen), one core. libavcodec 60.31 / FFmpeg 6.1 from the
distribution (not master), `tools/bench_ffmpeg.c`; libopus is plain C built
from source with `-DOPUS_DISABLE_INTRINSICS=ON`. oxopus built with fat LTO
and `codegen-units=1`. Best of 8 (best of 30 for the short streams),
interleaved runs, range over 3 rounds. The 6 min track is a 60 s music clip
looped 6x, encoded with `opusenc --comp 10`.

| stream | oxopus | oxopus fast | FFmpeg 6.1 | libopus C |
|---|---|---|---|---|
| CELT music 64k, 6 min | 239-258 ms | 218-224 ms | 226-240 ms | 300-312 ms |
| CELT music 128k, 6 min | 332-341 ms | 319-329 ms | 332-351 ms | 408-420 ms |
| hybrid stereo FB 20 ms 32k | 11.9-12.5 ms | | 14.2-14.4 ms | 17.4-17.7 ms |
| SILK mono WB 20 ms 24k | 2.0-2.2 ms | | 3.3-3.4 ms | 2.6-2.8 ms |

Same picture as above: exact mode is within about 5% of FFmpeg on CELT music,
fast mode is ahead of it, and SILK/hybrid are clearly faster than FFmpeg's
decoder. All eight `tests/data/*.pkts` streams were also checked byte for
byte against this plain-C libopus build.

### Versus other pure-Rust decoders (2026-12-02)

`tools/setup_references.sh` clones libopus (v1.6.1, built as plain C),
[opus-rs](https://github.com/restsend/opus-rs) and
[oxideav-opus](https://github.com/OxideAV/oxideav-opus) at pinned commits
into the gitignored `references/` and builds the harnesses;
`tools/compare.sh file.pkts [reps]` then prints speed and accuracy against
libopus. Same machine and conditions as the previous section (i7-1370P, one
core, interleaved, best of 5 for the 6 min tracks and best of 30 for the rest;
all decoders write stereo 48 kHz). Symphonia has no Opus decoder yet (its
`symphonia-codec-opus` crate is an empty placeholder).

| stream | oxopus | opus-rs | oxideav-opus | FFmpeg 6.1 | libopus C |
|---|---|---|---|---|---|
| CELT music 64k, 6 min | 244-249 ms | 349-354 | 917-965 | 236-241 | 306-312 |
| CELT music 128k, 6 min | 335-341 | 452-468 | 1079-1089 | 322-338 | 390-407 |
| hybrid stereo FB 20 ms | 11.0-11.5 | 18.1-18.2 | 33.5-34.3 | 13.2-13.5 | 16.1-16.6 |
| hybrid mono FB 20 ms | 6.5-6.6 | 11.1-11.5 | 17.3-18.6 | 8.2-8.6 | 10.0-10.8 |
| SILK mono WB 20 ms | 1.9-2.1 | 2.9-3.1 | 3.5-3.8 | 3.0-3.3 | 2.5-2.8 |
| SILK stereo WB 20 ms | 7.4-7.5 | 11.6-12.2 | 14.6-14.9 | 9.8-10.0 | 9.9-10.2 |

Accuracy against plain-C libopus (float output): oxopus is bit-identical on
every stream. opus-rs is close but not bit-exact (77-89% identical samples on
CELT and hybrid, 148-184 dB SNR; SILK-only mostly identical). oxideav-opus
outputs 16-bit PCM, so on CELT and hybrid it sits at 70-110 dB against the
float reference (identical on most SILK-only streams). Neither Rust crate
was tuned or profiled by us; both implement PLC and multistream, which
oxopus does not. The harness adds a small per-packet cost to the two crates
(allocation, i16 to f32 conversion, output copy), not enough to explain the gaps.

### CELT vs FFmpeg at low bitrates (2026-12-02)

Folding noise picks a random +-1/256 sign per coefficient; that branch was
~20% of all mispredicts on low-bitrate music. Making it a sign-bit XOR gave
3-6%. Alternating runs on 10 min of the BBC podcast (best of 3 x 3):

| stream | oxopus | FFmpeg |
|---|---|---|
| FFmpeg-encoded 32k (CELT + hybrid) | 500 ms | 512 ms |
| CELT stereo 64k 20 ms | 626 ms | 626 ms |
| CELT stereo 96k 10 ms | 764 ms | 791 ms |
| CELT stereo 128k 20 ms | 857 ms | 835 ms |

The remaining exact-mode floor is de-emphasis: a float recurrence (add then
multiply, 8 cycles/sample) that cannot be reassociated without changing the
output. FFmpeg fuses it into an FMA; `--fast` mode does the same (~6%).
Branchless variants of the `cwrsi` magnitude search were slower on real
hardware (callgrind's branch model overstates those mispredicts).

## Usage

```rust
use oxopus::{decoder::OpusDecoder, ogg};

let file = std::fs::read("in.opus").unwrap();
let opus = ogg::parse(&file).unwrap();    // returns Err on truncated/corrupt Ogg
let mut dec = OpusDecoder::new();         // decodes CELT, SILK and hybrid
let mut pcm = Vec::new();                 // 48 kHz interleaved stereo f32
for packet in &opus.packets {
    dec.decode_packet(packet, &mut pcm).unwrap(); // on Err nothing is appended
}
```

Output is always 48 kHz stereo f32 (mono streams are duplicated to both
channels). `decode_packet_into(pkt, &mut [f32])` decodes into a reused buffer
(at most 2 * 5760 values per packet) without zero-filling or growing a `Vec`;
it is a few percent faster and is what `bench` uses. Pre-skip, output gain and end trimming are left to the caller (the `decode`
binary does not apply them either: its output includes the pre-skip samples). `set_fast(true)` trades bit-exactness
for speed, see above. `cargo build --release` uses fat LTO; use
`--profile profiling` for a build with debug symbols (perf, callgrind).

## Encoder

A CELT encoder whose packets are **byte-identical** to plain-C float libopus
v1.6.1 (`opus_encode_float`) in this configuration:
`OPUS_APPLICATION_RESTRICTED_LOWDELAY` (CELT only), fullband, two channels
forced for stereo input, 48 kHz f32 input, no FEC/DTX. Covered: mono and
stereo, 2.5/5/10/20 ms, complexity 0-10 (transient and TF analysis,
spreading, two-pass coarse energy, pitch prefilter, tonality analysis with
its MLP, second MDCT, stereo theta RDO), CBR, VBR and constrained VBR,
16-510 kb/s. Plan, per-milestone verification and speed notes:
`docs/ENCODER_PLAN.md`.

Encode-only speed against plain-C libopus at the same settings (30 s of
music, 20 ms, best of 10, ms, lower is better):

| config | oxopus | libopus (plain C) |
|---|---:|---:|
| c0 stereo | 79 | 92 |
| c4 stereo | 114 | 126 |
| c7 stereo | 159 | 180 |
| c9 stereo | 209 | 252 |

(c0 and c9 rows include the later rounds in `docs/ENCODER_PLAN.md`; the
others are from the first round.)

```rust
use oxopus::encoder::{Bitrate, EncoderConfig, OpusEncoder, RateMode};

let mut enc = OpusEncoder::new(EncoderConfig {
    channels: 2,
    bitrate: Bitrate::Bits(128_000),
    complexity: 9,
    rate_mode: RateMode::Cvbr,
    lsb_depth: 24,
})?;
let mut packet = [0u8; 4000];                        // max_data_bytes, as in opus_encode_float
for frame in pcm.chunks_exact(2 * 960) {             // 20 ms of interleaved stereo f32
    let n = enc.encode_float(frame, &mut packet)?;   // TOC byte included
    write(&packet[..n]);
}
```

`encode_float` follows `opus_encode_float`: the buffer length is `max_data_bytes`,
so a short buffer lowers the bitrate (and below 3 bytes or `3 * frame_rate * 8`
bit/s gives libopus's TOC-only packets), a CBR buffer larger than 1276 bytes
is zero-padded, bitrates are clamped like `OPUS_SET_BITRATE`, and
`lsb_depth` reaches the analysis. Bad input (frame size, channel count,
setting out of range) returns `EncodeError`, never panics. `reset()`,
`final_range()` (equals the decoder's) and `lookahead()` (the Ogg pre-skip)
are available; `set_trace(true)` prints the symbol trace used by `tools/trace_cmp.py`.

`cargo run --release --bin encode -- in.f32 out.opus [bitrate] [cx] [cbr|vbr|cvbr] [ch]`
writes a plain Ogg Opus file from raw f32 (RESTRICTED_LOWDELAY, `oxopus::ogg::write_opus`).

### oxenc: the same files as opusenc

`oxenc [--bitrate KBPS] [--vbr|--cvbr|--hard-cbr] [--comp N] [--serial N] [--max-delay MS] in.wav out.opus`
writes **the same bytes as `opusenc`** (opus-tools 0.2, libopusenc 0.3, plain-C
libopus 1.6.1, x86-64) for mono and stereo WAV input (16/24-bit, 32-bit float,
any sample rate), except the OpusTags page, where oxenc names itself. It ports
what sits between opusenc and `opus_encode_float`: `OPUS_APPLICATION_AUDIO`
decisions with libopusenc's 2 s analysis look-ahead, the single-stream
multistream layer (rate allocation, CBR sizing), the speex resampler at
quality 5 with libopusenc's full sinc table and SSE summation order, the LPC
extrapolation that pads the end, granule positions and Ogg page layout
(`src/oggopus_enc.rs`, `src/resampler.rs`; details in `docs/OPUSENC_NOTES.md`).

`tools/opusenc_sweep.sh full` encodes every SQAM item (44.1 kHz original and a
48 kHz version, stereo and mono) at 32/64/96/128/192 kb/s × VBR/CVBR/hard CBR ×
complexity 0/5/10 with both tools and compares every page but OpusTags: 1,800
files, 0 differences. Where libopus picks SILK or hybrid frames (speech, or
Strauss at 32 kb/s c10) oxenc stops with exit code 3; the SILK/hybrid encoder is
Phase 8 (`docs/MODE_REPORT.md`). `opusdec`, FFmpeg (native and libopus) and
oxopus decode the files.

Wall time against opusenc, SQAM originals (44.1 kHz stereo 16-bit WAV),
default settings (96 kb/s VBR, complexity 10), best of 5, ms (Xeon @ 2.1 GHz):

| item | seconds | opusenc | oxenc | speed-up |
|---|---:|---:|---:|---:|
| 27 castanets | 20 | 209 | 211 | 0.99x |
| 40 harpsichord | 53 | 576 | 589 | 0.98x |
| 60 piano (Schubert) | 60 | 761 | 641 | 1.19x |
| 65 orchestra (Strauss) | 60 | 742 | 657 | 1.13x |
| 69 ABBA | 33 | 379 | 383 | 0.99x |
| total | 226 | 2668 | 2480 | 1.08x |

`tests/encoder.rs` checks packets against libopus fixtures in `tests/data/`
(`enc_*.pkts`, made with `tools/enc_ref.c`).

## Layout

- `ogg.rs`: minimal Ogg demuxer; `packet.rs`: TOC and frame splitting
  (codes 0-3); `decoder.rs`: packet/frame loop (`opus_decode_frame`: mode
  switches, redundancy frames), CELT frame decode, postfilter, de-emphasis.
- CELT: `range.rs` range decoder; `celt.rs` frame prefix; `rate.rs`
  allocation; `vq.rs` PVQ/CWRS; `bands.rs` band decoding; `mdct.rs` kiss FFT +
  IMDCT; `fft_avx2.rs` AVX2 kernels (runtime-detected; `OXOPUS_NO_SIMD=1`
  forces the scalar path).
- SILK: `silk.rs` (decoder, resampler, stereo, AVX2 kernels), `silk_tables.rs`
  (generated by `tools/gen_silk_tables.sh`).
- `modes.rs`, `tables.rs`, `pvq_table.rs`: tables generated from libopus sources.
- Frames of <= 1 byte (DTX or lost packets) decode as silence; libopus would
  run PLC.
- Encoder: `encoder.rs` (Opus-layer glue, front end, prefilter, transient and
  tone analysis, dynalloc, energy quantisation, rate control), `enc_bands.rs`
  (`quant_all_bands` with resynthesis and theta RDO), `range_enc.rs` (range
  encoder), `pitch.rs` (pitch search), `analysis.rs` and `analysis_tables.rs`
  (tonality analysis and MLP). Code shared with the decoder lives in `ec.rs`,
  `energy.rs`, `bands.rs`, `vq.rs`, `mdct.rs`, `mathops.rs` and `tables.rs`.
- `src/bin/`: `decode` (Ogg or `--raw` packets to f32), `bench` (decode-only
  throughput), `dump` and `rawdump` (symbol dumps for debugging against an
  instrumented libopus), `encode` (f32 to Ogg Opus), `encbench`
  (encode-only throughput), `encdbg` and `andump` (encoder and analysis
  dumps in the format of an instrumented libopus).

## Checking against libopus

`cargo test --release` checks bit-exactness (FNV-1a of the f32 output,
hashes taken from plain-C libopus) on the Ogg and `.pkts` fixtures in
`tests/data/` (CELT, SILK, hybrid, mono and stereo, FEC and mode switches),
fast mode against exact mode (> 120 dB SNR), and that malformed input returns
errors instead of panicking.

For other files, `tools/setup_references.sh` clones libopus (pinned, built as
plain C) into the gitignored `references/` and builds the C harnesses into
`references/bin`. Then:

```
tools/ogg2pkts.py in.opus in.pkts                     # Ogg -> length-prefixed packets
references/bin/refdec in.pkts ref.f32                 # libopus output
cargo run --release --bin decode -- --raw in.pkts out.f32
cmp out.f32 ref.f32                                   # must be identical
references/bin/snr out.f32 ref.f32                    # or an SNR report
```

`tools/compare.sh in.pkts` times oxopus, FFmpeg (if its dev headers are
installed), libopus and the other Rust decoders and checks their accuracy
(see "Versus other pure-Rust decoders").

`dump file.opus packets.bin` prints one line per frame and writes
length-prefixed packets. The instrumented libopus harness prints the same
format with `OPUS_DUMP=1`; the outputs must be byte-identical.

## References and corpus

```
tools/setup_references.sh                   # ~2 min first time, ~2 s after
tools/fetch_corpus.sh
```

**Manual step:** the EBU SQAM music set cannot be fetched by script (tech.ebu.ch
returns 403). Download "SQAM FLAC" (`TECH3253_SQAM_FLAC.zip`, 167 MB) from
<https://tech.ebu.ch/publications/sqamcd> and save it as
`corpus/dl/TECH3253_SQAM_FLAC.zip` (or set `OXOPUS_SQAM_ZIP`) before running
`fetch_corpus.sh`. Without it the corpus has speech and synthetic signals only.

`setup_references.sh` builds into `references/bin`, all against one plain-C
libopus 1.6.1 (`-DOPUS_DISABLE_INTRINSICS=ON`, no `FLOAT_APPROX`):
`refdec`, `enc_ref`, `enc_bench`, `opusenc`/`opusdec` (opus-tools 0.2,
libopusenc 0.3, opusfile 0.12, libogg 1.3.5 from sha256-pinned tarballs;
`opusenc --version` must say libopus 1.6.1) and `enc_ref_trace`, a libopus
with `tools/libopus-trace.patch` that prints intermediate encoder and
analysis values when `OPUS_DBG` is set. To find where an encoder diverges:

```
OPUS_DBG=1 references/bin/enc_ref_trace in.f32 /dev/null 2 64000 10 20 cvbr 2> c.trace
OXOPUS_DBG=1 CH=2 CX=10 VBR=cvbr target/release/encdbg in.f32 0 0 o.pkts 960 64000 2> r.trace
tools/trace_cmp.py c.trace r.trace          # first differing tag/frame/element
```

### Encoder sweeps

```
tools/enc_sweep.sh quick            # 432 configs, ~10 s
tools/enc_sweep.sh full             # 75k configs: all corpus items x c0-c10 x 2.5/5/10/20 ms
                                    #   x 10 bitrates (12-510 kb/s) x CBR/VBR/CVBR x mono/stereo
tools/enc_sweep.sh quick --both     # SIMD, then OXOPUS_NO_SIMD=1
tools/enc_sweep.sh one in.f32 2 64000 10 20 cvbr
tools/enc_sweep.sh robust [--long]  # bad_* inputs (and an 11 h stream): no panic, sizes in bounds, decodable
tools/opusenc_sweep.sh quick|full  # oxenc vs opusenc, whole files (full: 1800 files, ~10 min)
```

`oxopus encpkts` and `references/bin/enc_ref` take the same arguments and write
the same `.pkts` format; the sweep runs both in parallel and compares bytes. A
failure prints the config, the first differing packet and byte, and the
`enc_ref_trace` / `encdbg` / `trace_cmp.py` commands to localise it; libopus
packets are cached in `corpus/refcache`.

`fetch_corpus.sh` fills the gitignored `corpus/`: `orig/*.wav` (6 LibriSpeech
utterances, a 12 min speech concatenation, 10 EBU SQAM music items, at most 60 s
each), `f32/*_m|_s.f32` (48 kHz mono and stereo, converted with ffmpeg) and
`syn/*.f32` (`tools/gen_signals.py`: silence, DC, full-scale square, clipping,
noise, sweep, impulses, denormals, L/R edge cases, and `bad_*` NaN/Inf inputs
for robustness checks only). `OXOPUS_MUSIC_DIR=dir` adds your own tracks. SQAM is "not for
commercial use", so nothing from `corpus/` is committed. `tools/corpus.sha256`
pins the LibriSpeech archive and every `orig/*.wav`.

### Continuous integration and platforms

`.github/workflows/ci.yml` runs on every PR: clippy (`-D warnings`), `cargo test
--release` with and without `OXOPUS_NO_SIMD=1` on Linux x86-64, `cargo test` on
Linux arm64 (scalar paths on real hardware), `cargo check` for aarch64, the
quick encoder sweep against libopus (synthetic inputs), and `cargo test` on
Windows; macOS (Apple silicon) has its own workflow (`macos.yml`: pushes to `main`, weekly, and by hand), kept
apart from `ci.yml` because GitHub's macOS runners are sometimes unavailable and
would turn the main result red.

**libm:** the decoder and encoder call the platform `exp`/`log`/`cos` (via
`mathops.rs`). As of 2026-12-03 all fixtures (decoded-sample hashes against
libopus, encoded packets against `enc_ref`) pass unchanged on glibc (Linux
x86-64 and arm64), macOS and Windows, so no correctly-rounded replacements are
needed for these tests. The fixtures cover a small set of streams; the 75k
config sweep is run on Linux only.
