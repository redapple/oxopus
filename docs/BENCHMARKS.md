# Benchmarks

Measurements of oxopus against libopus (plain C and stock/AVX2 builds), FFmpeg's
native decoder and other Rust decoders, with the build and measurement details
of each run. Everything here is reproducible with `bench`, `encbench`,
`appbench` and the C harnesses in `tools/`. Unless stated otherwise the numbers
are one core, best of N, interleaved, and bit-exactness with plain-C libopus
holds for every oxopus row that is not marked fast mode.

For the short version see the [README](../README.md); for how the code got
there, [HISTORY.md](HISTORY.md).

## Windows laptop, Ryzen 7 7730U (x86-64, 2026-12-27)

AMD Ryzen 7 7730U, Windows, pinned to logical CPU 2 at high priority, with the
Windows bench app (`windows/` on the `windows-bench` branch, release `win-3`,
commit `663f051`). One music track of 369.6 s, 48 kHz stereo, 128 kb/s CBR,
`APPLICATION_AUDIO` (CELT in every packet), complexity 10, 20 ms. Best of 5
interleaved rounds, one run. oxopus and opus1 (`8ff38d5`) are built with MSVC;
libopus 1.6.1, libFLAC 1.5.0 and FFmpeg 7.1 with MinGW-w64 GCC, so an MSVC
libopus may time differently.

| | encode | decode | packets |
|---|---:|---:|---|
| oxopus | **3336 ms (111x)** | 1026 ms (360x) | = libopus plain C |
| oxopus fast | 3403 ms (109x) | **1007 ms (367x)** | = libopus SIMD |
| opus1 | 4074 ms (91x) | 1097 ms (337x) | differ from both |
| libopus SIMD | 5660 ms (65x) | 1407 ms (263x) | |
| libopus plain C | 7390 ms (50x) | 1452 ms (254x) | reference |
| FFmpeg native | 27790 ms (13x, experimental encoder, 1 run) | 1256 ms (294x) | |

Every decoder read the same libopus SIMD packets. FLAC decode of the input
file: oxopus 345 ms (1071x), libFLAC 461 ms (802x), same samples.

## Encoder and `oxenc`, i7-1370P (x86-64, 2026-12-30)

Core i7-1370P (Latitude 7440), `powersave` governor, a laptop that was not perfectly quiet; oxopus at
`a1ade1d`. The commands were interleaved, so compare within a row: absolute CPU times moved by about
10% between runs.

Encode only, `appbench` against `tools/app_bench.c` with plain-C libopus 1.6.1 (`-O3`), one pinned
performance core, `APPLICATION_AUDIO`, 20 ms, about 57 s of stereo music and 60 s of mono speech; best ms
of 3 rounds of 3, same output size:

| config | oxopus | libopus (plain C) | speed-up |
|---|---:|---:|---:|
| music 128k CVBR, complexity 0 | 81.8 | 171.6 | 2.10x |
| music 128k CVBR, complexity 5 | 127.9 | 296.8 | 2.32x |
| music 128k CVBR, complexity 10 | 207.3 | 439.7 | 2.12x |
| music 64k VBR, complexity 10 | 154.5 | 344.0 | 2.23x |
| speech 24k VBR (hybrid), complexity 10 | 228.1 | 593.8 | 2.60x |
| speech 12k VBR (SILK), complexity 10 | 202.1 | 535.9 | 2.65x |

FLAC to `.opus` against the installed `opusenc` (opus-tools 0.2, libopus 1.5.2 with its SIMD): 20
tracks, 44.1 kHz stereo 16-bit, pinned to two performance cores, CPU seconds (user + sys), the lower of
2 rounds per track, summed:

| kb/s | oxenc | oxenc `--stock-x86` | opusenc | oxenc / opusenc |
|---:|---:|---:|---:|---:|
| 64 | 11.92 | 12.00 | 18.22 | 0.65 |
| 96 | 13.95 | 14.06 | 20.83 | 0.67 |
| 128 | 15.46 | 15.56 | 22.75 | 0.68 |

`oxenc` was faster on all 60 track/bitrate cells. `--decode-thread` cut wall time by 6-8% and cost about
2% more CPU.

## Decoder against FFmpeg, i7-1370P (x86-64, 2026-12-30)

Core i7-1370P (Latitude 7440), one pinned performance core. oxopus at `7ef73c2`; FFmpeg 6.1.1 native
decoder from Ubuntu (`tools/bench_ffmpeg.c`); libopus 1.6.1 plain C. Streams made by plain-C libopus,
20 ms: SQAM tracks (stereo, 483 s) and LibriSpeech (300 s). Best ms of 8 interleaved rounds; the ratio
is FFmpeg's time over oxopus's (default, bit-exact mode), in that run and in a repeat of 5 rounds.

| stream (modes in the packets) | oxopus | oxopus fast | FFmpeg | libopus C | FFmpeg / oxopus |
|---|---:|---:|---:|---:|---:|
| 128k stereo (CELT) | 447 | 434 | 559 | 619 | 1.25, 1.24 |
| 64k stereo (CELT) | 332 | 326 | 440 | 486 | 1.32, 1.31 |
| 32k stereo (hybrid) | 192 | 193 | 304 | 403 | 1.58, 1.56 |
| 24k mono (hybrid) | 154 | 154 | 265 | 319 | 1.71, 1.71 |
| 12k mono (SILK) | 86 | 87 | 161 | 142 | 1.87, 1.84 |

The laptop was also running other work during both runs, so the milliseconds are rough (the repeat was
7-11% slower on CELT music); the ratios agreed within 2%.

The two harnesses do not do quite the same work. `bench_ffmpeg.c` allocates and copies each packet
inside the timing (building the packets beforehand changes its time by 1% or less), and FFmpeg leaves the
channels planar where oxopus writes interleaved stereo (interleaving costs FFmpeg another 2-3%).

The early-December sections below had the bit-exact mode about 5% behind FFmpeg on CELT music. They used
other inputs and an older oxopus; which of the two explains the change was not isolated.

## Fixed-point SILK analysis (arm64 runner, 2026-12-21)

`set_silk_fixed(true)` (docs/ENCODER.md): bit-exact with libopus built
`OPUS_FIXED_POINT` at the SILK layer instead of with the float build. GitHub's
arm64 runner (Neoverse-N2), `arm-bench.yml`, 60 s LibriSpeech mono, complexity
10, VBR, encode, ms (median of 5 interleaved rounds):

| | exact | fixed SILK | fast | fast (with fixed SILK) | opus1 |
|---|---:|---:|---:|---:|---:|
| speech 24 kb/s | 430.7 | 393.3 (-8.7 %) | 396.9 | 392.5 | 319.6 |
| speech 12 kb/s | 376.4 | 338.7 (-10.0 %) | 346.6 | 341.6 | 284.5 |

"fast" is the run before fast mode took the fixed analysis on aarch64. Music
(CELT) does not change. Kernels (`silk-fix-bench.yml`, ns per call, 16 kHz,
20 ms): warped autocorrelation, order 24: fixed NEON 3083, float exact 4349,
float fast 3693, libopus fixed NEON 3573; Burg, order 16: 3532 / 5485 / 3816;
pitch search, complexity 2: 6693 / 9695 / 7430. On x86-64 (EPYC 9V74) the
float AVX2 kernels win (warped autocorrelation 1927 ns float vs 11726 fixed
scalar), so the fixed analysis is slower there and fast mode does not use it.

## Galaxy S10e (arm64, 2026-12-06)

Phone: Samsung Galaxy S10e, pinned to its two fastest cores, an Android app
(`android/` on the `android-bench` branch) running libopus 1.6.1 (plain C and
NEON), oxopus and FFmpeg 7.1 on the same input: 354.9 s of music, 128 kb/s CBR,
complexity 10, 20 ms. Best of 5 rounds, the codecs interleaved with a pause
between rounds so heat affects all alike. libopus plain C is built with
`-ffp-contract=off` (clang fuses multiply-adds on arm64 by default, which
oxopus never does); oxopus packets are byte-identical to it.

| | encode | decode |
|---|---:|---:|
| oxopus | **3609 ms (98×)** | **802 ms (442×)** |
| libopus plain C | 3927 ms (90×) | 923 ms (385×) |
| libopus NEON | 3922 ms (90×) | 891 ms (398×) |
| FFmpeg native | 19053 ms (19×, experimental encoder) | 830 ms (427×) |

Second run: oxopus 3627 / 806 ms, libopus plain C 3928 / 919 ms (within 0.5%).
oxopus started this port 9% behind libopus on encode and level with it on
decode; the gains come from NEON kernels for the pitch cross-correlation, the
FFT butterflies, the IMDCT post-rotation, TDAC mirror and comb filter, the PVQ
search, the spreading rotation, the tonality analysis and the pitch front end
(and from reading `OXOPUS_NO_SIMD` once instead of on every call: `getenv`
had shown up at 4% of an arm64 profile). libopus's own NEON build is within
2% of its plain-C build on this encode.

## Decoder speed, Xeon (x86-64)

FFmpeg has since been passed: see the i7-1370P section of 2026-12-30 above.

One core, Xeon @ 2.3 GHz, shared machine ±3%.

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

### Against stock libopus and the redapple AVX2 series (2026-12-05)

Same Xeon @ 2.3 GHz, one core, gcc 13, best of 3 rounds x 5 (decoder) or
2 rounds x 2 (encoder), interleaved. Inputs: the 10 EBU SQAM stereo items
concatenated (483 s) and 120 s of LibriSpeech (mono). Streams and encodes
use `OPUS_APPLICATION_AUDIO`, VBR, 20 ms (opusenc's defaults).

libopus builds (all static, CMake Release):

- **plain C**: v1.6.1, `-DOPUS_DISABLE_INTRINSICS=ON` (oxopus's reference);
- **stock**: redapple/opus `main` at the AVX2 series' merge base
  (v1.6.1-106), CMake defaults: SSE/SSE4.1/AVX2 kernels with run-time
  detection (a `configure` build, as in Debian, also turns `FLOAT_APPROX` on);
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
  `silk/enc/nsq.rs`): per-state steps as 4-lane loops, `silk_SMLAWB` through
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


### Second machine, Ubuntu FFmpeg 6.1 (2026-12-02)

Superseded for FFmpeg by the section of 2026-12-30 above.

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

## Encoder

Superseded on x86-64 by the i7-1370P section of 2026-12-30 above.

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

### `oxenc` vs `opusenc` from FLAC, 20 tracks at 3 bitrates (2026-12-15)

The times are superseded by the i7-1370P section of 2026-12-30 above.

The command-line comparison the way it is used: FLAC in, `.opus` out, against the `opusenc`
installed on the machine (opus-tools 0.2, **libopus 1.5.2 with its own SIMD**, reads FLAC with libFLAC).
Every 5th file of a 100-track folder: 20 tracks, 44.1 kHz stereo 16-bit, 129-226 s each (60 min in total,
so both resample), at 64, 96 and 128 kb/s (default VBR, complexity 10). i7-1370P (Latitude 7440), one
pinned performance core (`taskset -c 4`, `powersave` governor), 3 rounds, tool order rotated every
run, CPU time = user + sys from `wait4`. `oxenc` is the default (plain-C-exact) mode, `oxenc-stock` is
`--stock-x86`; neither uses `--decode-thread`, so wall time equals CPU time for all three.

CPU seconds, minimum of the rounds, summed over the 20 tracks (realtime factor in brackets):

| kb/s | oxenc | oxenc `--stock-x86` | opusenc 1.5.2 |
|---:|---:|---:|---:|
| 64 | 17.08 (211x) | 16.11 (224x) | 18.43 (196x) |
| 96 | 19.71 (183x) | 18.29 (197x) | 20.99 (172x) |
| 128 | 21.78 (166x) | 20.10 (179x) | 22.96 (157x) |
| all | 58.57 (185x) | 54.50 (198x) | 62.37 (173x) |

Per-track CPU ratio to `opusenc` (minimum of rounds; below 1 is faster; 60 track/bitrate cells):

| | geomean | range | faster on |
|---|---:|---|---:|
| oxenc | 0.939 | 0.886-0.987 | 60/60 |
| oxenc `--stock-x86` | 0.875 | 0.841-0.925 | 60/60 |

The lead of default `oxenc` shrinks with the bitrate (0.927 at 64, 0.940 at 96, 0.950 at 128 kb/s);
`--stock-x86` stays at about 0.875. Medians over rounds give the same ratios (0.938, 0.873); run-to-run
spread is about 2% per cell for every tool.

Instructions (callgrind, a 10 s excerpt of each track, FLAC input, 180 runs): oxenc 0.914x of
`opusenc` (range 0.895-0.936), `--stock-x86` 0.869x (0.861-0.878), 48.2 G / 45.8 G / 52.8 G in
total. Peak RSS: 86 MB for `oxenc` (it reads the file and decodes the FLAC into memory) against
11 MB for `opusenc`. Output: the files are 0.05% smaller in total; sizes never match `opusenc`'s
here because libopus 1.5.2 codes slightly different packets from the 1.6.1 that `oxenc` is bit-exact
with (against an `opusenc` built from libopus 1.6.1, plain C, the packets are identical).

The table above was measured with the FLAC decoder oxopus had then; see below for the current one.

Reproduce: interleave the three commands with `taskset -c N`, read `wait4` rusage, take the minimum of
a few rounds; instructions with `valgrind --tool=callgrind` on short excerpts (`perf` counters need
`perf_event_paranoid` <= 1).

## FLAC decoding (2026-12-30)

`oxenc` decodes FLAC with [rusty_flac](https://crates.io/crates/rusty_flac) 0.7.1 (before: a decoder
of our own in `src/flac/`). Decode only, from memory to interleaved `i32`, every decoder giving the same
samples. i7-1370P (Latitude 7440), one pinned performance core, best of 3 rounds of 7 runs, summed
milliseconds; "vs old" is the geometric mean of the per-file time ratios to our former decoder.

| decoder | 20 tracks 16-bit/44.1 kHz | vs old | 6 tracks 24-bit/96 kHz | vs old |
|---|---:|---:|---:|---:|
| rusty_flac 0.7.1 | 1331 | 0.60 | 780 | 0.58 |
| former `oxopus::flac` | 2236 | 1.00 | 1337 | 1.00 |
| libFLAC 1.4.3 (Ubuntu) | 2244 | 1.00 | 1269 | 0.95 |
| libFLAC 1.5.0 (CMake Release) | 2242 | 1.00 | 1285 | 0.96 |
| symphonia 0.6.1 | 2788 | 1.24 | 1731 | 1.29 |
| claxon 0.4.3 | 3535 | 1.58 | 2126 | 1.59 |
| flac-codec 1.3.3 | 5181 | 2.31 | 3081 | 2.30 |
| libflac-rs 0.143.1 | 7740 | 3.45 | 4587 | 3.43 |

The 24-bit files are six of the 16-bit ones upsampled. libFLAC and libflac-rs ran without MD5.

Earlier text here said the former decoder took 0.30 s on a track against 0.39 s for `flac -d`, as a
lead over libFLAC. It was not one: `flac -d` also checks the MD5 and writes a file. On one track here,
libFLAC from memory takes 144 ms, `flac -t` 176 ms and `flac -d` to WAV 195 ms. Compare decoders with
`flacbench` and `tools/flac_bench.c`, which do the same work.

`oxenc` at 96 kb/s on the same files, CPU seconds, before and after the change (identical output
files, same peak RSS):

| input | own decoder | rusty_flac | ratio |
|---|---:|---:|---:|
| 20 tracks 16-bit/44.1 kHz | 17.39 | 16.36 | 0.94 |
| 6 tracks 24-bit/96 kHz | 5.68 | 5.14 | 0.91 |

arm64 (`flac-arm-bench.yml`, GitHub's `ubuntu-24.04-arm` runner, 2026-12-30), although rusty_flac's
SIMD is x86-64 only and the former decoder had NEON. 30 s of stereo music and 60 s of mono speech at
48 kHz; best ms of 7 rounds of 20 runs, the same samples from all three:

| file | former decoder | rusty_flac | libFLAC (distro) | vs former | vs libFLAC |
|---|---:|---:|---:|---:|---:|
| music, 16-bit | 15.3 | 13.0 | 15.3 | 0.85 | 0.85 |
| music, 24-bit | 24.2 | 15.0 | 17.6 | 0.62 | 0.85 |
| speech, 16-bit | 18.0 | 13.6 | 16.2 | 0.76 | 0.84 |
| speech, 24-bit | 28.0 | 15.3 | 18.3 | 0.55 | 0.84 |

Windows (`flac-win-bench.yml`, GitHub's `windows-latest` runners, 2026-12-30), the same four files;
libFLAC 1.5.0 built with MinGW-w64, the Rust decoders with MSVC; best ms of 7 rounds of 20 runs, the
same samples from all three. Ranges over the four files:

| CPU | rusty_flac / former decoder | rusty_flac / libFLAC | former decoder / libFLAC |
|---|---:|---:|---:|
| AMD EPYC 7763 (Zen 3) | 0.55-0.61 | 0.49-0.51 | 0.81-0.93 |
| AMD EPYC 9V74 (Zen 4) | 0.56-0.61 | 0.53-0.57 | 0.88-0.99 |
| Intel Xeon Platinum 8573C | 0.57-0.62 | 0.58-0.60 | 0.95-1.05 |

The former decoder's lead over libFLAC depended on the CPU: none on Intel, up to 1.2x on Zen 3, which
agrees in direction with the 1.3x of the Ryzen 7 7730U (also Zen 3) above.

## Versus opus1 (2026-12-08)

[opus1](https://github.com/RealEffect/opus1) is a pure-Rust port of libopus 1.6 (a hard fork of opus-rs); the
numbers use the redapple fork at `8ff38d5`. `tools/head2head.sh` reproduces them (`tools/cmp_opus1` is the
harness; the `oxfast` column is oxopus in its non-bit-exact fast mode). Inputs: 60 s of the SQAM tracks (stereo)
and of the long LibriSpeech file (mono); decode streams made by plain-C libopus 1.6.1; `APPLICATION_AUDIO`,
20 ms frames. i7-1370P (Latitude 7440), one core, 5 alternating rounds, minimum in ms (medians within about 2%),
oxopus at `ddea1fa` (after #70).

| decode | oxopus | oxopus fast | opus1 |
|---|---:|---:|---:|
| CELT music 128k | 69.3 | 66.5 | 69.1 |
| CELT music 64k | 50.4 | 48.4 | 50.5 |
| hybrid stereo 32k | 50.9 | 50.4 | 49.3 |
| hybrid mono 24k | 38.0 | 37.9 | 39.5 |
| SILK mono 12k | 20.8 | 21.0 | 19.1 |

| encode | oxopus | oxopus fast | opus1 |
|---|---:|---:|---:|
| music 128k CVBR, complexity 10 | 266 | 216 | 233 |
| music 64k VBR, complexity 10 | 193 | 160 | 174 |
| music 128k CVBR, complexity 5 | 174 | 139 | 156 |
| speech 24k VBR (hybrid) | 273 | 250 | 227 |
| speech 12k VBR (SILK) | 233 | 216 | 195 |

Decoding is level except SILK 12k (opus1 9% faster). On encode, opus1 is 12-14% faster than exact oxopus on
music and 17-20% on speech; oxopus fast mode is 7-11% faster than opus1 on music and 10% slower on speech.

Instructions (callgrind, 20 s clips, exact encode, on a 2-vCPU Xeon @ 2.1 GHz before #70): opus1 executes 12% fewer on music 128k, 14% on music 64k and
18% on speech. Part of that is a callgrind artifact: oxopus zeroes about 4 KB buffers in several places (pitch,
MDCT, warped autocorrelation, NSQ wrapper), the C library does it with `rep stosb`, and callgrind counts each
iteration as an instruction (115 M of oxopus's 1247 M on music, 106 M of 1475 M on speech, against about
7 M for opus1). Without it the instruction gaps are 3% (music 128k) and 11% (speech 24k), smaller than the
wall-time gaps above, so instruction counts understate opus1's lead here.
On speech the gap is in the SILK encoder: the NSQ quantiser (371 M vs 321 M), the warped
autocorrelation (128 M vs 88 M, 78 M in fast mode since #70), Burg (91 M vs 76 M, 48 M in fast mode) and NLSF
(`find_pred_coefs` 150 M vs `silk_nlsf_encode` 106 M).

Exactness: oxopus is byte-identical to plain-C libopus on all five encodes and sample-identical on all decodes.
opus1 aims at bit-exactness only on 64-bit ARM, where its tests compare it with libopus 1.6.1; on x86-64 its vector kernels do not follow libopus's and it is not bit-exact (its README says so): 141-158 dB SNR against libopus on music and hybrid
decodes (47-91% of samples identical), identical on SILK 12k; its packets differ slightly (for instance
188451 against 187938 bytes on speech 24k).
