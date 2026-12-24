# CELT encoder plan

Goal: an Opus CELT encoder in Rust whose packets are **byte-identical** to
plain-C float libopus (v1.6.1, `-DOPUS_DISABLE_INTRINSICS=ON`) for a fixed
configuration, and faster than it. Same contract as the decoder: the
reference defines correctness, speed comes second and never changes bits.

## Reference configuration

`tools/enc_ref.c` (built by hand into `references/bin/enc_ref`; libopus is
cloned and built as plain C under `references/`, gitignored):

    enc_ref in.f32 out.pkts channels bitrate complexity frame_ms [vbr|cvbr]

`OPUS_APPLICATION_RESTRICTED_LOWDELAY` (CELT only, no SILK, no look-ahead
delay), fullband forced, CBR by default, no FEC/DTX/loss, input 48 kHz f32.
Output is length-prefixed packets (TOC byte included), like the decoder
fixtures.

## What the complexity setting switches on (celt_encoder.c, opus_encoder.c)

| complexity | adds |
|---|---|
| 0 | baseline: no transient analysis, no TF analysis, spread = none |
| 1 | transient analysis (`transient_analysis`) |
| 2 | TF analysis (`tf_analysis`, needs >= 15*C bytes) |
| 3 | spreading decision (`spreading_decision`) |
| 4 | two-pass coarse energy (intra/inter choice) |
| 5 | pitch prefilter (`run_prefilter` pitch search), patch_transient_decision |
| 7 | tonality analysis (`analysis.c`: FFT + MLP) feeds tf/dynalloc/trim/VBR |
| 8 | second long MDCT for transient frames (`secondMdct`) |
| 10 | extra analysis passes in the Opus layer |

Always on: pre-emphasis, `tone_detect`, MDCT, band energies, `dynalloc_analysis`,
`alloc_trim_analysis`, coarse/fine energy, allocation, PVQ search, rate
control (CBR shrink / VBR `compute_vbr`), stereo analysis (C = 2).

## Milestones (each ends with a byte-identical test on `.pkts` fixtures)

1. **Done** (301/301 packets identical, `tests/encoder.rs`; scalar port is already
   ~9% faster than plain-C libopus: 9.45 ms vs 10.33 ms for 301 frames,
   `encbench` vs `tools/enc_bench.c`). Mono, complexity 0, CBR, 20 ms: range encoder, pre-emphasis, forward MDCT,
   band energies, coarse + fine energy (Laplace), allocation (encoder side),
   PVQ search + CWRS encode, finalise, CBR padding, TOC. Opus-layer glue:
   DC reject, bitrate -> bytes.
2. **Done** (mono): all frame sizes (2.5-20 ms), short blocks, silence frames,
   complexity 1 (transient analysis), 2 (`tf_analysis`), 3 (`spreading_decision`
   with tapset hysteresis feeding the next prefilter), tone detection and the
   tone-driven prefilter. Byte-identical to libopus on real music and on a
   synthetic tone/transient/silence signal at 24-320 kb/s (`tests/encoder.rs`).
   Complexity >= 5 (pitch search, `patch_transient_decision`) still panics.
3. **Done** (stereo, complexity 0-3): stereo_analysis (M/S vs L/R), intensity,
   dual stereo, stereo prefilter cancel rule, C=2 dynalloc and alloc_trim.
   The Opus layer also matters: below ~32 kb/s equivalent rate libopus applies
   a stereo width reduction (`stereo_fade`, `hybrid_stereo_width_Q14`) before
   CELT sees the PCM; ported in `encode_packet`. The reference harness forces
   `OPUS_SET_FORCE_CHANNELS(2)` (AUTO would downmix to mono at low rates; the
   mono-downmix path is not implemented). Byte-identical on 4 real tracks x
   c0-3 x 8 frame/bitrate combos (2.5-20 ms, 16-510 kb/s), edge signals, and
   `tests/data/enc_st_*.pkts`. Speed vs plain-C libopus, 20 ms 128 kb/s:
   c0 ~0.94x (291 vs 309x realtime), c3 ~1.0-1.04x: parity, not yet faster.
4. **Complexity 4 done** (two-pass coarse energy + intra decision; byte-identical on
   32 real-music configs and `tests/encoder.rs`; speed ~parity, 246 vs 232x on s1).
   **VBR / CVBR done** (`RateMode::Vbr` / `RateMode::Cvbr` (formerly `CeltEncoder::vbr`)): `compute_vbr`,
   temporal VBR (`spec_avg`), reservoir/drift/offset state, CVBR byte bound,
   silence shrink, VBR-aware dynalloc (no halving / 2/3 cap in plain VBR). In VBR
   libopus starts from the 1275-byte cap inside a 3999-byte range coder, so
   early decisions (`total_bits`, tf budget) see the big budget: reproduced.
   Byte-identical on 560 configs (mono+stereo, 4 tracks, c0-4, 2.5-20 ms,
   24-510 kb/s) and `tests/encoder.rs::vbr_and_cvbr`. Speed: parity at c4
   (238 vs 239x stereo), c0 ~10 % slower than libopus. Analysis-driven VBR terms
   (tonality, activity: complexity >= 7) belong to M5.
5. **Pitch prefilter (c5-6) and tonality analysis (c7) done.** `celt/pitch.rs`
   (downsample, xcorr search, remove_doubling), `patch_transient_decision`,
   `analysis/mod.rs` (24 kHz downmix, 480-pt FFT, tbands, features, int8 MLP/GRU,
   `tonality_get_info`) feeding dynalloc leak boost, alloc trim slope,
   signalBandwidth, pitch gain ratio and compute_vbr activity/tonality.
   Byte-identical on c5/c6 sweeps (CBR/VBR/CVBR), analysis dump identical to C,
   c7 sweep with 0 failures (now covered by `tools/enc_sweep.sh full`),
   `tests/encoder.rs::complexity_7_tonality_analysis`.
6. **Complexity 8-10 done.** `secondMdct` (long-block energies for the dynalloc
   analysis on transient frames) and the stereo theta RDO. The RDO needs the
   resynthesising band coder: `celt/enc_bands.rs` is now a faithful port of
   `quant_all_bands` with folding (`lowband`, `fill`, collapse masks, noise
   seed `st->rng`), `stereo_merge` and the two trial encodings per band
   (`theta_round` -1/+1, weighted distortion, range coder snapshot). The
   second snapshot must save the bytes from the offset *before* the first
   trial (libopus `nstart_bytes`), otherwise the front bytes stay from the
   wrong trial. Byte-identical across c8, c9, c10 (CBR/VBR/CVBR; mono+stereo) and
   `tests/encoder.rs::complexity_8_to_10_second_mdct_and_theta_rdo`.
   C complexity >= 9 adds nothing at the CELT layer.
7. **Speed, first round done** (bit-exact, scalar fallback kept; 30 s of
   music, best of 10, 20 ms frames; ms, lower is better):

   | config      | oxopus | libopus (plain C) |
   |-------------|-------:|------------------:|
   | c0 mono     |   49.3 |              50.4 |
   | c0 stereo   |   92.7 |              91.6 |
   | c4 mono     |   64.9 |              68.5 |
   | c4 stereo   |  113.6 |             126.2 |
   | c7 mono     |  104.9 |             123.9 |
   | c7 stereo   |  159.3 |             179.9 |
   | c9 mono     |  103.7 |             126.6 |
   | c9 stereo   |  230.4 |             251.5 |

   What paid off: `pitch_xcorr` over 8/32 outputs per AVX2 step (one multiply
   and one add per lane in scalar order, masked tail), the exact block scan in
   `op_pvq_search` (a block with no hit leaves the running best unchanged, a
   hit is replayed scalar), independent dot products batched in
   `remove_doubling`, lock-step channels in `transient_analysis`, persistent
   PVQ/folding scratch instead of per-call zeroing. Not worth it: skipping the
   second RDO trial when no angle is coded (rarely true). Phase profile at c9
   stereo: bands 95 us/frame of ~155, prefilter 17, analysis 15, prep 13.
   Open: c0-c3 are still at parity (energy/transform/range coder bound), AVX2
   forward MDCT, tonality analysis (GRU/dense layers), `alg_quant` rotation.
   Second round: AVX2 forward-MDCT pre/post rotation (exact, stride 1 only)
   and no zero-init for the prep/prefilter/transient buffers (c0 stereo
   91.3 -> 84.6 ms, c2 111.5 -> 107, c9 228 -> 226).
   **TODO (not started):** persistent scratch buffers in `Frontend` /
   `OpusEncoder` for what still allocates and zeroes per frame: `inb`
   (`comb_filter_oop` needs a pre-sized slice), `freq` and `x` in `transform`
   (`x` must be zero past the coded bands), `f`/`f2` in `mdct_forward`
   (avoid `MaybeUninit`). Gain uncertain; callgrind overstates memset.
   **Done in part (2026-12-07, PLAN.md Phase 10):** merge the decoder (`celt/bands.rs`) and encoder
   (`celt/enc_bands.rs`) ports of `quant_partition` / `quant_band` /
   `quant_band_stereo` / `quant_all_bands` into one generic port, as in
   libopus (`encode` flag / `BandCoder` trait). Shared helpers already live in
   `celt/bands.rs`, `rangecoder/mod.rs`, `celt/energy.rs`; what is left is the control flow, the
   decoder's aliasing raw pointers vs the encoder's X transforms/resynthesis/
   theta RDO. Check decoder speed (~1060x) and all sweeps after each step.
   Outcome: `quant_partition` is one generic function; the other three stay as two ports.
   Inline `floor_i32` instead of the libm `floorf` call (baseline x86-64 has
   no `roundss`): c0 stereo 84.6 -> 79.4 ms, c2 107 -> 102, c9 224 -> 215.
   `exp_rotation1` stride 1 (the serial recurrence) keeps the carried value in
   a register instead of re-reading the previous store: c9 stereo 215 -> 209
   ms, and the shared decoder path gains too (Walk 312 s: 1078x -> 1140x).
   Tried, no gain, not kept: AVX2 dense/GRU layers of the music/speech MLP
   (bit-exact, but c7 151.4 vs 149.6 ms, c9 224-228 vs 226 ms: LLVM already
   vectorises the scalar `gemm_accum` across neurons).
   **AVX2 ideas of the libopus `avx2-analysis` branch** (checked 2026-12-13:
   the tonality per-bin loop, `maxabs` and `pitch_downsample` are ported, strides 2-3 of
   `exp_rotation` carry their values in registers (#95); no x86 kernel for the rest).
   Original list: the per-bin
   tonality loop, `spreading_decision` counting loop, `maxabs`, preemphasis,
   `haar1`, `pitch_downsample` (`celt_fir5` + stride-2 smoothing). Others:
   `exp_rotation` strides 2-3 (stride 1 and >= 4 are done), `deinterleave_hadamard`, resampler `down2_hp`.
   Third round (2026-12-05, see docs/BENCHMARKS.md "Encoder round" and PLAN Phase 9): padded AVX2 PVQ
   scan with vector replay, AVX2 tonality per-bin loop, `cvtss2si` float2int, AVX2 frame
   checks, lock-step stereo `dc_reject`, AVX2 `pitch_downsample`/`celt_fir5`, itheta reuse in
   the theta RDO. Full SQAM c10 64 kb/s stereo: 2556 -> 2031 ms; speech 1154 -> 1055 ms.
   Round 6 speech (2026-12-08, i7-1370P, `tools/ab_time.sh` on 20 s of LibriSpeech, 24 kb/s):
   kept #66 (NSQ pred row as one store), #67 (`down_fir` AVX2), #71 (NLSF delayed-decision search
   grouped by 4 survivors, branch-free pruning), #72 (NSQ: copy only the live `s_lpc` window,
   unrolled warped AR), #73 (warped autocorrelation with taps laid out by stride: one lane shift
   per anti-diagonal instead of 14 shuffle uops). Tried, no gain, not kept: (a) NSQ lane selects
   instead of single-lane stores around a state copy (perf showed the loads after them hot; median
   0.499 vs 0.499 s); (b) warped autocorrelation split into two passes so its 21 live vectors do
   not spill (slower: order 24 1.56 -> 1.97 us; each pass becomes latency-bound on the tap chain);
   (c) interleaving the subframes' warped autocorrelations, not built: the kernel is
   throughput-bound (~28 cycles per anti-diagonal against a 12-cycle chain); (d) the strided
   layout for the fast-mode FMA kernel (fast packets unchanged, kernel -5..12% on a Xeon, encode
   ratio 1.003 on the i7).
8. SIMD (AVX2) for the proven hot spots only after the scalar path is exact.

Profile libopus (callgrind) before milestone 6 to confirm the hot spots:
expected PVQ search, pitch cross-correlation, forward MDCT/FFT.

## Next (decided 2026-12-03)

Target: `.opus` files byte-identical to `opusenc`, music first, then SILK and
hybrid encoding for speech. The phased plan (sweeps, CI, fuzzing, API,
`AUDIO` application, opusenc parity, SILK/hybrid, speed, band-coder merge)
lives in `docs/PLAN.md`.

## Sweep gate

`tools/enc_sweep.sh full` replaces the hand-run sweeps: 75,244 configs (corpus x ch x c0-c10 x 2.5/5/10/20 ms x 10 bitrates x CBR/VBR/CVBR), 0 failures against libopus 1.6.1 plain C. Runtime on a 24-thread dev box with a warm reference cache: 1556 s SIMD, 570 s scalar (`--scalar`). `robust --long` (NaN/Inf/huge inputs and an 11 h stereo stream, 1,980,000 packets) also passes. `quick` (432 configs, ~10 s) runs before each commit.
