# Fixed-point SILK analysis (libopus `silk/fixed`): plan

Status: done (F0-F7, see Status at the end). `set_silk_fixed(true)` works; fast mode uses it on aarch64. F2 stop/go: go (arm64 voice apps). Branch names `plan/fixsilk-fN-*`.

## Why

The SILK layer of opus1 is a port of libopus's **fixed-point** SILK encoder
(`silk/fixed/*.c`), checked against a fixed-point build (`-DOPUS_FIXED_POINT`) of
libopus 1.6.1. Its own README says so ("The C SILK encoder in a float build of
libopus is the floating-point one; opus1 ports the fixed-point one"), and its
`docs/guide/10-differences-from-libopus.md` lists it as a difference by design.
So opus1 is bit-exact with float libopus on arm64 for CELT-only packets only. Its
SILK-only and hybrid packets are those of the fixed-point build.

All speech comparisons so far (`arm-bench.yml`, `x86-bench.yml`, BENCHMARKS) put
oxopus's float SILK analysis (bit-exact with float libopus, f64 sums, no FMA)
against opus1's integer one. On music (CELT) oxopus is close to opus1 (x86 1.01-1.03,
arm64 fast mode 1.14-1.18). On speech it is behind (x86 1.07, arm64 exact 1.33,
arm64 fast 1.25).

The goal is a **second SILK analysis**, a port of `silk/fixed`, bit-exact at the SILK
layer with libopus 1.6.1 built with `OPUS_FIXED_POINT`. This is not an experimental
mode: it has a C reference, like the exact and stock modes, and it can be swept.

## Expected gain (an estimate, to be checked at F2 and F5)

arm64 runner, fast mode, speech 24 kb/s, samples of 100,003 cycles
(`ci/arm-fast-profile` run). The grouping of functions is approximate, because the
two codes inline differently.

| Stage | oxopus (float) | opus1 (fixed) |
|---|---|---|
| warped autocorrelation | 1430 | 1202 |
| `find_pred_coefs` (LTP, NLSF, residual energies) | 1179 | about 800 (`silk_nlsf_encode`) |
| Burg + `inner_product` | 589 + 236 | 380 |
| pitch analysis | 273 + `lpc_analysis_filter` 194 + `schur` 180 | 372 + 262 |
| `a2nlsf` | 267 | about 220 |
| NSQ (shared integer code, unchanged here) | 4515 | about 3620 |
| whole run | 13,564 | 10,845 |

- The SILK analysis accounts for about 600 to 1000 samples of the 2719-sample gap,
  i.e. **5 to 8 % of the speech encode time** on arm64, before any SIMD of the new
  integer kernels (F6).
- The NSQ gap (about 890 samples) is not touched by this plan. The NSQ is the same
  integer code in both libopus builds.
- On x86 the gap is smaller (B/opus1 1.07 on speech). The gain there is unknown.
- The fixed path also drops the float-to-Q conversions of `nsq_wrapper`,
  `a2nlsf_flp` and `quant_ltp_gains`.

If F2 shows that the ported Burg and warped autocorrelation are not faster than the
float ones on arm64, stop there: the rest of the port would not change the picture.

## Scope

In: the encoder files of `silk/fixed/` (23 files, 3707 lines of C in 1.6.1):

- frame: `encode_frame_FIX.c` (analysis half, rate-control loop, NSQ call; LBRR stays out, as in the float port)
- pitch: `find_pitch_lags_FIX.c`, `pitch_analysis_core_FIX.c` (721 lines, the largest; uses the fixed-point `celt_pitch_xcorr`), `apply_sine_window_FIX.c`, `autocorr_FIX.c`, `schur_FIX.c`, `k2a_FIX.c`
- noise shaping: `noise_shape_analysis_FIX.c`, `warped_autocorrelation_FIX.c` (+ `arm/warped_autocorrelation_FIX_neon_intr.c`), `schur64_FIX.c`, `k2a_Q16_FIX.c`
- prediction: `find_pred_coefs_FIX.c`, `find_LPC_FIX.c`, `burg_modified_FIX.c` (+ `x86/burg_modified_FIX_sse4_1.c`), `find_LTP_FIX.c`, `corrMatrix_FIX.c`, `regularize_correlations_FIX.c`, `LTP_analysis_filter_FIX.c`, `LTP_scale_ctrl_FIX.c`, `residual_energy_FIX.c`, `residual_energy16_FIX.c`, `vector_ops_FIX.c` (+ SSE4.1)
- gains: `process_gains_FIX.c`

Already in oxopus and shared by both libopus builds: NSQ (both quantisers),
`silk_A2NLSF`, `process_NLSFs`/`NLSF_encode`, `quant_LTP_gains`, `gains_quant`, VAD,
stereo LR->MS, `LPC_analysis_filter`, entropy coding, resampler. They are reused as
they are.

Out:

- the fixed-point CELT encoder and the fixed-point Opus top level: integer
  `dc_reject` and `hp_cutoff` on SILK's input, the integer tonality analysis (run at
  complexity 10 only in the fixed build). Consequence: whole Opus packets can equal
  the fixed build only where SILK sees the same input. The SILK layer is the
  contract (see Reference).
- LBRR/FEC (not ported in the float path either).

## Design

- **Switch.** Off by default: the default output stays float libopus's, byte for
  byte. `OpusEncoder::set_silk_fixed(true)`, `OXOPUS_SILK_FIXED=1` in
  `appbench`/`encpkts`/`silkunit` (decided 2026-12-20). The experimental fast mode turns it
  on too, if the measurements at F5/F6 show the fixed path is faster.
- **Code layout.** A new module `src/silk/enc/fix/` (one file per C file group as in
  Scope). `frame.rs::analyze` and `encode_frame` dispatch once per frame. The float
  path is not edited beyond that dispatch, so exact and stock output cannot move
  (`tools/enc_sweep.sh quick` and `--stock` before every commit, as usual).
- **State.** The fixed encoder keeps `x_buf` in `i16` and its own shaping state
  (`HarmShapeGain_smth_Q16`, `Tilt_smth_Q16`, `HarmBoost_smth_Q16`, `LTPCorr_Q15`).
  Add these to `EncState` behind the switch (or an enum of the two analysis states).
  The switch may only change at reset, like the internal sampling rate.
- **Control.** `EncCtrlFix` with the Q fields of `silk_encoder_control_FIX`
  (`Gains_Q16`, `PredCoef_Q12`, `LTPCoef_Q14`, `LTP_scale_Q14`, `AR_Q13`, `LF_shp_Q14`,
  `Tilt_Q14`, `HarmShapeGain_Q14`, `Lambda_Q10`, `input_quality_Q14`,
  `coding_quality_Q14`, `predGain_Q16`, `LTPredCodGain_Q7`, `ResNrg`/`ResNrgQ`,
  `GainsUnq_Q16`, `lastGainIndexPrev`). It builds `NsqParams` directly, with no
  `nsq_wrapper` conversion.
- **Shared helpers.** Integer helpers used by both paths (`smlawb`, `inner_prod16`,
  `sum_sqr_shift`, `bwexpander`, ...) stay in one place (`silk/fixed.rs`,
  `silk/enc/sigproc.rs`), per the shared-code rule of CLAUDE.md.

## Reference and tests

- **C reference.** `setup_references.sh` adds `references/build-opus-fix`: libopus
  v1.6.1 with `-DOPUS_FIXED_POINT=ON -DOPUS_DISABLE_INTRINSICS=ON`. Also a stock
  fixed build (intrinsics on) once, to confirm that libopus's integer SSE4.1/NEON
  kernels give the same bits as the C (they should; if not, the stock mode follows
  them as it does for float).
- **Function level.** `tools/silk_unit.c/.sh` get a `--fix` variant built with
  `-I silk/fixed` against the fixed library. One entry per ported function
  (`burg_modified_FIX`, `warped_autocorrelation_FIX`, `pitch_analysis_core_FIX`,
  `find_LPC_FIX`, `find_LTP_FIX`, `noise_shape_analysis_FIX`, `process_gains_FIX`, ...)
  on noise, chirps and speech. Each milestone lands only when its functions match
  bit for bit.
- **SILK layer (the gate).** A new `tools/silk_ref_fix.c` calls `silk_Encode` of the
  fixed build directly on s16 input (no Opus top level, so no `dc_reject`/`hp_cutoff`
  mismatch). The Rust side is a `silkunit encode` entry. New sweep kind
  `enc_sweep.sh silk-fix`: 8/12/16 kHz, mono and stereo, 10/20/40/60 ms, 6-40 kb/s,
  complexity 0-10, CBR and VBR.
- **Opus level (report, not a gate).** `enc_silk.c` linked against the fixed build:
  share of equal packets per stream. opus1 reached 47 of 49 SILK streams equal to
  the fixed build at this level. The differences came from the top-level filters
  above.
- **Quality.** The `arm-bench` step "Fast mode error" generalised: SNR and
  segmental SNR against the source, float path vs fixed path. Known difference of
  the fixed build (opus1 docs, "SILK quantization gains"): a subframe next to a
  near-silent one can get a gain that is too large at low SNR, heard as a
  low-frequency burst. Decision (Paul, 2026-12-20): no second public flag.
  `set_silk_fixed(true)` mirrors libopus exactly, quirk included (it keeps the reference).
  Fast mode, which has no reference, always applies opus1's correction (residual energies of
  the unscaled signal; a subframe takes the smaller gain when libopus's energy gives more than
  twice the unscaled one's; only checked when some gain exceeds 1.5x its noise-shaping gain).
  A devtools toggle runs the correction alone for tests. F5 adds a stereo stream whose bitrate
  drops below the stereo threshold (the side channel fades to zero at 0 dB target SNR), where
  the quirk shows, to check that the correction triggers there.
- **Fuzz/CI.** The `encode` fuzz target toggles the switch. `ci.yml` runs the
  `silk-fix` quick sweep. `arm-bench.yml`/`x86-bench.yml` time B with the switch on.

## Milestones (each one PR; exact and stock unchanged; `enc_sweep.sh quick` green)

| | Content | Gate | Estimate |
|---|---|---|---|
| F0 | fixed reference builds, `silk_unit --fix`, `silk_ref_fix.c`, `silkunit encode` stub, `silk-fix` sweep kind | harness runs; C vs C stock fixed equal | 1 day |
| F1 | switch, state and `EncCtrlFix`, dispatch in `frame.rs` (fixed path still unimplemented behind it) | exact/stock sweeps unchanged | 1 day |
| F2 | noise shaping: `warped_autocorrelation_FIX`, `schur64`, `k2a_Q16`, `noise_shape_analysis_FIX`; prediction core: `burg_modified_FIX`, `find_LPC_FIX` | `silk_unit --fix` equal; **micro-bench vs float kernels on arm64 (stop/go)** | 3 days |
| F3 | pitch: `apply_sine_window`, `autocorr`, `schur`, `k2a`, `pitch_analysis_core_FIX` (+ fixed `celt_pitch_xcorr`), `find_pitch_lags_FIX` | `silk_unit --fix` equal | 3 days |
| F4 | LTP and residuals: `find_LTP`, `corrMatrix`, `regularize_correlations`, `LTP_analysis_filter`, `LTP_scale_ctrl`, `residual_energy(16)`, `find_pred_coefs_FIX` | `silk_unit --fix` equal | 3 days |
| F5 | `process_gains_FIX`, `encode_frame_FIX` loop, NSQ from `EncCtrlFix`; stereo | `silk-fix` sweep 0 differences; first speed numbers vs opus1 | 2-3 days |
| F6 | integer SIMD of the new hot spots (NEON, AVX2): warped autocorrelation, Burg, pitch xcorr; follow libopus's own kernels where they exist | sweeps unchanged (integer: exact by construction) | 3 days |
| F7 | docs (`ENCODER.md`, BENCHMARKS, README), CI, fuzz | | 1 day |

Total about 3 weeks of sessions. Phase 8 (the float SILK encoder) was planned at 3-4 weeks, and
much of its integer code is reused here.

## Risks

- The gain is an estimate from one profile (5-8 % on arm64 speech before F6). F2 is
  the checkpoint.
- Two SILK analyses to maintain (roughly 2500 more lines of Rust).
- The output differs from float libopus. It must stay off by default, and the docs
  must say which libopus build it matches.
- The NSQ gap to opus1 remains. It is a separate item (Phase 9, round 6 item 1).

## Status

| | State |
|---|---|
| F0 | done 2026-12-20 (`plan/fixsilk-f0-harness`). See notes below |
| F1 | done 2026-12-20 (`plan/fixsilk-f1-switch`). See notes below |
| F2 | done 2026-12-21 (`plan/fixsilk-f2-shape-burg`). Stop/go numbers below |
| F3 | done 2026-12-21 (`plan/fixsilk-f3-pitch`). See notes below |
| F4 | done 2026-12-21 (`plan/fixsilk-f4-ltp`). See notes below |
| F5 | done 2026-12-21 (`plan/fixsilk-f5-wire`). See notes below |
| F6 | done 2026-12-21 (`plan/fixsilk-f6-simd`). See notes below |
| F7 | done 2026-12-21 (`plan/fixsilk-f7-docs`): ENCODER.md, README, BENCHMARKS, TESTING, HANDOFF, CLAUDE.md. CI and the fuzz target were done in F0-F5 |

F0 notes:

- One harness, `tools/silk_ref.c` (not `silk_ref_fix.c`), built three times by
  `setup_references.sh`: `silk_ref_fix` (plain-C fixed build, `build-opus-fix`, the contract),
  `silk_ref_fix_stock` (fixed build with CMake defaults, `build-opus-fix-stock`) and
  `silk_ref_flt` (the plain-C float build). Input int16 at 48 kHz, mono or stereo; output per
  packet `nBytesOut`, length, range-coder bytes. CMake fixed builds have no `ENABLE_RES24`, so
  `opus_res` is `opus_int16` and `silk_Encode` takes the samples as they are.
- Rust side: `silkunit encode FS_KHZ MS CX RATE CBR CH [API_HZ]` (`silk::enc::unit`), same
  arguments and output. `OXOPUS_SILK_FIXED=1` selects the fixed analysis and returns an error
  until F1-F5 land.
- Sweep: `tools/enc_sweep.sh silk-fix [--ref fix|flt|stock] [--quick|--sample N]`
  (`tools/silk_sweep.py`): speech_01-04, castanets, pink (first 3 s) x mono/stereo x 8/12/16 kHz
  x 10-60 ms x 6-40 kb/s x c0/2/5/8/10 x CBR/VBR = 5760 configs, about 2.5 min on 2 cores.
  Results on x86-64 (SSE4.1 + AVX2):
  - `--ref stock`: 5760/5760 equal. libopus's integer SSE4.1/AVX2 kernels (Burg,
    `inner_prod16`, ...) give the plain-C bits, so one reference serves exact and stock mode.
    Still to confirm on arm64 (NEON warped autocorrelation) when F2 runs there.
  - `--ref flt`: 5760/5760 equal (oxopus's float analysis vs `silk_ref_flt`), which validates
    the harness end to end.
  - The two libopus builds really differ at this layer: on speech, only 62 of 2400 packets of
    the float build equal those of the fixed build (mostly the first, silent ones).
  - `--ref fix`: every config fails ("not implemented"), as expected until F5.
- CI (`sweep-quick`) runs `--ref flt --quick` and `--ref stock --quick` (pink only there).
- Moved to F2: `silk_unit.sh --fix`. Its entries are per ported function, so it arrives with
  the first ones (`warped_autocorrelation_FIX`, Burg); a skeleton without entries would
  check nothing.

F1 notes:

- Switch: `OpusEncoder::set_silk_fixed(on) -> bool`. It returns `false` and changes nothing
  while `SILK_FIXED_READY` (`opus/encoder.rs`) is `false`; F5 flips it. `force_silk_fixed`
  (devtools, hidden) skips that check for tests. The setting is read when SILK's state is
  created (`SilkEncoder::new_with`), i.e. before the first SILK frame, after `reset()` or at a
  CELT -> SILK switch: never mid-stream.
- State: `EncState::fix: Option<Box<FixState>>` (`HarmBoost_smth_Q16`,
  `HarmShapeGain_smth_Q16`, `Tilt_smth_Q16`, int16 `x_buf`, `LTPCorr_Q15`; `LastGainIndex` is
  the shared `last_gain_index`; `resNrgSmth` is declared in 1.6.1 but never used, so left out).
  Every `EncState` the SILK encoder creates (init, mono -> stereo, prefill) carries the choice;
  `clear_shape()` replaces the float-only `sShape` memsets (`silk_setup_fs`, the side-channel
  reset in `silk_Encode`); `setup_resamplers` resamples the int16 `x_buf` in place.
- Control: `fix::EncCtrlFix` (`silk_encoder_control_FIX`).
- One rate loop: `frame::rate_loop<C: RateCtrl>` serves both builds. The loops of
  `encode_frame_FLP.c` and `encode_frame_FIX.c` differ only in what `RateCtrl` abstracts: the
  NSQ inputs (`silk_NSQ_wrapper_FLP`'s conversions vs the Q fields as they are), the lambda
  raise (FIX: `Lambda_Q10 += Lambda_Q10 >> 1`, **no 1.5 floor and `quantOffsetType` kept**;
  FLP: `max(1.5 * Lambda, 1.5)` and `quantOffsetType = 0`) and where the quantised gains go.
  The float path now converts the frame to int16 once per frame instead of once per loop
  iteration (same values). `nsq::nsq_q0` is the NSQ entry of both.
- `fix::encode_frame` / `analyze` / `finish`: staging (seed, LP variable cutoff, int16 copy to
  `x_buf`, no anti-denormal offsets) and the `x_buf` shift are ported; the analysis calls are
  `unimplemented!()` until F2-F5.
- Gates: `enc_sweep.sh quick` and `quick --stock` 0 failures; `silk`, `silk-st`, `hybrid`,
  `rates` (1500 sampled configs each) and `silk`/`hybrid --stock` (800 each) 0 failures;
  `silk-fix --ref flt` 5760/5760; `cargo test --release` (SIMD and scalar) green.

F2 notes:

- Ported (`src/silk/enc/fix/`): `sigproc.rs` (warped autocorrelation, `schur64`, `k2a_Q16`,
  fixed sine window, `silk_autocorr` = fixed `_celt_autocorr` + integer `celt_pitch_xcorr`,
  `inner_prod16`/`_aligned`), `shape.rs` (`noise_shape_analysis_FIX` with `warped_gain` and
  `limit_warped_coefs`), `lpc.rs` (`burg_modified_FIX`, `find_LPC_FIX`). `silk_autocorr` and the
  sine window were planned for F3 but noise shaping needs them below complexity 4 (no warping).
- `tools/silk_unit.sh --fix` (`tools/silk_unit_fix.c` vs `silkunit fix_*`): `fix_wac`,
  `fix_autocorr`, `fix_burg` (both `rshifts` branches, max-gain clamp), `fix_shape` (8/12/16 kHz,
  10/20 ms, c0-c10, CBR/VBR; synthetic pitch outputs), `fix_findlpc`: 450/450 equal on noise
  + chirps and on speech.
- Stop/go: `.github/workflows/silk-fix-bench.yml` (`silkunit fix_bench` and
  `tools/silk_fix_bench.c`, 16 kHz, window 240, order 24; Burg 4 x 96, order 16), medians of 3
  rounds, ns per call:

  | | arm64 Neoverse-N2 | x86-64 EPYC 9V74 |
  |---|---:|---:|
  | warped autocorrelation, float exact | 4340 | 2000 |
  | warped autocorrelation, float fast | 3680 | 1290 |
  | warped autocorrelation, fixed (this port, scalar) | 6915 | 15200 |
  | warped autocorrelation, libopus fixed C | 6495 | 9350 |
  | warped autocorrelation, libopus fixed NEON | 3570 | - |
  | Burg, float exact | 5550 | 2710 |
  | Burg, float fast | 3815 | 1800 |
  | Burg, fixed (this port) | 3525 | 4680 |
  | Burg, libopus fixed C (SSE4.1 on x86) | 3180 | 3680 (3420) |

  - arm64: Burg is already 36 % faster than float exact (8 % faster than fast). The warped
    autocorrelation needs libopus's NEON kernel ported (F6) to win: 3570 vs 4340 exact (-18 %),
    about equal to fast mode. Per 20 ms frame at 16 kHz (4 shaping windows, 1.5 Burg calls)
    that is about 6-7 us less than exact mode, in line with the 5-8 % estimate above; against
    fast mode about 1 us.
  - x86-64: the fixed kernels are 2-7x slower than the AVX2 float ones and libopus has no x86
    SIMD warped autocorrelation. The fixed path would be slower on x86 unless we write an AVX2
    one (not in libopus, so no stock reference to follow).

Decision after F2 (Paul, 2026-12-21): go on. The target is speech encoding on phones (voice
apps), where arm64 exact-mode speed matters.

F3 notes:

- Ported (`fix/pitch.rs`): `silk_pitch_analysis_core` (fixed: scaling for headroom, 8/4 kHz
  decimation with the shared int16 resamplers, Q13 normalised correlations, integer short-lag and
  previous-lag biases, stage 3 with integer energies), `silk_find_pitch_lags_FIX`, with
  `silk_schur` and `silk_k2a` (`fix/sigproc.rs`), `silk_insertion_sort_decreasing_int16`, and
  the int16 `silk_bwexpander` (`nlsf.rs`, was unused). The fixed core also keeps libopus's
  `silk_CB_lags_stage2[0][CBimax_new] <= MIN_LAG_8KHZ` check, which the float core lacks.
- `silk_unit.sh --fix pitch` (`fix_pitch`: 8/12/16 kHz, 10/20 ms, c0-c10, staging + VAD +
  `find_pitch_lags_FIX` over frames, with the frame history updates): all equal; whole
  `--fix` suite 522/522. Speech gives voiced frames at every rate (stages 2 and 3 exercised).
- `fix_bench` / `silk_fix_bench.c` time the pitch core too (16 kHz, 20 ms, complexity 2). On
  the dev x86 box: float exact 7390 ns, fast 6290, this fixed port 6100, libopus fixed C 8020:
  the fixed pitch search is already faster than the float one there. On the CI runners
  (`silk-fix-bench.yml`, medians, ns per call):

  | pitch core | arm64 Neoverse-N2 | x86-64 EPYC 9V74 |
  |---|---:|---:|
  | float exact | 9680 | 7300 |
  | float fast | 7425 | 6580 |
  | fixed (this port, scalar) | 6675 | 6270 |
  | libopus fixed C | 8400 | 8720 |

  On arm64 the fixed pitch search is 31 % faster than float exact and 10 % faster than fast
  mode, with no SIMD yet.

F4 notes:

- Ported (`fix/ltp.rs`): `silk_find_LTP_FIX` with `silk_corrMatrix_FIX` / `silk_corrVector_FIX`,
  `silk_LTP_analysis_filter_FIX`, `silk_LTP_scale_ctrl_FIX` (Q7 gain against
  `log2lin(896 + ...)`, where the float build compares whole dB against `log2lin(...)`),
  `silk_residual_energy_FIX`, `silk_scale_copy_vector16`, and `silk_find_pred_coefs_FIX`.
  `silk_quant_LTP_gains` is now one integer core (`ltp::quant_ltp_gains_q17`) that the float
  wrapper calls after its Q17 conversion and the fixed path calls directly.
- Not ported, because libopus 1.6.1's fixed encoder never calls them:
  `silk_regularize_correlations_FIX` and `silk_residual_energy16_covar_FIX`.
- `silk_unit.sh --fix`: `fix_ltp` (synthetic lags, both shift branches) and `fix_predcoefs`
  (the analysis chain of `silk_encode_frame_FIX` up to `find_pred_coefs_FIX`: VAD, staging,
  pitch, noise shaping, LTP, LPC/NLSF quantisation, residual energies; 8/12/16 kHz, 10/20 ms,
  c0-c10, 8 and 24 kb/s, independent then conditional coding): all equal. Whole suite 650/650.
- Float/stock unchanged after the `quant_LTP_gains` split: `enc_sweep.sh quick`, `silk`
  (1000 sampled), `silk --stock` (600), `silk-fix --ref flt --quick`: 0 differences.

F5 notes:

- Ported: `silk_process_gains_FIX` (`fix/gains.rs`). `fix::analyze` now runs the chain of
  `silk_encode_frame_FIX` (pitch, noise shaping, `find_pred_coefs`, `process_gains`), and the
  shared rate loop (F1) does the rest. Stereo needed nothing more: `silk_Encode`'s stereo code is
  common to both builds and was already ported.
- `OpusEncoder::set_silk_fixed(on)` works (no return value: integer code, available on every
  target). `OXOPUS_SILK_FIXED=1` in `appbench` / `encpkts` / `silkunit encode`.
- **`enc_sweep.sh silk-fix --ref fix`: 5760/5760 configs equal** to libopus 1.6.1 built
  `OPUS_FIXED_POINT` (mono and stereo, 8/12/16 kHz, 10-60 ms, 6-40 kb/s, c0-c10, CBR/VBR).
  CI runs the `--quick` subset.
- Opus level: `tests/encoder.rs::silk_fixed_speech_close_to_input` (SILK and hybrid, mono and
  stereo, NB to FB, 8-48 kb/s; NaN/Inf/huge input): decodes, SNR against the input within
  1 dB of the float analysis (measured: -0.4 to +0.1 dB). Robustness: 72 `encpkts` runs on the
  bad inputs and stereo speech (SILK, hybrid, auto) decodable; the `encode` fuzz target turns
  the mode on in about half its runs (`fuzzlite encode`: 3 x 300 s, no panic after one fix: a
  `n - k + 1` index in Burg that underflowed before the `+ 1` under overflow checks).
- First speed number, x86 dev box, speech 24 kb/s c10 mono: exact 34.8 ms, fixed 39.2 ms
  (slower on x86, as F2 predicted: the warped autocorrelation and Burg lose to the AVX2 float
  kernels). arm64 numbers: `arm-bench.yml` now has a `B_silkfix` column.
- Deferred to F6/F7, with the fast-mode decision it depends on: opus1's gain correction for
  fast mode, and its test stream (stereo with a bitrate drop below the stereo threshold).

F6 notes:

- NEON warped autocorrelation (`fix/neon.rs`), ported from libopus's
  `warped_autocorrelation_FIX_neon_intr.c`, with one change: libopus adds two squares in int32
  (`vmlal_s16`) before widening its energy sum, which wraps when both are -32768 and then
  differs from its own C version (found by `silk_unit --fix wac` on clipped input). This port
  widens each square, so it equals the C version on every input. Checked under qemu-aarch64:
  `silk_unit --fix` 650/650, `silk-fix --ref fix` 5760/5760 (`OXOPUS_SILKUNIT`,
  `OXOPUS_SWEEP_EMU`, which now runs only oxopus).
- Kernels on the arm64 runner (ns per call): warped autocorrelation 3083 (float exact 4349, fast
  3693, libopus NEON 3573), Burg 3532 (5485 / 3816), pitch 6693 (9695 / 7430).
- Whole encoder (arm-bench, arm64 N2, 60 s speech, c10, ms):

  | | exact | fixed SILK | fast (before) | fast (now: + fixed SILK) | opus1 |
  |---|---:|---:|---:|---:|---:|
  | speech 24k | 430.7 | 393.3 (-8.7 %) | 396.9 | 392.5 | 319.6 |
  | speech 12k | 376.4 | 338.7 (-10.0 %) | 346.6 | 341.6 | 284.5 |

  Music is unchanged (CELT).
- Fast mode on aarch64 now creates its SILK encoder with the fixed-point analysis (decision
  above: it is faster there) and opus1's gain correction (`fix::gains::process_gains` with the
  unscaled energies of `fix::ltp::res_nrg_unscaled`, computed only when some gain exceeds 1.5x
  its noise-shaping gain). x86 fast mode keeps the float analysis (the fixed one is slower there).
  The correction is rare: on our corpus it never changed a quantised gain (the first gain index
  of a frame may fall only 4 steps from the previous frame's); `fix::tests::gain_correction_triggers`
  (tone + noise with digital-silence gaps, 8 kHz, 5 kb/s) checks that it triggers and that off
  it changes nothing. opus1 saw it on stereo streams whose bitrate drops below the stereo
  threshold (TSP items, not in our corpus).
- Not done: AVX2 kernels for x86 (libopus has none for the warped autocorrelation, and the target
  is phones); pitch xcorr and the inner products are left to LLVM's autovectorisation.
