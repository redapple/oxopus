# Plan: splitting `OpusEncoder` and `encode_core`

Status (checked 2026-12-13): **complete**, the step 2 phase headers are in `encode_core`. **Step 1 done** (#52 `Settings`, #53 `CeltState`, and `OpusLayer` in the PR that carries this edit). Step 2 is **comments only**, by decision: no code change in `encode_core`. The original proposal follows; deviations are marked. It follows the code review
(Suggested order of work, items 6 to 8) and the five `opus/encoder.rs` moves (#46 to #50), which
took the file from 4208 to 2659 lines without touching any code.

What is left in `opus/encoder.rs` is `OpusEncoder` and its methods. Unlike the moves, splitting
them changes code, so each step below is small, checked against main byte for byte, and
can be stopped or reverted on its own.

## Today

- `OpusEncoder` has about 65 fields in one flat struct, mixing three kinds of state.
- `encode_core` is 890 lines, `encode_float_ahead` 328, `encode_silk_frame` 276,
  `finish_hybrid` 126.
- `reset()` rebuilds the struct and copies 11 settings back by hand; adding a setting
  without touching `reset()` silently loses it on reset.
- `vbr: Option<bool>` is `RateMode` in disguise.

## Step 1: group the fields (three structs, same crate-private module)

| Group | Contents (current field names) | Reset behaviour |
|---|---|---|
| `Settings` | `ch`, `bitrate`, `complexity`, rate mode (from `vbr`), `lsb_depth`, `application`, `force_ch`, `force_mode`, `bandwidth`, `kernels`, `dbg.on` | kept by `reset()` |
| `OpusLayer` (state of `opus_encoder.c`) | `stream_ch`, `prev_channels`, `prev_mode`, `mode`, `first`, `voice_ratio`, `detected_bw`, `width_mem`, `width_q14`, `auto_bw`, `st_bw`, `last_bw`, `cur_bw`, `silk_bw_switch`, `peak_energy`, `hp_mem`, `delay_buf`, `prev_hb_gain`, `final_range`, `silk`, `silk_ctl`, plus `last_tell`, `force_intra`, `disable_pf`, `analysis`, `cur_analysis` | rebuilt |
| `CeltState` (state of `celt_encoder.c`) | the 23 fields `reset_celt()` resets: `fe`, `old_band_e`, `old_log_e`, `old_log_e2`, `energy_error`, `delayed_intra`, `spread_decision`, `tonal_average`, `hf_average`, `tapset_decision`, `intensity`, `stereo_saving`, `last_coded_bands`, `consec_transient`, `rng`, `pf`, `celt_ai`, `celt_silk`, `spec_avg`, the four `vbr_*` counters. (Deviation: `last_tell`, `force_intra`, `disable_pf`, `analysis`, `cur_analysis` were in this row in the proposal; `reset_celt` never touched them, so they are in `OpusLayer`.) | rebuilt by `reset_celt` |

`reset()` becomes `self.opus = OpusLayer::new(..); self.celt = CeltState::new(..)` and the
settings are not touched, so the hand copy disappears. Public setters and getters are
unchanged. Three PRs, in this order (each is `self.x` to `self.group.x` plus a struct,
compiler-checked): `Settings` (also replaces `vbr: Option<bool>` by `RateMode`),
`CeltState`, `OpusLayer`.

## Step 2: `encode_core` phases (decision: comments only)

Decided in review of this plan: do **not** split `encode_core`; mark its phases with
section comments instead. The proposal below is kept for reference if that is revisited.

`encode_core` already reads as phases (the comments in the code mark them). Proposed
methods on `CeltState` (or free functions taking it), each receiving a small `FrameCtx`
(`n`, `lm`, `start`, `end`, `cc`, `ch`, `hybrid`) instead of 20 locals:

1. setup and byte budget
2. silence, prefilter and transient decision
3. MDCT and band energies
4. coarse energy (including the complexity >= 4 two-pass)
5. tf analysis, spreading decision, dynalloc, allocation trim
6. VBR target and final size
7. bit allocation, band quantisation, fine energy, finalise
8. state updates

Rules: **no reordering** of float operations or range-coder calls (the contract is bit
exactness); values that cross a phase boundary go in a plain struct, not in `self`. Two
phases per PR, so the diff stays reviewable. `encode_float_ahead` and `encode_silk_frame`
get the same treatment afterwards, only if step 2 went well.

## Not in this plan

- `Scratch` buffers (removing per-frame `Vec` allocations). They are a performance change,
  not a structural one, and should be measured on their own.
- Merging the two band coders (`celt/bands.rs` / `celt/enc_bands.rs`), which is Phase 10.
- Public API changes (the setters stay as they are).

## How each PR is checked

Same as #46 to #50, and the stop rule below:

- `appbench` packets byte-identical to main in exact, `OXOPUS_STOCK=1` and
  `OXOPUS_FAST=1`, on at least two configs (mono and stereo, CBR and VBR, complexity 5 and 9);
- clippy `-D warnings` on x86-64 and aarch64, tests with and without `OXOPUS_NO_SIMD`,
  fuzz profile, encoder tests under qemu-aarch64, CI `sweep-quick`;
- encode time within noise (alternating runs); **a step that costs more than 0.5% is
  reworked or dropped**, since the encoder has to stay faster than libopus.

## Decisions

1. Grouping into `Settings` / `OpusLayer` / `CeltState`: agreed.
2. `encode_core` stays one function; phase comments only.
3. Moot (no `FrameCtx`).
