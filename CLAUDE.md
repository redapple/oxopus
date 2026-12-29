# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`oxopus` is a dependency-free Rust Opus decoder (CELT, SILK and hybrid; mono/stereo; all frame sizes) and encoder (CELT, SILK and hybrid) whose goal is to be **bit-exact with plain-C float libopus** (`-DOPUS_DISABLE_INTRINSICS=ON`, no `FLOAT_APPROX`): decoded samples and encoded packets identical to libopus, the decoder as fast as FFmpeg's native one, the encoder faster than libopus. Out of scope: loss concealment and DTX, multistream; the decoder runs PLC/CNG only to bridge a mode switch that has no redundancy frame (`celt/plc.rs`, `silk/plc.rs`: one concealed frame after good ones, nothing for longer losses). See `README.md` for the overview and getting started, `docs/BENCHMARKS.md` for the speed tables, `docs/HISTORY.md` for what was tried, `docs/TESTING.md` for references, corpus and CI, `docs/HYBRID_PLAN.md` for the hybrid/SILK plan, `docs/ENCODER_PLAN.md` for the encoder (reference config, milestones, what was tried).

**Fresh session: read `docs/HANDOFF.md` first.** **Current work: follow `docs/PLAN.md`** (phases, ground rules, network needs). Take the first unfinished phase unless told otherwise, work on a `plan/pN-*` branch, and update its status table when a phase lands.

## Commands

```bash
cargo build --release                # fat LTO, codegen-units=1 (no debug symbols)
cargo build --profile profiling      # release + debug symbols, for perf/callgrind
cargo test --release                 # tests/bitexact.rs: FNV-1a hash of f32 output vs libopus
cargo test --release silk_wb_20ms    # single test (name filter)
cargo run --release --bin decode -- in.opus out.f32    # stereo f32le, incl. pre-skip (output is a path arg, not stdout); --raw for .pkts, --fast for fast mode
cargo run --release --bin bench -- file.opus|file.pkts [reps]   # decode-only throughput; OXOPUS_FAST=1 for fast mode
cargo run --release --features devtools --bin dump -- in.opus [out.pkts]       # CELT frame-prefix symbols; writes raw packets
OXOPUS_NO_SIMD=1 cargo run ...      # force scalar path (must give identical output)
cargo test --release --test encoder  # encoder packets vs libopus fixtures (tests/data/enc_*.pkts)
cargo run --release --bin encode -- in.f32 out.opus [bitrate] [cx] [cbr|vbr|cvbr] [ch]   # f32 -> Ogg Opus
CH=2 CX=9 cargo run --release --features devtools --bin encbench -- in.f32 [reps]   # encode-only throughput
cargo run --release --features devtools --bin appbench -- in.f32 ch bitrate cx audio|rld cbr|vbr|cvbr reps [out.pkts]   # same args/output as tools/app_bench.c (libopus), to time and cmp against any libopus build
cargo run --release --bin oxenc -- [--bitrate K --vbr|--cvbr|--hard-cbr --comp N --serial N] in.wav out.opus   # same bytes as opusenc (but OpusTags)
```

```bash
tools/enc_sweep.sh quick             # ~10 s: encoder packets vs libopus, 432 configs (run before every commit)
tools/enc_sweep.sh quick --stock     # stock x86 mode (OXOPUS_STOCK=1) vs enc_ref_stock (libopus with its x86 SIMD); AVX2+FMA CPU
OXOPUS_FAST=1 tools/enc_sweep.sh robust   # encoder fast preset (stock mode; plus fixed-point SILK on aarch64): bounds/decodability
tools/enc_sweep.sh quick --both      # SIMD then OXOPUS_NO_SIMD=1
tools/enc_sweep.sh api [--both]      # ~13.5k API edge configs (tiny/huge max_data_bytes, bitrate auto/max/clamped, lsb_depth); run when touching encode_float
tools/enc_sweep.sh full [--sample N] # release gate, CELT only: ~75k configs (25 min on a 14-core laptop); one IN CH BR CX MS [mode] for a single config
tools/enc_sweep.sh silk|silk-st|hybrid|trans|audio   # release gate for SILK, hybrid, mode switches, encoder's own choices (full has none of them); also --stock
tools/dec_sweep.sh [--sample N]      # decoder output vs refdec, every mode and frame size, SIMD and scalar
tools/enc_sweep.sh robust [--long]   # NaN/Inf/huge inputs (+11 h stream): no panic, sane sizes, decodable
tools/enc_sweep.sh silk-fix --ref flt|fix|stock [--quick]   # SILK layer alone (silk_Encode) vs tools/silk_ref.c; docs/FIXED_SILK_PLAN.md
tools/silk_unit.sh [--fix] [NAME...]  # SILK encoder functions vs libopus (float, or the fixed-point port with --fix)
tools/opusenc_sweep.sh quick|full     # oxenc vs opusenc files (full: 1800 files, ~10 min; opusenc output cached)
tools/trace_cmp.py c.trace r.trace   # first differing tag between libopus-trace and oxopus dumps
```

Fuzzing (targets in `src/fuzzing.rs`: `decode_packet`, `ogg_parse`, `encode`, `oggopus`):

```bash
cargo build --profile fuzz --features devtools --bin fuzzlite && target/fuzz/fuzzlite encode 1800 [SEED]   # stable, overflow-checked; run from the repo root (seeds from tests/data)
target/fuzz/fuzzlite encode 0 --repro fuzz-crash-encode-N.bin                          # rerun a saved crash
cd fuzz && cargo +nightly fuzz run encode -- -max_total_time=1800                      # libFuzzer (cargo install cargo-fuzz)
cd fuzz && RUSTC_BOOTSTRAP=1 cargo fuzz run --sanitizer none encode -- -max_total_time=600   # same on stable (no nightly needed)
cargo test --profile fuzz --all-features # whole suite with overflow checks + debug assertions (CI runs it)
```

CI: `fuzz.yml` runs every target for 60 s on PRs touching the fuzz code, 30 min weekly and on demand (`workflow_dispatch`, input `seconds`). A finding gets a fix and a case in `tests/fuzz_regress.rs`. `arm-gate.yml` (manual, or a push to `ci/arm-gate`) runs the encoder sweeps, exact and stock, and `dec_sweep.sh` on arm64 runners.

Encoder reference: `tools/enc_ref.c` (libopus, RESTRICTED_LOWDELAY, fullband; options `max=BYTES lsb=BITS`, bitrate `auto|max`) writes the expected `.pkts`; see `docs/ENCODER_PLAN.md`. Public encoder API: `OpusEncoder::new(EncoderConfig)` / `encode_float(pcm, out) -> Result<usize, EncodeError>` mirrors `opus_encode_float` incl. `max_data_bytes` handling (`opus/encoder.rs`); the bins use only that.

`tools/` holds C/Python harnesses (not built by cargo): `refdec.c` (libopus reference decoder over `.pkts`), `cmp.py a.f32 b.f32` (bit-exact/SNR/first-diff report, needs numpy), `snr.c`, `ogg2pkts.py`, `bench_libopus.c`, `bench_ffmpeg.c`, `enc_*.c` (generate test streams), `gen_silk_tables.*`.

Reference decoders: `tools/setup_references.sh` clones libopus (pinned, built as plain C), opus-rs and oxideav-opus into the gitignored `references/`, builds everything into `references/bin` and the `tools/cmp` crate (standalone, own `[workspace]`). `tools/compare.sh file.pkts [reps]` then prints speed and accuracy against libopus. Needs git, cmake, gcc, cargo (and libav dev headers for the FFmpeg timing).

Dev-only code (`fuzzing`, `silk::enc::unit`, and the `dump`, `rawdump`, `andump`, `silkunit`, `fuzzlite`, `encdbg`, `encpkts`, `appbench`, `encbench`, `flacbench` bins plus `tests/fuzz_regress.rs`) is behind the `devtools` cargo feature, off by default and not part of the public API; pass `--features devtools` (or `--all-features`) to build or run it. Without it the modules `analysis`, `celt`, `rangecoder` and `silk` (and `celt::decoder`, `celt::tables`, `rangecoder::dec`, `silk::enc` inside them) are `pub(crate)`.

## Architecture

The source tree follows RFC 6716, one directory per building block (`opus/`, `rangecoder/`, `celt/`, `silk/`, `container/`, `opusenc/`, `arch/`); `docs/LAYOUT.md` has the map.

- `flac/`: minimal FLAC decoder for `oxenc` input (native FLAC up to 32 bit: `i32` fast path up to 24, `i64` path in `wide.rs` above; CRC-checked, no MD5/seek/Ogg FLAC), vendored from libflac-rs-fast; `flac::Decoder` is frame by frame over a slice (`decode` wraps it), `flac::StreamDecoder` the same over a reader; `bin/oxenc.rs` encodes as it reads (`stream_flac_inline`, or `stream_flac` on a second thread with `--decode-thread`) into a `.part` file renamed at the end, and both scale by `2^(1-bits)` like opusenc's `flac.c`. Tests: `tests/flac.rs` (fixtures from C `flac`), `tests/oxenc_flac.rs` (FLAC vs WAV input).
- `container/tags.rs`: opusenc's OpusTags handling behind `oxenc` (FLAC comments/pictures, ReplayGain -> header gain and `R128_TRACK_GAIN`, `METADATA_BLOCK_PICTURE`); `container/mp4.rs` turns the tags into iTunes-style `ilst` items. Tests: `tests/tags.rs`.
- `container/mp4.rs`: Ogg Opus -> MP4 repackaging behind `oxenc`'s MP4 output (flat faststart or fragmented + `sidx`; `elst`/`roll` gapless and pre-roll signalling; strict Ogg checks). Packets are copied, never re-encoded. Tests: `tests/mp4.rs`, and the `ogg_parse` fuzz target.
- `opusenc/writer.rs`: libopusenc port behind `oxenc` (multistream single-stream layer, 2 s analysis look-ahead via `encode_float_ahead`, Ogg packer, LPC drain) with `opusenc/resampler.rs` (speex, quality 5, full sinc table); see `docs/OPUSENC_NOTES.md`.
- `opus/decoder.rs`: public `OpusDecoder` (handles all modes). `decode_packet` -> `opus/packet.rs` splits TOC/frames (codes 0–3) -> `decode_opus_frame()` mirrors libopus `opus_decode_frame()`: mode selection, CELT redundancy frames, SILK/CELT state resets on mode change, hybrid->SILK fade-out. Always outputs 48 kHz interleaved stereo, f32 or (`decode_packet_i24`, same values as `opus_decode24` of 1.6.1, no clamp) int32 (`container/ogg.rs` is a minimal Ogg demuxer).
- CELT path: `rangecoder/dec.rs` (range decoder) -> `celt/decoder.rs` (frame prefix) -> `celt/rate.rs` (bit allocation) -> `celt/bands.rs` (energy, PVQ shape decode, folding, spreading, anti-collapse) with `celt/vq.rs`/`celt/pvq_table.rs` (CWRS) -> `celt/mdct/mod.rs` + `celt/mdct/avx2.rs` (IMDCT, TDAC, comb postfilter) and `celt/deemph.rs` (de-emphasis). `celt/modes.rs`/`celt/tables.rs` are large static tables.
- SILK path: `silk/decoder.rs` (fixed-point port: excitation, LPC synthesis, stereo MS->LR, LBRR parsed and skipped) with `silk/define.rs`, `silk/fixed.rs`, `silk/codebooks.rs`, `silk/nlsf.rs` (shared with the encoder), `silk/resampler.rs` and `silk/tables.rs` (generated by `tools/gen_silk_tables.sh`). Hybrid runs SILK then CELT from band 17 on the same range decoder.

## Decoder/encoder shared code

The CELT encoder (`celt/encoder.rs`, `celt/enc_bands.rs`, `rangecoder/enc.rs`, `analysis/mod.rs`, docs/ENCODER_PLAN.md) mirrors the decoder; anything both sides compute must live in one place so they cannot drift:

- `rangecoder/mod.rs`: range-coder constants and `tell`/`tell_frac`; `celt/energy.rs`: coarse prediction step and fine/finalise offsets; `arch/mathops.rs`: `ilog`, `inner_prod`, bit-exact trig; `celt/tables.rs`: tables, comb-filter gains/periods, `OVERLAP`.
- `celt/bands.rs` owns the band helpers used by both `quant_all_bands` ports (`haar1_slice`, `stereo_merge`, `theta_split`, `split_bits`, `take_pulse_budget`, `fill_band`, `compute_qn`, hadamard (de)interleave); `celt/vq.rs` owns `exp_rotation`, CWRS `pvq_u/v` and `icwrs`, `renormalise_vector`; `celt/mdct/mod.rs`/`celt/mdct/avx2.rs` own the transforms and AVX2 kernels.
- `celt/bands.rs` also owns the one `quant_partition` (generic over the `PartitionCoder` trait: the decoder and encoder `Ctx` supply `theta`, `pulses` and `no_pulses`). `quant_band`, `quant_band_stereo` and `quant_all_bands` stay as two ports on purpose: the encoder also transforms X (and keeps a lowband copy, resynthesises only when asked, runs the theta RDO) where the decoder transforms only the lowband and post-processes X, so one function would be the two bodies joined by `if encoder` branches. Add a new shared helper in `celt/bands.rs`/`celt/vq.rs` rather than a second copy.

## Invariants to preserve

- **Bit-exactness is the contract.** Float SIMD keeps each lane doing the same operations in the same order as the scalar code (no FMA, no reassociation). SILK SIMD is integer-exact. Any optimization that changes output bits is wrong unless it lives behind `set_fast(true)` (decoder; FMA, needs AVX2+FMA; only required to stay >120 dB SNR vs exact mode), or the encoder's `set_stock_x86_kernels(true)` / `set_fast(true)`.
- **Encoder stock x86 mode** (`arch/stock_x86.rs`, off by default): reproduces a *stock* x86-64 libopus (CMake defaults) on an AVX2+FMA CPU, byte for byte, by running that build's float kernels (`celt_inner_prod_sse`, `dual_inner_prod_sse`, `celt_pitch_xcorr_avx2`, `comb_filter_const_sse`, `op_pvq_search_sse2`, `silk_inner_product_FLP_avx2`) instruction for instruction. Selected per thread for the duration of `encode_float_ahead` (`stock_x86::Guard`); call sites use `mathops::celt_inner_prod` / `dual_inner_prod` wherever libopus calls `celt_inner_prod(_norm(_shift))` / `dual_inner_prod`, and serial loops elsewhere. Reference: `references/bin/enc_ref_stock`; check with `tools/enc_sweep.sh <kind> --stock` (plain mode must stay identical to `enc_ref`). The decoder never uses it.
- **Encoder stock arm64 mode** (`arch/stock_arm.rs`, `stock_x86::arm_fma()`, off by default; the same `set_stock_x86_kernels(true)` / `OXOPUS_STOCK=1` on aarch64): reproduces libopus as clang and CMake build it for arm64 by default (`-ffp-contract=on`, NEON intrinsics, no `FLOAT_APPROX`). Not the `configure` build (`FLOAT_APPROX` on; Debian uses it), not Android's fixed-point system libopus, and not the build opus1 matches (`FLOAT_APPROX`, loops not vectorized). Every `a * b + c` clang contracts within one C expression is `mathops::madd(.., fma)` / `mul_add` (the left product fused; a vectorized reduction is unfused with a fused scalar tail, see `fused_from`), and `celt_inner_prod_neon` / `dual_inner_prod_neon` / `celt_pitch_xcorr_float_neon` are ported lane for lane. The 3/4-state SILK quantiser overflows as `silk_NSQ_del_dec_neon` does, which wraps where the C version saturates (`nsq::neon_overflow`; not in the fast preset). Hot functions take a `const F: bool` chosen once per call (`*_f::<F>`) so exact mode keeps its loops; never read `arm_fma()` per sample. Reference `references/bin/enc_ref_arm` (`tools/setup_arm_refs.sh`); check with `enc_sweep.py <kind> --stock-arm` under qemu (`OXOPUS_SWEEP_EMU`) and `arm-bench.yml` on real hardware. To port a new float site, read the clang arm64 object (`objdump -dl`, `fmadd`/`fmsub`/`fmla`) rather than guessing from the C.
- **Encoder fast preset** (`OpusEncoder::set_fast`, `OXOPUS_FAST=1` in `appbench`/`encpkts`, off by default): no kernels of its own. On x86-64 it is stock x86 mode, packet for packet; on aarch64 stock arm64 mode plus the fixed-point SILK analysis with its gain correction, so CELT-only packets are stock arm64's and SILK/hybrid ones match no libopus build. Covered by `tests/encoder.rs` (`fast_preset_is_stock_mode`, `fast_mode_close_to_exact`, `fast_mode_speech_close_to_input`), the robust sweep and the `encode` fuzz target. The experimental kernels it had until 2026-12-22 were no faster than stock mode any more (`docs/HISTORY.md`); do not add fast-only encoder kernels.
- **Fixed-point SILK analysis** (`set_silk_fixed`, `src/silk/enc/fix/`, off by default; `EncState::fix`): a port of libopus `silk/fixed/*`, bit-exact with libopus built `OPUS_FIXED_POINT` at the SILK layer (`tools/enc_sweep.sh silk-fix --ref fix`, `tools/silk_unit.sh --fix`). Everything else (VAD, NSQ, NLSF/LTP/gain quantisation, entropy coding, stereo, resampler, `frame::rate_loop`) is shared with the float path: change shared code once and keep both sweeps green. Integer code wraps where the C does (`wrapping_*`); write indices so they do not underflow under overflow checks (`n + 1 - k`, not `n - k + 1`). The fast preset on aarch64 uses it, with a gain correction that is off in plain fixed mode (`FixState::gain_correction`). NEON kernels in `fix/neon.rs` must equal the C version on every input (libopus's own NEON warped autocorrelation does not for -32768 pairs; ours widens each square).
- **Decisions from bounded sums** (`arch/bound.rs`): where a serial sum is only compared with something, exact mode sums in lanes with an error bound and computes the serial sum only if that does not decide. Use it only where the sum's value goes nowhere else, keep the serial fallback, let NaN/Inf reach it, and test against `bound::without(..)`. Whole functions whose only outputs are integers work the same way: `celt/angle.rs` (quantised split angles), `celt/transient_bounds.rs`, `celt/tf_bounds.rs`, on the four-lane type of `arch/v4.rs`; each module's header derives its bound, so redo the derivation when touching the arithmetic, and keep the test against the port. `silk/enc/nlsf_search.rs` uses a lower bound to drop NLSF survivors early (same choice as the full search). `shape::warped_autocorrelation_bounded` (arm64) does the same where a f64 sum is only rounded to f32: fused arithmetic, and the exact loop if the bound does not settle the rounding.
- Mono CELT frames are synthesized once and copied to channel 1 while `channels_in_sync` holds (from reset until the first stereo CELT frame); any new per-channel state must be covered by that flag. `set_mono_shortcut(false)` restores the two-channel path (used by the mono/stereo switch test).
- SIMD is runtime-detected AVX2 on x86-64 and baseline NEON on aarch64 (`celt/mdct/neon.rs`, `pitch::xcorr_neon`), with scalar fallback (`OXOPUS_NO_SIMD=1`); always keep the scalar path in sync.
- `unsafe` is kept to: `celt/bands.rs` (mirrors libopus buffer aliasing), one f32->complex cast in `celt/mdct/mod.rs`, CWRS table lookups in `celt/vq.rs`, the SIMD modules (`celt/deemph.rs`, `celt/mdct/avx2.rs`, `celt/mdct/neon.rs`, `celt/pitch.rs` kernels, parts of `silk/decoder.rs`), the AVX2/BMI-compiled copy of the FLAC frame decoder in `flac/mod.rs` (`decode_frame_fast_avx2`, same safe body, called only after every enabled feature is detected), the AVX2 wide (`i64`) and AVX2/NEON narrow (`i32`) LPC loops in `flac/lpc.rs` (same samples as their scalar twins), the CLMUL/PMULL CRC-16 in `flac/crc.rs`, the register loops and lane kernels of `silk/enc/nsq.rs`, the AVX2 `silk_inner_product_FLP` in `silk/enc/flp.rs`, the lane sums in `arch/bound.rs`, the four-lane wrapper `arch/v4.rs`, the resampler kernels in `silk/resampler.rs`, the warped autocorrelation in `silk/enc/shape.rs`, the Burg and correlation kernels in `silk/enc/burg_neon.rs`, the NEON warped autocorrelation in `silk/enc/fix/neon.rs`, the PVQ search for short vectors in `celt/pvq_small.rs`, the AVX2 and NEON `gemm_accum` in `analysis/mod.rs`, the NEON Burg step in `silk/enc/fix/lpc.rs` and inner products in `silk/enc/fix/sigproc.rs`, and the SSE inner product in `opusenc/resampler.rs` (same intrinsics as libopusenc's `resample_sse.h`).
- Regression data lives in `tests/data/` (`.opus` and length-prefixed `.pkts`: u32le length + payload). New expected hashes come from libopus output via `tools/refdec.c`, not from this decoder.
- The encoder's per-frame `f32` buffers come from `arch/scratch.rs` (`Buf`, a per-thread pool) with unspecified contents: write before reading (NaN-filled under debug assertions, so `cargo test --profile fuzz` catches a slip).
- Perf notes in `docs/HISTORY.md` record what was tried and was slower (branchless CWRS, parallel-scan recurrences); check before retrying. De-emphasis is no longer a serial floor: `celt/deemph.rs` runs it in checked segments, bit-exact.
