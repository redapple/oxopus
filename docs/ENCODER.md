# Encoder and oxenc

Details of the encoder and of `oxenc`, the `opusenc` work-alike. The overview
and quick start are in the [README](../README.md); speed numbers are in
[BENCHMARKS.md](BENCHMARKS.md); the plan and what was tried in
[ENCODER_PLAN.md](ENCODER_PLAN.md).

## The encoder

A CELT encoder whose packets are **byte-identical** to plain-C float libopus
v1.6.1 (`opus_encode_float`) in this configuration:
`OPUS_APPLICATION_RESTRICTED_LOWDELAY` (CELT only), fullband, two channels
forced for stereo input, 48 kHz f32 input, no FEC/DTX. Covered: mono and
stereo, 2.5/5/10/20 ms, complexity 0-10 (transient and TF analysis,
spreading, two-pass coarse energy, pitch prefilter, tonality analysis with
its MLP, second MDCT, stereo theta RDO), CBR, VBR and constrained VBR,
16-510 kb/s. Plan, per-milestone verification and speed notes:
`docs/ENCODER_PLAN.md`.


`encode_float` follows `opus_encode_float`: the buffer length is `max_data_bytes`,
so a short buffer lowers the bitrate (and below 3 bytes or `3 * frame_rate * 8`
bit/s gives libopus's TOC-only packets), a CBR buffer larger than 1276 bytes
is zero-padded, bitrates are clamped like `OPUS_SET_BITRATE`, and
`lsb_depth` reaches the analysis. Bad input (frame size, channel count,
setting out of range) returns `EncodeError`, never panics. `reset()`,
`final_range()` (equals the decoder's) and `lookahead()` (the Ogg pre-skip)
are available; `set_trace(true)` prints the symbol trace used by `tools/trace_cmp.py`.

`cargo run --release --features devtools --bin encode -- in.f32 out.opus [bitrate] [cx] [cbr|vbr|cvbr] [ch]`
writes a plain Ogg Opus file from raw f32 (RESTRICTED_LOWDELAY, `oxopus::container::ogg::write_opus`).


(The text above describes the first, CELT-only encoder, `OpusEncoder`. Since
then the SILK encoder (`src/silk/enc/`), hybrid frames, the automatic mode,
bandwidth and channel decisions of `opus/layer.rs`, and CELT/SILK switches with
redundancy frames have been added, all byte-identical to libopus; see
[HANDOFF.md](HANDOFF.md) for the current state.)

### Fixed-point SILK analysis (`set_silk_fixed`)

`OpusEncoder::set_silk_fixed(true)` runs SILK's analysis as libopus built with
`OPUS_FIXED_POINT` does (`silk/fixed/*`: pitch search, noise shaping, Burg and
NLSF interpolation, LTP, gain processing) instead of the float analysis. The Opus
top level, CELT and the SILK quantiser are unchanged, so SILK-only and hybrid
frames match that fixed-point build **at the SILK layer**, byte for byte, and
the default output stays float libopus's. Integer code, available on every
target (`src/silk/enc/fix/`; plan, notes and numbers: `docs/FIXED_SILK_PLAN.md`).

- **Why:** speed on arm64, where the integer analysis is faster than the float
  one with exact rounding (NEON warped autocorrelation, integer Burg and pitch
  search): about 9-10% less encoding time on speech with exact output. On x86
  the AVX2 float kernels are faster, so it is slower there.
- **Reference:** `tools/silk_ref.c` (`silk_Encode` alone, on int16 input) over
  the plain-C fixed build; `tools/enc_sweep.sh silk-fix --ref fix` compares
  5760 configs (mono/stereo, 8/12/16 kHz, 10-60 ms, 6-40 kb/s, c0-c10,
  CBR/VBR), `tools/silk_unit.sh --fix` each function.
- **Timing:** the setting is read when SILK's state is created: before the first
  SILK frame, after `reset()`, or at a switch from CELT to SILK.
- **The fast preset** (`set_fast(true)`: stock mode, see `CLAUDE.md`) adds it on aarch64, with a gain correction
  no libopus build has (from opus1): a subframe next to near digital silence
  takes the gain of the unscaled signal's residual energy when the fixed-point
  energy gives more than twice that.
- `OXOPUS_SILK_FIXED=1` turns it on in `appbench`, `encpkts` and `silkunit encode`.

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
(`src/opusenc/writer.rs`, `src/opusenc/resampler.rs`; details in `docs/OPUSENC_NOTES.md`).

`tools/opusenc_sweep.sh full` encodes every SQAM item (44.1 kHz original and a
48 kHz version, stereo and mono) at 32/64/96/128/192 kb/s × VBR/CVBR/hard CBR ×
complexity 0/5/10 with both tools and compares every page but OpusTags: 1,800
files, 0 differences. Where libopus picks SILK or hybrid frames (speech, or
Strauss at 32 kb/s c10) oxenc stops with exit code 3; the SILK/hybrid encoder is
Phase 8 (`docs/MODE_REPORT.md`). `opusdec`, FFmpeg (native and libopus) and
oxopus decode the files.


`tests/encoder.rs` checks packets against libopus fixtures in `tests/data/`
(`enc_*.pkts`, made with `tools/enc_ref.c`).
