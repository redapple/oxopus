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
3. Stereo: stereo_analysis (M/S vs L/R), intensity, dual stereo.
4. Complexity 4 (two-pass coarse energy, intra decision), then VBR / CVBR.
5. Pitch prefilter (complexity >= 5), then tonality analysis (>= 7) for the
   default complexity 9-10 path. This is the large part.
6. SIMD (AVX2) for the proven hot spots only after the scalar path is exact.

Profile libopus (callgrind) before milestone 6 to confirm the hot spots:
expected PVQ search, pitch cross-correlation, forward MDCT/FFT.
