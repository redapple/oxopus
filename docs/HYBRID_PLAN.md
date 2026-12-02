# Plan: hybrid, stereo SILK and mode transitions

Status (2026-12-02): steps 1-4 done. Mono and stereo hybrid, stereo SILK and
mode switches with redundancy are bit-exact (see README). Open: PLC/CNG
(step 5), switches without redundancy (need PLC), resampler speed.

Original plan below.

 Goal is the same as for CELT and SILK-only:
**bit-exact with plain-C libopus**, checked against `refdec_ref`, with small
regression streams under `tests/data/`.

Target content: speech with music (e.g. a BBC Radio 6 Music podcast, 60 min,
44.1 kHz stereo MP3 re-encoded to Opus at about 24-40 kbps, where libopus picks
hybrid with SWB/FB bandwidth).

Where this plan states libopus behaviour from memory, confirm it against
`src/opus_decoder.c` before relying on it.

## 0. What exists

- CELT: full decoder, mono and stereo, 2.5-20 ms, bit-exact.
- SILK: mono only, NB/MB/WB, 10-60 ms, LBRR skipped, CELT redundancy frames
  around bandwidth switches. No PLC.
- `decode_packet` rejects stereo SILK and any CELT <-> SILK mode switch.

## 1. Test infrastructure first (about half a day)

1. Extend `tools/enc_silk.c` (or add `tools/enc_hybrid.c`) with
   `OPUS_SET_FORCE_MODE(MODE_HYBRID)`, forced bandwidth SWB/FB, mono and
   stereo, 10/20 ms, bitrates 16-64k.
2. Generate a matrix like the SILK one (sources x bandwidth x bitrate x frame
   size x channels, plus FEC) and a re-encode of the BBC file (about 1 min and
   the full hour for benchmarks only; commit only short clips).
3. Add `auto` mode streams (no forced mode) so that real mode switching
   (CELT <-> SILK <-> hybrid) is covered.
4. Extend `decode --raw` and the reference harness so both sides write the same
   float stream; keep `check_pkts` as the regression entry point.

## 2. Mono hybrid

Hybrid = SILK (WB, 16 kHz internal) for 0-8 kHz plus CELT for bands 17+.

1. **CELT start band.** `OpusDecoder::decode_frame` currently assumes start 0.
   Thread `start` through: band energy decode (coarse/fine, intra prediction
   from `start`), allocation, tf_select, spreading, PVQ, anti-collapse,
   denormalise. Bands below `start` are zero and their old-energy state is left
   alone. The postfilter flag is only read when `start == 0`. Check each of
   these in `celt_decoder.c` / `bands.c` / `rate.c`.
2. **End band.** SWB -> 19, FB -> 21 (CELT-only keeps 21; the NB/MB/WB values
   17/17/13 stay for redundancy frames).
3. **Shared range decoder.** SILK reads from the packet's range decoder first;
   CELT then continues on the same decoder over the remaining bits. This needs a
   `SilkDecoder` entry point that takes an existing `RangeDecoder` instead of
   building one, and a CELT entry that accepts one. Mono SILK-only code already
   parses everything from a single `rd`, so this is mainly an API split.
4. **Redundancy signalling in hybrid.** For hybrid, libopus reads a
   redundancy flag (`ec_dec_bit_logp(12)`) when
   `tell + 17 + 20 <= 8*len`, then `celt_to_silk` (`logp 1`), then the redundancy
   size (`ec_dec_uint(256) + 2`). SILK-only uses the implicit-size form we
   already have. The last `redundancy_bytes` are removed from the CELT payload
   length before CELT decoding.
5. **Mixing.** SILK output is resampled to 48 kHz exactly as now. CELT output
   is accumulated into the same buffer (libopus' `accum` path). Confirm
   rounding order against the float build we compare with.
6. **Frame sizes.** Hybrid allows only 10 and 20 ms. Reject 2.5/5 ms hybrid
   (not valid) and 40/60 ms (not valid for hybrid).
7. **State.** Hybrid must keep the CELT decoder's overlap/energy state across
   consecutive hybrid frames, and SILK state likewise. Define what is reset on
   a CELT <-> hybrid switch (see section 4).

Exit criteria: mono hybrid matrix bit-exact, `cargo test` green.

## 3. Stereo SILK, then stereo hybrid

Stereo SILK first (it is required by stereo hybrid and by stereo speech
anyway):

1. `silk_stereo_decode_pred` and `silk_stereo_decode_mid_only`: predictor
   indices, side-channel `only_mid` flag.
2. Two channel states, each with its own `SilkDecoder`-style state; side
   channel decoded only when not mid-only, otherwise zeros (with the state
   handling libopus uses when side is skipped).
3. `silk_stereo_MS_to_LR`: 2-sample delay buffers, predictor interpolation over
   `STEREO_INTERP_LEN_MS` (8 ms), same integer arithmetic as the C code.
4. Per-channel resamplers; mono-to-stereo upmix of the mid channel when
   `only_mid`.
5. LBRR for stereo (parse and skip, like mono), including the second channel's
   LBRR flags.

Then stereo hybrid: SILK stereo + CELT stereo (intensity/dual stereo from
start band 17) sharing the range decoder.

Exit criteria: stereo SILK matrix, stereo hybrid matrix and the BBC re-encode
bit-exact.

## 4. Mode transitions (CELT <-> SILK <-> hybrid)

This is what real encoded music/speech streams in `auto` mode exercise.

1. Track `prev_mode`, `prev_redundancy`, `prev_bandwidth` in the top-level
   decoder (partly present already).
2. When switching into CELT-only from SILK/hybrid, libopus resets the CELT
   state; when switching out of CELT-only, SILK is reset (and CELT as needed).
3. Transition smoothing: when `prev_mode != mode` and the frame is >= 5 ms and
   there is no usable redundancy, libopus decodes a 5 ms CELT frame of
   "transition" audio and cross-fades. Implement `smooth_fade` over
   `overlap` samples, reusing `apply_redundancy`.
4. Redundancy at CELT <-> SILK/hybrid switches with `celt_to_silk` both
   values, as already done for SILK bandwidth switches.
5. 2.5/5 ms CELT frames inside a mixed stream.

Exit criteria: `auto` matrix streams bit-exact end to end, including the BBC
clip.

## 5. PLC / CNG (separate, optional)

Currently frames of 1 byte or less give silence where libopus conceals. For a
bit-exact decoder this matters for lossy transports and DTX, not for file
decoding. If wanted: SILK PLC (`silk_PLC`), CNG, and CELT PLC (pitch-based and
noise-based). This is a larger separate item.

## 6. Performance

After correctness:

- Re-profile hybrid streams; expect the CELT path (already tuned) to dominate
  for FB.
- SILK is currently 2-10% ahead of libopus C; keep it that way. Candidates: AVX2
  for the LPC synthesis dot products with the newest tap handled separately,
  cheaper `decode_pulses`/shell decoding.
- Benchmark on the BBC hour re-encoded as hybrid vs libopus (C and SIMD) and
  FFmpeg; update the README table.

## 7. Order of work and rough size

| Step | Size |
|---|---|
| 1. Test streams and harness | 0.5 day |
| 2. Mono hybrid (CELT start band, shared range decoder, redundancy flag) | 1-2 days |
| 3. Stereo SILK, then stereo hybrid | 2-3 days |
| 4. Mode transitions | 1-2 days |
| 5. PLC/CNG (optional) | 2+ days |
| 6. Perf and README | 1 day |

Each step lands as its own commit with its regression stream, and stays
bit-exact before moving on.
