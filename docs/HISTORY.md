# History and design notes

The long version of how oxopus got where it is: the early milestones, what
the SIMD work does and what was tried and did not pay off, and the SILK and
hybrid verification record. Planning documents: [PLAN.md](PLAN.md),
[ENCODER_PLAN.md](ENCODER_PLAN.md), [HYBRID_PLAN.md](HYBRID_PLAN.md),
[OPUSENC_NOTES.md](OPUSENC_NOTES.md), [MODE_REPORT.md](MODE_REPORT.md); current
state for a fresh session: [HANDOFF.md](HANDOFF.md). Numbers are in
[BENCHMARKS.md](BENCHMARKS.md).

## Early milestones (decoder)

- [x] Milestone 1: Ogg demux, packet framing, range decoder, CELT frame prefix
      (silence, postfilter, transient, intra, coarse energy, tf_res, spread).
      Symbol-for-symbol identical to libopus on 4 music tracks at 64/128 kbps
      and on 28k random CELT payloads.
- [x] Milestone 2: full scalar CELT decode. **Bit-exact** with libopus built as
      pure C (`-DOPUS_DISABLE_INTRINSICS=ON`, no `FLOAT_APPROX`) on real music
      (64–510 kbps, 2.5–60 ms frames, NB/WB/SWB/FB, mono and stereo, packet
      codes 0–3) and on 24k random packets. The scalar code keeps `unsafe` to `celt/bands.rs`
      (which keeps libopus's buffer aliasing on purpose), one f32-to-complex
      slice cast in `celt/mdct/mod.rs` and the CWRS table lookups in `celt/vq.rs`; the
      AVX2 modules (`celt/mdct/avx2.rs`, parts of `silk/decoder.rs`) are `unsafe` throughout.
- [x] Milestone 3: AVX2 (runtime-detected, still bit-exact): 1.3× faster than
      libopus pure C, slightly faster than libopus with the redapple AVX2
      series, ~5% behind FFmpeg's decoder.


## SIMD, fast mode and what was tried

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

## SILK and hybrid

`src/silk/decoder.rs` is a bit-exact port of the libopus SILK decoder (fixed-point, so
exactness is straightforward): NB/MB/WB, 10/20/40/60 ms, mono and stereo
(predictor decoding, mid-only frames, MS->LR), LBRR parsed and skipped, and the
same 48 kHz resampler as libopus. Hybrid frames run SILK and then CELT from
band 17 on the same range decoder (`special_hybrid_folding`, accumulate
de-emphasis). `decode_opus_frame()` in `src/opus/decoder.rs` follows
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


## ARM encoder, round 8 (tried and slower)

- `argmax_neon` with `vrecpeq_f32` + two `vrecpsq_f32` steps instead of `vdivq_f32` (guard widened to
  2^-19). The perf line table put 26% of the `quant_partition`/`compute_theta` cycles on the divide, but
  on Neoverse-N2 the result was slower (music 128k B/A 1.018, 64k 1.011, packets identical): the
  samples sit on the divide because it heads the reduction chain, not because its throughput limits.
  A profile line is where the core waits, not what it waits for; try shortening the chain per pulse
  (fewer reductions, two pulses per scan) before touching the divide again.

- NSQ `copy_lane` as one `TBL` per row on aarch64 (whole-row load/store instead of 4-byte scalar copies; packets identical): speech 24k/12k 0.999/0.999, music 1.001/1.001. No gain: the 19.5% of NSQ cycles attributed to `copy_lane` is not a store-forwarding stall (likely skid from the preceding per-state loop or the data-dependent branch). Kept anyway (it makes the shorter copy after the column-table change cheap).

- NSQ lanes, branch-free survivor replacement (always `copy_lane`, lane 0 onto itself when nothing is replaced; every replaced value through a select), aarch64: speech 24k/12k 1.023/1.029 (slower), music 1.000/0.998, packets identical. The copy of ~40 rows every sample costs more than the mispredicted branch it removes. opus1 can afford it because it copies only 16 `s_lpc` rows and a 40-byte column row (its shaping state moves by a `source[k]` index); to retry, first give `s_ar2` the same indirection.
- NSQ `s_ar2` by lane index (aarch64: pending byte permutation `ar_idx`, applied by the next `warped_ar` through `TBL` on each old row, every row loaded once; `copy_lane` then moves only 16 `s_lpc` rows and a column row; packets identical): speech 24k/12k 1.004/1.001, music 0.999/1.000. Neutral: the 24 `TBL`s per sample cost what the copy saved. With the branch-free always-copy on top: speech 1.016/1.020 (still slower; the always-copy loses even when it copies only 16 rows plus a column row). Neither kept; the branches on `replace` are cheap on this core. Remaining NSQ time is in the per-sample arithmetic (`quantizer_lanes` self, `per_state_neon`, `warped_ar_neon`), not in the survivor bookkeeping.
- NSQ warped shaping filter with the taps held in registers (aarch64, PR #145; `coef_vectors` packs one `<< 15` `i32` per tap, `warped_ar_neon_fixed::<16|20|24>` is fully unrolled, six coefficient registers loaded once and multiplied by lane with `vqdmulhq_laneq_s32` as opus1's `shaping_filter_rows` does, even and odd tap sums kept apart; packets identical on CI and arm-bench). Neoverse-V3 runner, 7 rounds: speech 24k/12k B/A 1.002/1.001, music 1.000/0.999, decode 0.999-1.000. `perf stat`: speech instructions -1.5% / -1.8% (11.684G to 11.504G, 10.073G to 9.891G), cycles +0.15% / +0.08%. The per-tap chain `sub`, `SQDMULH`, `add` is latency-bound on a wide out-of-order core, so the instructions it saves were already free; opus1 has the same chain. After the change the filter is at parity with opus1 (about 2.1k instructions against 2.0k, about 820 cycles against 695 in the speech 24k profile), so it was never the NSQ gap. What is left of the 21% NSQ gap (4,275 cycles against 3,525 on the same run) is the per-sample state update: `quantizer_lanes` 1,216 + `per_state_neon` 994 + a scalar `per_state` 406 (2,150 instructions on an aarch64 build; not yet explained) against about 900 for opus1's `quantize_sample_neon` + `select_survivors`; `copy_lane_neon` (about 150) is already far below opus1's `copy_history` (936). `cpu.rs:28 neon` is still 70 cycles (1.6% of NSQ) inside the sample loop. Not merged. A narrower core (phone) might gain from the lower instruction count; only an `android-bench` run could say. Note the arm-bench runner moved from Neoverse-N2 to V3 between runs, so absolute cycle counts from earlier entries do not compare.
- Forward MDCT fold on NEON (aarch64, PR #144; the window/shuffle/fold stage at the top of `mdct_forward_n` split into `fold_head`/`fold_mid`/`fold_tail` over an iteration range, NEON versions in `imdct_neon.rs` with `vld2q`/`vst2q` for the stride-2 streams and a lane reverse for the descending ones, separate multiply and add in exact mode, fused in stock-arm mode; `mdct_fold_matches_scalar` bit-compares all four sizes; packets identical on CI and arm-bench). arm-bench, 7 rounds: encode B/A music 128k/64k 1.001/1.000, speech 24k/12k 1.000/0.996, decode 1.000. No gain, as the round 8 step 3 entry above predicted (the fold is about 1.1% of the encode, so even halving it stays under the bar). Not merged. The only new fact: the other rotate and FFT stages already have NEON, so what is left of the 247 against 212 cycles `mdct_forward` gap is not a missing kernel.
- Decoder resampler `up2_block` on NEON (aarch64, PR #142; `silk/resampler.rs`, with `up2_block_matches_scalar`; output identical on CI). arm-bench decode was slower on the speech streams: speech 24k B/A 1.037, speech 12k 1.072. The cause was not investigated. Not merged. Check the compiled scalar loop before retrying a hand-written kernel there.
- Forward MDCT on ARM (round 8 step 3), measured, not changed: `mdct_forward` is 3.0% of encode cycles (4.2% of instructions) on music 128k exact, 3.8% / 5.1% in stock; `mdct_fwd_pre_rotate` is 36% of it and `mdct_fwd_post_rotate` 20%, so the fold is about 1.1% of the encode. Even halving it stays below the 0.5%-per-PR bar after noise, so it was skipped. (opus1's `clt_mdct_forward` is inlined and has no symbol for the inline-aware split.)
- `remove_doubling` (exact, ARM): stopping the `yy_lookup` running sum at the largest index read (`t0` and
  the candidates' periods) and walking its two windows as reversed slices (no index arithmetic or bounds
  checks) cut instructions 0.5% but wall time only 0.1-0.2% (music 128k/64k B/A 0.999/0.998, speech
  0.995/0.996, packets identical). The loop is bound by its two-add serial chain, so fewer instructions do not
  shorten it; `dots8_neon` is bound by its 4x4 transposes (16 of 32 vector ops per block of 4 samples).
  `run_prefilter` is 5% of music encode, 63% of it `remove_doubling`: not worth more rounds.
- `op_pvq_search_impl_f`: `y[best_id] += 2.0` as a read-modify-write of the aligned 4-lane block (so the next
  pulse's scan load could forward from it instead of waiting on a 4-byte store). No change on Neoverse-N2
  (music 128k B/A 1.002, 64k 1.001, packets identical) and none on x86, so the store forwarding stall
  was not what the loop head waits for; the per-pulse latency is the scan-to-index reduction, which the
  `argmax_neon` tail rewrite already shortened.

## x86 experiments (2026-12-13, shared Xeon VM)

- AVX2 IMDCT pre-rotation with plain loads and permutes instead of `vpgatherdps` (stride 1):
  the function 19-29% faster, whole decode about 0.5%, bits identical. Not merged.
- AVX2 `lpc_analysis_filter` in the SILK decoder (#120, merged): decode 12k -3.8%, 16k -3.1%,
  32k -2.4%.
- Forward MDCT fold, still scalar: 1.0% of encode instructions on music 128k/64k, 0.6% on
  speech 32k. Not vectorised (under 2%, and it would need a new kernel and `unsafe`). Same
  conclusion as on ARM above.
- PGO (`-Cprofile-generate`, then `-Cprofile-use`), packets identical. Decode, trained on
  `tests/data`: music 128k/64k -2.1/-2.0%, speech 32k/12k -2.3/-2.7%. Encode, trained on other
  corpus clips (speech clips overlap a little with the timed file), best of 20: speech 32k/12k
  -4.3/-4.8%, music 128k/64k +0.9/+1.9% (instructions +1.8/+3.9%). Not adopted.
- `tools/opusenc_sweep.sh full` on the #120 branch: 4176 configs, 0 failures (`opusenc` built
  from the Xiph GitHub tags, as `downloads.xiph.org` was not reachable).

## x86 resampler: several outputs at once (2026-12-13, tried, not kept)

The NEON trick of #118 (four inner products side by side, same lane order) on x86-64, for
44.1 -> 48 kHz input to `oxenc`. 8 CD-rate tracks, 128 kbps, `.opus` files byte-identical.

- Four-wide SSE: resampler alone 34.1 -> 33.7 ms per 30 s of audio; whole encode -2%.
- AVX2, two outputs per ymm register: resampler alone -9%; whole encode -1%.
- Per-file times ranged from about 5% faster to 2% slower, so the whole-encode gains are within
  noise. Not worth a new `unsafe` kernel.
- The resampler is 20-23% of instructions on such input but only about 10% of run time (estimated
  from the two timings above). The single product already runs much faster than a strictly serial
  chain of adds would, probably because the CPU overlaps consecutive outputs.
- For many files, running encodes in parallel is the gain: 2 at once on 2 cores, 1.97x
  (`--decode-thread` alone 1.19x, and nothing more on top of 2 at once).

## FLAC decoder (2026-12-15/16)

Removed on 2026-12-30 in favour of `rusty_flac` (about 1.7x its speed, BENCHMARKS.md "FLAC
decoding"). It was on a par with libFLAC, not ahead of it as compared with `flac -d` then. The notes
below are about that decoder.

Why it is faster, measured afterwards (perf, one 16-bit and one 24-bit file, x86-64): Rice decoding
and LPC restore each take about 0.6x the cycles, and each gives about half of the gain.

- Rice (the note below calling our loop "at that floor" was wrong): the bit buffer stays in registers
  across refills, a fixed number of codes per refill keeps the branches predictable, one shift pair
  extracts a code, and the zigzag step is a separate vectorised pass.
- LPC: the older taps go into pending sums (32-bit) or one 128-bit multiply per sample (wide), with no
  store and reload per block of 4 samples as ours had. Which of these matters was not isolated.
- Not the cause: choosing 32-bit arithmetic from the coefficient sum instead of libFLAC's precision
  bound. Patched into our decoder it moved 16-bit subframes from 55% to 80% on the 32-bit loop for
  about 1% speed, and on the 24-bit files neither rule picks it.

What worked is in `docs/BENCHMARKS.md` (wide `i64` and narrow `i32` LPC vectorised across blocks of
4 samples, Rice symbols decoded from one loaded 57-bit window). Decode of a 9.5 min 16-bit track,
one pinned core, best of 8: 0.66 s -> 0.40 s (wide LPC) -> 0.30 s (Rice window); files on the
32-bit path gain another 30-40% from the narrow loop. What did not:

- **Zero-fill of the output buffer** (about 5% of instructions, a memset per frame): writing the
  interleaved samples into `spare_capacity_mut()` and `set_len` instead was slower, 0.302 -> 0.313 s.
- **Per-sample AVX2 dot product** (vectorise the taps of one sample, newest 8 samples in a
  register): only 5% (0.66 -> 0.51 s with the first wide version). The recurrence, not the multiplies,
  is the cost; vectorising across samples (lag >= 4 taps for a whole block at once) is what paid.
- **Rice lookup table** (12 index bits, one table per parameter 0-9, 4 KB-8 KB each, miss falls back
  to `lzcnt`): 15% fewer instructions but 7% slower on every file (4 files, 2 runs each). The decode
  is bound by the dependency chain through the bit window, not by instruction count: `lzcnt` ->
  add -> shift is about 5 cycles per symbol, a table lookup puts a load in that chain (about 8).
  The unary/`lzcnt` decoder is at that floor; do not retry tables unless the chain changes.
- **Interleaving Rice decoding and prediction** (the two chains are independent, so decode a chunk
  of residuals, then restore the previous chunk in the same loop; resumable LPC state, chunked
  residual driver): 4.5% faster over 9 files (6-8% on files whose frames take the 32-bit path, 0% on
  the rest; chunk 16 beat 8, 12, 24, 32 and 64; lagging one chunk beat not lagging), checksums equal.
  Not adopted: a resumable state machine for each LPC variant and more `unsafe` for a few percent. The
  wide path was not done. If decode becomes the bottleneck again this is the next step.
- Where the time goes now (cello file, callgrind): Rice decoding about 44% of instructions,
  narrow LPC about 35%, output zero-fill about 6%, CRC about 3%. Prediction is 40-45% of the time
  (`So What` 0.323 s, 0.175 s with the prediction step skipped).

## ARM speech encoder, NSQ round 10 (2026-12-21, Neoverse-N2 arm-bench)

Speech 24k, exact SILK and fixed SILK (`OXOPUS_SILK_FIXED=1`) against opus1; `perf record` with
inline-aware breakdown (`tools/perf_inline.py`). Packets identical on every step (enc_sweep quick and
silk-fix sweeps under qemu-aarch64).

- Kept, `quantizer_lanes_neon::<20|24>` (the shaping orders with 3 or 4 states): the 24 `s_ar2` rows
  stay in registers for the subframe; the survivor copy permutes them with one `TBL` each. Speech
  instructions -2.8% (11.26G to 10.95G), cycles -0.9%.
- Kept, branch-free survivor choice in `decide_neon` (source lane via `select_unpredictable`, an
  identity entry in the lane tables), no `% 40` on the delay-line slots, the NEON short prediction and
  lane copy called directly (no `OnceLock` read per sample). Only the 16-row `s_lpc` copy keeps its
  branch: copying it every sample took 13% of the NSQ cycles; under the branch, about 4% fewer NSQ
  instructions and B/A 0.996.
- Kept, `gain_fade` (opus encoder): read the kernel mode once and split the overlap from the flat part.
  It was 1.4% of speech-24k cycles (186 samples against 27 for opus1), now 19.
- Tried, not kept: opus1's speculative first taps (the first 8 shaping taps for both candidates of
  every state, taken once the choice is known, so they overlap with the decision). Same cycles, 12%
  more NSQ instructions: the per-sample work is not bound by the chain plus decision latency here.
- Where it stands (speech 24k, fixed SILK, cycles samples): NSQ 4.1k against opus1 3.6k (1.13x, was
  1.27x); NLSF encode about 1.08k against 0.78k (`del_dec_quant_group`, `prune_step`, `prune`: the
  next target); whole encoder B_silkfix/opus1 about 1.16-1.18 (was 1.23). Runner noise between runs is
  several percent, so compare ratios within one run.
- NLSF (round 10, follow-up): the delayed-decision search on packed `i64` keys (value, place, index,
  output), with the survivor selection as two-lowest / two-highest of four keys and at most two
  whole-word path moves (opus1's approach; the old grouped search stays as the fallback for
  overflowed, negative values). Speech 24k arm64: `process_nlsfs` instructions -17% (3.74k to 3.11k
  samples), cycles -6% (1.08k to 1.02k), whole encoder within noise (B/A 1.002). x86 callgrind:
  -15% instructions in `process_nlsfs`. The search itself is now at opus1's instruction count
  (about 2.18k against 2.09k); the profile pattern 'nlsf_encode' leaves opus1's separate `nlsf_vq`
  and `div32_varq_batch` out, so compare all NLSF symbols: about 1.47k cycles (with `a2nlsf`,
  `nlsf2a`, inverse prediction gain) against about 1.30k for opus1.

## ARM speech encoder, NSQ round 11 (2026-12-21, Neoverse-N2 arm-bench)

`tools/perf_asm.py` (per-instruction samples of one function from `perf script`; arm-bench prints the
NSQ sample loop) showed 13% of the NSQ cycles on the first load after the winner's lane index
reached a general register (`SMINV`, `ADDV`, `FMOV`, `RBIT`/`CLZ`, bounds check), and about 6% on
the mispredicted branch of the conditional `s_lpc` copy.

- Kept, `decide_vec`: the survivor choice stays in NEON registers. Broadcast min, max and sum use
  pairwise ops, the first lane of a mask is isolated with `EXT` shifts, and both `TBL`
  permutations are built from the masks, with no table load. Lane indices reach GPRs only for the
  delay-line bookkeeping and the outputs. The `s_lpc` rows take the pending permutation when the
  next sample's prediction loads them (written back), so the 16-row copy and its branch are gone.
  Speech B/A 0.977-0.988, NSQ 4.13k to 3.88k cycle samples. Mind the outputs: with a delay of
  `DECISION_DELAY` (8 kHz, unvoiced) the oldest slot is this sample's slot, so the outputs must
  read it before the stores (a first version got that wrong; only the 8/12 kHz SILK sweeps showed
  it, the quick encoder sweep did not).
- Tried, reverted: slot-major delay-line columns permuted in place (10 `TBL`) plus `seed_init`
  by `TBL`, to remove the 40-byte column store at an address known only at the end of the
  decision. The stall moved to the next instruction that uses the winner's lane in a GPR (the
  output reads), and the NSQ was not faster (4.02k). What is left is the vector-to-GPR latency of
  the winner index before the delayed outputs; moving the outputs one sample later conflicts with
  the LTP prediction, which can read the `s_ltp_q15` value written by the previous sample when
  the delay is `lag - 3`.

## ARM speech encoder, fixed SILK Burg (2026-12-21, Neoverse-N2)

- Kept, NEON `burg_modified` update step (both the `rshifts > -2` and the low-level branch): four
  elements `k` per vector, subframes one after the other, each product as the scalar
  `silk_SMLAWB` / 32-bit product / `silk_SMLAWW`; only the order of the wrapping sums changes.
  Each subframe sits between zeros, so blocks past either end add nothing (no masks). Plus NEON
  `inner_prod16` (`SMULL`, `SADALP` into 64-bit lanes) and `inner_prod_aligned` (`SMLAL`, wrapping
  in 32 bits). Burg kernel 3532 to 2147 ns per call (libopus C 3185); in the speech-24k profile
  533 to 350 cycle samples, at opus1's 354. B_silkfix/B 0.912 to 0.903.
- The first NEON step alone (`rshifts > -2` only) left the encoder profile unchanged: speech has
  enough quiet frames that the low-level branch mattered as much.

## Decoder: de-emphasis in segments, ARM LPC synthesis (2026-12-22)

- Kept, `celt/deemph.rs` (SSE2 and NEON): the de-emphasis IIR as eight filters at once, four
  segments per channel (eight of one while mono is synthesised once), each but the first started
  160 samples early and checked bit for bit against its neighbour, recomputed serially if it
  differs. Exact, so the serial chain is no longer a floor in exact mode. The technique is
  opus1's. x86 (local) 2-3% on stereo CELT.
- Kept, `lpc_synth_neon`: one `SQDMULH` per four taps (by `a << 15`) instead of two widening
  multiplies and two narrows, and the history in vector registers instead of reloaded from
  memory.
- arm64 decode, both together (Neoverse-N2, run 51008448396, main -> branch): music_128k 44.2 ->
  43.2 ms, music_64k 34.0 -> 33.0, speech_24k 48.7 -> 48.2, speech_12k 23.9 -> 23.5. Against
  opus1: 1.035, 1.061, 1.008, 1.059 (before: 1.060, 1.094, 1.020, 1.082).

## Review round: SILK decoder, encoder set-up costs, streaming tools (2026-12-22, x86-64)

Shared Sapphire Rapids VM (2.3 GHz Xeon), best of 20-60 interleaved runs, all outputs identical.
arm64 (Neoverse-N2, `arm-bench` run 51140053912, main -> branch): decode speech 24k 48.2 -> 42.6 ms (0.882),
12k 23.4 -> 21.8 (0.929), so both are now ahead of opus1 (0.890, 0.983); music 0.996/0.995. Encode only
0.991-0.997: the autocorrelation set-up that paid on x86 does not there.

- Kept, SILK/hybrid decoder: hybrid (accumulating) de-emphasis in checked segments; LTP, history scaling and
  mid/side prediction in blocks of 8 (`kernels` in `silk/decoder.rs`; the shortest lag is 16); AVX2 LPC
  synthesis with the history in registers and the saturations as never-taken branches; 16 -> 48 kHz FIR one
  table row at a time (only rows 0, 8, 4 occur). Decode speech 12k -10 to -13%, 24k -16%, hybrid stereo -14%.
- Kept, SILK encoder: the anti-diagonal warped autocorrelation zero-filled 15 KB and built its input table lane
  by lane, four times a frame. Speech and hybrid encode about -8%.
- Kept, per-frame buffers from a per-thread pool: 30 -> 9 allocations and 89 -> 5 KB per music frame, time
  about -0.5 to -1% on music.
- Kept, `f32_to_i24` without libm: the 24-bit output costs 6-7% over f32 instead of 21-34% (64k, speech).
- Kept, `oxenc` and `decode` stream: peak RSS 72-74 -> 13.5 MB and 56-127 -> 13.4 MB on a 133 s track, now
  independent of the length; `decode` 20% (f32) and 38% (`--wav24`) less CPU.
- Kept, x86 decoder fast mode takes the segmented de-emphasis: 1.6% faster than exact mode; with its own fused
  recurrence it had become level with it.
- Tried, slower: the stride-1 spreading rotation solved four elements at a time and accepted only if one more
  step of the recurrence changes no bit (exact by induction). Bit-exact, but CELT decode +3.5 to +5% from 16
  elements up, +1.6 to +2.4% from 32, level from 64: the serial chains of successive bands already overlap.
- Tried, no gain: IMDCT pre-rotation without gathers (again), `target-cpu=x86-64-v3`, `panic=abort`, a 4x larger
  look-ahead buffer in `opusenc/writer.rs`.
- Measured, not done: `transient_analysis` (3.9 us) and the analysis 2:1 downsampler (1.9 us) of a 107 us
  stereo frame. Checked segments fit only the high-pass, the backward mask and the allpass chains; the
  sums and the 0.9375 forward mask stay serial. Estimated 0.5-0.6% each.

## Encoder: decisions from bounded sums (2026-12-22, Neoverse-N2 and x86-64)

Exact mode has to reproduce libopus's serial sums, but several of them are only compared with something. Those
are now summed in SIMD lanes with a bound on the distance to the serial sum (`arch/bound.rs`); the serial sum is
computed only when the bound does not settle the comparison. Packets are unchanged.

`arm-bench` 51171049790 (after / before, 9 rounds): music 128k 0.960, 64k 0.949, speech 24k 0.988, 12k 0.992.
Against opus1, exact mode went from 1.23 / 1.27 to 1.18 / 1.21 on music and is at 1.26 on speech (opus1 runs the
fixed-point SILK analysis). Stock arm64 mode: 1.134 / 1.160 -> 1.112 / 1.131 on music. x86-64 (noisy VM): music about -3 to -5%.

- Kept: prefilter cancel (|x| sums), pitch-doubling candidates (last one to pass, from the end), coarse pitch
  search (fused kernel ranks 244 lags, serial sums only for the blocks holding a candidate), theta RDO
  comparison, peak energy, the 1e9 input check on aarch64. The whole-frame ones also run in the stock and fast
  modes on aarch64 (`enabled_long`), whose inner products use a single chain of four lanes.
- Kept: stock arm64 `dc_reject` two samples a turn. `fmla` overwrites the addend and the state is a factor, so
  one step a turn put a register copy on the recurrence.
- Tried first, slower on ARM (+0.8%): the same sums as `[f32; 16]` accumulator arrays for LLVM to vectorise. It
  left them scalar on both architectures. The kernels are explicit vectors since; check the assembly of such loops.
- Tried, not kept: split and stereo angles (`split_itheta`, `stereo_itheta`) from bounded energies, serial when the
  Q14 result could differ. Exact, but only -0.3 to -0.5% on music and nothing on speech.
- Left: opus1's coarse correlation shares each `y` load between accumulators (skewed lags), about 1% of a frame.

## Encoder fast mode: kernels removed, now a preset (2026-12-22)

The experimental fast mode (PLAN.md, 2026-12-05: FMA and blocked recurrence scans on the rotation, transient
analysis and 2:1 downsampler, eight-lane NEON sums, FMA Burg and warped autocorrelation on x86) was 4-6% faster than
stock mode when written. Stock mode has caught up, and unlike fast mode it has a reference. `set_fast(true)` is now
stock mode, plus the fixed-point SILK analysis with its gain correction on aarch64. About 900 lines went.

Encode, ms, old fast mode -> preset. Neoverse-N2, `arm-bench` 51171049790 -> 51181794722 (two runs; opus1 and the
other columns agree within 0.4% between them):

| | old fast | preset | vs opus1 |
|---|---:|---:|---:|
| music 128k | 153.8 | 151.7 | 1.11 |
| music 64k | 116.6 | 114.0 | 1.13 |
| speech 24k | 364.0 | 361.6 | 1.13 |
| speech 12k | 322.8 | 317.7 | 1.11 |

x86-64 (noisy VM, best of 25 interleaved): music 1.00 / 0.98, speech 0.94 / 0.95, stereo speech 32k 0.98, with a
second copy of the old binary at 0.97-1.00.

The decoder's fast mode is unchanged; it keeps the FMA rotation (`arch/fast.rs`, `arch/fast_neon.rs`).

## ARM speech encoder, NSQ round 12: the per-sample chain (2026-12-23, Neoverse-N2)

`llvm-mca -mcpu=neoverse-n2` on the sample loop, plus the longest register dependency path through it, showed
what the profile does not: about 230 cycles of vector work per sample, but a chain of 334 from one survivor
choice to the next (192 in the 24 filter taps, 142 in the level decision and the choice). The model gave
390 cycles per sample before, 281 after; the runner 3.97k cycle samples before, 3.01k after (opus1: 3.60k).

`arm-bench` 51314763135 (main -> branch, 9 rounds, packets identical): speech 24k 0.931, 12k 0.921, music 1.000.
Against opus1: exact 1.26 -> 1.18 / 1.16, stock arm64 1.20 -> 1.12 / 1.10, fast preset 1.13 / 1.11 -> 1.04 / 1.02.

What changed in `quantizer_lanes_neon`:
- Levels on sign and magnitude: one saturating subtraction replaces the rate-distortion offset cases, and the
  two distortions differ by a constant whatever the case, so the four cases of `quant_candidates` go.
- Costs carry the lane in their two low bits: minima are unique, ties go to the first lane by themselves, and
  the winner's lane is read off the minimum. This needs costs below 2^30, hence the range check on entry;
  `quantizer_lanes_any` takes what fails it.
- Outputs other than the level and `diff` are derived after the choice, from the chosen `diff`.
- The first 5 filter taps run for both candidates during the choice: 0.985 / 0.981 on its own (51314776092).
  Round 10 tried 8 taps and saw nothing, when the choice still went through general registers.
- LLVM undoes some of this: it splits a `BSL` with a constant into two dependent operations and adds the last
  filter product first. An `asm!` `bsl` and an empty `asm!` on the partial sum stop it.

The x86-64 port is the next entry.

## x86-64 speech encoder: the NSQ register loop in AVX2 (2026-12-23)

`quantizer_regs_avx2` is the arm64 loop of the entry above in AVX2, for exact and stock mode, in place of a lane loop
that went through `[i32; 4]` arrays between the steps and copied survivors behind an unpredictable branch.
`llvm-mca` gives 270 cycles per sample on Skylake-X. `x86-bench` 51343480471
(Xeon 8370C, main -> branch, 15 rounds, noise 0.7 to 1.1 %): speech 24k 0.925, 12k 0.908, music unchanged. Against
opus1: exact 1.02 / 0.99, stock 1.00 / 0.98. The arm64 loop is unchanged (`arm-bench` 51343485971).

- Filter and prediction rows stay in 64-bit lanes, value in the low half, as `vpmuldq` takes them: a survivor copy
  is one `vpermd` per row and nothing is packed inside the loop.
- `vpermilps` and `vpermd` ignore the upper index bits, so the tagged costs serve as lane indices as they are.
- LLVM moved the sign extension of the prediction coefficients out of the loop, no longer recognised `vpmuldq` in the
  remaining 64-bit product and emulated each of the 16 with 12 instructions (366 cycles per sample, only 3 to 4%
  faster than before). The multiply is an `asm!` now. Count `vpmuludq` in the assembly of such loops.
- Taps ahead of the survivor choice: 3 to 6 measure the same, 1 is about 1% slower.

## Music encoder: pitch estimate from bounds, split FFT (2026-12-23)

`arm-bench` 51388765257 (Neoverse-V3, main -> branch, 9 rounds, packets identical): music 128k 0.947, 64k 0.931, speech
unchanged; decode music 0.989 / 0.984. The same on Neoverse-N2 (51381792424, with the `tf_analysis` change below), where
music against opus1 went from 1.18 / 1.20 to 1.11 / 1.11 in exact mode, 1.10 / 1.12 to 1.05 / 1.05 in the fast preset.
`x86-bench` 51385993344 (Xeon 8573C, spread of the baseline 4%): music 0.978 / 0.967.

- `celt/pitch_bounds.rs`: the prefilter only uses the pitch search and `remove_doubling` for a lag, an on/off decision and
  one of eight gains, so every sum behind them can be taken in lanes with an error bound (`arch/bound.rs`): the
  correlations, and the window energies, which come from one prefix sum instead of three serial recurrences. The gain is
  a range, and holds if both ends lead to the same coded gain. Bounds hold for stock's sums too, so all modes use it.
  On the test music the lag search is left to the port in about 6% of the frames (the coarse pass in 2%), the gain in under
  1%. On its own 0.964 / 0.953 (51377147983). Neighbouring lags score nearly the same: their energies have most of the
  error in common, without which the port had to step in for 10%. It replaces `coarse_best` and `last_passing`.
- `pitch_downsample` on arm64: the 2:1 filter and the five autocorrelation sums in one loop. The sums are serial and wait
  for their own additions; the filter runs in the gaps.
- NEON FFT: four values stay split into a real and an imaginary vector between the stages, where every stage used to
  take them apart and put them together again.
- `prepare`: scaling and pre-emphasis ran at 2.4 cycles a sample, unvectorised (bounds checks, a loop from the end).
- Tried, not kept: the levels of `tf_analysis` from lane sums, 0.996 / 0.996 on arm64 and nothing on x86-64.
- Left: the PVQ search is a fifth of the music encoder, level with opus1's. The coarse correlation runs at the limit of the
  two multipliers.

## Music encoder: PVQ search in registers (2026-12-23)

`celt/pvq_small.rs`, vectors of up to 24 values, which is 95% of the searches on the test music. Encode, main -> branch,
packets identical, speech unchanged:

| | 128k | 64k | 128k vs opus1, exact / fast preset | 64k |
|---|---:|---:|---:|---:|
| Neoverse-N2 (`arm-bench` 51408042338) | 0.943 | 0.960 | 1.05 / 0.99 | 1.07 / 1.01 |
| Neoverse-V3 (51410682111) | 0.954 | 0.967 | 1.05 / 0.98 | 1.08 / 1.01 |
| Xeon 8573C (`x86-bench` 51410717437, spread 2 to 3%) | 0.921 | 0.938 | 0.88 | 0.88 |

- The search places 3 to 5 pulses in about 11 values, each choice waiting for the last. It took about 60 cycles a pulse for a chain
  of 35 to 45, and 140 a call around that. Now the state stays in registers and a pick is a mask instead of an index:
  no trip through memory between pulses, no load that waits for a narrower store, no branch on the data.
- The sums only take part in decisions, so they are in lanes, with one count of near-ties at the end (`MARGIN`); the port
  redoes those calls.
- Stock x86 mode keeps its own search (`op_pvq_search_sse2`), so exact mode is now as fast as stock mode on music there.
- Guessing the pulses ahead, the idea this started from: ranked by the first score, all pulses of a call come out in 1.4
  dependent rounds instead of 3 to 5. Not built: by `llvm-mca` figures, checking a guess costs about what the wait it saves
  does now that a pulse takes 35 to 45 cycles. Settling pulses with a threshold (5% of them) or proving a guessed set with
  bounds (30%) was too rare.

## Stock arm64 mode: the overflows of libopus's NEON quantiser (2026-12-23)

The first run of the arm64 gate found 36 SILK configs in 255,036 where stock arm64 mode and clang's libopus differ, all on the
synthetic `sweep` and `clip2`, complexity 7 to 10, nearly always bitrate `max`. The float analysis agreed bit for bit;
the packets split in the quantiser, because libopus's `silk_NSQ_del_dec_neon` (3 or 4 states) is not its C version:

- `n_ar + n_lf`, `pred - feedback` and `lf_ar - n_lf` saturate in C (`silk_ADD_SAT32`, `silk_SUB_SAT32`) and wrap in
  NEON (`vaddq_s32`, `vsubq_s32`). We had the C form in every mode.
- The long-term shaping sum `shp[0] + shp[-2]` saturates in C and is a plain `int` addition in the NEON version. Its overflow is
  undefined, and clang does it in 64 bits (`ldpsw`, `add x`, `mul x`): neither wrapped nor saturated. Another compiler
  may differ there.

Checked by editing libopus: with the four saturations put into its NEON version it writes our old packets on all 25 failing
configs of a 288-config grid, and with the sum in 64 bits spelled out it still writes the stock ones. `QuantArgs::wrap`
(`neon_overflow`) now does the same in stock arm64 mode. Exact mode, x86-64 and the fast preset, which has no libopus
build to match in SILK, keep the saturations. Test: `stock_arm64_quantiser_overflow`.
Write-up for upstream: [FINDINGS.md](FINDINGS.md).

## SILK float analysis: rounded sums behind a bound, Burg in NEON (2026-12-24)

Exact speech encoding on arm64 was 1.17 / 1.16 of opus1 (24k / 12k): the quantiser is ahead of opus1's, and the gap was the
float analysis against its fixed-point one (warped autocorrelation, Burg, NLSF search).

`arm-bench` 51475224314 (Neoverse-N2, main -> branch, 9 rounds, packets identical): speech 24k 0.887, 12k 0.872, music unchanged.
Against opus1: exact 1.035 / 1.008, stock arm64 1.105 / 1.097 -> 1.055 / 1.039. On speech, exact mode (329.8 / 286.5 ms) is
now level with the fast preset (328.4 / 287.4), whose fixed-point analysis was there for its speed.

- `warped_autocorrelation` returns f64 sums rounded to f32. Any evaluation close enough rounds to the same floats, so it
  runs fused multiply-adds (3 operations a tap, not 5) and proves the result: the all-pass chain keeps the norm of the input, so
  the distance of the two versions has a bound in `c[0]`, about 1e-13 of it. If `c - err` and `c + err` round differently, the unfused
  loop runs. That was 0.7% of a test mix of noise and near-silent or pure tones. The same idea as `arch/bound.rs`, with a rounding as
  the decision. On x86-64 (AVX2 + FMA, EPYC 7763, `x86-bench` 51477584395) it gained nothing, 0.995 / 1.000, so not there.
- arm64: the loop kept 39 vectors live. Two passes of 12 taps keep them in registers, but were no faster (1.09 -> 1.10 of
  opus1): a fused step overwrites an operand that the next step still needs under another name, and LLVM copied 17
  vectors a step, on the pipes the arithmetic uses. Eight steps per iteration leave 11 copies in all: `llvm-mca` 18 -> 10.8
  cycles a step, and a further 6 to 7% off the encode. `arm-gate` 51477595578 passes.
- `burg_modified`, exact: the serial sums of the four subframes do not depend on each other and run in lanes, in their order;
  the correlations take eight lags side by side (`burg_neon.rs`), as does the pitch analysis's autocorrelation.
- Left: the NLSF search (about 9% here, 6 in opus1's units against our 9), and music, 1.05 / 1.08 of opus1 in exact mode and 0.99 / 1.01 in
  stock mode: what separates them there is the fused arithmetic of the CELT encoder.

## CELT encoder: more decisions from bounds, and music past opus1 on arm64 at 128k (2026-12-24)

Exact music encoding on arm64 was 1.05 / 1.075 of opus1 (128k / 64k) where stock mode was 0.99 / 1.01: what was left was mostly the
price of unfused, serial arithmetic. Several functions of the encoder take floats in and let only integers out, so they can
be computed any way that gives provably the same integers, with the port for the cases too close to call (`arch/bound.rs`).
Packets identical in all of this; encode, main -> branch:

| | 128k | 64k | speech 24k / 12k | 128k vs opus1, exact / fast preset | 64k |
|---|---:|---:|---:|---:|---:|
| Neoverse-N2 (`arm-bench` 51533595736) | 0.933 | 0.945 | 0.986 / 1.003 | 0.98 / 0.94 | 1.01 / 0.96 |
| Xeon 6975P-C (`x86-bench` 51533599638, spread 3 to 4%) | 0.925 | 0.929 | 0.989 / 0.996 | 0.80 | 0.79 |

Music decoding gains too, 0.948 / 0.957 on the Xeon, from the first item (speech decode 1.009, just at the spread).

- Pulse budget (`rate.rs`): `bits2pulses` and the cost of its answer from one table, indexed by the bits, built at compile time (12 KB).
  Was a search of three dependent loads, then more for the cost, with the split tree waiting for the answer.
- Angles (`angle.rs`): energies in lanes, one root, no branch on which half is louder (a coin toss), a shorter arctangent. The
  angle of a mono split is compared after its quantisation to `qn` steps, not as Q14, so over 99% are decided. An earlier try
  bounded only the energies and gained 0.3 to 0.5%. These two and the next: 0.961 / 0.979 on Neoverse-N2.
- Coarse pitch correlation, arm64: skewed lags, opus1's idea, 64 multiply-adds in 32 cycles by `llvm-mca`, in intrinsics. The
  profile shows little change in that loop (about 146 -> 128 samples of 4800): it is at its floor. Less work would need an FFT.
- `transient_analysis` (`transient_bounds.rs`): the high-pass and both masking recursions four samples a step. The masked
  energy is a weighted norm of the filter output, so an error bound on the samples carries through as one on its root. The bounds
  give an interval for the metric and the interval has to lead to one answer: 91 to 100% of the frames of four test clips. The rest, and
  loud low tones, whose high-passed remainder is all rounding, go to the port.
- `tf_analysis` (`tf_bounds.rs`): `|a+b| + |a-b| = 2 max(|a|, |b|)`, so the L1 norm of a Haar step needs only the step before; all strides
  stay in blocks of 16, in registers. 99.7% of the test bands are decided.
- Left on arm64, exact against stock mode: the serial autocorrelation of `pitch_downsample`, `dc_reject`, the tonality analysis. Their floats
  are used as such, so no bound helps.

## SILK encoder: a branch-and-bound over the NLSF survivors, and speech past opus1 on arm64 (2026-12-24)

`silk_NLSF_encode` runs the delayed-decision quantiser on 16 survivors of the first stage (complexity 10) and keeps one. The
instruction count of ours was already opus1's, so the way forward was less work: `silk/enc/nlsf_search.rs`. Packets identical;
encode, main -> branch:

| | speech 24k | speech 12k | music | speech vs opus1, 24k / 12k |
|---|---:|---:|---:|---:|
| Neoverse-V3 (`arm-bench` 51557989219), exact | 0.972 | 0.968 | 1.000 | 0.988 / 0.977 |
| Neoverse-V3, fast preset | | | | 0.971 / 0.963 |
| Xeon 6975P-C (`x86-bench` 51557993587) | 0.974 | 0.972 | 0.997 | 0.904 / 0.929 |

`process_nlsfs` went from 9 to 4.3% of the speech-24k cycles (412 samples; opus1's `silk_nlsf_encode` 574).

- The value of a search only grows, so a survivor is dropped once its value and a lower bound on the rest are above the best.
  What bound decides everything; share of the search steps left, two clips, best survivors first where that helped:
  the lowest rate of each coefficient 0.80; the lowest rate its residual can have given the possible range of the prediction
  0.78; with the distortion it takes to land on a level, by Cauchy-Schwarz over neighbouring errors, 0.35 to 0.45.
- The first threshold is a guess, one plain quantisation of the most promising survivor. If no search ends at or below it, all
  start again without it.
- The gain only shows once the setup is cheap: the first version did less than half of the steps and was no faster. The
  codebook rows are now worked out at compile time (unpacked predictors and tables, rates as floats, the reciprocals of
  `div32_varq`), the first stage runs on them in lanes, and the bound is written with `arch/v4.rs` (as loops for LLVM to
  vectorise it took 485 cycles a survivor on Neoverse-V3, now about 135).
- An input that could overflow a sum goes to the plain search (2 or 3 of about 100 frames of a test clip).
- Left for speech on arm64: the NSQ sample loop, 30% of the cycles, faster than opus1's already.

## Music encoder on x86-64: compiled loops checked, `icwrs` and `gemm_accum` (2026-12-29)

A callgrind profile with per-instruction counts (12 s synthetic stereo clip, c10), read against the disassembly, looking for
code that LLVM makes worse than the source, as in the NSQ loops above. None in the hot music loops. Two were slow for other reasons.
Encode, cloud Xeon at 2.3 GHz, 25 interleaved rounds, packets identical (an identical binary measures within 0.6%):

| | 128k | 64k |
|---|---:|---:|
| `icwrs` | 0.987 | 0.992 |
| `gemm_accum` | 0.998 | 0.994 |
| both, final version | 0.982 | 0.980 |

- `icwrs` was about 8% of the instructions, a third of them for the min and max of (n, k) in each `pvq_u`. For n <= 24 it now
  reads a full rectangle of U(n, k), 6 KB. arm64 takes the same path.
- `gemm_accum` (tonality network) sums one output at a time, and LLVM may not reorder a float sum. Eight outputs side by side
  add the same terms in the same order. Exact and stock x86 mode; the arm64 loops are unchanged.
- Tried, no gain: the whole crate for `x86-64-v3` (1.018 / 1.003), no SLP vectorisation (1.006 / 1.009).
- `pvq_small::search::<3>` spills, but what was checked are constants and the near-tie count, not the state a pulse waits for.

On the CI runners with the bench corpus (music 30 s, speech 60 s), encode, branch / main, 15 rounds, packets identical to libopus:

| | music 128k | music 64k | speech 24k | speech 12k |
|---|---:|---:|---:|---:|
| x86-64 (EPYC 9V74) | 0.983 | 0.985 | 0.996 | 0.994 |
| arm64 (Neoverse-V3), `icwrs` only | 0.980 | 0.989 | 0.998 | 1.000 |

On an i7-1370P, `speech_01_s` at 128k (10 rounds): 0.995. Sweeps there: `full --sample 10000` and `audio --sample 3000`, 0 failures.

- Tried, not kept: `gemm_accum` on NEON (branch `perf/neon-gemm`), 24 outputs side by side, exact and fused, packets identical. On
  Neoverse-V3 it runs 0.6 to 0.9% fewer instructions but takes 0.4 to 0.6% more time (cycles +0.3 to +0.8%). Not tried on a phone.

## Mispredicted branches, denormals and x86 Burg (2026-12-30, i7-1370P)

First round with hardware counters (`perf stat` topdown, `branch-misses`, `assists.fp`). The data caches are not what limits
the codec: 0.7 to 2.6% of the L1 loads miss, 3 to 9% of the slots wait for memory. CELT decoding lost 25% of its slots to
mispredicted branches, 72% of them in the pulse decoder. Output identical to libopus. Branch / main, one performance core:

| decode | 128k | 64k | hybrid 32k | speech 24k | 12k |
|---|---:|---:|---:|---:|---:|
| | 0.913 | 0.934 | 0.951 | 0.963 | 0.959 |

| encode | music 128k | 64k | speech 24k | 12k | digital silence |
|---|---:|---:|---:|---:|---:|
| | 0.983 | 0.970 | 0.982 | 0.985 | 0.413 |

The music clip has 9% silent frames, which is where its gain comes from: without them it is 1.000.

arm64 (Neoverse-V3, `arm-bench` of 2026-12-30, `371b567`, 7 rounds, packets identical), branch / main and against opus1:

| | music 128k | 64k | speech 24k | 12k |
|---|---:|---:|---:|---:|
| decode | 0.944 | 0.960 | 0.992 | 0.987 |
| decode vs opus1 | 0.940 | 0.981 | 0.876 | 1.015 |
| encode | 0.998 | 0.998 | 1.000 | 1.000 |

The decoding gain there is the pulse decoder's. Burg is x86-64 only.

The same with the clips of `tools/bench_clips.py` (Neoverse-N2, `arm-bench` of 2026-12-31, `7cb90c7` -> `91b6853`, 7 rounds,
packets identical), branch / main and against opus1:

| | music 128k | 64k | speech 24k | 12k | silence | fade | quiet |
|---|---:|---:|---:|---:|---:|---:|---:|
| decode | 0.952 | 0.966 | 0.986 | 0.985 | 0.999 | 0.957 | 0.947 |
| decode vs opus1 | 0.934 | 0.976 | 0.870 | 0.974 | 1.121 | 0.941 | 0.917 |
| encode | 0.999 | 1.003 | 1.003 | 0.998 | 0.943 | 0.996 | 1.000 |
| encode vs opus1 | 0.970 | 1.005 | 0.989 | 0.970 | 1.106 | 0.991 | 0.977 |

arm64 never had the denormal problem: silence gains 6% there (5% fewer instructions), against more than 2x on x86-64. Silence is
the one clip where opus1 is clearly ahead, by 11% encoding and 12% decoding; not looked into.

- `cwrsi_short`: on `DENSE_U` (from `icwrs`) one path serves every (n, k), and pulses of up to three are selected with conditional
  moves; the last three values come from a table (20 KB). A third fewer cycles in the function, a fifth of the mispredictions. The
  branch-free try of early December lost 1 to 3% because it kept the branches on `k >= n` and on the table's diagonal and
  put the search in the chain; an AVX2 compare over eight entries is still slower than the conditional moves.
- Signs of SILK pulses: a loop over the set bits of a mask and no branch on the sign, 3 to 4% of speech decoding.
- Denormals: encoding digital silence cost as much as dense music, 12 million microcode assists in 150 s. The tone detector squared the
  1e-30 of `dc_reject`, and an allpass state of the analysis resampler stays at the smallest denormal for good.
  Both now stop early where the result is known (`all_products_vanish`, `downmix_resample_zeros`). Clips without silence do not show this.
- Burg and the autocorrelations on x86-64 (`burg_avx2.rs`), as arm64 has had since 2026-12-24: 2% of speech. Plain Rust compiled for
  AVX2: the sums over `k` had to leave the loop of the serial `tmp1` / `tmp2` sums before LLVM would vectorise them.
- Tried, not kept: a 64-bit window in the range decoder with renormalising by `lzcnt` instead of the byte loop: music 0.8% faster, 12k
  speech 3 to 6% slower. Most SILK symbols need no renormalisation, and that branch predicts well.
- Tried, no gain: the down-mix of the analysis as a vectorised pass of its own on x86-64 (arm64 has it): the time was in the denormals.
