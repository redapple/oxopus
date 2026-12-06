# Handoff (2026-12-05)

Start here in a fresh session. `CLAUDE.md` has commands and invariants, `docs/PLAN.md` the phases
and status table, `README.md` the overview, `docs/BENCHMARKS.md` the benchmark tables.

## State

oxopus is a dependency-free Rust Opus decoder (CELT, SILK, hybrid) and encoder, bit-exact with
plain-C float libopus 1.6.1 (`-DOPUS_DISABLE_INTRINSICS=ON`). The encoder covers CELT-only,
SILK-only and hybrid, with automatic mode, bandwidth and channel decisions, CELT <-> SILK/hybrid
switches with redundancy frames, and SILK internal-rate switches (NB/MB/WB). `oxenc` writes the
same bytes as `opusenc` (own OpusTags).

Done and merged: phases 0-3, 5-7, and phase 8 (S1-S8a, PRs #4-#19). Phase 9 (speed) has two
merged items (#20 `tone_detect` in one pass, #21 AVX2 `lpc_analysis_filter`).

Verified (all byte-identical to libopus/opusenc, 0 failures, 0 stopped at Unsupported):
`enc_sweep.sh` audio / audio-music / audio-api / rates / trans / silk-st / quick --both,
`opusenc_sweep.sh full` (3888 configs: 9 SQAM + 6 speech files, 24-192 kb/s, 3 rate modes,
3 complexities). The `encode` fuzz target ran 365k executions clean.

Speed (best of N, plain-C libopus as reference): decoder as fast as FFmpeg's native one; encoder
faster than libopus from c3 up and at parity at c0 (doublebass c0 about 188 ms vs 190 ms);
`oxenc` 7-16% faster than `opusenc` end to end (sqam_65 at 32/64/128 kb/s: 549/375/491 ms vs
603/416/559; speech_01: 67/26/28 vs 72/30/34).

## Leftover items

Needs Paul:
- Run the 30 min `fuzz` workflow (GitHub Actions, `workflow_dispatch`) to close phase 4.
- Delete stale remote branches: `encoder`, `renaming`, `plan/p6-audio-app`, `perf-experiments`
  (triaged, nothing worth merging; see PLAN.md Phase 9).
- Optionally add `oxopus-assets` access in the session (`tools/fetch_corpus.sh` rebuilds `corpus/`;
  GitHub release assets and static.rust-lang.org are blocked from the sandbox).

Open work, in the order I would take it:
1. **Phase 9, rest.** Flat profile now (oxenc at 32 kb/s: NSQ 12% + 6% inlined integer helpers,
   `analyze`/shape 9%, `silk.rs` encode 6%, speex resampler 12%, memset/memcpy 6%). Candidates:
   tonality analysis on a second thread (`set_threads(2)`, opt-in, about 10% at c7+, packets
   unchanged); per-frame `vec![0.0; ..]` buffers in `encode_core` (`buf`, `pb`, `freq`, `x`, `inb`,
   7.6% memset at c0; a thread-local scratch for `mdct_forward` was tried and was not faster);
   PGO (cargo-pgo, only if it wins more than 3%); whole-frame `target_feature(avx2,bmi2,lzcnt)`
   multiversioning without FMA; the open AVX2 items in `docs/ENCODER_PLAN.md`.
2. **Hybrid (and CELT) frames longer than 20 ms** (40/60 ms): libopus codes them as 2-3 repacketized
   20 ms frames (TOC code 1-3). Returns `Unsupported` today. Needs the repacketizer, per-subframe
   analysis position/redundancy/stereo handling and the CBR padding. Parked: nothing in the corpora
   uses it; opusenc defaults to 20 ms.
3. **Phase 10**: merge the decoder's and encoder's `quant_partition`/`quant_band` ports into one.
4. Out of scope unless asked: FEC/LBRR, DTX, PLC/CNG, multistream, 80-120 ms frames.

## Gotchas

- Always `--serial N` when comparing two `oxenc` outputs (random Ogg serial otherwise).
- `enc_ref`/`encpkts` take `cbr` as "any other mode string = VBR"; leave the mode out for CBR.
- Long sweeps: run in foreground in segments of at most 600 s (`--part K/N`, `--sample N --seed K`);
  `enc_sweep.sh trans` and `audio-music` are long when run whole.
- Sweep kinds: `tools/enc_sweep.sh quick|api|bw|audio|audio-api|audio-music|rates|silk|silk-st|hybrid|trans|full|robust`
  (`--both` runs SIMD then `OXOPUS_NO_SIMD=1`). `tools/trace_cmp.py` finds the first differing
  symbol between a libopus trace build (`OPUS_DBG=1`) and `OXOPUS_DBG=1`.
- Float SIMD must keep each lane's operations and their order identical to the scalar code (no FMA,
  no reassociation); anything else belongs behind `set_fast(true)`.
- Commits end with the `Co-Authored-By` / `Claude-Session` lines, PR bodies with the Claude Code
  footer (see the session's attribution reminder). PRs: `gh api ... --input file.json`; push with
  `git -c push.negotiate=true push -u origin <branch>`.

## Next session: stock libopus vs the AVX2 fork vs oxopus

Goal: compare three things on speed (and check that outputs agree):
1. stock xiph/opus (plain C `-DOPUS_DISABLE_INTRINSICS=ON`, which is the bit-exact reference, and
   stock with its default SSE/AVX2 run-time dispatch);
2. Paul's fork `github.com/redapple/opus`, branch `avx2-analysis` (AVX2 FFT / MDCT / analysis);
3. oxopus (`oxenc`, `bench`, `encbench`).

Recipe, using what is already in the repo:
- `tools/setup_references.sh` clones and builds stock libopus (pinned) into `references/` and
  builds the harnesses into `references/bin`. For the fork, clone it next to it, check out
  `avx2-analysis`, and build it the same way (cmake, `-DCMAKE_BUILD_TYPE=Release`; once with
  `-DOPUS_DISABLE_INTRINSICS=ON`, once default) into separate build directories, e.g.
  `references/build-fork-c/libopus.a`.
- The C harnesses link against any `libopus.a`: `gcc -O2 -Ireferences/opus/include tools/enc_bench.c
  <libopus.a> -lm -o /tmp/enc_bench_X` (encoder: `enc_bench in.f32 channels bitrate complexity
  frame_ms [reps]`), `tools/bench_libopus.c` for the decoder, `tools/enc_ref.c` to write packets.
  Use the matching include directory for each build.
- Speed: `enc_bench` per library at complexities 0, 3, 5, 7, 10 on `corpus/f32/sqam_11_doublebass_s.f32`,
  `sqam_27_castanets_s.f32`, `speech_01_s.f32` (stereo, 128 kb/s, 20 ms), against
  `CH=2 CX=<c> target/release/encbench <file> 5` for oxopus. End to end: `opusenc` linked to each
  libopus vs `target/release/oxenc` (see the timing script idea in this file's history: best of 5-9
  runs of `opusenc --bitrate N in.wav out.opus`). Decoder: `bench_libopus` per library vs
  `target/release/bench file.opus 30`.
- Accuracy: the plain-C builds must give identical packets to oxopus (`tools/enc_sweep.sh` already
  does that for stock). For the fork, compare its packets with stock plain-C packets on the same
  configs (`cmp` the `.pkts` written by `enc_ref` built against each library): expect exact
  equality only if the fork keeps float operation order; if not, report the first differing packet
  and the SNR (`tools/snr.c`, `tools/cmp.py`).
- Run on a quiet machine, pin one core, take best of N; timings in this sandbox drift by 2-3%.
