# Work plan for Claude Code

The working plan for oxopus after the CELT encoder landed (PR #1). Each phase
is a self-contained piece of work for one or more Claude Code sessions. Work
through the phases in order unless a phase says it can run in parallel, and
tick the boxes as items land.

Background: `README.md` (overview), `docs/BENCHMARKS.md` (speed tables), `docs/TESTING.md` (references, corpus, CI), `docs/ENCODER_PLAN.md`
(encoder milestones, what was tried), `docs/HYBRID_PLAN.md` (decoder SILK and
hybrid work), `CLAUDE.md` (commands, invariants).

**Goal decided 2026-12-03:** `.opus` files **byte-identical to `opusenc`**
(opus-tools, built against plain-C libopus 1.6.1), music first. Speech
matters too (podcasts), so SILK and hybrid encoding follow CELT parity.

## Ground rules for every session

- **Bit-exactness is the contract** (see CLAUDE.md "Invariants"). A change
  that alters any decoded sample or any encoded byte is a bug, unless it is
  behind `set_fast(true)`.
- Before every commit run `cargo test --release` and
  `OXOPUS_NO_SIMD=1 cargo test --release`. Once Phase 2 is in, also run
  `tools/enc_sweep.sh quick`.
- **Speed must not regress.** For hot-path changes, compare `bench` (decoder)
  and `encbench` (encoder) before and after. Interleave the runs, take the best
  of at least 5, and record the numbers in the commit message.
- **Branches:** use one branch per phase (`plan/p2-sweeps`, ...). Never push
  to `main`. Open a PR with
  `gh api repos/redapple/celtdec/pulls -f title=... -f head=... -f base=main -F body=@file`
  (the `gh` GraphQL commands are blocked in cloud sessions). Small, focused
  commits, in the repo's existing message style.
- **Expected outputs come from the C reference, never from oxopus:**
  `refdec` for the decoder, `enc_ref` for packets, `opusenc` for files.
- When a phase is done, update its status here, in `docs/ENCODER_PLAN.md` and
  in the README tables.

## Environment: network access

The tests in Phases 1–4 and 6–8 need the C references and a test corpus
downloaded into the gitignored `references/` and `corpus/`. Give the Claude
Code environment network access, either full access or an allowlist with:

| What | Hosts |
|---|---|
| libopus, opus-tools, libopusenc, libogg, opusfile, flac (git clones) | `github.com`, `codeload.github.com` |
| release tarballs (fallback) | `downloads.xiph.org`, `ftp.osuosl.org` |
| Rust tooling (`cargo install cargo-fuzz`, rustup targets) | `crates.io`, `index.crates.io`, `static.crates.io`, `static.rust-lang.org` |
| apt packages (cmake, pkg-config, autotools, libflac-dev, ffmpeg dev headers) | the distro mirrors |
| corpus sources (LibriSpeech dev-clean, EBU SQAM zip; split parts, checksummed) | `github.com` (private repo `redapple/oxopus-assets`, attach it with `add_repo` or set `OXOPUS_ASSETS_DIR`) |
| fallback if the assets repo is unreachable: LibriSpeech | `openslr.org`, `us.openslr.org` |
| fallback: EBU SQAM (blocks scripts, download by hand) | `tech.ebu.ch` |

Optional: add a `SessionStart` hook in `.claude/settings.json` that runs
`tools/setup_references.sh && tools/fetch_corpus.sh`. Both must be idempotent
and fast on a second run: skip work when the pinned commit and the checksums
already match.

If a host is unreachable, do not work around the proxy. Report which host
failed and continue with the phases that don't need it (5, parts of 3, 9).

---

## Phase 0: housekeeping (Paul, outside Claude Code)

- [x] Merge PR #1 (`encoder` → `main`; fast-forward).
- [x] Delete the `renaming` branch (contained in `encoder`).
      (checked 2026-12-13) the branch is gone from origin.
- [x] Rename the GitHub repo to `oxopus`, then run
      `git remote set-url origin https://github.com/redapple/oxopus`.
- [x] Give the Claude Code environment network access (table above).

## Phase 1: references and corpus (~0.5 day, network)

Goal: one command gives every reference binary and every test input.

- [x] Extend `tools/setup_references.sh`. Everything links the same
      plain-C `libopus.a` (`-DOPUS_DISABLE_INTRINSICS=ON`,
      `-DOPUS_FLOAT_APPROX=OFF`); a SIMD libopus would produce different bytes.
  - [x] Build `enc_ref` and `enc_bench` into `references/bin` (today they are
        built by hand).
  - [x] Clone `xiph/ogg`, `xiph/libopusenc`, `xiph/opusfile` and
        `xiph/opus-tools` at pinned release tags. Record the exact tags and
        commits at the top of the script.
  - [x] Build `opusenc` and `opusdec` against those, statically linked to the
        plain-C libopus (not a system libopus). Check with
        `opusenc --version` (it reports the libopus version) and `ldd`.
  - [x] Build an **instrumented** libopus variant (a separate build directory)
        with the symbol trace that `encdbg`/`andump` compare against. Commit
        the patch as `tools/libopus-trace.patch` so it can be reproduced.
- [x] Add `tools/fetch_corpus.sh`. It downloads into `corpus/` (add it to
      `.gitignore`), checks a sha256 list committed in
      `tools/corpus.sha256`, and writes:
  - `corpus/orig/*.wav` (the original 44.1 kHz/48 kHz 16/24-bit WAVs, which
    are the input for `opusenc` parity),
  - `corpus/f32/*.f32` (48 kHz interleaved f32le, mono and stereo versions,
    which are the input for `enc_ref`/`enc_sweep`). Convert with a
    deterministic tool (sox or Python), never with oxopus itself.
  - Music: about 8 EBU SQAM items, picked for coverage: castanets, glockenspiel,
    harpsichord, pitch pipe, speech-on-music, orchestra, pop, bass. Speech:
    about 6 LibriSpeech `dev-clean` utterances, plus one long
    (>10 min) concatenation for drift tests.
- [x] Add `tools/gen_signals.py` (numpy, fixed seeds) that writes to
      `corpus/syn/`:
  - silence, DC offset, a -0.1 dBFS full-scale square wave, 2.0 amplitude
    (clipping), white and pink noise, log sweep 20 Hz–24 kHz, impulse train,
    a -90 dBFS tone, denormal-range noise,
  - identical L=R stereo, L=-R stereo, hard-panned L-only stereo,
  - 1 s silence → loud transient → silence.
  
  Keep NaN/Inf inputs separate (`syn/bad_*.f32`); they are for the
  robustness checks, not for parity.
- **Done when:** a clean environment runs both scripts and gets every
  binary and every file. The second run takes under 10 s. The README's
  "Checking against references" section documents both scripts.

Deviations (2026-12-03): the xiph tools come from sha256-pinned release
tarballs (no autotools in the environment), with a compat define for the
`__opus_check_*` macros that libopus 1.6 renamed. `gen_signals.py` is pure
Python (no numpy). `libopus-trace.patch` was recreated, because the earlier
instrumentation was never committed; `tools/trace_cmp.py` compares traces. SQAM
comes from a zip downloaded by hand, so the pitch-pipe and speech-on-music
items are not in the set. Spot check on 4 SQAM items x 3 configs: 12/12
byte-identical to `enc_ref`.

## Phase 2: repeatable encoder sweeps (~1 day, network)

Goal: the hand-run "504/560-config" sweeps in `ENCODER_PLAN.md` become one
script, so every later change is checked the same way.

- [x] Add `src/bin/encpkts.rs`: the same command line as `enc_ref`
      (`in.f32 out.pkts ch bitrate cx frame_ms [vbr|cvbr]`), writing the same
      `.pkts` format.
- [x] Add `tools/enc_sweep.sh [quick|full|ARGS]`:
  - builds once, then runs (input × ch × complexity × frame size × bitrate ×
    rate mode) in parallel (`xargs -P$(nproc)`), comparing `.pkts` files
    with `cmp`;
  - on a mismatch, prints the config, the first differing packet index and
    byte offset, and a ready-to-paste `encdbg` command that compares symbol
    traces with the instrumented libopus;
  - `quick` (under 2 min, for CI and before each commit): 2 real items,
    2 synthetic, c0/c5/c10, 2.5 and 20 ms, 3 bitrates, all 3 rate modes,
    mono and stereo;
  - `full` (the release gate): all corpus items, c0–c10, 2.5/5/10/20 ms,
    {12, 24, 32, 48, 64, 96, 128, 192, 256, 510} kb/s, CBR/VBR/CVBR,
    mono and stereo;
  - runs once more under `OXOPUS_NO_SIMD=1` (`--scalar`);
  - finishes with a summary line `N configs, F failures, T s`.
- [x] Robustness checks (no reference needed). For each `syn/bad_*` input
      and an 11-hour stereo stream (concatenated corpus), the encoder must
      not panic. Packet lengths must stay within the CBR/VBR bounds, and the
      decoder must decode every packet. For NaN/Inf, check what libopus does
      (`enc_ref`); matching packets is the goal, and if libopus itself is
      undefined there, document that instead.
- [x] Record the full-sweep size and runtime in `ENCODER_PLAN.md`, replacing
      the hand-run numbers.
- Deviations: `quick` is 432 configs (~10 s); `full` is 75,244 configs; `encpkts` also takes `ENCPKTS_HOURS` for the long stream. Found and fixed: NaN/Inf/huge float input (energy guard, clipping, NaN-propagating max), fixture `tests/data/enc_bad_*`.
- **Done when:** `enc_sweep.sh full` reports 0 failures with SIMD and with
  scalar. Any failure it finds is fixed in this phase, with a small
  regression fixture added to `tests/data/`.

## Phase 3: CI (~0.5 day; can run in parallel with Phase 2)

- [x] Add `.github/workflows/ci.yml`:
  - **linux-x86_64**: `cargo test --release`, then again with
    `OXOPUS_NO_SIMD=1`. Clippy with crate-level
    `#![allow(clippy::excessive_precision, clippy::approx_constant)]` and a
    comment that the table constants must match libopus digit for digit.
    Fix the other lints.
  - **aarch64**: `cargo check --target aarch64-unknown-linux-gnu`. If a
    runner is available, also `cargo test` on `ubuntu-24.04-arm`.
  - **macOS and Windows**: `cargo test --release`. This is the libm check:
    the trigonometric and exponential code in `arch/mathops.rs` and the encoder
    call the platform `exp`/`log`/`cos`. If hashes or packets differ, record
    the first divergence. Then decide between documenting "bit-exact on
    glibc" and porting correctly-rounded `exp`/`log`/`cos` (glibc's results
    are the reference).
  - **sweep-quick**: builds the references (cache `references/` keyed on
    the hash of `setup_references.sh`) and runs `enc_sweep.sh quick`. Synthetic
    inputs only, unless the corpus can be cached too.
- [x] Run `rustfmt --check` only if the tree is already formatted; do not
      reformat the whole repo in this phase.
- Notes: the tree is not rustfmt-clean, so no fmt job. Clippy is `-D warnings`; crate-level allows in `src/lib.rs` cover table precision and NaN-sensitive patterns (manual_clamp, eq_op, neg_cmp_op_on_partial_ord), which must not be rewritten. `sweep-quick` runs on synthetic inputs only (`enc_sweep.py quick` no longer needs `corpus/f32`).
- Result: green on PR #3 (linux, aarch64 on a real arm64 runner, aarch64-check, macOS, Windows, sweep-quick). All fixtures bit-exact on glibc, macOS and Windows; no libm port needed. Written in the README.
- **Done when:** CI is green on a PR. The macOS/Windows outcome is written in
  the README.

## Phase 4: fuzzing (~0.5 day + background runs)

- [x] Add a `fuzz/` crate (cargo-fuzz, its own workspace) with these targets:
  - `decode_packet`: arbitrary bytes in, no panic, output length matches the
    TOC.
  - `ogg_parse`: arbitrary bytes, no panic.
  - `encode`: an arbitrary config (ch, complexity, frame size, bitrate, rate
    mode) plus arbitrary f32 frames in, no panic, valid packet out. Every
    packet must decode, and the decoder's final range must equal the
    encoder's.
- [ ] Optional: a differential decoder target linking plain-C libopus through
      `cc` in the fuzz crate (output must be identical, or both reject).
- [x] Run each target for 30 min. Every crash gets a fix and a regression
      test in `tests/`.
      (checked 2026-12-13) `fuzz.yml` succeeded on dispatch (2026-12-04) and on schedule (2026-12-06), about 32 min each.
- Status (2026-12-04): targets in `src/fuzzing.rs` (plus `oggopus`, the oxenc
  writer), driven by `fuzz/` (libFuzzer; `fuzz.yml` in CI) and `fuzzlite`
  (stable). One finding: a usize underflow in `analysis/mod.rs` that wrapped back
  in release builds but panicked at complexity >= 7 with overflow checks;
  fixed, `tests/fuzz_regress.rs`, and CI now runs `cargo test --profile fuzz`.
  Local overflow-checked runs: `decode_packet` and `encode` ~19 min each,
  clean. The 30 min libFuzzer runs of all four targets are the `fuzz`
  workflow (started by Paul on 2026-12-04).
- **Done when:** 30 min per target without findings, and the fuzz commands
  are listed in CLAUDE.md.

## Phase 5: encoder API (~1 day, no network needed)

Goal: an API that is safe for production callers. Everything else in the
encoder stays the same.

- [x] `OpusEncoder::new(EncoderConfig) -> Result<Self, EncodeError>` with
      these fields:
  - `channels`,
  - `application` (`RestrictedLowDelay` now, `Audio` in Phase 6),
  - `bitrate` (`Auto` / `Bits(i32)` / `Max`),
  - `complexity`,
  - `rate_mode` (`Cbr` / `Vbr` / `Cvbr`),
  - `frame_size`,
  - `lsb_depth` (8–24; the code currently hard-codes 24),
  - `bandwidth` (`Auto` / forced),
  - `force_channels`.
  
  `CeltEncoder` was removed without an alias (version 0.1.0, nothing depends on it yet).
- [x] `encode_float(&mut self, pcm: &[f32], out: &mut [u8]) -> Result<usize, EncodeError>`,
      matching `opus_encode_float`: `max_data_bytes` comes from `out.len()`,
      and bitrate is clamped as in `opus_encoder.c`
      (`user_bitrate_to_bitrate`, the 1275-byte limit). Return errors for a
      wrong PCM length, an unsupported frame size or channel count, or a too
      small buffer. No panics on caller input.
- [x] Add `reset()`, `final_range()` and `lookahead()`. Move `Dbg` behind
      `set_trace(bool)` (done: private field, no env var read per encoder; a cargo
      feature was not needed because the checks are already off the hot path).
- [ ] Reuse internal buffers, so there is no allocation per `encode_float`
      call (NOT done: `encode_core` still allocates its working vectors and
      returns a `Vec`; moved to Phase 9 with the c0–c3 buffer-reuse item).
- [x] Move the Ogg writer (`ogg::OggWriter`, `ogg::write_opus`; same bytes as before. Matching
      libopusenc's header/page layout is Phase 7). from `bin/encode.rs` into `container/ogg.rs` (`OggWriter`:
      OpusHead, OpusTags, pages, granule positions, end trimming).
- [x] `enc_ref` gains `max_data_bytes` and `lsb_depth` arguments. Add
      fixtures for extreme bitrates (1, 500, 600 000, `Max`), a small
      `max_data_bytes`, and `lsb_depth` 16.
- [x] `tools/enc_sweep.sh api`: 13,536 configs × SIMD/scalar, 0 failures (bitrates auto/max/1/400/
      500…600000, max_data_bytes 1…9999, lsb 8…24, all rate modes and frame sizes).
- **Done when:** the tests and `enc_sweep.sh full` pass, `encbench` is
  unchanged or faster, and the README usage example uses the new API.

## Phase 6: `OPUS_APPLICATION_AUDIO`, CELT frames (~3 days, network)

Goal: packets identical to `opus_encode_float` with `OPUS_APPLICATION_AUDIO`
(what `opusenc` uses) whenever libopus picks CELT-only frames.

- [x] `enc_ref app=audio` (default stays RESTRICTED_LOWDELAY for the existing
      fixtures) and `force=celt` for debugging. A run prints `non-celt N` on stderr
      when libopus emitted SILK/hybrid packets (e.g. SQAM 63 Verdi, stereo VBR: 96 of 2850 at 16 kb/s, 45 at 24-32 kb/s, none at 48 kb/s).
- [x] Port the Opus-layer logic (`src/opus/layer.rs` + `encode_float`; `set_force_celt` mirrors `OPUS_SET_FORCE_MODE`) from `opus_encoder.c` that RESTRICTED_LOWDELAY
      skips. Check each item against v1.6.1 source rather than memory:
  - [x] the delay-compensation buffer (`delay_compensation = Fs/250`) and the
        look-ahead returned by `lookahead()`;
  - [x] `run_analysis` on the look-ahead window (the offsets into
        `analysis_pcm`);
  - [x] `compute_stereo_width`, equivalent-rate computation
        (`compute_equiv_rate`);
  - [x] the voice/music estimate and the **mode decision**. While SILK is
        missing, if libopus would choose SILK or hybrid, return
        `EncodeError::Unsupported`, and have the sweep skip configs whose
        reference output contains a non-CELT TOC;
  - [x] the **automatic bandwidth** decision with its thresholds and
        hysteresis. The CELT encoder must then support end bands below
        fullband (NB 13, WB 17, SWB 19), which is not done today;
  - [x] the **automatic stream-channel** decision (stereo ↔ mono with
        hysteresis) and the mono downmix;
  - [x] `lsb_depth` effects (analysis and the CELT noise floor): `enc_sweep.sh audio-api`;
  - [x] the bitrate/VBR handling that differs from RESTRICTED_LOWDELAY (auto/max/clamped
        bitrate, tiny and huge `max_data_bytes`; TOC-only packets keep the previous mode,
        HYBRID at start): `enc_sweep.sh audio-api`, 10,530 configs.
- [x] Sweep matrix for `--app audio`: `audio` (6,720 configs, 7 items, c0/3/7/10, 2.5–20 ms,
      8–510 kb/s), `audio-music` (2,160: every SQAM item at full length, c0/5/8/10, 10 and 20 ms,
      stereo 64–160 kb/s, mono 48–96 kb/s), `audio-api` and `bw`; all 0 failures. Found and
      fixed: the final range after silence frames, and `energyError` (libopus clears it every
      frame, so bands above a narrower `end` do not bias a later wider frame). Planned: all corpus items, c0–c10, 20 ms (plus
      10 ms), 32–510 kb/s, VBR/CVBR/CBR, mono and stereo. Stereo at
      64–128 kb/s matters most (opusenc's defaults are in that range).
- **Done when:** 0 failures on every config whose reference output is all
  CELT, and a report lists which (item, bitrate) pairs libopus sends to
  SILK/hybrid. That list is Phase 8's target list.
- [x] Report: `docs/MODE_REPORT.md` (`tools/mode_report.py`; 20 ms, c10, VBR, all
      corpus items). All CELT from 64 kb/s up; hybrid at 16–48 kb/s (speech fully,
      music in a start-up run); SILK at 8–12 kb/s.

## Phase 7: byte-identical `opusenc` files (~2–3 days, network)

Goal: `oxenc [opusenc flags] in.wav out.opus` produces the same file, byte
for byte, as `opusenc` (pinned opus-tools/libopusenc, plain-C libopus).

- [x] Read `opus-tools/src/opusenc.c`, `audio-in.c` and
      `libopusenc/src/*.c`, and write down in `docs/OPUSENC_NOTES.md` every
      behaviour that affects bytes. Check each one in the source; do not
      assume. Known candidates:
  - [x] the encoder setup. opusenc goes through libopusenc's multistream
        surround encoder even for mono/stereo (mapping family 0). Confirm
        that the multistream layer is transparent for one stream, or port
        what it adds (per-stream bitrate, surround masks);
  - [x] the default bitrate for mono/stereo, VBR mode, complexity 10, 20 ms,
        `--max-delay`, and the comment padding;
  - [x] input conversion: 16/24-bit int → float scaling exactly as in
        `audio-in.c`, and the LSB depth passed to the encoder from the
        input's bit depth;
  - [x] **resampling** of non-48 kHz input (44.1 kHz is the common case): the
        speex resampler bundled in libopusenc, at the quality opusenc sets.
        This is float code, so port it with the same operation order;
  - [x] **end of stream:** the LPC-extrapolation padding libopusenc appends,
        the last-page granule position and end trimming;
  - [x] pre-skip (encoder look-ahead + resampler delay);
  - [x] OpusHead (input sample rate, output gain 0, mapping);
  - [x] OpusTags: the vendor string, `ENCODER=` and `ENCODER_OPTIONS=`
        tags. For parity, emit the same strings when a `--compat` flag is set
        (default vendor `oxopus ...`); that design choice is Paul's call,
        check with him;
  - [x] page layout: packets per page, flush rules, page sizes, CRC.
        Ogg stream serials are random in opusenc, so always compare with
        `--serial 1` (or whatever opusenc's flag is) on both sides.
- [x] `src/bin/oxenc.rs` takes the subset of opusenc flags in use:
      `--bitrate --vbr/--cvbr/--hard-cbr --comp --framesize --serial
      --downmix-mono --raw*`, and reads WAV 16/24/32f (FLAC/AIFF later).
- [x] `tools/opusenc_sweep.sh`: corpus (44.1 and 48 kHz originals) × bitrate
      {32, 64, 96, 128, 192} × {vbr, cvbr, hard-cbr} × comp {0, 5, 10}, mono
      and stereo, compared with `cmp`. On a mismatch, report whether the
      first difference is in the headers, a page header, or a packet, and
      which packet.
- Outcome (2026-12-03): `docs/OPUSENC_NOTES.md` has the details. Findings that
  were not in the candidate list: libopusenc hands the whole 2 s decision buffer
  to `run_analysis` (`encode_float_ahead`); its resampler is compiled with
  `RESAMPLE_FULL_SINC_TABLE` and SSE kernels; the multistream layer's rate
  allocation and CBR sizing. Tags: oxenc always writes its own (Paul's call),
  so the sweep skips page 1. Not done: `--downmix-mono`, `--raw*`, FLAC/AIFF
  input, frame sizes other than 20 ms.
- **Done when:** the sweep reports 0 failures on every item that libopus
  keeps in CELT, the README shows an oxenc vs opusenc speed table (wall
  time, 44.1 kHz input, defaults), and `opusdec` and FFmpeg decode the files.

## Phase 8: SILK and hybrid encoder (~3–4 weeks, network)

Goal: remove `Unsupported` from Phase 6, so that speech, podcasts and
low-bitrate content are byte-identical too. Port the libopus **float** SILK
encoder (`silk/float/*`, `silk/enc_API.c`, `silk/encode_*`, NSQ,
`silk/control_*`), reusing the decoder's `silk/decoder.rs` tables and helpers where
the code is identical (put shared code in one place, as with CELT).

Ladder, each step gated by `enc_ref --force-mode` fixtures and a sweep
over the speech corpus:
- [x] S1: range-coded SILK frame writer and the side info, checked by
      decoding our packets with `refdec`.
      (checked 2026-12-13) done through S2-S8a below.
      - [x] entropy coding of indices and excitation (`src/silk/enc/`),
            round-trip tested against the decoder's `decode_indices` /
            `decode_pulses`; encoder tables added to `gen_silk_tables.c`.
      - [x] packet framing (VAD/LBRR flags, `silk_Encode` payload layout):
            lands with S2's first packets, checked with `refdec`.
- [x] S2: SILK-only, mono, WB, 20 ms, fixed bitrate, complexity 0 → 10:
      VAD, pitch analysis, LPC/NLSF quantisation, LTP, noise shaping, NSQ
      and delayed-decision NSQ (which complexity uses which, from
      `control_codec.c`).
      Landed: every stage is checked per function against libopus
      (`tools/silk_unit.sh`, `src/silk/enc/`), the rate loop and `silk_Encode`
      too, and `OpusEncoder` codes forced SILK-only mono packets
      (`set_force_mode(Some(ForceMode::Silk))` + explicit NB/MB/WB bandwidth,
      10/20 ms, CBR/VBR/CVBR, complexity 0–10, `max=`/`lsb=` edges) that are
      byte-identical with `enc_ref force=silk`: `tools/enc_sweep.sh silk`
      (13.9k configs, SIMD and scalar) and `tests/encoder.rs::silk_only_mono`.
      Still `Unsupported`: stereo, automatic bandwidth, CELT↔SILK switches,
      a mid-stream internal-rate change, LBRR and `LP_variable_cutoff`.
- [x] S3: NB/MB, 10/40/60 ms frames, and the encoder-side resampler
      (downsamplers; the decoder only ported the upsamplers).
      Landed: the resampler in S1, NB/MB/10 ms with S2; S3 adds 40 and 60 ms
      SILK-only frames (one SILK frame each, `frame_size > Fs/50` is only
      split for CELT/hybrid), `gen_toc` with libopus's period loop, the full
      "too little space" TOC-only packets for ≥ 40 ms (code 1/3), and the
      `OPUS_AUTO` bitrate for 60 ms (`60 * Fs / frame_size`, not the integer
      frame rate). `enc_sweep.sh silk`: 27.9k configs, 0 differences.
- [x] S4: stereo (mid/side prediction, `stereo_LR_to_MS`).
      Landed: `silk/enc/stereo.rs` (`stereo_LR_to_MS`, predictor search and
      quantisation, `stereo_encode_pred`/`mid_only`, `sum_sqr_shift`), checked
      per function (`silk_unit.sh stereo`, panned/decorrelated/independent/
      near-mono input, 10/20 ms, all rates, `toMono`); the two-channel
      `silk_Encode` loop (mono→stereo init, side-channel reset after mid-only
      frames, stereo→mono resampler averaging, per-channel rate split and
      flags); and the Opus layer (`stream_channels` into SILK, the one-frame
      stereo→mono delay with `toMono`, channel bit in the TOC). Fixtures
      `tests/data/enc_silk_st_*.pkts` + `tests/encoder.rs::silk_only_stereo`.
      `enc_ref`/`encpkts` got `fcsw=N` (flip forced channels 2↔1 every N
      frames) and `brsw=N:RATE` (alternate the bitrate) to reach the
      transitions. `tools/enc_sweep.sh silk-st` (41.8k configs, `--part K/N`
      to run it in segments): 0 differences. A bitrate drop that makes SILK
      change its internal rate mid-stream is still `Unsupported`; the sweep
      then requires an identical packet prefix.
- [x] S5: hybrid SWB/FB. That means the SILK/CELT bit split
      (`compute_silk_rate_for_hybrid`), CELT starting at band 17 on the same
      range coder, and the hybrid stereo width.
      Landed: forced hybrid (`set_force_mode(Some(ForceMode::Hybrid))` or
      forced SILK with an explicit SWB/FB bandwidth), 10/20 ms, mono and
      stereo. Opus layer (`finish_hybrid`): `silk_rate_for_hybrid`, the SILK
      settings for hybrid (min internal rate 16 kHz, CBR hybrid turns SILK into
      capped VBR, CVBR max bits), `HB_gain` fade (`gain_fade`), SILK's stereo
      width, the redundancy-flag bit, shrink, the "busted SILK budget" PLC
      packet, no hybrid below 15 kb/s of `max_data_bytes` (falls back to
      wideband SILK). CELT (`encode_core` with a `HybridIn`): shared range
      coder, `start = 17`, no silence flag/prefilter/patch-transient/TF
      analysis, weak transients (slower forward masking in
      `transient_analysis`), hybrid spread and TF rules, fixed alloc trim,
      VBR target from the SILK offset (`9*C+4` base, 37-bit redundancy
      reserve), unconstrained VBR; `dynalloc_analysis` takes `start`;
      `special_hybrid_folding` in the encoder's `quant_all_bands` (needed by
      the stereo theta RDO). Fixtures `tests/data/enc_hyb_*.pkts` +
      `tests/encoder.rs::hybrid_mono/hybrid_stereo`. `tools/enc_sweep.sh
      hybrid` (22.2k configs, `--part K/N`): 0 differences, SIMD and scalar.
      Still `Unsupported` after S5: hybrid 40/60 ms (repacketizer), switches
      between CELT/SILK/hybrid (done in S6), automatic bandwidth/mode.
- [x] S6: mode transitions: redundancy frames (CELT↔SILK), state resets,
      and the transition delays in `opus_encoder.c`.
      Landed: switches between CELT and SILK-only/hybrid in both directions
      (`Trans` in `encode_float_ahead`, `encode_silk_frame`, `finish_hybrid`).
      A switch to CELT of a >= 10 ms frame is delayed by one SILK/hybrid
      frame that carries a SILK->CELT redundancy frame; a switch away from CELT
      first codes a CELT->SILK redundancy frame. `compute_redundancy_bytes`,
      the redundancy flag/length fields (SILK-only: length inferred; hybrid:
      flag + `uint(256)`), SILK `maxBits` reduction, `final_range ^=
      redundant_rng`, `prev_mode`/`to_celt`. State handling: SILK re-init +
      `prefill` (faded delay buffer through `silk.encode(prefill=1)`), CELT
      `OPUS_RESET_STATE` (`reset_celt`, which also clears the CELT copies of the
      analysis and SILK info) + a 2.5 ms prefill frame (`tmp_prefill`) and
      `CELT_SET_PREDICTION(0)` (`force_intra`/`disable_pf`), the `HB_gain`
      fade-in on the CELT frame after hybrid, stereo width state for SILK-only
      frames. The decoder's `final_range` now includes the redundancy frame's
      range like libopus (`rangeFinal = dec.rng ^ redundant_rng`).
      `enc_ref`/`encpkts` take `fmsw=N` (flip the forced mode between the
      given one and CELT every N frames); `tools/enc_sweep.sh trans`; fixtures
      `tests/data/enc_trans_*.pkts` + `tests/encoder.rs::mode_switches_*`; the
      `encode` fuzz target forces SILK/hybrid with switching and now checks the
      final range of SILK/hybrid packets (`tests/fuzz_regress.rs`).
      Still `Unsupported`: SILK bandwidth switches (`silk_bw_switch`, needs the
      mid-stream internal-rate change), hybrid 40/60 ms, automatic mode.
- [x] S7: `--app audio` without forced mode, plus the full `opusenc_sweep.sh`
      on speech and music, including 24–48 kb/s. Automatic SILK/hybrid/CELT
      decision (`ol::mode_is_celt` with the ±4000 hysteresis on `prev_mode`),
      rate-dependent bandwidth for the actual mode (`ol::auto_bandwidth`,
      `limit_to_detected`; SILK only re-decides when `allow_bandwidth_switch`,
      WB clamp until `in_wb_mode_without_variable_lp`), peak energy for the
      activity decision in every audio frame. Checked: `enc_sweep.sh audio`
      (6720), `audio-music` (2159), `audio-api` (10530) and `opusenc_sweep.sh
      full` (3888: 9 SQAM items + 6 speech files, 24–192 kb/s, 3 rate modes,
      3 complexities) all byte-identical, 0 stopped at Unsupported
      (`enc_sweep.sh` now counts those); fixtures `tests/data/enc_auto_*.pkts`
      + `tests/encoder.rs::automatic_mode_and_bandwidth`; the `encode` fuzz
      target runs automatic mode with bitrate swings. Still `Unsupported`:
      hybrid 40/60 ms (and CELT > 20 ms), which libopus codes as repacketized 20 ms frames.
- [x] S8a: SILK internal-rate switches (NB/MB/WB mid-stream), checked by `enc_sweep.sh rates`
      (speech with the bitrate alternating every 7/25 frames, mono and stereo, 2160 configs)
      and `tests/encoder.rs::automatic_mode_and_bandwidth`: `silk_LP_variable_cutoff`
      (`sigproc.rs`), `setup_resamplers` resampling `x_buf` old rate -> 48 kHz -> new rate (the
      decoder's `Resampler` is shared), the CELT redundancy frame after the last frame at the
      old rate and before the first at the new one (`silk_bw_switch`, `prefill = 2`), and the
      side channel's stale resampler on the first mono frame after stereo.
- Out of scope unless asked: FEC/LBRR (opusenc's default packet-loss
  setting is 0, which disables it; verify), DTX, 80–120 ms frames.
- **Done when:** both sweeps (`enc_sweep.sh` with modes, `opusenc_sweep.sh`)
  report 0 failures on music and speech.

## Phase 9: speed (ongoing, after each phase above)

- [x] **Triage `perf-experiments`** (done 2026-12-05; branch recovered, based before the
      encoder). Of its three decoder commits: the sliding synthesis buffer no longer applies
      (conflicts with the hybrid/redundancy decoder work; not retried); the const cap table and
      the precomputed allocation base table (`celt/rate.rs`) apply cleanly and stay bit-exact, but
      gain about 0.5% on a 96 kb/s music file (68.9 vs 69.3 ms) and 1-3% on tiny test files,
      i.e. noise. Not merged. The branch can be deleted.
- [ ] **Run the tonality analysis on another thread.** It depends only on the
      input PCM, never on encoder decisions, so a worker can run
      `run_analysis` for frame n+1 while frame n is encoded, and packets stay
      identical. Expect about 10% wall time at c7+. Keep it opt-in
      (`set_threads(2)`), with the single-thread path as the default and
      reference.
- [ ] **c0–c3** (at parity with libopus today). Done so far: `tone_detect` runs delays
      2..32 in one pass (the sums keep their scalar order, test `tone_detect_matches_per_delay_calls`):
      doublebass c0 about 3% faster, castanets unchanged; c0 on doublebass is now 188–195 ms vs
      libopus 190 ms. Tried and dropped: thread-local zero-free scratch for `mdct_forward`
      (castanets c0 2% slower, doublebass unchanged). callgrind at c0: `tone_lpc` 13.7%,
      `quant_partition` 11%, `encode_core` 9%, `memset` of per-frame `vec![0.0; ..]` buffers 7.6%
      (`buf`, `pb`, `freq`, `x`, `inb`). Open: profile with
      `cargo build --profile profiling` + perf, then try the open AVX2 items
      from `ENCODER_PLAN.md` (pre-emphasis, `haar1`, `pitch_downsample`,
      `spreading_decision`, `exp_rotation` strides 2–3,
      `deinterleave_hadamard`).
- [x] End-to-end `oxenc` vs `opusenc` (2026-12-05, best of 5, plain-C libopus): oxenc is 7-16% faster
      (sqam_65 at 32/64/128 kb/s: 549/375/491 ms vs 603/416/559; speech_01: 67/26/28 vs 72/30/34).
      callgrind at 32 kb/s is flat: SILK NSQ 12% (+6% inlined integer helpers), `analyze`/shape 9%,
      `silk/decoder.rs` encode 6%, `lpc_analysis_filter` 5%, speex resampler 12%, memset/memcpy 6%.
      `lpc_analysis_filter` now runs 8 outputs per AVX2 op (`fft_avx2::lpc_analysis_filter`, same
      mul-then-add order per lane): 1-3% on SILK-heavy files, bytes identical.
- [x] **PGO** (cargo-pgo, network for the install): measure decoder and
      encoder. If it wins more than 3%, document a `make pgo`-style recipe.
      Measured 2026-12-13 on a shared x86 VM (plain `-Cprofile-generate/use`): decode 2.0-2.7% faster; encode speech 4.3-4.8% faster (32k, 12k), music 0.9-1.9% slower (128k, 64k); packets identical. Mixed and mostly under 3%: no recipe. Numbers in `HISTORY.md`.
- [ ] **Whole-frame `#[target_feature(enable = "avx2,bmi2,lzcnt")]`**
      multiversioning of the decode and encode loops, *without* FMA (so the
      output stays bit-exact): range coder `lzcnt`, CWRS.
- [x] Once Phase 7 is done, profile `oxenc` against `opusenc` end to end
      (the resampler and Ogg writing included).
      (checked 2026-12-13) covered by the end-to-end `oxenc` vs `opusenc` item above.

- [x] **Speed against stock libopus and the redapple AVX2 series** (2026-12-05, README
      "Against stock libopus"). Decoder: oxopus exact is level with the AVX2 libopus on CELT
      (448 vs 464 ms on 483 s at 64 kb/s) and 1.45x faster on SILK/hybrid; fast mode and
      libopus `-ffast-math` gain only 3-5% more, so on the decoder the exactness constraint
      costs ~4% and the single-thread bag of tricks is close to empty. Encoder: oxopus is
      7-13% slower than *stock* libopus and the AVX2 libopus is 1.47x faster than oxopus at
      c10, so the encoder still has exact-compatible headroom. Open items, by expected gain:
  - [x] **Encoder round 1 (2026-12-05, `plan/p9-encoder-speed`)**, all bit-exact: padded AVX2 PVQ
        scan with vector replay, AVX2 tonality per-bin loop, `cvtss2si` instead of software `rintf`,
        AVX2 maxabs / sum-of-squares checks, lock-step stereo `dc_reject`, AVX2 `pitch_downsample` and
        `celt_fir5`, itheta reuse in the theta RDO, branch-free sign restore and `bits2pulses`. Full
        SQAM (483 s): c10 64 kb/s 2556 -> 2031 ms, c5 128 kb/s 2237 -> 1894, speech 1154 -> 1055.
        Ahead of stock libopus on music; the AVX2 libopus still leads 1.15-1.28x. Randomised
        SIMD-vs-scalar unit tests (`simd_tests` in mathops, enc_bands, pitch, analysis); sampled
        sweeps: audio/silk/full `--both`, audio-music, hybrid, trans, ~13.4k configs, 0 differences.
        Note: profile with `perf` (works in cloud sessions: `apt install linux-tools-generic`,
        `/usr/lib/linux-tools/*/perf record`); callgrind instruction counts pointed at allocations
        and transforms, which are ~1% and ~3% of the wall time.
  - [x] **Encoder round 4: the AVX2 libopus lead (2026-12-05)**. An exact-kernels-only libopus
        (AVX2 series + stock order-changing kernels routed to C) gives plain-C packets and is the
        exact ceiling. Music: oxopus beats it by 10-15%; the AVX2 lead (1.2x) is entirely the
        non-exact kernels (PVQ search 35%, pitch xcorr 28%, inner_prod 18%, dual_inner_prod 13%).
        Speech: ported `NSQ_del_dec_avx2` as `DdLanes` (3-4 states in lanes, exact), warped
        autocorrelation per order: speech 1047 -> 857 ms (24 kb/s). Full `silk --both` sweep
        (55.7k configs) and sampled silk-st/hybrid/trans/audio/quick `--both`: 0 differences.
        2 states in lanes: no gain (kept scalar, as libopus).
  - [x] **Encoder stock x86 mode (2026-12-05)**: `set_stock_x86_kernels(true)` / `oxenc --stock-x86` /
        `OXOPUS_STOCK=1` runs the float kernels of a stock x86-64 libopus (AVX2+FMA dispatch) instruction
        for instruction (`arch/stock_x86.rs`) plus the `NSQ_del_dec_avx2` roundings that differ from its C;
        packets equal stock libopus 1.6.1 (`enc_ref_stock`, `tools/enc_sweep.sh <kind> --stock`): ~39k
        sampled configs (trans 8000, silk 4000, hybrid 2000, audio 2000, full 2000, all `--both`;
        audio-music 400, api 1500, quick), 0 differences. Full SQAM c10 64 kb/s 1772 ms vs 1740 for libopus
        + AVX2 series, 1983 plain mode, 2364 stock libopus. Shared wins (both modes): no trace copy of the
        input, lock-step prefilter |x| sums, fixed transient buffers, in-place preemphasis.
  - [x] Speech, warped autocorrelation (serial f64 recurrence): done 2026-12-07 on
        `perf/warped-autocorr-wavefront` (not merged yet), as the skewed wavefront in lanes this item
        predicted: all taps of one anti-diagonal `k + n = t` are independent, 4 per AVX2 op, anti-diagonals
        kept in registers (a first version through memory was bit-exact but not faster: offset loads of
        just-stored vectors defeat store forwarding). Kernel 5.1 -> 2.4 us at 24 taps x 240 samples;
        encode 60 s: hybrid 24k 447 -> 403 ms, SILK 12k 418 -> 385, music 128k 344 -> 332; bytes identical.
        Still open from this item: NLSF del-dec quant (see round 6).
  - [ ] **Encoder round 6: the gap to opus1 (planned 2026-12-07; speech first).** opus1 0.3.0 (pure Rust,
        `tools/cmp-rs`, `docs/BENCHMARKS.md` "Versus ropus and opus1") encodes 60 s of speech in 0.65-0.73x
        of oxopus's time after the wavefront (hybrid 24k 296 vs 403 ms, SILK 12k 250 vs 385) and music in
        0.91x (303 vs 332 ms). Decode is level. opus1 is only "correct", not bit-exact, on x86, so not every
        item below is open to us; each one is marked. Where the SILK-only 12k gap sits (10 s of speech,
        callgrind instructions, inclusive, oxopus after the wavefront vs opus1; 751M vs 516M in total):

        | part | oxopus | opus1 | gap | exact-compatible? |
        |---|---:|---:|---:|---|
        | NSQ del-dec quantizer | 304M | 174M | 130M | yes: integer arithmetic, see 1 |
        | tonality analysis | 51M | 19M | 32M | yes, see 3 |
        | warped autocorrelation | 72M | 44M | 28M | partly: opus1 runs SILK's fixed-point front end, we must keep the f64 one |
        | down-resampler (`down_fir`) | 39M | 25M | 14M | yes: SILK resampler is integer, see 4 |
        | Burg (`burg_modified`) | 46M | 38M | 8M | small, see 5 |
        | pitch analysis | 26M | 34M | -8M | oxopus is ahead |

        Ground rules for this round. (a) Instruction counts pick the suspects, `perf` + interleaved
        best-of-N picks the winners: callgrind overstated allocations several-fold in round 1 (7.6% memset vs ~1% of wall), and the wavefront cut
        its function's instructions 2.1x for -8..-10% wall. (b) Time with `tools/cmp-rs` `enc` and
        `app_bench`/`appbench` on the same `.f32`; speech mono 12k / mono 24k / `speech_long` stereo 32k
        plus SQAM 128k and 64k, pinned core, rounds alternated with opus1 (the VM is noisy, +-15% between
        single runs). (c) Keep an item if it gains at least 2% wall on one of those and nothing
        regresses by more than 1%. Smaller items are not dropped on that count alone, since several
        1-2% gains add up and wall time on this VM cannot resolve 1% in one run: judge them on a stable
        metric (instructions, or user cycles from `perf stat` on a pinned core, repeatable to ~0.1%) plus
        cost. A sub-2% item stays if it gains at least 0.5% in that metric, is small (about 30 lines), adds
        no new `unsafe` and no new kernel or code path, and is bit-exact; it is dropped (note in
        `docs/HISTORY.md`) if it needs any of those. After a batch of small items, compare the branch
        against its starting commit with 15 alternating rounds: the batch lands if the total gains at least
        2% wall; an item that costs more than 1% anywhere is removed from it. Instruction counts alone
        are not enough (see (a)): wall time confirms. (d) Bytes identical:
        `enc_sweep.sh quick --both` and `quick --stock` per commit, `silk --both` and `hybrid` sampled
        before merging.
    - **Status 2026-12-08** (i7-1370P, `tools/head2head.sh`, 60 s, exact mode vs opus1 at `8ff38d5`): speech
      24k 263 vs 228 ms (1.16x), SILK 12k 226 vs 196 ms (1.16x), music 128k 266 vs 234 ms (1.14x); fast mode
      0.89-0.92x of opus1 on music, 1.07x on speech; decode level except SILK 12k (1.08x). Landed: #65, #66, #72
      (item 1, partly), #71 (item 2), #67 (item 4), #73 (warped autocorrelation, strided layout), #70 (fast mode:
      SILK float analysis). Tried and dropped: see ENCODER_PLAN.md milestone 7, "Round 6 speech". Next: profile
      the music encode (exact mode, untouched this round); Burg (item 5); tonality (item 3).
    - [ ] **1. NSQ delayed-decision quantizer (`DdLanes` / `quantizer_lanes_avx2`, ~130M, the biggest
          item; ~55% of the instruction gap).** Partly done: #65 (coefficient vectors hoisted), #66 (pred
          row as one store), #72 (live `s_lpc` window, unrolled warped AR); left: opus1's history-by-index
          layout, a large rewrite. Already an exact port of `NSQ_del_dec_avx2` (3-4 states in
          lanes), so the question is why opus1's `quantize_subframe_avx2::<4, 24>` needs 0.55x of the
          instructions (about 1.3k vs 2.3k per sample at 12 kHz). Steps: (i) read both side by side and write
          down per-sample cost by phase (short-term prediction, shaping AR, LTP, rd/quantise, sort and
          select, state update); (ii) check whether our loops are specialised on LPC order (10/16), shaping
          order (12/16/24) and LTP (0 or 5) the way opus1's are (const generics), since runtime trip counts
          cost both unrolling and register allocation; (iii) check how `SMULWB`/`SMLAWB`-style 32x16 products
          are emulated (a 64-bit multiply and shift per lane is much dearer than `mulhi_epi16`-based or
          `_mm256_mul_epi32` forms) and whether per-state data stays in registers across the tap loops;
          (iv) lane layout: 4 states fit a 128-bit half, so check that two samples or two channels are not
          wasting the upper half. NSQ is integer arithmetic, so lane layout and the order of adds are free
          as long as every intermediate is the same wrapped 32-bit value; this is the one place where
          exactness does not stand between us and opus1's structure (stock mode's `NSQ_del_dec_avx2`
          rounding differences must keep matching). Expected: up to ~10% wall on speech if half the gap goes.
    - [x] **2. NLSF delayed-decision quantiser** (done: #71, four survivors' searches stepped together, branch-free pruning; -3.8% on speech by itself, -2.8% with #72) (left over from the speech item above; opus1 has it as
          `nlsf_del_dec_quant`, 27M in its profile; ours is inside `find_pred_coefs`, 158M inclusive).
          Profile `find_pred_coefs` by callee first (Burg, LPC -> NLSF, NLSF quant, NLSF -> LPC, LTP
          analysis); only the NLSF quant part is a candidate. Integer, so free to reorder.
    - [ ] **3. Tonality analysis (51M vs 19M; 6.8% of a speech encode, 8.4% of music).** `perf` first;
          from callgrind it is spread out: `downmix_and_resample` 17M (serial IIR, as in libopus; already
          listed under the CELT items), `compute_dense` / GRU, FFT and the per-bin loop (already AVX2).
          Exact trick for the dense layers: put independent *outputs* in lanes (each output keeps its
          serial sum order), not the terms of one sum. Independent of that, the existing "run it on another
          thread" item removes the whole cost from the critical path at c7+ and is the larger win; do
          that one first if both are wanted.
    - [x] **4. `DownResampler::down_fir` (39M vs 25M).** Done: #67, -3.0% wall on speech. The SILK resampler is fixed-point, so an AVX2
          FIR over 8 outputs with `mullo`/`madd_epi16` is exact whatever the order. Check what the current
          loop does (2 of the 8 taps per iteration?) before writing anything.
    - [ ] **5. `burg_modified` (46M vs 38M; the float version, so the sums keep their order).** Small; look
          at it only after 1-4, and only for lane-parallel independent sums.
    - [x] **6. aarch64** (moved to round 7, steps 3-4). The wavefront (and the AVX2 NSQ lanes) have no NEON version, so the Galaxy S10e
          encoder still runs the scalar kernels. Measure first with `oxenc` / `appbench` on the phone
          (scalar f64 chain: each tap is one dependent `fsub`, ~4 cycles on big cores, so a 24-tap sample
          is ~100 cycles); then a 2-lane `float64x2_t` wavefront (same anti-diagonal scheme, `vmulq_f64`/
          `vaddq_f64`/`vsubq_f64`, no `vfmaq`) mirrors the AVX2 one, with `arch/fast_neon.rs`-style test
          against the scalar loop. Keep `warped_autocorrelation_dyn` as the reference.
          (checked 2026-12-13) done in round 7 and in stock arm64 mode (#86-#88).
    - [x] **7. Per-frame allocation (calloc/memset), measured not assumed.** Already a TODO above (c0-c3
          buffers) with two warnings: `perf` gave ~1% wall where callgrind gave 7.6%, and a thread-local
          `mdct_forward` scratch was not faster. New data point: callgrind shows `calloc` at 4.7% of a
          stereo 128k encode (`encode_core` 1.9%, `Frontend::transform` 1.9%, `alloc_zeroed` 0.9%,
          `downmix_and_resample` 0.4%) and `memset` at 3% of SILK-only speech. Do this only if `perf`
          on the speech and music sets shows `memset`/`calloc` above 2% of cycles.
          (checked 2026-12-13) measured in round 8 and skipped: about 0.7% of ARM cycles.
    - [~] **8. Housekeeping from this round.** (a) `CLAUDE.md` still says "CELT encoder" in "What this is"
          and `(CELT only)` on the `encode` line; the encoder covers CELT, SILK and hybrid
          (PLAN.md Phase 8). (b) `docs/BENCHMARKS.md` quotes callgrind shares for `calloc`/`memset`; add the
          "overstates wall time" caveat from item 7. (c) Merge `perf/warped-autocorr-wavefront` and
          `bench/ropus-opus1`; re-run the opus1 and ropus rows after item 1 or any other round-6 change that
          lands, and update the README speed claim if the encoder ordering changes.
          (checked 2026-12-13) (a) and (b) done. (c) only partly: `bench/ropus-opus1` still has one commit not on `main` (`main` has `tools/cmp_opus1` instead), and the README speed table still dates from 2026-12-06.
    - Not worth retrying (reasons above): the wavefront through memory; porting opus1's fixed-point SILK
      front end (not bit-exact with libopus's float analysis); ropus (fixed-point, 2x slower on x86).
  - [x] **Round 7: aarch64 (planned 2026-12-09; steps 1-5 done 2026-12-09: #79-#84, #89, #90; 6-8 move to round 8).** Bring rounds 5-6 to ARM. On aarch64 every AVX2
        kernel without a NEON twin falls back to the scalar code, so the speech encoder (NSQ lanes,
        warped autocorrelation, `down_fir`) and parts of music (forward MDCT, PVQ argmax) run scalar
        there. opus1 is bit-exact *on arm64* and tuned there, so it is the bar; libopus plain C (built
        with `-ffp-contract=off`) is the reference, as on x86. Last numbers on ARM: Galaxy S10e
        2026-12-06 (BENCHMARKS.md), oxopus 8% ahead of libopus on encode, 11% on decode, before rounds 5-6.

        What already carries over (plain Rust, no work): `icwrs`/`floor_i32` masks (#76), NLSF grouped
        search (#71), NSQ loop exits and lane copy ranges (#66, #72 scalar parts), find_best_pitch
        early stop, tonality bins, the pitch front end, CELT FFT radix 3/4/5, IMDCT post-rotation,
        TDAC mirror, comb filter, PVQ scan with replay, spreading rotation (NEON since 2026-12-06),
        and fast mode's inner products / `lin_rec2` / `rot1` (`arch/fast_neon.rs`).

        Missing on NEON (x86 kernel -> where it runs, exact unless noted):

        | kernel (x86) | path | kind | NEON notes |
        |---|---|---|---|
        | `nsq.rs` `quantizer_lanes`, `short_prediction`, `per_state`, `warped_ar`, `copy_lane` | SILK enc | i32 | 4 states = one `int32x4_t`: the AVX2 kernels use 128-bit halves anyway |
        | `shape.rs` `warped_autocorrelation_strided` | SILK enc | f64 | 2 lanes (`float64x2_t`); round 6 item 6 |
        | `resample.rs` `fir_interpol` | SILK enc | i32 | `vmlaq_s32`, 8 taps = 2 vectors |
        | `celt/enc_bands.rs` `argmax_avx2` (#77) | CELT enc | f32 | `vdivq_f32` is IEEE; `vmaxvq_f32` gives the horizontal max in one op |
        | `fft_avx2` `mdct_fwd_pre_rotate` / `mdct_fwd_post_rotate` | CELT enc | f32 | mirror of `imdct_neon::mdct_post_rotate` |
        | `fft_avx2` `bfly2`, `bfly4_m1` (first stage, m = 1) | both | f32 | NEON skips m = 1 today |
        | `fft_avx2` `mdct_pre_rotate` | dec | f32 | IMDCT; post-rotation already NEON |
        | `silk/decoder.rs` `lpc_synth`, `silk/resampler.rs` `fir_batch` | SILK dec | i32 | the 12k decode gap to opus1 |
        | `flp.rs` `lpc_analysis_filter`, `mathops` `sumsq`, `celt/tone.rs` `tone_sums` | enc | f32 | small, lane-parallel |
        | `pred.rs` `burg_modified_fast`, `shape.rs` `warped_autocorrelation_wave_fma`, `deemph_fma` | fast mode | f32 FMA | `vfmaq`; last, no reference |

        Rules, as on x86: (a) float NEON lanes do the scalar operations in the scalar order, `vmulq` +
        `vaddq`, never `vfmaq` in exact mode (write the multiply and the add as
        separate `vmulq_f32` / `vaddq_f32`, as `celt/mdct/neon.rs` does); integer kernels may reorder freely as long as
        every intermediate is the same wrapped i32. (b) Each kernel gets a `*_matches_scalar` test
        next to the AVX2 one (CI's `ubuntu-24.04-arm` job runs `cargo test` and `OXOPUS_NO_SIMD=1`).
        (c) Keep an item if it gains >= 0.5% wall on the ARM bench below and the arm64 sweep passes.

        Steps:
    1. **Measurement on ARM first** (done: `arm-bench.yml`, corpus in the draft release). Turn the `exp/arm-profile*` experiments into a permanent
       `arm-bench.yml` (`workflow_dispatch`, inputs: two refs, workload). On `ubuntu-24.04-arm` it
       builds both refs plus opus1 (`tools/cmp_opus1`) and libopus plain C, checks packets are
       identical, prints `perf stat` instructions/cycles/branch-misses (paranoid -1 worked there)
       and 7+ interleaved timing rounds; plus a `perf record` top-20 for the head ref. Input: the
       SQAM/LibriSpeech slices can't be fetched by scripts, so Paul uploads one 30 s music + 60 s
       speech `.f32.zst` as a release asset (`gh release upload bench-corpus ...`) and the job
       downloads it; fall back to decoding `tests/data/*.opus` as `arm-profile` did. Add an arm64
       `sweep-quick` job (`setup_references.sh` must pass `-DCMAKE_C_FLAGS=-ffp-contract=off`:
       gcc contracts to FMA by default on aarch64 in GNU mode; check it does, or the reference
       itself is wrong). The Galaxy S10e (`android-bench` branch) only confirms at the end of
       the round: a phone run per step is too slow a loop.
    2. **Baseline (done 2026-12-09, arm-bench run 48186262757 on main f281b8e, Neoverse-N2, 4 vCPU).**
       Same packets as plain-C libopus on all four configs. Median of 7 interleaved rounds, ms:

       | | libopus C | oxopus | oxopus fast | opus1 | oxopus / opus1 | x86 (i7-1370P) |
       |---|---:|---:|---:|---:|---:|---:|
       | enc music 128k c10 | 273.5 | 201.4 | 180.0 | 136.8 | **1.47** | 1.06 |
       | enc music 64k c10 | 225.3 | 155.4 | 137.1 | 101.1 | **1.54** | 1.09 |
       | enc speech 24k c10 | 686.2 | 654.4 | 646.9 | 318.7 | **2.05** | 1.16 |
       | enc speech 12k c10 | 614.0 | 586.4 | 582.1 | 283.8 | **2.07** | 1.12 |
       | dec music 128k | 56.2 | 46.6 | 46.1 | 42.3 | 1.10 | ~1.0 |
       | dec music 64k | 46.1 | 36.1 | 35.8 | 31.6 | 1.14 | ~1.0 |
       | dec speech 24k | 84.6 | 56.5 | 56.3 | 48.8 | 1.16 | ~1.0 |
       | dec speech 12k | 34.4 | 30.5 | 30.5 | 23.1 | 1.32 | 1.07 |

       Instructions (3 reps): speech 24k oxopus 19.3G vs libopus 17.4G vs opus1 8.1G (oxopus runs
       *more* instructions than plain C here: the scalar fallbacks of the AVX2 lane kernels);
       music 128k 5.1G vs 6.6G vs 3.7G. Profiles: speech `SilkEncoder::encode` (NSQ inlined) 37-43%,
       `frame::analyze` (warped autocorrelation inlined) 18%, `lpc_analysis_filter` 6%,
       `find_pred_coefs` 6%, Burg 4%, `down_fir` 2.4%; music 128k `quant_partition` 29% (16% on
       x86: no NEON argmax), `encode_core` 20%, `compute_theta` 5%, `pitch_xcorr` 4.7%, FFT 4.2%,
       tonality 3.7%, `downmix_and_resample` 3.6%, `mdct_forward` 2.8%. Order stands: speech
       (steps 3-4, plus `lpc_analysis_filter`) first, then music (step 5).
    3. [x] (#80) **SILK encoder (speech), integer NSQ lanes.** Port the five `nsq.rs` kernels together (they
       share the lane layout). `SMULWB(a, b)` is one exact `vqdmulhq_s32(a, b16 << 15)`: doubling
       high half = floor(a*b16 / 2^16), and it can't saturate since |b16 << 15| <= 2^30 (x86 needs
       `mul_epi32` + shifts). `SMULWW`/`SMLAWT` build on that per libopus's macros; the test covers
       extreme values. Then `fir_interpol`. Expected: the largest gain of the round (on x86 these
       kernels were most of the speech work of round 6).
    4. [x] (#81, plus `lpc_analysis_filter` #82) **Warped autocorrelation, f64 x 2.** The strided layout of #73 with NV vectors of 2 lanes;
       the kernel was throughput-bound on x86, so check the S10e/Neoverse f64 add throughput before
       picking NV. Replaces round 6 item 6.
    5. [x] (#83 argmax, #84 MDCT rotations / tone sums / `dots8`, #89 FFT first stages and per-stage twiddles, #90 down-mix) **CELT encoder (music).** `argmax` (#77) with the same 2^-20 guard and fallback to
       `scan_neon` (NaN: `vmaxq_f32` propagates NaN where `maxps` does not; the guard's compare is
       false on NaN either way, keep the test with NaN inputs); forward MDCT rotations; FFT first
       stage; then `sumsq`/`tone_sums`/`lpc_analysis_filter` if the profile still shows them.
    6. **Decoder.** `lpc_synth`/`fir_batch` (SILK 12k), IMDCT pre-rotation, FFT first stage
       (shared with 5).
    7. **Fast mode** last: `vfmaq` versions of the Burg, warped-autocorrelation and de-emphasis
       kernels, covered by `fast_mode_close_to_exact` / `fast_mode_speech_close_to_input` on the arm
       runner. Not worth doing if steps 3-6 leave exact mode level with opus1 on ARM.
    8. **Confirm on the phone** (`android-bench`: oxopus exact/fast, libopus plain C/NEON,
       FFmpeg; add opus1), update the Galaxy S10e table in BENCHMARKS.md.
    - **What opus1 matches on arm64 (checked 2026-12-09).** Not plain-C libopus: on ARM it
      reproduces the default, FMA-contracted builds (its FFT is `fused::fcma`), a looser and
      cheaper target than oxopus's FMA-free exact mode. On x86-64 opus1 is not bit-exact at all.
      opus1 is tuned ARM-first (Apple M4, Cortex-A55/A76 rounds); oxopus x86-first. Same 30 s
      music clip, 128k c10, one pass: x86 oxopus 1.81G vs opus1 1.57G instructions, ARM 1.68G vs
      1.18G. The ARM gap (thousands of 100k-instruction samples): band quantisation 6.98 vs 5.85,
      MDCT+FFT 1.66 vs 0.73 (on x86 our MDCT is the cheaper one), tonality analysis ~1.46 vs ~0.75
      (`downmix_and_resample` 0.75 vs 0.19), pitch pre-filter ~1.28 vs ~0.87, tone detection
      0.55 vs 0.74. Both arches: zero-filled `Vec`s every frame and zeroed scratch arrays (~10% of
      x86 instructions under callgrind, ~1% on ARM).
    - [x] **Stock arm64 mode (#86)**: `set_stock_x86_kernels(true)` / `OXOPUS_STOCK=1` on aarch64
      reproduces libopus as clang builds it by default (`-ffp-contract=on`, NEON intrinsics), the
      build opus1 matches: every `a * b + c` clang contracts within one C expression is fused
      (LHS product first; vectorized reductions unfused with a fused scalar tail), the NEON
      kernels of `pitch_neon_intr.c` / `celt_neon_intr.c` ported (`arch/stock_arm.rs`), FFT butterflies
      on NEON with fused lanes. Reference `references/bin/enc_ref_arm` (`tools/setup_arm_refs.sh`),
      check `enc_sweep.py <kind> --stock-arm` (under qemu: `OXOPUS_SWEEP_EMU`), and on real hardware
      `arm-bench.yml` (clang 18, Neoverse-N2). Exact mode unchanged and not slowed (hot functions
      take a `const F: bool` chosen once per call). A different clang major version may differ.
  - [x] **Round 8: the ARM gap to opus1, music first (planned 2026-12-09, closed 2026-12-11).** Supersedes the old
        "remaining CELT items" list (`dots8` done in #84, `downmix_and_resample` in #90).

        **Where things stand** (main after #90; `arm-bench.yml` run 48347495160, Neoverse-N2, median
        of 7 rounds). Exact mode / opus1: music 128k 1.36x, 64k 1.42x, speech 24k 1.50x, 12k 1.48x;
        decode 1.10-1.32x (round 7 numbers, decoder untouched since). Stock arm64 mode / clang
        libopus: music 0.82-0.85x, speech 0.94-0.98x. All packets identical to their references.

        **Why the gap is ARM-sized** (details in the round 7 bullet "What opus1 matches"): opus1 is
        tuned ARM-first and matches the FMA-contracted build there (one `fmla`/`fcmla` where exact
        mode needs two or three instructions); oxopus was tuned on AVX2. Same clip, one pass:
        oxopus runs about the same instruction count on both architectures, opus1 25% fewer on ARM.
        Read `~/.cargo/git/checkouts/opus1-*/8ff38d5/docs/guide/08-performance.md` ("What made
        the code fast", "What was tried and did not help") before starting an item: it names the
        technique and the measured gain for most of the rows below.

        **The gap by area** (music 128k c10, 30 s, one pass; `perf record -e instructions:u`,
        samples of 100k instructions; oxopus exact 15,123 total, opus1 11,761):

        | area | oxopus | opus1 | what opus1 does |
        |---|---:|---:|---|
        | `encode_core` self (everything inlined into it) | 3,424 | ~2,800 (`CeltEncoder::encode` 1,907 + `encode_frame` 332 + `encode_impl` 546, the last incl. the analysis) | not split yet: step 1 |
        | band quantisation: `quant_partition` 3,379, `compute_theta` 962, `quant_band(_stereo)` 755, hadamard 190, `RangeEncoder::uint` 155 | ~5,440 | ~5,300 (`alg_quant_with` 1,639, `pvq_place_pulses` 1,614, `quant_partition` 992+274, `quant_band_stereo_rdo` 435, haar/hadamard 360) | pulse check and next-pulse search in one loop, 5 instructions per pulse; theta RDO without the decode of the bands back to audio |
        | spreading rotation: `rotate_stride1` 579, `exp_rotation1` 264, `exp_rotation` 197, `neon_rot_backward` 79 | 1,119 | 307 (`exp_rotation1`) | strides 1-3 with the carried values in locals (`exp_rotation1_carry::<S>`), NEON for strides >= 4, cosines cached |
        | pitch pre-filter: `pitch_xcorr` 814, `inner_prod` 221, `pitch_search`/`find_best_pitch` 183, `comb_filter_oop` 180 | ~1,400 | ~920 (`coarse_xcorr` 357 + `skew_change` 51, `pitch_search` 118, `pitch_downsample` 79, `inner_prod_many` 74, `comb_filter` 116) | 64 lags per pass sharing each window load, steady loop in `asm!` |
        | forward MDCT (`mdct_forward`, fold and rotations) | 552 | 263 | NEON fold; FFT `fcma` |
        | FFT (`fft_impl`) | 435 | 488 | level since #89 |
        | tonality analysis (`tonality_analysis` 525, `compute_dense` 124, GRU) | ~700 | inside `encode_impl` 546 | NEON window, bins, activations |
        | down-mix (`downmix_and_resample`) | 226 | 190 | level since #90 |
        | tone detection | 288 | 701 | oxopus ahead |
        | `dc_reject` | 133 | in `encode_frame` | |

        Stock arm64 mode has its own scalar leftovers (B stock, same run, 15,922 total):
        `exp_rotation1_fma` 1,314 (the generic loop: no carry, no NEON), `tone_lpc_fma` 1,155 (exact
        mode's `tone_detect` is 288), `mdct_forward` 749 (exact 552: the fused fold and rotations
        are scalar).

        **Method.** Timing and packets: `gh workflow run arm-bench.yml --ref main -f a=main -f
        b=<branch> -f rounds=7` (about 10 min; results in the job log: "Same packets", "Timing",
        "Instructions per function, opus1 and B" with lists `o1`, `bx` = B exact, `bs` = B stock,
        and "Instructions per function, A vs B"). x86 instruction counts per function: `cargo build
        --profile profiling --features devtools --bin appbench` then `valgrind --tool=callgrind
        target/profiling/appbench <clip> 2 128000 10 audio cvbr 1` and `callgrind_annotate`
        (valgrind counts `rep stosb` per byte, so memset looks bigger than it is). The CI clip is
        the draft release "bench corpus (CI only)": `gh api repos/redapple/oxopus/releases`, asset
        `music_30s_s.f32.zst` (decompress with python `zstandard`, no `zstd` here). Correctness
        under qemu as in round 7 (`OXOPUS_ENCPKTS`, `OXOPUS_SWEEP_EMU`, `OXOPUS_SWEEP_EMU_REF=""`
        for exact against the x86 `enc_ref`, `--stock-arm` for stock). Keep rule (c): >= 0.5% wall
        on the ARM bench, sweeps pass in exact and stock arm64 mode, x86 not slower.

        **Steps** (music first; each a PR):
    1. [x] **Split `encode_core` on ARM** (`plan/p9-r8-split`: `tools/perf_inline.py` and an
       `arm-bench` step that profile B and opus1 with line tables and attribute each sample to
       its inline chain; run 48356341665, music 128k c10, samples of 100k instructions, B exact
       15,123, opus1 11,785, gap 3,338). Inside `encode_core` (3,375): `Frontend::prepare` 1,047
       (transient analysis 585, pre-emphasis / clip / `maxabs` glue ~440), `run_prefilter` 1,037
       (`remove_doubling` 555, `pitch_downsample` 208, `abs_sums` 151, `pitch_search` 111),
       `tf_analysis` 674 (`haar1_slice` 340, `l1_metric` 226), inlined `quant_all_bands` 208,
       `compute_allocation` 113, the rest (dynalloc, spreading, stereo, fine energy, trim) under
       100 each and level with opus1. opus1's `CeltEncoder::encode` (1,957): transient 934,
       `run_prefilter` 327, `tf_analysis` 152, pre-emphasis + `max_abs` 106.

       Gap by area, inline and out-of-line parts together (B exact / opus1):

       | area | B | opus1 | gap |
       |---|---:|---:|---:|
       | pitch pre-filter: `remove_doubling` 555 + `inner_prod` 221, `pitch_xcorr` 832, `pitch_downsample` 208, `abs_sums` 151, `pitch_search` + `find_best_pitch` 296, `comb_filter_oop` 181 | ~2,460 | ~1,200 (`skew_steady`/`skew_change` 411, `pitch_search` 135, `comb_filter` 112, `pitch_downsample` 99, `sum_abs` 76, `inner_prod_many` 62, glue ~300) | ~1,260 |
       | spreading rotation (`rotate_stride1`, `exp_rotation1`, `exp_rotation`) | 1,051 | 380 | ~670 |
       | `tf_analysis` | 674 | 152 + part of `haar1` 130 | ~450 |
       | pre-emphasis, clipping, `maxabs` in `prepare` | ~440 | ~106 | ~330 |
       | forward MDCT | 542 | 269 | ~270 |
       | band quantisation, `compute_theta`, rest | | | ~1,200 |
       | transient analysis / tone detection / `dc_reject` (oxopus ahead) | 585 / 312 / 134 | 934 / 719 / 277 | -900 |

       Allocation (`malloc`, `calloc`, `cfree`, `realloc`, `memcpy`) is about 70 samples (0.5%)
       on ARM: step 2 drops to the end. opus1's NEON `l1_metric` adds `|x|` in four lane sums, a
       reassociation clang does not make (its test checks its own lane order): exact mode keeps
       the serial sum, only the Haar steps and the copies can go. New order: 5 (pre-filter), 3
       (rotation), `tf_analysis` (NEON `haar1` for every stride, the copy, `|x|` and Haar step in
       one pass, the serial sum kept), the `prepare` glue, 4 (MDCT), 6, 7, 8, 9, 2.
    2. **Per-frame allocations and zero-filling** (both arches). x86 callgrind: `calloc` from
       `encode_core` (7,314 calls per 30 s) and `Frontend::transform` (3,716), plus zeroed scratch
       arrays in `mdct_forward`, `find_best_pitch`, the tonality analysis and `tone_sums_*`. Move
       the `vec![0.0; ..]` buffers into the encoder state (allocated once, sized for 20 ms stereo),
       and drop zero-fills of buffers that are overwritten before they are read. The 2026-12-05
       handoff notes a thread-local scratch for `mdct_forward` was not faster on x86: measure on ARM
       too, where the trade-off differs.
    3. [x] (#95) **Spreading rotation.** Register-carried loops for strides 1-3 and NEON lanes for
       stride >= 4 in stock arm64 mode (`rotate_carry::<S, F>`, `rot4::<F>`): stock music 128k
       185.2 -> 180.0 ms (-2.8%), 64k -2%, exact unchanged. In exact mode the rotation is bound by
       the dependent mul + add chain of one band (about 5 cycles per element and pass; opus1's
       fused chain is 4), and the stride-1 loop already carried its value in registers; what is left
       (`rotate_stride1` 243 + `exp_rotation1` 96 + `exp_rotation` 71 cycle samples vs opus1's 132)
       needs independent chains: B > 1 blocks in lock-step (transient frames only), or the next
       band's rotation overlapped with this band's `op_pvq_search` (the out-of-order window is too
       small for that today). The `rotation_coefs` cache (TLS `RefCell`) is about 20 samples.
       Caveat for profiling: the `B_enc_lines` build inlines the rotation into other functions
       (79 samples against 410 in the release build), so take per-function numbers from the release
       build and use `perf_inline.py` only for `encode_core`.
    4. **Forward MDCT fold.** NEON for the windowing/folding loops of `mdct_forward_n` (exact:
       `vmulq` + `vaddq` per lane; stock: `vfmaq` in the places `mad::<F>` marks), and the
       pre/post rotations with `F` (today `!F` skips NEON in stock mode).
    5. **Pitch cross-correlation.** opus1's ARM kernel holds 64 lags in 16 sums and lets groups
       of lags share each window load (1,319 ns vs 7,921 ns for 240 x 244 on Apple M4). Exact
       mode needs each lag's sum in serial order: a kernel that computes many lags at once with
       one serial chain per lag is still exact. Stock mode must keep `celt_pitch_xcorr_float_neon`'s
       lane scheme (`arch/stock_arm.rs`).

       **Pre-filter, done so far** (cycle profiles, run 48364106466: B exact 6,363 cycle samples,
       opus1 4,683; pre-filter about 580 of the 1,680 gap): #93 fine pass of `pitch_search` as lag
       blocks of `pitch_xcorr` (`pitch::inner_prod` was 136 cycle samples; B/A 0.982 / 0.977 music
       128k / 64k), #94 NEON/AVX2 constant part of `comb_filter_oop` and NEON `abs_sums` (0.991 /
       0.989). What is left is mostly structural in exact mode: `pitch_xcorr` (285) runs two
       FP-pipe operations per 4 lag-terms (mul + add), against one `fmla` in opus1, and is near
       that floor; the `remove_doubling` dot products (`dots8`, ~110) need a 4x4 transpose per
       16 terms to keep each lag's sum serial, where clang libopus and opus1 use
       `dual_inner_prod_neon`'s lane-reassociated sums. Open: run `remove_doubling`'s 512-step `yy`
       chain inside the `dots8` loop (opus1 does this, round 7 of its guide; <= 0.5%), and the
       stock arm64 `pitch_xcorr` (260 cycle samples, same as exact: one lag per two `fmla` chains,
       where opus1's ~136 shares window loads across lags).
    6. **Band quantisation.** Study opus1's `pvq_place_pulses` (the per-pulse check in 5
       instructions, the next pulse placed in advance) and `quant_band_stereo_rdo` /
       `compute_theta`; port what keeps the bits. `compute_theta` alone is 962 vs opus1's theta
       work inside `quant_band_stereo_rdo` (435).
    7. **Stock arm64 leftovers.** `tone_lpc_fma` on NEON (fused lanes; exact mode's
       `tone_sums_neon` shows the layout), plus whatever steps 3-4 leave.
    8. **Speech (part B).** Exact speech is 1.48-1.50x opus1 after #80-#82; `nsq_del_dec_lanes`
       is 35% of speech 24k. opus1 keeps the shaping filter of all states in NEON registers with
       no data-dependent branches in the sample loop (and pins the 6 packed vectors with an empty
       `asm!`, round 8 of its guide). Profile first (`arm-bench`, speech configs).
    9. **Round 7 leftovers.** Decoder (`lpc_synth`/`fir_batch` for SILK 12k, IMDCT
       pre-rotation), then confirm on the phone (`android-bench`) and update BENCHMARKS.md.

        Out of scope here: FCMA (`fcmla`) in exact mode (it fuses; stock mode only, and its
        intrinsics need `asm!` on stable Rust), and anything that changes exact-mode bits.

        **Round 8 results (2026-12-11; ARM runner, median of 7, B/A against the main before
        each PR, packets identical to libopus and to clang libopus every time):**

        | PR | change | music 128k / 64k | speech 24k / 12k | decode |
        |---|---|---|---|---|
        | #96 | `tf_analysis`: NEON `haar1` (strides 1, 2, 4k), per-level L1 sums run side by side | 0.977 / 0.974 | n/a | |
        | #97 | `argmax_neon` tail: index and runner-up from parallel reductions (no store/load) | 0.972 / 0.982 | unchanged | |
        | #98 | `rate::bits2pulses`: 3-level 4-way search (shared with the decoder) | 0.997 / 0.998 | unchanged | 0.982 / 0.984 |
        | #99 | analysis: NEON down-mix ahead of the 24 kHz allpass resampler | 0.991 / 0.989 | 0.995 / 0.993 | |
        | #100 | analysis: NEON max/min scan for `is_digital_silence32` | 0.993 / 0.990 | 0.995 / 0.995 | |
        | #102 | NSQ lanes: delay lines move by a `column[state][slot]` table instead of copying five 40-row arrays (what opus1 does); aarch64 `copy_lane` as one `TBL` per row | 0.999 / 1.000 | 0.938 / 0.935 | |
        | #103 | NSQ aarch64: per-subframe `c << 15` tables, `vqdmulhq_n_s32` per tap in short prediction and the warped filter | 1.002 / 1.002 | 0.988 / 0.986 | |

        Exact mode / opus1 now: music 128k 1.23x, 64k 1.27x (from 1.36x / 1.42x); speech 24k / 12k
        about 1.35-1.37x (from 1.50x / 1.48x). Stock arm64 follows (music about 1.24x / 1.31x).

        **Tried and not kept** (numbers in `HISTORY.md`): reciprocal estimate instead of
        `vdivq_f32` in the pulse search (slower); block-store update of `y` in the pulse search (no
        change); the two `remove_doubling` `yy` changes (instructions -0.5%, wall time -0.1%);
        NSQ `copy_lane` alone as `TBL` (neutral); branch-free survivor replacement, always copying
        (speech +2-3% slower, still +1.6-2.0% with `s_ar2` moved by lane index); `s_ar2` by lane
        index (`TBL` on every old row, neutral). Measured and skipped: per-frame allocations (28
        calls, 87 KB per music frame, `malloc` + `calloc` + `free` about 0.7% of ARM cycles, ceiling
        under 1%); forward MDCT (3.0% of encode cycles, the fold about 1.1%).

        **What is left, with measured shares of encode cycles:** music: `pitch_downsample` about
        1.2%; `alloc_trim_analysis` closure 0.7%; `compute_gru` and `unmask_metric` about 0.5% of
        instructions each; the rest of `tonality_analysis_f` about 1%; `pitch_xcorr`, the rotation
        and `remove_doubling` are bound by serial sums in exact mode (see above). Nothing is above
        about 1% any more, so each remaining item is below the 0.5%-per-PR bar after noise on its
        own. Speech: the NSQ is still about a third of the cycles (`quantizer_lanes` self 21% of
        it, `per_state_neon` 15%, the warped filter about 20%) and what separates it from opus1 is
        instruction count in the per-sample arithmetic, not the survivor bookkeeping. opus1 gets
        it from sample loops specialised per state count and shaping order; porting that is one
        large change worth an estimated 2-4% of speech, not attempted. Round 7 decoder leftovers
        and the stock `tone_lpc_fma` NEON are unmeasured (the decoder part was done in round 9,
        below). **Round 8 is closed unless one of those is picked up.**

        **Round 9: the ARM decoder (2026-12-11; ARM runner, median of 7, B/A against the main
        before each PR, decoded output checked by the bit-exact tests under qemu aarch64):**

        | PR | change | decode speech 12k / 24k | decode music 128k / 64k |
        |---|---|---|---|
        | #106 | SILK resampler: NEON polyphase FIR batch (the AVX2 batch had no aarch64 version) | 0.936 / 0.967 | 0.997 / 0.997 |
        | #109 | SILK: NEON `lpc_synth` (taps 2.. off the recurrence chain) and `lpc_analysis_filter` (eight outputs per step) | 0.929 / 0.966 (0.990 / 0.995 for `lpc_synth` alone) | 1.002 / 1.004 |
        | #110 | IMDCT: NEON pre-rotation with the bit-reversed scatter (stride 1) | 0.998 / 0.989 | 0.986 / 0.982 |

        Decode / opus1 (exact mode): speech 12k 1.24x -> 1.02x, speech 24k 1.10x -> 0.99x, music
        128k 1.07x -> 1.04x, 64k 1.11x -> 1.07x. (#107 was stacked on #106's branch and merged
        into it, so it re-landed as #108/#109.)

        **What is left in the decoder is arithmetic, not layout.** Inline-aware, opus1's inverse
        MDCT is 5.3% of music decode against our 16.8% (about 12% after #110), with 3x fewer
        instructions, but its FFT on aarch64 is the fused one (`kiss_fft.rs` `Fused`, `fmla`): it
        matches the clang libopus, as our stock arm64 mode does, not the plain-C float build the
        exact-mode decoder must equal. The same holds for de-emphasis (`m = c * (x + m)` is one
        `fmla` in the chain for opus1, a dependent add and multiply for us; the two stereo
        channels already run side by side) and the comb filter. A 4-wide FFT layout would still
        have to keep every butterfly's separate multiply and add, so it would save loads and
        stores, not the instruction count that opus1 saves by fusing; not attempted. Remaining
        shares of music decode: FFT stages about 9%, de-emphasis about 6.6%, `quant_partition`
        and PVQ about 40% (already close to opus1's `alg_unquant` + `quant_partition`).
        **Round 9 is closed.** A decoder fast mode (FMA, like the encoder's) would be the way to
        close the rest; it is out of scope for the bit-exact contract.
  - [x] **Decoder fast mode on aarch64 (2026-12-11, PR #112)**: `set_fast(true)` now runs the
        decoder under a `DecFast` kernel mode: stock-arm64 fused FFT butterflies and spreading
        rotation, plus fused NEON IMDCT pre/post rotation, TDAC mirror, comb filter and a
        two-lane fused de-emphasis (the NEON kernels are const-generic over the fused flag, so
        exact mode is unchanged). ARM runner, decode time over opus1, exact -> fast: music 128k
        1.059 -> 1.026, music 64k 1.091 -> 1.048, speech 24k 1.030 -> 1.012, speech 12k 1.093
        -> 1.092 (SILK has no FFT). SNR vs exact 140 dB; exact output and stock encoder output
        still identical to libopus / clang libopus. Fast mode closes about two thirds of the
        music gap; the last 3-5% is not arithmetic (band decoding, PVQ).
  - [x] **Encoder round 5 (2026-12-05)**: `tone_detect` takes every retry delay from eight shared
        AVX2 lanes (PR #26, both modes, test `tone_tests_avx2`). Stock mode now level with the AVX2
        libopus on a 12-track, 4291 s music set (c10: 64/80/128/160/192 kb/s = 15083/17182/21227/23862/25229 ms
        vs 15097/17347/21455/24278/25414). No encoder item left above 3%.
  - [x] **Encoder last pass (2026-12-05)**: `find_best_pitch` stops at the last positive xcorr,
        runs the `syy` recurrence as plain adds (redone with the 1.0 clamp if any step goes below
        it) and scans eight lags per AVX2 op with serial replay after a hit (test
        `find_best_pitch_matches_scalar`): 1.45% -> 0.90% of a c10 encode, ~1% wall time at c10,
        ~3% at c5 (plain), bytes identical in both modes. Checked and dropped: the remaining
        copies (theta-RDO save/restore, as libopus; ~0.2% removable), the forward MDCT (already
        AVX2; scalar fold loop 0.55%), `exp_rotation` stride 1 (3.5%, a mul+add latency chain
        per element, no exact reordering). `OXOPUS_STOCK=0` now means off in `appbench`/`encpkts`.
  - [x] **EXPERIMENTAL: encoder fast mode (2026-12-05, PR #29)**. Opt-in, off by default, not checked against any reference; not part of the bit-exactness contract. `set_fast(true)` /
        `OXOPUS_FAST=1`: stock kernels + FMA stride-1 rotation (blocked scan for bands >= 32) +
        blocked linear-recurrence scans (`fft_avx2::lin_rec2`) for the transient high-pass and
        masking recursions and the analysis down2 allpasses, reassociated sums/max. 483 s music,
        c10, mean of 8: 64/128/192 kb/s exact 2015/2809/3258 ms, stock 1779/2476/2866, fast
        1670/2316/2721 (17% under exact, 4-6% under stock). Instructions (callgrind, 60 s):
        fast -10.5..-13% vs exact, only -2.5% vs stock (the scans add work; the gain is latency).
        Decoded audio vs input identical to 0.01 dB; fast diverges from exact as much as stock
        libopus does (36-38 dB SNR between decodes) and from stock by 73 dB. `dc_reject` as a
        scan was slower than the exact two-channel lock-step loop (dropped); scans for bands < 32
        slower than FMA.
  - [x] **Decoder, high bitrates (goal met 2026-12-14, no code change).** Planned as
      the one place oxopus was not clearly ahead. Re-measured on `main` at 3166c2a (x86 Xeon VM, FFmpeg 6.1 / libavcodec 60.31,
      8 CD tracks, hard CBR, exact mode, best of 5): oxopus ahead of FFmpeg by 13% at 64 kb/s,
      11% at 128k, 5% at 192k, 2% at 256k and 384k (decode time). The >= 3% goal at 192k is met.
      Different machine, music and FFmpeg build from the figures below, so the change since then
      is not all attributable to oxopus. Steps 1-4 not done.
      Original measurement and plan: same music
        set, 128 kb/s packets, exact mode, ms: 64 kb/s oxopus 4227 vs FFmpeg 4475 (-6%); 128k 5912 vs
        6112 (-3%); 160k 6900 vs 6988 (-1%); 192k 7572 vs 7546 (+0.3%, noise-level, trend real).
        perf at 128k: `quant_partition` 47%, `decode_frame_ec` 15%, `compute_theta` 13%, range
        decoder 5%, `quant_band` 4%, transforms ~8%. Goal: stay >= 3% ahead of FFmpeg at 192 kb/s,
        bytes unchanged (`cargo test --release`, 1.65 GB cmp vs `refdec` on the music set).
        Steps, each measured at 64 and 192 kb/s before keeping it (drop if < 1%):
    1. perf annotate `quant_partition` at 192 kb/s: split time between `alg_unquant`/CWRS
       (`celt/vq.rs`), `exp_rotation`, `renormalise_vector`, folding and the range decoder. Write the
       split here before changing code.
    2. Cheap wins first: CWRS `pvq_u/v` row lookups hoisted per band (K and N are fixed within a
       band), `ec_dec_bits`/`uint` fast path when the range has >= 16 bits of headroom,
       `exp_rotation` strides 2-3 in AVX2.
    3. If steps 1-2 leave a serial chain dominating: the speculative two-pass split. Pass 1 runs the
       range decoder only (theta, pulse counts, CWRS indices: only bit budgets depend on earlier
       bands, never on the shape values); pass 2 expands the indices of two bands in lock-step
       (overlaps the per-dimension dependency chains), then does folding, spreading, renormalise
       and anti-collapse. Exact by construction. It is a large `unsafe` rewrite of the core
       band loop (aliasing as in libopus), so keep the single-pass path behind a flag until the
       full test suite and the 1.65 GB comparison pass, and do it after Phase 10 only if the
       generic band coder allows both passes to share code.
    4. Fuzz (`decode_packet`) and run `cargo test --profile fuzz` before merging.
  - Encoder fast mode: its kernels were removed on 2026-12-22, once stock mode had caught up with
    them; `set_fast(true)` is now a preset over stock mode and, on aarch64, the fixed-point SILK
    analysis. Numbers in `docs/HISTORY.md`.

**Since round 9** (details in the PR descriptions and `HISTORY.md`):

- #116, #117: stock arm64 encoder: shared tone sums, NEON forward-MDCT rotations, wider pitch
  xcorr, stereo `dc_reject`, NEON pitch downsample. Music 128k stock time over opus1 1.20x -> 1.15x.
- #118: aarch64 resampler runs four inner products side by side (resampling time -40%).
- #120: AVX2 SILK `lpc_analysis_filter` in the decoder (SILK and hybrid decode 2.4-3.8% faster).

## Phase 10: merge the band coders (last)

- [x] (2026-12-07) `quant_partition` is one generic function in `celt/bands.rs` (`PartitionCoder` trait,
      implemented by the decoder and encoder `Ctx`). Checked: tests, 300 encoder configs byte-identical to
      main (`appbench` over `corpus/syn`, mono/stereo, cx 5/10, cbr/vbr), decoder speed unchanged
      (stereo64: 1031-1052x realtime before and after). The libopus sweeps need network and were not run here:
      run `tools/enc_sweep.sh quick --both` before merging.
- [x] `quant_band`, `quant_band_stereo`, `quant_all_bands` kept as two ports (the plan allows it). The
      encoder transforms X as well as the lowband, only resynthesises when asked, and runs the theta RDO with
      save/restore; the decoder transforms just the lowband and post-processes X. A single body would be the two
      joined by `if encoder` branches, harder to read and to check against libopus than two literal ports.

## Phase 11: release (first public version, 0.1.0)

Goal: someone who has never seen this repo can `cargo add oxopus` or
`cargo install oxopus`, read a README that fits on two screens, know the
license, and trust what the numbers mean. Audit of 2026-12-05 (main at `d33511c`)
found these gaps; each item below closes one.

Ground rules for this phase: **no behaviour change** to decoder samples or
encoder bytes (CI sweeps and `cargo test` must stay green after every step);
API narrowing is the only breaking change and happens once, before 0.1.0;
experimental modes stay labelled experimental.

**Decisions for Paul (block the matching steps):**
- License and copyright holder (step R1). The code is a port of libopus,
  libopusenc and the speex resampler (all BSD-3-Clause), so it must carry their
  notices; the proposal is BSD-3-Clause for oxopus with the upstream notices in `NOTICE`.
- Crate name `oxopus` on crates.io: the sandbox cannot reach crates.io, so check it
  by hand (`cargo search oxopus`, or try the publish dry-run on your machine).
- Whether the repo goes public as-is: `redapple/oxopus-assets` (corpus) stays private, so the
  full sweeps are only reproducible with your corpus (see R6).
- Support policy to write in the README: best-effort, bit-exactness bugs are always in scope.

### R1. Legal and metadata (blocking everything else)

Done: #114 (LICENSE, NOTICE, metadata) and #115 (MSRV 1.88, `cargo doc -D warnings`).

- [x] `LICENSE` file (none exists today although `Cargo.toml` says `BSD-3-Clause`), `NOTICE` with the
      Xiph.Org / Skype / Broadcom / Mozilla copyright notices for the ported libopus code, the
      libopusenc and speex-resampler parts (`opusenc/resampler.rs`, `opusenc/writer.rs`), and the generated tables
      (`celt/modes.rs`, `celt/tables.rs`, `silk/tables.rs`, `celt/pvq_table.rs`, `analysis/tables.rs`). Add a short
      header to each ported source file naming the libopus file it mirrors.
- [x] `Cargo.toml`: `repository`, `readme`, `keywords`, `categories` (`multimedia::audio`,
      `multimedia::encoding`), `rust-version`, `documentation` (docs.rs default), better `description`
      (it still says "decoder"; now: Opus decoder and encoder, bit-exact with libopus, no dependencies),
      `exclude`/`include` so only `src/`, `tests/` (+ `tests/data`), docs and licenses ship. Today
      `cargo package` is 244 files / 12.4 MiB because it picks up my untracked `target-v3/`; add it
      and the stray `IS_SANDBOX=1` file to `.gitignore`/delete them, and keep `tests/data` (2.6 MB) only
      if the packaged tests run from it (otherwise exclude and say so in the README).
- [x] MSRV: the code uses `as_chunks` (recent stable). Decide the floor (default: the stable that
      ships it), set `rust-version`, add a CI job on exactly that toolchain, and drop the stale
      `// keep MSRV low` allow in `tests/encoder.rs` if it no longer applies.
- [x] Fix the `cargo doc` warning (unresolved link to `i`) and add `RUSTDOCFLAGS=-D warnings cargo doc` to CI.

### R2. Public API (one breaking pass, before 0.1.0)

Today every module is `pub` (about 220 public items in 35 modules), including internals such as
`bands`, `vq`, `range`, `silk`, `fft_avx2`, `stock_x86`, `fuzzing`. Anything public is a promise.

- [x] (2026-12-24: `OpusDecoder`, `OpusEncoder`, `container`, `opusenc::writer`, re-exports at the root; `missing_docs` is on; the README's examples are doctests) Stable surface, documented with examples (doctests run in CI): `decoder::OpusDecoder`
      (+ `DecodeError`), `encoder::{OpusEncoder, EncoderConfig, Application, Bitrate, Bandwidth,
      ForceMode, RateMode, EncodeError}`, `ogg::{parse, OpusHead, OggOpus, OggWriter, write_opus}`,
      `packet::split`, `oggopus_enc` (the opusenc-compatible file writer behind `oxenc`).
- [x] (2026-12-07: `devtools` cargo feature) Everything else `pub(crate)`; what the dev bins, fuzz target and integration tests need goes
      behind a `#[doc(hidden)] pub mod internals` (or an `unstable-internals` cargo feature) so it is
      not part of the semver promise. Move `fuzzing.rs` under that gate.
- [x] (2026-12-24: no `String` errors left; `#[non_exhaustive]` on the error enums and `Application`) Errors: `impl std::error::Error + Display` for `DecodeError`/`EncodeError`; `ogg::parse` returns
      a real error type instead of `String`. Review the `#[non_exhaustive]` candidates (error and
      config enums).
      (checked 2026-12-13) done for `EncodeError`, `WriteError`, `DecodeError` and `ogg::parse`
            (`ogg::ParseError`); the `#[non_exhaustive]` review is still open.
- [x] (2026-12-24: `container::ogg::OggOpusDecoder`, `OpusDecoder::reset`) Decoder ergonomics that every user otherwise rewrites: a helper that applies pre-skip, output gain
      and end-of-stream trimming (granule position) over a parsed `OggOpus`, `OpusDecoder::reset`,
      and an honest doc line for the fixed 48 kHz stereo f32 output (no 8/12/16/24 kHz or mono output, no PLC).
- [x] (2026-12-24) Experimental surface is named as such in rustdoc: `OpusEncoder::set_fast` (a preset since 2026-12-22),
      `set_stock_x86_kernels` (stable, x86-64 AVX2+FMA only), decoder `set_fast`.
- [x] (2026-12-24: none) Dev dependency check: still zero dependencies (`cargo tree`), keep it that way.

### R3. Binaries people actually run

`cargo install oxopus` installs every `[[bin]]` (13 today: `decode`, `bench`, `dump`, `rawdump`, `andump`,
`encdbg`, `encpkts`, `appbench`, `encbench`, `silkunit`, `fuzzlite`, `encode`, `oxenc`).

- [x] (2026-12-24: `oxdec`; `decode`, `encode`, `bench` are behind `devtools`) User tools only: `oxenc` (exists; WAV in, opusenc-compatible file out) and a new `oxdec`
      (Ogg Opus in, 16-bit or float WAV out, pre-skip/gain/trim applied; `--raw` stays a dev option).
      Name them so they do not clash with common tools (`decode`, `bench`, `encode` are too generic).
- [x] (2026-12-07: all nine dev bins; `decode`, `bench`, `encode` stay until the user tools are renamed) All dev tools get `required-features = ["devtools"]` (feature off by default) so `cargo install` and
      `cargo build` skip them; CI builds with `--all-features`. Update `CLAUDE.md` and the README commands.
- [x] (2026-12-24) `--help`/`--version` and exit codes on `oxenc`/`oxdec`; clear errors for unsupported input (multistream,
      mapping family != 0, sample rates other than what `oxenc` resamples).
- [x] (2026-12-12) FLAC input in `oxenc`: a trimmed, vendored decoder (`src/flac/`, from libflac-rs-fast; no new dependency), byte-identical to a FLAC-enabled `opusenc` on 5 files; Ogg FLAC, AIFF and >24-bit FLAC are not supported.

### R4. Documentation

The README is a 34 KB development log. Users need a front page; the log stays, in `docs/`.

- [x] (2026-12-06, a bit longer than two screens and with NEON, RFC 8251 and the phone numbers) New `README.md` (target: two screens): what it is, status table (what is supported / not: PLC, DTX, multistream,
      decoder output format), install, 10-line decoder and encoder examples, the two CLI tools, the one-paragraph
      meaning of "bit-exact" (vs plain-C libopus; stock-x86 and fast modes explained in two lines), platforms
      (x86-64 AVX2 fast paths; aarch64 NEON kernels since 2026-12-06; CI covers Linux x86-64/arm64,
      macOS, Windows; exactness needs the platform libm to match glibc for `exp/log/cos`), headline speed numbers
      with one table and a link, license, contributing.
- [x] (2026-12-06: `docs/BENCHMARKS.md`, `docs/HISTORY.md` for milestones and what was tried, `docs/TESTING.md` for references, corpus, sweeps and CI; no `DESIGN.md`; the headline tables are not re-run yet) Move the current README body to `docs/BENCHMARKS.md` (speed tables, comparisons, per-machine notes, what was
      tried) and `docs/DESIGN.md` (layout, checking against libopus, references and corpus). Keep numbers dated and
      reproducible: each table names the command and the corpus. Re-run the headline tables once on the final
      0.1.0 commit (music set of 4,291 s at 64/80/128/160/192 kb/s, exact and stock modes, decoder vs FFmpeg).
- [x] (2026-12-24) `docs/HANDOFF.md`, `docs/PLAN.md`, `docs/*_PLAN.md`, `CLAUDE.md` are internal: keep, but link them from one
      "Development" section only; make sure nothing user-facing links into them.
- [x] (2026-12-24) `CONTRIBUTING.md` (the bit-exactness rule, which sweeps to run, how to get the references), `SECURITY.md`
      (decoder input is untrusted: fuzz status, how to report), `CHANGELOG.md` (Keep a Changelog; 0.1.0 entry).
- [x] Small fix: `CLAUDE.md` invariants line is missing a comma between the decoder and encoder `set_fast`/stock items.
      (checked 2026-12-13) the line reads correctly now.

### R5. CI and release machinery

- [x] (2026-12-24: `cargo publish --dry-run`; doctests are part of `cargo test`) CI additions: MSRV job, `cargo doc -D warnings`, `cargo package --locked` (and check the file list size),
      `cargo publish --dry-run`, `cargo test --doc`, `--all-features` build, `cargo deny`/`cargo audit` not needed
      (no dependencies).
      (checked 2026-12-13) done: MSRV job, `cargo doc -D warnings`, `--all-features` (#115). Open: `cargo package`, `publish --dry-run`, `test --doc`.
- [x] (2026-12-24: a draft release; steps in `docs/RELEASING.md`) `release.yml` on tags `v*`: build `oxenc` and `oxdec` for x86_64 Linux (glibc), aarch64 Linux, x86_64/aarch64
      macOS, x86_64 Windows; attach archives + SHA256SUMS to the GitHub release. Do not enable `target-cpu=native`
      (runtime detection already selects AVX2).
- [ ] Full gates, run once on the release commit and quoted in the release notes: `enc_sweep.sh full --both` and
      `--stock` (CELT only), the same for `silk`, `silk-st`, `hybrid`, `trans` and `audio`, `opusenc_sweep.sh full`, `enc_sweep.sh api`, `robust --long`, `cargo test --profile fuzz`, the 30 min
      `fuzz` workflow (this also closes Phase 4), `dec_sweep.sh` (decoder against `refdec`), and the
      `arm-gate` workflow, which runs these sweeps on arm64.
- [x] (2026-12-24: same packets as stock libopus on an EPYC 7763 too, `x86-bench` 51477584395, four clips) Stock x86 mode caveat resolved or written down: only verified on Intel (rcpps/rsqrtps are vendor-defined);
      either run `enc_sweep.sh quick --stock` on a Zen machine or state "Intel-verified" in the README and rustdoc.
- [ ] Publish: `cargo publish` (needs Paul's crates.io token), tag `v0.1.0`, GitHub release notes from the changelog.

### R6. Making the checks reproducible for others

- [ ] `tools/setup_references.sh` and `tools/fetch_corpus.sh` work from a clean clone using only public sources
      (libopus, opus-tools, libopusenc from GitHub; LibriSpeech from openslr; EBU SQAM by hand). `oxopus-assets`
      stays optional and is only a mirror. Test it in a clean container and write the exact commands in
      CONTRIBUTING.
- [x] (2026-12-24: CONTRIBUTING.md) The sweeps that need the private corpus say so in their `--help`; the synthetic-only `quick` sweep is what
      contributors run (it is what CI runs).
- [ ] Delete stale remote branches (`encoder`, `renaming`, `plan/p6-audio-app`, `perf-experiments`, merged
      `plan/*` and `exp/*`) and the `target-v3`/sandbox leftovers; Paul does the remote deletions.

### R7. After 0.1.0 (not blocking)

- [x] Phase 10 (band-coder merge) and the decoder high-bitrate item from Phase 9: both closed; neither changed the API.
- [ ] aarch64 NEON kernels (the scalar path is exact but slower there), `no_std` + `alloc`, WASM build, a C ABI
      (`opus_decode_float`-shaped) if people want a drop-in; each is its own phase and decided on demand.
- [ ] Semver policy: 0.x while the internals gate settles; 1.0 after one release cycle without API changes.

Order: R1 (needs Paul's license answer) -> R2 -> R3 -> R4 -> R5 -> R6 in parallel with R4 -> final gates -> publish.
About 3-4 days of work plus the long sweeps, which run in the background.

---

## Status

Reviewed 2026-12-13. `[x]` done, `[~]` partly done, `[ ]` open.

| Phase | State |
|---|---|
| 0 housekeeping | done (repo renamed; `renaming` and `encoder` branches gone). Merged `plan/*` branches still to delete by hand |
| 1 references, corpus | done 2026-12-03 (SQAM zip supplied by hand: tech.ebu.ch returns 403 to scripts) |
| 2 sweeps | done 2026-12-03 (full: 75,244 configs, 0 failures, SIMD 1556 s, scalar 570 s) |
| 3 CI | done 2026-12-03 (PR #3 green; bit-exact on glibc x86-64/arm64, macOS, Windows) |
| 4 fuzzing | done: targets, CI workflow, one fix (PR #10), 30 min runs green (2026-12-04, 2026-12-06). Optional differential target not built |
| 5 encoder API | done 2026-12-03 except per-call allocation (see Phase 5); `enc_sweep.sh api` 0 failures |
| 6 AUDIO application | done 2026-12-03 (PR #7; SILK/hybrid frames return `Unsupported`, see `docs/MODE_REPORT.md`) |
| 7 opusenc parity | done 2026-12-03 (`opusenc_sweep.sh full`: 1800 files, 0 differences, 12 SILK/hybrid; oxenc 1.08x opusenc wall time) |
| 8 SILK/hybrid encoder | done (S1-S8a; byte-identical on both sweeps). Open: hybrid 40/60 ms and CELT > 20 ms (`Unsupported`) |
| 9 speed | rounds 1-9 closed (x86 and aarch64), ARM decoder fast mode (#112), then #116-#118 and #120. Open: tonality on another thread, c0-c3, whole-frame `target_feature`, NSQ (round 6 item 1, rest), tonality and Burg (items 3, 5). PGO measured, not adopted |
| 10 band-coder merge | done 2026-12-07 (`quant_partition` generic; the other three stay as two ports by decision) |
| 11 release | R1-R4 done; R5 but for the final gates and publishing (`docs/RELEASING.md`); R6: a clean-clone run of the corpus scripts open. Nothing published yet |
