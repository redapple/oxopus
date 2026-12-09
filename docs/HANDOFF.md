# Handoff (2026-12-09)

Start here in a fresh session. `CLAUDE.md` has commands and invariants, `docs/PLAN.md` the phases
and status table, `README.md` the overview, `docs/BENCHMARKS.md` the benchmark tables.

## State

oxopus is a dependency-free Rust Opus decoder (CELT, SILK, hybrid) and encoder, bit-exact with
plain-C float libopus 1.6.1 (`-DOPUS_DISABLE_INTRINSICS=ON`). The encoder covers CELT-only,
SILK-only and hybrid with libopus's mode, bandwidth and channel decisions, mode switches with
redundancy frames and SILK internal-rate switches; `oxenc` writes the same bytes as `opusenc`.

Encoder modes (`CLAUDE.md`, "Invariants"):
- **exact** (default): plain-C libopus, no FMA, on every architecture;
- **stock x86** (`set_stock_x86_kernels(true)` on x86-64): stock libopus with its SSE/AVX2 kernels;
- **stock arm64** (same call on aarch64, #86-#88): libopus as clang builds it for arm64 by default
  (`-ffp-contract=on`, NEON intrinsics), the build opus1 matches: every `a * b + c` clang fuses
  is a `mul_add`, hot functions take a `const F: bool` chosen once per call;
- **fast** (experimental, no reference).

Done since the last handoff: phase 9 rounds 5-7 (AVX2 and then NEON kernels; ARM: #79-#84,
#89 FFT, #90 down-mix), stock arm64 mode, the `arm-bench.yml` workflow (packets, timing,
per-function instruction profiles of opus1 and of B in exact and stock mode).

Speed on ARM (Neoverse-N2, `arm-bench` run 48347495160, encode, ratio of medians):

| | music 128k | music 64k | speech 24k | speech 12k |
|---|---:|---:|---:|---:|
| exact / plain-C libopus | 0.68 | 0.64 | 0.70 | 0.69 |
| exact / opus1 | 1.36 | 1.42 | 1.50 | 1.48 |
| stock arm64 / clang libopus | 0.85 | 0.82 | 0.97 | 0.99 |

On x86-64 the gap to opus1 is much smaller (music encode about 1.05-1.08x), because opus1 is
tuned ARM-first and is not bit-exact on x86. PLAN.md, phase 9, round 7 ("What opus1 matches")
and round 8 explain the asymmetry with per-function numbers.

## Next session: round 8 (PLAN.md, phase 9)

Close the ARM gap to opus1, music first: split `encode_core` on ARM (step 1, a measurement),
then per-frame allocations, the spreading rotation (3.6x opus1), the forward MDCT fold, the
pitch cross-correlation, band quantisation, stock-mode leftovers, then speech (NSQ) and the
decoder. Each step is one PR, kept only with >= 0.5% on the ARM bench and all sweeps passing
in exact and stock arm64 mode. Read opus1's `docs/guide/08-performance.md` (in
`~/.cargo/git/checkouts/opus1-*/8ff38d5/`, fetched by building `tools/cmp_opus1`) first.

## ARM tooling

- **Timing and packets on real hardware**: `gh workflow run arm-bench.yml --ref main -f a=main
  -f b=<branch> -f rounds=7`, then `gh run view <id> --log`. It checks packets against plain-C
  and clang libopus, times libopus / A / B / B fast / B stock / libopus stock / opus1, and
  prints per-function instruction lists (`o1`, `bx`, `bs`) and an A-vs-B diff.
- **Correctness locally under qemu**: `tools/setup_arm_refs.sh` (after `setup_references.sh`)
  builds `references/bin/enc_ref_arm` (clang, stock arm64 reference) and its trace build. Then,
  with `CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc`:
  `cargo build --release --features devtools --target aarch64-unknown-linux-gnu --bin encpkts`,
  `export OXOPUS_ENCPKTS=target/aarch64-unknown-linux-gnu/release/encpkts
  OXOPUS_SWEEP_EMU="qemu-aarch64 -L /usr/aarch64-linux-gnu"`, and
  `OXOPUS_SWEEP_EMU_REF="" python3 -I tools/enc_sweep.py quick` (exact, against the x86
  `enc_ref`: plain-C float gives the same packets on both) or
  `python3 -I tools/enc_sweep.py <kind> --stock-arm [--sample N --secs 4]`. Quick takes about
  3 min each under qemu. Unit tests: add
  `CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER="qemu-aarch64 -L /usr/aarch64-linux-gnu"` and
  `cargo test --release --target aarch64-unknown-linux-gnu --lib <filter>`.
- **Finding a stock-mode mismatch**: trace both sides (`OPUS_DBG=1` on `enc_ref_arm_trace`,
  `OXOPUS_DBG=1 OXOPUS_STOCK=1` on `encpkts`, which takes the `force=`/`bw=`/`fc=` arguments
  `encdbg` lacks) and `tools/trace_cmp.py`; it sorts tags, so look at the smallest occurrence,
  not the first line. To see which C expressions clang fused, disassemble the libopus object with
  `aarch64-linux-gnu-objdump -dl` and look for `fmadd`/`fmsub`/`fnmsub`/`fmla` per source line.
  Vectorized reductions are unfused with a fused scalar tail.
- **x86 instruction counts**: callgrind on the `profiling` build (see PLAN.md round 8, Method);
  no `perf` in the sandbox.

## Leftover items

Needs Paul:
- Run the 30 min `fuzz` workflow (`workflow_dispatch`) to close phase 4, if not done yet.
- Stale remote branches (sessions cannot delete branches): `android-bench` (keep: phone bench),
  `bench/ropus-opus1`, `docs/readme-split`, `perf-experiments`, `plan/p6-audio-app`,
  `plan/p9-neon-imdct`, `plan/p9-neon-pvq`, `plan/p9-speech-gap`, `plan/p9-stock-x86`,
  `tools/flac-bench` (FLAC comparison script, never PR'd).

Open work after round 8, in the order I would take it: decoder at high bitrates (PLAN.md,
phase 9), hybrid/CELT frames longer than 20 ms (returns `Unsupported`), phase 10 (one band
coder), phase 11 (release).

## Gotchas

- Always `--serial N` when comparing two `oxenc` outputs (random Ogg serial otherwise).
- `enc_ref`/`encpkts` take `cbr` as "any other mode string = VBR"; leave the mode out for CBR.
- Long sweeps: run in foreground in segments of at most 600 s (`--part K/N`, `--sample N --seed K`);
  `enc_sweep.sh trans` and `audio-music` are long when run whole.
- Sweep kinds: `tools/enc_sweep.sh quick|api|bw|audio|audio-api|audio-music|rates|silk|silk-st|hybrid|trans|full|robust`
  (`--both` runs SIMD then `OXOPUS_NO_SIMD=1`). `tools/trace_cmp.py` finds the first differing
  symbol between a libopus trace build (`OPUS_DBG=1`) and `OXOPUS_DBG=1`.
- Float SIMD must keep each lane's operations and their order identical to the scalar code (no FMA,
  no reassociation) in exact mode; stock arm64 mode fuses exactly where clang does (`F = true`
  paths, `vfmaq` lanes) and nowhere else; anything else belongs behind `set_fast(true)`.
- Commits end with the `Co-Authored-By` / `Claude-Session` lines, PR bodies with the Claude Code
  footer (see the session's attribution reminder). GraphQL is blocked from sessions: use REST
  (`gh api repos/redapple/oxopus/pulls -f title=.. -f head=.. -f base=main -F body=@file.md`,
  checks via `.../commits/<sha>/check-runs`). A PR stacked on another merges into the old base
  branch if the base merged first (#87 needed #88): open stacked PRs only after the base is in,
  or retarget them.
- CI's `linux` job runs `cargo clippy --release --all-targets -- -D warnings` (e.g.
  `is_multiple_of`, no blank line after a doc comment); run it before pushing.

