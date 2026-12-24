# Contributing

Bug reports are welcome, above all any input where oxopus and libopus 1.6.1 differ: attach the packet or
the input and the settings.

## The rule

Output is **bit-exact** with plain-C float libopus 1.6.1: decoded samples and encoded packets. A change that
alters one bit is wrong, however good it sounds, unless it lives behind one of the modes that say so. Speed-ups
need a measurement; `docs/HISTORY.md` lists what was tried before. No dependencies.

`CLAUDE.md` lists the invariants in detail, `docs/LAYOUT.md` says where things are.

## Checks

Without any setup:

```sh
cargo fmt --check
cargo clippy --release --all-targets --all-features -- -D warnings
cargo test --release
OXOPUS_NO_SIMD=1 cargo test --release
cargo test --profile fuzz --all-features    # overflow checks and debug assertions
```

Against libopus (Linux; needs git, cmake, gcc and python3):

```sh
tools/setup_references.sh                   # downloads and builds libopus
python3 -I tools/gen_signals.py corpus/syn  # synthetic input, all that `quick` needs
tools/enc_sweep.sh quick --both             # 864 configurations in about 10 s
```

CI runs all of these. The long sweeps in `docs/TESTING.md` are for releases. They use speech and music
that cannot be redistributed here; `docs/TESTING.md` says where it comes from.

`cargo build --release --features devtools` builds the development tools: raw decoding, benchmarks, traces.
