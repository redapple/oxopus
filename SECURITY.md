# Security

oxopus parses untrusted input: Opus packets, Ogg, FLAC and WAV files.

**Report a vulnerability privately** with "Report a vulnerability" on the
[Security tab](https://github.com/redapple/oxopus/security) of the repository. If that is not available, open an
issue that says only that you have a report, without details. This is a one-person project: expect
an answer in days, not hours. Fixes go into the latest version.

In scope: memory unsafety, a panic, a hang or unbounded memory use on any input to the public API
or to `oxenc` and `oxdec`.

What is done about it:

- Most of the crate is safe Rust. `unsafe` is limited to the SIMD kernels and a few hot loops, listed in
  `CLAUDE.md`.
- The packet decoder, the Ogg parser with the MP4 writer, and the encoders are fuzzed for half an hour every
  week, and before a release. The tests also run with overflow checks and debug assertions.
- The FLAC and WAV readers of `oxenc` have tests with corrupt input but no fuzz target.
