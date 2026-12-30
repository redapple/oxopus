# oxopus

An Opus decoder and encoder in plain Rust with no dependencies (the `oxenc` tool's FLAC input aside), **bit-exact
with libopus**: every decoded sample and every encoded byte is identical to
what plain-C float libopus 1.6.1 produces. It decodes faster than FFmpeg's
native Opus decoder and encodes faster than libopus, on x86-64 (AVX2) and on
arm64 (NEON), with a scalar fallback everywhere else.

It started as an exercise in beating FFmpeg's decoder at offline decoding and
grew into a full encoder whose Ogg Opus files match `opusenc` byte for byte.

## What it does

| | |
|---|---|
| **Decoder** | CELT, SILK and hybrid; mono and stereo; every frame size (2.5 to 60 ms); mode switches as libopus produces them. Output is 48 kHz interleaved stereo `f32`. |
| **Encoder** | CELT-only, SILK-only and hybrid, with libopus's automatic mode, bandwidth and channel decisions, redundancy frames on CELT/SILK switches and SILK internal-rate switches. Mono or stereo, frames up to 20 ms, complexity 0 to 10, CBR / VBR / constrained VBR. |
| **`oxenc`** | An `opusenc` work-alike: WAV or FLAC in, `.opus` out, **the same bytes as `opusenc`** (opus-tools 0.2, libopusenc 0.3) except the OpusTags comment page. |
| **Out of scope** | Concealment of lost packets, comfort noise and DTX (mode switches without redundancy are bridged as libopus does; frames of one byte or less decode as silence), FEC/LBRR encoding, multistream, encoder frames longer than 20 ms, 80 to 120 ms frames. |

**Bit-exact** is the contract: the reference is libopus built as plain C
(`-DOPUS_DISABLE_INTRINSICS=ON`, no `FLOAT_APPROX`), and anything that would
change a bit sits behind an explicit opt-in (`set_fast`, `set_stock_x86_kernels`). `set_silk_fixed(true)`
switches SILK's analysis to that of the fixed-point libopus build, still bit-exact
with it at the SILK layer and about 10% faster on arm64 speech
([docs/ENCODER.md](docs/ENCODER.md)). The SIMD code keeps
each vector lane doing the same float operations, in the same order, as the
scalar code.

## Speed

Against plain-C libopus, same input and settings, bit-identical output:

| | decode | encode |
|---|---|---|
| i7-1370P (x86-64, AVX2): music, 64 and 128 kb/s | 1.4–1.5× faster | 2.1–2.3× faster |
| i7-1370P: hybrid and SILK speech, 12 to 32 kb/s | 1.65–2.1× faster | about 2.6× faster |
| Galaxy S10e (arm64, NEON): 355 s at 128 kb/s, c10 | 1.15× faster (442× realtime) | 1.09× faster (98× realtime) |

`oxenc` also beats the `opusenc` installed on a typical machine (libopus 1.5.2 with its own SIMD, FLAC
input): 20 tracks at 64/96/128 kb/s on the i7-1370P, it uses a third less CPU time and is faster on all
60 track/bitrate cells (`--stock-x86` made no difference there).

Against FFmpeg's native decoder, the default bit-exact mode decodes 1.25-1.3x faster on CELT music and
1.6-1.9x faster on hybrid and SILK speech (i7-1370P, x86-64), and about 3% faster on the phone's
music track. On the phone oxopus also encodes about 5x faster than FFmpeg's (experimental) Opus encoder.
Against
libopus builds with their own SIMD (stock x86 dispatch, the AVX2 series in
`redapple/opus`, libopus NEON) the lead is smaller or reversed on some
inputs; the full tables, build flags and caveats are in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Getting started

You need Rust 1.88 or newer. The one dependency is [rusty_flac](https://crates.io/crates/rusty_flac)
(Apache-2.0), behind the default `flac` feature, which `oxenc` needs; with `--no-default-features`
the library has no dependencies.

```
git clone https://github.com/redapple/oxopus
cd oxopus
cargo build --release          # fat LTO; binaries in target/release/
cargo test --release           # checks bit-exactness against libopus fixtures
```

### Command line

```
# decode to a 24-bit 48 kHz WAV
target/release/decode --wav24 in.opus out.wav
# encode a WAV like opusenc (same bytes as opusenc)
target/release/oxenc --bitrate 128 --cvbr in.wav out.opus   # in.flac works too (native FLAC, up to 32 bit; add --decode-thread to decode on a second thread, ~7% faster for ~2% more CPU, same bytes)
# MP4 instead of Ogg: the same packets, gapless (edit list) and seekable
target/release/oxenc in.flac out.mp4                 # also .m4a or --mp4; sample tables ahead of the audio
target/release/oxenc --fragment 2 in.flac out.mp4    # fragmented, 2 s fragments indexed by one sidx
target/release/oxenc in.opus out.mp4                 # repackage an Ogg Opus file without re-encoding
# FLAC tags and cover art are copied, ReplayGain becomes the header gain (as in opusenc)
target/release/oxenc --title T --artist A --picture cover.jpg in.wav out.opus
#   options: --bitrate KBPS  --vbr | --cvbr | --hard-cbr  --comp N  --serial N  --max-delay MS

# decode an Ogg Opus file to raw 48 kHz stereo f32le (pre-skip samples included)
target/release/decode in.opus out.f32
target/release/decode --raw in.pkts out.f32     # length-prefixed packets instead of Ogg

# throughput
target/release/bench in.opus 10                  # decode only, best of 10
cargo build --release --features devtools --bin encbench   # dev tools are behind the `devtools` feature
CH=2 CX=9 target/release/encbench in.f32 10      # encode only
```

`OXOPUS_NO_SIMD=1` forces the scalar code path in any binary; the output must
be identical (the tests check it). `cargo build --profile profiling` builds
with debug symbols for perf and callgrind.

### As a library

Decoding (CELT, SILK and hybrid, mono or stereo):

```rust
use oxopus::{container::ogg, opus::decoder::OpusDecoder};

let file = std::fs::read("in.opus").unwrap();
let opus = ogg::parse(&file).unwrap();    // Err on truncated or corrupt Ogg
let mut dec = OpusDecoder::new();
let mut pcm = Vec::new();                 // 48 kHz interleaved stereo f32
for packet in &opus.packets {
    dec.decode_packet(packet, &mut pcm).unwrap(); // on Err nothing is appended
}
```

Mono streams are duplicated to both channels. `decode_packet_into(pkt, &mut
[f32])` decodes into a reused buffer (at most `2 * 5760` values per packet)
and is slightly faster. Pre-skip, output gain and end trimming are left to the
caller. `set_fast(true)` trades bit-exactness for up to about 3% more on
CELT music (nothing on speech) on AVX2 + FMA machines (about 140 dB SNR against libopus).

Encoding, one packet per call (this is the CELT-only `opus_encode_float`
equivalent; `oxopus::opusenc::writer::OggOpusWriter` is the whole `opusenc`
pipeline with automatic mode decisions, resampling and Ogg output):

```rust
use oxopus::opus::encoder::{Bitrate, EncoderConfig, OpusEncoder, RateMode};

let mut enc = OpusEncoder::new(EncoderConfig {
    channels: 2,
    bitrate: Bitrate::Bits(128_000),
    complexity: 9,
    rate_mode: RateMode::Cvbr,
    lsb_depth: 24,
})?;
let mut packet = [0u8; 4000];                        // max_data_bytes
for frame in pcm.chunks_exact(2 * 960) {             // 20 ms of interleaved stereo f32
    let n = enc.encode_float(frame, &mut packet)?;   // TOC byte included
    write(&packet[..n]);
}
```

`encode_float` follows `opus_encode_float`, including the way a short buffer
lowers the bitrate and a large CBR buffer is padded. Bad input returns
`EncodeError` instead of panicking.

## Platforms

| Platform | Code path | Tested in CI |
|---|---|---|
| Linux, Windows x86-64 | AVX2 kernels, runtime-detected; scalar fallback | yes |
| Linux, macOS arm64 | NEON kernels (baseline on aarch64); scalar fallback | yes |
| Android arm64 | as arm64; timed on a Galaxy S10e | by hand |
| anything else | scalar | cross-checked only |

The decoder and encoder call the platform `exp`/`log`/`cos` (through
`arch/mathops.rs`); on glibc, macOS and Windows every fixture produces identical
output, so no correctly-rounded replacements were needed so far.

## How it is verified

- `cargo test --release`: decoded-sample hashes against plain-C libopus on
  Ogg and `.pkts` fixtures (CELT, SILK, hybrid, mono, stereo, mode switches);
  encoder packets against libopus fixtures; fast mode against exact mode; the
  scalar and SIMD paths against each other; malformed input returns errors.
- **RFC 8251 conformance vectors** (`testvector01` to `12`): the final range
  of every packet matches the stream and the 16-bit output is within one LSB
  of the reference decoder. CI downloads them with
  `tools/fetch_rfc_vectors.sh`; locally,
  `OXOPUS_RFC_VECTORS=dir cargo test --release --test rfc8251`.
- **Sweeps against libopus** (`tools/enc_sweep.sh`, `tools/opusenc_sweep.sh`):
  tens of thousands of encoder configurations (every corpus item, complexity
  0 to 10, frame sizes, bitrates 12 to 510 kb/s, CBR/VBR/CVBR, mono/stereo,
  AUDIO and RESTRICTED_LOWDELAY) and thousands of whole `oxenc` vs `opusenc`
  files, all byte-identical. `tools/enc_sweep.sh quick` takes about 10 s.
- **Fuzzing** of the decoder, the Ogg parser and the encoders (`src/fuzzing.rs`;
  `fuzz.yml` runs weekly), and an overflow-checked test profile.

Setting up the references and the corpus (libopus, opus-tools and the test
audio) is described in [docs/TESTING.md](docs/TESTING.md).

## Layout

`src/` follows the structure of RFC 6716 (and of libopus: `src/`, `celt/`, `silk/`), one directory
per building block; `docs/LAYOUT.md` has the full map.

- `opus/`: packet framing (section 3), `OpusDecoder` and `OpusEncoder`, the stream-level decisions.
- `rangecoder/`: the range decoder and encoder (4.1, 5.1).
- `celt/`: the CELT decoder and encoder (4.3, 5.3), with the MDCT and its AVX2/NEON kernels.
- `silk/`: the SILK decoder (4.2) and, in `silk/enc/`, the encoder (5.2).
- `container/`: Ogg (RFC 3533, RFC 7845), OpusTags, MP4. `opusenc/`: the `opusenc` compatible
  writer and its resampler. `flac/`: FLAC input for `oxenc` (frames decoded by rusty_flac).
- `analysis/`: tonality analysis. `arch/`: CPU detection and the stock-libopus kernels.
- `src/bin/`: `decode`, `oxenc`, `encode`, `bench`, `encbench`, `appbench`
  and debugging dumps. `tools/`: C and shell harnesses for the references,
  sweeps and fuzzing.

`CLAUDE.md` has the commands and the invariants a contributor has to keep.

## More

- [docs/BENCHMARKS.md](docs/BENCHMARKS.md): all speed tables and how they
  were measured, including the phone.
- [docs/ENCODER.md](docs/ENCODER.md): the encoder API semantics and `oxenc` in
  detail; [docs/TESTING.md](docs/TESTING.md): references, corpus, sweeps, CI;
  [docs/LAYOUT.md](docs/LAYOUT.md): the detailed source layout.
- [docs/FINDINGS.md](docs/FINDINGS.md): libopus bugs found on the way, with reproducers.
- [docs/HISTORY.md](docs/HISTORY.md): how it got here, what was tried and did
  not pay off.
- [docs/PLAN.md](docs/PLAN.md), [docs/HANDOFF.md](docs/HANDOFF.md): work plan
  and current state; [docs/ENCODER_PLAN.md](docs/ENCODER_PLAN.md),
  [docs/HYBRID_PLAN.md](docs/HYBRID_PLAN.md),
  [docs/OPUSENC_NOTES.md](docs/OPUSENC_NOTES.md): design notes.

## License

BSD-3-Clause (`LICENSE`), Copyright (c) 2026 The oxopus authors. oxopus is a port
of libopus, libopusenc (with its speex resampler) and opus-tools' `opusenc`, by
the Xiph.Org Foundation, Skype, Broadcom, Mozilla, Jean-Marc Valin and many
others; their copyright notices and licenses are reproduced in `NOTICE`, which
also says which source file follows which upstream code. It is an independent
reimplementation tested against their output.
