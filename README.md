# oxopus

An Opus decoder and encoder in plain Rust with no dependencies, **bit-exact
with libopus**: every decoded sample and every encoded byte is identical to
what plain-C float libopus 1.6.1 produces. It encodes about twice as fast as
that build and decodes 1.3 to 2 times as fast, with SIMD kernels for x86-64
(AVX2) and arm64 (NEON) and a scalar fallback everywhere else.

It started as an exercise in offline decoding and grew into a full encoder
whose Ogg Opus files match `opusenc` byte for byte.

## What it does

| | |
|---|---|
| **Decoder** | CELT, SILK and hybrid; mono and stereo; every frame size (2.5 to 60 ms); mode switches as libopus produces them. Output is 48 kHz interleaved stereo `f32`. |
| **Encoder** | CELT-only, SILK-only and hybrid, with libopus's automatic mode, bandwidth and channel decisions, redundancy frames on CELT/SILK switches and SILK internal-rate switches. Mono or stereo, frames up to 20 ms, complexity 0 to 10, CBR / VBR / constrained VBR. |
| **`oxenc`** | An `opusenc` work-alike: WAV or FLAC in, `.opus` out, **the same bytes as `opusenc`** (opus-tools 0.2, libopusenc 0.3) except the OpusTags comment page. Also writes MP4. |
| **`oxdec`** | `.opus` in, 48 kHz WAV out (16 or 24 bit, or float), trimmed and with the header gain applied. |
| **Out of scope** | Packet-loss concealment, comfort noise and DTX (frames of one byte or less decode as silence), FEC/LBRR encoding, multistream, encoder frames longer than 20 ms, 80 to 120 ms frames. |

**Bit-exact** is the contract: the reference is libopus built as plain C
(`-DOPUS_DISABLE_INTRINSICS=ON`, no `FLOAT_APPROX`), and anything that would
change a bit sits behind an explicit opt-in (`set_fast`, `set_stock_x86_kernels`). `set_silk_fixed(true)`
switches SILK's analysis to that of the fixed-point libopus build, still bit-exact
with it at the SILK layer and about 10% faster on arm64 speech
([docs/ENCODER.md](docs/ENCODER.md)). The SIMD code keeps
each vector lane doing the same float operations, in the same order, as the
scalar code.

## Speed

How many times faster than libopus 1.6.1 at the same settings, one core, 2026-12-24. "Plain C" is
the build whose output oxopus reproduces bit for bit, "stock" the default x86-64 build with
libopus's own SIMD:

| | Xeon 6975P-C, plain C | Xeon 6975P-C, stock | Neoverse-V3, plain C |
|---|---:|---:|---:|
| encode music, 128 kb/s | 2.1× | 1.6× | 2.2× |
| encode music, 64 kb/s | 2.2× | 1.8× | 2.4× |
| encode speech, 24 kb/s | 2.5× | 1.8× | 2.2× |
| encode speech, 12 kb/s | 2.6× | 1.7× | 2.2× |
| decode music, 128 kb/s | 1.3× | 1.3× | |
| decode music, 64 kb/s | 1.4× | 1.4× | |
| decode speech, 24 kb/s | 2.0× | 2.0× | |
| decode speech, 12 kb/s | 1.6× | 1.7× | |

30 s of stereo music and 60 s of mono speech, complexity 10, on GitHub's runners. How this was measured, other
machines, other settings and other decoders and encoders: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Getting started

You need Rust 1.88 or newer. There are no dependencies.

### Command line

`cargo install oxopus` builds the two tools; so does `cargo build --release` in a clone.

```sh
oxenc --bitrate 128 in.flac out.opus     # the bytes opusenc writes; WAV works too
oxdec --bits 24 out.opus out.wav         # what a player would play, as 24-bit WAV

# MP4 instead of Ogg: the same packets, gapless and seekable
oxenc in.flac out.m4a
oxenc in.opus out.mp4                    # repackaged, not encoded again
```

FLAC tags and cover art are copied, and ReplayGain becomes the header gain, as in `opusenc`.
`oxenc --help` and `oxdec --help` list all options.

### As a library

```sh
cargo add oxopus
```

Playing a file:

```rust,no_run
use oxopus::container::ogg::OggOpusDecoder;

let file = std::fs::read("in.opus")?;
let mut dec = OggOpusDecoder::new(&file)?;
let mut pcm = Vec::new();                  // 48 kHz, interleaved f32, dec.channels() channels
while dec.next_packet(&mut pcm)? {}
# Ok::<(), Box<dyn std::error::Error>>(())
```

Decoding packets from elsewhere, always to interleaved stereo:

```rust,no_run
# let packets: Vec<Vec<u8>> = Vec::new();
let mut dec = oxopus::OpusDecoder::new();
let mut pcm = Vec::new();
for packet in &packets {
    dec.decode_packet(packet, &mut pcm)?;  // on Err nothing is appended
}
# Ok::<(), oxopus::DecodeError>(())
```

`decode_packet_into` decodes into a buffer of yours and is slightly faster.

Encoding, one packet per call:

```rust,no_run
use oxopus::{Application, Bitrate, EncoderConfig, OpusEncoder};

# let pcm: Vec<f32> = Vec::new();
let mut enc = OpusEncoder::new(EncoderConfig {
    channels: 2,
    bitrate: Bitrate::Bits(128_000),
    ..Default::default()
})?;
enc.set_application(Application::Audio);   // otherwise: CELT only, lowest delay
let mut packet = [0u8; 1276];
for frame in pcm.chunks_exact(2 * 960) {   // 20 ms of interleaved stereo f32 at 48 kHz
    let n = enc.encode_float(frame, &mut packet)?;
    println!("{} bytes", packet[..n].len());
}
# Ok::<(), oxopus::EncodeError>(())
```

`encode_float` follows `opus_encode_float`, including the way a short buffer lowers the bitrate. Bad
input returns an error instead of panicking. To write a file, `opusenc::writer::OggOpusWriter` is the
whole `opusenc` pipeline with resampling and Ogg output.

The speeds above are with `lto = "fat"` and `codegen-units = 1` in the release profile, which a library
cannot set for you.

## Platforms

| Platform | Code path | Tested in CI |
|---|---|---|
| Linux, Windows x86-64 | AVX2 kernels, runtime-detected; scalar fallback | yes |
| Linux, macOS arm64 | NEON kernels (baseline on aarch64); scalar fallback | yes |
| Android arm64 | as arm64 | by hand, on a Galaxy S10e |
| anything else | scalar | cross-checked only |

The decoder and encoder call the platform `exp`/`log`/`cos` (through
`arch/mathops.rs`); on glibc, macOS and Windows every fixture produces identical
output. Stock x86 mode (`set_stock_x86_kernels`, `oxenc --stock-x86`) uses reciprocal estimates that each CPU maker
defines; it is checked on Intel, and on AMD Zen 3 with four clips.

## How it is verified

- `cargo test --release`: decoded-sample hashes against plain-C libopus on
  Ogg and `.pkts` fixtures (CELT, SILK, hybrid, mono, stereo, mode switches);
  encoder packets against libopus fixtures; fast mode against exact mode; the
  scalar and SIMD paths against each other; malformed input returns errors.
- **RFC 8251 conformance vectors** (`testvector01` to `12`): the final range
  of every packet matches the stream and the 16-bit output is within one LSB
  of the reference decoder. CI downloads them with
  `tools/fetch_rfc_vectors.sh`; in a clone,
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

## Documentation

- [docs.rs/oxopus](https://docs.rs/oxopus): the API.
- [docs/ENCODER.md](docs/ENCODER.md): how the encoder API maps to libopus, and `oxenc` in detail.
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md): all speed tables.
- [docs/FINDINGS.md](docs/FINDINGS.md): libopus bugs found on the way, with reproducers.
- [CHANGELOG.md](CHANGELOG.md).

## Support

Best effort, by one person. A difference from libopus 1.6.1 in anything listed as supported is a bug,
and so is a panic on any input. Until 1.0 a minor version may change the API.

## Development

[CONTRIBUTING.md](CONTRIBUTING.md) has the rules and the checks to run, [SECURITY.md](SECURITY.md) how to report a
vulnerability, [docs/LAYOUT.md](docs/LAYOUT.md) the map of the source, [docs/TESTING.md](docs/TESTING.md) the
references, corpus and sweeps, and [docs/HISTORY.md](docs/HISTORY.md) what was tried and did not pay off.

## License

BSD-3-Clause (`LICENSE`), Copyright (c) 2026 The oxopus authors. oxopus is a port
of libopus, libopusenc (with its speex resampler) and opus-tools' `opusenc`, by
the Xiph.Org Foundation, Skype, Broadcom, Mozilla, Jean-Marc Valin and many
others; their copyright notices and licenses are reproduced in `NOTICE`, which
also says which source file follows which upstream code. It is an independent
reimplementation tested against their output.
