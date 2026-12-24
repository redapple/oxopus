# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/): until 1.0 a minor version may change the API.

## [0.1.0] - 2026-12-24

First release.

### Added

- Decoder for CELT, SILK and hybrid packets, mono and stereo, frames of 2.5 to 60 ms: the samples of
  plain-C float libopus 1.6.1, bit for bit. 48 kHz stereo output as `f32` or 24-bit integers.
- Encoder for CELT, SILK and hybrid with libopus's automatic mode, bandwidth and channel decisions,
  frames up to 20 ms, complexity 0 to 10, CBR, VBR and constrained VBR: the packets of plain-C float
  libopus 1.6.1, byte for byte.
- Optional encoder modes: the packets of a stock x86-64 or arm64 libopus (`set_stock_x86_kernels`), SILK's
  fixed-point analysis (`set_silk_fixed`), and a fast preset (`set_fast`).
- `OggOpusDecoder`, which plays an Ogg Opus file: pre-skip, end trimming, header gain.
- `OggOpusWriter`, which writes the files `opusenc` writes, with its resampler.
- Ogg Opus to MP4, flat or fragmented, gapless.
- `oxenc`, an `opusenc` work-alike for WAV and FLAC input, and `oxdec`, Ogg Opus to WAV.
- AVX2 kernels, detected at run time, and NEON kernels.

### Not implemented

Packet loss concealment, DTX, FEC, multistream (more than two channels), and encoder frames longer than 20 ms
except with forced SILK. A stream that switches from SILK or
hybrid to CELT without a redundancy frame returns `DecodeError::Unsupported`.

[0.1.0]: https://github.com/redapple/oxopus/releases/tag/v0.1.0
