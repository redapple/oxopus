# celtdec

A contained, CELT-only Opus decoder in Rust, written as an exercise in building
a decoder faster than FFmpeg's native one for offline music decoding.

Scope: CELT-only packets (TOC configs 16–31), mono or stereo, all frame sizes.
Out of scope: SILK, hybrid, packet-loss concealment, multistream.

## Status

- [x] Milestone 1: Ogg demux, packet framing, range decoder, CELT frame prefix
      (silence, postfilter, transient, intra, coarse energy, tf_res, spread).
      Symbol-for-symbol identical to libopus on 4 music tracks at 64/128 kbps
      and on 28k random CELT payloads.
- [ ] Milestone 2: full scalar CELT decode, within `opus_compare` tolerance.
- [ ] Milestone 3: AVX2 inverse MDCT and band scaling; benchmarks.

## Checking against libopus

`dump file.opus packets.bin` prints one line per frame and writes
length-prefixed packets. The instrumented libopus harness prints the same
format with `OPUS_DUMP=1`; the outputs must be byte-identical.
