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
- [x] Milestone 2: full scalar CELT decode. **Bit-exact** with libopus built as
      pure C (`-DOPUS_DISABLE_INTRINSICS=ON`, no `FLOAT_APPROX`) on real music
      (64–510 kbps, 2.5–60 ms frames, NB/WB/SWB/FB, mono and stereo, packet
      codes 0–3) and on 24k random packets. `unsafe` is confined to `bands.rs`
      (which keeps libopus's buffer aliasing on purpose) and one f32-to-complex
      slice cast in `mdct.rs`.
- [ ] Milestone 3: AVX2 inverse MDCT and band scaling; benchmarks.

## Speed (decode only, 400 s of 64 kbps stereo music, one core)

| decoder | time | × realtime |
|---|---|---|
| FFmpeg native (libavcodec, current master) | ~400 ms | ~995× |
| libopus + redapple AVX2 series | ~420–445 ms | ~900–950× |
| libopus pure C | ~525–555 ms | ~720–760× |
| **celtdec (scalar port)** | ~545–585 ms | ~685–735× |

Measured with `tools/bench_ffmpeg.c`, `tools/bench_libopus.c` and
`cargo run --release --bin bench`. Noisy shared machine: treat as ±5%.

## Layout

- `range.rs`: range decoder; `celt.rs`: frame prefix; `rate.rs`: allocation;
  `vq.rs`: PVQ/CWRS; `bands.rs`: band decoding; `mdct.rs`: kiss FFT + IMDCT;
  `decoder.rs`: frame loop, postfilter, de-emphasis.
- `modes.rs`, `pvq_table.rs`: tables generated from libopus sources.
- Frames of ≤ 1 byte (lost packets) decode as silence; libopus would run PLC.

## Checking against libopus

`cargo test` checks bit-exactness on three synthetic fixtures. For other
files: `decode file.opus out.f32`, then `tools/refdec packets.bin ref.f32`
(libopus) and `tools/cmp.py out.f32 ref.f32`.

`dump file.opus packets.bin` prints one line per frame and writes
length-prefixed packets. The instrumented libopus harness prints the same
format with `OPUS_DUMP=1`; the outputs must be byte-identical.
