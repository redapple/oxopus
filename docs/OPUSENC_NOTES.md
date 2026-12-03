# What opusenc does to the bytes

Reference: opus-tools 0.2 `opusenc`, libopusenc 0.3, libopus 1.6.1 (plain C,
`-DOPUS_DISABLE_INTRINSICS=ON`), x86-64. Everything below was read in the
source (`references/src/x/…`, `references/opus/src/opus_multistream_encoder.c`).
Phase 7 ports it into `oxenc`; each item says where.

## Build flags

- libopusenc: `-O2`, no fast-math. Its float code (resampler, LPC padding)
  is reproducible on x86-64 (no FMA contraction without `-mfma`).
- **The resampler uses SSE** (`resample_sse.h`, enabled by `__SSE__`, which
  GCC defines on every x86-64 target): `inner_product_single` and
  `interpolate_product_single` accumulate in 4 lanes and reduce as
  `(l0+l2) + (l1+l3)`. oxenc must keep that order. An ARM (NEON) or plain-C
  build of libopusenc gives other 44.1 kHz bytes; x86-64 is the reference.
- opus-tools: `-O3 -ffast-math` by default. The only float code on the
  default path is the PCM-to-float conversion (division by 2^7, 2^15, 2^23,
  exact either way). `--downmix-*` and the scaler are not on the default path.

## opus-tools `opusenc.c`

- Defaults: bitrate `((64000*streams + 32000*coupled) * (min(48, max(8, (r+1000)/1000)) + 16) + 32) >> 6`
  with `r = rate < 44100 ? rate : 48000`, i.e. 64 kb/s mono, 96 kb/s stereo at
  44.1/48 kHz; then `min(256000*ch, bitrate)`. VBR, unconstrained;
  complexity 10; 20 ms; `OPUS_SET_SIGNAL(OPUS_AUTO)`; packet loss 0;
  `--max-delay` 1000 ms → `OPE_SET_MUXING_DELAY(48000)`; comment padding 512.
- `OPUS_SET_LSB_DEPTH(clamp(samplesize, 8, 24))`: 16 for 16-bit WAV, 24 for
  24-bit and 32-bit float.
- Serial: `rand()` after `srand(time ^ pid)`, or `--serial N`. Compare with
  `--serial` set on both sides.
- Mapping family: `ch > 8 ? 255 : ch > 2`, so 0 for mono/stereo.
- Input is read 960 samples per channel at a time (`ope_encoder_write_float`);
  the chunking does not affect the output (libopusenc buffers).
- Tags: vendor `"<opus_get_version_string()>, libopusenc 0.3"`, `ENCODER=opusenc
  from opus-tools 0.2`, `ENCODER_OPTIONS=...`. **Decision (Paul): oxenc always
  writes its own tags**; the sweep compares every page except the OpusTags page
  (page 1). Page numbers, granules and CRCs of the audio pages do not depend on it.

## libopusenc `opusenc.c`

- Encoder: `opus_multistream_surround_encoder_create(48000, ch, family, …,
  OPUS_APPLICATION_AUDIO)` even for one stream, then
  `OPUS_SET_EXPERT_FRAME_DURATION(20 ms)`. Every ctl goes through the
  multistream encoder (see below).
- Buffering: input (resampled to 48 kHz if needed) goes to a buffer of up to
  `MAX_LOOKAHEAD + BUFFER_EXTRA` = 120,000 samples. A frame is encoded only once
  `buffer_end - buffer_start > frame_size + decision_delay` (96,000). Each call
  is `opus_multistream_encode_float(buf + start, buffer_end - buffer_start, …)`:
  **the whole buffered remainder is the analysis frame size**, so
  `run_analysis` sees up to 2 s ahead (100 analysis frames, the size of its
  ring buffer). oxopus's `encode_float` must accept that look-ahead.
- `max_packet_size = (1277*6+2) * streams`.
- Granules: `curr_granule += frame_size` per packet; granulepos
  `= curr_granule` except on the last packet:
  `end_granule48k = ceil(total_in * 48000 / rate) + preskip`, and the packet with
  `curr_granule >= end_granule48k` gets that granule and `e_o_s`.
- Pre-skip: `OPUS_GET_LOOKAHEAD` of the multistream encoder at first write
  (AUDIO, 48 kHz: 120 + 192 = 312).
- Drain: `pad = max(120, preskip + frame_size + resampler_latency + 1)` samples.
  - 48 kHz input: zero the pad, then `extend_signal` replaces the first 120
    with an LPC continuation (order 24 from the last ≤480 input samples,
    Vorbis `lpc_from_data` in double with lag window `aut[i] -= aut[i]*(0.008f*0.008f)*i*i`,
    damping 0.999^j, Goertzel half-cosine window); if fewer than 96 samples
    exist, zeros.
  - Resampled input: the last 480 *input-rate* samples are kept in
    `lpc_buffer`; 120 extrapolated input-rate samples go through the resampler,
    then zero blocks of 120 until `pad` output samples exist.
  - then `decision_delay = 0` and encode until `e_o_s`.
- Last packet: only for frame sizes > 20 ms is the duration shortened.
- OpusHead: version 1, channels, preskip, input sample rate (the file's rate,
  not 48000), gain 0, mapping 0 (no table).
- OpusTags: padded with zeros to `(len + 512 + 255)/255*255 - 1` bytes.

## Ogg packer (`ogg_packer.c`)

- Pages 0 and 1: OpusHead and OpusTags, each flushed on its own page.
- Audio: a page is flushed **before** adding a packet if the lacing would pass
  255 entries or if `granulepos - last_flush_granule > muxing_delay`, and
  **after** adding it if `granulepos - last_flush_granule >= muxing_delay`
  (48,000 by default). The last packet (`e_o_s`) flushes with the EOS flag.
- `last_flush_granule` is the granule of the previous flushed page (0 after
  the headers). Header type 0x02 on page 0, 0x04 on the last; no continued
  pages in practice. Standard Ogg CRC (poly 0x04c11db7, init 0).

## Multistream layer (`opus_multistream_encode_native`), one stream

- `OPUS_SET_BITRATE` on the multistream encoder clamps to
  `[500*ch, 750000*ch]`; the stream gets `surround_rate_allocation`:
  `channel_offset = 40*max(50, Fs/frame)`; `stream_offset = clamp((B -
  channel_offset*n)/n/2, 0, 20000)` (n = channels); stereo rate
  `2*channel_offset + stream_offset + 2*((B - stream_offset - 2*co)*256/512)`,
  mono `co + stream_offset + (B - stream_offset - co)*256/256`; min 500.
  Integer truncation can make it 1 b/s below B.
- CBR: `max_data_bytes = min(max, max(1, (bitrate_to_bits(B)+4)/8))`, and the
  stream bitrate is reset to `bits_to_bitrate(curr_max*8)` before encoding.
- `opus_encode_native(…, lsb_depth, pcm, analysis_frame_size, c1, c2, ch,
  downmix_float, float_api=1)`: mono c1=0,c2=-1; stereo c1=0,c2=1. The analysis
  downmix is then x0 (+ x1), same values as the single-stream path.
- Output goes through the repacketizer:
  `opus_repacketizer_out_range_impl(rp, 0, n, data, max, self_delimited=0,
  pad = !vbr)`. For one frame: VBR returns TOC + frame (any padding libopus
  added is dropped); CBR pads to `max_data_bytes` with code 3.
- No surround masks or forced modes for family 0.
