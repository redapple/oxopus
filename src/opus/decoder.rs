//! The public Opus decoder: packet in, 48 kHz stereo PCM out. This is the Opus-level frame
//! logic of `opus_decode_frame` (mode selection, redundancy frames, state resets on mode
//! changes, the hybrid and SILK to CELT transitions); the layers it drives are `silk::decoder`
//! and `celt::decoder`.

use crate::celt::decoder::{CeltDecoder, CeltError};
use crate::celt::modes::WINDOW;
use crate::opus::packet::{self, Mode};
use crate::rangecoder::dec::RangeDecoder;
use crate::silk::decoder::SilkDecoder;

/// An Opus decoder for one mono or stereo stream: CELT, SILK and hybrid packets in, 48 kHz
/// interleaved stereo out, bit-exact with plain-C float libopus 1.6.1.
///
/// The output format is fixed: always 48 kHz, always two channels (mono is duplicated). Packet
/// loss concealment is not implemented; frames of one byte or less (lost or DTX) decode as silence.
/// Pre-skip, output gain and end trimming belong to the container:
/// [`OggOpusDecoder`](crate::container::ogg::OggOpusDecoder) applies them.
///
/// ```
/// use oxopus::OpusDecoder;
///
/// let mut dec = OpusDecoder::new();
/// let mut pcm = Vec::new();
/// // a 20 ms CELT frame without data: silence
/// let n = dec.decode_packet(&[0xfc], &mut pcm)?;
/// assert_eq!((n, pcm.len()), (960, 2 * 960));
/// # Ok::<(), oxopus::DecodeError>(())
/// ```
pub struct OpusDecoder {
    celt: CeltDecoder,
    /// `st->rangeFinal` of the Opus layer: the frame's range coder state xor the redundancy frame's.
    final_rng: u32,
    fast: bool,
    /// f32 output of the last packet, before [`OpusDecoder::decode_packet_i24`] converts it.
    pcm_i24: Vec<f32>,
    // SILK support, allocated on first use.
    silk: Option<Box<SilkDecoder>>,
    prev_mode: Option<Mode>,
    prev_redundancy: bool,
}

/// Why [`OpusDecoder::decode_packet`] or [`OpusDecoder::decode_packet_into`]
/// failed.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecodeError {
    /// A valid stream that needs something not implemented (packet loss concealment).
    Unsupported(&'static str),
    /// The packet framing is invalid (RFC 6716 §3).
    Packet(packet::PacketError),
    /// The output slice is too short for the packet.
    BufferTooSmall,
    /// The coded data is inconsistent with the packet length.
    Corrupt,
}

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DecodeError::Unsupported(what) => write!(f, "unsupported stream: {what}"),
            DecodeError::Packet(why) => write!(f, "invalid packet: {why}"),
            DecodeError::BufferTooSmall => f.write_str("output buffer too small"),
            DecodeError::Corrupt => f.write_str("corrupt frame data"),
        }
    }
}

impl std::error::Error for DecodeError {}

impl From<CeltError> for DecodeError {
    fn from(e: CeltError) -> Self {
        match e {
            CeltError::Corrupt => DecodeError::Corrupt,
        }
    }
}

/// The int32 conversion of libopus 1.6.1 `opus_decode24`: scale by 2^23 and round to nearest,
/// ties to even.
///
/// There is no clamp, so a loud decode can exceed the 24-bit range: clamp to
/// `-8_388_608..=8_388_607` before storing 3-byte samples. (libopus after 1.6.1 saturates at
/// +/-2^24; the two differ only beyond twice full scale.)
pub fn f32_to_i24(x: f32) -> i32 {
    // not `round_ties_even`: that is a libm call on baseline x86-64
    crate::arch::mathops::round_even_sat(x * 8_388_608.0)
}

impl Default for OpusDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl OpusDecoder {
    /// A stereo-output decoder (CC = 2), matching `opus_decoder_create(48000, 2)`.
    pub fn new() -> Self {
        OpusDecoder {
            celt: CeltDecoder::new(),
            final_rng: 0,
            fast: false,
            pcm_i24: Vec::new(),
            silk: None,
            prev_mode: None,
            prev_redundancy: false,
        }
    }

    /// Back to the state of a new decoder, to start another stream or continue after a seek. The
    /// setting of [`Self::set_fast`] stays.
    pub fn reset(&mut self) {
        let (fast, shortcut) = (self.fast, self.celt.mono_shortcut);
        *self = Self::new();
        self.set_fast(fast);
        self.set_mono_shortcut(shortcut);
    }

    /// Test knob: `false` synthesizes both channels of a mono frame, as libopus
    /// does. Output is identical either way.
    #[doc(hidden)]
    pub fn set_mono_shortcut(&mut self, on: bool) {
        self.celt.mono_shortcut = on;
    }

    /// Fast mode: fused multiply-add on the two serial recurrences (spreading
    /// rotation and de-emphasis), like FFmpeg. Output is no longer bit-exact
    /// with libopus. Needs AVX2 + FMA on x86-64; on aarch64 (NEON FMA is baseline) it also fuses
    /// the FFT butterflies, the IMDCT rotations and the comb filter, like a clang-built libopus.
    /// Experimental: what it changes may differ between versions.
    pub fn set_fast(&mut self, on: bool) {
        self.fast = on;
        self.celt.fast = on;
    }

    /// Final range coder state of the last frame (`OPUS_GET_FINAL_RANGE`).
    pub fn final_range(&self) -> u32 {
        self.final_rng
    }

    /// Decodes one Opus packet into interleaved stereo f32 samples appended
    /// to `out`. Returns the number of samples per channel. On error nothing
    /// is appended to `out`, but decoder state may already have advanced.
    ///
    /// Zero-fills the new samples first; use [`Self::decode_packet_into`] with
    /// a reused buffer to avoid that (and the `Vec` growth).
    pub fn decode_packet(&mut self, pkt: &[u8], out: &mut Vec<f32>) -> Result<usize, DecodeError> {
        let (toc, frames) = packet::split(pkt).map_err(DecodeError::Packet)?;
        let start = out.len();
        out.resize(start + 2 * toc.frame_size * frames.len(), 0.0);
        match self.decode_frames(&toc, &frames, &mut out[start..]) {
            Ok(n) => Ok(n),
            Err(e) => {
                out.truncate(start);
                Err(e)
            }
        }
    }

    /// Like [`Self::decode_packet`] but writes into `out`, which must hold at
    /// least `2 * samples_per_channel` values (at most 2 * 5760 for any
    /// packet). Returns the number of samples per channel; only the first
    /// `2 * n` values of `out` are written. Contents of `out` are unspecified
    /// after an error.
    pub fn decode_packet_into(&mut self, pkt: &[u8], out: &mut [f32]) -> Result<usize, DecodeError> {
        let (toc, frames) = packet::split(pkt).map_err(DecodeError::Packet)?;
        if out.len() < 2 * toc.frame_size * frames.len() {
            return Err(DecodeError::BufferTooSmall);
        }
        self.decode_frames(&toc, &frames, out)
    }

    /// [`Self::decode_packet`] with 24-bit integer output, the same values as libopus
    /// `opus_decode24`: see [`f32_to_i24`] for the range.
    pub fn decode_packet_i24(&mut self, pkt: &[u8], out: &mut Vec<i32>) -> Result<usize, DecodeError> {
        let mut pcm = std::mem::take(&mut self.pcm_i24);
        pcm.clear();
        let n = self.decode_packet(pkt, &mut pcm);
        if n.is_ok() {
            out.extend(pcm.iter().map(|&x| f32_to_i24(x)));
        }
        self.pcm_i24 = pcm;
        n
    }

    fn decode_frames(&mut self, toc: &packet::Toc, frames: &[&[u8]], out: &mut [f32]) -> Result<usize, DecodeError> {
        let n = toc.frame_size;
        // aarch64 fast mode: the fused (FMA) float paths of stock arm64 mode, for this call only.
        let _guard = (cfg!(target_arch = "aarch64") && self.fast)
            .then(|| crate::arch::stock_x86::ModeGuard::new(crate::arch::stock_x86::KernelMode::DecFast));
        for (i, fr) in frames.iter().enumerate() {
            self.decode_opus_frame(fr, toc, &mut out[2 * n * i..2 * n * (i + 1)])?;
        }
        Ok(n * frames.len())
    }

    /// One frame of `opus_decode_frame()` (no PLC, no FEC): SILK, hybrid or
    /// CELT, including CELT redundancy frames and mode-switch handling.
    fn decode_opus_frame(&mut self, data: &[u8], toc: &packet::Toc, pcm: &mut [f32]) -> Result<(), DecodeError> {
        const F5: usize = 240;
        const F2_5: usize = 120;
        let mode = toc.mode;
        let frame_size = toc.frame_size;
        let c = if toc.stereo { 2 } else { 1 };
        if data.len() <= 1 {
            // Lost/DTX frame: libopus would run PLC; we output silence.
            pcm.fill(0.0);
            self.final_rng = 0;
            return Ok(());
        }
        let prev = self.prev_mode;
        let mut transition = prev.is_some()
            && ((mode == Mode::Celt && prev != Some(Mode::Celt) && !self.prev_redundancy)
                || (mode != Mode::Celt && prev == Some(Mode::Celt)));
        if transition && mode == Mode::Celt {
            return Err(DecodeError::Unsupported("SILK/hybrid -> CELT switch without redundancy (needs SILK PLC)"));
        }
        let mut len = data.len() as i32;
        let mut dec = RangeDecoder::new(data);

        // SILK
        if mode != Mode::Celt {
            let mut silk = self.silk.take().unwrap_or_else(|| Box::new(SilkDecoder::new()));
            if prev == Some(Mode::Celt) {
                silk.reset();
            }
            let fs_khz = if mode == Mode::Hybrid { 16 } else { [8, 12, 16][(toc.config >> 2) as usize] };
            let r = silk.decode_with(&mut dec, fs_khz, (frame_size / 48).max(10), c, pcm);
            self.silk = Some(silk);
            if let Err(e) = r {
                return Err(match e {
                    crate::silk::decoder::SilkError::Corrupt => DecodeError::Corrupt,
                });
            }
        }

        // Redundancy signalling
        let hybrid = mode == Mode::Hybrid;
        let mut redundancy = false;
        let mut celt_to_silk = false;
        let mut red_bytes = 0i32;
        if mode != Mode::Celt && dec.tell() + 17 + 20 * hybrid as i32 <= 8 * len {
            redundancy = if hybrid { dec.bit_logp(12) } else { true };
            if redundancy {
                celt_to_silk = dec.bit_logp(1);
                red_bytes = if hybrid { dec.uint(256) as i32 + 2 } else { len - ((dec.tell() + 7) >> 3) };
                len -= red_bytes;
                if len * 8 < dec.tell() {
                    len = 0;
                    red_bytes = 0;
                    redundancy = false;
                }
                dec.shrink(red_bytes as usize);
            }
        }
        let start = if mode != Mode::Celt { 17 } else { 0 };
        if redundancy {
            transition = false;
        }
        if transition {
            return Err(DecodeError::Unsupported("CELT -> SILK/hybrid switch without redundancy (needs CELT PLC)"));
        }
        let end = toc.end_band;
        let red_data = &data[len as usize..(len + red_bytes) as usize];
        let mut red = [0.0f32; 2 * F5];
        let mut red_rng = 0u32;

        // 5 ms redundant frame for CELT -> SILK: always decoded (it updates
        // the CELT state) even when its audio is not used.
        if redundancy && celt_to_silk {
            let _ = self.celt.decode_frame(red_data, 1, c, 0, end, &mut red, false);
            red_rng = self.celt.rng;
        }

        if mode != Mode::Silk {
            if Some(mode) != prev && prev.is_some() && !self.prev_redundancy {
                self.celt.reset_state();
            }
            if len <= 1 {
                return Err(DecodeError::Unsupported("hybrid frame without CELT data (needs PLC)"));
            }
            let lm = packet::Toc { frame_size: frame_size.min(960), ..*toc }.lm();
            self.celt.decode_frame_ec(&mut dec, lm, c, start, end, pcm, mode != Mode::Celt)?;
        } else if prev == Some(Mode::Hybrid) && !(redundancy && celt_to_silk && self.prev_redundancy) {
            // Hybrid -> SILK: let the CELT MDCT fade out by decoding silence.
            let _ = self.celt.decode_frame(&[0xFF, 0xFF], 0, c, 0, end, &mut pcm[..2 * F2_5], true);
        }

        // 5 ms redundant frame for SILK -> CELT
        if redundancy && !celt_to_silk {
            self.celt.reset_state();
            let _ = self.celt.decode_frame(red_data, 1, c, 0, end, &mut red, false);
            red_rng = self.celt.rng;
            let n = frame_size;
            for i in 0..F2_5 {
                let w = WINDOW[i] * WINDOW[i];
                for ch in 0..2 {
                    let k = 2 * (n - F2_5 + i) + ch;
                    pcm[k] = w * red[2 * (F2_5 + i) + ch] + (1.0 - w) * pcm[k];
                }
            }
        }
        // CELT -> SILK: use the redundant audio unless the previous frame
        // was plain SILK (then the CELT state is stale).
        if redundancy && celt_to_silk && (prev != Some(Mode::Silk) || self.prev_redundancy) {
            pcm[..2 * F2_5].copy_from_slice(&red[..2 * F2_5]);
            for i in 0..F2_5 {
                let w = WINDOW[i] * WINDOW[i];
                for ch in 0..2 {
                    let k = 2 * (F2_5 + i) + ch;
                    pcm[k] = w * pcm[k] + (1.0 - w) * red[k];
                }
            }
        }
        self.prev_mode = Some(mode);
        self.prev_redundancy = redundancy && !celt_to_silk;
        self.final_rng = dec.rng() ^ red_rng;
        Ok(())
    }
}
