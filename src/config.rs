//! Public configuration and error types of the encoder: bitrate, rate-control mode,
//! application, bandwidth, forced mode, `EncoderConfig` and `EncodeError`. They are
//! re-exported from `encoder`, which is where callers import them.

/// Bitrate setting, like `OPUS_SET_BITRATE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bitrate {
    /// libopus default: `60 * frame_rate + 48000 * channels` bit/s.
    Auto,
    /// 1.5 Mbit/s, i.e. as many bytes as the output buffer allows.
    Max,
    /// Target in bit/s, clamped to 500..=750000 per channel like libopus.
    Bits(i32),
}

/// Rate control, like `OPUS_SET_VBR` / `OPUS_SET_VBR_CONSTRAINT`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RateMode {
    /// Hard CBR: every packet has the same size (padded if needed).
    Cbr,
    /// Unconstrained VBR.
    Vbr,
    /// Constrained VBR (libopus default).
    Cvbr,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncodeError {
    InvalidChannels,
    InvalidComplexity,
    InvalidBitrate,
    InvalidLsbDepth,
    /// The PCM slice is empty or not a multiple of the channel count.
    InvalidPcmLength,
    /// Only 2.5, 5, 10 and 20 ms frames are supported.
    InvalidFrameSize,
    /// The output buffer is empty.
    BufferTooSmall,
    /// libopus would code a hybrid (or CELT) frame longer than 20 ms as repacketized 20 ms
    /// frames, which is not ported yet (docs/PLAN.md Phase 8). The encoder state is unspecified afterwards:
    /// call `reset()`.
    Unsupported,
}

impl std::fmt::Display for EncodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            EncodeError::InvalidChannels => "channels must be 1 or 2",
            EncodeError::InvalidComplexity => "complexity must be 0..=10",
            EncodeError::InvalidBitrate => "bitrate must be positive",
            EncodeError::InvalidLsbDepth => "lsb_depth must be 8..=24",
            EncodeError::InvalidPcmLength => "pcm length is zero or not a multiple of the channel count",
            EncodeError::InvalidFrameSize => "frame size must be 120, 240, 480 or 960 samples per channel",
            EncodeError::BufferTooSmall => "output buffer is empty",
            EncodeError::Unsupported => "libopus would code this frame as SILK or hybrid, which is not supported yet",
        })
    }
}

impl std::error::Error for EncodeError {}

/// `OPUS_APPLICATION_*`. `RestrictedLowDelay` is CELT-only with no look-ahead
/// delay compensation; `Audio` adds the Opus layer's 4 ms delay buffer and,
/// as it is ported (docs/PLAN.md Phase 6), the automatic mode, bandwidth and
/// channel decisions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Application {
    RestrictedLowDelay,
    Audio,
}

/// Coded audio bandwidth (`OPUS_BANDWIDTH_*`). `Auto` lets the encoder pick it
/// (fullband while the automatic decision is not ported, see docs/PLAN.md
/// Phase 6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bandwidth {
    Auto,
    /// 4 kHz (CELT end band 13).
    Narrowband,
    /// 6 kHz; CELT codes it as wideband.
    Mediumband,
    /// 8 kHz (end band 17); also what libopus uses for mediumband in CELT.
    Wideband,
    /// 12 kHz (end band 19).
    SuperWideband,
    /// 20 kHz (end band 21).
    Fullband,
}

impl Bandwidth {
    /// Wider than wideband (`Auto` counts as fullband).
    pub(crate) fn above_wb(self) -> bool {
        matches!(self, Bandwidth::SuperWideband | Bandwidth::Fullband | Bandwidth::Auto)
    }

    /// CELT end band and the bandwidth field of the TOC byte (0..=3).
    pub(crate) fn end_band(self) -> usize {
        match self {
            Bandwidth::Narrowband => 13,
            Bandwidth::Mediumband | Bandwidth::Wideband => 17,
            Bandwidth::SuperWideband => 19,
            Bandwidth::Auto | Bandwidth::Fullband => 21,
        }
    }
}

/// `OPUS_SET_FORCE_MODE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForceMode {
    Celt,
    Silk,
    Hybrid,
}

/// Encoder settings; `Default` matches a fresh libopus encoder (stereo, auto
/// bitrate, complexity 9, constrained VBR, 24-bit input).
#[derive(Clone, Copy, Debug)]
pub struct EncoderConfig {
    pub channels: usize,
    pub bitrate: Bitrate,
    pub complexity: i32,
    pub rate_mode: RateMode,
    /// Significant bits of the input (`OPUS_SET_LSB_DEPTH`), 8..=24.
    pub lsb_depth: i32,
}

impl Default for EncoderConfig {
    fn default() -> Self {
        EncoderConfig { channels: 2, bitrate: Bitrate::Auto, complexity: 9, rate_mode: RateMode::Cvbr, lsb_depth: 24 }
    }
}
