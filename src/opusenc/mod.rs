//! Compatibility with `opusenc` (opus-tools 0.2 on libopusenc 0.3): the Ogg Opus writer that
//! reproduces its files byte for byte, and the speex resampler it uses.

pub(crate) mod resampler;
pub mod writer;
