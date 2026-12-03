//! A contained Opus decoder (CELT, SILK and hybrid; mono or stereo), bit-exact
//! with plain-C float libopus. Output is always 48 kHz interleaved stereo f32.
//!
//! Entry points: [`ogg::parse`] (minimal Ogg demux), [`packet::split`] (RFC 6716
//! §3 framing) and [`decoder::OpusDecoder::decode_packet`] (the decoder itself).
//! Packet loss concealment is not implemented.

pub mod analysis;
pub mod analysis_tables;
pub mod bands;
pub mod celt;
pub mod decoder;
pub(crate) mod ec;
pub(crate) mod energy;
pub mod enc_bands;
pub mod encoder;
#[cfg(target_arch = "x86_64")]
pub mod fft_avx2;
pub mod mathops;
pub mod mdct;
pub mod modes;
pub mod ogg;
pub mod packet;
pub mod pitch;
pub mod pvq_table;
pub mod range;
pub mod range_enc;
pub mod rate;
pub mod silk;
pub mod silk_tables;
pub mod tables;
pub mod vq;
