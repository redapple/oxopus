#![allow(
    // Table constants must match libopus digit for digit, even past f32 precision.
    clippy::excessive_precision,
    clippy::approx_constant,
    // Ports mirror libopus loop structure; NaN-propagating compares and
    // min/max/clamp patterns must not be rewritten (bit-exact on NaN input).
    clippy::manual_clamp,
    clippy::eq_op,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::unnecessary_min_or_max,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::explicit_counter_loop
)]

//! A contained Opus decoder (CELT, SILK and hybrid; mono or stereo), bit-exact
//! with plain-C float libopus. Output is always 48 kHz interleaved stereo f32.
//!
//! Entry points: [`ogg::parse`] (minimal Ogg demux), [`packet::split`] (RFC 6716
//! §3 framing) and [`decoder::OpusDecoder::decode_packet`] (the decoder itself).
//! Packet loss concealment is not implemented.

#[cfg(feature = "devtools")]
#[doc(hidden)]
pub mod analysis;
#[cfg(not(feature = "devtools"))]
pub(crate) mod analysis;
pub(crate) mod analysis_tables;
pub(crate) mod bands;
#[cfg(feature = "devtools")]
#[doc(hidden)]
pub mod celt;
#[cfg(not(feature = "devtools"))]
pub(crate) mod celt;
pub(crate) mod cpu;
pub mod decoder;
pub(crate) mod ec;
pub(crate) mod enc_bands;
pub mod encoder;
pub(crate) mod energy;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) mod fast;
#[cfg(target_arch = "aarch64")]
mod fast_neon;
#[cfg(target_arch = "x86_64")]
pub(crate) mod fft_avx2;
#[cfg(target_arch = "aarch64")]
mod fft_neon;
pub mod flac;
#[cfg(feature = "devtools")]
#[doc(hidden)]
pub mod fuzzing;
#[cfg(target_arch = "aarch64")]
mod imdct_neon;
pub(crate) mod mathops;
pub(crate) mod mdct;
#[rustfmt::skip]
pub(crate) mod modes;
pub mod mp4;
pub mod ogg;
pub mod oggopus_enc;
pub(crate) mod opus_layer;
pub mod packet;
pub(crate) mod pitch;
pub mod tags;
#[rustfmt::skip]
pub(crate) mod pvq_table;
#[cfg(feature = "devtools")]
#[doc(hidden)]
pub mod range;
#[cfg(not(feature = "devtools"))]
pub(crate) mod range;
pub(crate) mod range_enc;
pub(crate) mod rate;
pub(crate) mod resampler;
pub(crate) mod silk;
#[cfg(feature = "devtools")]
#[doc(hidden)]
pub mod silk_enc;
#[cfg(not(feature = "devtools"))]
pub(crate) mod silk_enc;
#[rustfmt::skip]
pub(crate) mod silk_tables;
pub(crate) mod stock_arm;
pub(crate) mod stock_x86;
#[rustfmt::skip]
#[cfg(feature = "devtools")]
#[doc(hidden)]
pub mod tables;
#[rustfmt::skip]
#[cfg(not(feature = "devtools"))]
pub(crate) mod tables;
pub(crate) mod band_decisions;
pub(crate) mod config;
pub(crate) mod frontend;
pub(crate) mod tone;
pub(crate) mod transient;
pub(crate) mod vq;
