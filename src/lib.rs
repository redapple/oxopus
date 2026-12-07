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

#[doc(hidden)]
pub mod analysis;
pub(crate) mod analysis_tables;
pub(crate) mod bands;
#[doc(hidden)]
pub mod celt;
pub mod decoder;
pub(crate) mod ec;
pub(crate) mod enc_bands;
pub mod encoder;
pub(crate) mod energy;
#[cfg(target_arch = "aarch64")]
mod fast_neon;
#[cfg(target_arch = "x86_64")]
pub(crate) mod fft_avx2;
#[cfg(target_arch = "aarch64")]
mod fft_neon;
pub mod fuzzing;
#[cfg(target_arch = "aarch64")]
mod imdct_neon;
pub(crate) mod mathops;
pub(crate) mod mdct;
#[rustfmt::skip]
pub(crate) mod modes;
pub mod ogg;
pub mod oggopus_enc;
pub(crate) mod opus_layer;
pub mod packet;
pub(crate) mod pitch;
#[rustfmt::skip]
pub(crate) mod pvq_table;
#[doc(hidden)]
pub mod range;
pub(crate) mod range_enc;
pub(crate) mod rate;
pub(crate) mod resampler;
pub(crate) mod silk;
#[doc(hidden)]
pub mod silk_enc;
#[rustfmt::skip]
pub(crate) mod silk_tables;
pub(crate) mod stock_x86;
#[rustfmt::skip]
#[doc(hidden)]
pub mod tables;
pub(crate) mod vq;

/// NEON kernels on, unless `OXOPUS_NO_SIMD` is set (read once: `getenv` per call showed up in profiles).
#[cfg(target_arch = "aarch64")]
pub(crate) fn neon_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OXOPUS_NO_SIMD").is_none())
}
