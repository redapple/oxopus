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
//! Entry points: [`container::ogg::parse`] (minimal Ogg demux), [`opus::packet::split`] (RFC 6716
//! §3 framing) and [`opus::decoder::OpusDecoder::decode_packet`] (the decoder itself).
//! Packet loss concealment is not implemented.

// Modules that the dev binaries and fuzz targets reach into are public (and hidden from the docs)
// behind the `devtools` feature, and `pub(crate)` otherwise.
macro_rules! dev_mod {
    ($(#[$m:meta])* $name:ident) => {
        #[cfg(feature = "devtools")]
        #[doc(hidden)]
        $(#[$m])*
        pub mod $name;
        #[cfg(not(feature = "devtools"))]
        $(#[$m])*
        pub(crate) mod $name;
    };
}

// The layout follows RFC 6716: packet framing (section 3), the range coder (4.1 / 5.1), SILK
// (4.2 / 5.2), CELT (4.3 / 5.3) and the Opus layer on top; see docs/LAYOUT.md.
dev_mod!(analysis);
pub(crate) mod arch;
dev_mod!(celt);
pub mod container;
#[cfg(feature = "flac")]
pub mod flac;
#[cfg(feature = "devtools")]
#[doc(hidden)]
pub mod fuzzing;
pub mod opus;
pub mod opusenc;
dev_mod!(rangecoder);
dev_mod!(silk);
