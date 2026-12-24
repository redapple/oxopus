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

//! An Opus decoder and encoder (CELT, SILK and hybrid; mono and stereo) without dependencies,
//! bit-exact with plain-C float libopus 1.6.1: the same samples and the same packets.
//!
//! - [`OpusDecoder`]: packets to 48 kHz interleaved stereo.
//! - [`OpusEncoder`]: 48 kHz mono or stereo to packets, frames up to 20 ms.
//! - [`container::ogg::OggOpusDecoder`]: a whole `.opus` file, trimmed and with its gain applied.
//! - [`opusenc::writer::OggOpusWriter`]: audio at any rate to the `.opus` file `opusenc` writes.
//! - [`container`]: Ogg pages, OpusTags, and MP4 files from Ogg Opus.
//!
//! Not implemented: packet loss concealment, DTX, FEC, multistream (more than two channels), and
//! encoder frames longer than 20 ms.
//!
//! Until 1.0 a minor version may change the API. What is hidden from these docs, and everything
//! behind the `devtools` feature, may change in any version.
#![warn(missing_docs)]

pub use opus::decoder::{DecodeError, OpusDecoder};
pub use opus::encoder::{Application, Bandwidth, Bitrate, EncodeError, EncoderConfig, OpusEncoder, RateMode};

/// The examples of the README, compiled by `cargo test --doc`.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeExamples;

// Modules that the dev binaries and fuzz targets reach into are public (and hidden from the docs)
// behind the `devtools` feature, and `pub(crate)` otherwise.
macro_rules! dev_mod {
    ($(#[$m:meta])* $name:ident) => {
        #[cfg(feature = "devtools")]
        #[doc(hidden)]
        #[allow(missing_docs)]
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
// The input side of `oxenc`: public for that binary only.
#[doc(hidden)]
pub mod flac;
#[cfg(feature = "devtools")]
#[doc(hidden)]
#[allow(missing_docs)]
pub mod fuzzing;
pub mod opus;
pub mod opusenc;
dev_mod!(rangecoder);
dev_mod!(silk);
