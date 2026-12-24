//! CELT (RFC 6716 sections 4.3 and 5.3; libopus `celt/`): the transform codec used for music,
//! and for the high band of hybrid frames. The decoder side is `decoder`, `rate`, `bands`, `vq`
//! and `mdct`; the encoder adds `frontend`, `enc_bands`, `band_decisions`, `pitch`, `tone` and
//! `transient`. `energy`, `bands`, `vq` and `mdct` hold what both directions share.

pub(crate) mod angle;
pub(crate) mod band_decisions;
pub(crate) mod bands;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) mod deemph;
dev_mod!(decoder);
pub(crate) mod enc_bands;
pub(crate) mod encoder;
pub(crate) mod energy;
pub(crate) mod frontend;
pub(crate) mod mdct;
#[rustfmt::skip]
pub(crate) mod modes;
pub(crate) mod pitch;
pub(crate) mod pitch_bounds;
pub(crate) mod pvq_small;
#[rustfmt::skip]
pub(crate) mod pvq_table;
pub(crate) mod rate;
dev_mod!(
    #[rustfmt::skip]
    tables
);
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod tf_bounds;
pub(crate) mod tone;
pub(crate) mod transient;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod transient_bounds;
pub(crate) mod vq;
