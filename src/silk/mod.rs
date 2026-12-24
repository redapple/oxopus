//! SILK (RFC 6716 sections 4.2 and 5.2; libopus `silk/`): the linear-prediction codec used for
//! speech, and for the low band of hybrid frames.

pub(crate) mod codebooks;
pub(crate) mod decoder;
pub(crate) mod define;
dev_mod!(enc);
pub(crate) mod fixed;
pub(crate) mod nlsf;
pub(crate) mod resampler;
#[rustfmt::skip]
pub(crate) mod tables;
