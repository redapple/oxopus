//! SILK (RFC 6716 sections 4.2 and 5.2; libopus `silk/`): the linear-prediction codec used for
//! speech, and for the low band of hybrid frames.

pub(crate) mod decoder;
dev_mod!(enc);
#[rustfmt::skip]
pub(crate) mod tables;
