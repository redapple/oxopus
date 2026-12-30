//! SILK encoder (libopus float build: `silk/enc_API.c`, `silk/float/*`, NSQ),
//! ported in the rungs of docs/PLAN.md Phase 8. Shares types, constants,
//! tables and fixed-point helpers with the decoder in `silk.rs`.
//!
//! Layout, by C file:
//! - `entropy`: `encode_indices.c`, `encode_pulses.c`, shell coder, signs (S1);
//! - `resample`: the encoder direction of `silk_resampler` (48 kHz down to
//!   the internal rate: `resampler_private_down_FIR.c`, `_AR2.c`).

#[cfg(target_arch = "aarch64")]
#[path = "burg_neon.rs"]
mod burg;
#[cfg(target_arch = "x86_64")]
#[path = "burg_avx2.rs"]
mod burg;
pub(crate) mod control;
pub(crate) mod enc_api;
pub(crate) mod entropy;
pub(crate) mod fix;
pub(crate) mod flp;
pub(crate) mod frame;
pub(crate) mod gains;
pub(crate) mod ltp;
pub(crate) mod nlsf;
mod nlsf_search;
pub(crate) mod nsq;
pub(crate) mod pitch;
pub(crate) mod pred;
pub(crate) mod resample;
pub(crate) mod shape;
pub(crate) mod sigproc;
pub(crate) mod state;
pub(crate) mod stereo;
#[cfg(feature = "devtools")]
pub mod unit;
pub(crate) mod vad;
