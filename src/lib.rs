//! A contained, CELT-only Opus decoder.
//!
//! Milestone 1: Ogg demux, Opus packet framing (RFC 6716 §3), range decoder
//! (§4.1) and the CELT frame prefix: silence, postfilter, transient, intra,
//! coarse energy symbols, tf_res and spread.

pub mod bands;
pub mod celt;
pub mod decoder;
#[cfg(target_arch = "x86_64")]
pub mod fft_avx2;
pub mod mathops;
pub mod mdct;
pub mod modes;
pub mod ogg;
pub mod packet;
pub mod pvq_table;
pub mod range;
pub mod rate;
pub mod silk;
pub mod silk_tables;
pub mod tables;
pub mod vq;
