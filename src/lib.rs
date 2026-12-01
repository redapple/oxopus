//! A contained, CELT-only Opus decoder.
//!
//! Milestone 1: Ogg demux, Opus packet framing (RFC 6716 §3), range decoder
//! (§4.1) and the CELT frame prefix: silence, postfilter, transient, intra,
//! coarse energy symbols, tf_res and spread.

pub mod celt;
pub mod ogg;
pub mod packet;
pub mod range;
pub mod tables;
