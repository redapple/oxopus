//! The Opus layer (RFC 6716 sections 3 and 4.5; `opus_decoder.c`, `opus_encoder.c`): packet
//! framing, the public decoder and encoder, and the stream-level decisions the encoder takes
//! before it hands a frame to SILK or CELT.

pub(crate) mod config;
pub mod decoder;
pub mod encoder;
pub(crate) mod layer;
pub mod packet;
