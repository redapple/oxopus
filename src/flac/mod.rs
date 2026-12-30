//! FLAC input for `oxenc`: `fLaC` stream in, interleaved `i32` PCM out.
//!
//! Frames are decoded by the `rusty_flac` crate (frame header CRC-8 and frame CRC-16 checked).
//! This module parses the metadata and decides where the stream ends: at the declared length, so
//! trailing bytes (such as an ID3v1 tag) are ignored, while data that stops short of it is an
//! error. Native FLAC only, up to 32 bit; no Ogg FLAC, no seeking and no MD5 check. rusty_flac
//! does its own CPU detection: `OXOPUS_NO_SIMD` does not reach it.

mod stream;

pub use stream::StreamDecoder;

use rusty_flac::{DecodeError, FrameDecoder, StreamInfo};

/// Why a FLAC stream could not be decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlacError {
    /// No `fLaC` marker or no STREAMINFO block.
    NotFlac,
    /// A header, CRC or subframe is invalid, or the stream is truncated.
    Corrupt,
    /// Valid FLAC that this decoder does not handle (bits per sample changing mid-stream).
    Unsupported,
    /// The source of a [`StreamDecoder`] failed.
    Read,
}

impl std::fmt::Display for FlacError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            FlacError::NotFlac => "not a FLAC stream",
            FlacError::Corrupt => "corrupt or truncated FLAC stream",
            FlacError::Unsupported => "unsupported FLAC stream (bits per sample changes mid-stream)",
            FlacError::Read => "read error",
        })
    }
}

impl std::error::Error for FlacError {}

/// A decoded FLAC stream.
pub struct Flac {
    /// Interleaved samples, `channels` per frame, signed, `bits_per_sample` bits each.
    pub interleaved: Vec<i32>,
    pub channels: u32,
    pub bits_per_sample: u32,
    pub sample_rate: u32,
}

/// Stream parameters from STREAMINFO.
#[derive(Clone, Copy, Debug)]
pub struct Info {
    pub channels: u32,
    pub bits_per_sample: u32,
    pub sample_rate: u32,
    /// 0 when the encoder did not record it.
    pub total_samples: u64,
}

/// The frame decoder and what is left to produce, shared by [`Decoder`] and [`StreamDecoder`].
struct Frames {
    dec: FrameDecoder,
    info: Info,
    /// Interleaved samples still to produce (`usize::MAX` when the length is unknown).
    left: usize,
}

impl Frames {
    /// Parse the metadata; also returns the offset of the first frame.
    fn new(data: &[u8]) -> Result<(Self, usize), FlacError> {
        let (mut si, start) = parse_header(data)?;
        let info = Info {
            channels: si.channels,
            bits_per_sample: si.bits_per_sample,
            sample_rate: si.sample_rate,
            total_samples: si.total_samples,
        };
        let left = if si.total_samples == 0 {
            usize::MAX
        } else {
            (si.total_samples as usize).saturating_mul(si.channels as usize)
        };
        // 0 is "rate unknown": a frame header that states another rate than STREAMINFO is not an
        // error here, as STREAMINFO alone gives the rate.
        si.sample_rate = 0;
        let dec = FrameDecoder::new(si).map_err(error)?;
        Ok((Frames { dec, info, left }, start))
    }

    /// Decode the frame at `data[*pos..]`, see [`Decoder::next_frame`]. On an error nothing is
    /// appended and `pos` does not move.
    fn next(&mut self, data: &[u8], pos: &mut usize, out: &mut Vec<i32>) -> Result<bool, FlacError> {
        if self.left == 0 {
            return Ok(false);
        }
        let rest = data.get(*pos..).unwrap_or_default();
        if rest.is_empty() {
            if self.info.total_samples > 0 {
                return Err(FlacError::Corrupt); // cut on a frame boundary
            }
            return Ok(false);
        }
        let start = out.len();
        let (_, used) = self.dec.decode_frame_interleaved(rest, out).map_err(error)?;
        *pos += used;
        // Samples past the declared length are not audio.
        let got = out.len() - start;
        if got > self.left {
            out.truncate(start + self.left);
            self.left = 0;
        } else if self.left != usize::MAX {
            self.left -= got;
        }
        Ok(true)
    }
}

fn error(e: DecodeError) -> FlacError {
    match e {
        // libFLAC allows it; opusenc rescales per frame
        DecodeError::Inconsistent("frame bit depth") => FlacError::Unsupported,
        _ => FlacError::Corrupt,
    }
}

/// Frame-by-frame decoder over a FLAC file held in memory.
pub struct Decoder<'a> {
    data: &'a [u8],
    /// Start of the next frame.
    pos: usize,
    frames: Frames,
}

impl<'a> Decoder<'a> {
    /// Parse the metadata; the first call to [`next_frame`](Self::next_frame) decodes frame 0.
    pub fn new(data: &'a [u8]) -> Result<Self, FlacError> {
        let (frames, pos) = Frames::new(data)?;
        Ok(Decoder { data, pos, frames })
    }

    pub fn info(&self) -> Info {
        self.frames.info
    }

    /// Decode the next frame and append its interleaved samples to `out`. Returns `false` at the
    /// end of the stream: the declared length is reached, or the data ends and no length was
    /// declared. Data that ends short of the declared length is an error.
    pub fn next_frame(&mut self, out: &mut Vec<i32>) -> Result<bool, FlacError> {
        self.frames.next(self.data, &mut self.pos, out)
    }
}

/// Decode a whole native FLAC file held in memory.
pub fn decode(data: &[u8]) -> Result<Flac, FlacError> {
    let mut d = Decoder::new(data)?;
    let info = d.info();
    let want = (info.total_samples as usize).saturating_mul(info.channels as usize);
    let mut interleaved = Vec::with_capacity(want.min(data.len().saturating_mul(16)));
    while d.next_frame(&mut interleaved)? {}
    Ok(Flac {
        interleaved,
        channels: info.channels,
        bits_per_sample: info.bits_per_sample,
        sample_rate: info.sample_rate,
    })
}

/// The metadata blocks `(type, body)` of a native FLAC file, STREAMINFO included.
/// Stops at the first block that runs past the end.
pub fn metadata_blocks(data: &[u8]) -> Vec<(u8, &[u8])> {
    let mut out = Vec::new();
    let Some(mut rest) = data.strip_prefix(b"fLaC") else { return out };
    while let Some((h, tail)) = rest.split_first_chunk::<4>() {
        let len = u32::from_be_bytes([0, h[1], h[2], h[3]]) as usize;
        let Some((body, tail)) = tail.split_at_checked(len) else { break };
        out.push((h[0] & 0x7f, body));
        if h[0] & 0x80 != 0 {
            break;
        }
        rest = tail;
    }
    out
}

/// STREAMINFO and the offset of the first frame.
fn parse_header(data: &[u8]) -> Result<(StreamInfo, usize), FlacError> {
    let mut rest = data.strip_prefix(b"fLaC").ok_or(FlacError::NotFlac)?;
    let mut info = None;
    loop {
        let (h, tail) = rest.split_first_chunk::<4>().ok_or(FlacError::Corrupt)?;
        let len = u32::from_be_bytes([0, h[1], h[2], h[3]]) as usize;
        let (body, tail) = tail.split_at_checked(len).ok_or(FlacError::Corrupt)?;
        if h[0] & 0x7f == 0 {
            info = Some(StreamInfo::parse(body).map_err(error)?);
        }
        rest = tail;
        if h[0] & 0x80 != 0 {
            break;
        }
    }
    Ok((info.ok_or(FlacError::NotFlac)?, data.len() - rest.len()))
}
