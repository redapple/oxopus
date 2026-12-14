//! Minimal FLAC decoder for `oxenc` input: `fLaC` stream in, interleaved `i32` PCM out.
//!
//! Vendored and trimmed from the decoder of `libflac-rs-fast` (a faster, byte-identical fork of
//! `libflac-rs`, itself a Rust port of Xiph's libFLAC; BSD-3-Clause, see `NOTICE`). Only what
//! `oxenc` needs is kept: native FLAC (up to 24 bits per sample on the `i32` fast path, above that
//! the `i64` path of `wide.rs`), no Ogg FLAC, no seeking and no MD5 check (frame headers and every frame are CRC-checked, so corruption is
//! still caught). Changes against the original: the AVX2 dispatch checks every feature it
//! enables (not only AVX2) and honours `OXOPUS_NO_SIMD`; a negative LPC quantisation shift and
//! the "bits per sample from STREAMINFO" frame code are handled instead of misparsed; decoding
//! stops at the declared length so trailing bytes (such as an ID3v1 tag) are ignored.

#![allow(unknown_lints, clippy::chunks_exact_to_as_chunks)] // keep MSRV low

mod bitreader;
mod crc;
mod wide;

use bitreader::BitReader;
use crc::{crc16, crc8};

/// Why a FLAC stream could not be decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlacError {
    /// No `fLaC` marker or no STREAMINFO block.
    NotFlac,
    /// A header, CRC or subframe is invalid, or the stream is truncated.
    Corrupt,
    /// Valid FLAC that this decoder does not handle (bits per sample changing mid-stream).
    Unsupported,
}

impl std::fmt::Display for FlacError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            FlacError::NotFlac => "not a FLAC stream",
            FlacError::Corrupt => "corrupt or truncated FLAC stream",
            FlacError::Unsupported => "unsupported FLAC stream (bits per sample changes mid-stream)",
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

/// Frame-by-frame decoder over a FLAC file held in memory.
pub struct Decoder<'a> {
    data: &'a [u8],
    br: BitReader<'a>,
    info: Info,
    scratch: Scratch,
    /// Interleaved samples still to produce (`usize::MAX` when the length is unknown).
    left: usize,
}

impl<'a> Decoder<'a> {
    /// Parse the metadata; the first call to [`next_frame`](Self::next_frame) decodes frame 0.
    pub fn new(data: &'a [u8]) -> Result<Self, FlacError> {
        let mut br = BitReader::new(data);
        let si = parse_header(&mut br)?;
        let left = if si.total_samples == 0 {
            usize::MAX
        } else {
            (si.total_samples as usize).saturating_mul(si.channels as usize)
        };
        let info = Info {
            channels: si.channels,
            bits_per_sample: si.bits_per_sample,
            sample_rate: si.sample_rate,
            total_samples: si.total_samples,
        };
        Ok(Decoder { data, br, info, scratch: Scratch::default(), left })
    }

    pub fn info(&self) -> Info {
        self.info
    }

    /// Decode the next frame and append its interleaved samples to `out`. Returns `false` at the
    /// end of the stream: the declared length is reached, or the data ends and no length was
    /// declared. Data that ends short of the declared length is an error.
    pub fn next_frame(&mut self, out: &mut Vec<i32>) -> Result<bool, FlacError> {
        if self.left == 0 {
            return Ok(false);
        }
        if self.br.byte_pos() >= self.data.len() {
            if self.info.total_samples > 0 {
                return Err(FlacError::Corrupt); // cut on a frame boundary
            }
            return Ok(false);
        }
        let h = parse_frame_header(&mut self.br, self.info.bits_per_sample).ok_or(FlacError::Corrupt)?;
        if h.channels != self.info.channels {
            return Err(FlacError::Corrupt);
        }
        if h.bits_per_sample != self.info.bits_per_sample {
            return Err(FlacError::Unsupported); // libFLAC allows it; opusenc rescales per frame
        }
        let start = out.len();
        if h.bits_per_sample <= 24 {
            decode_frame_fast(&mut self.br, &h, &mut self.scratch, out)
        } else {
            wide::decode_frame(&mut self.br, &h, &mut self.scratch.resid, out)
        }
        .ok_or(FlacError::Corrupt)?;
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

struct StreamInfo {
    sample_rate: u32,
    channels: u32,
    bits_per_sample: u32,
    total_samples: u64,
}

/// Parse the `fLaC` marker and the metadata blocks (only STREAMINFO is interpreted), leaving
/// `br` at the first audio frame.
fn parse_header(br: &mut BitReader) -> Result<StreamInfo, FlacError> {
    if br.read_raw_u32(32) != Some(0x664c_6143) {
        return Err(FlacError::NotFlac);
    }
    let mut info: Option<StreamInfo> = None;
    loop {
        let is_last = br.read_raw_u32(1).ok_or(FlacError::Corrupt)? == 1;
        let block_type = br.read_raw_u32(7).ok_or(FlacError::Corrupt)?;
        let length = br.read_raw_u32(24).ok_or(FlacError::Corrupt)? as usize;
        if block_type == 0 {
            if length < 34 {
                return Err(FlacError::Corrupt);
            }
            let mut field = |bits| br.read_raw_u32(bits).ok_or(FlacError::Corrupt);
            let (_min_bs, _max_bs, _min_fs, _max_fs) = (field(16)?, field(16)?, field(24)?, field(24)?);
            let sample_rate = field(20)?;
            let channels = field(3)? + 1;
            let bits_per_sample = field(5)? + 1;
            let total_samples = br.read_raw_u64(36).ok_or(FlacError::Corrupt)?;
            br.skip_bytes(16 + (length - 34)).ok_or(FlacError::Corrupt)?; // MD5 and any excess
            info = Some(StreamInfo { sample_rate, channels, bits_per_sample, total_samples });
        } else {
            br.skip_bytes(length).ok_or(FlacError::Corrupt)?;
        }
        if is_last {
            break;
        }
    }
    info.ok_or(FlacError::NotFlac)
}

#[derive(Clone, Copy)]
enum ChannelAssignment {
    Independent,
    LeftSide,
    RightSide,
    MidSide,
}

struct FrameHeader {
    frame_start: usize,
    blocksize: usize,
    channels: u32,
    bits_per_sample: u32,
    assignment: ChannelAssignment,
}

/// Parse and CRC-8-check a frame header; the reader is left at the first subframe.
fn parse_frame_header(br: &mut BitReader, stream_bps: u32) -> Option<FrameHeader> {
    let frame_start = br.byte_pos();

    // --- header ---
    if br.read_raw_u32(14)? != 0x3ffe {
        return None; // sync
    }
    if br.read_raw_u32(1)? != 0 {
        return None; // reserved bit
    }
    let blocking_strategy = br.read_raw_u32(1)?; // 0 = fixed, 1 = variable block size
    let bs_code = br.read_raw_u32(4)?;
    let sr_code = br.read_raw_u32(4)?;
    let ca_code = br.read_raw_u32(4)?;
    let bps_code = br.read_raw_u32(3)?;
    if br.read_raw_u32(1)? != 0 {
        return None; // reserved bit
    }
    // Fixed block size carries the frame number (UTF-8 u32); variable carries the
    // first sample number (UTF-8 u64). We track samples by summing block sizes, so
    // the value is discarded — but the two forms consume different byte counts, so
    // the right one must be read for the rest of the header (and CRC-8) to align.
    if blocking_strategy == 0 {
        let _frame_number = br.read_utf8_u32()?;
    } else {
        let _sample_number = br.read_utf8_u64()?;
    }

    let blocksize = match bs_code {
        1 => 192,
        2 => 576,
        3 => 1152,
        4 => 2304,
        5 => 4608,
        6 => br.read_raw_u32(8)? as usize + 1,
        7 => br.read_raw_u32(16)? as usize + 1,
        8 => 256,
        9 => 512,
        10 => 1024,
        11 => 2048,
        12 => 4096,
        13 => 8192,
        14 => 16384,
        15 => 32768,
        _ => return None, // 0 reserved
    };
    let _sample_rate = match sr_code {
        // only consumed: STREAMINFO carries the rate
        1 => 88200,
        2 => 176400,
        3 => 192000,
        4 => 8000,
        5 => 16000,
        6 => 22050,
        7 => 24000,
        8 => 32000,
        9 => 44100,
        10 => 48000,
        11 => 96000,
        12 => br.read_raw_u32(8)? * 1000,
        13 => br.read_raw_u32(16)?,
        14 => br.read_raw_u32(16)? * 10,
        _ => 0, // 0 = from STREAMINFO, 15 invalid
    };
    let bits_per_sample = match bps_code {
        1 => 8,
        2 => 12,
        4 => 16,
        5 => 20,
        6 => 24,
        7 => 32,
        0 => stream_bps,  // "get from STREAMINFO"
        _ => return None, // 3 reserved
    };
    let (assignment, channels) = match ca_code {
        0..=7 => (ChannelAssignment::Independent, ca_code + 1),
        8 => (ChannelAssignment::LeftSide, 2),
        9 => (ChannelAssignment::RightSide, 2),
        10 => (ChannelAssignment::MidSide, 2),
        _ => return None,
    };

    // CRC-8 over the header bytes just read (the reader is byte-aligned here).
    let computed_crc8 = crc8(br.bytes_since(frame_start));
    if br.read_raw_u32(8)? as u8 != computed_crc8 {
        return None;
    }

    Some(FrameHeader { frame_start, blocksize, channels, bits_per_sample, assignment })
}

/// Reusable per-stream buffers for the fast (`i32`) decode path.
#[derive(Default)]
struct Scratch {
    chans: Vec<Vec<i32>>,
    resid: Vec<i32>,
}

/// Fast frame body for streams of at most 24 bits per sample: every channel fits
/// `i32` (side channel included), so subframes are decoded straight into reused
/// `i32` buffers and un-decorrelated + interleaved into `out` in a single pass.
#[inline(always)]
fn decode_frame_fast_impl(br: &mut BitReader, h: &FrameHeader, sc: &mut Scratch, out: &mut Vec<i32>) -> Option<()> {
    let n = h.blocksize;
    let nch = h.channels as usize;
    if sc.chans.len() < nch {
        sc.chans.resize_with(nch, Vec::new);
    }
    for ch in 0..nch {
        let side = matches!(
            (h.assignment, ch),
            (ChannelAssignment::LeftSide, 1) | (ChannelAssignment::RightSide, 0) | (ChannelAssignment::MidSide, 1)
        );
        let channel_bps = h.bits_per_sample + u32::from(side);
        decode_subframe_fast(br, n, channel_bps, &mut sc.chans[ch], &mut sc.resid)?;
    }

    br.align_to_byte();
    let computed_crc16 = crc16(br.bytes_since(h.frame_start));
    if br.read_raw_u32(16)? as u16 != computed_crc16 {
        return None;
    }

    let base = out.len();
    out.resize(base + n * nch, 0);
    let dst = &mut out[base..];
    let ch = &sc.chans;
    match h.assignment {
        ChannelAssignment::Independent => {
            for (i, frame) in dst.chunks_exact_mut(nch).enumerate() {
                for (o, c) in frame.iter_mut().zip(ch.iter()) {
                    *o = c[i];
                }
            }
        }
        ChannelAssignment::LeftSide => {
            for ((o, &l), &s) in dst.chunks_exact_mut(2).zip(&ch[0][..n]).zip(&ch[1][..n]) {
                o[0] = l;
                o[1] = l.wrapping_sub(s);
            }
        }
        ChannelAssignment::RightSide => {
            for ((o, &s), &r) in dst.chunks_exact_mut(2).zip(&ch[0][..n]).zip(&ch[1][..n]) {
                o[0] = r.wrapping_add(s);
                o[1] = r;
            }
        }
        ChannelAssignment::MidSide => {
            for ((o, &m), &s) in dst.chunks_exact_mut(2).zip(&ch[0][..n]).zip(&ch[1][..n]) {
                let mid2 = (m << 1) | (s & 1);
                o[0] = mid2.wrapping_add(s) >> 1;
                o[1] = mid2.wrapping_sub(s) >> 1;
            }
        }
    }
    Some(())
}

fn decode_frame_fast(br: &mut BitReader, h: &FrameHeader, sc: &mut Scratch, out: &mut Vec<i32>) -> Option<()> {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_bmi() {
        // SAFETY: every feature enabled on `decode_frame_fast_avx2` was just verified at runtime.
        return unsafe { decode_frame_fast_avx2(br, h, sc, out) };
    }
    decode_frame_fast_impl(br, h, sc, out)
}

/// The CPU features `decode_frame_fast_avx2` is compiled with (AVX2 plus the bit-manipulation
/// instructions LLVM uses for the unary/Rice decode), and `OXOPUS_NO_SIMD` unset.
#[cfg(target_arch = "x86_64")]
fn has_avx2_bmi() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::cpu::avx2()
            && std::arch::is_x86_feature_detected!("bmi1")
            && std::arch::is_x86_feature_detected!("bmi2")
            && std::arch::is_x86_feature_detected!("lzcnt")
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
unsafe fn decode_frame_fast_avx2(
    br: &mut BitReader,
    h: &FrameHeader,
    sc: &mut Scratch,
    out: &mut Vec<i32>,
) -> Option<()> {
    decode_frame_fast_impl(br, h, sc, out)
}

/// `i32` twin of [`decode_subframe`] (valid when `channel_bps <= 25`).
#[inline(always)]
fn decode_subframe_fast(
    br: &mut BitReader,
    blocksize: usize,
    channel_bps: u32,
    data: &mut Vec<i32>,
    resid: &mut Vec<i32>,
) -> Option<()> {
    let header = br.read_raw_u32(8)?;
    let wasted = if header & 1 == 1 { br.read_unary()? + 1 } else { 0 };
    let type6 = (header >> 1) & 0x3f;
    let subframe_bps = channel_bps.checked_sub(wasted)?;
    data.resize(blocksize, 0);

    if type6 == 0 {
        let v = br.read_signed(subframe_bps)? as i32;
        data.fill(v);
    } else if type6 == 1 {
        for d in data.iter_mut() {
            *d = br.read_signed(subframe_bps)? as i32;
        }
    } else if type6 & 0x20 != 0 {
        let order = ((type6 & 0x1f) + 1) as usize;
        if order > blocksize {
            return None;
        }
        for d in data.iter_mut().take(order) {
            *d = br.read_signed(subframe_bps)? as i32;
        }
        let precision = br.read_raw_u32(4)? + 1;
        let shift = sign_extend5(br.read_raw_u32(5)?);
        if shift < 0 {
            return None; // invalid: negative quantisation shift
        }
        // Coefficients stored reversed so the dot product runs forward over the history.
        let mut qrev = [0i32; 32];
        for k in 0..order {
            qrev[order - 1 - k] = br.read_signed(precision)? as i32;
        }
        let qrev = &qrev[..order];
        decode_residual_into(br, blocksize, order, resid)?;
        let ilog2_order = 31 - (order as u32).leading_zeros();
        if subframe_bps + precision + ilog2_order <= 32 && (0..32).contains(&shift) {
            // libFLAC's own condition for 32-bit prediction arithmetic.
            for i in order..blocksize {
                let (hist, rest) = data.split_at_mut(i);
                let mut sum = 0i32;
                for (&c, &x) in qrev.iter().zip(&hist[i - order..]) {
                    sum = sum.wrapping_add(c.wrapping_mul(x));
                }
                rest[0] = resid[i - order].wrapping_add(sum >> shift);
            }
        } else {
            for i in order..blocksize {
                let (hist, rest) = data.split_at_mut(i);
                let mut sum = 0i64;
                for (&c, &x) in qrev.iter().zip(&hist[i - order..]) {
                    sum += c as i64 * x as i64;
                }
                rest[0] = (resid[i - order] as i64 + (sum >> shift)) as i32;
            }
        }
    } else if type6 & 0x08 != 0 {
        let order = (type6 & 0x07) as usize;
        if order > blocksize {
            return None;
        }
        for d in data.iter_mut().take(order) {
            *d = br.read_signed(subframe_bps)? as i32;
        }
        decode_residual_into(br, blocksize, order, resid)?;
        for i in order..blocksize {
            let r = resid[i - order];
            data[i] = match order {
                0 => r,
                1 => r.wrapping_add(data[i - 1]),
                2 => r.wrapping_add(data[i - 1].wrapping_mul(2)).wrapping_sub(data[i - 2]),
                3 => r
                    .wrapping_add(data[i - 1].wrapping_mul(3))
                    .wrapping_sub(data[i - 2].wrapping_mul(3))
                    .wrapping_add(data[i - 3]),
                _ => r
                    .wrapping_add(data[i - 1].wrapping_mul(4))
                    .wrapping_sub(data[i - 2].wrapping_mul(6))
                    .wrapping_add(data[i - 3].wrapping_mul(4))
                    .wrapping_sub(data[i - 4]),
            };
        }
    } else {
        return None;
    }

    if wasted > 0 {
        for d in data.iter_mut() {
            *d = d.wrapping_shl(wasted);
        }
    }
    Some(())
}

/// [`decode_residual`] into a reusable buffer.
#[inline(always)]
fn decode_residual_into(br: &mut BitReader, blocksize: usize, order: usize, residual: &mut Vec<i32>) -> Option<()> {
    let is_rice2 = br.read_raw_u32(2)? == 1;
    let param_len = if is_rice2 { 5 } else { 4 };
    let escape = if is_rice2 { 31 } else { 15 };
    let partition_order = br.read_raw_u32(4)?;
    let partitions = 1usize << partition_order;

    residual.resize(blocksize - order, 0);
    let mut idx = 0usize;
    for p in 0..partitions {
        let count =
            if p == 0 { (blocksize >> partition_order).checked_sub(order)? } else { blocksize >> partition_order };
        let end = idx.checked_add(count).filter(|&e| e <= residual.len())?;
        let param = br.read_raw_u32(param_len)?;
        if param == escape {
            let raw_bits = br.read_raw_u32(5)?;
            for r in &mut residual[idx..end] {
                *r = br.read_signed(raw_bits)? as i32;
            }
        } else {
            br.read_rice_signed_block(&mut residual[idx..end], param)?;
        }
        idx = end;
    }
    Some(())
}

/// Sign-extend a 5-bit quantization shift (always non-negative in practice).
fn sign_extend5(v: u32) -> i32 {
    ((v << 27) as i32) >> 27
}
