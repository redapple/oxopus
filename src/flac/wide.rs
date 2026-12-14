//! Frames above 24 bits per sample. A side channel needs one bit more than the stream (33 at
//! 32 bits), so subframes are decoded into `i64`. Plain scalar code, kept apart so that the
//! `i32` path of 8..24-bit streams is untouched. Residuals are 32-bit by the FLAC format.

use super::{crc16, decode_residual_into, sign_extend5, BitReader, ChannelAssignment, FrameHeader};

/// Decode one frame body and append its interleaved samples to `out`.
pub(super) fn decode_frame(
    br: &mut BitReader,
    h: &FrameHeader,
    resid: &mut Vec<i32>,
    out: &mut Vec<i32>,
) -> Option<()> {
    let n = h.blocksize;
    let mut chans = Vec::with_capacity(h.channels as usize);
    for ch in 0..h.channels as usize {
        let side = matches!(
            (h.assignment, ch),
            (ChannelAssignment::LeftSide, 1) | (ChannelAssignment::RightSide, 0) | (ChannelAssignment::MidSide, 1)
        );
        chans.push(decode_subframe(br, n, h.bits_per_sample + u32::from(side), resid)?);
    }

    br.align_to_byte();
    let computed_crc16 = crc16(br.bytes_since(h.frame_start));
    if br.read_raw_u32(16)? as u16 != computed_crc16 {
        return None;
    }

    out.reserve(n * chans.len());
    for i in 0..n {
        match h.assignment {
            ChannelAssignment::Independent => out.extend(chans.iter().map(|c| c[i] as i32)),
            ChannelAssignment::LeftSide => {
                let (l, s) = (chans[0][i], chans[1][i]);
                out.extend([l as i32, l.wrapping_sub(s) as i32]);
            }
            ChannelAssignment::RightSide => {
                let (s, r) = (chans[0][i], chans[1][i]);
                out.extend([r.wrapping_add(s) as i32, r as i32]);
            }
            ChannelAssignment::MidSide => {
                let (m, s) = (chans[0][i], chans[1][i]);
                let mid2 = (m << 1) | (s & 1);
                out.extend([(mid2.wrapping_add(s) >> 1) as i32, (mid2.wrapping_sub(s) >> 1) as i32]);
            }
        }
    }
    Some(())
}

fn decode_subframe(br: &mut BitReader, blocksize: usize, channel_bps: u32, resid: &mut Vec<i32>) -> Option<Vec<i64>> {
    let header = br.read_raw_u32(8)?;
    let wasted = if header & 1 == 1 { br.read_unary()? + 1 } else { 0 };
    let type6 = (header >> 1) & 0x3f;
    let bps = channel_bps.checked_sub(wasted)?;
    let mut data = vec![0i64; blocksize];

    if type6 == 0 {
        data.fill(br.read_signed(bps)?);
    } else if type6 == 1 {
        for d in data.iter_mut() {
            *d = br.read_signed(bps)?;
        }
    } else {
        // LPC (quantised coefficients) or a fixed predictor (binomial ones, no shift).
        let order = if type6 & 0x20 != 0 {
            (type6 & 0x1f) as usize + 1
        } else if type6 & 0x38 == 0x08 && type6 & 0x07 <= 4 {
            (type6 & 0x07) as usize
        } else {
            return None;
        };
        if order > blocksize {
            return None;
        }
        for d in data.iter_mut().take(order) {
            *d = br.read_signed(bps)?;
        }
        let mut coef = [0i64; 32]; // coef[0] weighs the previous sample
        let mut shift = 0;
        if type6 & 0x20 != 0 {
            let precision = br.read_raw_u32(4)? + 1;
            shift = sign_extend5(br.read_raw_u32(5)?);
            if shift < 0 {
                return None;
            }
            for c in coef.iter_mut().take(order) {
                *c = br.read_signed(precision)?;
            }
        } else {
            const FIXED: [[i64; 4]; 5] = [[0; 4], [1, 0, 0, 0], [2, -1, 0, 0], [3, -3, 1, 0], [4, -6, 4, -1]];
            coef[..order].copy_from_slice(&FIXED[order][..order]);
        }
        decode_residual_into(br, blocksize, order, resid)?;
        for i in order..blocksize {
            let mut sum = 0i64;
            for (j, &c) in coef[..order].iter().enumerate() {
                sum = sum.wrapping_add(c.wrapping_mul(data[i - 1 - j]));
            }
            data[i] = (sum >> shift).wrapping_add(i64::from(resid[i - order]));
        }
    }

    if wasted > 0 {
        for d in data.iter_mut() {
            *d = d.wrapping_shl(wasted);
        }
    }
    Some(data)
}
