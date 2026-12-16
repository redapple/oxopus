//! Entropy coding of the SILK side information and excitation
//! (`encode_indices.c`, `encode_pulses.c`, `shell_coder.c`, `code_signs.c`).

use crate::rangecoder::enc::RangeEncoder;
use crate::silk::codebooks::{nlsf_cb, pitch_contour_icdf, pitch_low_bits_icdf};
use crate::silk::decoder::{Indices};
use crate::silk::define::{CODE_CONDITIONALLY, CODE_INDEPENDENTLY, MAX_LPC_ORDER, MAX_NB_SUBFR, NLSF_QUANT_MAX_AMPLITUDE, N_RATE_LEVELS, SHELL_CODEC_FRAME_LENGTH, SILK_MAX_PULSES, TYPE_VOICED};
use crate::silk::nlsf::{nlsf_unpack};
use crate::silk::tables::*;

/// The parts of `silk_encoder_state` the entropy coder reads and updates.
pub(crate) struct CoderState {
    pub fs_khz: usize,
    pub nb_subfr: usize,
    pub ec_prev_signal_type: i8,
    pub ec_prev_lag_index: i16,
}

impl CoderState {
    /// `silk_encode_indices` (`encode_lbrr` only changes the signal-type table).
    pub fn encode_indices(&mut self, enc: &mut RangeEncoder, ix: &Indices, encode_lbrr: bool, cond_coding: i32) {
        let type_offset = 2 * ix.signal_type as usize + ix.quant_offset_type as usize;
        debug_assert!(type_offset < 6 && (!encode_lbrr || type_offset >= 2));
        if encode_lbrr || type_offset >= 2 {
            enc.icdf(type_offset - 2, &TYPE_OFFSET_VAD_ICDF, 8);
        } else {
            enc.icdf(type_offset, &TYPE_OFFSET_NO_VAD_ICDF, 8);
        }

        // Gains
        if cond_coding == CODE_CONDITIONALLY {
            enc.icdf(ix.gains[0] as usize, &DELTA_GAIN_ICDF, 8);
        } else {
            let st = ix.signal_type as usize;
            enc.icdf((ix.gains[0] >> 3) as usize, &GAIN_ICDF[st * 8..st * 8 + 8], 8);
            enc.icdf((ix.gains[0] & 7) as usize, &UNIFORM8_ICDF, 8);
        }
        for i in 1..self.nb_subfr {
            enc.icdf(ix.gains[i] as usize, &DELTA_GAIN_ICDF, 8);
        }

        // NLSFs
        let cb = nlsf_cb(self.fs_khz);
        let st2 = (ix.signal_type >> 1) as usize;
        enc.icdf(ix.nlsf[0] as usize, &cb.cb1_icdf[st2 * cb.n_vectors..], 8);
        let mut ec_ix = [0i16; MAX_LPC_ORDER];
        let mut pred = [0u8; MAX_LPC_ORDER];
        nlsf_unpack(&mut ec_ix, &mut pred, cb, ix.nlsf[0] as usize);
        for i in 0..cb.order {
            let v = ix.nlsf[i + 1] as i32;
            let tab = &cb.ec_icdf[ec_ix[i] as usize..];
            if v >= NLSF_QUANT_MAX_AMPLITUDE {
                enc.icdf(2 * NLSF_QUANT_MAX_AMPLITUDE as usize, tab, 8);
                enc.icdf((v - NLSF_QUANT_MAX_AMPLITUDE) as usize, &NLSF_EXT_ICDF, 8);
            } else if v <= -NLSF_QUANT_MAX_AMPLITUDE {
                enc.icdf(0, tab, 8);
                enc.icdf((-v - NLSF_QUANT_MAX_AMPLITUDE) as usize, &NLSF_EXT_ICDF, 8);
            } else {
                enc.icdf((v + NLSF_QUANT_MAX_AMPLITUDE) as usize, tab, 8);
            }
        }
        if self.nb_subfr == MAX_NB_SUBFR {
            enc.icdf(ix.nlsf_interp_coef_q2 as usize, &NLSF_INTERP_FACTOR_ICDF, 8);
        }

        if ix.signal_type == TYPE_VOICED {
            // Pitch lags
            let mut absolute = true;
            if cond_coding == CODE_CONDITIONALLY && self.ec_prev_signal_type == TYPE_VOICED {
                let mut delta = ix.lag_index as i32 - self.ec_prev_lag_index as i32;
                if !(-8..=11).contains(&delta) {
                    delta = 0;
                } else {
                    delta += 9;
                    absolute = false;
                }
                enc.icdf(delta as usize, &PITCH_DELTA_ICDF, 8);
            }
            if absolute {
                let half = (self.fs_khz >> 1) as i32;
                let hi = ix.lag_index as i32 / half;
                let lo = ix.lag_index as i32 - hi * half;
                enc.icdf(hi as usize, &PITCH_LAG_ICDF, 8);
                enc.icdf(lo as usize, pitch_low_bits_icdf(self.fs_khz), 8);
            }
            self.ec_prev_lag_index = ix.lag_index;
            enc.icdf(ix.contour_index as usize, pitch_contour_icdf(self.fs_khz, self.nb_subfr), 8);

            // LTP gains
            enc.icdf(ix.per_index as usize, &LTP_PER_INDEX_ICDF, 8);
            let tab: &[u8] = match ix.per_index {
                0 => &LTP_GAIN_ICDF_0,
                1 => &LTP_GAIN_ICDF_1,
                _ => &LTP_GAIN_ICDF_2,
            };
            for k in 0..self.nb_subfr {
                enc.icdf(ix.ltp_index[k] as usize, tab, 8);
            }
            if cond_coding == CODE_INDEPENDENTLY {
                enc.icdf(ix.ltp_scale_index as usize, &LTPSCALE_ICDF, 8);
            }
        }
        self.ec_prev_signal_type = ix.signal_type;
        enc.icdf(ix.seed as usize, &UNIFORM4_ICDF, 8);
    }
}

/// `silk_shell_encoder`: one block of 16 non-negative amplitudes.
fn shell_encode(enc: &mut RangeEncoder, p0: &[i32]) {
    let comb = |inp: &[i32], out: &mut [i32]| {
        for k in 0..out.len() {
            out[k] = inp[2 * k] + inp[2 * k + 1];
        }
    };
    let (mut p1, mut p2, mut p3, mut p4) = ([0i32; 8], [0i32; 4], [0i32; 2], [0i32; 1]);
    comb(p0, &mut p1);
    comb(&p1, &mut p2);
    comb(&p2, &mut p3);
    comb(&p3, &mut p4);
    let mut split = |child: i32, p: i32, table: &[u8]| {
        if p > 0 {
            enc.icdf(child as usize, &table[SHELL_CODE_TABLE_OFFSETS[p as usize] as usize..], 8);
        }
    };
    split(p3[0], p4[0], &SHELL_CODE_TABLE3);
    split(p2[0], p3[0], &SHELL_CODE_TABLE2);
    split(p1[0], p2[0], &SHELL_CODE_TABLE1);
    split(p0[0], p1[0], &SHELL_CODE_TABLE0);
    split(p0[2], p1[1], &SHELL_CODE_TABLE0);
    split(p1[2], p2[1], &SHELL_CODE_TABLE1);
    split(p0[4], p1[2], &SHELL_CODE_TABLE0);
    split(p0[6], p1[3], &SHELL_CODE_TABLE0);
    split(p2[2], p3[1], &SHELL_CODE_TABLE2);
    split(p1[4], p2[2], &SHELL_CODE_TABLE1);
    split(p0[8], p1[4], &SHELL_CODE_TABLE0);
    split(p0[10], p1[5], &SHELL_CODE_TABLE0);
    split(p1[6], p2[3], &SHELL_CODE_TABLE1);
    split(p0[12], p1[6], &SHELL_CODE_TABLE0);
    split(p0[14], p1[7], &SHELL_CODE_TABLE0);
}

/// `combine_and_check` of encode_pulses.c: pairwise sums into `out`, false if
/// any exceeds `max`. `inp` and `out` may be the same buffer (`out` is the
/// first half), as in C.
fn combine_and_check(buf: &mut [i32; 16], from_input: Option<&[i32]>, max: i32, len: usize) -> bool {
    for k in 0..len {
        let sum = match from_input {
            Some(i) => i[2 * k] + i[2 * k + 1],
            None => buf[2 * k] + buf[2 * k + 1],
        };
        if sum > max {
            return false;
        }
        buf[k] = sum;
    }
    true
}

/// `silk_encode_pulses` (including `silk_encode_signs`). `pulses` holds
/// `frame_length` values, padded to a multiple of 16 with zeros by the caller
/// for 10 ms at 12 kHz (C writes the padding into the caller's buffer).
pub(crate) fn encode_pulses(
    enc: &mut RangeEncoder,
    signal_type: usize,
    quant_offset_type: usize,
    pulses: &[i8],
    frame_length: usize,
) {
    let mut iter = frame_length >> 4;
    if iter * SHELL_CODEC_FRAME_LENGTH < frame_length {
        iter += 1;
    }
    let n = iter * SHELL_CODEC_FRAME_LENGTH;
    let mut abs_pulses = [0i32; 320 + 16];
    for i in 0..n {
        let v = if i < frame_length { pulses[i] } else { 0 };
        abs_pulses[i] = (v as i32).abs();
    }
    let mut sum_pulses = [0i32; 21];
    let mut n_rshifts = [0i32; 21];
    for i in 0..iter {
        let blk = &mut abs_pulses[i * 16..i * 16 + 16];
        loop {
            let mut comb = [0i32; 16];
            // C sums the four `scale_down` flags; any failure rescales.
            let mut ok = combine_and_check(&mut comb, Some(blk), MAX_PULSES_TABLE[0] as i32, 8);
            ok &= combine_and_check(&mut comb, None, MAX_PULSES_TABLE[1] as i32, 4);
            ok &= combine_and_check(&mut comb, None, MAX_PULSES_TABLE[2] as i32, 2);
            let s = comb[0] + comb[1];
            if s > MAX_PULSES_TABLE[3] as i32 {
                ok = false;
            } else {
                sum_pulses[i] = s;
            }
            if ok {
                break;
            }
            n_rshifts[i] += 1;
            for v in blk.iter_mut() {
                *v >>= 1;
            }
        }
    }

    // Rate level with the fewest bits for the pulses-per-block info.
    let row = SILK_MAX_PULSES as usize + 2;
    let mut min_bits = i32::MAX;
    let mut rate_level = 0;
    for k in 0..N_RATE_LEVELS - 1 {
        let nbits = &PULSES_PER_BLOCK_BITS_Q5[k * row..];
        let mut bits = RATE_LEVELS_BITS_Q5[(signal_type >> 1) * (N_RATE_LEVELS - 1) + k] as i32;
        for i in 0..iter {
            bits += if n_rshifts[i] > 0 { nbits[SILK_MAX_PULSES as usize + 1] } else { nbits[sum_pulses[i] as usize] }
                as i32;
        }
        if bits < min_bits {
            min_bits = bits;
            rate_level = k;
        }
    }
    enc.icdf(rate_level, &RATE_LEVELS_ICDF[(signal_type >> 1) * (N_RATE_LEVELS - 1)..], 8);

    // Pulses per block
    let cdf = &PULSES_PER_BLOCK_ICDF[rate_level * row..];
    let last = &PULSES_PER_BLOCK_ICDF[(N_RATE_LEVELS - 1) * row..];
    for i in 0..iter {
        if n_rshifts[i] == 0 {
            enc.icdf(sum_pulses[i] as usize, cdf, 8);
        } else {
            enc.icdf(SILK_MAX_PULSES as usize + 1, cdf, 8);
            for _ in 0..n_rshifts[i] - 1 {
                enc.icdf(SILK_MAX_PULSES as usize + 1, last, 8);
            }
            enc.icdf(sum_pulses[i] as usize, last, 8);
        }
    }

    // Shell coding
    for i in 0..iter {
        if sum_pulses[i] > 0 {
            shell_encode(enc, &abs_pulses[i * 16..i * 16 + 16]);
        }
    }

    // LSBs
    for i in 0..iter {
        if n_rshifts[i] > 0 {
            let nls = n_rshifts[i] - 1;
            for k in 0..16 {
                let idx = i * 16 + k;
                let q = if idx < frame_length { pulses[idx] } else { 0 };
                let abs_q = (q as i32).abs() as i8 as i32; // (opus_int8)silk_abs()
                for j in (1..=nls).rev() {
                    enc.icdf(((abs_q >> j) & 1) as usize, &LSB_ICDF, 8);
                }
                enc.icdf((abs_q & 1) as usize, &LSB_ICDF, 8);
            }
        }
    }

    // Signs (silk_encode_signs)
    let off = 7 * (quant_offset_type + (signal_type << 1));
    let length = (frame_length + SHELL_CODEC_FRAME_LENGTH / 2) >> 4;
    let mut icdf = [0u8, 0u8];
    for i in 0..length {
        let p = sum_pulses[i];
        if p > 0 {
            icdf[0] = SIGN_ICDF[off + (p & 0x1F).min(6) as usize];
            for j in 0..16 {
                let idx = i * 16 + j;
                let q = if idx < frame_length { pulses[idx] } else { 0 };
                if q != 0 {
                    // silk_enc_map: (q >> 15) + 1, i.e. 0 for negative, 1 for positive
                    enc.icdf(((q as i32 >> 15) + 1) as usize, &icdf, 8);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rangecoder::dec::RangeDecoder;
    use crate::silk::decoder::{decode_pulses, ChannelState};
use crate::silk::define::{CODE_INDEPENDENTLY_NO_LTP_SCALING};

    struct Lcg(u32);
    impl Lcg {
        fn next(&mut self, n: u32) -> i32 {
            self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
            ((self.0 >> 8) % n) as i32
        }
    }

    fn random_indices(
        r: &mut Lcg,
        fs_khz: usize,
        nb_subfr: usize,
        cond: i32,
        prev_voiced: bool,
        prev_lag: i16,
    ) -> Indices {
        let mut ix = Indices { signal_type: r.next(3) as i8, quant_offset_type: r.next(2) as i8, ..Default::default() };
        ix.gains[0] = if cond == CODE_CONDITIONALLY { r.next(41) } else { r.next(64) } as i8;
        for g in &mut ix.gains[1..nb_subfr] {
            *g = r.next(41) as i8;
        }
        let order = if fs_khz == 16 { 16 } else { 10 };
        ix.nlsf[0] = r.next(32) as i8;
        for v in &mut ix.nlsf[1..=order] {
            // mostly small, sometimes in the extension range (|v| up to 10)
            *v = if r.next(8) == 0 { r.next(21) - 10 } else { r.next(9) - 4 } as i8;
        }
        ix.nlsf_interp_coef_q2 = if nb_subfr == 4 { r.next(5) as i8 } else { 4 };
        if ix.signal_type == TYPE_VOICED {
            let max_lag = (18 * fs_khz) as i32 - 2 * fs_khz as i32;
            ix.lag_index = if prev_voiced && cond == CODE_CONDITIONALLY && r.next(2) == 0 {
                (prev_lag as i32 + r.next(20) - 8).clamp(0, max_lag - 1) as i16
            } else {
                r.next(max_lag as u32) as i16
            };
            let ncont = match (fs_khz == 8, nb_subfr == 4) {
                (true, true) => 11,
                (true, false) => 3,
                (false, true) => 34,
                (false, false) => 12,
            };
            ix.contour_index = r.next(ncont) as i8;
            ix.per_index = r.next(3) as i8;
            for k in 0..nb_subfr {
                ix.ltp_index[k] = r.next(8 << ix.per_index) as i8;
            }
            ix.ltp_scale_index = if cond == CODE_INDEPENDENTLY { r.next(3) as i8 } else { 0 };
        }
        ix.seed = r.next(4) as i8;
        ix
    }

    /// Random side info, frame after frame (conditional coding included),
    /// must come back unchanged through the decoder's `decode_indices`.
    #[test]
    fn indices_round_trip() {
        let mut r = Lcg(1);
        for &(fs_khz, nb_subfr) in &[(8, 4), (12, 4), (16, 4), (8, 2), (12, 2), (16, 2)] {
            let mut st = CoderState { fs_khz, nb_subfr, ec_prev_signal_type: 0, ec_prev_lag_index: 0 };
            let mut enc = RangeEncoder::new(4000);
            let mut sent = Vec::new();
            for f in 0..40 {
                let cond = if f == 0 {
                    CODE_INDEPENDENTLY
                } else {
                    [CODE_INDEPENDENTLY, CODE_INDEPENDENTLY_NO_LTP_SCALING, CODE_CONDITIONALLY][r.next(3) as usize]
                };
                let ix = random_indices(
                    &mut r,
                    fs_khz,
                    nb_subfr,
                    cond,
                    st.ec_prev_signal_type == TYPE_VOICED,
                    st.ec_prev_lag_index,
                );
                st.encode_indices(&mut enc, &ix, false, cond);
                sent.push((ix, cond));
            }
            enc.done();
            let bytes = enc.bytes().to_vec();
            let mut rd = RangeDecoder::new(&bytes);
            let mut dec = ChannelState::new();
            dec.nb_subfr = nb_subfr;
            dec.set_fs(fs_khz);
            for (ix, cond) in &sent {
                // decode_indices reads the VAD flag to pick the type table.
                dec.vad_flags[0] = ix.signal_type > 0;
                dec.decode_indices(&mut rd, 0, false, *cond);
                let mut got = dec.indices;
                // fields the decoder leaves stale for unvoiced frames
                if ix.signal_type != TYPE_VOICED {
                    got.lag_index = 0;
                    got.contour_index = 0;
                    got.per_index = 0;
                    got.ltp_index = [0; MAX_NB_SUBFR];
                    got.ltp_scale_index = 0;
                }
                assert_eq!(&got, ix, "fs {fs_khz} kHz, {nb_subfr} subframes");
            }
        }
    }

    /// Random excitation (incl. blocks that need LSB coding) must come back
    /// through `decode_pulses`.
    #[test]
    fn pulses_round_trip() {
        let mut r = Lcg(7);
        for &frame_length in &[80usize, 120, 160, 240, 320] {
            for case in 0..60 {
                let mut pulses = vec![0i8; frame_length];
                let big = case % 5 == 0;
                for p in pulses.iter_mut() {
                    *p = match r.next(10) {
                        0..=5 => 0,
                        6..=8 => (r.next(5) - 2) as i8,
                        _ if big => (r.next(255) - 127) as i8,
                        _ => (r.next(15) - 7) as i8,
                    };
                }
                let signal_type = r.next(3) as usize;
                let qot = r.next(2) as usize;
                let mut enc = RangeEncoder::new(4000);
                encode_pulses(&mut enc, signal_type, qot, &pulses, frame_length);
                enc.done();
                let bytes = enc.bytes().to_vec();
                let mut rd = RangeDecoder::new(&bytes);
                let mut out = vec![0i16; frame_length.div_ceil(16) * 16];
                decode_pulses(&mut rd, &mut out, signal_type, qot, frame_length);
                let got: Vec<i16> = out[..frame_length].to_vec();
                let want: Vec<i16> = pulses.iter().map(|&p| p as i16).collect();
                assert_eq!(got, want, "frame_length {frame_length}, case {case}");
            }
        }
    }
}
