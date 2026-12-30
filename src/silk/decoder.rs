//! SILK decoder (RFC 6716 section 4.2), a literal port of libopus' fixed-point SILK decode
//! path. Everything here is integer arithmetic, so the output is bit-exact with libopus by
//! construction (unlike the float CELT path, no care about operation order is needed beyond
//! mirroring the C macros).
//!
//! Not implemented: packet loss concealment, comfort noise, LBRR (in-band FEC) *decoding*
//! (LBRR data is parsed and skipped, as libopus does for normally received packets).

use crate::silk::codebooks::{NlsfCb, nlsf_cb, pitch_contour_icdf, pitch_low_bits_icdf};
use crate::silk::define::{CODE_CONDITIONALLY, CODE_INDEPENDENTLY, CODE_INDEPENDENTLY_NO_LTP_SCALING, GAIN_INV_SCALE_Q16, GAIN_OFFSET, LTP_ORDER, MAX_FRAME_LENGTH, MAX_LPC_ORDER, MAX_NB_SUBFR, MAX_SUB_FRAME_LENGTH, NLSF_QUANT_MAX_AMPLITUDE, N_RATE_LEVELS, QUANT_LEVEL_ADJUST_Q10, SHELL_CODEC_FRAME_LENGTH, SILK_MAX_PULSES, TYPE_NO_VOICE_ACTIVITY, TYPE_VOICED};
use crate::silk::fixed::{div32_varq, inverse32_varq, log2lin, lshift_sat32, rshift_round, sat16, smlawb, smulbb, smulwb, smulww};
use crate::silk::nlsf::{nlsf2a, nlsf_decode, nlsf_unpack};
use crate::silk::resampler::{Resampler};

use crate::rangecoder::dec::RangeDecoder;
use crate::silk::tables::*;

/// Packet loss concealment and comfort noise, for mode switches.
#[path = "plc.rs"]
mod plc;

// ---------------------------------------------------------------------
// Decoder state
// ---------------------------------------------------------------------

#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub(crate) struct Indices {
    pub(crate) gains: [i8; MAX_NB_SUBFR],
    pub(crate) ltp_index: [i8; MAX_NB_SUBFR],
    pub(crate) nlsf: [i8; MAX_LPC_ORDER + 1],
    pub(crate) lag_index: i16,
    pub(crate) contour_index: i8,
    pub(crate) signal_type: i8,
    pub(crate) quant_offset_type: i8,
    pub(crate) nlsf_interp_coef_q2: i8,
    pub(crate) per_index: i8,
    pub(crate) ltp_scale_index: i8,
    pub(crate) seed: i8,
}

struct Ctrl {
    pitch_l: [i32; MAX_NB_SUBFR],
    gains_q16: [i32; MAX_NB_SUBFR],
    pred_coef_q12: [[i16; MAX_LPC_ORDER]; 2],
    ltp_coef_q14: [i16; LTP_ORDER * MAX_NB_SUBFR],
    ltp_scale_q14: i32,
}

/// Errors of the SILK decoder.
#[derive(Debug)]
pub enum SilkError {
    /// The payload does not decode (bad indices or range coder state).
    Corrupt,
}

/// Per-channel SILK state (`silk_decoder_state`).
pub(crate) struct ChannelState {
    plc: plc::PlcState,
    cng: plc::CngState,
    // reset state
    pub(crate) prev_gain_q16: i32,
    pub(crate) exc_q14: [i32; MAX_FRAME_LENGTH],
    pub(crate) slpc_q14_buf: [i32; MAX_LPC_ORDER],
    pub(crate) out_buf: [i16; MAX_FRAME_LENGTH + 2 * MAX_SUB_FRAME_LENGTH],
    pub(crate) lag_prev: i32,
    pub(crate) last_gain_index: i8,
    pub(crate) fs_khz: usize,
    pub(crate) nb_subfr: usize,
    pub(crate) frame_length: usize,
    pub(crate) subfr_length: usize,
    pub(crate) ltp_mem_length: usize,
    pub(crate) lpc_order: usize,
    pub(crate) prev_nlsf_q15: [i16; MAX_LPC_ORDER],
    pub(crate) first_frame_after_reset: bool,
    pub(crate) n_frames_decoded: usize,
    pub(crate) n_frames_per_packet: usize,
    pub(crate) ec_prev_signal_type: i8,
    pub(crate) ec_prev_lag_index: i16,
    pub(crate) vad_flags: [bool; 3],
    pub(crate) lbrr_flag: bool,
    pub(crate) lbrr_flags: [bool; 3],
    resampler: Option<Resampler>,
    pub(crate) indices: Indices,
    pub(crate) prev_signal_type: i8,
    // scratch for LTP
    pub(crate) s_ltp: [i16; MAX_FRAME_LENGTH],
    pub(crate) s_ltp_q15: [i32; 2 * MAX_FRAME_LENGTH],
}

impl Default for ChannelState {
    fn default() -> Self {
        Self::new()
    }
}

impl ChannelState {
    pub fn new() -> Self {
        ChannelState {
            plc: plc::PlcState::new(),
            cng: plc::CngState::new(),
            prev_gain_q16: 65536,
            exc_q14: [0; MAX_FRAME_LENGTH],
            slpc_q14_buf: [0; MAX_LPC_ORDER],
            out_buf: [0; MAX_FRAME_LENGTH + 2 * MAX_SUB_FRAME_LENGTH],
            lag_prev: 0,
            last_gain_index: 0,
            fs_khz: 0,
            nb_subfr: 0,
            frame_length: 0,
            subfr_length: 0,
            ltp_mem_length: 0,
            lpc_order: 0,
            prev_nlsf_q15: [0; MAX_LPC_ORDER],
            first_frame_after_reset: true,
            n_frames_decoded: 0,
            n_frames_per_packet: 0,
            ec_prev_signal_type: 0,
            ec_prev_lag_index: 0,
            vad_flags: [false; 3],
            lbrr_flag: false,
            lbrr_flags: [false; 3],
            resampler: None,
            indices: Indices::default(),
            prev_signal_type: 0,
            s_ltp: [0; MAX_FRAME_LENGTH],
            s_ltp_q15: [0; 2 * MAX_FRAME_LENGTH],
        }
    }

    pub(crate) fn cb(&self) -> &'static NlsfCb {
        nlsf_cb(self.fs_khz)
    }

    /// silk_decoder_set_fs with an API rate of 48 kHz.
    pub(crate) fn set_fs(&mut self, fs_khz: usize) {
        self.subfr_length = 5 * fs_khz;
        let frame_length = self.nb_subfr * self.subfr_length;
        if self.fs_khz != fs_khz || self.resampler.is_none() {
            self.resampler = Some(Resampler::new(fs_khz as i32 * 1000, 48000));
        }
        if self.fs_khz != fs_khz || frame_length != self.frame_length {
            if self.fs_khz != fs_khz {
                self.ltp_mem_length = 20 * fs_khz;
                self.lpc_order = if fs_khz == 16 { 16 } else { 10 };
                self.first_frame_after_reset = true;
                self.lag_prev = 100;
                self.last_gain_index = 10;
                self.prev_signal_type = TYPE_NO_VOICE_ACTIVITY;
                self.out_buf = [0; MAX_FRAME_LENGTH + 2 * MAX_SUB_FRAME_LENGTH];
                self.slpc_q14_buf = [0; MAX_LPC_ORDER];
            }
            self.fs_khz = fs_khz;
            self.frame_length = frame_length;
        }
    }

    pub(crate) fn pitch_contour_icdf(&self) -> &'static [u8] {
        pitch_contour_icdf(self.fs_khz, self.nb_subfr)
    }

    pub(crate) fn pitch_low_bits_icdf(&self) -> &'static [u8] {
        pitch_low_bits_icdf(self.fs_khz)
    }

    /// silk_decode_indices
    pub(crate) fn decode_indices(
        &mut self,
        rd: &mut RangeDecoder,
        frame_index: usize,
        decode_lbrr: bool,
        cond_coding: i32,
    ) {
        let cb = self.cb();
        let ix = if decode_lbrr || self.vad_flags[frame_index] {
            rd.icdf(&TYPE_OFFSET_VAD_ICDF, 8) as i32 + 2
        } else {
            rd.icdf(&TYPE_OFFSET_NO_VAD_ICDF, 8) as i32
        };
        self.indices.signal_type = (ix >> 1) as i8;
        self.indices.quant_offset_type = (ix & 1) as i8;

        // Gains
        if cond_coding == CODE_CONDITIONALLY {
            self.indices.gains[0] = rd.icdf(&DELTA_GAIN_ICDF, 8) as i8;
        } else {
            let st = self.indices.signal_type as usize;
            let msb = rd.icdf(&GAIN_ICDF[st * 8..st * 8 + 8], 8) as i32;
            self.indices.gains[0] = (msb << 3) as i8;
            self.indices.gains[0] = self.indices.gains[0].wrapping_add(rd.icdf(&UNIFORM8_ICDF, 8) as i8);
        }
        for i in 1..self.nb_subfr {
            self.indices.gains[i] = rd.icdf(&DELTA_GAIN_ICDF, 8) as i8;
        }

        // NLSF indices
        let st2 = (self.indices.signal_type >> 1) as usize;
        self.indices.nlsf[0] = rd.icdf(&cb.cb1_icdf[st2 * cb.n_vectors..], 8) as i8;
        let mut ec_ix = [0i16; MAX_LPC_ORDER];
        let mut pred = [0u8; MAX_LPC_ORDER];
        nlsf_unpack(&mut ec_ix, &mut pred, cb, self.indices.nlsf[0] as usize);
        for i in 0..cb.order {
            let mut ix = rd.icdf(&cb.ec_icdf[ec_ix[i] as usize..], 8) as i32;
            if ix == 0 {
                ix -= rd.icdf(&NLSF_EXT_ICDF, 8) as i32;
            } else if ix == 2 * NLSF_QUANT_MAX_AMPLITUDE {
                ix += rd.icdf(&NLSF_EXT_ICDF, 8) as i32;
            }
            self.indices.nlsf[i + 1] = (ix - NLSF_QUANT_MAX_AMPLITUDE) as i8;
        }

        self.indices.nlsf_interp_coef_q2 =
            if self.nb_subfr == MAX_NB_SUBFR { rd.icdf(&NLSF_INTERP_FACTOR_ICDF, 8) as i8 } else { 4 };

        if self.indices.signal_type == TYPE_VOICED {
            // Pitch lags
            let mut decode_absolute = true;
            if cond_coding == CODE_CONDITIONALLY && self.ec_prev_signal_type == TYPE_VOICED {
                let mut delta = rd.icdf(&PITCH_DELTA_ICDF, 8) as i32;
                if delta > 0 {
                    delta -= 9;
                    self.indices.lag_index = (self.ec_prev_lag_index as i32 + delta) as i16;
                    decode_absolute = false;
                }
            }
            if decode_absolute {
                let hi = rd.icdf(&PITCH_LAG_ICDF, 8) as i32 * (self.fs_khz as i32 >> 1);
                let lo = rd.icdf(self.pitch_low_bits_icdf(), 8) as i32;
                self.indices.lag_index = (hi as i16).wrapping_add(lo as i16);
            }
            self.ec_prev_lag_index = self.indices.lag_index;
            self.indices.contour_index = rd.icdf(self.pitch_contour_icdf(), 8) as i8;

            // LTP gains
            self.indices.per_index = rd.icdf(&LTP_PER_INDEX_ICDF, 8) as i8;
            let tab: &[u8] = match self.indices.per_index {
                0 => &LTP_GAIN_ICDF_0,
                1 => &LTP_GAIN_ICDF_1,
                _ => &LTP_GAIN_ICDF_2,
            };
            for k in 0..self.nb_subfr {
                self.indices.ltp_index[k] = rd.icdf(tab, 8) as i8;
            }
            self.indices.ltp_scale_index =
                if cond_coding == CODE_INDEPENDENTLY { rd.icdf(&LTPSCALE_ICDF, 8) as i8 } else { 0 };
        }
        self.ec_prev_signal_type = self.indices.signal_type;
        self.indices.seed = rd.icdf(&UNIFORM4_ICDF, 8) as i8;
    }
}

// ---------------------------------------------------------------------
// Excitation (pulses)
// ---------------------------------------------------------------------

fn shell_decode(pulses0: &mut [i16], rd: &mut RangeDecoder, pulses4: i32) {
    fn split(rd: &mut RangeDecoder, p: i32, table: &[u8]) -> (i16, i16) {
        if p > 0 {
            let c1 = rd.icdf(&table[SHELL_CODE_TABLE_OFFSETS[p as usize] as usize..], 8) as i32;
            (c1 as i16, (p - c1) as i16)
        } else {
            (0, 0)
        }
    }
    let mut p3 = [0i16; 2];
    let mut p2 = [0i16; 4];
    let mut p1 = [0i16; 8];
    macro_rules! sp {
        ($dst:expr, $i:expr, $p:expr, $t:expr) => {{
            let (a, b) = split(rd, $p as i32, &$t);
            $dst[$i] = a;
            $dst[$i + 1] = b;
        }};
    }
    sp!(p3, 0, pulses4, SHELL_CODE_TABLE3);
    sp!(p2, 0, p3[0], SHELL_CODE_TABLE2);
    sp!(p1, 0, p2[0], SHELL_CODE_TABLE1);
    sp!(pulses0, 0, p1[0], SHELL_CODE_TABLE0);
    sp!(pulses0, 2, p1[1], SHELL_CODE_TABLE0);
    sp!(p1, 2, p2[1], SHELL_CODE_TABLE1);
    sp!(pulses0, 4, p1[2], SHELL_CODE_TABLE0);
    sp!(pulses0, 6, p1[3], SHELL_CODE_TABLE0);
    sp!(p2, 2, p3[1], SHELL_CODE_TABLE2);
    sp!(p1, 4, p2[2], SHELL_CODE_TABLE1);
    sp!(pulses0, 8, p1[4], SHELL_CODE_TABLE0);
    sp!(pulses0, 10, p1[5], SHELL_CODE_TABLE0);
    sp!(p1, 6, p2[3], SHELL_CODE_TABLE1);
    sp!(pulses0, 12, p1[6], SHELL_CODE_TABLE0);
    sp!(pulses0, 14, p1[7], SHELL_CODE_TABLE0);
}

/// silk_decode_pulses
pub(crate) fn decode_pulses(
    rd: &mut RangeDecoder,
    pulses: &mut [i16],
    signal_type: usize,
    quant_offset_type: usize,
    frame_length: usize,
) {
    let rate_level = rd.icdf(&RATE_LEVELS_ICDF[(signal_type >> 1) * (N_RATE_LEVELS - 1)..], 8);
    let mut iter = frame_length >> 4;
    if iter * SHELL_CODEC_FRAME_LENGTH < frame_length {
        iter += 1;
    }
    let mut sum_pulses = [0i32; MAX_FRAME_LENGTH / SHELL_CODEC_FRAME_LENGTH];
    let mut n_lshifts = [0i32; MAX_FRAME_LENGTH / SHELL_CODEC_FRAME_LENGTH];
    let row = SILK_MAX_PULSES as usize + 2;
    let cdf = &PULSES_PER_BLOCK_ICDF[rate_level * row..];
    for i in 0..iter {
        sum_pulses[i] = rd.icdf(cdf, 8) as i32;
        while sum_pulses[i] == SILK_MAX_PULSES + 1 {
            n_lshifts[i] += 1;
            let off = (N_RATE_LEVELS - 1) * row + (n_lshifts[i] == 10) as usize;
            sum_pulses[i] = rd.icdf(&PULSES_PER_BLOCK_ICDF[off..], 8) as i32;
        }
    }
    for i in 0..iter {
        let blk = &mut pulses[i * 16..i * 16 + 16];
        if sum_pulses[i] > 0 {
            shell_decode(blk, rd, sum_pulses[i]);
        } else {
            blk.fill(0);
        }
    }
    for i in 0..iter {
        if n_lshifts[i] > 0 {
            let nls = n_lshifts[i];
            for q in &mut pulses[i * 16..i * 16 + 16] {
                let mut abs_q = *q as i32;
                for _ in 0..nls {
                    abs_q <<= 1;
                    abs_q += rd.icdf(&LSB_ICDF, 8) as i32;
                }
                *q = abs_q as i16;
            }
            sum_pulses[i] |= nls << 5;
        }
    }
    // Signs
    let icdf_off = 7 * (quant_offset_type + (signal_type << 1));
    let length = (frame_length + SHELL_CODEC_FRAME_LENGTH / 2) >> 4;
    for (blk, &p) in pulses.as_chunks_mut::<16>().0.iter_mut().zip(&sum_pulses[..length]) {
        if p > 0 {
            let odds = SIGN_ICDF[icdf_off + ((p & 0x1F).min(6)) as usize];
            // where the pulses are is data: one loop over the set bits, not a branch per sample
            let mut mask = blk.iter().enumerate().fold(0u32, |m, (j, &q)| m | ((q > 0) as u32) << j);
            while mask != 0 {
                let q = &mut blk[mask.trailing_zeros() as usize & 15];
                mask &= mask - 1;
                let neg = !rd.sign(odds) as i16;
                *q = (*q ^ -neg) + neg;
            }
        }
    }
}

// ---------------------------------------------------------------------
// Parameters and core synthesis
// ---------------------------------------------------------------------

pub(crate) fn lpc_analysis_filter(out: &mut [i16], inp: &[i16], b: &[i16], len: usize, d: usize) {
    #[allow(unused_mut)]
    let mut start = d;
    #[cfg(target_arch = "aarch64")]
    if crate::arch::cpu::neon() && d >= 1 && d <= b.len() && len <= inp.len() && len <= out.len() {
        start = lpc_analysis_filter_neon(out, inp, b, len, d);
    }
    #[cfg(target_arch = "x86_64")]
    if crate::arch::cpu::avx2() && d >= 2 && d & 1 == 0 && d <= b.len() && len <= inp.len() && len <= out.len() {
        // SAFETY: AVX2 checked, and the bounds the kernel relies on.
        start = unsafe { lpc_analysis_filter_avx2(out, inp, b, len, d) };
    }
    for ix in start..len {
        let mut acc = smulbb(inp[ix - 1] as i32, b[0] as i32);
        for j in 1..d {
            acc = acc.wrapping_add(smulbb(inp[ix - 1 - j] as i32, b[j] as i32));
        }
        let o = ((inp[ix] as i32).wrapping_shl(12)).wrapping_sub(acc);
        out[ix] = sat16(rshift_round(o, 12)) as i16;
    }
    out[..d].fill(0);
}

/// NEON `lpc_analysis_filter` for eight outputs at a time: tap `j` is one widening multiply-
/// accumulate of the eight samples `inp[ix - 1 - j + lane]` by `b[j]`; the 32-bit sums wrap as
/// the scalar ones. Returns the first output index it did not write (`d` plus a multiple of 8).
#[cfg(target_arch = "aarch64")]
fn lpc_analysis_filter_neon(out: &mut [i16], inp: &[i16], b: &[i16], len: usize, d: usize) -> usize {
    use std::arch::aarch64::*;
    let mut ix = d;
    // SAFETY: NEON is baseline. For ix + 8 <= len the loads read inp[ix - d .. ix + 8) (ix >= d,
    // len <= inp.len()) and the store writes out[ix .. ix + 8) (len <= out.len()); b[..d] exists.
    unsafe {
        let ip = inp.as_ptr();
        while ix + 8 <= len {
            let mut lo = vdupq_n_s32(0);
            let mut hi = vdupq_n_s32(0);
            for j in 0..d {
                let x = vld1q_s16(ip.add(ix - 1 - j));
                let bj = *b.get_unchecked(j);
                lo = vmlal_n_s16(lo, vget_low_s16(x), bj);
                hi = vmlal_high_n_s16(hi, x, bj);
            }
            let cur = vld1q_s16(ip.add(ix));
            let o_lo = vsubq_s32(vshll_n_s16::<12>(vget_low_s16(cur)), lo);
            let o_hi = vsubq_s32(vshll_n_s16::<12>(vget_high_s16(cur)), hi);
            // rshift_round(o, 12) = ((o >> 11) + 1) >> 1, then saturate to i16
            let one = vdupq_n_s32(1);
            let r_lo = vshrq_n_s32::<1>(vaddq_s32(vshrq_n_s32::<11>(o_lo), one));
            let r_hi = vshrq_n_s32::<1>(vaddq_s32(vshrq_n_s32::<11>(o_hi), one));
            vst1q_s16(out.as_mut_ptr().add(ix), vcombine_s16(vqmovn_s32(r_lo), vqmovn_s32(r_hi)));
            ix += 8;
        }
    }
    ix
}

/// AVX2 `lpc_analysis_filter` for eight outputs at a time, two taps per `pmaddwd` (`d` is even).
/// The 32-bit sums wrap as the scalar ones. Returns the first output index it did not write.
///
/// # Safety
/// Needs AVX2, `2 <= d <= b.len()`, `d` even, `len <= inp.len()` and `len <= out.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn lpc_analysis_filter_avx2(out: &mut [i16], inp: &[i16], b: &[i16], len: usize, d: usize) -> usize {
    use std::arch::x86_64::*;
    let ip = inp.as_ptr();
    let one = _mm256_set1_epi32(1);
    let mut ix = d;
    while ix + 8 <= len {
        let mut acc = _mm256_setzero_si256();
        let mut j = 0;
        while j < d {
            let x0 = _mm_loadu_si128(ip.add(ix - 1 - j) as *const __m128i);
            let x1 = _mm_loadu_si128(ip.add(ix - 2 - j) as *const __m128i);
            let x = _mm256_set_m128i(_mm_unpackhi_epi16(x0, x1), _mm_unpacklo_epi16(x0, x1));
            let pair = (b[j] as u16 as u32 | (b[j + 1] as u16 as u32) << 16) as i32;
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(x, _mm256_set1_epi32(pair)));
            j += 2;
        }
        let cur = _mm256_cvtepi16_epi32(_mm_loadu_si128(ip.add(ix) as *const __m128i));
        let o = _mm256_sub_epi32(_mm256_slli_epi32::<12>(cur), acc);
        // rshift_round(o, 12) = ((o >> 11) + 1) >> 1, then saturate to i16
        let r = _mm256_srai_epi32::<1>(_mm256_add_epi32(_mm256_srai_epi32::<11>(o), one));
        let packed = _mm_packs_epi32(_mm256_castsi256_si128(r), _mm256_extracti128_si256::<1>(r));
        _mm_storeu_si128(out.as_mut_ptr().add(ix) as *mut __m128i, packed);
        ix += 8;
    }
    ix
}

/// The integer loops of the synthesis that vectorise as they stand: one safe body each, compiled a
/// second time with AVX2 on x86-64 (baseline SSE2 has no signed 32x32->64 multiply; NEON does).
mod kernels {
    use super::*;

    /// Long-term prediction of one subframe. `buf[at - lag - 2..at]` is the past excitation;
    /// writes `res` and `buf[at..at + res.len()]`. The shortest lag is 16 samples (2 ms at
    /// 8 kHz), so a block of eight never reads a sample it writes.
    #[inline(always)]
    fn ltp_body(buf: &mut [i32], at: usize, lag: usize, b: &[i16; LTP_ORDER], exc: &[i32], res: &mut [i32]) {
        const B: usize = 8;
        assert!(lag >= 10 && exc.len() == res.len());
        let first = at - lag - LTP_ORDER / 2;
        let mut i = 0;
        while i < res.len() {
            let n = (res.len() - i).min(B);
            let (past, new) = buf.split_at_mut(at + i);
            let h: &[i32; B + LTP_ORDER - 1] = past[first + i..first + i + B + LTP_ORDER - 1].try_into().unwrap();
            let mut p = [2i32; B];
            for (j, &bj) in b.iter().enumerate() {
                for l in 0..B {
                    p[l] = smlawb(p[l], h[l + LTP_ORDER - 1 - j], bj as i32);
                }
            }
            for l in 0..n {
                let r = exc[i + l].wrapping_add(p[l].wrapping_shl(1));
                res[i + l] = r;
                new[l] = r.wrapping_shl(1);
            }
            i += n;
        }
    }

    #[inline(always)]
    fn scale_wb_body(out: &mut [i32], x: &[i16], gain: i32) {
        for (o, &v) in out.iter_mut().zip(x) {
            *o = smulwb(gain, v as i32);
        }
    }

    #[inline(always)]
    fn scale_ww_body(x: &mut [i32], gain: i32) {
        for v in x {
            *v = smulww(gain, *v);
        }
    }

    /// Side channel prediction of `silk_stereo_MS_to_LR`: samples `i` of a run with predictors
    /// `p0 + (i + 1) * d0`, `p1 + (i + 1) * d1`. `x1` holds `x2.len() + 2` samples.
    #[inline(always)]
    fn ms_pred_body(x1: &[i16], x2: &mut [i16], p: [i32; 2], d: [i32; 2]) {
        let n = x2.len();
        let (a, b, c) = (&x1[..n], &x1[1..n + 1], &x1[2..n + 2]);
        for i in 0..n {
            let k = i as i32 + 1;
            let (p0, p1) = (p[0].wrapping_add(k.wrapping_mul(d[0])), p[1].wrapping_add(k.wrapping_mul(d[1])));
            let mut sum = ((a[i] as i32 + c[i] as i32) + ((b[i] as i32) << 1)) << 9;
            sum = smlawb((x2[i] as i32) << 8, sum, p0);
            sum = smlawb(sum, (b[i] as i32) << 11, p1);
            x2[i] = sat16(rshift_round(sum, 8)) as i16;
        }
    }

    macro_rules! dispatch {
        ($name:ident, $avx2:ident, $body:ident, ($($a:ident: $t:ty),*)) => {
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx2")]
            fn $avx2($($a: $t),*) {
                $body($($a),*)
            }
            #[inline]
            pub(super) fn $name($($a: $t),*) {
                #[cfg(target_arch = "x86_64")]
                if crate::arch::cpu::avx2() {
                    // SAFETY: AVX2 checked; the body is safe code.
                    return unsafe { $avx2($($a),*) };
                }
                $body($($a),*)
            }
        };
    }
    dispatch!(ltp, ltp_avx2, ltp_body, (buf: &mut [i32], at: usize, lag: usize, b: &[i16; LTP_ORDER], exc: &[i32], res: &mut [i32]));
    dispatch!(scale_wb, scale_wb_avx2, scale_wb_body, (out: &mut [i32], x: &[i16], gain: i32));
    dispatch!(scale_ww, scale_ww_avx2, scale_ww_body, (x: &mut [i32], gain: i32));
    dispatch!(ms_pred, ms_pred_avx2, ms_pred_body, (x1: &[i16], x2: &mut [i16], p: [i32; 2], d: [i32; 2]));
}

/// `res.saturating_add(lshift_sat32(pred, 4))`, with the two saturations as branches that are
/// never taken on ordinary signals: the synthesis recurrence then waits for a shift and an add,
/// not for the compares and selects of the clamps.
#[inline(always)]
fn add_pred_sat(res: i32, pred: i32) -> i32 {
    #[cold]
    #[inline(never)]
    fn saturated(res: i32, pred: i32) -> i32 {
        res.saturating_add(lshift_sat32(pred, 4))
    }
    let sh = pred.wrapping_shl(4);
    let (v, over) = res.overflowing_add(sh);
    if over | (sh >> 4 != pred) {
        return saturated(res, pred);
    }
    v
}

/// Short-term (LPC) synthesis of one subframe: sLPC[16 + i] = res[i] + pred,
/// output = sat16(round(sLPC * gain)). `ORDER` is 10 or 16.
#[inline(always)]
fn lpc_synth<const ORDER: usize>(
    s_lpc: &mut [i32; MAX_SUB_FRAME_LENGTH + MAX_LPC_ORDER],
    res_q14: &[i32; MAX_SUB_FRAME_LENGTH],
    a_q12: &[i16; MAX_LPC_ORDER],
    gain_q10: i32,
    out: &mut [i16],
) {
    #[cfg(target_arch = "x86_64")]
    if crate::arch::cpu::avx2() {
        // SAFETY: AVX2 checked.
        unsafe { lpc_synth_avx2::<ORDER>(s_lpc, res_q14, a_q12, gain_q10, out) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if crate::arch::cpu::neon() {
        lpc_synth_neon::<ORDER>(s_lpc, res_q14, a_q12, gain_q10, out);
        return;
    }
    let mut a = [0i64; ORDER];
    for j in 0..ORDER {
        a[j] = a_q12[j] as i64;
    }
    for i in 0..out.len() {
        // Taps are s[16+i-1-j] * a[j]; each product is truncated by >> 16 like
        // silk_SMLAWB, and the sum wraps in 32 bits (it is exact in 64).
        let w: &[i32; ORDER] = s_lpc[MAX_LPC_ORDER + i - ORDER..MAX_LPC_ORDER + i].try_into().unwrap();
        let mut p = (ORDER >> 1) as i64;
        for j in 0..ORDER {
            p += (w[ORDER - 1 - j] as i64 * a[j]) >> 16;
        }
        let v = add_pred_sat(res_q14[i], p as i32);
        s_lpc[MAX_LPC_ORDER + i] = v;
        out[i] = sat16(rshift_round(smulww(v, gain_q10), 8)) as i16;
    }
}

/// AVX2 `lpc_synth`: taps 2..ORDER-1 come from two vector registers that shift by one lane per
/// sample, so the loop never reloads what it has just stored; the two newest taps stay scalar and
/// keep the vector work off the recurrence's critical path. `(s * a) >> 16` is the high half of
/// the 64-bit product `s * (a << 16)`, so the high dwords of the products add up to the scalar
/// sum (wrapping in 32 bits) and the low ones are ignored.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn lpc_synth_avx2<const ORDER: usize>(
    s_lpc: &mut [i32; MAX_SUB_FRAME_LENGTH + MAX_LPC_ORDER],
    res_q14: &[i32; MAX_SUB_FRAME_LENGTH],
    a_q12: &[i16; MAX_LPC_ORDER],
    gain_q10: i32,
    out: &mut [i16],
) {
    use std::arch::x86_64::*;
    assert!(out.len() <= MAX_SUB_FRAME_LENGTH);
    // Lane k of the 16-lane window is the sample 18 - k steps back: tap j = 17 - k.
    let mut c = [0i32; 16];
    let mut h = [0i32; 16];
    for k in 0..16 {
        let j = 17 - k;
        if j < ORDER {
            c[k] = (a_q12[j] as i32) << 16;
            h[k] = s_lpc[MAX_LPC_ORDER - 1 - j];
        }
    }
    let c0 = _mm256_loadu_si256(c.as_ptr() as *const __m256i);
    let c1 = _mm256_loadu_si256(c.as_ptr().add(8) as *const __m256i);
    let (c0o, c1o) = (_mm256_srli_epi64::<32>(c0), _mm256_srli_epi64::<32>(c1));
    let mut h0 = _mm256_loadu_si256(h.as_ptr() as *const __m256i);
    let mut h1 = _mm256_loadu_si256(h.as_ptr().add(8) as *const __m256i);
    let (a0, a1) = (a_q12[0] as i64, a_q12[1] as i64);
    let (mut s1, mut s2) = (s_lpc[MAX_LPC_ORDER - 1], s_lpc[MAX_LPC_ORDER - 2]);
    #[inline(always)]
    unsafe fn taps(x: __m256i, even: __m256i, odd: __m256i) -> __m256i {
        _mm256_add_epi32(_mm256_mul_epi32(x, even), _mm256_mul_epi32(_mm256_srli_epi64::<32>(x), odd))
    }
    for i in 0..out.len() {
        let mut v = taps(h1, c1, c1o);
        // Order 10 has no taps beyond the tenth: the oldest eight are all zero.
        if ORDER == MAX_LPC_ORDER {
            v = _mm256_add_epi32(v, taps(h0, c0, c0o));
        }
        let v = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let v = _mm_add_epi32(v, _mm_unpackhi_epi64(v, v));
        let older = _mm_extract_epi32::<1>(v);
        let pred = ((ORDER >> 1) as i32)
            .wrapping_add(older)
            .wrapping_add(((s2 as i64 * a1) >> 16) as i32)
            .wrapping_add(((s1 as i64 * a0) >> 16) as i32);
        let val = add_pred_sat(res_q14[i], pred);
        // The oldest sample leaves the window, the one now three steps back enters.
        if ORDER == MAX_LPC_ORDER {
            h0 = _mm256_alignr_epi8::<4>(_mm256_permute2x128_si256::<0x21>(h0, h1), h0);
        }
        let new = _mm256_castsi128_si256(_mm_cvtsi32_si128(s2));
        h1 = _mm256_alignr_epi8::<4>(_mm256_permute2x128_si256::<0x21>(h1, new), h1);
        (s2, s1) = (s1, val);
        s_lpc[MAX_LPC_ORDER + i] = val;
        out[i] = sat16(rshift_round(smulww(val, gain_q10), 8)) as i16;
    }
}

/// NEON `lpc_synth`, the same split as `lpc_synth_avx2`: taps 4..ORDER-1 (samples at least
/// five iterations old) come from three vector registers that shift by one lane per sample, so
/// the loop never reloads what it has just stored; the four newest taps stay scalar.
/// `(s * a) >> 16` of four lanes is one `SQDMULH` by `a << 15`: `(2 * s * (a << 15)) >> 32`,
/// which cannot saturate. Integer-exact: the scalar sum of the truncated products wraps in 32
/// bits.
#[cfg(target_arch = "aarch64")]
pub(crate) fn lpc_synth_neon<const ORDER: usize>(
    s_lpc: &mut [i32; MAX_SUB_FRAME_LENGTH + MAX_LPC_ORDER],
    res_q14: &[i32; MAX_SUB_FRAME_LENGTH],
    a_q12: &[i16; MAX_LPC_ORDER],
    gain_q10: i32,
    out: &mut [i16],
) {
    use std::arch::aarch64::*;
    assert!(out.len() <= MAX_SUB_FRAME_LENGTH);
    // Lane k of the 12-lane window is the sample 16 - k steps back: tap j = 15 - k.
    let mut c = [0i32; 12];
    for (k, ck) in c.iter_mut().enumerate() {
        let j = 15 - k;
        if j < ORDER {
            *ck = (a_q12[j] as i32) << 15;
        }
    }
    let a: [i64; 4] = std::array::from_fn(|k| a_q12[k] as i64);
    // q[k] is the sample k + 1 steps back.
    let mut q: [i32; 4] = std::array::from_fn(|k| s_lpc[MAX_LPC_ORDER - 1 - k]);
    // SAFETY: NEON is baseline; the loads read 4 lanes at offsets 0, 4, 8 of `c` and `s_lpc`.
    unsafe {
        let cv: [int32x4_t; 3] = std::array::from_fn(|i| vld1q_s32(c.as_ptr().add(4 * i)));
        let mut h: [int32x4_t; 3] = std::array::from_fn(|i| vld1q_s32(s_lpc.as_ptr().add(4 * i)));
        for i in 0..out.len() {
            // Order 10 has no taps beyond the tenth, so the oldest four are never needed.
            let mut sum = vaddq_s32(vqdmulhq_s32(h[1], cv[1]), vqdmulhq_s32(h[2], cv[2]));
            if ORDER == MAX_LPC_ORDER {
                sum = vaddq_s32(sum, vqdmulhq_s32(h[0], cv[0]));
            }
            let mut pred = ((ORDER >> 1) as i32).wrapping_add(vaddvq_s32(sum));
            for k in 0..4 {
                pred = pred.wrapping_add(((q[k] as i64 * a[k]) >> 16) as i32);
            }
            let val = add_pred_sat(res_q14[i], pred);
            // The oldest sample leaves the window, the one now four steps back enters.
            if ORDER == MAX_LPC_ORDER {
                h[0] = vextq_s32::<1>(h[0], h[1]);
            }
            h[1] = vextq_s32::<1>(h[1], h[2]);
            h[2] = vextq_s32::<1>(h[2], vdupq_n_s32(q[3]));
            q = [val, q[0], q[1], q[2]];
            s_lpc[MAX_LPC_ORDER + i] = val;
            out[i] = sat16(rshift_round(smulww(val, gain_q10), 8)) as i16;
        }
    }
}

impl ChannelState {
    /// silk_decode_parameters
    fn decode_parameters(&mut self, ctrl: &mut Ctrl, cond_coding: i32) {
        let nb = self.nb_subfr;
        // Gains
        let mut prev = self.last_gain_index as i32;
        for k in 0..nb {
            if k == 0 && cond_coding != CODE_CONDITIONALLY {
                prev = (self.indices.gains[0] as i32).max(prev - 16);
            } else {
                let ind_tmp = self.indices.gains[k] as i32 - 4;
                let thr = 2 * 36 - 64 + prev;
                if ind_tmp > thr {
                    prev += (ind_tmp << 1) - thr;
                } else {
                    prev += ind_tmp;
                }
            }
            prev = prev.clamp(0, 63);
            ctrl.gains_q16[k] = log2lin((smulwb(GAIN_INV_SCALE_Q16, prev) + GAIN_OFFSET).min(3967));
        }
        self.last_gain_index = prev as i8;

        // NLSFs
        let cb = self.cb();
        let order = self.lpc_order;
        let mut nlsf = [0i16; MAX_LPC_ORDER];
        nlsf_decode(&mut nlsf, &self.indices.nlsf, cb);
        nlsf2a(&mut ctrl.pred_coef_q12[1], &nlsf, order);
        if self.first_frame_after_reset {
            self.indices.nlsf_interp_coef_q2 = 4;
        }
        if self.indices.nlsf_interp_coef_q2 < 4 {
            let mut nlsf0 = [0i16; MAX_LPC_ORDER];
            let c = self.indices.nlsf_interp_coef_q2 as i32;
            for i in 0..order {
                nlsf0[i] = (self.prev_nlsf_q15[i] as i32 + ((c * (nlsf[i] as i32 - self.prev_nlsf_q15[i] as i32)) >> 2))
                    as i16;
            }
            nlsf2a(&mut ctrl.pred_coef_q12[0], &nlsf0, order);
        } else {
            let (a, b) = ctrl.pred_coef_q12.split_at_mut(1);
            a[0][..order].copy_from_slice(&b[0][..order]);
        }
        self.prev_nlsf_q15[..order].copy_from_slice(&nlsf[..order]);

        if self.indices.signal_type == TYPE_VOICED {
            // silk_decode_pitch
            let (tab, cbk_size): (&[i8], usize) = if self.fs_khz == 8 {
                if nb == 4 {
                    (&CB_LAGS_STAGE2, 11)
                } else {
                    (&CB_LAGS_STAGE2_10MS, 3)
                }
            } else if nb == 4 {
                (&CB_LAGS_STAGE3, 34)
            } else {
                (&CB_LAGS_STAGE3_10MS, 12)
            };
            let min_lag = 2 * self.fs_khz as i32;
            let max_lag = 18 * self.fs_khz as i32;
            let lag = min_lag + self.indices.lag_index as i32;
            for k in 0..nb {
                let l = lag + tab[k * cbk_size + self.indices.contour_index as usize] as i32;
                ctrl.pitch_l[k] = l.clamp(min_lag, max_lag);
            }
            let cbk: &[i8] = match self.indices.per_index {
                0 => &LTP_VQ_Q7_0,
                1 => &LTP_VQ_Q7_1,
                _ => &LTP_VQ_Q7_2,
            };
            for k in 0..nb {
                let ix = self.indices.ltp_index[k] as usize;
                for i in 0..LTP_ORDER {
                    ctrl.ltp_coef_q14[k * LTP_ORDER + i] = ((cbk[ix * LTP_ORDER + i] as i32) << 7) as i16;
                }
            }
            ctrl.ltp_scale_q14 = LTPSCALES_TABLE_Q14[self.indices.ltp_scale_index as usize] as i32;
        } else {
            ctrl.pitch_l = [0; MAX_NB_SUBFR];
            ctrl.ltp_coef_q14 = [0; LTP_ORDER * MAX_NB_SUBFR];
            self.indices.per_index = 0;
            ctrl.ltp_scale_q14 = 0;
        }
    }

    /// silk_decode_core: excitation + LTP + LPC synthesis for one frame.
    fn decode_core(&mut self, ctrl: &mut Ctrl, xq: &mut [i16], pulses: &[i16]) {
        let subfr = self.subfr_length;
        let order = self.lpc_order;
        let ltp_mem = self.ltp_mem_length;
        let signal_type = self.indices.signal_type;
        let offset_q10 = QUANTIZATION_OFFSETS_Q10
            [((signal_type >> 1) as usize) * 2 + self.indices.quant_offset_type as usize]
            as i32;
        let interp_flag = self.indices.nlsf_interp_coef_q2 < 4;

        // Excitation
        let mut rand_seed = self.indices.seed as i32;
        for i in 0..self.frame_length {
            rand_seed = 907633515i32.wrapping_add(rand_seed.wrapping_mul(196314165));
            let mut e = (pulses[i] as i32) << 14;
            if e > 0 {
                e -= QUANT_LEVEL_ADJUST_Q10 << 4;
            } else if e < 0 {
                e += QUANT_LEVEL_ADJUST_Q10 << 4;
            }
            e += offset_q10 << 4;
            if rand_seed < 0 {
                e = -e;
            }
            self.exc_q14[i] = e;
            rand_seed = rand_seed.wrapping_add(pulses[i] as i32);
        }

        let mut s_lpc = [0i32; MAX_SUB_FRAME_LENGTH + MAX_LPC_ORDER];
        s_lpc[..MAX_LPC_ORDER].copy_from_slice(&self.slpc_q14_buf);
        let mut res_q14 = [0i32; MAX_SUB_FRAME_LENGTH];
        let mut s_ltp_buf_idx = ltp_mem;
        let mut lag;

        for k in 0..self.nb_subfr {
            let a_q12: [i16; MAX_LPC_ORDER] = ctrl.pred_coef_q12[k >> 1];
            let b_q14 = &ctrl.ltp_coef_q14[k * LTP_ORDER..k * LTP_ORDER + LTP_ORDER];
            let gain_q10 = ctrl.gains_q16[k] >> 6;
            let mut inv_gain_q31 = inverse32_varq(ctrl.gains_q16[k], 47);

            let gain_adj_q16 = if ctrl.gains_q16[k] != self.prev_gain_q16 {
                let g = div32_varq(self.prev_gain_q16, ctrl.gains_q16[k], 16);
                for v in s_lpc.iter_mut().take(MAX_LPC_ORDER) {
                    *v = smulww(g, *v);
                }
                g
            } else {
                1 << 16
            };
            self.prev_gain_q16 = ctrl.gains_q16[k];

            let voiced = signal_type == TYPE_VOICED;
            if voiced {
                lag = ctrl.pitch_l[k] as usize;
                if k == 0 || (k == 2 && interp_flag) {
                    let start_idx = ltp_mem - lag - order - LTP_ORDER / 2;
                    if k == 2 {
                        self.out_buf[ltp_mem..ltp_mem + 2 * subfr].copy_from_slice(&xq[..2 * subfr]);
                    }
                    lpc_analysis_filter(
                        &mut self.s_ltp[start_idx..],
                        &self.out_buf[start_idx + k * subfr..],
                        &a_q12,
                        ltp_mem - start_idx,
                        order,
                    );
                    if k == 0 {
                        inv_gain_q31 = smulwb(inv_gain_q31, ctrl.ltp_scale_q14).wrapping_shl(2);
                    }
                    let m = lag + LTP_ORDER / 2;
                    kernels::scale_wb(
                        &mut self.s_ltp_q15[s_ltp_buf_idx - m..s_ltp_buf_idx],
                        &self.s_ltp[ltp_mem - m..ltp_mem],
                        inv_gain_q31,
                    );
                } else if gain_adj_q16 != 1 << 16 {
                    let m = lag + LTP_ORDER / 2;
                    kernels::scale_ww(&mut self.s_ltp_q15[s_ltp_buf_idx - m..s_ltp_buf_idx], gain_adj_q16);
                }

                // Long-term prediction
                kernels::ltp(
                    &mut self.s_ltp_q15,
                    s_ltp_buf_idx,
                    lag,
                    b_q14.try_into().unwrap(),
                    &self.exc_q14[k * subfr..(k + 1) * subfr],
                    &mut res_q14[..subfr],
                );
                s_ltp_buf_idx += subfr;
            } else {
                res_q14[..subfr].copy_from_slice(&self.exc_q14[k * subfr..(k + 1) * subfr]);
            }

            // Short-term prediction
            let out = &mut xq[k * subfr..(k + 1) * subfr];
            if order == 16 {
                lpc_synth::<16>(&mut s_lpc, &res_q14, &a_q12, gain_q10, out);
            } else {
                lpc_synth::<10>(&mut s_lpc, &res_q14, &a_q12, gain_q10, out);
            }
            s_lpc.copy_within(subfr..subfr + MAX_LPC_ORDER, 0);
        }
        self.slpc_q14_buf.copy_from_slice(&s_lpc[..MAX_LPC_ORDER]);
    }

    /// silk_decode_frame for a received (non-lost) frame.
    fn decode_frame(&mut self, rd: &mut RangeDecoder, out: &mut [i16], cond_coding: i32) {
        let l = self.frame_length;
        let mut pulses = [0i16; MAX_FRAME_LENGTH + SHELL_CODEC_FRAME_LENGTH];
        let mut ctrl = Ctrl {
            pitch_l: [0; MAX_NB_SUBFR],
            gains_q16: [0; MAX_NB_SUBFR],
            pred_coef_q12: [[0; MAX_LPC_ORDER]; 2],
            ltp_coef_q14: [0; LTP_ORDER * MAX_NB_SUBFR],
            ltp_scale_q14: 0,
        };
        self.decode_indices(rd, self.n_frames_decoded, false, cond_coding);
        decode_pulses(rd, &mut pulses, self.indices.signal_type as usize, self.indices.quant_offset_type as usize, l);
        self.decode_parameters(&mut ctrl, cond_coding);
        self.decode_core(&mut ctrl, out, &pulses);

        let mv = self.ltp_mem_length - l;
        self.out_buf.copy_within(l..l + mv, 0);
        self.out_buf[mv..mv + l].copy_from_slice(&out[..l]);

        self.plc_update(&ctrl);
        self.prev_signal_type = self.indices.signal_type;
        self.first_frame_after_reset = false;
        self.cng_update(&ctrl);
        self.lag_prev = ctrl.pitch_l[self.nb_subfr - 1];
    }
}

/// silk_stereo_decode_pred: two mid->side predictors in Q13.
fn stereo_decode_pred(rd: &mut RangeDecoder, pred_q13: &mut [i32; 2]) {
    let n = rd.icdf(&STEREO_PRED_JOINT_ICDF, 8) as i32;
    let mut ix = [[0i32; 3]; 2];
    ix[0][2] = n / 5;
    ix[1][2] = n - 5 * ix[0][2];
    for row in ix.iter_mut() {
        row[0] = rd.icdf(&UNIFORM3_ICDF, 8) as i32;
        row[1] = rd.icdf(&UNIFORM5_ICDF, 8) as i32;
    }
    for n in 0..2 {
        ix[n][0] += 3 * ix[n][2];
        let low = STEREO_PRED_QUANT_Q13[ix[n][0] as usize] as i32;
        let step = smulwb(STEREO_PRED_QUANT_Q13[ix[n][0] as usize + 1] as i32 - low, 6554);
        pred_q13[n] = low + smulbb(step, 2 * ix[n][1] + 1);
    }
    pred_q13[0] -= pred_q13[1];
}

/// silk_stereo_dec_state plus channel bookkeeping of `silk_decoder`.
pub struct SilkDecoder {
    ch: [ChannelState; 2],
    n_channels_api: usize,
    n_channels_internal: usize,
    pred_prev_q13: [i32; 2],
    s_mid: [i16; 2],
    s_side: [i16; 2],
    prev_decode_only_middle: bool,
    scratch: Option<Box<Scratch>>,
}

/// Per-call work buffers, kept to avoid re-zeroing them for every frame.
struct Scratch {
    tmp: [[i16; MAX_FRAME_LENGTH + 2]; 2],
    pcm: [[i16; 960]; 2],
}

impl Default for Box<Scratch> {
    fn default() -> Self {
        Box::new(Scratch { tmp: [[0; MAX_FRAME_LENGTH + 2]; 2], pcm: [[0; 960]; 2] })
    }
}

impl Default for SilkDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl SilkDecoder {
    pub fn new() -> Self {
        SilkDecoder {
            ch: [ChannelState::new(), ChannelState::new()],
            n_channels_api: 0,
            n_channels_internal: 0,
            pred_prev_q13: [0; 2],
            s_mid: [0; 2],
            s_side: [0; 2],
            prev_decode_only_middle: false,
            scratch: None,
        }
    }

    /// silk_ResetDecoder: channel and stereo state; channel counts are kept.
    pub fn reset(&mut self) {
        self.ch = [ChannelState::new(), ChannelState::new()];
        self.pred_prev_q13 = [0; 2];
        self.s_mid = [0; 2];
        self.s_side = [0; 2];
        self.prev_decode_only_middle = false;
    }

    /// Decodes all SILK frames of one Opus frame (`channels` = stream
    /// channels) from a shared range decoder, appending interleaved stereo
    /// 48 kHz samples to `out`.
    pub fn decode_with(
        &mut self,
        rd: &mut RangeDecoder,
        fs_khz: usize,
        payload_ms: usize,
        channels: usize,
        out: &mut [f32],
    ) -> Result<(), SilkError> {
        let total = payload_ms * 48;
        let mut decoded = 0usize;
        while decoded < total {
            decoded += self.decode_call(rd, fs_khz, payload_ms, channels, decoded == 0, &mut out[2 * decoded..])?;
        }
        Ok(())
    }

    /// One call of silk_Decode (normal decoding, stereo API): one 10 or 20 ms
    /// frame per channel. Returns the number of 48 kHz samples produced.
    fn decode_call(
        &mut self,
        rd: &mut RangeDecoder,
        fs_khz: usize,
        payload_ms: usize,
        nch: usize,
        new_packet: bool,
        out: &mut [f32],
    ) -> Result<usize, SilkError> {
        if new_packet {
            for n in 0..nch {
                self.ch[n].n_frames_decoded = 0;
            }
        }
        if nch > self.n_channels_internal {
            self.ch[1] = ChannelState::new();
        }
        let stereo_to_mono = nch == 1 && self.n_channels_internal == 2 && fs_khz == self.ch[0].fs_khz;
        if self.ch[0].n_frames_decoded == 0 {
            let (nfpp, nb_subfr) = match payload_ms {
                10 => (1, 2),
                20 => (1, 4),
                40 => (2, 4),
                60 => (3, 4),
                _ => return Err(SilkError::Corrupt),
            };
            for n in 0..nch {
                self.ch[n].n_frames_per_packet = nfpp;
                self.ch[n].nb_subfr = nb_subfr;
                self.ch[n].set_fs(fs_khz);
            }
        }
        if nch == 2 && (self.n_channels_api == 1 || self.n_channels_internal == 1) {
            self.pred_prev_q13 = [0; 2];
            self.s_side = [0; 2];
            self.ch[1].resampler = self.ch[0].resampler.clone();
        }
        self.n_channels_api = 2;
        self.n_channels_internal = nch;

        let mut ms_pred = [0i32; 2];
        let mut decode_only_middle = false;
        if self.ch[0].n_frames_decoded == 0 {
            for n in 0..nch {
                let c = &mut self.ch[n];
                for i in 0..c.n_frames_per_packet {
                    c.vad_flags[i] = rd.bit_logp(1);
                }
                c.lbrr_flag = rd.bit_logp(1);
            }
            for n in 0..nch {
                let c = &mut self.ch[n];
                c.lbrr_flags = [false; 3];
                if c.lbrr_flag {
                    let nfpp = c.n_frames_per_packet;
                    if nfpp == 1 {
                        c.lbrr_flags[0] = true;
                    } else {
                        let tab: &[u8] = if nfpp == 2 { &LBRR_FLAGS_2_ICDF } else { &LBRR_FLAGS_3_ICDF };
                        let sym = rd.icdf(tab, 8) as u32 + 1;
                        for i in 0..nfpp {
                            c.lbrr_flags[i] = (sym >> i) & 1 != 0;
                        }
                    }
                }
            }
            // Regular decoding: parse and discard all LBRR data.
            for i in 0..self.ch[0].n_frames_per_packet {
                for n in 0..nch {
                    if !self.ch[n].lbrr_flags[i] {
                        continue;
                    }
                    if nch == 2 && n == 0 {
                        stereo_decode_pred(rd, &mut ms_pred);
                        if !self.ch[1].lbrr_flags[i] {
                            decode_only_middle = rd.icdf(&STEREO_ONLY_CODE_MID_ICDF, 8) != 0;
                        }
                    }
                    let c = &mut self.ch[n];
                    let cond = if i > 0 && c.lbrr_flags[i - 1] { CODE_CONDITIONALLY } else { CODE_INDEPENDENTLY };
                    let mut pulses = [0i16; MAX_FRAME_LENGTH + SHELL_CODEC_FRAME_LENGTH];
                    c.decode_indices(rd, i, true, cond);
                    decode_pulses(
                        rd,
                        &mut pulses,
                        c.indices.signal_type as usize,
                        c.indices.quant_offset_type as usize,
                        c.frame_length,
                    );
                }
            }
        }

        if nch == 2 {
            stereo_decode_pred(rd, &mut ms_pred);
            let fi = self.ch[0].n_frames_decoded;
            decode_only_middle =
                if !self.ch[1].vad_flags[fi] { rd.icdf(&STEREO_ONLY_CODE_MID_ICDF, 8) != 0 } else { false };
        }
        if nch == 2 && !decode_only_middle && self.prev_decode_only_middle {
            let c = &mut self.ch[1];
            c.out_buf = [0; MAX_FRAME_LENGTH + 2 * MAX_SUB_FRAME_LENGTH];
            c.slpc_q14_buf = [0; MAX_LPC_ORDER];
            c.lag_prev = 100;
            c.last_gain_index = 10;
            c.prev_signal_type = TYPE_NO_VOICE_ACTIVITY;
            c.first_frame_after_reset = true;
        }

        let n = self.ch[0].frame_length;
        let mut sc = self.scratch.take().unwrap_or_default();
        let tmp = &mut sc.tmp;
        for c in 0..nch {
            if c == 0 || !decode_only_middle {
                let fi = self.ch[0].n_frames_decoded as i32 - c as i32;
                let cond = if fi <= 0 {
                    CODE_INDEPENDENTLY
                } else if c > 0 && self.prev_decode_only_middle {
                    CODE_INDEPENDENTLY_NO_LTP_SCALING
                } else {
                    CODE_CONDITIONALLY
                };
                self.ch[c].decode_frame(rd, &mut tmp[c][2..2 + n], cond);
            } else {
                tmp[c][2..2 + n].fill(0);
            }
            self.ch[c].n_frames_decoded += 1;
        }

        let n_out = self.emit(&mut sc, nch, stereo_to_mono, &ms_pred, n, out);
        self.scratch = Some(sc);
        self.prev_decode_only_middle = decode_only_middle;
        Ok(n_out)
    }

    /// The end of silk_Decode: mid/side to left/right, resampling to 48 kHz and interleaving
    /// of the `n` samples per channel in `sc.tmp`. Returns the samples per channel written.
    fn emit(
        &mut self,
        sc: &mut Scratch,
        nch: usize,
        stereo_to_mono: bool,
        ms_pred: &[i32; 2],
        n: usize,
        out: &mut [f32],
    ) -> usize {
        let tmp = &mut sc.tmp;
        let fs = self.ch[0].fs_khz;
        if nch == 2 {
            let [t0, t1] = tmp;
            self.ms_to_lr(t0, t1, ms_pred, fs, n);
        } else {
            tmp[0][0] = self.s_mid[0];
            tmp[0][1] = self.s_mid[1];
            self.s_mid = [tmp[0][n], tmp[0][n + 1]];
        }

        let n_out = n * 48 / fs;
        let pcm = &mut sc.pcm;
        if nch == 2
            && self.ch[0].resampler.as_ref().map(|r| (r.fs_in_khz, r.fs_out_khz))
                == self.ch[1].resampler.as_ref().map(|r| (r.fs_in_khz, r.fs_out_khz))
        {
            let (c0, c1) = self.ch.split_at_mut(1);
            let (p0, p1) = pcm.split_at_mut(1);
            Resampler::process_pair(
                c0[0].resampler.as_mut().unwrap(),
                c1[0].resampler.as_mut().unwrap(),
                &mut p0[0][..n_out],
                &mut p1[0][..n_out],
                &tmp[0][1..1 + n],
                &tmp[1][1..1 + n],
            );
        } else {
            for c in 0..nch {
                let rs = self.ch[c].resampler.as_mut().unwrap();
                rs.process(&mut pcm[c][..n_out], &tmp[c][1..1 + n]);
            }
        }
        if nch == 1 {
            if stereo_to_mono {
                let rs = self.ch[1].resampler.as_mut().unwrap();
                rs.process(&mut pcm[1][..n_out], &tmp[0][1..1 + n]);
            } else {
                pcm[1] = pcm[0];
            }
        }
        const S: f32 = 1.0 / 32768.0;
        let (l, r) = (&pcm[0][..n_out], &pcm[1][..n_out]);
        for (i, o) in out[..2 * n_out].as_chunks_mut::<2>().0.iter_mut().enumerate() {
            o[0] = l[i] as f32 * S;
            o[1] = r[i] as f32 * S;
        }
        n_out
    }

    /// silk_stereo_MS_to_LR on the two delay-buffered channel signals.
    fn ms_to_lr(&mut self, x1: &mut [i16], x2: &mut [i16], pred_q13: &[i32; 2], fs_khz: usize, n: usize) {
        x1[..2].copy_from_slice(&self.s_mid);
        x2[..2].copy_from_slice(&self.s_side);
        self.s_mid = [x1[n], x1[n + 1]];
        self.s_side = [x2[n], x2[n + 1]];
        let [pred0, pred1] = self.pred_prev_q13;
        let interp = 8 * fs_khz;
        let denom_q16 = (1i32 << 16) / interp as i32;
        let delta0 = rshift_round(smulbb(pred_q13[0] - pred0, denom_q16), 16);
        let delta1 = rshift_round(smulbb(pred_q13[1] - pred1, denom_q16), 16);
        let ramp = interp.min(n);
        kernels::ms_pred(&x1[..ramp + 2], &mut x2[1..ramp + 1], [pred0, pred1], [delta0, delta1]);
        kernels::ms_pred(&x1[ramp..n + 2], &mut x2[ramp + 1..n + 1], *pred_q13, [0; 2]);
        self.pred_prev_q13 = *pred_q13;
        for i in 0..n {
            let a = x1[i + 1] as i32;
            let b = x2[i + 1] as i32;
            x1[i + 1] = sat16(a + b) as i16;
            x2[i + 1] = sat16(a - b) as i16;
        }
    }
}

#[cfg(test)]
mod lpc_tests {
    use super::*;

    /// `lpc_synth` (AVX2, NEON or scalar, whichever runs here) equals the scalar `i64` recurrence, for both LPC orders.
    #[test]
    fn lpc_synth_matches_scalar() {
        let mut seed = 0xD1B54A32D192ED03u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 32) as i32
        };
        for trial in 0..400 {
            let n = [40usize, 60, 80][trial % 3];
            let shift = [0, 6, 12, 18][(trial / 3) % 4];
            let mut s_lpc = [0i32; MAX_SUB_FRAME_LENGTH + MAX_LPC_ORDER];
            for v in s_lpc.iter_mut().take(MAX_LPC_ORDER) {
                *v = rnd() >> (shift / 2 + 2);
            }
            let res: [i32; MAX_SUB_FRAME_LENGTH] = std::array::from_fn(|_| rnd() >> (shift + 4));
            let a: [i16; MAX_LPC_ORDER] = std::array::from_fn(|_| (rnd() >> (16 + (trial & 3) * 2)) as i16);
            let gain = (rnd() >> 12).abs() | 1;
            for order in [10usize, 16] {
                let (mut s_ref, mut out_ref) = (s_lpc, vec![0i16; n]);
                let mut aa = [0i64; MAX_LPC_ORDER];
                for j in 0..order {
                    aa[j] = a[j] as i64;
                }
                for i in 0..n {
                    let mut p = (order >> 1) as i64;
                    for j in 0..order {
                        p += (s_ref[MAX_LPC_ORDER + i - 1 - j] as i64 * aa[j]) >> 16;
                    }
                    let v = res[i].saturating_add(lshift_sat32(p as i32, 4));
                    s_ref[MAX_LPC_ORDER + i] = v;
                    out_ref[i] = sat16(rshift_round(smulww(v, gain), 8)) as i16;
                }
                let (mut s_got, mut out_got) = (s_lpc, vec![0i16; n]);
                if order == 16 {
                    lpc_synth::<16>(&mut s_got, &res, &a, gain, &mut out_got);
                } else {
                    lpc_synth::<10>(&mut s_got, &res, &a, gain, &mut out_got);
                }
                assert_eq!(out_got, out_ref, "trial {trial} order {order}");
                assert_eq!(
                    s_got[..MAX_LPC_ORDER + n],
                    s_ref[..MAX_LPC_ORDER + n],
                    "state, trial {trial} order {order}"
                );
            }
        }
    }

    /// `lpc_analysis_filter` (NEON and AVX2 paths) equals the scalar loop.
    #[test]
    fn lpc_analysis_filter_matches_scalar() {
        let mut seed = 0x2545F4914F6CDD1Du64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = (seed >> 33) as i32;
            match seed & 3 {
                0 => v as i16,
                1 => (v >> 6) as i16,
                2 => [i16::MIN, i16::MAX][(v & 1) as usize],
                _ => (v >> 10) as i16,
            }
        };
        for trial in 0..300 {
            let len = [17usize, 20, 40, 64, 80, 160, 321][trial % 7];
            let d = [6usize, 10, 12, 16][trial % 4];
            let inp: Vec<i16> = (0..len).map(|_| rnd()).collect();
            let b: Vec<i16> = (0..16).map(|_| rnd()).collect();
            let mut got = vec![7i16; len];
            lpc_analysis_filter(&mut got, &inp, &b, len, d);
            let mut want = vec![0i16; len];
            for ix in d..len {
                let mut acc = 0i32;
                for j in 0..d {
                    acc = acc.wrapping_add(smulbb(inp[ix - 1 - j] as i32, b[j] as i32));
                }
                want[ix] = sat16(rshift_round(((inp[ix] as i32).wrapping_shl(12)).wrapping_sub(acc), 12)) as i16;
            }
            assert_eq!(got, want, "trial {trial} len {len} d {d}");
        }
    }
}
