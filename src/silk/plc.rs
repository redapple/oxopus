//! SILK packet loss concealment (`silk/PLC.c`) and comfort noise (`silk/CNG.c`), for the one
//! place the decoder conceals: the 5 ms that bridge a switch from SILK or hybrid to CELT when
//! the stream carries no redundancy frame. The decoder is reset before SILK runs again, so only
//! a single concealed frame after good ones is implemented (`lossCnt == 0`): there is nothing
//! here for a second lost frame, nor for gluing a good frame onto a concealed one.

use super::{ChannelState, Ctrl, Scratch, SilkDecoder, lpc_analysis_filter};
use crate::silk::define::{LTP_ORDER, MAX_FRAME_LENGTH, MAX_LPC_ORDER, TYPE_NO_VOICE_ACTIVITY, TYPE_VOICED};
use crate::silk::enc::sigproc::sqrt_approx;
use crate::silk::enc::stereo::sum_sqr_shift;
use crate::silk::fixed::{inverse32_varq, lshift_sat32, rshift_round, sat16, smlawb, smulbb, smulwb, smulww};
use crate::silk::nlsf::{bwexpander, lpc_inverse_pred_gain, nlsf2a};

const BWE_COEF_Q16: i32 = 64881;
const HARM_ATT_Q15: i32 = 32440;
const RAND_ATTENUATE_V_Q15: i32 = 31130;
const RAND_ATTENUATE_UV_Q15: i32 = 32440;
const V_PITCH_GAIN_START_MIN_Q14: i32 = 11469;
const V_PITCH_GAIN_START_MAX_Q14: i32 = 15565;
const MAX_PITCH_LAG_MS: i32 = 18;
const RAND_BUF_SIZE: usize = 128;
const LOG2_INV_LPC_GAIN_HIGH_THRES: u32 = 3;
const LOG2_INV_LPC_GAIN_LOW_THRES: u32 = 8;
const PITCH_DRIFT_FAC_Q16: i32 = 655;
const CNG_BUF_MASK_MAX: usize = 255;
const CNG_GAIN_SMTH_Q16: i32 = 4634;
const CNG_GAIN_SMTH_THRESHOLD_Q16: i32 = 46396;
const CNG_NLSF_SMTH_Q16: i32 = 16348;
const LTP_MEM_MAX: usize = 320;

/// `silk_PLC_struct`.
pub(super) struct PlcState {
    pitch_l_q8: i32,
    ltp_coef_q14: [i16; LTP_ORDER],
    prev_lpc_q12: [i16; MAX_LPC_ORDER],
    rand_seed: i32,
    rand_scale_q14: i16,
    prev_ltp_scale_q14: i32,
    prev_gain_q16: [i32; 2],
    fs_khz: usize,
    nb_subfr: usize,
    subfr_length: usize,
}

impl PlcState {
    pub(super) fn new() -> Self {
        PlcState {
            pitch_l_q8: 0,
            ltp_coef_q14: [0; LTP_ORDER],
            prev_lpc_q12: [0; MAX_LPC_ORDER],
            rand_seed: 0,
            rand_scale_q14: 0,
            prev_ltp_scale_q14: 0,
            prev_gain_q16: [1 << 16; 2],
            fs_khz: 0,
            nb_subfr: 2,
            subfr_length: 20,
        }
    }
}

/// `silk_CNG_struct`.
pub(super) struct CngState {
    exc_buf_q14: [i32; MAX_FRAME_LENGTH],
    smth_nlsf_q15: [i16; MAX_LPC_ORDER],
    synth_state: [i32; MAX_LPC_ORDER],
    smth_gain_q16: i32,
    rand_seed: i32,
    fs_khz: usize,
}

impl CngState {
    pub(super) fn new() -> Self {
        CngState {
            exc_buf_q14: [0; MAX_FRAME_LENGTH],
            smth_nlsf_q15: [0; MAX_LPC_ORDER],
            synth_state: [0; MAX_LPC_ORDER],
            smth_gain_q16: 0,
            rand_seed: 3176576,
            fs_khz: 0,
        }
    }
}

#[inline]
fn silk_rand(seed: i32) -> i32 {
    907633515i32.wrapping_add(seed.wrapping_mul(196314165))
}

/// One step of the all-pole synthesis both concealment and comfort noise run: the sample at `n`
/// is its excitation plus the prediction from the `order` samples before it.
#[inline]
fn synth_step(s: &mut [i32], n: usize, a_q12: &[i16; MAX_LPC_ORDER], order: usize) {
    let mut pred = (order >> 1) as i32;
    for j in 0..order {
        pred = smlawb(pred, s[n - j - 1], a_q12[j] as i32);
    }
    s[n] = s[n].saturating_add(lshift_sat32(pred, 4));
}

impl ChannelState {
    fn plc_reset(&mut self) {
        self.plc.pitch_l_q8 = (self.frame_length as i32) << 7;
        self.plc.prev_gain_q16 = [1 << 16; 2];
        self.plc.subfr_length = 20;
        self.plc.nb_subfr = 2;
        self.plc.fs_khz = self.fs_khz;
    }

    /// `silk_PLC_update`: what concealment needs from a good frame.
    pub(super) fn plc_update(&mut self, ctrl: &Ctrl) {
        if self.fs_khz != self.plc.fs_khz {
            self.plc_reset();
        }
        let (nb, subfr) = (self.nb_subfr, self.subfr_length);
        let plc = &mut self.plc;
        if self.indices.signal_type == TYPE_VOICED {
            // The last subframe that holds a pitch pulse, by LTP gain.
            let mut ltp_gain_q14 = 0i32;
            let mut j = 0;
            while j < nb && ((j * subfr) as i32) < ctrl.pitch_l[nb - 1] {
                let k = nb - 1 - j;
                let g: i32 = ctrl.ltp_coef_q14[k * LTP_ORDER..][..LTP_ORDER].iter().map(|&b| b as i32).sum();
                if g > ltp_gain_q14 {
                    ltp_gain_q14 = g;
                    plc.pitch_l_q8 = ctrl.pitch_l[k] << 8;
                }
                j += 1;
            }
            plc.ltp_coef_q14 = [0; LTP_ORDER];
            plc.ltp_coef_q14[LTP_ORDER / 2] = ltp_gain_q14 as i16;
            let scale = if ltp_gain_q14 < V_PITCH_GAIN_START_MIN_Q14 {
                Some(((V_PITCH_GAIN_START_MIN_Q14 << 10) / ltp_gain_q14.max(1), 10))
            } else if ltp_gain_q14 > V_PITCH_GAIN_START_MAX_Q14 {
                Some(((V_PITCH_GAIN_START_MAX_Q14 << 14) / ltp_gain_q14.max(1), 14))
            } else {
                None
            };
            if let Some((scale, q)) = scale {
                for b in &mut plc.ltp_coef_q14 {
                    *b = (smulbb(*b as i32, scale) >> q) as i16;
                }
            }
        } else {
            plc.pitch_l_q8 = smulbb(self.fs_khz as i32, 18) << 8;
            plc.ltp_coef_q14 = [0; LTP_ORDER];
        }
        let order = self.lpc_order;
        plc.prev_lpc_q12[..order].copy_from_slice(&ctrl.pred_coef_q12[1][..order]);
        plc.prev_ltp_scale_q14 = ctrl.ltp_scale_q14;
        plc.prev_gain_q16 = [ctrl.gains_q16[nb - 2], ctrl.gains_q16[nb - 1]];
        plc.subfr_length = subfr;
        plc.nb_subfr = nb;
    }

    fn cng_reset_on_rate_change(&mut self) {
        if self.fs_khz == self.cng.fs_khz {
            return;
        }
        let step = i16::MAX as i32 / (self.lpc_order as i32 + 1);
        for i in 0..self.lpc_order {
            self.cng.smth_nlsf_q15[i] = (step * (i as i32 + 1)) as i16;
        }
        self.cng.smth_gain_q16 = 0;
        self.cng.rand_seed = 3176576;
        self.cng.fs_khz = self.fs_khz;
    }

    /// The half of `silk_CNG` that runs on good frames: learn the background from inactive ones.
    pub(super) fn cng_update(&mut self, ctrl: &Ctrl) {
        self.cng_reset_on_rate_change();
        let order = self.lpc_order;
        if self.prev_signal_type == TYPE_NO_VOICE_ACTIVITY {
            let cng = &mut self.cng;
            for i in 0..order {
                let d = self.prev_nlsf_q15[i] as i32 - cng.smth_nlsf_q15[i] as i32;
                cng.smth_nlsf_q15[i] = (cng.smth_nlsf_q15[i] as i32 + smulwb(d, CNG_NLSF_SMTH_Q16)) as i16;
            }
            let (nb, subfr) = (self.nb_subfr, self.subfr_length);
            let (mut max_gain, mut loudest) = (0, 0);
            for (i, &g) in ctrl.gains_q16.iter().enumerate().take(nb) {
                if g > max_gain {
                    max_gain = g;
                    loudest = i;
                }
            }
            cng.exc_buf_q14.copy_within(..(nb - 1) * subfr, subfr);
            cng.exc_buf_q14[..subfr].copy_from_slice(&self.exc_q14[loudest * subfr..][..subfr]);
            for &g in ctrl.gains_q16.iter().take(nb) {
                cng.smth_gain_q16 += smulwb(g - cng.smth_gain_q16, CNG_GAIN_SMTH_Q16);
                if smulww(cng.smth_gain_q16, CNG_GAIN_SMTH_THRESHOLD_Q16) > g {
                    cng.smth_gain_q16 = g;
                }
            }
        }
        self.cng.synth_state[..order].fill(0);
    }

    /// `silk_decode_frame` for a lost frame: extrapolation, then comfort noise on top.
    fn conceal_frame(&mut self, frame: &mut [i16]) {
        if self.fs_khz != self.plc.fs_khz {
            self.plc_reset();
        }
        self.plc_conceal(frame);
        let l = self.frame_length;
        let mv = self.ltp_mem_length - l;
        self.out_buf.copy_within(l..l + mv, 0);
        self.out_buf[mv..mv + l].copy_from_slice(&frame[..l]);
        self.cng_add(frame);
    }

    /// `silk_PLC_conceal`.
    fn plc_conceal(&mut self, frame: &mut [i16]) {
        let (nb, subfr) = (self.nb_subfr, self.subfr_length);
        let (order, ltp_mem, len) = (self.lpc_order, self.ltp_mem_length, self.frame_length);
        let prev_gain_q10 = [self.plc.prev_gain_q16[0] >> 6, self.plc.prev_gain_q16[1] >> 6];
        if self.first_frame_after_reset {
            self.plc.prev_lpc_q12 = [0; MAX_LPC_ORDER];
        }

        // The quieter of the last two subframes is the source of the random excitation.
        let mut exc_buf = [0i16; MAX_FRAME_LENGTH];
        for k in 0..2 {
            for i in 0..subfr {
                let e = self.exc_q14[i + (k + nb - 2) * subfr];
                exc_buf[k * subfr + i] = sat16(smulww(e, prev_gain_q10[k]) >> 8) as i16;
            }
        }
        let (energy1, shift1) = sum_sqr_shift(&exc_buf[..subfr]);
        let (energy2, shift2) = sum_sqr_shift(&exc_buf[subfr..2 * subfr]);
        let end = if (energy1 >> shift2) < (energy2 >> shift1) { self.plc.nb_subfr - 1 } else { self.plc.nb_subfr };
        let rand_start = (end * self.plc.subfr_length).saturating_sub(RAND_BUF_SIZE);

        let voiced = self.prev_signal_type == TYPE_VOICED;
        let mut b_q14 = self.plc.ltp_coef_q14;
        let mut rand_gain_q15 = if voiced { RAND_ATTENUATE_V_Q15 } else { RAND_ATTENUATE_UV_Q15 };
        bwexpander(&mut self.plc.prev_lpc_q12, order, BWE_COEF_Q16);
        let a_q12 = self.plc.prev_lpc_q12;

        let mut rand_scale_q14: i16 = 1 << 14;
        if voiced {
            for &b in &b_q14 {
                rand_scale_q14 = rand_scale_q14.wrapping_sub(b);
            }
            rand_scale_q14 = rand_scale_q14.max(3277);
            rand_scale_q14 = (smulbb(rand_scale_q14 as i32, self.plc.prev_ltp_scale_q14) >> 14) as i16;
        } else {
            // Less noise for unvoiced frames with a high LPC gain.
            let inv_gain_q30 = lpc_inverse_pred_gain(&a_q12, order);
            let down = ((1i32 << 30) >> LOG2_INV_LPC_GAIN_HIGH_THRES)
                .min(inv_gain_q30)
                .max((1i32 << 30) >> LOG2_INV_LPC_GAIN_LOW_THRES)
                << LOG2_INV_LPC_GAIN_HIGH_THRES;
            rand_gain_q15 = smulwb(down, rand_gain_q15) >> 14;
        }

        let mut rand_seed = self.plc.rand_seed;
        let mut lag = rshift_round(self.plc.pitch_l_q8, 8) as usize;

        // Rewhiten the LTP state.
        let mut s_ltp = [0i16; LTP_MEM_MAX];
        let mut s = [0i32; LTP_MEM_MAX + MAX_FRAME_LENGTH];
        let idx = ltp_mem - lag - order - LTP_ORDER / 2;
        lpc_analysis_filter(&mut s_ltp[idx..], &self.out_buf[idx..], &a_q12, ltp_mem - idx, order);
        let inv_gain_q30 = inverse32_varq(self.plc.prev_gain_q16[1], 46).min(i32::MAX >> 1);
        for i in idx + order..ltp_mem {
            s[i] = smulwb(inv_gain_q30, s_ltp[i] as i32);
        }

        // LTP synthesis
        let mut pos = ltp_mem;
        for _ in 0..nb {
            for _ in 0..subfr {
                let at = pos - lag + LTP_ORDER / 2;
                let mut pred_q12 = 2i32;
                for j in 0..LTP_ORDER {
                    pred_q12 = smlawb(pred_q12, s[at - j], b_q14[j] as i32);
                }
                rand_seed = silk_rand(rand_seed);
                let r = (rand_seed >> 25) as usize & (RAND_BUF_SIZE - 1);
                s[pos] = smlawb(pred_q12, self.exc_q14[rand_start + r], rand_scale_q14 as i32).wrapping_shl(2);
                pos += 1;
            }
            for b in &mut b_q14 {
                *b = (smulbb(HARM_ATT_Q15, *b as i32) >> 15) as i16;
            }
            rand_scale_q14 = (smulbb(rand_scale_q14 as i32, rand_gain_q15) >> 15) as i16;
            self.plc.pitch_l_q8 = smlawb(self.plc.pitch_l_q8, self.plc.pitch_l_q8, PITCH_DRIFT_FAC_Q16)
                .min(smulbb(MAX_PITCH_LAG_MS, self.fs_khz as i32) << 8);
            lag = rshift_round(self.plc.pitch_l_q8, 8) as usize;
        }

        // LPC synthesis, over the excitation just written
        let base = ltp_mem - MAX_LPC_ORDER;
        s[base..ltp_mem].copy_from_slice(&self.slpc_q14_buf);
        for i in 0..len {
            synth_step(&mut s, ltp_mem + i, &a_q12, order);
            frame[i] = sat16(rshift_round(smulww(s[ltp_mem + i], prev_gain_q10[1]), 8)) as i16;
        }
        self.slpc_q14_buf.copy_from_slice(&s[base + len..][..MAX_LPC_ORDER]);
        self.plc.rand_seed = rand_seed;
        self.plc.rand_scale_q14 = rand_scale_q14;
    }

    /// The half of `silk_CNG` that runs on lost frames: add the background noise.
    fn cng_add(&mut self, frame: &mut [i16]) {
        self.cng_reset_on_rate_change();
        let (order, len) = (self.lpc_order, self.frame_length);

        let smultt = |a: i32, b: i32| (a >> 16) * (b >> 16);
        let mut gain_q16 = smulww(self.plc.rand_scale_q14 as i32, self.plc.prev_gain_q16[1]);
        let smth = self.cng.smth_gain_q16;
        gain_q16 = if gain_q16 >= (1 << 21) || smth > (1 << 23) {
            sqrt_approx(smultt(smth, smth).wrapping_sub(smultt(gain_q16, gain_q16).wrapping_shl(5))).wrapping_shl(16)
        } else {
            sqrt_approx(smulww(smth, smth).wrapping_sub(smulww(gain_q16, gain_q16).wrapping_shl(5))).wrapping_shl(8)
        };
        let gain_q10 = gain_q16 >> 6;

        let mut s = [0i32; MAX_FRAME_LENGTH + MAX_LPC_ORDER];
        let mut mask = CNG_BUF_MASK_MAX;
        while mask > len {
            mask >>= 1;
        }
        let mut seed = self.cng.rand_seed;
        for v in &mut s[MAX_LPC_ORDER..MAX_LPC_ORDER + len] {
            seed = silk_rand(seed);
            *v = self.cng.exc_buf_q14[(seed >> 24) as usize & mask];
        }
        self.cng.rand_seed = seed;

        let mut a_q12 = [0i16; MAX_LPC_ORDER];
        nlsf2a(&mut a_q12, &self.cng.smth_nlsf_q15, order);
        s[..MAX_LPC_ORDER].copy_from_slice(&self.cng.synth_state);
        for i in 0..len {
            synth_step(&mut s, MAX_LPC_ORDER + i, &a_q12, order);
            let noise = sat16(rshift_round(smulww(s[MAX_LPC_ORDER + i], gain_q10), 8));
            frame[i] = sat16(frame[i] as i32 + noise) as i16;
        }
        self.cng.synth_state.copy_from_slice(&s[len..][..MAX_LPC_ORDER]);
    }
}

impl SilkDecoder {
    /// `silk_Decode` for a lost packet after a good one: conceals 10 ms in the channels and at
    /// the rate of the last packet, as interleaved stereo at 48 kHz. Returns 480, the samples
    /// per channel written. The decoder must be reset before it decodes again.
    pub(crate) fn conceal(&mut self, out: &mut [f32]) -> usize {
        let nch = self.n_channels_internal;
        let fs = self.ch[0].fs_khz;
        for c in &mut self.ch[..nch] {
            c.n_frames_per_packet = 1;
            c.nb_subfr = 2;
            c.set_fs(fs);
        }
        let ms_pred = if nch == 2 { self.pred_prev_q13 } else { [0; 2] };
        let n = self.ch[0].frame_length;
        let mut sc: Box<Scratch> = self.scratch.take().unwrap_or_default();
        for c in 0..nch {
            if c == 0 || !self.prev_decode_only_middle {
                self.ch[c].conceal_frame(&mut sc.tmp[c][2..2 + n]);
            } else {
                sc.tmp[c][2..2 + n].fill(0);
            }
        }
        let n_out = self.emit(&mut sc, nch, false, &ms_pred, n, out);
        self.scratch = Some(sc);
        n_out
    }
}
