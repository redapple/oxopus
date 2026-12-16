//! Voice activity detector (`VAD.c`, `ana_filt_bank_1.c`).

use super::sigproc::{add_pos_sat32, lin2log, sigm_q15, smlabb, sqrt_approx};
use crate::silk::decoder::{rshift_round, sat16, smlawb, smulwb, smulww};

const N_BANDS: usize = 4;
const NOISE_LEVEL_SMOOTH_COEF_Q16: i32 = 1024;
const NOISE_LEVELS_BIAS: i32 = 50;
const NEGATIVE_OFFSET_Q5: i32 = 128;
const SNR_FACTOR_Q16: i32 = 45000;
const SNR_SMOOTH_COEF_Q18: i32 = 4096;
const TILT_WEIGHTS: [i32; N_BANDS] = [30000, 6000, -12000, -12000];

/// `silk_VAD_state`.
#[derive(Clone)]
pub(crate) struct Vad {
    ana_state: [i32; 2],
    ana_state1: [i32; 2],
    ana_state2: [i32; 2],
    xnrg_subfr: [i32; N_BANDS],
    nrg_ratio_smth_q8: [i32; N_BANDS],
    hp_state: i16,
    nl: [i32; N_BANDS],
    inv_nl: [i32; N_BANDS],
    noise_level_bias: [i32; N_BANDS],
    counter: i32,
}

/// What `silk_VAD_GetSA_Q8` writes into the encoder state.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct VadOut {
    pub speech_activity_q8: i32,
    pub input_tilt_q15: i32,
    pub input_quality_bands_q15: [i32; N_BANDS],
}

/// `silk_ana_filt_bank_1`: split `inp` (n samples) into low/high halves.
fn ana_filt_bank_1(inp: &[i16], s: &mut [i32; 2], out_l: &mut [i16], out_h: &mut [i16], n: usize) {
    const A_FB1_20: i32 = 5394 << 1;
    const A_FB1_21: i32 = -24290;
    for k in 0..n / 2 {
        let in32 = (inp[2 * k] as i32) << 10;
        let y = in32.wrapping_sub(s[0]);
        let x = smlawb(y, y, A_FB1_21);
        let out1 = s[0].wrapping_add(x);
        s[0] = in32.wrapping_add(x);
        let in32 = (inp[2 * k + 1] as i32) << 10;
        let y = in32.wrapping_sub(s[1]);
        let x = smulwb(y, A_FB1_20);
        let out2 = s[1].wrapping_add(x);
        s[1] = in32.wrapping_add(x);
        out_l[k] = sat16(rshift_round(out2.wrapping_add(out1), 11)) as i16;
        out_h[k] = sat16(rshift_round(out2.wrapping_sub(out1), 11)) as i16;
    }
}

impl Vad {
    /// `silk_VAD_Init`.
    pub fn new() -> Self {
        let mut v = Vad {
            ana_state: [0; 2],
            ana_state1: [0; 2],
            ana_state2: [0; 2],
            xnrg_subfr: [0; N_BANDS],
            nrg_ratio_smth_q8: [100 * 256; N_BANDS],
            hp_state: 0,
            nl: [0; N_BANDS],
            inv_nl: [0; N_BANDS],
            noise_level_bias: [0; N_BANDS],
            counter: 15,
        };
        for b in 0..N_BANDS {
            v.noise_level_bias[b] = (NOISE_LEVELS_BIAS / (b as i32 + 1)).max(1);
            v.nl[b] = 100 * v.noise_level_bias[b];
            v.inv_nl[b] = i32::MAX / v.nl[b];
        }
        v
    }

    /// `silk_VAD_GetNoiseLevels`.
    fn noise_levels(&mut self, x: &[i32; N_BANDS]) {
        let min_coef = if self.counter < 1000 {
            let m = i16::MAX as i32 / ((self.counter >> 4) + 1);
            self.counter += 1;
            m
        } else {
            0
        };
        for k in 0..N_BANDS {
            let nl = self.nl[k];
            let nrg = add_pos_sat32(x[k], self.noise_level_bias[k]);
            let inv_nrg = i32::MAX / nrg;
            let mut coef = if nrg > nl << 3 {
                NOISE_LEVEL_SMOOTH_COEF_Q16 >> 3
            } else if nrg < nl {
                NOISE_LEVEL_SMOOTH_COEF_Q16
            } else {
                smulwb(smulww(inv_nrg, nl), NOISE_LEVEL_SMOOTH_COEF_Q16 << 1)
            };
            coef = coef.max(min_coef);
            self.inv_nl[k] = smlawb(self.inv_nl[k], inv_nrg - self.inv_nl[k], coef);
            self.nl[k] = (i32::MAX / self.inv_nl[k]).min(0x00ff_ffff);
        }
    }

    /// `silk_VAD_GetSA_Q8_c` on one frame (`frame_length` samples at `fs_khz`).
    pub fn get_sa_q8(&mut self, inp: &[i16], frame_length: usize, fs_khz: usize) -> VadOut {
        let dec1 = frame_length >> 1;
        let dec2 = frame_length >> 2;
        let dec = frame_length >> 3;
        let off = [0, dec + dec2, dec + dec2 + dec, dec + dec2 + dec + dec2];
        let mut x = [0i16; 320 + 160];
        // Band splits; the C code works in place on X, so split via a copy.
        {
            let (lo, hi) = x.split_at_mut(off[3]);
            ana_filt_bank_1(inp, &mut self.ana_state, lo, hi, frame_length);
        }
        {
            let tmp: Vec<i16> = x[..dec1].to_vec();
            let (lo, hi) = x.split_at_mut(off[2]);
            ana_filt_bank_1(&tmp, &mut self.ana_state1, lo, hi, dec1);
        }
        {
            let tmp: Vec<i16> = x[..dec2].to_vec();
            let (lo, hi) = x.split_at_mut(off[1]);
            ana_filt_bank_1(&tmp, &mut self.ana_state2, lo, hi, dec2);
        }
        // HP filter on the lowest band
        x[dec - 1] >>= 1;
        let hp_tmp = x[dec - 1];
        for i in (1..dec).rev() {
            x[i - 1] >>= 1;
            x[i] = x[i].wrapping_sub(x[i - 1]);
        }
        x[0] = x[0].wrapping_sub(self.hp_state);
        self.hp_state = hp_tmp;

        // Energy per band
        let mut xnrg = [0i32; N_BANDS];
        for b in 0..N_BANDS {
            let dlen = frame_length >> (N_BANDS - b).min(N_BANDS - 1);
            let sub = dlen >> 2;
            let mut o = 0;
            xnrg[b] = self.xnrg_subfr[b];
            let mut sum_sq = 0i32;
            for s in 0..4 {
                sum_sq = 0;
                for i in 0..sub {
                    let t = (x[off[b] + i + o] >> 3) as i32;
                    sum_sq = smlabb(sum_sq, t, t);
                }
                xnrg[b] = add_pos_sat32(xnrg[b], if s < 3 { sum_sq } else { sum_sq >> 1 });
                o += sub;
            }
            self.xnrg_subfr[b] = sum_sq;
        }
        self.noise_levels(&xnrg);

        // SNR per band and tilt
        let mut sum_sq = 0i32;
        let mut input_tilt = 0i32;
        let mut ratio_q8 = [0i32; N_BANDS];
        for b in 0..N_BANDS {
            let speech_nrg = xnrg[b] - self.nl[b];
            if speech_nrg > 0 {
                ratio_q8[b] = if xnrg[b] as u32 & 0xff80_0000 == 0 {
                    (xnrg[b] << 8) / (self.nl[b] + 1)
                } else {
                    xnrg[b] / ((self.nl[b] >> 8) + 1)
                };
                let mut snr_q7 = lin2log(ratio_q8[b]) - 8 * 128;
                sum_sq = smlabb(sum_sq, snr_q7, snr_q7);
                if speech_nrg < 1 << 20 {
                    snr_q7 = smulwb(sqrt_approx(speech_nrg) << 6, snr_q7);
                }
                input_tilt = smlawb(input_tilt, TILT_WEIGHTS[b], snr_q7);
            } else {
                ratio_q8[b] = 256;
            }
        }
        sum_sq /= N_BANDS as i32;
        let psnr_db_q7 = (3 * sqrt_approx(sum_sq)) as i16 as i32;
        let mut sa_q15 = sigm_q15(smulwb(SNR_FACTOR_Q16, psnr_db_q7) - NEGATIVE_OFFSET_Q5);
        let input_tilt_q15 = (sigm_q15(input_tilt) - 16384) << 1;

        // Scale by speech energy
        let mut speech_nrg = 0i32;
        for b in 0..N_BANDS {
            speech_nrg += (b as i32 + 1) * ((xnrg[b] - self.nl[b]) >> 4);
        }
        if frame_length == 20 * fs_khz {
            speech_nrg >>= 1;
        }
        if speech_nrg <= 0 {
            sa_q15 >>= 1;
        } else if speech_nrg < 16384 {
            let s = sqrt_approx(speech_nrg << 16);
            sa_q15 = smulwb(32768 + s, sa_q15);
        }
        let speech_activity_q8 = (sa_q15 >> 7).min(255);

        // Smoothed SNR per band -> quality
        let mut smooth_q16 = smulwb(SNR_SMOOTH_COEF_Q18, smulwb(sa_q15, sa_q15));
        if frame_length == 10 * fs_khz {
            smooth_q16 >>= 1;
        }
        let mut quality = [0i32; N_BANDS];
        for b in 0..N_BANDS {
            self.nrg_ratio_smth_q8[b] =
                smlawb(self.nrg_ratio_smth_q8[b], ratio_q8[b] - self.nrg_ratio_smth_q8[b], smooth_q16);
            let snr_q7 = 3 * (lin2log(self.nrg_ratio_smth_q8[b]) - 8 * 128);
            quality[b] = sigm_q15((snr_q7 - 16 * 128) >> 4);
        }
        VadOut { speech_activity_q8, input_tilt_q15, input_quality_bands_q15: quality }
    }
}
