//! `silk/fixed/noise_shape_analysis_FIX.c`: noise shaping AR coefficients, gains, tilt,
//! low-frequency and harmonic shaping, in the fixed-point build's integer arithmetic.

use super::sigproc::{apply_sine_window, autocorr, k2a_q16, schur64, warped_autocorrelation};
use super::EncCtrlFix;
use crate::silk::enc::sigproc::{add_pos_sat32, lin2log, sigm_q15, smlabb, sqrt_approx};
use crate::silk::enc::state::{EncState, MAX_SHAPE_LPC_ORDER};
use crate::silk::enc::stereo::sum_sqr_shift;
use crate::silk::fixed::{
    div32_varq, inverse32_varq, log2lin, lshift_sat32, rshift_round, sat16, smlawb, smlaww, smulbb, smulwb, smulww,
};
use crate::silk::nlsf::{bwexpander_32, lpc_fit};

const TYPE_VOICED: i8 = 2;

/// `warped_gain`: gain (Q16) that gives the warped filter a zero-mean log response.
fn warped_gain(coefs_q24: &[i32], lambda_q16: i32, order: usize) -> i32 {
    let lambda_q16 = -lambda_q16;
    let mut gain_q24 = coefs_q24[order - 1];
    for i in (0..order - 1).rev() {
        gain_q24 = smlawb(coefs_q24[i], gain_q24, lambda_q16);
    }
    gain_q24 = smlawb(1 << 24, gain_q24, -lambda_q16);
    inverse32_varq(gain_q24, 40)
}

/// Monic warped coefficients `silk_SMLAWB` chain (`for i = order-1 .. 1`).
fn to_monic(coefs_q24: &mut [i32], lambda_q16: i32, order: usize) -> i32 {
    for i in (1..order).rev() {
        coefs_q24[i - 1] = smlawb(coefs_q24[i - 1], coefs_q24[i], -lambda_q16);
    }
    let nom_q16 = smlawb(1 << 16, -lambda_q16, lambda_q16);
    let den_q24 = smlawb(1 << 24, coefs_q24[0], lambda_q16);
    let gain_q16 = div32_varq(nom_q16, den_q24, 24);
    for c in &mut coefs_q24[..order] {
        *c = smulww(gain_q16, *c);
    }
    gain_q16
}

/// `limit_warped_coefs`: monic pseudo-warped coefficients, bandwidth-expanded until their
/// largest magnitude is within `limit_q24`.
fn limit_warped_coefs(coefs_q24: &mut [i32], lambda_q16: i32, limit_q24: i32, order: usize) {
    let mut gain_q16 = to_monic(coefs_q24, lambda_q16, order);
    let limit_q20 = limit_q24 >> 4;
    let mut ind = 0usize;
    for iter in 0..10 {
        let mut maxabs_q24 = -1;
        for (i, &c) in coefs_q24[..order].iter().enumerate() {
            let t = c.wrapping_abs();
            if t > maxabs_q24 {
                maxabs_q24 = t;
                ind = i;
            }
        }
        let maxabs_q20 = maxabs_q24 >> 4;
        if maxabs_q20 <= limit_q20 {
            return;
        }
        // back to true warped coefficients
        for i in 1..order {
            coefs_q24[i - 1] = smlawb(coefs_q24[i - 1], coefs_q24[i], lambda_q16);
        }
        gain_q16 = inverse32_varq(gain_q16, 32);
        for c in &mut coefs_q24[..order] {
            *c = smulww(gain_q16, *c);
        }
        let chirp_q16 = 64881
            - div32_varq(
                smulwb(maxabs_q20 - limit_q20, smlabb(819, 102, iter)),
                maxabs_q20.wrapping_mul(ind as i32 + 1),
                22,
            );
        bwexpander_32(coefs_q24, order, chirp_q16);
        gain_q16 = to_monic(coefs_q24, lambda_q16, order);
    }
    debug_assert!(false, "limit_warped_coefs did not converge");
}

/// `silk_noise_shape_analysis_FIX`. `pitch_res` is the pitch LPC residual of the frame,
/// `x` the signal from `la_shape` samples before the frame start (`x - la_shape` in C).
pub(crate) fn noise_shape_analysis(st: &mut EncState, ctrl: &mut EncCtrlFix, pitch_res: &[i16], x: &[i16]) {
    let ltp_corr_q15 = st.fix.as_ref().expect("fixed-point state").ltp_corr_q15;
    // gain control
    let mut snr_adj_db_q7 = st.snr_db_q7;
    ctrl.input_quality_q14 = (st.input_quality_bands_q15[0] + st.input_quality_bands_q15[1]) >> 2;
    ctrl.coding_quality_q14 = sigm_q15(rshift_round(snr_adj_db_q7 - 2560, 4)) >> 1;
    if !st.use_cbr {
        let mut b_q8 = 256 - st.speech_activity_q8;
        b_q8 = smulwb(b_q8 << 8, b_q8);
        snr_adj_db_q7 =
            smlawb(snr_adj_db_q7, smulbb(-8, b_q8), smulwb(16384 + ctrl.input_quality_q14, ctrl.coding_quality_q14));
    }
    if st.indices.signal_type == TYPE_VOICED {
        snr_adj_db_q7 = smlawb(snr_adj_db_q7, 512, ltp_corr_q15);
    } else {
        snr_adj_db_q7 =
            smlawb(snr_adj_db_q7, smlawb(3072, -104858, st.snr_db_q7), 16384 - ctrl.input_quality_q14);
    }

    // sparseness: quantiser offset
    if st.indices.signal_type == TYPE_VOICED {
        st.indices.quant_offset_type = 0;
    } else {
        let n_samples = st.fs_khz << 1;
        let n_segs = (5 * st.nb_subfr) / 2;
        let mut energy_variation_q7 = 0i32;
        let mut log_energy_prev_q7 = 0i32;
        for k in 0..n_segs {
            let (mut nrg, scale) = sum_sqr_shift(&pitch_res[k * n_samples..(k + 1) * n_samples]);
            nrg = nrg.wrapping_add((n_samples as i32) >> scale);
            let log_energy_q7 = lin2log(nrg);
            if k > 0 {
                energy_variation_q7 += (log_energy_q7 - log_energy_prev_q7).abs();
            }
            log_energy_prev_q7 = log_energy_q7;
        }
        st.indices.quant_offset_type = if energy_variation_q7 > 77 * (n_segs as i32 - 1) { 0 } else { 1 };
    }

    // bandwidth expansion: more for signals with a high prediction gain
    let strength_q16 = smulwb(ctrl.pred_gain_q16, 66);
    let bwexp_q16 = div32_varq(61604, smlaww(1 << 16, strength_q16, strength_q16), 16);
    let warping_q16 = if st.warping_q16 > 0 { smlawb(st.warping_q16, ctrl.coding_quality_q14, 2621) } else { 0 };

    // noise shaping AR coefficients and gains, per subframe
    let order = st.shaping_lpc_order;
    let win = st.shape_win_length;
    let flat_part = st.fs_khz * 3;
    let slope_part = (win - flat_part) >> 1;
    let mut x_windowed = [0i16; 15 * 16];
    let mut auto_corr = [0i32; MAX_SHAPE_LPC_ORDER + 1];
    let mut refl_coef_q16 = [0i32; MAX_SHAPE_LPC_ORDER];
    let mut ar_q24 = [0i32; MAX_SHAPE_LPC_ORDER];
    for k in 0..st.nb_subfr {
        let xp = &x[k * st.subfr_length..];
        apply_sine_window(&mut x_windowed, xp, 1, slope_part);
        let mut shift = slope_part;
        x_windowed[shift..shift + flat_part].copy_from_slice(&xp[shift..shift + flat_part]);
        shift += flat_part;
        apply_sine_window(&mut x_windowed[shift..], &xp[shift..], 2, slope_part);

        let scale = if st.warping_q16 > 0 {
            warped_autocorrelation(&mut auto_corr, &x_windowed[..win], warping_q16, order)
        } else {
            autocorr(&mut auto_corr, &x_windowed[..win], order + 1)
        };
        // white noise, as a fraction of the energy
        auto_corr[0] = auto_corr[0].wrapping_add(smulwb(auto_corr[0] >> 4, 31).max(1));
        let mut nrg = schur64(&mut refl_coef_q16, &auto_corr, order);
        k2a_q16(&mut ar_q24, &refl_coef_q16, order);

        let mut qnrg = -scale;
        if qnrg & 1 != 0 {
            qnrg -= 1;
            nrg >>= 1;
        }
        let tmp32 = sqrt_approx(nrg);
        qnrg >>= 1;
        ctrl.gains_q16[k] = lshift_sat32(tmp32, (16 - qnrg) as u32);

        if st.warping_q16 > 0 {
            let gain_mult_q16 = warped_gain(&ar_q24, warping_q16, order);
            let g = ctrl.gains_q16[k];
            ctrl.gains_q16[k] = if g < 16384 {
                smulww(g, gain_mult_q16)
            } else {
                let g = smulww(rshift_round(g, 1), gain_mult_q16);
                if g >= i32::MAX >> 1 {
                    i32::MAX
                } else {
                    g << 1
                }
            };
        }

        bwexpander_32(&mut ar_q24, order, bwexp_q16);

        let ar_q13 = &mut ctrl.ar_q13[k * MAX_SHAPE_LPC_ORDER..(k + 1) * MAX_SHAPE_LPC_ORDER];
        if st.warping_q16 > 0 {
            limit_warped_coefs(&mut ar_q24, warping_q16, 67_092_087, order);
            for i in 0..order {
                ar_q13[i] = sat16(rshift_round(ar_q24[i], 11)) as i16;
            }
        } else {
            lpc_fit(ar_q13, &mut ar_q24, 13, 24, order);
        }
    }

    // gain tweaking: increase gains during low speech activity, lower limit
    let gain_mult_q16 = log2lin(-smlawb(-2048, snr_adj_db_q7, 10486));
    let gain_add_q16 = log2lin(smlawb(2048, 256, 10486));
    for g in &mut ctrl.gains_q16[..st.nb_subfr] {
        *g = add_pos_sat32(smulww(*g, gain_mult_q16), gain_add_q16);
    }

    // low-frequency shaping and noise tilt
    let mut strength_q16 = 64 * smlawb(4096, 4096, st.input_quality_bands_q15[0] - 32768);
    strength_q16 = (strength_q16.wrapping_mul(st.speech_activity_q8)) >> 8;
    let tilt_q16 = if st.indices.signal_type == TYPE_VOICED {
        let fs_khz_inv = 3277 / st.fs_khz as i32;
        for k in 0..st.nb_subfr {
            let b_q14 = fs_khz_inv + 49152 / ctrl.pitch_l[k];
            ctrl.lf_shp_q14[k] = (16384 - b_q14 - smulwb(strength_q16, b_q14)).wrapping_shl(16);
            ctrl.lf_shp_q14[k] |= (b_q14 - 16384) as u16 as i32;
        }
        -16384 - smulwb(65536 - 16384, smulwb(5_872_026, st.speech_activity_q8))
    } else {
        let b_q14 = 21299 / st.fs_khz as i32;
        ctrl.lf_shp_q14[0] = (16384 - b_q14 - smulwb(strength_q16, smulwb(39322, b_q14))).wrapping_shl(16);
        ctrl.lf_shp_q14[0] |= (b_q14 - 16384) as u16 as i32;
        for k in 1..st.nb_subfr {
            ctrl.lf_shp_q14[k] = ctrl.lf_shp_q14[0];
        }
        -16384
    };

    // harmonic shaping
    let harm_shape_gain_q16 = if st.indices.signal_type == TYPE_VOICED {
        let h = smlawb(19661, 65536 - smulwb(262_144 - (ctrl.coding_quality_q14 << 4), ctrl.input_quality_q14), 13107);
        smulwb(h << 1, sqrt_approx(ltp_corr_q15 << 15))
    } else {
        0
    };

    // smooth over subframes
    let f = st.fix.as_mut().expect("fixed-point state");
    for k in 0..crate::silk::define::MAX_NB_SUBFR {
        f.harm_shape_gain_smth_q16 =
            smlawb(f.harm_shape_gain_smth_q16, harm_shape_gain_q16 - f.harm_shape_gain_smth_q16, 26214);
        f.tilt_smth_q16 = smlawb(f.tilt_smth_q16, tilt_q16 - f.tilt_smth_q16, 26214);
        ctrl.harm_shape_gain_q14[k] = rshift_round(f.harm_shape_gain_smth_q16, 2);
        ctrl.tilt_q14[k] = rshift_round(f.tilt_smth_q16, 2);
    }
}
