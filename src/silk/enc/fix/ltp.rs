//! Long-term prediction and the prediction coefficients of the fixed-point build:
//! `silk/fixed/{find_LTP,corrMatrix,LTP_analysis_filter,LTP_scale_ctrl,residual_energy,
//! find_pred_coefs}_FIX.c` and `silk_scale_copy_vector16`. (`regularize_correlations_FIX.c`
//! and `residual_energy16_FIX.c` are not called by libopus 1.6.1's fixed encoder.)

use super::lpc::find_lpc;
use super::EncCtrlFix;
use crate::silk::decoder::lpc_analysis_filter;
use crate::silk::define::{MAX_LPC_ORDER, MAX_NB_SUBFR};
use crate::silk::enc::ltp::{quant_ltp_gains_q17, LTP_ORDER};
use crate::silk::enc::nlsf::process_nlsfs;
use crate::silk::enc::state::EncState;
use crate::silk::enc::stereo::sum_sqr_shift;
use crate::silk::fixed::{clz32, div32_varq, log2lin, rshift_round, sat16, smlawb, smmul, smulbb, smulwb, smulww};
use crate::silk::tables::LTPSCALES_TABLE_Q14;

use super::sigproc::inner_prod_aligned;

/// `SILK_FIX_CONST( LTP_CORR_INV_MAX, 16 )`.
const LTP_CORR_INV_MAX_Q16: i32 = 1966;

/// `silk_corrVector_FIX`: `xt[lag] = X[:, lag]' * t` for `lag < order`, where column `lag`
/// of X starts at `x[order - 1 - lag]`.
pub(crate) fn corr_vector(x: &[i16], t: &[i16], l: usize, order: usize, xt: &mut [i32], rshifts: i32) {
    for lag in 0..order {
        let p1 = &x[order - 1 - lag..];
        xt[lag] = if rshifts > 0 {
            let mut s = 0i32;
            for i in 0..l {
                s = s.wrapping_add(smulbb(p1[i] as i32, t[i] as i32) >> rshifts);
            }
            s
        } else {
            inner_prod_aligned(p1, t, l)
        };
    }
}

/// `silk_corrMatrix_FIX`: `X' * X` (`order` x `order`) for the `l + order - 1` samples `x`;
/// returns `(nrg, rshifts)`.
pub(crate) fn corr_matrix(x: &[i16], l: usize, order: usize, xx: &mut [i32]) -> (i32, i32) {
    let (nrg, rshifts) = sum_sqr_shift(&x[..l + order - 1]);
    let mut energy = nrg;
    for &v in &x[..order - 1] {
        energy = energy.wrapping_sub(smulbb(v as i32, v as i32) >> rshifts);
    }
    xx[0] = energy;
    // ptr1 = x[order - 1..]; ptr1[-j] = x[order - 1 - j]
    let p1 = order - 1;
    for j in 1..order {
        let a = x[p1 + l - j] as i32;
        energy = energy.wrapping_sub(smulbb(a, a) >> rshifts);
        let b = x[p1 - j] as i32;
        energy = energy.wrapping_add(smulbb(b, b) >> rshifts);
        xx[j * order + j] = energy;
    }
    let mut p2 = order - 2;
    for lag in 1..order {
        let mut energy = if rshifts > 0 {
            let mut e = 0i32;
            for i in 0..l {
                e = e.wrapping_add(smulbb(x[p1 + i] as i32, x[p2 + i] as i32) >> rshifts);
            }
            e
        } else {
            inner_prod_aligned(&x[p1..], &x[p2..], l)
        };
        xx[lag * order] = energy;
        xx[lag] = energy;
        for j in 1..order - lag {
            if rshifts > 0 {
                energy = energy.wrapping_sub(smulbb(x[p1 + l - j] as i32, x[p2 + l - j] as i32) >> rshifts);
                energy = energy.wrapping_add(smulbb(x[p1 - j] as i32, x[p2 - j] as i32) >> rshifts);
            } else {
                energy = energy.wrapping_sub(smulbb(x[p1 + l - j] as i32, x[p2 + l - j] as i32));
                energy = energy.wrapping_add(smulbb(x[p1 - j] as i32, x[p2 - j] as i32));
            }
            xx[(lag + j) * order + j] = energy;
            xx[j * order + lag + j] = energy;
        }
        p2 = p2.wrapping_sub(1);
    }
    (nrg, rshifts)
}

/// `silk_find_LTP_FIX`: per subframe, the LTP correlation matrix and vector (Q17) of the
/// residual `r` from `r_off` (at least `max(lag) + 2` samples of history before it).
pub(crate) fn find_ltp(
    xx_q17: &mut [i32],
    xv_q17: &mut [i32],
    r: &[i16],
    r_off: usize,
    lag: &[i32; MAX_NB_SUBFR],
    subfr_length: usize,
    nb_subfr: usize,
) {
    let mut rp = r_off;
    for k in 0..nb_subfr {
        let lp = rp - (lag[k] as usize + LTP_ORDER / 2);
        let (mut xx, xx_shifts) = sum_sqr_shift(&r[rp..rp + subfr_length + LTP_ORDER]);
        let xxm = &mut xx_q17[k * LTP_ORDER * LTP_ORDER..(k + 1) * LTP_ORDER * LTP_ORDER];
        let (mut nrg, xx_m_shifts) = corr_matrix(&r[lp..], subfr_length, LTP_ORDER, xxm);
        let extra_shifts = xx_shifts - xx_m_shifts;
        let xv_shifts = if extra_shifts > 0 {
            for v in xxm.iter_mut() {
                *v >>= extra_shifts;
            }
            nrg >>= extra_shifts;
            xx_shifts
        } else if extra_shifts < 0 {
            xx >>= -extra_shifts;
            xx_m_shifts
        } else {
            xx_shifts
        };
        let xvv = &mut xv_q17[k * LTP_ORDER..(k + 1) * LTP_ORDER];
        corr_vector(&r[lp..], &r[rp..], subfr_length, LTP_ORDER, xvv, xv_shifts);
        let temp = smlawb(1, nrg, LTP_CORR_INV_MAX_Q16).max(xx);
        for v in xxm.iter_mut() {
            *v = (((*v as i64) << 17) / temp as i64) as i32;
        }
        for v in xvv.iter_mut() {
            *v = (((*v as i64) << 17) / temp as i64) as i32;
        }
        rp += subfr_length;
    }
}

/// `silk_LTP_analysis_filter_FIX`: LTP residual of `x` from `x_off`, scaled by the inverse
/// gains, in `nb_subfr` blocks of `subfr_length + pre_length`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ltp_analysis_filter(
    ltp_res: &mut [i16],
    x: &[i16],
    x_off: usize,
    ltp_coef_q14: &[i16],
    pitch_l: &[i32; MAX_NB_SUBFR],
    inv_gains_q16: &[i32; MAX_NB_SUBFR],
    subfr_length: usize,
    nb_subfr: usize,
    pre_length: usize,
) {
    let mut xp = x_off;
    let mut op = 0;
    for k in 0..nb_subfr {
        let b = &ltp_coef_q14[k * LTP_ORDER..(k + 1) * LTP_ORDER];
        let mut lagp = xp - pitch_l[k] as usize;
        for i in 0..subfr_length + pre_length {
            let mut est = smulbb(x[lagp + 2] as i32, b[0] as i32);
            est = est.wrapping_add(smulbb(x[lagp + 1] as i32, b[1] as i32));
            est = est.wrapping_add(smulbb(x[lagp] as i32, b[2] as i32));
            est = est.wrapping_add(smulbb(x[lagp - 1] as i32, b[3] as i32));
            est = est.wrapping_add(smulbb(x[lagp - 2] as i32, b[4] as i32));
            est = rshift_round(est, 14);
            let r = sat16(x[xp + i] as i32 - est);
            ltp_res[op + i] = smulwb(inv_gains_q16[k], r) as i16;
            lagp += 1;
        }
        op += subfr_length + pre_length;
        xp += subfr_length;
    }
}

/// `silk_LTP_scale_ctrl_FIX`.
pub(crate) fn ltp_scale_ctrl(st: &mut EncState, ctrl: &mut EncCtrlFix, cond_coding: i32) {
    if cond_coding == 0 {
        let mut round_loss = st.packet_loss_perc * st.n_frames_per_packet as i32;
        if st.lbrr_flag != 0 {
            round_loss = 2 + smulbb(round_loss, round_loss) / 100;
        }
        let g = smulbb(ctrl.ltp_red_cod_gain_q7, round_loss);
        let mut idx = (g > log2lin(128 * 7 + 2900 - st.snr_db_q7)) as i8;
        idx += (g > log2lin(128 * 7 + 3900 - st.snr_db_q7)) as i8;
        st.indices.ltp_scale_index = idx;
    } else {
        st.indices.ltp_scale_index = 0;
    }
    ctrl.ltp_scale_q14 = LTPSCALES_TABLE_Q14[st.indices.ltp_scale_index as usize] as i32;
}

/// `silk_residual_energy_FIX`: per subframe, the energy of the LPC residual of `x` (blocks of
/// `order + subfr_length`, coefficients per frame half) scaled by the squared gains, and its Q.
#[allow(clippy::too_many_arguments)]
pub(crate) fn residual_energy(
    nrgs: &mut [i32; MAX_NB_SUBFR],
    nrgs_q: &mut [i32; MAX_NB_SUBFR],
    x: &[i16],
    a_q12: &[[i16; MAX_LPC_ORDER]; 2],
    gains: &[i32; MAX_NB_SUBFR],
    subfr_length: usize,
    nb_subfr: usize,
    order: usize,
) {
    let offset = order + subfr_length;
    let half = MAX_NB_SUBFR >> 1;
    let mut lpc_res = [0i16; (MAX_NB_SUBFR >> 1) * (MAX_LPC_ORDER + 80)];
    let mut xp = 0;
    for i in 0..nb_subfr >> 1 {
        lpc_analysis_filter(&mut lpc_res, &x[xp..], &a_q12[i], half * offset, order);
        let mut rp = order;
        for j in 0..half {
            let (nrg, rshift) = sum_sqr_shift(&lpc_res[rp..rp + subfr_length]);
            nrgs[i * half + j] = nrg;
            nrgs_q[i * half + j] = -rshift;
            rp += offset;
        }
        xp += half * offset;
    }
    for i in 0..nb_subfr {
        let lz1 = clz32(nrgs[i]) - 1;
        let lz2 = clz32(gains[i]) - 1;
        let mut tmp32 = gains[i].wrapping_shl(lz2 as u32);
        tmp32 = smmul(tmp32, tmp32);
        nrgs[i] = smmul(tmp32, nrgs[i].wrapping_shl(lz1 as u32));
        nrgs_q[i] += lz1 + 2 * lz2 - 32 - 32;
    }
}

/// `silk_find_pred_coefs_FIX`. `res_pitch[rp_off..]` and `x[x_off..]` are the frame, with
/// their history before.
pub(crate) fn find_pred_coefs(
    st: &mut EncState,
    ctrl: &mut EncCtrlFix,
    res_pitch: &[i16],
    rp_off: usize,
    x: &[i16],
    x_off: usize,
    cond_coding: i32,
) {
    let nb = st.nb_subfr;
    let sub = st.subfr_length;
    let order = st.predict_lpc_order;
    // weighting for weighted least squares
    let mut min_gain_q16 = i32::MAX >> 6;
    for &g in &ctrl.gains_q16[..nb] {
        min_gain_q16 = min_gain_q16.min(g);
    }
    let mut inv_gains_q16 = [0i32; MAX_NB_SUBFR];
    let mut local_gains = [0i32; MAX_NB_SUBFR];
    for i in 0..nb {
        // invert and normalise the gains; the maximum fits in int16
        inv_gains_q16[i] = div32_varq(min_gain_q16, ctrl.gains_q16[i], 16 - 2).max(100);
        local_gains[i] = (1i32 << 16) / inv_gains_q16[i];
    }
    let mut lpc_in_pre = [0i16; MAX_NB_SUBFR * MAX_LPC_ORDER + 320];
    if st.indices.signal_type == 2 {
        let mut xx_q17 = [0i32; MAX_NB_SUBFR * LTP_ORDER * LTP_ORDER];
        let mut xv_q17 = [0i32; MAX_NB_SUBFR * LTP_ORDER];
        find_ltp(&mut xx_q17, &mut xv_q17, res_pitch, rp_off, &ctrl.pitch_l, sub, nb);
        ctrl.ltp_red_cod_gain_q7 = quant_ltp_gains_q17(
            &mut ctrl.ltp_coef_q14,
            &mut st.indices.ltp_index,
            &mut st.indices.per_index,
            &mut st.sum_log_gain_q7,
            &xx_q17,
            &xv_q17,
            sub,
            nb,
        );
        ltp_scale_ctrl(st, ctrl, cond_coding);
        ltp_analysis_filter(
            &mut lpc_in_pre,
            x,
            x_off - order,
            &ctrl.ltp_coef_q14,
            &ctrl.pitch_l,
            &inv_gains_q16,
            sub,
            nb,
            order,
        );
    } else {
        // signal with prepended subframes, scaled by the inverse gains (silk_scale_copy_vector16)
        let mut xp = x_off - order;
        let mut op = 0;
        for &g in &inv_gains_q16[..nb] {
            for i in 0..sub + order {
                lpc_in_pre[op + i] = smulwb(g, x[xp + i] as i32) as i16;
            }
            op += sub + order;
            xp += sub;
        }
        ctrl.ltp_coef_q14[..nb * LTP_ORDER].fill(0);
        ctrl.ltp_red_cod_gain_q7 = 0;
        st.sum_log_gain_q7 = 0;
        ctrl.ltp_scale_q14 = 0;
    }
    // limit on the total predictive coding gain
    let min_inv_gain_q30 = if st.first_frame_after_reset {
        10_737_418 // SILK_FIX_CONST( 1.0f / MAX_PREDICTION_POWER_GAIN_AFTER_RESET, 30 )
    } else {
        let m = log2lin(smlawb(16 << 7, ctrl.ltp_red_cod_gain_q7, 21845));
        div32_varq(m, smulww(10000, smlawb(65536, 196_608, ctrl.coding_quality_q14)), 14)
    };
    let mut nlsf = [0i16; MAX_LPC_ORDER];
    find_lpc(st, &mut nlsf, &lpc_in_pre, min_inv_gain_q30);
    let prev = st.prev_nlsfq_q15;
    process_nlsfs(st, &mut ctrl.pred_coef_q12, &mut nlsf, &prev);
    residual_energy(
        &mut ctrl.res_nrg,
        &mut ctrl.res_nrg_q,
        &lpc_in_pre,
        &ctrl.pred_coef_q12,
        &local_gains,
        sub,
        nb,
        order,
    );
    st.prev_nlsfq_q15 = nlsf;
}

/// Residual energies of the frame before its scaling by the inverse gains, for the gain
/// correction of fast mode (`gains::process_gains`): the same LTP and LPC filters as
/// `find_pred_coefs`, with unit gains. Returns `(energies, Q)`.
pub(crate) fn res_nrg_unscaled(
    st: &EncState,
    ctrl: &EncCtrlFix,
    x: &[i16],
    x_off: usize,
) -> ([i32; MAX_NB_SUBFR], [i32; MAX_NB_SUBFR]) {
    let nb = st.nb_subfr;
    let sub = st.subfr_length;
    let order = st.predict_lpc_order;
    let mut x_pre = [0i16; MAX_NB_SUBFR * MAX_LPC_ORDER + 320];
    if st.indices.signal_type == 2 {
        // an inverse gain of 1.0 (Q16) leaves the LTP residual as it is
        ltp_analysis_filter(&mut x_pre, x, x_off - order, &ctrl.ltp_coef_q14, &ctrl.pitch_l, &[1 << 16; MAX_NB_SUBFR], sub, nb, order);
    } else {
        let n = sub + order;
        for i in 0..nb {
            let s = x_off - order + i * sub;
            x_pre[i * n..(i + 1) * n].copy_from_slice(&x[s..s + n]);
        }
    }
    let (mut nrg, mut q) = ([0i32; MAX_NB_SUBFR], [0i32; MAX_NB_SUBFR]);
    // gains of 1 (Q0) leave the energies unscaled
    residual_energy(&mut nrg, &mut q, &x_pre, &ctrl.pred_coef_q12, &[1; MAX_NB_SUBFR], sub, nb, order);
    (nrg, q)
}
