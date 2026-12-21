//! Long-term prediction analysis and quantisation: `float/find_LTP_FLP.c`,
//! `float/corrMatrix_FLP.c`, `quant_LTP_gains.c`, `VQ_WMat_EC.c`,
//! `float/LTP_scale_ctrl_FLP.c`, `float/LTP_analysis_filter_FLP.c`.

use super::flp;
use super::sigproc::{add_pos_sat32, lin2log};
use super::state::{EncCtrl, EncState};
use crate::silk::define::{MAX_NB_SUBFR};
use crate::silk::fixed::{log2lin, smlawb, smulbb};
use crate::silk::tables::*;

pub(crate) const LTP_ORDER: usize = 5;
const LTP_CORR_INV_MAX: f32 = 0.03;

/// `silk_corrVector_FLP`: `xt[lag] = X[:,lag]' * t`, X built from `x` (length `l + order - 1`).
fn corr_vector(x: &[f32], t: &[f32], l: usize, order: usize, xt: &mut [f32]) {
    for lag in 0..order {
        xt[lag] = flp::inner_product(&x[order - 1 - lag..], t, l) as f32;
    }
}

/// `silk_corrMatrix_FLP`: `X' * X` (order x order).
fn corr_matrix(x: &[f32], l: usize, order: usize, xx: &mut [f32]) {
    if crate::arch::stock_x86::silk_fused() {
        corr_matrix_f::<true>(x, l, order, xx)
    } else {
        corr_matrix_f::<false>(x, l, order, xx)
    }
}

/// `corr_matrix` with stock arm64 mode (`F`) chosen once per call, so exact mode runs the plain loops.
fn corr_matrix_f<const F: bool>(x: &[f32], l: usize, order: usize, xx: &mut [f32]) {
    let p1 = order - 1; // ptr1 = &x[order - 1]
    let fma = F; // stock arm64: clang fuses `a*b - c*d` into fma(a, b, -(c*d))
    let mut energy = flp::energy(&x[p1..], l);
    xx[0] = energy as f32;
    for j in 1..order {
        energy += crate::arch::mathops::madd(x[p1 - j], x[p1 - j], -(x[p1 + l - j] * x[p1 + l - j]), fma) as f64;
        xx[j * order + j] = energy as f32;
    }
    for lag in 1..order {
        let p2 = order - 1 - lag;
        energy = flp::inner_product(&x[p1..], &x[p2..], l);
        xx[lag * order] = energy as f32;
        xx[lag] = energy as f32;
        for j in 1..order - lag {
            energy += crate::arch::mathops::madd(x[p1 - j], x[p2 - j], -(x[p1 + l - j] * x[p2 + l - j]), fma) as f64;
            xx[(lag + j) * order + j] = energy as f32;
            xx[j * order + lag + j] = energy as f32;
        }
    }
}

fn scale_vector(v: &mut [f32], g: f32) {
    for x in v {
        *x *= g;
    }
}

/// `silk_find_LTP_FLP`: per-subframe normalised correlation matrices/vectors
/// of the pitch residual `r[r_off..]` (history before `r_off`).
pub(crate) fn find_ltp(
    xx: &mut [f32],
    x_x: &mut [f32],
    r: &[f32],
    r_off: usize,
    lag: &[i32],
    subfr_length: usize,
    nb_subfr: usize,
) {
    let mut rp = r_off;
    for k in 0..nb_subfr {
        let lp = rp - (lag[k] as usize + LTP_ORDER / 2);
        let xxk = &mut xx[k * LTP_ORDER * LTP_ORDER..(k + 1) * LTP_ORDER * LTP_ORDER];
        let xvk = &mut x_x[k * LTP_ORDER..(k + 1) * LTP_ORDER];
        corr_matrix(&r[lp..], subfr_length, LTP_ORDER, xxk);
        corr_vector(&r[lp..], &r[rp..], subfr_length, LTP_ORDER, xvk);
        let e = flp::energy(&r[rp..], subfr_length + LTP_ORDER) as f32;
        let m = crate::arch::mathops::madd(LTP_CORR_INV_MAX * 0.5f32, xxk[0] + xxk[24], 1.0f32, crate::arch::stock_x86::silk_fused());
        let temp = 1.0f32 / if e > m { e } else { m };
        scale_vector(xxk, temp);
        scale_vector(xvk, temp);
        rp += subfr_length;
    }
}

/// `silk_VQ_WMat_EC_c`: returns (index, res_nrg_Q15, rate_dist_Q8, gain_Q7).
#[allow(clippy::too_many_arguments)]
fn vq_wmat_ec(
    xx: &[i32],
    x_x: &[i32],
    cb_q7: &[i8],
    cb_gain_q7: &[u8],
    cl_q5: &[u8],
    subfr_len: i32,
    max_gain_q7: i32,
    l: usize,
) -> (i8, i32, i32, i32) {
    let neg: [i32; 5] = core::array::from_fn(|i| x_x[i].wrapping_shl(7).wrapping_neg());
    let mut rate_dist = i32::MAX;
    let mut res_nrg = i32::MAX;
    let mut ind = 0i8;
    let mut gain_q7 = 0;
    let mla = |a: i32, b: i32, c: i8| a.wrapping_add(b.wrapping_mul(c as i32));
    for k in 0..l {
        let c = &cb_q7[k * LTP_ORDER..k * LTP_ORDER + LTP_ORDER];
        let gain_tmp = cb_gain_q7[k] as i32;
        let mut sum1 = 32801i32; // SILK_FIX_CONST(1.001, 15)
        let penalty = (gain_tmp - max_gain_q7).max(0).wrapping_shl(11);
        let mut s2 = mla(neg[0], xx[1], c[1]);
        s2 = mla(s2, xx[2], c[2]);
        s2 = mla(s2, xx[3], c[3]);
        s2 = mla(s2, xx[4], c[4]);
        s2 = s2.wrapping_shl(1);
        s2 = mla(s2, xx[0], c[0]);
        sum1 = smlawb(sum1, s2, c[0] as i32);
        s2 = mla(neg[1], xx[7], c[2]);
        s2 = mla(s2, xx[8], c[3]);
        s2 = mla(s2, xx[9], c[4]);
        s2 = s2.wrapping_shl(1);
        s2 = mla(s2, xx[6], c[1]);
        sum1 = smlawb(sum1, s2, c[1] as i32);
        s2 = mla(neg[2], xx[13], c[3]);
        s2 = mla(s2, xx[14], c[4]);
        s2 = s2.wrapping_shl(1);
        s2 = mla(s2, xx[12], c[2]);
        sum1 = smlawb(sum1, s2, c[2] as i32);
        s2 = mla(neg[3], xx[19], c[4]);
        s2 = s2.wrapping_shl(1);
        s2 = mla(s2, xx[18], c[3]);
        sum1 = smlawb(sum1, s2, c[3] as i32);
        s2 = neg[4].wrapping_shl(1);
        s2 = mla(s2, xx[24], c[4]);
        sum1 = smlawb(sum1, s2, c[4] as i32);
        if sum1 >= 0 {
            let bits_res = smulbb(subfr_len, lin2log(sum1.wrapping_add(penalty)) - (15 << 7));
            let bits_tot = bits_res.wrapping_add((cl_q5[k] as i32) << 2);
            if bits_tot <= rate_dist {
                rate_dist = bits_tot;
                res_nrg = sum1.wrapping_add(penalty);
                ind = k as i8;
                gain_q7 = gain_tmp;
            }
        }
    }
    (ind, res_nrg, rate_dist, gain_q7)
}

fn ltp_tables(k: usize) -> (&'static [i8], &'static [u8], &'static [u8]) {
    match k {
        0 => (&LTP_VQ_Q7_0, &LTP_VQ_GAIN_Q7_0, &LTP_GAIN_BITS_Q5_0),
        1 => (&LTP_VQ_Q7_1, &LTP_VQ_GAIN_Q7_1, &LTP_GAIN_BITS_Q5_1),
        _ => (&LTP_VQ_Q7_2, &LTP_VQ_GAIN_Q7_2, &LTP_GAIN_BITS_Q5_2),
    }
}

/// `silk_quant_LTP_gains_FLP` (+ `silk_quant_LTP_gains`): returns the LTP prediction gain in dB.
#[allow(clippy::too_many_arguments)]
pub(crate) fn quant_ltp_gains(
    b: &mut [f32],
    cbk_index: &mut [i8; MAX_NB_SUBFR],
    periodicity_index: &mut i8,
    sum_log_gain_q7: &mut i32,
    xx: &[f32],
    x_x: &[f32],
    subfr_len: usize,
    nb_subfr: usize,
) -> f32 {
    let mut xx_q17 = [0i32; MAX_NB_SUBFR * LTP_ORDER * LTP_ORDER];
    let mut xv_q17 = [0i32; MAX_NB_SUBFR * LTP_ORDER];
    for i in 0..nb_subfr * LTP_ORDER * LTP_ORDER {
        xx_q17[i] = flp::float2int(xx[i] * 131072.0f32);
    }
    for i in 0..nb_subfr * LTP_ORDER {
        xv_q17[i] = flp::float2int(x_x[i] * 131072.0f32);
    }
    let mut b_q14 = [0i16; MAX_NB_SUBFR * LTP_ORDER];
    let pred_gain_db_q7 =
        quant_ltp_gains_q17(&mut b_q14, cbk_index, periodicity_index, sum_log_gain_q7, &xx_q17, &xv_q17, subfr_len, nb_subfr);
    for (d, &q) in b.iter_mut().zip(&b_q14[..nb_subfr * LTP_ORDER]) {
        *d = q as f32 * (1.0f32 / 16384.0);
    }
    pred_gain_db_q7 as f32 * (1.0f32 / 128.0)
}

/// `silk_quant_LTP_gains`: the integer core shared by both builds (the fixed-point one calls
/// it directly). Returns `LTPredCodGain_Q7`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn quant_ltp_gains_q17(
    b_q14: &mut [i16],
    cbk_index: &mut [i8; MAX_NB_SUBFR],
    periodicity_index: &mut i8,
    sum_log_gain_q7: &mut i32,
    xx_q17: &[i32],
    xv_q17: &[i32],
    subfr_len: usize,
    nb_subfr: usize,
) -> i32 {
    let mut min_rate_dist = i32::MAX;
    let mut best_sum_log_gain = 0;
    let mut res_nrg_last = 0i32;
    let mut temp_idx = [0i8; MAX_NB_SUBFR];
    for k in 0..3 {
        let gain_safety = 51; // SILK_FIX_CONST(0.4, 7)
        let (cbk, cbk_gain, cl) = ltp_tables(k);
        let mut res_nrg = 0i32;
        let mut rate_dist = 0i32;
        let mut slg = *sum_log_gain_q7;
        for j in 0..nb_subfr {
            let max_gain_q7 = log2lin((5333 - slg) + 896) - gain_safety;
            let (ind, rn, rd, g) = vq_wmat_ec(
                &xx_q17[j * 25..],
                &xv_q17[j * 5..],
                cbk,
                cbk_gain,
                cl,
                subfr_len as i32,
                max_gain_q7,
                cbk_gain.len(),
            );
            temp_idx[j] = ind;
            res_nrg = add_pos_sat32(res_nrg, rn);
            rate_dist = add_pos_sat32(rate_dist, rd);
            slg = (slg + lin2log(gain_safety + g) - 896).max(0);
        }
        if rate_dist <= min_rate_dist {
            min_rate_dist = rate_dist;
            *periodicity_index = k as i8;
            cbk_index[..nb_subfr].copy_from_slice(&temp_idx[..nb_subfr]);
            best_sum_log_gain = slg;
        }
        // libopus reads res_nrg_Q15 after the loop: the last codebook's value
        res_nrg_last = res_nrg;
    }
    let (cbk, _, _) = ltp_tables(*periodicity_index as usize);
    for j in 0..nb_subfr {
        for k in 0..LTP_ORDER {
            b_q14[j * LTP_ORDER + k] = ((cbk[cbk_index[j] as usize * LTP_ORDER + k] as i32) << 7) as i16;
        }
    }
    let res = if nb_subfr == 2 { res_nrg_last >> 1 } else { res_nrg_last >> 2 };
    *sum_log_gain_q7 = best_sum_log_gain;
    smulbb(-3, lin2log(res) - (15 << 7))
}

/// `silk_LTP_scale_ctrl_FLP`.
pub(crate) fn ltp_scale_ctrl(st: &mut EncState, ctrl: &mut EncCtrl, cond_coding: i32) {
    if cond_coding == 0 {
        let mut round_loss = st.packet_loss_perc * st.n_frames_per_packet as i32;
        if st.lbrr_flag != 0 {
            round_loss = 2 + smulbb(round_loss, round_loss) / 100;
        }
        // silk_SMULBB on the float gain: (opus_int16) truncation
        let g = smulbb(ctrl.ltp_red_cod_gain as i32, round_loss);
        let mut idx = (g > log2lin(2900 - st.snr_db_q7)) as i8;
        idx += (g > log2lin(3900 - st.snr_db_q7)) as i8;
        st.indices.ltp_scale_index = idx;
    } else {
        st.indices.ltp_scale_index = 0;
    }
    ctrl.ltp_scale = LTPSCALES_TABLE_Q14[st.indices.ltp_scale_index as usize] as f32 / 16384.0f32;
}

/// `silk_LTP_analysis_filter_FLP`: `x[x_off..]` with history before; output
/// `nb_subfr` blocks of `subfr_length + pre_length`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ltp_analysis_filter(
    res: &mut [f32],
    x: &[f32],
    x_off: usize,
    b: &[f32],
    pitch_l: &[i32],
    inv_gains: &[f32],
    subfr_length: usize,
    nb_subfr: usize,
    pre_length: usize,
) {
    if crate::arch::stock_x86::silk_fused() {
        ltp_analysis_filter_f::<true>(res, x, x_off, b, pitch_l, inv_gains, subfr_length, nb_subfr, pre_length)
    } else {
        ltp_analysis_filter_f::<false>(res, x, x_off, b, pitch_l, inv_gains, subfr_length, nb_subfr, pre_length)
    }
}

/// `ltp_analysis_filter` with stock arm64 mode (`F`) chosen once per call, so exact mode runs the plain loops.
#[allow(clippy::too_many_arguments)]
fn ltp_analysis_filter_f<const F: bool>(
    res: &mut [f32],
    x: &[f32],
    x_off: usize,
    b: &[f32],
    pitch_l: &[i32],
    inv_gains: &[f32],
    subfr_length: usize,
    nb_subfr: usize,
    pre_length: usize,
) {
    let fma = F;
    let mut xp = x_off;
    let mut rp = 0;
    for k in 0..nb_subfr {
        let lag = xp - pitch_l[k] as usize;
        let bt = &b[k * LTP_ORDER..k * LTP_ORDER + LTP_ORDER];
        let ig = inv_gains[k];
        for i in 0..subfr_length + pre_length {
            let mut v = x[xp + i];
            for j in 0..LTP_ORDER {
                v = crate::arch::mathops::madd(-bt[j], x[lag + i + LTP_ORDER / 2 - j], v, fma);
            }
            res[rp + i] = v * ig;
        }
        rp += subfr_length + pre_length;
        xp += subfr_length;
    }
}
