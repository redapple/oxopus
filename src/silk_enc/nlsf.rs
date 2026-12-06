//! NLSF quantisation: `process_NLSFs.c`, `NLSF_encode.c`, `NLSF_VQ.c`,
//! `NLSF_del_dec_quant.c`, `NLSF_VQ_weights_laroia.c` (all fixed point).

use super::pred::interpolate;
use super::sigproc::{lin2log, smlabb};
use super::state::EncState;
use crate::silk::{
    div32_varq, nlsf2a, nlsf_decode, nlsf_stabilize, nlsf_unpack, smlawb, smulbb, NlsfCb, MAX_LPC_ORDER,
};

const NLSF_W_Q: u32 = 2;
const MAX_AMP: i32 = 4;
const MAX_AMP_EXT: i32 = 10;
const LEVEL_ADJ_Q10: i32 = 102; // SILK_FIX_CONST(0.1, 10)
const DD_STATES_LOG2: u32 = 2;
const DD_STATES: usize = 1 << DD_STATES_LOG2;

#[inline]
fn add16(a: i32, b: i32) -> i16 {
    a.wrapping_add(b) as i16
}

/// `silk_NLSF_VQ_weights_laroia`.
pub(crate) fn vq_weights_laroia(w: &mut [i16], nlsf: &[i16], d: usize) {
    let num = 1i32 << (15 + NLSF_W_Q);
    let mut t1 = num / (nlsf[0] as i32).max(1);
    let mut t2 = num / (nlsf[1] as i32 - nlsf[0] as i32).max(1);
    w[0] = (t1 + t2).min(i16::MAX as i32) as i16;
    let mut k = 1;
    while k < d - 1 {
        t1 = num / (nlsf[k + 1] as i32 - nlsf[k] as i32).max(1);
        w[k] = (t1 + t2).min(i16::MAX as i32) as i16;
        t2 = num / (nlsf[k + 2] as i32 - nlsf[k + 1] as i32).max(1);
        w[k + 1] = (t1 + t2).min(i16::MAX as i32) as i16;
        k += 2;
    }
    t1 = num / ((1 << 15) - nlsf[d - 1] as i32).max(1);
    w[d - 1] = (t1 + t2).min(i16::MAX as i32) as i16;
}

/// `silk_NLSF_VQ`: weighted absolute prediction errors to every first-stage vector.
fn vq(err_q24: &mut [i32], in_q15: &[i16], cb: &NlsfCb) {
    let o = cb.order;
    for i in 0..cb.n_vectors {
        let cbv = &cb.cb1_nlsf_q8[i * o..];
        let w = &cb.cb1_wght_q9[i * o..];
        let mut sum = 0i32;
        let mut pred = 0i32;
        let mut m = o as isize - 2;
        while m >= 0 {
            let mu = m as usize;
            for mm in [mu + 1, mu] {
                let diff = in_q15[mm] as i32 - ((cbv[mm] as i32) << 7);
                let diffw = smulbb(diff, w[mm] as i32);
                sum = sum.wrapping_add((diffw - (pred >> 1)).abs());
                pred = diffw;
            }
            m -= 2;
        }
        err_q24[i] = sum;
    }
}

/// `silk_insertion_sort_increasing`: the `k` smallest of `a[..l]`, sorted, with indices.
pub(crate) fn insertion_sort_increasing(a: &mut [i32], idx: &mut [usize], l: usize, k: usize) {
    for (i, v) in idx.iter_mut().enumerate().take(k) {
        *v = i;
    }
    for i in 1..k {
        let value = a[i];
        let mut j = i as isize - 1;
        while j >= 0 && value < a[j as usize] {
            a[j as usize + 1] = a[j as usize];
            idx[j as usize + 1] = idx[j as usize];
            j -= 1;
        }
        a[(j + 1) as usize] = value;
        idx[(j + 1) as usize] = i;
    }
    for i in k..l {
        let value = a[i];
        if value < a[k - 1] {
            let mut j = k as isize - 2;
            while j >= 0 && value < a[j as usize] {
                a[j as usize + 1] = a[j as usize];
                idx[j as usize + 1] = idx[j as usize];
                j -= 1;
            }
            a[(j + 1) as usize] = value;
            idx[(j + 1) as usize] = i;
        }
    }
}

/// `silk_NLSF_del_dec_quant`: delayed-decision second-stage quantisation.
#[allow(clippy::too_many_arguments)]
fn del_dec_quant(
    indices: &mut [i8],
    x_q10: &[i16],
    w_q5: &[i16],
    pred_coef_q8: &[u8],
    ec_ix: &[i16],
    ec_rates_q5: &[u8],
    quant_step_size_q16: i32,
    inv_quant_step_size_q6: i16,
    mu_q20: i32,
    order: usize,
) -> i32 {
    let mut out0_tab = [0i32; 2 * MAX_AMP_EXT as usize];
    let mut out1_tab = [0i32; 2 * MAX_AMP_EXT as usize];
    for i in -MAX_AMP_EXT..MAX_AMP_EXT {
        let mut out0 = (i << 10) as i16;
        let mut out1 = add16(out0 as i32, 1024);
        if i > 0 {
            out0 = add16(out0 as i32, -LEVEL_ADJ_Q10);
            out1 = add16(out1 as i32, -LEVEL_ADJ_Q10);
        } else if i == 0 {
            out1 = add16(out1 as i32, -LEVEL_ADJ_Q10);
        } else if i == -1 {
            out0 = add16(out0 as i32, LEVEL_ADJ_Q10);
        } else {
            out0 = add16(out0 as i32, LEVEL_ADJ_Q10);
            out1 = add16(out1 as i32, LEVEL_ADJ_Q10);
        }
        out0_tab[(i + MAX_AMP_EXT) as usize] = smulbb(out0 as i32, quant_step_size_q16) >> 16;
        out1_tab[(i + MAX_AMP_EXT) as usize] = smulbb(out1 as i32, quant_step_size_q16) >> 16;
    }
    let mut n_states = 1usize;
    let mut ind = [[0i8; MAX_LPC_ORDER]; DD_STATES];
    let mut prev_out = [0i16; 2 * DD_STATES];
    let mut rd = [0i32; 2 * DD_STATES];
    let mut rd_min = [0i32; DD_STATES];
    let mut rd_max = [0i32; DD_STATES];
    let mut ind_sort = [0usize; DD_STATES];
    for i in (0..order).rev() {
        let rates = &ec_rates_q5[ec_ix[i] as usize..];
        let in_q10 = x_q10[i] as i32;
        for j in 0..n_states {
            let pred_q10 = smulbb(pred_coef_q8[i] as i32, prev_out[j] as i32) >> 8;
            let res_q10 = add16(in_q10, -pred_q10) as i32;
            let ind_tmp = (smulbb(inv_quant_step_size_q6 as i32, res_q10) >> 16).clamp(-MAX_AMP_EXT, MAX_AMP_EXT - 1);
            ind[j][i] = ind_tmp as i8;
            let out0 = add16(out0_tab[(ind_tmp + MAX_AMP_EXT) as usize], pred_q10);
            let out1 = add16(out1_tab[(ind_tmp + MAX_AMP_EXT) as usize], pred_q10);
            prev_out[j] = out0;
            prev_out[j + n_states] = out1;
            let (rate0, rate1);
            if ind_tmp + 1 >= MAX_AMP {
                if ind_tmp + 1 == MAX_AMP {
                    rate0 = rates[(ind_tmp + MAX_AMP) as usize] as i32;
                    rate1 = 280;
                } else {
                    rate0 = smlabb(280 - 43 * MAX_AMP, 43, ind_tmp);
                    rate1 = add16(rate0, 43) as i32;
                }
            } else if ind_tmp <= -MAX_AMP {
                if ind_tmp == -MAX_AMP {
                    rate0 = 280;
                    rate1 = rates[(ind_tmp + 1 + MAX_AMP) as usize] as i32;
                } else {
                    rate0 = smlabb(280 - 43 * MAX_AMP, -43, ind_tmp);
                    rate1 = add16(rate0, -43) as i32;
                }
            } else {
                rate0 = rates[(ind_tmp + MAX_AMP) as usize] as i32;
                rate1 = rates[(ind_tmp + 1 + MAX_AMP) as usize] as i32;
            }
            let rd_tmp = rd[j];
            let diff = add16(in_q10, -(out0 as i32)) as i32;
            rd[j] = smlabb(rd_tmp.wrapping_add(smulbb(diff, diff).wrapping_mul(w_q5[i] as i32)), mu_q20, rate0);
            let diff = add16(in_q10, -(out1 as i32)) as i32;
            rd[j + n_states] =
                smlabb(rd_tmp.wrapping_add(smulbb(diff, diff).wrapping_mul(w_q5[i] as i32)), mu_q20, rate1);
        }
        if n_states <= DD_STATES / 2 {
            for j in 0..n_states {
                ind[j + n_states][i] = ind[j][i].wrapping_add(1);
            }
            n_states <<= 1;
            for j in n_states..DD_STATES {
                ind[j][i] = ind[j - n_states][i];
            }
        } else {
            for j in 0..DD_STATES {
                if rd[j] > rd[j + DD_STATES] {
                    rd_max[j] = rd[j];
                    rd_min[j] = rd[j + DD_STATES];
                    rd[j] = rd_min[j];
                    rd[j + DD_STATES] = rd_max[j];
                    prev_out.swap(j, j + DD_STATES);
                    ind_sort[j] = j + DD_STATES;
                } else {
                    rd_min[j] = rd[j];
                    rd_max[j] = rd[j + DD_STATES];
                    ind_sort[j] = j;
                }
            }
            loop {
                let mut min_max = i32::MAX;
                let mut max_min = 0i32;
                let mut ind_min_max = 0;
                let mut ind_max_min = 0;
                for j in 0..DD_STATES {
                    if min_max > rd_max[j] {
                        min_max = rd_max[j];
                        ind_min_max = j;
                    }
                    if max_min < rd_min[j] {
                        max_min = rd_min[j];
                        ind_max_min = j;
                    }
                }
                if min_max >= max_min {
                    break;
                }
                ind_sort[ind_max_min] = ind_sort[ind_min_max] ^ DD_STATES;
                rd[ind_max_min] = rd[ind_min_max + DD_STATES];
                prev_out[ind_max_min] = prev_out[ind_min_max + DD_STATES];
                rd_min[ind_max_min] = 0;
                rd_max[ind_min_max] = i32::MAX;
                ind[ind_max_min] = ind[ind_min_max];
            }
            for j in 0..DD_STATES {
                ind[j][i] = ind[j][i].wrapping_add((ind_sort[j] >> DD_STATES_LOG2) as i8);
            }
        }
    }
    let mut ind_tmp = 0usize;
    let mut min_q25 = i32::MAX;
    for (j, &r) in rd.iter().enumerate() {
        if min_q25 > r {
            min_q25 = r;
            ind_tmp = j;
        }
    }
    indices[..order].copy_from_slice(&ind[ind_tmp & (DD_STATES - 1)][..order]);
    indices[0] = indices[0].wrapping_add((ind_tmp >> DD_STATES_LOG2) as i8);
    min_q25
}

/// `silk_NLSF_encode`: quantises `nlsf_q15` in place (to the decoded NLSFs)
/// and writes `indices[0..=order]`; returns the RD value.
pub(crate) fn nlsf_encode(
    indices: &mut [i8],
    nlsf_q15: &mut [i16; MAX_LPC_ORDER],
    cb: &NlsfCb,
    w_q2: &[i16],
    mu_q20: i32,
    n_survivors: usize,
    signal_type: i32,
) -> i32 {
    let o = cb.order;
    nlsf_stabilize(&mut nlsf_q15[..], cb.delta_min_q15, o);
    let mut err_q24 = [0i32; 32];
    vq(&mut err_q24, &nlsf_q15[..], cb);
    let mut temp1 = [0usize; 32];
    insertion_sort_increasing(&mut err_q24, &mut temp1, cb.n_vectors, n_survivors);
    let mut rd_q25 = [0i32; 32];
    let mut temp2 = [[0i8; MAX_LPC_ORDER]; 32];
    for s in 0..n_survivors {
        let ind1 = temp1[s];
        let cbv = &cb.cb1_nlsf_q8[ind1 * o..];
        let cbw = &cb.cb1_wght_q9[ind1 * o..];
        let mut res_q10 = [0i16; MAX_LPC_ORDER];
        let mut w_adj_q5 = [0i16; MAX_LPC_ORDER];
        for i in 0..o {
            let tmp = (cbv[i] as i32) << 7;
            let w9 = cbw[i] as i32;
            res_q10[i] = (smulbb(nlsf_q15[i] as i32 - tmp, w9) >> 14) as i16;
            w_adj_q5[i] = div32_varq(w_q2[i] as i32, smulbb(w9, w9), 21) as i16;
        }
        let mut ec_ix = [0i16; MAX_LPC_ORDER];
        let mut pred_q8 = [0u8; MAX_LPC_ORDER];
        nlsf_unpack(&mut ec_ix, &mut pred_q8, cb, ind1);
        rd_q25[s] = del_dec_quant(
            &mut temp2[s],
            &res_q10,
            &w_adj_q5,
            &pred_q8,
            &ec_ix,
            cb.ec_rates_q5,
            cb.quant_step_size_q16,
            cb.inv_quant_step_size_q6,
            mu_q20,
            o,
        );
        let icdf = &cb.cb1_icdf[(signal_type as usize >> 1) * cb.n_vectors..];
        let prob_q8 = if ind1 == 0 { 256 - icdf[0] as i32 } else { icdf[ind1 - 1] as i32 - icdf[ind1] as i32 };
        let bits_q7 = (8 << 7) - lin2log(prob_q8);
        rd_q25[s] = smlabb(rd_q25[s], bits_q7, mu_q20 >> 2);
    }
    let mut best = [0usize; 1];
    insertion_sort_increasing(&mut rd_q25, &mut best, n_survivors, 1);
    indices[0] = temp1[best[0]] as i8;
    indices[1..=o].copy_from_slice(&temp2[best[0]][..o]);
    nlsf_decode(nlsf_q15, indices, cb);
    rd_q25[0]
}

/// `silk_process_NLSFs`: quantises `nlsf_q15` (in place) and returns the
/// predictor for the first (interpolated) and second half of the frame.
pub(crate) fn process_nlsfs(
    st: &mut EncState,
    pred_coef_q12: &mut [[i16; MAX_LPC_ORDER]; 2],
    nlsf_q15: &mut [i16; MAX_LPC_ORDER],
    prev_nlsfq_q15: &[i16],
) {
    let order = st.predict_lpc_order;
    let mut mu_q20 = smlawb(3146, -268434, st.speech_activity_q8);
    if st.nb_subfr == 2 {
        mu_q20 += mu_q20 >> 1;
    }
    let mut w = [0i16; MAX_LPC_ORDER];
    vq_weights_laroia(&mut w, &nlsf_q15[..], order);
    let interp = st.indices.nlsf_interp_coef_q2 as i32;
    let do_interp = st.use_interpolated_nlsfs && interp < 4;
    let mut nlsf0 = [0i16; MAX_LPC_ORDER];
    if do_interp {
        interpolate(&mut nlsf0, prev_nlsfq_q15, &nlsf_q15[..], interp, order);
        let mut w0 = [0i16; MAX_LPC_ORDER];
        vq_weights_laroia(&mut w0, &nlsf0, order);
        let i_sqr_q15 = smulbb(interp, interp) << 11;
        for i in 0..order {
            w[i] = add16(w[i] as i32 >> 1, smulbb(w0[i] as i32, i_sqr_q15) >> 16);
        }
    }
    let cb = crate::silk::nlsf_cb(st.fs_khz);
    let signal_type = st.indices.signal_type as i32;
    let survivors = st.nlsf_msvq_survivors;
    nlsf_encode(&mut st.indices.nlsf, nlsf_q15, cb, &w, mu_q20, survivors, signal_type);
    nlsf2a(&mut pred_coef_q12[1], &nlsf_q15[..], order);
    if do_interp {
        interpolate(&mut nlsf0, prev_nlsfq_q15, &nlsf_q15[..], interp, order);
        nlsf2a(&mut pred_coef_q12[0], &nlsf0, order);
    } else {
        let (a, b) = pred_coef_q12.split_at_mut(1);
        a[0][..order].copy_from_slice(&b[0][..order]);
    }
}
