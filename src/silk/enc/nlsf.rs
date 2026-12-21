//! NLSF quantisation: `process_NLSFs.c`, `NLSF_encode.c`, `NLSF_VQ.c`,
//! `NLSF_del_dec_quant.c`, `NLSF_VQ_weights_laroia.c` (all fixed point).

use super::pred::interpolate;
use super::sigproc::{lin2log, smlabb};
use super::state::EncState;
use crate::silk::codebooks::{NlsfCb};
use crate::silk::define::{MAX_LPC_ORDER};
use crate::silk::fixed::{div32_varq, smlawb, smulbb};
use crate::silk::nlsf::{nlsf2a, nlsf_decode, nlsf_stabilize, nlsf_unpack};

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
#[cfg(test)]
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

/// What [`del_dec_quant_group`] needs of one search: the inputs of `silk_NLSF_del_dec_quant`
/// for one survivor, with the entropy-table offsets turned into row numbers.
#[derive(Clone, Copy, Default)]
struct DdInput {
    x_q10: [i16; MAX_LPC_ORDER],
    w_q5: [i16; MAX_LPC_ORDER],
    pred_q8: [u8; MAX_LPC_ORDER],
    row: [u8; MAX_LPC_ORDER],
}

/// Values shared by every search of one `nlsf_encode` call.
struct DdShared {
    out0: [i32; 2 * MAX_AMP_EXT as usize],
    out1: [i32; 2 * MAX_AMP_EXT as usize],
    /// `smulbb(mu_q20, rate)` of both candidates for every index, per entropy table (row).
    cost0: [[i32; 2 * MAX_AMP_EXT as usize]; 8],
    cost1: [[i32; 2 * MAX_AMP_EXT as usize]; 8],
    inv_step_q6: i32,
}

impl DdShared {
    fn new(cb: &NlsfCb, mu_q20: i32) -> Self {
        let q = cb.quant_step_size_q16;
        let (mut out0, mut out1) = ([0i32; 20], [0i32; 20]);
        for i in -MAX_AMP_EXT..MAX_AMP_EXT {
            let mut o0 = (i << 10) as i16;
            let mut o1 = add16(o0 as i32, 1024);
            if i > 0 {
                o0 = add16(o0 as i32, -LEVEL_ADJ_Q10);
                o1 = add16(o1 as i32, -LEVEL_ADJ_Q10);
            } else if i == 0 {
                o1 = add16(o1 as i32, -LEVEL_ADJ_Q10);
            } else if i == -1 {
                o0 = add16(o0 as i32, LEVEL_ADJ_Q10);
            } else {
                o0 = add16(o0 as i32, LEVEL_ADJ_Q10);
                o1 = add16(o1 as i32, LEVEL_ADJ_Q10);
            }
            out0[(i + MAX_AMP_EXT) as usize] = smulbb(o0 as i32, q) >> 16;
            out1[(i + MAX_AMP_EXT) as usize] = smulbb(o1 as i32, q) >> 16;
        }
        let (mut cost0, mut cost1) = ([[0i32; 20]; 8], [[0i32; 20]; 8]);
        let width = (2 * MAX_AMP + 1) as usize;
        for row in 0..8 {
            if (row + 1) * width > cb.ec_rates_q5.len() {
                break;
            }
            let rates = &cb.ec_rates_q5[row * width..];
            for ind in -MAX_AMP_EXT..MAX_AMP_EXT {
                // the rate selection of silk_NLSF_del_dec_quant
                let (rate0, rate1);
                if ind + 1 >= MAX_AMP {
                    if ind + 1 == MAX_AMP {
                        rate0 = rates[(ind + MAX_AMP) as usize] as i32;
                        rate1 = 280;
                    } else {
                        rate0 = smlabb(280 - 43 * MAX_AMP, 43, ind);
                        rate1 = add16(rate0, 43) as i32;
                    }
                } else if ind <= -MAX_AMP {
                    if ind == -MAX_AMP {
                        rate0 = 280;
                        rate1 = rates[(ind + 1 + MAX_AMP) as usize] as i32;
                    } else {
                        rate0 = smlabb(280 - 43 * MAX_AMP, -43, ind);
                        rate1 = add16(rate0, -43) as i32;
                    }
                } else {
                    rate0 = rates[(ind + MAX_AMP) as usize] as i32;
                    rate1 = rates[(ind + 1 + MAX_AMP) as usize] as i32;
                }
                cost0[row][(ind + MAX_AMP_EXT) as usize] = smulbb(mu_q20, rate0);
                cost1[row][(ind + MAX_AMP_EXT) as usize] = smulbb(mu_q20, rate1);
            }
        }
        DdShared { out0, out1, cost0, cost1, inv_step_q6: cb.inv_quant_step_size_q6 as i32 }
    }
}

/// `silk_NLSF_del_dec_quant` for `K` searches at once, same results.
///
/// One search is a chain: each coefficient needs the survivors of the one before. The searches
/// of different survivors are independent, so each coefficient is done for all `K` before the
/// next one and the processor works on `K` chains at a time (the idea of opus1's
/// `silk_nlsf_del_dec_quant_group`). The rates are looked up in tables built once per call,
/// so the per-state step has no branch. Writes each search's indices to `out[k]` and returns
/// its rate-distortion value.
fn del_dec_quant_group<const K: usize>(
    out: &mut [[i8; MAX_LPC_ORDER]],
    inp: &[DdInput],
    sh: &DdShared,
    order: usize,
) -> [i32; K] {
    let ext = MAX_AMP_EXT as usize;
    let mut ind = [[[0i8; MAX_LPC_ORDER]; DD_STATES]; K];
    let mut prev_out = [[0i16; 2 * DD_STATES]; K];
    let mut rd = [[0i32; 2 * DD_STATES]; K];
    let mut n_states = 1usize;
    for i in (0..order).rev() {
        for k in 0..K {
            let d = &inp[k];
            let in_q10 = d.x_q10[i] as i32;
            let pc = d.pred_q8[i] as i32;
            let w = d.w_q5[i] as i32;
            let (c0, c1) = (&sh.cost0[d.row[i] as usize], &sh.cost1[d.row[i] as usize]);
            let (po, r) = (&mut prev_out[k], &mut rd[k]);
            for j in 0..n_states {
                let pred_q10 = smulbb(pc, po[j] as i32) >> 8;
                let res_q10 = add16(in_q10, -pred_q10) as i32;
                let it = (smulbb(sh.inv_step_q6, res_q10) >> 16).clamp(-MAX_AMP_EXT, MAX_AMP_EXT - 1);
                ind[k][j][i] = it as i8;
                let t = (it + MAX_AMP_EXT) as usize;
                let out0 = add16(sh.out0[t], pred_q10);
                let out1 = add16(sh.out1[t], pred_q10);
                po[j] = out0;
                po[j + n_states] = out1;
                let rd_tmp = r[j];
                let d0 = add16(in_q10, -(out0 as i32)) as i32;
                let d1 = add16(in_q10, -(out1 as i32)) as i32;
                r[j] = rd_tmp.wrapping_add(smulbb(d0, d0).wrapping_mul(w)).wrapping_add(c0[t]);
                r[j + n_states] = rd_tmp.wrapping_add(smulbb(d1, d1).wrapping_mul(w)).wrapping_add(c1[t]);
            }
        }
        let _ = ext;
        if n_states <= DD_STATES / 2 {
            for k in 0..K {
                for j in 0..n_states {
                    ind[k][j + n_states][i] = ind[k][j][i].wrapping_add(1);
                }
            }
            n_states <<= 1;
            for k in 0..K {
                for j in n_states..DD_STATES {
                    ind[k][j][i] = ind[k][j - n_states][i];
                }
            }
        } else {
            for k in 0..K {
                prune(&mut rd[k], &mut prev_out[k], &mut ind[k], i);
            }
        }
    }
    let mut res = [0i32; K];
    for k in 0..K {
        let mut best = 0usize;
        let mut min_q25 = i32::MAX;
        for (j, &r) in rd[k].iter().enumerate() {
            if min_q25 > r {
                min_q25 = r;
                best = j;
            }
        }
        out[k][..order].copy_from_slice(&ind[k][best & (DD_STATES - 1)][..order]);
        out[k][0] = out[k][0].wrapping_add((best >> DD_STATES_LOG2) as i8);
        res[k] = min_q25;
    }
    res
}

/// One step of the replacement loop of `silk_NLSF_del_dec_quant`: the state with the largest
/// smaller value (`max_min`, first index on ties, not above 0 means none) is replaced by the
/// worse candidate of the state with the smallest larger value (`min_max`, first index on
/// ties) if that is lower. Without branches: when nothing is replaced, every write puts back
/// what was there. Returns whether a replacement happened.
#[inline(always)]
fn prune_step(
    rd: &mut [i32; 2 * DD_STATES],
    prev_out: &mut [i16; 2 * DD_STATES],
    ind: &mut [[i8; MAX_LPC_ORDER]; DD_STATES],
    rd_min: &mut [i32; DD_STATES],
    rd_max: &mut [i32; DD_STATES],
    ind_sort: &mut [usize; DD_STATES],
) -> bool {
    let (mut min_max, mut imn) = (rd_max[0], 0usize);
    let (mut max_min, mut imx) = (0i32.max(rd_min[0]), 0usize);
    for j in 1..DD_STATES {
        let lt = rd_max[j] < min_max;
        min_max = if lt { rd_max[j] } else { min_max };
        imn = if lt { j } else { imn };
        let gt = rd_min[j] > max_min;
        max_min = if gt { rd_min[j] } else { max_min };
        imx = if gt { j } else { imx };
    }
    let rep = min_max < max_min;
    // masks rather than `if`: LLVM turns these selects into branches, which mispredict
    let m = (rep as i32).wrapping_neg();
    let mu = m as usize;
    let from = (imn & mu) | (imx & !mu);
    ind_sort[imx] = ((ind_sort[imn] ^ DD_STATES) & mu) | (ind_sort[imx] & !mu);
    rd[imx] = (rd[imn + DD_STATES] & m) | (rd[imx] & !m);
    prev_out[imx] = ((prev_out[imn + DD_STATES] as i32 & m) | (prev_out[imx] as i32 & !m)) as i16;
    rd_min[imx] &= !m;
    rd_max[imn] = (i32::MAX & m) | (rd_max[imn] & !m);
    ind[imx] = ind[from];
    rep
}

/// The survivor selection of `silk_NLSF_del_dec_quant` for coefficient `i` (four states, eight
/// candidates), same result. The swaps and the first two replacements run without branches
/// (with no negative value there are at most two, see opus1's `prune`); a branch handles any
/// further one.
#[inline(always)]
fn prune(
    rd: &mut [i32; 2 * DD_STATES],
    prev_out: &mut [i16; 2 * DD_STATES],
    ind: &mut [[i8; MAX_LPC_ORDER]; DD_STATES],
    i: usize,
) {
    let mut rd_min = [0i32; DD_STATES];
    let mut rd_max = [0i32; DD_STATES];
    let mut ind_sort = [0usize; DD_STATES];
    for j in 0..DD_STATES {
        let (a, b) = (rd[j], rd[j + DD_STATES]);
        let sw = a > b;
        let (lo, hi) = (a.min(b), a.max(b));
        rd[j] = lo;
        rd[j + DD_STATES] = hi;
        rd_min[j] = lo;
        rd_max[j] = hi;
        // swap by mask (an `if` here becomes a mispredicting branch)
        let (p, q) = (prev_out[j], prev_out[j + DD_STATES]);
        let x = (p ^ q) & (sw as i16).wrapping_neg();
        prev_out[j] = p ^ x;
        prev_out[j + DD_STATES] = q ^ x;
        ind_sort[j] = j + ((sw as usize) << DD_STATES_LOG2);
    }
    let r1 = prune_step(rd, prev_out, ind, &mut rd_min, &mut rd_max, &mut ind_sort);
    let r2 = prune_step(rd, prev_out, ind, &mut rd_min, &mut rd_max, &mut ind_sort);
    if r1 & r2 {
        while prune_step(rd, prev_out, ind, &mut rd_min, &mut rd_max, &mut ind_sort) {}
    }
    for j in 0..DD_STATES {
        ind[j][i] = ind[j][i].wrapping_add((ind_sort[j] >> DD_STATES_LOG2) as i8);
    }
}

// The fast search below packs each candidate into one `i64` key:
//   bits 63..32  rate-distortion value (Q25, signed)
//   bits 31..30  place (the state it was made from)
//   bits 23..16  residual index + 10 ("slot")
//   bits 15..0   output (Q10, as the 16 bits the reference keeps)
// Ordering keys as signed integers orders by value, then place, then index: the order in which
// the reference scans the candidates, so on ties the smallest key is the one it picks first.
// (Opus1's `silk_nlsf_del_dec_quant_group` uses the same packing.)
const KEY_PLACE: u32 = 30;
const KEY_SLOT: u32 = 16;
/// Flips the place bits, so that among equal values the largest key has the lowest place.
const KEY_FLIP: i64 = 3 << KEY_PLACE;

#[inline(always)]
fn key(rd_q25: i32, place: usize, slot: usize, out_q10: i16) -> i64 {
    ((rd_q25 as i64) << 32) | ((place as i64) << KEY_PLACE) | ((slot as i64) << KEY_SLOT) | out_q10 as u16 as i64
}

#[inline(always)]
fn key_rd(k: i64) -> i32 {
    (k >> 32) as i32
}

#[inline(always)]
fn key_place(k: i64) -> usize {
    (k >> KEY_PLACE) as usize & (DD_STATES - 1)
}

/// Lowest and second lowest of four distinct keys.
#[inline(always)]
fn two_lowest(k: &[i64; DD_STATES]) -> (i64, i64) {
    let (lo01, hi01) = (k[0].min(k[1]), k[0].max(k[1]));
    let (lo23, hi23) = (k[2].min(k[3]), k[2].max(k[3]));
    let other = std::hint::select_unpredictable(lo01 < lo23, hi01, hi23);
    (lo01.min(lo23), lo01.max(lo23).min(other))
}

/// Highest and second highest of four distinct keys.
#[inline(always)]
fn two_highest(k: &[i64; DD_STATES]) -> (i64, i64) {
    let (lo01, hi01) = (k[0].min(k[1]), k[0].max(k[1]));
    let (lo23, hi23) = (k[2].min(k[3]), k[2].max(k[3]));
    let other = std::hint::select_unpredictable(hi01 > hi23, lo01, lo23);
    (hi01.max(hi23), hi01.min(hi23).max(other))
}

/// Index paths of the four places, one byte (slot) per coefficient: `[half][place]`, half 0 for
/// coefficients 0..8. Whole-word moves only.
type Paths = [[u64; DD_STATES]; 2];

/// The survivor selection of `silk_NLSF_del_dec_quant` on keys, without branches. `better[j]` and
/// `worse[j]` are the ordered candidates of state `j`. The reference replaces, while it lowers
/// the value, the worst state still in place by the best worse candidate not yet moved. With no
/// negative value that happens at most twice (a state giving its worse candidate keeps an even
/// better one, and a replaced state has nothing better to give), pairing the lowest worse key
/// with the highest better key, then the second ones.
#[inline(always)]
fn prune_keys(better: &[i64; DD_STATES], worse: &[i64; DD_STATES], paths: &mut Paths) -> [i64; DD_STATES] {
    use std::hint::select_unpredictable as sel;
    let (mv1, mv2) = two_lowest(worse);
    let (lv1, lv2) = two_highest(&better.map(|k| k ^ KEY_FLIP));
    let rep1 = key_rd(mv1) < key_rd(lv1);
    let rep2 = rep1 & (key_rd(mv2) < key_rd(lv2));
    let (to1, to2) = (key_place(lv1 ^ KEY_FLIP), key_place(lv2 ^ KEY_FLIP));
    // without a replacement the target is 4 or more and matches no place
    let t1 = to1 | ((!rep1 as usize) << DD_STATES_LOG2);
    let t2 = to2 | ((!rep2 as usize) << DD_STATES_LOG2);
    let mut out = [0i64; DD_STATES];
    for j in 0..DD_STATES {
        out[j] = sel(t1 == j, mv1, sel(t2 == j, mv2, better[j]));
    }
    let from1 = sel(rep1, key_place(mv1), to1);
    let from2 = sel(rep2, key_place(mv2), to2);
    for half in paths.iter_mut() {
        half[to1] = half[from1];
        half[to2] = half[from2];
    }
    out
}

/// `silk_NLSF_del_dec_quant` for `K` searches at once on keys (see `prune_keys`), same results
/// as [`del_dec_quant_group`], which redoes any search that meets a negative value (only an
/// overflowed sum gives one).
fn del_dec_quant_keys<const K: usize>(
    out: &mut [[i8; MAX_LPC_ORDER]],
    inp: &[DdInput],
    sh: &DdShared,
    order: usize,
) -> [i32; K] {
    assert!((3..=MAX_LPC_ORDER).contains(&order) && inp.len() >= K && out.len() >= K);
    // first two coefficients: one state becomes two, then four (no pruning)
    let mut state = [[0i64; DD_STATES]; K];
    let mut worse = [[0i64; DD_STATES]; K];
    let mut paths = [[[0u64; DD_STATES]; 2]; K];
    let mut bad = [false; K];
    for k in 0..K {
        let d = &inp[k];
        let mut po = [0i16; 2 * DD_STATES];
        let mut rd = [0i32; 2 * DD_STATES];
        let mut slots = [[0u8; MAX_LPC_ORDER]; DD_STATES];
        let mut n = 1;
        for i in [order - 1, order - 2] {
            let in_q10 = d.x_q10[i] as i32;
            let (c0, c1) = (&sh.cost0[d.row[i] as usize], &sh.cost1[d.row[i] as usize]);
            for j in 0..n {
                let pred_q10 = smulbb(d.pred_q8[i] as i32, po[j] as i32) >> 8;
                let res_q10 = add16(in_q10, -pred_q10) as i32;
                let it = (smulbb(sh.inv_step_q6, res_q10) >> 16).clamp(-MAX_AMP_EXT, MAX_AMP_EXT - 1);
                let t = (it + MAX_AMP_EXT) as usize;
                let (o0, o1) = (add16(sh.out0[t], pred_q10), add16(sh.out1[t], pred_q10));
                let (d0, d1) = (add16(in_q10, -(o0 as i32)) as i32, add16(in_q10, -(o1 as i32)) as i32);
                let w = d.w_q5[i] as i32;
                slots[j][i] = t as u8;
                slots[j + n][i] = t as u8 + 1;
                po[j] = o0;
                po[j + n] = o1;
                let r = rd[j];
                rd[j] = r.wrapping_add(smulbb(d0, d0).wrapping_mul(w)).wrapping_add(c0[t]);
                rd[j + n] = r.wrapping_add(smulbb(d1, d1).wrapping_mul(w)).wrapping_add(c1[t]);
            }
            if n == 1 {
                // the reference then copies states 0 and 1 into 2 and 3
                slots[2][i] = slots[0][i];
                slots[3][i] = slots[1][i];
                n = 2;
            } else {
                n = 4;
            }
        }
        for j in 0..DD_STATES {
            paths[k][0][j] = u64::from_le_bytes(slots[j][..8].try_into().unwrap());
            paths[k][1][j] = u64::from_le_bytes(slots[j][8..16].try_into().unwrap());
            state[k][j] = key(rd[j], j, 0, po[j]);
            worse[k][j] = key(rd[j + DD_STATES], j, 0, 0);
        }
    }
    for i in (0..order - 2).rev() {
        for k in 0..K {
            let d = &inp[k];
            let in_q10 = d.x_q10[i] as i32;
            let pc = d.pred_q8[i] as i32;
            let w = d.w_q5[i] as i32;
            let (c0, c1) = (&sh.cost0[d.row[i] as usize], &sh.cost1[d.row[i] as usize]);
            let mut better = [0i64; DD_STATES];
            for j in 0..DD_STATES {
                let s = state[k][j];
                let pred_q10 = smulbb(pc, s as i16 as i32) >> 8;
                let res_q10 = add16(in_q10, -pred_q10) as i32;
                let it = (smulbb(sh.inv_step_q6, res_q10) >> 16).clamp(-MAX_AMP_EXT, MAX_AMP_EXT - 1);
                let t = (it + MAX_AMP_EXT) as usize;
                let (o0, o1) = (add16(sh.out0[t], pred_q10), add16(sh.out1[t], pred_q10));
                let (d0, d1) = (add16(in_q10, -(o0 as i32)) as i32, add16(in_q10, -(o1 as i32)) as i32);
                let r = key_rd(s);
                let k0 = key(r.wrapping_add(smulbb(d0, d0).wrapping_mul(w)).wrapping_add(c0[t]), j, t, o0);
                let k1 = key(r.wrapping_add(smulbb(d1, d1).wrapping_mul(w)).wrapping_add(c1[t]), j, t + 1, o1);
                better[j] = k0.min(k1);
                worse[k][j] = k0.max(k1);
            }
            // two tests, not one over all four: one lets LLVM vectorise the four candidate
            // computations, and the round trips through vector registers lengthen the chain
            if (better[0] | better[1]) < 0 || (better[2] | better[3]) < 0 {
                bad[k] = true;
            }
            state[k] = prune_keys(&better, &worse[k], &mut paths[k]);
            let half = &mut paths[k][i / 8];
            let sh8 = 8 * (i % 8);
            for j in 0..DD_STATES {
                half[j] |= ((state[k][j] >> KEY_SLOT) as u8 as u64) << sh8;
            }
        }
    }
    let mut res = [0i32; K];
    for k in 0..K {
        if bad[k] {
            res[k] = del_dec_quant_group::<1>(&mut out[k..], &inp[k..], sh, order)[0];
            continue;
        }
        let mut best = 0usize;
        let mut min_q25 = i32::MAX;
        for j in 0..2 * DD_STATES {
            let r = key_rd(if j < DD_STATES { state[k][j] } else { worse[k][j - DD_STATES] });
            if min_q25 > r {
                min_q25 = r;
                best = j;
            }
        }
        let p = best & (DD_STATES - 1);
        let mut bytes = [0u8; 16];
        bytes[..8].copy_from_slice(&paths[k][0][p].to_le_bytes());
        bytes[8..].copy_from_slice(&paths[k][1][p].to_le_bytes());
        for i in 0..order {
            out[k][i] = (bytes[i] as i32 - MAX_AMP_EXT) as i8;
        }
        out[k][0] = out[k][0].wrapping_add((best >> DD_STATES_LOG2) as i8);
        res[k] = min_q25;
    }
    res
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
    let sh = DdShared::new(cb, mu_q20);
    let width = (2 * MAX_AMP + 1) as i16;
    let mut inp = [DdInput::default(); 32];
    for s in 0..n_survivors {
        let ind1 = temp1[s];
        let cbv = &cb.cb1_nlsf_q8[ind1 * o..];
        let cbw = &cb.cb1_wght_q9[ind1 * o..];
        let d = &mut inp[s];
        for i in 0..o {
            let tmp = (cbv[i] as i32) << 7;
            let w9 = cbw[i] as i32;
            d.x_q10[i] = (smulbb(nlsf_q15[i] as i32 - tmp, w9) >> 14) as i16;
            d.w_q5[i] = div32_varq(w_q2[i] as i32, smulbb(w9, w9), 21) as i16;
        }
        let mut ec_ix = [0i16; MAX_LPC_ORDER];
        nlsf_unpack(&mut ec_ix, &mut d.pred_q8, cb, ind1);
        for i in 0..o {
            d.row[i] = (ec_ix[i] / width) as u8;
        }
    }
    let mut s = 0;
    while s + 4 <= n_survivors {
        let r = del_dec_quant_keys::<4>(&mut temp2[s..], &inp[s..], &sh, o);
        rd_q25[s..s + 4].copy_from_slice(&r);
        s += 4;
    }
    while s < n_survivors {
        rd_q25[s] = del_dec_quant_keys::<1>(&mut temp2[s..], &inp[s..], &sh, o)[0];
        s += 1;
    }
    for s in 0..n_survivors {
        let ind1 = temp1[s];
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
    let cb = crate::silk::codebooks::nlsf_cb(st.fs_khz);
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

#[cfg(test)]
mod group_tests {
    use super::*;

    /// The grouped search against the line-by-line one on random inputs, every codebook.
    #[test]
    fn del_dec_quant_group_matches_reference() {
        let mut seed = 0x1234_5678u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        for cb in [&crate::silk::codebooks::CB_NB_MB, &crate::silk::codebooks::CB_WB] {
            let o = cb.order;
            for trial in 0..3000 {
                let mu_q20 = 500 + (rnd() % 40000) as i32;
                let sh = DdShared::new(cb, mu_q20);
                let mut inp = [DdInput::default(); 4];
                let mut ec = [[0i16; MAX_LPC_ORDER]; 4];
                for d in 0..4 {
                    let ind1 = rnd() as usize % cb.n_vectors;
                    nlsf_unpack(&mut ec[d], &mut inp[d].pred_q8, cb, ind1);
                    let amp = if trial % 3 == 0 { 30000 } else { 3000 };
                    for i in 0..o {
                        inp[d].x_q10[i] = ((rnd() % (2 * amp) as u32) as i32 - amp) as i16;
                        // small weights too, so that most searches stay on the fast path of the keys version
                        let wmax = if trial % 3 == 2 { 600 } else { 30000 };
                        inp[d].w_q5[i] = (rnd() % wmax) as i16 + 1;
                        inp[d].row[i] = (ec[d][i] / (2 * MAX_AMP + 1) as i16) as u8;
                    }
                }
                let mut got = [[0i8; MAX_LPC_ORDER]; 4];
                let r = del_dec_quant_group::<4>(&mut got, &inp, &sh, o);
                let mut got_k = [[0i8; MAX_LPC_ORDER]; 4];
                let rk = del_dec_quant_keys::<4>(&mut got_k, &inp, &sh, o);
                assert_eq!((rk, got_k), (r, got), "keys, trial {trial}");
                for d in 0..4 {
                    let mut want = [0i8; MAX_LPC_ORDER];
                    let w = del_dec_quant(
                        &mut want,
                        &inp[d].x_q10,
                        &inp[d].w_q5,
                        &inp[d].pred_q8,
                        &ec[d],
                        cb.ec_rates_q5,
                        cb.quant_step_size_q16,
                        cb.inv_quant_step_size_q6,
                        mu_q20,
                        o,
                    );
                    assert_eq!((r[d], &got[d][..o]), (w, &want[..o]), "trial {trial} search {d}");
                }
            }
        }
    }
}
