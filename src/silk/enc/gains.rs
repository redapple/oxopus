//! Gain processing and quantisation: `float/process_gains_FLP.c`, `gain_quant.c`.

use super::shape::sigmoid;
use super::sigproc::lin2log;
use super::state::{EncCtrl, EncState};
use crate::silk::define::{MAX_NB_SUBFR};
use crate::silk::fixed::{log2lin, smulwb};
use crate::silk::tables::QUANTIZATION_OFFSETS_Q10;

const N_LEVELS_QGAIN: i32 = 64;
const MIN_DELTA: i32 = -4;
const MAX_DELTA: i32 = 36;
const OFFSET: i32 = (2 * 128) / 6 + 16 * 128;
const SCALE_Q16: i32 = (65536 * (N_LEVELS_QGAIN - 1)) / (((88 - 2) * 128) / 6);
const INV_SCALE_Q16: i32 = (65536 * (((88 - 2) * 128) / 6)) / (N_LEVELS_QGAIN - 1);

/// `silk_LIMIT` (either order of the limits).
fn limit(a: i32, l1: i32, l2: i32) -> i32 {
    if l1 > l2 {
        a.clamp(l2, l1)
    } else {
        a.clamp(l1, l2)
    }
}

/// `silk_gains_quant`: indices into `ind`, quantised gains back into `gain_q16`.
pub(crate) fn gains_quant(
    ind: &mut [i8; MAX_NB_SUBFR],
    gain_q16: &mut [i32],
    prev_ind: &mut i8,
    conditional: bool,
    nb_subfr: usize,
) {
    for k in 0..nb_subfr {
        let mut i = smulwb(SCALE_Q16, lin2log(gain_q16[k]) - OFFSET) as i8 as i32;
        if i < *prev_ind as i32 {
            i += 1;
        }
        i = limit(i, 0, N_LEVELS_QGAIN - 1);
        let mut p = *prev_ind as i32;
        if k == 0 && !conditional {
            i = limit(i, p + MIN_DELTA, N_LEVELS_QGAIN - 1);
            p = i;
        } else {
            i -= p;
            let thr = 2 * MAX_DELTA - N_LEVELS_QGAIN + p;
            if i > thr {
                i = thr + ((i - thr + 1) >> 1);
            }
            i = limit(i, MIN_DELTA, MAX_DELTA);
            if i > thr {
                p += (i << 1) - thr;
                p = p.min(N_LEVELS_QGAIN - 1);
            } else {
                p += i;
            }
            i -= MIN_DELTA;
        }
        ind[k] = i as i8;
        *prev_ind = p as i8;
        gain_q16[k] = log2lin((smulwb(INV_SCALE_Q16, p) + OFFSET).min(3967));
    }
}

/// `silk_process_gains_FLP`.
pub(crate) fn process_gains(st: &mut EncState, ctrl: &mut EncCtrl, cond_coding: i32) {
    let nb = st.nb_subfr;
    // stock arm64: the `a + b*c` of these C expressions are fused as clang builds them
    let fma = crate::arch::stock_x86::silk_fused();
    let mad = |a: f32, b: f32, c: f32| crate::arch::mathops::madd(a, b, c, fma);
    if st.indices.signal_type == 2 {
        let s = mad(-0.5f32, sigmoid(0.25f32 * (ctrl.ltp_red_cod_gain - 12.0f32)), 1.0f32);
        for g in &mut ctrl.gains[..nb] {
            *g *= s;
        }
    }
    let e = 0.33f32 * mad(-(st.snr_db_q7 as f32), 1.0f32 / 128.0, 21.0f32);
    let inv_max_sqr_val = (2.0f64.powf(e as f64) / st.subfr_length as f64) as f32;
    for k in 0..nb {
        let g = ctrl.gains[k];
        let g = (mad(g, g, ctrl.res_nrg[k] * inv_max_sqr_val) as f64).sqrt() as f32;
        ctrl.gains[k] = if g < 32767.0f32 { g } else { 32767.0f32 };
    }
    let mut g_q16 = [0i32; MAX_NB_SUBFR];
    for k in 0..nb {
        g_q16[k] = (ctrl.gains[k] * 65536.0f32) as i32;
    }
    ctrl.gains_unq_q16[..nb].copy_from_slice(&g_q16[..nb]);
    ctrl.last_gain_index_prev = st.last_gain_index;
    gains_quant(&mut st.indices.gains, &mut g_q16, &mut st.last_gain_index, cond_coding == 2, nb);
    for k in 0..nb {
        ctrl.gains[k] = g_q16[k] as f32 / 65536.0f32;
    }
    if st.indices.signal_type == 2 {
        st.indices.quant_offset_type =
            if mad(st.input_tilt_q15 as f32, 1.0f32 / 32768.0, ctrl.ltp_red_cod_gain) > 1.0f32 { 0 } else { 1 };
    }
    let quant_offset = QUANTIZATION_OFFSETS_Q10
        [(st.indices.signal_type as usize >> 1) * 2 + st.indices.quant_offset_type as usize]
        as f32
        / 1024.0f32;
    let l = mad(-0.05f32, st.n_states_delayed_decision as f32, 1.2f32);
    let l = mad(-0.2f32 * st.speech_activity_q8 as f32, 1.0f32 / 256.0, l);
    let l = mad(-0.1f32, ctrl.input_quality, l);
    let l = mad(-0.2f32, ctrl.coding_quality, l);
    ctrl.lambda = mad(0.8f32, quant_offset, l);
}
