//! `silk/fixed/process_gains_FIX.c`: gain reduction for voiced frames, the soft limit on the
//! quantised signal, gain quantisation, quantiser offset and the rate-distortion lambda.

use super::EncCtrlFix;
use crate::silk::enc::gains::gains_quant;
use crate::silk::enc::sigproc::{sigm_q15, sqrt_approx};
use crate::silk::define::MAX_NB_SUBFR;
use crate::silk::enc::state::EncState;
use crate::silk::fixed::{log2lin, lshift_sat32, rshift_round, smlawb, smlaww, smmul, smulbb, smulwb, smulww};
use crate::silk::tables::QUANTIZATION_OFFSETS_Q10;

/// The gain of a subframe from its noise-shaping gain and its residual energy `res_nrg` in
/// Q`res_nrg_q` (`silk_process_gains_FIX`'s soft limit on their ratio).
fn gain_with_res_nrg(gain: i32, res_nrg: i32, res_nrg_q: i32, inv_max_sqr_val_q16: i32) -> i32 {
    let mut res_nrg_part = smulww(res_nrg, inv_max_sqr_val_q16);
    if res_nrg_q > 0 {
        res_nrg_part = rshift_round(res_nrg_part, res_nrg_q as u32);
    } else if res_nrg_part >= i32::MAX.wrapping_shr((-res_nrg_q) as u32) {
        // (shift counts past 31 wrap as x86-64 and arm64 do for the C shift)
        res_nrg_part = i32::MAX;
    } else {
        res_nrg_part = res_nrg_part.wrapping_shl((-res_nrg_q) as u32);
    }
    let gain_squared = res_nrg_part.saturating_add(smmul(gain, gain));
    if gain_squared < i16::MAX as i32 {
        // again with more precision
        let gain_squared = smlaww(res_nrg_part.wrapping_shl(16), gain, gain);
        let g = sqrt_approx(gain_squared).min(i32::MAX >> 8); // Q8
        lshift_sat32(g, 8)
    } else {
        let g = sqrt_approx(gain_squared).min(i32::MAX >> 16); // Q0
        lshift_sat32(g, 16)
    }
}

/// The gains before the soft limit (voiced reduction applied) and `InvMaxSqrVal_Q16`.
fn gains_before_limit(st: &EncState, ctrl: &EncCtrlFix) -> ([i32; MAX_NB_SUBFR], i32) {
    let mut g = ctrl.gains_q16;
    // gain reduction when the LTP coding gain is high
    if st.indices.signal_type == 2 {
        let s_q16 = -sigm_q15(rshift_round(ctrl.ltp_red_cod_gain_q7 - 1536, 4));
        for v in &mut g[..st.nb_subfr] {
            *v = smlawb(*v, *v, s_q16);
        }
    }
    // InvMaxSqrVal = 2^(0.33 * (21 - SNR_dB)) / subfr_length
    let inv = log2lin(smulwb(8894 - st.snr_db_q7, 21627)) / st.subfr_length as i32;
    (g, inv)
}

/// Whether the residual energies may give some subframe a gain above 1.5 times its
/// noise-shaping gain: only then can the correction of `process_gains` change anything (the
/// gain from any energy is at least the noise-shaping gain, up to `sqrt_approx`'s error).
pub(crate) fn may_need_correction(st: &EncState, ctrl: &EncCtrlFix) -> bool {
    let (g, inv) = gains_before_limit(st, ctrl);
    (0..st.nb_subfr)
        .any(|k| 2 * gain_with_res_nrg(g[k], ctrl.res_nrg[k], ctrl.res_nrg_q[k], inv) as i64 > 3 * g[k] as i64)
}

/// `silk_process_gains_FIX`. With `unscaled` (fast mode only: no libopus build does this)
/// a subframe whose gain from `ctrl.res_nrg` is more than twice the gain from the residual
/// energy of the unscaled signal takes the smaller one; returns how many did. The fixed-point
/// build measures `res_nrg` on the signal scaled by the inverse gains and rounded to 16 bits,
/// which in a frame with a subframe near digital silence makes it several times too large and
/// at a low SNR gives a burst below 200 Hz (opus1 makes the same correction, see
/// docs/FIXED_SILK_PLAN.md).
pub(crate) fn process_gains(
    st: &mut EncState,
    ctrl: &mut EncCtrlFix,
    cond_coding: i32,
    unscaled: Option<&([i32; MAX_NB_SUBFR], [i32; MAX_NB_SUBFR])>,
) -> u32 {
    let nb = st.nb_subfr;
    let (g, inv_max_sqr_val_q16) = gains_before_limit(st, ctrl);
    let mut corrected = 0;
    for k in 0..nb {
        let mut gain = gain_with_res_nrg(g[k], ctrl.res_nrg[k], ctrl.res_nrg_q[k], inv_max_sqr_val_q16);
        if let Some((nrg, q)) = unscaled {
            let u = gain_with_res_nrg(g[k], nrg[k], q[k], inv_max_sqr_val_q16);
            if gain as i64 > 2 * u as i64 {
                gain = u;
                corrected += 1;
            }
        }
        ctrl.gains_q16[k] = gain;
    }
    // keep the unquantised gains and the previous gain index for the rate loop
    ctrl.gains_unq_q16[..nb].copy_from_slice(&ctrl.gains_q16[..nb]);
    ctrl.last_gain_index_prev = st.last_gain_index;
    gains_quant(&mut st.indices.gains, &mut ctrl.gains_q16, &mut st.last_gain_index, cond_coding == 2, nb);

    // quantiser offset for voiced frames: larger when the LTP gain is low or the tilt high
    if st.indices.signal_type == 2 {
        st.indices.quant_offset_type =
            if ctrl.ltp_red_cod_gain_q7 + (st.input_tilt_q15 >> 8) > 128 { 0 } else { 1 };
    }
    let quant_offset_q10 = QUANTIZATION_OFFSETS_Q10
        [(st.indices.signal_type as usize >> 1) * 2 + st.indices.quant_offset_type as usize]
        as i32;
    // SILK_FIX_CONST of LAMBDA_OFFSET (Q10), _DELAYED_DECISIONS (Q10), _SPEECH_ACT (Q18),
    // _INPUT_QUALITY (Q12), _CODING_QUALITY (Q12), _QUANT_OFFSET (Q16)
    ctrl.lambda_q10 = 1229
        + smulbb(-50, st.n_states_delayed_decision as i32)
        + smulwb(-52428, st.speech_activity_q8)
        + smulwb(-409, ctrl.input_quality_q14)
        + smulwb(-818, ctrl.coding_quality_q14)
        + smulwb(52429, quant_offset_q10);
    corrected
}
