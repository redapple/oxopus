//! `silk/fixed/process_gains_FIX.c`: gain reduction for voiced frames, the soft limit on the
//! quantised signal, gain quantisation, quantiser offset and the rate-distortion lambda.

use super::EncCtrlFix;
use crate::silk::enc::gains::gains_quant;
use crate::silk::enc::sigproc::{sigm_q15, sqrt_approx};
use crate::silk::enc::state::EncState;
use crate::silk::fixed::{log2lin, lshift_sat32, rshift_round, smlawb, smlaww, smmul, smulbb, smulwb, smulww};
use crate::silk::tables::QUANTIZATION_OFFSETS_Q10;

/// `silk_process_gains_FIX`.
pub(crate) fn process_gains(st: &mut EncState, ctrl: &mut EncCtrlFix, cond_coding: i32) {
    let nb = st.nb_subfr;
    // gain reduction when the LTP coding gain is high
    if st.indices.signal_type == 2 {
        let s_q16 = -sigm_q15(rshift_round(ctrl.ltp_red_cod_gain_q7 - 1536, 4));
        for g in &mut ctrl.gains_q16[..nb] {
            *g = smlawb(*g, *g, s_q16);
        }
    }
    // limit the quantised signal: InvMaxSqrVal = 2^(0.33 * (21 - SNR_dB)) / subfr_length
    let inv_max_sqr_val_q16 = log2lin(smulwb(8894 - st.snr_db_q7, 21627)) / st.subfr_length as i32;
    for k in 0..nb {
        // soft limit on the ratio of residual energy to squared gain
        let mut res_nrg_part = smulww(ctrl.res_nrg[k], inv_max_sqr_val_q16);
        let q = ctrl.res_nrg_q[k];
        if q > 0 {
            res_nrg_part = rshift_round(res_nrg_part, q as u32);
        } else if res_nrg_part >= i32::MAX.wrapping_shr((-q) as u32) {
            // (shift counts past 31 wrap as x86-64 and arm64 do for the C shift)
            res_nrg_part = i32::MAX;
        } else {
            res_nrg_part = res_nrg_part.wrapping_shl((-q) as u32);
        }
        let gain = ctrl.gains_q16[k];
        let gain_squared = res_nrg_part.saturating_add(smmul(gain, gain));
        ctrl.gains_q16[k] = if gain_squared < i16::MAX as i32 {
            // again with more precision
            let gain_squared = smlaww(res_nrg_part.wrapping_shl(16), gain, gain);
            let g = sqrt_approx(gain_squared).min(i32::MAX >> 8); // Q8
            lshift_sat32(g, 8)
        } else {
            let g = sqrt_approx(gain_squared).min(i32::MAX >> 16); // Q0
            lshift_sat32(g, 16)
        };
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
}
