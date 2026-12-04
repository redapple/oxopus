//! Per-frame encoding: `float/encode_frame_FLP.c` (VAD decision, analysis
//! chain; the NSQ/rate loop follows).

use super::state::{EncCtrl, EncState, LA_SHAPE_MS};
use crate::silk::MAX_FRAME_LENGTH;

const SPEECH_ACTIVITY_DTX_THRES_Q8: i32 = 13; // SILK_FIX_CONST(0.05f, 8)
const NB_SPEECH_FRAMES_BEFORE_DTX: i32 = 10;
const MAX_CONSECUTIVE_DTX: i32 = 20;
pub(crate) const VAD_NO_ACTIVITY: i32 = 0;

/// `silk_encode_do_VAD_FLP` on `st.input_buf[1..]`.
pub(crate) fn do_vad(st: &mut EncState, activity: i32) {
    let fl = st.frame_length;
    let mut inp = [0i16; MAX_FRAME_LENGTH];
    inp[..fl].copy_from_slice(&st.input_buf[1..1 + fl]);
    let o = st.vad.get_sa_q8(&inp[..fl], fl, st.fs_khz);
    st.speech_activity_q8 = o.speech_activity_q8;
    st.input_tilt_q15 = o.input_tilt_q15;
    st.input_quality_bands_q15 = o.input_quality_bands_q15;
    if activity == VAD_NO_ACTIVITY && st.speech_activity_q8 >= SPEECH_ACTIVITY_DTX_THRES_Q8 {
        st.speech_activity_q8 = SPEECH_ACTIVITY_DTX_THRES_Q8 - 1;
    }
    let nfe = st.n_frames_encoded;
    if st.speech_activity_q8 < SPEECH_ACTIVITY_DTX_THRES_Q8 {
        st.indices.signal_type = 0;
        st.no_speech_counter += 1;
        if st.no_speech_counter <= NB_SPEECH_FRAMES_BEFORE_DTX {
            st.in_dtx = false;
        } else if st.no_speech_counter > MAX_CONSECUTIVE_DTX + NB_SPEECH_FRAMES_BEFORE_DTX {
            st.no_speech_counter = NB_SPEECH_FRAMES_BEFORE_DTX;
            st.in_dtx = false;
        }
        st.vad_flags[nfe] = 0;
    } else {
        st.no_speech_counter = 0;
        st.in_dtx = false;
        st.indices.signal_type = 1;
        st.vad_flags[nfe] = 1;
    }
}

/// Input staging and the analysis half of `silk_encode_frame_FLP`: pitch
/// lags, noise shaping, prediction coefficients and gains.
pub(crate) fn analyze(st: &mut EncState, ctrl: &mut EncCtrl, cond_coding: i32) {
    st.indices.seed = (st.frame_counter & 3) as i8;
    st.frame_counter = st.frame_counter.wrapping_add(1);
    let fl = st.frame_length;
    let xf = st.ltp_mem_length; // x_frame offset in x_buf
    assert_eq!(st.s_lp.mode, 0, "silk_LP_variable_cutoff not ported yet");
    let la = LA_SHAPE_MS * st.fs_khz;
    for i in 0..fl {
        st.x_buf[xf + la + i] = st.input_buf[1 + i] as f32;
    }
    for i in 0..8 {
        st.x_buf[xf + la + i * (fl >> 3)] += (1 - (i as i32 & 2)) as f32 * 1e-6f32;
    }
    if st.prefill_flag {
        return;
    }
    let x = st.x_buf;
    let mut res_pitch = [0f32; 2 * MAX_FRAME_LENGTH + 32];
    super::pitch::find_pitch_lags(st, ctrl, &mut res_pitch, &x, xf);
    super::shape::noise_shape_analysis(st, ctrl, &res_pitch[xf..], &x, xf);
    super::pred::find_pred_coefs(st, ctrl, &res_pitch, xf, &x, xf, cond_coding);
    super::gains::process_gains(st, ctrl, cond_coding);
}

/// End of `silk_encode_frame_FLP`: shift `x_buf`, update the frame history.
pub(crate) fn finish(st: &mut EncState, ctrl: &EncCtrl) {
    let fl = st.frame_length;
    let n = st.ltp_mem_length + LA_SHAPE_MS * st.fs_khz;
    st.x_buf.copy_within(fl..fl + n, 0);
    if st.prefill_flag {
        return;
    }
    st.prev_lag = ctrl.pitch_l[st.nb_subfr - 1];
    st.prev_signal_type = st.indices.signal_type;
    st.first_frame_after_reset = false;
}
