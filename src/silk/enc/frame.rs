//! Per-frame encoding: `float/encode_frame_FLP.c` (VAD decision, analysis
//! chain; the NSQ/rate loop follows).

use super::entropy::{encode_pulses, CoderState};
use super::nsq::NsqParams;
use super::state::{EncCtrl, EncState, LA_SHAPE_MS};
use crate::rangecoder::enc::{EncSnapshot, RangeEncoder};
use crate::silk::define::{MAX_FRAME_LENGTH, MAX_NB_SUBFR};
use crate::silk::fixed::{lshift_sat32, smulwb};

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
                                // smooth internal-rate transitions
    let fl_ = st.frame_length;
    super::sigproc::lp_variable_cutoff(&mut st.s_lp, &mut st.input_buf[1..1 + fl_]);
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

/// `silk_encode_indices` + `silk_encode_pulses` for the current frame.
fn encode_payload(st: &mut EncState, enc: &mut RangeEncoder, cond_coding: i32) {
    let mut cs = CoderState {
        fs_khz: st.fs_khz,
        nb_subfr: st.nb_subfr,
        ec_prev_signal_type: st.ec_prev_signal_type,
        ec_prev_lag_index: st.ec_prev_lag_index,
    };
    cs.encode_indices(enc, &st.indices, false, cond_coding);
    st.ec_prev_signal_type = cs.ec_prev_signal_type;
    st.ec_prev_lag_index = cs.ec_prev_lag_index;
    encode_pulses(
        enc,
        st.indices.signal_type as usize,
        st.indices.quant_offset_type as usize,
        &st.pulses[..st.frame_length],
        st.frame_length,
    );
}

/// `silk_gains_ID`.
fn gains_id(ind: &[i8], nb_subfr: usize) -> i32 {
    let mut id = 0i32;
    for &v in &ind[..nb_subfr] {
        id = (v as i32).wrapping_add(id.wrapping_shl(8));
    }
    id
}

/// What the rate loop of `silk_encode_frame_FLP` / `_FIX` needs from the frame's control
/// struct (`EncCtrl` or `fix::EncCtrlFix`); the two loops differ only there.
pub(crate) trait RateCtrl {
    /// The quantiser inputs (`silk_NSQ_wrapper_FLP`'s conversions, or the Q fields as they are).
    fn nsq_params(&self, st: &EncState) -> NsqParams;
    fn gains_unq_q16(&self) -> &[i32; MAX_NB_SUBFR];
    fn last_gain_index_prev(&self) -> i8;
    /// Too many bits with no lower bound found after two iterations: raise lambda.
    fn raise_lambda(&mut self, st: &mut EncState);
    /// The quantised gains of the next iteration.
    fn set_gains_q16(&mut self, g_q16: &[i32; MAX_NB_SUBFR], nb_subfr: usize);
}

impl RateCtrl for EncCtrl {
    fn nsq_params(&self, st: &EncState) -> NsqParams {
        NsqParams::from_ctrl(st, self)
    }
    fn gains_unq_q16(&self) -> &[i32; MAX_NB_SUBFR] {
        &self.gains_unq_q16
    }
    fn last_gain_index_prev(&self) -> i8 {
        self.last_gain_index_prev
    }
    fn raise_lambda(&mut self, st: &mut EncState) {
        let l = self.lambda * 1.5f32;
        self.lambda = if l > 1.5f32 { l } else { 1.5f32 };
        // reducing dithering can help us hit the target
        st.indices.quant_offset_type = 0;
    }
    fn set_gains_q16(&mut self, g_q16: &[i32; MAX_NB_SUBFR], nb_subfr: usize) {
        // overwrite unquantized gains with quantized gains, back to Q0
        for i in 0..nb_subfr {
            self.gains[i] = g_q16[i] as f32 / 65536.0f32;
        }
    }
}

/// `silk_encode_frame_FLP` (or `_FIX` when `st.fix` is set): analysis, quantisation and the
/// gain/bit-rate loop. Returns `nBytesOut` (0 for a prefill frame).
pub(crate) fn encode_frame(
    st: &mut EncState,
    enc: &mut RangeEncoder,
    cond_coding: i32,
    max_bits: i32,
    use_cbr: bool,
) -> i32 {
    if st.fix.is_some() {
        return super::fix::encode_frame(st, enc, cond_coding, max_bits, use_cbr);
    }
    let mut ctrl = EncCtrl::new();
    analyze(st, &mut ctrl, cond_coding);
    if !st.prefill_flag {
        let xf = st.ltp_mem_length;
        let x16 = super::nsq::frame_q0(st, &st.x_buf[xf..]);
        rate_loop(st, enc, &mut ctrl, &x16, cond_coding, max_bits, use_cbr);
    }
    finish(st, &ctrl);
    if st.prefill_flag {
        return 0;
    }
    (enc.tell() + 7) >> 3
}

/// The loop over quantiser and entropy coding of `silk_encode_frame_FLP`/`_FIX` that
/// brings the frame under `max_bits`; `x16` is the frame as the quantiser takes it.
pub(crate) fn rate_loop<C: RateCtrl>(
    st: &mut EncState,
    enc: &mut RangeEncoder,
    ctrl: &mut C,
    x16: &[i16],
    cond_coding: i32,
    max_bits: i32,
    use_cbr: bool,
) {
    let bits_margin = if use_cbr { 5 } else { max_bits / 4 };
    let (mut n_bits_lower, mut n_bits_upper, mut gain_mult_lower, mut gain_mult_upper) = (0i32, 0i32, 0i32, 0i32);
    let mut last_gain_index_copy2 = 0i8;
    assert!(!st.lbrr_enabled, "SILK LBRR not ported yet");
    let max_iter = 6;
    let mut gain_mult_q8: i16 = 256;
    let (mut found_lower, mut found_upper) = (false, false);
    let mut gid = gains_id(&st.indices.gains, st.nb_subfr);
    let (mut gid_lower, mut gid_upper) = (-1i32, -1i32);
    let mut copy = EncSnapshot::default();
    enc.save_state(&mut copy);
    let nsq_copy0 = st.nsq.clone();
    let seed_copy = st.indices.seed;
    let ec_prev_lag_copy = st.ec_prev_lag_index;
    let ec_prev_sig_copy = st.ec_prev_signal_type;
    let mut copy2 = EncSnapshot::default();
    let mut ec_buf_copy: Vec<u8> = Vec::new();
    let mut nsq_copy1 = st.nsq.clone();
    let mut gain_lock = [false; MAX_NB_SUBFR];
    let mut best_gain_mult = [0i16; MAX_NB_SUBFR];
    let mut best_sum = [0i32; MAX_NB_SUBFR];
    let mut iter = 0;
    loop {
        let n_bits;
        if gid == gid_lower {
            n_bits = n_bits_lower;
        } else if gid == gid_upper {
            n_bits = n_bits_upper;
        } else {
            if iter > 0 {
                enc.restore(&copy);
                st.nsq = nsq_copy0.clone();
                st.indices.seed = seed_copy;
                st.ec_prev_lag_index = ec_prev_lag_copy;
                st.ec_prev_signal_type = ec_prev_sig_copy;
            }
            super::nsq::nsq_q0(st, x16, &ctrl.nsq_params(st));
            if iter == max_iter && !found_lower {
                enc.save_state(&mut copy2);
            }
            encode_payload(st, enc, cond_coding);
            let mut nb = enc.tell();
            if iter == max_iter && !found_lower && nb > max_bits {
                enc.restore(&copy2);
                st.last_gain_index = ctrl.last_gain_index_prev();
                for g in &mut st.indices.gains[..st.nb_subfr] {
                    *g = 4;
                }
                if cond_coding != 2 {
                    st.indices.gains[0] = ctrl.last_gain_index_prev();
                }
                st.ec_prev_lag_index = ec_prev_lag_copy;
                st.ec_prev_signal_type = ec_prev_sig_copy;
                st.pulses[..st.frame_length].fill(0);
                encode_payload(st, enc, cond_coding);
                nb = enc.tell();
            }
            n_bits = nb;
            if !use_cbr && iter == 0 && n_bits <= max_bits {
                break;
            }
        }
        if iter == max_iter {
            if found_lower && (gid == gid_lower || n_bits > max_bits) {
                enc.restore(&copy2);
                enc.write_front(&ec_buf_copy);
                st.nsq = nsq_copy1.clone();
                st.last_gain_index = last_gain_index_copy2;
            }
            break;
        }
        if n_bits > max_bits {
            if !found_lower && iter >= 2 {
                ctrl.raise_lambda(st);
                found_upper = false;
                gid_upper = -1;
            } else {
                found_upper = true;
                n_bits_upper = n_bits;
                gain_mult_upper = gain_mult_q8 as i32;
                gid_upper = gid;
            }
        } else if n_bits < max_bits - bits_margin {
            found_lower = true;
            n_bits_lower = n_bits;
            gain_mult_lower = gain_mult_q8 as i32;
            if gid != gid_lower {
                gid_lower = gid;
                enc.save_state(&mut copy2);
                ec_buf_copy.clear();
                ec_buf_copy.extend_from_slice(enc.front());
                nsq_copy1 = st.nsq.clone();
                last_gain_index_copy2 = st.last_gain_index;
            }
        } else {
            break;
        }
        if !found_lower && n_bits > max_bits {
            let sl = st.subfr_length;
            for i in 0..st.nb_subfr {
                let sum: i32 = st.pulses[i * sl..(i + 1) * sl].iter().map(|&p| (p as i32).abs()).sum();
                if iter == 0 || (sum < best_sum[i] && !gain_lock[i]) {
                    best_sum[i] = sum;
                    best_gain_mult[i] = gain_mult_q8;
                } else {
                    gain_lock[i] = true;
                }
            }
        }
        if !(found_lower && found_upper) {
            gain_mult_q8 = if n_bits > max_bits {
                1024.min(gain_mult_q8 as i32 * 3 / 2)
            } else {
                64.max(gain_mult_q8 as i32 * 4 / 5)
            } as i16;
        } else {
            let mut g = gain_mult_lower
                + ((gain_mult_upper - gain_mult_lower) * (max_bits - n_bits_lower)) / (n_bits_upper - n_bits_lower);
            let hi = gain_mult_lower + ((gain_mult_upper - gain_mult_lower) >> 2);
            let lo = gain_mult_upper - ((gain_mult_upper - gain_mult_lower) >> 2);
            if g > hi {
                g = hi;
            } else if g < lo {
                g = lo;
            }
            gain_mult_q8 = g as i16;
        }
        let mut g_q16 = [0i32; MAX_NB_SUBFR];
        for i in 0..st.nb_subfr {
            let tmp = if gain_lock[i] { best_gain_mult[i] } else { gain_mult_q8 };
            g_q16[i] = lshift_sat32(smulwb(ctrl.gains_unq_q16()[i], tmp as i32), 8);
        }
        st.last_gain_index = ctrl.last_gain_index_prev();
        let nb = st.nb_subfr;
        super::gains::gains_quant(&mut st.indices.gains, &mut g_q16, &mut st.last_gain_index, cond_coding == 2, nb);
        gid = gains_id(&st.indices.gains, nb);
        ctrl.set_gains_q16(&g_q16, nb);
        iter += 1;
    }
}
