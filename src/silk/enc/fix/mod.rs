//! Fixed-point SILK analysis: a port of libopus's `silk/fixed/*` encoder files, bit-exact
//! with libopus 1.6.1 built with `OPUS_FIXED_POINT` at the SILK layer
//! (docs/FIXED_SILK_PLAN.md; reference `tools/silk_ref.c`, `enc_sweep.sh silk-fix`).
//!
//! Selected per encoder by `EncState::fix` (`OpusEncoder::set_silk_fixed`). Shared with the
//! float analysis: VAD, NSQ, NLSF and LTP quantisation, gain quantisation, entropy coding,
//! stereo and the resampler; `frame::rate_loop` is the one rate loop of both builds.
//!
//! Files: `pitch` (pitch analysis), `shape` (noise shaping), `lpc` (Burg, `find_LPC`), `ltp`
//! (LTP, `find_pred_coefs`), `gains` (`process_gains`), `sigproc` (integer kernels).

pub(crate) mod gains;
pub(crate) mod lpc;
pub(crate) mod ltp;
#[cfg(target_arch = "aarch64")]
pub(crate) mod neon;
pub(crate) mod pitch;
pub(crate) mod shape;
pub(crate) mod sigproc;

use super::frame::{rate_loop, RateCtrl};
use super::nsq::NsqParams;
use super::state::{EncState, LA_SHAPE_MS, MAX_SHAPE_LPC_ORDER};
use crate::rangecoder::enc::RangeEncoder;
use crate::silk::define::{LTP_ORDER, MAX_LPC_ORDER, MAX_NB_SUBFR};

/// `silk_encoder_control_FIX`.
#[derive(Clone)]
pub(crate) struct EncCtrlFix {
    // prediction and coding parameters
    pub gains_q16: [i32; MAX_NB_SUBFR],
    pub pred_coef_q12: [[i16; MAX_LPC_ORDER]; 2],
    pub ltp_coef_q14: [i16; LTP_ORDER * MAX_NB_SUBFR],
    pub ltp_scale_q14: i32,
    pub pitch_l: [i32; MAX_NB_SUBFR],
    // noise shaping parameters
    pub ar_q13: [i16; MAX_NB_SUBFR * MAX_SHAPE_LPC_ORDER],
    /// Two int16 coefficients per value: LF_AR in the high half, LF_MA in the low one.
    pub lf_shp_q14: [i32; MAX_NB_SUBFR],
    pub tilt_q14: [i32; MAX_NB_SUBFR],
    pub harm_shape_gain_q14: [i32; MAX_NB_SUBFR],
    pub lambda_q10: i32,
    #[allow(dead_code)] // set and read by the analysis (F2-F5)
    pub input_quality_q14: i32,
    #[allow(dead_code)] // set and read by the analysis (F2-F5)
    pub coding_quality_q14: i32,
    // measures
    #[allow(dead_code)] // set and read by the analysis (F2-F5)
    pub pred_gain_q16: i32,
    #[allow(dead_code)] // set and read by the analysis (F2-F5)
    pub ltp_red_cod_gain_q7: i32,
    #[allow(dead_code)] // set and read by the analysis (F2-F5)
    pub res_nrg: [i32; MAX_NB_SUBFR],
    #[allow(dead_code)] // set and read by the analysis (F2-F5)
    pub res_nrg_q: [i32; MAX_NB_SUBFR],
    // CBR
    pub gains_unq_q16: [i32; MAX_NB_SUBFR],
    pub last_gain_index_prev: i8,
}

impl EncCtrlFix {
    pub fn new() -> Self {
        EncCtrlFix {
            gains_q16: [0; MAX_NB_SUBFR],
            pred_coef_q12: [[0; MAX_LPC_ORDER]; 2],
            ltp_coef_q14: [0; LTP_ORDER * MAX_NB_SUBFR],
            ltp_scale_q14: 0,
            pitch_l: [0; MAX_NB_SUBFR],
            ar_q13: [0; MAX_NB_SUBFR * MAX_SHAPE_LPC_ORDER],
            lf_shp_q14: [0; MAX_NB_SUBFR],
            tilt_q14: [0; MAX_NB_SUBFR],
            harm_shape_gain_q14: [0; MAX_NB_SUBFR],
            lambda_q10: 0,
            input_quality_q14: 0,
            coding_quality_q14: 0,
            pred_gain_q16: 0,
            ltp_red_cod_gain_q7: 0,
            res_nrg: [0; MAX_NB_SUBFR],
            res_nrg_q: [0; MAX_NB_SUBFR],
            gains_unq_q16: [0; MAX_NB_SUBFR],
            last_gain_index_prev: 0,
        }
    }
}

impl RateCtrl for EncCtrlFix {
    /// `silk_encode_frame_FIX` passes its control fields to `silk_NSQ(_del_dec)` as they are.
    fn nsq_params(&self, _st: &EncState) -> NsqParams {
        let mut pred_coef_q12 = [0i16; 2 * MAX_LPC_ORDER];
        pred_coef_q12[..MAX_LPC_ORDER].copy_from_slice(&self.pred_coef_q12[0]);
        pred_coef_q12[MAX_LPC_ORDER..].copy_from_slice(&self.pred_coef_q12[1]);
        NsqParams {
            pred_coef_q12,
            ltp_coef_q14: self.ltp_coef_q14,
            ar_q13: self.ar_q13,
            harm_shape_gain_q14: self.harm_shape_gain_q14,
            tilt_q14: self.tilt_q14,
            lf_shp_q14: self.lf_shp_q14,
            gains_q16: self.gains_q16,
            pitch_l: self.pitch_l,
            lambda_q10: self.lambda_q10,
            ltp_scale_q14: self.ltp_scale_q14,
        }
    }
    fn gains_unq_q16(&self) -> &[i32; MAX_NB_SUBFR] {
        &self.gains_unq_q16
    }
    fn last_gain_index_prev(&self) -> i8 {
        self.last_gain_index_prev
    }
    /// `silk_ADD_RSHIFT32( Lambda_Q10, Lambda_Q10, 1 )`: unlike the float build, no floor of
    /// 1.5 and `quantOffsetType` is left alone.
    fn raise_lambda(&mut self, _st: &mut EncState) {
        self.lambda_q10 = self.lambda_q10.wrapping_add(self.lambda_q10 >> 1);
    }
    fn set_gains_q16(&mut self, g_q16: &[i32; MAX_NB_SUBFR], nb_subfr: usize) {
        self.gains_q16[..nb_subfr].copy_from_slice(&g_q16[..nb_subfr]);
    }
}

/// `silk_encode_frame_FIX` (LBRR not ported, as in the float build).
pub(crate) fn encode_frame(
    st: &mut EncState,
    enc: &mut RangeEncoder,
    cond_coding: i32,
    max_bits: i32,
    use_cbr: bool,
) -> i32 {
    let mut ctrl = EncCtrlFix::new();
    analyze(st, &mut ctrl, cond_coding);
    if !st.prefill_flag {
        let xf = st.ltp_mem_length;
        let f = st.fix.as_ref().expect("fixed-point state");
        let mut x16 = [0i16; crate::silk::define::MAX_FRAME_LENGTH];
        x16[..st.frame_length].copy_from_slice(&f.x_buf[xf..xf + st.frame_length]);
        rate_loop(st, enc, &mut ctrl, &x16, cond_coding, max_bits, use_cbr);
    }
    finish(st, &ctrl);
    if st.prefill_flag {
        return 0;
    }
    (enc.tell() + 7) >> 3
}

/// Input staging and the analysis half of `silk_encode_frame_FIX`.
pub(crate) fn analyze(st: &mut EncState, ctrl: &mut EncCtrlFix, cond_coding: i32) {
    stage(st);
    if st.prefill_flag {
        return;
    }
    let lm = st.ltp_mem_length; // x_frame offset in x_buf
    let la = st.la_shape;
    let x = st.fix.as_ref().expect("fixed-point state").x_buf;
    let mut res_pitch = [0i16; 2 * crate::silk::define::MAX_FRAME_LENGTH + 32];
    pitch::find_pitch_lags(st, ctrl, &mut res_pitch, &x);
    shape::noise_shape_analysis(st, ctrl, &res_pitch[lm..], &x[lm - la..]);
    ltp::find_pred_coefs(st, ctrl, &res_pitch, lm, &x, lm, cond_coding);
    let unscaled = if st.fix.as_ref().is_some_and(|f| f.gain_correction) && gains::may_need_correction(st, ctrl) {
        Some(ltp::res_nrg_unscaled(st, ctrl, &x, lm))
    } else {
        None
    };
    let n = gains::process_gains(st, ctrl, cond_coding, unscaled.as_ref());
    if let Some(f) = st.fix.as_mut() {
        f.gains_corrected += n;
    }
}

/// The start of `silk_encode_frame_FIX`: seed, LP variable cutoff, the int16 frame into
/// `x_buf` (no float conversion and no anti-denormal offsets).
pub(crate) fn stage(st: &mut EncState) {
    st.indices.seed = (st.frame_counter & 3) as i8;
    st.frame_counter = st.frame_counter.wrapping_add(1);
    let fl = st.frame_length;
    let xf = st.ltp_mem_length;
    // smooth internal-rate transitions
    super::sigproc::lp_variable_cutoff(&mut st.s_lp, &mut st.input_buf[1..1 + fl]);
    let la = LA_SHAPE_MS * st.fs_khz;
    let f = st.fix.as_mut().expect("fixed-point state");
    f.x_buf[xf + la..xf + la + fl].copy_from_slice(&st.input_buf[1..1 + fl]);
}

/// End of `silk_encode_frame_FIX`: shift `x_buf`, update the frame history.
pub(crate) fn finish(st: &mut EncState, ctrl: &EncCtrlFix) {
    let fl = st.frame_length;
    let n = st.ltp_mem_length + LA_SHAPE_MS * st.fs_khz;
    let f = st.fix.as_mut().expect("fixed-point state");
    f.x_buf.copy_within(fl..fl + n, 0);
    if st.prefill_flag {
        return;
    }
    st.prev_lag = ctrl.pitch_l[st.nb_subfr - 1];
    st.prev_signal_type = st.indices.signal_type;
    st.first_frame_after_reset = false;
}

#[cfg(test)]
mod tests {
    use crate::rangecoder::enc::RangeEncoder;
    use crate::silk::enc::control::EncControl;
    use crate::silk::enc::enc_api::SilkEncoder;

    /// Tone + noise at 48 kHz with 25 ms of digital silence from 10 ms into the 3rd of every
    /// 4 frames (20 ms), int16 values as f32 / 32768.
    fn gap_signal() -> Vec<f32> {
        let mut seed = 3u32;
        (0..48000 * 6)
            .map(|n| {
                if (2400..3600).contains(&(n % 3840)) {
                    return 0.0;
                }
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = ((seed >> 16) as f64 / 65536.0 - 0.5) * 8000.0;
                let t = n as f64 / 48000.0;
                let tone = 8000.0
                    * (2.0 * std::f64::consts::PI * 180.0 * t).sin()
                    * (0.6 + 0.4 * (6.0 * std::f64::consts::PI * t).sin());
                (tone + noise).clamp(-32768.0, 32767.0).round() as f32 / 32768.0
            })
            .collect()
    }

    /// SILK-layer encode (8 kHz internal, 20 ms, c10, 5 kb/s VBR, mono): payloads and the
    /// number of corrected gains.
    fn encode(x: &[f32], fixed: bool, correction: bool) -> (Vec<u8>, u32) {
        let mut e = SilkEncoder::new_with(fixed);
        e.set_gain_correction(correction);
        let mut c = EncControl::default();
        let mut out = Vec::new();
        for f in x.as_chunks::<960>().0 {
            c.n_channels_api = 1;
            c.n_channels_internal = 1;
            c.api_sample_rate = 48000;
            c.max_internal_sample_rate = 8000;
            c.min_internal_sample_rate = 8000;
            c.desired_internal_sample_rate = 8000;
            c.payload_size_ms = 20;
            c.bit_rate = 5000;
            c.complexity = 10;
            c.max_bits = 1275 * 8;
            let mut enc = RangeEncoder::new(1275);
            e.encode(&mut c, f, 960, &mut enc, 0, -1).unwrap();
            enc.done();
            out.extend_from_slice(enc.front());
        }
        (out, e.gains_corrected())
    }

    /// Fast mode's gain correction (no libopus build has it): it triggers on loud subframes
    /// next to digital silence at a low SNR, and does nothing when off or with the float
    /// analysis.
    #[test]
    fn gain_correction_triggers() {
        let x = gap_signal();
        let (plain, n0) = encode(&x, true, false);
        let (_, n1) = encode(&x, true, true);
        assert_eq!(n0, 0);
        assert!(n1 > 0, "the correction never triggered");
        // off: the packets of the fixed analysis alone, whatever the flag history
        assert_eq!(encode(&x, true, false).0, plain);
        assert_eq!(encode(&x, false, true).1, 0);
    }
}
