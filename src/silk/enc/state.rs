//! Encoder state (`silk_encoder_state` + `silk_encoder_state_FLP`), the
//! per-frame control struct (`silk_encoder_control_FLP`) and the NSQ state.

use super::resample::DownResampler;
use super::vad::Vad;
use crate::silk::decoder::{Indices};
use crate::silk::define::{LTP_ORDER, MAX_FRAME_LENGTH, MAX_LPC_ORDER, MAX_NB_SUBFR, MAX_SUB_FRAME_LENGTH};

pub(crate) const MAX_FRAMES_PER_PACKET: usize = 3;
pub(crate) const MAX_SHAPE_LPC_ORDER: usize = 24;
pub(crate) const LA_SHAPE_MS: usize = 5;
pub(crate) const LA_SHAPE_MAX: usize = LA_SHAPE_MS * 16;
pub(crate) const NSQ_LPC_BUF_LENGTH: usize = MAX_LPC_ORDER;
#[allow(dead_code)] // mirrors the libopus constant
pub(crate) const TYPE_UNVOICED: i8 = 1;

/// `silk_nsq_state`.
#[derive(Clone)]
pub(crate) struct NsqState {
    pub xq: [i16; 2 * MAX_FRAME_LENGTH],
    pub s_ltp_shp_q14: [i32; 2 * MAX_FRAME_LENGTH],
    pub s_lpc_q14: [i32; MAX_SUB_FRAME_LENGTH + NSQ_LPC_BUF_LENGTH],
    pub s_ar2_q14: [i32; MAX_SHAPE_LPC_ORDER],
    pub s_lf_ar_shp_q14: i32,
    pub s_diff_shp_q14: i32,
    pub lag_prev: i32,
    pub s_ltp_buf_idx: i32,
    pub s_ltp_shp_buf_idx: i32,
    pub rand_seed: i32,
    pub prev_gain_q16: i32,
    pub rewhite_flag: i32,
}

impl NsqState {
    pub fn new() -> Self {
        NsqState {
            xq: [0; 2 * MAX_FRAME_LENGTH],
            s_ltp_shp_q14: [0; 2 * MAX_FRAME_LENGTH],
            s_lpc_q14: [0; MAX_SUB_FRAME_LENGTH + NSQ_LPC_BUF_LENGTH],
            s_ar2_q14: [0; MAX_SHAPE_LPC_ORDER],
            s_lf_ar_shp_q14: 0,
            s_diff_shp_q14: 0,
            lag_prev: 0,
            s_ltp_buf_idx: 0,
            s_ltp_shp_buf_idx: 0,
            rand_seed: 0,
            prev_gain_q16: 0,
            rewhite_flag: 0,
        }
    }
}

/// `silk_LP_state`.
#[derive(Clone, Default)]
pub(crate) struct LpState {
    pub in_lp_state: [i32; 2],
    pub transition_frame_no: i32,
    pub mode: i32,
    pub saved_fs_khz: i32,
}

/// `silk_encoder_state_FLP` (common part flattened in).
#[derive(Clone)]
pub(crate) struct EncState {
    pub variable_hp_smth1_q15: i32,
    #[allow(dead_code)] // kept so the state mirrors libopus's
    pub variable_hp_smth2_q15: i32,
    pub s_lp: LpState,
    pub vad: Vad,
    pub nsq: NsqState,
    pub prev_nlsfq_q15: [i16; MAX_LPC_ORDER],
    pub speech_activity_q8: i32,
    #[allow(dead_code)] // kept so the state mirrors libopus's
    pub lbrr_prev_last_gain_index: i8,
    pub prev_signal_type: i8,
    pub prev_lag: i32,
    pub pitch_lpc_win_length: usize,
    pub max_pitch_lag: usize,
    pub api_fs_hz: i32,
    pub prev_api_fs_hz: i32,
    pub max_internal_fs_hz: i32,
    pub min_internal_fs_hz: i32,
    pub desired_internal_fs_hz: i32,
    pub fs_khz: usize,
    pub nb_subfr: usize,
    pub frame_length: usize,
    pub subfr_length: usize,
    pub ltp_mem_length: usize,
    pub la_pitch: usize,
    pub la_shape: usize,
    pub shape_win_length: usize,
    pub target_rate_bps: i32,
    pub packet_size_ms: i32,
    pub packet_loss_perc: i32,
    pub frame_counter: i32,
    pub complexity: i32,
    pub n_states_delayed_decision: usize,
    pub use_interpolated_nlsfs: bool,
    pub shaping_lpc_order: usize,
    pub predict_lpc_order: usize,
    pub pitch_estimation_complexity: usize,
    pub pitch_estimation_lpc_order: usize,
    pub pitch_estimation_threshold_q16: i32,
    pub sum_log_gain_q7: i32,
    pub nlsf_msvq_survivors: usize,
    pub first_frame_after_reset: bool,
    pub controlled_since_last_payload: bool,
    pub warping_q16: i32,
    pub use_cbr: bool,
    pub prefill_flag: bool,
    pub input_quality_bands_q15: [i32; 4],
    pub input_tilt_q15: i32,
    pub snr_db_q7: i32,
    pub vad_flags: [i8; MAX_FRAMES_PER_PACKET],
    pub lbrr_flag: i8,
    pub lbrr_flags: [i32; MAX_FRAMES_PER_PACKET],
    pub indices: Indices,
    pub pulses: [i8; MAX_FRAME_LENGTH],
    pub input_buf: [i16; MAX_FRAME_LENGTH + 2],
    pub input_buf_ix: usize,
    pub n_frames_per_packet: usize,
    pub n_frames_encoded: usize,
    pub n_channels_api: usize,
    pub n_channels_internal: usize,
    pub channel_nb: usize,
    pub allow_bandwidth_switch: bool,
    pub ec_prev_signal_type: i8,
    pub ec_prev_lag_index: i16,
    pub resampler: Option<DownResampler>,
    pub use_dtx: bool,
    pub in_dtx: bool,
    pub no_speech_counter: i32,
    pub use_inband_fec: bool,
    pub lbrr_enabled: bool,
    pub lbrr_gain_increases: i32,
    #[allow(dead_code)] // kept so the state mirrors libopus's
    pub indices_lbrr: [Indices; MAX_FRAMES_PER_PACKET],
    #[allow(dead_code)] // kept so the state mirrors libopus's
    pub pulses_lbrr: [[i8; MAX_FRAME_LENGTH]; MAX_FRAMES_PER_PACKET],
    // silk_shape_state_FLP
    pub last_gain_index: i8,
    pub harm_shape_gain_smth: f32,
    pub tilt_smth: f32,
    // silk_encoder_state_FLP
    pub x_buf: [f32; 2 * MAX_FRAME_LENGTH + LA_SHAPE_MAX],
    pub ltp_corr: f32,
    /// The fixed-point analysis (`set_silk_fixed`, docs/FIXED_SILK_PLAN.md): its own
    /// shape state and `x_buf`. `Some` selects `fix::encode_frame` for every frame; the
    /// float fields above are then unused. Chosen when the state is created, never mid-stream.
    pub fix: Option<Box<FixState>>,
}

/// `silk_shape_state_FIX` (but `LastGainIndex`, shared as `last_gain_index`) and the
/// fixed-point fields of `silk_encoder_state_FIX`.
#[derive(Clone)]
pub(crate) struct FixState {
    pub harm_boost_smth_q16: i32,
    pub harm_shape_gain_smth_q16: i32,
    pub tilt_smth_q16: i32,
    pub x_buf: [i16; 2 * MAX_FRAME_LENGTH + LA_SHAPE_MAX],
    pub ltp_corr_q15: i32,
    /// Fast mode: the gain correction of `fix::gains::process_gains` (not in libopus).
    pub gain_correction: bool,
    /// Subframes whose gain that correction lowered (tests and dev tools).
    pub gains_corrected: u32,
}

impl FixState {
    pub fn new() -> Self {
        FixState {
            harm_boost_smth_q16: 0,
            harm_shape_gain_smth_q16: 0,
            tilt_smth_q16: 0,
            x_buf: [0; 2 * MAX_FRAME_LENGTH + LA_SHAPE_MAX],
            ltp_corr_q15: 0,
            gain_correction: false,
            gains_corrected: 0,
        }
    }
}

impl EncState {
    /// `silk_init_encoder`.
    pub fn new() -> Self {
        let hp = (super::sigproc::lin2log(60 << 16) - (16 << 7)) << 8;
        EncState {
            variable_hp_smth1_q15: hp,
            variable_hp_smth2_q15: hp,
            s_lp: LpState::default(),
            vad: Vad::new(),
            nsq: NsqState::new(),
            prev_nlsfq_q15: [0; MAX_LPC_ORDER],
            speech_activity_q8: 0,
            lbrr_prev_last_gain_index: 0,
            prev_signal_type: 0,
            prev_lag: 0,
            pitch_lpc_win_length: 0,
            max_pitch_lag: 0,
            api_fs_hz: 0,
            prev_api_fs_hz: 0,
            max_internal_fs_hz: 0,
            min_internal_fs_hz: 0,
            desired_internal_fs_hz: 0,
            fs_khz: 0,
            nb_subfr: 0,
            frame_length: 0,
            subfr_length: 0,
            ltp_mem_length: 0,
            la_pitch: 0,
            la_shape: 0,
            shape_win_length: 0,
            target_rate_bps: 0,
            packet_size_ms: 0,
            packet_loss_perc: 0,
            frame_counter: 0,
            complexity: 0,
            n_states_delayed_decision: 0,
            use_interpolated_nlsfs: false,
            shaping_lpc_order: 0,
            predict_lpc_order: 0,
            pitch_estimation_complexity: 0,
            pitch_estimation_lpc_order: 0,
            pitch_estimation_threshold_q16: 0,
            sum_log_gain_q7: 0,
            nlsf_msvq_survivors: 0,
            first_frame_after_reset: true,
            controlled_since_last_payload: false,
            warping_q16: 0,
            use_cbr: false,
            prefill_flag: false,
            input_quality_bands_q15: [0; 4],
            input_tilt_q15: 0,
            snr_db_q7: 0,
            vad_flags: [0; MAX_FRAMES_PER_PACKET],
            lbrr_flag: 0,
            lbrr_flags: [0; MAX_FRAMES_PER_PACKET],
            indices: Indices::default(),
            pulses: [0; MAX_FRAME_LENGTH],
            input_buf: [0; MAX_FRAME_LENGTH + 2],
            input_buf_ix: 0,
            n_frames_per_packet: 0,
            n_frames_encoded: 0,
            n_channels_api: 0,
            n_channels_internal: 0,
            channel_nb: 0,
            allow_bandwidth_switch: false,
            ec_prev_signal_type: 0,
            ec_prev_lag_index: 0,
            resampler: None,
            use_dtx: false,
            in_dtx: false,
            no_speech_counter: 0,
            use_inband_fec: false,
            lbrr_enabled: false,
            lbrr_gain_increases: 0,
            indices_lbrr: [Indices::default(); MAX_FRAMES_PER_PACKET],
            pulses_lbrr: [[0; MAX_FRAME_LENGTH]; MAX_FRAMES_PER_PACKET],
            last_gain_index: 0,
            harm_shape_gain_smth: 0.0,
            tilt_smth: 0.0,
            x_buf: [0.0; 2 * MAX_FRAME_LENGTH + LA_SHAPE_MAX],
            ltp_corr: 0.0,
            fix: None,
        }
    }

    /// `silk_init_encoder` with the float (`fixed == false`) or the fixed-point analysis.
    pub fn new_with(fixed: bool) -> Self {
        let mut st = Self::new();
        if fixed {
            st.fix = Some(Box::new(FixState::new()));
        }
        st
    }

    /// `silk_memset( &psEnc->sShape, 0, ... )` of either build.
    pub fn clear_shape(&mut self) {
        self.last_gain_index = 0;
        self.harm_shape_gain_smth = 0.0;
        self.tilt_smth = 0.0;
        if let Some(f) = &mut self.fix {
            f.harm_boost_smth_q16 = 0;
            f.harm_shape_gain_smth_q16 = 0;
            f.tilt_smth_q16 = 0;
        }
    }
}

/// `silk_encoder_control_FLP`.
#[derive(Clone)]
pub(crate) struct EncCtrl {
    pub gains: [f32; MAX_NB_SUBFR],
    pub pred_coef: [[f32; MAX_LPC_ORDER]; 2],
    pub ltp_coef: [f32; LTP_ORDER * MAX_NB_SUBFR],
    pub ltp_scale: f32,
    pub pitch_l: [i32; MAX_NB_SUBFR],
    pub ar: [f32; MAX_NB_SUBFR * MAX_SHAPE_LPC_ORDER],
    pub lf_ma_shp: [f32; MAX_NB_SUBFR],
    pub lf_ar_shp: [f32; MAX_NB_SUBFR],
    pub tilt: [f32; MAX_NB_SUBFR],
    pub harm_shape_gain: [f32; MAX_NB_SUBFR],
    pub lambda: f32,
    pub input_quality: f32,
    pub coding_quality: f32,
    pub pred_gain: f32,
    pub ltp_red_cod_gain: f32,
    pub res_nrg: [f32; MAX_NB_SUBFR],
    pub gains_unq_q16: [i32; MAX_NB_SUBFR],
    pub last_gain_index_prev: i8,
}

impl EncCtrl {
    pub fn new() -> Self {
        EncCtrl {
            gains: [0.0; MAX_NB_SUBFR],
            pred_coef: [[0.0; MAX_LPC_ORDER]; 2],
            ltp_coef: [0.0; LTP_ORDER * MAX_NB_SUBFR],
            ltp_scale: 0.0,
            pitch_l: [0; MAX_NB_SUBFR],
            ar: [0.0; MAX_NB_SUBFR * MAX_SHAPE_LPC_ORDER],
            lf_ma_shp: [0.0; MAX_NB_SUBFR],
            lf_ar_shp: [0.0; MAX_NB_SUBFR],
            tilt: [0.0; MAX_NB_SUBFR],
            harm_shape_gain: [0.0; MAX_NB_SUBFR],
            lambda: 0.0,
            input_quality: 0.0,
            coding_quality: 0.0,
            pred_gain: 0.0,
            ltp_red_cod_gain: 0.0,
            res_nrg: [0.0; MAX_NB_SUBFR],
            gains_unq_q16: [0; MAX_NB_SUBFR],
            last_gain_index_prev: 0,
        }
    }
}
