//! Encoder configuration: `control_codec.c` and `control_audio_bandwidth.c`.

use super::resample::DownResampler;
use super::state::{EncState, NsqState, LA_SHAPE_MS};
use crate::silk::define::{MAX_LPC_ORDER, MAX_NB_SUBFR};

const TRANSITION_FRAMES: i32 = 5120 / 20; // TRANSITION_TIME_MS / MAX_FRAME_LENGTH_MS
const LA_PITCH_MS: usize = 2;
const FIND_PITCH_LPC_WIN_MS: usize = 20 + (LA_PITCH_MS << 1);
const FIND_PITCH_LPC_WIN_MS_2_SF: usize = 10 + (LA_PITCH_MS << 1);

/// The fields of `silk_EncControlStruct` the encoder reads or writes.
#[derive(Clone, Debug, Default)]
pub(crate) struct EncControl {
    pub n_channels_api: usize,
    pub n_channels_internal: usize,
    pub api_sample_rate: i32,
    pub max_internal_sample_rate: i32,
    pub min_internal_sample_rate: i32,
    pub desired_internal_sample_rate: i32,
    pub payload_size_ms: i32,
    pub bit_rate: i32,
    pub packet_loss_percentage: i32,
    pub complexity: i32,
    pub use_in_band_fec: bool,
    pub lbrr_coded: bool,
    pub use_dtx: bool,
    pub use_cbr: bool,
    pub max_bits: i32,
    pub to_mono: bool,
    pub opus_can_switch: bool,
    pub reduced_dependency: bool,
    // outputs
    pub internal_sample_rate: i32,
    pub allow_bandwidth_switch: bool,
    pub in_wb_mode_without_variable_lp: bool,
    pub stereo_width_q14: i32,
    pub switch_ready: bool,
    pub signal_type: i32,
    pub offset: i32,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ControlError {
    PacketSize,
}

/// `silk_control_audio_bandwidth`.
fn control_audio_bandwidth(st: &mut EncState, c: &mut EncControl) -> usize {
    let mut orig_khz = st.fs_khz as i32;
    if orig_khz == 0 {
        orig_khz = st.s_lp.saved_fs_khz;
    }
    let mut fs_khz = orig_khz;
    let mut fs_hz = fs_khz * 1000;
    if fs_hz == 0 {
        fs_hz = st.desired_internal_fs_hz.min(st.api_fs_hz);
        fs_khz = fs_hz / 1000;
    } else if fs_hz > st.api_fs_hz || fs_hz > st.max_internal_fs_hz || fs_hz < st.min_internal_fs_hz {
        fs_hz = st.api_fs_hz.min(st.max_internal_fs_hz).max(st.min_internal_fs_hz);
        fs_khz = fs_hz / 1000;
    } else {
        if st.s_lp.transition_frame_no >= TRANSITION_FRAMES {
            st.s_lp.mode = 0;
        }
        if st.allow_bandwidth_switch || c.opus_can_switch {
            if orig_khz * 1000 > st.desired_internal_fs_hz {
                if st.s_lp.mode == 0 {
                    st.s_lp.transition_frame_no = TRANSITION_FRAMES;
                    st.s_lp.in_lp_state = [0; 2];
                }
                if c.opus_can_switch {
                    st.s_lp.mode = 0;
                    fs_khz = if orig_khz == 16 { 12 } else { 8 };
                } else if st.s_lp.transition_frame_no <= 0 {
                    c.switch_ready = true;
                    c.max_bits -= c.max_bits * 5 / (c.payload_size_ms + 5);
                } else {
                    st.s_lp.mode = -2;
                }
            } else if orig_khz * 1000 < st.desired_internal_fs_hz {
                if c.opus_can_switch {
                    fs_khz = if orig_khz == 8 { 12 } else { 16 };
                    st.s_lp.transition_frame_no = 0;
                    st.s_lp.in_lp_state = [0; 2];
                    st.s_lp.mode = 1;
                } else if st.s_lp.mode == 0 {
                    c.switch_ready = true;
                    c.max_bits -= c.max_bits * 5 / (c.payload_size_ms + 5);
                } else {
                    st.s_lp.mode = 1;
                }
            } else if st.s_lp.mode < 0 {
                st.s_lp.mode = 1;
            }
        }
    }
    fs_khz as usize
}

/// `silk_setup_resamplers`. A change of the internal rate resamples the buffered signal
/// (`x_buf`) from the old rate through the API rate to the new one, which also primes the
/// new resampler's state.
fn setup_resamplers(st: &mut EncState, fs_khz: usize) {
    if st.fs_khz != fs_khz || st.prev_api_fs_hz != st.api_fs_hz {
        if st.fs_khz == 0 {
            st.resampler = Some(DownResampler::new(fs_khz as i32 * 1000));
        } else {
            debug_assert_eq!(st.api_fs_hz, 48000);
            let buf_length_ms = (st.nb_subfr * 5) * 2 + LA_SHAPE_MS;
            let old_samples = buf_length_ms * st.fs_khz;
            let new_samples = buf_length_ms * fs_khz;
            let api_samples = buf_length_ms * 48;
            let mut x_fix = vec![0i16; old_samples.max(new_samples)];
            match &st.fix {
                // the fixed-point build resamples its int16 x_buf in place
                Some(f) => x_fix[..old_samples].copy_from_slice(&f.x_buf[..old_samples]),
                None => super::flp::float2short(&mut x_fix[..old_samples], &st.x_buf[..old_samples]),
            }
            // temporary resampling of the buffered data to the API rate
            let mut up = crate::silk::resampler::Resampler::new(st.fs_khz as i32 * 1000, st.api_fs_hz);
            let mut x_api = vec![0i16; api_samples];
            up.process(&mut x_api, &x_fix[..old_samples]);
            // the new resampler (API rate -> new internal rate) consumes the same data
            let mut down = DownResampler::new(fs_khz as i32 * 1000);
            down.process(&mut x_fix[..new_samples], &x_api);
            st.resampler = Some(down);
            match &mut st.fix {
                Some(f) => f.x_buf[..new_samples].copy_from_slice(&x_fix[..new_samples]),
                None => {
                    for (d, s) in st.x_buf[..new_samples].iter_mut().zip(&x_fix[..new_samples]) {
                        *d = *s as f32;
                    }
                }
            }
        }
    }
    st.prev_api_fs_hz = st.api_fs_hz;
}

/// `silk_setup_fs`.
fn setup_fs(st: &mut EncState, fs_khz: usize, packet_size_ms: i32) -> Result<(), ControlError> {
    let mut ret = Ok(());
    if packet_size_ms != st.packet_size_ms {
        if ![10, 20, 40, 60].contains(&packet_size_ms) {
            ret = Err(ControlError::PacketSize);
        }
        if packet_size_ms <= 10 {
            st.n_frames_per_packet = 1;
            st.nb_subfr = if packet_size_ms == 10 { 2 } else { 1 };
            st.frame_length = packet_size_ms as usize * fs_khz;
            st.pitch_lpc_win_length = FIND_PITCH_LPC_WIN_MS_2_SF * fs_khz;
        } else {
            st.n_frames_per_packet = (packet_size_ms / 20) as usize;
            st.nb_subfr = MAX_NB_SUBFR;
            st.frame_length = 20 * fs_khz;
            st.pitch_lpc_win_length = FIND_PITCH_LPC_WIN_MS * fs_khz;
        }
        st.packet_size_ms = packet_size_ms;
        st.target_rate_bps = 0;
    }
    if st.fs_khz != fs_khz {
        st.clear_shape();
        st.nsq = NsqState::new();
        st.prev_nlsfq_q15 = [0; MAX_LPC_ORDER];
        st.s_lp.in_lp_state = [0; 2];
        st.input_buf_ix = 0;
        st.n_frames_encoded = 0;
        st.target_rate_bps = 0;
        st.prev_lag = 100;
        st.first_frame_after_reset = true;
        st.last_gain_index = 10;
        st.nsq.lag_prev = 100;
        st.nsq.prev_gain_q16 = 65536;
        st.prev_signal_type = 0;
        st.fs_khz = fs_khz;
        st.predict_lpc_order = if fs_khz == 16 { 16 } else { 10 };
        st.subfr_length = 5 * fs_khz;
        st.frame_length = st.subfr_length * st.nb_subfr;
        st.ltp_mem_length = 20 * fs_khz;
        st.la_pitch = LA_PITCH_MS * fs_khz;
        st.max_pitch_lag = 18 * fs_khz;
        st.pitch_lpc_win_length =
            if st.nb_subfr == MAX_NB_SUBFR { FIND_PITCH_LPC_WIN_MS } else { FIND_PITCH_LPC_WIN_MS_2_SF } * fs_khz;
    }
    ret
}

/// `silk_setup_complexity`.
fn setup_complexity(st: &mut EncState, complexity: i32) {
    let fs = st.fs_khz;
    let warp = fs as i32 * 983;
    // (pe complexity, threshold_q16, pitch lpc order, shaping order, la_shape ms, dd states, interp, survivors, warping)
    let (pc, thr, plo, slo, la, dd, interp, surv, w) = match complexity {
        i32::MIN..=0 => (0, 52429, 6, 12, 3, 1, false, 2, 0),
        1 => (1, 49807, 8, 14, 5, 1, false, 3, 0),
        2 => (0, 52429, 6, 12, 3, 2, false, 2, 0),
        3 => (1, 49807, 8, 14, 5, 2, false, 4, 0),
        4 | 5 => (1, 48497, 10, 16, 5, 2, true, 6, warp),
        6 | 7 => (1, 47186, 12, 20, 5, 3, true, 8, warp),
        _ => (2, 45875, 16, 24, 5, 4, true, 16, warp),
    };
    st.pitch_estimation_complexity = pc;
    st.pitch_estimation_threshold_q16 = thr;
    st.pitch_estimation_lpc_order = plo.min(st.predict_lpc_order);
    st.shaping_lpc_order = slo;
    st.la_shape = la * fs;
    st.n_states_delayed_decision = dd;
    st.use_interpolated_nlsfs = interp;
    st.nlsf_msvq_survivors = surv;
    st.warping_q16 = w;
    st.shape_win_length = 5 * fs + 2 * st.la_shape;
    st.complexity = complexity;
}

/// `silk_setup_LBRR`.
fn setup_lbrr(st: &mut EncState, c: &EncControl) {
    let prev = st.lbrr_enabled;
    st.lbrr_enabled = c.lbrr_coded;
    if st.lbrr_enabled {
        st.lbrr_gain_increases = if !prev { 7 } else { (7 - crate::silk::fixed::smulwb(st.packet_loss_perc, 13107)).max(3) };
    }
}

/// `silk_control_encoder`.
pub(crate) fn control_encoder(
    st: &mut EncState,
    c: &mut EncControl,
    allow_bw_switch: bool,
    channel_nb: usize,
    force_fs_khz: usize,
) -> Result<(), ControlError> {
    st.use_dtx = c.use_dtx;
    st.use_cbr = c.use_cbr;
    st.api_fs_hz = c.api_sample_rate;
    st.max_internal_fs_hz = c.max_internal_sample_rate;
    st.min_internal_fs_hz = c.min_internal_sample_rate;
    st.desired_internal_fs_hz = c.desired_internal_sample_rate;
    st.use_inband_fec = c.use_in_band_fec;
    st.n_channels_api = c.n_channels_api;
    st.n_channels_internal = c.n_channels_internal;
    st.allow_bandwidth_switch = allow_bw_switch;
    st.channel_nb = channel_nb;
    if st.controlled_since_last_payload && !st.prefill_flag {
        if st.api_fs_hz != st.prev_api_fs_hz && st.fs_khz > 0 {
            setup_resamplers(st, st.fs_khz);
        }
        return Ok(());
    }
    let mut fs_khz = control_audio_bandwidth(st, c);
    if force_fs_khz != 0 {
        fs_khz = force_fs_khz;
    }
    setup_resamplers(st, fs_khz);
    let r = setup_fs(st, fs_khz, c.payload_size_ms);
    setup_complexity(st, c.complexity);
    st.packet_loss_perc = c.packet_loss_percentage;
    setup_lbrr(st, c);
    st.controlled_since_last_payload = true;
    let _ = LA_SHAPE_MS;
    r
}
