//! `enc_API.c` (`silk_Encode`, mono) and `HP_variable_cutoff.c`.

use super::control::{control_encoder, ControlError, EncControl};
use super::frame::{do_vad, encode_frame};
use super::shape::control_snr;
use super::sigproc::lin2log;
use super::state::{EncState, NsqState};
use super::stereo::{self, lr_to_ms, StereoEncState};
use crate::rangecoder::enc::RangeEncoder;
use crate::silk::define::{MAX_FRAME_LENGTH, MAX_LPC_ORDER};
use crate::silk::fixed::{rshift_round, smlawb, smulbb, smulwb};
use crate::silk::tables::QUANTIZATION_OFFSETS_Q10;

const BITRESERVOIR_DECAY_TIME_MS: i32 = 500;

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum SilkError {
    InvalidNoOfSamples,
    Control(ControlError),
}

/// `FLOAT2INT16`.
fn float2int16(x: f32) -> i16 {
    let mut v = x * 32768.0f32;
    v = if v > -32768.0f32 { v } else { -32768.0f32 };
    v = if v < 32767.0f32 { v } else { 32767.0f32 };
    super::flp::float2int(v) as i16
}

/// `silk_encoder`: one or two internal channels.
pub(crate) struct SilkEncoder {
    pub st: EncState,
    /// `state_Fxx[1]`: the side channel (always allocated, only used when two
    /// internal channels are coded).
    pub st1: Box<EncState>,
    stereo: StereoEncState,
    n_bits_exceeded: i32,
    n_bits_used_lbrr: i32,
    time_since_switch_allowed_ms: i32,
    allow_bandwidth_switch: bool,
    n_channels_api: usize,
    n_channels_internal: usize,
    n_prev_channels_internal: usize,
    prev_decode_only_middle: i8,
    /// Fixed-point analysis (`EncState::fix`) for every channel state this encoder creates.
    fixed: bool,
    /// The fast preset's gain correction in that analysis (`FixState::gain_correction`).
    gain_correction: bool,
}

impl SilkEncoder {
    /// A fresh channel state of this encoder's analysis.
    fn new_state(&self) -> EncState {
        let mut st = EncState::new_with(self.fixed);
        if let Some(f) = st.fix.as_mut() {
            f.gain_correction = self.gain_correction;
        }
        st
    }

    /// The fast preset's gain correction in the fixed-point analysis (no-op with the float one).
    pub(crate) fn set_gain_correction(&mut self, on: bool) {
        self.gain_correction = on;
        for st in [&mut self.st, &mut *self.st1] {
            if let Some(f) = st.fix.as_mut() {
                f.gain_correction = on;
            }
        }
    }

    /// Subframes whose gain the correction lowered, over both channels (dev tools, tests).
    #[allow(dead_code)]
    pub(crate) fn gains_corrected(&self) -> u32 {
        [&self.st, &*self.st1].iter().filter_map(|s| s.fix.as_ref()).map(|f| f.gains_corrected).sum()
    }

    /// `silk_InitEncoder` of the float build (`fixed == false`) or of the fixed-point one
    /// (docs/FIXED_SILK_PLAN.md; analysis not ported yet, see `fix`).
    pub(crate) fn new_with(fixed: bool) -> Self {
        SilkEncoder {
            st: EncState::new_with(fixed),
            st1: Box::new(EncState::new_with(fixed)),
            stereo: StereoEncState::default(),
            n_bits_exceeded: 0,
            n_bits_used_lbrr: 0,
            time_since_switch_allowed_ms: 0,
            allow_bandwidth_switch: false,
            n_channels_api: 1,
            n_channels_internal: 1,
            n_prev_channels_internal: 0,
            prev_decode_only_middle: 0,
            fixed,
            gain_correction: false,
        }
    }

    fn chan(&mut self, n: usize) -> &mut EncState {
        if n == 0 {
            &mut self.st
        } else {
            &mut self.st1
        }
    }

    /// `silk_HP_variable_cutoff`.
    fn hp_variable_cutoff(&mut self) {
        let st = &mut self.st;
        if st.prev_signal_type == 2 {
            let pitch_freq_hz_q16 = (((st.fs_khz as i32) * 1000) << 16) / st.prev_lag;
            let mut pitch_freq_log_q7 = lin2log(pitch_freq_hz_q16) - (16 << 7);
            let quality_q15 = st.input_quality_bands_q15[0];
            let min_log = lin2log(60 << 16) - (16 << 7);
            pitch_freq_log_q7 =
                smlawb(pitch_freq_log_q7, smulwb((-quality_q15) << 2, quality_q15), pitch_freq_log_q7 - min_log);
            let mut delta_freq_q7 = pitch_freq_log_q7 - (st.variable_hp_smth1_q15 >> 8);
            if delta_freq_q7 < 0 {
                delta_freq_q7 *= 3;
            }
            delta_freq_q7 = delta_freq_q7.clamp(-51, 51);
            st.variable_hp_smth1_q15 =
                smlawb(st.variable_hp_smth1_q15, smulbb(st.speech_activity_q8, delta_freq_q7), 6554);
            st.variable_hp_smth1_q15 = st.variable_hp_smth1_q15.clamp(lin2log(60) << 8, lin2log(100) << 8);
        }
    }

    /// `silk_Encode`; returns `nBytesOut`. `samples` holds
    /// `n_samples_in * n_channels_api` floats at the API rate.
    pub(crate) fn encode(
        &mut self,
        c: &mut EncControl,
        samples: &[f32],
        n_samples_in: usize,
        enc: &mut RangeEncoder,
        prefill: i32,
        activity: i32,
    ) -> Result<i32, SilkError> {
        let (nch_api, nch_int) = (c.n_channels_api, c.n_channels_internal);
        if c.reduced_dependency {
            for n in 0..nch_api {
                self.chan(n).first_frame_after_reset = true;
            }
        }
        for n in 0..nch_api {
            self.chan(n).n_frames_encoded = 0;
        }
        c.switch_ready = false;
        if nch_int > self.n_channels_internal {
            // mono -> stereo: init the second channel and the stereo state
            *self.st1 = self.new_state();
            let s = &mut self.stereo;
            s.pred_prev_q13 = [0; 2];
            s.s_side = [0; 2];
            s.mid_side_amp_q0 = [0, 1, 0, 1];
            s.width_prev_q14 = 0;
            s.smth_width_q14 = 1 << 14;
            if self.n_channels_api == 2 {
                self.st1.resampler = self.st.resampler.clone();
            }
        }
        let transition = c.payload_size_ms != self.st.packet_size_ms || self.n_channels_internal != nch_int;
        self.n_channels_api = nch_api;
        self.n_channels_internal = nch_int;
        let mut n_samples_in = n_samples_in as i32;
        let n_blocks_of_10ms = 100 * n_samples_in / c.api_sample_rate;
        let tot_blocks = if n_blocks_of_10ms > 1 { n_blocks_of_10ms >> 1 } else { 1 };
        let mut curr_block = 0;
        let (mut tmp_payload, mut tmp_complexity) = (0, 0);
        if prefill != 0 {
            if n_blocks_of_10ms != 1 {
                return Err(SilkError::InvalidNoOfSamples);
            }
            let mut save_lp = self.st.s_lp.clone();
            save_lp.saved_fs_khz = self.st.fs_khz as i32;
            for n in 0..nch_int {
                *self.chan(n) = self.new_state();
                if prefill == 2 {
                    self.chan(n).s_lp = save_lp.clone();
                }
            }
            tmp_payload = c.payload_size_ms;
            c.payload_size_ms = 10;
            tmp_complexity = c.complexity;
            c.complexity = 0;
            for n in 0..nch_int {
                let st = self.chan(n);
                st.controlled_since_last_payload = false;
                st.prefill_flag = true;
            }
        } else if n_blocks_of_10ms * c.api_sample_rate != 100 * n_samples_in
            || n_samples_in < 0
            || 1000 * n_samples_in > c.payload_size_ms * c.api_sample_rate
        {
            return Err(SilkError::InvalidNoOfSamples);
        }
        for n in 0..nch_int {
            // the side channel is forced to the mid channel's rate
            let force_fs = if n == 1 { self.st.fs_khz } else { 0 };
            let allow = self.allow_bandwidth_switch;
            let nfp = self.st.n_frames_per_packet;
            let st = self.chan(n);
            control_encoder(st, c, allow, n, force_fs).map_err(SilkError::Control)?;
            if st.first_frame_after_reset || transition {
                for i in 0..nfp {
                    st.lbrr_flags[i] = 0;
                }
            }
            st.in_dtx = st.use_dtx;
        }
        let fs_khz = self.st.fs_khz as i32;
        let n_to_buffer_max = 10 * n_blocks_of_10ms * fs_khz;
        let api_fs = self.st.api_fs_hz;
        let mut pos = 0usize;
        let mut n_bytes_out = 0;
        let mut buf = [0i16; MAX_FRAME_LENGTH * 3];
        loop {
            let mut curr_n_bits_used_lbrr = 0;
            let n_to_buffer = ((self.st.frame_length - self.st.input_buf_ix) as i32).min(n_to_buffer_max);
            let n_from_input = (n_to_buffer * api_fs / (fs_khz * 1000)) as usize;
            let out_len = n_to_buffer as usize;
            let mut tmp = [0i16; MAX_FRAME_LENGTH];
            if nch_api == 2 && nch_int == 2 {
                let id = self.st.n_frames_encoded;
                for n in 0..n_from_input {
                    buf[n] = float2int16(samples[pos + 2 * n]);
                }
                if self.n_prev_channels_internal == 1 && id == 0 {
                    self.st1.resampler = self.st.resampler.clone();
                }
                self.st.resampler.as_mut().expect("resampler").process(&mut tmp[..out_len], &buf[..n_from_input]);
                let ix = self.st.input_buf_ix + 2;
                self.st.input_buf[ix..ix + out_len].copy_from_slice(&tmp[..out_len]);
                self.st.input_buf_ix += out_len;
                let n_to_buffer1 =
                    ((self.st1.frame_length - self.st1.input_buf_ix) as i32).min(n_to_buffer_max) as usize;
                for n in 0..n_from_input {
                    buf[n] = float2int16(samples[pos + 2 * n + 1]);
                }
                self.st1.resampler.as_mut().expect("resampler").process(&mut tmp[..n_to_buffer1], &buf[..n_from_input]);
                let ix = self.st1.input_buf_ix + 2;
                self.st1.input_buf[ix..ix + n_to_buffer1].copy_from_slice(&tmp[..n_to_buffer1]);
                self.st1.input_buf_ix += n_to_buffer1;
            } else if nch_api == 2 {
                for n in 0..n_from_input {
                    // RES2INT16(l + r): the sum is converted, then halved
                    let sum = float2int16(samples[pos + 2 * n] + samples[pos + 2 * n + 1]) as i32;
                    buf[n] = rshift_round(sum, 1) as i16;
                }
                self.st.resampler.as_mut().expect("resampler").process(&mut tmp[..out_len], &buf[..n_from_input]);
                let ix = self.st.input_buf_ix + 2;
                self.st.input_buf[ix..ix + out_len].copy_from_slice(&tmp[..out_len]);
                // first mono frame after stereo: average both resampler states
                if self.n_prev_channels_internal == 2 && self.st.n_frames_encoded == 0 {
                    // the side channel's resampler runs at its own rate, which differs from the
                    // mid channel's when that one has just switched; the rest of its buffer is
                    // then whatever it held before
                    let ix1 = self.st1.input_buf_ix + 2;
                    let out1 = n_from_input * self.st1.fs_khz / 48;
                    self.st1
                        .resampler
                        .as_mut()
                        .expect("resampler")
                        .process(&mut self.st1.input_buf[ix1..ix1 + out1], &buf[..n_from_input]);
                    for n in 0..self.st.frame_length {
                        self.st.input_buf[ix + n] =
                            ((self.st.input_buf[ix + n] as i32 + self.st1.input_buf[ix1 + n] as i32) >> 1) as i16;
                    }
                }
                self.st.input_buf_ix += out_len;
            } else {
                for n in 0..n_from_input {
                    buf[n] = float2int16(samples[pos + n]);
                }
                self.st.resampler.as_mut().expect("resampler").process(&mut tmp[..out_len], &buf[..n_from_input]);
                let ix = self.st.input_buf_ix + 2;
                self.st.input_buf[ix..ix + out_len].copy_from_slice(&tmp[..out_len]);
                self.st.input_buf_ix += out_len;
            }
            pos += n_from_input * nch_api;
            n_samples_in -= n_from_input as i32;
            self.allow_bandwidth_switch = false;
            if self.st.input_buf_ix >= self.st.frame_length {
                if self.st.n_frames_encoded == 0 && prefill == 0 {
                    let icdf = [(256 - (256 >> ((self.st.n_frames_per_packet + 1) * nch_int))) as u8, 0];
                    enc.icdf(0, &icdf, 8);
                    curr_n_bits_used_lbrr = enc.tell();
                    for n in 0..nch_int {
                        let nfp = self.st.n_frames_per_packet;
                        let st = self.chan(n);
                        let mut lbrr_symbol = 0;
                        for i in 0..nfp {
                            lbrr_symbol |= st.lbrr_flags[i] << i;
                        }
                        st.lbrr_flag = (lbrr_symbol > 0) as i8;
                        assert!(lbrr_symbol == 0, "SILK LBRR not ported yet");
                        st.lbrr_flags = [0; 3];
                    }
                    curr_n_bits_used_lbrr = enc.tell() - curr_n_bits_used_lbrr;
                }
                self.hp_variable_cutoff();
                let mut n_bits = c.bit_rate * c.payload_size_ms / 1000;
                if prefill == 0 {
                    if curr_n_bits_used_lbrr < 10 {
                        self.n_bits_used_lbrr = 0;
                    } else if self.n_bits_used_lbrr < 10 {
                        self.n_bits_used_lbrr = curr_n_bits_used_lbrr;
                    } else {
                        self.n_bits_used_lbrr = (self.n_bits_used_lbrr + curr_n_bits_used_lbrr) / 2;
                    }
                    n_bits -= self.n_bits_used_lbrr;
                }
                n_bits /= self.st.n_frames_per_packet as i32;
                let mut target_rate = if c.payload_size_ms == 10 { smulbb(n_bits, 100) } else { smulbb(n_bits, 50) };
                target_rate -= self.n_bits_exceeded * 1000 / BITRESERVOIR_DECAY_TIME_MS;
                if prefill == 0 && self.st.n_frames_encoded > 0 {
                    let bits_balance = enc.tell() - self.n_bits_used_lbrr - n_bits * self.st.n_frames_encoded as i32;
                    target_rate -= bits_balance * 1000 / BITRESERVOIR_DECAY_TIME_MS;
                }
                target_rate = if c.bit_rate > 5000 {
                    target_rate.clamp(5000, c.bit_rate)
                } else {
                    target_rate.clamp(c.bit_rate, 5000)
                };
                let fl = self.st.frame_length;
                let fi = self.st.n_frames_encoded;
                let mut ms_rates = [0i32; 2];
                if nch_int == 2 {
                    let sa = self.st.speech_activity_q8;
                    ms_rates = lr_to_ms(
                        &mut self.stereo,
                        &mut self.st.input_buf,
                        &mut self.st1.input_buf,
                        fi,
                        target_rate,
                        sa,
                        c.to_mono,
                        fs_khz,
                        fl,
                    );
                    if self.stereo.mid_only_flags[fi] == 0 {
                        // reset the side channel's memory for the first frame with side coding
                        if self.prev_decode_only_middle == 1 {
                            let s1 = &mut *self.st1;
                            s1.clear_shape();
                            s1.nsq = NsqState::new();
                            s1.prev_nlsfq_q15 = [0; MAX_LPC_ORDER];
                            s1.s_lp.in_lp_state = [0; 2];
                            s1.prev_lag = 100;
                            s1.nsq.lag_prev = 100;
                            s1.last_gain_index = 10;
                            s1.prev_signal_type = 0;
                            s1.nsq.prev_gain_q16 = 65536;
                            s1.first_frame_after_reset = true;
                        }
                        do_vad(&mut self.st1, activity);
                    } else {
                        self.st1.vad_flags[fi] = 0;
                    }
                    if prefill == 0 {
                        stereo::encode_pred(enc, &self.stereo.pred_ix[fi]);
                        if self.st1.vad_flags[fi] == 0 {
                            stereo::encode_mid_only(enc, self.stereo.mid_only_flags[fi]);
                        }
                    }
                } else {
                    // mono: inputBuf[0..2] continue the previous frame
                    let s_mid = &mut self.stereo.s_mid;
                    self.st.input_buf[..2].copy_from_slice(s_mid);
                    s_mid.copy_from_slice(&self.st.input_buf[fl..fl + 2]);
                }
                do_vad(&mut self.st, activity);
                for n in 0..nch_int {
                    let mut max_bits = c.max_bits;
                    if tot_blocks == 2 && curr_block == 0 {
                        max_bits = max_bits * 3 / 5;
                    } else if tot_blocks == 3 {
                        if curr_block == 0 {
                            max_bits = max_bits * 2 / 5;
                        } else if curr_block == 1 {
                            max_bits = max_bits * 3 / 4;
                        }
                    }
                    let mut use_cbr = c.use_cbr && curr_block == tot_blocks - 1;
                    let channel_rate = if nch_int == 1 {
                        target_rate
                    } else {
                        if n == 0 && ms_rates[1] > 0 {
                            use_cbr = false;
                            // give mid up to 1/2 of the max bits for that frame
                            max_bits -= c.max_bits / (tot_blocks * 2);
                        }
                        ms_rates[n]
                    };
                    if channel_rate > 0 {
                        let frames_encoded0 = self.st.n_frames_encoded as i32;
                        let cond = if frames_encoded0 - n as i32 <= 0 {
                            0
                        } else if n > 0 && self.prev_decode_only_middle != 0 {
                            // a skipped side frame leaves the LTP state well defined
                            1
                        } else {
                            2
                        };
                        let st = self.chan(n);
                        control_snr(st, channel_rate);
                        n_bytes_out = encode_frame(st, enc, cond, max_bits, use_cbr);
                    }
                    let st = self.chan(n);
                    st.controlled_since_last_payload = false;
                    st.input_buf_ix = 0;
                    st.n_frames_encoded += 1;
                }
                self.prev_decode_only_middle = self.stereo.mid_only_flags[self.st.n_frames_encoded - 1];
                if n_bytes_out > 0 && self.st.n_frames_encoded == self.st.n_frames_per_packet {
                    let mut flags = 0u32;
                    for n in 0..nch_int {
                        let st = self.chan(n);
                        for i in 0..st.n_frames_per_packet {
                            flags = flags << 1 | st.vad_flags[i] as u32;
                        }
                        flags = flags << 1 | st.lbrr_flag as u32;
                    }
                    if prefill == 0 {
                        enc.patch_initial_bits(flags, ((self.st.n_frames_per_packet + 1) * nch_int) as u32);
                    }
                    if self.st.in_dtx && (nch_int == 1 || self.st1.in_dtx) {
                        n_bytes_out = 0;
                    }
                    self.n_bits_exceeded += n_bytes_out * 8;
                    self.n_bits_exceeded -= c.bit_rate * c.payload_size_ms / 1000;
                    self.n_bits_exceeded = self.n_bits_exceeded.clamp(0, 10000);
                    // SILK_FIX_CONST(0.05f, 8) + SILK_FIX_CONST((1 - 0.05f) / 5000, 16 + 8)
                    let thr_q8 = smlawb(13, 3188, self.time_since_switch_allowed_ms);
                    if self.st.speech_activity_q8 < thr_q8 {
                        self.allow_bandwidth_switch = true;
                        self.time_since_switch_allowed_ms = 0;
                    } else {
                        self.allow_bandwidth_switch = false;
                        self.time_since_switch_allowed_ms += c.payload_size_ms;
                    }
                }
                if n_samples_in == 0 {
                    break;
                }
            } else {
                break;
            }
            curr_block += 1;
        }
        self.finish_call(c, nch_int, prefill, tmp_payload, tmp_complexity);
        Ok(n_bytes_out)
    }

    fn finish_call(&mut self, c: &mut EncControl, nch_int: usize, prefill: i32, tmp_payload: i32, tmp_complexity: i32) {
        self.n_prev_channels_internal = nch_int;
        let st = &mut self.st;
        c.allow_bandwidth_switch = self.allow_bandwidth_switch;
        c.in_wb_mode_without_variable_lp = st.fs_khz == 16 && st.s_lp.mode == 0;
        c.internal_sample_rate = st.fs_khz as i32 * 1000;
        c.stereo_width_q14 = if c.to_mono { 0 } else { self.stereo.smth_width_q14 as i32 };
        if prefill != 0 {
            c.payload_size_ms = tmp_payload;
            c.complexity = tmp_complexity;
            for n in 0..nch_int {
                let st = self.chan(n);
                st.controlled_since_last_payload = false;
                st.prefill_flag = false;
            }
        }
        let st = &mut self.st;
        c.signal_type = st.indices.signal_type as i32;
        c.offset = QUANTIZATION_OFFSETS_Q10
            [(st.indices.signal_type as usize >> 1) * 2 + st.indices.quant_offset_type as usize]
            as i32;
    }
}
