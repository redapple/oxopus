//! `enc_API.c` (`silk_Encode`, mono) and `HP_variable_cutoff.c`.

use super::control::{control_encoder, ControlError, EncControl};
use super::frame::{do_vad, encode_frame};
use super::shape::control_snr;
use super::sigproc::lin2log;
use super::state::EncState;
use crate::range_enc::RangeEncoder;
use crate::silk::{rshift_round, smlawb, smulbb, smulwb, MAX_FRAME_LENGTH};
use crate::silk_tables::QUANTIZATION_OFFSETS_Q10;

const BITRESERVOIR_DECAY_TIME_MS: i32 = 500;

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum SilkError {
    InvalidNoOfSamples,
    Control(ControlError),
    /// Two internal channels (stereo SILK) are not ported yet.
    Stereo,
}

/// `FLOAT2INT16`.
fn float2int16(x: f32) -> i16 {
    let mut v = x * 32768.0f32;
    v = if v > -32768.0f32 { v } else { -32768.0f32 };
    v = if v < 32767.0f32 { v } else { 32767.0f32 };
    super::flp::float2int(v) as i16
}

/// `silk_encoder` with one internal channel.
pub(crate) struct SilkEncoder {
    pub st: EncState,
    s_mid: [i16; 2],
    n_bits_exceeded: i32,
    n_bits_used_lbrr: i32,
    time_since_switch_allowed_ms: i32,
    allow_bandwidth_switch: bool,
    n_channels_api: usize,
    n_channels_internal: usize,
}

impl SilkEncoder {
    /// `silk_InitEncoder`.
    pub(crate) fn new() -> Self {
        SilkEncoder { st: EncState::new(), s_mid: [0; 2], n_bits_exceeded: 0, n_bits_used_lbrr: 0, time_since_switch_allowed_ms: 0, allow_bandwidth_switch: false, n_channels_api: 1, n_channels_internal: 1 }
    }

    /// `silk_HP_variable_cutoff`.
    fn hp_variable_cutoff(&mut self) {
        let st = &mut self.st;
        if st.prev_signal_type == 2 {
            let pitch_freq_hz_q16 = (((st.fs_khz as i32) * 1000) << 16) / st.prev_lag;
            let mut pitch_freq_log_q7 = lin2log(pitch_freq_hz_q16) - (16 << 7);
            let quality_q15 = st.input_quality_bands_q15[0];
            let min_log = lin2log(60 << 16) - (16 << 7);
            pitch_freq_log_q7 = smlawb(pitch_freq_log_q7, smulwb((-quality_q15) << 2, quality_q15), pitch_freq_log_q7 - min_log);
            let mut delta_freq_q7 = pitch_freq_log_q7 - (st.variable_hp_smth1_q15 >> 8);
            if delta_freq_q7 < 0 {
                delta_freq_q7 *= 3;
            }
            delta_freq_q7 = delta_freq_q7.clamp(-51, 51);
            st.variable_hp_smth1_q15 = smlawb(st.variable_hp_smth1_q15, smulbb(st.speech_activity_q8, delta_freq_q7), 6554);
            st.variable_hp_smth1_q15 = st.variable_hp_smth1_q15.clamp(lin2log(60) << 8, lin2log(100) << 8);
        }
    }

    /// `silk_Encode` for `n_channels_internal == 1`; returns `nBytesOut`.
    /// `samples` holds `n_samples_in * n_channels_api` floats at the API rate.
    pub(crate) fn encode(&mut self, c: &mut EncControl, samples: &[f32], n_samples_in: usize, enc: &mut RangeEncoder, prefill: i32, activity: i32) -> Result<i32, SilkError> {
        if c.n_channels_internal != 1 {
            return Err(SilkError::Stereo);
        }
        if c.reduced_dependency {
            self.st.first_frame_after_reset = true;
        }
        self.st.n_frames_encoded = 0;
        c.switch_ready = false;
        let transition = c.payload_size_ms != self.st.packet_size_ms || self.n_channels_internal != c.n_channels_internal;
        self.n_channels_api = c.n_channels_api;
        self.n_channels_internal = c.n_channels_internal;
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
            self.st = EncState::new();
            if prefill == 2 {
                self.st.s_lp = save_lp;
            }
            tmp_payload = c.payload_size_ms;
            c.payload_size_ms = 10;
            tmp_complexity = c.complexity;
            c.complexity = 0;
            self.st.controlled_since_last_payload = false;
            self.st.prefill_flag = true;
        } else if n_blocks_of_10ms * c.api_sample_rate != 100 * n_samples_in || n_samples_in < 0 || 1000 * n_samples_in > c.payload_size_ms * c.api_sample_rate {
            return Err(SilkError::InvalidNoOfSamples);
        }
        control_encoder(&mut self.st, c, self.allow_bandwidth_switch, 0, 0).map_err(SilkError::Control)?;
        if self.st.first_frame_after_reset || transition {
            for i in 0..self.st.n_frames_per_packet {
                self.st.lbrr_flags[i] = 0;
            }
        }
        self.st.in_dtx = self.st.use_dtx;
        let fs_khz = self.st.fs_khz as i32;
        let n_to_buffer_max = 10 * n_blocks_of_10ms * fs_khz;
        let api_fs = self.st.api_fs_hz;
        let mut pos = 0usize;
        let nch = c.n_channels_api;
        let mut buf = [0i16; MAX_FRAME_LENGTH * 3 * 2];
        loop {
            let mut curr_n_bits_used_lbrr = 0;
            let n_to_buffer = ((self.st.frame_length - self.st.input_buf_ix) as i32).min(n_to_buffer_max);
            let n_from_input = (n_to_buffer * api_fs / (fs_khz * 1000)) as usize;
            if nch == 2 {
                for n in 0..n_from_input {
                    // RES2INT16(l + r): the sum is converted, then halved
                    let sum = float2int16(samples[pos + 2 * n] + samples[pos + 2 * n + 1]) as i32;
                    buf[n] = rshift_round(sum, 1) as i16;
                }
            } else {
                for n in 0..n_from_input {
                    buf[n] = float2int16(samples[pos + n]);
                }
            }
            let ix = self.st.input_buf_ix + 2;
            let out_len = n_to_buffer as usize;
            let mut tmp = [0i16; MAX_FRAME_LENGTH];
            self.st.resampler.as_mut().expect("resampler").process(&mut tmp[..out_len], &buf[..n_from_input]);
            self.st.input_buf[ix..ix + out_len].copy_from_slice(&tmp[..out_len]);
            self.st.input_buf_ix += out_len;
            pos += n_from_input * nch;
            n_samples_in -= n_from_input as i32;
            self.allow_bandwidth_switch = false;
            if self.st.input_buf_ix >= self.st.frame_length {
                if self.st.n_frames_encoded == 0 && prefill == 0 {
                    let icdf = [(256 - (256 >> ((self.st.n_frames_per_packet + 1) * c.n_channels_internal))) as u8, 0];
                    enc.icdf(0, &icdf, 8);
                    curr_n_bits_used_lbrr = enc.tell();
                    let mut lbrr_symbol = 0;
                    for i in 0..self.st.n_frames_per_packet {
                        lbrr_symbol |= self.st.lbrr_flags[i] << i;
                    }
                    self.st.lbrr_flag = (lbrr_symbol > 0) as i8;
                    assert!(lbrr_symbol == 0, "SILK LBRR not ported yet");
                    self.st.lbrr_flags = [0; 3];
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
                target_rate = if c.bit_rate > 5000 { target_rate.clamp(5000, c.bit_rate) } else { target_rate.clamp(c.bit_rate, 5000) };
                // mono: inputBuf[0..2] continue the previous frame
                self.st.input_buf[..2].copy_from_slice(&self.s_mid);
                let fl = self.st.frame_length;
                self.s_mid.copy_from_slice(&self.st.input_buf[fl..fl + 2]);
                do_vad(&mut self.st, activity);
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
                let use_cbr = c.use_cbr && curr_block == tot_blocks - 1;
                let mut n_bytes_out = 0;
                if target_rate > 0 {
                    control_snr(&mut self.st, target_rate);
                    let cond = if self.st.n_frames_encoded == 0 { 0 } else { 2 };
                    n_bytes_out = encode_frame(&mut self.st, enc, cond, max_bits, use_cbr);
                }
                self.st.controlled_since_last_payload = false;
                self.st.input_buf_ix = 0;
                self.st.n_frames_encoded += 1;
                if n_bytes_out > 0 && self.st.n_frames_encoded == self.st.n_frames_per_packet {
                    let mut flags = 0u32;
                    for i in 0..self.st.n_frames_per_packet {
                        flags = flags << 1 | self.st.vad_flags[i] as u32;
                    }
                    flags = flags << 1 | self.st.lbrr_flag as u32;
                    if prefill == 0 {
                        enc.patch_initial_bits(flags, ((self.st.n_frames_per_packet + 1) * c.n_channels_internal) as u32);
                    }
                    if self.st.in_dtx {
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
                    // nBytesOut of the last frame is what silk_Encode reports
                    self.finish_call(c, prefill, tmp_payload, tmp_complexity);
                    return Ok(n_bytes_out);
                }
            } else {
                break;
            }
            curr_block += 1;
        }
        self.finish_call(c, prefill, tmp_payload, tmp_complexity);
        Ok(0)
    }

    fn finish_call(&mut self, c: &mut EncControl, prefill: i32, tmp_payload: i32, tmp_complexity: i32) {
        let st = &mut self.st;
        c.allow_bandwidth_switch = self.allow_bandwidth_switch;
        c.in_wb_mode_without_variable_lp = st.fs_khz == 16 && st.s_lp.mode == 0;
        c.internal_sample_rate = st.fs_khz as i32 * 1000;
        c.stereo_width_q14 = 0; // sStereo.smth_width_Q14 stays 0 with one internal channel
        if prefill != 0 {
            c.payload_size_ms = tmp_payload;
            c.complexity = tmp_complexity;
            st.controlled_since_last_payload = false;
            st.prefill_flag = false;
        }
        c.signal_type = st.indices.signal_type as i32;
        c.offset = QUANTIZATION_OFFSETS_Q10[(st.indices.signal_type as usize >> 1) * 2 + st.indices.quant_offset_type as usize] as i32;
    }
}
