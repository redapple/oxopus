//! CELT frame decoder (`celt_decode_with_ec`, float build, no PLC) and the
//! Opus-level frame logic (`opus_decode_frame`) for CELT, SILK and hybrid.

use crate::celt::bands::{anti_collapse, denormalise_bands, quant_all_bands};
use crate::celt::decoder::decode_prefix;
use crate::celt::energy::{finalise_offset, fine_offset};
use crate::celt::mdct::mdct_backward;
use crate::celt::modes::{PREEMPH, WINDOW};
use crate::celt::rate::{compute_allocation, init_caps};
use crate::celt::tables::*;
use crate::opus::packet::{self, Mode};
use crate::rangecoder::dec::RangeDecoder;
use crate::silk::decoder::SilkDecoder;

const DECODE_BUFFER_SIZE: usize = 2048;
const MEM: usize = DECODE_BUFFER_SIZE + OVERLAP;

pub struct OpusDecoder {
    decode_mem: [Vec<f32>; 2],
    old_band_e: [f32; 2 * NB_EBANDS],
    old_log_e: [f32; 2 * NB_EBANDS],
    old_log_e2: [f32; 2 * NB_EBANDS],
    preemph_mem: [f32; 2],
    rng: u32,
    /// `st->rangeFinal` of the Opus layer: the frame's range coder state xor the redundancy frame's.
    final_rng: u32,
    pf_period: i32,
    pf_period_old: i32,
    pf_gain: f32,
    pf_gain_old: f32,
    pf_tapset: usize,
    pf_tapset_old: usize,
    disable_inv: bool,
    // Per-frame scratch, kept to avoid allocation (contents need no reset:
    // libopus leaves these buffers uninitialised too).
    fast: bool,
    /// f32 output of the last packet, before [`OpusDecoder::decode_packet_i24`] converts it.
    pcm_i24: Vec<f32>,
    x: Vec<f32>,
    freq: Vec<f32>,
    norm: Vec<f32>,
    // SILK-only (mono) support, allocated on first use.
    silk: Option<Box<SilkDecoder>>,
    prev_mode: Option<Mode>,
    prev_redundancy: bool,
    /// True while both channels' CELT state (history, de-emphasis memory) is
    /// identical: from reset until the first stereo CELT frame. Then a mono
    /// frame only needs to be synthesized once (see `decode_frame_ec`).
    channels_in_sync: bool,
    mono_shortcut: bool,
}

/// Why [`OpusDecoder::decode_packet`] or [`OpusDecoder::decode_packet_into`]
/// failed.
#[derive(Debug)]
pub enum DecodeError {
    /// A valid stream that needs something not implemented (packet loss concealment).
    Unsupported(&'static str),
    /// The packet framing is invalid (RFC 6716 §3).
    Packet(String),
    /// The output slice is too short for the packet.
    BufferTooSmall,
    /// The coded data is inconsistent with the packet length.
    Corrupt,
}

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DecodeError::Unsupported(what) => write!(f, "unsupported stream: {what}"),
            DecodeError::Packet(why) => write!(f, "invalid packet: {why}"),
            DecodeError::BufferTooSmall => f.write_str("output buffer too small"),
            DecodeError::Corrupt => f.write_str("corrupt frame data"),
        }
    }
}

impl std::error::Error for DecodeError {}

/// The int32 conversion of libopus 1.6.1 `opus_decode24`: scale by 2^23 and round to nearest,
/// ties to even.
///
/// There is no clamp, so a loud decode can exceed the 24-bit range: clamp to
/// `-8_388_608..=8_388_607` before storing 3-byte samples. (libopus after 1.6.1 saturates at
/// +/-2^24; the two differ only beyond twice full scale.)
pub fn f32_to_i24(x: f32) -> i32 {
    (x * 8_388_608.0).round_ties_even() as i32
}

impl Default for OpusDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl OpusDecoder {
    /// A stereo-output decoder (CC = 2), matching `opus_decoder_create(48000, 2)`.
    pub fn new() -> Self {
        OpusDecoder {
            decode_mem: [vec![0.0; MEM], vec![0.0; MEM]],
            old_band_e: [0.0; 2 * NB_EBANDS],
            old_log_e: [-28.0; 2 * NB_EBANDS],
            old_log_e2: [-28.0; 2 * NB_EBANDS],
            preemph_mem: [0.0; 2],
            rng: 0,
            final_rng: 0,
            pf_period: 0,
            pf_period_old: 0,
            pf_gain: 0.0,
            pf_gain_old: 0.0,
            pf_tapset: 0,
            pf_tapset_old: 0,
            disable_inv: false,
            fast: false,
            pcm_i24: Vec::new(),
            x: vec![0.0; 2 * 960],
            freq: vec![0.0; 960],
            norm: vec![0.0; 2 * 8 * 78],
            silk: None,
            prev_mode: None,
            prev_redundancy: false,
            channels_in_sync: true,
            mono_shortcut: true,
        }
    }

    /// Test knob: `false` synthesizes both channels of a mono frame, as libopus
    /// does. Output is identical either way.
    #[doc(hidden)]
    pub fn set_mono_shortcut(&mut self, on: bool) {
        self.mono_shortcut = on;
    }

    /// Fast mode: fused multiply-add on the two serial recurrences (spreading
    /// rotation and de-emphasis), like FFmpeg. Output is no longer bit-exact
    /// with libopus. Needs AVX2 + FMA on x86-64; on aarch64 (NEON FMA is baseline) it also fuses
    /// the FFT butterflies, the IMDCT rotations and the comb filter, like a clang-built libopus.
    pub fn set_fast(&mut self, on: bool) {
        self.fast = on;
    }

    /// Final range coder state of the last frame (`OPUS_GET_FINAL_RANGE`).
    pub fn final_range(&self) -> u32 {
        self.final_rng
    }

    /// Decodes one Opus packet into interleaved stereo f32 samples appended
    /// to `out`. Returns the number of samples per channel. On error nothing
    /// is appended to `out`, but decoder state may already have advanced.
    ///
    /// Zero-fills the new samples first; use [`Self::decode_packet_into`] with
    /// a reused buffer to avoid that (and the `Vec` growth).
    pub fn decode_packet(&mut self, pkt: &[u8], out: &mut Vec<f32>) -> Result<usize, DecodeError> {
        let (toc, frames) = packet::split(pkt).map_err(DecodeError::Packet)?;
        let start = out.len();
        out.resize(start + 2 * toc.frame_size * frames.len(), 0.0);
        match self.decode_frames(&toc, &frames, &mut out[start..]) {
            Ok(n) => Ok(n),
            Err(e) => {
                out.truncate(start);
                Err(e)
            }
        }
    }

    /// Like [`Self::decode_packet`] but writes into `out`, which must hold at
    /// least `2 * samples_per_channel` values (at most 2 * 5760 for any
    /// packet). Returns the number of samples per channel; only the first
    /// `2 * n` values of `out` are written. Contents of `out` are unspecified
    /// after an error.
    pub fn decode_packet_into(&mut self, pkt: &[u8], out: &mut [f32]) -> Result<usize, DecodeError> {
        let (toc, frames) = packet::split(pkt).map_err(DecodeError::Packet)?;
        if out.len() < 2 * toc.frame_size * frames.len() {
            return Err(DecodeError::BufferTooSmall);
        }
        self.decode_frames(&toc, &frames, out)
    }

    /// [`Self::decode_packet`] with 24-bit integer output, the same values as libopus
    /// `opus_decode24`: see [`f32_to_i24`] for the range.
    pub fn decode_packet_i24(&mut self, pkt: &[u8], out: &mut Vec<i32>) -> Result<usize, DecodeError> {
        let mut pcm = std::mem::take(&mut self.pcm_i24);
        pcm.clear();
        let n = self.decode_packet(pkt, &mut pcm);
        if n.is_ok() {
            out.extend(pcm.iter().map(|&x| f32_to_i24(x)));
        }
        self.pcm_i24 = pcm;
        n
    }

    fn decode_frames(&mut self, toc: &packet::Toc, frames: &[&[u8]], out: &mut [f32]) -> Result<usize, DecodeError> {
        let n = toc.frame_size;
        // aarch64 fast mode: the fused (FMA) float paths of stock arm64 mode, for this call only.
        let _guard = (cfg!(target_arch = "aarch64") && self.fast)
            .then(|| crate::arch::stock_x86::ModeGuard::new(crate::arch::stock_x86::KernelMode::DecFast));
        for (i, fr) in frames.iter().enumerate() {
            self.decode_opus_frame(fr, toc, &mut out[2 * n * i..2 * n * (i + 1)])?;
        }
        Ok(n * frames.len())
    }

    /// One frame of `opus_decode_frame()` (no PLC, no FEC): SILK, hybrid or
    /// CELT, including CELT redundancy frames and mode-switch handling.
    fn decode_opus_frame(&mut self, data: &[u8], toc: &packet::Toc, pcm: &mut [f32]) -> Result<(), DecodeError> {
        const F5: usize = 240;
        const F2_5: usize = 120;
        let mode = toc.mode;
        let frame_size = toc.frame_size;
        let c = if toc.stereo { 2 } else { 1 };
        if data.len() <= 1 {
            // Lost/DTX frame: libopus would run PLC; we output silence.
            pcm.fill(0.0);
            self.final_rng = 0;
            return Ok(());
        }
        let prev = self.prev_mode;
        let mut transition = prev.is_some()
            && ((mode == Mode::Celt && prev != Some(Mode::Celt) && !self.prev_redundancy)
                || (mode != Mode::Celt && prev == Some(Mode::Celt)));
        if transition && mode == Mode::Celt {
            return Err(DecodeError::Unsupported("SILK/hybrid -> CELT switch without redundancy (needs SILK PLC)"));
        }
        let mut len = data.len() as i32;
        let mut dec = RangeDecoder::new(data);

        // SILK
        if mode != Mode::Celt {
            let mut silk = self.silk.take().unwrap_or_else(|| Box::new(SilkDecoder::new()));
            if prev == Some(Mode::Celt) {
                silk.reset();
            }
            let fs_khz = if mode == Mode::Hybrid { 16 } else { [8, 12, 16][(toc.config >> 2) as usize] };
            let r = silk.decode_with(&mut dec, fs_khz, (frame_size / 48).max(10), c, pcm);
            self.silk = Some(silk);
            if let Err(e) = r {
                return Err(match e {
                    crate::silk::decoder::SilkError::Corrupt => DecodeError::Corrupt,
                });
            }
        }

        // Redundancy signalling
        let hybrid = mode == Mode::Hybrid;
        let mut redundancy = false;
        let mut celt_to_silk = false;
        let mut red_bytes = 0i32;
        if mode != Mode::Celt && dec.tell() + 17 + 20 * hybrid as i32 <= 8 * len {
            redundancy = if hybrid { dec.bit_logp(12) } else { true };
            if redundancy {
                celt_to_silk = dec.bit_logp(1);
                red_bytes = if hybrid { dec.uint(256) as i32 + 2 } else { len - ((dec.tell() + 7) >> 3) };
                len -= red_bytes;
                if len * 8 < dec.tell() {
                    len = 0;
                    red_bytes = 0;
                    redundancy = false;
                }
                dec.shrink(red_bytes as usize);
            }
        }
        let start = if mode != Mode::Celt { 17 } else { 0 };
        if redundancy {
            transition = false;
        }
        if transition {
            return Err(DecodeError::Unsupported("CELT -> SILK/hybrid switch without redundancy (needs CELT PLC)"));
        }
        let end = toc.end_band;
        let red_data = &data[len as usize..(len + red_bytes) as usize];
        let mut red = [0.0f32; 2 * F5];
        let mut red_rng = 0u32;

        // 5 ms redundant frame for CELT -> SILK: always decoded (it updates
        // the CELT state) even when its audio is not used.
        if redundancy && celt_to_silk {
            let _ = self.decode_frame(red_data, 1, c, 0, end, &mut red, false);
            red_rng = self.rng;
        }

        if mode != Mode::Silk {
            if Some(mode) != prev && prev.is_some() && !self.prev_redundancy {
                self.reset_state();
            }
            if len <= 1 {
                return Err(DecodeError::Unsupported("hybrid frame without CELT data (needs PLC)"));
            }
            let lm = packet::Toc { frame_size: frame_size.min(960), ..*toc }.lm();
            self.decode_frame_ec(&mut dec, lm, c, start, end, pcm, mode != Mode::Celt)?;
        } else if prev == Some(Mode::Hybrid) && !(redundancy && celt_to_silk && self.prev_redundancy) {
            // Hybrid -> SILK: let the CELT MDCT fade out by decoding silence.
            let _ = self.decode_frame(&[0xFF, 0xFF], 0, c, 0, end, &mut pcm[..2 * F2_5], true);
        }

        // 5 ms redundant frame for SILK -> CELT
        if redundancy && !celt_to_silk {
            self.reset_state();
            let _ = self.decode_frame(red_data, 1, c, 0, end, &mut red, false);
            red_rng = self.rng;
            let n = frame_size;
            for i in 0..F2_5 {
                let w = WINDOW[i] * WINDOW[i];
                for ch in 0..2 {
                    let k = 2 * (n - F2_5 + i) + ch;
                    pcm[k] = w * red[2 * (F2_5 + i) + ch] + (1.0 - w) * pcm[k];
                }
            }
        }
        // CELT -> SILK: use the redundant audio unless the previous frame
        // was plain SILK (then the CELT state is stale).
        if redundancy && celt_to_silk && (prev != Some(Mode::Silk) || self.prev_redundancy) {
            pcm[..2 * F2_5].copy_from_slice(&red[..2 * F2_5]);
            for i in 0..F2_5 {
                let w = WINDOW[i] * WINDOW[i];
                for ch in 0..2 {
                    let k = 2 * (F2_5 + i) + ch;
                    pcm[k] = w * pcm[k] + (1.0 - w) * red[k];
                }
            }
        }
        self.prev_mode = Some(mode);
        self.prev_redundancy = redundancy && !celt_to_silk;
        self.final_rng = dec.rng() ^ red_rng;
        Ok(())
    }

    /// OPUS_RESET_STATE for the CELT decoder.
    fn reset_state(&mut self) {
        for m in &mut self.decode_mem {
            m.fill(0.0);
        }
        self.old_band_e = [0.0; 2 * NB_EBANDS];
        self.old_log_e = [-28.0; 2 * NB_EBANDS];
        self.old_log_e2 = [-28.0; 2 * NB_EBANDS];
        self.preemph_mem = [0.0; 2];
        self.rng = 0;
        self.pf_period = 0;
        self.pf_period_old = 0;
        self.pf_gain = 0.0;
        self.pf_gain_old = 0.0;
        self.pf_tapset = 0;
        self.pf_tapset_old = 0;
        self.channels_in_sync = true;
    }

    /// `celt_decode_with_ec` on its own range decoder over `data`.
    #[allow(clippy::too_many_arguments)]
    fn decode_frame(
        &mut self,
        data: &[u8],
        lm: usize,
        c: usize,
        start: usize,
        end: usize,
        pcm: &mut [f32],
        accum: bool,
    ) -> Result<(), DecodeError> {
        let mut dec = RangeDecoder::new(data);
        self.decode_frame_ec(&mut dec, lm, c, start, end, pcm, accum)
    }

    /// `celt_decode_with_ec` continuing on `dec` (shared with SILK in hybrid
    /// mode); the frame ends at `dec.storage()`. With `accum` the output is
    /// added to `pcm` instead of overwriting it.
    #[allow(clippy::too_many_arguments)]
    fn decode_frame_ec(
        &mut self,
        dec: &mut RangeDecoder,
        lm: usize,
        c: usize,
        start: usize,
        end: usize,
        pcm: &mut [f32],
        accum: bool,
    ) -> Result<(), DecodeError> {
        let cc = 2usize;
        let m = 1usize << lm;
        let n = m * SHORT_MDCT_SIZE;
        let len = dec.storage() as i32;

        let pre = decode_prefix(dec, lm, c, start, end, &mut self.old_band_e);
        let silence = pre.silence;
        let is_transient = pre.transient;
        let short_blocks = is_transient;
        let postfilter_pitch = pre.pf_pitch;
        let postfilter_gain = 0.09375f32 * pre.pf_gain as f32;
        let postfilter_tapset = pre.pf_tapset;

        let mut cap = [0i32; NB_EBANDS];
        init_caps(&mut cap, lm, c);
        let mut offsets = [0i32; NB_EBANDS];
        let mut dynalloc_logp = 6i32;
        let mut total_bits = (len * 8) << BITRES;
        let mut tell = dec.tell_frac() as i32;
        for i in start..end {
            let width = ((c as i32) * (EBANDS[i + 1] - EBANDS[i]) as i32) << lm;
            let quanta = (width << BITRES).min((6 << BITRES).max(width));
            let mut loop_logp = dynalloc_logp;
            let mut boost = 0;
            while tell + (loop_logp << BITRES) < total_bits && boost < cap[i] {
                let flag = dec.bit_logp(loop_logp as u32);
                tell = dec.tell_frac() as i32;
                if !flag {
                    break;
                }
                boost += quanta;
                total_bits -= quanta;
                loop_logp = 1;
            }
            offsets[i] = boost;
            if boost > 0 {
                dynalloc_logp = 2.max(dynalloc_logp - 1);
            }
        }
        let alloc_trim = if tell + (6 << BITRES) <= total_bits { dec.icdf(&TRIM_ICDF, 7) as i32 } else { 5 };
        let mut bits = ((len * 8) << BITRES) - dec.tell_frac() as i32 - 1;
        let anti_collapse_rsv =
            if is_transient && lm >= 2 && bits >= ((lm as i32 + 2) << BITRES) { 1 << BITRES } else { 0 };
        bits -= anti_collapse_rsv;
        let alloc = compute_allocation(start, end, &offsets, &cap, alloc_trim, bits, c, lm, dec);

        // unquant_fine_energy
        for i in start..end {
            let extra = alloc.fine_quant[i];
            if extra <= 0 {
                continue;
            }
            if dec.tell() + c as i32 * extra > dec.storage() as i32 * 8 {
                continue;
            }
            for ch in 0..c {
                let q2 = dec.bits(extra as u32);
                self.old_band_e[i + ch * NB_EBANDS] += fine_offset(q2 as i32, extra);
            }
        }

        for ch in 0..cc {
            self.decode_mem[ch].copy_within(n.., 0);
        }

        let nn = m * EBANDS[NB_EBANDS] as usize;
        let mut x = std::mem::take(&mut self.x);
        let mut norm = std::mem::take(&mut self.norm);
        let mut collapse_masks = [0u8; 2 * NB_EBANDS];
        quant_all_bands(
            start,
            end,
            &mut x,
            c,
            &mut collapse_masks,
            &alloc.pulses,
            short_blocks,
            pre.spread,
            alloc.dual_stereo,
            alloc.intensity,
            &pre.tf_res,
            len * (8 << BITRES) - anti_collapse_rsv,
            alloc.balance,
            dec,
            lm,
            alloc.coded_bands,
            &mut self.rng,
            self.disable_inv,
            &mut norm,
            self.fast,
        );
        self.norm = norm;
        let anti_collapse_on = anti_collapse_rsv > 0 && dec.bits(1) != 0;

        // unquant_energy_finalise
        let mut bits_left = len * 8 - dec.tell();
        for prio in 0..2 {
            let mut i = start;
            while i < end && bits_left >= c as i32 {
                if alloc.fine_quant[i] >= MAX_FINE_BITS || alloc.fine_priority[i] != prio {
                    i += 1;
                    continue;
                }
                for ch in 0..c {
                    let q2 = dec.bits(1);
                    self.old_band_e[i + ch * NB_EBANDS] += finalise_offset(q2 as i32, alloc.fine_quant[i]);
                    bits_left -= 1;
                }
                i += 1;
            }
        }

        if anti_collapse_on {
            anti_collapse(
                &mut x,
                &collapse_masks,
                lm,
                c,
                nn,
                start,
                end,
                &self.old_band_e,
                &self.old_log_e,
                &self.old_log_e2,
                &alloc.pulses,
                self.rng,
            );
        }
        if silence {
            self.old_band_e = [-28.0; 2 * NB_EBANDS];
        }

        // celt_synthesis
        let out_off = DECODE_BUFFER_SIZE - n;
        let (bcount, nb, shift) = if is_transient { (m, SHORT_MDCT_SIZE, 3) } else { (1, n, 3 - lm) };
        let mut freq = std::mem::take(&mut self.freq);
        // Mono frame with identical channel state: synthesize channel 0 and
        // the postfilter once, then copy the new samples to channel 1.
        let mono_once = c == 1 && self.channels_in_sync && self.mono_shortcut;
        if c == 2 {
            self.channels_in_sync = false;
        }
        if c == 1 {
            // Mono stream to two channels: both IMDCTs read the same spectrum.
            denormalise_bands(&x, &mut freq, &self.old_band_e, start, end, m, silence);
            for ch in 0..if mono_once { 1 } else { cc } {
                for b in 0..bcount {
                    mdct_backward(&freq, b, &mut self.decode_mem[ch][out_off + nb * b..], shift, bcount);
                }
            }
        } else {
            for ch in 0..cc {
                denormalise_bands(&x[ch * nn..], &mut freq, &self.old_band_e[ch * NB_EBANDS..], start, end, m, silence);
                for b in 0..bcount {
                    mdct_backward(&freq, b, &mut self.decode_mem[ch][out_off + nb * b..], shift, bcount);
                }
            }
        }

        self.freq = freq;
        self.x = x;

        // Postfilter
        for ch in 0..if mono_once { 1 } else { cc } {
            self.pf_period = self.pf_period.max(COMBFILTER_MINPERIOD as i32);
            self.pf_period_old = self.pf_period_old.max(COMBFILTER_MINPERIOD as i32);
            let buf = &mut self.decode_mem[ch];
            comb_filter(
                buf,
                out_off,
                self.pf_period_old,
                self.pf_period,
                SHORT_MDCT_SIZE,
                self.pf_gain_old,
                self.pf_gain,
                self.pf_tapset_old,
                self.pf_tapset,
            );
            if lm != 0 {
                comb_filter(
                    buf,
                    out_off + SHORT_MDCT_SIZE,
                    self.pf_period,
                    postfilter_pitch,
                    n - SHORT_MDCT_SIZE,
                    self.pf_gain,
                    postfilter_gain,
                    self.pf_tapset,
                    postfilter_tapset,
                );
            }
        }
        if mono_once {
            let (a, b) = self.decode_mem.split_at_mut(1);
            b[0][out_off..].copy_from_slice(&a[0][out_off..]);
        }
        self.pf_period_old = self.pf_period;
        self.pf_gain_old = self.pf_gain;
        self.pf_tapset_old = self.pf_tapset;
        self.pf_period = postfilter_pitch;
        self.pf_gain = postfilter_gain;
        self.pf_tapset = postfilter_tapset;
        if lm != 0 {
            self.pf_period_old = self.pf_period;
            self.pf_gain_old = self.pf_gain;
            self.pf_tapset_old = self.pf_tapset;
        }

        if c == 1 {
            let (a, b) = self.old_band_e.split_at_mut(NB_EBANDS);
            b.copy_from_slice(a);
        }
        if !is_transient {
            self.old_log_e2 = self.old_log_e;
            self.old_log_e = self.old_band_e;
        } else {
            for i in 0..2 * NB_EBANDS {
                self.old_log_e[i] =
                    if self.old_log_e[i] < self.old_band_e[i] { self.old_log_e[i] } else { self.old_band_e[i] };
            }
        }
        for ch in 0..2 {
            for i in 0..start {
                self.old_band_e[ch * NB_EBANDS + i] = 0.0;
                self.old_log_e[ch * NB_EBANDS + i] = -28.0;
                self.old_log_e2[ch * NB_EBANDS + i] = -28.0;
            }
            for i in end..NB_EBANDS {
                self.old_band_e[ch * NB_EBANDS + i] = 0.0;
                self.old_log_e[ch * NB_EBANDS + i] = -28.0;
                self.old_log_e2[ch * NB_EBANDS + i] = -28.0;
            }
        }
        self.rng = dec.rng();

        // deemphasis_stereo_simple
        let coef0 = PREEMPH;
        let (x0, x1) = (&self.decode_mem[0][out_off..out_off + n], &self.decode_mem[1][out_off..out_off + n]);
        if accum {
            // deemphasis() accumulate path: note the different add order.
            let (mut m0, mut m1) = (self.preemph_mem[0], self.preemph_mem[1]);
            for j in 0..n {
                let t0 = x0[j] + m0 + 1e-30f32;
                let t1 = x1[j] + m1 + 1e-30f32;
                m0 = coef0 * t0;
                m1 = coef0 * t1;
                pcm[2 * j] += (1.0f32 / 32768.0) * t0;
                pcm[2 * j + 1] += (1.0f32 / 32768.0) * t1;
            }
            self.preemph_mem = [m0, m1];
            if dec.tell() > 8 * len {
                return Err(DecodeError::Corrupt);
            }
            return Ok(());
        }
        #[cfg(target_arch = "x86_64")]
        if self.fast && crate::arch::cpu::avx2_fma() {
            self.preemph_mem =
                unsafe { crate::celt::mdct::avx2::deemph_fma(x0, x1, &mut pcm[..2 * n], coef0, self.preemph_mem) };
            if dec.tell() > 8 * len {
                return Err(DecodeError::Corrupt);
            }
            return Ok(());
        }
        #[cfg(target_arch = "aarch64")]
        if crate::arch::stock_x86::dec_fast() {
            self.preemph_mem =
                crate::celt::mdct::imdct_neon::deemph_fma(x0, x1, &mut pcm[..2 * n], coef0, self.preemph_mem);
            if dec.tell() > 8 * len {
                return Err(DecodeError::Corrupt);
            }
            return Ok(());
        }
        let (mut m0, mut m1) = (self.preemph_mem[0], self.preemph_mem[1]);
        for j in 0..n {
            let t0 = x0[j] + 1e-30f32 + m0;
            let t1 = x1[j] + 1e-30f32 + m1;
            m0 = coef0 * t0;
            m1 = coef0 * t1;
            pcm[2 * j] = (1.0f32 / 32768.0) * t0;
            pcm[2 * j + 1] = (1.0f32 / 32768.0) * t1;
        }
        self.preemph_mem = [m0, m1];

        if dec.tell() > 8 * len {
            return Err(DecodeError::Corrupt);
        }
        Ok(())
    }
}

/// In-place comb filter on `buf[off..off + n]`, reading history before `off`.
#[allow(clippy::too_many_arguments)]
fn comb_filter(
    buf: &mut [f32],
    off: usize,
    t0: i32,
    t1: i32,
    n: usize,
    g0: f32,
    g1: f32,
    tapset0: usize,
    tapset1: usize,
) {
    use crate::celt::tables::COMB_GAINS as GAINS;
    if g0 == 0.0 && g1 == 0.0 {
        return;
    }
    let t0 = t0.max(COMBFILTER_MINPERIOD as i32) as usize;
    let t1 = t1.max(COMBFILTER_MINPERIOD as i32) as usize;
    let g00 = g0 * GAINS[tapset0][0];
    let g01 = g0 * GAINS[tapset0][1];
    let g02 = g0 * GAINS[tapset0][2];
    let g10 = g1 * GAINS[tapset1][0];
    let g11 = g1 * GAINS[tapset1][1];
    let g12 = g1 * GAINS[tapset1][2];
    let x = |b: &[f32], i: isize| b[(off as isize + i) as usize];
    let mut x1 = x(buf, -(t1 as isize) + 1);
    let mut x2 = x(buf, -(t1 as isize));
    let mut x3 = x(buf, -(t1 as isize) - 1);
    let mut x4 = x(buf, -(t1 as isize) - 2);
    let mut overlap = OVERLAP;
    if g0 == g1 && t0 == t1 && tapset0 == tapset1 {
        overlap = 0;
    }
    let (t0i, t1i) = (t0 as isize, t1 as isize);
    #[allow(unused_mut)]
    let mut i = 0usize;
    #[cfg(target_arch = "x86_64")]
    if crate::arch::cpu::avx2() && overlap > 0 {
        i = unsafe {
            crate::celt::mdct::avx2::comb_overlap(buf, off, overlap, t0, t1, [g00, g01, g02, g10, g11, g12], &WINDOW)
        };
        // Rolling taps restart from the buffer (all positions read are final).
        x1 = x(buf, i as isize - t1i + 1);
        x2 = x(buf, i as isize - t1i);
        x3 = x(buf, i as isize - t1i - 1);
        x4 = x(buf, i as isize - t1i - 2);
    }
    #[cfg(target_arch = "aarch64")]
    if overlap > 0 && crate::arch::cpu::neon() {
        let g = [g00, g01, g02, g10, g11, g12];
        i = if crate::arch::stock_x86::dec_fast() {
            crate::celt::mdct::imdct_neon::comb_overlap::<true>(buf, off, overlap, t0, t1, g, &WINDOW)
        } else {
            crate::celt::mdct::imdct_neon::comb_overlap::<false>(buf, off, overlap, t0, t1, g, &WINDOW)
        };
        x1 = x(buf, i as isize - t1i + 1);
        x2 = x(buf, i as isize - t1i);
        x3 = x(buf, i as isize - t1i - 1);
        x4 = x(buf, i as isize - t1i - 2);
    }
    while i < overlap {
        let ii = i as isize;
        let x0 = x(buf, ii - t1i + 2);
        let f = WINDOW[i] * WINDOW[i];
        let y = x(buf, ii)
            + ((1.0f32 - f) * g00) * x(buf, ii - t0i)
            + ((1.0f32 - f) * g01) * (x(buf, ii - t0i + 1) + x(buf, ii - t0i - 1))
            + ((1.0f32 - f) * g02) * (x(buf, ii - t0i + 2) + x(buf, ii - t0i - 2))
            + (f * g10) * x2
            + (f * g11) * (x1 + x3)
            + (f * g12) * (x0 + x4);
        buf[off + i] = y;
        x4 = x3;
        x3 = x2;
        x2 = x1;
        x1 = x0;
        i += 1;
    }
    if g1 == 0.0 {
        return;
    }
    // comb_filter_const on the remainder, re-reading history from the buffer.
    let o = off + i;
    let t = t1;
    let mut x4 = buf[o - t - 2];
    let mut x3 = buf[o - t - 1];
    let mut x2 = buf[o - t];
    let mut x1 = buf[o - t + 1];
    #[allow(unused_mut)]
    let mut k0 = 0usize;
    #[cfg(target_arch = "x86_64")]
    if crate::arch::cpu::avx2() {
        k0 = unsafe { crate::celt::mdct::avx2::comb_const(buf, o, n - i, t, g10, g11, g12) };
        x4 = buf[o + k0 - t - 2];
        x3 = buf[o + k0 - t - 1];
        x2 = buf[o + k0 - t];
        x1 = buf[o + k0 - t + 1];
    }
    #[cfg(target_arch = "aarch64")]
    if crate::arch::cpu::neon() {
        k0 = if crate::arch::stock_x86::dec_fast() {
            crate::celt::mdct::imdct_neon::comb_const::<true>(buf, o, n - i, t, g10, g11, g12)
        } else {
            crate::celt::mdct::imdct_neon::comb_const::<false>(buf, o, n - i, t, g10, g11, g12)
        };
        x4 = buf[o + k0 - t - 2];
        x3 = buf[o + k0 - t - 1];
        x2 = buf[o + k0 - t];
        x1 = buf[o + k0 - t + 1];
    }
    for k in k0..n - i {
        let x0 = buf[o + k - t + 2];
        buf[o + k] = buf[o + k] + g10 * x2 + g11 * (x1 + x3) + g12 * (x0 + x4);
        x4 = x3;
        x3 = x2;
        x2 = x1;
        x1 = x0;
    }
}
