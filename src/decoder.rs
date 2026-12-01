//! CELT frame decoder (`celt_decode_with_ec`, float build, no PLC) and the
//! Opus-level wrapper for CELT-only streams.

use crate::bands::{anti_collapse, denormalise_bands, quant_all_bands};
use crate::celt::decode_prefix;
use crate::mdct::mdct_backward;
use crate::modes::{PREEMPH, WINDOW};
use crate::packet::{self, Mode};
use crate::range::RangeDecoder;
use crate::rate::{compute_allocation, init_caps};
use crate::silk::SilkDecoder;
use crate::tables::*;

const DECODE_BUFFER_SIZE: usize = 2048;
const COMBFILTER_MINPERIOD: i32 = 15;
const MEM: usize = DECODE_BUFFER_SIZE + OVERLAP;

pub struct CeltDecoder {
    decode_mem: [Vec<f32>; 2],
    old_band_e: [f32; 2 * NB_EBANDS],
    old_log_e: [f32; 2 * NB_EBANDS],
    old_log_e2: [f32; 2 * NB_EBANDS],
    preemph_mem: [f32; 2],
    rng: u32,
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
    x: Vec<f32>,
    freq: Vec<f32>,
    norm: Vec<f32>,
    // SILK-only (mono) support, allocated on first use.
    silk: Option<Box<SilkDecoder>>,
    prev_mode: Option<Mode>,
    prev_redundancy: bool,
    prev_mode_was_silk: bool,
}

#[derive(Debug)]
pub enum DecodeError {
    NotCelt(u8),
    Unsupported(&'static str),
    Packet(String),
    Corrupt,
}

impl Default for CeltDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl CeltDecoder {
    /// A stereo-output decoder (CC = 2), matching `opus_decoder_create(48000, 2)`.
    pub fn new() -> Self {
        CeltDecoder {
            decode_mem: [vec![0.0; MEM], vec![0.0; MEM]],
            old_band_e: [0.0; 2 * NB_EBANDS],
            old_log_e: [-28.0; 2 * NB_EBANDS],
            old_log_e2: [-28.0; 2 * NB_EBANDS],
            preemph_mem: [0.0; 2],
            rng: 0,
            pf_period: 0,
            pf_period_old: 0,
            pf_gain: 0.0,
            pf_gain_old: 0.0,
            pf_tapset: 0,
            pf_tapset_old: 0,
            disable_inv: false,
            fast: false,
            x: vec![0.0; 2 * 960],
            freq: vec![0.0; 960],
            norm: vec![0.0; 2 * 8 * 78],
            silk: None,
            prev_mode: None,
            prev_redundancy: false,
            prev_mode_was_silk: false,
        }
    }

    /// Fast mode: fused multiply-add on the two serial recurrences (spreading
    /// rotation and de-emphasis), like FFmpeg. Output is no longer bit-exact
    /// with libopus. Needs AVX2 + FMA; ignored otherwise.
    pub fn set_fast(&mut self, on: bool) {
        self.fast = on;
    }

    /// Final range coder state of the last frame (`OPUS_GET_FINAL_RANGE`).
    pub fn final_range(&self) -> u32 {
        self.rng
    }

    /// Decodes one Opus packet into interleaved stereo f32 samples appended
    /// to `out`. Returns the number of samples per channel.
    pub fn decode_packet(&mut self, pkt: &[u8], out: &mut Vec<f32>) -> Result<usize, DecodeError> {
        let (toc, frames) = packet::split(pkt).map_err(DecodeError::Packet)?;
        if toc.mode == Mode::Silk {
            return self.decode_silk_packet(&toc, &frames, out);
        }
        if toc.mode != Mode::Celt {
            return Err(DecodeError::NotCelt(toc.config));
        }
        if self.prev_mode == Some(Mode::Silk) {
            return Err(DecodeError::Unsupported("SILK -> CELT transition"));
        }
        self.prev_mode = Some(Mode::Celt);
        let c = if toc.stereo { 2 } else { 1 };
        let mut total = 0;
        for fr in frames {
            let n = toc.frame_size;
            out.reserve(2 * n);
            if fr.len() <= 1 {
                // Lost frame: libopus would run PLC; we output silence.
                out.resize(out.len() + 2 * n, 0.0);
                total += n;
                continue;
            }
            let base = out.len();
            // SAFETY: decode_frame writes all 2*n samples before we extend the length.
            let spare =
                unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().add(base), 2 * n) };
            self.decode_frame(fr, toc.lm(), c, toc.end_band, spare)?;
            unsafe { out.set_len(base + 2 * n) };
            total += n;
        }
        Ok(total)
    }

    /// SILK-only, mono packets (TOC configs 0-11).
    fn decode_silk_packet(
        &mut self,
        toc: &packet::Toc,
        frames: &[&[u8]],
        out: &mut Vec<f32>,
    ) -> Result<usize, DecodeError> {
        if toc.stereo {
            return Err(DecodeError::Unsupported("stereo SILK"));
        }
        if self.prev_mode == Some(Mode::Celt) {
            return Err(DecodeError::Unsupported("CELT -> SILK transition"));
        }
        self.prev_mode = Some(Mode::Silk);
        let fs_khz = [8, 12, 16][(toc.config >> 2) as usize];
        let payload_ms = toc.frame_size / 48;
        let end_band = if fs_khz == 8 { 13 } else { 17 };
        let mut silk = self.silk.take().unwrap_or_else(|| Box::new(SilkDecoder::new()));
        let mut total = 0;
        let mut result = Ok(());
        for fr in frames {
            if fr.len() <= 1 {
                // Lost/DTX frame: libopus would run PLC; we output silence.
                out.resize(out.len() + 2 * toc.frame_size, 0.0);
                total += toc.frame_size;
                continue;
            }
            let base = out.len();
            match silk.decode_frame_payload(fr, fs_khz, payload_ms, out) {
                Err(e) => {
                    out.truncate(base);
                    result = Err(match e {
                        crate::silk::SilkError::Unsupported(m) => DecodeError::Unsupported(m),
                        crate::silk::SilkError::Corrupt => DecodeError::Corrupt,
                    });
                    break;
                }
                Ok(red) => {
                    let n = toc.frame_size;
                    let mut redundancy = false;
                    let mut celt_to_silk = false;
                    if let Some(r) = red {
                        redundancy = true;
                        celt_to_silk = r.celt_to_silk;
                        self.apply_redundancy(&fr[r.offset..], end_band, celt_to_silk, &mut out[base..base + 2 * n]);
                    }
                    self.prev_redundancy = redundancy && !celt_to_silk;
                    self.prev_mode_was_silk = true;
                }
            }
            total += toc.frame_size;
        }
        self.silk = Some(silk);
        result?;
        Ok(total)
    }

    /// Mixes the 5 ms CELT redundancy frame into a SILK frame of interleaved
    /// stereo `pcm`, like opus_decode_frame() does around the SILK output.
    fn apply_redundancy(&mut self, data: &[u8], end_band: usize, celt_to_silk: bool, pcm: &mut [f32]) {
        const F5: usize = 240;
        const F2_5: usize = 120;
        let n = pcm.len() / 2;
        let mut red = [0.0f32; 2 * F5];
        if celt_to_silk {
            // libopus decodes it always but only uses the audio when the
            // previous frame was not plain SILK (stream start) or itself
            // carried a SILK->CELT redundancy frame.
            if self.prev_mode_was_silk && !self.prev_redundancy {
                return;
            }
            if self.decode_frame(data, 1, 1, end_band, &mut red).is_err() {
                return;
            }
            pcm[..2 * F2_5].copy_from_slice(&red[..2 * F2_5]);
            for i in 0..F2_5 {
                let w = WINDOW[i] * WINDOW[i];
                for c in 0..2 {
                    let k = 2 * (F2_5 + i) + c;
                    pcm[k] = w * pcm[k] + (1.0 - w) * red[k];
                }
            }
        } else {
            self.reset_state();
            if self.decode_frame(data, 1, 1, end_band, &mut red).is_err() {
                return;
            }
            for i in 0..F2_5 {
                let w = WINDOW[i] * WINDOW[i];
                for c in 0..2 {
                    let k = 2 * (n - F2_5 + i) + c;
                    pcm[k] = w * red[2 * (F2_5 + i) + c] + (1.0 - w) * pcm[k];
                }
            }
        }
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
    }

    fn decode_frame(
        &mut self,
        data: &[u8],
        lm: usize,
        c: usize,
        end: usize,
        pcm: &mut [f32],
    ) -> Result<(), DecodeError> {
        let cc = 2usize;
        let start = 0usize;
        let m = 1usize << lm;
        let n = m * SHORT_MDCT_SIZE;
        let len = data.len() as i32;
        let mut dec = RangeDecoder::new(data);

        let pre = decode_prefix(&mut dec, lm, c, end, &mut self.old_band_e);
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
        let alloc_trim = if tell + (6 << BITRES) <= total_bits {
            dec.icdf(&TRIM_ICDF, 7) as i32
        } else {
            5
        };
        let mut bits = ((len * 8) << BITRES) - dec.tell_frac() as i32 - 1;
        let anti_collapse_rsv = if is_transient && lm >= 2 && bits >= ((lm as i32 + 2) << BITRES) {
            1 << BITRES
        } else {
            0
        };
        bits -= anti_collapse_rsv;
        let alloc = compute_allocation(
            start, end, &offsets, &cap, alloc_trim, bits, c, lm, &mut dec,
        );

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
                let mut offset =
                    (q2 as f32 + 0.5f32) * (1i32 << (14 - extra)) as f32 * (1.0f32 / 16384.0)
                        - 0.5f32;
                offset *= (1i32 << 14) as f32 * (1.0f32 / 16384.0);
                self.old_band_e[i + ch * NB_EBANDS] += offset;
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
            &mut dec,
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
                    let offset = (q2 as f32 - 0.5f32)
                        * (1i32 << (14 - alloc.fine_quant[i] - 1)) as f32
                        * (1.0f32 / 16384.0);
                    self.old_band_e[i + ch * NB_EBANDS] += offset;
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
        let (bcount, nb, shift) = if is_transient {
            (m, SHORT_MDCT_SIZE, 3)
        } else {
            (1, n, 3 - lm)
        };
        let mut freq = std::mem::take(&mut self.freq);
        if c == 1 {
            // Mono stream to two channels: both IMDCTs read the same spectrum.
            denormalise_bands(&x, &mut freq, &self.old_band_e, start, end, m, silence);
            for ch in 0..cc {
                for b in 0..bcount {
                    mdct_backward(
                        &freq,
                        b,
                        &mut self.decode_mem[ch][out_off + nb * b..],
                        shift,
                        bcount,
                    );
                }
            }
        } else {
            for ch in 0..cc {
                denormalise_bands(
                    &x[ch * nn..],
                    &mut freq,
                    &self.old_band_e[ch * NB_EBANDS..],
                    start,
                    end,
                    m,
                    silence,
                );
                for b in 0..bcount {
                    mdct_backward(
                        &freq,
                        b,
                        &mut self.decode_mem[ch][out_off + nb * b..],
                        shift,
                        bcount,
                    );
                }
            }
        }

        self.freq = freq;
        self.x = x;

        // Postfilter
        for ch in 0..cc {
            self.pf_period = self.pf_period.max(COMBFILTER_MINPERIOD);
            self.pf_period_old = self.pf_period_old.max(COMBFILTER_MINPERIOD);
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
                self.old_log_e[i] = if self.old_log_e[i] < self.old_band_e[i] {
                    self.old_log_e[i]
                } else {
                    self.old_band_e[i]
                };
            }
        }
        for ch in 0..2 {
            for i in end..NB_EBANDS {
                self.old_band_e[ch * NB_EBANDS + i] = 0.0;
                self.old_log_e[ch * NB_EBANDS + i] = -28.0;
                self.old_log_e2[ch * NB_EBANDS + i] = -28.0;
            }
        }
        self.rng = dec.rng();

        // deemphasis_stereo_simple
        let coef0 = PREEMPH;
        let (x0, x1) = (
            &self.decode_mem[0][out_off..out_off + n],
            &self.decode_mem[1][out_off..out_off + n],
        );
        #[cfg(target_arch = "x86_64")]
        if self.fast && crate::fft_avx2::fma_available() {
            self.preemph_mem = unsafe {
                crate::fft_avx2::deemph_fma(x0, x1, &mut pcm[..2 * n], coef0, self.preemph_mem)
            };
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
    const GAINS: [[f32; 3]; 3] = [
        [0.3066406250, 0.2170410156, 0.1296386719],
        [0.4638671875, 0.2680664062, 0.0],
        [0.7998046875, 0.1000976562, 0.0],
    ];
    if g0 == 0.0 && g1 == 0.0 {
        return;
    }
    let t0 = t0.max(COMBFILTER_MINPERIOD) as usize;
    let t1 = t1.max(COMBFILTER_MINPERIOD) as usize;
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
    if crate::fft_avx2::available() && overlap > 0 {
        i = unsafe {
            crate::fft_avx2::comb_overlap(
                buf,
                off,
                overlap,
                t0,
                t1,
                [g00, g01, g02, g10, g11, g12],
                &WINDOW,
            )
        };
        // Rolling taps restart from the buffer (all positions read are final).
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
    if crate::fft_avx2::available() {
        k0 = unsafe { crate::fft_avx2::comb_const(buf, o, n - i, t, g10, g11, g12) };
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
