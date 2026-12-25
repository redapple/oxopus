//! CELT frame decoding (RFC 6716 section 4.3): the frame prefix (`decode_prefix`: transient
//! flag, coarse energy, time-frequency resolution, spread decision) and `CeltDecoder`, which
//! runs the rest of `celt_decode_with_ec` (bit allocation, band shapes, IMDCT, post-filter,
//! de-emphasis). Float build; `plc` conceals single frames at mode switches.

use crate::celt::bands::{anti_collapse, denormalise_bands, quant_all_bands};
use crate::celt::mdct::mdct_backward;
use crate::celt::modes::{PREEMPH, WINDOW};
use crate::celt::rate::{compute_allocation, init_caps};
use crate::celt::energy::{coarse_params, coarse_update, finalise_offset, fine_offset};
use crate::rangecoder::dec::RangeDecoder;
use crate::celt::tables::*;

/// Concealment of one frame, for mode switches.
#[path = "plc.rs"]
mod plc;

#[derive(Debug, Clone)]
pub struct FramePrefix {
    pub silence: bool,
    pub pf_pitch: i32,
    /// Postfilter gain index + 1 (0 = off); gain = 0.09375 * pf_gain.
    pub pf_gain: i32,
    pub pf_tapset: usize,
    pub transient: bool,
    pub intra: bool,
    /// Coarse energy deltas, band-major then channel (`qi` per band per channel).
    /// Coarse energy deltas, band-major then channel (`n_coarse` valid).
    pub coarse_q: [i32; 2 * NB_EBANDS],
    pub n_coarse: usize,
    pub tf_res: [i32; NB_EBANDS],
    pub spread: usize,
    pub tell: i32,
}

/// Decodes the coarse-energy symbols and applies the prediction to `old_e`
/// (`[c * NB_EBANDS + band]`), as `unquant_coarse_energy` does in the float build.
fn unquant_coarse_energy(
    dec: &mut RangeDecoder,
    start: usize,
    end: usize,
    old_e: &mut [f32],
    intra: bool,
    channels: usize,
    lm: usize,
    q_out: &mut [i32; 2 * NB_EBANDS],
    n_out: &mut usize,
) {
    let (model, coef, beta) = coarse_params(lm, intra);
    let mut prev = [0f32; 2];
    let budget = dec.storage() as i32 * 8;
    for i in start..end {
        for c in 0..channels {
            let tell = dec.tell();
            let qi = if budget - tell >= 15 {
                let pi = 2 * i.min(20);
                dec.laplace((model[pi] as u32) << 7, (model[pi + 1] as i32) << 6)
            } else if budget - tell >= 2 {
                let qi = dec.icdf(&SMALL_ENERGY_ICDF, 2) as i32;
                (qi >> 1) ^ -(qi & 1)
            } else if budget - tell >= 1 {
                -(dec.bit_logp(1) as i32)
            } else {
                -1
            };
            q_out[*n_out] = qi;
            *n_out += 1;
            let q = qi as f32;
            let e = &mut old_e[i + c * NB_EBANDS];
            *e = coarse_update(e.max(-9.0), &mut prev[c], q, coef, beta);
        }
    }
}

fn tf_decode(dec: &mut RangeDecoder, start: usize, end: usize, transient: bool, lm: usize, tf_res: &mut [i32]) {
    let mut budget = dec.storage() * 8;
    let mut tell = dec.tell() as u32;
    let mut logp = if transient { 2 } else { 4 };
    let tf_select_rsv = lm > 0 && tell + logp < budget;
    budget -= tf_select_rsv as u32;
    let mut tf_changed = 0;
    let mut curr = 0;
    for r in tf_res.iter_mut().take(end).skip(start) {
        if tell + logp <= budget {
            curr ^= dec.bit_logp(logp) as i32;
            tell = dec.tell() as u32;
            tf_changed |= curr;
        }
        *r = curr;
        logp = if transient { 4 } else { 5 };
    }
    let t = 4 * transient as usize;
    let mut tf_select = 0;
    if tf_select_rsv && TF_SELECT_TABLE[lm][t + tf_changed as usize] != TF_SELECT_TABLE[lm][t + 2 + tf_changed as usize]
    {
        tf_select = dec.bit_logp(1) as usize;
    }
    for r in tf_res.iter_mut().take(end).skip(start) {
        *r = TF_SELECT_TABLE[lm][t + 2 * tf_select + *r as usize] as i32;
    }
}

/// Decodes the frame prefix. `old_e` is the decoder's energy state
/// (2 * NB_EBANDS); only coarse prediction is applied in milestone 1.
pub fn decode_prefix(
    dec: &mut RangeDecoder,
    lm: usize,
    channels: usize,
    start: usize,
    end: usize,
    old_e: &mut [f32],
) -> FramePrefix {
    let total_bits = dec.storage() as i32 * 8;
    let mut f = FramePrefix {
        silence: false,
        pf_pitch: 0,
        pf_gain: 0,
        pf_tapset: 0,
        transient: false,
        intra: false,
        coarse_q: [0; 2 * NB_EBANDS],
        n_coarse: 0,
        tf_res: [0; NB_EBANDS],
        spread: 0,
        tell: 0,
    };
    let mut tell = dec.tell();
    f.silence = if tell >= total_bits {
        true
    } else if tell == 1 {
        dec.bit_logp(15)
    } else {
        false
    };
    if f.silence {
        dec.skip_to_end();
        tell = total_bits;
    }
    if start == 0 && tell + 16 <= total_bits {
        if dec.bit_logp(1) {
            let octave = dec.uint(6);
            f.pf_pitch = ((16 << octave) + dec.bits(4 + octave) - 1) as i32;
            f.pf_gain = dec.bits(3) as i32 + 1;
            if dec.tell() + 2 <= total_bits {
                f.pf_tapset = dec.icdf(&TAPSET_ICDF, 2);
            }
        }
        tell = dec.tell();
    }
    if lm > 0 && tell + 3 <= total_bits {
        f.transient = dec.bit_logp(3);
        tell = dec.tell();
    }
    f.intra = if tell + 3 <= total_bits { dec.bit_logp(3) } else { false };
    if channels == 1 {
        for i in 0..NB_EBANDS {
            old_e[i] = old_e[i].max(old_e[NB_EBANDS + i]);
        }
    }
    unquant_coarse_energy(dec, start, end, old_e, f.intra, channels, lm, &mut f.coarse_q, &mut f.n_coarse);
    tf_decode(dec, start, end, f.transient, lm, &mut f.tf_res);
    f.spread = 2;
    if dec.tell() + 4 <= total_bits {
        f.spread = dec.icdf(&SPREAD_ICDF, 5);
    }
    f.tell = dec.tell();
    f
}

const DECODE_BUFFER_SIZE: usize = 2048;
const MEM: usize = DECODE_BUFFER_SIZE + OVERLAP;

/// A frame whose data cannot be decoded (a symbol out of range, a band count the mode
/// does not allow). `OpusDecoder` reports it as `DecodeError::Corrupt`.
#[derive(Debug)]
pub(crate) enum CeltError {
    Corrupt,
}

/// The CELT half of the Opus decoder: the synthesis history, the energy and post-filter state
/// that carry from one frame to the next, and the per-frame scratch buffers
/// (`celt_decode_with_ec` and the `CELTDecoder` of libopus).
pub(crate) struct CeltDecoder {
    decode_mem: [Vec<f32>; 2],
    old_band_e: [f32; 2 * NB_EBANDS],
    old_log_e: [f32; 2 * NB_EBANDS],
    old_log_e2: [f32; 2 * NB_EBANDS],
    preemph_mem: [f32; 2],
    /// Slowly rising noise floor per band, what noise concealment decays towards.
    background_log_e: [f32; 2 * NB_EBANDS],
    /// False from reset until a frame is decoded (libopus `skip_plc`).
    decoded_since_reset: bool,
    /// Range coder state at the end of the last frame (`st->rng`).
    pub(crate) rng: u32,
    pf_period: i32,
    pf_period_old: i32,
    pf_gain: f32,
    pf_gain_old: f32,
    pf_tapset: usize,
    pf_tapset_old: usize,
    disable_inv: bool,
    pub(crate) fast: bool,
    // Per-frame scratch, kept to avoid allocation (contents need no reset:
    // libopus leaves these buffers uninitialised too).
    x: Vec<f32>,
    freq: Vec<f32>,
    norm: Vec<f32>,
    /// True while both channels' CELT state (history, de-emphasis memory) is
    /// identical: from reset until the first stereo CELT frame. Then a mono
    /// frame only needs to be synthesized once (see `decode_frame_ec`).
    channels_in_sync: bool,
    pub(crate) mono_shortcut: bool,
}

impl CeltDecoder {
    pub(crate) fn new() -> Self {
        CeltDecoder {
            decode_mem: [vec![0.0; MEM], vec![0.0; MEM]],
            old_band_e: [0.0; 2 * NB_EBANDS],
            old_log_e: [-28.0; 2 * NB_EBANDS],
            old_log_e2: [-28.0; 2 * NB_EBANDS],
            preemph_mem: [0.0; 2],
            background_log_e: [0.0; 2 * NB_EBANDS],
            decoded_since_reset: false,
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
            channels_in_sync: true,
            mono_shortcut: true,
        }
    }


    /// OPUS_RESET_STATE for the CELT decoder.
    pub(crate) fn reset_state(&mut self) {
        for m in &mut self.decode_mem {
            m.fill(0.0);
        }
        self.old_band_e = [0.0; 2 * NB_EBANDS];
        self.old_log_e = [-28.0; 2 * NB_EBANDS];
        self.old_log_e2 = [-28.0; 2 * NB_EBANDS];
        self.preemph_mem = [0.0; 2];
        self.background_log_e = [0.0; 2 * NB_EBANDS];
        self.decoded_since_reset = false;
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
    pub(crate) fn decode_frame(
        &mut self,
        data: &[u8],
        lm: usize,
        c: usize,
        start: usize,
        end: usize,
        pcm: &mut [f32],
        accum: bool,
    ) -> Result<(), CeltError> {
        let mut dec = RangeDecoder::new(data);
        self.decode_frame_ec(&mut dec, lm, c, start, end, pcm, accum)
    }

    /// `celt_decode_with_ec` continuing on `dec` (shared with SILK in hybrid
    /// mode); the frame ends at `dec.storage()`. With `accum` the output is
    /// added to `pcm` instead of overwriting it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_frame_ec(
        &mut self,
        dec: &mut RangeDecoder,
        lm: usize,
        c: usize,
        start: usize,
        end: usize,
        pcm: &mut [f32],
        accum: bool,
    ) -> Result<(), CeltError> {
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
        let rise = m as f32 * 0.001;
        for (bg, &e) in self.background_log_e.iter_mut().zip(&self.old_band_e) {
            *bg = (*bg + rise).min(e);
        }
        self.decoded_since_reset = true;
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
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if n >= crate::celt::deemph::MIN_N && crate::arch::cpu::baseline_simd() {
                // Same samples as the loop below, eight filters at once.
                let x = [&self.decode_mem[0][..], &self.decode_mem[1][..]];
                self.preemph_mem = crate::celt::deemph::deemph_accum(
                    x,
                    out_off,
                    &mut pcm[..2 * n],
                    coef0,
                    self.preemph_mem,
                    mono_once,
                );
                if dec.tell() > 8 * len {
                    return Err(CeltError::Corrupt);
                }
                return Ok(());
            }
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
                return Err(CeltError::Corrupt);
            }
            return Ok(());
        }
        // From MIN_N up the exact segments below are faster than the fused recurrence.
        #[cfg(target_arch = "x86_64")]
        if self.fast && n < crate::celt::deemph::MIN_N && crate::arch::cpu::avx2_fma() {
            self.preemph_mem =
                unsafe { crate::celt::mdct::avx2::deemph_fma(x0, x1, &mut pcm[..2 * n], coef0, self.preemph_mem) };
            if dec.tell() > 8 * len {
                return Err(CeltError::Corrupt);
            }
            return Ok(());
        }
        #[cfg(target_arch = "aarch64")]
        if crate::arch::stock_x86::dec_fast() {
            self.preemph_mem =
                crate::celt::mdct::imdct_neon::deemph_fma(x0, x1, &mut pcm[..2 * n], coef0, self.preemph_mem);
            if dec.tell() > 8 * len {
                return Err(CeltError::Corrupt);
            }
            return Ok(());
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if n >= crate::celt::deemph::MIN_N && crate::arch::cpu::baseline_simd() {
            // Same samples as the loop below, eight filters at once.
            let x = [&self.decode_mem[0][..], &self.decode_mem[1][..]];
            self.preemph_mem =
                crate::celt::deemph::deemph(x, out_off, &mut pcm[..2 * n], coef0, self.preemph_mem, mono_once);
            if dec.tell() > 8 * len {
                return Err(CeltError::Corrupt);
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
            return Err(CeltError::Corrupt);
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
