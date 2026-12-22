//! The CELT encoder (RFC 6716 section 5.3; `celt_encoder.c`, float build), byte-identical with
//! plain-C libopus: the state it carries between frames (`CeltState`), the helpers of its
//! analysis, allocation and rate-control steps, and `encode_frame` (`celt_encode_with_ec`).
//! `opus::encoder` drives it: it conditions the input and passes the per-frame controls as
//! `FrameParams`.

use crate::analysis::AnalysisInfo;
use crate::arch::mathops::{celt_sqrt, floor_i32, max32, min32};
use crate::celt::band_decisions::{dynalloc_analysis, spreading_decision, tf_analysis};
use crate::celt::energy::{coarse_params, coarse_update, finalise_offset, fine_offset};
use crate::celt::frontend::{Frontend, PfState};
use crate::celt::tables::{EBANDS, EMEANS, NB_EBANDS};
use crate::celt::tables::{PRED_COEF, SMALL_ENERGY_ICDF, SPREAD_ICDF, TF_SELECT_TABLE, TRIM_ICDF};
use crate::rangecoder::enc::RangeEncoder;

/// `celt_log2` of the plain float build: `(float)(1.4426950408889634*log(x))`.
#[inline]
pub fn celt_log2(x: f32) -> f32 {
    (1.442695040888963387f64 * (x as f64).ln()) as f32
}

/// Debug dump of intermediate values in the format of the instrumented
/// libopus (`OPUS_DBG`): one `tag: hex hex ...` line per value group.
#[derive(Clone)]
pub struct Dbg {
    pub(crate) on: bool,
}

impl Dbg {
    #[allow(dead_code)] // kept for ad-hoc debugging; `set_trace` is the normal switch
    pub fn from_env() -> Self {
        Dbg { on: std::env::var_os("OXOPUS_DBG").is_some() }
    }
    pub fn f(&self, tag: &str, v: &[f32]) {
        if !self.on {
            return;
        }
        let mut s = String::with_capacity(tag.len() + 2 + v.len() * 9);
        s.push_str(tag);
        s.push(':');
        for x in v {
            s.push_str(&format!(" {:08x}", x.to_bits()));
        }
        eprintln!("{s}");
    }
    pub fn i(&self, tag: &str, v: &[i32]) {
        if !self.on {
            return;
        }
        let mut s = format!("{tag}:");
        for x in v {
            s.push_str(&format!(" {x}"));
        }
        eprintln!("{s}");
    }
    pub fn one(&self, tag: &str, v: i32) {
        if self.on {
            eprintln!("{tag}: {v}");
        }
    }
}

/// `dc_reject` (float build): 3 Hz high-pass on 48 kHz interleaved input,
/// one memory per channel.
pub fn dc_reject(input: &[f32], out: &mut [f32], hp_mem: &mut [f32; 2], ch: usize) {
    let coef: f32 = 6.3f32 * 3.0f32 / 48000.0f32;
    let coef2: f32 = 1.0f32 - coef;
    const VERY_SMALL: f32 = 1e-30;
    // stock arm64: clang fuses `(coef*x + VERY_SMALL) + coef2*m` into two FMAs
    if crate::arch::stock_x86::arm_fma() {
        use crate::arch::mathops::madd;
        #[cfg(target_arch = "aarch64")]
        if ch == 2 && input.len().is_multiple_of(4) {
            dc_reject_fused2(input, out, hp_mem, coef, coef2, VERY_SMALL);
            return;
        }
        if ch == 2 {
            // two independent recurrences in lock-step (a fused add has a four-cycle latency)
            let (mut m0, mut m1) = (hp_mem[0], hp_mem[1]);
            for (o, x) in out.as_chunks_mut::<2>().0.iter_mut().zip(input.as_chunks::<2>().0) {
                let [x0, x1] = *x;
                o[0] = x0 - m0;
                o[1] = x1 - m1;
                m0 = madd(coef2, m0, madd(coef, x0, VERY_SMALL, true), true);
                m1 = madd(coef2, m1, madd(coef, x1, VERY_SMALL, true), true);
            }
            *hp_mem = [m0, m1];
            return;
        }
        for c in 0..ch {
            let mut m0 = hp_mem[c];
            let mut k = c;
            while k < input.len() {
                let x = input[k];
                out[k] = x - m0;
                m0 = madd(coef2, m0, madd(coef, x, VERY_SMALL, true), true);
                k += ch;
            }
            hp_mem[c] = m0;
        }
        return;
    }
    if ch == 2 {
        // both channels in lock-step: two independent recurrences, same per-channel order
        let (mut m0, mut m1) = (hp_mem[0], hp_mem[1]);
        for (o, x) in out.as_chunks_mut::<2>().0.iter_mut().zip(input.as_chunks::<2>().0) {
            let [x0, x1] = *x;
            o[0] = x0 - m0;
            o[1] = x1 - m1;
            m0 = coef * x0 + VERY_SMALL + coef2 * m0;
            m1 = coef * x1 + VERY_SMALL + coef2 * m1;
        }
        *hp_mem = [m0, m1];
        return;
    }
    for c in 0..ch {
        let mut m0 = hp_mem[c];
        let mut k = c;
        while k < input.len() {
            let x = input[k];
            out[k] = x - m0;
            m0 = coef * x + VERY_SMALL + coef2 * m0;
            k += ch;
        }
        hp_mem[c] = m0;
    }
}

/// The stereo recurrence of [`dc_reject`] in stock arm64 mode, two samples a turn. NEON's `fmla`
/// overwrites the addend, and the state here is a factor: one step a turn needs a register copy
/// on the recurrence, two steps need none.
#[cfg(target_arch = "aarch64")]
fn dc_reject_fused2(input: &[f32], out: &mut [f32], hp_mem: &mut [f32; 2], coef: f32, coef2: f32, tiny: f32) {
    use std::arch::aarch64::*;
    // SAFETY: NEON is baseline; every access is to an array of the length it reads or writes.
    unsafe {
        let (tiny, c2) = (vdupq_n_f32(tiny), vdup_n_f32(coef2));
        let mut m = vld1_f32(hp_mem.as_ptr());
        for (o, x) in out.as_chunks_mut::<4>().0.iter_mut().zip(input.as_chunks::<4>().0) {
            let x = vld1q_f32(x.as_ptr());
            let u = vfmaq_n_f32(tiny, x, coef);
            let m1 = vfma_f32(vget_low_f32(u), c2, m);
            vst1q_f32(o.as_mut_ptr(), vsubq_f32(x, vcombine_f32(m, m1)));
            m = vfma_f32(vget_high_f32(u), c2, m1);
        }
        vst1_f32(hp_mem.as_mut_ptr(), m);
    }
}

/// `compute_band_energies` (float build) for one channel, `lm` = log2(M).
pub fn compute_band_energies(x: &[f32], band_e: &mut [f32], end: usize, lm: usize) {
    for i in 0..end {
        let lo = (EBANDS[i] as usize) << lm;
        let hi = (EBANDS[i + 1] as usize) << lm;
        let xy = crate::arch::mathops::celt_inner_prod(&x[lo..hi], &x[lo..hi]);
        band_e[i] = celt_sqrt(1e-27f32 + xy);
    }
}

/// `amp2Log2` (float build) for one channel.
pub fn amp2_log2(eff_end: usize, end: usize, band_e: &[f32], band_log_e: &mut [f32]) {
    for i in 0..eff_end {
        band_log_e[i] = celt_log2(band_e[i]) - EMEANS[i];
    }
    for v in &mut band_log_e[eff_end..end] {
        *v = -14.0;
    }
}

/// `normalise_bands` (float build) for one channel.
pub fn normalise_bands(freq: &[f32], x: &mut [f32], band_e: &[f32], end: usize, lm: usize) {
    for i in 0..end {
        let g = 1.0f32 / (1e-27f32 + band_e[i]);
        for j in (EBANDS[i] as usize) << lm..(EBANDS[i + 1] as usize) << lm {
            x[j] = freq[j] * g;
        }
    }
}

/// `loss_distortion` (float build), `c` channels back to back.
pub(crate) fn loss_distortion(e_bands: &[f32], old: &[f32], start: usize, end: usize, c: usize) -> f32 {
    let mut dist = 0.0f32;
    // stock arm64: clang vectorizes each channel's loop 8 wide with the sum unfused, the scalar
    // remainder fused
    let n = end.saturating_sub(start);
    let fused_from = match (crate::arch::stock_x86::arm_fma(), n >= 8) {
        (false, _) => n,
        (true, true) => n & !7,
        (true, false) => 0,
    };
    for ch in 0..c {
        for i in start..start + fused_from {
            let d = e_bands[i + ch * NB_EBANDS] - old[i + ch * NB_EBANDS];
            dist += d * d;
        }
        for i in start + fused_from..end {
            let d = e_bands[i + ch * NB_EBANDS] - old[i + ch * NB_EBANDS];
            dist = d.mul_add(d, dist);
        }
    }
    if dist < 200.0 {
        dist
    } else {
        200.0
    }
}

/// `quant_coarse_energy_impl` (float build), no LFE.
#[allow(clippy::too_many_arguments)]
pub(crate) fn quant_coarse_energy_impl(
    c: usize,
    start: usize,
    end: usize,
    e_bands: &[f32],
    old: &mut [f32],
    budget: i32,
    error: &mut [f32],
    enc: &mut RangeEncoder,
    lm: usize,
    intra: bool,
    max_decay: f32,
) -> i32 {
    let mut badness = 0;
    let mut prev = [0.0f32; 2];
    if enc.tell() + 3 <= budget {
        enc.bit_logp(intra, 3);
    }
    let (model, coef, beta) = coarse_params(lm, intra);
    for i in start..end {
        for ch in 0..c {
            let k = i + ch * NB_EBANDS;
            let x = e_bands[k];
            let old_e = max32(-9.0f32, old[k]);
            let f = crate::arch::mathops::madd(-coef, old_e, x, crate::arch::stock_x86::arm_fma()) - prev[ch];
            let mut qi = floor_i32(0.5f32 + f);
            let decay_bound = max32(-28.0f32, old[k]) - max_decay;
            if qi < 0 && x < decay_bound {
                qi += (decay_bound - x) as i32;
                if qi > 0 {
                    qi = 0;
                }
            }
            let qi0 = qi;
            let tell = enc.tell();
            let bits_left = budget - tell - 3 * c as i32 * (end - i) as i32;
            if i != start && bits_left < 30 {
                if bits_left < 24 {
                    qi = qi.min(1);
                }
                if bits_left < 16 {
                    qi = qi.max(-1);
                }
            }
            if budget - tell >= 15 {
                let pi = 2 * i.min(20);
                enc.laplace(&mut qi, (model[pi] as u32) << 7, (model[pi + 1] as i32) << 6);
            } else if budget - tell >= 2 {
                qi = qi.clamp(-1, 1);
                enc.icdf(((2 * qi) ^ -((qi < 0) as i32)) as usize, &SMALL_ENERGY_ICDF, 2);
            } else if budget - tell >= 1 {
                qi = qi.min(0);
                enc.bit_logp(-qi != 0, 1);
            } else {
                qi = -1;
            }
            error[k] = f - qi as f32;
            badness += (qi0 - qi).abs();
            let q = qi as f32;
            old[k] = coarse_update(old_e, &mut prev[ch], q, coef, beta);
        }
    }
    badness
}


/// State of the CELT encoder proper (`celt_encoder.c`'s `st->`): the energies and decisions it
/// carries from frame to frame. Reset as a whole on a mode switch (`reset_celt`).
pub(crate) struct CeltState {
    pub(crate) fe: Frontend,
    pub(crate) old_band_e: [f32; 2 * NB_EBANDS],
    pub(crate) old_log_e: [f32; 2 * NB_EBANDS],
    pub(crate) old_log_e2: [f32; 2 * NB_EBANDS],
    pub(crate) energy_error: [f32; 2 * NB_EBANDS],
    pub(crate) delayed_intra: f32,
    pub(crate) spread_decision: i32,
    pub(crate) tonal_average: i32,
    pub(crate) hf_average: i32,
    pub(crate) tapset_decision: i32,
    pub(crate) intensity: i32,
    pub(crate) stereo_saving: f32,
    pub(crate) last_coded_bands: usize,
    pub(crate) consec_transient: i32,
    /// `st->rng`: final range coder state of the previous frame; seeds the
    /// folding noise of the resynthesising (complexity >= 8 stereo) band coder.
    pub(crate) rng: u32,
    pub(crate) pf: PfState,
    /// What the CELT encoder holds of it (`CELT_SET_ANALYSIS`, cleared by `OPUS_RESET_STATE`).
    pub(crate) celt_ai: AnalysisInfo,
    /// `CELT_SET_SILK_INFO`: SILK `signalType` / quantisation offset of the hybrid frame.
    pub(crate) celt_silk: (i32, i32),
    pub(crate) spec_avg: f32,
    pub(crate) vbr_reservoir: i32,
    pub(crate) vbr_drift: i32,
    pub(crate) vbr_offset: i32,
    pub(crate) vbr_count: i32,
}

impl CeltState {
    pub(crate) fn new(ch: usize) -> Self {
        CeltState {
            fe: Frontend::new(ch),
            old_band_e: [0.0; 2 * NB_EBANDS],
            old_log_e: [-28.0; 2 * NB_EBANDS],
            old_log_e2: [-28.0; 2 * NB_EBANDS],
            energy_error: [0.0; 2 * NB_EBANDS],
            delayed_intra: 1.0,
            spread_decision: 2,
            tonal_average: 256,
            hf_average: 0,
            tapset_decision: 0,
            intensity: 0,
            stereo_saving: 0.0,
            last_coded_bands: 0,
            consec_transient: 0,
            rng: 0,
            pf: PfState { period: 0, gain: 0.0, tapset: 0 },
            celt_ai: AnalysisInfo::default(),
            celt_silk: (0, 0),
            spec_avg: 0.0,
            vbr_reservoir: 0,
            vbr_drift: 0,
            vbr_offset: 0,
            vbr_count: 0,
        }
    }
}

/// `hysteresis_decision` (float build).
pub(crate) fn hysteresis_decision(val: f32, thresholds: &[f32], hysteresis: &[f32], prev: i32) -> i32 {
    let n = thresholds.len() as i32;
    let mut i = 0i32;
    while i < n {
        if val < thresholds[i as usize] {
            break;
        }
        i += 1;
    }
    if i > prev && val < thresholds[prev as usize] + hysteresis[prev as usize] {
        i = prev;
    }
    if i < prev && val > thresholds[prev as usize - 1] - hysteresis[prev as usize - 1] {
        i = prev;
    }
    i
}

/// `stereo_analysis` (float build): true selects L/R ("dual stereo").
pub(crate) fn stereo_analysis(x: &[f32], lm: usize, n0: usize) -> bool {
    const EPSILON: f32 = 1e-15f32;
    let (mut sum_lr, mut sum_ms) = (EPSILON, EPSILON);
    for i in 0..13 {
        for j in (EBANDS[i] as usize) << lm..(EBANDS[i + 1] as usize) << lm {
            let l = x[j];
            let r = x[n0 + j];
            let m = l + r;
            let s = l - r;
            sum_lr += l.abs() + r.abs();
            sum_ms += m.abs() + s.abs();
        }
    }
    sum_ms *= 0.707107f32;
    let mut thetas = 13;
    // We don't need thetas for lower bands with LM<=1.
    if lm <= 1 {
        thetas -= 8;
    }
    let e13 = (EBANDS[13] as i32) << (lm + 1);
    (e13 + thetas) as f32 * sum_ms > e13 as f32 * sum_lr
}

/// `alloc_trim_analysis` (float build), no analysis info, no surround.
#[allow(clippy::too_many_arguments)]
pub(crate) fn alloc_trim_analysis(
    c: usize,
    x: &[f32],
    band_log_e: &[f32],
    end: usize,
    lm: usize,
    n0: usize,
    stereo_saving: &mut f32,
    tf_estimate: f32,
    intensity: i32,
    equiv_rate: i32,
    tonality_slope: Option<f32>,
) -> i32 {
    let mut trim = 5.0f32;
    if equiv_rate < 64000 {
        trim = 4.0f32;
    } else if equiv_rate < 80000 {
        let frac = (equiv_rate - 64000) >> 10;
        trim = crate::arch::mathops::madd(1.0f32 / 16.0f32, frac as f32, 4.0f32, crate::arch::stock_x86::arm_fma());
    }
    if c == 2 {
        let band = |i: usize| {
            let lo = (EBANDS[i] as usize) << lm;
            let hi = (EBANDS[i + 1] as usize) << lm;
            crate::arch::mathops::celt_inner_prod(&x[lo..hi], &x[n0 + lo..n0 + hi])
        };
        let mut sum = 0.0f32;
        for i in 0..8 {
            sum += band(i);
        }
        sum *= 0.125f32;
        sum = min32(1.0f32, sum.abs());
        let mut min_xc = sum;
        for i in 8..intensity.max(8) as usize {
            min_xc = min32(min_xc, band(i).abs());
        }
        min_xc = min32(1.0f32, min_xc.abs());
        let fma = crate::arch::stock_x86::arm_fma();
        let log_xc = celt_log2(crate::arch::mathops::madd(-sum, sum, 1.001f32, fma));
        let log_xc2 = max32(0.5f32 * log_xc, celt_log2(crate::arch::mathops::madd(-min_xc, min_xc, 1.001f32, fma)));
        trim += max32(-4.0f32, 0.75f32 * log_xc);
        *stereo_saving = min32(*stereo_saving + 0.25f32, -(0.5f32 * log_xc2));
    }
    let mut diff = 0.0f32;
    // stock arm64: clang vectorizes each channel's loop 8 wide with the sum unfused, the scalar
    // remainder fused
    let fma = crate::arch::stock_x86::arm_fma();
    let nb = end - 1;
    let fused_from = if !fma {
        nb
    } else if nb >= 8 {
        nb & !7
    } else {
        0
    };
    for ch in 0..c {
        for i in 0..fused_from {
            let (v, k) = (band_log_e[i + ch * NB_EBANDS], (2 + 2 * i as i32 - end as i32) as f32);
            diff += v * k;
        }
        for i in fused_from..nb {
            let (v, k) = (band_log_e[i + ch * NB_EBANDS], (2 + 2 * i as i32 - end as i32) as f32);
            diff = v.mul_add(k, diff);
        }
    }
    diff /= (c * (end - 1)) as f32;
    let t = (diff + 1.0f32) / 6.0f32;
    let t = if t < 2.0 { t } else { 2.0 };
    let t = if t > -2.0 { t } else { -2.0 };
    trim -= t;
    trim -= 0.0f32; // surround_trim
    trim -= 2.0f32 * tf_estimate;
    if let Some(sl) = tonality_slope {
        let v = 2.0f32 * (sl + 0.05f32);
        trim -= max32(-2.0f32, min32(2.0f32, v));
    }
    let idx = floor_i32(0.5f32 + trim);
    idx.clamp(0, 10)
}

/// Encoder side of the allocation symbols (`encode=1` branches of rate.c).
pub struct EncAlloc<'a> {
    pub enc: &'a mut RangeEncoder,
    pub prev: i32,
    pub signal_bandwidth: i32,
    pub intensity: i32,
    pub dual_stereo: bool,
}

impl crate::celt::rate::AllocIo for EncAlloc<'_> {
    fn skip(&mut self, j: usize, coded_bands: usize, start: usize, band_bits: i32, band_width: i32, lm: i32) -> bool {
        let depth_threshold = if coded_bands > 17 {
            if (j as i32) < self.prev {
                7
            } else {
                9
            }
        } else {
            0
        };
        if coded_bands <= start + 2
            || (band_bits > ((depth_threshold * band_width) << lm << 3) >> 4 && j as i32 <= self.signal_bandwidth)
        {
            self.enc.bit_logp(true, 1);
            true
        } else {
            self.enc.bit_logp(false, 1);
            false
        }
    }
    fn intensity(&mut self, intensity: &mut i32, coded_bands: usize, start: usize) {
        *intensity = (*intensity).min(coded_bands as i32);
        self.enc.uint((*intensity - start as i32) as u32, (coded_bands + 1 - start) as u32);
    }
    fn dual_stereo(&mut self, dual_stereo: &mut bool) {
        self.enc.bit_logp(*dual_stereo, 1);
    }
    fn intensity_in(&self) -> i32 {
        self.intensity
    }
    fn dual_stereo_in(&self) -> bool {
        self.dual_stereo
    }
}

/// `quant_fine_energy` (float build), mono, `prev_quant == NULL`.
/// `quant_fine_energy` (float build), `prev_quant == NULL`, `c` channels.
pub fn quant_fine_energy(
    c: usize,
    start: usize,
    end: usize,
    old: &mut [f32],
    error: &mut [f32],
    extra_quant: &[i32],
    enc: &mut RangeEncoder,
) {
    for i in start..end {
        let eq = extra_quant[i];
        if eq <= 0 {
            continue;
        }
        let extra = 1i32 << eq;
        if enc.tell() + c as i32 * eq > (enc.storage() * 8) as i32 {
            continue;
        }
        for ch in 0..c {
            let k = i + ch * NB_EBANDS;
            let mut q2 = floor_i32((error[k] * 1.0f32 + 0.5f32) * extra as f32);
            if q2 > extra - 1 {
                q2 = extra - 1;
            }
            if q2 < 0 {
                q2 = 0;
            }
            enc.bits(q2 as u32, eq as u32);
            let offset = fine_offset(q2, eq);
            old[k] += offset;
            error[k] -= offset;
        }
    }
}

/// `quant_energy_finalise` (float build), `c` channels.
#[allow(clippy::too_many_arguments)]
pub fn quant_energy_finalise(
    c: usize,
    start: usize,
    end: usize,
    old: &mut [f32],
    error: &mut [f32],
    fine_quant: &[i32],
    fine_priority: &[i32],
    mut bits_left: i32,
    enc: &mut RangeEncoder,
) {
    for prio in 0..2 {
        let mut i = start;
        while i < end && bits_left >= c as i32 {
            if fine_quant[i] >= 8 || fine_priority[i] != prio {
                i += 1;
                continue;
            }
            for ch in 0..c {
                let k = i + ch * NB_EBANDS;
                let q2 = if error[k] < 0.0 { 0 } else { 1 };
                enc.bits(q2 as u32, 1);
                let offset = finalise_offset(q2, fine_quant[i]);
                old[k] += offset;
                error[k] -= offset;
                bits_left -= 1;
            }
            i += 1;
        }
    }
}

/// `compute_vbr` (float build, no analysis info, no surround mask, no LFE).
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_vbr(
    base_target: i32,
    lm: usize,
    bitrate: i32,
    last_coded_bands: usize,
    c: usize,
    intensity: i32,
    constrained: bool,
    stereo_saving: f32,
    tot_boost: i32,
    tf_estimate: f32,
    pitch_change: bool,
    max_depth: f32,
    temporal_vbr: f32,
    analysis: Option<(f32, f32)>,
    dbg: &Dbg,
) -> i32 {
    dbg.f("vbr_tvbr", &[temporal_vbr]);
    dbg.f("vbr_tf", &[tf_estimate]);
    dbg.one("vbr_bitrate", bitrate);
    dbg.one("vbr_tot_boost", tot_boost);
    let coded_bands = if last_coded_bands != 0 { last_coded_bands } else { NB_EBANDS };
    let mut coded_bins = (EBANDS[coded_bands] as i32) << lm;
    if c == 2 {
        coded_bins += (EBANDS[(intensity as usize).min(coded_bands)] as i32) << lm;
    }
    let mut target = base_target;
    if let Some((activity, _)) = analysis {
        if activity < 0.4f32 {
            target -= (((coded_bins << 3) as f32) * (0.4f32 - activity)) as i32;
        }
    }
    if c == 2 {
        let csb = (intensity as usize).min(coded_bands);
        let dof = ((EBANDS[csb] as i32) << lm) - csb as i32;
        // Maximum fraction of the bits we can save if the signal is mono.
        let max_frac = (0.8f32 * dof as f32) / coded_bins as f32;
        let saving = min32(stereo_saving, 1.0f32);
        let a = max_frac * target as f32;
        let b = (saving - 0.1f32) * ((dof << 3) as f32);
        target -= (if a < b { a } else { b }) as i32;
    }
    // Boost according to dynalloc (minus the average), then the transient boost.
    target += tot_boost - (19 << lm);
    target += ((tf_estimate - 0.044f32) * target as f32) as i32;
    if let Some((_, tonality)) = analysis {
        // Tonality boost (compensating for the average).
        let tonal = max32(0.0f32, tonality - 0.15f32) - 0.12f32;
        let mut tonal_target = target + ((((coded_bins << 3) as f32) * 1.2f32) * tonal) as i32;
        if pitch_change {
            tonal_target += (((coded_bins << 3) as f32) * 0.8f32) as i32;
        }
        target = tonal_target;
    }
    {
        let bins = (EBANDS[NB_EBANDS - 2] as i32) << lm;
        let mut floor_depth = (((c as i32 * bins) << 3) as f32 * max_depth) as i32;
        floor_depth = floor_depth.max(target >> 2);
        target = target.min(floor_depth);
    }
    if constrained {
        target = base_target + (0.67f32 * (target - base_target) as f32) as i32;
    }
    if tf_estimate < 0.2f32 {
        let amount = 0.0000031f32 * (0.max(32000.min(96000 - bitrate))) as f32;
        let tvbr_factor = temporal_vbr * amount;
        target += (tvbr_factor * target as f32) as i32;
    }
    dbg.one("vbr_pre_double", target);
    target.min(2 * base_target)
}

/// `patch_transient_decision`.
pub(crate) fn patch_transient_decision(new_e: &[f32], old_e: &[f32], start: usize, end: usize, c: usize) -> bool {
    let mut spread_old = [0.0f32; 26];
    if c == 1 {
        spread_old[start] = old_e[start];
        for i in start + 1..end {
            spread_old[i] = max32(spread_old[i - 1] - 1.0f32, old_e[i]);
        }
    } else {
        spread_old[start] = max32(old_e[start], old_e[start + NB_EBANDS]);
        for i in start + 1..end {
            spread_old[i] = max32(spread_old[i - 1] - 1.0f32, max32(old_e[i], old_e[i + NB_EBANDS]));
        }
    }
    for i in (start..end - 1).rev() {
        spread_old[i] = max32(spread_old[i], spread_old[i + 1] - 1.0f32);
    }
    let mut mean_diff = 0.0f32;
    for ch in 0..c {
        for i in start.max(2)..end - 1 {
            let x1 = max32(0.0, new_e[i + ch * NB_EBANDS]);
            let x2 = max32(0.0, spread_old[i]);
            mean_diff += max32(0.0, x1 - x2);
        }
    }
    mean_diff /= (c * (end - 1 - start.max(2))) as f32;
    mean_diff > 1.0f32
}

// ---- CELT frame encoder ----

/// What the Opus layer tells the CELT encoder about a frame: the settings of `CELTEncoder` and
/// the per-frame controls of `celt_encode_with_ec`.
pub(crate) struct FrameParams<'a> {
    /// `CC`: channels of the input.
    pub(crate) input_channels: usize,
    /// `C`: channels coded in the stream; they differ when a stereo input is coded as mono.
    pub(crate) stream_channels: usize,
    /// End band of the coded bandwidth.
    pub(crate) end_band: usize,
    pub(crate) complexity: i32,
    pub(crate) lsb_depth: i32,
    /// Constrained VBR (`OPUS_SET_VBR_CONSTRAINT`).
    pub(crate) constrained_vbr: bool,
    /// Code the frame without inter-frame energy prediction.
    pub(crate) force_intra: bool,
    /// `CELT_SET_PREDICTION(0)`-style: no pitch post-filter on this frame.
    pub(crate) disable_pf: bool,
    pub(crate) dbg: &'a Dbg,
}

/// Hybrid input of `encode_frame`: the range coder holds the SILK frame already.
pub(crate) struct HybridIn {
    /// `None`: a fresh range coder (CELT prefill frame of a hybrid stream)
    pub(crate) enc: Option<RangeEncoder>,
}

/// Frame encoder. CBR: `nbytes` payload bytes. VBR (`vbr_bitrate` set):
/// `nbytes` is the cap; the size comes from `compute_vbr` and the reservoir.
/// `pcm` is the conditioned input (DC-rejected, delay-compensated, faded: the Opus layer's job).
/// Returns the packet and the range coder's `tell` after the frame.
///
/// The body follows `celt_encode_with_ec` and runs in these phases (each starts with a
/// `// ---- N. ... ----` header below); the order is the bitstream order and must not change:
///
/// 1. Frame setup: geometry, channels, band range
/// 2. Byte budget
/// 3. (Input conditioning happens in the Opus layer: DC rejection, NaN guard, delay compensation, fades)
/// 4. Time-domain analysis, silence flag, range coder start
/// 5. Prefilter (pitch search and comb filter)
/// 6. Transient flag and forward MDCT
/// 7. Inputs of the dynalloc analysis: second MDCT, temporal VBR, late transient patch
/// 8. Dynalloc analysis
/// 9. Coarse energy
/// 10. TF resolution
/// 11. Spreading decision
/// 12. Dynalloc coding
/// 13. Allocation trim
/// 14. VBR: final size of the frame
/// 15. Bit allocation
/// 16. Fine energy, band quantisation, anti-collapse bit, leftover energy bits
/// 17. State updates and output
pub(crate) fn encode_frame(
    celt: &mut CeltState,
    p: &FrameParams,
    pcm: &[f32],
    nbytes: usize,
    vbr_bitrate: Option<i32>,
    hy: Option<HybridIn>,
) -> (Vec<u8>, i32) {
    // ---- 1. Frame setup: geometry, channels, band range ----
    let hybrid = hy.is_some();
    let (silk_signal_type, silk_offset) = celt.celt_silk;
    // hybrid: the range coder already holds the SILK frame, `pcm` is the
    // dc-rejected, delay-compensated, gain-faded input
    let mut hy_enc = hy.and_then(|h| h.enc);
    // `cc`: channels of the input (CELT `CC`), `ch`: channels coded in the
    // stream (CELT `C`); they differ when a stereo input is coded as mono.
    let cc = p.input_channels;
    let ch = p.stream_channels;
    let an_info = celt.celt_ai;
    let n = pcm.len() / cc;
    let lm: usize = match n {
        120 => 0,
        240 => 1,
        480 => 2,
        960 => 3,
        _ => panic!("bad frame size"),
    };
    #[allow(non_snake_case)]
    let LM = lm;
    let end = p.end_band;
    let start = if hybrid { 17usize } else { 0 };
    let (tell0, tell0_frac) = hy_enc.as_ref().map_or((1, 8), |e| (e.tell(), e.tell_frac() as i32));
    let nb_filled = if hybrid { (tell0 + 4) >> 3 } else { 0 };
    // ---- 2. Byte budget ----
    // Byte budget. VBR starts from the cap the Opus layer hands to CELT
    // (`nbytes`, at most 1275) and is cut down by the CVBR bound, by
    // silence, and finally by the VBR target.
    let constrained = !hybrid && p.constrained_vbr;
    let (mut nb_compressed, storage, vbr_rate, effective_bytes, equiv_rate) = if let Some(bitrate) = vbr_bitrate {
        let vbr_rate = ((bitrate as i64 * 6 / (6 * 48000 / n as i64)) as i32) << 3;
        let nbc = nbytes as i32;
        let ov = (40 * ch as i32 + 20) * ((400 >> LM) - 50);
        let eq = ((nbc * 8 * 50) << (3 - LM)).min(i32::MAX) - ov;
        (nbc, nbytes, vbr_rate, vbr_rate >> 6, eq.min(bitrate - ov))
    } else {
        let ov = (40 * ch as i32 + 20) * ((400 >> LM) - 50);
        (nbytes as i32, nbytes, 0, nbytes as i32 - nb_filled, ((nbytes as i32 * 8 * 50) << (3 - LM)) - ov)
    };
    let mut nb_available_bytes = nb_compressed - nb_filled;
    let mut shrink_to: Option<usize> = None;
    if vbr_rate > 0 && constrained {
        let max_allowed = ((vbr_rate + vbr_rate - celt.vbr_reservoir) >> 6).max(2).min(nb_available_bytes);
        if max_allowed < nb_available_bytes {
            nb_compressed = nb_filled + max_allowed;
            nb_available_bytes = max_allowed;
            shrink_to = Some(max_allowed as usize);
        }
    }
    let mut total_bits = nb_compressed * 8;
    let mut effective_bytes = effective_bytes;
    let dbg = p.dbg;
    dbg.one("frame", n as i32);
    // ---- 3. Input conditioning: done by the Opus layer, `pcm` is the CELT input ----
    // ---- 4. Time-domain analysis, silence flag, range coder start ----
    // Reduces the likelihood of energy instability on fricatives at low
    // bitrate in hybrid mode, while keeping real transients on vowels.
    let allow_weak = hybrid && effective_bytes < 15 && silk_signal_type != 2;
    let mut prep = celt.fe.prepare(pcm, p.complexity, p.lsb_depth, ch, allow_weak, dbg);
    // the silence flag only exists when the range coder is still empty
    let silence = prep.silence && tell0 == 1;
    let mut tf_estimate = prep.tf_estimate;
    let mut enc = hy_enc.take().unwrap_or_else(|| RangeEncoder::new(storage));
    if let Some(sz) = shrink_to {
        enc.shrink(sz);
    }
    if tell0 == 1 {
        enc.bit_logp(silence, 15); // silence flag
    }
    if silence {
        if vbr_rate > 0 {
            nb_compressed = nb_compressed.min(nb_filled + 2);
            effective_bytes = nb_compressed;
            total_bits = nb_compressed * 8;
            nb_available_bytes = 2;
            enc.shrink(nb_compressed as usize);
        }
        let t = total_bits - enc.tell();
        enc.add_nbits_total(t);
    }
    // ---- 5. Prefilter (pitch search and comb filter) ----
    // Prefilter: `tell` is 1 here unless silence moved it to the payload end.
    let pf_enabled = nb_available_bytes > 12 * ch as i32
        && !hybrid
        && !silence
        && enc.tell() + 16 <= total_bits
        && !p.disable_pf;
    let tapset_decision = celt.tapset_decision as usize;
    let pf = celt.fe.run_prefilter(
        &mut prep,
        pf_enabled,
        p.complexity,
        nb_available_bytes,
        &mut celt.pf,
        tapset_decision,
        an_info.valid.then_some(an_info.max_pitch_ratio),
    );
    if !pf.pf_on {
        // C: `tell` is reset to the whole payload after a silence flag, so
        // no postfilter flag follows it (matters for the final `rng`).
        if !hybrid && !silence && enc.tell() + 16 <= total_bits {
            enc.bit_logp(false, 1);
        }
    } else {
        enc.bit_logp(true, 1);
        let pi = pf.pitch_index + 1;
        let octave = (32 - (pi as u32).leading_zeros()) as i32 - 5;
        enc.uint(octave as u32, 6);
        enc.bits((pi - (16 << octave)) as u32, (4 + octave) as u32);
        enc.bits(pf.qg as u32, 3);
        enc.icdf(tapset_decision, &[2, 1, 0], 2);
    }
    let pitch_change = (pf.gain1 > 0.4f32 || celt.pf.gain > 0.4f32)
        && (!an_info.valid || an_info.tonality as f64 > 0.3)
        && (pf.pitch_index as f64 > 1.26 * celt.pf.period as f64
            || (pf.pitch_index as f64) < 0.79 * celt.pf.period as f64);
    // ---- 6. Transient flag and forward MDCT ----
    let mut is_transient = prep.is_transient;
    let mut transient_got_disabled = false;
    if LM > 0 && enc.tell() + 3 <= total_bits {
        // short blocks iff transient
    } else {
        is_transient = false;
        transient_got_disabled = true;
    }
    let an = celt.fe.transform(&prep.inb, LM, is_transient, end, ch);
    dbg.f("freq", &an.freq);
    dbg.f("bandE", &an.band_e[..ch * NB_EBANDS]);
    dbg.f("bandLogE", &an.band_log_e[..ch * NB_EBANDS]);
    dbg.f("X", &an.x);
    let mut an = an;
    let mut band_log_e = an.band_log_e;
    let mut band_log_e2 = band_log_e;
    // ---- 7. Inputs of the dynalloc analysis: second MDCT, temporal VBR, late transient patch ----
    // Complexity >= 8: on transient frames the dynalloc analysis compares
    // against the energies of a second, long-block MDCT (`secondMdct`).
    if is_transient && p.complexity >= 8 {
        let long = celt.fe.transform(&prep.inb, LM, false, end, ch);
        band_log_e2 = long.band_log_e;
        for c in 0..ch {
            for i in 0..end {
                band_log_e2[NB_EBANDS * c + i] = crate::arch::mathops::madd(
                    0.5f32,
                    LM as f32,
                    band_log_e2[NB_EBANDS * c + i],
                    crate::arch::stock_x86::arm_fma(),
                );
            }
        }
    }
    // Temporal VBR (float build: the shifts are identities).
    let temporal_vbr = {
        let mut follow = -10.0f32;
        let mut frame_avg = 0.0f32;
        let offset = if is_transient { 0.5f32 * LM as f32 } else { 0.0 };
        for i in start..end {
            follow = max32(follow - 1.0f32, band_log_e[i] - offset);
            if ch == 2 {
                follow = max32(follow, band_log_e[i + NB_EBANDS] - offset);
            }
            frame_avg += follow;
        }
        frame_avg /= (end - start) as f32;
        let tv = min32(3.0f32, max32(-1.5f32, frame_avg - celt.spec_avg));
        celt.spec_avg =
            crate::arch::mathops::madd(0.02f32, tv, celt.spec_avg, crate::arch::stock_x86::arm_fma());
        tv
    };
    // Last chance to catch a transient missed by the time-domain analysis.
    if LM > 0
        && enc.tell() + 3 <= total_bits
        && !is_transient
        && p.complexity >= 5
        && !hybrid
        && patch_transient_decision(&band_log_e, &celt.old_band_e, start, end, ch)
    {
        is_transient = true;
        an = celt.fe.transform(&prep.inb, LM, true, end, ch);
        band_log_e = an.band_log_e;
        for c in 0..ch {
            for i in 0..end {
                band_log_e2[NB_EBANDS * c + i] = crate::arch::mathops::madd(
                    0.5f32,
                    LM as f32,
                    band_log_e2[NB_EBANDS * c + i],
                    crate::arch::stock_x86::arm_fma(),
                );
            }
        }
        tf_estimate = 0.2f32;
    }
    if LM > 0 && enc.tell() + 3 <= total_bits {
        enc.bit_logp(is_transient, 3);
    }
    // ---- 8. Dynalloc analysis ----
    let d = dynalloc_analysis(
        ch,
        &band_log_e,
        &band_log_e2,
        &celt.old_band_e,
        LM,
        effective_bytes,
        is_transient,
        prep.tone_freq,
        prep.toneishness,
        if vbr_rate > 0 { Some(constrained) } else { None },
        p.lsb_depth,
        an_info.valid.then_some(&an_info.leak_boost),
        start,
        end,
    );
    dbg.i("offsets", &d.offsets);
    dbg.i("importance", &d.importance);
    dbg.i("spread_weight", &d.spread_weight);
    dbg.f("maxDepth", &[d.max_depth]);
    dbg.one("tot_boost", d.tot_boost);
    let mut tf_res = [0i32; NB_EBANDS];
    let mut tf_select = 0;
    // CC==2 && C==1: the downmix lives in channel 0
    let tf_chan = if cc == 2 && ch == 1 { 0 } else { prep.tf_chan };
    let enable_tf =
        effective_bytes >= 15 * ch as i32 && !hybrid && p.complexity >= 2 && prep.toneishness < 0.98f32;
    if enable_tf {
        let lambda = 80.max(20480 / effective_bytes + 2);
        tf_select = tf_analysis(
            end,
            is_transient,
            &mut tf_res,
            lambda,
            &an.x[tf_chan * n..(tf_chan + 1) * n],
            LM,
            tf_estimate,
            &d.importance,
        );
    } else if hybrid && prep.weak_transient {
        // weak transients: long window plus TF resolution, which is imperfect
        // enough not to collapse the energy at low bitrate
        for v in tf_res.iter_mut().take(end) {
            *v = 1;
        }
    } else if hybrid && effective_bytes < 15 && silk_signal_type != 2 {
        // low-bitrate hybrid: 5 ms rather than 2.5 ms temporal resolution
        for v in tf_res.iter_mut().take(end) {
            *v = 0;
        }
        tf_select = is_transient as i32;
    } else {
        for v in tf_res.iter_mut() {
            *v = is_transient as i32;
        }
    }
    for c in 0..ch {
        for i in start..end {
            let k = i + c * NB_EBANDS;
            if (band_log_e[k] - celt.old_band_e[k]).abs() < 2.0f32 {
                band_log_e[k] = crate::arch::mathops::madd(
                    -0.25f32,
                    celt.energy_error[k],
                    band_log_e[k],
                    crate::arch::stock_x86::arm_fma(),
                );
            }
        }
    }
    // ---- 9. Coarse energy ----
    // quant_coarse_energy (optionally two-pass for complexity >= 4)
    let mut error = [0.0f32; 2 * NB_EBANDS];
    {
        let mut two_pass = p.complexity >= 4;
        let mut intra = p.force_intra
            || (!two_pass
                && celt.delayed_intra > (2 * ch * (end - start)) as f32
                && nb_available_bytes > (end - start) as i32 * ch as i32);
        let new_distortion = loss_distortion(&band_log_e, &celt.old_band_e, start, end, ch);
        if enc.tell() + 3 > total_bits {
            two_pass = false;
            intra = false;
        }
        let mut max_decay = 16.0f32;
        if end - start > 10 {
            let m = 0.125f32 * nb_available_bytes as f32;
            max_decay = if max_decay < m { max_decay } else { m };
        }
        let start_state = enc.clone();
        let mut old_intra = celt.old_band_e;
        let mut error_intra = [0.0f32; 2 * NB_EBANDS];
        let mut badness1 = 0;
        if two_pass || intra {
            badness1 = quant_coarse_energy_impl(
                ch,
                start,
                end,
                &band_log_e,
                &mut old_intra,
                total_bits,
                &mut error_intra,
                &mut enc,
                LM,
                true,
                max_decay,
            );
        }
        if !intra {
            let intra_state = enc.clone();
            let tell_intra = enc.tell_frac();
            enc = start_state;
            let badness2 = quant_coarse_energy_impl(
                ch,
                start,
                end,
                &band_log_e,
                &mut celt.old_band_e,
                total_bits,
                &mut error,
                &mut enc,
                LM,
                false,
                max_decay,
            );
            // loss_rate is 0, so intra_bias is 0.
            if two_pass
                && (badness1 < badness2 || (badness1 == badness2 && enc.tell_frac() as i32 > tell_intra as i32))
            {
                enc = intra_state;
                celt.old_band_e = old_intra;
                error = error_intra;
                intra = true;
            }
        } else {
            celt.old_band_e = old_intra;
            error = error_intra;
        }
        if intra {
            celt.delayed_intra = new_distortion;
        } else {
            celt.delayed_intra = crate::arch::mathops::madd(
                PRED_COEF[LM] * PRED_COEF[LM],
                celt.delayed_intra,
                new_distortion,
                crate::arch::stock_x86::arm_fma(),
            );
        }
    }
    dbg.f("oldBandE", &celt.old_band_e[..ch * NB_EBANDS]);
    dbg.f("error", &error[..ch * NB_EBANDS]);
    // ---- 10. TF resolution ----
    // tf_encode
    {
        let mut budget = (enc.storage() * 8) as i32;
        let mut tell = enc.tell();
        let mut logp = if is_transient { 2 } else { 4 };
        let tf_select_rsv = LM > 0 && tell + logp < budget;
        budget -= tf_select_rsv as i32;
        let (mut curr, mut tf_changed) = (0i32, 0usize);
        for i in start..end {
            if tell + logp <= budget {
                enc.bit_logp((tf_res[i] ^ curr) != 0, logp as u32);
                tell = enc.tell();
                curr = tf_res[i];
                tf_changed |= curr as usize;
            } else {
                tf_res[i] = curr;
            }
            logp = if is_transient { 4 } else { 5 };
        }
        let t = &TF_SELECT_TABLE[LM];
        let it = is_transient as usize;
        let mut sel = tf_select;
        if tf_select_rsv && t[4 * it + tf_changed] != t[4 * it + 2 + tf_changed] {
            enc.bit_logp(sel != 0, 1);
        } else {
            sel = 0;
        }
        for v in tf_res.iter_mut().take(end).skip(start) {
            *v = t[4 * it + 2 * sel as usize + *v as usize] as i32;
        }
    }
    dbg.i("tf_res", &tf_res);
    dbg.one("tf_select", tf_select);
    // ---- 11. Spreading decision ----
    // Spread decision: complexity 0 -> SPREAD_NONE.
    if enc.tell() + 4 <= total_bits {
        celt.spread_decision = if hybrid {
            if p.complexity == 0 {
                0
            } else if is_transient {
                2
            } else {
                3
            }
        } else if is_transient || p.complexity < 3 || nb_available_bytes < 10 * ch as i32 {
            if p.complexity == 0 {
                0
            } else {
                2
            }
        } else {
            spreading_decision(
                ch,
                &an.x,
                &mut celt.tonal_average,
                celt.spread_decision,
                &mut celt.hf_average,
                &mut celt.tapset_decision,
                pf.pf_on && !is_transient,
                end,
                LM,
                &d.spread_weight,
            )
        };
        enc.icdf(celt.spread_decision as usize, &SPREAD_ICDF, 5);
    } else {
        celt.spread_decision = 2;
    }
    dbg.one("spread", celt.spread_decision);
    let mut cap = [0i32; NB_EBANDS];
    crate::celt::rate::init_caps(&mut cap, LM, ch);
    dbg.i("cap", &cap);
    // ---- 12. Dynalloc coding ----
    // Dynalloc coding
    let mut offsets = d.offsets;
    let mut dynalloc_logp = 6i32;
    let total_bits_f = total_bits << 3;
    let mut total_boost = 0i32;
    let mut tell = enc.tell_frac() as i32;
    for i in start..end {
        let width = (ch as i32 * (EBANDS[i + 1] - EBANDS[i]) as i32) << LM;
        let quanta = (width << 3).min((6 << 3).max(width));
        let mut loop_logp = dynalloc_logp;
        let mut boost = 0i32;
        let mut j = 0i32;
        while tell + (loop_logp << 3) < total_bits_f - total_boost && boost < cap[i] {
            let flag = j < offsets[i];
            enc.bit_logp(flag, loop_logp as u32);
            tell = enc.tell_frac() as i32;
            if !flag {
                break;
            }
            boost += quanta;
            total_boost += quanta;
            loop_logp = 1;
            j += 1;
        }
        if j > 0 {
            dynalloc_logp = (dynalloc_logp - 1).max(2);
        }
        offsets[i] = boost;
    }
    dbg.i("offsets_final", &offsets);
    let mut dual_stereo = false;
    if ch == 2 {
        const THRESH: [f32; 21] =
            [1., 2., 3., 4., 5., 6., 7., 8., 16., 24., 36., 44., 50., 56., 62., 67., 72., 79., 88., 106., 134.];
        const HYST: [f32; 21] =
            [1., 1., 1., 1., 1., 1., 1., 2., 2., 2., 2., 2., 2., 2., 3., 3., 4., 5., 6., 8., 8.];
        // Always use MS for 2.5 ms frames until we can do a better analysis.
        if LM != 0 {
            dual_stereo = stereo_analysis(&an.x, LM, n);
        }
        celt.intensity = hysteresis_decision((equiv_rate / 1000) as f32, &THRESH, &HYST, celt.intensity);
        celt.intensity = celt.intensity.max(start as i32).min(end as i32);
    }
    // ---- 13. Allocation trim ----
    // Allocation trim
    let mut alloc_trim = 5i32;
    if tell + (6 << 3) <= total_bits_f - total_boost && start > 0 {
        celt.stereo_saving = 0.0;
        enc.icdf(alloc_trim as usize, &TRIM_ICDF, 7);
        tell = enc.tell_frac() as i32;
    } else if tell + (6 << 3) <= total_bits_f - total_boost {
        alloc_trim = alloc_trim_analysis(
            ch,
            &an.x,
            &band_log_e,
            end,
            LM,
            n,
            &mut celt.stereo_saving,
            tf_estimate,
            celt.intensity,
            equiv_rate,
            an_info.valid.then_some(an_info.tonality_slope),
        );
        enc.icdf(alloc_trim as usize, &TRIM_ICDF, 7);
        tell = enc.tell_frac() as i32;
        dbg.one("alloc_trim", alloc_trim);
        dbg.one("tell_after_trim", tell);
    }
    // ---- 14. VBR: final size of the frame ----
    // Variable bitrate: pick the final size of this frame.
    if vbr_rate > 0 {
        let mut min_allowed = ((tell + total_boost + (1 << 6) - 1) >> 6) + 2;
        if hybrid {
            // 37 bits must stay free to signal a redundancy frame
            min_allowed = min_allowed.max((tell0_frac + (37 << 3) + total_boost + (1 << 6) - 1) >> 6);
        }
        let lm_diff = 3 - LM as i32;
        nb_compressed = nb_compressed.min(1275 >> (3 - LM));
        let mut base_target = if hybrid {
            (vbr_rate - ((9 * ch as i32 + 4) << 3)).max(0)
        } else {
            vbr_rate - ((40 * ch as i32 + 20) << 3)
        };
        if constrained {
            base_target += celt.vbr_offset >> lm_diff;
        }
        let mut target = if hybrid {
            // tonal frames (small offset) need more bits than noisy ones
            let mut t = base_target;
            if silk_offset < 100 {
                t += (12 << 3) >> (3 - LM);
            }
            if silk_offset > 100 {
                t -= (18 << 3) >> (3 - LM);
            }
            // boost transients and vowels with significant temporal spikes
            t += ((tf_estimate - 0.25f32) * (50 << 3) as f32) as i32;
            // a strong transient needs enough bits for the first two bands
            if tf_estimate > 0.7f32 {
                t = t.max(50 << 3);
            }
            t
        } else {
            compute_vbr(
                base_target,
                LM,
                equiv_rate,
                celt.last_coded_bands,
                ch,
                celt.intensity,
                constrained,
                celt.stereo_saving,
                d.tot_boost,
                tf_estimate,
                pitch_change,
                d.max_depth,
                temporal_vbr,
                an_info.valid.then_some((an_info.activity, an_info.tonality)),
                dbg,
            )
        };
        dbg.one("vbr_target_pre", target);
        dbg.one("vbr_base", base_target);
        dbg.one("vbr_tell", tell);
        dbg.one("vbr_minallowed", min_allowed);
        // The current offset is removed from the target and the space used
        // so far is added.
        target += tell;
        let mut nb_avail = (target + (1 << 5)) >> 6;
        nb_avail = nb_avail.max(min_allowed).min(nb_compressed);
        let mut delta = target - vbr_rate;
        target = nb_avail << 6;
        if silence {
            nb_avail = 2;
            target = (2 * 8) << 3;
            delta = 0;
        }
        let alpha = if celt.vbr_count < 970 {
            celt.vbr_count += 1;
            1.0f32 / (celt.vbr_count + 20) as f32
        } else {
            0.001f32
        };
        if constrained {
            celt.vbr_reservoir += target - vbr_rate;
            celt.vbr_drift +=
                (alpha * ((delta * (1 << lm_diff)) - celt.vbr_offset - celt.vbr_drift) as f32) as i32;
            celt.vbr_offset = -celt.vbr_drift;
            if celt.vbr_reservoir < 0 {
                // Under the minimum: increase the rate, unless coding silence.
                let adjust = (-celt.vbr_reservoir) / (8 << 3);
                nb_avail += if silence { 0 } else { adjust };
                celt.vbr_reservoir = 0;
            }
        }
        nb_compressed = nb_compressed.min(nb_avail);
        enc.shrink(nb_compressed as usize);
    }
    let nbytes = nb_compressed as usize;
    // ---- 15. Bit allocation ----
    // Bit allocation
    let mut bits = ((nbytes as i32) << 3 << 3) - enc.tell_frac() as i32 - 1;
    let anti_collapse_rsv = if is_transient && LM >= 2 && bits >= ((LM as i32 + 2) << 3) { 1 << 3 } else { 0 };
    bits -= anti_collapse_rsv;
    let mut ea = EncAlloc {
        enc: &mut enc,
        prev: celt.last_coded_bands as i32,
        signal_bandwidth: if an_info.valid {
            let c = ch as i32;
            let min_bw = if equiv_rate < 32000 * c {
                13
            } else if equiv_rate < 48000 * c {
                16
            } else if equiv_rate < 60000 * c {
                18
            } else if equiv_rate < 80000 * c {
                19
            } else {
                20
            };
            an_info.bandwidth.max(min_bw)
        } else {
            end as i32 - 1
        },
        intensity: celt.intensity,
        dual_stereo,
    };
    let alloc =
        crate::celt::rate::compute_allocation(start, end, &offsets, &cap, alloc_trim, bits, ch, LM, &mut ea);
    celt.intensity = alloc.intensity;
    let dual_stereo = alloc.dual_stereo;
    dbg.i("pulses", &alloc.pulses);
    dbg.i("fine_quant", &alloc.fine_quant);
    dbg.i("fine_priority", &alloc.fine_priority);
    dbg.one("balance", alloc.balance);
    dbg.one("codedBands", alloc.coded_bands as i32);
    dbg.one("bits", bits);
    if celt.last_coded_bands != 0 {
        let lcb = celt.last_coded_bands;
        celt.last_coded_bands = (lcb + 1).min((lcb.max(1) - 1).max(alloc.coded_bands));
    } else {
        celt.last_coded_bands = alloc.coded_bands;
    }
    // ---- 16. Fine energy, band quantisation, anti-collapse bit, leftover energy bits ----
    quant_fine_energy(ch, start, end, &mut celt.old_band_e, &mut error, &alloc.fine_quant, &mut enc);
    let mut x = an.x;
    crate::celt::enc_bands::quant_all_bands(
        ch,
        start,
        end,
        &mut x,
        &an.band_e,
        &alloc.pulses,
        is_transient,
        celt.spread_decision as usize,
        dual_stereo,
        celt.intensity,
        &tf_res,
        (nbytes as i32) * (8 << 3) - anti_collapse_rsv,
        alloc.balance,
        &mut enc,
        LM as i32,
        alloc.coded_bands,
        p.complexity,
        &mut celt.rng,
    );
    if anti_collapse_rsv > 0 {
        enc.bits((celt.consec_transient < 2) as u32, 1);
    }
    let bits_left = (nbytes * 8) as i32 - enc.tell();
    quant_energy_finalise(
        ch,
        start,
        end,
        &mut celt.old_band_e,
        &mut error,
        &alloc.fine_quant,
        &alloc.fine_priority,
        bits_left,
        &mut enc,
    );
    // ---- 17. State updates and output ----
    // C clears the whole array (OPUS_CLEAR after quant_fine_energy), so bands
    // at or above `end` carry no stale error into a later wider frame.
    celt.energy_error = [0.0; 2 * NB_EBANDS];
    for c in 0..ch {
        for i in start..end {
            let e = error[i + c * NB_EBANDS];
            celt.energy_error[i + c * NB_EBANDS] = max32(-0.5f32, min32(0.5f32, e));
        }
    }
    if silence {
        celt.old_band_e = [-28.0; 2 * NB_EBANDS];
    }
    celt.pf.period = pf.pitch_index;
    celt.pf.gain = pf.gain1;
    celt.pf.tapset = tapset_decision;
    // State updates (non-transient frame).
    if !is_transient {
        celt.old_log_e2 = celt.old_log_e;
        celt.old_log_e = celt.old_band_e;
    } else {
        for i in 0..2 * NB_EBANDS {
            celt.old_log_e[i] = min32(celt.old_log_e[i], celt.old_band_e[i]);
        }
    }
    if cc == 2 && ch == 1 {
        celt.old_band_e.copy_within(0..NB_EBANDS, NB_EBANDS);
    }
    // In case `start` or `end` change between frames: bands outside restart from silence.
    for c in 0..cc {
        for i in 0..start {
            celt.old_band_e[c * NB_EBANDS + i] = 0.0;
            celt.old_log_e[c * NB_EBANDS + i] = -28.0;
            celt.old_log_e2[c * NB_EBANDS + i] = -28.0;
        }
        for i in end..NB_EBANDS {
            celt.old_band_e[c * NB_EBANDS + i] = 0.0;
            celt.old_log_e[c * NB_EBANDS + i] = -28.0;
            celt.old_log_e2[c * NB_EBANDS + i] = -28.0;
        }
    }
    if is_transient || transient_got_disabled {
        celt.consec_transient += 1;
    } else {
        celt.consec_transient = 0;
    }
    celt.rng = enc.rng();
    enc.done();
    let last_tell = enc.tell();
    (enc.bytes()[..nbytes].to_vec(), last_tell)
}

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::*;

    #[test]
    fn dc_reject_fused2_matches_scalar() {
        let (coef, tiny) = (6.3f32 * 3.0 / 48000.0, 1e-30f32);
        let x: Vec<f32> = (0..1920).map(|i| ((i * 7919) % 2003) as f32 * 7.3 - 7000.0).collect();
        let (mut out, mut mem) = (vec![0.0f32; 1920], [3.5f32, -90.0]);
        let mut m = mem;
        dc_reject_fused2(&x, &mut out, &mut mem, coef, 1.0 - coef, tiny);
        for (i, &v) in x.iter().enumerate() {
            assert_eq!(out[i].to_bits(), (v - m[i % 2]).to_bits(), "sample {i}");
            m[i % 2] = (1.0 - coef).mul_add(m[i % 2], coef.mul_add(v, tiny));
        }
        assert_eq!(m.map(f32::to_bits), mem.map(f32::to_bits));
    }
}
