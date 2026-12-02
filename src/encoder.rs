//! CELT-only Opus encoder, byte-identical with plain-C float libopus
//! (`OPUS_APPLICATION_RESTRICTED_LOWDELAY`, see docs/ENCODER_PLAN.md).
//!
//! Work in progress: milestone 1 (mono, complexity 0, CBR, 20 ms).

use crate::mathops::celt_sqrt;
use crate::mdct::mdct_forward;
use crate::modes::{PREEMPH, WINDOW};
use crate::tables::{EBANDS, EMEANS, NB_EBANDS};

pub const OVERLAP: usize = 120;

/// `celt_log2` of the plain float build: `(float)(1.4426950408889634*log(x))`.
#[inline]
pub fn celt_log2(x: f32) -> f32 {
    (1.442695040888963387f64 * (x as f64).ln()) as f32
}

/// Debug dump of intermediate values in the format of the instrumented
/// libopus (`OPUS_DBG`): one `tag: hex hex ...` line per value group.
pub struct Dbg {
    on: bool,
}

impl Dbg {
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

/// `dc_reject` (float build, mono): 3 Hz high-pass on 48 kHz input.
pub fn dc_reject_mono(input: &[f32], out: &mut [f32], hp_mem: &mut f32) {
    let coef: f32 = 6.3f32 * 3.0f32 / 48000.0f32;
    let coef2: f32 = 1.0f32 - coef;
    const VERY_SMALL: f32 = 1e-30;
    let mut m0 = *hp_mem;
    for (o, &x) in out.iter_mut().zip(input) {
        *o = x - m0;
        m0 = coef * x + VERY_SMALL + coef2 * m0;
    }
    *hp_mem = m0;
}

/// `compute_band_energies` (float build) for one channel, `lm` = log2(M).
pub fn compute_band_energies(x: &[f32], band_e: &mut [f32], end: usize, lm: usize) {
    for i in 0..end {
        let lo = (EBANDS[i] as usize) << lm;
        let hi = (EBANDS[i + 1] as usize) << lm;
        let mut xy = 0.0f32;
        for &v in &x[lo..hi] {
            xy += v * v;
        }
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

/// Front-end output of one frame (mono).
pub struct Analysis {
    pub freq: Vec<f32>,
    pub band_e: [f32; NB_EBANDS],
    pub band_log_e: [f32; NB_EBANDS],
    pub x: Vec<f32>,
}

/// Result of the time-domain stage (pre-emphasis, tone, transient).
pub struct Prepared {
    pub inb: Vec<f32>,
    pub silence: bool,
    pub is_transient: bool,
    pub tf_estimate: f32,
    pub tone_freq: f32,
    pub toneishness: f32,
}

/// `tone_lpc` (float build). Returns None on failure.
fn tone_lpc(x: &[f32], delay: usize) -> Option<[f32; 2]> {
    let len = x.len();
    let (mut r00, mut r01, mut r02) = (0.0f32, 0.0f32, 0.0f32);
    for i in 0..len - 2 * delay {
        r00 += x[i] * x[i];
        r01 += x[i] * x[i + delay];
        r02 += x[i] * x[i + 2 * delay];
    }
    let mut edges = 0.0f32;
    for i in 0..delay {
        edges += x[len + i - 2 * delay] * x[len + i - 2 * delay] - x[i] * x[i];
    }
    let r11 = r00 + edges;
    let mut edges = 0.0f32;
    for i in 0..delay {
        edges += x[len + i - delay] * x[len + i - delay] - x[i + delay] * x[i + delay];
    }
    let r22 = r11 + edges;
    let mut edges = 0.0f32;
    for i in 0..delay {
        edges += x[len + i - 2 * delay] * x[len + i - delay] - x[i] * x[i + delay];
    }
    let r12 = r01 + edges;
    let (r00n, r01n, r11n, r02n, r12n) = (r00 + r22, r01 + r12, 2.0f32 * r11, 2.0f32 * r02, r12 + r01);
    let (r00, r01, r11, r02, r12) = (r00n, r01n, r11n, r02n, r12n);
    let den = r00 * r11 - r01 * r01;
    if den < 0.001f32 * (r00 * r11) {
        return None;
    }
    let num1 = r02 * r11 - r01 * r12;
    let l1 = if num1 >= den {
        1.0f32
    } else if num1 <= -den {
        -1.0f32
    } else {
        num1 / den
    };
    let num0 = r00 * r12 - r02 * r01;
    let l0 = if 0.5f32 * num0 >= den {
        1.999999f32
    } else if 0.5f32 * num0 <= -den {
        -1.999999f32
    } else {
        num0 / den
    };
    Some([l0, l1])
}

/// `tone_detect` (float build, mono). Returns (freq, toneishness).
pub fn tone_detect(inb: &[f32]) -> (f32, f32) {
    let mut delay = 1usize;
    let mut r = tone_lpc(inb, delay);
    while delay <= 16 {
        let again = match r {
            None => true,
            Some(l) => l[0] > 1.0f32 && l[1] < 0.0,
        };
        if !again {
            break;
        }
        delay *= 2;
        r = tone_lpc(inb, delay);
    }
    if let Some(l) = r {
        let t = (l[0] * l[0]) as f64 + 3.999999f64 * l[1] as f64;
        if t < 0.0 {
            let freq = ((0.5f32 * l[0]) as f64).acos() / delay as f64;
            return (freq as f32, -l[1]);
        }
    }
    (-1.0, 0.0)
}

/// `transient_analysis` (float build, mono, no weak transients).
pub fn transient_analysis(inb: &[f32], tone_freq: f32, toneishness: f32) -> (bool, f32) {
    const INV_TABLE: [u8; 128] = [
        255, 255, 156, 110, 86, 70, 59, 51, 45, 40, 37, 33, 31, 28, 26, 25, 23, 22, 21, 20, 19, 18, 17, 16, 16, 15,
        15, 14, 13, 13, 12, 12, 12, 12, 11, 11, 11, 10, 10, 10, 9, 9, 9, 9, 9, 9, 8, 8, 8, 8, 8, 7, 7, 7, 7, 7, 7, 6,
        6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4, 4,
        4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2,
    ];
    let len = inb.len();
    let forward_decay = 0.0625f32;
    let mut tmp = vec![0.0f32; len];
    let len2 = len / 2;
    let (mut mem0, mut mem1) = (0.0f32, 0.0f32);
    for i in 0..len {
        let x = inb[i];
        let y = mem0 + x;
        let mem00 = mem0;
        mem0 = mem0 - x + 0.5f32 * mem1;
        mem1 = x - mem00;
        tmp[i] = y;
    }
    for v in tmp.iter_mut().take(12) {
        *v = 0.0;
    }
    let mut mean = 0.0f32;
    let mut mem0 = 0.0f32;
    for i in 0..len2 {
        let x2 = tmp[2 * i] * tmp[2 * i] + tmp[2 * i + 1] * tmp[2 * i + 1];
        mean += x2;
        mem0 = x2 + (1.0f32 - forward_decay) * mem0;
        tmp[i] = forward_decay * mem0;
    }
    let mut mem0 = 0.0f32;
    let mut max_e = 0.0f32;
    for i in (0..len2).rev() {
        mem0 = tmp[i] + 0.875f32 * mem0;
        tmp[i] = 0.125f32 * mem0;
        max_e = maxg(max_e, 0.125f32 * mem0);
    }
    let mean = (((mean * max_e) as f64 * 0.5f64) * len2 as f64).sqrt() as f32;
    let norm = len2 as f32 / (1e-15f32 + mean);
    let mut unmask: i32 = 0;
    let mut i = 12;
    while i < len2 - 5 {
        let v = ((64.0f32 * norm * (tmp[i] + 1e-15f32)) as f64).floor();
        let id = v.min(127.0).max(0.0) as i32;
        unmask += INV_TABLE[id as usize] as i32;
        i += 4;
    }
    unmask = 64 * unmask * 4 / (6 * (len2 as i32 - 17));
    let mut mask_metric = if unmask > 0 { unmask } else { 0 };
    let mut is_transient = mask_metric > 200;
    if toneishness > 0.98f32 && tone_freq < 0.026f32 {
        is_transient = false;
        mask_metric = 0;
    }
    let tf_max = maxg(0.0, ((27 * mask_metric) as f64).sqrt() as f32 - 42.0f32);
    let tfm = if 163.0f32 < tf_max { 163.0f32 } else { tf_max };
    let v = ((0.0069f64 as f32 * tfm) as f64 - 0.139f64).max(0.0);
    (is_transient, v.sqrt() as f32)
}

/// Mono CELT front end.
pub struct Frontend {
    preemph_mem: f32,
    in_mem: [f32; OVERLAP],
    prefilter_mem: Vec<f32>,
    overlap_max: f32,
}

impl Default for Frontend {
    fn default() -> Self {
        Self::new()
    }
}

impl Frontend {
    pub fn new() -> Self {
        Frontend { preemph_mem: 0.0, in_mem: [0.0; OVERLAP], prefilter_mem: vec![0.0; COMBFILTER_MAXPERIOD], overlap_max: 0.0 }
    }

    /// Time-domain stage. `pcm` is the dc-rejected frame.
    pub fn prepare(&mut self, pcm: &[f32], complexity: i32, dbg: &Dbg) -> Prepared {
        let n = pcm.len();
        let maxabs = |s: &[f32]| {
            let (mut mx, mut mn) = (0.0f32, 0.0f32);
            for &v in s {
                mx = if v > mx { v } else { mx };
                mn = if v < mn { v } else { mn };
            }
            if mx > -mn { mx } else { -mn }
        };
        let mut sample_max = maxabs(&pcm[..n - OVERLAP.min(n)]);
        if self.overlap_max > sample_max {
            sample_max = self.overlap_max;
        }
        self.overlap_max = maxabs(&pcm[n - OVERLAP..]);
        if self.overlap_max > sample_max {
            sample_max = self.overlap_max;
        }
        let silence = sample_max <= 1.0f32 / (1u32 << 24) as f32;

        let mut pre = vec![0.0f32; n + OVERLAP];
        let mut mm = self.preemph_mem;
        for i in 0..n {
            let x = pcm[i] * 32768.0f32;
            pre[OVERLAP + i] = x - mm;
            mm = PREEMPH * x;
        }
        self.preemph_mem = mm;
        pre[..OVERLAP].copy_from_slice(&self.prefilter_mem[COMBFILTER_MAXPERIOD - OVERLAP..]);
        let (tone_freq, mut toneishness) = tone_detect(&pre);
        let (mut is_transient, mut tf_estimate) = (false, 0.0f32);
        if complexity >= 1 {
            let (t, e) = transient_analysis(&pre, tone_freq, toneishness);
            is_transient = t;
            tf_estimate = e;
        }
        let lim = 1.0f32 - tf_estimate;
        toneishness = if toneishness < lim { toneishness } else { lim };
        dbg.f("tone", &[tone_freq]);
        dbg.f("toneish", &[toneishness]);
        dbg.f("in", &pre);
        Prepared { inb: pre, silence, is_transient, tf_estimate, tone_freq, toneishness }
    }

    /// `run_prefilter` (tone branch and no-pitch branch; the complexity >= 5
    /// pitch search is not ported). Converts `prep.inb` into the filtered MDCT
    /// input and updates the history.
    #[allow(clippy::too_many_arguments)]
    pub fn run_prefilter(
        &mut self,
        prep: &mut Prepared,
        enabled: bool,
        complexity: i32,
        nb_available_bytes: i32,
        st: &mut PfState,
        prefilter_tapset: usize,
    ) -> PfResult {
        let n = prep.inb.len() - OVERLAP;
        let max_period = COMBFILTER_MAXPERIOD;
        let mut pre = vec![0.0f32; n + max_period];
        pre[..max_period].copy_from_slice(&self.prefilter_mem);
        pre[max_period..].copy_from_slice(&prep.inb[OVERLAP..]);
        let (pitch_index, mut gain1): (i32, f32);
        if enabled && prep.toneishness > 0.99f32 {
            let mut tone_freq = prep.tone_freq;
            let mut multiple = 1i32;
            if tone_freq >= 3.1416f32 {
                tone_freq = 3.141593f32 - tone_freq;
            }
            while tone_freq >= multiple as f32 * 0.39f32 {
                multiple += 1;
            }
            if tone_freq > 0.006148f32 {
                let v = (0.5f64 + 2.0f32 as f64 * std::f64::consts::PI * multiple as f64 / tone_freq as f64).floor();
                pitch_index = (v as i32).min(max_period as i32 - 2);
            } else {
                pitch_index = 15;
            }
            gain1 = 0.75f32;
        } else if enabled && complexity >= 5 {
            panic!("pitch search (complexity >= 5) not implemented");
        } else {
            gain1 = 0.0;
            pitch_index = 15;
        }
        let mut pf_threshold = 0.2f32;
        if (pitch_index - st.period).abs() * 10 > pitch_index {
            pf_threshold += 0.2f32;
            if prep.tf_estimate > 0.98f32 {
                gain1 = 0.0;
            }
        }
        if nb_available_bytes < 25 {
            pf_threshold += 0.1f32;
        }
        if nb_available_bytes < 35 {
            pf_threshold += 0.1f32;
        }
        if st.gain > 0.4f32 {
            pf_threshold -= 0.1f32;
        }
        if st.gain > 0.55f32 {
            pf_threshold -= 0.1f32;
        }
        pf_threshold = maxg(pf_threshold, 0.2f32);
        let (mut pf_on, mut qg);
        if gain1 < pf_threshold {
            gain1 = 0.0;
            pf_on = false;
            qg = 0;
        } else {
            if (gain1 - st.gain).abs() < 0.1f32 {
                gain1 = st.gain;
            }
            qg = ((0.5f32 + gain1 * 32.0f32 / 3.0f32) as f64).floor() as i32 - 1;
            qg = qg.clamp(0, 7);
            gain1 = 0.09375f32 * (qg + 1) as f32;
            pf_on = true;
        }
        st.period = st.period.max(15);
        let mut inb = vec![0.0f32; n + OVERLAP];
        inb[..OVERLAP].copy_from_slice(&self.in_mem);
        let mut before = 0.0f32;
        for i in 0..n {
            before += pre[max_period + i].abs();
        }
        // shortMdctSize - overlap == 0: only the overlap part is filtered.
        let _ = &mut inb;
        comb_filter_oop(
            &mut inb[OVERLAP..],
            &pre,
            max_period,
            st.period,
            pitch_index,
            n,
            -st.gain,
            -gain1,
            st.tapset,
            prefilter_tapset,
        );
        let mut after = 0.0f32;
        for i in 0..n {
            after += inb[OVERLAP + i].abs();
        }
        // (the C code sums |in| before filtering: `before` is of the unfiltered copy)
        let _ = before;
        if after > before_sum(&pre[max_period..]) {
            inb[OVERLAP..].copy_from_slice(&pre[max_period..]);
            comb_filter_oop(
                &mut inb[OVERLAP..],
                &pre,
                max_period,
                st.period,
                pitch_index,
                OVERLAP,
                -st.gain,
                -0.0,
                st.tapset,
                prefilter_tapset,
            );
            gain1 = 0.0;
            pf_on = false;
            qg = 0;
        }
        self.in_mem.copy_from_slice(&inb[n..n + OVERLAP]);
        // prefilter_mem <- last max_period samples of [mem, frame]
        self.prefilter_mem.copy_from_slice(&pre[n..n + max_period]);
        prep.inb = inb;
        PfResult { pf_on, pitch_index, gain1, qg }
    }

    /// Frequency-domain stage for `lm` and short/long blocks.
    pub fn transform(&self, inb: &[f32], lm: usize, short: bool, dbg: &Dbg) -> Analysis {
        let n = inb.len() - OVERLAP;
        let m = 1usize << lm;
        let mut freq = vec![0.0f32; n];
        if short {
            for b in 0..m {
                mdct_forward(&inb[b * 120..], &mut freq[b..], 3, m);
            }
        } else {
            mdct_forward(inb, &mut freq, 3 - lm, 1);
        }
        dbg.f("freq", &freq);
        let mut band_e = [0.0f32; NB_EBANDS];
        compute_band_energies(&freq, &mut band_e, NB_EBANDS, lm);
        let mut band_log_e = [0.0f32; NB_EBANDS];
        amp2_log2(NB_EBANDS, NB_EBANDS, &band_e, &mut band_log_e);
        dbg.f("bandE", &band_e);
        dbg.f("bandLogE", &band_log_e);
        let mut x = vec![0.0f32; n];
        normalise_bands(&freq, &mut x, &band_e, NB_EBANDS, lm);
        dbg.f("X", &x);
        let _ = WINDOW.len();
        Analysis { freq, band_e, band_log_e, x }
    }
}

fn median_of_5(x: &[f32]) -> f32 {
    let t2 = x[2];
    let (mut t0, mut t1) = if x[0] > x[1] { (x[1], x[0]) } else { (x[0], x[1]) };
    let (mut t3, mut t4) = if x[3] > x[4] { (x[4], x[3]) } else { (x[3], x[4]) };
    if t0 > t3 {
        std::mem::swap(&mut t0, &mut t3);
        std::mem::swap(&mut t1, &mut t4);
    }
    let min = |a: f32, b: f32| if a < b { a } else { b };
    if t2 > t1 {
        if t1 < t3 { min(t2, t3) } else { min(t4, t1) }
    } else if t2 < t3 {
        min(t1, t3)
    } else {
        min(t2, t4)
    }
}

fn median_of_3(x: &[f32]) -> f32 {
    let (t0, t1) = if x[0] > x[1] { (x[1], x[0]) } else { (x[0], x[1]) };
    let t2 = x[2];
    if t1 < t2 {
        t1
    } else if t0 < t2 {
        t2
    } else {
        t0
    }
}

#[inline]
fn maxg(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}
#[inline]
fn ming(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

/// Output of `dynalloc_analysis`.
pub struct Dynalloc {
    pub offsets: [i32; NB_EBANDS],
    pub importance: [i32; NB_EBANDS],
    pub spread_weight: [i32; NB_EBANDS],
    pub max_depth: f32,
    pub tot_boost: i32,
}

/// `dynalloc_analysis` for mono, CBR, no surround mask / analysis / tone
/// compensation (toneishness <= .98), `lsb_depth` 24.
pub fn dynalloc_analysis(
    band_log_e: &[f32],
    band_log_e2: &[f32],
    old_band_e: &[f32],
    lm: usize,
    effective_bytes: i32,
    is_transient: bool,
    tone_freq: f32,
    toneishness: f32,
) -> Dynalloc {
    use crate::modes::LOGN;
    let end = NB_EBANDS;
    let mut d = Dynalloc {
        offsets: [0; NB_EBANDS],
        importance: [0; NB_EBANDS],
        spread_weight: [0; NB_EBANDS],
        max_depth: -31.9f32,
        tot_boost: 0,
    };
    let mut noise_floor = [0.0f32; NB_EBANDS];
    for i in 0..end {
        let ii = (i + 5) as f32;
        noise_floor[i] = 0.0625f32 * (LOGN[i] as f32) + 0.5f32 + ((9 - 24) as f32) - EMEANS[i]
            + 0.0062f32 * ii * ii;
    }
    for i in 0..end {
        d.max_depth = maxg(d.max_depth, band_log_e[i] - noise_floor[i]);
    }
    {
        let mut mask = [0.0f32; NB_EBANDS];
        let mut sig = [0.0f32; NB_EBANDS];
        for i in 0..end {
            mask[i] = band_log_e[i] - noise_floor[i];
        }
        sig[..end].copy_from_slice(&mask[..end]);
        for i in 1..end {
            mask[i] = maxg(mask[i], mask[i - 1] - 2.0f32);
        }
        for i in (0..end - 1).rev() {
            mask[i] = maxg(mask[i], mask[i + 1] - 3.0f32);
        }
        for i in 0..end {
            let smr = sig[i] - maxg(maxg(0.0, d.max_depth - 12.0f32), mask[i]);
            let shift = ((-((0.5f32 + smr) as f64).floor() as i32).max(0)).min(5);
            d.spread_weight[i] = 32 >> shift;
        }
    }
    if effective_bytes >= 30 + 5 * lm as i32 {
        let mut follower = [0.0f32; NB_EBANDS];
        let mut last = 0usize;
        let mut b3v = [0.0f32; NB_EBANDS];
        b3v.copy_from_slice(&band_log_e2[..end]);
        if lm == 0 {
            for i in 0..8 {
                b3v[i] = maxg(band_log_e2[i], old_band_e[i]);
            }
        }
        let b3 = &b3v[..];
        let f = &mut follower;
        f[0] = b3[0];
        for i in 1..end {
            if b3[i] > b3[i - 1] + 0.5f32 {
                last = i;
            }
            f[i] = ming(f[i - 1] + 1.5f32, b3[i]);
        }
        for i in (0..last).rev() {
            f[i] = ming(f[i], ming(f[i + 1] + 2.0f32, b3[i]));
        }
        let offset = 1.0f32;
        for i in 2..end - 2 {
            f[i] = maxg(f[i], median_of_5(&b3[i - 2..]) - offset);
        }
        let tmp = median_of_3(&b3[0..]) - offset;
        f[0] = maxg(f[0], tmp);
        f[1] = maxg(f[1], tmp);
        let tmp = median_of_3(&b3[end - 3..]) - offset;
        f[end - 2] = maxg(f[end - 2], tmp);
        f[end - 1] = maxg(f[end - 1], tmp);
        for i in 0..end {
            f[i] = maxg(f[i], noise_floor[i]);
        }
        for i in 0..end {
            f[i] = maxg(0.0, band_log_e[i] - f[i]);
        }
        // surround_dynalloc is all zero: max(follower, 0) is a no-op here.
        for i in 0..end {
            d.importance[i] =
                (0.5f32 + 13.0f32 * crate::mathops::celt_exp2(ming(f[i], 4.0f32))).floor() as i32;
        }
        if !is_transient {
            for v in f.iter_mut() {
                *v = 0.5f32 * *v;
            }
        }
        for i in 0..end {
            if i < 8 {
                f[i] *= 2.0;
            }
            if i >= 12 {
                f[i] = 0.5f32 * f[i];
            }
        }
        if toneishness > 0.98f32 {
            let freq_bin = (0.5f64 + (tone_freq * 120.0f32) as f64 / std::f64::consts::PI).floor() as i32;
            let eb = |i: usize| EBANDS[i] as i32;
            for i in 0..end {
                if freq_bin >= eb(i) && freq_bin <= eb(i + 1) {
                    f[i] += 2.0f32;
                }
                if freq_bin >= eb(i) - 1 && freq_bin <= eb(i + 1) + 1 {
                    f[i] += 1.0f32;
                }
                if freq_bin >= eb(i) - 2 && freq_bin <= eb(i + 1) + 2 {
                    f[i] += 1.0f32;
                }
                if freq_bin >= eb(i) - 3 && freq_bin <= eb(i + 1) + 3 {
                    f[i] += 0.5f32;
                }
            }
            if freq_bin >= eb(end) {
                f[end - 1] += 2.0f32;
                f[end - 2] += 1.0f32;
            }
        }
        let mut tot_boost = 0i32;
        for i in 0..end {
            f[i] = ming(f[i], 4.0f32);
            let width = ((EBANDS[i + 1] - EBANDS[i]) as i32) << lm;
            let (boost, boost_bits);
            if width < 6 {
                boost = f[i] as i32;
                boost_bits = (boost * width) << 3;
            } else if width > 48 {
                boost = (f[i] * 8.0f32) as i32;
                boost_bits = ((boost * width) << 3) / 8;
            } else {
                boost = (f[i] * width as f32 / 6.0f32) as i32;
                boost_bits = (boost * 6) << 3;
            }
            if (tot_boost + boost_bits) >> 3 >> 3 > 2 * effective_bytes / 3 {
                let cap = (2 * effective_bytes / 3) << 3 << 3;
                d.offsets[i] = cap - tot_boost;
                tot_boost = cap;
                break;
            } else {
                d.offsets[i] = boost;
                tot_boost += boost_bits;
            }
        }
        d.tot_boost = tot_boost;
    } else {
        d.importance = [13; NB_EBANDS];
    }
    d
}

use crate::range_enc::RangeEncoder;
use crate::tables::{
    BETA_COEF, BETA_INTRA, E_PROB_MODEL, PRED_COEF, SMALL_ENERGY_ICDF, SPREAD_ICDF, TRIM_ICDF,
};

const TF_SELECT_TABLE: [[i8; 8]; 4] = [
    [0, -1, 0, -1, 0, -1, 0, -1],
    [0, -1, 0, -2, 1, 0, 1, -1],
    [0, -2, 0, -3, 2, 0, 1, -1],
    [0, -2, 0, -3, 3, 0, 1, -1],
];

/// `loss_distortion` (float build), mono.
fn loss_distortion(e_bands: &[f32], old: &[f32], start: usize, end: usize) -> f32 {
    let mut dist = 0.0f32;
    for i in start..end {
        let d = e_bands[i] - old[i];
        dist += d * d;
    }
    if dist < 200.0 { dist } else { 200.0 }
}

/// `quant_coarse_energy_impl` (float build), mono, no LFE.
#[allow(clippy::too_many_arguments)]
fn quant_coarse_energy_impl(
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
    let mut prev = 0.0f32;
    if enc.tell() + 3 <= budget {
        enc.bit_logp(intra, 3);
    }
    let model = &E_PROB_MODEL[lm][intra as usize];
    let (coef, beta) = if intra { (0.0f32, BETA_INTRA) } else { (PRED_COEF[lm], BETA_COEF[lm]) };
    for i in start..end {
        let x = e_bands[i];
        let old_e = maxg(-9.0f32, old[i]);
        let f = x - coef * old_e - prev;
        let mut qi = (0.5f32 + f).floor() as i32;
        let decay_bound = maxg(-28.0f32, old[i]) - max_decay;
        if qi < 0 && x < decay_bound {
            qi += (decay_bound - x) as i32;
            if qi > 0 {
                qi = 0;
            }
        }
        let qi0 = qi;
        let tell = enc.tell();
        let bits_left = budget - tell - 3 * (end - i) as i32;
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
            enc.icdf((2 * qi ^ -((qi < 0) as i32)) as usize, &SMALL_ENERGY_ICDF, 2);
        } else if budget - tell >= 1 {
            qi = qi.min(0);
            enc.bit_logp(-qi != 0, 1);
        } else {
            qi = -1;
        }
        error[i] = f - qi as f32;
        badness += (qi0 - qi).abs();
        let q = qi as f32;
        let tmp = coef * old_e + prev + q;
        old[i] = tmp;
        prev = prev + q - beta * q;
    }
    badness
}

fn haar1_safe(x: &mut [f32], n0: usize, stride: usize) {
    let n0 = n0 >> 1;
    for i in 0..stride {
        for j in 0..n0 {
            let a = x[stride * 2 * j + i];
            let b = x[stride * (2 * j + 1) + i];
            let tmp1 = 0.70710678f32 * a;
            let tmp2 = 0.70710678f32 * b;
            x[stride * 2 * j + i] = tmp1 + tmp2;
            x[stride * (2 * j + 1) + i] = tmp1 - tmp2;
        }
    }
}

fn l1_metric(tmp: &[f32], lm: i32, bias: f32) -> f32 {
    let mut l1 = 0.0f32;
    for &v in tmp {
        l1 += v.abs();
    }
    // When in doubt, prefer good freq resolution.
    l1 + (lm as f32 * bias) * l1
}

/// `tf_analysis` (mono, tf_chan = 0). Returns tf_select.
#[allow(clippy::too_many_arguments)]
fn tf_analysis(
    len: usize,
    is_transient: bool,
    tf_res: &mut [i32],
    lambda: i32,
    x: &[f32],
    lm: usize,
    tf_estimate: f32,
    importance: &[i32],
) -> i32 {
    let m1 = -0.25f32;
    let m2 = 0.5f32 - tf_estimate;
    let bias = 0.04f32 * if m1 > m2 { m1 } else { m2 };
    let lmi = lm as i32;
    let it = is_transient as usize;
    let mut metric = [0i32; NB_EBANDS];
    let mut tmp = [0.0f32; 176];
    let mut tmp_1 = [0.0f32; 176];
    for i in 0..len {
        let bw = (EBANDS[i + 1] - EBANDS[i]) as usize;
        let n = bw << lm;
        let narrow = bw == 1;
        tmp[..n].copy_from_slice(&x[(EBANDS[i] as usize) << lm..][..n]);
        let mut l1 = l1_metric(&tmp[..n], if is_transient { lmi } else { 0 }, bias);
        let mut best_l1 = l1;
        let mut best_level = 0i32;
        if is_transient && !narrow {
            tmp_1[..n].copy_from_slice(&tmp[..n]);
            haar1_safe(&mut tmp_1[..n], n >> lm, 1 << lm);
            l1 = l1_metric(&tmp_1[..n], lmi + 1, bias);
            if l1 < best_l1 {
                best_l1 = l1;
                best_level = -1;
            }
        }
        let kmax = lmi + (!(is_transient || narrow)) as i32;
        for k in 0..kmax {
            let b = if is_transient { lmi - k - 1 } else { k + 1 };
            haar1_safe(&mut tmp[..n], n >> k, 1 << k);
            l1 = l1_metric(&tmp[..n], b, bias);
            if l1 < best_l1 {
                best_l1 = l1;
                best_level = k + 1;
            }
        }
        metric[i] = if is_transient { 2 * best_level } else { -2 * best_level };
        if narrow && (metric[i] == 0 || metric[i] == -2 * lmi) {
            metric[i] -= 1;
        }
    }
    let t = |sel: usize, f: usize| TF_SELECT_TABLE[lm][4 * it + 2 * sel + f] as i32;
    let mut selcost = [0i32; 2];
    for sel in 0..2 {
        let mut cost0 = importance[0] * (metric[0] - 2 * t(sel, 0)).abs();
        let mut cost1 =
            importance[0] * (metric[0] - 2 * t(sel, 1)).abs() + if is_transient { 0 } else { lambda };
        for i in 1..len {
            let curr0 = cost0.min(cost1 + lambda);
            let curr1 = (cost0 + lambda).min(cost1);
            cost0 = curr0 + importance[i] * (metric[i] - 2 * t(sel, 0)).abs();
            cost1 = curr1 + importance[i] * (metric[i] - 2 * t(sel, 1)).abs();
        }
        selcost[sel] = cost0.min(cost1);
    }
    let tf_select = (selcost[1] < selcost[0] && is_transient) as usize;
    let mut cost0 = importance[0] * (metric[0] - 2 * t(tf_select, 0)).abs();
    let mut cost1 =
        importance[0] * (metric[0] - 2 * t(tf_select, 1)).abs() + if is_transient { 0 } else { lambda };
    let mut path0 = [0i32; NB_EBANDS];
    let mut path1 = [0i32; NB_EBANDS];
    for i in 1..len {
        let (from0, from1) = (cost0, cost1 + lambda);
        let curr0 = if from0 < from1 { path0[i] = 0; from0 } else { path0[i] = 1; from1 };
        let (from0, from1) = (cost0 + lambda, cost1);
        let curr1 = if from0 < from1 { path1[i] = 0; from0 } else { path1[i] = 1; from1 };
        cost0 = curr0 + importance[i] * (metric[i] - 2 * t(tf_select, 0)).abs();
        cost1 = curr1 + importance[i] * (metric[i] - 2 * t(tf_select, 1)).abs();
    }
    tf_res[len - 1] = if cost0 < cost1 { 0 } else { 1 };
    for i in (0..len - 1).rev() {
        tf_res[i] = if tf_res[i + 1] == 1 { path1[i + 1] } else { path0[i + 1] };
    }
    tf_select as i32
}

/// `spreading_decision` (mono, C = 1).
#[allow(clippy::too_many_arguments)]
fn spreading_decision(
    x: &[f32],
    average: &mut i32,
    last_decision: i32,
    hf_average: &mut i32,
    tapset_decision: &mut i32,
    update_hf: bool,
    end: usize,
    lm: usize,
    spread_weight: &[i32],
) -> i32 {
    let m = 1usize << lm;
    if m * (EBANDS[end] - EBANDS[end - 1]) as usize <= 8 {
        return 0;
    }
    let mut sum = 0i32;
    let mut nb_bands = 0i32;
    let mut hf_sum = 0i32;
    for i in 0..end {
        let n = m * (EBANDS[i + 1] - EBANDS[i]) as usize;
        if n <= 8 {
            continue;
        }
        let mut tcount = [0i32; 3];
        for &v in &x[m * EBANDS[i] as usize..][..n] {
            let x2n = (v * v) * n as f32;
            if x2n < 0.25f32 {
                tcount[0] += 1;
            }
            if x2n < 0.0625f32 {
                tcount[1] += 1;
            }
            if x2n < 0.015625f32 {
                tcount[2] += 1;
            }
        }
        if i > NB_EBANDS - 4 {
            hf_sum += (32 * (tcount[1] + tcount[0])) / n as i32;
        }
        let ni = n as i32;
        let tmp = (2 * tcount[2] >= ni) as i32 + (2 * tcount[1] >= ni) as i32 + (2 * tcount[0] >= ni) as i32;
        sum += tmp * spread_weight[i];
        nb_bands += spread_weight[i];
    }
    if update_hf {
        if hf_sum != 0 {
            hf_sum /= (4 + end - NB_EBANDS) as i32;
        }
        *hf_average = (*hf_average + hf_sum) >> 1;
        hf_sum = *hf_average;
        if *tapset_decision == 2 {
            hf_sum += 4;
        } else if *tapset_decision == 0 {
            hf_sum -= 4;
        }
        *tapset_decision = if hf_sum > 22 { 2 } else if hf_sum > 18 { 1 } else { 0 };
    }
    let mut sum = (sum << 8) / nb_bands;
    sum = (sum + *average) >> 1;
    *average = sum;
    sum = (3 * sum + (((3 - last_decision) << 7) + 64) + 2) >> 2;
    if sum < 80 {
        3
    } else if sum < 256 {
        2
    } else if sum < 384 {
        1
    } else {
        0
    }
}

/// Persistent CELT encoder state (mono, CBR, complexity 0 for now).
pub struct CeltEncoder {
    hp_mem: f32,
    fe: Frontend,
    old_band_e: [f32; NB_EBANDS],
    old_log_e: [f32; NB_EBANDS],
    old_log_e2: [f32; NB_EBANDS],
    energy_error: [f32; NB_EBANDS],
    delayed_intra: f32,
    spread_decision: i32,
    tonal_average: i32,
    hf_average: i32,
    tapset_decision: i32,
    last_coded_bands: usize,
    consec_transient: i32,
    pf: PfState,
    pub complexity: i32,
    pub dbg: Dbg,
}

impl Default for CeltEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl CeltEncoder {
    pub fn new() -> Self {
        CeltEncoder {
            hp_mem: 0.0,
            fe: Frontend::new(),
            old_band_e: [0.0; NB_EBANDS],
            old_log_e: [-28.0; NB_EBANDS],
            old_log_e2: [-28.0; NB_EBANDS],
            energy_error: [0.0; NB_EBANDS],
            delayed_intra: 1.0,
            spread_decision: 2,
            tonal_average: 256,
            hf_average: 0,
            tapset_decision: 0,
            last_coded_bands: 0,
            consec_transient: 0,
            pf: PfState { period: 0, gain: 0.0, tapset: 0 },
            complexity: 0,
            dbg: Dbg::from_env(),
        }
    }

    /// Encodes one 20 ms mono frame (960 samples, 48 kHz, [-1, 1]) into a
    /// complete Opus packet (TOC + payload) at `bitrate` bit/s, CBR.
    pub fn encode_packet(&mut self, pcm: &[f32], bitrate: i32) -> Vec<u8> {
        // opus_encode_native: cbr_bytes = (bitrate_to_bits() + 4) / 8, the TOC
        // takes one byte of it.
        let frame = pcm.len() as i64;
        let bits = (bitrate as i64 * 6 / (6 * 48000 / frame)) as i32;
        let cbr_bytes = ((bits + 4) / 8) as usize;
        let payload = self.encode_frame(pcm, cbr_bytes - 1);
        let mut out = Vec::with_capacity(cbr_bytes);
        out.push((28 + (frame / 120).trailing_zeros() as u8) << 3); // CELT FB, mono, one frame
        out.extend_from_slice(&payload);
        out
    }

    /// Encodes one 20 ms mono frame into `nbytes` payload bytes (CBR).
    pub fn encode_frame(&mut self, pcm: &[f32], nbytes: usize) -> Vec<u8> {
        let lm: usize = match pcm.len() { 120 => 0, 240 => 1, 480 => 2, 960 => 3, _ => panic!("bad frame size") };
        #[allow(non_snake_case)]
        let LM = lm;
        let end = NB_EBANDS;
        let start = 0usize;
        let total_bits = (nbytes * 8) as i32;
        let effective_bytes = nbytes as i32;
        let nb_available_bytes = nbytes as i32;
        let dbg = &self.dbg;
        dbg.one("frame", pcm.len() as i32);
        let mut buf = vec![0.0f32; pcm.len()];
        dc_reject_mono(pcm, &mut buf, &mut self.hp_mem);
        let mut prep = self.fe.prepare(&buf, self.complexity, dbg);
        let silence = prep.silence;
        let tf_estimate = prep.tf_estimate;
        let mut enc = RangeEncoder::new(nbytes);
        enc.bit_logp(silence, 15); // silence flag
        if silence {
            let t = total_bits - enc.tell();
            enc.add_nbits_total(t);
        }
        // Prefilter. The C code tests the stale pre-silence `tell` (1).
        let pf_enabled = nb_available_bytes > 12 && !silence && 1 + 16 <= total_bits;
        let tapset_decision = self.tapset_decision as usize;
        let pf = self.fe.run_prefilter(&mut prep, pf_enabled, self.complexity, nb_available_bytes, &mut self.pf, tapset_decision);
        if !pf.pf_on {
            if 1 + 16 <= total_bits {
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
        let mut is_transient = prep.is_transient;
        let mut transient_got_disabled = false;
        if LM > 0 && enc.tell() + 3 <= total_bits {
            // short blocks iff transient
        } else {
            is_transient = false;
            transient_got_disabled = true;
        }
        let an = self.fe.transform(&prep.inb, LM, is_transient, dbg);
        if LM > 0 && enc.tell() + 3 <= total_bits {
            enc.bit_logp(is_transient, 3);
        }
        let mut band_log_e = an.band_log_e;
        let band_log_e2 = band_log_e;
        let d = dynalloc_analysis(
            &band_log_e,
            &band_log_e2,
            &self.old_band_e,
            LM,
            effective_bytes,
            is_transient,
            prep.tone_freq,
            prep.toneishness,
        );
        dbg.i("offsets", &d.offsets);
        dbg.i("importance", &d.importance);
        dbg.i("spread_weight", &d.spread_weight);
        dbg.f("maxDepth", &[d.max_depth]);
        dbg.one("tot_boost", d.tot_boost);
        let mut tf_res = [0i32; NB_EBANDS];
        let mut tf_select = 0;
        let enable_tf = effective_bytes >= 15 && self.complexity >= 2 && prep.toneishness < 0.98f32;
        if enable_tf {
            let lambda = 80.max(20480 / effective_bytes + 2);
            tf_select = tf_analysis(end, is_transient, &mut tf_res, lambda, &an.x, LM, tf_estimate, &d.importance);
        } else {
            for v in tf_res.iter_mut() {
                *v = is_transient as i32;
            }
        }
        for i in start..end {
            if (band_log_e[i] - self.old_band_e[i]).abs() < 2.0f32 {
                band_log_e[i] -= 0.25f32 * self.energy_error[i];
            }
        }
        // quant_coarse_energy (one pass)
        let mut error = [0.0f32; NB_EBANDS];
        {
            let intra = self.delayed_intra > (2 * (end - start)) as f32
                && nb_available_bytes > (end - start) as i32;
            let new_distortion = loss_distortion(&band_log_e, &self.old_band_e, start, end);
            let mut intra = intra;
            if enc.tell() + 3 > total_bits {
                intra = false;
            }
            let mut max_decay = 16.0f32;
            if end - start > 10 {
                let m = 0.125f32 * nb_available_bytes as f32;
                max_decay = if max_decay < m { max_decay } else { m };
            }
            quant_coarse_energy_impl(
                start,
                end,
                &band_log_e,
                &mut self.old_band_e,
                total_bits,
                &mut error,
                &mut enc,
                LM,
                intra,
                max_decay,
            );
            if intra {
                self.delayed_intra = new_distortion;
            } else {
                self.delayed_intra =
                    (PRED_COEF[LM] * PRED_COEF[LM]) * self.delayed_intra + new_distortion;
            }
        }
        dbg.f("oldBandE", &self.old_band_e);
        dbg.f("error", &error);
        // tf_encode
        {
            let mut budget = (enc.storage() * 8) as i32;
            let mut tell = enc.tell();
            let mut logp = if is_transient { 2 } else { 4 };
            let tf_select_rsv = LM > 0 && tell + logp + 1 <= budget;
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
        // Spread decision: complexity 0 -> SPREAD_NONE.
        if enc.tell() + 4 <= total_bits {
            self.spread_decision = if is_transient || self.complexity < 3 || nb_available_bytes < 10 {
                if self.complexity == 0 { 0 } else { 2 }
            } else {
                spreading_decision(
                    &an.x,
                    &mut self.tonal_average,
                    self.spread_decision,
                    &mut self.hf_average,
                    &mut self.tapset_decision,
                    pf.pf_on && !is_transient,
                    end,
                    LM,
                    &d.spread_weight,
                )
            };
            enc.icdf(self.spread_decision as usize, &SPREAD_ICDF, 5);
        } else {
            self.spread_decision = 2;
        }
        dbg.one("spread", self.spread_decision);
        let mut cap = [0i32; NB_EBANDS];
        crate::rate::init_caps(&mut cap, LM, 1);
        dbg.i("cap", &cap);
        // Dynalloc coding
        let mut offsets = d.offsets;
        let mut dynalloc_logp = 6i32;
        let total_bits_f = total_bits << 3;
        let mut total_boost = 0i32;
        let mut tell = enc.tell_frac() as i32;
        for i in start..end {
            let width = ((EBANDS[i + 1] - EBANDS[i]) as i32) << LM;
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
        // Allocation trim
        let mut alloc_trim = 5i32;
        if tell + (6 << 3) <= total_bits_f - total_boost {
            alloc_trim = alloc_trim_analysis_mono(&an.x, &band_log_e, end, LM, tf_estimate, nbytes);
            enc.icdf(alloc_trim as usize, &TRIM_ICDF, 7);
            tell = enc.tell_frac() as i32;
            dbg.one("alloc_trim", alloc_trim);
            dbg.one("tell_after_trim", tell);
        }
        let _ = tell;
        // Bit allocation
        let mut bits = ((nbytes as i32) << 3 << 3) - enc.tell_frac() as i32 - 1;
        let anti_collapse_rsv = if is_transient && LM >= 2 && bits >= ((LM as i32 + 2) << 3) { 1 << 3 } else { 0 };
        bits -= anti_collapse_rsv;
        let mut ea = EncAlloc { enc: &mut enc, prev: self.last_coded_bands as i32, signal_bandwidth: end as i32 - 1 };
        let alloc = crate::rate::compute_allocation(start, end, &offsets, &cap, alloc_trim, bits, 1, LM, &mut ea);
        dbg.i("pulses", &alloc.pulses);
        dbg.i("fine_quant", &alloc.fine_quant);
        dbg.i("fine_priority", &alloc.fine_priority);
        dbg.one("balance", alloc.balance);
        dbg.one("codedBands", alloc.coded_bands as i32);
        dbg.one("bits", bits);
        if self.last_coded_bands != 0 {
            let lcb = self.last_coded_bands;
            self.last_coded_bands = (lcb + 1).min((lcb.max(1) - 1).max(alloc.coded_bands));
        } else {
            self.last_coded_bands = alloc.coded_bands;
        }
        quant_fine_energy(start, end, &mut self.old_band_e, &mut error, &alloc.fine_quant, &mut enc);
        let mut x = an.x;
        crate::enc_bands::quant_all_bands_mono(
            start,
            end,
            &mut x,
            &alloc.pulses,
            is_transient,
            self.spread_decision as usize,
            &tf_res,
            (nbytes as i32) * (8 << 3) - anti_collapse_rsv,
            alloc.balance,
            &mut enc,
            LM as i32,
            alloc.coded_bands,
        );
        if anti_collapse_rsv > 0 {
            enc.bits((self.consec_transient < 2) as u32, 1);
        }
        let bits_left = (nbytes * 8) as i32 - enc.tell();
        quant_energy_finalise(
            start,
            end,
            &mut self.old_band_e,
            &mut error,
            &alloc.fine_quant,
            &alloc.fine_priority,
            bits_left,
            &mut enc,
        );
        for i in start..end {
            let e = error[i];
            self.energy_error[i] = maxg(-0.5f32, ming(0.5f32, e));
        }
        if silence {
            self.old_band_e = [-28.0; NB_EBANDS];
        }
        self.pf.period = pf.pitch_index;
        self.pf.gain = pf.gain1;
        self.pf.tapset = tapset_decision;
        // State updates (non-transient frame).
        if !is_transient {
            self.old_log_e2 = self.old_log_e;
            self.old_log_e = self.old_band_e;
        } else {
            for i in 0..NB_EBANDS {
                self.old_log_e[i] = ming(self.old_log_e[i], self.old_band_e[i]);
            }
        }
        if is_transient || transient_got_disabled {
            self.consec_transient += 1;
        } else {
            self.consec_transient = 0;
        }
        enc.done();
        enc.bytes()[..nbytes].to_vec()
    }
}

/// `alloc_trim_analysis` (float build), mono, no analysis info, no surround.
fn alloc_trim_analysis_mono(
    _x: &[f32],
    band_log_e: &[f32],
    end: usize,
    lm: usize,
    tf_estimate: f32,
    nbytes: usize,
) -> i32 {
    // equiv_rate for CBR with bitrate == OPUS_BITRATE_MAX in the CELT layer.
    let equiv_rate: i32 = ((nbytes as i32 * 8 * 50) << (3 - lm)) - (40 + 20) * ((400 >> lm) - 50);
    let mut trim = 5.0f32;
    if equiv_rate < 64000 {
        trim = 4.0f32;
    } else if equiv_rate < 80000 {
        let frac = (equiv_rate - 64000) >> 10;
        trim = 4.0f32 + (1.0f32 / 16.0f32) * frac as f32;
    }
    let mut diff = 0.0f32;
    for i in 0..end - 1 {
        diff += band_log_e[i] * (2 + 2 * i as i32 - end as i32) as f32;
    }
    diff /= (end - 1) as f32;
    let t = (diff + 1.0f32) / 6.0f32;
    let t = if t < 2.0 { t } else { 2.0 };
    let t = if t > -2.0 { t } else { -2.0 };
    trim -= t;
    trim -= 0.0f32; // surround_trim
    trim -= 2.0f32 * tf_estimate;
    let idx = (0.5f32 + trim).floor() as i32;
    idx.clamp(0, 10)
}

/// Encoder side of the allocation symbols (`encode=1` branches of rate.c).
pub struct EncAlloc<'a> {
    pub enc: &'a mut RangeEncoder,
    pub prev: i32,
    pub signal_bandwidth: i32,
}

impl crate::rate::AllocIo for EncAlloc<'_> {
    fn skip(&mut self, j: usize, coded_bands: usize, start: usize, band_bits: i32, band_width: i32, lm: i32) -> bool {
        let depth_threshold = if coded_bands > 17 {
            if (j as i32) < self.prev { 7 } else { 9 }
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
}

/// `quant_fine_energy` (float build), mono, `prev_quant == NULL`.
pub fn quant_fine_energy(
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
        if enc.tell() + eq > (enc.storage() * 8) as i32 {
            continue;
        }
        let mut q2 = ((error[i] * 1.0f32 + 0.5f32) * extra as f32).floor() as i32;
        if q2 > extra - 1 {
            q2 = extra - 1;
        }
        if q2 < 0 {
            q2 = 0;
        }
        enc.bits(q2 as u32, eq as u32);
        let mut offset = (q2 as f32 + 0.5f32) * (1i32 << (14 - eq)) as f32 * (1.0f32 / 16384.0f32) - 0.5f32;
        offset *= (1i32 << 14) as f32 * (1.0f32 / 16384.0f32);
        old[i] += offset;
        error[i] -= offset;
    }
}

/// `quant_energy_finalise` (float build), mono.
pub fn quant_energy_finalise(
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
        while i < end && bits_left >= 1 {
            if fine_quant[i] >= 8 || fine_priority[i] != prio {
                i += 1;
                continue;
            }
            let q2 = if error[i] < 0.0 { 0 } else { 1 };
            enc.bits(q2 as u32, 1);
            let offset = (q2 as f32 - 0.5f32) * (1i32 << (14 - fine_quant[i] - 1)) as f32 * (1.0f32 / 16384.0f32);
            old[i] += offset;
            error[i] -= offset;
            bits_left -= 1;
            i += 1;
        }
    }
}

pub const COMBFILTER_MAXPERIOD: usize = 1024;

fn before_sum(x: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for v in x {
        s += v.abs();
    }
    s
}

/// Prefilter state carried between frames.
pub struct PfState {
    pub period: i32,
    pub gain: f32,
    pub tapset: usize,
}

pub struct PfResult {
    pub pf_on: bool,
    pub pitch_index: i32,
    pub gain1: f32,
    pub qg: i32,
}

/// Out-of-place `comb_filter`: `y[..n]` from `x[xoff..]` (history before `xoff`).
#[allow(clippy::too_many_arguments)]
fn comb_filter_oop(
    y: &mut [f32],
    x: &[f32],
    xoff: usize,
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
    let mut overlap = OVERLAP.min(n);
    if g0 == 0.0 && g1 == 0.0 {
        y[..n].copy_from_slice(&x[xoff..xoff + n]);
        return;
    }
    let t0 = t0.max(15) as isize;
    let t1 = t1.max(15) as isize;
    let g00 = g0 * GAINS[tapset0][0];
    let g01 = g0 * GAINS[tapset0][1];
    let g02 = g0 * GAINS[tapset0][2];
    let g10 = g1 * GAINS[tapset1][0];
    let g11 = g1 * GAINS[tapset1][1];
    let g12 = g1 * GAINS[tapset1][2];
    let xi = |i: isize| x[(xoff as isize + i) as usize];
    let mut x1 = xi(-t1 + 1);
    let mut x2 = xi(-t1);
    let mut x3 = xi(-t1 - 1);
    let mut x4 = xi(-t1 - 2);
    if g0 == g1 && t0 == t1 && tapset0 == tapset1 {
        overlap = 0;
    }
    let mut i = 0usize;
    while i < overlap {
        let ii = i as isize;
        let x0 = xi(ii - t1 + 2);
        let f = WINDOW[i] * WINDOW[i];
        y[i] = xi(ii)
            + ((1.0f32 - f) * g00) * xi(ii - t0)
            + ((1.0f32 - f) * g01) * (xi(ii - t0 + 1) + xi(ii - t0 - 1))
            + ((1.0f32 - f) * g02) * (xi(ii - t0 + 2) + xi(ii - t0 - 2))
            + (f * g10) * x2
            + (f * g11) * (x1 + x3)
            + (f * g12) * (x0 + x4);
        x4 = x3;
        x3 = x2;
        x2 = x1;
        x1 = x0;
        i += 1;
    }
    if g1 == 0.0 {
        let rest = n - overlap;
        y[overlap..n].copy_from_slice(&x[xoff + overlap..xoff + overlap + rest]);
        return;
    }
    let mut x4 = xi(i as isize - t1 - 2);
    let mut x3 = xi(i as isize - t1 - 1);
    let mut x2 = xi(i as isize - t1);
    let mut x1 = xi(i as isize - t1 + 1);
    for k in i..n {
        let kk = k as isize;
        let x0 = xi(kk - t1 + 2);
        y[k] = xi(kk) + g10 * x2 + g11 * (x1 + x3) + g12 * (x0 + x4);
        x4 = x3;
        x3 = x2;
        x2 = x1;
        x1 = x0;
    }
}
