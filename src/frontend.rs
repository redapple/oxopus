//! Time-domain front end of `celt_encoder.c` (`celt_encode_with_ec` up to the MDCT): DC
//! rejection, pre-emphasis, tone and transient detection, the forward MDCT and the band
//! energies, one or two channels. `Frontend` keeps the filter memories between frames;
//! `Prepared` is the result of the time-domain stage and `Analysis` the spectral one.

use crate::encoder::{amp2_log2, compute_band_energies, normalise_bands, Dbg};
use crate::mathops::max32;
use crate::mdct::mdct_forward;
use crate::modes::{PREEMPH, WINDOW};
use crate::tables::{COMBFILTER_MAXPERIOD, COMBFILTER_MINPERIOD, NB_EBANDS, OVERLAP};
use crate::tone::tone_detect;
use crate::transient::transient_analysis;

/// Front-end output of one frame; channels back to back.
pub struct Analysis {
    pub freq: Vec<f32>,
    pub band_e: [f32; 2 * NB_EBANDS],
    pub band_log_e: [f32; 2 * NB_EBANDS],
    pub x: Vec<f32>,
}

/// Result of the time-domain stage (pre-emphasis, tone, transient).
pub struct Prepared {
    /// One buffer of `OVERLAP + n` samples per channel.
    pub inb: Vec<Vec<f32>>,
    pub silence: bool,
    pub is_transient: bool,
    pub tf_estimate: f32,
    pub tf_chan: usize,
    pub tone_freq: f32,
    pub toneishness: f32,
    /// hybrid only: a transient too weak to code with short blocks
    pub weak_transient: bool,
}

/// CELT front end (one or two channels).
pub struct Frontend {
    ch: usize,
    preemph_mem: [f32; 2],
    in_mem: [[f32; OVERLAP]; 2],
    prefilter_mem: [Vec<f32>; 2],
    overlap_max: f32,
}

impl Default for Frontend {
    fn default() -> Self {
        Self::new(1)
    }
}

impl Frontend {
    pub fn new(ch: usize) -> Self {
        Frontend {
            ch,
            preemph_mem: [0.0; 2],
            in_mem: [[0.0; OVERLAP]; 2],
            prefilter_mem: [vec![0.0; COMBFILTER_MAXPERIOD], vec![0.0; COMBFILTER_MAXPERIOD]],
            overlap_max: 0.0,
        }
    }

    /// Time-domain stage. `pcm` is the dc-rejected interleaved frame.
    pub fn prepare(
        &mut self,
        pcm: &[f32],
        complexity: i32,
        lsb_depth: i32,
        stream_ch: usize,
        allow_weak: bool,
        dbg: &Dbg,
    ) -> Prepared {
        let ch = self.ch;
        let n = pcm.len() / ch;
        // MAX/MIN as libopus writes them (`a > b ? a : b`): a NaN input propagates.
        let maxabs = crate::mathops::maxabs_seq;
        // libopus measures `C` (stream channels) * N samples of the interleaved input
        let c = stream_ch;
        let sample_max = maxabs(&pcm[..c * (n - OVERLAP)]);
        let sample_max = if self.overlap_max > sample_max { self.overlap_max } else { sample_max };
        self.overlap_max = maxabs(&pcm[c * (n - OVERLAP)..c * n]);
        let sample_max = if sample_max > self.overlap_max { sample_max } else { self.overlap_max };
        // `need_clip` of celt_encode_with_ec: in the float build the threshold is
        // compared against the unscaled input, so it only triggers for |x| > 65536.
        let need_clip = sample_max > 65536.0f32;
        let silence = sample_max <= 1.0f32 / (1u32 << lsb_depth) as f32;

        let mut pre: Vec<Vec<f32>> = Vec::with_capacity(ch);
        for c in 0..ch {
            let mut p = Vec::with_capacity(n + OVERLAP);
            p.extend_from_slice(&self.prefilter_mem[c][COMBFILTER_MAXPERIOD - OVERLAP..]);
            let mm = self.preemph_mem[c];
            p.extend((0..n).map(|i| {
                let mut x = pcm[ch * i + c] * 32768.0f32;
                if need_clip {
                    // MAX32(-65536, MIN32(65536, x)) with libopus' NaN behaviour
                    let t = if 65536.0f32 < x { 65536.0f32 } else { x };
                    x = if -65536.0f32 > t { -65536.0f32 } else { t };
                }
                x
            }));
            // inp[i] = x[i] - m, m = coef * x[i - 1]: no recurrence, so do it in place from
            // the end (x[i - 1] is still unmodified) and let it vectorise
            let xs = &mut p[OVERLAP..];
            let next_mm = PREEMPH * xs[n - 1];
            for i in (1..n).rev() {
                xs[i] -= PREEMPH * xs[i - 1];
            }
            xs[0] -= mm;
            self.preemph_mem[c] = next_mm;
            pre.push(p);
        }
        let (tone_freq, mut toneishness) = if ch == 2 {
            let sum: Vec<f32> = pre[0].iter().zip(&pre[1]).map(|(a, b)| a + b).collect();
            tone_detect(&sum)
        } else {
            tone_detect(&pre[0])
        };
        let (mut is_transient, mut tf_estimate, mut tf_chan, mut weak_transient) = (false, 0.0f32, 0usize, false);
        if complexity >= 1 {
            let (t, e, c, w) = transient_analysis(&pre, tone_freq, toneishness, allow_weak);
            is_transient = t;
            tf_estimate = e;
            tf_chan = c;
            weak_transient = w;
        }
        let lim = 1.0f32 - tf_estimate;
        toneishness = if toneishness < lim { toneishness } else { lim };
        dbg.f("tone", &[tone_freq]);
        dbg.f("toneish", &[toneishness]);
        if dbg.on {
            let all: Vec<f32> = pre.iter().flatten().copied().collect();
            dbg.f("in", &all);
        }
        Prepared { inb: pre, silence, is_transient, tf_estimate, tf_chan, tone_freq, toneishness, weak_transient }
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
        max_pitch_ratio: Option<f32>,
    ) -> PfResult {
        let ch = self.ch;
        let n = prep.inb[0].len() - OVERLAP;
        let max_period = COMBFILTER_MAXPERIOD;
        let mut pre: Vec<Vec<f32>> = Vec::with_capacity(ch);
        for c in 0..ch {
            let mut p = Vec::with_capacity(n + max_period);
            p.extend_from_slice(&self.prefilter_mem[c]);
            p.extend_from_slice(&prep.inb[c][OVERLAP..]);
            pre.push(p);
        }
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
            let min_period = COMBFILTER_MINPERIOD as i32;
            let mp = max_period as i32;
            let half = (max_period + n) >> 1;
            let mut pitch_buf = vec![0.0f32; half];
            {
                let chs: Vec<&[f32]> = pre.iter().map(|v| &v[..]).collect();
                crate::pitch::pitch_downsample(&chs, &mut pitch_buf, half);
            }
            let mut pi = crate::pitch::pitch_search(
                &pitch_buf[(max_period >> 1)..],
                &pitch_buf,
                n,
                (mp - 3 * min_period) as usize,
            );
            pi = mp - pi;
            let mut g =
                crate::pitch::remove_doubling(&pitch_buf, mp, min_period, n as i32, &mut pi, st.period, st.gain);
            if pi > mp - 2 {
                pi = mp - 2;
            }
            g *= 0.7f32;
            pitch_index = pi;
            gain1 = g;
        } else {
            gain1 = 0.0;
            pitch_index = 15;
        }
        if let Some(r) = max_pitch_ratio {
            gain1 *= r;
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
        pf_threshold = max32(pf_threshold, 0.2f32);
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
        let mut outs: Vec<Vec<f32>> = Vec::with_capacity(ch);
        for c in 0..ch {
            let mut inb = vec![0.0f32; n + OVERLAP];
            inb[..OVERLAP].copy_from_slice(&self.in_mem[c]);
            // shortMdctSize - overlap == 0: only the overlap part is filtered.
            comb_filter_oop(
                &mut inb[OVERLAP..],
                &pre[c],
                max_period,
                st.period,
                pitch_index,
                n,
                -st.gain,
                -gain1,
                st.tapset,
                prefilter_tapset,
            );
            outs.push(inb);
        }
        // `before[c]` / `after[c]`: four independent sequential |x| sums, run side by side
        let (before, after) = abs_sums(&pre, &outs, max_period, n, ch);
        let cancel_pitch = if ch == 2 {
            let g = 0.25f32 * gain1;
            let fma = crate::stock_x86::arm_fma();
            let thresh0 = crate::mathops::madd(g, before[0], 0.01f32 * before[1], fma);
            let thresh1 = crate::mathops::madd(g, before[1], 0.01f32 * before[0], fma);
            let mut cancel = false;
            if after[0] - before[0] > thresh0 || after[1] - before[1] > thresh1 {
                cancel = true;
            }
            if before[0] - after[0] < thresh0 && before[1] - after[1] < thresh1 {
                cancel = true;
            }
            cancel
        } else {
            after[0] > before[0]
        };
        if cancel_pitch {
            for c in 0..ch {
                let inb = &mut outs[c];
                inb[OVERLAP..].copy_from_slice(&pre[c][max_period..]);
                comb_filter_oop(
                    &mut inb[OVERLAP..],
                    &pre[c],
                    max_period,
                    st.period,
                    pitch_index,
                    OVERLAP,
                    -st.gain,
                    -0.0,
                    st.tapset,
                    prefilter_tapset,
                );
            }
            gain1 = 0.0;
            pf_on = false;
            qg = 0;
        }
        for c in 0..ch {
            self.in_mem[c].copy_from_slice(&outs[c][n..n + OVERLAP]);
            // prefilter_mem <- last max_period samples of [mem, frame]
            self.prefilter_mem[c].copy_from_slice(&pre[c][n..n + max_period]);
        }
        prep.inb = outs;
        PfResult { pf_on, pitch_index, gain1, qg }
    }

    /// Frequency-domain stage for `lm` and short/long blocks.
    pub fn transform(&self, inb: &[Vec<f32>], lm: usize, short: bool, end: usize, stream_ch: usize) -> Analysis {
        let ch = self.ch;
        let n = inb[0].len() - OVERLAP;
        let m = 1usize << lm;
        let mut freq = vec![0.0f32; ch * n];
        let mut band_e = [0.0f32; 2 * NB_EBANDS];
        let mut band_log_e = [0.0f32; 2 * NB_EBANDS];
        let mut x = vec![0.0f32; ch * n];
        for c in 0..ch {
            let f = &mut freq[c * n..(c + 1) * n];
            if short {
                for b in 0..m {
                    mdct_forward(&inb[c][b * 120..], &mut f[b..], 3, m);
                }
            } else {
                mdct_forward(&inb[c], f, 3 - lm, 1);
            }
        }
        if ch == 2 && stream_ch == 1 {
            // compute_mdcts: the mono stream codes the average of both channels
            for i in 0..n {
                freq[i] = crate::mathops::madd(0.5f32, freq[i], 0.5f32 * freq[n + i], crate::stock_x86::arm_fma());
            }
        }
        for c in 0..stream_ch {
            let f = &freq[c * n..(c + 1) * n];
            compute_band_energies(f, &mut band_e[c * NB_EBANDS..], end, lm);
            amp2_log2(end, end, &band_e[c * NB_EBANDS..], &mut band_log_e[c * NB_EBANDS..]);
            normalise_bands(f, &mut x[c * n..(c + 1) * n], &band_e[c * NB_EBANDS..], end, lm);
        }
        let _ = WINDOW.len();
        Analysis { freq, band_e, band_log_e, x }
    }
}

/// The prefilter's `before[c] = sum |pre[c][max_period..][i]|` and `after[c] =
/// sum |out[c][OVERLAP..][i]|`, `i < n`: each a sequential sum in index order as
/// in libopus, computed in one loop so the CPU overlaps the 2-4 chains.
fn abs_sums(pre: &[Vec<f32>], outs: &[Vec<f32>], max_period: usize, n: usize, ch: usize) -> ([f32; 2], [f32; 2]) {
    let (mut before, mut after) = ([0.0f32; 2], [0.0f32; 2]);
    if ch == 2 {
        let (b0, b1) = (&pre[0][max_period..max_period + n], &pre[1][max_period..max_period + n]);
        let (a0, a1) = (&outs[0][OVERLAP..OVERLAP + n], &outs[1][OVERLAP..OVERLAP + n]);
        for i in 0..n {
            before[0] += b0[i].abs();
            after[0] += a0[i].abs();
            before[1] += b1[i].abs();
            after[1] += a1[i].abs();
        }
    } else {
        let (b0, a0) = (&pre[0][max_period..max_period + n], &outs[0][OVERLAP..OVERLAP + n]);
        for i in 0..n {
            before[0] += b0[i].abs();
            after[0] += a0[i].abs();
        }
    }
    (before, after)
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
    if crate::stock_x86::arm_fma() {
        comb_filter_oop_f::<true>(y, x, xoff, t0, t1, n, g0, g1, tapset0, tapset1)
    } else {
        comb_filter_oop_f::<false>(y, x, xoff, t0, t1, n, g0, g1, tapset0, tapset1)
    }
}

/// `comb_filter_oop` with stock arm64 mode (`F`) chosen once per call, so exact mode runs the plain loops.
#[allow(clippy::too_many_arguments)]
fn comb_filter_oop_f<const F: bool>(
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
    use crate::tables::COMB_GAINS as GAINS;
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
    // stock arm64: each `+ g * x` of the C expression is one FMA onto the running sum
    let fma = F;
    let mad = |a: f32, b: f32, c: f32| crate::mathops::madd(a, b, c, fma);
    let mut i = 0usize;
    while fma && i < overlap {
        let ii = i as isize;
        let x0 = xi(ii - t1 + 2);
        let f = WINDOW[i] * WINDOW[i];
        let mut s = mad((1.0f32 - f) * g00, xi(ii - t0), xi(ii));
        s = mad((1.0f32 - f) * g01, xi(ii - t0 + 1) + xi(ii - t0 - 1), s);
        s = mad((1.0f32 - f) * g02, xi(ii - t0 + 2) + xi(ii - t0 - 2), s);
        s = mad(f * g10, x2, s);
        s = mad(f * g11, x1 + x3, s);
        y[i] = mad(f * g12, x0 + x4, s);
        x4 = x3;
        x3 = x2;
        x2 = x1;
        x1 = x0;
        i += 1;
    }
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
    #[cfg(target_arch = "x86_64")]
    if crate::stock_x86::active() {
        crate::stock_x86::comb_filter_const(&mut y[i..], x, xoff + i, t1 as usize, n - i, g10, g11, g12);
        return;
    }
    let mut x4 = xi(i as isize - t1 - 2);
    let mut x3 = xi(i as isize - t1 - 1);
    let mut x2 = xi(i as isize - t1);
    let mut x1 = xi(i as isize - t1 + 1);
    for k in i..n {
        let kk = k as isize;
        let x0 = xi(kk - t1 + 2);
        y[k] = if fma {
            mad(g12, x0 + x4, mad(g11, x1 + x3, mad(g10, x2, xi(kk))))
        } else {
            xi(kk) + g10 * x2 + g11 * (x1 + x3) + g12 * (x0 + x4)
        };
        x4 = x3;
        x3 = x2;
        x2 = x1;
        x1 = x0;
    }
}
