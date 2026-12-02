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

/// Front-end output of one frame (mono, long blocks).
pub struct Analysis {
    pub freq: Vec<f32>,
    pub band_e: [f32; NB_EBANDS],
    pub band_log_e: [f32; NB_EBANDS],
    pub x: Vec<f32>,
}

/// Mono CELT front end: `pcm` is the dc-rejected frame (48 kHz, [-1,1]).
pub struct Frontend {
    preemph_mem: f32,
    in_mem: [f32; OVERLAP],
    overlap_max: f32,
}

impl Default for Frontend {
    fn default() -> Self {
        Self::new()
    }
}

impl Frontend {
    pub fn new() -> Self {
        Frontend { preemph_mem: 0.0, in_mem: [0.0; OVERLAP], overlap_max: 0.0 }
    }

    /// Returns (analysis, silence).
    pub fn analyze(&mut self, pcm: &[f32], lm: usize, dbg: &Dbg) -> (Analysis, bool) {
        let n = pcm.len();
        let m = 1usize << lm;
        debug_assert_eq!(n, 120 * m);
        // Silence detection (celt_maxabs16 over both parts).
        let maxabs = |s: &[f32]| {
            let (mut mx, mut mn) = (0.0f32, 0.0f32);
            for &v in s {
                mx = if v > mx { v } else { mx };
                mn = if v < mn { v } else { mn };
            }
            if mx > -mn { mx } else { -mn }
        };
        let mut sample_max = maxabs(&pcm[..n - OVERLAP]);
        if self.overlap_max > sample_max {
            sample_max = self.overlap_max;
        }
        self.overlap_max = maxabs(&pcm[n - OVERLAP..]);
        if self.overlap_max > sample_max {
            sample_max = self.overlap_max;
        }
        let silence = sample_max <= 1.0f32 / (1u32 << 24) as f32;

        // Pre-emphasis into in[overlap..], history into in[..overlap].
        let mut inb = vec![0.0f32; n + OVERLAP];
        let coef0 = PREEMPH;
        let mut mm = self.preemph_mem;
        for i in 0..n {
            let x = pcm[i] * 32768.0f32;
            inb[OVERLAP + i] = x - mm;
            mm = coef0 * x;
        }
        self.preemph_mem = mm;
        inb[..OVERLAP].copy_from_slice(&self.in_mem);
        // Prefilter with zero gain is a plain copy at complexity 0.
        self.in_mem.copy_from_slice(&inb[n..n + OVERLAP]);
        dbg.f("in", &inb);

        let mut freq = vec![0.0f32; n];
        mdct_forward(&inb, &mut freq, 3 - lm, 1);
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
        (Analysis { freq, band_e, band_log_e, x }, silence)
    }
}
