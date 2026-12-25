//! CELT packet loss concealment (`celt_decode_lost`), for the one place the decoder conceals:
//! the 5 ms (or 2.5 ms) that bridge a switch between CELT and SILK/hybrid when the stream carries
//! no redundancy frame. The CELT state is reset, or never seen again, afterwards, so only a
//! single concealed frame after good ones is implemented. Plain scalar float, in libopus's order
//! of operations.

use super::{CeltDecoder, DECODE_BUFFER_SIZE, comb_filter};
use crate::celt::bands::denormalise_bands;
use crate::celt::mdct::mdct_backward;
use crate::celt::modes::{PREEMPH, WINDOW};
use crate::celt::pitch::{pitch_downsample, pitch_search, pitch_xcorr};
use crate::celt::tables::{COMBFILTER_MINPERIOD, EBANDS, NB_EBANDS, OVERLAP, SHORT_MDCT_SIZE};
use crate::celt::vq::renormalise_vector;

const MAX_PERIOD: usize = 1024;
const LPC_ORDER: usize = 24;
const PITCH_LAG_MAX: usize = 720;
const PITCH_LAG_MIN: usize = 100;

impl CeltDecoder {
    /// Conceals one frame of `120 << lm` samples (`lm` 0 or 1) into interleaved stereo `pcm`, or
    /// adds it to `pcm` with `accum`. `start` and `end` are the band range of the CELT layer of
    /// the last packet: noise is generated for hybrid (`start` 17), a pitch period is
    /// extrapolated for CELT-only (`start` 0). The last frame must have been a good one.
    pub(crate) fn conceal(&mut self, lm: usize, start: usize, end: usize, pcm: &mut [f32], accum: bool) {
        let n = SHORT_MDCT_SIZE << lm;
        if start != 0 || !self.decoded_since_reset {
            self.conceal_noise(lm, start, end);
        } else {
            self.conceal_pitch(n);
        }
        self.channels_in_sync = false;

        let out_off = DECODE_BUFFER_SIZE - n;
        for ch in 0..2 {
            let mut m = self.preemph_mem[ch];
            for (j, &x) in self.decode_mem[ch][out_off..out_off + n].iter().enumerate() {
                let o = &mut pcm[2 * j + ch];
                if accum {
                    let t = x + m + 1e-30f32;
                    m = PREEMPH * t;
                    *o += (1.0f32 / 32768.0) * t;
                } else {
                    let t = x + 1e-30f32 + m;
                    m = PREEMPH * t;
                    *o = (1.0f32 / 32768.0) * t;
                }
            }
            self.preemph_mem[ch] = m;
        }
    }

    /// Noise shaped by the last band energies, decayed towards the background level.
    fn conceal_noise(&mut self, lm: usize, start: usize, end: usize) {
        let m = 1usize << lm;
        let n = m * SHORT_MDCT_SIZE;
        for mem in &mut self.decode_mem {
            mem.copy_within(n.., 0);
        }
        for c in 0..2 {
            for i in start..end {
                let k = c * NB_EBANDS + i;
                self.old_band_e[k] = self.background_log_e[k].max(self.old_band_e[k] - 1.5);
            }
        }
        let mut x = [0.0f32; 2 * 2 * SHORT_MDCT_SIZE];
        let mut seed = self.rng;
        for c in 0..2 {
            for i in start..end {
                let band = &mut x[c * n + m * EBANDS[i] as usize..c * n + m * EBANDS[i + 1] as usize];
                for v in band.iter_mut() {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    *v = (seed as i32 >> 20) as f32;
                }
                renormalise_vector(band, 1.0);
            }
        }
        self.rng = seed;

        let out_off = DECODE_BUFFER_SIZE - n;
        let mut freq = [0.0f32; 2 * SHORT_MDCT_SIZE];
        for c in 0..2 {
            denormalise_bands(&x[c * n..], &mut freq[..n], &self.old_band_e[c * NB_EBANDS..], start, end, m, false);
            mdct_backward(&freq[..n], 0, &mut self.decode_mem[c][out_off..], 3 - lm, 1);
        }

        // The post-filter runs on with the last parameters.
        self.pf_period = self.pf_period.max(COMBFILTER_MINPERIOD as i32);
        self.pf_period_old = self.pf_period_old.max(COMBFILTER_MINPERIOD as i32);
        for buf in &mut self.decode_mem {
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
                    self.pf_period,
                    n - SHORT_MDCT_SIZE,
                    self.pf_gain,
                    self.pf_gain,
                    self.pf_tapset,
                    self.pf_tapset,
                );
            }
        }
        self.pf_period_old = self.pf_period;
        self.pf_gain_old = self.pf_gain;
        self.pf_tapset_old = self.pf_tapset;
    }

    /// Repeats the last pitch period in the LPC excitation domain.
    fn conceal_pitch(&mut self, n: usize) {
        let pitch = {
            let mut lp = [0.0f32; DECODE_BUFFER_SIZE / 2];
            let [a, b] = &self.decode_mem;
            pitch_downsample(&[a, b], &mut lp, DECODE_BUFFER_SIZE / 2);
            let lag = pitch_search(
                &lp[PITCH_LAG_MAX / 2..],
                &lp,
                DECODE_BUFFER_SIZE - PITCH_LAG_MAX,
                PITCH_LAG_MAX - PITCH_LAG_MIN,
            );
            PITCH_LAG_MAX - lag as usize
        };
        let exc_len = (2 * pitch).min(MAX_PERIOD);
        let ext_len = n + OVERLAP;

        for buf in &mut self.decode_mem {
            // the last MAX_PERIOD samples, after LPC_ORDER of history
            let mut hist = [0.0f32; LPC_ORDER + MAX_PERIOD];
            hist.copy_from_slice(&buf[DECODE_BUFFER_SIZE - MAX_PERIOD - LPC_ORDER..DECODE_BUFFER_SIZE]);
            let lpc = plc_lpc(&hist[LPC_ORDER..]);

            // the excitation of the last two periods (`celt_fir`)
            let mut exc = [0.0f32; MAX_PERIOD];
            exc.copy_from_slice(&hist[LPC_ORDER..]);
            for i in MAX_PERIOD - exc_len..MAX_PERIOD {
                let at = LPC_ORDER + i;
                let mut sum = hist[at];
                for j in 0..LPC_ORDER {
                    sum += lpc[LPC_ORDER - 1 - j] * hist[at - LPC_ORDER + j];
                }
                exc[i] = sum;
            }

            // how fast the waveform is decaying
            let half = exc_len >> 1;
            let (mut e1, mut e2) = (1.0f32, 1.0f32);
            for i in 0..half {
                let e = exc[MAX_PERIOD - half + i];
                e1 += e * e;
                let e = exc[MAX_PERIOD - 2 * half + i];
                e2 += e * e;
            }
            let decay = (e1.min(e2) / e2).sqrt();

            buf.copy_within(n..DECODE_BUFFER_SIZE, 0);

            // extrapolate the excitation, scaled down once more every period
            let out = DECODE_BUFFER_SIZE - n;
            let offset = MAX_PERIOD - pitch;
            let mut attenuation = decay;
            let mut s1 = 0.0f32;
            let mut j = 0;
            for i in 0..ext_len {
                if j >= pitch {
                    j -= pitch;
                    attenuation *= decay;
                }
                buf[out + i] = attenuation * exc[offset + j];
                let v = buf[DECODE_BUFFER_SIZE - MAX_PERIOD - n + offset + j];
                s1 += v * v;
                j += 1;
            }

            // back to the signal domain
            let mut mem = [0.0f32; LPC_ORDER];
            for (i, v) in mem.iter_mut().enumerate() {
                *v = buf[out - 1 - i];
            }
            celt_iir(&mut buf[out..out + ext_len], &lpc, &mem);

            // an "explosion" in the synthesis is muted, extra energy attenuated
            let mut s2 = 0.0f32;
            for &v in &buf[out..out + ext_len] {
                s2 += v * v;
            }
            // written this way to catch NaNs too
            #[allow(clippy::neg_cmp_op_on_partial_ord)]
            if !(s1 > 0.2f32 * s2) {
                buf[out..out + ext_len].fill(0.0);
            } else if s1 < s2 {
                let ratio = ((s1 + 1.0) / (s2 + 1.0)).sqrt();
                for i in 0..OVERLAP {
                    let g = 1.0f32 - WINDOW[i] * (1.0f32 - ratio);
                    buf[out + i] *= g;
                }
                for v in &mut buf[out + OVERLAP..out + ext_len] {
                    *v *= ratio;
                }
            }
        }
    }
}

/// The LPC filter of the last `MAX_PERIOD` samples: `_celt_autocorr` with the MDCT window,
/// a -40 dB noise floor, lag windowing and `_celt_lpc`.
fn plc_lpc(x: &[f32]) -> [f32; LPC_ORDER] {
    let n = MAX_PERIOD;
    let mut xx = [0.0f32; MAX_PERIOD];
    xx.copy_from_slice(x);
    for i in 0..OVERLAP {
        xx[i] = x[i] * WINDOW[i];
        xx[n - i - 1] = x[n - i - 1] * WINDOW[i];
    }
    let fast_n = n - LPC_ORDER;
    let mut ac = [0.0f32; LPC_ORDER + 1];
    pitch_xcorr(&xx, &xx, &mut ac, fast_n, LPC_ORDER + 1);
    for (k, a) in ac.iter_mut().enumerate() {
        let mut d = 0.0f32;
        for i in k + fast_n..n {
            d += xx[i] * xx[i - k];
        }
        *a += d;
    }
    ac[0] *= 1.0001f32;
    for i in 1..=LPC_ORDER {
        ac[i] -= ac[i] * (0.008f32 * 0.008f32) * i as f32 * i as f32;
    }

    let mut lpc = [0.0f32; LPC_ORDER];
    let mut error = ac[0];
    if ac[0] > 1e-10f32 {
        for i in 0..LPC_ORDER {
            let mut rr = 0.0f32;
            for j in 0..i {
                rr += lpc[j] * ac[i - j];
            }
            rr += ac[i + 1];
            let r = -(rr / error);
            lpc[i] = r;
            for j in 0..(i + 1) >> 1 {
                let (a, b) = (lpc[j], lpc[i - 1 - j]);
                lpc[j] = a + r * b;
                lpc[i - 1 - j] = b + r * a;
            }
            error -= (r * r) * error;
            if error <= 0.001f32 * ac[0] {
                break;
            }
        }
    }
    lpc
}

/// `celt_iir` in place, `mem` newest first. libopus runs it four samples at a time, and within a
/// block adds the outputs of that block newest first; the float sums depend on it.
fn celt_iir(x: &mut [f32], den: &[f32; LPC_ORDER], mem: &[f32; LPC_ORDER]) {
    const N_MAX: usize = 2 * SHORT_MDCT_SIZE + OVERLAP;
    debug_assert!(x.len().is_multiple_of(4) && x.len() <= N_MAX);
    // the outputs so far, negated, oldest first
    let mut y = [0.0f32; LPC_ORDER + N_MAX];
    for i in 0..LPC_ORDER {
        y[i] = -mem[LPC_ORDER - 1 - i];
    }
    for i in (0..x.len()).step_by(4) {
        for k in 0..4 {
            let mut sum = x[i + k];
            for j in 0..LPC_ORDER - k {
                sum += den[LPC_ORDER - 1 - j] * y[i + k + j];
            }
            for m in 0..k {
                sum += y[i + LPC_ORDER + k - 1 - m] * den[m];
            }
            y[i + LPC_ORDER + k] = -sum;
            x[i + k] = sum;
        }
    }
}
