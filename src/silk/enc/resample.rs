//! The encoder direction of `silk_resampler` at a 48 kHz API rate: 48 kHz to
//! 16, 12 or 8 kHz with `silk_resampler_private_down_FIR` (order-36 FIR after
//! the AR2 prefilter; `resampler_private_down_FIR.c`, `_AR2.c`).

use crate::silk::decoder::{rshift_round, sat16, smlawb, smulwb, smulww};
use crate::silk::tables::{RESAMPLER_1_3_COEFS, RESAMPLER_1_4_COEFS, RESAMPLER_1_6_COEFS};

const ORDER: usize = 36; // RESAMPLER_DOWN_ORDER_FIR2
const IN_KHZ: usize = 48;
const BATCH: usize = IN_KHZ * 10; // RESAMPLER_MAX_BATCH_SIZE_MS

/// Taps 0..24 (18 real, the rest zero) as `vpmuldq` multipliers: for each group of 8 taps one vector
/// with the taps 0, 2, 4, 6 in the even dwords and one with the taps 1, 3, 5, 7.
fn fir_vectors(fir: &[i16]) -> [[i32; 8]; 6] {
    let mut v = [[0i32; 8]; 6];
    for j in 0..18 {
        v[2 * (j / 8) + (j & 1)][2 * ((j % 8) >> 1)] = fir[j] as i32;
    }
    v
}

/// The 18 tap sum of one output: `smulwb` for the first, `smlawb` for the others (wrapping adds, so
/// the order of the terms does not matter).
#[inline(always)]
fn fir_sum(b: &[i32], fir: &[i16]) -> i32 {
    let mut r = smulwb(b[0].wrapping_add(b[35]), fir[0] as i32);
    for j in 1..18 {
        r = smlawb(r, b[j].wrapping_add(b[35 - j]), fir[j] as i32);
    }
    r
}

/// The output loop of `silk_resampler_private_down_FIR_INTERPOL`; returns the number of samples written.
fn fir_interpol(buf: &[i32], out: &mut [i16], max_index: i32, inv: i32, fir: &[i16], v: &[[i32; 8]; 6]) -> usize {
    #[cfg(target_arch = "x86_64")]
    if crate::arch::cpu::avx2() {
        // SAFETY: AVX2 detected; every read is at most `index >> 16` + 35 < buf.len().
        return unsafe { fir_interpol_avx2(buf, out, max_index, inv, v) };
    }
    #[cfg(target_arch = "aarch64")]
    if crate::arch::cpu::neon() {
        return fir_interpol_neon(buf, out, max_index, inv, fir);
    }
    let _ = v;
    let (mut index, mut w) = (0i32, 0);
    while index < max_index {
        let r = fir_sum(&buf[(index >> 16) as usize..], fir);
        out[w] = sat16(rshift_round(r, 6)) as i16;
        w += 1;
        index += inv;
    }
    w
}

/// Eight taps per step: the symmetric pairs `b[j] + b[35 - j]` as one add of a load and a reversed load,
/// then the 32x16 products as `vpmuldq` on the even and the odd dwords.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fir_interpol_avx2(buf: &[i32], out: &mut [i16], max_index: i32, inv: i32, v: &[[i32; 8]; 6]) -> usize {
    use std::arch::x86_64::*;
    let rev = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    let mut cv = [_mm256_setzero_si256(); 6];
    for (c, row) in cv.iter_mut().zip(v) {
        *c = _mm256_loadu_si256(row.as_ptr() as *const __m256i);
    }
    let (mut index, mut w) = (0i32, 0);
    while index < max_index {
        let b = buf[(index >> 16) as usize..].as_ptr();
        assert!(((index >> 16) as usize) + 36 <= buf.len());
        let mut acc = _mm256_setzero_si256();
        for g in 0..3 {
            let lo = _mm256_loadu_si256(b.add(8 * g) as *const __m256i);
            let hi = _mm256_permutevar8x32_epi32(_mm256_loadu_si256(b.add(28 - 8 * g) as *const __m256i), rev);
            let s = _mm256_add_epi32(lo, hi);
            let pe = _mm256_mul_epi32(s, cv[2 * g]);
            let po = _mm256_mul_epi32(_mm256_srli_epi64::<32>(s), cv[2 * g + 1]);
            acc = _mm256_add_epi64(acc, _mm256_srli_epi64::<16>(pe));
            acc = _mm256_add_epi64(acc, _mm256_srli_epi64::<16>(po));
        }
        let q = _mm_add_epi64(_mm256_castsi256_si128(acc), _mm256_extracti128_si256::<1>(acc));
        let r = (_mm_cvtsi128_si64(q).wrapping_add(_mm_extract_epi64::<1>(q))) as i32;
        out[w] = sat16(rshift_round(r, 6)) as i16;
        w += 1;
        index += inv;
    }
    w
}

/// Four taps per step: the symmetric pairs `b[j] + b[35 - j]` as one add of a load and a reversed
/// load, the 32x16 products as `SQDMULH` against `fir[j] << 15` (`floor(s * fir / 2^16)`, exact, see
/// `nsq::x4::smulw4`), wrapping 32-bit adds. Taps 18 and 19 are zero.
#[cfg(target_arch = "aarch64")]
fn fir_interpol_neon(buf: &[i32], out: &mut [i16], max_index: i32, inv: i32, fir: &[i16]) -> usize {
    use std::arch::aarch64::*;
    let mut c = [0i32; 20];
    for j in 0..18 {
        c[j] = (fir[j] as i32) << 15;
    }
    let (mut index, mut w) = (0i32, 0);
    // SAFETY: NEON is baseline; reads b[0 .. 36] with (index >> 16) + 36 <= buf.len() (asserted).
    unsafe {
        let cv: [int32x4_t; 5] = std::array::from_fn(|g| vld1q_s32(c.as_ptr().add(4 * g)));
        let rev = |v: int32x4_t| {
            let r = vrev64q_s32(v);
            vextq_s32::<2>(r, r)
        };
        while index < max_index {
            assert!(((index >> 16) as usize) + 36 <= buf.len());
            let b = buf.as_ptr().add((index >> 16) as usize);
            let mut acc = vdupq_n_s32(0);
            for g in 0..5 {
                // taps 4g .. 4g + 4 pair with b[35 - 4g - 3 .. 35 - 4g + 1] reversed
                let s = vaddq_s32(vld1q_s32(b.add(4 * g)), rev(vld1q_s32(b.add(32 - 4 * g))));
                acc = vaddq_s32(acc, vqdmulhq_s32(s, cv[g]));
            }
            let r = vaddvq_s32(acc);
            out[w] = sat16(rshift_round(r, 6)) as i16;
            w += 1;
            index += inv;
        }
    }
    w
}

#[derive(Clone)]
pub(crate) struct DownResampler {
    coefs: &'static [i16; 20],
    s_iir: [i32; 2],
    s_fir: [i32; ORDER],
    delay_buf: [i16; IN_KHZ],
    input_delay: usize,
    out_khz: usize,
    inv_ratio_q16: i32,
    /// FIR taps as multiplier vectors for the AVX2 kernel, see `fir_vectors`.
    fir_v: [[i32; 8]; 6],
}

impl DownResampler {
    /// `silk_resampler_init(S, 48000, out_hz, forEnc = 1)`.
    pub fn new(out_hz: i32) -> Self {
        let (coefs, input_delay) = match out_hz {
            16000 => (&RESAMPLER_1_3_COEFS, 12),
            12000 => (&RESAMPLER_1_4_COEFS, 10),
            8000 => (&RESAMPLER_1_6_COEFS, 18),
            _ => panic!("SILK internal rate {out_hz}"),
        };
        let fs_in = 48000i32;
        let mut inv = ((fs_in << 14) / out_hz) << 2;
        while smulww(inv, out_hz) < fs_in {
            inv += 1;
        }
        DownResampler {
            coefs,
            s_iir: [0; 2],
            s_fir: [0; ORDER],
            delay_buf: [0; IN_KHZ],
            input_delay,
            out_khz: (out_hz / 1000) as usize,
            inv_ratio_q16: inv,
            fir_v: fir_vectors(&coefs[2..]),
        }
    }

    /// `silk_resampler`: `inp.len()` samples at 48 kHz (a multiple of 1 ms,
    /// at least 1 ms) into `out` (`inp.len() * out_khz / 48` samples).
    pub fn process(&mut self, out: &mut [i16], inp: &[i16]) {
        let d = self.input_delay;
        let n = IN_KHZ - d;
        self.delay_buf[d..].copy_from_slice(&inp[..n]);
        let db = self.delay_buf;
        self.down_fir(out, &db);
        self.down_fir(&mut out[self.out_khz..], &inp[n..inp.len() - d]);
        self.delay_buf[..d].copy_from_slice(&inp[inp.len() - d..]);
    }

    /// `silk_resampler_private_down_FIR` (writes `inp.len() * out_khz / 48`).
    fn down_fir(&mut self, mut out: &mut [i16], mut inp: &[i16]) {
        let mut buf = [0i32; BATCH + ORDER];
        buf[..ORDER].copy_from_slice(&self.s_fir);
        let fir = &self.coefs[2..];
        let mut n_in;
        loop {
            n_in = inp.len().min(BATCH);
            // silk_resampler_private_AR2
            let (a0, a1) = (self.coefs[0] as i32, self.coefs[1] as i32);
            for k in 0..n_in {
                let out32 = self.s_iir[0].wrapping_add((inp[k] as i32) << 8);
                buf[ORDER + k] = out32;
                let o = out32 << 2;
                self.s_iir[0] = smlawb(self.s_iir[1], o, a0);
                self.s_iir[1] = smulwb(o, a1);
            }
            // silk_resampler_private_down_FIR_INTERPOL, FIR_Order = 36
            let max_index = (n_in as i32) << 16;
            let w = fir_interpol(&buf, out, max_index, self.inv_ratio_q16, fir, &self.fir_v);
            out = &mut out[w..];
            inp = &inp[n_in..];
            if inp.len() > 1 {
                buf.copy_within(n_in..n_in + ORDER, 0);
            } else {
                break;
            }
        }
        self.s_fir.copy_from_slice(&buf[n_in..n_in + ORDER]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fir_interpol_matches_scalar() {
        let mut seed = 12345u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed
        };
        for out_hz in [16000, 12000, 8000] {
            let r = DownResampler::new(out_hz);
            let fir = &r.coefs[2..];
            for trial in 0..50 {
                let mut buf = [0i32; BATCH + ORDER];
                let shift = if trial % 2 == 0 { 0 } else { 14 };
                for x in buf.iter_mut() {
                    *x = (rnd() as i32) >> shift;
                }
                let max_index = (BATCH as i32) << 16;
                let n = (max_index / r.inv_ratio_q16 + 2) as usize;
                let (mut a, mut b) = (vec![0i16; n], vec![0i16; n]);
                let wa = fir_interpol(&buf, &mut a, max_index, r.inv_ratio_q16, fir, &r.fir_v);
                let (mut index, mut w) = (0i32, 0);
                while index < max_index {
                    let s = fir_sum(&buf[(index >> 16) as usize..], fir);
                    b[w] = sat16(rshift_round(s, 6)) as i16;
                    w += 1;
                    index += r.inv_ratio_q16;
                }
                assert_eq!((wa, &a), (w, &b), "out_hz {out_hz} trial {trial}");
            }
        }
    }
}
