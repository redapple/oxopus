//! The SILK decoder's output resampler (`silk_resampler`: 8, 12 or 16 kHz up to 48 kHz,
//! IIR + polyphase FIR), with its SIMD kernels.

use crate::silk::tables::*;

use crate::silk::fixed::{rshift_round, sat16, smlawb, smulwb, smulww};

/// Sum of eight 16x16-bit products (wrapping), the inner product of the
/// polyphase interpolation filter.
#[inline(always)]
fn fir8(b: &[i16; 8], c: &[i16; 8]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::*;
        let x = _mm_loadu_si128(b.as_ptr() as *const __m128i);
        let y = _mm_loadu_si128(c.as_ptr() as *const __m128i);
        let m = _mm_madd_epi16(x, y);
        let m = _mm_add_epi32(m, _mm_shuffle_epi32(m, 0b01_00_11_10));
        let m = _mm_add_epi32(m, _mm_shuffle_epi32(m, 0b10_11_00_01));
        _mm_cvtsi128_si32(m)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let mut r = 0i32;
        for k in 0..8 {
            r = r.wrapping_add(crate::silk::fixed::smulbb(b[k] as i32, c[k] as i32));
        }
        r
    }
}

/// Eight polyphase FIR outputs per iteration (as long as 8 more fit before
/// `max_index_q16`); returns (outputs written, next index). Integer-exact.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fir_batch_avx2(
    buf: &[i16],
    coefs: &[[i16; 8]; 12],
    inv: i32,
    max_index_q16: i32,
    out: &mut [i16],
) -> (usize, i32) {
    use std::arch::x86_64::*;
    let mut idx = 0i32;
    let mut w = 0usize;
    let bp = buf.as_ptr();
    let cp = coefs.as_ptr() as *const i16;
    let one = _mm256_set1_epi32(1);
    while idx + 7 * inv < max_index_q16 && w + 8 <= out.len() {
        let mut m = [_mm256_setzero_si256(); 4];
        for (k, mk) in m.iter_mut().enumerate() {
            let i0 = idx + (2 * k as i32) * inv;
            let i1 = i0 + inv;
            let t0 = smulwb(i0 & 0xFFFF, 12) as usize;
            let t1 = smulwb(i1 & 0xFFFF, 12) as usize;
            let x = _mm256_loadu2_m128i(
                bp.add((i1 >> 16) as usize) as *const __m128i,
                bp.add((i0 >> 16) as usize) as *const __m128i,
            );
            let c = _mm256_loadu2_m128i(cp.add(8 * t1) as *const __m128i, cp.add(8 * t0) as *const __m128i);
            *mk = _mm256_madd_epi16(x, c);
        }
        // lanes: m[k] = [o(2k) partials | o(2k+1) partials]
        let h01 = _mm256_hadd_epi32(m[0], m[1]);
        let h23 = _mm256_hadd_epi32(m[2], m[3]);
        let h = _mm256_hadd_epi32(h01, h23); // [o0 o2 o4 o6 | o1 o3 o5 o7]
                                             // rshift_round(r, 15) = ((r >> 14) + 1) >> 1, then saturate to i16
        let r = _mm256_srai_epi32(_mm256_add_epi32(_mm256_srai_epi32(h, 14), one), 1);
        let lo = _mm256_castsi256_si128(r);
        let hi = _mm256_extracti128_si256(r, 1);
        let p = _mm_packs_epi32(lo, hi); // o0 o2 o4 o6 o1 o3 o5 o7
        let p = _mm_shuffle_epi8(p, _mm_setr_epi8(0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15));
        _mm_storeu_si128(out.as_mut_ptr().add(w) as *mut __m128i, p);
        w += 8;
        idx = idx.wrapping_add(8 * inv);
    }
    (w, idx)
}

/// `fir_batch_avx2` in NEON: eight outputs per iteration, each the eight-tap dot product as
/// `SMULL` + `SMLAL` into four partial sums, four outputs reduced by `ADDP` into one vector.
/// Integer-exact (wrapping, as the scalar sum).
#[cfg(target_arch = "aarch64")]
fn fir_batch_neon(buf: &[i16], coefs: &[[i16; 8]; 12], inv: i32, max_index_q16: i32, out: &mut [i16]) -> (usize, i32) {
    use std::arch::aarch64::*;
    let mut idx = 0i32;
    let mut w = 0usize;
    // SAFETY: NEON is baseline. The loop condition keeps the last index
    // `(idx + 7 * inv) >> 16` below `max_index_q16 >> 16 = 2 * n_in`, and `buf` holds
    // `2 * n_in + 8` samples, so each 8-sample load is in bounds; `out` has room for 8 more.
    unsafe {
        let bp = buf.as_ptr();
        while idx + 7 * inv < max_index_q16 && w + 8 <= out.len() {
            let mut h = [vdupq_n_s32(0); 2];
            for (g, hg) in h.iter_mut().enumerate() {
                let mut m = [vdupq_n_s32(0); 4];
                for (k, mk) in m.iter_mut().enumerate() {
                    let i0 = idx.wrapping_add((4 * g + k) as i32 * inv);
                    let t = smulwb(i0 & 0xFFFF, 12) as usize;
                    let x = vld1q_s16(bp.add((i0 >> 16) as usize));
                    let c = vld1q_s16(coefs.get_unchecked(t).as_ptr());
                    *mk = vmlal_high_s16(vmull_s16(vget_low_s16(x), vget_low_s16(c)), x, c);
                }
                *hg = vpaddq_s32(vpaddq_s32(m[0], m[1]), vpaddq_s32(m[2], m[3]));
            }
            // rshift_round(r, 15) = ((r >> 14) + 1) >> 1, then saturate to i16
            let one = vdupq_n_s32(1);
            let r0 = vshrq_n_s32::<1>(vaddq_s32(vshrq_n_s32::<14>(h[0]), one));
            let r1 = vshrq_n_s32::<1>(vaddq_s32(vshrq_n_s32::<14>(h[1]), one));
            vst1q_s16(out.as_mut_ptr().add(w), vcombine_s16(vqmovn_s32(r0), vqmovn_s32(r1)));
            w += 8;
            idx = idx.wrapping_add(8 * inv);
        }
    }
    (w, idx)
}


const RESAMPLER_ORDER_FIR_12: usize = 8;

#[derive(Clone)]
pub(crate) struct Resampler {
    /// Polyphase FIR taps per table index, ordered to match 8 consecutive
    /// input samples: [f0[0..4], f1[3..0]] with f1 = row 11 - index.
    coefs: [[i16; 8]; 12],
    buf: [i16; 2 * 160 + RESAMPLER_ORDER_FIR_12],
    s_iir: [i32; 6],
    s_fir: [i16; RESAMPLER_ORDER_FIR_12],
    delay_buf: [i16; 96],
    batch_size: usize,
    inv_ratio_q16: i32,
    pub(crate) fs_in_khz: usize,
    pub(crate) fs_out_khz: usize,
    input_delay: usize,
}

/// `up2_step` over a block, the six recurrences as SIMD lanes. The even and odd allpass
/// cascades of a channel are independent and each stage's state depends only on its own previous
/// value, so the three stages of both phases (and of the second channel, for `b`) run as 64-bit
/// lanes in one cascade: `(y * c) >> 16` is a signed 32 x 32 -> 64-bit multiply (`vpmuldq`) and a
/// logical shift (only bits 16..47 are used, so the sign fill does not matter); all additions
/// are 32-bit wrapping adds on the low halves.
///
/// Writes `2 * xa.len()` samples (even, odd) to `da` and likewise to `db`. Without `b` the second
/// pair of lanes repeats the first one's work and `xb`/`db` are ignored.
///
/// # Safety
/// AVX2 must be available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn up2_block_avx2(
    sa: &mut [i32; 6],
    mut sb: Option<&mut [i32; 6]>,
    xa: &[i16],
    xb: &[i16],
    da: &mut [i16],
    db: &mut [i16],
) {
    use std::arch::x86_64::*;
    let n = xa.len();
    assert!(da.len() >= 2 * n);
    if sb.is_some() {
        assert!(xb.len() >= n && db.len() >= 2 * n);
    }
    // Lanes: [a even, a odd, b even, b odd].
    let (b0, b1, b2, b3, b4, b5) = match &sb {
        Some(b) => (b[0], b[1], b[2], b[3], b[4], b[5]),
        None => (sa[0], sa[1], sa[2], sa[3], sa[4], sa[5]),
    };
    let lane = |e: i32, o: i32, e2: i32, o2: i32| _mm256_set_epi64x(o2 as i64, e2 as i64, o as i64, e as i64);
    let mut s0 = lane(sa[0], sa[3], b0, b3);
    let mut s1 = lane(sa[1], sa[4], b1, b4);
    let mut s2 = lane(sa[2], sa[5], b2, b5);
    const C0: [i64; 3] = [1746, 14986, 39083 - 65536];
    const C1: [i64; 3] = [6854, 25769, 55542 - 65536];
    let k0 = _mm256_set_epi64x(C1[0], C0[0], C1[0], C0[0]);
    let k1 = _mm256_set_epi64x(C1[1], C0[1], C1[1], C0[1]);
    let k2 = _mm256_set_epi64x(C1[2], C0[2], C1[2], C0[2]);
    let mulwb = |y: __m256i, k: __m256i| _mm256_srli_epi64(_mm256_mul_epi32(y, k), 16);
    let one = _mm256_set1_epi32(1);
    for i in 0..n {
        let ia = (*xa.get_unchecked(i) as i64) << 10;
        let ib = if sb.is_some() { (*xb.get_unchecked(i) as i64) << 10 } else { ia };
        let inp = _mm256_set_epi64x(ib, ib, ia, ia);
        let y = _mm256_sub_epi32(inp, s0);
        let xx = mulwb(y, k0);
        let out1 = _mm256_add_epi32(s0, xx);
        s0 = _mm256_add_epi32(inp, xx);
        let y = _mm256_sub_epi32(out1, s1);
        let xx = mulwb(y, k1);
        let out2 = _mm256_add_epi32(s1, xx);
        s1 = _mm256_add_epi32(out1, xx);
        let y = _mm256_sub_epi32(out2, s2);
        let xx = _mm256_add_epi32(y, mulwb(y, k2)); // smlawb(y, y, C)
        let res = _mm256_add_epi32(s2, xx);
        s2 = _mm256_add_epi32(out2, xx);
        // sat16(rshift_round(res, 10)): ((res >> 9) + 1) >> 1, then the saturating pack.
        let r = _mm256_srai_epi32(_mm256_add_epi32(_mm256_srai_epi32(res, 9), one), 1);
        let g = _mm256_permutevar8x32_epi32(r, _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6));
        let p = _mm_packs_epi32(_mm256_castsi256_si128(g), _mm256_castsi256_si128(g));
        let w = _mm_cvtsi128_si64(p);
        (da.as_mut_ptr().add(2 * i) as *mut i32).write_unaligned(w as i32);
        if sb.is_some() {
            (db.as_mut_ptr().add(2 * i) as *mut i32).write_unaligned((w >> 32) as i32);
        }
    }
    for (v, o) in [(s0, 0usize), (s1, 1), (s2, 2)] {
        let mut t = [0i64; 4];
        _mm256_storeu_si256(t.as_mut_ptr() as *mut __m256i, v);
        sa[o] = t[0] as i32;
        sa[o + 3] = t[1] as i32;
        if let Some(b) = sb.as_deref_mut() {
            b[o] = t[2] as i32;
            b[o + 3] = t[3] as i32;
        }
    }
}

/// `up2_block_avx2` in NEON: the same four lanes `[a even, a odd, b even, b odd]` as one
/// `int32x4_t` per allpass state. `(y * c) >> 16` is `SMULL` (signed 32 x 32 -> 64) and `SHRN #16`
/// (arithmetic shift, keep the low half: bits 16..47); all additions wrap in 32 bits. Without `b`
/// the second pair of lanes repeats the first one's work and `xb`/`db` are ignored.
/// Integer-exact.
#[cfg(target_arch = "aarch64")]
fn up2_block_neon(
    sa: &mut [i32; 6],
    mut sb: Option<&mut [i32; 6]>,
    xa: &[i16],
    xb: &[i16],
    da: &mut [i16],
    db: &mut [i16],
) {
    use std::arch::aarch64::*;
    let n = xa.len();
    assert!(da.len() >= 2 * n);
    if sb.is_some() {
        assert!(xb.len() >= n && db.len() >= 2 * n);
    }
    let b: [i32; 6] = match &sb {
        Some(b) => **b,
        None => *sa,
    };
    const C0: [i32; 3] = [1746, 14986, 39083 - 65536];
    const C1: [i32; 3] = [6854, 25769, 55542 - 65536];
    // SAFETY: NEON is baseline. Every store writes 4 bytes at `2 * i` with `i < n` and the
    // asserts above bound `da`/`db` by `2 * n`.
    unsafe {
        let lane = |e: i32, o: i32, e2: i32, o2: i32| vld1q_s32([e, o, e2, o2].as_ptr());
        let mut s0 = lane(sa[0], sa[3], b[0], b[3]);
        let mut s1 = lane(sa[1], sa[4], b[1], b[4]);
        let mut s2 = lane(sa[2], sa[5], b[2], b[5]);
        let k0 = lane(C0[0], C1[0], C0[0], C1[0]);
        let k1 = lane(C0[1], C1[1], C0[1], C1[1]);
        let k2 = lane(C0[2], C1[2], C0[2], C1[2]);
        let mulwb = |y: int32x4_t, k: int32x4_t| {
            vcombine_s32(
                vshrn_n_s64::<16>(vmull_s32(vget_low_s32(y), vget_low_s32(k))),
                vshrn_n_s64::<16>(vmull_high_s32(y, k)),
            )
        };
        let one = vdupq_n_s32(1);
        for i in 0..n {
            let ia = (*xa.get_unchecked(i) as i32) << 10;
            let ib = if sb.is_some() { (*xb.get_unchecked(i) as i32) << 10 } else { ia };
            let inp = lane(ia, ia, ib, ib);
            let y = vsubq_s32(inp, s0);
            let xx = mulwb(y, k0);
            let out1 = vaddq_s32(s0, xx);
            s0 = vaddq_s32(inp, xx);
            let y = vsubq_s32(out1, s1);
            let xx = mulwb(y, k1);
            let out2 = vaddq_s32(s1, xx);
            s1 = vaddq_s32(out1, xx);
            let y = vsubq_s32(out2, s2);
            let xx = vaddq_s32(y, mulwb(y, k2)); // smlawb(y, y, C)
            let res = vaddq_s32(s2, xx);
            s2 = vaddq_s32(out2, xx);
            // sat16(rshift_round(res, 10)): ((res >> 9) + 1) >> 1, then the saturating narrow.
            let r = vshrq_n_s32::<1>(vaddq_s32(vshrq_n_s32::<9>(res), one));
            let w = vreinterpret_u32_s16(vqmovn_s32(r));
            (da.as_mut_ptr().add(2 * i) as *mut u32).write_unaligned(vget_lane_u32::<0>(w));
            if sb.is_some() {
                (db.as_mut_ptr().add(2 * i) as *mut u32).write_unaligned(vget_lane_u32::<1>(w));
            }
        }
        let mut t = [[0i32; 4]; 3];
        for (v, o) in [(s0, 0usize), (s1, 1), (s2, 2)] {
            vst1q_s32(t[o].as_mut_ptr(), v);
            sa[o] = t[o][0];
            sa[o + 3] = t[o][1];
            if let Some(b) = sb.as_deref_mut() {
                b[o] = t[o][2];
                b[o + 3] = t[o][3];
            }
        }
    }
}

/// Runs the SIMD `up2` kernel of this CPU (AVX2 or NEON) and returns true, or returns false
/// without touching anything when there is none (the caller then runs `up2_step`).
#[allow(unused_variables)]
fn up2_block_simd(
    sa: &mut [i32; 6],
    sb: Option<&mut [i32; 6]>,
    xa: &[i16],
    xb: &[i16],
    da: &mut [i16],
    db: &mut [i16],
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if crate::arch::cpu::avx2() {
        // SAFETY: AVX2 was just detected.
        unsafe { up2_block_avx2(sa, sb, xa, xb, da, db) };
        return true;
    }
    #[cfg(target_arch = "aarch64")]
    if crate::arch::cpu::neon() {
        up2_block_neon(sa, sb, xa, xb, da, db);
        return true;
    }
    false
}

impl Resampler {
    pub(crate) fn new(fs_in_hz: i32, fs_out_hz: i32) -> Self {
        // delay_matrix_dec[in][48 kHz]: 8 -> 0, 12 -> 4, 16 -> 7
        let input_delay = match fs_in_hz {
            8000 => 0,
            12000 => 4,
            _ => 7,
        };
        let up2x = 1;
        let mut inv = ((fs_in_hz << (14 + up2x)) / fs_out_hz) << 2;
        while smulww(inv, fs_out_hz) < (fs_in_hz << up2x) {
            inv += 1;
        }
        let mut coefs = [[0i16; 8]; 12];
        for (t, c) in coefs.iter_mut().enumerate() {
            let f0 = &RESAMPLER_FRAC_FIR_12[4 * t..4 * t + 4];
            let f1 = &RESAMPLER_FRAC_FIR_12[4 * (11 - t)..4 * (11 - t) + 4];
            *c = [f0[0], f0[1], f0[2], f0[3], f1[3], f1[2], f1[1], f1[0]];
        }
        Resampler {
            coefs,
            buf: [0; 2 * 160 + RESAMPLER_ORDER_FIR_12],
            s_iir: [0; 6],
            s_fir: [0; RESAMPLER_ORDER_FIR_12],
            delay_buf: [0; 96],
            batch_size: (fs_in_hz / 1000 * 10) as usize,
            inv_ratio_q16: inv,
            fs_in_khz: (fs_in_hz / 1000) as usize,
            fs_out_khz: (fs_out_hz / 1000) as usize,
            input_delay,
        }
    }

    /// One input sample of silk_resampler_private_up2_HQ.
    #[inline(always)]
    fn up2_step(s: &mut [i32; 6], x: i16) -> (i16, i16) {
        const C0: [i32; 3] = [1746, 14986, 39083 - 65536];
        const C1: [i32; 3] = [6854, 25769, 55542 - 65536];
        let in32 = (x as i32) << 10;

        let mut y = in32.wrapping_sub(s[0]);
        let mut xx = smulwb(y, C0[0]);
        let out1 = s[0].wrapping_add(xx);
        s[0] = in32.wrapping_add(xx);

        y = out1.wrapping_sub(s[1]);
        xx = smulwb(y, C0[1]);
        let out2 = s[1].wrapping_add(xx);
        s[1] = out1.wrapping_add(xx);

        y = out2.wrapping_sub(s[2]);
        xx = smlawb(y, y, C0[2]);
        let even = s[2].wrapping_add(xx);
        s[2] = out2.wrapping_add(xx);

        y = in32.wrapping_sub(s[3]);
        xx = smulwb(y, C1[0]);
        let out1 = s[3].wrapping_add(xx);
        s[3] = in32.wrapping_add(xx);

        y = out1.wrapping_sub(s[4]);
        xx = smulwb(y, C1[1]);
        let out2 = s[4].wrapping_add(xx);
        s[4] = out1.wrapping_add(xx);

        y = out2.wrapping_sub(s[5]);
        xx = smlawb(y, y, C1[2]);
        let odd = s[5].wrapping_add(xx);
        s[5] = out2.wrapping_add(xx);
        (sat16(rshift_round(even, 10)) as i16, sat16(rshift_round(odd, 10)) as i16)
    }

    /// Polyphase FIR over one batch of 2x-upsampled samples in `buf`
    /// (8 history samples first); returns the number of outputs.
    fn fir(coefs: &[[i16; 8]; 12], inv: i32, buf: &[i16], n_in: usize, out: &mut [i16]) -> usize {
        let max_index_q16 = (n_in as i32) << (16 + 1);
        let mut index_q16 = 0i32;
        let mut written = 0usize;
        #[cfg(target_arch = "x86_64")]
        if crate::arch::cpu::avx2() {
            // SAFETY: AVX2 checked; all buffer reads stay within `buf`.
            let (w, idx) = unsafe { fir_batch_avx2(buf, coefs, inv, max_index_q16, out) };
            written = w;
            index_q16 = idx;
        }
        #[cfg(target_arch = "aarch64")]
        if crate::arch::cpu::neon() {
            let (w, idx) = fir_batch_neon(buf, coefs, inv, max_index_q16, out);
            written = w;
            index_q16 = idx;
        }
        while index_q16 < max_index_q16 {
            let table_index = smulwb(index_q16 & 0xFFFF, 12) as usize;
            let b: &[i16; 8] = buf[(index_q16 >> 16) as usize..][..8].try_into().unwrap();
            let r = fir8(b, &coefs[table_index]);
            out[written] = sat16(rshift_round(r, 15)) as i16;
            written += 1;
            index_q16 = index_q16.wrapping_add(inv);
        }
        written
    }

    /// silk_resampler_private_IIR_FIR; returns the number of samples written.
    fn iir_fir(&mut self, out: &mut [i16], inp: &[i16]) -> usize {
        const F: usize = RESAMPLER_ORDER_FIR_12;
        let buf = &mut self.buf;
        buf[..F].copy_from_slice(&self.s_fir);
        let mut written = 0usize;
        let mut pos = 0usize;
        loop {
            let n_in = (inp.len() - pos).min(self.batch_size);
            let done = up2_block_simd(
                &mut self.s_iir,
                None,
                &inp[pos..pos + n_in],
                &[],
                &mut buf[F..F + 2 * n_in],
                &mut [],
            );
            if !done {
                for (k, &x) in inp[pos..pos + n_in].iter().enumerate() {
                    let (e, o) = Self::up2_step(&mut self.s_iir, x);
                    buf[F + 2 * k] = e;
                    buf[F + 2 * k + 1] = o;
                }
            }
            written += Self::fir(&self.coefs, self.inv_ratio_q16, &buf[..], n_in, &mut out[written..]);
            pos += n_in;
            buf.copy_within(n_in * 2..n_in * 2 + F, 0);
            if pos >= inp.len() {
                break;
            }
        }
        self.s_fir.copy_from_slice(&buf[..F]);
        written
    }

    /// `iir_fir` on two resamplers with identical settings (the two stereo
    /// channels), interleaving their serial IIR recurrences.
    fn iir_fir_pair(
        a: &mut Self,
        b: &mut Self,
        out_a: &mut [i16],
        out_b: &mut [i16],
        in_a: &[i16],
        in_b: &[i16],
    ) -> usize {
        const F: usize = RESAMPLER_ORDER_FIR_12;
        a.buf[..F].copy_from_slice(&a.s_fir);
        b.buf[..F].copy_from_slice(&b.s_fir);
        let mut written = 0usize;
        let mut pos = 0usize;
        loop {
            let n_in = (in_a.len() - pos).min(a.batch_size);
            let done = up2_block_simd(
                &mut a.s_iir,
                Some(&mut b.s_iir),
                &in_a[pos..pos + n_in],
                &in_b[pos..pos + n_in],
                &mut a.buf[F..F + 2 * n_in],
                &mut b.buf[F..F + 2 * n_in],
            );
            if !done {
                for k in 0..n_in {
                    let (e0, o0) = Self::up2_step(&mut a.s_iir, in_a[pos + k]);
                    let (e1, o1) = Self::up2_step(&mut b.s_iir, in_b[pos + k]);
                    a.buf[F + 2 * k] = e0;
                    a.buf[F + 2 * k + 1] = o0;
                    b.buf[F + 2 * k] = e1;
                    b.buf[F + 2 * k + 1] = o1;
                }
            }
            let w = Self::fir(&a.coefs, a.inv_ratio_q16, &a.buf[..], n_in, &mut out_a[written..]);
            Self::fir(&b.coefs, b.inv_ratio_q16, &b.buf[..], n_in, &mut out_b[written..]);
            written += w;
            pos += n_in;
            a.buf.copy_within(n_in * 2..n_in * 2 + F, 0);
            b.buf.copy_within(n_in * 2..n_in * 2 + F, 0);
            if pos >= in_a.len() {
                break;
            }
        }
        a.s_fir.copy_from_slice(&a.buf[..F]);
        b.s_fir.copy_from_slice(&b.buf[..F]);
        written
    }

    /// silk_resampler: `inp` has `len` samples; returns output sample count.
    pub(crate) fn process(&mut self, out: &mut [i16], inp: &[i16]) -> usize {
        let n_samples = self.fs_in_khz - self.input_delay;
        let d = self.input_delay;
        self.delay_buf[d..d + n_samples].copy_from_slice(&inp[..n_samples]);
        let db = self.delay_buf;
        let n0 = self.iir_fir(out, &db[..self.fs_in_khz]);
        let n1 = self.iir_fir(&mut out[self.fs_out_khz..], &inp[n_samples..inp.len() - d]);
        debug_assert_eq!(n0, self.fs_out_khz);
        self.delay_buf[..d].copy_from_slice(&inp[inp.len() - d..]);
        n0 + n1
    }

    /// `process` for both stereo channels at once (same rates).
    pub(crate) fn process_pair(
        a: &mut Self,
        b: &mut Self,
        out_a: &mut [i16],
        out_b: &mut [i16],
        in_a: &[i16],
        in_b: &[i16],
    ) -> usize {
        let n_samples = a.fs_in_khz - a.input_delay;
        let d = a.input_delay;
        a.delay_buf[d..d + n_samples].copy_from_slice(&in_a[..n_samples]);
        b.delay_buf[d..d + n_samples].copy_from_slice(&in_b[..n_samples]);
        let (da, db) = (a.delay_buf, b.delay_buf);
        let k = a.fs_in_khz;
        let n0 = Self::iir_fir_pair(a, b, out_a, out_b, &da[..k], &db[..k]);
        let fo = a.fs_out_khz;
        let n1 = Self::iir_fir_pair(
            a,
            b,
            &mut out_a[fo..],
            &mut out_b[fo..],
            &in_a[n_samples..in_a.len() - d],
            &in_b[n_samples..in_b.len() - d],
        );
        a.delay_buf[..d].copy_from_slice(&in_a[in_a.len() - d..]);
        b.delay_buf[..d].copy_from_slice(&in_b[in_b.len() - d..]);
        n0 + n1
    }
}


#[cfg(all(test, any(target_arch = "x86_64", target_arch = "aarch64")))]
mod up2_tests {
    use super::*;

    fn rng(s: &mut u64) -> u32 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        (*s >> 16) as u32
    }

    /// The SIMD kernel (`up2_block_avx2` or `up2_block_neon`) against `up2_step`, mono and stereo, from random and extreme states, on
    /// random, full-scale and silent input, over several blocks (the state carries over).
    #[test]
    fn up2_block_matches_scalar() {
        if !up2_block_simd(&mut [0; 6], None, &[], &[], &mut [], &mut []) {
            return; // no SIMD kernel on this CPU (or OXOPUS_NO_SIMD)
        }
        let mut s = 0x5851_f42d_4c95_7f2du64;
        for case in 0..300 {
            let n = 1 + (rng(&mut s) % 330) as usize;
            let mut st_a = [0i32; 6];
            let mut st_b = [0i32; 6];
            for v in st_a.iter_mut().chain(st_b.iter_mut()) {
                *v = match case % 3 {
                    0 => 0,
                    1 => (rng(&mut s) as i32) >> 8,
                    _ => rng(&mut s) as i32, // anything, wrapping included
                };
            }
            let gen = |s: &mut u64| -> Vec<i16> {
                (0..n)
                    .map(|_| match case % 4 {
                        0 => 0,
                        1 => {
                            if rng(s) & 1 == 0 {
                                i16::MAX
                            } else {
                                i16::MIN
                            }
                        }
                        _ => rng(s) as i16,
                    })
                    .collect()
            };
            let (xa, xb) = (gen(&mut s), gen(&mut s));
            // Scalar reference, two blocks in a row.
            let (mut ra, mut rb) = (st_a, st_b);
            let (mut wa, mut wb) = (vec![0i16; 2 * n], vec![0i16; 2 * n]);
            for k in 0..n {
                let (e, o) = Resampler::up2_step(&mut ra, xa[k]);
                wa[2 * k] = e;
                wa[2 * k + 1] = o;
                let (e, o) = Resampler::up2_step(&mut rb, xb[k]);
                wb[2 * k] = e;
                wb[2 * k + 1] = o;
            }
            // Stereo.
            let (mut va, mut vb) = (st_a, st_b);
            let (mut ga, mut gb) = (vec![0i16; 2 * n], vec![0i16; 2 * n]);
            assert!(up2_block_simd(&mut va, Some(&mut vb), &xa, &xb, &mut ga, &mut gb));
            assert_eq!((&ga, &gb, va, vb), (&wa, &wb, ra, rb), "stereo case {case} n {n}");
            // Mono (channel a only).
            let mut ma = st_a;
            let mut ha = vec![0i16; 2 * n];
            assert!(up2_block_simd(&mut ma, None, &xa, &[], &mut ha, &mut []));
            assert_eq!((&ha, ma), (&wa, ra), "mono case {case} n {n}");
        }
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod fir_neon_tests {
    use super::*;
    use crate::silk::fixed::smulbb;

    /// `fir_batch_neon` equals the scalar polyphase loop for every resampler rate pair.
    #[test]
    fn fir_batch_matches_scalar() {
        let mut seed = 0x9E3779B97F4A7C15u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = (seed >> 33) as i32;
            match seed & 3 {
                0 => v as i16,
                1 => (v >> 4) as i16,
                2 => [i16::MIN, i16::MAX, -1, 0][(v & 3) as usize],
                _ => (v >> 9) as i16,
            }
        };
        for fs in [8000, 12000, 16000] {
            let r = Resampler::new(fs, 48000);
            for n_in in [1usize, 5, 40, 80, 160] {
                let buf: Vec<i16> = (0..2 * n_in + RESAMPLER_ORDER_FIR_12).map(|_| rnd()).collect();
                let max_index_q16 = (n_in as i32) << 17;
                let mut want = vec![0i16; 8 * n_in + 16];
                let mut index = 0i32;
                let mut w = 0;
                while index < max_index_q16 {
                    let t = smulwb(index & 0xFFFF, 12) as usize;
                    let b: &[i16; 8] = buf[(index >> 16) as usize..][..8].try_into().unwrap();
                    let mut acc = 0i32;
                    for k in 0..8 {
                        acc = acc.wrapping_add(smulbb(b[k] as i32, r.coefs[t][k] as i32));
                    }
                    want[w] = sat16(rshift_round(acc, 15)) as i16;
                    w += 1;
                    index = index.wrapping_add(r.inv_ratio_q16);
                }
                let mut got = vec![0i16; 8 * n_in + 16];
                let n = Resampler::fir(&r.coefs, r.inv_ratio_q16, &buf, n_in, &mut got);
                assert_eq!(n, w, "fs {fs} n_in {n_in}");
                assert_eq!(got[..n], want[..n], "fs {fs} n_in {n_in}");
            }
        }
    }
}
