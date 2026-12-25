//! LPC restoration for the `i32` fast path, narrow (`i32` sums, `restore_narrow`) and wide
//! (`i64` sums, `restore_wide`, used when the products can overflow 32 bits: libFLAC's
//! `bps + precision + ilog2(order) > 32`, e.g. 16-bit audio with 15-bit coefficients and an order
//! above 4). The AVX2 versions give the same samples as the scalar ones; FLAC is lossless, so
//! there is no tolerance to speak of.

/// `data[i] = resid[i - order] + ((sum_k qrev[k] * data[i - order + k]) >> shift)` for
/// `i` in `order..data.len()`, the sum in 64 bits. `qrev` holds the coefficients reversed so the
/// dot product runs forward over the history.
pub(super) fn restore_wide(data: &mut [i32], resid: &[i32], qrev: &[i32], shift: u32) {
    #[cfg(target_arch = "x86_64")]
    if (1..=32).contains(&qrev.len()) && crate::arch::cpu::avx2() {
        // SAFETY: AVX2 was just detected at run time.
        unsafe { restore_wide_avx2(data, resid, qrev, shift) };
        return;
    }
    restore_wide_scalar(data, resid, qrev, shift, qrev.len());
}

/// `data[i] = resid[i - order] + ((sum_k qrev[k] * data[i - order + k]) >> shift)` with the sum
/// wrapping in 32 bits (`shift` < 32), for `i` in `order..data.len()`.
pub(super) fn restore_narrow(data: &mut [i32], resid: &[i32], qrev: &[i32], shift: u32) {
    #[cfg(target_arch = "x86_64")]
    if (1..=32).contains(&qrev.len()) && crate::arch::cpu::avx2() {
        // SAFETY: AVX2 was just detected at run time.
        unsafe { restore_narrow_avx2(data, resid, qrev, shift) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if (1..=32).contains(&qrev.len()) && crate::arch::cpu::neon() {
        // SAFETY: NEON is part of the aarch64 baseline.
        unsafe { restore_narrow_neon(data, resid, qrev, shift) };
        return;
    }
    restore_narrow_scalar(data, resid, qrev, shift, qrev.len());
}

fn restore_narrow_scalar(data: &mut [i32], resid: &[i32], qrev: &[i32], shift: u32, from: usize) {
    let order = qrev.len();
    for i in from..data.len() {
        let (hist, rest) = data.split_at_mut(i);
        let mut sum = 0i32;
        for (&c, &x) in qrev.iter().zip(&hist[i - order..]) {
            sum = sum.wrapping_add(c.wrapping_mul(x));
        }
        rest[0] = resid[i - order].wrapping_add(sum >> shift);
    }
}

/// Same scheme as [`restore_wide_avx2`] with 32-bit lanes (`vpmulld` keeps the low 32 bits of
/// each product, which is what `wrapping_mul` is).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn restore_narrow_avx2(data: &mut [i32], resid: &[i32], qrev: &[i32], shift: u32) {
    use std::arch::x86_64::*;
    let order = qrev.len();
    let len = data.len();
    let i0 = order.max(8);
    let warm = i0.min(len);
    restore_narrow_scalar(&mut data[..warm], resid, qrev, shift, order.min(warm));
    if len < i0 + 4 {
        restore_narrow_scalar(data, resid, qrev, shift, warm);
        return;
    }
    assert!(resid.len() >= len - order);
    let mut cl = [0i32; 33];
    for l in 1..=order {
        cl[l] = qrev[order - l];
    }
    let mut cv = [_mm_setzero_si128(); 33];
    for l in 4..=order {
        cv[l] = _mm_set1_epi32(cl[l]);
    }
    let (c1, c2, c3) = (cl[1], cl[2], cl[3]);
    let ptr = data.as_mut_ptr();
    let mut i = i0;
    let mut h1 = _mm_loadu_si128(ptr.add(i - 4) as *const __m128i);
    let mut h2 = _mm_loadu_si128(ptr.add(i - 8) as *const __m128i);
    let (mut a1, mut a2, mut a3) = (*ptr.add(i - 1), *ptr.add(i - 2), *ptr.add(i - 3));
    let mut part = [0i32; 4];
    while i + 4 <= len {
        let mut acc = _mm_setzero_si128();
        if order >= 4 {
            acc = _mm_mullo_epi32(cv[4], h1);
        }
        if order >= 5 {
            acc = _mm_add_epi32(acc, _mm_mullo_epi32(cv[5], _mm_alignr_epi8(h1, h2, 12)));
        }
        if order >= 6 {
            acc = _mm_add_epi32(acc, _mm_mullo_epi32(cv[6], _mm_alignr_epi8(h1, h2, 8)));
        }
        if order >= 7 {
            acc = _mm_add_epi32(acc, _mm_mullo_epi32(cv[7], _mm_alignr_epi8(h1, h2, 4)));
        }
        if order >= 8 {
            acc = _mm_add_epi32(acc, _mm_mullo_epi32(cv[8], h2));
        }
        for l in 9..=order {
            let x = _mm_loadu_si128(ptr.add(i - l) as *const __m128i);
            acc = _mm_add_epi32(acc, _mm_mullo_epi32(cv[l], x));
        }
        _mm_storeu_si128(part.as_mut_ptr() as *mut __m128i, acc);
        let mut v = [0i32; 4];
        for j in 0..4 {
            let sum = part[j]
                .wrapping_add(c1.wrapping_mul(a1))
                .wrapping_add(c2.wrapping_mul(a2))
                .wrapping_add(c3.wrapping_mul(a3));
            let x = (*resid.get_unchecked(i + j - order)).wrapping_add(sum >> shift);
            v[j] = x;
            a3 = a2;
            a2 = a1;
            a1 = x;
        }
        h2 = h1;
        h1 = _mm_setr_epi32(v[0], v[1], v[2], v[3]);
        _mm_storeu_si128(ptr.add(i) as *mut __m128i, h1);
        i += 4;
    }
    restore_narrow_scalar(data, resid, qrev, shift, i);
}

/// [`restore_narrow_avx2`] on NEON: the same blocks of 4, the lags of 5..=7 taken with `vext`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn restore_narrow_neon(data: &mut [i32], resid: &[i32], qrev: &[i32], shift: u32) {
    use std::arch::aarch64::*;
    let order = qrev.len();
    let len = data.len();
    let i0 = order.max(8);
    let warm = i0.min(len);
    restore_narrow_scalar(&mut data[..warm], resid, qrev, shift, order.min(warm));
    if len < i0 + 4 {
        restore_narrow_scalar(data, resid, qrev, shift, warm);
        return;
    }
    assert!(resid.len() >= len - order);
    let mut cl = [0i32; 33];
    for l in 1..=order {
        cl[l] = qrev[order - l];
    }
    let mut cv = [vdupq_n_s32(0); 33];
    for l in 4..=order {
        cv[l] = vdupq_n_s32(cl[l]);
    }
    let (c1, c2, c3) = (cl[1], cl[2], cl[3]);
    let ptr = data.as_mut_ptr();
    let mut i = i0;
    let mut h1 = vld1q_s32(ptr.add(i - 4));
    let mut h2 = vld1q_s32(ptr.add(i - 8));
    let (mut a1, mut a2, mut a3) = (*ptr.add(i - 1), *ptr.add(i - 2), *ptr.add(i - 3));
    let mut part = [0i32; 4];
    while i + 4 <= len {
        let mut acc = vdupq_n_s32(0);
        if order >= 4 {
            acc = vmulq_s32(cv[4], h1);
        }
        if order >= 5 {
            acc = vmlaq_s32(acc, cv[5], vextq_s32::<3>(h2, h1));
        }
        if order >= 6 {
            acc = vmlaq_s32(acc, cv[6], vextq_s32::<2>(h2, h1));
        }
        if order >= 7 {
            acc = vmlaq_s32(acc, cv[7], vextq_s32::<1>(h2, h1));
        }
        if order >= 8 {
            acc = vmlaq_s32(acc, cv[8], h2);
        }
        for l in 9..=order {
            acc = vmlaq_s32(acc, cv[l], vld1q_s32(ptr.add(i - l)));
        }
        vst1q_s32(part.as_mut_ptr(), acc);
        let mut v = [0i32; 4];
        for j in 0..4 {
            let sum = part[j]
                .wrapping_add(c1.wrapping_mul(a1))
                .wrapping_add(c2.wrapping_mul(a2))
                .wrapping_add(c3.wrapping_mul(a3));
            let x = (*resid.get_unchecked(i + j - order)).wrapping_add(sum >> shift);
            v[j] = x;
            a3 = a2;
            a2 = a1;
            a1 = x;
        }
        h2 = h1;
        h1 = vld1q_s32(v.as_ptr());
        vst1q_s32(ptr.add(i), h1);
        i += 4;
    }
    restore_narrow_scalar(data, resid, qrev, shift, i);
}

/// Scalar loop, from sample `from` (>= `qrev.len()`) on.
fn restore_wide_scalar(data: &mut [i32], resid: &[i32], qrev: &[i32], shift: u32, from: usize) {
    let order = qrev.len();
    for i in from..data.len() {
        let (hist, rest) = data.split_at_mut(i);
        let mut sum = 0i64;
        for (&c, &x) in qrev.iter().zip(&hist[i - order..]) {
            sum += c as i64 * x as i64;
        }
        rest[0] = (resid[i - order] as i64 + (sum >> shift)) as i32;
    }
}

/// Vectorised across samples, not across taps. A sample only needs the samples of the same block
/// of 4 for its lags 1..=3; every tap of lag >= 4 reads earlier blocks, so one 4-lane `vpmuldq`
/// per tap serves the whole block and only the (at most) three short-lag taps stay serial. The
/// recurrence is then a few multiply-adds per sample whatever the order, instead of the whole
/// dot product. The previous two blocks live in registers (lags 4..=8 are shuffles of them): a
/// load that overlaps stores of the last few samples would stall on store forwarding.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn restore_wide_avx2(data: &mut [i32], resid: &[i32], qrev: &[i32], shift: u32) {
    use std::arch::x86_64::*;
    let order = qrev.len();
    let len = data.len();
    // First sample with two whole blocks of history behind it.
    let i0 = order.max(8);
    let warm = i0.min(len);
    restore_wide_scalar(&mut data[..warm], resid, qrev, shift, order.min(warm));
    if len < i0 + 4 {
        restore_wide_scalar(data, resid, qrev, shift, warm);
        return;
    }
    assert!(resid.len() >= len - order);
    // cl[l] multiplies the sample l back; zero beyond the order.
    let mut cl = [0i32; 33];
    for l in 1..=order {
        cl[l] = qrev[order - l];
    }
    let mut cv = [_mm256_setzero_si256(); 33];
    for l in 4..=order {
        cv[l] = _mm256_set1_epi32(cl[l]);
    }
    let (c1, c2, c3) = (cl[1] as i64, cl[2] as i64, cl[3] as i64);
    let ptr = data.as_mut_ptr();
    let mul = |c: __m256i, x: __m128i| _mm256_mul_epi32(c, _mm256_cvtepi32_epi64(x));
    let mut i = i0;
    let mut h1 = _mm_loadu_si128(ptr.add(i - 4) as *const __m128i); // data[i-4..i]
    let mut h2 = _mm_loadu_si128(ptr.add(i - 8) as *const __m128i); // data[i-8..i-4]
    let (mut a1, mut a2, mut a3) = (*ptr.add(i - 1) as i64, *ptr.add(i - 2) as i64, *ptr.add(i - 3) as i64);
    let mut part = [0i64; 4];
    while i + 4 <= len {
        let mut acc = _mm256_setzero_si256();
        if order >= 4 {
            acc = mul(cv[4], h1);
        }
        if order >= 5 {
            acc = _mm256_add_epi64(acc, mul(cv[5], _mm_alignr_epi8(h1, h2, 12)));
        }
        if order >= 6 {
            acc = _mm256_add_epi64(acc, mul(cv[6], _mm_alignr_epi8(h1, h2, 8)));
        }
        if order >= 7 {
            acc = _mm256_add_epi64(acc, mul(cv[7], _mm_alignr_epi8(h1, h2, 4)));
        }
        if order >= 8 {
            acc = _mm256_add_epi64(acc, mul(cv[8], h2));
        }
        for l in 9..=order {
            let x = _mm_loadu_si128(ptr.add(i - l) as *const __m128i);
            acc = _mm256_add_epi64(acc, mul(cv[l], x));
        }
        _mm256_storeu_si256(part.as_mut_ptr() as *mut __m256i, acc);
        let mut v = [0i32; 4];
        for j in 0..4 {
            let sum = part[j] + c1 * a1 + c2 * a2 + c3 * a3;
            let x = (*resid.get_unchecked(i + j - order) as i64 + (sum >> shift)) as i32;
            v[j] = x;
            a3 = a2;
            a2 = a1;
            a1 = x as i64;
        }
        h2 = h1;
        h1 = _mm_setr_epi32(v[0], v[1], v[2], v[3]);
        _mm_storeu_si128(ptr.add(i) as *mut __m128i, h1);
        i += 4;
    }
    restore_wide_scalar(data, resid, qrev, shift, i);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(s: &mut u64) -> u32 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        (*s >> 16) as u32
    }

    #[test]
    fn narrow_simd_matches_scalar() {
        let mut s = 0x2545_f491_4f6c_dd1du64;
        for order in 1..=32usize {
            for &n in &[order, order + 1, 7, 8, 9, 12, 13, 14, 15, 16, 17, 33, 100, 1000, 4096] {
                if n < order {
                    continue;
                }
                // Samples and coefficients whose products stay narrow, and wild ones that wrap.
                for &(sample_bits, coef_bits) in &[(16u32, 10u32), (12, 12), (32, 15), (32, 32)] {
                    let mut data = vec![0i32; n];
                    for d in &mut data[..order] {
                        *d = (rng(&mut s) as i32) >> (32 - sample_bits);
                    }
                    let resid: Vec<i32> = (0..n - order).map(|_| (rng(&mut s) as i32) >> 12).collect();
                    let q: Vec<i32> = (0..order).map(|_| (rng(&mut s) as i32) >> (32 - coef_bits)).collect();
                    let shift = rng(&mut s) % 32;
                    let mut a = data.clone();
                    let mut b = data;
                    restore_narrow_scalar(&mut a, &resid, &q, shift, order);
                    restore_narrow(&mut b, &resid, &q, shift);
                    assert_eq!(a, b, "order {order} n {n} bits {sample_bits}/{coef_bits} shift {shift}");
                }
            }
        }
    }

    #[test]
    fn avx2_matches_scalar() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        for order in 1..=32usize {
            for &n in &[order, order + 1, 7, 8, 9, 12, 13, 14, 15, 16, 17, 33, 100, 1000, 4096] {
                if n < order {
                    continue;
                }
                for &(sample_bits, coef_bits) in &[(17u32, 15u32), (25, 15), (25, 8), (32, 15)] {
                    let mut data = vec![0i32; n];
                    for d in &mut data[..order] {
                        *d = (rng(&mut s) as i32) >> (32 - sample_bits);
                    }
                    let resid: Vec<i32> = (0..n - order).map(|_| (rng(&mut s) as i32) >> 16).collect();
                    let q: Vec<i32> = (0..order).map(|_| (rng(&mut s) as i32) >> (32 - coef_bits)).collect();
                    let shift = rng(&mut s) % 16;
                    let mut a = data.clone();
                    let mut b = data;
                    restore_wide_scalar(&mut a, &resid, &q, shift, order);
                    restore_wide(&mut b, &resid, &q, shift);
                    assert_eq!(a, b, "order {order} n {n} bits {sample_bits}/{coef_bits} shift {shift}");
                }
            }
        }
    }
}
