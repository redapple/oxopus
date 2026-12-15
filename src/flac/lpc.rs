//! Wide (`i64`) LPC restoration for the `i32` fast path: used when the products can overflow 32
//! bits (libFLAC's `bps + precision + ilog2(order) > 32`, e.g. 16-bit audio with 15-bit
//! coefficients and an order above 8). The AVX2 version gives the same samples as the scalar
//! one; FLAC is lossless, so there is no tolerance to speak of.

/// `data[i] = resid[i - order] + ((sum_k qrev[k] * data[i - order + k]) >> shift)` for
/// `i` in `order..data.len()`, the sum in 64 bits. `qrev` holds the coefficients reversed so the
/// dot product runs forward over the history.
pub(super) fn restore_wide(data: &mut [i32], resid: &[i32], qrev: &[i32], shift: u32) {
    #[cfg(target_arch = "x86_64")]
    if (1..=32).contains(&qrev.len()) && crate::cpu::avx2() {
        // SAFETY: AVX2 was just detected at run time.
        unsafe { restore_wide_avx2(data, resid, qrev, shift) };
        return;
    }
    restore_wide_scalar(data, resid, qrev, shift, qrev.len());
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

/// The dot product is four `vpmuldq` pairs per 8 taps (even and odd lanes) into 64-bit lanes.
/// The coefficients are padded with zeros in front to a multiple of 8, so a window of
/// `p = order.next_multiple_of(8)` samples is a whole number of vectors. The newest 8 samples
/// live in a register (shifted in as each sample is produced) instead of being reloaded: a load
/// that overlaps a store from the last few iterations would stall on store forwarding.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn restore_wide_avx2(data: &mut [i32], resid: &[i32], qrev: &[i32], shift: u32) {
    use std::arch::x86_64::*;
    let order = qrev.len();
    let p = order.next_multiple_of(8);
    let chunks = p / 8;
    // Until a whole window of history exists.
    let warm = p.min(data.len());
    restore_wide_scalar(&mut data[..warm], resid, qrev, shift, order.min(warm));
    if data.len() <= p {
        return;
    }
    assert!(resid.len() >= data.len() - order);
    let mut cpad = [0i32; 32];
    cpad[p - order..p].copy_from_slice(qrev);
    let mut ce = [_mm256_setzero_si256(); 4];
    let mut co = [_mm256_setzero_si256(); 4];
    for k in 0..chunks {
        let c = _mm256_loadu_si256(cpad.as_ptr().add(8 * k) as *const __m256i);
        ce[k] = c;
        co[k] = _mm256_srli_epi64(c, 32);
    }
    let last = chunks - 1;
    let ptr = data.as_mut_ptr();
    let len = data.len();
    let rot = _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 0);
    // The newest chunk: data[i - 8..i].
    let mut h = _mm256_loadu_si256(ptr.add(p - 8) as *const __m256i);
    let dot = |c_even: __m256i, c_odd: __m256i, x: __m256i| {
        _mm256_add_epi64(_mm256_mul_epi32(c_even, x), _mm256_mul_epi32(c_odd, _mm256_srli_epi64(x, 32)))
    };
    for i in p..len {
        // The older chunks come from memory: stored at least 8 samples ago.
        let mut acc = _mm256_setzero_si256();
        for k in 0..last {
            let x = _mm256_loadu_si256(ptr.add(i - p + 8 * k) as *const __m256i);
            acc = _mm256_add_epi64(acc, dot(ce[k], co[k], x));
        }
        acc = _mm256_add_epi64(acc, dot(ce[last], co[last], h));
        let t = _mm_add_epi64(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        let sum = _mm_cvtsi128_si64(_mm_add_epi64(t, _mm_unpackhi_epi64(t, t)));
        let v = (*resid.get_unchecked(i - order) as i64 + (sum >> shift)) as i32;
        *ptr.add(i) = v;
        h = _mm256_blend_epi32(_mm256_permutevar8x32_epi32(h, rot), _mm256_set1_epi32(v), 0x80);
    }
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
    fn avx2_matches_scalar() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        for order in 1..=32usize {
            for &n in &[order, order + 1, 7, 8, 9, 16, 17, 33, 100, 1000, 4096] {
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
