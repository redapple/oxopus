//! Noise-shaping analysis (`float/noise_shape_analysis_FLP.c`,
//! `float/warped_autocorrelation_FLP.c`) and `control_SNR.c`.

use super::flp;
use super::state::{EncCtrl, EncState, MAX_SHAPE_LPC_ORDER};
use crate::silk::define::TYPE_VOICED;

const TARGET_RATE_NB_21: [u8; 107] = [
    0, 15, 39, 52, 61, 68, 74, 79, 84, 88, 92, 95, 99, 102, 105, 108, 111, 114, 117, 119, 122, 124, 126, 129, 131, 133,
    135, 137, 139, 142, 143, 145, 147, 149, 151, 153, 155, 157, 158, 160, 162, 163, 165, 167, 168, 170, 171, 173, 174,
    176, 177, 179, 180, 182, 183, 185, 186, 187, 189, 190, 192, 193, 194, 196, 197, 199, 200, 201, 203, 204, 205, 207,
    208, 209, 211, 212, 213, 215, 216, 217, 219, 220, 221, 223, 224, 225, 227, 228, 230, 231, 232, 234, 235, 236, 238,
    239, 241, 242, 243, 245, 246, 248, 249, 250, 252, 253, 255,
];
const TARGET_RATE_MB_21: [u8; 155] = [
    0, 0, 28, 43, 52, 59, 65, 70, 74, 78, 81, 85, 87, 90, 93, 95, 98, 100, 102, 105, 107, 109, 111, 113, 115, 116, 118,
    120, 122, 123, 125, 127, 128, 130, 131, 133, 134, 136, 137, 138, 140, 141, 143, 144, 145, 147, 148, 149, 151, 152,
    153, 154, 156, 157, 158, 159, 160, 162, 163, 164, 165, 166, 167, 168, 169, 171, 172, 173, 174, 175, 176, 177, 178,
    179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200,
    201, 202, 203, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 214, 215, 216, 217, 218, 219, 220, 221,
    222, 223, 224, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 236, 237, 238, 239, 240, 241, 242,
    243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255,
];
const TARGET_RATE_WB_21: [u8; 191] = [
    0, 0, 0, 8, 29, 41, 49, 56, 62, 66, 70, 74, 77, 80, 83, 86, 88, 91, 93, 95, 97, 99, 101, 103, 105, 107, 108, 110,
    112, 113, 115, 116, 118, 119, 121, 122, 123, 125, 126, 127, 129, 130, 131, 132, 134, 135, 136, 137, 138, 140, 141,
    142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 156, 157, 158, 159, 159, 160, 161, 162, 163, 164,
    165, 166, 167, 168, 169, 170, 171, 171, 172, 173, 174, 175, 176, 177, 177, 178, 179, 180, 181, 181, 182, 183, 184,
    185, 185, 186, 187, 188, 189, 189, 190, 191, 192, 192, 193, 194, 195, 195, 196, 197, 198, 198, 199, 200, 200, 201,
    202, 203, 203, 204, 205, 206, 206, 207, 208, 209, 209, 210, 211, 211, 212, 213, 214, 214, 215, 216, 216, 217, 218,
    219, 219, 220, 221, 221, 222, 223, 224, 224, 225, 226, 226, 227, 228, 229, 229, 230, 231, 232, 232, 233, 234, 234,
    235, 236, 237, 237, 238, 239, 240, 240, 241, 242, 243, 243, 244, 245, 246, 246, 247, 248, 249, 249, 250, 251, 252,
    253, 255,
];

/// `silk_control_SNR`.
pub(crate) fn control_snr(st: &mut EncState, mut target_rate_bps: i32) {
    st.target_rate_bps = target_rate_bps;
    if st.nb_subfr == 2 {
        target_rate_bps -= 2000 + st.fs_khz as i32 / 16;
    }
    let tab: &[u8] = match st.fs_khz {
        8 => &TARGET_RATE_NB_21,
        12 => &TARGET_RATE_MB_21,
        _ => &TARGET_RATE_WB_21,
    };
    let id = ((target_rate_bps + 200) / 400 - 10).min(tab.len() as i32 - 1);
    st.snr_db_q7 = if id <= 0 { 0 } else { tab[id as usize] as i32 * 21 };
}

const BG_SNR_DECR_DB: f32 = 2.0;
const HARM_SNR_INCR_DB: f32 = 2.0;
const ENERGY_VARIATION_THRESHOLD_QNT_OFFSET: f32 = 0.6;
const FIND_PITCH_WHITE_NOISE_FRACTION: f32 = 1e-3;
const SHAPE_WHITE_NOISE_FRACTION: f32 = 3e-5;
const BANDWIDTH_EXPANSION: f32 = 0.94;
const HARMONIC_SHAPING: f32 = 0.3;
const HIGH_RATE_OR_LOW_QUALITY_HARMONIC_SHAPING: f32 = 0.2;
const HP_NOISE_COEF: f32 = 0.25;
const HARM_HP_NOISE_COEF: f32 = 0.35;
const LOW_FREQ_SHAPING: f32 = 4.0;
const LOW_QUALITY_LOW_FREQ_SHAPING_DECR: f32 = 0.5;
const SUBFR_SMTH_COEF: f32 = 0.4;
const MIN_QGAIN_DB: i32 = 2;

/// `silk_sigmoid`.
pub(crate) fn sigmoid(x: f32) -> f32 {
    (1.0 / (1.0 + (-(x as f64)).exp())) as f32
}

fn warped_gain(coefs: &[f32], lambda: f32, order: usize) -> f32 {
    let lambda = -lambda;
    let mut gain = coefs[order - 1];
    for i in (0..order - 1).rev() {
        gain = crate::arch::mathops::madd(lambda, gain, coefs[i], crate::arch::stock_x86::arm_fma());
    }
    1.0f32 / crate::arch::mathops::madd(-lambda, gain, 1.0f32, crate::arch::stock_x86::arm_fma())
}

fn max_abs(coefs: &[f32], order: usize) -> (f32, usize) {
    let mut maxabs = -1.0f32;
    let mut ind = 0;
    for (i, &c) in coefs[..order].iter().enumerate() {
        let t = c.abs();
        if t > maxabs {
            maxabs = t;
            ind = i;
        }
    }
    (maxabs, ind)
}

fn warped_true2monic_coefs(coefs: &mut [f32], lambda: f32, limit: f32, order: usize) {
    for i in (1..order).rev() {
        coefs[i - 1] = crate::arch::mathops::madd(-lambda, coefs[i], coefs[i - 1], crate::arch::stock_x86::arm_fma());
    }
    let mut gain = crate::arch::mathops::madd(-lambda, lambda, 1.0f32, crate::arch::stock_x86::arm_fma())
        / crate::arch::mathops::madd(lambda, coefs[0], 1.0f32, crate::arch::stock_x86::arm_fma());
    for c in &mut coefs[..order] {
        *c *= gain;
    }
    for iter in 0..10 {
        let (maxabs, ind) = max_abs(coefs, order);
        if maxabs <= limit {
            return;
        }
        for i in 1..order {
            coefs[i - 1] = crate::arch::mathops::madd(lambda, coefs[i], coefs[i - 1], crate::arch::stock_x86::arm_fma());
        }
        gain = 1.0f32 / gain;
        for c in &mut coefs[..order] {
            *c *= gain;
        }
        let chirp = 0.99f32
            - crate::arch::mathops::madd(0.1f32, iter as f32, 0.8f32, crate::arch::stock_x86::arm_fma()) * (maxabs - limit)
                / (maxabs * (ind as f32 + 1.0));
        flp::bwexpander(coefs, order, chirp);
        for i in (1..order).rev() {
            coefs[i - 1] = crate::arch::mathops::madd(-lambda, coefs[i], coefs[i - 1], crate::arch::stock_x86::arm_fma());
        }
        gain = crate::arch::mathops::madd(-lambda, lambda, 1.0f32, crate::arch::stock_x86::arm_fma())
            / crate::arch::mathops::madd(lambda, coefs[0], 1.0f32, crate::arch::stock_x86::arm_fma());
        for c in &mut coefs[..order] {
            *c *= gain;
        }
    }
}

fn limit_coefs(coefs: &mut [f32], limit: f32, order: usize) {
    for iter in 0..10 {
        let (maxabs, ind) = max_abs(coefs, order);
        if maxabs <= limit {
            return;
        }
        let chirp = 0.99f32
            - crate::arch::mathops::madd(0.1f32, iter as f32, 0.8f32, crate::arch::stock_x86::arm_fma()) * (maxabs - limit)
                / (maxabs * (ind as f32 + 1.0));
        flp::bwexpander(coefs, order, chirp);
    }
}

/// `silk_warped_autocorrelation_FLP`.
pub(crate) fn warped_autocorrelation(corr: &mut [f32], input: &[f32], warping: f32, length: usize, order: usize) {
    if crate::arch::stock_x86::arm_fma() {
        #[cfg(target_arch = "aarch64")]
        if order <= MAX_SHAPE_LPC_ORDER && length <= WAVE_MAX_LEN {
            return warped_autocorrelation_wave_neon::<true>(corr, input, warping, length, order);
        }
        return warped_autocorrelation_fma(corr, input, warping, length, order);
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if warped_autocorrelation_bounded(corr, input, warping, length, order) {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if crate::arch::cpu::avx2() && order <= MAX_SHAPE_LPC_ORDER && length <= WAVE_MAX_LEN {
        // SAFETY: AVX2 detected; `order` and `length` are within the kernel's fixed buffers.
        return unsafe { warped_autocorrelation_wave(corr, input, warping, length, order) };
    }
    #[cfg(target_arch = "aarch64")]
    if crate::arch::cpu::neon() && order <= MAX_SHAPE_LPC_ORDER && length <= WAVE_MAX_LEN {
        return warped_autocorrelation_wave_neon::<false>(corr, input, warping, length, order);
    }
    // the shaping orders of the complexity table, as constants so that the
    // section loop unrolls; same operations either way
    match order {
        12 => warped_autocorrelation_n::<12>(corr, input, warping, length),
        14 => warped_autocorrelation_n::<14>(corr, input, warping, length),
        16 => warped_autocorrelation_n::<16>(corr, input, warping, length),
        20 => warped_autocorrelation_n::<20>(corr, input, warping, length),
        24 => warped_autocorrelation_n::<24>(corr, input, warping, length),
        _ => warped_autocorrelation_dyn(corr, input, warping, length, order),
    }
}

/// Longest window the wavefront kernel takes on the stack (the encoder's is at most 240 samples).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const WAVE_MAX_LEN: usize = 448;

/// [`warped_autocorrelation_dyn`] by way of fused multiply-adds, which take 3 operations per tap
/// instead of 5. `corr` holds the sums rounded from f64 to f32, so sums that are off by a little
/// round to the same floats almost always. Returns `false`, for the caller to run the unfused
/// loop, when a sum is too close to a rounding boundary to tell.
///
/// How far the two versions can be apart, with `u = 2^-53`, `E = |x|` (Euclidean norms over `n`)
/// and `|w| <= 1/2`:
/// - Tap `k` is an all-pass filter of tap `k - 1`, which keeps the norm: `|a_k| <= E`.
/// - A step rounds up to 4 times. Its error is at most `u (2 |w a_k| + 2 |w a_{k-1}| + ...)`, in
///   norm `(2 + 3 |w|) u E <= 3.5 u E`, and passes through `1 / (1 - w z^-1)`, a gain of at most
///   2. So tap `k` is within `7 k u E` of the true one, `168 u E` for the last of 24.
/// - The sum of `length` products with `x` adds `(length + 1) u E^2` to `|x| * 168 u E`.
///
/// Each version is within `(length + 169) u E^2` of the true sum, so the two are within twice
/// that; `E^2` is `c[0]`. [`WARPED_REL`] doubles it, which leaves room for the terms in `u^2`
/// and the rounding of the test itself. Underflow does not matter: it needs an `E^2` near 1e-300,
/// where a non-zero one is at least 1e-90 (squares of floats), and with all of `x` zero both give zeros.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn warped_autocorrelation_bounded(
    corr: &mut [f32],
    input: &[f32],
    warping: f32,
    length: usize,
    order: usize,
) -> bool {
    if !(crate::arch::bound::enabled_any_mode()
        && order <= MAX_SHAPE_LPC_ORDER
        && length <= WAVE_MAX_LEN
        && warping.abs() <= 0.5)
    {
        return false;
    }
    let mut c = [0f64; MAX_SHAPE_LPC_ORDER + 1];
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `enabled_any_mode` is false without AVX2 and FMA; `order` and `length` are in range.
    unsafe {
        warped_autocorrelation_wave_fma(&mut c, input, warping, length, order)
    };
    #[cfg(target_arch = "aarch64")]
    warped_sums_neon::<true>(&mut c, input, warping, length, order);
    let err = c[0] * (length + 169) as f64 * WARPED_REL;
    let mut sure = err < f64::MAX; // not NaN, not infinite
    for (o, &v) in corr[..=order].iter_mut().zip(&c) {
        let (lo, hi) = ((v - err) as f32, (v + err) as f32);
        *o = v as f32;
        sure &= lo.to_bits() == hi.to_bits();
    }
    // all of the input zero: the serial sums are +0.0
    sure || c[..=order].iter().all(|v| v.to_bits() == 0)
}

/// `4 u`: see [`warped_autocorrelation_bounded`].
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const WARPED_REL: f64 = 2.0 * f64::EPSILON;

/// Picks the kernel width for `order` (taps `0..=order`, 4 per vector).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn warped_autocorrelation_wave(corr: &mut [f32], input: &[f32], warping: f32, length: usize, order: usize) {
    let mut c = [0f64; MAX_SHAPE_LPC_ORDER + 1];
    let c = &mut c;
    match order {
        0..=3 => warped_sums_avx2::<1, false>(c, input, warping, length, order),
        4..=7 => warped_sums_avx2::<2, false>(c, input, warping, length, order),
        8..=11 => warped_sums_avx2::<3, false>(c, input, warping, length, order),
        12..=15 => warped_sums_avx2::<4, false>(c, input, warping, length, order),
        16..=19 => warped_sums_avx2::<5, false>(c, input, warping, length, order),
        20..=23 => warped_sums_avx2::<6, false>(c, input, warping, length, order),
        _ => warped_sums_avx2::<7, false>(c, input, warping, length, order),
    }
    for (o, &v) in corr[..=order].iter_mut().zip(c.iter()) {
        *o = v as f32;
    }
}

/// `warped_autocorrelation_wave`'s sums with fused multiply-adds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn warped_autocorrelation_wave_fma(
    c: &mut [f64; MAX_SHAPE_LPC_ORDER + 1],
    input: &[f32],
    warping: f32,
    length: usize,
    order: usize,
) {
    match order {
        0..=3 => warped_sums_avx2::<1, true>(c, input, warping, length, order),
        4..=7 => warped_sums_avx2::<2, true>(c, input, warping, length, order),
        8..=11 => warped_sums_avx2::<3, true>(c, input, warping, length, order),
        12..=15 => warped_sums_avx2::<4, true>(c, input, warping, length, order),
        16..=19 => warped_sums_avx2::<5, true>(c, input, warping, length, order),
        20..=23 => warped_sums_avx2::<6, true>(c, input, warping, length, order),
        _ => warped_sums_avx2::<7, true>(c, input, warping, length, order),
    }
}

/// [`warped_autocorrelation_dyn`] on AVX2, bit for bit.
///
/// The scalar loop is one serial chain per sample: with `a_k(n)` the value at tap `k` for sample
/// `n` (`a_0(n)` the input, `state[k]` holding `a_k(n-1)`), every tap is
///
/// `a_k(n) = a_{k-1}(n-1) + w * a_k(n-1) - w * a_{k-1}(n)`
///
/// which is exactly what the scalar code computes (`state[i] + w * state[i+1] - w * t1`, left to
/// right, no fused multiply-add). Cell `(k, n)` needs `(k-1, n)`, `(k, n-1)` and `(k-1, n-1)`,
/// i.e. only cells of earlier anti-diagonals `t = k + n`. So all taps of one anti-diagonal are
/// independent: this walks `t` and does 4 taps per vector op, every lane running the same
/// unfused f64 mul / add / sub the scalar code does, and each `c[k]` still sums its products in
/// the order of `n`. The anti-diagonals live in registers (`k-1` neighbours come from lane
/// shifts, not memory: offset loads of just-stored vectors defeat store forwarding). Cells with
/// `n < 0` are zero (the initial state); past the end the input is zero, so they add `+0.0`,
/// which leaves every `c[k]` unchanged. The scalar loop is bound by the latency of its chain
/// (order x one dependent add per sample); this is bound by throughput.
///
/// The taps are laid out by stride:
/// lane `j` of vector `v` holds tap `k = j * NV + v`. Tap `k - 1` is then the same lane of vector
/// `v - 1`, and only vector 0 needs a lane shift (of vector `NV - 1`), once per anti-diagonal,
/// instead of a cross-lane shuffle per vector. Every lane runs the same unfused mul / add / sub as
/// the scalar code and each `c[k]` sums in the order of `n`, so the result is the same bit for bit.
/// The input a lane needs, `x_{t - k}`, is `xs[t - v]` lane `j` with
/// `xs[m] = [x_m, x_{m-NV}, x_{m-2NV}, x_{m-3NV}]` (zero outside `0..length`), built once.
///
/// With `F` the steps are fused (needs FMA; inlined into a caller that enables it): not bit for bit.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn warped_sums_avx2<const NV: usize, const F: bool>(
    corr: &mut [f64; MAX_SHAPE_LPC_ORDER + 1],
    input: &[f32],
    warping: f32,
    length: usize,
    order: usize,
) {
    use core::arch::x86_64::*;
    assert!(order < 4 * NV && order <= MAX_SHAPE_LPC_ORDER && length <= WAVE_MAX_LEN);
    assert!(input.len() >= length);
    const LEAD: usize = 3 * 7 + 8; // room for m - 3 * NV < 0 and m = t - v < 0
    // zero before and after the input
    let mut xp = [0f64; LEAD + WAVE_MAX_LEN + MAX_SHAPE_LPC_ORDER + 8];
    for (o, &v) in xp[LEAD..].iter_mut().zip(&input[..length]) {
        *o = v as f64;
    }
    // xs[i] is xs[m] with m = i - NV
    let steps = length + order;
    // Lane j of xs[i] is xp[LEAD + i - NV - j * NV]: four consecutive xs are the transpose of
    // four unaligned loads. Left uninitialised past what the loop below reads.
    let mut xs = [const { std::mem::MaybeUninit::<__m256d>::uninit() }; WAVE_MAX_LEN + MAX_SHAPE_LPC_ORDER + 12];
    let mut i = 0;
    while i < steps + NV {
        // SAFETY: `LEAD + i - 4 * NV >= 0` and `LEAD + i - NV + 4 <= LEAD + steps + 3 <= xp.len()`.
        let r: [__m256d; 4] =
            std::array::from_fn(|j| unsafe { _mm256_loadu_pd(xp.as_ptr().add(LEAD + i - NV - j * NV)) });
        let (a, b) = (_mm256_unpacklo_pd(r[0], r[1]), _mm256_unpackhi_pd(r[0], r[1]));
        let (c, d) = (_mm256_unpacklo_pd(r[2], r[3]), _mm256_unpackhi_pd(r[2], r[3]));
        xs[i].write(_mm256_permute2f128_pd::<0x20>(a, c));
        xs[i + 1].write(_mm256_permute2f128_pd::<0x20>(b, d));
        xs[i + 2].write(_mm256_permute2f128_pd::<0x31>(a, c));
        xs[i + 3].write(_mm256_permute2f128_pd::<0x31>(b, d));
        i += 4;
    }
    // SAFETY: `xs[..steps + NV]` was just written.
    let xs = unsafe { std::slice::from_raw_parts(xs.as_ptr() as *const __m256d, steps + NV) };
    let zero = _mm256_setzero_pd();
    let w = _mm256_set1_pd(warping as f64);
    let shift = |a: __m256d| _mm256_shuffle_pd(_mm256_permute2f128_pd(zero, a, 0x21), a, 0b0101);
    let (mut w1, mut w2, mut c) = ([zero; NV], [zero; NV], [zero; NV]); // taps at t-1, t-2
    let mut s2 = zero; // tap k-1 for vector 0 at t-2
    for t in 0..steps {
        let s1 = shift(w1[NV - 1]); // tap k-1 for vector 0 at t-1
        let mut nw = [zero; NV];
        for v in 0..NV {
            let (a1, a2) = if v == 0 { (s1, s2) } else { (w1[v - 1], w2[v - 1]) };
            // W2[k-1] + w * W1[k] - w * W1[k-1]
            let mut nv = if F {
                _mm256_fnmadd_pd(w, a1, _mm256_fmadd_pd(w, w1[v], a2))
            } else {
                _mm256_sub_pd(_mm256_add_pd(a2, _mm256_mul_pd(w, w1[v])), _mm256_mul_pd(w, a1))
            };
            if v == 0 {
                let xt = _mm256_set1_pd(if t < length { xp[LEAD + t] } else { 0.0 });
                nv = _mm256_blend_pd(nv, xt, 0b0001); // tap 0 is the input itself
            }
            // c[k] += x_{t-k} * a_k(t-k)
            c[v] = if F {
                _mm256_fmadd_pd(xs[t + NV - v], nv, c[v])
            } else {
                _mm256_add_pd(c[v], _mm256_mul_pd(xs[t + NV - v], nv))
            };
            nw[v] = nv;
        }
        s2 = s1;
        w2 = w1;
        w1 = nw;
    }
    let mut out = [[0f64; 4]; NV];
    for v in 0..NV {
        _mm256_storeu_pd(out[v].as_mut_ptr(), c[v]);
    }
    for k in 0..=order {
        corr[k] = out[k % NV][k / NV];
    }
}

/// [`warped_autocorrelation_dyn`] (with `F`: `warped_autocorrelation_fma`) in NEON, bit for bit.
#[cfg(target_arch = "aarch64")]
fn warped_autocorrelation_wave_neon<const F: bool>(
    corr: &mut [f32],
    input: &[f32],
    warping: f32,
    length: usize,
    order: usize,
) {
    let mut c = [0f64; MAX_SHAPE_LPC_ORDER + 1];
    warped_sums_neon::<F>(&mut c, input, warping, length, order);
    for (o, &v) in corr[..=order].iter_mut().zip(&c) {
        *o = v as f32;
    }
}

/// The sums of `warped_autocorrelation_wave_neon` before their rounding to f32. Tap 0 is the input
/// itself; the others go in one or two passes of [`warped_pass_neon`], as many as keep the pass's
/// `3 * V` vectors of state in registers.
#[cfg(target_arch = "aarch64")]
fn warped_sums_neon<const F: bool>(
    corr: &mut [f64; MAX_SHAPE_LPC_ORDER + 1],
    input: &[f32],
    warping: f32,
    length: usize,
    order: usize,
) {
    assert!(order <= MAX_SHAPE_LPC_ORDER && length <= WAVE_MAX_LEN && input.len() >= length);
    // tap 0, for the first pass
    let mut tap = [0f64; WAVE_MAX_LEN + 2 * WARPED_PAD];
    let mut c0 = 0f64;
    for (o, &v) in tap[WARPED_PAD..].iter_mut().zip(&input[..length]) {
        let v = v as f64;
        *o = v;
        c0 = if F { v.mul_add(v, c0) } else { c0 + v * v };
    }
    corr[0] = c0;
    let x = tap;
    // taps past `order` may be computed too, into this
    let mut c = [0f64; MAX_SHAPE_LPC_ORDER + 1 + 16];
    let w = warping as f64;
    match order {
        0..=12 => warped_pass_neon::<6, F>(&mut c[1..13], &mut tap, &x, w, length),
        13..=14 => warped_pass_neon::<7, F>(&mut c[1..15], &mut tap, &x, w, length),
        15..=16 => warped_pass_neon::<8, F>(&mut c[1..17], &mut tap, &x, w, length),
        17..=20 => {
            warped_pass_neon::<5, F>(&mut c[1..11], &mut tap, &x, w, length);
            warped_pass_neon::<5, F>(&mut c[11..21], &mut tap, &x, w, length);
        }
        _ => {
            warped_pass_neon::<6, F>(&mut c[1..13], &mut tap, &x, w, length);
            warped_pass_neon::<6, F>(&mut c[13..25], &mut tap, &x, w, length);
        }
    }
    corr[1..=order].copy_from_slice(&c[1..=order]);
}

/// Zeros on either side of the series of [`warped_pass_neon`], at least `2 * V`.
#[cfg(target_arch = "aarch64")]
const WARPED_PAD: usize = 24;

/// The next `2 * V` taps of the warped autocorrelation and their sums `c`, from the series of the tap
/// before them (`tap[WARPED_PAD + n]` is sample `n`), which becomes the series of the last of them. `x` is
/// the input in the same layout.
///
/// `warped_sums_avx2` with 2 lanes: lane `j` of vector `v` holds tap `j * V + v`, so the tap before it is
/// the same lane of vector `v - 1`, and only vector 0 takes a lane shift (of vector `V - 1`) and a
/// value of the series per anti-diagonal. Same unfused f64 mul / add / sub per lane as the scalar
/// loop, `c[k]` summed in the order of `n`: equal bit for bit. With `F` the lanes do
/// `warped_autocorrelation_fma`'s fused steps instead.
#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn warped_pass_neon<const V: usize, const F: bool>(
    c: &mut [f64],
    tap: &mut [f64; WAVE_MAX_LEN + 2 * WARPED_PAD],
    x: &[f64; WAVE_MAX_LEN + 2 * WARPED_PAD],
    warping: f64,
    length: usize,
) {
    use core::arch::aarch64::*;
    const { assert!(2 * V < WARPED_PAD) };
    assert!(c.len() == 2 * V && length <= WAVE_MAX_LEN);
    // the last tap's sample `length - 1` is on anti-diagonal `length - 1 + 2 * V - 1`
    let steps = length + 2 * V - 1;
    // SAFETY: NEON is baseline on aarch64; the pointer accesses are bounded where they are made.
    unsafe {
        let zero = vdupq_n_f64(0.0);
        // pairs[i] = [x_m, x_{m - V}] with m = i - V, zero outside the input
        let mut pairs = [zero; WAVE_MAX_LEN + 2 * WARPED_PAD];
        for (i, p_out) in pairs[V..V + steps].iter_mut().enumerate() {
            // `i < steps < WAVE_MAX_LEN + WARPED_PAD`, `V < WARPED_PAD`
            let p = x.as_ptr().add(WARPED_PAD + i);
            *p_out = vcombine_f64(vld1_f64(p), vld1_f64(p.sub(V)));
        }
        let w = vdupq_n_f64(warping);
        let (mut w1, mut w2, mut sum) = ([zero; V], [zero; V], [zero; V]); // taps at t-1, t-2
        let mut s2 = zero; // the taps before vector 0's at t-2
        let (tp, pp) = (tap.as_mut_ptr(), pairs.as_ptr());
        let mut t = 0;
        // one anti-diagonal
        macro_rules! step {
            () => {
                // the taps before vector 0's: the series at sample t (the store below, at step t, goes
                // to sample t - (2 V - 1)), and lane 0 of the last vector
                let s1 = vcombine_f64(vld1_f64(tp.add(WARPED_PAD + t)), vget_low_f64(w1[V - 1]));
                let mut nw = [zero; V];
                for v in 0..V {
                    let (a1, a2) = if v == 0 { (s1, s2) } else { (w1[v - 1], w2[v - 1]) };
                    // a_{k-1}(n-1) + w * a_k(n-1) - w * a_{k-1}(n)
                    let nv = if F {
                        vfmsq_f64(vfmaq_f64(a2, w, w1[v]), w, a1)
                    } else {
                        vsubq_f64(vaddq_f64(a2, vmulq_f64(w, w1[v])), vmulq_f64(w, a1))
                    };
                    // c[k] += x_n * a_k(n), n = t - v (lane 0): pairs[V + t - v]
                    let xv = vld1q_f64(pp.add(V + t - v) as *const f64);
                    sum[v] = if F { vfmaq_f64(sum[v], xv, nv) } else { vaddq_f64(sum[v], vmulq_f64(xv, nv)) };
                    nw[v] = nv;
                }
                // sample t - (2 V - 1) of the last tap; the padding takes those before sample 0
                vst1q_lane_f64::<1>(tp.add(WARPED_PAD + 1 + t - 2 * V), nw[V - 1]);
                s2 = s1;
                w2 = w1;
                w1 = nw;
                t += 1;
            };
        }
        // Eight at a time: a fused step overwrites a_{k-1}(n-1), so every vector moves to another
        // register; within the unrolled body the compiler follows that without copies.
        while t + 8 <= steps {
            step!();
            step!();
            step!();
            step!();
            step!();
            step!();
            step!();
            step!();
        }
        while t < steps {
            step!();
        }
        for (v, s) in sum.iter().enumerate() {
            c[v] = vgetq_lane_f64::<0>(*s);
            c[v + V] = vgetq_lane_f64::<1>(*s);
        }
    }
}

fn warped_autocorrelation_n<const O: usize>(corr: &mut [f32], input: &[f32], warping: f32, length: usize) {
    let w = warping as f64;
    let mut state = [0f64; MAX_SHAPE_LPC_ORDER + 1];
    let mut c = [0f64; MAX_SHAPE_LPC_ORDER + 1];
    for &x in &input[..length] {
        let mut t1 = x as f64;
        let mut i = 0;
        while i < O {
            let t2 = state[i] + w * state[i + 1] - w * t1;
            state[i] = t1;
            c[i] += state[0] * t1;
            t1 = state[i + 1] + w * state[i + 2] - w * t2;
            state[i + 1] = t2;
            c[i + 1] += state[0] * t2;
            i += 2;
        }
        state[O] = t1;
        c[O] += state[0] * t1;
    }
    for i in 0..=O {
        corr[i] = c[i] as f32;
    }
}

/// `silk_warped_autocorrelation_FLP` as clang builds it for arm64 (stock arm64 mode):
/// `(s[i] + w*s[i+1]) - w*t` as `fma(-w, t, fma(w, s[i+1], s[i]))`, `C[i] += s0*t` fused.
fn warped_autocorrelation_fma(corr: &mut [f32], input: &[f32], warping: f32, length: usize, order: usize) {
    let w = warping as f64;
    let mut state = [0f64; MAX_SHAPE_LPC_ORDER + 1];
    let mut c = [0f64; MAX_SHAPE_LPC_ORDER + 1];
    for &x in &input[..length] {
        let mut t1 = x as f64;
        let mut i = 0;
        while i < order {
            let t2 = (-w).mul_add(t1, w.mul_add(state[i + 1], state[i]));
            state[i] = t1;
            c[i] = state[0].mul_add(t1, c[i]);
            t1 = (-w).mul_add(t2, w.mul_add(state[i + 2], state[i + 1]));
            state[i + 1] = t2;
            c[i + 1] = state[0].mul_add(t2, c[i + 1]);
            i += 2;
        }
        state[order] = t1;
        c[order] = state[0].mul_add(t1, c[order]);
    }
    for i in 0..=order {
        corr[i] = c[i] as f32;
    }
}

fn warped_autocorrelation_dyn(corr: &mut [f32], input: &[f32], warping: f32, length: usize, order: usize) {
    let w = warping as f64;
    let mut state = [0f64; MAX_SHAPE_LPC_ORDER + 1];
    let mut c = [0f64; MAX_SHAPE_LPC_ORDER + 1];
    for &x in &input[..length] {
        let mut t1 = x as f64;
        let mut i = 0;
        while i < order {
            let t2 = state[i] + w * state[i + 1] - w * t1;
            state[i] = t1;
            c[i] += state[0] * t1;
            t1 = state[i + 1] + w * state[i + 2] - w * t2;
            state[i + 1] = t2;
            c[i + 1] += state[0] * t2;
            i += 2;
        }
        state[order] = t1;
        c[order] += state[0] * t1;
    }
    for i in 0..=order {
        corr[i] = c[i] as f32;
    }
}

/// `silk_noise_shape_analysis_FLP`. `x` is the frame inside `x_buf`
/// (`x_off`), read from `x_off - la_shape`; `pitch_res` the frame part of the
/// pitch residual.
pub(crate) fn noise_shape_analysis(st: &mut EncState, ctrl: &mut EncCtrl, pitch_res: &[f32], x: &[f32], x_off: usize) {
    // stock arm64: the `a + b*c` of these C expressions are fused as clang builds them
    let fma = crate::arch::stock_x86::arm_fma();
    let mad = |a: f32, b: f32, c: f32| crate::arch::mathops::madd(a, b, c, fma);
    let mut snr_adj_db = st.snr_db_q7 as f32 * (1.0f32 / 128.0);
    ctrl.input_quality =
        0.5f32 * (st.input_quality_bands_q15[0] + st.input_quality_bands_q15[1]) as f32 * (1.0f32 / 32768.0);
    ctrl.coding_quality = sigmoid(0.25f32 * (snr_adj_db - 20.0f32));
    if !st.use_cbr {
        let b = mad(-(st.speech_activity_q8 as f32), 1.0f32 / 256.0, 1.0f32);
        let x = BG_SNR_DECR_DB * ctrl.coding_quality * mad(0.5f32, ctrl.input_quality, 0.5f32) * b;
        snr_adj_db = mad(-x, b, snr_adj_db);
    }
    if st.indices.signal_type == TYPE_VOICED {
        snr_adj_db = mad(HARM_SNR_INCR_DB, st.ltp_corr, snr_adj_db);
    } else {
        let a = mad(-0.4f32 * st.snr_db_q7 as f32, 1.0f32 / 128.0, 6.0f32);
        snr_adj_db = mad(a, 1.0f32 - ctrl.input_quality, snr_adj_db);
    }

    // Quantizer offset type
    if st.indices.signal_type == TYPE_VOICED {
        st.indices.quant_offset_type = 0;
    } else {
        let n_samples = 2 * st.fs_khz;
        let mut energy_variation = 0.0f32;
        let mut log_energy_prev = 0.0f32;
        let n_segs = 5 * st.nb_subfr / 2;
        for k in 0..n_segs {
            let nrg = n_samples as f32 + flp::energy(&pitch_res[k * n_samples..], n_samples) as f32;
            let log_energy = flp::log2(nrg as f64);
            if k > 0 {
                energy_variation += (log_energy - log_energy_prev).abs();
            }
            log_energy_prev = log_energy;
        }
        st.indices.quant_offset_type =
            if energy_variation > ENERGY_VARIATION_THRESHOLD_QNT_OFFSET * (n_segs as f32 - 1.0) { 0 } else { 1 };
    }

    // Bandwidth expansion and warping
    let strength = FIND_PITCH_WHITE_NOISE_FRACTION * ctrl.pred_gain;
    let bw_exp = BANDWIDTH_EXPANSION / mad(strength, strength, 1.0f32);
    let warping = mad(0.01f32, ctrl.coding_quality, st.warping_q16 as f32 / 65536.0f32);

    // Per-subframe shaping filters
    let order = st.shaping_lpc_order;
    let mut x_windowed = [0f32; 15 * 16];
    let mut auto_corr = [0f32; MAX_SHAPE_LPC_ORDER + 1];
    let mut rc = [0f32; MAX_SHAPE_LPC_ORDER + 1];
    let mut xp = x_off - st.la_shape;
    for k in 0..st.nb_subfr {
        let flat_part = st.fs_khz * 3;
        let slope_part = (st.shape_win_length - flat_part) / 2;
        flp::apply_sine_window(&mut x_windowed, &x[xp..], 1, slope_part);
        let mut shift = slope_part;
        x_windowed[shift..shift + flat_part].copy_from_slice(&x[xp + shift..xp + shift + flat_part]);
        shift += flat_part;
        flp::apply_sine_window(&mut x_windowed[shift..], &x[xp + shift..], 2, slope_part);
        xp += st.subfr_length;
        if st.warping_q16 > 0 {
            warped_autocorrelation(&mut auto_corr, &x_windowed, warping, st.shape_win_length, order);
        } else {
            flp::autocorrelation(&mut auto_corr, &x_windowed, st.shape_win_length, order + 1);
        }
        auto_corr[0] += mad(auto_corr[0], SHAPE_WHITE_NOISE_FRACTION, 1.0f32);
        let nrg = flp::schur(&mut rc, &auto_corr, order);
        let ar = &mut ctrl.ar[k * MAX_SHAPE_LPC_ORDER..(k + 1) * MAX_SHAPE_LPC_ORDER];
        flp::k2a(ar, &rc, order);
        ctrl.gains[k] = (nrg as f64).sqrt() as f32;
        if st.warping_q16 > 0 {
            ctrl.gains[k] *= warped_gain(ar, warping, order);
        }
        flp::bwexpander(ar, order, bw_exp);
        if st.warping_q16 > 0 {
            warped_true2monic_coefs(ar, warping, 3.999f32, order);
        } else {
            limit_coefs(ar, 3.999f32, order);
        }
    }

    // Gain tweaking
    let gain_mult = 2.0f64.powf((-0.16f32 * snr_adj_db) as f64) as f32;
    let gain_add = 2.0f64.powf((0.16f32 * MIN_QGAIN_DB as f32) as f64) as f32;
    for g in &mut ctrl.gains[..st.nb_subfr] {
        *g *= gain_mult;
        *g += gain_add;
    }

    // Low-frequency shaping and noise tilt
    let mut strength = LOW_FREQ_SHAPING
        * mad(
            LOW_QUALITY_LOW_FREQ_SHAPING_DECR,
            mad(st.input_quality_bands_q15[0] as f32, 1.0f32 / 32768.0, -1.0f32),
            1.0f32,
        );
    strength *= st.speech_activity_q8 as f32 * (1.0f32 / 256.0);
    let tilt = if st.indices.signal_type == TYPE_VOICED {
        for k in 0..st.nb_subfr {
            let b = 0.2f32 / st.fs_khz as f32 + 3.0f32 / ctrl.pitch_l[k] as f32;
            ctrl.lf_ma_shp[k] = -1.0f32 + b;
            ctrl.lf_ar_shp[k] = mad(-b, strength, 1.0f32 - b);
        }
        mad(
            -((1.0f32 - HP_NOISE_COEF) * HARM_HP_NOISE_COEF * st.speech_activity_q8 as f32),
            1.0f32 / 256.0,
            -HP_NOISE_COEF,
        )
    } else {
        let b = 1.3f32 / st.fs_khz as f32;
        ctrl.lf_ma_shp[0] = -1.0f32 + b;
        ctrl.lf_ar_shp[0] = mad(-(b * strength), 0.6f32, 1.0f32 - b);
        for k in 1..st.nb_subfr {
            ctrl.lf_ma_shp[k] = ctrl.lf_ma_shp[0];
            ctrl.lf_ar_shp[k] = ctrl.lf_ar_shp[0];
        }
        -HP_NOISE_COEF
    };

    // Harmonic shaping
    let harm_shape_gain = if st.indices.signal_type == TYPE_VOICED {
        let mut h = HARMONIC_SHAPING;
        h = mad(
            HIGH_RATE_OR_LOW_QUALITY_HARMONIC_SHAPING,
            mad(-(1.0f32 - ctrl.coding_quality), ctrl.input_quality, 1.0f32),
            h,
        );
        h * (st.ltp_corr as f64).sqrt() as f32
    } else {
        0.0
    };

    // Smoothing over subframes
    for k in 0..st.nb_subfr {
        st.harm_shape_gain_smth =
            mad(SUBFR_SMTH_COEF, harm_shape_gain - st.harm_shape_gain_smth, st.harm_shape_gain_smth);
        ctrl.harm_shape_gain[k] = st.harm_shape_gain_smth;
        st.tilt_smth = mad(SUBFR_SMTH_COEF, tilt - st.tilt_smth, st.tilt_smth);
        ctrl.tilt[k] = st.tilt_smth;
    }
}

#[cfg(test)]
mod wa_tests {
    use super::*;

    #[test]
    fn warped_autocorrelation_const_matches_dyn() {
        let mut seed = 5u32;
        let x: Vec<f32> = (0..400)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 8) as f32 / (1 << 24) as f32 - 0.5) * 3e4
            })
            .collect();
        for order in [12usize, 14, 16, 20, 24] {
            for w in [0.0f32, 0.12, 0.31] {
                let (mut a, mut b) = ([0f32; 25], [0f32; 25]);
                warped_autocorrelation(&mut a, &x, w, 400, order);
                warped_autocorrelation_dyn(&mut b, &x, w, 400, order);
                assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits), "order {order} w {w}");
            }
        }
    }

    /// The dispatching entry point (AVX2 / NEON wavefront where available) against the scalar loop, over
    /// every shaping order, several windows (incl. very short ones) and warping values.
    #[test]
    fn warped_autocorrelation_dispatch_matches_dyn() {
        let mut seed = 11u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        for len in [0usize, 1, 2, 3, 5, 23, 24, 25, 60, 240, 399, 448] {
            let x: Vec<f32> = (0..len).map(|i| rnd() * if i % 97 == 0 { 3e4 } else { 3e3 }).collect();
            for order in [2usize, 8, 12, 14, 16, 20, 24] {
                for w in [0.0f32, 0.0123, 0.12, 0.31, -0.2] {
                    let (mut a, mut b) = ([7f32; 25], [7f32; 25]);
                    warped_autocorrelation(&mut a, &x, w, len, order);
                    warped_autocorrelation_dyn(&mut b, &x, w, len, order);
                    assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits), "len {len} order {order} w {w}");
                }
            }
        }
    }

    /// The fused sums behind their bound: they decide nearly always, then with the serial loop's
    /// floats, and stay well inside the bound, on noise, tones, a window with a gap, and silence.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn warped_autocorrelation_bounded_matches_dyn() {
        if !crate::arch::bound::enabled_any_mode() {
            return;
        }
        let mut seed = 23u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        // [what the encoder has: warping, whole windows, sound; degenerate input]
        let (mut runs, mut undecided) = ([0; 2], [0; 2]);
        for trial in 0..20_000usize {
            let len = [120usize, 180, 240, 1, 3, 448][trial % 6];
            let order = [12usize, 14, 16, 20, 24, 24, 24][trial % 7];
            let w = [0.0f32, 0.12, 0.19, 0.25, 0.5, -0.5, 0.01][trial / 7 % 7];
            let class = !(len >= 120 && w.abs() > 0.1 && trial / 11 % 5 != 3) as usize;
            let (f, amp) = (rnd() * 3.0, 10f32.powi((trial / 49 % 9) as i32 - 3));
            let x: Vec<f32> = (0..len)
                .map(|i| {
                    amp * match trial / 11 % 5 {
                        0 => rnd(),
                        1 => (i as f32 * f).sin(),
                        2 => (i as f32 * f).sin() + 1e-5 * rnd(),
                        3 if i % 97 > 30 => 0.0,
                        3 => rnd() * rnd() * rnd(),
                        _ => ((i as f32 * f).sin() * 8.0).round(),
                    }
                })
                .collect();
            let (mut a, mut b) = ([0f32; 25], [0f32; 25]);
            warped_autocorrelation_dyn(&mut b, &x, w, len, order);
            runs[class] += 1;
            if warped_autocorrelation_bounded(&mut a, &x, w, len, order) {
                assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits), "trial {trial} len {len} order {order} w {w}");
            } else {
                undecided[class] += 1;
            }
        }
        println!("undecided: {undecided:?} of {runs:?}");
        assert!(undecided[0] * 50 < runs[0], "undecided: {undecided:?} of {runs:?}");
        for x in [vec![0f32; 240], vec![f32::NAN; 240], vec![f32::MAX; 240], vec![-0f32; 240]] {
            let (mut a, mut b) = ([0f32; 25], [0f32; 25]);
            warped_autocorrelation(&mut a, &x, 0.2, 240, 24);
            warped_autocorrelation_dyn(&mut b, &x, 0.2, 240, 24);
            assert!(a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits() || p.is_nan() && q.is_nan()), "{:?}", x[0]);
        }
    }

    /// Stock arm64's NEON wavefront against the fused scalar loop.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn warped_autocorrelation_fma_neon_matches_scalar() {
        let mut seed = 17u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        for len in [0usize, 1, 2, 5, 24, 25, 60, 240, 448] {
            let x: Vec<f32> = (0..len).map(|i| rnd() * if i % 97 == 0 { 3e4 } else { 3e3 }).collect();
            for order in [2usize, 8, 12, 14, 16, 20, 24] {
                for w in [0.0f32, 0.0123, 0.12, 0.31, -0.2] {
                    let (mut a, mut b) = ([7f32; 25], [7f32; 25]);
                    warped_autocorrelation_wave_neon::<true>(&mut a, &x, w, len, order);
                    warped_autocorrelation_fma(&mut b, &x, w, len, order);
                    assert_eq!(
                        a[..=order].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        b[..=order].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "len {len} order {order} w {w}"
                    );
                }
            }
        }
    }

    /// `cargo test --release --lib -- --ignored --nocapture warped_bench`
    #[test]
    #[ignore]
    fn warped_bench() {
        let mut seed = 3u32;
        let x: Vec<f32> = (0..240)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 8) as f32 / (1 << 24) as f32 - 0.5) * 3e4
            })
            .collect();
        for order in [16usize, 24] {
            let mut c = [0f32; 25];
            let (mut best_s, mut best_v) = (f64::MAX, f64::MAX);
            for _ in 0..7 {
                let t = std::time::Instant::now();
                for _ in 0..20000 {
                    match order {
                        16 => warped_autocorrelation_n::<16>(&mut c, std::hint::black_box(&x), 0.1, 240),
                        _ => warped_autocorrelation_n::<24>(&mut c, std::hint::black_box(&x), 0.1, 240),
                    }
                }
                best_s = best_s.min(t.elapsed().as_secs_f64());
                let t = std::time::Instant::now();
                for _ in 0..20000 {
                    warped_autocorrelation(&mut c, std::hint::black_box(&x), 0.1, 240, order);
                }
                best_v = best_v.min(t.elapsed().as_secs_f64());
            }
            println!(
                "order {order}: scalar {:.2} us, dispatch {:.2} us",
                best_s / 20000.0 * 1e6,
                best_v / 20000.0 * 1e6
            );
        }
    }
}
