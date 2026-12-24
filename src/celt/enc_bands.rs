//! Band quantisation, encoder side (`celt/bands.c`, `celt/vq.c`, `celt/cwrs.c`),
//! float build. Without resynthesis (everything but stereo at complexity >= 8)
//! the folding state (`lowband`, `fill`, collapse masks, seed) cannot
//! influence the bitstream; with resynthesis it does, through the theta RDO
//! (`theta_rdo`: two trial encodings per stereo band, rounded down and up,
//! compared by weighted distortion of the resynthesised signal).

use crate::celt::angle::Angle;
use crate::celt::bands::{
    compute_qn, deinterleave_hadamard, fill_band, haar1, interleave_hadamard, stereo_merge, theta_split,
    PartitionCoder, Split,
};
use crate::arch::mathops::{bitexact_cos, bitexact_log2tan, celt_inner_prod, celt_rsqrt, celt_sqrt, floor_i32};
use crate::celt::modes::LOGN;
use crate::rangecoder::enc::{EncSnapshot, RangeEncoder};
use crate::celt::tables::*;
use crate::celt::vq::{exp_rotation, pvq_u, pvq_v};

fn celt_atan_norm(x: f32) -> f32 {
    const TWO_OVER_PI: f32 = 0.636619772367581f32;
    const A03: f32 = -3.3331659436225891113281250000e-01f32;
    const A05: f32 = 1.99627041816711425781250000000e-01f32;
    const A07: f32 = -1.3976582884788513183593750000e-01f32;
    const A09: f32 = 9.79423448443412780761718750000e-02f32;
    const A11: f32 = -5.7773590087890625000000000000e-02f32;
    const A13: f32 = 2.30401363223791122436523437500e-02f32;
    const A15: f32 = -4.3554059229791164398193359375e-03f32;
    if crate::arch::stock_x86::arm_fma() {
        return celt_atan_norm_fma(x);
    }
    let x_sq = x * x;
    TWO_OVER_PI
        * (x + x * x_sq * (A03 + x_sq * (A05 + x_sq * (A07 + x_sq * (A09 + x_sq * (A11 + x_sq * (A13 + x_sq * A15)))))))
}

/// `celt_atan_norm` as clang builds it for arm64 (stock arm64 mode), out of line so the plain
/// one stays as small as before: Horner steps fused from the inside out, then
/// `x + (x*x_sq)*poly` fused.
#[inline(never)]
fn celt_atan_norm_fma(x: f32) -> f32 {
    const TWO_OVER_PI: f32 = 0.636619772367581f32;
    const A: [f32; 7] = [
        -3.3331659436225891113281250000e-01f32,
        1.99627041816711425781250000000e-01f32,
        -1.3976582884788513183593750000e-01f32,
        9.79423448443412780761718750000e-02f32,
        -5.7773590087890625000000000000e-02f32,
        2.30401363223791122436523437500e-02f32,
        -4.3554059229791164398193359375e-03f32,
    ];
    let x_sq = x * x;
    let mut p = x_sq.mul_add(A[6], A[5]);
    for a in [A[4], A[3], A[2], A[1], A[0]] {
        p = x_sq.mul_add(p, a);
    }
    TWO_OVER_PI * (x * x_sq).mul_add(p, x)
}

#[inline]
fn celt_atan2p_norm(y: f32, x: f32) -> f32 {
    let r2 = if crate::arch::stock_x86::arm_fma() { x.mul_add(x, y * y) } else { x * x + y * y };
    if r2 < 1e-18f32 {
        return 0.0;
    }
    if y < x {
        celt_atan_norm(y / x)
    } else {
        1.0f32 - celt_atan_norm(x / y)
    }
}

/// Theta RDO: whether trial 0 is at least as close to `target` as trial 1 (`dist0 >= dist1` of
/// libopus, `dist` the weighted correlation of the two channels with the target).
fn first_trial_wins(w: [f32; 2], target: [&[f32]; 2], trial0: [&[f32]; 2], trial1: [&[f32]; 2]) -> bool {
    use crate::arch::bound;
    let n = target[0].len();
    if (24..=1024).contains(&n) && bound::enabled() {
        let dist = |t: [&[f32]; 2]| {
            let (x, ax) = bound::dot_abs(target[0], t[0]);
            let (y, ay) = bound::dot_abs(target[1], t[1]);
            (w[0] * x + w[1] * y, w[0] * ax + w[1] * ay)
        };
        let ((d0, a0), (d1, a1)) = (dist(trial0), dist(trial1));
        if let Some(wins) = bound::greater(d0, d1, bound::REL_1K * (a0 + a1)) {
            return wins;
        }
    }
    let fma = crate::arch::stock_x86::arm_fma();
    let dist = |t: [&[f32]; 2]| {
        let (x, y) = (celt_inner_prod(target[0], t[0]), celt_inner_prod(target[1], t[1]));
        crate::arch::mathops::madd(w[0], x, w[1] * y, fma)
    };
    dist(trial0) >= dist(trial1)
}

/// `stereo_itheta` (Q14) with `stereo == 0` (split of one channel into two halves).
fn split_itheta(x: &[f32], y: &[f32]) -> i32 {
    // libopus: celt_inner_prod_norm_shift(X, X) and (Y, Y)
    let emid = celt_inner_prod(x, x);
    let eside = celt_inner_prod(y, y);
    itheta_q30(emid, eside) >> 16
}

/// The angle of the energies, Q30.
#[inline(always)]
fn itheta_q30(emid: f32, eside: f32) -> i32 {
    let mid = celt_sqrt(emid);
    let side = celt_sqrt(eside);
    floor_i32(0.5f32 + 65536.0f32 * 16384.0f32 * celt_atan2p_norm(side, mid))
}

/// `stereo_itheta` (Q14) with `stereo == 1` (L/R -> mid/side angle).
fn stereo_itheta(x: &[f32], y: &[f32]) -> i32 {
    let (mut emid, mut eside) = (0.0f32, 0.0f32);
    // stock arm64: clang vectorizes this 8 wide (n >= 8) with the sums unfused, the scalar
    // remainder fused
    let n = x.len().min(y.len());
    let fused_from = match (crate::arch::stock_x86::arm_fma(), n >= 8) {
        (false, _) => n,
        (true, true) => n & !7,
        (true, false) => 0,
    };
    // two loops, so exact mode (fused_from == n) runs the plain one alone
    for (&a, &b) in x[..fused_from].iter().zip(&y[..fused_from]) {
        let m = a + b;
        let s = a - b;
        emid += m * m;
        eside += s * s;
    }
    for (&a, &b) in x[fused_from..n].iter().zip(&y[fused_from..n]) {
        let m = a + b;
        let s = a - b;
        emid = m.mul_add(m, emid);
        eside = s.mul_add(s, eside);
    }
    itheta_q30(emid, eside) >> 16
}

/// `intensity_stereo`: fold both channels into `x` weighted by band energy.
fn intensity_stereo(band_e: &[f32], band_id: usize, x: &mut [f32], y: &[f32]) {
    const EPSILON: f32 = 1e-15f32;
    let left = band_e[band_id];
    let right = band_e[band_id + NB_EBANDS];
    let fma = crate::arch::stock_x86::arm_fma();
    let mad = |a: f32, b: f32, c: f32| crate::arch::mathops::madd(a, b, c, fma);
    let norm = EPSILON + celt_sqrt(mad(right, right, mad(left, left, EPSILON)));
    let a1 = left / norm;
    let a2 = right / norm;
    for (a, &b) in x.iter_mut().zip(y) {
        *a = mad(a1, *a, a2 * b);
    }
}

fn stereo_split(x: &mut [f32], y: &mut [f32]) {
    for (a, b) in x.iter_mut().zip(y.iter_mut()) {
        let l = 0.70710678f32 * *a;
        let r = 0.70710678f32 * *b;
        *a = l + r;
        *b = r - l;
    }
}

/// Padded length of the PVQ search scratch: the largest band (176) rounded
/// up so that the last 8-lane block starting at any `j >= 1` stays inside.
const PVQ_PAD: usize = 184;

/// One pulse of `op_pvq_search_c`'s search over `j = 1..n`, 8 lanes at a time.
/// `xa`/`ya` are padded past `n` with `x = 0, y = +inf`: such a lane never
/// passes the test (`best_den * rxy > inf * best_num` is false, or NaN when
/// `best_num == 0`), so every band size uses whole blocks.
///
/// The scalar loop replaces the running best at `j` when
/// `best_den * rxy_j > ryy_j * best_num` holds against the *current* best.
/// Lanes of a block that fail the test against the best at block start leave
/// it unchanged; at the first lane that passes, the best changes exactly as in
/// the scalar loop, and the remaining lanes of the block are tested again
/// against the new best. Every lane uses the same separate IEEE multiplies and
/// adds as the scalar code (no FMA), so the result is bit-identical.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_avx2(
    xa: &[f32; PVQ_PAD],
    ya: &[f32; PVQ_PAD],
    n: usize,
    xy: f32,
    yy: f32,
    best_id: &mut usize,
    best_den: &mut f32,
    best_num: &mut f32,
) {
    use std::arch::x86_64::*;
    let vxy = _mm256_set1_ps(xy);
    let vyy = _mm256_set1_ps(yy);
    let mut vden = _mm256_set1_ps(*best_den);
    let mut vnum = _mm256_set1_ps(*best_num);
    let mut j = 1usize;
    while j < n {
        // SAFETY: j + 8 <= n + 7 <= PVQ_PAD (n <= 176, j >= 1).
        let rxy = _mm256_add_ps(vxy, _mm256_loadu_ps(xa.as_ptr().add(j)));
        let rxy2 = _mm256_mul_ps(rxy, rxy);
        let ryy = _mm256_add_ps(vyy, _mm256_loadu_ps(ya.as_ptr().add(j)));
        let mut m =
            _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(_mm256_mul_ps(vden, rxy2), _mm256_mul_ps(ryy, vnum)));
        if m != 0 {
            let mut r2 = [0.0f32; 8];
            let mut ry = [0.0f32; 8];
            _mm256_storeu_ps(r2.as_mut_ptr(), rxy2);
            _mm256_storeu_ps(ry.as_mut_ptr(), ryy);
            loop {
                let h = m.trailing_zeros() as usize;
                *best_den = ry[h];
                *best_num = r2[h];
                *best_id = j + h;
                vden = _mm256_set1_ps(*best_den);
                vnum = _mm256_set1_ps(*best_num);
                let later = (0xffu32 << (h + 1)) as i32 & 0xff;
                if later == 0 {
                    break;
                }
                m = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(
                    _mm256_mul_ps(vden, rxy2),
                    _mm256_mul_ps(ryy, vnum),
                )) & later;
                if m == 0 {
                    break;
                }
            }
        }
        j += 8;
    }
}

/// Branch-free pulse search for one pulse: the index libopus's serial loop would pick, or
/// `None` on a near-tie. The serial loop keeps a candidate while `best_den * rxy2 > ryy * best_num`;
/// with float rounding that compare is not transitive, so its result can depend on the order of
/// the elements, but only between elements whose ratios `rxy2 / ryy` lie within a few ulp. When
/// the largest ratio beats every other one by more than `1 - 2^-20` (far above the rounding of the
/// division and of the two products), the serial loop must end on it: it wins its compare against
/// whatever is best when it is reached, and nothing after it can win against it. Covers
/// elements 0..n (element 0 is the loop's starting best).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn argmax_avx2(xa: &[f32; PVQ_PAD], ya: &[f32; PVQ_PAD], n: usize, xy: f32, yy: f32) -> Option<usize> {
    use std::arch::x86_64::*;
    let vxy = _mm256_set1_ps(xy);
    let vyy = _mm256_set1_ps(yy);
    let mut top1 = _mm256_set1_ps(-1.0);
    let mut top2 = _mm256_set1_ps(-1.0);
    let mut idx = _mm256_setzero_si256();
    let mut cur = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let eight = _mm256_set1_epi32(8);
    let mut j = 0usize;
    while j < n {
        // SAFETY: j + 8 <= n + 7 <= PVQ_PAD; lanes past n read the padding (x 0, y +inf: ratio 0).
        let rxy = _mm256_add_ps(vxy, _mm256_loadu_ps(xa.as_ptr().add(j)));
        let ryy = _mm256_add_ps(vyy, _mm256_loadu_ps(ya.as_ptr().add(j)));
        let r = _mm256_div_ps(_mm256_mul_ps(rxy, rxy), ryy);
        let gt = _mm256_cmp_ps::<_CMP_GT_OQ>(r, top1);
        top2 = _mm256_max_ps(top2, _mm256_min_ps(top1, r));
        top1 = _mm256_max_ps(top1, r);
        idx = _mm256_blendv_epi8(idx, cur, _mm256_castps_si256(gt));
        cur = _mm256_add_epi32(cur, eight);
        j += 8;
    }
    // horizontal max of top1, then the first lane holding it
    let hmax = |v: __m256| {
        let m = _mm256_max_ps(v, _mm256_permute2f128_ps::<1>(v, v));
        let m = _mm256_max_ps(m, _mm256_shuffle_ps::<0b01_00_11_10>(m, m));
        _mm256_max_ps(m, _mm256_shuffle_ps::<0b10_11_00_01>(m, m))
    };
    let vm = hmax(top1);
    let eq = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(top1, vm)) as u32;
    let w = (eq | 0x100).trailing_zeros() as usize & 7;
    let mut id = [0i32; 8];
    _mm256_storeu_si256(id.as_mut_ptr() as *mut __m256i, idx);
    // everything but lane w's top1 (lanes equal to the max other than w make it a tie)
    let one_lane =
        _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm256_set1_epi32(w as i32)));
    let rest = _mm256_max_ps(top2, _mm256_blendv_ps(top1, top2, one_lane));
    let second = _mm256_cvtss_f32(hmax(rest));
    let m = _mm256_cvtss_f32(vm);
    // NaN-safe: anything but a clear win goes to the serial search
    if second < m * (1.0 - 1.0 / (1 << 20) as f32) {
        Some(id[w] as usize)
    } else {
        None
    }
}

/// [`argmax_avx2`] on NEON, same guard: the index libopus's serial loop picks when the largest
/// ratio `rxy^2 / ryy` beats every other by more than `1 - 2^-20`, else `None` (the exact scan
/// runs). `vdivq_f32` is IEEE division; `vmaxq_f32` propagates NaN, which then fails the guard.
#[cfg(target_arch = "aarch64")]
fn argmax_neon(xa: &[f32; PVQ_PAD], ya: &[f32; PVQ_PAD], n: usize, xy: f32, yy: f32) -> Option<usize> {
    use std::arch::aarch64::*;
    assert!(n + 3 <= PVQ_PAD);
    // SAFETY: NEON is baseline; j + 4 <= n + 3 <= PVQ_PAD (j < n); lanes past n read the padding
    // (x 0, y +inf: ratio 0).
    unsafe {
        let vxy = vdupq_n_f32(xy);
        let vyy = vdupq_n_f32(yy);
        let mut top1 = vdupq_n_f32(-1.0);
        let mut top2 = vdupq_n_f32(-1.0);
        let mut idx = vdupq_n_u32(0);
        let lanes: [u32; 4] = [0, 1, 2, 3];
        let mut cur = vld1q_u32(lanes.as_ptr());
        let four = vdupq_n_u32(4);
        let mut j = 0usize;
        while j < n {
            let rxy = vaddq_f32(vxy, vld1q_f32(xa.as_ptr().add(j)));
            let ryy = vaddq_f32(vyy, vld1q_f32(ya.as_ptr().add(j)));
            let r = vdivq_f32(vmulq_f32(rxy, rxy), ryy);
            let gt = vcgtq_f32(r, top1);
            top2 = vmaxq_f32(top2, vminq_f32(top1, r));
            top1 = vmaxq_f32(top1, r);
            idx = vbslq_u32(gt, cur, idx);
            cur = vaddq_u32(cur, four);
            j += 4;
        }
        let m = vmaxvq_f32(top1);
        // Lanes holding the max (none if NaN: the guard below then fails). The index and the
        // runner-up come from two independent reductions of the same mask, with no trip through
        // memory: the lowest index among the max lanes, and the largest value left once the max
        // lane's `top1` is replaced by its `top2` (a tie inside a lane fails the guard).
        let is_max = vceqq_f32(top1, vdupq_n_f32(m));
        let id = vminvq_u32(vbslq_u32(is_max, idx, vdupq_n_u32(u32::MAX)));
        let second = vmaxvq_f32(vbslq_f32(is_max, top2, top1));
        // two lanes at the max (equal ratios) are for the exact scan to order
        let one_max = vaddvq_u32(vshrq_n_u32::<31>(is_max)) == 1;
        if one_max && second < m * (1.0 - 1.0 / (1 << 20) as f32) {
            Some(id as usize)
        } else {
            None
        }
    }
}

/// NEON counterpart of `scan_avx2` (4 lanes, same block/re-test scheme, no FMLA).
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn scan_neon(
    xa: &[f32; PVQ_PAD],
    ya: &[f32; PVQ_PAD],
    n: usize,
    xy: f32,
    yy: f32,
    best_id: &mut usize,
    best_den: &mut f32,
    best_num: &mut f32,
) {
    use std::arch::aarch64::*;
    assert!(n + 3 <= PVQ_PAD);
    // SAFETY: NEON is baseline; j + 4 <= n + 3 <= PVQ_PAD (j < n, j >= 1).
    unsafe {
        let vxy = vdupq_n_f32(xy);
        let vyy = vdupq_n_f32(yy);
        let mut vden = vdupq_n_f32(*best_den);
        let mut vnum = vdupq_n_f32(*best_num);
        let mut j = 1usize;
        while j < n {
            let rxy = vaddq_f32(vxy, vld1q_f32(xa.as_ptr().add(j)));
            let rxy2 = vmulq_f32(rxy, rxy);
            let ryy = vaddq_f32(vyy, vld1q_f32(ya.as_ptr().add(j)));
            let m = vcgtq_f32(vmulq_f32(vden, rxy2), vmulq_f32(ryy, vnum));
            let mut mask = lane_mask(m);
            if mask != 0 {
                let mut r2 = [0.0f32; 4];
                let mut ry = [0.0f32; 4];
                vst1q_f32(r2.as_mut_ptr(), rxy2);
                vst1q_f32(ry.as_mut_ptr(), ryy);
                while mask != 0 {
                    // lowest lane that beats the current best; later lanes are re-tested against it
                    let h = (mask.trailing_zeros() / 16) as usize;
                    *best_den = ry[h];
                    *best_num = r2[h];
                    *best_id = j + h;
                    if h == 3 {
                        break;
                    }
                    vden = vdupq_n_f32(*best_den);
                    vnum = vdupq_n_f32(*best_num);
                    let m2 = vcgtq_f32(vmulq_f32(vden, rxy2), vmulq_f32(ryy, vnum));
                    mask = lane_mask(m2) & (u64::MAX << (16 * (h + 1)));
                }
                vden = vdupq_n_f32(*best_den);
                vnum = vdupq_n_f32(*best_num);
            }
            j += 4;
        }
    }
}

/// 16 bits per lane (0xffff where the lane compare is true).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn lane_mask(m: std::arch::aarch64::uint32x4_t) -> u64 {
    use std::arch::aarch64::*;
    vget_lane_u64::<0>(vreinterpret_u64_u16(vmovn_u32(m)))
}

/// `op_pvq_search_c` (float build). `x` is destroyed (abs / replaced).
fn op_pvq_search(
    x: &mut [f32],
    iy: &mut [i32],
    k: i32,
    pvq_y: &mut [f32; PVQ_PAD],
    signx: &mut [bool; 176],
    xa: &mut [f32; PVQ_PAD],
) -> f32 {
    op_pvq_search_impl(x, iy, k, pvq_y, signx, xa, true)
}

fn op_pvq_search_impl(
    x: &mut [f32],
    iy: &mut [i32],
    k: i32,
    pvq_y: &mut [f32; PVQ_PAD],
    signx: &mut [bool; 176],
    xa: &mut [f32; PVQ_PAD],
    allow_simd: bool,
) -> f32 {
    if crate::arch::stock_x86::arm_fma() {
        op_pvq_search_impl_f::<true>(x, iy, k, pvq_y, signx, xa, allow_simd)
    } else {
        op_pvq_search_impl_f::<false>(x, iy, k, pvq_y, signx, xa, allow_simd)
    }
}

/// `op_pvq_search_impl` with stock arm64 mode (`F`) chosen once per call, so exact mode runs the plain loops.
fn op_pvq_search_impl_f<const F: bool>(
    x: &mut [f32],
    iy: &mut [i32],
    k: i32,
    pvq_y: &mut [f32; PVQ_PAD],
    signx: &mut [bool; 176],
    xa: &mut [f32; PVQ_PAD],
    allow_simd: bool,
) -> f32 {
    let n = x.len();
    let y = pvq_y;
    let fma = F;
    for j in 0..n {
        signx[j] = x[j] < 0.0;
        x[j] = x[j].abs();
        iy[j] = 0;
        y[j] = 0.0;
    }
    let (mut xy, mut yy) = (0.0f32, 0.0f32);
    let mut pulses_left = k;
    if k > (n >> 1) as i32 {
        let mut sum = 0.0f32;
        for &v in x.iter() {
            sum += v;
        }
        if !(sum > 1e-15f32 && sum < 64.0f32) {
            x[0] = 1.0;
            for v in x.iter_mut().skip(1) {
                *v = 0.0;
            }
            sum = 1.0;
        }
        let rcp = (k as f32 + 0.8f32) * (1.0f32 / sum);
        // stock arm64: clang vectorizes this loop 8 wide (n >= 8) with the sums unfused; the
        // scalar remainder keeps `yy += y*y`, `xy += x*y` fused
        let fused_from = if fma && n >= 8 {
            n & !7
        } else if fma {
            0
        } else {
            n
        };
        for j in 0..fused_from {
            iy[j] = floor_i32(rcp * x[j]);
            y[j] = iy[j] as f32;
            yy += y[j] * y[j];
            xy += x[j] * y[j];
            y[j] *= 2.0;
            pulses_left -= iy[j];
        }
        for j in fused_from..n {
            iy[j] = floor_i32(rcp * x[j]);
            y[j] = iy[j] as f32;
            yy = y[j].mul_add(y[j], yy);
            xy = x[j].mul_add(y[j], xy);
            y[j] *= 2.0;
            pulses_left -= iy[j];
        }
    }
    if pulses_left > n as i32 + 3 {
        let tmp = pulses_left as f32;
        yy = crate::arch::mathops::madd(tmp, tmp, yy, fma);
        yy = crate::arch::mathops::madd(tmp, y[0], yy, fma);
        iy[0] += pulses_left;
        pulses_left = 0;
    }
    #[cfg(target_arch = "x86_64")]
    let use_simd = allow_simd && n >= 4 && pulses_left > 0 && crate::arch::cpu::avx2();
    #[cfg(target_arch = "aarch64")]
    let use_simd = allow_simd && n >= 4 && pulses_left > 0 && crate::arch::cpu::neon();
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let use_simd = {
        let _ = allow_simd;
        false
    };
    if use_simd {
        // the last block starts at most at n - 1 and reads up to n + 6
        let pad = (n + 7).min(PVQ_PAD);
        xa[..n].copy_from_slice(x);
        xa[n..pad].fill(0.0);
        y[n..pad].fill(f32::INFINITY);
    }
    for _ in 0..pulses_left {
        let mut best_id = 0usize;
        yy += 1.0;
        let mut rxy = xy + x[0];
        let ryy = yy + y[0];
        rxy = rxy * rxy;
        let mut best_den = ryy;
        let mut best_num = rxy;
        if use_simd {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: AVX2 detected; reads stay inside the padded arrays.
            unsafe {
                match argmax_avx2(xa, y, n, xy, yy) {
                    Some(b) => best_id = b,
                    None => scan_avx2(xa, y, n, xy, yy, &mut best_id, &mut best_den, &mut best_num),
                }
            };
            #[cfg(target_arch = "aarch64")]
            match argmax_neon(xa, y, n, xy, yy) {
                Some(b) => best_id = b,
                None => scan_neon(xa, y, n, xy, yy, &mut best_id, &mut best_den, &mut best_num),
            }
        } else {
            for j in 1..n {
                let mut rxy = xy + x[j];
                let ryy = yy + y[j];
                rxy = rxy * rxy;
                if best_den * rxy > ryy * best_num {
                    best_den = ryy;
                    best_num = rxy;
                    best_id = j;
                }
            }
        }
        xy += x[best_id];
        yy += y[best_id];
        y[best_id] += 2.0;
        iy[best_id] += 1;
    }
    for j in 0..n {
        // branch-free: signs are random, a branch mispredicts half the time
        let s = signx[j] as i32;
        iy[j] = (iy[j] ^ -s) + s;
    }
    yy
}

fn icwrs(n: usize, y: &[i32]) -> u32 {
    let mut j = n - 1;
    let mut i = (y[j] < 0) as u32;
    let mut k = y[j].unsigned_abs() as usize;
    loop {
        j -= 1;
        i = i.wrapping_add(pvq_u(n - j, k));
        k += y[j].unsigned_abs() as usize;
        // added under a mask rather than an `if`: the sign of a pulse is data, the branch
        // mispredicted about half the time
        let neg = ((y[j] < 0) as u32).wrapping_neg();
        i = i.wrapping_add(pvq_u(n - j, k + 1) & neg);
        if j == 0 {
            break;
        }
    }
    i
}

fn encode_pulses(y: &[i32], n: usize, k: usize, enc: &mut RangeEncoder) {
    enc.uint(icwrs(n, y), pvq_v(n, k));
}

fn extract_collapse_mask(iy: &[i32], b: usize) -> u32 {
    if b <= 1 {
        return 1;
    }
    let n0 = iy.len() / b;
    let mut mask = 0u32;
    for i in 0..b {
        let mut tmp = 0i32;
        for j in 0..n0 {
            tmp |= iy[i * n0 + j];
        }
        mask |= ((tmp != 0) as u32) << i;
    }
    mask
}

/// `alg_quant`; with `resynth` the quantised band is written back to `x`.
#[allow(clippy::too_many_arguments)]
fn alg_quant(
    x: &mut [f32],
    k: i32,
    spread: usize,
    b: usize,
    enc: &mut RangeEncoder,
    gain: f32,
    resynth: bool,
    pvq: &mut PvqScratch,
) -> u32 {
    let n = x.len();
    exp_rotation(x, n, 1, b, k as usize, spread, false);
    // stock x86 has another search
    #[cfg(target_arch = "x86_64")]
    let port_only = crate::arch::stock_x86::active();
    #[cfg(not(target_arch = "x86_64"))]
    let port_only = false;
    let small = if port_only { None } else { crate::celt::pvq_small::search(x, &mut pvq.iy, k) };
    let iy = &mut pvq.iy;
    let yy = small.unwrap_or_else(|| {
        #[cfg(target_arch = "x86_64")]
        if crate::arch::stock_x86::active() {
            return crate::arch::stock_x86::op_pvq_search(x, &mut iy[..n], k, &mut pvq.stock);
        }
        op_pvq_search(x, &mut iy[..n], k, &mut pvq.y, &mut pvq.signx, &mut pvq.xa)
    });
    let cm = extract_collapse_mask(&iy[..n], b);
    encode_pulses(&iy[..n], n, k as usize, enc);
    if resynth {
        let g = celt_rsqrt(yy) * gain;
        for j in 0..n {
            x[j] = iy[j] as f32 * g;
        }
        exp_rotation(x, n, -1, b, k as usize, spread, false);
    }
    cm
}

/// Per-frame scratch that is fully rewritten before each use (no re-zeroing).
struct PvqScratch {
    iy: [i32; 176],
    y: [f32; PVQ_PAD],
    signx: [bool; 176],
    xa: [f32; PVQ_PAD],
    #[cfg(target_arch = "x86_64")]
    stock: crate::arch::stock_x86::PvqScratch,
}

struct Ctx<'a> {
    enc: &'a mut RangeEncoder,
    pvq: PvqScratch,
    band_e: &'a [f32],
    intensity: i32,
    i: usize,
    spread: usize,
    tf_change: i32,
    remaining_bits: i32,
    avoid_split_noise: bool,
    seed: u32,
    resynth: bool,
    theta_round: i32,
    /// Set when the stereo angle was coded with a rounding direction (qn != 1).
    theta_rounded: bool,
    /// The stereo angle of the RDO's first trial: the second trial starts from
    /// the same restored X/Y, so `stereo_itheta` would give the same value.
    itheta_trial: Option<i32>,
    tmp: [f32; 176],
}

/// The scalar part of `struct band_ctx` that the theta RDO saves and restores.
#[derive(Clone, Copy)]
struct CtxSave {
    remaining_bits: i32,
    avoid_split_noise: bool,
    seed: u32,
    theta_round: i32,
}

impl Ctx<'_> {
    fn save(&self) -> CtxSave {
        CtxSave {
            remaining_bits: self.remaining_bits,
            avoid_split_noise: self.avoid_split_noise,
            seed: self.seed,
            theta_round: self.theta_round,
        }
    }
    fn load(&mut self, s: CtxSave) {
        self.remaining_bits = s.remaining_bits;
        self.avoid_split_noise = s.avoid_split_noise;
        self.seed = s.seed;
        self.theta_round = s.theta_round;
    }
}

/// `compute_theta`, encoder.
#[allow(clippy::too_many_arguments)]
fn compute_theta(
    ctx: &mut Ctx,
    x: &mut [f32],
    y: &mut [f32],
    n: i32,
    b: &mut i32,
    bb: i32,
    b0: i32,
    lm: i32,
    stereo: bool,
    fill: &mut i32,
) -> Split {
    let i = ctx.i;
    let pulse_cap = LOGN[i] as i32 + lm * (1 << BITRES);
    let offset = (pulse_cap >> 1) - if stereo && n == 2 { QTHETA_OFFSET_TWOPHASE } else { QTHETA_OFFSET };
    let mut qn = compute_qn(n, *b, offset, pulse_cap, stereo);
    if stereo && i as i32 >= ctx.intensity {
        qn = 1;
    }
    // `Err`: the quantised angle of a mono split, all that is wanted there
    let itheta = if !stereo {
        let quantised = if qn != 1 { Angle::of_split(x, y).and_then(|a| a.quantised(qn)) } else { None };
        match quantised {
            Some(q) => Err(q),
            None => Ok(split_itheta(x, y)),
        }
    } else if let (1, Some(v)) = (ctx.theta_round, ctx.itheta_trial) {
        Ok(v)
    } else {
        let v = Angle::of_stereo(x, y).and_then(Angle::itheta).unwrap_or_else(|| stereo_itheta(x, y));
        if ctx.theta_round == -1 {
            ctx.itheta_trial = Some(v);
        }
        Ok(v)
    };
    let is_quantised = itheta.is_err();
    let (Ok(mut itheta) | Err(mut itheta)) = itheta;
    let tell = ctx.enc.tell_frac() as i32;
    let mut inv = false;
    if qn != 1 {
        if !stereo || ctx.theta_round == 0 {
            if !is_quantised {
                itheta = (itheta * qn + 8192) >> 14;
            }
            if !stereo && ctx.avoid_split_noise && itheta > 0 && itheta < qn {
                let unquantized = (itheta as u32 * 16384 / qn as u32) as i32;
                let imid = bitexact_cos(unquantized as i16) as i32;
                let iside = bitexact_cos((16384 - unquantized) as i16) as i32;
                let delta =
                    (16384 + ((((n - 1) << 7) as i16 as i32) * (bitexact_log2tan(iside, imid) as i16 as i32))) >> 15;
                if delta > *b {
                    itheta = qn;
                } else if delta < -*b {
                    itheta = 0;
                }
            }
        } else {
            ctx.theta_rounded = true;
            // Bias the quantisation towards itheta = 0 and itheta = 16384.
            let bias = if itheta > 8192 { 32767 / qn } else { -32767 / qn };
            let down = (qn - 1).min(0.max((itheta * qn + bias) >> 14));
            itheta = if ctx.theta_round < 0 { down } else { down + 1 };
        }
        if stereo && n > 2 {
            let p0 = 3;
            let x0 = qn / 2;
            let ft = p0 * (x0 + 1) + x0;
            let xx = itheta;
            let (fl, fh) = if xx <= x0 {
                (p0 * xx, p0 * (xx + 1))
            } else {
                ((xx - 1 - x0) + (x0 + 1) * p0, (xx - x0) + (x0 + 1) * p0)
            };
            ctx.enc.encode(fl as u32, fh as u32, ft as u32);
        } else if b0 > 1 || stereo {
            ctx.enc.uint(itheta as u32, (qn + 1) as u32);
        } else {
            let ft = ((qn >> 1) + 1) * ((qn >> 1) + 1);
            let (fs, fl);
            if itheta <= qn >> 1 {
                fs = itheta + 1;
                fl = (itheta * (itheta + 1)) >> 1;
            } else {
                fs = qn + 1 - itheta;
                fl = ft - (((qn + 1 - itheta) * (qn + 2 - itheta)) >> 1);
            }
            ctx.enc.encode(fl as u32, (fl + fs) as u32, ft as u32);
        }
        itheta = (itheta as u32 * 16384 / qn as u32) as i32;
        if stereo {
            if itheta == 0 {
                intensity_stereo(ctx.band_e, i, x, y);
            } else {
                stereo_split(x, y);
            }
        }
    } else if stereo {
        inv = itheta > 8192;
        if inv {
            for v in y.iter_mut() {
                *v = -*v;
            }
        }
        intensity_stereo(ctx.band_e, i, x, y);
        if *b > 2 << BITRES && ctx.remaining_bits > 2 << BITRES {
            ctx.enc.bit_logp(inv, 2);
        } else {
            inv = false;
        }
        itheta = 0;
    }
    let qalloc = ctx.enc.tell_frac() as i32 - tell;
    *b -= qalloc;
    let (imid, iside, delta) = theta_split(itheta, n, bb, fill);
    Split { inv, imid, iside, delta, itheta, qalloc }
}

impl PartitionCoder for Ctx<'_> {
    fn band(&self) -> usize {
        self.i
    }
    fn remaining_bits(&mut self) -> &mut i32 {
        &mut self.remaining_bits
    }
    unsafe fn theta(&mut self, x: *mut f32, n: i32, b: &mut i32, bb: i32, b0: i32, lm: i32, fill: &mut i32) -> Split {
        let nu = n as usize;
        // SAFETY: the caller guarantees `x` holds `2 * n` values.
        let (xa, xb) = (std::slice::from_raw_parts_mut(x, nu), std::slice::from_raw_parts_mut(x.add(nu), nu));
        compute_theta(self, xa, xb, n, b, bb, b0, lm, false, fill)
    }
    unsafe fn pulses(&mut self, x: *mut f32, n: i32, k: i32, bb: i32, gain: f32) -> u32 {
        let xs = std::slice::from_raw_parts_mut(x, n as usize);
        alg_quant(xs, k, self.spread, bb as usize, self.enc, gain, self.resynth, &mut self.pvq)
    }
    unsafe fn no_pulses(
        &mut self,
        x: *mut f32,
        n: i32,
        lowband: *const f32,
        fill: &mut i32,
        bb: i32,
        gain: f32,
    ) -> u32 {
        // Without resynthesis nothing reads the band back: no fill, mask 0.
        if self.resynth {
            fill_band(x, n as usize, lowband, &mut self.seed, fill, bb, gain)
        } else {
            0
        }
    }
}

/// Encoder entry to the shared `quant_partition`.
fn quant_partition(
    ctx: &mut Ctx,
    x: &mut [f32],
    n: i32,
    b: i32,
    bb: i32,
    lowband: Option<&[f32]>,
    lm: i32,
    gain: f32,
    fill: i32,
) -> u32 {
    let lb = lowband.map_or(std::ptr::null_mut(), |l| l.as_ptr() as *mut f32);
    // SAFETY: `x` holds `n` values and `lowband` (if any) at least `n`; `lowband` is only read.
    unsafe { crate::celt::bands::quant_partition(ctx, x.as_mut_ptr(), n, b, bb, lb, lm, gain, fill) }
}

fn quant_band_n1(ctx: &mut Ctx, x: &mut [f32], y: Option<&mut [f32]>, lowband_out: Option<&mut [f32]>) -> u32 {
    let mut chans = [Some(&mut x[0]), y.map(|y| &mut y[0])];
    for v in chans.iter_mut().flatten() {
        let mut sign = false;
        if ctx.remaining_bits >= 1 << BITRES {
            sign = **v < 0.0;
            ctx.enc.bits(sign as u32, 1);
            ctx.remaining_bits -= 1 << BITRES;
        }
        if ctx.resynth {
            **v = if sign { -1.0 } else { 1.0 };
        }
    }
    if let Some(lo) = lowband_out {
        if ctx.resynth {
            lo[0] = x[0];
        }
    }
    1
}

/// Folding source of a band: `norm[eff..]`. The first folded band of a hybrid
/// frame (start + 1) is wider than the band before it, so its source runs past
/// `norm_lo` into the area the band itself will fill (see the special hybrid
/// folding): a copy is returned in that case, since the output slice is
/// borrowed mutably afterwards.
fn folding_source<'a>(
    norm_lo: &'a [f32],
    norm_hi: &[f32],
    eff: i32,
    n: usize,
    pad: &'a mut [f32; 176],
) -> Option<&'a [f32]> {
    if eff == -1 {
        return None;
    }
    let src = &norm_lo[(eff as usize).min(norm_lo.len())..];
    if src.len() >= n {
        Some(src)
    } else {
        pad[..src.len()].copy_from_slice(src);
        let k = (n - src.len()).min(norm_hi.len());
        pad[src.len()..src.len() + k].copy_from_slice(&norm_hi[..k]);
        Some(&pad[..n])
    }
}

#[allow(clippy::too_many_arguments)]
fn quant_band(
    ctx: &mut Ctx,
    x: &mut [f32],
    n: i32,
    b: i32,
    mut bb: i32,
    lowband: Option<&[f32]>,
    lm: i32,
    lowband_out: Option<&mut [f32]>,
    gain: f32,
    scratch: Option<&mut [f32; 176]>,
    mut fill: i32,
) -> u32 {
    const BIT_INTERLEAVE: [i32; 16] = [0, 1, 1, 1, 2, 3, 3, 3, 2, 3, 3, 3, 2, 3, 3, 3];
    const BIT_DEINTERLEAVE: [u32; 16] =
        [0x00, 0x03, 0x0C, 0x0F, 0x30, 0x33, 0x3C, 0x3F, 0xC0, 0xC3, 0xCC, 0xCF, 0xF0, 0xF3, 0xFC, 0xFF];
    let n0 = n;
    let mut n_b = n / bb;
    let mut b0 = bb;
    let mut time_divide = 0;
    let mut recombine = 0;
    let long_blocks = b0 == 1;
    let mut tf_change = ctx.tf_change;
    if n == 1 {
        return quant_band_n1(ctx, x, None, lowband_out);
    }
    if tf_change > 0 {
        recombine = tf_change;
    }
    // The folding source is only modified (in a scratch copy) when it is
    // recombined, split in time or deinterleaved.
    let mut scratch = scratch;
    let mut copied = false;
    if let (Some(lb), Some(sc)) = (lowband, scratch.as_deref_mut()) {
        if recombine != 0 || ((n_b & 1) == 0 && tf_change < 0) || b0 > 1 {
            sc[..n as usize].copy_from_slice(&lb[..n as usize]);
            copied = true;
        }
    }
    let scp: *mut f32 = match scratch.as_deref_mut() {
        Some(sc) if copied => sc.as_mut_ptr(),
        _ => std::ptr::null_mut(),
    };
    let xp = x.as_mut_ptr();
    for k in 0..recombine {
        unsafe { haar1(xp, n0 >> k, 1 << k) };
        if copied {
            unsafe { haar1(scp, n >> k, 1 << k) };
        }
        fill = BIT_INTERLEAVE[(fill & 0xF) as usize] | BIT_INTERLEAVE[(fill >> 4) as usize] << 2;
    }
    bb >>= recombine;
    n_b <<= recombine;
    while (n_b & 1) == 0 && tf_change < 0 {
        unsafe { haar1(xp, n_b, bb) };
        if copied {
            unsafe { haar1(scp, n_b, bb) };
        }
        fill |= fill << bb;
        bb <<= 1;
        n_b >>= 1;
        time_divide += 1;
        tf_change += 1;
    }
    b0 = bb;
    let n_b0 = n_b;
    if b0 > 1 {
        let tmp = &mut ctx.tmp;
        unsafe { deinterleave_hadamard(tmp, xp, (n_b >> recombine) as usize, (b0 << recombine) as usize, long_blocks) };
        if copied {
            unsafe {
                deinterleave_hadamard(tmp, scp, (n_b >> recombine) as usize, (b0 << recombine) as usize, long_blocks)
            };
        }
    }
    let lb: Option<&[f32]> = match scratch {
        Some(sc) if copied => Some(&sc[..n as usize]),
        _ => lowband,
    };
    let mut cm = quant_partition(ctx, x, n, b, bb, lb, lm, gain, fill);
    if ctx.resynth {
        if b0 > 1 {
            let tmp = &mut ctx.tmp;
            unsafe {
                interleave_hadamard(tmp, xp, (n_b >> recombine) as usize, (b0 << recombine) as usize, long_blocks)
            };
        }
        n_b = n_b0;
        bb = b0;
        for _ in 0..time_divide {
            bb >>= 1;
            n_b <<= 1;
            cm |= cm >> bb;
            unsafe { haar1(xp, n_b, bb) };
        }
        for k in 0..recombine {
            cm = BIT_DEINTERLEAVE[cm as usize];
            unsafe { haar1(xp, n0 >> k, 1 << k) };
        }
        bb <<= recombine;
        if let Some(lo) = lowband_out {
            let nn = celt_sqrt(n0 as f32);
            for j in 0..n0 as usize {
                lo[j] = nn * x[j];
            }
        }
        cm &= (1u32 << bb) - 1;
    }
    cm
}

/// `quant_band_stereo` (encoder).
#[allow(clippy::too_many_arguments)]
fn quant_band_stereo(
    ctx: &mut Ctx,
    x: &mut [f32],
    y: &mut [f32],
    n: i32,
    mut b: i32,
    bb: i32,
    lowband: Option<&[f32]>,
    lm: i32,
    lowband_out: Option<&mut [f32]>,
    scratch: Option<&mut [f32; 176]>,
    mut fill: i32,
) -> u32 {
    let i = ctx.i;
    if n == 1 {
        return quant_band_n1(ctx, x, Some(y), lowband_out);
    }
    let orig_fill = fill;
    const MIN_STEREO_ENERGY: f32 = 1e-10f32;
    if ctx.band_e[i] < MIN_STEREO_ENERGY || ctx.band_e[NB_EBANDS + i] < MIN_STEREO_ENERGY {
        if ctx.band_e[i] > ctx.band_e[NB_EBANDS + i] {
            y.copy_from_slice(x);
        } else {
            x.copy_from_slice(y);
        }
    }
    let s = compute_theta(ctx, x, y, n, &mut b, bb, bb, lm, true, &mut fill);
    let (delta, itheta, qalloc) = (s.delta, s.itheta, s.qalloc);
    let mid = (1.0f32 / 32768.0) * s.imid as f32;
    let side = (1.0f32 / 32768.0) * s.iside as f32;
    let mut cm;
    if n == 2 {
        let mut mbits = b;
        let mut sbits = 0;
        if itheta != 0 && itheta != 16384 {
            sbits = 1 << BITRES;
        }
        mbits -= sbits;
        let c = itheta > 8192;
        ctx.remaining_bits -= qalloc + sbits;
        let (x2, y2) = if c { (&mut *y, &mut *x) } else { (&mut *x, &mut *y) };
        let mut sign = 0i32;
        if sbits != 0 {
            let sg = crate::arch::mathops::madd(x2[0], y2[1], -(x2[1] * y2[0]), crate::arch::stock_x86::arm_fma()) < 0.0;
            ctx.enc.bits(sg as u32, 1);
            sign = sg as i32;
        }
        sign = 1 - 2 * sign;
        cm = quant_band(ctx, x2, n, mbits, bb, lowband, lm, lowband_out, 1.0, scratch, orig_fill);
        if ctx.resynth {
            y2[0] = (-sign) as f32 * x2[1];
            y2[1] = sign as f32 * x2[0];
            x[0] *= mid;
            x[1] *= mid;
            y[0] *= side;
            y[1] *= side;
            let tmp = x[0];
            x[0] = tmp - y[0];
            y[0] += tmp;
            let tmp = x[1];
            x[1] = tmp - y[1];
            y[1] += tmp;
        }
    } else {
        let mut mbits = 0.max(b.min((b - delta) / 2));
        let mut sbits = b - mbits;
        ctx.remaining_bits -= qalloc;
        let mut rebalance = ctx.remaining_bits;
        if mbits >= sbits {
            cm = quant_band(ctx, x, n, mbits, bb, lowband, lm, lowband_out, 1.0, scratch, fill);
            rebalance = mbits - (rebalance - ctx.remaining_bits);
            if rebalance > 3 << BITRES && itheta != 0 {
                sbits += rebalance - (3 << BITRES);
            }
            cm |= quant_band(ctx, y, n, sbits, bb, None, lm, None, side, None, fill >> bb);
        } else {
            cm = quant_band(ctx, y, n, sbits, bb, None, lm, None, side, None, fill >> bb);
            rebalance = sbits - (rebalance - ctx.remaining_bits);
            if rebalance > 3 << BITRES && itheta != 16384 {
                mbits += rebalance - (3 << BITRES);
            }
            cm |= quant_band(ctx, x, n, mbits, bb, lowband, lm, lowband_out, 1.0, scratch, fill);
        }
    }
    if ctx.resynth {
        if n != 2 {
            stereo_merge(x, y, mid);
        }
        if s.inv {
            for v in y.iter_mut() {
                *v = -*v;
            }
        }
    }
    cm
}

/// `compute_channel_weights` (float build).
fn channel_weights(ex: f32, ey: f32) -> [f32; 2] {
    let min_e = ex.min(ey);
    [ex + min_e / 3.0, ey + min_e / 3.0]
}

/// `quant_all_bands` (encode, mono or stereo). `x` holds the channels back to
/// back (`c * n0` values), `band_e` the band energies back to back
/// (`c * NB_EBANDS`). Stereo at complexity >= 8 without dual stereo resynthesises
/// and runs the theta RDO; `seed` is the CELT-layer LCG state (`st->rng`).
#[allow(clippy::too_many_arguments)]
pub fn quant_all_bands(
    c: usize,
    start: usize,
    end: usize,
    x: &mut [f32],
    band_e: &[f32],
    pulses: &[i32],
    short_blocks: bool,
    spread: usize,
    mut dual_stereo: bool,
    intensity: i32,
    tf_res: &[i32],
    total_bits: i32,
    mut balance: i32,
    enc: &mut RangeEncoder,
    lm: i32,
    coded_bands: usize,
    complexity: i32,
    seed: &mut u32,
) {
    let m = 1i32 << lm;
    let bb = if short_blocks { m } else { 1 };
    let n0 = x.len() / c;
    let theta_rdo = c == 2 && !dual_stereo && complexity >= 8;
    let resynth = theta_rdo;
    let norm_offset = m * eb(start);
    let norm_len = (m * eb(NB_EBANDS - 1) - norm_offset) as usize;
    let mut norm = crate::arch::scratch::Buf::new(if resynth { norm_len } else { 0 });
    let mut collapse_masks = [0u8; 2 * NB_EBANDS];
    let mut lowband_offset = 0usize;
    let mut update_lowband = true;
    let mut ctx = Ctx {
        enc,
        pvq: PvqScratch {
            iy: [0; 176],
            y: [0.0; PVQ_PAD],
            signx: [false; 176],
            xa: [0.0; PVQ_PAD],
            #[cfg(target_arch = "x86_64")]
            stock: crate::arch::stock_x86::PvqScratch::new(),
        },
        band_e,
        intensity,
        i: 0,
        spread,
        tf_change: 0,
        remaining_bits: 0,
        avoid_split_noise: bb > 1,
        seed: *seed,
        resynth,
        theta_round: 0,
        theta_rounded: false,
        itheta_trial: None,
        tmp: [0.0; 176],
    };
    let mut lb_scratch = [0.0f32; 176];
    let (mut ec_save, mut ec_save2) = (EncSnapshot::default(), EncSnapshot::default());
    let (mut x_save, mut y_save, mut x_save2, mut y_save2, mut norm_save2) =
        ([0.0f32; 176], [0.0f32; 176], [0.0f32; 176], [0.0f32; 176], [0.0f32; 176]);
    for i in start..end {
        ctx.i = i;
        let last = i == end - 1;
        let n = m * eb(i + 1) - m * eb(i);
        let tell = ctx.enc.tell_frac() as i32;
        if i != start {
            balance -= tell;
        }
        let remaining_bits = total_bits - tell - 1;
        ctx.remaining_bits = remaining_bits;
        let b = if i < coded_bands {
            let div = 3.min((coded_bands - i) as i32);
            let curr_balance = balance / div;
            0.max(16383.min((remaining_bits + 1).min(pulses[i] + curr_balance)))
        } else {
            0
        };
        if resynth && (m * eb(i) - n >= m * eb(start) || i == start + 1) && (update_lowband || lowband_offset == 0) {
            lowband_offset = i;
        }
        if resynth && i == start + 1 {
            // special_hybrid_folding: duplicate enough of the first band's folding
            // data to fold the second one (nothing is copied for start == 0)
            let n1 = (m * (eb(start + 1) - eb(start))) as usize;
            let n2 = (m * (eb(start + 2) - eb(start + 1))) as usize;
            if n2 > n1 {
                norm.copy_within(2 * n1 - n2..n1, n1);
            }
        }
        ctx.tf_change = tf_res[i];
        let lo = (m * eb(i)) as usize;
        let hi = lo + n as usize;
        // Collapse-mask based fill for folding.
        let mut effective_lowband: i32 = -1;
        let (mut x_cm, mut y_cm): (u32, u32);
        if lowband_offset != 0 && (spread != 3 || bb > 1 || ctx.tf_change < 0) {
            effective_lowband = 0.max(m * eb(lowband_offset) - norm_offset - n);
            let mut fold_start = lowband_offset;
            loop {
                fold_start -= 1;
                if m * eb(fold_start) <= effective_lowband + norm_offset {
                    break;
                }
            }
            let mut fold_end = lowband_offset - 1;
            loop {
                fold_end += 1;
                if !(fold_end < i && m * eb(fold_end) < effective_lowband + norm_offset + n) {
                    break;
                }
            }
            x_cm = 0;
            y_cm = 0;
            let mut fold_i = fold_start;
            loop {
                x_cm |= collapse_masks[fold_i * c] as u32;
                y_cm |= collapse_masks[fold_i * c + c - 1] as u32;
                fold_i += 1;
                if fold_i >= fold_end {
                    break;
                }
            }
        } else {
            x_cm = (1u32 << bb) - 1;
            y_cm = x_cm;
        }
        if c == 2 {
            if dual_stereo && i as i32 == intensity {
                dual_stereo = false;
            }
            let (xl, xr) = x.split_at_mut(n0);
            let (xb, yb) = (&mut xl[lo..hi], &mut xr[lo..hi]);
            if dual_stereo {
                x_cm = quant_band(&mut ctx, xb, n, b / 2, bb, None, lm, None, 1.0, None, x_cm as i32);
                y_cm = quant_band(&mut ctx, yb, n, b / 2, bb, None, lm, None, 1.0, None, y_cm as i32);
            } else if theta_rdo && (i as i32) < intensity {
                let w = channel_weights(band_e[i], band_e[NB_EBANDS + i]);
                let cm = x_cm | y_cm;
                let nu = n as usize;
                let out_start = lo - norm_offset as usize;
                let eff = effective_lowband;
                let split = out_start.min(norm.len());
                let (norm_lo, norm_hi) = norm.split_at_mut(split);
                let mut lb_pad = [0.0f32; 176];
                let lowband = folding_source(norm_lo, norm_hi, eff, nu, &mut lb_pad);
                ctx.enc.save_state(&mut ec_save);
                let ctx_save = ctx.save();
                x_save[..nu].copy_from_slice(xb);
                y_save[..nu].copy_from_slice(yb);
                ctx.theta_round = -1;
                ctx.theta_rounded = false;
                ctx.itheta_trial = None;
                x_cm = quant_band_stereo(
                    &mut ctx,
                    xb,
                    yb,
                    n,
                    b,
                    bb,
                    lowband,
                    lm,
                    if last { None } else { Some(&mut norm_hi[..nu]) },
                    Some(&mut lb_scratch),
                    cm as i32,
                );
                // Without a coded angle (qn == 1) both trials are identical and
                // trial 1 wins the tie: nothing to compare.
                if ctx.theta_rounded {
                    let cm2 = x_cm;
                    ctx.enc.save_bytes_from(&mut ec_save2, RangeEncoder::snapshot_start(&ec_save));
                    let ctx_save2 = ctx.save();
                    x_save2[..nu].copy_from_slice(xb);
                    y_save2[..nu].copy_from_slice(yb);
                    if !last {
                        norm_save2[..nu].copy_from_slice(&norm_hi[..nu]);
                    }
                    ctx.enc.restore(&ec_save);
                    ctx.load(ctx_save);
                    xb.copy_from_slice(&x_save[..nu]);
                    yb.copy_from_slice(&y_save[..nu]);
                    ctx.theta_round = 1;
                    x_cm = quant_band_stereo(
                        &mut ctx,
                        xb,
                        yb,
                        n,
                        b,
                        bb,
                        lowband,
                        lm,
                        if last { None } else { Some(&mut norm_hi[..nu]) },
                        Some(&mut lb_scratch),
                        cm as i32,
                    );
                    let target = [&x_save[..nu], &y_save[..nu]];
                    if first_trial_wins(w, target, [&x_save2[..nu], &y_save2[..nu]], [xb, yb]) {
                        x_cm = cm2;
                        ctx.enc.restore(&ec_save2);
                        ctx.load(ctx_save2);
                        xb.copy_from_slice(&x_save2[..nu]);
                        yb.copy_from_slice(&y_save2[..nu]);
                        if !last {
                            norm_hi[..nu].copy_from_slice(&norm_save2[..nu]);
                        }
                    }
                }
                y_cm = x_cm;
            } else {
                ctx.theta_round = 0;
                let out_start = lo - norm_offset as usize;
                let split = out_start.min(norm.len());
                let (norm_lo, norm_hi) = norm.split_at_mut(split);
                let mut lb_pad = [0.0f32; 176];
                let lowband = folding_source(norm_lo, norm_hi, effective_lowband, n as usize, &mut lb_pad);
                x_cm = quant_band_stereo(
                    &mut ctx,
                    xb,
                    yb,
                    n,
                    b,
                    bb,
                    lowband,
                    lm,
                    if last || !resynth { None } else { Some(&mut norm_hi[..n as usize]) },
                    if resynth { Some(&mut lb_scratch) } else { None },
                    (x_cm | y_cm) as i32,
                );
                y_cm = x_cm;
            }
        } else {
            x_cm = quant_band(&mut ctx, &mut x[lo..hi], n, b, bb, None, lm, None, 1.0, None, (x_cm | y_cm) as i32);
            y_cm = x_cm;
        }
        collapse_masks[i * c] = x_cm as u8;
        collapse_masks[i * c + c - 1] = y_cm as u8;
        balance += pulses[i] + tell;
        update_lowband = b > (n << BITRES);
        ctx.avoid_split_noise = false;
    }
    *seed = ctx.seed;
}

#[cfg(test)]
mod simd_tests {
    use super::*;

    #[test]
    fn first_trial_wins_matches_serial() {
        let mut seed = 3u32;
        for trial in 0..4000usize {
            let n = [8usize, 24, 32, 96, 176][trial % 5];
            let mut v = |s: f32| -> Vec<f32> { (0..n).map(|_| s * lcg(&mut seed)).collect() };
            let (x, y) = (v(0.2), v(0.2));
            // from far apart to equal
            let eps = [1.0f32, 1e-3, 1e-6, 1e-8, 0.0][trial / 5 % 5];
            let near = |a: &[f32], e: Vec<f32>| -> Vec<f32> { a.iter().zip(e).map(|(a, e)| a + e).collect() };
            let t0 = [near(&x, v(eps)), near(&y, v(eps))];
            let t1 = [near(&x, v(eps)), near(&y, v(eps))];
            let run = || first_trial_wins([0.7, 0.4], [&x, &y], [&t0[0], &t0[1]], [&t1[0], &t1[1]]);
            assert_eq!(run(), crate::arch::bound::without(run), "trial {trial}");
        }
    }

    /// Angles decided from bounds are the port's, and most are decided.
    #[test]
    fn angles_match_the_port() {
        let mut seed = 5u32;
        let (mut runs, mut decided) = (0, 0);
        for trial in 0..200_000usize {
            let n = [1usize, 2, 3, 4, 5, 8, 11, 12, 16, 22, 24, 32, 48, 88, 96, 144, 176][trial % 17];
            // the side from silent to as loud as the mid, some of it equal or nearly so
            let g = [1.0f32, 1.0, 0.5, 0.1, 1e-3, 1e-6, 1e-12, 1e-22, 0.0][trial / 17 % 9];
            let scale = [0.3f32, 1e-3, 1e-7, 1e-18][trial / 153 % 4];
            let mut v = |s: f32| -> Vec<f32> { (0..n).map(|_| scale * s * lcg(&mut seed)).collect() };
            let (mut x, mut y) = (v(1.0), v(g));
            if trial % 7 == 0 {
                y = x.iter().map(|x| x * (1.0 + g * 1e-3)).collect();
            }
            if trial % 11 == 0 {
                std::mem::swap(&mut x, &mut y);
            }
            let (split, stereo) = (split_itheta(&x, &y), stereo_itheta(&x, &y));
            for qn in [2, 4, 8, 16, 30, 64, 128, 256] {
                if let Some(a) = Angle::of_split(&x, &y) {
                    runs += 1;
                    if let Some(q) = a.quantised(qn) {
                        decided += 1;
                        assert_eq!(q, (split * qn + 8192) >> 14, "n {n} trial {trial} qn {qn}");
                    }
                }
            }
            if let Some(t) = Angle::of_stereo(&x, &y).and_then(Angle::itheta) {
                assert_eq!(t, stereo, "n {n} trial {trial}");
            }
        }
        assert!(decided * 100 >= runs * 99, "{decided} of {runs}");
    }

    fn lcg(seed: &mut u32) -> f32 {
        *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (*seed >> 8) as f32 / (1 << 24) as f32 - 0.5
    }

    /// The branch-free argmax and the padded AVX2 scan with vector replay pick the same pulses as the scalar search,
    /// for every band size CELT uses, sparse to dense K, exact ties and ulp-level near-ties included.
    #[test]
    fn pvq_search_avx2_matches_scalar() {
        let mut seed = 11u32;
        let mut small = 0;
        for n in 2usize..=176 {
            for trial in 0..if n <= 24 { 2000 } else { 40 } {
                let k = [1i32, 2, 3, 5, 8, (n / 2) as i32, n as i32, 2 * n as i32 + 5, 40, 128][trial % 10].max(1);
                let x0: Vec<f32> = (0..n)
                    .map(|j| match trial % 5 {
                        0 => lcg(&mut seed),
                        1 => {
                            if j % 3 == 0 {
                                0.25
                            } else {
                                -0.25
                            }
                        } // exact ties
                        2 => (lcg(&mut seed) * 4.0).round() * 0.125, // many equal magnitudes
                        // near-ties: magnitudes a few ulp apart, where the serial compare is not
                        // transitive and the branch-free argmax must hand over to the scan
                        3 => 0.3 * (1.0 + (j % 5) as f32 * f32::EPSILON) * if j % 2 == 0 { 1.0 } else { -1.0 },
                        _ => {
                            if j == trial % n {
                                1.0
                            } else {
                                1e-6 * lcg(&mut seed)
                            }
                        }
                    })
                    .collect();
                let run = |simd: bool| {
                    let mut x = x0.clone();
                    let mut iy = vec![0i32; n];
                    let (mut y, mut signx, mut xa) = ([0.0f32; PVQ_PAD], [false; 176], [0.0f32; PVQ_PAD]);
                    let yy = op_pvq_search_impl(&mut x, &mut iy, k, &mut y, &mut signx, &mut xa, simd);
                    (iy, yy.to_bits())
                };
                let port = run(false);
                assert_eq!(run(true), port, "n {n} k {k} trial {trial}");
                {
                    let mut iy = [0i32; 176];
                    if let Some(yy) = crate::celt::pvq_small::search(&x0, &mut iy, k) {
                        assert_eq!((iy[..n].to_vec(), yy.to_bits()), port, "small, n {n} k {k} trial {trial}");
                        small += 1;
                    }
                }
            }
        }
        // where there is a kernel for them, the short vectors have to be decided there
        #[cfg(target_arch = "x86_64")]
        let kernel = crate::arch::cpu::avx2();
        #[cfg(target_arch = "aarch64")]
        let kernel = crate::arch::cpu::neon();
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let kernel = false;
        assert!(!kernel || small > 12000, "{small}");
    }
}
