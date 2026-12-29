//! Tonality / music analysis (`src/analysis.c`, `src/mlp.c`), float build,
//! 48 kHz input only. Operation-for-operation port so that the `AnalysisInfo`
//! it produces (which steers several CELT decisions at complexity >= 7) is
//! bit-identical to libopus.

pub(crate) mod tables;


use crate::analysis::tables::*;
use crate::arch::mathops::{max32, min32};
use crate::celt::mdct::{opus_fft480, Cpx};

pub const NB_TBANDS: usize = 18;
const NB_FRAMES: usize = 8;
const ANALYSIS_BUF_SIZE: usize = 720;
const DETECT_SIZE: usize = 100;
pub const LEAK_BANDS: usize = 19;
const NB_TONAL_SKIP_BANDS: usize = 9;
const TRANSITION_PENALTY: f32 = 10.0;
const MAX_NEURONS: usize = 32;
const M_PI: f64 = 3.1415926535897931;
const LEAKAGE_OFFSET: f32 = 2.5;
const LEAKAGE_SLOPE: f32 = 2.0;

#[derive(Clone, Copy, Default, Debug)]
pub struct AnalysisInfo {
    pub valid: bool,
    pub tonality: f32,
    pub tonality_slope: f32,
    pub noisiness: f32,
    pub activity: f32,
    pub music_prob: f32,
    pub music_prob_min: f32,
    pub music_prob_max: f32,
    pub bandwidth: i32,
    pub activity_probability: f32,
    pub max_pitch_ratio: f32,
    pub leak_boost: [u8; LEAK_BANDS],
}

pub struct TonalityAnalysis {
    angle: [f32; 240],
    d_angle: [f32; 240],
    d2_angle: [f32; 240],
    inmem: [f32; ANALYSIS_BUF_SIZE],
    mem_fill: usize,
    prev_band_tonality: [f32; NB_TBANDS],
    prev_tonality: f32,
    prev_bandwidth: i32,
    e: [[f32; NB_TBANDS]; NB_FRAMES],
    log_e: [[f32; NB_TBANDS]; NB_FRAMES],
    low_e: [f32; NB_TBANDS],
    high_e: [f32; NB_TBANDS],
    mean_e: [f32; NB_TBANDS + 1],
    mem: [f32; 32],
    cmean: [f32; 8],
    std: [f32; 9],
    e_tracker: f32,
    low_e_count: f32,
    e_count: usize,
    count: i32,
    analysis_offset: i32,
    write_pos: usize,
    read_pos: usize,
    read_subframe: i32,
    hp_ener_accum: f32,
    initialized: bool,
    rnn_state: [f32; MAX_NEURONS],
    downmix_state: [f32; 3],
    info: Vec<AnalysisInfo>,
}

impl Default for TonalityAnalysis {
    fn default() -> Self {
        Self::new()
    }
}

// ---- MLP (`mlp.c`) ----

/// `tansig_approx`; `fma`: stock arm64 mode (its `fmadd` macro is a fused multiply-add there).
fn tansig_f(x: f32, fma: bool) -> f32 {
    const N0: f32 = 952.52801514;
    const N1: f32 = 96.39235687;
    const N2: f32 = 0.60863042;
    const D0: f32 = 952.72399902;
    const D1: f32 = 413.36801147;
    const D2: f32 = 11.88600922;
    let x2 = x * x;
    let mad = |a: f32, b: f32, c: f32| crate::arch::mathops::madd(a, b, c, fma);
    let num = mad(mad(N2, x2, N1), x2, N0);
    let den = mad(mad(D2, x2, D1), x2, D0);
    let num = num * x / den;
    max32(-1.0, min32(1.0, num))
}

fn sigmoid_approx(x: f32, fma: bool) -> f32 {
    crate::arch::mathops::madd(0.5f32, tansig_f(0.5f32 * x, fma), 0.5f32, fma)
}

/// `gemm_accum`; `F`: stock arm64 mode (each `out += w*x` fused).
fn gemm_accum_f<const F: bool>(
    out: &mut [f32],
    weights: &[i8],
    rows: usize,
    cols: usize,
    col_stride: usize,
    x: &[f32],
) {
    #[cfg(target_arch = "x86_64")]
    if !F && cols > 0 && crate::arch::cpu::avx2() {
        // SAFETY: AVX2 was detected; the slices are checked inside.
        return unsafe { gemm_accum_avx2(out, weights, rows, cols, col_stride, x) };
    }
    #[cfg(target_arch = "aarch64")]
    if cols > 0 && crate::arch::cpu::neon() {
        // SAFETY: NEON is baseline; the slices are checked inside.
        return unsafe { gemm_accum_neon::<F>(out, weights, rows, cols, col_stride, x) };
    }
    let fma = F;
    for i in 0..rows {
        for j in 0..cols {
            out[i] = crate::arch::mathops::madd(weights[j * col_stride + i] as f32, x[j], out[i], fma);
        }
    }
}

/// `gemm_accum`, eight outputs side by side: each one adds the same products in the same order as the
/// scalar loop, so the bits are the same.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gemm_accum_avx2(out: &mut [f32], weights: &[i8], rows: usize, cols: usize, col_stride: usize, x: &[f32]) {
    use std::arch::x86_64::*;
    let (out, x) = (&mut out[..rows], &x[..cols]);
    assert!(cols > 0 && weights.len() >= (cols - 1) * col_stride + rows);
    let mut i = 0;
    while i + 8 <= rows {
        let mut acc = _mm256_loadu_ps(out.as_ptr().add(i));
        for (j, &xj) in x.iter().enumerate() {
            let w = _mm_loadl_epi64(weights.as_ptr().add(j * col_stride + i) as *const __m128i);
            let w = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(w, _mm256_set1_ps(xj)));
        }
        _mm256_storeu_ps(out.as_mut_ptr().add(i), acc);
        i += 8;
    }
    for i in i..rows {
        for (j, &xj) in x.iter().enumerate() {
            out[i] += weights[j * col_stride + i] as f32 * xj;
        }
    }
}

/// `gemm_accum_avx2` on NEON, 24 outputs side by side (the GRU has 24), then eight; with `F` each
/// lane fuses its multiply and add as the scalar loop does.
#[cfg(target_arch = "aarch64")]
unsafe fn gemm_accum_neon<const F: bool>(
    out: &mut [f32],
    weights: &[i8],
    rows: usize,
    cols: usize,
    col_stride: usize,
    x: &[f32],
) {
    let (out, x) = (&mut out[..rows], &x[..cols]);
    assert!(cols > 0 && weights.len() >= (cols - 1) * col_stride + rows);
    let mut i = 0;
    while i + 24 <= rows {
        gemm_block_neon::<F, 3>(out.as_mut_ptr().add(i), weights.as_ptr().add(i), col_stride, x);
        i += 24;
    }
    while i + 8 <= rows {
        gemm_block_neon::<F, 1>(out.as_mut_ptr().add(i), weights.as_ptr().add(i), col_stride, x);
        i += 8;
    }
    for i in i..rows {
        for (j, &xj) in x.iter().enumerate() {
            out[i] = crate::arch::mathops::madd(weights[j * col_stride + i] as f32, xj, out[i], F);
        }
    }
}

/// `8 * N` outputs of `gemm_accum_neon`: reads and writes that many at `out`, and reads that many
/// weights at `w + j * col_stride` for each `x[j]`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn gemm_block_neon<const F: bool, const N: usize>(out: *mut f32, w: *const i8, col_stride: usize, x: &[f32]) {
    use std::arch::aarch64::*;
    let add = |acc: float32x4_t, w: float32x4_t, x: float32x4_t| {
        if F {
            vfmaq_f32(acc, w, x)
        } else {
            vaddq_f32(acc, vmulq_f32(w, x))
        }
    };
    let mut lo = [vdupq_n_f32(0.0); N];
    let mut hi = lo;
    for k in 0..N {
        lo[k] = vld1q_f32(out.add(8 * k));
        hi[k] = vld1q_f32(out.add(8 * k + 4));
    }
    for (j, &xj) in x.iter().enumerate() {
        let xj = vdupq_n_f32(xj);
        for k in 0..N {
            let w = vmovl_s8(vld1_s8(w.add(j * col_stride + 8 * k)));
            lo[k] = add(lo[k], vcvtq_f32_s32(vmovl_s16(vget_low_s16(w))), xj);
            hi[k] = add(hi[k], vcvtq_f32_s32(vmovl_high_s16(w)), xj);
        }
    }
    for k in 0..N {
        vst1q_f32(out.add(8 * k), lo[k]);
        vst1q_f32(out.add(8 * k + 4), hi[k]);
    }
}

const WEIGHTS_SCALE: f32 = 1.0 / 128.0;

fn compute_dense(bias: &[i8], w: &[i8], m: usize, n: usize, sigmoid: bool, output: &mut [f32], input: &[f32]) {
    if crate::arch::stock_x86::arm_fma() {
        compute_dense_f::<true>(bias, w, m, n, sigmoid, output, input)
    } else {
        compute_dense_f::<false>(bias, w, m, n, sigmoid, output, input)
    }
}

/// `compute_dense` with stock arm64 mode (`F`) chosen once per call, so exact mode runs the plain loops.
fn compute_dense_f<const F: bool>(
    bias: &[i8],
    w: &[i8],
    m: usize,
    n: usize,
    sigmoid: bool,
    output: &mut [f32],
    input: &[f32],
) {
    let fma = F;
    for i in 0..n {
        output[i] = bias[i] as f32;
    }
    gemm_accum_f::<F>(output, w, n, m, n, input);
    for i in 0..n {
        output[i] *= WEIGHTS_SCALE;
    }
    for i in 0..n {
        output[i] = if sigmoid { sigmoid_approx(output[i], fma) } else { tansig_f(output[i], fma) };
    }
}

fn compute_gru(state: &mut [f32], input: &[f32]) {
    if crate::arch::stock_x86::arm_fma() {
        compute_gru_f::<true>(state, input)
    } else {
        compute_gru_f::<false>(state, input)
    }
}

/// `compute_gru` with stock arm64 mode (`F`) chosen once per call, so exact mode runs the plain loops.
fn compute_gru_f<const F: bool>(state: &mut [f32], input: &[f32]) {
    let fma = F;
    let (m, n) = (32usize, 24usize);
    let stride = 3 * n;
    let (bias, w, rw) = (&LAYER1_BIAS[..], &LAYER1_WEIGHTS[..], &LAYER1_RECUR_WEIGHTS[..]);
    let (mut z, mut r, mut h, mut tmp) =
        ([0f32; MAX_NEURONS], [0f32; MAX_NEURONS], [0f32; MAX_NEURONS], [0f32; MAX_NEURONS]);
    for i in 0..n {
        z[i] = bias[i] as f32;
    }
    gemm_accum_f::<F>(&mut z, w, n, m, stride, input);
    gemm_accum_f::<F>(&mut z, rw, n, n, stride, state);
    for i in 0..n {
        z[i] = sigmoid_approx(WEIGHTS_SCALE * z[i], fma);
    }
    for i in 0..n {
        r[i] = bias[n + i] as f32;
    }
    gemm_accum_f::<F>(&mut r, &w[n..], n, m, stride, input);
    gemm_accum_f::<F>(&mut r, &rw[n..], n, n, stride, state);
    for i in 0..n {
        r[i] = sigmoid_approx(WEIGHTS_SCALE * r[i], fma);
    }
    for i in 0..n {
        h[i] = bias[2 * n + i] as f32;
    }
    for i in 0..n {
        tmp[i] = state[i] * r[i];
    }
    gemm_accum_f::<F>(&mut h, &w[2 * n..], n, m, stride, input);
    gemm_accum_f::<F>(&mut h, &rw[2 * n..], n, n, stride, &tmp);
    for i in 0..n {
        h[i] = crate::arch::mathops::madd(z[i], state[i], (1.0f32 - z[i]) * tansig_f(WEIGHTS_SCALE * h[i], fma), fma);
    }
    state[..n].copy_from_slice(&h[..n]);
}

// ---- helpers ----

/// `fast_atan2f`; with `F` as clang builds it for arm64 (`y2 + c*x2` fused).
#[inline(always)]
fn fast_atan2f_f<const F: bool>(y: f32, x: f32) -> f32 {
    const CA: f32 = 0.43157974;
    const CB: f32 = 0.67848403;
    const CC: f32 = 0.08595542;
    let mad = |a: f32, b: f32, c: f32| crate::arch::mathops::madd(a, b, c, F);
    let ce: f32 = (3.1415926535897931f64 as f32) / 2.0;
    let x2 = x * x;
    let y2 = y * y;
    if x2 + y2 < 1e-18f32 {
        return 0.0;
    }
    if x2 < y2 {
        let den = mad(CB, x2, y2) * mad(CC, x2, y2);
        -x * y * mad(CA, x2, y2) / den + (if y < 0.0 { -ce } else { ce })
    } else {
        let den = mad(CB, y2, x2) * mad(CC, y2, x2);
        x * y * mad(CA, y2, x2) / den + (if y < 0.0 { -ce } else { ce }) - (if x * y < 0.0 { -ce } else { ce })
    }
}

/// The per-bin phase/tonality loop of `tonality_analysis` for bins `first..240`.
#[allow(clippy::too_many_arguments)]
fn tonality_bins(
    out: &[Cpx; 480],
    angle_st: &mut [f32; 240],
    d_angle_st: &mut [f32; 240],
    d2_angle_st: &mut [f32; 240],
    tonality: &mut [f32; 240],
    noisiness: &mut [f32; 240],
    tonality2: &mut [f32; 240],
    pi4: f32,
    half_over_pi: f32,
    first: usize,
) {
    if crate::arch::stock_x86::arm_fma() {
        tonality_bins_f::<true>(
            out,
            angle_st,
            d_angle_st,
            d2_angle_st,
            tonality,
            noisiness,
            tonality2,
            pi4,
            half_over_pi,
            first,
        )
    } else {
        tonality_bins_f::<false>(
            out,
            angle_st,
            d_angle_st,
            d2_angle_st,
            tonality,
            noisiness,
            tonality2,
            pi4,
            half_over_pi,
            first,
        )
    }
}

/// `F`: stock arm64 mode (clang fuses `1 + k*avg_mod` and the atan2 denominators; the loop is
/// scalar there).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn tonality_bins_f<const F: bool>(
    out: &[Cpx; 480],
    angle_st: &mut [f32; 240],
    d_angle_st: &mut [f32; 240],
    d2_angle_st: &mut [f32; 240],
    tonality: &mut [f32; 240],
    noisiness: &mut [f32; 240],
    tonality2: &mut [f32; 240],
    pi4: f32,
    half_over_pi: f32,
    first: usize,
) {
    const N: usize = 480;
    for i in first..240 {
        let x1r = out[i].r + out[N - i].r;
        let x1i = out[i].i - out[N - i].i;
        let x2r = out[i].i + out[N - i].i;
        let x2i = out[N - i].r - out[i].r;
        let angle = half_over_pi * fast_atan2f_f::<F>(x1i, x1r);
        let d_angle = angle - angle_st[i];
        let d2_angle = d_angle - d_angle_st[i];
        let angle2 = half_over_pi * fast_atan2f_f::<F>(x2i, x2r);
        let d_angle2 = angle2 - angle;
        let d2_angle2 = d_angle2 - d_angle;
        let mut mod1 = d2_angle - float2int(d2_angle) as f32;
        noisiness[i] = mod1.abs();
        mod1 *= mod1;
        mod1 *= mod1;
        let mut mod2 = d2_angle2 - float2int(d2_angle2) as f32;
        noisiness[i] += mod2.abs();
        mod2 *= mod2;
        mod2 *= mod2;
        // `+ 2*mod2` is exact either way
        let avg_mod = 0.25f32 * (d2_angle_st[i] + mod1 + 2.0f32 * mod2);
        let k = 40.0f32 * 16.0f32 * pi4;
        tonality[i] = 1.0f32 / crate::arch::mathops::madd(k, avg_mod, 1.0f32, F) - 0.015f32;
        tonality2[i] = 1.0f32 / crate::arch::mathops::madd(k, mod2, 1.0f32, F) - 0.015f32;
        angle_st[i] = angle2;
        d_angle_st[i] = d_angle2;
        d2_angle_st[i] = mod2;
    }
}

/// The per-bin phase/tonality loop of `tonality_analysis` (bins `1..`) eight
/// bins at a time. Each lane performs the scalar code's operations in its
/// order: `fast_atan2f` evaluates both branches with the same expressions and
/// selects, divisions are IEEE `divps`, and `float2int` is `cvtps2dq` (round to
/// nearest even, the scalar `lrint`); a block where that conversion overflows
/// (NaN or huge input) is left to the scalar loop, which uses the saturating
/// conversion. Returns the first bin left to the scalar loop.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn tonality_bins_avx2(
    out: &[Cpx; 480],
    angle_st: &mut [f32; 240],
    d_angle_st: &mut [f32; 240],
    d2_angle_st: &mut [f32; 240],
    tonality: &mut [f32; 240],
    noisiness: &mut [f32; 240],
    tonality2: &mut [f32; 240],
    pi4: f32,
    half_over_pi: f32,
) -> usize {
    use std::arch::x86_64::*;
    const N: usize = 480;
    #[inline(always)]
    unsafe fn deint(p: *const f32) -> (__m256, __m256) {
        // 8 complex values at p -> (re[0..8], im[0..8])
        let a = _mm256_loadu_ps(p);
        let b = _mm256_loadu_ps(p.add(8));
        let re = _mm256_shuffle_ps::<0x88>(a, b);
        let im = _mm256_shuffle_ps::<0xDD>(a, b);
        (
            _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(re))),
            _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(im))),
        )
    }
    #[inline(always)]
    unsafe fn atan2(y: __m256, x: __m256) -> __m256 {
        const CA: f32 = 0.43157974;
        const CB: f32 = 0.67848403;
        const CC: f32 = 0.08595542;
        let ce = _mm256_set1_ps((3.1415926535897931f64 as f32) / 2.0);
        let zero = _mm256_setzero_ps();
        let x2 = _mm256_mul_ps(x, x);
        let y2 = _mm256_mul_ps(y, y);
        let tiny = _mm256_cmp_ps::<_CMP_LT_OQ>(_mm256_add_ps(x2, y2), _mm256_set1_ps(1e-18));
        let sel_a = _mm256_cmp_ps::<_CMP_LT_OQ>(x2, y2);
        let neg_y = _mm256_cmp_ps::<_CMP_LT_OQ>(y, zero);
        let ce_y = _mm256_blendv_ps(ce, _mm256_sub_ps(zero, ce), neg_y);
        let xy = _mm256_mul_ps(x, y);
        // x2 < y2: -x * y * (y2 + CA * x2) / den + (y < 0 ? -ce : ce)
        let den_a = _mm256_mul_ps(
            _mm256_add_ps(y2, _mm256_mul_ps(_mm256_set1_ps(CB), x2)),
            _mm256_add_ps(y2, _mm256_mul_ps(_mm256_set1_ps(CC), x2)),
        );
        let nx = _mm256_xor_ps(x, _mm256_set1_ps(-0.0));
        let num_a = _mm256_mul_ps(_mm256_mul_ps(nx, y), _mm256_add_ps(y2, _mm256_mul_ps(_mm256_set1_ps(CA), x2)));
        let ra = _mm256_add_ps(_mm256_div_ps(num_a, den_a), ce_y);
        // else: x * y * (x2 + CA * y2) / den + (y < 0 ? -ce : ce) - (x * y < 0 ? -ce : ce)
        let den_b = _mm256_mul_ps(
            _mm256_add_ps(x2, _mm256_mul_ps(_mm256_set1_ps(CB), y2)),
            _mm256_add_ps(x2, _mm256_mul_ps(_mm256_set1_ps(CC), y2)),
        );
        let num_b = _mm256_mul_ps(xy, _mm256_add_ps(x2, _mm256_mul_ps(_mm256_set1_ps(CA), y2)));
        let ce_xy = _mm256_blendv_ps(ce, _mm256_sub_ps(zero, ce), _mm256_cmp_ps::<_CMP_LT_OQ>(xy, zero));
        let rb = _mm256_sub_ps(_mm256_add_ps(_mm256_div_ps(num_b, den_b), ce_y), ce_xy);
        let r = _mm256_blendv_ps(rb, ra, sel_a);
        _mm256_blendv_ps(r, zero, tiny)
    }
    let rev = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let hop = _mm256_set1_ps(half_over_pi);
    let k = _mm256_set1_ps(40.0f32 * 16.0f32 * pi4);
    let one = _mm256_set1_ps(1.0);
    let c015 = _mm256_set1_ps(0.015);
    let quarter = _mm256_set1_ps(0.25);
    let two = _mm256_set1_ps(2.0);
    let ovf = _mm256_set1_epi32(i32::MIN);
    let base = out.as_ptr() as *const f32;
    let mut i = 1usize;
    while i + 8 <= 240 {
        let (ar, ai) = deint(base.add(2 * i));
        // out[N - i - 7 ..= N - i], reversed so that lane l holds out[N - (i + l)]
        let (br, bi) = deint(base.add(2 * (N - i - 7)));
        let br = _mm256_permutevar8x32_ps(br, rev);
        let bi = _mm256_permutevar8x32_ps(bi, rev);
        let x1r = _mm256_add_ps(ar, br);
        let x1i = _mm256_sub_ps(ai, bi);
        let x2r = _mm256_add_ps(ai, bi);
        let x2i = _mm256_sub_ps(br, ar);
        let angle = _mm256_mul_ps(hop, atan2(x1i, x1r));
        let d_angle = _mm256_sub_ps(angle, _mm256_loadu_ps(angle_st.as_ptr().add(i)));
        let d2_angle = _mm256_sub_ps(d_angle, _mm256_loadu_ps(d_angle_st.as_ptr().add(i)));
        let angle2 = _mm256_mul_ps(hop, atan2(x2i, x2r));
        let d_angle2 = _mm256_sub_ps(angle2, angle);
        let d2_angle2 = _mm256_sub_ps(d_angle2, d_angle);
        let i1 = _mm256_cvtps_epi32(d2_angle);
        let i2 = _mm256_cvtps_epi32(d2_angle2);
        let bad = _mm256_or_si256(_mm256_cmpeq_epi32(i1, ovf), _mm256_cmpeq_epi32(i2, ovf));
        if _mm256_movemask_epi8(bad) != 0 {
            return i;
        }
        let mut mod1 = _mm256_sub_ps(d2_angle, _mm256_cvtepi32_ps(i1));
        let nz1 = _mm256_and_ps(mod1, abs_mask);
        mod1 = _mm256_mul_ps(mod1, mod1);
        mod1 = _mm256_mul_ps(mod1, mod1);
        let mut mod2 = _mm256_sub_ps(d2_angle2, _mm256_cvtepi32_ps(i2));
        let nz = _mm256_add_ps(nz1, _mm256_and_ps(mod2, abs_mask));
        mod2 = _mm256_mul_ps(mod2, mod2);
        mod2 = _mm256_mul_ps(mod2, mod2);
        let d2_old = _mm256_loadu_ps(d2_angle_st.as_ptr().add(i));
        let avg_mod = _mm256_mul_ps(quarter, _mm256_add_ps(_mm256_add_ps(d2_old, mod1), _mm256_mul_ps(two, mod2)));
        let t1 = _mm256_sub_ps(_mm256_div_ps(one, _mm256_add_ps(one, _mm256_mul_ps(k, avg_mod))), c015);
        let t2 = _mm256_sub_ps(_mm256_div_ps(one, _mm256_add_ps(one, _mm256_mul_ps(k, mod2))), c015);
        _mm256_storeu_ps(noisiness.as_mut_ptr().add(i), nz);
        _mm256_storeu_ps(tonality.as_mut_ptr().add(i), t1);
        _mm256_storeu_ps(tonality2.as_mut_ptr().add(i), t2);
        _mm256_storeu_ps(angle_st.as_mut_ptr().add(i), angle2);
        _mm256_storeu_ps(d_angle_st.as_mut_ptr().add(i), d_angle2);
        _mm256_storeu_ps(d2_angle_st.as_mut_ptr().add(i), mod2);
        i += 8;
    }
    i
}

/// NEON counterpart of `tonality_bins_avx2`, 4 bins at a time, same per-lane
/// operations (no FMLA, IEEE `fdiv`, `fcvtns` = round half to even). A block
/// with a value that conversion cannot represent is left to the scalar loop.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn tonality_bins_neon(
    out: &[Cpx; 480],
    angle_st: &mut [f32; 240],
    d_angle_st: &mut [f32; 240],
    d2_angle_st: &mut [f32; 240],
    tonality: &mut [f32; 240],
    noisiness: &mut [f32; 240],
    tonality2: &mut [f32; 240],
    pi4: f32,
    half_over_pi: f32,
) -> usize {
    use std::arch::aarch64::*;
    const N: usize = 480;
    #[inline(always)]
    unsafe fn rev(v: float32x4_t) -> float32x4_t {
        let v = vrev64q_f32(v);
        vextq_f32::<2>(v, v)
    }
    #[inline(always)]
    unsafe fn atan2(y: float32x4_t, x: float32x4_t) -> float32x4_t {
        const CA: f32 = 0.43157974;
        const CB: f32 = 0.67848403;
        const CC: f32 = 0.08595542;
        let ce = vdupq_n_f32((3.1415926535897931f64 as f32) / 2.0);
        let nce = vnegq_f32(ce);
        let zero = vdupq_n_f32(0.0);
        let x2 = vmulq_f32(x, x);
        let y2 = vmulq_f32(y, y);
        let tiny = vcltq_f32(vaddq_f32(x2, y2), vdupq_n_f32(1e-18));
        let sel_a = vcltq_f32(x2, y2);
        let ce_y = vbslq_f32(vcltq_f32(y, zero), nce, ce);
        let xy = vmulq_f32(x, y);
        let den_a =
            vmulq_f32(vaddq_f32(y2, vmulq_f32(vdupq_n_f32(CB), x2)), vaddq_f32(y2, vmulq_f32(vdupq_n_f32(CC), x2)));
        let num_a = vmulq_f32(vmulq_f32(vnegq_f32(x), y), vaddq_f32(y2, vmulq_f32(vdupq_n_f32(CA), x2)));
        let ra = vaddq_f32(vdivq_f32(num_a, den_a), ce_y);
        let den_b =
            vmulq_f32(vaddq_f32(x2, vmulq_f32(vdupq_n_f32(CB), y2)), vaddq_f32(x2, vmulq_f32(vdupq_n_f32(CC), y2)));
        let num_b = vmulq_f32(xy, vaddq_f32(x2, vmulq_f32(vdupq_n_f32(CA), y2)));
        let ce_xy = vbslq_f32(vcltq_f32(xy, zero), nce, ce);
        let rb = vsubq_f32(vaddq_f32(vdivq_f32(num_b, den_b), ce_y), ce_xy);
        vbslq_f32(tiny, zero, vbslq_f32(sel_a, ra, rb))
    }
    // SAFETY: NEON is baseline; bins i..i+4 and N-i-3..=N-i stay inside `out`
    // (i >= 1, i + 4 <= 240), and every state array has 240 entries.
    unsafe {
        let hop = vdupq_n_f32(half_over_pi);
        let k = vdupq_n_f32(40.0f32 * 16.0f32 * pi4);
        let one = vdupq_n_f32(1.0);
        let c015 = vdupq_n_f32(0.015);
        let quarter = vdupq_n_f32(0.25);
        let two = vdupq_n_f32(2.0);
        let lim = vdupq_n_f32(2147483648.0);
        let base = out.as_ptr() as *const f32;
        let mut i = 1usize;
        while i + 4 <= 240 {
            let float32x4x2_t(ar, ai) = vld2q_f32(base.add(2 * i));
            let float32x4x2_t(br, bi) = vld2q_f32(base.add(2 * (N - i - 3)));
            let (br, bi) = (rev(br), rev(bi));
            let x1r = vaddq_f32(ar, br);
            let x1i = vsubq_f32(ai, bi);
            let x2r = vaddq_f32(ai, bi);
            let x2i = vsubq_f32(br, ar);
            let angle = vmulq_f32(hop, atan2(x1i, x1r));
            let d_angle = vsubq_f32(angle, vld1q_f32(angle_st.as_ptr().add(i)));
            let d2_angle = vsubq_f32(d_angle, vld1q_f32(d_angle_st.as_ptr().add(i)));
            let angle2 = vmulq_f32(hop, atan2(x2i, x2r));
            let d_angle2 = vsubq_f32(angle2, angle);
            let d2_angle2 = vsubq_f32(d_angle2, d_angle);
            // |v| < 2^31 is false for NaN and for values that do not fit an i32
            let ok = vandq_u32(vcaltq_f32(d2_angle, lim), vcaltq_f32(d2_angle2, lim));
            if vminvq_u32(ok) == 0 {
                return i;
            }
            let mut mod1 = vsubq_f32(d2_angle, vcvtq_f32_s32(vcvtnq_s32_f32(d2_angle)));
            let nz1 = vabsq_f32(mod1);
            mod1 = vmulq_f32(mod1, mod1);
            mod1 = vmulq_f32(mod1, mod1);
            let mut mod2 = vsubq_f32(d2_angle2, vcvtq_f32_s32(vcvtnq_s32_f32(d2_angle2)));
            let nz = vaddq_f32(nz1, vabsq_f32(mod2));
            mod2 = vmulq_f32(mod2, mod2);
            mod2 = vmulq_f32(mod2, mod2);
            let d2_old = vld1q_f32(d2_angle_st.as_ptr().add(i));
            let avg_mod = vmulq_f32(quarter, vaddq_f32(vaddq_f32(d2_old, mod1), vmulq_f32(two, mod2)));
            let t1 = vsubq_f32(vdivq_f32(one, vaddq_f32(one, vmulq_f32(k, avg_mod))), c015);
            let t2 = vsubq_f32(vdivq_f32(one, vaddq_f32(one, vmulq_f32(k, mod2))), c015);
            vst1q_f32(noisiness.as_mut_ptr().add(i), nz);
            vst1q_f32(tonality.as_mut_ptr().add(i), t1);
            vst1q_f32(tonality2.as_mut_ptr().add(i), t2);
            vst1q_f32(angle_st.as_mut_ptr().add(i), angle2);
            vst1q_f32(d_angle_st.as_mut_ptr().add(i), d_angle2);
            vst1q_f32(d2_angle_st.as_mut_ptr().add(i), mod2);
            i += 4;
        }
        i
    }
}

/// `float2int` = `lrintf` (round half to even).
#[inline(always)]
fn float2int(x: f32) -> i32 {
    crate::arch::mathops::round_even_sat(x)
}

/// `downmix_float` (c2 = -2: sum of all channels) with the +/-6 dBFS cap.
fn downmix_float(x: &[f32], y: &mut [f32], subframe: usize, offset: usize, c1: usize, c: usize) {
    for j in 0..subframe {
        y[j] = x[(j + offset) * c + c1] * 32768.0f32;
    }
    for ch in 1..c {
        for j in 0..subframe {
            y[j] += x[(j + offset) * c + ch] * 32768.0f32;
        }
    }
    for v in y.iter_mut().take(subframe) {
        if *v < -65536.0f32 {
            *v = -65536.0f32;
        }
        if *v > 65536.0f32 {
            *v = 65536.0f32;
        }
        if *v != *v {
            *v = 0.0;
        }
    }
}

/// `downmix_float` (channel 0 plus the others, scaled, limited, halved for stereo) fused into
/// `silk_resampler_down2_hp`: each input sample is down-mixed where the resampler reads it, so
/// there is no intermediate buffer. Same operations in the same order as the two-pass code, so
/// the same bits. `src` holds `C` interleaved channels; returns the raw high-pass energy.
#[inline]
fn downmix_resample_f<const C: usize, const F: bool>(src: &[f32], out: &mut [f32], s: &mut [f32; 3]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    if crate::arch::cpu::neon() {
        return downmix_resample_neon::<C, F>(src, out, s);
    }
    downmix_resample_scalar::<C, F>(src, out, s)
}

/// `downmix_float` for 4 samples at a time on NEON (`C` interleaved channels at `src`, which holds
/// `4 * C` values): the scalar `dm`'s operations in the same order (channel products added in
/// channel order, the +/-65536 clamp and NaN -> 0 by compare and select, so -0.0, infinities and
/// NaN behave alike), then the halving for stereo.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn dm4_neon<const C: usize>(src: *const f32) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let k = vdupq_n_f32(32768.0);
    let mut y = if C == 2 {
        let float32x4x2_t(l, r) = vld2q_f32(src);
        vaddq_f32(vmulq_f32(l, k), vmulq_f32(r, k))
    } else {
        vmulq_f32(vld1q_f32(src), k)
    };
    let (lo, hi) = (vdupq_n_f32(-65536.0), vdupq_n_f32(65536.0));
    y = vbslq_f32(vcltq_f32(y, lo), lo, y);
    y = vbslq_f32(vcgtq_f32(y, hi), hi, y);
    y = vbslq_f32(vceqq_f32(y, y), y, vdupq_n_f32(0.0));
    if C == 2 {
        vmulq_f32(y, vdupq_n_f32(0.5))
    } else {
        y
    }
}

/// [`downmix_resample_scalar`] with the down-mix done 4 samples at a time into a small buffer; the
/// allpass chains then run on it unchanged (they are serial, the down-mix is not).
#[cfg(target_arch = "aarch64")]
fn downmix_resample_neon<const C: usize, const F: bool>(src: &[f32], out: &mut [f32], s: &mut [f32; 3]) -> f32 {
    use std::arch::aarch64::*;
    const BLK: usize = 128; // input samples per block (64 outputs)
    let nin = src.len() / C;
    let nout = (nin / 2).min(out.len());
    let [mut s0, mut s1, mut s2] = *s;
    let mut hp_ener = 0.0f32;
    let mut tmp = [0.0f32; BLK];
    let mut k0 = 0;
    while k0 < nout {
        let nk = (nout - k0).min(BLK / 2);
        let n = 2 * nk;
        let blk = &src[2 * k0 * C..(2 * k0 + n) * C];
        let mut j = 0;
        // SAFETY: NEON is baseline; each step reads 4 * C values at j * C + 4 * C <= n * C and
        // writes 4 values at j + 4 <= n <= BLK.
        unsafe {
            while j + 4 <= n {
                vst1q_f32(tmp.as_mut_ptr().add(j), dm4_neon::<C>(blk.as_ptr().add(j * C)));
                j += 4;
            }
        }
        for j in j..n {
            tmp[j] = dm_one::<C>(&blk[j * C..(j + 1) * C]);
        }
        for (o, q) in out[k0..k0 + nk].iter_mut().zip(tmp[..n].chunks_exact(2)) {
            let in32 = q[0];
            let y = in32 - s0;
            let x = 0.6074371f32 * y;
            let mut out32 = s0 + x;
            s0 = in32 + x;
            let mut out32_hp = out32;
            let in32 = q[1];
            let y = in32 - s1;
            let x = 0.15063f32 * y;
            out32 += s1;
            out32 += x;
            s1 = in32 + x;
            let y = -in32 - s2;
            let x = 0.15063f32 * y;
            out32_hp += s2;
            out32_hp += x;
            s2 = -in32 + x;
            hp_ener = crate::arch::mathops::madd(out32_hp, out32_hp, hp_ener, F);
            *o = 0.5f32 * out32;
        }
        k0 += nk;
    }
    *s = [s0, s1, s2];
    hp_ener
}

/// One down-mixed sample from `C` interleaved channels (the scalar reference of `dm4_neon`).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn dm_one<const C: usize>(v: &[f32]) -> f32 {
    let mut y = v[0] * 32768.0f32;
    for &x in &v[1..C] {
        y += x * 32768.0f32;
    }
    if y < -65536.0f32 {
        y = -65536.0f32;
    }
    if y > 65536.0f32 {
        y = 65536.0f32;
    }
    if y != y {
        y = 0.0;
    }
    if C == 2 {
        y * 0.5f32
    } else {
        y
    }
}

#[inline]
fn downmix_resample_scalar<const C: usize, const F: bool>(src: &[f32], out: &mut [f32], s: &mut [f32; 3]) -> f32 {
    #[inline(always)]
    fn dm<const C: usize>(v: &[f32]) -> f32 {
        let mut y = v[0] * 32768.0f32;
        for &x in &v[1..C] {
            y += x * 32768.0f32;
        }
        if y < -65536.0f32 {
            y = -65536.0f32;
        }
        if y > 65536.0f32 {
            y = 65536.0f32;
        }
        if y != y {
            y = 0.0;
        }
        if C == 2 {
            y * 0.5f32
        } else {
            y
        }
    }
    let [mut s0, mut s1, mut s2] = *s;
    let mut hp_ener = 0.0f32;
    for (o, q) in out.iter_mut().zip(src.chunks_exact(2 * C)) {
        let in32 = dm::<C>(&q[..C]);
        let y = in32 - s0;
        let x = 0.6074371f32 * y;
        let mut out32 = s0 + x;
        s0 = in32 + x;
        let mut out32_hp = out32;
        let in32 = dm::<C>(&q[C..]);
        let y = in32 - s1;
        let x = 0.15063f32 * y;
        out32 += s1;
        out32 += x;
        s1 = in32 + x;
        let y = -in32 - s2;
        let x = 0.15063f32 * y;
        out32_hp += s2;
        out32_hp += x;
        s2 = -in32 + x;
        hp_ener = crate::arch::mathops::madd(out32_hp, out32_hp, hp_ener, F);
        *o = 0.5f32 * out32;
    }
    *s = [s0, s1, s2];
    hp_ener
}

/// `silk_resampler_down2_hp`: returns the high-pass energy.
fn resampler_down2_hp(s: &mut [f32; 3], out: &mut [f32], input: &[f32], in_len: usize) -> f32 {
    if crate::arch::stock_x86::arm_fma() {
        resampler_down2_hp_f::<true>(s, out, input, in_len)
    } else {
        resampler_down2_hp_f::<false>(s, out, input, in_len)
    }
}

/// `resampler_down2_hp` with stock arm64 mode (`F`) chosen once per call, so exact mode runs the plain loops.
fn resampler_down2_hp_f<const F: bool>(s: &mut [f32; 3], out: &mut [f32], input: &[f32], in_len: usize) -> f32 {
    let len2 = in_len / 2;
    let mut hp_ener = 0.0f32;
    let fma = F;
    for k in 0..len2 {
        let in32 = input[2 * k];
        let y = in32 - s[0];
        let x = 0.6074371f32 * y;
        let mut out32 = s[0] + x;
        s[0] = in32 + x;
        let mut out32_hp = out32;
        let in32 = input[2 * k + 1];
        let y = in32 - s[1];
        let x = 0.15063f32 * y;
        out32 += s[1];
        out32 += x;
        s[1] = in32 + x;
        let y = -in32 - s[2];
        let x = 0.15063f32 * y;
        out32_hp += s[2];
        out32_hp += x;
        s[2] = -in32 + x;
        hp_ener = crate::arch::mathops::madd(out32_hp, out32_hp, hp_ener, fma);
        out[k] = 0.5f32 * out32;
    }
    hp_ener
}

/// `downmix_and_resample` for Fs = 48000. `subframe` and `offset` are at 24 kHz.
fn downmix_and_resample(x: &[f32], y: &mut [f32], s: &mut [f32; 3], subframe: usize, offset: usize, c: usize) -> f32 {
    if subframe == 0 {
        return 0.0;
    }
    let (subframe, offset) = (subframe * 2, offset * 2);
    if c == 1 || c == 2 {
        let src = &x[offset * c..(offset + subframe) * c];
        let fma = crate::arch::stock_x86::arm_fma();
        let ret = match (c, fma) {
            (1, false) => downmix_resample_f::<1, false>(src, y, s),
            (1, true) => downmix_resample_f::<1, true>(src, y, s),
            (_, false) => downmix_resample_f::<2, false>(src, y, s),
            (_, true) => downmix_resample_f::<2, true>(src, y, s),
        };
        return ret * (1.0f32 / 32768.0f32 / 32768.0f32);
    }
    let mut tmp = vec![0.0f32; subframe];
    downmix_float(x, &mut tmp, subframe, offset, 0, c);
    if c == 2 {
        for v in tmp.iter_mut() {
            *v *= 0.5f32;
        }
    }
    let mut ret = resampler_down2_hp(s, y, &tmp, subframe);
    ret *= 1.0f32 / 32768.0f32 / 32768.0f32;
    ret
}

/// Largest and smallest of the leading multiple of 16 values of `pcm` (both start at 0.0, as the
/// scalar scan's), and how many values that was. Max and min are exact and order-independent, and
/// `vmaxnmq`/`vminnmq` skip a NaN like the scalar `>` / `<` do, so the result is the scalar one.
#[cfg(target_arch = "aarch64")]
unsafe fn max_min_neon(pcm: &[f32]) -> (f32, f32, usize) {
    use std::arch::aarch64::*;
    let n = pcm.len() & !15;
    let p = pcm.as_ptr();
    let z = vdupq_n_f32(0.0);
    let (mut mx, mut mn) = ([z; 4], [z; 4]);
    let mut i = 0;
    while i < n {
        for k in 0..4 {
            let v = vld1q_f32(p.add(i + 4 * k));
            mx[k] = vmaxnmq_f32(mx[k], v);
            mn[k] = vminnmq_f32(mn[k], v);
        }
        i += 16;
    }
    let mx = vmaxnmq_f32(vmaxnmq_f32(mx[0], mx[1]), vmaxnmq_f32(mx[2], mx[3]));
    let mn = vminnmq_f32(vminnmq_f32(mn[0], mn[1]), vminnmq_f32(mn[2], mn[3]));
    (vmaxnmvq_f32(mx), vminnmvq_f32(mn), n)
}

fn is_digital_silence32(pcm: &[f32], lsb_depth: i32) -> bool {
    #[cfg(target_arch = "aarch64")]
    let (mut maxv, mut minv, pcm) = if crate::arch::cpu::neon() {
        // SAFETY: NEON is baseline; the loads stay inside `pcm`.
        let (mx, mn, done) = unsafe { max_min_neon(pcm) };
        (mx, mn, &pcm[done..])
    } else {
        (0.0f32, 0.0f32, pcm)
    };
    #[cfg(not(target_arch = "aarch64"))]
    let (mut maxv, mut minv) = (0.0f32, 0.0f32);
    for &v in pcm {
        if v > maxv {
            maxv = v;
        }
        if v < minv {
            minv = v;
        }
    }
    let m = if maxv > -minv { maxv } else { -minv };
    m <= 1.0f32 / (1i32 << lsb_depth) as f32
}

impl TonalityAnalysis {
    pub fn new() -> Self {
        TonalityAnalysis {
            angle: [0.0; 240],
            d_angle: [0.0; 240],
            d2_angle: [0.0; 240],
            inmem: [0.0; ANALYSIS_BUF_SIZE],
            mem_fill: 0,
            prev_band_tonality: [0.0; NB_TBANDS],
            prev_tonality: 0.0,
            prev_bandwidth: 0,
            e: [[0.0; NB_TBANDS]; NB_FRAMES],
            log_e: [[0.0; NB_TBANDS]; NB_FRAMES],
            low_e: [0.0; NB_TBANDS],
            high_e: [0.0; NB_TBANDS],
            mean_e: [0.0; NB_TBANDS + 1],
            mem: [0.0; 32],
            cmean: [0.0; 8],
            std: [0.0; 9],
            e_tracker: 0.0,
            low_e_count: 0.0,
            e_count: 0,
            count: 0,
            analysis_offset: 0,
            write_pos: 0,
            read_pos: 0,
            read_subframe: 0,
            hp_ener_accum: 0.0,
            initialized: false,
            rnn_state: [0.0; MAX_NEURONS],
            downmix_state: [0.0; 3],
            info: vec![AnalysisInfo::default(); DETECT_SIZE],
        }
    }

    /// `run_analysis` for one packet of `frame_size` samples per channel
    /// (48 kHz, interleaved `pcm`, `c` channels, one frame per packet).
    /// `analysis_frame_size` samples per channel of `pcm` are available (the frame
    /// plus look-ahead); `frame_size` of them are coded now.
    pub fn run(
        &mut self,
        pcm: &[f32],
        analysis_frame_size: usize,
        frame_size: usize,
        c: usize,
        lsb_depth: i32,
    ) -> AnalysisInfo {
        let mut analysis_frame_size = (analysis_frame_size - (analysis_frame_size & 1)) as i32;
        analysis_frame_size = analysis_frame_size.min(((DETECT_SIZE - 5) * 48000 / 50) as i32);
        let mut pcm_len = analysis_frame_size - self.analysis_offset;
        let mut offset = self.analysis_offset;
        while pcm_len > 0 {
            self.tonality_analysis(pcm, pcm_len.min(960) as usize, offset as usize, c, lsb_depth);
            offset += 960;
            pcm_len -= 960;
        }
        self.analysis_offset = analysis_frame_size;
        self.analysis_offset -= frame_size as i32;
        self.get_info(frame_size)
    }

    fn tonality_analysis(&mut self, x: &[f32], len: usize, offset: usize, c: usize, lsb_depth: i32) {
        if crate::arch::stock_x86::arm_fma() {
            self.tonality_analysis_f::<true>(x, len, offset, c, lsb_depth)
        } else {
            self.tonality_analysis_f::<false>(x, len, offset, c, lsb_depth)
        }
    }

    /// `tonality_analysis` with stock arm64 mode (`F`) chosen once per call, so exact mode runs the plain loops.
    fn tonality_analysis_f<const F: bool>(&mut self, x: &[f32], len: usize, offset: usize, c: usize, lsb_depth: i32) {
        const N: usize = 480;
        const N2: usize = 240;
        let pi4 = (M_PI * M_PI * M_PI * M_PI) as f32;
        let half_over_pi = (0.5f64 / M_PI) as f32;
        if !self.initialized {
            self.mem_fill = 240;
            self.initialized = true;
        }
        let alpha = 1.0f32 / (10.min(1 + self.count)) as f32;
        let alpha_e = 1.0f32 / (25.min(1 + self.count)) as f32;
        let mut alpha_e2 = 1.0f32 / (100.min(1 + self.count)) as f32;
        if self.count <= 1 {
            alpha_e2 = 1.0;
        }
        let len = len / 2;
        let offset = offset / 2;
        let take = len.min(ANALYSIS_BUF_SIZE - self.mem_fill);
        let mf = self.mem_fill;
        let r = downmix_and_resample(x, &mut self.inmem[mf..], &mut self.downmix_state, take, offset, c);
        self.hp_ener_accum += r;
        if self.mem_fill + len < ANALYSIS_BUF_SIZE {
            self.mem_fill += len;
            return;
        }
        let hp_ener = self.hp_ener_accum;
        let wp = self.write_pos;
        self.write_pos += 1;
        if self.write_pos >= DETECT_SIZE {
            self.write_pos -= DETECT_SIZE;
        }
        let is_silence = is_digital_silence32(&self.inmem, lsb_depth);
        let mut inp = [Cpx::default(); N];
        let mut out = [Cpx::default(); N];
        for i in 0..N2 {
            let w = ANALYSIS_WINDOW[i];
            inp[i].r = w * self.inmem[i];
            inp[i].i = w * self.inmem[N2 + i];
            inp[N - i - 1].r = w * self.inmem[N - i - 1];
            inp[N - i - 1].i = w * self.inmem[N + N2 - i - 1];
        }
        self.inmem.copy_within(ANALYSIS_BUF_SIZE - 240..ANALYSIS_BUF_SIZE, 0);
        let remaining = len - (ANALYSIS_BUF_SIZE - self.mem_fill);
        let off2 = offset + ANALYSIS_BUF_SIZE - self.mem_fill;
        self.hp_ener_accum =
            downmix_and_resample(x, &mut self.inmem[240..], &mut self.downmix_state, remaining, off2, c);
        self.mem_fill = 240 + remaining;
        if is_silence {
            let prev_pos = if self.write_pos < 2 { self.write_pos + DETECT_SIZE - 2 } else { self.write_pos - 2 };
            self.info[wp] = self.info[prev_pos];
            return;
        }
        opus_fft480(&inp, &mut out);
        if out[0].r != out[0].r {
            self.info[wp].valid = false;
            return;
        }
        let mut tonality = [0.0f32; 240];
        let mut noisiness = [0.0f32; 240];
        let mut tonality2 = [0.0f32; 240];
        let mut first = 1;
        #[cfg(target_arch = "x86_64")]
        if crate::arch::cpu::avx2() {
            // SAFETY: AVX2 detected.
            first = unsafe {
                tonality_bins_avx2(
                    &out,
                    &mut self.angle,
                    &mut self.d_angle,
                    &mut self.d2_angle,
                    &mut tonality,
                    &mut noisiness,
                    &mut tonality2,
                    pi4,
                    half_over_pi,
                )
            };
        }
        #[cfg(target_arch = "aarch64")]
        if crate::arch::cpu::neon() && !F {
            first = tonality_bins_neon(
                &out,
                &mut self.angle,
                &mut self.d_angle,
                &mut self.d2_angle,
                &mut tonality,
                &mut noisiness,
                &mut tonality2,
                pi4,
                half_over_pi,
            );
        }
        tonality_bins(
            &out,
            &mut self.angle,
            &mut self.d_angle,
            &mut self.d2_angle,
            &mut tonality,
            &mut noisiness,
            &mut tonality2,
            pi4,
            half_over_pi,
            first,
        );
        for i in 2..N2 - 1 {
            let tt = min32(tonality2[i], max32(tonality2[i - 1], tonality2[i + 1]));
            tonality[i] = 0.9f32 * max32(tonality[i], tt - 0.1f32);
        }
        let mut frame_tonality = 0.0f32;
        let mut max_frame_tonality = 0.0f32;
        let mut frame_noisiness = 0.0f32;
        let mut frame_stationarity = 0.0f32;
        let mut slope = 0.0f32;
        let mut info = self.info[wp];
        info.activity = 0.0;
        if self.count == 0 {
            for b in 0..NB_TBANDS {
                self.low_e[b] = 1e10;
                self.high_e[b] = -1e10;
            }
        }
        let mut relative_e = 0.0f32;
        let mut frame_loudness = 0.0f32;
        let mut band_log2 = [0.0f32; NB_TBANDS + 1];
        let scale_ener = |e: f32| (1.0f32 / 32768.0f32 / 32768.0f32) * e;
        // stock arm64: clang fuses `a*a + b*b + c*c + d*d` as fma(d, d, fma(c, c, fma(a, a, b*b)))
        let fma = F;
        let mad = |a: f32, b: f32, c: f32| crate::arch::mathops::madd(a, b, c, fma);
        let bin_e = |out: &[Cpx], i: usize| {
            let (a, b, c, d) = (out[i].r, out[N - i].r, out[i].i, out[N - i].i);
            mad(d, d, mad(c, c, mad(a, a, b * b)))
        };
        {
            let x1r = 2.0f32 * out[0].r;
            let x2r = 2.0f32 * out[0].i;
            let mut e = mad(x1r, x1r, x2r * x2r);
            for i in 1..4 {
                e += bin_e(&out, i);
            }
            e = scale_ener(e);
            band_log2[0] = 0.5f32 * 1.442695f32 * ((e + 1e-10f32) as f64).ln() as f32;
        }
        let mut log_e = [0.0f32; NB_TBANDS];
        let mut band_tonality = [0.0f32; NB_TBANDS];
        for b in 0..NB_TBANDS {
            let (mut e, mut t_e, mut n_e) = (0.0f32, 0.0f32, 0.0f32);
            // stock arm64: clang vectorizes this loop 8 wide (bands of 8+ bins) with the tE / nE
            // sums unfused; the scalar remainder fuses them
            let len = TBANDS[b + 1] - TBANDS[b];
            let fused_from = if !fma {
                len
            } else if len >= 8 {
                len & !7
            } else {
                0
            };
            let split = TBANDS[b] + fused_from;
            for i in TBANDS[b]..split {
                let be = scale_ener(bin_e(&out, i));
                e += be;
                t_e += be * max32(0.0, tonality[i]);
                n_e += be * 2.0f32 * (0.5f32 - noisiness[i]);
            }
            for i in split..TBANDS[b + 1] {
                let be = scale_ener(bin_e(&out, i));
                e += be;
                t_e = be.mul_add(max32(0.0, tonality[i]), t_e);
                n_e = (be * 2.0f32).mul_add(0.5f32 - noisiness[i], n_e);
            }
            if !(e < 1e9f32) || e != e {
                self.info[wp].valid = false;
                return;
            }
            self.e[self.e_count][b] = e;
            frame_noisiness += n_e / (1e-15f32 + e);
            frame_loudness += ((e + 1e-10f32) as f64).sqrt() as f32;
            log_e[b] = ((e + 1e-10f32) as f64).ln() as f32;
            band_log2[b + 1] = 0.5f32 * 1.442695f32 * ((e + 1e-10f32) as f64).ln() as f32;
            self.log_e[self.e_count][b] = log_e[b];
            if self.count == 0 {
                self.high_e[b] = log_e[b];
                self.low_e[b] = log_e[b];
            }
            if (self.high_e[b] as f64) > (self.low_e[b] as f64) + 7.5 {
                if self.high_e[b] - log_e[b] > log_e[b] - self.low_e[b] {
                    self.high_e[b] -= 0.01f32;
                } else {
                    self.low_e[b] += 0.01f32;
                }
            }
            if log_e[b] > self.high_e[b] {
                self.high_e[b] = log_e[b];
                self.low_e[b] = max32(self.high_e[b] - 15.0, self.low_e[b]);
            } else if log_e[b] < self.low_e[b] {
                self.low_e[b] = log_e[b];
                self.high_e[b] = min32(self.low_e[b] + 15.0, self.high_e[b]);
            }
            relative_e += (log_e[b] - self.low_e[b]) / (1e-5f32 + (self.high_e[b] - self.low_e[b]));
            let (mut l1, mut l2) = (0.0f32, 0.0f32);
            for i in 0..NB_FRAMES {
                l1 += (self.e[i][b] as f64).sqrt() as f32;
                l2 += self.e[i][b];
            }
            let mut stationarity = min32(0.99f32, l1 / ((1e-15f64 + (NB_FRAMES as f32 * l2) as f64).sqrt() as f32));
            stationarity *= stationarity;
            stationarity *= stationarity;
            frame_stationarity += stationarity;
            band_tonality[b] = max32(t_e / (1e-15f32 + e), stationarity * self.prev_band_tonality[b]);
            frame_tonality += band_tonality[b];
            if b >= NB_TBANDS - NB_TONAL_SKIP_BANDS {
                frame_tonality -= band_tonality[b + NB_TONAL_SKIP_BANDS - NB_TBANDS];
            }
            max_frame_tonality = max32(
                max_frame_tonality,
                crate::arch::mathops::madd(0.03f32, (b as i32 - NB_TBANDS as i32) as f32, 1.0f32, fma) * frame_tonality,
            );
            slope = crate::arch::mathops::madd(band_tonality[b], (b as i32 - 8) as f32, slope, fma);
            self.prev_band_tonality[b] = band_tonality[b];
        }
        let mut leakage_from = [0.0f32; NB_TBANDS + 1];
        let mut leakage_to = [0.0f32; NB_TBANDS + 1];
        leakage_from[0] = band_log2[0];
        leakage_to[0] = band_log2[0] - LEAKAGE_OFFSET;
        for b in 1..NB_TBANDS + 1 {
            let leak_slope = LEAKAGE_SLOPE * (TBANDS[b] - TBANDS[b - 1]) as f32 / 4.0f32;
            leakage_from[b] = min32(leakage_from[b - 1] + leak_slope, band_log2[b]);
            leakage_to[b] = max32(leakage_to[b - 1] - leak_slope, band_log2[b] - LEAKAGE_OFFSET);
        }
        for b in (0..NB_TBANDS - 1).rev() {
            let leak_slope = LEAKAGE_SLOPE * (TBANDS[b + 1] - TBANDS[b]) as f32 / 4.0f32;
            leakage_from[b] = min32(leakage_from[b + 1] + leak_slope, leakage_from[b]);
            leakage_to[b] = max32(leakage_to[b + 1] - leak_slope, leakage_to[b]);
        }
        for b in 0..NB_TBANDS + 1 {
            let boost = max32(0.0, leakage_to[b] - band_log2[b])
                + max32(0.0, band_log2[b] - (leakage_from[b] + LEAKAGE_OFFSET));
            info.leak_boost[b] = 255.min(((0.5f64 + (64.0f32 * boost) as f64).floor()) as i32) as u8;
        }
        // empty with the current constants (libopus keeps the loop)
        #[allow(clippy::reversed_empty_ranges)]
        for b in NB_TBANDS + 1..LEAK_BANDS {
            info.leak_boost[b] = 0;
        }
        let mut spec_variability = 0.0f32;
        for i in 0..NB_FRAMES {
            let mut mindist = 1e15f32;
            for j in 0..NB_FRAMES {
                let mut dist = 0.0f32;
                for k in 0..NB_TBANDS {
                    let tmp = self.log_e[i][k] - self.log_e[j][k];
                    dist = crate::arch::mathops::madd(tmp, tmp, dist, fma);
                }
                if j != i {
                    mindist = min32(mindist, dist);
                }
            }
            spec_variability += mindist;
        }
        spec_variability = ((spec_variability / NB_FRAMES as f32 / NB_TBANDS as f32) as f64).sqrt() as f32;
        let mut bandwidth_mask = 0.0f32;
        let mut bandwidth = 0i32;
        let mut max_e = 0.0f32;
        let mut noise_floor = 5.7e-4f32 / (1i32 << (0.max(lsb_depth - 8))) as f32;
        noise_floor *= noise_floor;
        let (mut below_max_pitch, mut above_max_pitch) = (0.0f32, 0.0f32);
        let mut is_masked = [false; NB_TBANDS + 1];
        for b in 0..NB_TBANDS {
            let mut e = 0.0f32;
            let (band_start, band_end) = (TBANDS[b], TBANDS[b + 1]);
            for i in band_start..band_end {
                e += bin_e(&out, i);
            }
            e = scale_ener(e);
            max_e = max32(max_e, e);
            if band_start < 64 {
                below_max_pitch += e;
            } else {
                above_max_pitch += e;
            }
            self.mean_e[b] = max32((1.0f32 - alpha_e2) * self.mean_e[b], e);
            let em = max32(e, self.mean_e[b]);
            let width = (band_end - band_start) as f32;
            if e * 1e9f32 > max_e && (em > 3.0f32 * noise_floor * width || e > noise_floor * width) {
                bandwidth = b as i32 + 1;
            }
            is_masked[b] = e < (if self.prev_bandwidth > b as i32 { 0.01f32 } else { 0.05f32 }) * bandwidth_mask;
            bandwidth_mask = max32(0.05f32 * bandwidth_mask, e);
        }
        {
            let b = NB_TBANDS;
            let e = hp_ener * (1.0f32 / (60.0f32 * 60.0f32));
            let noise_ratio = if self.prev_bandwidth == 20 { 10.0f32 } else { 30.0f32 };
            above_max_pitch += e;
            self.mean_e[b] = max32((1.0f32 - alpha_e2) * self.mean_e[b], e);
            let em = max32(e, self.mean_e[b]);
            if em > 3.0f32 * noise_ratio * noise_floor * 160.0f32 || e > noise_ratio * noise_floor * 160.0f32 {
                bandwidth = 20;
            }
            is_masked[b] = e < (if self.prev_bandwidth == 20 { 0.01f32 } else { 0.05f32 }) * bandwidth_mask;
        }
        info.max_pitch_ratio = if above_max_pitch > below_max_pitch { below_max_pitch / above_max_pitch } else { 1.0 };
        if bandwidth == 20 && is_masked[NB_TBANDS] {
            bandwidth -= 2;
        } else if bandwidth > 0 && bandwidth <= NB_TBANDS as i32 && is_masked[bandwidth as usize - 1] {
            bandwidth -= 1;
        }
        if self.count <= 2 {
            bandwidth = 20;
        }
        frame_loudness = 20.0f32 * (frame_loudness as f64).log10() as f32;
        self.e_tracker = max32(self.e_tracker - 0.003f32, frame_loudness);
        self.low_e_count *= 1.0f32 - alpha_e;
        if frame_loudness < self.e_tracker - 30.0 {
            self.low_e_count += alpha_e;
        }
        let mut bfcc = [0.0f32; 8];
        let mut mid_e = [0.0f32; 8];
        for i in 0..8 {
            let mut sum = 0.0f32;
            for b in 0..16 {
                sum = crate::arch::mathops::madd(DCT_TABLE[i * 16 + b], log_e[b], sum, fma);
            }
            bfcc[i] = sum;
        }
        for i in 0..8 {
            let mut sum = 0.0f32;
            for b in 0..16 {
                sum = crate::arch::mathops::madd(DCT_TABLE[i * 16 + b] * 0.5f32, self.high_e[b] + self.low_e[b], sum, fma);
            }
            mid_e[i] = sum;
        }
        frame_stationarity /= NB_TBANDS as f32;
        relative_e /= NB_TBANDS as f32;
        if self.count < 10 {
            relative_e = 0.5;
        }
        frame_noisiness /= NB_TBANDS as f32;
        info.activity = crate::arch::mathops::madd(1.0f32 - frame_noisiness, relative_e, frame_noisiness, fma);
        frame_tonality = max_frame_tonality / (NB_TBANDS - NB_TONAL_SKIP_BANDS) as f32;
        frame_tonality = max32(frame_tonality, self.prev_tonality * 0.8f32);
        self.prev_tonality = frame_tonality;
        slope /= (8 * 8) as f32;
        info.tonality_slope = slope;
        self.e_count = (self.e_count + 1) % NB_FRAMES;
        self.count = (self.count + 1).min(10000);
        info.tonality = frame_tonality;
        let mut features = [0.0f32; 25];
        let m = &mut self.mem;
        for i in 0..4 {
            features[i] = if fma {
                (-1.4349f32).mul_add(
                    self.cmean[i],
                    0.69693f32
                        .mul_add(m[i + 8], (-0.12299f32).mul_add(bfcc[i] + m[i + 24], 0.49195f32 * (m[i] + m[i + 16]))),
                )
            } else {
                -0.12299f32 * (bfcc[i] + m[i + 24]) + 0.49195f32 * (m[i] + m[i + 16]) + 0.69693f32 * m[i + 8]
                    - 1.4349f32 * self.cmean[i]
            };
        }
        for i in 0..4 {
            self.cmean[i] = crate::arch::mathops::madd(1.0f32 - alpha, self.cmean[i], alpha * bfcc[i], fma);
        }
        for i in 0..4 {
            features[4 + i] =
                crate::arch::mathops::madd(0.63246f32, bfcc[i] - m[i + 24], 0.31623f32 * (m[i] - m[i + 16]), fma);
        }
        for i in 0..3 {
            features[8 + i] = if fma {
                (-0.53452f32)
                    .mul_add(m[i + 8], 0.53452f32.mul_add(bfcc[i] + m[i + 24], -(0.26726f32 * (m[i] + m[i + 16]))))
            } else {
                0.53452f32 * (bfcc[i] + m[i + 24]) - 0.26726f32 * (m[i] + m[i + 16]) - 0.53452f32 * m[i + 8]
            };
        }
        if self.count > 5 {
            for i in 0..9 {
                self.std[i] = crate::arch::mathops::madd(1.0f32 - alpha, self.std[i], alpha * features[i] * features[i], fma);
            }
        }
        for i in 0..4 {
            features[i] = bfcc[i] - mid_e[i];
        }
        for i in 0..8 {
            m[i + 24] = m[i + 16];
            m[i + 16] = m[i + 8];
            m[i + 8] = m[i];
            m[i] = bfcc[i];
        }
        for i in 0..9 {
            features[11 + i] = (self.std[i] as f64).sqrt() as f32 - STD_FEATURE_BIAS[i];
        }
        features[18] = spec_variability - 0.78f32;
        features[20] = info.tonality - 0.154723f32;
        features[21] = info.activity - 0.724643f32;
        features[22] = frame_stationarity - 0.743717f32;
        features[23] = info.tonality_slope + 0.069216f32;
        features[24] = self.low_e_count - 0.067930f32;
        let mut layer_out = [0.0f32; MAX_NEURONS];
        let mut frame_probs = [0.0f32; 2];
        compute_dense(&LAYER0_BIAS, &LAYER0_WEIGHTS, 25, 32, false, &mut layer_out, &features);
        compute_gru(&mut self.rnn_state, &layer_out);
        let rs = self.rnn_state;
        compute_dense(&LAYER2_BIAS, &LAYER2_WEIGHTS, 24, 2, true, &mut frame_probs, &rs);
        info.activity_probability = frame_probs[1];
        info.music_prob = frame_probs[0];
        info.bandwidth = bandwidth;
        self.prev_bandwidth = bandwidth;
        info.noisiness = frame_noisiness;
        info.valid = true;
        self.info[wp] = info;
    }

    fn get_info(&mut self, len: usize) -> AnalysisInfo {
        let fma = crate::arch::stock_x86::arm_fma();
        let mut pos = self.read_pos as i32;
        let dsz = DETECT_SIZE as i32;
        let write_pos = self.write_pos as i32;
        let mut curr_lookahead = write_pos - self.read_pos as i32;
        if curr_lookahead < 0 {
            curr_lookahead += dsz;
        }
        self.read_subframe += (len / (48000 / 400)) as i32;
        while self.read_subframe >= 8 {
            self.read_subframe -= 8;
            self.read_pos += 1;
        }
        if self.read_pos >= DETECT_SIZE {
            self.read_pos -= DETECT_SIZE;
        }
        if len > 48000 / 50 && pos != write_pos {
            pos += 1;
            if pos == dsz {
                pos = 0;
            }
        }
        if pos == write_pos {
            pos -= 1;
        }
        if pos < 0 {
            pos = dsz - 1;
        }
        let pos0 = pos;
        let mut out = self.info[pos as usize];
        if !out.valid {
            return out;
        }
        let mut tonality_max = out.tonality;
        let mut tonality_avg = out.tonality;
        let mut tonality_count = 1;
        let mut bandwidth_span = 6;
        for _ in 0..3 {
            pos += 1;
            if pos == dsz {
                pos = 0;
            }
            if pos == write_pos {
                break;
            }
            let t = self.info[pos as usize].tonality;
            tonality_max = max32(tonality_max, t);
            tonality_avg += t;
            tonality_count += 1;
            out.bandwidth = out.bandwidth.max(self.info[pos as usize].bandwidth);
            bandwidth_span -= 1;
        }
        pos = pos0;
        for _ in 0..bandwidth_span {
            pos -= 1;
            if pos < 0 {
                pos = dsz - 1;
            }
            if pos == write_pos {
                break;
            }
            out.bandwidth = out.bandwidth.max(self.info[pos as usize].bandwidth);
        }
        out.tonality = max32(tonality_avg / tonality_count as f32, tonality_max - 0.2f32);
        let (mut mpos, mut vpos) = (pos0, pos0);
        if curr_lookahead > 15 {
            mpos += 5;
            if mpos >= dsz {
                mpos -= dsz;
            }
            vpos += 1;
            if vpos >= dsz {
                vpos -= dsz;
            }
        }
        let mut prob_min = 1.0f32;
        let mut prob_max = 0.0f32;
        let vad_prob = self.info[vpos as usize].activity_probability;
        let mut prob_count = max32(0.1f32, vad_prob);
        let mut prob_avg = max32(0.1f32, vad_prob) * self.info[mpos as usize].music_prob;
        loop {
            mpos += 1;
            if mpos == dsz {
                mpos = 0;
            }
            if mpos == write_pos {
                break;
            }
            vpos += 1;
            if vpos == dsz {
                vpos = 0;
            }
            if vpos == write_pos {
                break;
            }
            let pos_vad = self.info[vpos as usize].activity_probability;
            let mad = |a: f32, b: f32, c: f32| crate::arch::mathops::madd(a, b, c, fma);
            prob_min = min32(mad(-TRANSITION_PENALTY, vad_prob - pos_vad, prob_avg) / prob_count, prob_min);
            prob_max = max32(mad(TRANSITION_PENALTY, vad_prob - pos_vad, prob_avg) / prob_count, prob_max);
            prob_count += max32(0.1f32, pos_vad);
            prob_avg = mad(max32(0.1f32, pos_vad), self.info[mpos as usize].music_prob, prob_avg);
        }
        out.music_prob = prob_avg / prob_count;
        prob_min = min32(prob_avg / prob_count, prob_min);
        prob_max = max32(prob_avg / prob_count, prob_max);
        prob_min = max32(prob_min, 0.0);
        prob_max = min32(prob_max, 1.0);
        if curr_lookahead < 10 {
            let (mut pmin, mut pmax) = (prob_min, prob_max);
            pos = pos0;
            for _ in 0..(self.count - 1).min(15) {
                pos -= 1;
                if pos < 0 {
                    pos = dsz - 1;
                }
                pmin = min32(pmin, self.info[pos as usize].music_prob);
                pmax = max32(pmax, self.info[pos as usize].music_prob);
            }
            let mad = |a: f32, b: f32, c: f32| crate::arch::mathops::madd(a, b, c, fma);
            pmin = max32(0.0, mad(-0.1f32, vad_prob, pmin));
            pmax = min32(1.0, mad(0.1f32, vad_prob, pmax));
            let w = mad(-0.1f32, curr_lookahead as f32, 1.0f32);
            prob_min = mad(w, pmin - prob_min, prob_min);
            prob_max = mad(w, pmax - prob_max, prob_max);
        }
        out.music_prob_min = prob_min;
        out.music_prob_max = prob_max;
        out
    }
}

#[cfg(test)]
mod simd_tests {
    use super::*;

    fn lcg(seed: &mut u32) -> f32 {
        *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (*seed >> 8) as f32 / (1 << 24) as f32 - 0.5
    }

    /// Outputs side by side equal the scalar sums bit for bit, with and without a tail; on arm64 also
    /// with fused arithmetic.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn gemm_accum_simd_matches_scalar() {
        #[cfg(target_arch = "x86_64")]
        if !crate::arch::cpu::avx2() {
            return;
        }
        let mut seed = 5u32;
        for (rows, cols, stride) in
            [(24, 32, 72), (24, 24, 72), (32, 25, 32), (2, 24, 2), (13, 7, 17), (8, 1, 8), (59, 9, 60)]
        {
            for scale in [1.0f32, 1e-20, 1e20] {
                let w: Vec<i8> = (0..cols * stride).map(|_| (lcg(&mut seed) * 255.0) as i8).collect();
                let x: Vec<f32> = (0..cols).map(|_| scale * lcg(&mut seed)).collect();
                let start: Vec<f32> = (0..rows).map(|_| 100.0 * lcg(&mut seed)).collect();
                let check = |fma: bool, simd: &dyn Fn(&mut [f32])| {
                    let (mut a, mut b) = (start.clone(), start.clone());
                    for i in 0..rows {
                        for j in 0..cols {
                            a[i] = crate::arch::mathops::madd(w[j * stride + i] as f32, x[j], a[i], fma);
                        }
                    }
                    simd(&mut b);
                    assert!(a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits()), "{rows} {cols} {scale} {fma}");
                };
                #[cfg(target_arch = "x86_64")]
                check(false, &|b| unsafe { gemm_accum_avx2(b, &w, rows, cols, stride, &x) });
                #[cfg(target_arch = "aarch64")]
                {
                    check(false, &|b| unsafe { gemm_accum_neon::<false>(b, &w, rows, cols, stride, &x) });
                    check(true, &|b| unsafe { gemm_accum_neon::<true>(b, &w, rows, cols, stride, &x) });
                }
            }
        }
    }

    /// The AVX2 per-bin loop (plus the scalar tail) equals the scalar loop bit for bit,
    /// over several frames of state, including zero, tiny and huge bins.
    #[test]
    fn tonality_bins_avx2_matches_scalar() {
        #[cfg(target_arch = "x86_64")]
        if !crate::arch::cpu::avx2() {
            return;
        }
        let pi4 = (M_PI * M_PI * M_PI * M_PI) as f32;
        let hop = (0.5f64 / M_PI) as f32;
        let mut seed = 7u32;
        let mut st_a = ([0.0f32; 240], [0.0f32; 240], [0.0f32; 240]);
        let mut st_b = st_a;
        for frame in 0..200 {
            let mut out = [Cpx::default(); 480];
            let scale = [1e-12f32, 1.0, 3e4, 1e18][frame % 4];
            for (k, c) in out.iter_mut().enumerate() {
                c.r = lcg(&mut seed) * scale;
                c.i = lcg(&mut seed) * scale;
                if k % 37 == frame % 37 {
                    *c = Cpx::default();
                }
            }
            let (mut t_a, mut n_a, mut t2_a) = ([0.0f32; 240], [0.0f32; 240], [0.0f32; 240]);
            let (mut t_b, mut n_b, mut t2_b) = ([0.0f32; 240], [0.0f32; 240], [0.0f32; 240]);
            tonality_bins(&out, &mut st_a.0, &mut st_a.1, &mut st_a.2, &mut t_a, &mut n_a, &mut t2_a, pi4, hop, 1);
            #[cfg(target_arch = "x86_64")]
            let first = unsafe {
                tonality_bins_avx2(&out, &mut st_b.0, &mut st_b.1, &mut st_b.2, &mut t_b, &mut n_b, &mut t2_b, pi4, hop)
            };
            #[cfg(target_arch = "aarch64")]
            let first = tonality_bins_neon(
                &out,
                &mut st_b.0,
                &mut st_b.1,
                &mut st_b.2,
                &mut t_b,
                &mut n_b,
                &mut t2_b,
                pi4,
                hop,
            );
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            let first = 1;
            tonality_bins(&out, &mut st_b.0, &mut st_b.1, &mut st_b.2, &mut t_b, &mut n_b, &mut t2_b, pi4, hop, first);
            let bits = |v: &[f32; 240]| v.map(f32::to_bits);
            assert_eq!(bits(&t_a), bits(&t_b), "tonality, frame {frame}");
            assert_eq!(bits(&n_a), bits(&n_b), "noisiness, frame {frame}");
            assert_eq!(bits(&t2_a), bits(&t2_b), "tonality2, frame {frame}");
            assert_eq!((bits(&st_a.0), bits(&st_a.1), bits(&st_a.2)), (bits(&st_b.0), bits(&st_b.1), bits(&st_b.2)));
        }
    }
}

#[cfg(test)]
mod downmix_tests {
    use super::*;

    fn two_pass<const F: bool>(x: &[f32], y: &mut [f32], s: &mut [f32; 3], n: usize, off: usize, c: usize) -> f32 {
        let mut tmp = vec![0.0f32; n];
        downmix_float(x, &mut tmp, n, off, 0, c);
        if c == 2 {
            for v in tmp.iter_mut() {
                *v *= 0.5f32;
            }
        }
        resampler_down2_hp_f::<F>(s, y, &tmp, n)
    }

    /// The fused down-mix + down-sampler against the two passes it replaces.
    #[test]
    fn downmix_resample_matches_two_pass() {
        let mut seed = 5u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        let specials = [f32::NAN, f32::INFINITY, -f32::INFINITY, 3.0, -3.0, 1e-30, -0.0];
        let x: Vec<f32> = (0..2 * 1600)
            .map(|i| {
                if i % 97 == 5 {
                    specials[(i / 97) % specials.len()]
                } else {
                    rnd() * if i % 13 == 0 { 2.5 } else { 0.8 }
                }
            })
            .collect();
        for c in [1usize, 2] {
            for (n, off) in [(0usize, 0usize), (1, 3), (2, 0), (7, 11), (480, 0), (959, 17), (960, 100), (1440, 80)] {
                let src = &x[off * c..(off + n) * c];
                let mut s_a = [0.25f32, -1.5, 3.0];
                let mut s_b = s_a;
                let (mut ya, mut yb) = (vec![7f32; n / 2 + 1], vec![7f32; n / 2 + 1]);
                let a = if c == 1 {
                    downmix_resample_f::<1, false>(src, &mut ya, &mut s_a)
                } else {
                    downmix_resample_f::<2, false>(src, &mut ya, &mut s_a)
                };
                let b = two_pass::<false>(&x, &mut yb, &mut s_b, n, off, c);
                let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
                assert_eq!((a.to_bits(), bits(&ya), bits(&s_a)), (b.to_bits(), bits(&yb), bits(&s_b)), "c {c} n {n}");
                let a = if c == 1 {
                    downmix_resample_f::<1, true>(src, &mut ya, &mut s_a)
                } else {
                    downmix_resample_f::<2, true>(src, &mut ya, &mut s_a)
                };
                let b = two_pass::<true>(&x, &mut yb, &mut s_b, n, off, c);
                assert_eq!(
                    (a.to_bits(), bits(&ya), bits(&s_a)),
                    (b.to_bits(), bits(&yb), bits(&s_b)),
                    "fma c {c} n {n}"
                );
            }
        }
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod downmix_neon_tests {
    use super::*;

    fn check<const C: usize, const F: bool>(nin: usize, seed: u32) {
        let mut r = seed;
        let mut next = || {
            r = r.wrapping_mul(1664525).wrapping_add(1013904223);
            r >> 8
        };
        let special =
            [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0, 0.0, 3.0, -3.0, 1.0e30, -1.0e30, 1.9999, -2.0001];
        let src: Vec<f32> = (0..nin * C)
            .map(|_| match next() % 8 {
                0 => special[(next() as usize) % special.len()],
                1 => ((next() % 200000) as f32 - 100000.0) / 30000.0,
                _ => ((next() % 40000) as f32 - 20000.0) / 32768.0,
            })
            .collect();
        let nout = nin / 2;
        let (mut a, mut b) = (vec![0.0f32; nout], vec![0.0f32; nout]);
        let (mut sa, mut sb) = ([0.1f32, -0.2, 0.3], [0.1f32, -0.2, 0.3]);
        let ha = downmix_resample_scalar::<C, F>(&src, &mut a, &mut sa);
        let hb = downmix_resample_neon::<C, F>(&src, &mut b, &mut sb);
        assert_eq!(ha.to_bits(), hb.to_bits(), "hp energy C={C} F={F} nin={nin}");
        assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "out C={C} F={F} nin={nin}");
        assert!(sa.iter().zip(&sb).all(|(x, y)| x.to_bits() == y.to_bits()), "state C={C} F={F} nin={nin}");
    }

    #[test]
    fn downmix_neon_matches_scalar() {
        for nin in [2usize, 4, 6, 8, 10, 14, 126, 128, 130, 254, 256, 258, 480, 481, 962] {
            for seed in 0..6 {
                check::<1, false>(nin, seed);
                check::<2, false>(nin, seed);
                check::<1, true>(nin, seed);
                check::<2, true>(nin, seed);
            }
        }
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod silence_neon_tests {
    use super::*;

    fn reference(pcm: &[f32], lsb_depth: i32) -> bool {
        let (mut maxv, mut minv) = (0.0f32, 0.0f32);
        for &v in pcm {
            if v > maxv {
                maxv = v;
            }
            if v < minv {
                minv = v;
            }
        }
        let m = if maxv > -minv { maxv } else { -minv };
        m <= 1.0f32 / (1i32 << lsb_depth) as f32
    }

    #[test]
    fn digital_silence_matches_scalar() {
        let mut r = 12345u32;
        let mut next = || {
            r = r.wrapping_mul(1664525).wrapping_add(1013904223);
            r >> 8
        };
        let special =
            [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0, 0.0, 1.0 / 65536.0, -1.0 / 65536.0, 1.0 / 32768.0];
        for len in [0usize, 1, 15, 16, 17, 31, 32, 33, 240, 719, 720, 721] {
            for case in 0..40 {
                let mut v = vec![0.0f32; len];
                // mostly silence, a few values placed anywhere (tail, lane edges, NaN)
                for _ in 0..(case % 4) {
                    if len > 0 {
                        let at = next() as usize % len;
                        v[at] = if next() % 2 == 0 {
                            special[next() as usize % special.len()]
                        } else {
                            ((next() % 2000) as f32 - 1000.0) / 1.0e6
                        };
                    }
                }
                for lsb in [8, 16, 24] {
                    assert_eq!(is_digital_silence32(&v, lsb), reference(&v, lsb), "len {len} case {case} lsb {lsb}");
                }
            }
        }
    }
}
