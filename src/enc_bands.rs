//! Band quantisation, encoder side (`celt/bands.c`, `celt/vq.c`, `celt/cwrs.c`),
//! float build. Without resynthesis (everything but stereo at complexity >= 8)
//! the folding state (`lowband`, `fill`, collapse masks, seed) cannot
//! influence the bitstream; with resynthesis it does, through the theta RDO
//! (`theta_rdo`: two trial encodings per stereo band, rounded down and up,
//! compared by weighted distortion of the resynthesised signal).

use crate::bands::{compute_qn, deinterleave_hadamard, haar1, interleave_hadamard};
use crate::mathops::{bitexact_cos, bitexact_log2tan, celt_lcg_rand, celt_rsqrt, celt_sqrt};
use crate::modes::LOGN;
use crate::range_enc::{EncSnapshot, RangeEncoder};
use crate::rate::{bits2pulses, get_pulses, max_cache_bits, pulses2bits};
use crate::tables::*;
use crate::vq::{exp_rotation, pvq_u, pvq_v, renormalise_vector};

#[inline]
fn eb(i: usize) -> i32 {
    EBANDS[i] as i32
}

fn celt_atan_norm(x: f32) -> f32 {
    const TWO_OVER_PI: f32 = 0.636619772367581f32;
    const A03: f32 = -3.3331659436225891113281250000e-01f32;
    const A05: f32 = 1.99627041816711425781250000000e-01f32;
    const A07: f32 = -1.3976582884788513183593750000e-01f32;
    const A09: f32 = 9.79423448443412780761718750000e-02f32;
    const A11: f32 = -5.7773590087890625000000000000e-02f32;
    const A13: f32 = 2.30401363223791122436523437500e-02f32;
    const A15: f32 = -4.3554059229791164398193359375e-03f32;
    let x_sq = x * x;
    TWO_OVER_PI
        * (x + x * x_sq
            * (A03 + x_sq * (A05 + x_sq * (A07 + x_sq * (A09 + x_sq * (A11 + x_sq * (A13 + x_sq * A15)))))))
}

fn celt_atan2p_norm(y: f32, x: f32) -> f32 {
    if x * x + y * y < 1e-18f32 {
        return 0.0;
    }
    if y < x {
        celt_atan_norm(y / x)
    } else {
        1.0f32 - celt_atan_norm(x / y)
    }
}

/// `stereo_itheta` with `stereo == 0` (split of one channel into two halves).
fn split_itheta(x: &[f32], y: &[f32]) -> i32 {
    let (mut emid, mut eside) = (0.0f32, 0.0f32);
    for &v in x {
        emid += v * v;
    }
    for &v in y {
        eside += v * v;
    }
    let mid = celt_sqrt(emid);
    let side = celt_sqrt(eside);
    (0.5f32 + 65536.0f32 * 16384.0f32 * celt_atan2p_norm(side, mid)).floor() as i32
}

/// `stereo_itheta` with `stereo == 1` (L/R -> mid/side angle).
fn stereo_itheta(x: &[f32], y: &[f32]) -> i32 {
    let (mut emid, mut eside) = (0.0f32, 0.0f32);
    for (&a, &b) in x.iter().zip(y) {
        let m = a + b;
        let s = a - b;
        emid += m * m;
        eside += s * s;
    }
    let mid = celt_sqrt(emid);
    let side = celt_sqrt(eside);
    (0.5f32 + 65536.0f32 * 16384.0f32 * celt_atan2p_norm(side, mid)).floor() as i32
}

/// `intensity_stereo`: fold both channels into `x` weighted by band energy.
fn intensity_stereo(band_e: &[f32], band_id: usize, x: &mut [f32], y: &[f32]) {
    const EPSILON: f32 = 1e-15f32;
    let left = band_e[band_id];
    let right = band_e[band_id + NB_EBANDS];
    let norm = EPSILON + celt_sqrt(EPSILON + left * left + right * right);
    let a1 = left / norm;
    let a2 = right / norm;
    for (a, &b) in x.iter_mut().zip(y) {
        *a = a1 * *a + a2 * b;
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

/// Scans `j = 1..` in blocks of 8 for the pulse position of `op_pvq_search_c`
/// and returns the first index it did not handle. The scalar loop only changes
/// the running best at a `j` where `best_den * rxy > ryy * best_num` holds
/// against the *current* best, so a block in which no lane satisfies it leaves
/// the best untouched, and a block with a hit is replayed scalar from its
/// first lane. Every lane uses the same separate IEEE multiplies/adds as the
/// scalar code (no FMA), so the result is bit-identical.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_avx2(
    x: &[f32],
    y: &[f32],
    n: usize,
    xy: f32,
    yy: f32,
    best_id: &mut usize,
    best_den: &mut f32,
    best_num: &mut f32,
) -> usize {
    use std::arch::x86_64::*;
    debug_assert!(x.len() >= n && y.len() >= n);
    let vxy = _mm256_set1_ps(xy);
    let vyy = _mm256_set1_ps(yy);
    let mut vden = _mm256_set1_ps(*best_den);
    let mut vnum = _mm256_set1_ps(*best_num);
    let mut j = 1usize;
    while j + 8 <= n {
        let rxy = _mm256_add_ps(vxy, _mm256_loadu_ps(x.as_ptr().add(j)));
        let rxy2 = _mm256_mul_ps(rxy, rxy);
        let ryy = _mm256_add_ps(vyy, _mm256_loadu_ps(y.as_ptr().add(j)));
        let gt = _mm256_cmp_ps::<_CMP_GT_OQ>(_mm256_mul_ps(vden, rxy2), _mm256_mul_ps(ryy, vnum));
        if _mm256_movemask_ps(gt) != 0 {
            for jj in j..j + 8 {
                let mut r = xy + x[jj];
                let ry = yy + y[jj];
                r = r * r;
                if *best_den * r > ry * *best_num {
                    *best_den = ry;
                    *best_num = r;
                    *best_id = jj;
                }
            }
            vden = _mm256_set1_ps(*best_den);
            vnum = _mm256_set1_ps(*best_num);
        }
        j += 8;
    }
    j
}

/// `op_pvq_search_c` (float build). `x` is destroyed (abs / replaced).
fn op_pvq_search(x: &mut [f32], iy: &mut [i32], k: i32, y: &mut [f32; 176], signx: &mut [bool; 176]) -> f32 {
    let n = x.len();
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
        for j in 0..n {
            iy[j] = (rcp * x[j]).floor() as i32;
            y[j] = iy[j] as f32;
            yy += y[j] * y[j];
            xy += x[j] * y[j];
            y[j] *= 2.0;
            pulses_left -= iy[j];
        }
    }
    if pulses_left > n as i32 + 3 {
        let tmp = pulses_left as f32;
        yy += tmp * tmp;
        yy += tmp * y[0];
        iy[0] += pulses_left;
        pulses_left = 0;
    }
    #[cfg(target_arch = "x86_64")]
    let use_simd = n >= 9 && crate::fft_avx2::available();
    for _ in 0..pulses_left {
        let mut best_id = 0usize;
        yy += 1.0;
        let mut rxy = xy + x[0];
        let ryy = yy + y[0];
        rxy = rxy * rxy;
        let mut best_den = ryy;
        let mut best_num = rxy;
        #[cfg(target_arch = "x86_64")]
        let mut j = 1;
        #[cfg(target_arch = "x86_64")]
        if use_simd {
            // SAFETY: AVX2 detected; `scan_avx2` only reads x[..n], y[..n].
            j = unsafe { scan_avx2(x, y, n, xy, yy, &mut best_id, &mut best_den, &mut best_num) };
        }
        #[cfg(not(target_arch = "x86_64"))]
        let j = 1;
        for j in j..n {
            let mut rxy = xy + x[j];
            let ryy = yy + y[j];
            rxy = rxy * rxy;
            if best_den * rxy > ryy * best_num {
                best_den = ryy;
                best_num = rxy;
                best_id = j;
            }
        }
        xy += x[best_id];
        yy += y[best_id];
        y[best_id] += 2.0;
        iy[best_id] += 1;
    }
    for j in 0..n {
        if signx[j] {
            iy[j] = -iy[j];
        }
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
        if y[j] < 0 {
            i = i.wrapping_add(pvq_u(n - j, k + 1));
        }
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
    let iy = &mut pvq.iy;
    exp_rotation(x, n, 1, b, k as usize, spread, false);
    let yy = op_pvq_search(x, &mut iy[..n], k, &mut pvq.y, &mut pvq.signx);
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
    y: [f32; 176],
    signx: [bool; 176],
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

struct Split {
    inv: bool,
    imid: i32,
    iside: i32,
    delta: i32,
    itheta: i32,
    qalloc: i32,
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
    let mut itheta = if stereo { stereo_itheta(x, y) } else { split_itheta(x, y) } >> 16;
    let tell = ctx.enc.tell_frac() as i32;
    let mut inv = false;
    if qn != 1 {
        if !stereo || ctx.theta_round == 0 {
            itheta = (itheta * qn + 8192) >> 14;
            if !stereo && ctx.avoid_split_noise && itheta > 0 && itheta < qn {
                let unquantized = (itheta as u32 * 16384 / qn as u32) as i32;
                let imid = bitexact_cos(unquantized as i16) as i32;
                let iside = bitexact_cos((16384 - unquantized) as i16) as i32;
                let delta = (16384
                    + ((((n - 1) << 7) as i16 as i32) * (bitexact_log2tan(iside, imid) as i16 as i32)))
                    >> 15;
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
                fl = itheta * (itheta + 1) >> 1;
            } else {
                fs = qn + 1 - itheta;
                fl = ft - ((qn + 1 - itheta) * (qn + 2 - itheta) >> 1);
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
    let (imid, iside, delta);
    if itheta == 0 {
        imid = 32767;
        iside = 0;
        *fill &= (1 << bb) - 1;
        delta = -16384;
    } else if itheta == 16384 {
        imid = 0;
        iside = 32767;
        *fill &= ((1 << bb) - 1) << bb;
        delta = 16384;
    } else {
        imid = bitexact_cos(itheta as i16) as i32;
        iside = bitexact_cos((16384 - itheta) as i16) as i32;
        delta = (16384
            + ((((n - 1) << 7) as i16 as i32) * (bitexact_log2tan(iside, imid) as i16 as i32)))
            >> 15;
    }
    Split { inv, imid, iside, delta, itheta, qalloc }
}

#[allow(clippy::too_many_arguments)]
fn quant_partition(
    ctx: &mut Ctx,
    x: &mut [f32],
    mut n: i32,
    mut b: i32,
    mut bb: i32,
    lowband: Option<&[f32]>,
    mut lm: i32,
    gain: f32,
    mut fill: i32,
) -> u32 {
    let b0 = bb;
    let i = ctx.i;
    let mut cm: u32;
    if lm != -1 && b > max_cache_bits(i, lm) + 12 && n > 2 {
        n >>= 1;
        lm -= 1;
        if bb == 1 {
            fill = (fill & 1) | (fill << 1);
        }
        bb = (bb + 1) >> 1;
        let (xa, xb) = x.split_at_mut(n as usize);
        let s = compute_theta(ctx, xa, xb, n, &mut b, bb, b0, lm, false, &mut fill);
        let mid = (1.0f32 / 32768.0) * s.imid as f32;
        let side = (1.0f32 / 32768.0) * s.iside as f32;
        let mut delta = s.delta;
        if b0 > 1 && (s.itheta & 0x3fff) != 0 {
            if s.itheta > 8192 {
                delta -= delta >> (4 - lm);
            } else {
                delta = 0.min(delta + ((n << BITRES) >> (5 - lm)));
            }
        }
        let mut mbits = 0.max(b.min((b - delta) / 2));
        let mut sbits = b - mbits;
        ctx.remaining_bits -= s.qalloc;
        let lowband2 = lowband.map(|l| &l[n as usize..]);
        let mut rebalance = ctx.remaining_bits;
        if mbits >= sbits {
            cm = quant_partition(ctx, xa, n, mbits, bb, lowband, lm, gain * mid, fill);
            rebalance = mbits - (rebalance - ctx.remaining_bits);
            if rebalance > 3 << BITRES && s.itheta != 0 {
                sbits += rebalance - (3 << BITRES);
            }
            cm |= quant_partition(ctx, xb, n, sbits, bb, lowband2, lm, gain * side, fill >> bb) << (b0 >> 1);
        } else {
            cm = quant_partition(ctx, xb, n, sbits, bb, lowband2, lm, gain * side, fill >> bb) << (b0 >> 1);
            rebalance = sbits - (rebalance - ctx.remaining_bits);
            if rebalance > 3 << BITRES && s.itheta != 16384 {
                mbits += rebalance - (3 << BITRES);
            }
            cm |= quant_partition(ctx, xa, n, mbits, bb, lowband, lm, gain * mid, fill);
        }
    } else {
        let mut q = bits2pulses(i, lm, b);
        let mut curr_bits = pulses2bits(i, lm, q);
        ctx.remaining_bits -= curr_bits;
        while ctx.remaining_bits < 0 && q > 0 {
            ctx.remaining_bits += curr_bits;
            q -= 1;
            curr_bits = pulses2bits(i, lm, q);
            ctx.remaining_bits -= curr_bits;
        }
        cm = 0;
        if q != 0 {
            let k = get_pulses(q);
            cm = alg_quant(&mut x[..n as usize], k, ctx.spread, bb as usize, ctx.enc, gain, ctx.resynth, &mut ctx.pvq);
        } else if ctx.resynth {
            // No pulse: fill the band anyway.
            let nu = n as usize;
            let cm_mask = ((1u64 << bb) - 1) as u32;
            fill &= cm_mask as i32;
            if fill == 0 {
                x[..nu].fill(0.0);
            } else {
                if let Some(lb) = lowband {
                    for j in 0..nu {
                        ctx.seed = celt_lcg_rand(ctx.seed);
                        let tmp = f32::from_bits((1.0f32 / 256.0).to_bits() ^ ((!ctx.seed & 0x8000) << 16));
                        x[j] = lb[j] + tmp;
                    }
                    cm = fill as u32;
                } else {
                    for j in 0..nu {
                        ctx.seed = celt_lcg_rand(ctx.seed);
                        x[j] = ((ctx.seed as i32) >> 20) as f32;
                    }
                    cm = cm_mask;
                }
                renormalise_vector(&mut x[..nu], gain);
            }
        }
    }
    cm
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
        unsafe {
            deinterleave_hadamard(tmp, xp, (n_b >> recombine) as usize, (b0 << recombine) as usize, long_blocks)
        };
        if copied {
            unsafe {
                deinterleave_hadamard(
                    tmp,
                    scp,
                    (n_b >> recombine) as usize,
                    (b0 << recombine) as usize,
                    long_blocks,
                )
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

fn stereo_merge(x: &mut [f32], y: &mut [f32], mid: f32) {
    let n = x.len();
    let mut xp = 0f32;
    let mut side = 0f32;
    for j in 0..n {
        xp += y[j] * x[j];
    }
    for j in 0..n {
        side += y[j] * y[j];
    }
    xp = mid * xp;
    let el = mid * mid + side - 2.0f32 * xp;
    let er = mid * mid + side + 2.0f32 * xp;
    if er < 6e-4f32 || el < 6e-4f32 {
        y.copy_from_slice(x);
        return;
    }
    let lgain = celt_rsqrt(el);
    let rgain = celt_rsqrt(er);
    for j in 0..n {
        let l = mid * x[j];
        let r = y[j];
        x[j] = lgain * (l - r);
        y[j] = rgain * (l + r);
    }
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
            let sg = x2[0] * y2[1] - x2[1] * y2[0] < 0.0;
            ctx.enc.bits(sg as u32, 1);
            sign = sg as i32;
        }
        sign = 1 - 2 * sign;
        cm = quant_band(ctx, x2, n, mbits, bb, lowband, lm, lowband_out, 1.0, scratch, orig_fill);
        if ctx.resynth {
            y2[0] = (-sign) as f32 * x2[1];
            y2[1] = sign as f32 * x2[0];
            x[0] = mid * x[0];
            x[1] = mid * x[1];
            y[0] = side * y[0];
            y[1] = side * y[1];
            let tmp = x[0];
            x[0] = tmp - y[0];
            y[0] = tmp + y[0];
            let tmp = x[1];
            x[1] = tmp - y[1];
            y[1] = tmp + y[1];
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

fn inner_prod(x: &[f32], y: &[f32]) -> f32 {
    let mut xy = 0.0f32;
    for (a, b) in x.iter().zip(y) {
        xy += a * b;
    }
    xy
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
    let mut norm = vec![0.0f32; if resynth { norm_len } else { 0 }];
    let mut collapse_masks = [0u8; 2 * NB_EBANDS];
    let mut lowband_offset = 0usize;
    let mut update_lowband = true;
    let mut ctx = Ctx {
        enc,
        pvq: PvqScratch { iy: [0; 176], y: [0.0; 176], signx: [false; 176] },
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
        if resynth
            && (m * eb(i) - n >= m * eb(start) || i == start + 1)
            && (update_lowband || lowband_offset == 0)
        {
            lowband_offset = i;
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
                let lowband: Option<&[f32]> = if eff != -1 { Some(&norm_lo[eff as usize..]) } else { None };
                ctx.enc.save_state(&mut ec_save);
                let ctx_save = ctx.save();
                x_save[..nu].copy_from_slice(xb);
                y_save[..nu].copy_from_slice(yb);
                ctx.theta_round = -1;
                ctx.theta_rounded = false;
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
                let dist0 = w[0] * inner_prod(&x_save[..nu], xb) + w[1] * inner_prod(&y_save[..nu], yb);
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
                    let dist1 = w[0] * inner_prod(&x_save[..nu], xb) + w[1] * inner_prod(&y_save[..nu], yb);
                    if dist0 >= dist1 {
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
                let lowband: Option<&[f32]> = if effective_lowband != -1 { Some(&norm_lo[effective_lowband as usize..]) } else { None };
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
