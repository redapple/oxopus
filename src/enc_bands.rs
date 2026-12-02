//! Band quantisation, encoder side (`celt/bands.c`, `celt/vq.c`, `celt/cwrs.c`),
//! float build, no resynthesis. Without resynthesis the folding state
//! (`lowband`, `fill`, collapse masks, seed) cannot influence the bitstream,
//! so it is not ported. Mono and stereo (no theta RDO: complexity < 8).

use crate::bands::{compute_qn, deinterleave_hadamard, haar1};
use crate::mathops::{bitexact_cos, bitexact_log2tan, celt_sqrt};
use crate::modes::LOGN;
use crate::range_enc::RangeEncoder;
use crate::rate::{bits2pulses, get_pulses, max_cache_bits, pulses2bits};
use crate::tables::*;
use crate::vq::{exp_rotation, pvq_u, pvq_v};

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

/// `op_pvq_search_c` (float build). `x` is destroyed (abs / replaced).
fn op_pvq_search(x: &mut [f32], iy: &mut [i32], k: i32) {
    let n = x.len();
    let mut y = [0.0f32; 176];
    let mut signx = [false; 176];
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
    for _ in 0..pulses_left {
        let mut best_id = 0usize;
        yy += 1.0;
        let mut rxy = xy + x[0];
        let ryy = yy + y[0];
        rxy = rxy * rxy;
        let mut best_den = ryy;
        let mut best_num = rxy;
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

/// `alg_quant` without resynthesis.
fn alg_quant(x: &mut [f32], k: i32, spread: usize, b: usize, enc: &mut RangeEncoder) {
    let n = x.len();
    let mut iy = [0i32; 176];
    exp_rotation(x, n, 1, b, k as usize, spread, false);
    op_pvq_search(x, &mut iy[..n], k);
    encode_pulses(&iy[..n], n, k as usize, enc);
}

struct Ctx<'a> {
    enc: &'a mut RangeEncoder,
    band_e: &'a [f32],
    intensity: i32,
    i: usize,
    spread: usize,
    tf_change: i32,
    remaining_bits: i32,
    avoid_split_noise: bool,
    tmp: [f32; 176],
}

struct Split {
    imid: i32,
    iside: i32,
    delta: i32,
    itheta: i32,
    qalloc: i32,
}

/// `compute_theta`, encoder (`theta_round == 0`).
fn compute_theta(
    ctx: &mut Ctx,
    x: &mut [f32],
    y: &mut [f32],
    n: i32,
    b: &mut i32,
    b0: i32,
    lm: i32,
    stereo: bool,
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
        }
        itheta = 0;
    }
    let _ = inv;
    let qalloc = ctx.enc.tell_frac() as i32 - tell;
    *b -= qalloc;
    let (imid, iside, delta);
    if itheta == 0 {
        imid = 32767;
        iside = 0;
        delta = -16384;
    } else if itheta == 16384 {
        imid = 0;
        iside = 32767;
        delta = 16384;
    } else {
        imid = bitexact_cos(itheta as i16) as i32;
        iside = bitexact_cos((16384 - itheta) as i16) as i32;
        delta = (16384
            + ((((n - 1) << 7) as i16 as i32) * (bitexact_log2tan(iside, imid) as i16 as i32)))
            >> 15;
    }
    Split { imid, iside, delta, itheta, qalloc }
}

fn quant_partition(ctx: &mut Ctx, x: &mut [f32], mut n: i32, mut b: i32, mut bb: i32, mut lm: i32) {
    let b0 = bb;
    let i = ctx.i;
    if lm != -1 && b > max_cache_bits(i, lm) + 12 && n > 2 {
        n >>= 1;
        lm -= 1;
        bb = (bb + 1) >> 1;
        let (xa, xb) = x.split_at_mut(n as usize);
        let s = compute_theta(ctx, xa, xb, n, &mut b, b0, lm, false);
        let _ = (s.imid, s.iside);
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
        let mut rebalance = ctx.remaining_bits;
        if mbits >= sbits {
            quant_partition(ctx, xa, n, mbits, bb, lm);
            rebalance = mbits - (rebalance - ctx.remaining_bits);
            if rebalance > 3 << BITRES && s.itheta != 0 {
                sbits += rebalance - (3 << BITRES);
            }
            quant_partition(ctx, xb, n, sbits, bb, lm);
        } else {
            quant_partition(ctx, xb, n, sbits, bb, lm);
            rebalance = sbits - (rebalance - ctx.remaining_bits);
            if rebalance > 3 << BITRES && s.itheta != 16384 {
                mbits += rebalance - (3 << BITRES);
            }
            quant_partition(ctx, xa, n, mbits, bb, lm);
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
        if q != 0 {
            let k = get_pulses(q);
            alg_quant(&mut x[..n as usize], k, ctx.spread, bb as usize, ctx.enc);
        }
    }
}

fn quant_band(ctx: &mut Ctx, x: &mut [f32], n: i32, b: i32, mut bb: i32, lm: i32) {
    let n0 = n;
    let mut n_b = n / bb;
    let b0_in = bb;
    let long_blocks = b0_in == 1;
    if n == 1 {
        if ctx.remaining_bits >= 1 << BITRES {
            ctx.enc.bits((x[0] < 0.0) as u32, 1);
            ctx.remaining_bits -= 1 << BITRES;
        }
        return;
    }
    let mut tf_change = ctx.tf_change;
    let recombine = if tf_change > 0 { tf_change } else { 0 };
    let xp = x.as_mut_ptr();
    for k in 0..recombine {
        unsafe { haar1(xp, n0 >> k, 1 << k) };
    }
    bb >>= recombine;
    n_b <<= recombine;
    while (n_b & 1) == 0 && tf_change < 0 {
        unsafe { haar1(xp, n_b, bb) };
        bb <<= 1;
        n_b >>= 1;
        tf_change += 1;
    }
    let b0 = bb;
    if b0 > 1 {
        let mut tmp = ctx.tmp;
        unsafe {
            deinterleave_hadamard(&mut tmp, xp, (n_b >> recombine) as usize, (b0 << recombine) as usize, long_blocks)
        };
    }
    quant_partition(ctx, x, n, b, bb, lm);
}

/// `quant_band_stereo` (encoder, no resynthesis).
fn quant_band_stereo(ctx: &mut Ctx, x: &mut [f32], y: &mut [f32], n: i32, mut b: i32, bb: i32, lm: i32) {
    let i = ctx.i;
    if n == 1 {
        for ch in [&*x, &*y] {
            if ctx.remaining_bits >= 1 << BITRES {
                ctx.enc.bits((ch[0] < 0.0) as u32, 1);
                ctx.remaining_bits -= 1 << BITRES;
            }
        }
        return;
    }
    const MIN_STEREO_ENERGY: f32 = 1e-10f32;
    if ctx.band_e[i] < MIN_STEREO_ENERGY || ctx.band_e[NB_EBANDS + i] < MIN_STEREO_ENERGY {
        if ctx.band_e[i] > ctx.band_e[NB_EBANDS + i] {
            y.copy_from_slice(x);
        } else {
            x.copy_from_slice(y);
        }
    }
    let s = compute_theta(ctx, x, y, n, &mut b, bb, lm, true);
    let (delta, itheta, qalloc) = (s.delta, s.itheta, s.qalloc);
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
        if sbits != 0 {
            let sign = x2[0] * y2[1] - x2[1] * y2[0] < 0.0;
            ctx.enc.bits(sign as u32, 1);
        }
        quant_band(ctx, x2, n, mbits, bb, lm);
    } else {
        let mut mbits = 0.max(b.min((b - delta) / 2));
        let mut sbits = b - mbits;
        ctx.remaining_bits -= qalloc;
        let mut rebalance = ctx.remaining_bits;
        if mbits >= sbits {
            quant_band(ctx, x, n, mbits, bb, lm);
            rebalance = mbits - (rebalance - ctx.remaining_bits);
            if rebalance > 3 << BITRES && itheta != 0 {
                sbits += rebalance - (3 << BITRES);
            }
            quant_band(ctx, y, n, sbits, bb, lm);
        } else {
            quant_band(ctx, y, n, sbits, bb, lm);
            rebalance = sbits - (rebalance - ctx.remaining_bits);
            if rebalance > 3 << BITRES && itheta != 16384 {
                mbits += rebalance - (3 << BITRES);
            }
            quant_band(ctx, x, n, mbits, bb, lm);
        }
    }
}

/// `quant_all_bands` (encode, mono or stereo, no resynthesis). `x` holds the
/// channels back to back (`c * n0` values), `band_e` the band energies back
/// to back (`c * NB_EBANDS`).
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
) {
    let m = 1i32 << lm;
    let bb = if short_blocks { m } else { 1 };
    let n0 = x.len() / c;
    let mut ctx = Ctx {
        enc,
        band_e,
        intensity,
        i: 0,
        spread,
        tf_change: 0,
        remaining_bits: 0,
        avoid_split_noise: bb > 1,
        tmp: [0.0; 176],
    };
    for i in start..end {
        ctx.i = i;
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
        ctx.tf_change = tf_res[i];
        let lo = (m * eb(i)) as usize;
        let hi = lo + n as usize;
        if c == 2 {
            if dual_stereo && i as i32 == intensity {
                dual_stereo = false;
            }
            let (xl, xr) = x.split_at_mut(n0);
            if dual_stereo {
                quant_band(&mut ctx, &mut xl[lo..hi], n, b / 2, bb, lm);
                quant_band(&mut ctx, &mut xr[lo..hi], n, b / 2, bb, lm);
            } else {
                quant_band_stereo(&mut ctx, &mut xl[lo..hi], &mut xr[lo..hi], n, b, bb, lm);
            }
        } else {
            quant_band(&mut ctx, &mut x[lo..hi], n, b, bb, lm);
        }
        balance += pulses[i] + tell;
        ctx.avoid_split_noise = false;
    }
}
