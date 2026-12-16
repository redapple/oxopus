//! Band decoding (`celt/bands.c`, decoder path), float build.
//!
//! This is a deliberately literal port that uses raw pointers: libopus aliases
//! buffers (the last band of X doubles as scratch space, folding reads from
//! the shared `norm` buffer), and the output depends on that aliasing.

use crate::arch::mathops::*;
use crate::celt::modes::LOGN;
use crate::rangecoder::dec::RangeDecoder;
use crate::celt::rate::{bits2pulses, get_pulses, max_cache_bits, pulses2bits};
use crate::celt::tables::*;
use crate::celt::vq::{alg_unquant, renormalise_vector};
use std::ptr;

struct Ctx<'a, 'b> {
    dec: &'a mut RangeDecoder<'b>,
    i: usize,
    intensity: i32,
    spread: usize,
    tf_change: i32,
    remaining_bits: i32,
    seed: u32,
    disable_inv: bool,
    iy: [i32; 176],
    tmp: [f32; 176],
    fast: bool,
}

/// Result of `compute_theta`, shared by both coders.
pub(crate) struct Split {
    pub(crate) inv: bool,
    pub(crate) imid: i32,
    pub(crate) iside: i32,
    pub(crate) delta: i32,
    pub(crate) itheta: i32,
    pub(crate) qalloc: i32,
}

/// What differs between decoding and encoding a partition; `quant_partition` is the shared skeleton
/// (recursion, bit split, rebalancing). Pointers: `x` holds at least `n` values, `lowband` is null
/// or holds `n`, and both may alias neighbouring memory (see the module comment).
pub(crate) trait PartitionCoder {
    fn band(&self) -> usize;
    fn remaining_bits(&mut self) -> &mut i32;
    /// Code the split angle of the two halves of `x` (`n` values each).
    unsafe fn theta(&mut self, x: *mut f32, n: i32, b: &mut i32, bb: i32, b0: i32, lm: i32, fill: &mut i32) -> Split;
    /// Code `k` pulses into `x[..n]`; returns the collapse mask.
    unsafe fn pulses(&mut self, x: *mut f32, n: i32, k: i32, bb: i32, gain: f32) -> u32;
    /// Band without pulses; returns the collapse mask.
    unsafe fn no_pulses(&mut self, x: *mut f32, n: i32, lowband: *const f32, fill: &mut i32, bb: i32, gain: f32)
        -> u32;
}

#[inline]
unsafe fn sl<'x>(p: *mut f32, n: usize) -> &'x mut [f32] {
    std::slice::from_raw_parts_mut(p, n)
}

pub(crate) fn compute_qn(n: i32, b: i32, offset: i32, pulse_cap: i32, stereo: bool) -> i32 {
    const EXP2_TABLE8: [i32; 8] = [16384, 17866, 19483, 21247, 23170, 25267, 27554, 30048];
    let mut n2 = 2 * n - 1;
    if stereo && n == 2 {
        n2 -= 1;
    }
    let mut qb = (b + n2 * offset) / n2;
    qb = qb.min(b - pulse_cap - (4 << BITRES));
    qb = qb.min(8 << BITRES);
    if qb < (1 << BITRES >> 1) {
        1
    } else {
        let qn = EXP2_TABLE8[(qb & 0x7) as usize] >> (14 - (qb >> BITRES));
        (qn + 1) >> 1 << 1
    }
}

/// `(imid, iside, delta)` for a quantised angle `itheta`, narrowing `fill`
/// when the angle is 0 or 16384 (tail of `compute_theta`).
pub(crate) fn theta_split(itheta: i32, n: i32, bb: i32, fill: &mut i32) -> (i32, i32, i32) {
    if itheta == 0 {
        *fill &= (1 << bb) - 1;
        (32767, 0, -16384)
    } else if itheta == 16384 {
        *fill &= ((1 << bb) - 1) << bb;
        (0, 32767, 16384)
    } else {
        let imid = bitexact_cos(itheta as i16) as i32;
        let iside = bitexact_cos((16384 - itheta) as i16) as i32;
        let delta = (16384 + ((((n - 1) << 7) as i16 as i32) * (bitexact_log2tan(iside, imid) as i16 as i32))) >> 15;
        (imid, iside, delta)
    }
}

/// Mid/side bit split of `quant_partition`: `(mbits, sbits)` out of `b`.
pub(crate) fn split_bits(b: i32, b0: i32, itheta: i32, mut delta: i32, n: i32, lm: i32) -> (i32, i32) {
    if b0 > 1 && (itheta & 0x3fff) != 0 {
        if itheta > 8192 {
            delta -= delta >> (4 - lm);
        } else {
            delta = 0.min(delta + ((n << BITRES) >> (5 - lm)));
        }
    }
    let mbits = 0.max(b.min((b - delta) / 2));
    (mbits, b - mbits)
}

/// Pulse count index for `b` bits, backing off while the frame budget
/// `remaining_bits` would go negative (shared by encoder and decoder).
pub(crate) fn take_pulse_budget(i: usize, lm: i32, b: i32, remaining_bits: &mut i32) -> i32 {
    let mut q = bits2pulses(i, lm, b);
    let mut curr_bits = pulses2bits(i, lm, q);
    *remaining_bits -= curr_bits;
    while *remaining_bits < 0 && q > 0 {
        *remaining_bits += curr_bits;
        q -= 1;
        curr_bits = pulses2bits(i, lm, q);
        *remaining_bits -= curr_bits;
    }
    q
}

/// Band with no pulses: noise (no `lowband`) or folded `lowband` plus a
/// +-1/256 offset, renormalised to `gain`; returns the collapse mask. `lowband`
/// may be null and may alias neighbouring memory, hence the raw pointers.
pub(crate) unsafe fn fill_band(
    x: *mut f32,
    n: usize,
    lowband: *const f32,
    seed: &mut u32,
    fill: &mut i32,
    bb: i32,
    gain: f32,
) -> u32 {
    let cm_mask = ((1u64 << bb) - 1) as u32;
    *fill &= cm_mask as i32;
    if *fill == 0 {
        ptr::write_bytes(x, 0, n);
        return 0;
    }

    let cm = if lowband.is_null() {
        for j in 0..n {
            *seed = celt_lcg_rand(*seed);
            *x.add(j) = ((*seed as i32) >> 20) as f32;
        }
        cm_mask
    } else {
        for j in 0..n {
            *seed = celt_lcg_rand(*seed);
            // +-1/256 by seed bit 15, branchless (the sign is random).
            let tmp = f32::from_bits((1.0f32 / 256.0).to_bits() ^ ((!*seed & 0x8000) << 16));
            *x.add(j) = *lowband.add(j) + tmp;
        }
        *fill as u32
    };
    renormalise_vector(sl(x, n), gain);
    cm
}

fn compute_theta(ctx: &mut Ctx, n: i32, b: &mut i32, bb: i32, b0: i32, lm: i32, stereo: bool, fill: &mut i32) -> Split {
    let i = ctx.i;
    let pulse_cap = LOGN[i] as i32 + lm * (1 << BITRES);
    let offset = (pulse_cap >> 1) - if stereo && n == 2 { QTHETA_OFFSET_TWOPHASE } else { QTHETA_OFFSET };
    let mut qn = compute_qn(n, *b, offset, pulse_cap, stereo);
    if stereo && i as i32 >= ctx.intensity {
        qn = 1;
    }
    let tell = ctx.dec.tell_frac() as i32;
    let mut itheta = 0i32;
    let mut inv = false;
    if qn != 1 {
        if stereo && n > 2 {
            let p0 = 3i32;
            let x0 = qn / 2;
            let ft = p0 * (x0 + 1) + x0;
            let fs = ctx.dec.decode(ft as u32) as i32;
            let x = if fs < (x0 + 1) * p0 { fs / p0 } else { x0 + 1 + (fs - (x0 + 1) * p0) };
            let fl = if x <= x0 { p0 * x } else { (x - 1 - x0) + (x0 + 1) * p0 };
            let fh = if x <= x0 { p0 * (x + 1) } else { (x - x0) + (x0 + 1) * p0 };
            ctx.dec.update(fl as u32, fh as u32, ft as u32);
            itheta = x;
        } else if b0 > 1 || stereo {
            itheta = ctx.dec.uint((qn + 1) as u32) as i32;
        } else {
            let ft = ((qn >> 1) + 1) * ((qn >> 1) + 1);
            let fm = ctx.dec.decode(ft as u32) as i32;
            let (fs, fl);
            if fm < (((qn >> 1) * ((qn >> 1) + 1)) >> 1) {
                itheta = (isqrt32(8 * fm as u32 + 1) as i32 - 1) >> 1;
                fs = itheta + 1;
                fl = (itheta * (itheta + 1)) >> 1;
            } else {
                itheta = (2 * (qn + 1) - isqrt32(8 * (ft - fm - 1) as u32 + 1) as i32) >> 1;
                fs = qn + 1 - itheta;
                fl = ft - (((qn + 1 - itheta) * (qn + 2 - itheta)) >> 1);
            }
            ctx.dec.update(fl as u32, (fl + fs) as u32, ft as u32);
        }
        itheta = ((itheta as u32 * 16384) / qn as u32) as i32;
    } else if stereo {
        if *b > 2 << BITRES && ctx.remaining_bits > 2 << BITRES {
            inv = ctx.dec.bit_logp(2);
        }
        if ctx.disable_inv {
            inv = false;
        }
        itheta = 0;
    }
    let qalloc = ctx.dec.tell_frac() as i32 - tell;
    *b -= qalloc;
    let (imid, iside, delta) = theta_split(itheta, n, bb, fill);
    Split { inv, imid, iside, delta, itheta, qalloc }
}

unsafe fn quant_band_n1(ctx: &mut Ctx, x: *mut f32, y: *mut f32, lowband_out: *mut f32) -> u32 {
    let stereo = !y.is_null();
    let mut cur = x;
    for _ in 0..1 + stereo as usize {
        let mut sign = 0;
        if ctx.remaining_bits >= 1 << BITRES {
            sign = ctx.dec.bits(1);
            ctx.remaining_bits -= 1 << BITRES;
        }
        *cur = if sign != 0 { -1.0 } else { 1.0 };
        cur = y;
    }
    if !lowband_out.is_null() {
        *lowband_out = *x;
    }
    1
}

impl PartitionCoder for Ctx<'_, '_> {
    fn band(&self) -> usize {
        self.i
    }
    fn remaining_bits(&mut self) -> &mut i32 {
        &mut self.remaining_bits
    }
    unsafe fn theta(&mut self, _x: *mut f32, n: i32, b: &mut i32, bb: i32, b0: i32, lm: i32, fill: &mut i32) -> Split {
        compute_theta(self, n, b, bb, b0, lm, false, fill)
    }
    unsafe fn pulses(&mut self, x: *mut f32, n: i32, k: i32, bb: i32, gain: f32) -> u32 {
        alg_unquant(
            sl(x, n as usize),
            n as usize,
            k as usize,
            self.spread,
            bb as usize,
            self.dec,
            gain,
            &mut self.iy,
            self.fast,
        )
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
        fill_band(x, n as usize, lowband, &mut self.seed, fill, bb, gain)
    }
}

/// `quant_partition`, shared by the decoder and the encoder.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn quant_partition<C: PartitionCoder>(
    ctx: &mut C,
    x: *mut f32,
    mut n: i32,
    mut b: i32,
    mut bb: i32,
    lowband: *mut f32,
    mut lm: i32,
    gain: f32,
    mut fill: i32,
) -> u32 {
    let b0 = bb;
    let i = ctx.band();
    let mut cm: u32;
    if lm != -1 && b > max_cache_bits(i, lm) + 12 && n > 2 {
        n >>= 1;
        let y = x.add(n as usize);
        lm -= 1;
        if bb == 1 {
            fill = (fill & 1) | (fill << 1);
        }
        bb = (bb + 1) >> 1;
        let s = ctx.theta(x, n, &mut b, bb, b0, lm, &mut fill);
        let mid = (1.0f32 / 32768.0) * s.imid as f32;
        let side = (1.0f32 / 32768.0) * s.iside as f32;
        let (mut mbits, mut sbits) = split_bits(b, b0, s.itheta, s.delta, n, lm);
        *ctx.remaining_bits() -= s.qalloc;
        let next_lowband2 = if lowband.is_null() { ptr::null_mut() } else { lowband.add(n as usize) };
        let mut rebalance = *ctx.remaining_bits();
        if mbits >= sbits {
            cm = quant_partition(ctx, x, n, mbits, bb, lowband, lm, gain * mid, fill);
            rebalance = mbits - (rebalance - *ctx.remaining_bits());
            if rebalance > 3 << BITRES && s.itheta != 0 {
                sbits += rebalance - (3 << BITRES);
            }
            cm |= quant_partition(ctx, y, n, sbits, bb, next_lowband2, lm, gain * side, fill >> bb) << (b0 >> 1);
        } else {
            cm = quant_partition(ctx, y, n, sbits, bb, next_lowband2, lm, gain * side, fill >> bb) << (b0 >> 1);
            rebalance = sbits - (rebalance - *ctx.remaining_bits());
            if rebalance > 3 << BITRES && s.itheta != 16384 {
                mbits += rebalance - (3 << BITRES);
            }
            cm |= quant_partition(ctx, x, n, mbits, bb, lowband, lm, gain * mid, fill);
        }
    } else {
        let q = take_pulse_budget(i, lm, b, ctx.remaining_bits());
        if q != 0 {
            cm = ctx.pulses(x, n, get_pulses(q), bb, gain);
        } else {
            cm = ctx.no_pulses(x, n, lowband, &mut fill, bb, gain);
        }
    }
    cm
}

/// `haar1`: in-place Haar transform of `stride` interleaved blocks of `n0` values.
pub(crate) fn haar1_slice(x: &mut [f32], n0: usize, stride: usize) {
    let n0 = n0 >> 1;
    #[cfg(target_arch = "aarch64")]
    if crate::arch::cpu::neon() && (stride == 1 || stride == 2 || stride % 4 == 0) {
        let x = &mut x[..2 * n0 * stride];
        // SAFETY: `x` holds `2 * n0 * stride` values; in place (equal pointers) is allowed.
        unsafe { haar1_neon(x.as_ptr(), x.as_mut_ptr(), n0, stride) };
        return;
    }
    for i in 0..stride {
        for j in 0..n0 {
            let a = x[stride * 2 * j + i];
            let b = x[stride * (2 * j + 1) + i];
            let tmp1 = 0.70710678f32 * a;
            let tmp2 = 0.70710678f32 * b;
            x[stride * 2 * j + i] = tmp1 + tmp2;
            x[stride * (2 * j + 1) + i] = tmp1 - tmp2;
        }
    }
}

/// NEON `haar1` for `stride` 1, 2 or a multiple of 4, from `src` into `dst` (the same pointer for in
/// place): both hold `2 * n0 * stride` values in `2 * n0` rows of `stride`; row `2j` is the `a` of
/// pair `j`, row `2j + 1` its `b`. Four values per step, each lane the scalar
/// `(k*a + k*b, k*a - k*b)` (separate products, no fusing).
///
/// # Safety
/// `src` and `dst` are valid for `2 * n0 * stride` values and are either equal or do not overlap.
#[cfg(target_arch = "aarch64")]
unsafe fn haar1_neon(src: *const f32, dst: *mut f32, n0: usize, stride: usize) {
    use std::arch::aarch64::*;
    debug_assert!(stride == 1 || stride == 2 || stride % 4 == 0);
    let k = vdupq_n_f32(0.70710678f32);
    let mut j = 0;
    match stride {
        1 => {
            while j + 4 <= n0 {
                let float32x4x2_t(a, b) = vld2q_f32(src.add(2 * j));
                let (t1, t2) = (vmulq_f32(k, a), vmulq_f32(k, b));
                vst2q_f32(dst.add(2 * j), float32x4x2_t(vaddq_f32(t1, t2), vsubq_f32(t1, t2)));
                j += 4;
            }
        }
        2 => {
            // a pair of rows is [a0 a1 b0 b1]: treat (a0 a1) and (b0 b1) as two 64-bit lanes
            while j + 2 <= n0 {
                let float64x2x2_t(a, b) = vld2q_f64(src.add(4 * j) as *const f64);
                let (a, b) = (vreinterpretq_f32_f64(a), vreinterpretq_f32_f64(b));
                let (t1, t2) = (vmulq_f32(k, a), vmulq_f32(k, b));
                let (na, nb) = (vaddq_f32(t1, t2), vsubq_f32(t1, t2));
                vst2q_f64(
                    dst.add(4 * j) as *mut f64,
                    float64x2x2_t(vreinterpretq_f64_f32(na), vreinterpretq_f64_f32(nb)),
                );
                j += 2;
            }
        }
        _ => {
            for j in 0..n0 {
                let (sa, sb) = (src.add(2 * j * stride), src.add((2 * j + 1) * stride));
                let (da, db) = (dst.add(2 * j * stride), dst.add((2 * j + 1) * stride));
                for i in (0..stride).step_by(4) {
                    let (a, b) = (vld1q_f32(sa.add(i)), vld1q_f32(sb.add(i)));
                    let (t1, t2) = (vmulq_f32(k, a), vmulq_f32(k, b));
                    vst1q_f32(da.add(i), vaddq_f32(t1, t2));
                    vst1q_f32(db.add(i), vsubq_f32(t1, t2));
                }
            }
            return;
        }
    }
    // the pairs left over (stride 1 or 2)
    for j in j..n0 {
        for i in 0..stride {
            let (ia, ib) = (stride * 2 * j + i, stride * (2 * j + 1) + i);
            let (a, b) = (*src.add(ia), *src.add(ib));
            let (t1, t2) = (0.70710678f32 * a, 0.70710678f32 * b);
            *dst.add(ia) = t1 + t2;
            *dst.add(ib) = t1 - t2;
        }
    }
}

/// `haar1` from `src` into `dst` (distinct slices, at least `2 * (n0 / 2) * stride` values each):
/// `dst = haar1(src)` without the copy that `copy_from_slice` + [`haar1_slice`] would need.
pub(crate) fn haar1_to(src: &[f32], dst: &mut [f32], n0: usize, stride: usize) {
    let len = 2 * (n0 >> 1) * stride;
    let (src, dst) = (&src[..len], &mut dst[..len]);
    #[cfg(target_arch = "aarch64")]
    if crate::arch::cpu::neon() && (stride == 1 || stride == 2 || stride % 4 == 0) {
        // SAFETY: both slices hold `len` values and cannot overlap (`&` and `&mut`).
        unsafe { haar1_neon(src.as_ptr(), dst.as_mut_ptr(), n0 >> 1, stride) };
        return;
    }
    dst.copy_from_slice(src);
    haar1_slice(dst, n0, stride);
}

/// Pointer form of [`haar1_slice`] for the aliasing band code.
pub(crate) unsafe fn haar1(x: *mut f32, n0: i32, stride: i32) {
    haar1_slice(sl(x, (stride * (n0 >> 1) * 2) as usize), n0 as usize, stride as usize);
}

pub(crate) unsafe fn deinterleave_hadamard(
    tmp: &mut [f32; 176],
    x: *mut f32,
    n0: usize,
    stride: usize,
    hadamard: bool,
) {
    let n = n0 * stride;
    if hadamard {
        let ordery = &ORDERY_TABLE[stride - 2..];
        for i in 0..stride {
            for j in 0..n0 {
                tmp[ordery[i] * n0 + j] = *x.add(j * stride + i);
            }
        }
    } else {
        for i in 0..stride {
            for j in 0..n0 {
                tmp[i * n0 + j] = *x.add(j * stride + i);
            }
        }
    }
    ptr::copy_nonoverlapping(tmp.as_ptr(), x, n);
}

pub(crate) unsafe fn interleave_hadamard(tmp: &mut [f32; 176], x: *mut f32, n0: usize, stride: usize, hadamard: bool) {
    let n = n0 * stride;
    if hadamard {
        let ordery = &ORDERY_TABLE[stride - 2..];
        for i in 0..stride {
            for j in 0..n0 {
                tmp[j * stride + i] = *x.add(ordery[i] * n0 + j);
            }
        }
    } else {
        for i in 0..stride {
            for j in 0..n0 {
                tmp[j * stride + i] = *x.add(i * n0 + j);
            }
        }
    }
    ptr::copy_nonoverlapping(tmp.as_ptr(), x, n);
}

#[allow(clippy::too_many_arguments)]
unsafe fn quant_band(
    ctx: &mut Ctx,
    x: *mut f32,
    n: i32,
    b: i32,
    mut bb: i32,
    mut lowband: *mut f32,
    lm: i32,
    lowband_out: *mut f32,
    gain: f32,
    lowband_scratch: *mut f32,
    mut fill: i32,
) -> u32 {
    const BIT_INTERLEAVE: [i32; 16] = [0, 1, 1, 1, 2, 3, 3, 3, 2, 3, 3, 3, 2, 3, 3, 3];
    const BIT_DEINTERLEAVE: [u32; 16] =
        [0x00, 0x03, 0x0C, 0x0F, 0x30, 0x33, 0x3C, 0x3F, 0xC0, 0xC3, 0xCC, 0xCF, 0xF0, 0xF3, 0xFC, 0xFF];
    let n0 = n;
    let mut n_b = n;
    let mut b0 = bb;
    let mut time_divide = 0;
    let mut recombine = 0;
    let long_blocks = b0 == 1;
    let mut tf_change = ctx.tf_change;
    n_b = (n_b as u32 / bb as u32) as i32;
    if n == 1 {
        return quant_band_n1(ctx, x, ptr::null_mut(), lowband_out);
    }
    if tf_change > 0 {
        recombine = tf_change;
    }
    if !lowband_scratch.is_null()
        && !lowband.is_null()
        && (recombine != 0 || ((n_b & 1) == 0 && tf_change < 0) || b0 > 1)
    {
        ptr::copy(lowband, lowband_scratch, n as usize);
        lowband = lowband_scratch;
    }
    for k in 0..recombine {
        if !lowband.is_null() {
            haar1(lowband, n >> k, 1 << k);
        }
        fill = BIT_INTERLEAVE[(fill & 0xF) as usize] | BIT_INTERLEAVE[(fill >> 4) as usize] << 2;
    }
    bb >>= recombine;
    n_b <<= recombine;
    while (n_b & 1) == 0 && tf_change < 0 {
        if !lowband.is_null() {
            haar1(lowband, n_b, bb);
        }
        fill |= fill << bb;
        bb <<= 1;
        n_b >>= 1;
        time_divide += 1;
        tf_change += 1;
    }
    b0 = bb;
    let n_b0 = n_b;
    if b0 > 1 && !lowband.is_null() {
        deinterleave_hadamard(
            &mut ctx.tmp,
            lowband,
            (n_b >> recombine) as usize,
            (b0 << recombine) as usize,
            long_blocks,
        );
    }
    let mut cm = quant_partition(ctx, x, n, b, bb, lowband, lm, gain, fill);
    if b0 > 1 {
        interleave_hadamard(&mut ctx.tmp, x, (n_b >> recombine) as usize, (b0 << recombine) as usize, long_blocks);
    }
    n_b = n_b0;
    bb = b0;
    for _ in 0..time_divide {
        bb >>= 1;
        n_b <<= 1;
        cm |= cm >> bb;
        haar1(x, n_b, bb);
    }
    for k in 0..recombine {
        cm = BIT_DEINTERLEAVE[cm as usize];
        haar1(x, n0 >> k, 1 << k);
    }
    bb <<= recombine;
    if !lowband_out.is_null() {
        let nn = celt_sqrt(n0 as f32);
        for j in 0..n0 as usize {
            *lowband_out.add(j) = nn * *x.add(j);
        }
    }
    cm & ((1u32 << bb) - 1)
}

/// `stereo_merge`: M/S -> L/R of one band, `mid` being the mid-channel gain.
pub(crate) fn stereo_merge(x: &mut [f32], y: &mut [f32], mid: f32) {
    let n = x.len();
    // celt_inner_prod_norm_shift(Y, X) and (Y, Y): serial, or SSE in the encoder's stock x86 mode
    let mut xp = crate::arch::mathops::celt_inner_prod(y, x);
    let side = crate::arch::mathops::celt_inner_prod(y, y);
    xp *= mid;
    // stock arm64 (encoder only): `mid*mid + side` fused; `+- 2*xp` is exact either way
    let mm = crate::arch::mathops::madd(mid, mid, side, crate::arch::stock_x86::arm_fma());
    let el = mm - 2.0f32 * xp;
    let er = mm + 2.0f32 * xp;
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

#[allow(clippy::too_many_arguments)]
unsafe fn quant_band_stereo(
    ctx: &mut Ctx,
    x: *mut f32,
    y: *mut f32,
    n: i32,
    mut b: i32,
    bb: i32,
    lowband: *mut f32,
    lm: i32,
    lowband_out: *mut f32,
    lowband_scratch: *mut f32,
    mut fill: i32,
) -> u32 {
    if n == 1 {
        return quant_band_n1(ctx, x, y, lowband_out);
    }
    let orig_fill = fill;
    let s = compute_theta(ctx, n, &mut b, bb, bb, lm, true, &mut fill);
    let mid = (1.0f32 / 32768.0) * s.imid as f32;
    let side = (1.0f32 / 32768.0) * s.iside as f32;
    let mut cm;
    if n == 2 {
        let mut mbits = b;
        let mut sbits = 0;
        if s.itheta != 0 && s.itheta != 16384 {
            sbits = 1 << BITRES;
        }
        mbits -= sbits;
        let c = s.itheta > 8192;
        ctx.remaining_bits -= s.qalloc + sbits;
        let (x2, y2) = if c { (y, x) } else { (x, y) };
        let mut sign = 0i32;
        if sbits != 0 {
            sign = ctx.dec.bits(1) as i32;
        }
        sign = 1 - 2 * sign;
        cm = quant_band(ctx, x2, n, mbits, bb, lowband, lm, lowband_out, 1.0, lowband_scratch, orig_fill);
        *y2 = (-sign) as f32 * *x2.add(1);
        *y2.add(1) = sign as f32 * *x2;
        *x *= mid;
        *x.add(1) = mid * *x.add(1);
        *y *= side;
        *y.add(1) = side * *y.add(1);
        let tmp = *x;
        *x = tmp - *y;
        *y += tmp;
        let tmp = *x.add(1);
        *x.add(1) = tmp - *y.add(1);
        *y.add(1) = tmp + *y.add(1);
    } else {
        let mut mbits = 0.max(b.min((b - s.delta) / 2));
        let mut sbits = b - mbits;
        ctx.remaining_bits -= s.qalloc;
        let mut rebalance = ctx.remaining_bits;
        if mbits >= sbits {
            cm = quant_band(ctx, x, n, mbits, bb, lowband, lm, lowband_out, 1.0, lowband_scratch, fill);
            rebalance = mbits - (rebalance - ctx.remaining_bits);
            if rebalance > 3 << BITRES && s.itheta != 0 {
                sbits += rebalance - (3 << BITRES);
            }
            cm |= quant_band(
                ctx,
                y,
                n,
                sbits,
                bb,
                ptr::null_mut(),
                lm,
                ptr::null_mut(),
                side,
                ptr::null_mut(),
                fill >> bb,
            );
        } else {
            cm = quant_band(
                ctx,
                y,
                n,
                sbits,
                bb,
                ptr::null_mut(),
                lm,
                ptr::null_mut(),
                side,
                ptr::null_mut(),
                fill >> bb,
            );
            rebalance = sbits - (rebalance - ctx.remaining_bits);
            if rebalance > 3 << BITRES && s.itheta != 16384 {
                mbits += rebalance - (3 << BITRES);
            }
            cm |= quant_band(ctx, x, n, mbits, bb, lowband, lm, lowband_out, 1.0, lowband_scratch, fill);
        }
    }
    if n != 2 {
        stereo_merge(sl(x, n as usize), sl(y, n as usize), mid);
    }
    if s.inv {
        for j in 0..n as usize {
            *y.add(j) = -*y.add(j);
        }
    }
    cm
}

/// Decodes all bands into `x` (C*N floats, channel-major). Returns the
/// collapse masks; `seed` is updated as in libopus.
#[allow(clippy::too_many_arguments)]
pub fn quant_all_bands(
    start: usize,
    end: usize,
    x: &mut [f32],
    c: usize,
    collapse_masks: &mut [u8],
    pulses: &[i32; NB_EBANDS],
    short_blocks: bool,
    spread: usize,
    mut dual_stereo: bool,
    intensity: i32,
    tf_res: &[i32],
    total_bits: i32,
    mut balance: i32,
    dec: &mut RangeDecoder,
    lm: usize,
    coded_bands: usize,
    seed: &mut u32,
    disable_inv: bool,
    norm_buf: &mut [f32],
    fast: bool,
) {
    let m = 1i32 << lm;
    let nn = (m * eb(NB_EBANDS)) as usize;
    let bb = if short_blocks { m } else { 1 };
    let norm_offset = m * eb(start);
    let norm_len = (m * eb(NB_EBANDS - 1) - norm_offset) as usize;
    let mut ctx = Ctx {
        dec,
        i: 0,
        intensity,
        spread,
        tf_change: 0,
        remaining_bits: 0,
        seed: *seed,
        disable_inv,
        iy: [0; 176],
        tmp: [0.0; 176],
        fast,
    };
    unsafe {
        let x_ = x.as_mut_ptr();
        let y_ = if c == 2 { x_.add(nn) } else { ptr::null_mut() };
        let norm = norm_buf.as_mut_ptr();
        let norm2 = norm.add(norm_len);
        let mut lowband_scratch = x_.add((m * eb(NB_EBANDS - 1)) as usize);
        let mut lowband_offset = 0usize;
        let mut update_lowband = true;
        for i in start..end {
            ctx.i = i;
            let last = i == end - 1;
            let xb = x_.add((m * eb(i)) as usize);
            let yb = if c == 2 { y_.add((m * eb(i)) as usize) } else { ptr::null_mut() };
            let n = m * eb(i + 1) - m * eb(i);
            let tell = ctx.dec.tell_frac() as i32;
            if i != start {
                balance -= tell;
            }
            let remaining_bits = total_bits - tell - 1;
            ctx.remaining_bits = remaining_bits;
            let b = if i < coded_bands {
                let curr_balance = balance / (3.min(coded_bands as i32 - i as i32));
                0.max(16383.min((remaining_bits + 1).min(pulses[i] + curr_balance)))
            } else {
                0
            };
            if (m * eb(i) - n >= m * eb(start) || i == start + 1) && (update_lowband || lowband_offset == 0) {
                lowband_offset = i;
            }
            if i == start + 1 {
                // special_hybrid_folding: duplicate enough of the first band's
                // folding data to fold the second one (no-op for start == 0).
                let n1 = (m * (eb(start + 1) - eb(start))) as usize;
                let n2 = (m * (eb(start + 2) - eb(start + 1))) as usize;
                if n2 > n1 {
                    ptr::copy(norm.add(2 * n1 - n2), norm.add(n1), n2 - n1);
                    if dual_stereo {
                        ptr::copy(norm2.add(2 * n1 - n2), norm2.add(n1), n2 - n1);
                    }
                }
            }
            let tf_change = tf_res[i];
            ctx.tf_change = tf_change;
            if last {
                lowband_scratch = ptr::null_mut();
            }
            let mut effective_lowband: i32 = -1;
            let (mut x_cm, mut y_cm): (u32, u32);
            if lowband_offset != 0 && (spread != 3 || bb > 1 || tf_change < 0) {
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
            if dual_stereo && i as i32 == intensity {
                dual_stereo = false;
                for j in 0..(m * eb(i) - norm_offset) as usize {
                    *norm.add(j) = 0.5f32 * (*norm.add(j) + *norm2.add(j));
                }
            }
            let lb = |base: *mut f32| {
                if effective_lowband != -1 {
                    base.add(effective_lowband as usize)
                } else {
                    ptr::null_mut()
                }
            };
            let lo = |base: *mut f32| {
                if last {
                    ptr::null_mut()
                } else {
                    base.add((m * eb(i) - norm_offset) as usize)
                }
            };
            if dual_stereo {
                x_cm = quant_band(
                    &mut ctx,
                    xb,
                    n,
                    b / 2,
                    bb,
                    lb(norm),
                    lm as i32,
                    lo(norm),
                    1.0,
                    lowband_scratch,
                    x_cm as i32,
                );
                y_cm = quant_band(
                    &mut ctx,
                    yb,
                    n,
                    b / 2,
                    bb,
                    lb(norm2),
                    lm as i32,
                    lo(norm2),
                    1.0,
                    lowband_scratch,
                    y_cm as i32,
                );
            } else {
                if !yb.is_null() {
                    x_cm = quant_band_stereo(
                        &mut ctx,
                        xb,
                        yb,
                        n,
                        b,
                        bb,
                        lb(norm),
                        lm as i32,
                        lo(norm),
                        lowband_scratch,
                        (x_cm | y_cm) as i32,
                    );
                } else {
                    x_cm = quant_band(
                        &mut ctx,
                        xb,
                        n,
                        b,
                        bb,
                        lb(norm),
                        lm as i32,
                        lo(norm),
                        1.0,
                        lowband_scratch,
                        (x_cm | y_cm) as i32,
                    );
                }
                y_cm = x_cm;
            }
            collapse_masks[i * c] = x_cm as u8;
            collapse_masks[i * c + c - 1] = y_cm as u8;
            balance += pulses[i] + tell;
            update_lowband = b > (n << BITRES);
        }
    }
    *seed = ctx.seed;
}

/// `anti_collapse` (decoder, float build).
#[allow(clippy::too_many_arguments)]
pub fn anti_collapse(
    x_: &mut [f32],
    collapse_masks: &[u8],
    lm: usize,
    c: usize,
    size: usize,
    start: usize,
    end: usize,
    log_e: &[f32],
    prev1_log_e: &[f32],
    prev2_log_e: &[f32],
    pulses: &[i32; NB_EBANDS],
    mut seed: u32,
) {
    for i in start..end {
        let n0 = (eb(i + 1) - eb(i)) as usize;
        let depth = (((1 + pulses[i]) as u32 / n0 as u32) >> lm) as i32;
        let thresh = 0.5f32 * celt_exp2(-0.125f32 * depth as f32);
        let sqrt_1 = celt_rsqrt((n0 << lm) as f32);
        for ch in 0..c {
            let mut prev1 = prev1_log_e[ch * NB_EBANDS + i];
            let mut prev2 = prev2_log_e[ch * NB_EBANDS + i];
            if c == 1 {
                let a = prev1_log_e[NB_EBANDS + i];
                let b = prev2_log_e[NB_EBANDS + i];
                prev1 = if prev1 > a { prev1 } else { a };
                prev2 = if prev2 > b { prev2 } else { b };
            }
            let mn = if prev1 < prev2 { prev1 } else { prev2 };
            let mut ediff = log_e[ch * NB_EBANDS + i] - mn;
            ediff = if 0.0 > ediff { 0.0 } else { ediff };
            let mut r = 2.0f32 * celt_exp2(-ediff);
            if lm == 3 {
                r *= 1.41421356f32;
            }
            r = if thresh < r { thresh } else { r };
            r *= sqrt_1;
            let xoff = ch * size + ((EBANDS[i] as usize) << lm);
            let mut renormalize = false;
            for k in 0..1usize << lm {
                if collapse_masks[i * c + ch] & (1 << k) == 0 {
                    for j in 0..n0 {
                        seed = celt_lcg_rand(seed);
                        x_[xoff + (j << lm) + k] = if seed & 0x8000 != 0 { r } else { -r };
                    }
                    renormalize = true;
                }
            }
            if renormalize {
                renormalise_vector(&mut x_[xoff..xoff + (n0 << lm)], 1.0);
            }
        }
    }
}

/// `denormalise_bands` (float build): freq = X * 2^(bandLogE + eMeans).
pub fn denormalise_bands(
    x: &[f32],
    freq: &mut [f32],
    band_log_e: &[f32],
    start: usize,
    end: usize,
    m: usize,
    silence: bool,
) {
    let n = m * crate::celt::tables::SHORT_MDCT_SIZE;
    let mut bound = m * EBANDS[end] as usize;
    let (mut start, mut end) = (start, end);
    if silence {
        bound = 0;
        start = 0;
        end = 0;
    }
    for v in freq[..m * EBANDS[start] as usize].iter_mut() {
        *v = 0.0;
    }
    for i in start..end {
        let j0 = m * EBANDS[i] as usize;
        let j1 = m * EBANDS[i + 1] as usize;
        let lg = band_log_e[i] + EMEANS[i];
        let g = celt_exp2(if 32.0f32 < lg { 32.0 } else { lg });
        let (xs, fs) = (&x[j0..j1], &mut freq[j0..j1]);
        for (f, v) in fs.iter_mut().zip(xs) {
            *f = *v * g;
        }
    }
    for v in freq[bound..n].iter_mut() {
        *v = 0.0;
    }
}

#[cfg(test)]
mod haar_tests {
    use super::haar1_slice;

    #[test]
    fn haar1_slice_matches_scalar_definition() {
        let mut seed = 3u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        for stride in [1usize, 2, 3, 4, 8, 16] {
            for n0 in 0..=45usize {
                let len = 2 * (n0 >> 1) * stride;
                let x0: Vec<f32> = (0..len + 5).map(|_| rnd()).collect();
                let mut want = x0.clone();
                for i in 0..stride {
                    for j in 0..n0 >> 1 {
                        let (a, b) = (want[stride * 2 * j + i], want[stride * (2 * j + 1) + i]);
                        let (t1, t2) = (0.70710678f32 * a, 0.70710678f32 * b);
                        want[stride * 2 * j + i] = t1 + t2;
                        want[stride * (2 * j + 1) + i] = t1 - t2;
                    }
                }
                let mut got = x0.clone();
                haar1_slice(&mut got, n0, stride);
                assert!(got.iter().zip(&want).all(|(p, q)| p.to_bits() == q.to_bits()), "stride {stride} n0 {n0}");
            }
        }
    }
}
