//! Float math as compiled by libopus without FLOAT_APPROX: the libm double
//! routines, rounded to float.

pub const PI: f64 = 3.1415926535897931;

#[inline]
pub fn celt_exp2(x: f32) -> f32 {
    (0.6931471805599453094f64 * x as f64).exp() as f32
}

#[inline]
pub fn celt_cos_norm(x: f32) -> f32 {
    ((0.5f32 as f64 * PI) * x as f64).cos() as f32
}

#[inline]
pub fn celt_sqrt(x: f32) -> f32 {
    (x as f64).sqrt() as f32
}

#[inline]
pub fn celt_rsqrt(x: f32) -> f32 {
    1.0f32 / celt_sqrt(x)
}

#[inline]
pub fn celt_lcg_rand(seed: u32) -> u32 {
    1664525u32.wrapping_mul(seed).wrapping_add(1013904223)
}

#[inline]
fn frac_mul16(a: i32, b: i32) -> i32 {
    (16384 + (a as i16 as i32) * (b as i16 as i32)) >> 15
}

pub fn bitexact_cos(x: i16) -> i16 {
    let tmp = (4096 + (x as i32) * (x as i32)) >> 13;
    let x2 = tmp as i16 as i32;
    let x2 = (32767 - x2) + frac_mul16(x2, -7651 + frac_mul16(x2, 8277 + frac_mul16(-626, x2)));
    (1 + x2) as i16
}

/// `EC_ILOG`: number of bits needed to represent `x` (0 for 0).
#[inline]
pub fn ilog(x: u32) -> i32 {
    32 - x.leading_zeros() as i32
}

/// `celt_inner_prod` (float build): one sequential sum, `min(len)` terms.
#[inline]
pub fn inner_prod(x: &[f32], y: &[f32]) -> f32 {
    let mut xy = 0.0f32;
    for (&a, &b) in x.iter().zip(y) {
        xy += a * b;
    }
    xy
}

pub fn bitexact_log2tan(isin: i32, icos: i32) -> i32 {
    let lc = ilog(icos as u32);
    let ls = ilog(isin as u32);
    let icos = icos << (15 - lc);
    let isin = isin << (15 - ls);
    (ls - lc) * (1 << 11) + frac_mul16(isin, frac_mul16(isin, -2597) + 7932)
        - frac_mul16(icos, frac_mul16(icos, -2597) + 7932)
}

pub fn isqrt32(mut val: u32) -> u32 {
    let mut g = 0u32;
    let mut bshift = (ilog(val) - 1) >> 1;
    let mut b = 1u32 << bshift;
    loop {
        let t = ((g << 1) + b) << bshift;
        if t <= val {
            g += b;
            val -= t;
        }
        b >>= 1;
        bshift -= 1;
        if bshift < 0 {
            break;
        }
    }
    g
}

/// `floorf(x) as i32` (saturating, NaN -> 0) without the libm call: the
/// baseline x86-64 target has no `roundss`, so `f32::floor` is a function call.
#[inline(always)]
pub fn floor_i32(x: f32) -> i32 {
    let t = x as i32;
    if (t as f32) > x {
        t.saturating_sub(1)
    } else {
        t
    }
}
