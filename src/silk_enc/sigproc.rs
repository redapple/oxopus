//! Fixed-point signal-processing helpers only the encoder uses
//! (`Inlines.h`, `lin2log.c`, `sigm_Q15.c`, `SigProc_FIX.h`).

use crate::silk::{clz32, ror32, smlawb, smulbb};

/// `silk_CLZ_FRAC`: leading zeros and the 7 bits after the leading one.
#[inline]
pub(crate) fn clz_frac(x: i32) -> (i32, i32) {
    let lz = clz32(x);
    (lz, ror32(x, 24 - lz) & 0x7f)
}

/// `silk_lin2log`: approximation of 128 * log2(x).
pub(crate) fn lin2log(x: i32) -> i32 {
    let (lz, frac) = clz_frac(x);
    smlawb(frac, frac * (128 - frac), 179) + ((31 - lz) << 7)
}

/// `silk_SQRT_APPROX`.
pub(crate) fn sqrt_approx(x: i32) -> i32 {
    if x <= 0 {
        return 0;
    }
    let (lz, frac) = clz_frac(x);
    let mut y = if lz & 1 != 0 { 32768 } else { 46214 };
    y >>= lz >> 1;
    smlawb(y, y, smulbb(213, frac))
}

const SIGM_SLOPE_Q10: [i32; 6] = [237, 153, 73, 30, 12, 7];
const SIGM_POS_Q15: [i32; 6] = [16384, 23955, 28861, 31213, 32178, 32548];
const SIGM_NEG_Q15: [i32; 6] = [16384, 8812, 3906, 1554, 589, 219];

/// `silk_sigm_Q15`: approximate sigmoid, Q5 in, Q15 out.
pub(crate) fn sigm_q15(in_q5: i32) -> i32 {
    if in_q5 < 0 {
        let x = -in_q5;
        if x >= 6 * 32 {
            0
        } else {
            let i = (x >> 5) as usize;
            SIGM_NEG_Q15[i] - smulbb(SIGM_SLOPE_Q10[i], x & 0x1f)
        }
    } else if in_q5 >= 6 * 32 {
        32767
    } else {
        let i = (in_q5 >> 5) as usize;
        SIGM_POS_Q15[i] + smulbb(SIGM_SLOPE_Q10[i], in_q5 & 0x1f)
    }
}

/// `silk_ADD_POS_SAT32`.
#[inline]
pub(crate) fn add_pos_sat32(a: i32, b: i32) -> i32 {
    if (a as u32).wrapping_add(b as u32) & 0x8000_0000 != 0 {
        i32::MAX
    } else {
        a.wrapping_add(b)
    }
}

/// `silk_SMLABB`.
#[inline]
pub(crate) fn smlabb(a: i32, b: i32, c: i32) -> i32 {
    a.wrapping_add(smulbb(b, c))
}
