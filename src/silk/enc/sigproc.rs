//! Fixed-point signal-processing helpers only the encoder uses
//! (`Inlines.h`, `lin2log.c`, `sigm_Q15.c`, `SigProc_FIX.h`).

use crate::silk::decoder::{clz32, ror32, smlawb, smulbb};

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

const TRANSITION_FRAMES: i32 = 5120 / 20;
const TRANSITION_INT_NUM: usize = 5;
/// `silk_Transition_LP_B_Q28` / `silk_Transition_LP_A_Q28`: elliptic filters with 0.1 dB
/// passband ripple and 80 dB stopband attenuation, cut-offs [0.95 : 0.15 : 0.35].
const TRANSITION_LP_B_Q28: [[i32; 3]; TRANSITION_INT_NUM] = [
    [250767114, 501534038, 250767114],
    [209867381, 419732057, 209867381],
    [170987846, 341967853, 170987846],
    [131531482, 263046905, 131531482],
    [89306658, 178584282, 89306658],
];
const TRANSITION_LP_A_Q28: [[i32; 2]; TRANSITION_INT_NUM] = [
    [506393414, 239854379],
    [411067935, 169683996],
    [306733530, 116694253],
    [185807084, 77959395],
    [35497197, 57401098],
];

/// `silk_LP_interpolate_filter_taps`.
fn lp_interpolate_filter_taps(ind: usize, fac_q16: i32) -> ([i32; 3], [i32; 2]) {
    use crate::silk::decoder::smlawb;
    let (tb, ta) = (&TRANSITION_LP_B_Q28, &TRANSITION_LP_A_Q28);
    if ind >= TRANSITION_INT_NUM - 1 {
        return (tb[TRANSITION_INT_NUM - 1], ta[TRANSITION_INT_NUM - 1]);
    }
    if fac_q16 <= 0 {
        return (tb[ind], ta[ind]);
    }
    let (mut b, mut a) = ([0i32; 3], [0i32; 2]);
    // piece-wise linear interpolation; the factor is kept in the range of a 16-bit int
    let (base, f) = if fac_q16 < 32768 { (ind, fac_q16) } else { (ind + 1, fac_q16 - (1 << 16)) };
    for i in 0..3 {
        b[i] = smlawb(tb[base][i], tb[ind + 1][i].wrapping_sub(tb[ind][i]), f);
    }
    for i in 0..2 {
        a[i] = smlawb(ta[base][i], ta[ind + 1][i].wrapping_sub(ta[ind][i]), f);
    }
    (b, a)
}

/// `silk_LP_variable_cutoff`: low-pass filter with a cut-off interpolated between elliptic
/// filters, for smooth internal-rate transitions (inactive while `mode == 0`).
pub(crate) fn lp_variable_cutoff(lp: &mut super::state::LpState, frame: &mut [i16]) {
    use crate::silk::decoder::{rshift_round, sat16, smlawb, smulwb};
    debug_assert!((0..=TRANSITION_FRAMES).contains(&lp.transition_frame_no));
    if lp.mode == 0 {
        return;
    }
    // TRANSITION_INT_STEPS == 64
    let mut fac_q16 = (TRANSITION_FRAMES - lp.transition_frame_no) << (16 - 6);
    let ind = fac_q16 >> 16;
    fac_q16 -= ind << 16;
    let (b, a) = lp_interpolate_filter_taps(ind as usize, fac_q16);
    lp.transition_frame_no = (lp.transition_frame_no + lp.mode).clamp(0, TRANSITION_FRAMES);
    // silk_biquad_alt_stride1: ARMA low-pass, direct form II transposed
    let (a0_l, a0_u) = ((-a[0]) & 0x3FFF, (-a[0]) >> 14);
    let (a1_l, a1_u) = ((-a[1]) & 0x3FFF, (-a[1]) >> 14);
    let s = &mut lp.in_lp_state;
    for x in frame.iter_mut() {
        let inval = *x as i32;
        let out32_q14 = smlawb(s[0], b[0], inval) << 2;
        s[0] = s[1].wrapping_add(rshift_round(smulwb(out32_q14, a0_l), 14));
        s[0] = smlawb(s[0], out32_q14, a0_u);
        s[0] = smlawb(s[0], b[1], inval);
        s[1] = rshift_round(smulwb(out32_q14, a1_l), 14);
        s[1] = smlawb(s[1], out32_q14, a1_u);
        s[1] = smlawb(s[1], b[2], inval);
        *x = sat16(out32_q14.wrapping_add((1 << 14) - 1) >> 14) as i16;
    }
}
