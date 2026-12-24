//! Fixed-point macros of libopus `silk/macros.h` and `silk/SigProc_FIX.h` (64-bit variants),
//! plus the log/inverse helpers built on them.


#[inline(always)]
pub(crate) fn smulwb(a: i32, b: i32) -> i32 {
    ((a as i64 * (b as i16) as i64) >> 16) as i32
}
#[inline(always)]
pub(crate) fn smlawb(a: i32, b: i32, c: i32) -> i32 {
    a.wrapping_add(((b as i64 * (c as i16) as i64) >> 16) as i32)
}
#[inline(always)]
pub(crate) fn smulww(a: i32, b: i32) -> i32 {
    ((a as i64 * b as i64) >> 16) as i32
}
#[inline(always)]
pub(crate) fn smlaww(a: i32, b: i32, c: i32) -> i32 {
    a.wrapping_add(((b as i64 * c as i64) >> 16) as i32)
}
#[inline(always)]
pub(crate) fn smulbb(a: i32, b: i32) -> i32 {
    (a as i16 as i32) * (b as i16 as i32)
}
#[inline(always)]
pub(crate) fn smmul(a: i32, b: i32) -> i32 {
    ((a as i64 * b as i64) >> 32) as i32
}
#[inline(always)]
pub(crate) fn rshift_round(a: i32, s: u32) -> i32 {
    if s == 1 {
        (a >> 1) + (a & 1)
    } else {
        ((a >> (s - 1)).wrapping_add(1)) >> 1
    }
}
#[inline(always)]
pub(crate) fn rshift_round64(a: i64, s: u32) -> i64 {
    if s == 1 {
        (a >> 1) + (a & 1)
    } else {
        ((a >> (s - 1)) + 1) >> 1
    }
}
#[inline(always)]
pub(crate) fn sat16(a: i32) -> i32 {
    a.clamp(-32768, 32767)
}
#[inline(always)]
pub(crate) fn lshift_sat32(a: i32, s: u32) -> i32 {
    a.clamp(i32::MIN >> s, i32::MAX >> s).wrapping_shl(s)
}
#[inline(always)]
pub(crate) fn clz32(x: i32) -> i32 {
    x.leading_zeros() as i32
}
#[inline(always)]
pub(crate) fn ror32(a: i32, rot: i32) -> i32 {
    let x = a as u32;
    if rot >= 0 {
        x.rotate_right(rot as u32) as i32
    } else {
        x.rotate_left((-rot) as u32) as i32
    }
}

/// silk_log2lin: approximation of 2^(x/128).
pub(crate) fn log2lin(in_log_q7: i32) -> i32 {
    if in_log_q7 < 0 {
        return 0;
    } else if in_log_q7 >= 3967 {
        return i32::MAX;
    }
    let mut out = 1i32 << (in_log_q7 >> 7);
    let frac_q7 = in_log_q7 & 0x7F;
    let t = smlawb(frac_q7, smulbb(frac_q7, 128 - frac_q7), -174);
    if in_log_q7 < 2048 {
        out = out.wrapping_add(out.wrapping_mul(t) >> 7);
    } else {
        out = out.wrapping_add((out >> 7).wrapping_mul(t));
    }
    out
}

/// (a << qres) / b, good approximation (silk_DIV32_varQ).
pub(crate) fn div32_varq(a32: i32, b32: i32, qres: i32) -> i32 {
    let a_headrm = clz32(a32.wrapping_abs()) - 1;
    let mut a32_nrm = a32.wrapping_shl(a_headrm as u32);
    let b_headrm = clz32(b32.wrapping_abs()) - 1;
    let b32_nrm = b32.wrapping_shl(b_headrm as u32);
    let b32_inv = (i32::MAX >> 2) / (b32_nrm >> 16);
    let mut result = smulwb(a32_nrm, b32_inv);
    a32_nrm = a32_nrm.wrapping_sub(smmul(b32_nrm, result).wrapping_shl(3));
    result = smlawb(result, a32_nrm, b32_inv);
    let lshift = 29 + a_headrm - b_headrm - qres;
    if lshift < 0 {
        lshift_sat32(result, (-lshift) as u32)
    } else if lshift < 32 {
        result >> lshift
    } else {
        0
    }
}

/// What `div32_varq` works out from its divisor, a positive one, to divide by it again and again.
#[derive(Clone, Copy)]
pub(crate) struct Divisor {
    nrm: i32,
    inv: i32,
    headrm: i32,
}

impl Divisor {
    pub(crate) const fn new(b32: i32) -> Self {
        assert!(b32 > 0);
        let headrm = b32.leading_zeros() as i32 - 1;
        let nrm = b32 << headrm;
        Divisor { nrm, inv: (i32::MAX >> 2) / (nrm >> 16), headrm }
    }

    /// `div32_varq(a, b, 21)`, given `a << headrm` and `headrm` of `a`.
    #[inline(always)]
    pub(crate) fn div_q21(self, a_nrm: i32, a_headrm: i32) -> i32 {
        let result = smulwb(a_nrm, self.inv);
        let rest = a_nrm.wrapping_sub(smmul(self.nrm, result).wrapping_shl(3));
        let result = smlawb(result, rest, self.inv);
        let lshift = 8 + a_headrm - self.headrm;
        if lshift < 0 {
            lshift_sat32(result, (-lshift) as u32)
        } else if lshift < 32 {
            result >> lshift
        } else {
            0
        }
    }
}

/// (1 << qres) / b, good approximation (silk_INVERSE32_varQ).
pub(crate) fn inverse32_varq(b32: i32, qres: i32) -> i32 {
    let b_headrm = clz32(b32.wrapping_abs()) - 1;
    let b32_nrm = b32.wrapping_shl(b_headrm as u32);
    let b32_inv = (i32::MAX >> 2) / (b32_nrm >> 16);
    let mut result = b32_inv.wrapping_shl(16);
    let err_q32 = ((1i32 << 29).wrapping_sub(smulwb(b32_nrm, b32_inv))).wrapping_shl(3);
    result = smlaww(result, err_q32, b32_inv);
    let lshift = 61 - b_headrm - qres;
    if lshift <= 0 {
        lshift_sat32(result, (-lshift) as u32)
    } else if lshift < 32 {
        result >> lshift
    } else {
        0
    }
}
