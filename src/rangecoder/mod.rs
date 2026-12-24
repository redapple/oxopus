//! What the range decoder (`entdec.c`) and encoder (`entenc.c`) share: the
//! constants and the bit accounting, which depends only on `(nbits_total, rng)`.

dev_mod!(dec);
pub(crate) mod enc;


use crate::arch::mathops::ilog;

pub(crate) const SYM_BITS: u32 = 8;
pub(crate) const CODE_BITS: u32 = 32;
pub(crate) const SYM_MAX: u32 = (1 << SYM_BITS) - 1;
pub(crate) const CODE_TOP: u32 = 1 << (CODE_BITS - 1);
pub(crate) const CODE_BOT: u32 = CODE_TOP >> SYM_BITS;
pub(crate) const UINT_BITS: u32 = 8;
pub(crate) const WINDOW_SIZE: i32 = 32;

/// `ec_tell`: whole bits consumed so far.
#[inline]
pub(crate) fn tell(nbits_total: i32, rng: u32) -> i32 {
    nbits_total - ilog(rng)
}

/// `ec_tell_frac`: consumed bits in 1/8 bit units.
#[inline]
pub(crate) fn tell_frac(nbits_total: i32, rng: u32) -> u32 {
    const CORRECTION: [u32; 8] = [35733, 38967, 42495, 46340, 50535, 55109, 60097, 65535];
    let nbits = (nbits_total as u32) << 3;
    let l = ilog(rng);
    let r = rng >> (l - 16);
    let mut b = (r >> 12) - 8;
    if r > CORRECTION[b as usize] {
        b += 1;
    }
    let l = ((l as u32) << 3) + b;
    nbits - l
}
