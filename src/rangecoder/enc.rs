//! Range encoder, a direct transcription of libopus `entenc.c` (RFC 6716 §5.1).

use crate::rangecoder::{self as ec, CODE_BITS, CODE_BOT, CODE_TOP, SYM_BITS, SYM_MAX, UINT_BITS, WINDOW_SIZE};
use crate::arch::mathops::ilog;

const CODE_SHIFT: u32 = CODE_BITS - SYM_BITS - 1;

#[derive(Default)]
pub struct EncSnapshot {
    st: RangeEncoder,
    start: usize,
    front: Vec<u8>,
    end: Vec<u8>,
}

#[derive(Clone, Default)]
pub struct RangeEncoder {
    buf: Vec<u8>,
    storage: usize,
    offs: usize,
    end_offs: usize,
    end_window: u32,
    nend_bits: i32,
    nbits_total: i32,
    rng: u32,
    val: u32,
    ext: u32,
    rem: i32,
    pub error: bool,
}

impl RangeEncoder {
    /// An encoder over a fresh zeroed buffer of `size` bytes.
    pub fn new(size: usize) -> Self {
        RangeEncoder {
            buf: vec![0; size],
            storage: size,
            offs: 0,
            end_offs: 0,
            end_window: 0,
            nend_bits: 0,
            nbits_total: CODE_BITS as i32 + 1,
            rng: CODE_TOP,
            val: 0,
            ext: 0,
            rem: -1,
            error: false,
        }
    }

    /// Saves the scalar state (`ec_save = *ec`); no bytes. Restoring it leaves
    /// the buffer as the trial encoding left it, like libopus does.
    pub fn save_state(&self, snap: &mut EncSnapshot) {
        snap.st = self.clone_scalars();
        snap.start = self.offs;
        snap.front.clear();
        snap.end.clear();
    }

    /// Saves the scalar state and the bytes written since offset `start`
    /// (the offset of the state before the first trial): the front bytes
    /// `start..offs` and the end bytes. Everything in between is cleared by
    /// [`Self::done`], so it cannot reach the output.
    pub fn save_bytes_from(&self, snap: &mut EncSnapshot, start: usize) {
        snap.st = self.clone_scalars();
        snap.start = start;
        snap.front.clear();
        snap.front.extend_from_slice(&self.buf[start..self.offs]);
        snap.end.clear();
        snap.end.extend_from_slice(&self.buf[self.storage - self.end_offs..self.storage]);
    }

    /// Restores a saved state (and bytes, if any).
    pub fn restore(&mut self, s: &EncSnapshot) {
        let buf = std::mem::take(&mut self.buf);
        *self = RangeEncoder { buf, ..s.st.clone_scalars() };
        self.buf[s.start..s.start + s.front.len()].copy_from_slice(&s.front);
        let st = self.storage;
        self.buf[st - s.end.len()..st].copy_from_slice(&s.end);
    }

    /// Offset at which a saved state was taken.
    pub fn snapshot_start(s: &EncSnapshot) -> usize {
        s.start
    }

    fn clone_scalars(&self) -> RangeEncoder {
        RangeEncoder {
            buf: Vec::new(),
            storage: self.storage,
            offs: self.offs,
            end_offs: self.end_offs,
            end_window: self.end_window,
            nend_bits: self.nend_bits,
            nbits_total: self.nbits_total,
            rng: self.rng,
            val: self.val,
            ext: self.ext,
            rem: self.rem,
            error: self.error,
        }
    }

    /// `ec_enc_patch_initial_bits`: overwrites the first `nbits` coded bits.
    pub fn patch_initial_bits(&mut self, val: u32, nbits: u32) {
        let shift = SYM_BITS - nbits;
        let mask = ((1u32 << nbits) - 1) << shift;
        if self.offs > 0 {
            self.buf[0] = ((self.buf[0] as u32 & !mask) | val << shift) as u8;
        } else if self.rem >= 0 {
            self.rem = ((self.rem as u32 & !mask) | val << shift) as i32;
        } else if self.rng <= CODE_TOP >> nbits {
            self.val = (self.val & !(mask << CODE_SHIFT)) | val << (CODE_SHIFT + shift);
        } else {
            self.error = true;
        }
    }

    /// The bytes written at the front so far (`buf[..offs]`).
    pub fn front(&self) -> &[u8] {
        &self.buf[..self.offs]
    }

    /// Overwrites the front of the buffer (`memcpy(buf, b, len)`).
    pub fn write_front(&mut self, b: &[u8]) {
        self.buf[..b.len()].copy_from_slice(b);
    }

    #[inline]
    pub fn storage(&self) -> usize {
        self.storage
    }

    #[inline]
    pub fn rng(&self) -> u32 {
        self.rng
    }

    /// The first `storage` bytes (valid after [`Self::done`]).
    pub fn bytes(&self) -> &[u8] {
        &self.buf[..self.storage]
    }

    #[inline]
    pub fn tell(&self) -> i32 {
        ec::tell(self.nbits_total, self.rng)
    }

    #[inline]
    pub fn tell_frac(&self) -> u32 {
        ec::tell_frac(self.nbits_total, self.rng)
    }

    #[inline]
    fn write_byte(&mut self, v: u32) -> bool {
        if self.offs + self.end_offs >= self.storage {
            return true;
        }
        self.buf[self.offs] = v as u8;
        self.offs += 1;
        false
    }

    #[inline]
    fn write_byte_at_end(&mut self, v: u32) -> bool {
        if self.offs + self.end_offs >= self.storage {
            return true;
        }
        self.end_offs += 1;
        self.buf[self.storage - self.end_offs] = v as u8;
        false
    }

    fn carry_out(&mut self, c: i32) {
        if c != SYM_MAX as i32 {
            let carry = c >> SYM_BITS;
            if self.rem >= 0 {
                let e = self.write_byte((self.rem + carry) as u32);
                self.error |= e;
            }
            if self.ext > 0 {
                let sym = (SYM_MAX as i32 + carry) as u32 & SYM_MAX;
                loop {
                    let e = self.write_byte(sym);
                    self.error |= e;
                    self.ext -= 1;
                    if self.ext == 0 {
                        break;
                    }
                }
            }
            self.rem = c & SYM_MAX as i32;
        } else {
            self.ext += 1;
        }
    }

    #[inline]
    fn normalize(&mut self) {
        while self.rng <= CODE_BOT {
            self.carry_out((self.val >> CODE_SHIFT) as i32);
            self.val = (self.val << SYM_BITS) & (CODE_TOP - 1);
            self.rng <<= SYM_BITS;
            self.nbits_total += SYM_BITS as i32;
        }
    }

    pub fn encode(&mut self, fl: u32, fh: u32, ft: u32) {
        let r = self.rng / ft;
        if fl > 0 {
            self.val = self.val.wrapping_add(self.rng.wrapping_sub(r.wrapping_mul(ft - fl)));
            self.rng = r.wrapping_mul(fh - fl);
        } else {
            self.rng = self.rng.wrapping_sub(r.wrapping_mul(ft - fh));
        }
        self.normalize();
    }

    pub fn encode_bin(&mut self, fl: u32, fh: u32, bits: u32) {
        let r = self.rng >> bits;
        if fl > 0 {
            self.val = self.val.wrapping_add(self.rng.wrapping_sub(r.wrapping_mul((1u32 << bits) - fl)));
            self.rng = r.wrapping_mul(fh - fl);
        } else {
            self.rng = self.rng.wrapping_sub(r.wrapping_mul((1u32 << bits) - fh));
        }
        self.normalize();
    }

    /// The probability of a one is `1 / (1 << logp)`.
    pub fn bit_logp(&mut self, val: bool, logp: u32) {
        let mut r = self.rng;
        let l = self.val;
        let s = r >> logp;
        r -= s;
        if val {
            self.val = l.wrapping_add(r);
        }
        self.rng = if val { s } else { r };
        self.normalize();
    }

    pub fn icdf(&mut self, s: usize, icdf: &[u8], ftb: u32) {
        let r = self.rng >> ftb;
        if s > 0 {
            self.val = self.val.wrapping_add(self.rng.wrapping_sub(r.wrapping_mul(icdf[s - 1] as u32)));
            self.rng = r.wrapping_mul(icdf[s - 1] as u32 - icdf[s] as u32);
        } else {
            self.rng = self.rng.wrapping_sub(r.wrapping_mul(icdf[s] as u32));
        }
        self.normalize();
    }

    pub fn uint(&mut self, fl: u32, ft: u32) {
        debug_assert!(ft > 1);
        let ft = ft - 1;
        let mut ftb = ilog(ft) as u32;
        if ftb > UINT_BITS {
            ftb -= UINT_BITS;
            let ft2 = (ft >> ftb) + 1;
            let fl2 = fl >> ftb;
            self.encode(fl2, fl2 + 1, ft2);
            self.bits(fl & ((1u32 << ftb) - 1), ftb);
        } else {
            self.encode(fl, fl + 1, ft + 1);
        }
    }

    pub fn bits(&mut self, fl: u32, bits: u32) {
        debug_assert!(bits > 0);
        let mut window = self.end_window;
        let mut used = self.nend_bits;
        if used + bits as i32 > WINDOW_SIZE {
            loop {
                let e = self.write_byte_at_end(window & SYM_MAX);
                self.error |= e;
                window >>= SYM_BITS;
                used -= SYM_BITS as i32;
                if used < SYM_BITS as i32 {
                    break;
                }
            }
        }
        window |= fl << used;
        used += bits as i32;
        self.end_window = window;
        self.nend_bits = used;
        self.nbits_total += bits as i32;
    }

    /// `ec_laplace_encode`: `value` may be reduced if it is out of range.
    pub fn laplace(&mut self, value: &mut i32, mut fs: u32, decay: i32) {
        const MINP: u32 = 1;
        const NMIN: u32 = 16;
        let mut val = *value;
        let mut fl = 0u32;
        if val != 0 {
            let s = -((val < 0) as i32);
            val = (val + s) ^ s;
            fl = fs;
            let ft = 32768 - MINP * (2 * NMIN) - fs;
            fs = (ft * (16384 - decay) as u32) >> 15;
            let mut i = 1;
            while fs > 0 && i < val {
                fs *= 2;
                fl += fs + 2 * MINP;
                fs = ((fs as i32 * decay) >> 15) as u32;
                i += 1;
            }
            if fs == 0 {
                let mut ndi_max = (32768 - fl + MINP - 1) as i32;
                ndi_max = (ndi_max - s) >> 1;
                let di = (val - i).min(ndi_max - 1);
                fl = (fl as i32 + (2 * di + 1 + s) * MINP as i32) as u32;
                fs = MINP.min(32768 - fl);
                *value = (i + di + s) ^ s;
            } else {
                fs += MINP;
                fl += fs & !(s as u32);
            }
            debug_assert!(fl + fs <= 32768 && fs > 0);
        }
        self.encode_bin(fl, fl + fs, 15);
    }

    /// `ec_enc_shrink`: reduces the storage to `size` bytes, moving the raw
    /// bits written from the end.
    pub fn shrink(&mut self, size: usize) {
        debug_assert!(self.offs + self.end_offs <= size);
        let (src, dst, n) = (self.storage - self.end_offs, size - self.end_offs, self.end_offs);
        self.buf.copy_within(src..src + n, dst);
        self.storage = size;
    }

    /// Adds `delta` to the bit count without writing (silence frames).
    pub fn add_nbits_total(&mut self, delta: i32) {
        self.nbits_total += delta;
    }

    /// `ec_enc_done`: flushes the range coder and the raw bits.
    pub fn done(&mut self) {
        let mut l = CODE_BITS as i32 - ilog(self.rng);
        let mut msk = (CODE_TOP - 1) >> l;
        let mut end = self.val.wrapping_add(msk) & !msk;
        if (end | msk) >= self.val.wrapping_add(self.rng) {
            l += 1;
            msk >>= 1;
            end = self.val.wrapping_add(msk) & !msk;
        }
        while l > 0 {
            self.carry_out((end >> CODE_SHIFT) as i32);
            end = (end << SYM_BITS) & (CODE_TOP - 1);
            l -= SYM_BITS as i32;
        }
        if self.rem >= 0 || self.ext > 0 {
            self.carry_out(0);
        }
        let mut window = self.end_window;
        let mut used = self.nend_bits;
        while used >= SYM_BITS as i32 {
            let e = self.write_byte_at_end(window & SYM_MAX);
            self.error |= e;
            window >>= SYM_BITS;
            used -= SYM_BITS as i32;
        }
        if !self.error {
            let (a, b) = (self.offs, self.storage - self.end_offs);
            self.buf[a..b].fill(0);
            if used > 0 {
                if self.end_offs >= self.storage {
                    self.error = true;
                } else {
                    l = -l;
                    if self.offs + self.end_offs >= self.storage && l < used {
                        window &= (1u32 << l) - 1;
                        self.error = true;
                    }
                    self.buf[self.storage - self.end_offs - 1] |= window as u8;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {

    use super::*;
    use crate::rangecoder::dec::RangeDecoder;

    #[test]
    fn roundtrip_symbols() {
        let mut e = RangeEncoder::new(200);
        let mut seed = 12345u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        let mut log = Vec::new();
        for _ in 0..60 {
            match next() % 4 {
                0 => {
                    let b = next() & 1 == 1;
                    e.bit_logp(b, 3);
                    log.push((0, b as u32, 3));
                }
                1 => {
                    let v = next() % 1000;
                    e.uint(v, 1000);
                    log.push((1, v, 1000));
                }
                2 => {
                    let v = next() & 0x3ff;
                    e.bits(v, 10);
                    log.push((2, v, 10));
                }
                _ => {
                    let mut v = (next() % 9) as i32 - 4;
                    e.laplace(&mut v, 72 << 7, 127 << 6);
                    log.push((3, v as u32, 0));
                }
            }
        }
        e.done();
        assert!(!e.error);
        let mut d = RangeDecoder::new(e.bytes());
        for (k, v, p) in log {
            match k {
                0 => assert_eq!(d.bit_logp(p) as u32, v),
                1 => assert_eq!(d.uint(p), v),
                2 => assert_eq!(d.bits(p), v),
                _ => assert_eq!(d.laplace(72 << 7, 127 << 6), v as i32),
            }
        }
    }
}
