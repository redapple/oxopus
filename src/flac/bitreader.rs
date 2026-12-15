//! Bit-level reader. Reads big-endian / MSB-first from a byte slice, tracking an
//! absolute bit position so the decoder can CRC byte-aligned regions (frame
//! header, whole frame) directly against the backing slice.

/// Reads MSB-first from `data`. `None` from any read means the stream ended
/// (truncated/!malformed); the decoder turns that into an error.
pub struct BitReader<'a> {
    data: &'a [u8],
    /// Absolute position in bits from the start of `data`.
    pos: usize,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// Current byte offset (only meaningful when byte-aligned).
    pub fn byte_pos(&self) -> usize {
        self.pos / 8
    }

    pub fn is_byte_aligned(&self) -> bool {
        self.pos & 7 == 0
    }

    #[inline(always)]
    fn bits_left(&self) -> usize {
        self.data.len() * 8 - self.pos
    }

    /// Up to 64 bits starting at `pos`, left-aligned. At least `min(57, bits_left)`
    /// of them are real stream bits; anything past the end of the data reads as 0.
    #[inline(always)]
    fn peek64(&self) -> u64 {
        let b = self.pos >> 3;
        let off = (self.pos & 7) as u32;
        if b + 9 <= self.data.len() {
            let mut w = u64::from_be_bytes(self.data[b..b + 8].try_into().unwrap()) << off;
            if off != 0 {
                w |= (self.data[b + 8] as u64) >> (8 - off);
            }
            w
        } else {
            let mut w = 0u64;
            for k in 0..8 {
                w = (w << 8) | self.data.get(b + k).copied().unwrap_or(0) as u64;
            }
            let mut w = w << off;
            if off != 0 {
                w |= (self.data.get(b + 8).copied().unwrap_or(0) as u64) >> (8 - off);
            }
            w
        }
    }

    /// Read the low `bits` bits (`<= 32`) MSB-first into a `u32`.
    #[inline(always)]
    pub fn read_raw_u32(&mut self, bits: u32) -> Option<u32> {
        debug_assert!(bits <= 32);
        if bits == 0 {
            return Some(0);
        }
        if bits as usize > self.bits_left() {
            return None;
        }
        let v = (self.peek64() >> (64 - bits)) as u32;
        self.pos += bits as usize;
        Some(v)
    }

    /// Read the low `bits` bits (`<= 64`) MSB-first into a `u64`.
    #[inline(always)]
    pub fn read_raw_u64(&mut self, bits: u32) -> Option<u64> {
        debug_assert!(bits <= 64);
        if bits > 32 {
            let hi = self.read_raw_u32(bits - 32)? as u64;
            let lo = self.read_raw_u32(32)? as u64;
            Some((hi << 32) | lo)
        } else {
            Some(self.read_raw_u32(bits)? as u64)
        }
    }

    /// Read `bits` bits as a two's-complement signed value (sign-extended).
    #[inline(always)]
    pub fn read_signed(&mut self, bits: u32) -> Option<i64> {
        let v = self.read_raw_u64(bits)?;
        Some(sign_extend(v, bits))
    }

    /// Count zero bits up to and consuming the terminating `1`
    /// (`FLAC__bitreader_read_unary_unsigned`).
    #[inline(always)]
    pub fn read_unary(&mut self) -> Option<u32> {
        let mut count = 0u32;
        loop {
            let left = self.bits_left();
            let valid = left.min(57) as u32;
            if valid == 0 {
                return None;
            }
            let lz = self.peek64().leading_zeros();
            if lz < valid {
                self.pos += lz as usize + 1;
                return Some(count + lz);
            }
            count += valid;
            self.pos += valid as usize;
        }
    }

    /// Read one Rice-coded signed value with the given parameter
    /// (`FLAC__bitreader_read_rice_signed`): unary MSBs, `parameter` LSBs, then
    /// zigzag-unfold.
    #[inline(always)]
    pub fn read_rice_signed(&mut self, parameter: u32) -> Option<i32> {
        let msbs = self.read_unary()?;
        let lsbs = self.read_raw_u32(parameter)?;
        let uval = (msbs << parameter) | lsbs;
        // zigzag: odd -> -(uval>>1)-1, even -> uval>>1.
        Some(((uval >> 1) as i32) ^ -((uval & 1) as i32))
    }

    /// Read `n` Rice-coded signed values into `out`.
    ///
    /// One 57-bit window is loaded and as many symbols as lie wholly inside it are decoded from
    /// registers before the next load (a symbol of about 10 bits means 5 symbols per load). A
    /// symbol longer than the window, and the last 9 bytes of the data, take the one-at-a-time
    /// path, which reads past the end as zeros and reports truncation.
    #[inline(always)]
    pub fn read_rice_signed_block(&mut self, out: &mut [i32], parameter: u32) -> Option<()> {
        let n = out.len();
        let mut i = 0;
        if parameter < 32 {
            while i < n {
                let b = self.pos >> 3;
                if b + 9 > self.data.len() {
                    break;
                }
                let off = (self.pos & 7) as u32;
                let mut w = (u64::from_be_bytes(self.data[b..b + 8].try_into().unwrap()) << off)
                    | ((self.data[b + 8] as u64) >> (8 - off));
                let mut avail = 57u32; // real stream bits at the top of `w`
                let mut pos = self.pos;
                let first = i;
                while i < n {
                    let lz = w.leading_zeros();
                    let need = lz + 1 + parameter;
                    if need > avail {
                        break;
                    }
                    let lsbs = if parameter == 0 { 0 } else { ((w << (lz + 1)) >> (64 - parameter)) as u32 };
                    let uval = (lz << parameter) | lsbs;
                    out[i] = ((uval >> 1) as i32) ^ -((uval & 1) as i32);
                    w <<= need;
                    avail -= need;
                    pos += need as usize;
                    i += 1;
                }
                self.pos = pos;
                if i == first {
                    // The next symbol does not fit in a window: decode it the long way.
                    out[i] = self.read_rice_signed(parameter)?;
                    i += 1;
                }
            }
        }
        for o in &mut out[i..] {
            *o = self.read_rice_signed(parameter)?;
        }
        Some(())
    }

    /// Decode a UTF-8-style coded integer (`FLAC__bitreader_read_utf8_uint32`),
    /// used for the frame/sample number. Returns `0xFFFF_FFFF` on a malformed
    /// sequence (matching the C sentinel), `None` only on truncation.
    pub fn read_utf8_u32(&mut self) -> Option<u32> {
        let x = self.read_raw_u32(8)?;
        let (mut v, n) = if x & 0x80 == 0 {
            (x, 0)
        } else if x & 0xC0 != 0 && x & 0x20 == 0 {
            (x & 0x1F, 1)
        } else if x & 0xE0 != 0 && x & 0x10 == 0 {
            (x & 0x0F, 2)
        } else if x & 0xF0 != 0 && x & 0x08 == 0 {
            (x & 0x07, 3)
        } else if x & 0xF8 != 0 && x & 0x04 == 0 {
            (x & 0x03, 4)
        } else if x & 0xFC != 0 && x & 0x02 == 0 {
            (x & 0x01, 5)
        } else {
            return Some(0xFFFF_FFFF);
        };
        for _ in 0..n {
            let x = self.read_raw_u32(8)?;
            if x & 0x80 == 0 || x & 0x40 != 0 {
                return Some(0xFFFF_FFFF);
            }
            v = (v << 6) | (x & 0x3F);
        }
        Some(v)
    }

    /// Decode a UTF-8-style coded 36-bit value (`FLAC__bitreader_read_utf8_uint64`),
    /// used for the sample number of a variable-block-size frame. Like
    /// [`Self::read_utf8_u32`] with one extra (7-byte, `0xFE` lead) length. Returns
    /// `0xFFFF_FFFF_FFFF_FFFF` on a malformed sequence, `None` only on truncation.
    pub fn read_utf8_u64(&mut self) -> Option<u64> {
        let x = self.read_raw_u32(8)? as u64;
        let (mut v, n) = if x & 0x80 == 0 {
            (x, 0)
        } else if x & 0xC0 != 0 && x & 0x20 == 0 {
            (x & 0x1F, 1)
        } else if x & 0xE0 != 0 && x & 0x10 == 0 {
            (x & 0x0F, 2)
        } else if x & 0xF0 != 0 && x & 0x08 == 0 {
            (x & 0x07, 3)
        } else if x & 0xF8 != 0 && x & 0x04 == 0 {
            (x & 0x03, 4)
        } else if x & 0xFC != 0 && x & 0x02 == 0 {
            (x & 0x01, 5)
        } else if x & 0xFE != 0 && x & 0x01 == 0 {
            (0, 6) // 7-byte form: the 0xFE lead carries no value bits
        } else {
            return Some(0xFFFF_FFFF_FFFF_FFFF);
        };
        for _ in 0..n {
            let x = self.read_raw_u32(8)? as u64;
            if x & 0x80 == 0 || x & 0x40 != 0 {
                return Some(0xFFFF_FFFF_FFFF_FFFF);
            }
            v = (v << 6) | (x & 0x3F);
        }
        Some(v)
    }

    /// Skip to the next byte boundary (used before a frame's CRC-16).
    #[inline(always)]
    pub fn align_to_byte(&mut self) {
        self.pos = (self.pos + 7) & !7;
    }

    /// Skip `n` bytes (must be byte-aligned); used to step over metadata blocks.
    /// Returns `None` if that runs past the end.
    pub fn skip_bytes(&mut self, n: usize) -> Option<()> {
        debug_assert!(self.is_byte_aligned());
        if n * 8 > self.bits_left() {
            return None;
        }
        self.pos += n * 8;
        Some(())
    }

    /// The backing bytes in `[start, self.byte_pos())` — for CRC over a
    /// byte-aligned region just read.
    #[inline(always)]
    pub fn bytes_since(&self, start: usize) -> &'a [u8] {
        &self.data[start..self.pos / 8]
    }
}

/// Sign-extend the low `bits` of `v` to `i64`.
fn sign_extend(v: u64, bits: u32) -> i64 {
    if bits == 0 || bits >= 64 {
        return v as i64;
    }
    let shift = 64 - bits;
    ((v << shift) as i64) >> shift
}

#[cfg(test)]
mod tests {
    use super::BitReader;

    fn rng(s: &mut u64) -> u32 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        (*s >> 16) as u32
    }

    /// The windowed block reader gives what a loop over `read_rice_signed` gives, values, end
    /// position and truncation alike, on random bytes (short and long unary runs, any parameter)
    /// and on streams of zeros (unary codes longer than a window).
    #[test]
    fn rice_block_matches_one_at_a_time() {
        let mut s = 0x1234_5678_9abc_def1u64;
        for case in 0..4000 {
            let len = 1 + (rng(&mut s) % 70) as usize;
            let mut data: Vec<u8> = (0..len).map(|_| rng(&mut s) as u8).collect();
            match case % 4 {
                1 => data.iter_mut().for_each(|b| *b &= rng(&mut s) as u8 & rng(&mut s) as u8), // sparse ones
                2 => data[..len / 2].fill(0),                                                   // long unary codes
                _ => {}
            }
            let param = rng(&mut s) % 31; // 0..=30, what FLAC can code (31 is the escape)
            let skip = (rng(&mut s) % 9) as u32;
            let n = (rng(&mut s) % 40) as usize;
            let (mut a, mut b) = (BitReader::new(&data), BitReader::new(&data));
            let _ = (a.read_raw_u32(skip), b.read_raw_u32(skip));
            let mut got = vec![0i32; n];
            let ra = a.read_rice_signed_block(&mut got, param);
            let mut want = Vec::new();
            let mut rb = Some(());
            for _ in 0..n {
                match b.read_rice_signed(param) {
                    Some(v) => want.push(v),
                    None => {
                        rb = None;
                        break;
                    }
                }
            }
            assert_eq!(ra.is_some(), rb.is_some(), "case {case} param {param} n {n}");
            if ra.is_some() {
                assert_eq!(got, want, "case {case} param {param}");
                assert_eq!(a.pos, b.pos, "case {case} param {param}");
            }
        }
    }
}
