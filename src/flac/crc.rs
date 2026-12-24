//! CRC-8 (frame header) and CRC-16 (frame footer), ported from `crc.c`.
//!
//! - CRC-8: poly `x^8 + x^2 + x^1 + x^0` (0x07), init 0.
//! - CRC-16: poly `x^16 + x^15 + x^2 + x^0` (0x8005), init 0.
//!
//! `crc.c` ships precomputed tables (an 8×256 CRC-16 table for an 8-byte-at-a-time
//! loop); we generate the 256-entry tables from the polynomials at compile time
//! instead — byte-at-a-time with `table[0]` yields bit-identical results, asserted
//! byte-for-byte against the C `FLAC__crc8`/`FLAC__crc16` (`crc.c:366`, `crc.c:376`)
//! by the differential harness (see `ORACLE.md`).

/// CRC-8 table: `table[i]` = CRC-8 of the single byte `i` (`crc.c:41`).
const fn crc8_table() -> [u8; 256] {
    let mut t = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u8;
        let mut j = 0;
        while j < 8 {
            crc = (crc << 1) ^ if crc & 0x80 != 0 { 0x07 } else { 0 };
            j += 1;
        }
        t[i] = crc;
        i += 1;
    }
    t
}

/// CRC-16 table[0] (`crc.c:344`, the documented generator): `table[i] = ` the
/// CRC-16 of `i << 8` reduced by the 0x8005 polynomial.
const fn crc16_table() -> [u16; 256] {
    let mut t = [0u16; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = (i as u16) << 8;
        let mut j = 0;
        while j < 8 {
            crc = (crc << 1) ^ if crc & 0x8000 != 0 { 0x8005 } else { 0 };
            j += 1;
        }
        t[i] = crc;
        i += 1;
    }
    t
}

static CRC8_TABLE: [u8; 256] = crc8_table();
static CRC16_TABLE: [u16; 256] = crc16_table();

/// Slicing tables: `T[k][i]` = CRC-16 state after byte `i` followed by `k` zero bytes.
const fn crc16_slices() -> [[u16; 256]; 8] {
    let t0 = crc16_table();
    let mut t = [[0u16; 256]; 8];
    t[0] = t0;
    let mut k = 1;
    while k < 8 {
        let mut i = 0;
        while i < 256 {
            let p = t[k - 1][i];
            t[k][i] = (p << 8) ^ t0[(p >> 8) as usize];
            i += 1;
        }
        k += 1;
    }
    t
}
static CRC16_SLICES: [[u16; 256]; 8] = crc16_slices();

/// CRC-8 of `data` (`FLAC__crc8`, `crc.c:366`).
pub fn crc8(data: &[u8]) -> u8 {
    let mut crc = 0u8;
    for &b in data {
        crc = CRC8_TABLE[(crc ^ b) as usize];
    }
    crc
}

/// CRC-16 of `data` (`FLAC__crc16`, `crc.c:376`). Byte-at-a-time form of the C's
/// table-of-8 loop; identical result.
pub fn crc16(data: &[u8]) -> u16 {
    #[cfg(target_arch = "x86_64")]
    if data.len() >= 128 && has_clmul() {
        // SAFETY: the features `crc16_clmul` is compiled with were just detected.
        return unsafe { crc16_clmul(data) };
    }
    #[cfg(target_arch = "aarch64")]
    if data.len() >= 128 && has_pmull() {
        // SAFETY: the features `crc16_pmull` is compiled with were just detected.
        return unsafe { crc16_pmull(data) };
    }
    crc16_sliced(data)
}

/// Slicing-by-8 form of [`crc16`].
fn crc16_sliced(data: &[u8]) -> u16 {
    crc16_sliced_from(0, data)
}

fn crc16_sliced_from(mut crc: u16, data: &[u8]) -> u16 {
    let t = &CRC16_SLICES;
    let mut chunks = data.chunks_exact(8);
    for c in &mut chunks {
        let x = crc ^ u16::from_be_bytes([c[0], c[1]]);
        crc = t[7][(x >> 8) as usize]
            ^ t[6][(x & 0xff) as usize]
            ^ t[5][c[2] as usize]
            ^ t[4][c[3] as usize]
            ^ t[3][c[4] as usize]
            ^ t[2][c[5] as usize]
            ^ t[1][c[6] as usize]
            ^ t[0][c[7] as usize];
    }
    for &b in chunks.remainder() {
        crc = (crc << 8) ^ CRC16_TABLE[((crc >> 8) as u8 ^ b) as usize];
    }
    crc
}

/// `x^n mod P` for `P = x^16 + x^15 + x^2 + 1`, as a 16-bit polynomial.
const fn x_pow_mod(n: u32) -> u64 {
    let mut r = 1u32;
    let mut i = 0;
    while i < n {
        r <<= 1;
        if r & 0x1_0000 != 0 {
            r ^= 0x1_8005;
        }
        i += 1;
    }
    r as u64
}

#[cfg(target_arch = "x86_64")]
fn has_clmul() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::arch::cpu::avx2()
            && std::arch::is_x86_feature_detected!("pclmulqdq")
            && std::arch::is_x86_feature_detected!("ssse3")
    })
}

/// CRC-16 by carry-less multiplication: the data is read as one big polynomial (first byte most
/// significant), four 128-bit accumulators each advance by 512 bits per step (`A * x^512 + next
/// block`, with the high and low halves of `A` multiplied by `x^576 mod P` and `x^512 mod P`),
/// are combined into one, and the 16 bytes of that and the tail go through the table loop.
/// The CRC of a message equals the CRC of any polynomial congruent to it modulo `P`, which is why
/// the accumulators can be fed to the table loop as if they were data.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "pclmulqdq,sse2,ssse3")]
unsafe fn crc16_clmul(data: &[u8]) -> u16 {
    use std::arch::x86_64::*;
    debug_assert!(data.len() >= 64);
    // Multipliers for "advance by n bits": (x^(n+64) mod P) for the high qword, (x^n mod P) for
    // the low one.
    const fn k(n: u32) -> (u64, u64) {
        (x_pow_mod(n + 64), x_pow_mod(n))
    }
    const K512: (u64, u64) = k(512);
    const K384: (u64, u64) = k(384);
    const K256: (u64, u64) = k(256);
    const K128: (u64, u64) = k(128);
    let rev = _mm_setr_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    let load = |off: usize| _mm_shuffle_epi8(_mm_loadu_si128(data.as_ptr().add(off) as *const __m128i), rev);
    let kv = |c: (u64, u64)| _mm_set_epi64x(c.0 as i64, c.1 as i64);
    let fold =
        |a: __m128i, c: __m128i| _mm_xor_si128(_mm_clmulepi64_si128(a, c, 0x11), _mm_clmulepi64_si128(a, c, 0x00));
    let (k512, k384, k256, k128) = (kv(K512), kv(K384), kv(K256), kv(K128));
    let (mut a0, mut a1, mut a2, mut a3) = (load(0), load(16), load(32), load(48));
    let mut p = 64;
    while data.len() - p >= 64 {
        a0 = _mm_xor_si128(fold(a0, k512), load(p));
        a1 = _mm_xor_si128(fold(a1, k512), load(p + 16));
        a2 = _mm_xor_si128(fold(a2, k512), load(p + 32));
        a3 = _mm_xor_si128(fold(a3, k512), load(p + 48));
        p += 64;
    }
    let a = _mm_xor_si128(_mm_xor_si128(fold(a0, k384), fold(a1, k256)), _mm_xor_si128(fold(a2, k128), a3));
    let mut bytes = [0u8; 16];
    _mm_storeu_si128(bytes.as_mut_ptr() as *mut __m128i, _mm_shuffle_epi8(a, rev));
    let crc = crc16_sliced_from(0, &bytes);
    crc16_sliced_from(crc, &data[p..])
}

#[cfg(target_arch = "aarch64")]
fn has_pmull() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::arch::cpu::neon() && std::arch::is_aarch64_feature_detected!("pmull"))
}

/// [`crc16_clmul`] with `PMULL`/`PMULL2`: the same accumulators and multipliers.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,aes")]
unsafe fn crc16_pmull(data: &[u8]) -> u16 {
    use std::arch::aarch64::*;
    debug_assert!(data.len() >= 64);
    // 16 bytes reversed, so the first byte of the message is the most significant.
    let rev = |x: uint8x16_t| {
        let r = vrev64q_u8(x);
        vextq_u8::<8>(r, r)
    };
    let load = |off: usize| vreinterpretq_u64_u8(rev(vld1q_u8(data.as_ptr().add(off))));
    // `k_const(n)`: multipliers to advance by n bits, for the low and high qword.
    let fold = |a: uint64x2_t, c: (u64, u64)| {
        let lo = vmull_p64(vgetq_lane_u64::<0>(a), c.0);
        let hi = vmull_p64(vgetq_lane_u64::<1>(a), c.1);
        veorq_u64(vreinterpretq_u64_p128(lo), vreinterpretq_u64_p128(hi))
    };
    let (k512, k384, k256, k128) = const { (k_const(512), k_const(384), k_const(256), k_const(128)) };
    let (mut a0, mut a1, mut a2, mut a3) = (load(0), load(16), load(32), load(48));
    let mut p = 64;
    while data.len() - p >= 64 {
        a0 = veorq_u64(fold(a0, k512), load(p));
        a1 = veorq_u64(fold(a1, k512), load(p + 16));
        a2 = veorq_u64(fold(a2, k512), load(p + 32));
        a3 = veorq_u64(fold(a3, k512), load(p + 48));
        p += 64;
    }
    let a = veorq_u64(veorq_u64(fold(a0, k384), fold(a1, k256)), veorq_u64(fold(a2, k128), a3));
    let mut bytes = [0u8; 16];
    vst1q_u8(bytes.as_mut_ptr(), rev(vreinterpretq_u8_u64(a)));
    let crc = crc16_sliced_from(0, &bytes);
    crc16_sliced_from(crc, &data[p..])
}

#[cfg(target_arch = "aarch64")]
const fn k_const(n: u32) -> (u64, u64) {
    (x_pow_mod(n), x_pow_mod(n + 64))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc16_sliced_matches_bytewise() {
        let mut st = 12345u32;
        let data: Vec<u8> = (0..5000)
            .map(|_| {
                st = st.wrapping_mul(1664525).wrapping_add(1013904223);
                (st >> 24) as u8
            })
            .collect();
        for n in [0usize, 1, 7, 8, 9, 15, 16, 17, 63, 64, 1000, 4999, 5000] {
            let mut crc = 0u16;
            for &b in &data[..n] {
                crc = (crc << 8) ^ CRC16_TABLE[((crc >> 8) as u8 ^ b) as usize];
            }
            assert_eq!(crc16(&data[..n]), crc, "n={n}");
        }
    }

    #[test]
    fn crc16_simd_matches_sliced() {
        let mut st = 987654321u32;
        let data: Vec<u8> = (0..70_000)
            .map(|_| {
                st = st.wrapping_mul(1664525).wrapping_add(1013904223);
                (st >> 24) as u8
            })
            .collect();
        // Every length around the 64-byte steps, and big ones, at several alignments.
        let mut lens: Vec<usize> = (0..700).collect();
        lens.extend([1023, 1024, 4095, 4096, 4097, 8191, 20_000, 65_535]);
        for off in [0usize, 1, 3, 7, 15] {
            for &n in &lens {
                let d = &data[off..off + n];
                assert_eq!(crc16(d), crc16_sliced(d), "off {off} n {n}");
            }
        }
        // All zero and all 0xff inputs (degenerate accumulators).
        for fill in [0u8, 0xff] {
            let d = vec![fill; 5000];
            assert_eq!(crc16(&d), crc16_sliced(&d));
        }
    }

    #[test]
    fn crc8_known_vectors() {
        assert_eq!(crc8(&[]), 0);
        // Table entries are the CRC of single bytes.
        assert_eq!(crc8(&[0x01]), 0x07);
        assert_eq!(crc8(&[0x02]), 0x0E);
        assert_eq!(crc8(&[0xFF]), 0xF3);
    }

    #[test]
    fn crc16_known_vectors() {
        assert_eq!(crc16(&[]), 0);
        // CRC-16/BUYPASS check value: "123456789" -> 0xFEE8.
        assert_eq!(crc16(b"123456789"), 0xFEE8);
    }

    #[test]
    fn crc8_first_table_row_matches_reference() {
        // A spot check of the generated table against crc.c:41's literal values.
        let t = crc8_table();
        assert_eq!(t[0], 0x00);
        assert_eq!(t[7], 0x15);
        assert_eq!(t[8], 0x38);
        assert_eq!(t[255], 0xF3);
    }

    #[test]
    fn crc16_first_table_row_matches_reference() {
        let t = crc16_table();
        assert_eq!(t[0], 0x0000);
        assert_eq!(t[1], 0x8005);
        assert_eq!(t[2], 0x800F);
        assert_eq!(t[255], 0x0202);
    }
}
