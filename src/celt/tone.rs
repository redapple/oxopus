//! Tone detection of `celt_encoder.c` (`tone_detect`, `tone_lpc`): a two-tap linear
//! predictor over the pre-emphasised input at five delays, giving the tone frequency and
//! how tone-like the frame is. `tone_detect` is the entry point; the per-delay sums are
//! computed in one combined pass (AVX2 lanes where available) and equal the
//! one-call-per-delay original bit for bit (see the tests).

/// Second half of `tone_lpc`: from the correlation sums `r00`, `r01`, `r02` over
/// `x[..len - 2 * delay]` to the two predictor coefficients (None on failure).
fn tone_lpc_finish(x: &[f32], delay: usize, r00: f32, r01: f32, r02: f32) -> Option<[f32; 2]> {
    let len = x.len();
    let mut edges = 0.0f32;
    for i in 0..delay {
        edges += x[len + i - 2 * delay] * x[len + i - 2 * delay] - x[i] * x[i];
    }
    let r11 = r00 + edges;
    let mut edges = 0.0f32;
    for i in 0..delay {
        edges += x[len + i - delay] * x[len + i - delay] - x[i + delay] * x[i + delay];
    }
    let r22 = r11 + edges;
    let mut edges = 0.0f32;
    for i in 0..delay {
        edges += x[len + i - 2 * delay] * x[len + i - delay] - x[i] * x[i + delay];
    }
    let r12 = r01 + edges;
    let (r00n, r01n, r11n, r02n, r12n) = (r00 + r22, r01 + r12, 2.0f32 * r11, 2.0f32 * r02, r12 + r01);
    let (r00, r01, r11, r02, r12) = (r00n, r01n, r11n, r02n, r12n);
    let den = r00 * r11 - r01 * r01;
    if den < 0.001f32 * (r00 * r11) {
        return None;
    }
    let num1 = r02 * r11 - r01 * r12;
    let l1 = if num1 >= den {
        1.0f32
    } else if num1 <= -den {
        -1.0f32
    } else {
        num1 / den
    };
    let num0 = r00 * r12 - r02 * r01;
    let l0 = if 0.5f32 * num0 >= den {
        1.999999f32
    } else if 0.5f32 * num0 <= -den {
        -1.999999f32
    } else {
        num0 / den
    };
    Some([l0, l1])
}

/// `tone_lpc` (float build). Returns None on failure.
#[cfg(test)]
fn tone_lpc(x: &[f32], delay: usize) -> Option<[f32; 2]> {
    let len = x.len();
    let (mut r00, mut r01, mut r02) = (0.0f32, 0.0f32, 0.0f32);
    for i in 0..len - 2 * delay {
        r00 += x[i] * x[i];
        r01 += x[i] * x[i + delay];
        r02 += x[i] * x[i + 2 * delay];
    }
    tone_lpc_finish(x, delay, r00, r01, r02)
}

/// Delays `tone_detect` tries after the first: 2, 4, 8, 16, 32.
const TONE_DELAYS: [usize; 5] = [2, 4, 8, 16, 32];

/// `tone_lpc` for all of `TONE_DELAYS` in one pass over `x`. Every sum still adds its terms in
/// the scalar order, so the results are bit-identical, but the dependent float additions of
/// the different delays (and of the shared `r00`, whose partial sums are the `r00` of the
/// shorter ranges) overlap instead of running one call after the other.
fn tone_sums_multi(x: &[f32]) -> [(f32, f32, f32); 5] {
    let len = x.len();
    // range ends, descending in delay: len - 2 * delay
    let mut r00 = 0.0f32;
    let mut r01 = [0.0f32; 5];
    let mut r02 = [0.0f32; 5];
    let mut out = [(0.0f32, 0.0f32, 0.0f32); 5];
    let mut start = 0usize;
    // k = number of delays still running: 5, 4, ..., 1 (delay index k-1 ends first)
    for k in (1..=5).rev() {
        let end = len - 2 * TONE_DELAYS[k - 1];
        match k {
            5 => tone_seg::<5>(x, start, end, &mut r00, &mut r01, &mut r02),
            4 => tone_seg::<4>(x, start, end, &mut r00, &mut r01, &mut r02),
            3 => tone_seg::<3>(x, start, end, &mut r00, &mut r01, &mut r02),
            2 => tone_seg::<2>(x, start, end, &mut r00, &mut r01, &mut r02),
            _ => tone_seg::<1>(x, start, end, &mut r00, &mut r01, &mut r02),
        }
        out[k - 1] = (r00, r01[k - 1], r02[k - 1]);
        start = end;
    }
    out
}

#[inline(always)]
fn tone_seg<const N: usize>(
    x: &[f32],
    start: usize,
    end: usize,
    r00: &mut f32,
    r01: &mut [f32; 5],
    r02: &mut [f32; 5],
) {
    let (mut a, mut b, mut c) = (*r00, [0.0f32; N], [0.0f32; N]);
    b.copy_from_slice(&r01[..N]);
    c.copy_from_slice(&r02[..N]);
    for i in start..end {
        let xi = x[i];
        a += xi * xi;
        for k in 0..N {
            let d = TONE_DELAYS[k];
            b[k] += xi * x[i + d];
            c[k] += xi * x[i + 2 * d];
        }
    }
    *r00 = a;
    r01[..N].copy_from_slice(&b);
    r02[..N].copy_from_slice(&c);
}

/// All of `tone_lpc`'s correlation sums for delays 1, 2, 4, ..., 32 from eight
/// running sums `acc[off] += x[i] * x[i + off]`, `off` in {0, 1, 2, 4, 8, 16, 32,
/// 64}, one AVX2 lane each. `r00`, `r01` and `r02` of delay `d` sum `x[i]*x[i]`,
/// `x[i]*x[i+d]` and `x[i]*x[i+2d]` for `i < len - 2d`, in index order: that is
/// lane `0`, `d` and `2d` read when `i` reaches `len - 2d`. Each lane adds the
/// same products in the same order as the scalar loops (separate mul and add),
/// so every sum is bit-identical; `r02` of delay `d` and `r01` of delay `2d`
/// even share one lane. Returns `[(r00, r01, r02)]` for delays 1..32.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn tone_sums_avx2(x: &[f32]) -> [(f32, f32, f32); 6] {
    use std::arch::x86_64::*;
    let len = x.len();
    debug_assert!(len > 64 + 2 && len <= 2048);
    // zero padding past len: a lane is read only up to its last needed end
    let mut xp = [0.0f32; 2048 + 64];
    xp[..len].copy_from_slice(x);
    let idx = _mm256_setr_epi32(0, 1, 2, 4, 8, 16, 32, 64);
    let base = xp.as_ptr();
    let mut acc = _mm256_setzero_ps();
    let mut snap = [[0.0f32; 8]; 6];
    let mut i = 0usize;
    // ends, ascending: delay 32 first (len - 64), delay 1 last (len - 2)
    for k in (0..6).rev() {
        let end = len - (2 << k);
        while i < end {
            let xi = _mm256_set1_ps(*base.add(i));
            let y = _mm256_i32gather_ps::<4>(base.add(i), idx);
            acc = _mm256_add_ps(acc, _mm256_mul_ps(xi, y));
            i += 1;
        }
        _mm256_storeu_ps(snap[k].as_mut_ptr(), acc);
    }
    // lane of offset 2^j is j + 1; offset 0 is lane 0
    std::array::from_fn(|k| (snap[k][0], snap[k][k + 1], snap[k][k + 2]))
}

/// [`tone_sums_avx2`] on NEON: the eight running sums in two vectors, offsets `{0, 1, 2, 4}` (a
/// contiguous load with lane 3 replaced) and `{8, 16, 32, 64}`; same order, separate mul and add.
#[cfg(target_arch = "aarch64")]
fn tone_sums_neon(x: &[f32]) -> [(f32, f32, f32); 6] {
    use std::arch::aarch64::*;
    let len = x.len();
    assert!(len > 64 + 2 && len <= 2048);
    let mut xp = [0.0f32; 2048 + 68];
    xp[..len].copy_from_slice(x);
    let mut snap = [[0.0f32; 8]; 6];
    // SAFETY: NEON is baseline; reads xp[i .. i + 65] with i < len - 2 <= 2046, inside 2116 floats.
    unsafe {
        let base = xp.as_ptr();
        let (mut lo, mut hi) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let mut i = 0usize;
        for k in (0..6).rev() {
            let end = len - (2 << k);
            while i < end {
                let p = base.add(i);
                let xi = vdupq_n_f32(*p);
                let a = vsetq_lane_f32::<3>(*p.add(4), vld1q_f32(p));
                let b = [*p.add(8), *p.add(16), *p.add(32), *p.add(64)];
                lo = vaddq_f32(lo, vmulq_f32(xi, a));
                hi = vaddq_f32(hi, vmulq_f32(xi, vld1q_f32(b.as_ptr())));
                i += 1;
            }
            vst1q_f32(snap[k].as_mut_ptr(), lo);
            vst1q_f32(snap[k].as_mut_ptr().add(4), hi);
        }
    }
    std::array::from_fn(|k| (snap[k][0], snap[k][k + 1], snap[k][k + 2]))
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn simd() -> bool {
    #[cfg(target_arch = "x86_64")]
    return crate::arch::cpu::avx2();
    #[cfg(target_arch = "aarch64")]
    return crate::arch::cpu::neon();
}

/// Whether every product of two samples rounds to zero (it is below 2^-150, half the smallest
/// denormal). So it is a few seconds into digital silence: the 1e-30 that `dc_reject` adds settles at
/// 2.5e-23 here for stereo, just under the limit of 2.65e-23. x86 takes a microcode assist, over 100
/// cycles, for each such product. Stops at the first louder sample.
fn all_products_vanish(x: &[f32]) -> bool {
    const LIMIT: f32 = f32::from_bits((127 - 75) << 23); // 2^-75
    x.iter().all(|v| v.abs() < LIMIT)
}

/// `tone_detect` (float build, mono). Returns (freq, toneishness).
pub(crate) fn tone_detect(inb: &[f32]) -> (f32, f32) {
    if crate::arch::stock_x86::arm_fma() {
        return tone_detect_fma(inb);
    }
    if inb.len() > 66 && all_products_vanish(inb) {
        // all sums are zero: `tone_lpc_finish` clamps 0 / 0 to these, and the first delay is taken
        return tone_freq(Some([1.999999f32, 1.0f32]), 1);
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if inb.len() > 66 && inb.len() <= 2048 && simd() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: AVX2 detected (`simd`); length checked.
        let sums = unsafe { tone_sums_avx2(inb) };
        #[cfg(target_arch = "aarch64")]
        let sums = tone_sums_neon(inb);
        let (a, b, c) = sums[0];
        let mut r = tone_lpc_finish(inb, 1, a, b, c);
        let mut delay = 1usize;
        while delay <= 16 {
            let again = match r {
                None => true,
                Some(l) => l[0] > 1.0f32 && l[1] < 0.0,
            };
            if !again {
                break;
            }
            delay *= 2;
            let (a, b, c) = sums[delay.trailing_zeros() as usize];
            r = tone_lpc_finish(inb, delay, a, b, c);
        }
        return tone_freq(r, delay);
    }
    let mut delay = 1usize;
    let (mut r00, mut r01, mut r02) = (0.0f32, 0.0f32, 0.0f32);
    for i in 0..inb.len() - 2 {
        r00 += inb[i] * inb[i];
        r01 += inb[i] * inb[i + 1];
        r02 += inb[i] * inb[i + 2];
    }
    let mut r = tone_lpc_finish(inb, 1, r00, r01, r02);
    let mut multi = None;
    while delay <= 16 {
        let again = match r {
            None => true,
            Some(l) => l[0] > 1.0f32 && l[1] < 0.0,
        };
        if !again {
            break;
        }
        delay *= 2;
        let sums = multi.get_or_insert_with(|| tone_sums_multi(inb));
        let (a, b, c) = sums[delay.trailing_zeros() as usize - 1];
        r = tone_lpc_finish(inb, delay, a, b, c);
    }
    tone_freq(r, delay)
}

/// `tone_lpc` as clang builds it for arm64 (stock arm64 mode): the sums `r += x * y` as clang
/// shapes the loop (see below), `edges += a*a - b*b` is `edges + fma(a, a, -(b*b))`, and the 2x2 solve's `a*b - c*d` are
/// `fma(a, b, -(c*d))`.
fn tone_lpc_fma(x: &[f32], delay: usize) -> Option<[f32; 2]> {
    let len = x.len();
    let (mut r00, mut r01, mut r02) = (0.0f32, 0.0f32, 0.0f32);
    // clang 18 interleaves this reduction by two and splits `r += x*y` into a multiply and an
    // add there; only the scalar remainder (an odd last element) keeps the fused form
    let n = len - 2 * delay;
    let pairs = if n >= 2 { n & !1 } else { 0 };
    for i in 0..pairs {
        r00 += x[i] * x[i];
        r01 += x[i] * x[i + delay];
        r02 += x[i] * x[i + 2 * delay];
    }
    for i in pairs..n {
        r00 = x[i].mul_add(x[i], r00);
        r01 = x[i].mul_add(x[i + delay], r01);
        r02 = x[i].mul_add(x[i + 2 * delay], r02);
    }
    tone_lpc_fma_finish(x, delay, r00, r01, r02)
}

/// Second half of [`tone_lpc_fma`]: the edge terms and the 2x2 solve from the sums.
fn tone_lpc_fma_finish(x: &[f32], delay: usize, r00: f32, r01: f32, r02: f32) -> Option<[f32; 2]> {
    let len = x.len();
    let edge = |a: f32, b: f32, c: f32, d: f32| a.mul_add(b, -(c * d));
    let mut edges = 0.0f32;
    for i in 0..delay {
        let (p, q) = (x[len + i - 2 * delay], x[i]);
        edges += edge(p, p, q, q);
    }
    let r11 = r00 + edges;
    let mut edges = 0.0f32;
    for i in 0..delay {
        let (p, q) = (x[len + i - delay], x[i + delay]);
        edges += edge(p, p, q, q);
    }
    let r22 = r11 + edges;
    let mut edges = 0.0f32;
    for i in 0..delay {
        edges += edge(x[len + i - 2 * delay], x[len + i - delay], x[i], x[i + delay]);
    }
    let r12 = r01 + edges;
    let (r00, r01, r11, r02, r12) = (r00 + r22, r01 + r12, 2.0f32 * r11, 2.0f32 * r02, r12 + r01);
    let den = r00.mul_add(r11, -(r01 * r01));
    if den < 0.001f32 * (r00 * r11) {
        return None;
    }
    let num1 = r02.mul_add(r11, -(r01 * r12));
    let l1 = if num1 >= den {
        1.0f32
    } else if num1 <= -den {
        -1.0f32
    } else {
        num1 / den
    };
    let num0 = r00.mul_add(r12, -(r02 * r01));
    let l0 = if 0.5f32 * num0 >= den {
        1.999999f32
    } else if 0.5f32 * num0 <= -den {
        -1.999999f32
    } else {
        num0 / den
    };
    Some([l0, l1])
}

/// `tone_detect` for stock arm64 mode: one `tone_lpc_fma` per delay, and the complex-root test
/// `lpc0*lpc0 + 3.999999*lpc1 < 0` fused as `fma(lpc0, lpc0, 3.999999*lpc1)`.
fn tone_detect_fma(inb: &[f32]) -> (f32, f32) {
    // With an even length every range `len - 2 * delay` is even, so the sums have no fused
    // remainder and are the plain multiply-then-add sums of exact mode: one shared pass.
    #[cfg(target_arch = "aarch64")]
    let sums = (inb.len() % 2 == 0 && inb.len() > 66 && inb.len() <= 2048 && simd()).then(|| tone_sums_neon(inb));
    #[cfg(not(target_arch = "aarch64"))]
    let sums: Option<[(f32, f32, f32); 6]> = None;
    let lpc = |delay: usize| match &sums {
        Some(s) => {
            let (a, b, c) = s[delay.trailing_zeros() as usize];
            tone_lpc_fma_finish(inb, delay, a, b, c)
        }
        None => tone_lpc_fma(inb, delay),
    };
    let mut delay = 1usize;
    let mut r = lpc(delay);
    while delay <= 16 {
        let again = match r {
            None => true,
            Some(l) => l[0] > 1.0f32 && l[1] < 0.0,
        };
        if !again {
            break;
        }
        delay *= 2;
        r = lpc(delay);
    }
    if let Some(l) = r {
        if l[0].mul_add(l[0], 3.999999f32 * l[1]) < 0.0 {
            let freq = ((0.5f32 * l[0]) as f64).acos() / delay as f64;
            return (freq as f32, -l[1]);
        }
    }
    (-1.0, 0.0)
}

fn tone_freq(r: Option<[f32; 2]>, delay: usize) -> (f32, f32) {
    if let Some(l) = r {
        let t = (l[0] * l[0]) as f64 + 3.999999f64 * l[1] as f64;
        if t < 0.0 {
            let freq = ((0.5f32 * l[0]) as f64).acos() / delay as f64;
            return (freq as f32, -l[1]);
        }
    }
    (-1.0, 0.0)
}

#[cfg(test)]
mod tone_tests {
    use super::*;

    /// `tone_detect` through the combined pass equals the one-call-per-delay original.
    #[test]
    fn tone_detect_matches_per_delay_calls() {
        let mut seed = 12345u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        for len in [240usize, 480, 960, 1920] {
            for trial in 0..60 {
                let f1 = 0.003 + 0.2 * rnd().abs();
                let noise = [0.0, 0.001, 0.05, 0.5][trial % 4];
                let x: Vec<f32> = (0..len).map(|i| (i as f32 * f1).sin() * 3000.0 + noise * rnd() * 3000.0).collect();
                // reference: scalar per-delay calls
                let mut delay = 1usize;
                let mut r = tone_lpc(&x, delay);
                while delay <= 16 {
                    let again = match r {
                        None => true,
                        Some(l) => l[0] > 1.0f32 && l[1] < 0.0,
                    };
                    if !again {
                        break;
                    }
                    delay *= 2;
                    r = tone_lpc(&x, delay);
                }
                let want = match r {
                    Some(l) if ((l[0] * l[0]) as f64 + 3.999999f64 * l[1] as f64) < 0.0 => {
                        (((0.5f32 * l[0]) as f64).acos() / delay as f64) as f32
                    }
                    _ => -1.0,
                };
                let got = tone_detect(&x).0;
                assert_eq!(got.to_bits(), want.to_bits(), "len {len} trial {trial}");
                // and every delay's sums, directly
                for (k, (a, b, c)) in tone_sums_multi(&x).iter().enumerate() {
                    let d = TONE_DELAYS[k];
                    let (mut r00, mut r01, mut r02) = (0.0f32, 0.0f32, 0.0f32);
                    for i in 0..len - 2 * d {
                        r00 += x[i] * x[i];
                        r01 += x[i] * x[i + d];
                        r02 += x[i] * x[i + 2 * d];
                    }
                    assert_eq!((a.to_bits(), b.to_bits(), c.to_bits()), (r00.to_bits(), r01.to_bits(), r02.to_bits()));
                }
            }
        }
    }
}

#[cfg(test)]
mod tone_tests_avx2 {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    use super::*;

    /// The shared-lane AVX2 / NEON sums equal `tone_lpc`'s per-delay scalar sums bit for bit,
    /// and `tone_detect` gives the same result through either path.
    #[test]
    fn tone_sums_avx2_match_scalar() {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            if !simd() {
                return;
            }
            let mut seed = 21u32;
            for (t, len) in [120usize, 240, 480, 1080, 1080, 1080, 600].into_iter().cycle().take(300).enumerate() {
                let f = 0.001 + 0.5 * (t as f32 / 300.0);
                let x: Vec<f32> = (0..len)
                    .map(|i| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        let noise = ((seed >> 8) as f32 / (1 << 24) as f32 - 0.5) * [1e-3f32, 0.3, 1.0][t % 3];
                        (f * i as f32).sin() * 1e4 + noise * 1e4
                    })
                    .collect();
                #[cfg(target_arch = "x86_64")]
                let sums = unsafe { tone_sums_avx2(&x) };
                #[cfg(target_arch = "aarch64")]
                let sums = tone_sums_neon(&x);
                for (k, &(a, b, c)) in sums.iter().enumerate() {
                    let d = 1usize << k;
                    let (mut r00, mut r01, mut r02) = (0.0f32, 0.0f32, 0.0f32);
                    for i in 0..len - 2 * d {
                        r00 += x[i] * x[i];
                        r01 += x[i] * x[i + d];
                        r02 += x[i] * x[i + 2 * d];
                    }
                    assert_eq!(
                        (a.to_bits(), b.to_bits(), c.to_bits()),
                        (r00.to_bits(), r01.to_bits(), r02.to_bits()),
                        "len {len} delay {d}"
                    );
                }
            }
        }
    }

    /// Stock arm64 mode: the shared-pass sums fed to `tone_lpc_fma_finish` equal `tone_lpc_fma`
    /// for every delay at even lengths (no fused remainder).
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn stock_tone_shared_sums_match_per_delay() {
        if !simd() {
            return;
        }
        let mut seed = 5u32;
        for (t, len) in [120usize, 240, 480, 960, 1080, 600].into_iter().cycle().take(120).enumerate() {
            let f = 0.002 + 0.4 * (t as f32 / 120.0);
            let x: Vec<f32> = (0..len)
                .map(|i| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let noise = ((seed >> 8) as f32 / (1 << 24) as f32 - 0.5) * [1e-3f32, 0.3, 1.0][t % 3];
                    (f * i as f32).sin() * 1e4 + noise * 1e4
                })
                .collect();
            let sums = tone_sums_neon(&x);
            for (k, &(a, b, c)) in sums.iter().enumerate() {
                let d = 1usize << k;
                let want = tone_lpc_fma(&x, d).map(|l| l.map(f32::to_bits));
                let got = tone_lpc_fma_finish(&x, d, a, b, c).map(|l| l.map(f32::to_bits));
                assert_eq!(got, want, "len {len} delay {d}");
            }
        }
    }
}

#[cfg(test)]
mod silence_tests {
    use super::*;

    /// The shortcut for vanishing products against the sums, on both sides of its limit.
    #[test]
    fn vanishing_products_match_the_sums() {
        let mut taken = 0;
        for e in [-149, -120, -100, -85, -76, -75, -74, -70, -60] {
            for shape in 0..4usize {
                let amp = (e as f32).exp2();
                let x: Vec<f32> = (0..960usize)
                    .map(|i| amp * 0.99 * [1.0, [1.0, -1.0][i % 2], (i as f32 * 0.3).sin(), (i % 7 == 0) as u8 as f32][shape])
                    .collect();
                let mut delay = 1;
                let mut r = tone_lpc(&x, delay);
                while delay <= 16 && r.is_none_or(|l| l[0] > 1.0 && l[1] < 0.0) {
                    delay *= 2;
                    r = tone_lpc(&x, delay);
                }
                taken += all_products_vanish(&x) as usize;
                assert_eq!(tone_detect(&x), tone_freq(r, delay), "2^{e} shape {shape}");
            }
        }
        // all of 2^-149 .. 2^-75; above, nothing
        assert_eq!(taken, 6 * 4);
    }
}
