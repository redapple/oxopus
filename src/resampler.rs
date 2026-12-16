//! Port of the speex resampler bundled in libopusenc 0.3 (`resample.c`, float
//! build), at the one quality opusenc uses (5), with the arithmetic of its
//! x86 SSE kernels (`resample_sse.h`), which is what an x86-64 build of
//! libopusenc runs. Magic-sample handling is left out: it only runs when the
//! ratio or quality changes after the first call, which libopusenc never does.

const KAISER10: [f64; 36] = [
    0.99537781, 1.00000000, 0.99537781, 0.98162644, 0.95908712, 0.92831446, 0.89005583, 0.84522401, 0.79486424,
    0.74011713, 0.68217934, 0.62226347, 0.56155915, 0.50119680, 0.44221549, 0.38553619, 0.33194107, 0.28205962,
    0.23636152, 0.19515633, 0.15859932, 0.12670280, 0.09935205, 0.07632451, 0.05731132, 0.04193980, 0.02979584,
    0.02044510, 0.01345224, 0.00839739, 0.00488951, 0.00257636, 0.00115101, 0.00035515, 0.00000000, 0.00000000,
];
const KAISER10_OVERSAMPLE: i32 = 32;
/// Quality 5 of `quality_map`.
const BASE_LENGTH: u32 = 80;
const DOWNSAMPLE_BANDWIDTH: f32 = 0.922;
const UPSAMPLE_BANDWIDTH: f32 = 0.940;
const BUFFER_SIZE: u32 = 160;

fn compute_func(x: f32) -> f64 {
    let y = x * KAISER10_OVERSAMPLE as f32;
    let ind = (y as f64).floor() as i32;
    let frac = y - ind as f32;
    let f3 = (frac * frac * frac) as f64;
    let f2 = (frac * frac) as f64;
    let frac = frac as f64;
    let i3 = -0.1666666667 * frac + 0.1666666667 * f3;
    let i2 = frac + 0.5 * f2 - 0.5 * f3;
    let i0 = -0.3333333333 * frac + 0.5 * f2 - 0.1666666667 * f3;
    let i1 = 1.0f32 as f64 - i3 - i2 - i0;
    let t = |k: i32| KAISER10[(ind + k) as usize];
    i0 * t(0) + i1 * t(1) + i2 * t(2) + i3 * t(3)
}

fn sinc(cutoff: f32, x: f32, n: u32) -> f32 {
    let xx = x * cutoff;
    let ax = (x as f64).abs();
    if ax < 1e-6 {
        cutoff
    } else if ax > 0.5 * n as f64 {
        0.0
    } else {
        let pxx = std::f64::consts::PI * xx as f64;
        (cutoff as f64 * pxx.sin() / pxx * compute_func((2.0 * x as f64 / n as f64).abs() as f32)) as f32
    }
}

/// SSE `inner_product_single`: 4 lanes, two adds per 8 taps, reduced as
/// `(l0 + l2) + (l1 + l3)`; `len` is a multiple of 8. On x86-64 (SSE is
/// baseline) this is the C code's intrinsics; elsewhere the same lane order in
/// scalar code.
#[inline]
fn inner_product_single(a: &[f32], b: &[f32], len: usize) -> f32 {
    assert!(len.is_multiple_of(8) && a.len() >= len && b.len() >= len);
    #[cfg(target_arch = "x86_64")]
    // SAFETY: the loads stay inside a[..len] and b[..len] (checked above).
    unsafe {
        use std::arch::x86_64::*;
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut sum = _mm_setzero_ps();
        let mut i = 0;
        while i < len {
            sum = _mm_add_ps(sum, _mm_mul_ps(_mm_loadu_ps(pa.add(i)), _mm_loadu_ps(pb.add(i))));
            sum = _mm_add_ps(sum, _mm_mul_ps(_mm_loadu_ps(pa.add(i + 4)), _mm_loadu_ps(pb.add(i + 4))));
            i += 8;
        }
        sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
        sum = _mm_add_ss(sum, _mm_shuffle_ps::<0x55>(sum, sum));
        _mm_cvtss_f32(sum)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let mut s = [0f32; 4];
        for (x, y) in a[..len].chunks_exact(8).zip(b[..len].chunks_exact(8)) {
            for k in 0..4 {
                s[k] += x[k] * y[k];
            }
            for k in 0..4 {
                s[k] += x[4 + k] * y[4 + k];
            }
        }
        (s[0] + s[2]) + (s[1] + s[3])
    }
}

/// Four `inner_product_single`s at once (aarch64 NEON): each output keeps its own two-adds-per-8-taps
/// chain with separate multiply and add, in the order of the scalar code, so the bits are
/// unchanged; the four chains run side by side, which hides the add latency that bounds one
/// product. `n` is a multiple of 8.
#[cfg(target_arch = "aarch64")]
fn inner_product_x4(sinc: &[f32], rows: [usize; 4], mem: &[f32], pos: [usize; 4], n: usize) -> [f32; 4] {
    use std::arch::aarch64::*;
    assert!(n.is_multiple_of(8));
    for k in 0..4 {
        assert!(rows[k] + n <= sinc.len() && pos[k] + n <= mem.len());
    }
    // SAFETY: NEON is baseline; every load is inside the ranges asserted above.
    unsafe {
        let a: [*const f32; 4] = rows.map(|r| sinc.as_ptr().add(r));
        let b: [*const f32; 4] = pos.map(|q| mem.as_ptr().add(q));
        let mut acc = [vdupq_n_f32(0.0); 4];
        let mut i = 0;
        while i < n {
            for k in 0..4 {
                acc[k] = vaddq_f32(acc[k], vmulq_f32(vld1q_f32(a[k].add(i)), vld1q_f32(b[k].add(i))));
                acc[k] = vaddq_f32(acc[k], vmulq_f32(vld1q_f32(a[k].add(i + 4)), vld1q_f32(b[k].add(i + 4))));
            }
            i += 8;
        }
        // (l0 + l2) + (l1 + l3)
        std::array::from_fn(|k| {
            let h = vadd_f32(vget_low_f32(acc[k]), vget_high_f32(acc[k]));
            vget_lane_f32::<0>(vpadd_f32(h, h))
        })
    }
}

/// Four `inner_product_single`s at once (x86-64 SSE): the same per-output chain as
/// `inner_product_single` (separate multiply and add, two adds per 8 taps, reduced as
/// `(l0 + l2) + (l1 + l3)`), so the bits are unchanged; the four chains run side by side, which
/// hides the add latency that bounds one product. `n` is a multiple of 8.
#[cfg(target_arch = "x86_64")]
fn inner_product_x4(sinc: &[f32], rows: [usize; 4], mem: &[f32], pos: [usize; 4], n: usize) -> [f32; 4] {
    use std::arch::x86_64::*;
    assert!(n.is_multiple_of(8));
    for k in 0..4 {
        assert!(rows[k] + n <= sinc.len() && pos[k] + n <= mem.len());
    }
    // SAFETY: SSE is baseline on x86-64; every load is inside the ranges asserted above.
    unsafe {
        let a: [*const f32; 4] = rows.map(|r| sinc.as_ptr().add(r));
        let b: [*const f32; 4] = pos.map(|q| mem.as_ptr().add(q));
        let mut acc = [_mm_setzero_ps(); 4];
        let mut i = 0;
        while i < n {
            for k in 0..4 {
                acc[k] = _mm_add_ps(acc[k], _mm_mul_ps(_mm_loadu_ps(a[k].add(i)), _mm_loadu_ps(b[k].add(i))));
                acc[k] = _mm_add_ps(acc[k], _mm_mul_ps(_mm_loadu_ps(a[k].add(i + 4)), _mm_loadu_ps(b[k].add(i + 4))));
            }
            i += 8;
        }
        std::array::from_fn(|k| {
            let s = _mm_add_ps(acc[k], _mm_movehl_ps(acc[k], acc[k]));
            _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<0x55>(s, s)))
        })
    }
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

pub struct SpeexResampler {
    channels: usize,
    num_rate: u32,
    den_rate: u32,
    filt_len: u32,
    int_advance: u32,
    frac_advance: u32,
    sinc_table: Vec<f32>,
    mem_alloc_size: usize,
    mem: Vec<f32>,
    last_sample: Vec<i32>,
    samp_frac_num: Vec<u32>,
}

impl SpeexResampler {
    /// `speex_resampler_init(channels, in_rate, out_rate, quality=5)` followed
    /// by `speex_resampler_skip_zeros`, as libopusenc does.
    pub fn new(channels: usize, in_rate: u32, out_rate: u32, quality: i32) -> Self {
        assert_eq!(quality, 5, "only opusenc's quality 5 is ported");
        let g = gcd(in_rate, out_rate);
        let (num_rate, den_rate) = (in_rate / g, out_rate / g);
        let mut filt_len = BASE_LENGTH;
        let cutoff;
        if num_rate > den_rate {
            cutoff = DOWNSAMPLE_BANDWIDTH * den_rate as f32 / num_rate as f32;
            // multiply_frac(filt_len, num, den)
            let major = filt_len / den_rate;
            let remain = filt_len % den_rate;
            filt_len = remain * num_rate / den_rate + major * num_rate;
            filt_len = ((filt_len - 1) & !7) + 8;
        } else {
            cutoff = UPSAMPLE_BANDWIDTH;
        }
        // libopusenc's config.h defines RESAMPLE_FULL_SINC_TABLE: always the
        // direct kernel with one filter phase per output fraction.
        let mut sinc_table = vec![0f32; (filt_len * den_rate) as usize];
        for i in 0..den_rate {
            for j in 0..filt_len as i32 {
                let x = (j - filt_len as i32 / 2 + 1) as f32 - i as f32 / den_rate as f32;
                sinc_table[(i * filt_len) as usize + j as usize] = sinc(cutoff, x, filt_len);
            }
        }
        let mem_alloc_size = (filt_len - 1 + BUFFER_SIZE) as usize;
        SpeexResampler {
            channels,
            num_rate,
            den_rate,
            filt_len,
            int_advance: num_rate / den_rate,
            frac_advance: num_rate % den_rate,
            sinc_table,
            mem_alloc_size,
            mem: vec![0.0; channels * mem_alloc_size],
            // skip_zeros
            last_sample: vec![(filt_len / 2) as i32; channels],
            samp_frac_num: vec![0; channels],
        }
    }

    /// `speex_resampler_get_output_latency`.
    pub fn output_latency(&self) -> usize {
        (((self.filt_len / 2) * self.den_rate + (self.num_rate >> 1)) / self.num_rate) as usize
    }

    /// The `resampler_basic_*_single` kernel over `mem` for one channel.
    fn kernel(&mut self, c: usize, in_len: u32, out: &mut [f32], out_off: usize, out_len: u32) -> u32 {
        let n = self.filt_len as usize;
        let mem = &self.mem[c * self.mem_alloc_size..(c + 1) * self.mem_alloc_size];
        let mut last_sample = self.last_sample[c];
        let mut frac_num = self.samp_frac_num[c];
        let mut out_sample = 0u32;
        while !(last_sample >= in_len as i32 || out_sample >= out_len) {
            // Up to four consecutive outputs: their positions only depend on the advance
            // arithmetic, so collect them first and run the products side by side.
            let (mut pos, mut rows) = ([0usize; 4], [0usize; 4]);
            let mut cnt = 0;
            while cnt < 4 && !(last_sample >= in_len as i32 || out_sample + cnt as u32 >= out_len) {
                pos[cnt] = last_sample as usize;
                rows[cnt] = frac_num as usize * n;
                cnt += 1;
                last_sample += self.int_advance as i32;
                frac_num += self.frac_advance;
                if frac_num >= self.den_rate {
                    frac_num -= self.den_rate;
                    last_sample += 1;
                }
            }
            #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
            let batch = (cnt == 4).then(|| inner_product_x4(&self.sinc_table, rows, mem, pos, n));
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            let batch: Option<[f32; 4]> = None;
            for k in 0..cnt {
                let v = match batch {
                    Some(b) => b[k],
                    None => inner_product_single(&self.sinc_table[rows[k]..], &mem[pos[k]..], n),
                };
                out[(out_off + out_sample as usize + k) * self.channels + c] = v;
            }
            out_sample += cnt as u32;
        }
        self.last_sample[c] = last_sample;
        self.samp_frac_num[c] = frac_num;
        out_sample
    }

    /// `speex_resampler_process_float` for channel `c` of interleaved `inp`
    /// (`in_len` frames) into interleaved `out` (room for `out_len` frames).
    fn process_channel(&mut self, c: usize, inp: &[f32], in_len: u32, out: &mut [f32], out_len: u32) -> (u32, u32) {
        let filt_offs = (self.filt_len - 1) as usize;
        let xlen = (self.mem_alloc_size - filt_offs) as u32;
        let (mut ilen, mut olen) = (in_len, out_len);
        let (mut ipos, mut opos) = (0usize, 0usize);
        while ilen > 0 && olen > 0 {
            let mut ichunk = ilen.min(xlen);
            let base = c * self.mem_alloc_size;
            for j in 0..ichunk as usize {
                self.mem[base + j + filt_offs] = inp[(ipos + j) * self.channels + c];
            }
            // speex_resampler_process_native
            let ochunk = self.kernel(c, ichunk, out, opos, olen);
            if self.last_sample[c] < ichunk as i32 {
                ichunk = self.last_sample[c] as u32;
            }
            self.last_sample[c] -= ichunk as i32;
            let m = &mut self.mem[base..base + self.mem_alloc_size];
            m.copy_within(ichunk as usize..ichunk as usize + filt_offs, 0);
            ilen -= ichunk;
            olen -= ochunk;
            ipos += ichunk as usize;
            opos += ochunk as usize;
        }
        (in_len - ilen, out_len - olen)
    }

    /// `speex_resampler_process_interleaved_float`: returns (frames read,
    /// frames written) as left by the last channel, like the C code.
    pub fn process_interleaved(
        &mut self,
        inp: &[f32],
        in_len: usize,
        out: &mut [f32],
        out_len: usize,
    ) -> (usize, usize) {
        let mut r = (0, 0);
        for c in 0..self.channels {
            r = self.process_channel(c, inp, in_len as u32, out, out_len as u32);
        }
        (r.0 as usize, r.1 as usize)
    }
}

#[cfg(all(test, any(target_arch = "aarch64", target_arch = "x86_64")))]
mod x4_tests {
    use super::*;

    /// Four side-by-side products equal four single products bit for bit.
    #[test]
    fn inner_product_x4_matches_single() {
        let mut seed = 3u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1 << 24) as f32 * 4.0 - 2.0
        };
        for n in [8usize, 16, 32, 64, 128] {
            let sinc: Vec<f32> = (0..n * 12).map(|_| rnd()).collect();
            let mem: Vec<f32> = (0..400).map(|_| rnd() * 1e3).collect();
            for t in 0..50 {
                let rows: [usize; 4] = std::array::from_fn(|k| ((t * 7 + k * 5) % 12) * n);
                let pos: [usize; 4] = std::array::from_fn(|k| (t * 13 + k * 31) % (400 - n));
                let got = inner_product_x4(&sinc, rows, &mem, pos, n);
                let want: [f32; 4] = std::array::from_fn(|k| inner_product_single(&sinc[rows[k]..], &mem[pos[k]..], n));
                assert_eq!(got.map(f32::to_bits), want.map(f32::to_bits), "n {n} t {t}");
            }
        }
    }
}
