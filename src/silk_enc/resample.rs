//! The encoder direction of `silk_resampler` at a 48 kHz API rate: 48 kHz to
//! 16, 12 or 8 kHz with `silk_resampler_private_down_FIR` (order-36 FIR after
//! the AR2 prefilter; `resampler_private_down_FIR.c`, `_AR2.c`).

use crate::silk::{rshift_round, sat16, smlawb, smulwb, smulww};
use crate::silk_tables::{RESAMPLER_1_3_COEFS, RESAMPLER_1_4_COEFS, RESAMPLER_1_6_COEFS};

const ORDER: usize = 36; // RESAMPLER_DOWN_ORDER_FIR2
const IN_KHZ: usize = 48;
const BATCH: usize = IN_KHZ * 10; // RESAMPLER_MAX_BATCH_SIZE_MS

#[derive(Clone)]
pub(crate) struct DownResampler {
    coefs: &'static [i16; 20],
    s_iir: [i32; 2],
    s_fir: [i32; ORDER],
    delay_buf: [i16; IN_KHZ],
    input_delay: usize,
    out_khz: usize,
    inv_ratio_q16: i32,
}

impl DownResampler {
    /// `silk_resampler_init(S, 48000, out_hz, forEnc = 1)`.
    pub fn new(out_hz: i32) -> Self {
        let (coefs, input_delay) = match out_hz {
            16000 => (&RESAMPLER_1_3_COEFS, 12),
            12000 => (&RESAMPLER_1_4_COEFS, 10),
            8000 => (&RESAMPLER_1_6_COEFS, 18),
            _ => panic!("SILK internal rate {out_hz}"),
        };
        let fs_in = 48000i32;
        let mut inv = ((fs_in << 14) / out_hz) << 2;
        while smulww(inv, out_hz) < fs_in {
            inv += 1;
        }
        DownResampler {
            coefs,
            s_iir: [0; 2],
            s_fir: [0; ORDER],
            delay_buf: [0; IN_KHZ],
            input_delay,
            out_khz: (out_hz / 1000) as usize,
            inv_ratio_q16: inv,
        }
    }

    /// `silk_resampler`: `inp.len()` samples at 48 kHz (a multiple of 1 ms,
    /// at least 1 ms) into `out` (`inp.len() * out_khz / 48` samples).
    pub fn process(&mut self, out: &mut [i16], inp: &[i16]) {
        let d = self.input_delay;
        let n = IN_KHZ - d;
        self.delay_buf[d..].copy_from_slice(&inp[..n]);
        let db = self.delay_buf;
        self.down_fir(out, &db);
        self.down_fir(&mut out[self.out_khz..], &inp[n..inp.len() - d]);
        self.delay_buf[..d].copy_from_slice(&inp[inp.len() - d..]);
    }

    /// `silk_resampler_private_down_FIR` (writes `inp.len() * out_khz / 48`).
    fn down_fir(&mut self, mut out: &mut [i16], mut inp: &[i16]) {
        let mut buf = [0i32; BATCH + ORDER];
        buf[..ORDER].copy_from_slice(&self.s_fir);
        let fir = &self.coefs[2..];
        let mut n_in;
        loop {
            n_in = inp.len().min(BATCH);
            // silk_resampler_private_AR2
            let (a0, a1) = (self.coefs[0] as i32, self.coefs[1] as i32);
            for k in 0..n_in {
                let out32 = self.s_iir[0].wrapping_add((inp[k] as i32) << 8);
                buf[ORDER + k] = out32;
                let o = out32 << 2;
                self.s_iir[0] = smlawb(self.s_iir[1], o, a0);
                self.s_iir[1] = smulwb(o, a1);
            }
            // silk_resampler_private_down_FIR_INTERPOL, FIR_Order = 36
            let max_index = (n_in as i32) << 16;
            let mut index = 0i32;
            let mut w = 0;
            while index < max_index {
                let b = &buf[(index >> 16) as usize..];
                let mut r = smulwb(b[0].wrapping_add(b[35]), fir[0] as i32);
                for j in 1..18 {
                    r = smlawb(r, b[j].wrapping_add(b[35 - j]), fir[j] as i32);
                }
                out[w] = sat16(rshift_round(r, 6)) as i16;
                w += 1;
                index += self.inv_ratio_q16;
            }
            out = &mut out[w..];
            inp = &inp[n_in..];
            if inp.len() > 1 {
                buf.copy_within(n_in..n_in + ORDER, 0);
            } else {
                break;
            }
        }
        self.s_fir.copy_from_slice(&buf[n_in..n_in + ORDER]);
    }
}
