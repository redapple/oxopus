//! CELT frame decoding (RFC 6716 §4.3). Milestone 1 covers the frame prefix
//! up to the spread decision.

use crate::range::RangeDecoder;
use crate::tables::*;

#[derive(Debug, Clone)]
pub struct FramePrefix {
    pub silence: bool,
    pub pf_pitch: i32,
    /// Postfilter gain index + 1 (0 = off); gain = 0.09375 * pf_gain.
    pub pf_gain: i32,
    pub pf_tapset: usize,
    pub transient: bool,
    pub intra: bool,
    /// Coarse energy deltas, band-major then channel (`qi` per band per channel).
    /// Coarse energy deltas, band-major then channel (`n_coarse` valid).
    pub coarse_q: [i32; 2 * NB_EBANDS],
    pub n_coarse: usize,
    pub tf_res: [i32; NB_EBANDS],
    pub spread: usize,
    pub tell: i32,
}

/// Decodes the coarse-energy symbols and applies the prediction to `old_e`
/// (`[c * NB_EBANDS + band]`), as `unquant_coarse_energy` does in the float build.
fn unquant_coarse_energy(
    dec: &mut RangeDecoder,
    start: usize,
    end: usize,
    old_e: &mut [f32],
    intra: bool,
    channels: usize,
    lm: usize,
    q_out: &mut [i32; 2 * NB_EBANDS],
    n_out: &mut usize,
) {
    let model = &E_PROB_MODEL[lm][intra as usize];
    let (coef, beta) = if intra {
        (0.0, BETA_INTRA)
    } else {
        (PRED_COEF[lm], BETA_COEF[lm])
    };
    let mut prev = [0f32; 2];
    let budget = dec.storage() as i32 * 8;
    for i in start..end {
        for c in 0..channels {
            let tell = dec.tell();
            let qi = if budget - tell >= 15 {
                let pi = 2 * i.min(20);
                dec.laplace((model[pi] as u32) << 7, (model[pi + 1] as i32) << 6)
            } else if budget - tell >= 2 {
                let qi = dec.icdf(&SMALL_ENERGY_ICDF, 2) as i32;
                (qi >> 1) ^ -(qi & 1)
            } else if budget - tell >= 1 {
                -(dec.bit_logp(1) as i32)
            } else {
                -1
            };
            q_out[*n_out] = qi;
            *n_out += 1;
            let q = qi as f32;
            let e = &mut old_e[i + c * NB_EBANDS];
            *e = e.max(-9.0);
            let tmp = coef * *e + prev[c] + q;
            *e = tmp;
            prev[c] = prev[c] + q - beta * q;
        }
    }
}

fn tf_decode(
    dec: &mut RangeDecoder,
    start: usize,
    end: usize,
    transient: bool,
    lm: usize,
    tf_res: &mut [i32],
) {
    let mut budget = dec.storage() * 8;
    let mut tell = dec.tell() as u32;
    let mut logp = if transient { 2 } else { 4 };
    let tf_select_rsv = lm > 0 && tell + logp + 1 <= budget;
    budget -= tf_select_rsv as u32;
    let mut tf_changed = 0;
    let mut curr = 0;
    for r in tf_res.iter_mut().take(end).skip(start) {
        if tell + logp <= budget {
            curr ^= dec.bit_logp(logp) as i32;
            tell = dec.tell() as u32;
            tf_changed |= curr;
        }
        *r = curr;
        logp = if transient { 4 } else { 5 };
    }
    let t = 4 * transient as usize;
    let mut tf_select = 0;
    if tf_select_rsv
        && TF_SELECT_TABLE[lm][t + tf_changed as usize]
            != TF_SELECT_TABLE[lm][t + 2 + tf_changed as usize]
    {
        tf_select = dec.bit_logp(1) as usize;
    }
    for r in tf_res.iter_mut().take(end).skip(start) {
        *r = TF_SELECT_TABLE[lm][t + 2 * tf_select + *r as usize] as i32;
    }
}

/// Decodes the frame prefix. `old_e` is the decoder's energy state
/// (2 * NB_EBANDS); only coarse prediction is applied in milestone 1.
pub fn decode_prefix(
    dec: &mut RangeDecoder,
    lm: usize,
    channels: usize,
    end: usize,
    old_e: &mut [f32],
) -> FramePrefix {
    let start = 0;
    let total_bits = dec.storage() as i32 * 8;
    let mut f = FramePrefix {
        silence: false,
        pf_pitch: 0,
        pf_gain: 0,
        pf_tapset: 0,
        transient: false,
        intra: false,
        coarse_q: [0; 2 * NB_EBANDS],
        n_coarse: 0,
        tf_res: [0; NB_EBANDS],
        spread: 0,
        tell: 0,
    };
    let mut tell = dec.tell();
    f.silence = if tell >= total_bits {
        true
    } else if tell == 1 {
        dec.bit_logp(15)
    } else {
        false
    };
    if f.silence {
        dec.skip_to_end();
        tell = total_bits;
    }
    if start == 0 && tell + 16 <= total_bits {
        if dec.bit_logp(1) {
            let octave = dec.uint(6);
            f.pf_pitch = ((16 << octave) + dec.bits(4 + octave) - 1) as i32;
            f.pf_gain = dec.bits(3) as i32 + 1;
            if dec.tell() + 2 <= total_bits {
                f.pf_tapset = dec.icdf(&TAPSET_ICDF, 2);
            }
        }
        tell = dec.tell();
    }
    if lm > 0 && tell + 3 <= total_bits {
        f.transient = dec.bit_logp(3);
        tell = dec.tell();
    }
    f.intra = if tell + 3 <= total_bits {
        dec.bit_logp(3)
    } else {
        false
    };
    if channels == 1 {
        for i in 0..NB_EBANDS {
            old_e[i] = old_e[i].max(old_e[NB_EBANDS + i]);
        }
    }
    unquant_coarse_energy(
        dec,
        start,
        end,
        old_e,
        f.intra,
        channels,
        lm,
        &mut f.coarse_q,
        &mut f.n_coarse,
    );
    tf_decode(dec, start, end, f.transient, lm, &mut f.tf_res);
    f.spread = 2;
    if dec.tell() + 4 <= total_bits {
        f.spread = dec.icdf(&SPREAD_ICDF, 5);
    }
    f.tell = dec.tell();
    f
}
