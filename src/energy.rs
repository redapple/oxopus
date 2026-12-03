//! Band-energy arithmetic shared by the coarse/fine energy decoder
//! (`celt/quant_bands.c`, `unquant_*`) and encoder (`quant_*`): the prediction
//! filter and the fine-offset formulas must agree to the last float bit.

use crate::tables::{BETA_COEF, BETA_INTRA, E_PROB_MODEL, PRED_COEF};

/// Laplace model, prediction coefficient and `beta` for a frame.
#[inline]
pub(crate) fn coarse_params(lm: usize, intra: bool) -> (&'static [u8; 42], f32, f32) {
    let model = &E_PROB_MODEL[lm][intra as usize];
    if intra {
        (model, 0.0, BETA_INTRA)
    } else {
        (model, PRED_COEF[lm], BETA_COEF[lm])
    }
}

/// One coarse-energy step: new band energy from the old one (floored at
/// -9 dB), the running inter-band predictor `prev` and the coded delta `q`.
#[inline]
pub(crate) fn coarse_update(old_e: f32, prev: &mut f32, q: f32, coef: f32, beta: f32) -> f32 {
    let tmp = coef * old_e + *prev + q;
    *prev = *prev + q - beta * q;
    tmp
}

/// Energy offset of fine quantisation index `q2` with `bits` fine bits.
#[inline]
pub(crate) fn fine_offset(q2: i32, bits: i32) -> f32 {
    let offset = (q2 as f32 + 0.5f32) * (1i32 << (14 - bits)) as f32 * (1.0f32 / 16384.0f32) - 0.5f32;
    offset * ((1i32 << 14) as f32 * (1.0f32 / 16384.0f32))
}

/// Offset of the single extra bit of `quant_energy_finalise`.
#[inline]
pub(crate) fn finalise_offset(q2: i32, fine_quant: i32) -> f32 {
    (q2 as f32 - 0.5f32) * (1i32 << (14 - fine_quant - 1)) as f32 * (1.0f32 / 16384.0f32)
}
