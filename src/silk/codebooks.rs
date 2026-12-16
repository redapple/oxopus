//! Codebook and iCDF selection by internal sample rate, shared by the SILK decoder and
//! encoder.

use crate::silk::tables::*;

use crate::silk::define::{MAX_NB_SUBFR};


pub(crate) struct NlsfCb {
    pub(crate) n_vectors: usize,
    pub(crate) order: usize,
    pub(crate) quant_step_size_q16: i32,
    pub(crate) inv_quant_step_size_q6: i16,
    pub(crate) cb1_nlsf_q8: &'static [u8],
    pub(crate) cb1_wght_q9: &'static [i16],
    pub(crate) cb1_icdf: &'static [u8],
    pub(crate) pred_q8: &'static [u8],
    pub(crate) ec_sel: &'static [u8],
    pub(crate) ec_icdf: &'static [u8],
    pub(crate) ec_rates_q5: &'static [u8],
    pub(crate) delta_min_q15: &'static [i16],
}

pub(crate) static CB_NB_MB: NlsfCb = NlsfCb {
    n_vectors: 32,
    order: 10,
    quant_step_size_q16: 11796,
    inv_quant_step_size_q6: 356,
    cb1_nlsf_q8: &NLSF_NB_MB_CB1_NLSF_Q8,
    cb1_wght_q9: &NLSF_NB_MB_CB1_WGHT_Q9,
    cb1_icdf: &NLSF_NB_MB_CB1_ICDF,
    pred_q8: &NLSF_NB_MB_PRED_Q8,
    ec_sel: &NLSF_NB_MB_EC_SEL,
    ec_icdf: &NLSF_NB_MB_EC_ICDF,
    ec_rates_q5: &NLSF_NB_MB_EC_RATES_Q5,
    delta_min_q15: &NLSF_NB_MB_DELTA_MIN_Q15,
};

pub(crate) static CB_WB: NlsfCb = NlsfCb {
    n_vectors: 32,
    order: 16,
    quant_step_size_q16: 9830,
    inv_quant_step_size_q6: 427,
    cb1_nlsf_q8: &NLSF_WB_CB1_NLSF_Q8,
    cb1_wght_q9: &NLSF_WB_CB1_WGHT_Q9,
    cb1_icdf: &NLSF_WB_CB1_ICDF,
    pred_q8: &NLSF_WB_PRED_Q8,
    ec_sel: &NLSF_WB_EC_SEL,
    ec_icdf: &NLSF_WB_EC_ICDF,
    ec_rates_q5: &NLSF_WB_EC_RATES_Q5,
    delta_min_q15: &NLSF_WB_DELTA_MIN_Q15,
};


/// NLSF codebook for an internal rate (shared with the encoder).
pub(crate) fn nlsf_cb(fs_khz: usize) -> &'static NlsfCb {
    if fs_khz == 16 {
        &CB_WB
    } else {
        &CB_NB_MB
    }
}

/// Pitch contour iCDF for an internal rate and subframe count.
pub(crate) fn pitch_contour_icdf(fs_khz: usize, nb_subfr: usize) -> &'static [u8] {
    match (fs_khz == 8, nb_subfr == MAX_NB_SUBFR) {
        (true, true) => &PITCH_CONTOUR_NB_ICDF,
        (true, false) => &PITCH_CONTOUR_10MS_NB_ICDF,
        (false, true) => &PITCH_CONTOUR_ICDF,
        (false, false) => &PITCH_CONTOUR_10MS_ICDF,
    }
}

/// iCDF of the low bits of an absolute pitch lag.
pub(crate) fn pitch_low_bits_icdf(fs_khz: usize) -> &'static [u8] {
    match fs_khz {
        16 => &UNIFORM8_ICDF,
        12 => &UNIFORM6_ICDF,
        _ => &UNIFORM4_ICDF,
    }
}
