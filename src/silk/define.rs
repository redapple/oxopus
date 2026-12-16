//! Constants shared by the SILK decoder and encoder (libopus `silk/define.h` and the
//! `SILK_FIX_CONST` values its macros evaluate at build time).

pub(crate) const MAX_LPC_ORDER: usize = 16;
pub(crate) const MAX_NB_SUBFR: usize = 4;
pub(crate) const LTP_ORDER: usize = 5;
pub(crate) const MAX_FRAME_LENGTH: usize = 320;
pub(crate) const MAX_SUB_FRAME_LENGTH: usize = 80;
pub(crate) const SHELL_CODEC_FRAME_LENGTH: usize = 16;
pub(crate) const SILK_MAX_PULSES: i32 = 16;
pub(crate) const N_RATE_LEVELS: usize = 10;
pub(crate) const NLSF_QUANT_MAX_AMPLITUDE: i32 = 4;
pub(crate) const MAX_LPC_STABILIZE_ITERATIONS: i32 = 16;
pub(crate) const QUANT_LEVEL_ADJUST_Q10: i32 = 80;

pub(crate) const TYPE_NO_VOICE_ACTIVITY: i8 = 0;
pub(crate) const TYPE_VOICED: i8 = 2;

pub(crate) const CODE_INDEPENDENTLY: i32 = 0;
pub(crate) const CODE_INDEPENDENTLY_NO_LTP_SCALING: i32 = 1;
pub(crate) const CODE_CONDITIONALLY: i32 = 2;

// SILK_FIX_CONST values computed by libopus' macros (see tools/).
pub(crate) const A_LIMIT_Q24: i32 = 16773022; // 0.99975 in Q24
pub(crate) const MIN_INV_GAIN_Q30: i32 = 107374; // 1 / MAX_PREDICTION_POWER_GAIN in Q30
pub(crate) const CHIRP_0_999_Q16: i32 = 65470;
pub(crate) const NLSF_LEVEL_ADJ_Q10: i32 = 102;
pub(crate) const GAIN_OFFSET: i32 = 2090;
pub(crate) const GAIN_INV_SCALE_Q16: i32 = 1907825;
