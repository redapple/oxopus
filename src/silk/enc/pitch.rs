//! Pitch analysis (`float/pitch_analysis_core_FLP.c`, `float/find_pitch_lags_FLP.c`,
//! `resampler_down2.c`, `resampler_down2_3.c`).

use super::flp;
use crate::silk::fixed::{rshift_round, sat16, smlawb, smulwb};
use crate::silk::tables::{CB_LAGS_STAGE2, CB_LAGS_STAGE2_10MS, CB_LAGS_STAGE3, CB_LAGS_STAGE3_10MS};

pub(crate) const PE_MAX_NB_SUBFR: usize = 4;
pub(crate) const PE_SUBFR_LENGTH_MS: usize = 5;
pub(crate) const PE_LTP_MEM_LENGTH_MS: usize = 4 * PE_SUBFR_LENGTH_MS;
pub(crate) const PE_MAX_FRAME_LENGTH_MS: usize = PE_LTP_MEM_LENGTH_MS + PE_MAX_NB_SUBFR * PE_SUBFR_LENGTH_MS;
pub(crate) const PE_MAX_LAG_MS: usize = 18;
pub(crate) const PE_MIN_LAG_MS: usize = 2;
const PE_MAX_LAG: usize = PE_MAX_LAG_MS * 16;
pub(crate) const PE_D_SRCH_LENGTH: usize = 24;
pub(crate) const PE_NB_STAGE3_LAGS: usize = 5;
pub(crate) const PE_NB_CBKS_STAGE2: usize = 3;
pub(crate) const PE_NB_CBKS_STAGE2_EXT: usize = 11;
pub(crate) const PE_NB_CBKS_STAGE3_MAX: usize = 34;
pub(crate) const PE_NB_CBKS_STAGE3_10MS: usize = 12;
pub(crate) const PE_NB_CBKS_STAGE2_10MS: usize = 3;
const PE_SHORTLAG_BIAS: f32 = 0.2;
const PE_PREVLAG_BIAS: f32 = 0.2;
const PE_FLATCONTOUR_BIAS: f32 = 0.05;
pub(crate) const SILK_PE_MIN_COMPLEX: usize = 0;
pub(crate) const SCRATCH_SIZE: usize = 22;

pub(crate) const LAG_RANGE_STAGE3: [[[i8; 2]; 4]; 3] = [
    [[-5, 8], [-1, 6], [-1, 6], [-4, 10]],
    [[-6, 10], [-2, 6], [-1, 6], [-5, 10]],
    [[-9, 12], [-3, 7], [-2, 7], [-7, 13]],
];
pub(crate) const LAG_RANGE_STAGE3_10MS: [[i8; 2]; 2] = [[-3, 7], [-2, 7]];
pub(crate) const NB_CBK_SEARCHS_STAGE3: [usize; 3] = [16, 24, 34];

/// `silk_resampler_down2`.
pub(crate) fn resampler_down2(s: &mut [i32; 2], out: &mut [i16], inp: &[i16], in_len: usize) {
    const D0: i32 = 9872;
    const D1: i32 = 39809 - 65536;
    for k in 0..in_len >> 1 {
        let in32 = (inp[2 * k] as i32) << 10;
        let y = in32.wrapping_sub(s[0]);
        let x = smlawb(y, y, D1);
        let mut out32 = s[0].wrapping_add(x);
        s[0] = in32.wrapping_add(x);
        let in32 = (inp[2 * k + 1] as i32) << 10;
        let y = in32.wrapping_sub(s[1]);
        let x = smulwb(y, D0);
        out32 = out32.wrapping_add(s[1]).wrapping_add(x);
        s[1] = in32.wrapping_add(x);
        out[k] = sat16(rshift_round(out32, 11)) as i16;
    }
}

/// `silk_resampler_down2_3` (state: 4 FIR + 2 AR2 values).
pub(crate) fn resampler_down2_3(s: &mut [i32; 6], out: &mut [i16], mut inp: &[i16]) {
    const ORDER_FIR: usize = 4;
    const BATCH: usize = 480;
    const C: [i32; 6] = [-2797, -6507, 4697, 10739, 1567, 8276];
    let mut buf = [0i32; BATCH + ORDER_FIR];
    buf[..ORDER_FIR].copy_from_slice(&s[..ORDER_FIR]);
    let mut o = 0;
    let mut n_in;
    loop {
        n_in = inp.len().min(BATCH);
        // silk_resampler_private_AR2 on S[ORDER_FIR..]
        for k in 0..n_in {
            let out32 = s[ORDER_FIR].wrapping_add((inp[k] as i32) << 8);
            buf[ORDER_FIR + k] = out32;
            let v = out32 << 2;
            s[ORDER_FIR] = smlawb(s[ORDER_FIR + 1], v, C[0]);
            s[ORDER_FIR + 1] = smulwb(v, C[1]);
        }
        let mut p = 0;
        let mut counter = n_in as i32;
        while counter > 2 {
            let b = &buf[p..];
            let mut r = smulwb(b[0], C[2]);
            r = smlawb(r, b[1], C[3]);
            r = smlawb(r, b[2], C[5]);
            r = smlawb(r, b[3], C[4]);
            out[o] = sat16(rshift_round(r, 6)) as i16;
            let mut r = smulwb(b[1], C[4]);
            r = smlawb(r, b[2], C[5]);
            r = smlawb(r, b[3], C[3]);
            r = smlawb(r, b[4], C[2]);
            out[o + 1] = sat16(rshift_round(r, 6)) as i16;
            o += 2;
            p += 3;
            counter -= 3;
        }
        inp = &inp[n_in..];
        if !inp.is_empty() {
            buf.copy_within(n_in..n_in + ORDER_FIR, 0);
        } else {
            break;
        }
    }
    s[..ORDER_FIR].copy_from_slice(&buf[n_in..n_in + ORDER_FIR]);
}

/// Result of `silk_pitch_analysis_core_FLP`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct PitchOut {
    pub voiced: bool,
    pub pitch: [i32; PE_MAX_NB_SUBFR],
    pub lag_index: i16,
    pub contour_index: i8,
}

/// `silk_pitch_analysis_core_FLP`. `frame` is
/// `(PE_LTP_MEM_LENGTH_MS + nb_subfr * 5) * fs_khz` samples; `ltp_corr` is
/// read (previous value) and updated. Returns `voiced = false` when unvoiced.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pitch_analysis_core(
    frame: &[f32],
    ltp_corr: &mut f32,
    prev_lag: i32,
    search_thres1: f32,
    search_thres2: f32,
    fs_khz: usize,
    complexity: usize,
    nb_subfr: usize,
) -> PitchOut {
    if crate::arch::stock_x86::silk_fused() {
        pitch_analysis_core_f::<true>(
            frame,
            ltp_corr,
            prev_lag,
            search_thres1,
            search_thres2,
            fs_khz,
            complexity,
            nb_subfr,
        )
    } else {
        pitch_analysis_core_f::<false>(
            frame,
            ltp_corr,
            prev_lag,
            search_thres1,
            search_thres2,
            fs_khz,
            complexity,
            nb_subfr,
        )
    }
}

/// `pitch_analysis_core` with stock arm64 mode (`F`) chosen once per call, so exact mode runs the plain loops.
#[allow(clippy::too_many_arguments)]
fn pitch_analysis_core_f<const F: bool>(
    frame: &[f32],
    ltp_corr: &mut f32,
    prev_lag: i32,
    search_thres1: f32,
    search_thres2: f32,
    fs_khz: usize,
    complexity: usize,
    nb_subfr: usize,
) -> PitchOut {
    let frame_length = (PE_LTP_MEM_LENGTH_MS + nb_subfr * PE_SUBFR_LENGTH_MS) * fs_khz;
    let frame_length_4khz = (PE_LTP_MEM_LENGTH_MS + nb_subfr * PE_SUBFR_LENGTH_MS) * 4;
    let frame_length_8khz = (PE_LTP_MEM_LENGTH_MS + nb_subfr * PE_SUBFR_LENGTH_MS) * 8;
    let sf_length = PE_SUBFR_LENGTH_MS * fs_khz;
    let sf_length_4khz = PE_SUBFR_LENGTH_MS * 4;
    let sf_length_8khz = PE_SUBFR_LENGTH_MS * 8;
    let min_lag = PE_MIN_LAG_MS * fs_khz;
    let min_lag_4khz = PE_MIN_LAG_MS * 4;
    let min_lag_8khz = PE_MIN_LAG_MS * 8;
    let max_lag = PE_MAX_LAG_MS * fs_khz - 1;
    let max_lag_4khz = PE_MAX_LAG_MS * 4;
    let max_lag_8khz = PE_MAX_LAG_MS * 8 - 1;
    let unvoiced = |ltp_corr: &mut f32| {
        *ltp_corr = 0.0;
        PitchOut::default()
    };

    // Downsample to 8 and 4 kHz
    let mut frame_8_fix = [0i16; PE_MAX_FRAME_LENGTH_MS * 8];
    let mut frame_8khz = [0f32; PE_MAX_FRAME_LENGTH_MS * 8];
    if fs_khz == 16 {
        let mut f16 = [0i16; 16 * PE_MAX_FRAME_LENGTH_MS];
        flp::float2short(&mut f16[..frame_length], &frame[..frame_length]);
        let mut st = [0i32; 2];
        resampler_down2(&mut st, &mut frame_8_fix, &f16, frame_length);
        for (d, &s) in frame_8khz.iter_mut().zip(&frame_8_fix[..frame_length_8khz]) {
            *d = s as f32;
        }
    } else if fs_khz == 12 {
        let mut f12 = [0i16; 12 * PE_MAX_FRAME_LENGTH_MS];
        flp::float2short(&mut f12[..frame_length], &frame[..frame_length]);
        let mut st = [0i32; 6];
        resampler_down2_3(&mut st, &mut frame_8_fix, &f12[..frame_length]);
        for (d, &s) in frame_8khz.iter_mut().zip(&frame_8_fix[..frame_length_8khz]) {
            *d = s as f32;
        }
    } else {
        flp::float2short(&mut frame_8_fix[..frame_length_8khz], &frame[..frame_length_8khz]);
    }
    let mut frame_4_fix = [0i16; PE_MAX_FRAME_LENGTH_MS * 4];
    let mut st = [0i32; 2];
    resampler_down2(&mut st, &mut frame_4_fix, &frame_8_fix, frame_length_8khz);
    let mut frame_4khz = [0f32; PE_MAX_FRAME_LENGTH_MS * 4];
    for (d, &s) in frame_4khz.iter_mut().zip(&frame_4_fix[..frame_length_4khz]) {
        *d = s as f32;
    }
    // Low-pass by adding the previous sample (silk_ADD_SAT16 on whole floats)
    for i in (1..frame_length_4khz).rev() {
        let v = (frame_4khz[i] + frame_4khz[i - 1]).clamp(-32768.0, 32767.0);
        frame_4khz[i] = (v as i16) as f32;
    }

    // First stage, 4 kHz
    let mut c = [[0f32; (PE_MAX_LAG >> 1) + 5]; PE_MAX_NB_SUBFR];
    let mut xcorr = [0f32; PE_MAX_LAG_MS * 4 - PE_MIN_LAG_MS * 4 + 1];
    let mut tp = sf_length_4khz << 2;
    for _ in 0..nb_subfr >> 1 {
        let target = &frame_4khz[tp..];
        crate::celt::pitch::pitch_xcorr(
            target,
            &frame_4khz[tp - max_lag_4khz..],
            &mut xcorr,
            sf_length_8khz,
            max_lag_4khz - min_lag_4khz + 1,
        );
        let mut bp = tp - min_lag_4khz;
        let cross = xcorr[max_lag_4khz - min_lag_4khz] as f64;
        let mut normalizer = flp::energy(target, sf_length_8khz)
            + flp::energy(&frame_4khz[bp..], sf_length_8khz)
            + (sf_length_8khz as f32 * 4000.0f32) as f64;
        c[0][min_lag_4khz] += (2.0 * cross / normalizer) as f32;
        for d in min_lag_4khz + 1..=max_lag_4khz {
            bp -= 1;
            let cross = xcorr[max_lag_4khz - d] as f64;
            let b0 = frame_4khz[bp] as f64;
            let bl = frame_4khz[bp + sf_length_8khz] as f64;
            normalizer += super::flp::madd64(b0, b0, -(bl * bl), F);
            c[0][d] += (2.0 * cross / normalizer) as f32;
        }
        tp += sf_length_8khz;
    }
    // Bias towards shorter lags: C -= C * i / 4096
    for i in (min_lag_4khz..=max_lag_4khz).rev() {
        c[0][i] -= c[0][i] * i as f32 / 4096.0f32;
    }
    let mut length_d_srch = 4 + 2 * complexity;
    let mut d_srch = [0i32; PE_D_SRCH_LENGTH];
    flp::insertion_sort_decreasing(
        &mut c[0][min_lag_4khz..],
        &mut d_srch,
        max_lag_4khz - min_lag_4khz + 1,
        length_d_srch,
    );
    let cmax = c[0][min_lag_4khz];
    if cmax < 0.2f32 {
        return unvoiced(ltp_corr);
    }
    let threshold = search_thres1 * cmax;
    for i in 0..length_d_srch {
        if c[0][min_lag_4khz + i] > threshold {
            d_srch[i] = (d_srch[i] + min_lag_4khz as i32) << 1;
        } else {
            length_d_srch = i;
            break;
        }
    }
    let mut d_comp = [0i16; (PE_MAX_LAG >> 1) + 5];
    for i in min_lag_8khz - 5..max_lag_8khz + 5 {
        d_comp[i] = 0;
    }
    for &d in &d_srch[..length_d_srch] {
        d_comp[d as usize] = 1;
    }
    for i in (min_lag_8khz..=max_lag_8khz + 3).rev() {
        d_comp[i] += d_comp[i - 1] + d_comp[i - 2];
    }
    length_d_srch = 0;
    for i in min_lag_8khz..max_lag_8khz + 1 {
        if d_comp[i + 1] > 0 {
            d_srch[length_d_srch] = i as i32;
            length_d_srch += 1;
        }
    }
    for i in (min_lag_8khz..=max_lag_8khz + 3).rev() {
        d_comp[i] += d_comp[i - 1] + d_comp[i - 2] + d_comp[i - 3];
    }
    let mut length_d_comp = 0;
    for i in min_lag_8khz..max_lag_8khz + 4 {
        if d_comp[i] > 0 {
            d_comp[length_d_comp] = (i - 2) as i16;
            length_d_comp += 1;
        }
    }

    // Second stage, 8 kHz
    let mut c = [[0f32; (PE_MAX_LAG >> 1) + 5]; PE_MAX_NB_SUBFR];
    let src8: &[f32] = if fs_khz == 8 { frame } else { &frame_8khz };
    let mut tp = PE_LTP_MEM_LENGTH_MS * 8;
    for ck in c.iter_mut().take(nb_subfr) {
        let target = &src8[tp..];
        let energy_tmp = flp::energy(target, sf_length_8khz) + 1.0;
        for &dc in &d_comp[..length_d_comp] {
            let d = dc as usize;
            let basis = &src8[tp - d..];
            let cross = flp::inner_product(basis, target, sf_length_8khz);
            ck[d] = if cross > 0.0 {
                let energy = flp::energy(basis, sf_length_8khz);
                (2.0 * cross / (energy + energy_tmp)) as f32
            } else {
                0.0
            };
        }
        tp += sf_length_8khz;
    }

    let mut ccmax = 0.0f32;
    let mut ccmax_b = -1000.0f32;
    let mut cbimax = 0usize;
    let mut lag: i32 = -1;
    let mut prev_lag = prev_lag;
    let prev_lag_log2 = if prev_lag > 0 {
        if fs_khz == 12 {
            prev_lag = (prev_lag << 1) / 3;
        } else if fs_khz == 16 {
            prev_lag >>= 1;
        }
        flp::log2(prev_lag as f32 as f64)
    } else {
        0.0
    };
    let (cbk_size, lag_cb, nb_cbk_search): (usize, &[i8], usize) = if nb_subfr == PE_MAX_NB_SUBFR {
        (
            PE_NB_CBKS_STAGE2_EXT,
            &CB_LAGS_STAGE2,
            if fs_khz == 8 && complexity > SILK_PE_MIN_COMPLEX { PE_NB_CBKS_STAGE2_EXT } else { PE_NB_CBKS_STAGE2 },
        )
    } else {
        (PE_NB_CBKS_STAGE2_10MS, &CB_LAGS_STAGE2_10MS, PE_NB_CBKS_STAGE2_10MS)
    };
    let mut cc = [0f32; PE_NB_CBKS_STAGE2_EXT];
    for &d in &d_srch[..length_d_srch] {
        for (j, ccj) in cc.iter_mut().enumerate().take(nb_cbk_search) {
            *ccj = 0.0;
            for (i, ci) in c.iter().enumerate().take(nb_subfr) {
                *ccj += ci[(d + lag_cb[i * cbk_size + j] as i32) as usize];
            }
        }
        let mut ccmax_new = -1000.0f32;
        let mut cbimax_new = 0;
        for (i, &v) in cc.iter().enumerate().take(nb_cbk_search) {
            if v > ccmax_new {
                ccmax_new = v;
                cbimax_new = i;
            }
        }
        let lag_log2 = flp::log2(d as f32 as f64);
        let mut ccmax_new_b = crate::arch::mathops::madd(-(PE_SHORTLAG_BIAS * nb_subfr as f32), lag_log2, ccmax_new, F);
        if prev_lag > 0 {
            let mut dl = lag_log2 - prev_lag_log2;
            dl *= dl;
            ccmax_new_b -= PE_PREVLAG_BIAS * nb_subfr as f32 * *ltp_corr * dl / (dl + 0.5f32);
        }
        if ccmax_new_b > ccmax_b && ccmax_new > nb_subfr as f32 * search_thres2 {
            ccmax_b = ccmax_new_b;
            ccmax = ccmax_new;
            lag = d;
            cbimax = cbimax_new;
        }
    }
    if lag == -1 {
        return unvoiced(ltp_corr);
    }
    *ltp_corr = ccmax / nb_subfr as f32;

    let mut out = PitchOut { voiced: true, ..Default::default() };
    if fs_khz > 8 {
        // Third stage at the full rate, around the 8 kHz lag
        let mut lag = if fs_khz == 12 { rshift_round(lag * 3, 1) } else { lag << 1 };
        lag = lag.clamp(min_lag as i32, max_lag as i32);
        let start_lag = (lag - 2).max(min_lag as i32) as usize;
        let end_lag = (lag + 2).min(max_lag as i32) as usize;
        let mut lag_new = lag as usize;
        let mut cbimax = 0usize;
        let mut ccmax = -1000.0f32;
        let (nb_cbk_search, cbk_size, lag_cb, lag_range): (usize, usize, &[i8], &[[i8; 2]]) = if nb_subfr
            == PE_MAX_NB_SUBFR
        {
            (NB_CBK_SEARCHS_STAGE3[complexity], PE_NB_CBKS_STAGE3_MAX, &CB_LAGS_STAGE3, &LAG_RANGE_STAGE3[complexity])
        } else {
            (PE_NB_CBKS_STAGE3_10MS, PE_NB_CBKS_STAGE3_10MS, &CB_LAGS_STAGE3_10MS, &LAG_RANGE_STAGE3_10MS)
        };
        let mut cross_st3 = [[[0f32; PE_NB_STAGE3_LAGS]; PE_NB_CBKS_STAGE3_MAX]; PE_MAX_NB_SUBFR];
        let mut energies_st3 = [[[0f32; PE_NB_STAGE3_LAGS]; PE_NB_CBKS_STAGE3_MAX]; PE_MAX_NB_SUBFR];
        // silk_P_Ana_calc_corr_st3 and silk_P_Ana_calc_energy_st3
        let mut tp = sf_length << 2;
        for k in 0..nb_subfr {
            let (lo, hi) = (lag_range[k][0] as i32, lag_range[k][1] as i32);
            let mut xc = [0f32; SCRATCH_SIZE];
            let ystart = tp - start_lag - hi as usize;
            crate::celt::pitch::pitch_xcorr(&frame[tp..], &frame[ystart..], &mut xc, sf_length, (hi - lo + 1) as usize);
            let mut scratch = [0f32; SCRATCH_SIZE];
            for (n, j) in (lo..=hi).enumerate() {
                scratch[n] = xc[(hi - j) as usize];
            }
            // energies
            let bp = (tp as i32 - (start_lag as i32 + lo)) as usize;
            let mut energy = flp::energy(&frame[bp..], sf_length) + 1e-3;
            let mut escr = [0f32; SCRATCH_SIZE];
            let fma = F;
            escr[0] = energy as f32;
            for i in 1..(hi - lo + 1) as usize {
                let a = frame[bp + sf_length - i] as f64;
                energy = super::flp::madd64(-a, a, energy, fma);
                let b = frame[bp - i] as f64;
                energy = super::flp::madd64(b, b, energy, fma);
                escr[i] = energy as f32;
            }
            for i in 0..nb_cbk_search {
                let idx = (lag_cb[k * cbk_size + i] as i32 - lo) as usize;
                cross_st3[k][i].copy_from_slice(&scratch[idx..idx + PE_NB_STAGE3_LAGS]);
                energies_st3[k][i].copy_from_slice(&escr[idx..idx + PE_NB_STAGE3_LAGS]);
            }
            tp += sf_length;
        }
        let contour_bias = PE_FLATCONTOUR_BIAS / lag as f32;
        let tp = PE_LTP_MEM_LENGTH_MS * fs_khz;
        let energy_tmp = flp::energy(&frame[tp..], nb_subfr * sf_length) + 1.0;
        for (lag_counter, d) in (start_lag..=end_lag).enumerate() {
            for j in 0..nb_cbk_search {
                let mut cross = 0.0f64;
                let mut energy = energy_tmp;
                for k in 0..nb_subfr {
                    cross += cross_st3[k][j][lag_counter] as f64;
                    energy += energies_st3[k][j][lag_counter] as f64;
                }
                let ccmax_new = if cross > 0.0 {
                    let v = (2.0 * cross / energy) as f32;
                    v * crate::arch::mathops::madd(-contour_bias, j as f32, 1.0f32, F)
                } else {
                    0.0
                };
                if ccmax_new > ccmax && d as i32 + CB_LAGS_STAGE3[j] as i32 <= max_lag as i32 {
                    ccmax = ccmax_new;
                    lag_new = d;
                    cbimax = j;
                }
            }
        }
        for k in 0..nb_subfr {
            out.pitch[k] = (lag_new as i32 + lag_cb[k * cbk_size + cbimax] as i32)
                .clamp(min_lag as i32, (PE_MAX_LAG_MS * fs_khz) as i32);
        }
        out.lag_index = (lag_new - min_lag) as i16;
        out.contour_index = cbimax as i8;
    } else {
        for k in 0..nb_subfr {
            out.pitch[k] =
                (lag + lag_cb[k * cbk_size + cbimax] as i32).clamp(min_lag_8khz as i32, (PE_MAX_LAG_MS * 8) as i32);
        }
        out.lag_index = (lag - min_lag_8khz as i32) as i16;
        out.contour_index = cbimax as i8;
    }
    out
}

/// `silk_find_pitch_lags_FLP`: whitening LPC of the pitch window, LPC
/// residual `res` of the whole buffer (`ltp_mem + frame + la_pitch` samples
/// starting `ltp_mem_length` before `x[x_off]`), and the pitch search.
pub(crate) fn find_pitch_lags(
    st: &mut super::state::EncState,
    ctrl: &mut super::state::EncCtrl,
    res: &mut [f32],
    x: &[f32],
    x_off: usize,
) {
    use super::flp;
    const MAX_ORDER: usize = 16;
    let buf_len = st.la_pitch + st.frame_length + st.ltp_mem_length;
    let xb = x_off - st.ltp_mem_length;
    let win = st.pitch_lpc_win_length;
    let la = st.la_pitch;
    let order = st.pitch_estimation_lpc_order;
    let mut wsig = [0f32; 384];
    let mut xp = xb + buf_len - win;
    flp::apply_sine_window(&mut wsig[..la], &x[xp..], 1, la);
    xp += la;
    let mid = win - (la << 1);
    wsig[la..la + mid].copy_from_slice(&x[xp..xp + mid]);
    xp += mid;
    flp::apply_sine_window(&mut wsig[la + mid..], &x[xp..], 2, la);
    let mut ac = [0f32; MAX_ORDER + 1];
    flp::autocorrelation(&mut ac, &wsig, win, order + 1);
    let fma = crate::arch::stock_x86::silk_fused(); // stock arm64: clang fuses these `a + b*c`
    ac[0] += crate::arch::mathops::madd(ac[0], 1e-3f32, 1.0, fma);
    let mut refl = [0f32; MAX_ORDER];
    let res_nrg = flp::schur(&mut refl, &ac, order);
    ctrl.pred_gain = ac[0] / if (res_nrg as f64) > 1.0 { res_nrg } else { 1.0f32 };
    let mut a = [0f32; MAX_ORDER];
    flp::k2a(&mut a, &refl, order);
    flp::bwexpander(&mut a, order, 0.99f32);
    flp::lpc_analysis_filter(res, &a, &x[xb..], buf_len, order);
    if st.indices.signal_type != 0 && !st.first_frame_after_reset {
        let mut thr = 0.6f32;
        let mad = |a: f32, b: f32, c: f32| crate::arch::mathops::madd(a, b, c, fma);
        thr = mad(-0.004f32, order as f32, thr);
        thr = mad(-0.1f32 * st.speech_activity_q8 as f32, 1.0f32 / 256.0, thr);
        thr = mad(-0.15f32, (st.prev_signal_type >> 1) as f32, thr);
        thr = mad(-0.1f32 * st.input_tilt_q15 as f32, 1.0f32 / 32768.0, thr);
        let o = pitch_analysis_core(
            &res[..buf_len],
            &mut st.ltp_corr,
            st.prev_lag,
            st.pitch_estimation_threshold_q16 as f32 / 65536.0f32,
            thr,
            st.fs_khz,
            st.pitch_estimation_complexity,
            st.nb_subfr,
        );
        ctrl.pitch_l = o.pitch;
        st.indices.lag_index = o.lag_index;
        st.indices.contour_index = o.contour_index;
        st.indices.signal_type = if o.voiced { 2 } else { 1 };
    } else {
        ctrl.pitch_l = [0; 4];
        st.indices.lag_index = 0;
        st.indices.contour_index = 0;
        st.ltp_corr = 0.0;
    }
}
