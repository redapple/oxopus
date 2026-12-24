//! `silk/fixed/pitch_analysis_core_FIX.c` and `silk/fixed/find_pitch_lags_FIX.c`: the pitch
//! search of the fixed-point build (Q13 normalised correlations, integer biases).

use super::sigproc::{apply_sine_window, autocorr, inner_prod_aligned, k2a, pitch_xcorr, schur};
use super::EncCtrlFix;
use crate::silk::decoder::lpc_analysis_filter;
use crate::silk::enc::pitch::{
    resampler_down2, resampler_down2_3, PitchOut, LAG_RANGE_STAGE3, LAG_RANGE_STAGE3_10MS, NB_CBK_SEARCHS_STAGE3,
    PE_D_SRCH_LENGTH, PE_LTP_MEM_LENGTH_MS, PE_MAX_FRAME_LENGTH_MS, PE_MAX_LAG_MS, PE_MAX_NB_SUBFR, PE_MIN_LAG_MS,
    PE_NB_CBKS_STAGE2, PE_NB_CBKS_STAGE2_10MS, PE_NB_CBKS_STAGE2_EXT, PE_NB_CBKS_STAGE3_10MS, PE_NB_CBKS_STAGE3_MAX,
    PE_NB_STAGE3_LAGS, PE_SUBFR_LENGTH_MS, SCRATCH_SIZE,
};
use crate::silk::enc::sigproc::{lin2log, smlabb};
use crate::silk::enc::state::EncState;
use crate::silk::enc::stereo::sum_sqr_shift;
use crate::silk::fixed::{clz32, div32_varq, sat16, smlawb, smulbb, smulwb};
use crate::silk::nlsf::bwexpander;
use crate::silk::tables::{CB_LAGS_STAGE2, CB_LAGS_STAGE2_10MS, CB_LAGS_STAGE3, CB_LAGS_STAGE3_10MS};

const SF_LENGTH_4KHZ: usize = PE_SUBFR_LENGTH_MS * 4;
const SF_LENGTH_8KHZ: usize = PE_SUBFR_LENGTH_MS * 8;
const MIN_LAG_4KHZ: usize = PE_MIN_LAG_MS * 4;
const MIN_LAG_8KHZ: usize = PE_MIN_LAG_MS * 8;
const MAX_LAG_4KHZ: usize = PE_MAX_LAG_MS * 4;
const MAX_LAG_8KHZ: usize = PE_MAX_LAG_MS * 8 - 1;
const CSTRIDE_4KHZ: usize = MAX_LAG_4KHZ + 1 - MIN_LAG_4KHZ;
const CSTRIDE_8KHZ: usize = MAX_LAG_8KHZ + 3 - (MIN_LAG_8KHZ - 2);
const D_COMP_MIN: usize = MIN_LAG_8KHZ - 3;
const D_COMP_MAX: usize = MAX_LAG_8KHZ + 4;
const D_COMP_STRIDE: usize = D_COMP_MAX - D_COMP_MIN;
/// `SILK_FIX_CONST( PE_SHORTLAG_BIAS, 13 )`, `PE_PREVLAG_BIAS`, `PE_FLATCONTOUR_BIAS` (Q15).
const SHORTLAG_BIAS_Q13: i32 = 1638;
const PREVLAG_BIAS_Q13: i32 = 1638;
const FLATCONTOUR_BIAS_Q15: i32 = 1638;

/// `silk_insertion_sort_decreasing_int16`: the `k` largest of `a[..l]` first, with their
/// original positions in `idx`.
fn insertion_sort_decreasing_int16(a: &mut [i16], idx: &mut [i32], l: usize, k: usize) {
    for (i, v) in idx[..k].iter_mut().enumerate() {
        *v = i as i32;
    }
    for i in 1..k {
        let value = a[i];
        let mut j = i as isize - 1;
        while j >= 0 && value > a[j as usize] {
            a[j as usize + 1] = a[j as usize];
            idx[j as usize + 1] = idx[j as usize];
            j -= 1;
        }
        a[(j + 1) as usize] = value;
        idx[(j + 1) as usize] = i as i32;
    }
    for i in k..l {
        let value = a[i];
        if value > a[k - 1] {
            let mut j = k as isize - 2;
            while j >= 0 && value > a[j as usize] {
                a[j as usize + 1] = a[j as usize];
                idx[j as usize + 1] = idx[j as usize];
                j -= 1;
            }
            a[(j + 1) as usize] = value;
            idx[(j + 1) as usize] = i as i32;
        }
    }
}

/// `silk_pitch_analysis_core` (fixed). `frame_unscaled` is
/// `(PE_LTP_MEM_LENGTH_MS + nb_subfr * 5) * fs_khz` samples; `ltp_corr_q15` is the previous
/// frame's normalised correlation on input. Returns the lags and indices, `voiced: false`
/// for unvoiced (then `ltp_corr_q15` is 0).
#[allow(clippy::too_many_arguments)]
pub(crate) fn pitch_analysis_core(
    frame_unscaled: &[i16],
    ltp_corr_q15: &mut i32,
    prev_lag: i32,
    search_thres1_q16: i32,
    search_thres2_q13: i32,
    fs_khz: usize,
    complexity: usize,
    nb_subfr: usize,
) -> PitchOut {
    let frame_length = (PE_LTP_MEM_LENGTH_MS + nb_subfr * PE_SUBFR_LENGTH_MS) * fs_khz;
    let frame_length_4khz = (PE_LTP_MEM_LENGTH_MS + nb_subfr * PE_SUBFR_LENGTH_MS) * 4;
    let frame_length_8khz = (PE_LTP_MEM_LENGTH_MS + nb_subfr * PE_SUBFR_LENGTH_MS) * 8;
    let sf_length = PE_SUBFR_LENGTH_MS * fs_khz;
    let min_lag = PE_MIN_LAG_MS * fs_khz;
    let max_lag = PE_MAX_LAG_MS * fs_khz - 1;
    let unvoiced = |ltp_corr_q15: &mut i32| {
        *ltp_corr_q15 = 0;
        PitchOut::default()
    };

    // scale the signal down for headroom
    let (energy, shift0) = sum_sqr_shift(&frame_unscaled[..frame_length]);
    let mut shift = shift0 + 3 - clz32(energy);
    let mut frame_scaled = [0i16; PE_MAX_FRAME_LENGTH_MS * 16];
    let frame: &[i16] = if shift > 0 {
        shift = (shift + 1) >> 1;
        for (d, &s) in frame_scaled.iter_mut().zip(&frame_unscaled[..frame_length]) {
            *d = s >> shift;
        }
        &frame_scaled[..frame_length]
    } else {
        &frame_unscaled[..frame_length]
    };

    // resample to 8 and 4 kHz
    let mut frame_8khz_buf = [0i16; PE_MAX_FRAME_LENGTH_MS * 8];
    let frame_8khz: &[i16] = if fs_khz == 16 {
        let mut st = [0i32; 2];
        resampler_down2(&mut st, &mut frame_8khz_buf, frame, frame_length);
        &frame_8khz_buf[..frame_length_8khz]
    } else if fs_khz == 12 {
        let mut st = [0i32; 6];
        resampler_down2_3(&mut st, &mut frame_8khz_buf, frame);
        &frame_8khz_buf[..frame_length_8khz]
    } else {
        &frame[..frame_length_8khz]
    };
    let mut frame_4khz = [0i16; PE_MAX_FRAME_LENGTH_MS * 4];
    let mut st = [0i32; 2];
    resampler_down2(&mut st, &mut frame_4khz, frame_8khz, frame_length_8khz);
    // low-pass by adding the previous sample
    for i in (1..frame_length_4khz).rev() {
        frame_4khz[i] = sat16(frame_4khz[i] as i32 + frame_4khz[i - 1] as i32) as i16;
    }

    // first stage, 4 kHz
    let mut c = [0i16; PE_MAX_NB_SUBFR * CSTRIDE_8KHZ];
    let mut xcorr32 = [0i32; MAX_LAG_4KHZ - MIN_LAG_4KHZ + 1];
    let mut tp = SF_LENGTH_4KHZ << 2;
    for k in 0..nb_subfr >> 1 {
        let target = &frame_4khz[tp..tp + SF_LENGTH_8KHZ];
        let mut bp = tp - MIN_LAG_4KHZ;
        pitch_xcorr(target, &frame_4khz[tp - MAX_LAG_4KHZ..], &mut xcorr32, SF_LENGTH_8KHZ, MAX_LAG_4KHZ - MIN_LAG_4KHZ + 1);
        let cross_corr = xcorr32[MAX_LAG_4KHZ - MIN_LAG_4KHZ];
        let mut normalizer = inner_prod_aligned(target, target, SF_LENGTH_8KHZ);
        normalizer = normalizer.wrapping_add(inner_prod_aligned(&frame_4khz[bp..], &frame_4khz[bp..], SF_LENGTH_8KHZ));
        normalizer = normalizer.wrapping_add(smulbb(SF_LENGTH_8KHZ as i32, 4000));
        let row = &mut c[k * CSTRIDE_4KHZ..(k + 1) * CSTRIDE_4KHZ];
        row[0] = div32_varq(cross_corr, normalizer, 13 + 1) as i16;
        for d in MIN_LAG_4KHZ + 1..=MAX_LAG_4KHZ {
            bp -= 1;
            let cross_corr = xcorr32[MAX_LAG_4KHZ - d];
            let b0 = frame_4khz[bp] as i32;
            let bl = frame_4khz[bp + SF_LENGTH_8KHZ] as i32;
            normalizer = normalizer.wrapping_add(smulbb(b0, b0).wrapping_sub(smulbb(bl, bl)));
            row[d - MIN_LAG_4KHZ] = div32_varq(cross_corr, normalizer, 13 + 1) as i16;
        }
        tp += SF_LENGTH_8KHZ;
    }
    // combine the two halves (20 ms) and bias towards shorter lags
    for i in (MIN_LAG_4KHZ..=MAX_LAG_4KHZ).rev() {
        let mut sum = if nb_subfr == PE_MAX_NB_SUBFR {
            c[i - MIN_LAG_4KHZ] as i32 + c[CSTRIDE_4KHZ + i - MIN_LAG_4KHZ] as i32
        } else {
            (c[i - MIN_LAG_4KHZ] as i32) << 1
        };
        sum = smlawb(sum, sum, -(i as i32) << 4);
        c[i - MIN_LAG_4KHZ] = sum as i16;
    }

    // sort, keep the strongest candidates
    let mut length_d_srch = 4 + 2 * complexity;
    let mut d_srch = [0i32; PE_D_SRCH_LENGTH];
    insertion_sort_decreasing_int16(&mut c, &mut d_srch, CSTRIDE_4KHZ, length_d_srch);
    let cmax = c[0] as i32;
    if cmax < 3277 {
        // SILK_FIX_CONST( 0.2, 14 )
        return unvoiced(ltp_corr_q15);
    }
    let threshold = smulwb(search_thres1_q16, cmax);
    for i in 0..length_d_srch {
        if c[i] as i32 > threshold {
            d_srch[i] = (d_srch[i] + MIN_LAG_4KHZ as i32) << 1;
        } else {
            length_d_srch = i;
            break;
        }
    }
    let mut d_comp = [0i16; D_COMP_STRIDE];
    for &d in &d_srch[..length_d_srch] {
        d_comp[d as usize - D_COMP_MIN] = 1;
    }
    // convolve with [1 1 1]
    for i in (MIN_LAG_8KHZ..D_COMP_MAX).rev() {
        d_comp[i - D_COMP_MIN] += d_comp[i - 1 - D_COMP_MIN] + d_comp[i - 2 - D_COMP_MIN];
    }
    length_d_srch = 0;
    for i in MIN_LAG_8KHZ..MAX_LAG_8KHZ + 1 {
        if d_comp[i + 1 - D_COMP_MIN] > 0 {
            d_srch[length_d_srch] = i as i32;
            length_d_srch += 1;
        }
    }
    // convolve with [1 1 1 1]
    for i in (MIN_LAG_8KHZ..D_COMP_MAX).rev() {
        d_comp[i - D_COMP_MIN] +=
            d_comp[i - 1 - D_COMP_MIN] + d_comp[i - 2 - D_COMP_MIN] + d_comp[i - 3 - D_COMP_MIN];
    }
    let mut length_d_comp = 0;
    for i in MIN_LAG_8KHZ..D_COMP_MAX {
        if d_comp[i - D_COMP_MIN] > 0 {
            d_comp[length_d_comp] = (i - 2) as i16;
            length_d_comp += 1;
        }
    }

    // second stage, 8 kHz, on the lags with high correlation
    c.fill(0);
    let mut tp = PE_LTP_MEM_LENGTH_MS * 8;
    for k in 0..nb_subfr {
        let target = &frame_8khz[tp..tp + SF_LENGTH_8KHZ];
        let energy_target = inner_prod_aligned(target, target, SF_LENGTH_8KHZ).wrapping_add(1);
        for &dc in &d_comp[..length_d_comp] {
            let d = dc as usize;
            let basis = &frame_8khz[tp - d..];
            let cross_corr = inner_prod_aligned(target, basis, SF_LENGTH_8KHZ);
            c[k * CSTRIDE_8KHZ + d - (MIN_LAG_8KHZ - 2)] = if cross_corr > 0 {
                let energy_basis = inner_prod_aligned(basis, basis, SF_LENGTH_8KHZ);
                div32_varq(cross_corr, energy_target.wrapping_add(energy_basis), 13 + 1) as i16
            } else {
                0
            };
        }
        tp += SF_LENGTH_8KHZ;
    }

    // search over lag range and contour codebook
    let mut ccmax = i32::MIN;
    let mut ccmax_b = i32::MIN;
    let mut cbimax = 0usize;
    let mut lag: i32 = -1;
    let mut prev_lag = prev_lag;
    let prev_lag_log2_q7 = if prev_lag > 0 {
        if fs_khz == 12 {
            prev_lag = (prev_lag << 1) / 3;
        } else if fs_khz == 16 {
            prev_lag >>= 1;
        }
        lin2log(prev_lag)
    } else {
        0
    };
    let (cbk_size, lag_cb, nb_cbk_search): (usize, &[i8], usize) = if nb_subfr == PE_MAX_NB_SUBFR {
        (
            PE_NB_CBKS_STAGE2_EXT,
            &CB_LAGS_STAGE2,
            if fs_khz == 8 && complexity > 0 { PE_NB_CBKS_STAGE2_EXT } else { PE_NB_CBKS_STAGE2 },
        )
    } else {
        (PE_NB_CBKS_STAGE2_10MS, &CB_LAGS_STAGE2_10MS, PE_NB_CBKS_STAGE2_10MS)
    };
    let mut cc = [0i32; PE_NB_CBKS_STAGE2_EXT];
    for &d in &d_srch[..length_d_srch] {
        for (j, ccj) in cc.iter_mut().enumerate().take(nb_cbk_search) {
            *ccj = 0;
            for i in 0..nb_subfr {
                let d_subfr = d + lag_cb[i * cbk_size + j] as i32;
                *ccj += c[i * CSTRIDE_8KHZ + (d_subfr - (MIN_LAG_8KHZ as i32 - 2)) as usize] as i32;
            }
        }
        let mut ccmax_new = i32::MIN;
        let mut cbimax_new = 0;
        for (i, &v) in cc.iter().enumerate().take(nb_cbk_search) {
            if v > ccmax_new {
                ccmax_new = v;
                cbimax_new = i;
            }
        }
        let lag_log2_q7 = lin2log(d);
        let mut ccmax_new_b = ccmax_new - (smulbb(nb_subfr as i32 * SHORTLAG_BIAS_Q13, lag_log2_q7) >> 7);
        if prev_lag > 0 {
            let mut dl = lag_log2_q7 - prev_lag_log2_q7;
            dl = smulbb(dl, dl) >> 7;
            let mut bias_q13 = smulbb(nb_subfr as i32 * PREVLAG_BIAS_Q13, *ltp_corr_q15) >> 15;
            bias_q13 = bias_q13.wrapping_mul(dl) / (dl + 64);
            ccmax_new_b -= bias_q13;
        }
        if ccmax_new_b > ccmax_b
            && ccmax_new > smulbb(nb_subfr as i32, search_thres2_q13)
            && CB_LAGS_STAGE2[cbimax_new] as i32 <= MIN_LAG_8KHZ as i32
        {
            ccmax_b = ccmax_new_b;
            ccmax = ccmax_new;
            lag = d;
            cbimax = cbimax_new;
        }
    }
    if lag == -1 {
        return unvoiced(ltp_corr_q15);
    }
    *ltp_corr_q15 = (ccmax / nb_subfr as i32) << 2;

    let mut out = PitchOut { voiced: true, ..Default::default() };
    if fs_khz > 8 {
        // third stage at the full rate, around the 8 kHz lag
        let mut lag = if fs_khz == 12 { smulbb(lag, 3) >> 1 } else { lag << 1 };
        lag = lag.clamp(min_lag as i32, max_lag as i32);
        let start_lag = (lag - 2).max(min_lag as i32) as usize;
        let end_lag = (lag + 2).min(max_lag as i32) as usize;
        let mut lag_new = lag as usize;
        let mut cbimax = 0usize;
        let mut ccmax = i32::MIN;
        let (nb_cbk_search, cbk_size, lag_cb, lag_range): (usize, usize, &[i8], &[[i8; 2]]) =
            if nb_subfr == PE_MAX_NB_SUBFR {
                (NB_CBK_SEARCHS_STAGE3[complexity], PE_NB_CBKS_STAGE3_MAX, &CB_LAGS_STAGE3, &LAG_RANGE_STAGE3[complexity])
            } else {
                (PE_NB_CBKS_STAGE3_10MS, PE_NB_CBKS_STAGE3_10MS, &CB_LAGS_STAGE3_10MS, &LAG_RANGE_STAGE3_10MS)
            };
        let mut cross_st3 = [[[0i32; PE_NB_STAGE3_LAGS]; PE_NB_CBKS_STAGE3_MAX]; PE_MAX_NB_SUBFR];
        let mut energies_st3 = [[[0i32; PE_NB_STAGE3_LAGS]; PE_NB_CBKS_STAGE3_MAX]; PE_MAX_NB_SUBFR];
        // silk_P_Ana_calc_corr_st3 and silk_P_Ana_calc_energy_st3
        let mut tp = sf_length << 2;
        for k in 0..nb_subfr {
            let (lo, hi) = (lag_range[k][0] as i32, lag_range[k][1] as i32);
            let n = (hi - lo + 1) as usize;
            let mut xc = [0i32; SCRATCH_SIZE];
            let ystart = tp - start_lag - hi as usize;
            pitch_xcorr(&frame[tp..], &frame[ystart..], &mut xc, sf_length, n);
            let mut scratch = [0i32; SCRATCH_SIZE];
            for (i, v) in scratch[..n].iter_mut().enumerate() {
                *v = xc[n - 1 - i];
            }
            let bp = (tp as i32 - (start_lag as i32 + lo)) as usize;
            let mut energy = inner_prod_aligned(&frame[bp..], &frame[bp..], sf_length);
            let mut escr = [0i32; SCRATCH_SIZE];
            escr[0] = energy;
            for i in 1..n {
                let a = frame[bp + sf_length - i] as i32;
                energy = energy.wrapping_sub(smulbb(a, a));
                let b = frame[bp - i] as i32;
                energy = energy.saturating_add(smulbb(b, b));
                escr[i] = energy;
            }
            for i in 0..nb_cbk_search {
                let idx = (lag_cb[k * cbk_size + i] as i32 - lo) as usize;
                cross_st3[k][i].copy_from_slice(&scratch[idx..idx + PE_NB_STAGE3_LAGS]);
                energies_st3[k][i].copy_from_slice(&escr[idx..idx + PE_NB_STAGE3_LAGS]);
            }
            tp += sf_length;
        }
        let contour_bias_q15 = FLATCONTOUR_BIAS_Q15 / lag;
        let tp = PE_LTP_MEM_LENGTH_MS * fs_khz;
        let target = &frame[tp..];
        let energy_target = inner_prod_aligned(target, target, nb_subfr * sf_length).wrapping_add(1);
        for (lag_counter, d) in (start_lag..=end_lag).enumerate() {
            for j in 0..nb_cbk_search {
                let mut cross_corr = 0i32;
                let mut energy = energy_target;
                for k in 0..nb_subfr {
                    cross_corr = cross_corr.wrapping_add(cross_st3[k][j][lag_counter]);
                    energy = energy.wrapping_add(energies_st3[k][j][lag_counter]);
                }
                let ccmax_new = if cross_corr > 0 {
                    let v = div32_varq(cross_corr, energy, 13 + 1);
                    let diff = i16::MAX as i32 - contour_bias_q15.wrapping_mul(j as i32);
                    smulwb(v, diff)
                } else {
                    0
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
                (lag + lag_cb[k * cbk_size + cbimax] as i32).clamp(MIN_LAG_8KHZ as i32, (PE_MAX_LAG_MS * 8) as i32);
        }
        out.lag_index = (lag - MIN_LAG_8KHZ as i32) as i16;
        out.contour_index = cbimax as i8;
    }
    out
}

/// `silk_find_pitch_lags_FIX`: whitening LPC of the pitch window, the LPC residual `res` of
/// the whole buffer `x` (`ltp_mem + frame + la_pitch` samples, `x_buf` from its start), and the
/// pitch search.
pub(crate) fn find_pitch_lags(st: &mut EncState, ctrl: &mut EncCtrlFix, res: &mut [i16], x: &[i16]) {
    const MAX_ORDER: usize = 16;
    let buf_len = st.la_pitch + st.frame_length + st.ltp_mem_length;
    let win = st.pitch_lpc_win_length;
    let la = st.la_pitch;
    let order = st.pitch_estimation_lpc_order;
    let mut wsig = [0i16; 384];
    let mut xp = buf_len - win;
    apply_sine_window(&mut wsig, &x[xp..], 1, la);
    xp += la;
    let mid = win - (la << 1);
    wsig[la..la + mid].copy_from_slice(&x[xp..xp + mid]);
    xp += mid;
    apply_sine_window(&mut wsig[la + mid..], &x[xp..], 2, la);
    let mut auto_corr = [0i32; MAX_ORDER + 1];
    autocorr(&mut auto_corr, &wsig[..win], order + 1);
    // white noise, as a fraction of the energy
    auto_corr[0] = smlawb(auto_corr[0], auto_corr[0], 66).wrapping_add(1);
    let mut rc_q15 = [0i16; MAX_ORDER];
    let res_nrg = schur(&mut rc_q15, &auto_corr, order);
    ctrl.pred_gain_q16 = div32_varq(auto_corr[0], res_nrg.max(1), 16);
    let mut a_q24 = [0i32; MAX_ORDER];
    k2a(&mut a_q24, &rc_q15, order);
    let mut a_q12 = [0i16; MAX_ORDER];
    for i in 0..order {
        a_q12[i] = sat16(a_q24[i] >> 12) as i16;
    }
    bwexpander(&mut a_q12, order, 64881);
    lpc_analysis_filter(res, x, &a_q12, buf_len, order);

    let f = st.fix.as_mut().expect("fixed-point state");
    if st.indices.signal_type != 0 && !st.first_frame_after_reset {
        let mut thrhld_q13 = 4915; // 0.6
        thrhld_q13 = smlabb(thrhld_q13, -32, order as i32);
        thrhld_q13 = smlawb(thrhld_q13, -209_714, st.speech_activity_q8);
        thrhld_q13 = smlabb(thrhld_q13, -1228, st.prev_signal_type as i32 >> 1);
        thrhld_q13 = smlawb(thrhld_q13, -1637, st.input_tilt_q15);
        thrhld_q13 = sat16(thrhld_q13);
        let o = pitch_analysis_core(
            &res[..buf_len],
            &mut f.ltp_corr_q15,
            st.prev_lag,
            st.pitch_estimation_threshold_q16,
            thrhld_q13,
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
        f.ltp_corr_q15 = 0;
    }
}
