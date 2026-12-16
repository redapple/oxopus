//! Opus-layer decisions of `opus_encoder.c` (float build, 48 kHz) that steer the
//! stream: stereo width, equivalent rate, voice estimate, automatic
//! channel count, mode (CELT vs SILK/hybrid) and bandwidth. Integer parts
//! mirror the C integer arithmetic exactly; float parts keep the C operation
//! order.

use crate::opus::encoder::Bandwidth;

/// `StereoWidthState`.
#[derive(Clone, Copy, Default)]
pub struct StereoWidth {
    xx: f32,
    xy: f32,
    yy: f32,
    smoothed_width: f32,
    max_follower: f32,
}

impl StereoWidth {
    /// `compute_stereo_width` for an interleaved stereo frame at 48 kHz.
    pub fn update(&mut self, pcm: &[f32], frame_size: usize) -> f32 {
        if crate::arch::stock_x86::arm_fma() {
            self.update_f::<true>(pcm, frame_size)
        } else {
            self.update_f::<false>(pcm, frame_size)
        }
    }

    /// `update` with stock arm64 mode (`F`) chosen once per call, so exact mode runs the plain loops.
    fn update_f<const F: bool>(&mut self, pcm: &[f32], frame_size: usize) -> f32 {
        let frame_rate = (48000 / frame_size) as i32;
        let short_alpha = 25.0f32 / frame_rate.max(50) as f32;
        let (mut xx, mut xy, mut yy) = (0.0f32, 0.0f32, 0.0f32);
        // stock arm64: clang fuses every `+= a*b` / `a*b + c` below (one C expression each)
        let fma = F;
        let mad = |a: f32, b: f32, c: f32| crate::arch::mathops::madd(a, b, c, fma);
        let mut i = 0;
        while i + 3 < frame_size {
            let p = &pcm[2 * i..2 * i + 8];
            let mut pxx = p[0] * p[0];
            let mut pxy = p[0] * p[1];
            let mut pyy = p[1] * p[1];
            for k in 1..4 {
                let (x, y) = (p[2 * k], p[2 * k + 1]);
                pxx = mad(x, x, pxx);
                pxy = mad(x, y, pxy);
                pyy = mad(y, y, pyy);
            }
            xx += pxx;
            xy += pxy;
            yy += pyy;
            i += 4;
        }
        if !(xx < 1e9f32) || xx.is_nan() || !(yy < 1e9f32) || yy.is_nan() {
            xx = 0.0;
            xy = 0.0;
            yy = 0.0;
        }
        self.xx = mad(short_alpha, xx - self.xx, self.xx);
        self.xy = mad(1.0f32 - short_alpha, self.xy, short_alpha * xy);
        self.yy = mad(short_alpha, yy - self.yy, self.yy);
        let max0 = |v: f32| if v > 0.0 { v } else { 0.0 };
        self.xx = max0(self.xx);
        self.xy = max0(self.xy);
        self.yy = max0(self.yy);
        let mx = if self.xx > self.yy { self.xx } else { self.yy };
        if mx > 8e-4f32 {
            let sqrt_xx = self.xx.sqrt();
            let sqrt_yy = self.yy.sqrt();
            let qrrt_xx = sqrt_xx.sqrt();
            let qrrt_yy = sqrt_yy.sqrt();
            let prod = sqrt_xx * sqrt_yy;
            self.xy = if self.xy < prod { self.xy } else { prod };
            let corr = self.xy / mad(sqrt_xx, sqrt_yy, 1e-15f32);
            let ldiff = 1.0f32 * (qrrt_xx - qrrt_yy).abs() / (1e-15f32 + qrrt_xx + qrrt_yy);
            let s = mad(-corr, corr, 1.0f32).sqrt();
            let width = (if 1.0f32 < s { 1.0f32 } else { s }) * ldiff;
            self.smoothed_width += (width - self.smoothed_width) / frame_rate as f32;
            let dec = self.max_follower - 0.02f32 / frame_rate as f32;
            self.max_follower = if dec > self.smoothed_width { dec } else { self.smoothed_width };
        }
        let v = 20.0f32 * self.max_follower;
        if 1.0f32 < v {
            1.0f32
        } else {
            v
        }
    }
}

/// What `compute_equiv_rate` knows about the mode: not decided yet, or CELT-only.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum EquivMode {
    Unknown,
    Celt,
    /// SILK-only or hybrid (they share the SILK complexity penalty)
    Silk,
}

/// `compute_equiv_rate` with no packet loss.
pub fn compute_equiv_rate(
    bitrate: i32,
    channels: i32,
    frame_rate: i32,
    vbr: bool,
    mode: EquivMode,
    complexity: i32,
) -> i32 {
    let mut equiv = bitrate;
    if frame_rate > 50 {
        equiv -= (40 * channels + 20) * (frame_rate - 50);
    }
    if !vbr {
        equiv -= equiv / 12;
    }
    equiv = equiv * (90 + complexity) / 100;
    if mode == EquivMode::Celt && complexity < 5 {
        equiv = equiv * 9 / 10;
    }
    // SILK complexity 0-1 uses the non-delayed-decision NSQ, which costs about 20%.
    if mode == EquivMode::Silk && complexity < 2 {
        equiv = equiv * 4 / 5;
    }
    equiv
}

const MONO_VOICE_BW: [i32; 8] = [9000, 700, 9000, 700, 13500, 1000, 14000, 2000];
const MONO_MUSIC_BW: [i32; 8] = [9000, 700, 9000, 700, 11000, 1000, 12000, 2000];
const STEREO_VOICE_BW: [i32; 8] = [9000, 700, 9000, 700, 13500, 1000, 14000, 2000];
const STEREO_MUSIC_BW: [i32; 8] = [9000, 700, 9000, 700, 11000, 1000, 12000, 2000];
const STEREO_VOICE_THRESHOLD: i32 = 19000;
const STEREO_MUSIC_THRESHOLD: i32 = 17000;
/// `mode_thresholds[mono/stereo][voice/music]`.
const MODE_THRESHOLDS: [[i32; 2]; 2] = [[64000, 10000], [44000, 10000]];

/// `voice_est` (Q7) for `OPUS_SIGNAL_AUTO` and `OPUS_APPLICATION_AUDIO`.
pub fn voice_estimate(voice_ratio: i32) -> i32 {
    if voice_ratio >= 0 {
        ((voice_ratio * 327) >> 8).min(115)
    } else {
        48
    }
}

/// Rate-dependent mono/stereo decision for a stereo input.
pub fn stream_channels(equiv_rate: i32, voice_est: i32, prev_stream_channels: usize) -> usize {
    let mut threshold =
        STEREO_MUSIC_THRESHOLD + ((voice_est * voice_est * (STEREO_VOICE_THRESHOLD - STEREO_MUSIC_THRESHOLD)) >> 14);
    if prev_stream_channels == 2 {
        threshold -= 1000;
    } else {
        threshold += 1000;
    }
    if equiv_rate > threshold {
        2
    } else {
        1
    }
}

/// True if libopus would code this frame as CELT-only rather than SILK/hybrid (before the
/// transition rules). `prev_celt`: `None` for the first frame, else whether the previous
/// frame's mode (`prev_mode`) was CELT.
pub fn mode_is_celt(
    equiv_rate: i32,
    voice_est: i32,
    stereo_width: f32,
    prev_celt: Option<bool>,
    max_data_bytes: i32,
    frame_size: i32,
) -> bool {
    let w = stereo_width;
    let fma = crate::arch::stock_x86::arm_fma();
    let mode_voice =
        crate::arch::mathops::madd(1.0f32 - w, MODE_THRESHOLDS[0][0] as f32, w * MODE_THRESHOLDS[1][0] as f32, fma)
            as i32;
    let mode_music =
        crate::arch::mathops::madd(1.0f32 - w, MODE_THRESHOLDS[1][1] as f32, w * MODE_THRESHOLDS[1][1] as f32, fma)
            as i32;
    let mut threshold = mode_music + ((voice_est * voice_est * (mode_voice - mode_music)) >> 14);
    match prev_celt {
        Some(true) => threshold -= 4000,
        Some(false) => threshold += 4000,
        None => {}
    }
    let mut celt = equiv_rate >= threshold;
    // below 6 kb/s (9 kb/s for frames shorter than 20 ms) of buffer: CELT
    let frame_rate = 48000 / frame_size;
    let bits = (if frame_rate > 50 { 9000 } else { 6000 }) * 6 / (6 * 48000 / frame_size);
    if max_data_bytes < bits / 8 {
        celt = true;
    }
    // frames shorter than 10 ms cannot use SILK
    if frame_size < 480 {
        celt = true;
    }
    celt
}

/// Detected bandwidth class of `AnalysisInfo::bandwidth` (0 if analysis is invalid).
pub fn detected_bandwidth(valid: bool, analysis_bandwidth: i32) -> Option<Bandwidth> {
    if !valid {
        return None;
    }
    Some(match analysis_bandwidth {
        ..=12 => Bandwidth::Narrowband,
        13..=14 => Bandwidth::Mediumband,
        15..=16 => Bandwidth::Wideband,
        17..=18 => Bandwidth::SuperWideband,
        _ => Bandwidth::Fullband,
    })
}

fn level(b: Bandwidth) -> i32 {
    match b {
        Bandwidth::Narrowband => 1101,
        Bandwidth::Mediumband => 1102,
        Bandwidth::Wideband => 1103,
        Bandwidth::SuperWideband => 1104,
        Bandwidth::Fullband | Bandwidth::Auto => 1105,
    }
}

fn from_level(l: i32) -> Bandwidth {
    match l {
        1101 => Bandwidth::Narrowband,
        1102 => Bandwidth::Mediumband,
        1103 => Bandwidth::Wideband,
        1104 => Bandwidth::SuperWideband,
        _ => Bandwidth::Fullband,
    }
}

/// Rate-dependent bandwidth decision (thresholds interpolated between music and voice,
/// with hysteresis around the previous automatic choice `auto_bw`; `first`: no frame coded
/// yet). Mediumband is never chosen automatically.
pub fn auto_bandwidth(
    equiv_rate: i32,
    voice_est: i32,
    stereo_input_not_mono: bool,
    first: bool,
    auto_bw: Bandwidth,
) -> Bandwidth {
    let (voice, music) =
        if stereo_input_not_mono { (&STEREO_VOICE_BW, &STEREO_MUSIC_BW) } else { (&MONO_VOICE_BW, &MONO_MUSIC_BW) };
    let mut t = [0i32; 8];
    for i in 0..8 {
        t[i] = music[i] + ((voice_est * voice_est * (voice[i] - music[i])) >> 14);
    }
    let mut bw = 1105;
    loop {
        let mut threshold = t[2 * (bw - 1102) as usize];
        let hysteresis = t[2 * (bw - 1102) as usize + 1];
        if !first {
            if level(auto_bw) >= bw {
                threshold -= hysteresis;
            } else {
                threshold += hysteresis;
            }
        }
        if equiv_rate >= threshold {
            break;
        }
        bw -= 1;
        if bw <= 1101 {
            break;
        }
    }
    if bw == 1102 {
        bw = 1103;
    }
    from_level(bw)
}

/// Limits `bw` to the bandwidth the analysis detected in the signal (made more
/// conservative at low rates; SILK/hybrid never go below wideband).
pub fn limit_to_detected(
    bw: Bandwidth,
    equiv_rate: i32,
    detected: Bandwidth,
    stream_channels: i32,
    celt: bool,
) -> Bandwidth {
    let sc = stream_channels;
    let min_detected = if celt && equiv_rate <= 18000 * sc {
        1101
    } else if celt && equiv_rate <= 24000 * sc {
        1102
    } else if equiv_rate <= 30000 * sc {
        1103
    } else if equiv_rate <= 44000 * sc {
        1104
    } else {
        1105
    };
    from_level(level(bw).min(level(detected).max(min_detected)))
}

/// `compute_silk_rate_for_hybrid` (no FEC): the SILK share of the hybrid rate.
pub fn silk_rate_for_hybrid(
    rate: i32,
    superwideband: bool,
    frame20ms: bool,
    vbr: bool,
    fec: bool,
    channels: i32,
) -> i32 {
    const RATE_TABLE: [[i32; 5]; 7] = [
        [0, 0, 0, 0, 0],
        [12000, 10000, 10000, 11000, 11000],
        [16000, 13500, 13500, 15000, 15000],
        [20000, 16000, 16000, 18000, 18000],
        [24000, 18000, 18000, 21000, 21000],
        [32000, 22000, 22000, 28000, 28000],
        [64000, 38000, 38000, 50000, 50000],
    ];
    // per-channel allocation
    let rate = rate / channels;
    let entry = 1 + frame20ms as usize + 2 * fec as usize;
    let n = RATE_TABLE.len();
    let mut i = 1;
    while i < n {
        if RATE_TABLE[i][0] > rate {
            break;
        }
        i += 1;
    }
    let mut silk_rate;
    if i == n {
        silk_rate = RATE_TABLE[i - 1][entry];
        // give 50% of the extra bits to SILK
        silk_rate += (rate - RATE_TABLE[i - 1][0]) / 2;
    } else {
        let (lo, hi) = (RATE_TABLE[i - 1][entry], RATE_TABLE[i][entry]);
        let (x0, x1) = (RATE_TABLE[i - 1][0], RATE_TABLE[i][0]);
        silk_rate = (lo * (x1 - rate) + hi * (rate - x0)) / (x1 - x0);
    }
    if !vbr {
        // tiny boost to SILK for CBR
        silk_rate += 100;
    }
    if superwideband {
        silk_rate += 300;
    }
    silk_rate *= channels;
    // small adjustment for stereo
    if channels == 2 && rate >= 12000 {
        silk_rate -= 1000;
    }
    silk_rate
}
