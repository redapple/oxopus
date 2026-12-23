#![allow(unknown_lints)] // chunks_exact_to_as_chunks exists only in newer clippy
#![allow(clippy::chunks_exact_to_as_chunks)] // keep MSRV low
//! Encoder regression: packets must be byte-identical with plain-C float
//! libopus (`tools/enc_ref.c`, RESTRICTED_LOWDELAY, CBR). Expected `.pkts`
//! come from libopus, never from this encoder.

use oxopus::opus::encoder::{
    Application, Bandwidth, Bitrate, EncodeError, EncoderConfig, ForceMode, OpusEncoder, RateMode,
};

fn read_pkts(path: &str) -> Vec<Vec<u8>> {
    let d = std::fs::read(path).unwrap();
    let mut o = 0;
    let mut v = Vec::new();
    while o < d.len() {
        let n = u32::from_le_bytes(d[o..o + 4].try_into().unwrap()) as usize;
        v.push(d[o + 4..o + 4 + n].to_vec());
        o += 4 + n;
    }
    v
}

fn read_f32(path: &str) -> Vec<f32> {
    std::fs::read(path).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

#[test]
fn mono_c0_cbr_20ms_64k() {
    let pcm = read_f32("tests/data/enc_mono_40f.f32");
    let want = read_pkts("tests/data/enc_mono_c0_64k.pkts");
    let cfg = EncoderConfig {
        channels: 1,
        bitrate: Bitrate::Bits(64000),
        complexity: 0,
        rate_mode: RateMode::Cbr,
        lsb_depth: 24,
    };
    let mut enc = OpusEncoder::new(cfg).unwrap();
    let mut buf = [0u8; 4000];
    for (k, w) in want.iter().enumerate() {
        let n = enc.encode_float(&pcm[k * 960..(k + 1) * 960], &mut buf).unwrap();
        assert_eq!(&buf[..n], &w[..], "packet {k}");
    }
}

fn check(input: &str, want: &str, frame: usize, bitrate: i32, complexity: i32) {
    check_ch(input, want, 1, frame, bitrate, complexity);
}

/// `frame` is the number of samples per channel; `pcm` is interleaved.
fn check_ch(input: &str, want: &str, ch: usize, frame: usize, bitrate: i32, complexity: i32) {
    check_rate(input, want, ch, frame, bitrate, complexity, None);
}

/// `vbr`: `None` = CBR, `Some(false)` = VBR, `Some(true)` = constrained VBR.
fn check_rate(input: &str, want: &str, ch: usize, frame: usize, bitrate: i32, complexity: i32, vbr: Option<bool>) {
    let pcm = read_f32(input);
    let want = read_pkts(want);
    let rate_mode = match vbr {
        None => RateMode::Cbr,
        Some(false) => RateMode::Vbr,
        Some(true) => RateMode::Cvbr,
    };
    let cfg = EncoderConfig { channels: ch, bitrate: Bitrate::Bits(bitrate), complexity, rate_mode, lsb_depth: 24 };
    let mut enc = OpusEncoder::new(cfg).unwrap();
    let mut buf = [0u8; 4000];
    assert!(!want.is_empty());
    for (k, w) in want.iter().enumerate() {
        let n = enc.encode_float(&pcm[k * frame * ch..(k + 1) * frame * ch], &mut buf).unwrap();
        assert_eq!(&buf[..n], &w[..], "packet {k}");
    }
}

#[test]
fn synthetic_tones_and_transients() {
    let i = "tests/data/enc_syn_1s.f32";
    check(i, "tests/data/enc_syn_c1_20ms.pkts", 960, 64000, 1);
    check(i, "tests/data/enc_syn_c1_10ms.pkts", 480, 48000, 1);
    check(i, "tests/data/enc_syn_c0_5ms.pkts", 240, 96000, 0);
    check(i, "tests/data/enc_syn_c1_2.5ms.pkts", 120, 64000, 1);
}

#[test]
fn complexity_2_3_tf_and_spreading() {
    let i = "tests/data/enc_syn_1s.f32";
    check(i, "tests/data/enc_syn_c2_20ms.pkts", 960, 24000, 2);
    check(i, "tests/data/enc_syn_c3_20ms.pkts", 960, 128000, 3);
    check(i, "tests/data/enc_syn_c3_10ms.pkts", 480, 48000, 3);
    check(i, "tests/data/enc_syn_c2_5ms.pkts", 240, 96000, 2);
    check(i, "tests/data/enc_syn_c3_2.5ms.pkts", 120, 64000, 3);
    check("tests/data/enc_mono_40f.f32", "tests/data/enc_mono_c3_32k.pkts", 960, 32000, 3);
}

/// Stereo: L/R vs M/S, intensity, dual mono, anti-phase and one-sided frames,
/// plus the Opus-layer stereo width reduction (24 and 40 kb/s).
#[test]
fn stereo_synthetic() {
    let i = "tests/data/enc_syn_st_1s.f32";
    check_ch(i, "tests/data/enc_st_c0_20ms_64k.pkts", 2, 960, 64000, 0);
    check_ch(i, "tests/data/enc_st_c1_10ms_24k.pkts", 2, 480, 24000, 1);
    check_ch(i, "tests/data/enc_st_c3_20ms_128k.pkts", 2, 960, 128000, 3);
    check_ch(i, "tests/data/enc_st_c2_5ms_40k.pkts", 2, 240, 40000, 2);
    check_ch(i, "tests/data/enc_st_c3_2.5ms_96k.pkts", 2, 120, 96000, 3);
}

/// Complexity 4: two-pass coarse energy (intra vs inter chosen by badness).
#[test]
fn complexity_4_two_pass_energy() {
    let i = "tests/data/enc_syn_1s.f32";
    check(i, "tests/data/enc_syn_c4_20ms_24k.pkts", 960, 24000, 4);
    check(i, "tests/data/enc_syn_c4_5ms_96k.pkts", 240, 96000, 4);
    let s = "tests/data/enc_syn_st_1s.f32";
    check_ch(s, "tests/data/enc_st_c4_20ms_64k.pkts", 2, 960, 64000, 4);
    check_ch(s, "tests/data/enc_st_c4_10ms_24k.pkts", 2, 480, 24000, 4);
}

/// VBR and constrained VBR: `compute_vbr`, temporal VBR, the reservoir/drift
/// state, the CVBR byte bound, silence frames, VBR-aware dynalloc.
#[test]
fn vbr_and_cvbr() {
    let m = "tests/data/enc_syn_1s.f32";
    check_rate(m, "tests/data/enc_syn_c3_vbr_20ms_32k.pkts", 1, 960, 32000, 3, Some(false));
    check_rate(m, "tests/data/enc_syn_c4_cvbr_10ms_64k.pkts", 1, 480, 64000, 4, Some(true));
    check_rate(m, "tests/data/enc_syn_c1_vbr_2.5ms_96k.pkts", 1, 120, 96000, 1, Some(false));
    let s = "tests/data/enc_syn_st_1s.f32";
    check_rate(s, "tests/data/enc_st_c2_vbr_20ms_96k.pkts", 2, 960, 96000, 2, Some(false));
    check_rate(s, "tests/data/enc_st_c4_cvbr_5ms_64k.pkts", 2, 240, 64000, 4, Some(true));
    check_rate(s, "tests/data/enc_st_c0_cvbr_20ms_24k.pkts", 2, 960, 24000, 0, Some(true));
}

/// Complexity 5-6: pitch prefilter (pitch search, remove_doubling) and
/// `patch_transient_decision`.
#[test]
fn complexity_5_6_pitch_and_patch_transient() {
    let m = "tests/data/enc_syn_1s.f32";
    check(m, "tests/data/enc_syn_c5_20ms_64k.pkts", 960, 64000, 5);
    check_rate("tests/data/enc_mono_40f.f32", "tests/data/enc_mono_c5_cvbr_32k.pkts", 1, 960, 32000, 5, Some(true));
    let s = "tests/data/enc_syn_st_1s.f32";
    check_rate(s, "tests/data/enc_st_c6_vbr_10ms_96k.pkts", 2, 480, 96000, 6, Some(false));
    check_ch(s, "tests/data/enc_st_c5_5ms_128k.pkts", 2, 240, 128000, 5);
}

/// Complexity 7: tonality analysis (leak boost, alloc trim slope, bandwidth,
/// pitch gain ratio, VBR activity/tonality).
#[test]
fn complexity_7_tonality_analysis() {
    let m = "tests/data/enc_syn_1s.f32";
    check(m, "tests/data/enc_syn_c7_20ms_64k.pkts", 960, 64000, 7);
    check_rate("tests/data/enc_mono_40f.f32", "tests/data/enc_mono_c7_cvbr_32k.pkts", 1, 960, 32000, 7, Some(true));
    let s = "tests/data/enc_syn_st_1s.f32";
    check_rate(s, "tests/data/enc_st_c7_vbr_10ms_96k.pkts", 2, 480, 96000, 7, Some(false));
    check_ch(s, "tests/data/enc_st_c7_5ms_128k.pkts", 2, 240, 128000, 7);
}

/// Complexity 8-10: second long MDCT on transient frames (`secondMdct`) and
/// the stereo theta RDO (resynthesis, two trial encodings per band).
#[test]
fn complexity_8_to_10_second_mdct_and_theta_rdo() {
    let m = "tests/data/enc_syn_1s.f32";
    check(m, "tests/data/enc_syn_c8_20ms_64k.pkts", 960, 64000, 8);
    check_rate(m, "tests/data/enc_syn_c9_cvbr_5ms_96k.pkts", 1, 240, 96000, 9, Some(true));
    let s = "tests/data/enc_syn_st_1s.f32";
    check_ch(s, "tests/data/enc_st_c8_20ms_96k.pkts", 2, 960, 96000, 8);
    check_rate(s, "tests/data/enc_st_c9_vbr_10ms_64k.pkts", 2, 480, 64000, 9, Some(false));
    check_rate(s, "tests/data/enc_st_c10_cvbr_2.5ms_160k.pkts", 2, 120, 160000, 10, Some(true));
}

/// NaN, Inf and 3e38 spikes: libopus clears frames whose energy is >= 1e9 or
/// NaN (after the DC reject) and resets the high-pass memory.
#[test]
fn nan_inf_and_huge_input() {
    let i = "tests/data/enc_bad_inputs.f32";
    check_rate(i, "tests/data/enc_bad_c5_cvbr_20ms_64k.pkts", 1, 960, 64000, 5, Some(true));
    check(i, "tests/data/enc_bad_c0_cbr_10ms_32k.pkts", 480, 32000, 0);
}

/// Output buffer size, bitrate, LSB depth: the API edge cases of `encode_float`
/// against libopus (`tools/enc_ref.c ... max=N lsb=N`).
#[allow(clippy::too_many_arguments)]
fn check_api(
    input: &str,
    want: &str,
    ch: usize,
    frame: usize,
    bitrate: Bitrate,
    complexity: i32,
    mode: RateMode,
    max: usize,
    lsb: i32,
) {
    let pcm = read_f32(input);
    let want = read_pkts(want);
    let cfg = EncoderConfig { channels: ch, bitrate, complexity, rate_mode: mode, lsb_depth: lsb };
    let mut enc = OpusEncoder::new(cfg).unwrap();
    let mut buf = vec![0u8; max];
    assert!(!want.is_empty());
    for (k, w) in want.iter().enumerate() {
        let n = enc.encode_float(&pcm[k * frame * ch..(k + 1) * frame * ch], &mut buf).unwrap();
        assert_eq!(&buf[..n], &w[..], "packet {k}");
    }
}

#[test]
fn small_buffers_give_toc_only_and_padded_packets() {
    let (m, s) = ("tests/data/enc_syn_1s.f32", "tests/data/enc_syn_st_1s.f32");
    // max_data_bytes < 3: a 20 ms frame can't be coded, libopus emits a 3-byte padded CBR packet
    check_api(m, "tests/data/enc_api_max3_20ms.pkts", 1, 960, Bitrate::Bits(64000), 5, RateMode::Cbr, 3, 24);
    check_api(s, "tests/data/enc_api_st_max2_2.5ms_cbr.pkts", 2, 120, Bitrate::Bits(64000), 3, RateMode::Cbr, 2, 24);
    // 6 kb/s at 2.5 ms is below the 3 * frame_rate * 8 limit: padded to the CBR size
    check_api(m, "tests/data/enc_api_lowrate_2.5ms.pkts", 1, 120, Bitrate::Bits(6000), 4, RateMode::Cbr, 4000, 24);
}

#[test]
fn large_buffers_pad_cbr_and_cap_vbr() {
    let (m, s) = ("tests/data/enc_syn_1s.f32", "tests/data/enc_syn_st_1s.f32");
    // CELT frames are at most 1275 bytes; a CBR packet beyond that is zero-padded
    check_api(s, "tests/data/enc_api_st_max2000_cbr_c9.pkts", 2, 960, Bitrate::Max, 9, RateMode::Cbr, 2000, 24);
    check_api(m, "tests/data/enc_api_max700_vbr_c10.pkts", 1, 960, Bitrate::Max, 10, RateMode::Vbr, 700, 24);
}

#[test]
fn bitrate_auto_clamp_and_lsb_depth() {
    let (m, s) = ("tests/data/enc_syn_1s.f32", "tests/data/enc_syn_st_1s.f32");
    check_api(s, "tests/data/enc_api_st_auto_c9.pkts", 2, 960, Bitrate::Auto, 9, RateMode::Cvbr, 4000, 24);
    // 600 kb/s is within the 750 kb/s per channel cap of libopus 1.6
    check_api(
        s,
        "tests/data/enc_api_st_br600000_cvbr.pkts",
        2,
        480,
        Bitrate::Bits(600000),
        7,
        RateMode::Cvbr,
        4000,
        24,
    );
    check_api(m, "tests/data/enc_api_lsb12_c10.pkts", 1, 960, Bitrate::Bits(48000), 10, RateMode::Cvbr, 4000, 12);
}

#[test]
fn config_errors_do_not_panic() {
    let ok = EncoderConfig::default();
    assert!(OpusEncoder::new(ok).is_ok());
    assert_eq!(OpusEncoder::new(EncoderConfig { channels: 0, ..ok }).err(), Some(EncodeError::InvalidChannels));
    assert_eq!(OpusEncoder::new(EncoderConfig { channels: 3, ..ok }).err(), Some(EncodeError::InvalidChannels));
    assert_eq!(OpusEncoder::new(EncoderConfig { complexity: 11, ..ok }).err(), Some(EncodeError::InvalidComplexity));
    assert_eq!(OpusEncoder::new(EncoderConfig { complexity: -1, ..ok }).err(), Some(EncodeError::InvalidComplexity));
    assert_eq!(
        OpusEncoder::new(EncoderConfig { bitrate: Bitrate::Bits(0), ..ok }).err(),
        Some(EncodeError::InvalidBitrate)
    );
    assert_eq!(
        OpusEncoder::new(EncoderConfig { bitrate: Bitrate::Bits(-5), ..ok }).err(),
        Some(EncodeError::InvalidBitrate)
    );
    assert_eq!(OpusEncoder::new(EncoderConfig { lsb_depth: 7, ..ok }).err(), Some(EncodeError::InvalidLsbDepth));
    assert_eq!(OpusEncoder::new(EncoderConfig { lsb_depth: 25, ..ok }).err(), Some(EncodeError::InvalidLsbDepth));

    let mut enc = OpusEncoder::new(ok).unwrap();
    let mut buf = [0u8; 4000];
    let pcm = vec![0.0f32; 2 * 1920];
    assert_eq!(enc.encode_float(&[], &mut buf), Err(EncodeError::InvalidPcmLength));
    assert_eq!(enc.encode_float(&pcm[..959], &mut buf), Err(EncodeError::InvalidPcmLength));
    assert_eq!(enc.encode_float(&pcm[..2 * 100], &mut buf), Err(EncodeError::InvalidFrameSize));
    assert_eq!(enc.encode_float(&pcm[..2 * 1920], &mut buf), Err(EncodeError::InvalidFrameSize));
    assert_eq!(enc.encode_float(&pcm[..1920], &mut []), Err(EncodeError::BufferTooSmall));
    // an error leaves the encoder usable
    assert!(enc.encode_float(&pcm[..1920], &mut buf).unwrap() >= 1);
    assert_eq!(enc.lookahead(), 120);
}

#[test]
fn reset_restores_a_fresh_encoder_and_final_range_matches_the_decoder() {
    let pcm = read_f32("tests/data/enc_syn_st_1s.f32");
    let cfg = EncoderConfig {
        channels: 2,
        bitrate: Bitrate::Bits(96000),
        complexity: 10,
        rate_mode: RateMode::Cvbr,
        lsb_depth: 24,
    };
    let mut enc = OpusEncoder::new(cfg).unwrap();
    let mut buf = [0u8; 4000];
    let frames = 20;
    let mut first = Vec::new();
    for k in 0..frames {
        let n = enc.encode_float(&pcm[k * 1920..(k + 1) * 1920], &mut buf).unwrap();
        first.push(buf[..n].to_vec());
    }
    enc.reset();
    let mut dec = oxopus::opus::decoder::OpusDecoder::new();
    let mut out = Vec::new();
    for (k, want) in first.iter().enumerate() {
        let n = enc.encode_float(&pcm[k * 1920..(k + 1) * 1920], &mut buf).unwrap();
        assert_eq!(&buf[..n], &want[..], "packet {k} after reset");
        dec.decode_packet(&buf[..n], &mut out).unwrap();
        assert_eq!(dec.final_range(), enc.final_range(), "final range of packet {k}");
    }
}

/// Forced SILK-only (`enc_ref app=audio force=silk bw=...`): whole packets. `fcsw` flips the
/// forced channel count (2 <-> 1) every that many frames, like `enc_ref fcsw=`.
#[allow(clippy::too_many_arguments)]
fn check_silk_ch(
    input: &str,
    channels: usize,
    want: &str,
    bw: Bandwidth,
    frame: usize,
    bitrate: i32,
    complexity: i32,
    vbr: Option<bool>,
    fc: Option<usize>,
    fcsw: usize,
) {
    check_forced(ForceMode::Silk, input, channels, want, bw, frame, bitrate, complexity, vbr, fc, fcsw);
}

#[allow(clippy::too_many_arguments)]
fn check_forced(
    mode: ForceMode,
    input: &str,
    channels: usize,
    want: &str,
    bw: Bandwidth,
    frame: usize,
    bitrate: i32,
    complexity: i32,
    vbr: Option<bool>,
    fc: Option<usize>,
    fcsw: usize,
) {
    check_switching(mode, input, channels, want, bw, frame, bitrate, complexity, vbr, fc, fcsw, 0);
}

/// `fmsw`: the forced mode alternates between `mode` and CELT every `fmsw` frames.
#[allow(clippy::too_many_arguments)]
fn check_switching(
    mode: ForceMode,
    input: &str,
    channels: usize,
    want: &str,
    bw: Bandwidth,
    frame: usize,
    bitrate: i32,
    complexity: i32,
    vbr: Option<bool>,
    fc: Option<usize>,
    fcsw: usize,
    fmsw: usize,
) {
    let pcm = read_f32(input);
    let want = read_pkts(want);
    let rate_mode = match vbr {
        None => RateMode::Cbr,
        Some(false) => RateMode::Vbr,
        Some(true) => RateMode::Cvbr,
    };
    let cfg = EncoderConfig { channels, bitrate: Bitrate::Bits(bitrate), complexity, rate_mode, lsb_depth: 24 };
    let mut enc = OpusEncoder::new(cfg).unwrap();
    enc.set_application(Application::Audio);
    enc.set_force_mode(Some(mode));
    enc.set_bandwidth(bw);
    let mut fc = fc;
    if fc.is_some() {
        enc.set_force_channels(fc).unwrap();
    }
    let mut buf = [0u8; 4000];
    let mut celt = false;
    assert!(!want.is_empty());
    for (k, w) in want.iter().enumerate() {
        let n = enc.encode_float(&pcm[k * frame * channels..(k + 1) * frame * channels], &mut buf).unwrap();
        assert_eq!(&buf[..n], &w[..], "packet {k}");
        if fmsw != 0 && (k + 1).is_multiple_of(fmsw) {
            celt = !celt;
            enc.set_force_mode(Some(if celt { ForceMode::Celt } else { mode }));
        }
        if fcsw != 0 && (k + 1).is_multiple_of(fcsw) {
            fc = Some(3 - fc.unwrap());
            enc.set_force_channels(fc).unwrap();
        }
    }
}

fn check_silk(want: &str, bw: Bandwidth, frame: usize, bitrate: i32, complexity: i32, vbr: Option<bool>) {
    check_silk_ch("tests/data/enc_mono_40f.f32", 1, want, bw, frame, bitrate, complexity, vbr, None, 0);
}

#[test]
fn silk_only_mono() {
    check_silk("tests/data/enc_silk_wb_20ms_c10_vbr_24000.pkts", Bandwidth::Wideband, 960, 24000, 10, Some(false));
    check_silk("tests/data/enc_silk_nb_10ms_c2_cbr_12000.pkts", Bandwidth::Narrowband, 480, 12000, 2, None);
    check_silk("tests/data/enc_silk_mb_20ms_c5_cvbr_16000.pkts", Bandwidth::Mediumband, 960, 16000, 5, Some(true));
    check_silk("tests/data/enc_silk_wb_10ms_c7_cbr_40000.pkts", Bandwidth::Wideband, 480, 40000, 7, None);
    check_silk("tests/data/enc_silk_wb_60ms_c10_vbr_24000.pkts", Bandwidth::Wideband, 2880, 24000, 10, Some(false));
    check_silk("tests/data/enc_silk_nb_40ms_c4_cbr_12000.pkts", Bandwidth::Narrowband, 1920, 12000, 4, None);
}

/// Stereo SILK-only: two coded channels (mid/side prediction, mid-only frames at 12 kb/s),
/// a downmix to one channel, and channel-count switches (the stereo -> mono delay).
#[test]
fn silk_only_stereo() {
    let i = "tests/data/enc_stereo_60f.f32";
    check_silk_ch(
        i,
        2,
        "tests/data/enc_silk_st_wb_20ms_c10_vbr_24000.pkts",
        Bandwidth::Wideband,
        960,
        24000,
        10,
        Some(false),
        Some(2),
        0,
    );
    check_silk_ch(
        i,
        2,
        "tests/data/enc_silk_st_nb_10ms_c3_cbr_16000.pkts",
        Bandwidth::Narrowband,
        480,
        16000,
        3,
        None,
        Some(2),
        0,
    );
    check_silk_ch(
        i,
        2,
        "tests/data/enc_silk_st_wb_20ms_c5_cvbr_12000.pkts",
        Bandwidth::Wideband,
        960,
        12000,
        5,
        Some(true),
        Some(2),
        0,
    );
    check_silk_ch(
        i,
        2,
        "tests/data/enc_silk_st_wb_20ms_c7_vbr_24000_fcsw7.pkts",
        Bandwidth::Wideband,
        960,
        24000,
        7,
        Some(false),
        Some(2),
        7,
    );
    check_silk_ch(
        i,
        2,
        "tests/data/enc_silk_st_mb_60ms_c10_vbr_32000.pkts",
        Bandwidth::Mediumband,
        2880,
        32000,
        10,
        Some(false),
        Some(2),
        0,
    );
    check_silk_ch(
        i,
        2,
        "tests/data/enc_silk_st_wb_40ms_c2_cbr_20000_fc1.pkts",
        Bandwidth::Wideband,
        1920,
        20000,
        2,
        None,
        Some(1),
        0,
    );
}

/// Forced hybrid (SILK 0-8 kHz, CELT from band 17 on the same range coder): the SILK/CELT rate
/// split, the weak-transient and hybrid TF/spread/VBR rules, and the special folding of band 18
/// (the stereo ones run the theta RDO at complexity >= 8). 12 kb/s at 20 ms is below libopus's
/// hybrid limit and comes out as wideband SILK.
#[test]
fn hybrid_mono() {
    let i = "tests/data/enc_mono_40f.f32";
    let h = |want, bw, frame, br, cx, vbr| check_forced(ForceMode::Hybrid, i, 1, want, bw, frame, br, cx, vbr, None, 0);
    h("tests/data/enc_hyb_swb_20ms_c10_vbr_32000.pkts", Bandwidth::SuperWideband, 960, 32000, 10, Some(false));
    h("tests/data/enc_hyb_fb_10ms_c5_cbr_24000.pkts", Bandwidth::Fullband, 480, 24000, 5, None);
    h("tests/data/enc_hyb_swb_10ms_c3_cvbr_16000.pkts", Bandwidth::SuperWideband, 480, 16000, 3, Some(true));
    h("tests/data/enc_hyb_fb_20ms_c5_cbr_12000.pkts", Bandwidth::Fullband, 960, 12000, 5, None);
}

#[test]
fn hybrid_stereo() {
    let i = "tests/data/enc_stereo_60f.f32";
    let h = |want, bw, frame, br, cx, vbr, fcsw| {
        check_forced(ForceMode::Hybrid, i, 2, want, bw, frame, br, cx, vbr, Some(2), fcsw)
    };
    h("tests/data/enc_hyb_st_fb_20ms_c10_vbr_64000.pkts", Bandwidth::Fullband, 960, 64000, 10, Some(false), 0);
    h("tests/data/enc_hyb_st_swb_10ms_c5_cvbr_32000.pkts", Bandwidth::SuperWideband, 480, 32000, 5, Some(true), 0);
    h("tests/data/enc_hyb_st_swb_20ms_c7_cbr_40000_fcsw7.pkts", Bandwidth::SuperWideband, 960, 40000, 7, None, 7);
}

/// `--app audio` without a forced mode: libopus decides SILK-only / hybrid / CELT-only, the
/// bandwidth and the channel count itself. The bitrate alternates between `br` and `br2` every
/// `brsw` frames so that the decisions cross their thresholds (mode switches in both directions,
/// bandwidth changes, mono <-> stereo).
#[allow(clippy::too_many_arguments)]
fn check_auto(
    input: &str,
    channels: usize,
    want: &str,
    frame: usize,
    bitrate: i32,
    complexity: i32,
    vbr: Option<bool>,
    brsw: usize,
    br2: i32,
) {
    let pcm = read_f32(input);
    let want = read_pkts(want);
    let rate_mode = match vbr {
        None => RateMode::Cbr,
        Some(false) => RateMode::Vbr,
        Some(true) => RateMode::Cvbr,
    };
    let cfg = EncoderConfig { channels, bitrate: Bitrate::Bits(bitrate), complexity, rate_mode, lsb_depth: 24 };
    let mut enc = OpusEncoder::new(cfg).unwrap();
    enc.set_application(Application::Audio);
    let mut buf = [0u8; 4000];
    let mut alt = false;
    for (k, w) in want.iter().enumerate() {
        let n = enc.encode_float(&pcm[k * frame * channels..(k + 1) * frame * channels], &mut buf).unwrap();
        assert_eq!(&buf[..n], &w[..], "{input} packet {k}");
        if brsw != 0 && (k + 1).is_multiple_of(brsw) {
            alt = !alt;
            enc.set_bitrate(Bitrate::Bits(if alt { br2 } else { bitrate })).unwrap();
        }
    }
}

#[test]
fn automatic_mode_and_bandwidth() {
    let m = "tests/data/enc_mono_40f.f32";
    let st = "tests/data/enc_stereo_60f.f32";
    check_auto(
        m,
        1,
        "tests/data/enc_auto_mono_20ms_c10_vbr_24000_brsw4_96000.pkts",
        960,
        24000,
        10,
        Some(false),
        4,
        96000,
    );
    check_auto(
        m,
        1,
        "tests/data/enc_auto_mono_10ms_c5_cvbr_20000_brsw6_128000.pkts",
        480,
        20000,
        5,
        Some(true),
        6,
        128000,
    );
    check_auto(
        st,
        2,
        "tests/data/enc_auto_st_20ms_c10_vbr_40000_brsw5_128000.pkts",
        960,
        40000,
        10,
        Some(false),
        5,
        128000,
    );
    check_auto(st, 2, "tests/data/enc_auto_st_20ms_c7_cbr_32000.pkts", 960, 32000, 7, None, 0, 0);
    // SILK internal-rate switches (NB <-> MB, WB <-> NB): low-pass fade, buffer resampling,
    // redundancy frame at the switch, prefill 2
    check_auto(
        st,
        2,
        "tests/data/enc_auto_st_20ms_c7_cvbr_8000_brsw10_48000.pkts",
        960,
        8000,
        7,
        Some(true),
        10,
        48000,
    );
    check_auto(
        st,
        2,
        "tests/data/enc_auto_st_20ms_c10_vbr_10000_brsw6_40000.pkts",
        960,
        10000,
        10,
        Some(false),
        6,
        40000,
    );
    check_auto(m, 1, "tests/data/enc_auto_mono_10ms_c5_cvbr_6000_brsw8_32000.pkts", 480, 6000, 5, Some(true), 8, 32000);
}

/// Mode switches between CELT and SILK-only/hybrid: CELT redundancy frames in both directions
/// (the switch to CELT is delayed by one frame), SILK and CELT state resets and prefill.
#[test]
fn mode_switches_celt_silk_hybrid() {
    let m = "tests/data/enc_mono_40f.f32";
    let st = "tests/data/enc_stereo_60f.f32";
    check_switching(
        ForceMode::Hybrid,
        m,
        1,
        "tests/data/enc_trans_hyb_fb_20ms_c10_vbr_32000_fmsw4.pkts",
        Bandwidth::Fullband,
        960,
        32000,
        10,
        Some(false),
        None,
        0,
        4,
    );
    check_switching(
        ForceMode::Silk,
        m,
        1,
        "tests/data/enc_trans_silk_wb_20ms_c5_cbr_24000_fmsw3.pkts",
        Bandwidth::Wideband,
        960,
        24000,
        5,
        None,
        None,
        0,
        3,
    );
    check_switching(
        ForceMode::Hybrid,
        m,
        1,
        "tests/data/enc_trans_hyb_swb_10ms_c3_cvbr_24000_fmsw1.pkts",
        Bandwidth::SuperWideband,
        480,
        24000,
        3,
        Some(true),
        None,
        0,
        1,
    );
    check_switching(
        ForceMode::Hybrid,
        st,
        2,
        "tests/data/enc_trans_st_hyb_fb_20ms_c10_vbr_64000_fmsw5.pkts",
        Bandwidth::Fullband,
        960,
        64000,
        10,
        Some(false),
        Some(2),
        0,
        5,
    );
    check_switching(
        ForceMode::Silk,
        st,
        2,
        "tests/data/enc_trans_st_silk_wb_10ms_c7_cbr_40000_fmsw2.pkts",
        Bandwidth::Wideband,
        480,
        40000,
        7,
        None,
        Some(2),
        0,
        2,
    );
}

/// Stock arm64 mode overflows where libopus's NEON quantiser does (its C version saturates there and
/// writes other packets, from packet 10 on here): a full-scale tone at the highest rate. Expected
/// packets from clang's arm64 libopus (`enc_ref_arm in.f32 out.pkts 1 max 10 20 app=audio force=silk bw=nb`).
#[cfg(target_arch = "aarch64")]
#[test]
fn stock_arm64_quantiser_overflow() {
    // 800 Hz from two parabolas a period: exact in f32, no libm
    let pcm: Vec<f32> = (0..12 * 960)
        .map(|i| {
            let v = (8.0 * ((i % 30) * (30 - i % 30)) as f64 / 900.0) as f32;
            if i % 60 < 30 {
                v
            } else {
                -v
            }
        })
        .collect();
    let mut enc = OpusEncoder::new(EncoderConfig {
        channels: 1,
        bitrate: Bitrate::Max,
        complexity: 10,
        rate_mode: RateMode::Cbr,
        lsb_depth: 24,
    })
    .unwrap();
    enc.set_application(Application::Audio);
    enc.set_force_mode(Some(ForceMode::Silk));
    enc.set_bandwidth(Bandwidth::Narrowband);
    assert!(enc.set_stock_x86_kernels(true));
    let mut buf = [0u8; 4000];
    for (k, w) in read_pkts("tests/data/enc_silk_nb_20ms_c10_cbr_max_stock_arm.pkts").iter().enumerate() {
        let n = enc.encode_float(&pcm[k * 960..(k + 1) * 960], &mut buf).unwrap();
        assert_eq!(&buf[..n], &w[..], "packet {k}");
    }
}

/// The fast preset is stock mode packet for packet: everywhere on x86-64, on aarch64 for CELT-only
/// streams (SILK takes the fixed-point analysis there).
#[test]
fn fast_preset_is_stock_mode() {
    let mut pcm = read_f32("tests/data/enc_mono_40f.f32");
    pcm.extend(read_f32("tests/data/enc_syn_1s.f32"));
    for (mode, br) in [(ForceMode::Celt, 64000), (ForceMode::Silk, 16000), (ForceMode::Hybrid, 24000)] {
        if cfg!(target_arch = "aarch64") && mode != ForceMode::Celt {
            continue;
        }
        let encode = |fast: bool| {
            let mut enc = OpusEncoder::new(EncoderConfig {
                channels: 1,
                bitrate: Bitrate::Bits(br),
                complexity: 10,
                rate_mode: RateMode::Vbr,
                lsb_depth: 24,
            })
            .unwrap();
            enc.set_application(Application::Audio);
            enc.set_force_mode(Some(mode));
            let on = if fast { enc.set_fast(true) } else { enc.set_stock_x86_kernels(true) };
            let mut buf = [0u8; 4000];
            let packets: Vec<Vec<u8>> = pcm
                .chunks_exact(960)
                .map(|f| {
                    let n = enc.encode_float(f, &mut buf).unwrap();
                    buf[..n].to_vec()
                })
                .collect();
            (on, packets)
        };
        assert!(encode(true) == encode(false), "{mode:?}");
    }
}

/// The fast preset is not the exact mode, so check that the packets decode and that the
/// decoded signal stays close to the exact-mode decode (same input, same settings).
#[test]
fn fast_mode_close_to_exact() {
    use oxopus::opus::decoder::OpusDecoder;
    let pcm = read_f32("tests/data/enc_stereo_60f.f32");
    let bad = read_f32("tests/data/enc_bad_inputs.f32");
    let mut decoded = Vec::new();
    for fast in [false, true] {
        for (cx, br, app) in [
            (10, 128000, Application::Audio),
            (5, 64000, Application::Audio),
            (10, 32000, Application::RestrictedLowDelay),
        ] {
            let cfg = EncoderConfig {
                channels: 2,
                bitrate: Bitrate::Bits(br),
                complexity: cx,
                rate_mode: RateMode::Vbr,
                lsb_depth: 24,
            };
            let mut enc = OpusEncoder::new(cfg).unwrap();
            enc.set_application(app);
            if fast && !enc.set_fast(true) {
                return; // no AVX2+FMA: preset unavailable
            }
            let mut dec = OpusDecoder::new();
            let (mut buf, mut out) = ([0u8; 4000], Vec::new());
            for f in pcm.chunks_exact(1920) {
                let n = enc.encode_float(f, &mut buf).unwrap();
                dec.decode_packet(&buf[..n], &mut out).unwrap();
            }
            decoded.push(out);
            // NaN / Inf / huge input must not panic and must stay decodable
            let mut enc = OpusEncoder::new(EncoderConfig { channels: 1, ..cfg }).unwrap();
            enc.set_application(app);
            enc.set_fast(fast);
            for f in bad.chunks_exact(960) {
                let n = enc.encode_float(f, &mut buf).unwrap();
                dec.decode_packet(&buf[..n], &mut Vec::new()).unwrap();
            }
        }
    }
    let half = decoded.len() / 2;
    for k in 0..half {
        let (a, b) = (&decoded[k], &decoded[half + k]);
        assert_eq!(a.len(), b.len());
        let sig: f64 = a.iter().map(|&v| (v as f64).powi(2)).sum();
        let err: f64 = a.iter().zip(b).map(|(&x, &y)| (x as f64 - y as f64).powi(2)).sum();
        let snr = 10.0 * (sig / err.max(1e-30)).log10();
        assert!(snr > 20.0, "config {k}: fast vs exact decode SNR {snr:.1} dB");
    }
}

/// The fast preset on SILK and hybrid: its analysis (stock kernels, fixed-point on aarch64) rounds
/// differently, which changes SILK's quantisation decisions, so the decode is not close to the
/// exact decode sample by sample. It must still decode and stay as close to the input: the SNR
/// against the input (at the codec delay found on the exact decode) within 1 dB of exact mode.
#[test]
fn fast_mode_speech_close_to_input() {
    use oxopus::opus::decoder::OpusDecoder;
    let mut pcm = read_f32("tests/data/enc_mono_40f.f32");
    pcm.extend(read_f32("tests/data/enc_syn_1s.f32"));
    let frames = pcm.len() / 960;
    for (mode, bw, br) in [
        (ForceMode::Silk, Bandwidth::Wideband, 12000),
        (ForceMode::Silk, Bandwidth::Wideband, 24000),
        (ForceMode::Hybrid, Bandwidth::Fullband, 24000),
    ] {
        let mut dec_out = Vec::new();
        for fast in [false, true] {
            let cfg = EncoderConfig {
                channels: 1,
                bitrate: Bitrate::Bits(br),
                complexity: 10,
                rate_mode: RateMode::Vbr,
                lsb_depth: 24,
            };
            let mut enc = OpusEncoder::new(cfg).unwrap();
            enc.set_application(Application::Audio);
            enc.set_force_mode(Some(mode));
            enc.set_bandwidth(bw);
            if fast && !enc.set_fast(true) {
                return; // no AVX2+FMA: preset unavailable
            }
            let mut dec = OpusDecoder::new();
            let (mut buf, mut out) = ([0u8; 4000], Vec::new());
            for f in pcm.chunks_exact(960).take(frames) {
                let n = enc.encode_float(f, &mut buf).unwrap();
                dec.decode_packet(&buf[..n], &mut out).unwrap();
            }
            // decoder output is interleaved stereo; the input is mono
            dec_out.push(out.iter().step_by(2).map(|&v| v as f64).collect::<Vec<_>>());
        }
        let x: Vec<f64> = pcm.iter().map(|&v| v as f64).collect();
        let snr = |y: &[f64], lag: usize| {
            let n = (x.len()).min(y.len() - lag);
            let sig: f64 = x[..n].iter().map(|v| v * v).sum();
            let err: f64 = x[..n].iter().zip(&y[lag..lag + n]).map(|(a, b)| (a - b).powi(2)).sum();
            10.0 * (sig / err.max(1e-30)).log10()
        };
        let lag = (0..1200).max_by(|&a, &b| snr(&dec_out[0], a).total_cmp(&snr(&dec_out[0], b))).unwrap();
        let (exact, fast) = (snr(&dec_out[0], lag), snr(&dec_out[1], lag));
        assert!(exact > 3.0, "{mode:?} {br}: exact SNR vs input only {exact:.2} dB (lag {lag})");
        assert!(fast > exact - 1.0, "{mode:?} {br}: fast {fast:.2} dB vs exact {exact:.2} dB against the input");
        eprintln!("{mode:?} {br}: lag {lag}, exact {exact:.2} dB, fast {fast:.2} dB");
    }
}

/// The fixed-point SILK analysis (`set_silk_fixed`, docs/FIXED_SILK_PLAN.md) has its own
/// reference at the SILK layer (`enc_sweep.sh silk-fix`); here, at the Opus level: SILK and
/// hybrid frames decode, stay as close to the input as the float analysis (within 1 dB), mono
/// and stereo, and NaN / Inf / huge input neither panics nor breaks the stream. Under the
/// overflow-checked `fuzz` profile (CI) this also runs every integer kernel with checks on.
#[test]
fn silk_fixed_speech_close_to_input() {
    use oxopus::opus::decoder::OpusDecoder;
    let mut mono = read_f32("tests/data/enc_mono_40f.f32");
    mono.extend(read_f32("tests/data/enc_syn_1s.f32"));
    let stereo = read_f32("tests/data/enc_stereo_60f.f32");
    let bad = read_f32("tests/data/enc_bad_inputs.f32");
    for (ch, mode, bw, br) in [
        (1, ForceMode::Silk, Bandwidth::Narrowband, 8000),
        (1, ForceMode::Silk, Bandwidth::Wideband, 12000),
        (1, ForceMode::Silk, Bandwidth::Wideband, 24000),
        (1, ForceMode::Hybrid, Bandwidth::Fullband, 24000),
        (2, ForceMode::Silk, Bandwidth::Wideband, 32000),
        (2, ForceMode::Hybrid, Bandwidth::Fullband, 48000),
    ] {
        let pcm = if ch == 1 { &mono } else { &stereo };
        let fl = 960 * ch;
        let mut dec_out = Vec::new();
        for fixed in [false, true] {
            let cfg = EncoderConfig {
                channels: ch,
                bitrate: Bitrate::Bits(br),
                complexity: 10,
                rate_mode: RateMode::Vbr,
                lsb_depth: 24,
            };
            let mut enc = OpusEncoder::new(cfg).unwrap();
            enc.set_application(Application::Audio);
            enc.set_force_mode(Some(mode));
            enc.set_bandwidth(bw);
            enc.set_silk_fixed(fixed);
            let mut dec = OpusDecoder::new();
            let (mut buf, mut out) = ([0u8; 4000], Vec::new());
            for f in pcm.chunks_exact(fl) {
                let n = enc.encode_float(f, &mut buf).unwrap();
                dec.decode_packet(&buf[..n], &mut out).unwrap();
            }
            // channel 0 of the interleaved stereo output
            dec_out.push(out.iter().step_by(2).map(|&v| v as f64).collect::<Vec<_>>());
            if fixed && ch == 1 {
                for f in bad.chunks_exact(960) {
                    let n = enc.encode_float(f, &mut buf).unwrap();
                    dec.decode_packet(&buf[..n], &mut Vec::new()).unwrap();
                }
            }
        }
        let x: Vec<f64> = pcm.iter().step_by(ch).map(|&v| v as f64).collect();
        let snr = |y: &[f64], lag: usize| {
            let n = (x.len()).min(y.len() - lag);
            let sig: f64 = x[..n].iter().map(|v| v * v).sum();
            let err: f64 = x[..n].iter().zip(&y[lag..lag + n]).map(|(a, b)| (a - b).powi(2)).sum();
            10.0 * (sig / err.max(1e-30)).log10()
        };
        let lag = (0..1200).max_by(|&a, &b| snr(&dec_out[0], a).total_cmp(&snr(&dec_out[0], b))).unwrap();
        let (flt, fix) = (snr(&dec_out[0], lag), snr(&dec_out[1], lag));
        assert!(flt > 3.0, "{ch}ch {mode:?} {br}: float SNR vs input only {flt:.2} dB (lag {lag})");
        assert!(fix > flt - 1.0, "{ch}ch {mode:?} {br}: fixed {fix:.2} dB vs float {flt:.2} dB against the input");
        eprintln!("{ch}ch {mode:?} {br}: lag {lag}, float {flt:.2} dB, fixed {fix:.2} dB");
    }
}
