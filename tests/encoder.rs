#![allow(clippy::chunks_exact_to_as_chunks)] // keep MSRV low
//! Encoder regression: packets must be byte-identical with plain-C float
//! libopus (`tools/enc_ref.c`, RESTRICTED_LOWDELAY, CBR). Expected `.pkts`
//! come from libopus, never from this encoder.

use oxopus::encoder::CeltEncoder;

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
    std::fs::read(path)
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn mono_c0_cbr_20ms_64k() {
    let pcm = read_f32("tests/data/enc_mono_40f.f32");
    let want = read_pkts("tests/data/enc_mono_c0_64k.pkts");
    let mut enc = CeltEncoder::new();
    for (k, w) in want.iter().enumerate() {
        let got = enc.encode_packet(&pcm[k * 960..(k + 1) * 960], 64000);
        assert_eq!(&got, w, "packet {k}");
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
    let mut enc = CeltEncoder::with_channels(ch);
    enc.complexity = complexity;
    enc.vbr = vbr;
    assert!(!want.is_empty());
    for (k, w) in want.iter().enumerate() {
        let got = enc.encode_packet(&pcm[k * frame * ch..(k + 1) * frame * ch], bitrate);
        assert_eq!(&got, w, "packet {k}");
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
