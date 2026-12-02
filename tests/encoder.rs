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
    let pcm = read_f32(input);
    let want = read_pkts(want);
    let mut enc = CeltEncoder::new();
    enc.complexity = complexity;
    assert!(!want.is_empty());
    for (k, w) in want.iter().enumerate() {
        let got = enc.encode_packet(&pcm[k * frame..(k + 1) * frame], bitrate);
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
