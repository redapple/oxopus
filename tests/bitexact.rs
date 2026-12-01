//! Output must be bit-identical to libopus (float build, OPUS_DISABLE_INTRINSICS,
//! no FLOAT_APPROX). Hashes are FNV-1a over the f32le output of
//! `opus_decode_float` on a stereo 48 kHz decoder (tools/refdec.c).

use celtdec::{decoder::CeltDecoder, ogg};

fn fnv1a(pcm: &[f32]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for s in pcm {
        for b in s.to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
    }
    h
}

fn check(name: &str, samples: usize, expect: u64) {
    let data = std::fs::read(format!("{}/tests/data/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap();
    let ogg = ogg::parse(&data).unwrap();
    let mut dec = CeltDecoder::new();
    let mut pcm = Vec::new();
    for p in &ogg.packets {
        dec.decode_packet(p, &mut pcm).unwrap();
    }
    assert_eq!(pcm.len(), samples, "{name}: length");
    assert_eq!(fnv1a(&pcm), expect, "{name}: output differs from libopus");
}

#[test]
fn stereo_64k_20ms() {
    check("stereo64.opus", 577920, 0xaeea2f754d6d0d37);
}

#[test]
fn mono_24k_5ms_lowdelay() {
    check("mono24_5ms.opus", 384480, 0xe576ed8dfd3e2981);
}

#[test]
fn wideband_160k_60ms_code3() {
    check("wb160_60ms.opus", 385920, 0x697c15b8549a515a);
}

/// Fast mode is not bit-exact, but must stay within a few ulp of libopus:
/// check it against exact mode (which is libopus-identical) at > 120 dB SNR.
#[test]
fn fast_mode_close_to_exact() {
    let data = std::fs::read(format!(
        "{}/tests/data/stereo64.opus",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap();
    let ogg = ogg::parse(&data).unwrap();
    let (mut e, mut f) = (CeltDecoder::new(), CeltDecoder::new());
    f.set_fast(true);
    let (mut pe, mut pf) = (Vec::new(), Vec::new());
    for p in &ogg.packets {
        e.decode_packet(p, &mut pe).unwrap();
        f.decode_packet(p, &mut pf).unwrap();
    }
    let (mut sig, mut err) = (0f64, 0f64);
    for (a, b) in pe.iter().zip(&pf) {
        sig += (*a as f64).powi(2);
        err += (*a as f64 - *b as f64).powi(2);
    }
    let snr = 10.0 * (sig / err.max(1e-300)).log10();
    assert!(snr > 120.0, "fast mode SNR {snr:.1} dB");
}
