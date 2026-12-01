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
