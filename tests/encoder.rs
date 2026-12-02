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
