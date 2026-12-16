//! oxenc's Ogg Opus writer against opusenc (opus-tools 0.2, libopusenc 0.3,
//! plain-C libopus 1.6.1, x86-64). The input is generated with integer
//! arithmetic only, so the expected values could be made by feeding the same
//! samples, as a 16-bit WAV, to `opusenc --serial 1 --bitrate K <mode> --comp N`:
//! FNV-1a 64 of every page but page 1 (OpusTags, which differs by design).
//! `tools/oxenc_fixture.py` regenerates the expected values.

use oxopus::opus::encoder::RateMode;
use oxopus::opusenc::writer::{OggOpusWriter, WriterConfig};

/// 3 s of two triangle waves plus LCG noise, gated off for 250 ms every 1.25 s.
fn gen(rate: u32, ch: usize) -> Vec<f32> {
    let n = rate as usize * 3;
    let mut st: u32 = 1;
    let mut out = Vec::with_capacity(n * ch);
    for i in 0..n {
        st = st.wrapping_mul(1103515245).wrapping_add(12345);
        let noise = ((st >> 16) & 0x3fff) as i32 - 8192;
        let t = (i * 37 % 4000) as i32;
        let tri = if t < 2000 { t } else { 4000 - t } - 1000;
        let t2 = (i * 53 % 3000) as i32;
        let tri2 = if t2 < 1500 { t2 } else { 3000 - t2 } - 750;
        let gate = if (i / (rate as usize / 4)) % 5 == 3 { 0 } else { 1 };
        let l = gate * (tri * 8 + noise.div_euclid(4));
        let r = gate * (tri2 * 10 - noise.div_euclid(8));
        out.push(l as i16 as f32 / 32768.0);
        if ch == 2 {
            out.push(r as i16 as f32 / 32768.0);
        }
    }
    out
}

fn pages(d: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < d.len() {
        assert_eq!(&d[i..i + 4], b"OggS");
        let ns = d[i + 26] as usize;
        let n = 27 + ns + d[i + 27..i + 27 + ns].iter().map(|&x| x as usize).sum::<usize>();
        out.push(&d[i..i + n]);
        i += n;
    }
    out
}

fn fnv(pages: &[&[u8]]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for (k, p) in pages.iter().enumerate() {
        if k == 1 {
            continue;
        }
        for &b in *p {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
    }
    h
}

#[test]
fn oxenc_matches_opusenc() {
    let cases = [
        (44100, 2, 96000, RateMode::Vbr, 10, 6, 0xcb377397821fcc42u64),
        (44100, 1, 64000, RateMode::Cbr, 5, 6, 0xe45a205afe1fd4ce),
        (48000, 2, 128000, RateMode::Cvbr, 10, 6, 0x32344ca188989d40),
        (48000, 1, 32000, RateMode::Vbr, 0, 6, 0x01bb88e12fb08402),
    ];
    for (rate, ch, bitrate, mode, cx, npages, want) in cases {
        let pcm = gen(rate, ch);
        let cfg = WriterConfig {
            rate,
            channels: ch,
            bitrate,
            rate_mode: mode,
            complexity: cx,
            lsb_depth: 16,
            serial: 1,
            muxing_delay: 48000,
            comment_padding: 512,
            output_gain: 0,
            vendor: "oxopus test".into(),
            comments: vec![],
        };
        let mut w = OggOpusWriter::new(Vec::new(), cfg).unwrap();
        for c in pcm.chunks(960 * ch) {
            w.write_float(c).unwrap();
        }
        let out = w.finish().unwrap();
        let p = pages(&out);
        assert_eq!((p.len(), fnv(&p)), (npages, want), "{rate} Hz, {ch} ch, {bitrate} b/s, {mode:?}, c{cx}");
    }
}
