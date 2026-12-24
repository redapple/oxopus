//! `encode in.f32 out.opus [bitrate=64000] [cx=9] [cbr|vbr|cvbr=vbr] [ch=2]`:
//! 48 kHz interleaved f32le -> Ogg Opus (CELT-only, 20 ms frames). Prints the
//! pure encode time (container writing excluded).
use oxopus::opus::encoder::{Bitrate, EncoderConfig, OpusEncoder, RateMode};
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let raw = std::fs::read(&a[1]).unwrap();
    let bitrate: i32 = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(64000);
    let cx: i32 = a.get(4).map(|s| s.parse().unwrap()).unwrap_or(9);
    let mode = a.get(5).map(|s| s.as_str()).unwrap_or("vbr");
    let ch: usize = a.get(6).map(|s| s.parse().unwrap()).unwrap_or(2);
    let mut pcm: Vec<f32> =
        raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let total = pcm.len() / ch;
    let frames = total.div_ceil(960);
    pcm.resize(frames * 960 * ch, 0.0);

    let rate_mode = match mode {
        "vbr" => RateMode::Vbr,
        "cvbr" => RateMode::Cvbr,
        _ => RateMode::Cbr,
    };
    let cfg = EncoderConfig { channels: ch, bitrate: Bitrate::Bits(bitrate), complexity: cx, rate_mode, lsb_depth: 24 };
    let mut enc = OpusEncoder::new(cfg).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2)
    });
    let mut buf = vec![0u8; 4000];
    let t = Instant::now();
    let packets: Vec<Vec<u8>> = (0..frames)
        .map(|f| {
            let n = enc.encode_float(&pcm[f * 960 * ch..(f + 1) * 960 * ch], &mut buf).unwrap();
            buf[..n].to_vec()
        })
        .collect();
    let el = t.elapsed().as_secs_f64();

    let pre_skip = enc.lookahead() as u16;
    let file = oxopus::container::ogg::write_opus(
        &packets,
        960,
        ch as u8,
        pre_skip,
        48000,
        total as u64,
        "oxopus",
        0x6f78_6f70,
    );
    std::fs::write(&a[2], &file).unwrap();
    let bytes: usize = packets.iter().map(|p| p.len()).sum();
    let secs = total as f64 / 48000.0;
    println!(
        "{frames} frames, {secs:.1} s audio, encode {:.1} ms ({:.0}x realtime), {bytes} B payload = {:.1} kb/s",
        el * 1e3,
        secs / el,
        bytes as f64 * 8.0 / secs / 1000.0
    );
}
