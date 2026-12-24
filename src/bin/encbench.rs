//! `[CH=2] [CX=n] [VBR=vbr|cvbr] encbench in.f32 [reps]`: encode-only throughput (CBR, 64 kb/s per channel, 20 ms).
use oxopus::opus::encoder::{Bitrate, EncoderConfig, OpusEncoder, RateMode};
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let raw = std::fs::read(&a[1]).unwrap();
    let pcm: Vec<f32> = raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let reps: usize = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(20);
    let ch: usize = std::env::var("CH").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    let frames = pcm.len() / (960 * ch);
    let mut best = f64::MAX;
    let mut bytes = 0usize;
    for _ in 0..reps {
        let rate_mode = match std::env::var("VBR").as_deref() {
            Ok("vbr") => RateMode::Vbr,
            Ok("cvbr") => RateMode::Cvbr,
            _ => RateMode::Cbr,
        };
        let complexity = std::env::var("CX").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        let cfg = EncoderConfig {
            channels: ch,
            bitrate: Bitrate::Bits(64000 * ch as i32),
            complexity,
            rate_mode,
            lsb_depth: 24,
        };
        let mut enc = OpusEncoder::new(cfg).unwrap();
        let mut buf = [0u8; 4000];
        let t = Instant::now();
        for f in 0..frames {
            bytes += enc.encode_float(&pcm[f * 960 * ch..(f + 1) * 960 * ch], &mut buf).unwrap();
        }
        best = best.min(t.elapsed().as_secs_f64());
    }
    let secs = frames as f64 * 0.02;
    println!("{frames} frames, best {:.2} ms, {:.0}x realtime ({bytes} B)", best * 1e3, secs / best);
}
