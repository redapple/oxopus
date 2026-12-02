//! `encbench in.f32 [reps]`: encode-only throughput (mono, c0, CBR 64k, 20 ms).
use oxopus::encoder::CeltEncoder;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let raw = std::fs::read(&a[1]).unwrap();
    let pcm: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let reps: usize = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(20);
    let frames = pcm.len() / 960;
    let mut best = f64::MAX;
    let mut bytes = 0usize;
    for _ in 0..reps {
        let mut enc = CeltEncoder::new();
        enc.complexity = std::env::var("CX").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        let t = Instant::now();
        for f in 0..frames {
            bytes += enc.encode_packet(&pcm[f * 960..(f + 1) * 960], 64000).len();
        }
        best = best.min(t.elapsed().as_secs_f64());
    }
    let secs = frames as f64 * 0.02;
    println!("{frames} frames, best {:.2} ms, {:.0}x realtime ({bytes} B)", best * 1e3, secs / best);
}
