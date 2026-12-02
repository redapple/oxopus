//! Encoder debug: `encdbg mono.f32 [frames] [nbytes]` encodes frames and dumps
//! (OXOPUS_DBG=1) intermediate values in the libopus OPUS_DBG format.
use oxopus::encoder::CeltEncoder;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let raw = std::fs::read(&a[1]).unwrap();
    let pcm: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let frames: usize = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(1);
    let nbytes: usize = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(159);
    let mut outf = a.get(4).map(|p| std::io::BufWriter::new(std::fs::File::create(p).unwrap()));
    use std::io::Write;
    let fsz: usize = a.get(5).map(|s| s.parse().unwrap()).unwrap_or(960);
    let bitrate: i32 = a.get(6).map(|s| s.parse().unwrap()).unwrap_or(64000);
    let frames = if a.len() > 5 { pcm.len() / fsz } else { frames };
    let mut enc = CeltEncoder::new();
    enc.complexity = std::env::var("CX").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    for f in 0..frames {
        let _ = nbytes;
        let out = enc.encode_packet(&pcm[f * fsz..(f + 1) * fsz], bitrate);
        if let Some(w) = &mut outf { w.write_all(&(out.len() as u32).to_le_bytes()).unwrap(); w.write_all(&out).unwrap(); }
    }
}
