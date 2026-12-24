//! Encoder debug: `CH=2 encdbg in.f32 [frames] [nbytes] ...` (CH = channels, default 1) encodes frames and dumps
//! (OXOPUS_DBG=1) intermediate values in the libopus OPUS_DBG format.
use oxopus::opus::encoder::{Bitrate, EncoderConfig, OpusEncoder, RateMode};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let raw = std::fs::read(&a[1]).unwrap();
    let pcm: Vec<f32> = raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let frames: usize = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(1);
    let nbytes: usize = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(159);
    let mut outf = a.get(4).map(|p| std::io::BufWriter::new(std::fs::File::create(p).unwrap()));
    use std::io::Write;
    let fsz: usize = a.get(5).map(|s| s.parse().unwrap()).unwrap_or(960);
    let bitrate: i32 = a.get(6).map(|s| s.parse().unwrap()).unwrap_or(64000);
    let ch: usize = std::env::var("CH").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    let frames = if a.len() > 5 { pcm.len() / (fsz * ch) } else { frames };
    // VBR=vbr | cvbr selects the rate control (default CBR).
    let rate_mode = match std::env::var("VBR").as_deref() {
        Ok("vbr") => RateMode::Vbr,
        Ok("cvbr") => RateMode::Cvbr,
        _ => RateMode::Cbr,
    };
    let complexity = std::env::var("CX").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let cfg = EncoderConfig { channels: ch, bitrate: Bitrate::Bits(bitrate), complexity, rate_mode, lsb_depth: 24 };
    let mut enc = OpusEncoder::new(cfg).unwrap();
    if std::env::var("APP").as_deref() == Ok("audio") {
        enc.set_application(oxopus::opus::encoder::Application::Audio);
    }
    if let Some(fc) = std::env::var("FC").ok().and_then(|s| s.parse().ok()) {
        enc.set_force_channels(Some(fc)).unwrap();
    }
    if std::env::var("OXOPUS_STOCK").is_ok_and(|v| !v.is_empty() && v != "0") && !enc.set_stock_x86_kernels(true) {
        eprintln!("OXOPUS_STOCK: stock mode is not available on this CPU");
        std::process::exit(2);
    }
    enc.set_trace(std::env::var_os("OXOPUS_DBG").is_some());
    let mut buf = vec![0u8; 4000];
    for f in 0..frames {
        let _ = nbytes;
        let n = enc.encode_float(&pcm[f * fsz * ch..(f + 1) * fsz * ch], &mut buf).unwrap();
        if let Some(w) = &mut outf {
            w.write_all(&(n as u32).to_le_bytes()).unwrap();
            w.write_all(&buf[..n]).unwrap();
        }
    }
}
