//! `appbench in.f32 ch bitrate cx audio|rld cbr|vbr|cvbr reps [out.pkts]`: encode-only time,
//! 20 ms frames, best of `reps`. Same arguments and output as `tools/app_bench.c`, so the two
//! can be timed side by side and their packets compared with `cmp`.
use oxopus::opus::encoder::{Application, Bitrate, EncoderConfig, OpusEncoder, RateMode};
use std::io::Write;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 8 {
        eprintln!("usage: appbench in.f32 ch bitrate cx audio|rld cbr|vbr|cvbr reps [out.pkts]");
        std::process::exit(2);
    }
    let raw = std::fs::read(&a[1]).unwrap();
    let pcm: Vec<f32> = raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
    let ch: usize = a[2].parse().unwrap();
    let bitrate: i32 = a[3].parse().unwrap();
    let complexity: i32 = a[4].parse().unwrap();
    let app = if a[5] == "audio" { Application::Audio } else { Application::RestrictedLowDelay };
    let rate_mode = match a[6].as_str() {
        "vbr" => RateMode::Vbr,
        "cvbr" => RateMode::Cvbr,
        _ => RateMode::Cbr,
    };
    let reps: usize = a[7].parse().unwrap();
    let n = pcm.len() / ch;
    let mut best = f64::MAX;
    let mut bytes = 0usize;
    for r in 0..reps {
        let cfg = EncoderConfig { channels: ch, bitrate: Bitrate::Bits(bitrate), complexity, rate_mode, lsb_depth: 24 };
        let mut enc = OpusEncoder::new(cfg).unwrap();
        enc.set_application(app);
        if std::env::var("OXOPUS_STOCK").is_ok_and(|v| !v.is_empty() && v != "0") && !enc.set_stock_x86_kernels(true) {
            eprintln!("OXOPUS_STOCK: stock mode is not available on this CPU (x86-64 needs AVX2+FMA)");
            std::process::exit(2);
        }
        if std::env::var("OXOPUS_SILK_FIXED").is_ok_and(|v| !v.is_empty() && v != "0") {
            enc.set_silk_fixed(true);
        }
        if std::env::var("OXOPUS_FAST").is_ok_and(|v| !v.is_empty() && v != "0") && !enc.set_fast(true) {
            eprintln!("OXOPUS_FAST: fast mode needs AVX2+FMA (x86-64) or NEON (aarch64)");
            std::process::exit(2);
        }
        let mut out =
            if r == 0 { a.get(8).map(|p| std::io::BufWriter::new(std::fs::File::create(p).unwrap())) } else { None };
        let mut buf = [0u8; 4000];
        bytes = 0;
        let t = Instant::now();
        let mut p = 0;
        while p + 960 <= n {
            let len = enc.encode_float(&pcm[p * ch..(p + 960) * ch], &mut buf).unwrap();
            bytes += len;
            if let Some(o) = out.as_mut() {
                o.write_all(&(len as u32).to_le_bytes()).unwrap();
                o.write_all(&buf[..len]).unwrap();
            }
            p += 960;
        }
        best = best.min(t.elapsed().as_secs_f64());
    }
    println!("{:.1} ms {:.0}x {bytes} B", best * 1e3, (n as f64 / 48000.0) / best);
}
