//! `encpkts in.f32 out.pkts channels bitrate complexity frame_ms [vbr|cvbr]`
//!
//! Same command line and output as `tools/enc_ref.c` (libopus), so the two
//! `.pkts` files can be compared with `cmp`. Input is 48 kHz interleaved f32le;
//! output is u32le length + packet per frame. A trailing partial frame is
//! dropped, like enc_ref. Default is CBR; any 7th argument other than `cvbr`
//! selects VBR.
use oxopus::encoder::CeltEncoder;
use std::io::Write;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 7 {
        eprintln!("usage: {} in.f32 out.pkts channels bitrate complexity frame_ms [vbr|cvbr]", a[0]);
        std::process::exit(2);
    }
    let ch: usize = a[3].parse().expect("channels");
    let bitrate: i32 = a[4].parse().expect("bitrate");
    let cx: i32 = a[5].parse().expect("complexity");
    let ms: f64 = a[6].parse().expect("frame_ms");
    let fs = (48000.0 * ms / 1000.0 + 0.5) as usize;
    if !(ch == 1 || ch == 2) || fs == 0 {
        eprintln!("unsupported channels/frame size");
        std::process::exit(2);
    }
    let raw = std::fs::read(&a[1]).unwrap_or_else(|e| {
        eprintln!("{}: {e}", a[1]);
        std::process::exit(1)
    });
    let pcm: Vec<f32> = raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut enc = CeltEncoder::with_channels(ch);
    enc.complexity = cx;
    enc.vbr = match a.get(7).map(|s| s.as_str()) {
        None => None,
        Some("cvbr") => Some(true),
        Some(_) => Some(false),
    };
    let mut out = std::io::BufWriter::new(std::fs::File::create(&a[2]).expect("out"));
    let n = pcm.len() / ch;
    // ENCPKTS_HOURS=h loops the input until h hours of audio are encoded
    // (long-run robustness; not for parity with enc_ref).
    let want_frames = std::env::var("ENCPKTS_HOURS")
        .ok()
        .map(|h| (h.parse::<f64>().expect("ENCPKTS_HOURS") * 3600.0 * 48000.0 / fs as f64) as u64);
    let mut frames = 0u64;
    let mut p = 0;
    loop {
        if p + fs > n {
            if want_frames.is_some_and(|w| frames < w) && n >= fs {
                p = 0;
            } else {
                break;
            }
        }
        if want_frames.is_some_and(|w| frames >= w) {
            break;
        }
        let pkt = enc.encode_packet(&pcm[p * ch..(p + fs) * ch], bitrate);
        out.write_all(&(pkt.len() as u32).to_le_bytes()).unwrap();
        out.write_all(&pkt).unwrap();
        frames += 1;
        p += fs;
    }
    out.flush().unwrap();
    eprintln!("{frames} frames");
}
