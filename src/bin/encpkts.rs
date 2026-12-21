//! `encpkts in.f32 out.pkts channels bitrate complexity frame_ms [vbr|cvbr] [max=BYTES] [lsb=BITS] [bw=nb|mb|wb|swb|fb] [fc=1|2] [app=audio|lowdelay] [force=celt|silk|hybrid]`
//!
//! Same command line and output as `tools/enc_ref.c` (libopus), so the two
//! `.pkts` files can be compared with `cmp`. Input is 48 kHz interleaved f32le;
//! output is u32le length + packet per frame. A trailing partial frame is
//! dropped, like enc_ref. Default is CBR; any 7th argument other than `cvbr`
//! selects VBR. `bitrate` may also be `auto` or `max`; `max=` is the output buffer
//! size (default 4000, like enc_ref), `lsb=` the input bit depth (default 24).
use oxopus::opus::encoder::{Application, Bandwidth, Bitrate, EncoderConfig, ForceMode, OpusEncoder, RateMode};
use std::io::Write;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 7 {
        eprintln!(
            "usage: {} in.f32 out.pkts channels bitrate complexity frame_ms [vbr|cvbr] [max=BYTES] [lsb=BITS]",
            a[0]
        );
        std::process::exit(2);
    }
    let ch: usize = a[3].parse().expect("channels");
    let bitrate = match a[4].as_str() {
        "auto" => Bitrate::Auto,
        "max" => Bitrate::Max,
        v => Bitrate::Bits(v.parse().expect("bitrate")),
    };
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
    let mut rate_mode = RateMode::Cbr;
    let (mut max_bytes, mut lsb) = (4000usize, 24i32);
    let mut bw = None;
    let mut force = None;
    let mut fc = None;
    let (mut fmsw, mut fcsw, mut brsw, mut br2) = (0u64, 0u64, 0u64, 0i32);
    let mut app = Application::RestrictedLowDelay;
    for x in &a[7..] {
        match x.as_str() {
            "cvbr" => rate_mode = RateMode::Cvbr,
            "vbr" => rate_mode = RateMode::Vbr,
            _ => match x.split_once('=') {
                Some(("max", v)) => max_bytes = v.parse().expect("max="),
                Some(("lsb", v)) => lsb = v.parse().expect("lsb="),
                Some(("app", v)) => {
                    app = if v == "audio" { Application::Audio } else { Application::RestrictedLowDelay }
                }
                Some(("fmsw", v)) => fmsw = v.parse().expect("fmsw="),
                Some(("fcsw", v)) => fcsw = v.parse().expect("fcsw="),
                Some(("brsw", v)) => {
                    let (n, r) = v.split_once(':').expect("brsw=N:RATE");
                    brsw = n.parse().expect("brsw=");
                    br2 = r.parse().expect("brsw=");
                }
                Some(("fc", v)) => fc = Some(v.parse::<usize>().expect("fc=")),
                Some(("bw", v)) => {
                    bw = Some(match v {
                        "nb" => Bandwidth::Narrowband,
                        "mb" => Bandwidth::Mediumband,
                        "wb" => Bandwidth::Wideband,
                        "swb" => Bandwidth::SuperWideband,
                        _ => Bandwidth::Fullband,
                    })
                }
                Some(("force", v)) => {
                    force = Some(match v {
                        "celt" => ForceMode::Celt,
                        "silk" => ForceMode::Silk,
                        _ => ForceMode::Hybrid,
                    })
                }
                // like enc_ref: any other 7th argument selects VBR
                _ => rate_mode = RateMode::Vbr,
            },
        }
    }
    if fcsw != 0 && fc.is_none() {
        fc = Some(2);
    }
    let cfg = EncoderConfig { channels: ch, bitrate, complexity: cx, rate_mode, lsb_depth: lsb };
    let mut enc = OpusEncoder::new(cfg).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(2)
    });
    enc.set_application(app);
    enc.set_force_mode(force);
    enc.set_trace(std::env::var_os("OXOPUS_DBG").is_some());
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
    if fc.is_some() {
        enc.set_force_channels(fc).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(2)
        });
    }
    if let Some(b) = bw {
        enc.set_bandwidth(b);
    }
    let mut buf = vec![0u8; max_bytes];
    let mut out = std::io::BufWriter::new(std::fs::File::create(&a[2]).expect("out"));
    let n = pcm.len() / ch;
    // ENCPKTS_HOURS=h loops the input until h hours of audio are encoded
    // (long-run robustness; not for parity with enc_ref).
    let want_frames = std::env::var("ENCPKTS_HOURS")
        .ok()
        .map(|h| (h.parse::<f64>().expect("ENCPKTS_HOURS") * 3600.0 * 48000.0 / fs as f64) as u64);
    let mut frames = 0u64;
    let mut alt = false;
    let mut to_celt = false;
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
        let len = match enc.encode_float(&pcm[p * ch..(p + fs) * ch], &mut buf) {
            Ok(len) => len,
            Err(e) => {
                eprintln!("encode: {e}");
                out.flush().unwrap();
                // exit code 3: libopus would have used SILK/hybrid here (sweeps skip those)
                std::process::exit(if e == oxopus::opus::encoder::EncodeError::Unsupported { 3 } else { 1 })
            }
        };
        out.write_all(&(len as u32).to_le_bytes()).unwrap();
        out.write_all(&buf[..len]).unwrap();
        frames += 1;
        p += fs;
        if ch == 2 && fcsw != 0 && frames.is_multiple_of(fcsw) {
            fc = Some(3 - fc.unwrap_or(2));
            enc.set_force_channels(fc).unwrap();
        }
        if fmsw != 0 && frames.is_multiple_of(fmsw) {
            to_celt = !to_celt;
            enc.set_force_mode(if to_celt { Some(ForceMode::Celt) } else { force });
        }
        if brsw != 0 && frames.is_multiple_of(brsw) {
            alt = !alt;
            enc.set_bitrate(if alt { Bitrate::Bits(br2) } else { bitrate }).unwrap();
        }
    }
    out.flush().unwrap();
    eprintln!("{frames} frames");
}
