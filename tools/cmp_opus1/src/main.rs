// dec <which> file.pkts reps [out.f32] ; enc <which> in.f32 ch bitrate cx cbr|vbr|cvbr reps [out.pkts]
// enc application: audio, or restricted low delay with OPUS_APP=rld
// which: oxopus | opus1; OXOPUS_FAST=1 runs oxopus in fast mode (decoder and encoder, not bit-exact)
use std::io::Write;
use std::num::NonZeroU32;
use std::time::Instant;

fn load(p: &str) -> Vec<Vec<u8>> {
    let d = std::fs::read(p).unwrap();
    let (mut v, mut i) = (Vec::new(), 0);
    while i + 4 <= d.len() {
        let n = u32::from_le_bytes(d[i..i + 4].try_into().unwrap()) as usize;
        v.push(d[i + 4..i + 4 + n].to_vec());
        i += 4 + n;
    }
    v
}

fn dec(a: &[String]) {
    let (which, file, reps) = (&a[2], &a[3], a[4].parse::<usize>().unwrap());
    let pk = load(file);
    let mut best = f64::MAX;
    let mut pcm: Vec<f32> = Vec::new();
    let mut errs = 0usize;
    let mut buf = vec![0f32; 5760 * 2];
    // collect the PCM only when it is written out: the timed loop matches `bench` and bench_libopus.c
    let keep = a.get(5).is_some();
    let mut samples = 0usize;
    for _ in 0..reps {
        pcm.clear();
        errs = 0;
        samples = 0;
        let t = Instant::now();
        match which.as_str() {
            "oxopus" => {
                let mut d = oxopus::opus::decoder::OpusDecoder::new();
                d.set_fast(std::env::var_os("OXOPUS_FAST").is_some());
                for p in &pk {
                    match d.decode_packet_into(p, &mut buf) {
                        Ok(n) => { samples += n; if keep { pcm.extend_from_slice(&buf[..2 * n]) } }
                        Err(_) => errs += 1,
                    }
                }
            }
            "opus1" => {
                let mut d = opus1::OpusDecoder::new(opus1::SampleRate::Hz48000, opus1::Channels::Stereo).unwrap();
                for p in &pk {
                    match d.decode(p, 5760, &mut buf) {
                        Ok(n) => { samples += n; if keep { pcm.extend_from_slice(&buf[..2 * n]) } }
                        Err(_) => errs += 1,
                    }
                }
            }
            _ => panic!("unknown decoder"),
        }
        best = best.min(t.elapsed().as_secs_f64());
    }
    println!("{:8} {:9.3} ms  ({:.0}x realtime) errs={}", which, best * 1e3, samples as f64 / 48000.0 / best, errs);
    if let Some(o) = a.get(5) {
        let mut f = std::io::BufWriter::new(std::fs::File::create(o).unwrap());
        for s in &pcm { f.write_all(&s.to_le_bytes()).unwrap(); }
    }
}

enum Enc { Ox(oxopus::opus::encoder::OpusEncoder), O1(Box<opus1::OpusEncoder>) }

fn enc(a: &[String]) {
    let which = a[2].as_str();
    let raw = std::fs::read(&a[3]).unwrap();
    let pcm: Vec<f32> = raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
    let ch: usize = a[4].parse().unwrap();
    let bitrate: i32 = a[5].parse().unwrap();
    let cx: u8 = a[6].parse().unwrap();
    let (vbr, cvbr) = match a[7].as_str() { "vbr" => (true, false), "cvbr" => (true, true), _ => (false, false) };
    let reps: usize = a[8].parse().unwrap();
    let n = pcm.len() / ch;
    let rld = std::env::var("OPUS_APP").is_ok_and(|v| v == "rld");
    let (mut best, mut bytes) = (f64::MAX, 0usize);
    for r in 0..reps {
        let mut e = match which {
            "oxopus" => {
                use oxopus::opus::encoder::*;
                let rate_mode = if !vbr { RateMode::Cbr } else if cvbr { RateMode::Cvbr } else { RateMode::Vbr };
                let cfg = EncoderConfig { channels: ch, bitrate: Bitrate::Bits(bitrate), complexity: cx as i32, rate_mode, lsb_depth: 24 };
                let mut e = OpusEncoder::new(cfg).unwrap();
                e.set_application(if rld { Application::RestrictedLowDelay } else { Application::Audio });
                if std::env::var_os("OXOPUS_FAST").is_some() && !e.set_fast(true) {
                    panic!("OXOPUS_FAST: fast mode needs AVX2+FMA or NEON");
                }
                Enc::Ox(e)
            }
            "opus1" => {
                let c = if ch == 2 { opus1::Channels::Stereo } else { opus1::Channels::Mono };
                let app = if rld { opus1::Application::RestrictedLowDelay } else { opus1::Application::Audio };
                let mut e = Box::new(opus1::OpusEncoder::new(opus1::SampleRate::Hz48000, c, app).unwrap());
                e.set_bitrate(opus1::Bitrate::BitsPerSecond(NonZeroU32::new(bitrate as u32).unwrap()));
                e.set_complexity(cx).unwrap();
                e.set_vbr(vbr);
                e.set_vbr_constraint(cvbr);
                Enc::O1(e)
            }
            _ => panic!("unknown encoder"),
        };
        let mut out = if r == 0 { a.get(9).map(|p| std::io::BufWriter::new(std::fs::File::create(p).unwrap())) } else { None };
        let mut buf = [0u8; 4000];
        bytes = 0;
        let t = Instant::now();
        let mut p = 0;
        while p + 960 <= n {
            let fr = &pcm[p * ch..(p + 960) * ch];
            let len = match &mut e {
                Enc::Ox(e) => e.encode_float(fr, &mut buf).unwrap(),
                Enc::O1(e) => e.encode(fr, 960, &mut buf).unwrap(),
            };
            bytes += len;
            if let Some(o) = out.as_mut() { o.write_all(&(len as u32).to_le_bytes()).unwrap(); o.write_all(&buf[..len]).unwrap(); }
            p += 960;
        }
        best = best.min(t.elapsed().as_secs_f64());
    }
    println!("{:8} {:.1} ms {:.0}x {bytes} B", which, best * 1e3, (n as f64 / 48000.0) / best);
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a[1].as_str() { "dec" => dec(&a), "enc" => enc(&a), _ => panic!() }
}
