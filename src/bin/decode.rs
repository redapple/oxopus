//! Decodes an Ogg Opus file (or length-prefixed raw packets with --raw) to
//! interleaved stereo f32le, including pre-skip, like the libopus harness.
//! With --wav24 (Ogg input only) the output is a playable 24-bit 48 kHz WAV instead: the
//! file's channel count, pre-skip and end padding trimmed, header gain applied.
use oxopus::container::ogg;
use oxopus::opus::decoder::{f32_to_i24, OpusDecoder};
use std::io::Write;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let raw = args.iter().any(|a| a == "--raw");
    let files: Vec<&String> = args[1..].iter().filter(|a| !a.starts_with("--")).collect();
    let data = std::fs::read(files[0]).expect("read input");
    let packets: Vec<Vec<u8>> = if raw {
        let mut v = Vec::new();
        let mut p = 0;
        while p + 4 <= data.len() {
            let n = u32::from_le_bytes(data[p..p + 4].try_into().unwrap()) as usize;
            v.push(data[p + 4..p + 4 + n].to_vec());
            p += 4 + n;
        }
        v
    } else {
        ogg::parse(&data).expect("ogg").packets
    };
    let mut dec = OpusDecoder::new();
    dec.set_fast(args.iter().any(|a| a == "--fast"));
    let mut pcm = Vec::with_capacity(packets.len() * 1920);
    for (idx, p) in packets.iter().enumerate() {
        let before = pcm.len();
        if let Err(e) = dec.decode_packet(p, &mut pcm) {
            // Match the harness: a failed packet becomes silence.
            if let Ok((toc, frames)) = oxopus::opus::packet::split(p) {
                pcm.truncate(before);
                pcm.resize(before + 2 * toc.frame_size * frames.len(), 0.0);
            }
            if std::env::var_os("VERBOSE").is_some() {
                eprintln!("pkt {idx}: decode error: {e:?}");
            }
        }
    }
    if args.iter().any(|a| a == "--wav24") {
        assert!(!raw, "--wav24 needs an Ogg Opus input");
        let head = ogg::parse(&data).expect("ogg").head;
        assert!(head.mapping_family == 0 && (1..=2).contains(&head.channels), "only mono and stereo");
        let end = ogg::last_granule(&data).map_or(usize::MAX, |g| g as usize).min(pcm.len() / 2);
        let start = usize::from(head.pre_skip).min(end);
        let out = files.get(1).expect("output path");
        std::fs::write(out, wav24(&pcm[2 * start..2 * end], head.channels, head.output_gain)).expect("write output");
    } else if let Some(out) = files.get(1) {
        let mut f = std::io::BufWriter::new(std::fs::File::create(out).unwrap());
        for s in &pcm {
            f.write_all(&s.to_le_bytes()).unwrap();
        }
    }
}

/// A 24-bit 48 kHz WAV from interleaved stereo f32; `gain_q8` is OpusHead's output gain in dB.
fn wav24(stereo: &[f32], channels: u8, gain_q8: i16) -> Vec<u8> {
    let gain = 10f32.powf(f32::from(gain_q8) / (20.0 * 256.0));
    let ch = u32::from(channels);
    let len = stereo.len() as u32 / 2 * ch * 3;
    let mut out = b"RIFF".to_vec();
    out.extend((36 + len + (len & 1)).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend(1u16.to_le_bytes());
    out.extend(u16::from(channels).to_le_bytes());
    out.extend(48000u32.to_le_bytes());
    out.extend((48000 * ch * 3).to_le_bytes());
    out.extend((ch as u16 * 3).to_le_bytes());
    out.extend(24u16.to_le_bytes());
    out.extend(b"data");
    out.extend(len.to_le_bytes());
    let mut put = |x: f32| {
        let v = f32_to_i24(x * gain).clamp(-8_388_608, 8_388_607);
        out.extend(&v.to_le_bytes()[..3]);
    };
    for f in stereo.as_chunks::<2>().0 {
        if channels == 1 {
            put(0.5 * (f[0] + f[1]));
        } else {
            put(f[0]);
            put(f[1]);
        }
    }
    if len & 1 == 1 {
        out.push(0);
    }
    out
}
