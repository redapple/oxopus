//! Decodes an Ogg Opus file (or length-prefixed raw packets with --raw) to
//! interleaved stereo f32le, including pre-skip, like the libopus harness.
//! A development tool: `oxdec` writes files to listen to.
use oxopus::container::ogg;
use oxopus::opus::decoder::OpusDecoder;
use std::io::{BufWriter, Write};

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
    // Samples per channel a packet stands for, also when its audio does not decode.
    let duration = |p: &[u8]| oxopus::opus::packet::split(p).map_or(0, |(toc, frames)| toc.frame_size * frames.len());
    let mut out =
        files.get(1).map(|path| BufWriter::with_capacity(1 << 16, std::fs::File::create(path).expect("create output")));
    let (mut pcm, mut bytes) = (Vec::new(), Vec::new());
    for (idx, p) in packets.iter().enumerate() {
        pcm.clear();
        if let Err(e) = dec.decode_packet(p, &mut pcm) {
            // Match the harness: a failed packet becomes silence.
            pcm.clear();
            pcm.resize(2 * duration(p), 0.0);
            if std::env::var_os("VERBOSE").is_some() {
                eprintln!("pkt {idx}: decode error: {e:?}");
            }
        }
        if let Some(out) = &mut out {
            bytes.clear();
            bytes.extend(pcm.iter().flat_map(|s| s.to_le_bytes()));
            out.write_all(&bytes).expect("write output");
        }
    }
    if let Some(mut out) = out {
        out.flush().expect("write output");
    }
}
