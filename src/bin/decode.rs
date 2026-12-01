//! Decodes an Ogg Opus file (or length-prefixed raw packets with --raw) to
//! interleaved stereo f32le, including pre-skip, like the libopus harness.
use celtdec::{decoder::CeltDecoder, ogg};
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
    let mut dec = CeltDecoder::new();
    dec.set_fast(args.iter().any(|a| a == "--fast"));
    let mut pcm = Vec::with_capacity(packets.len() * 1920);
    for (idx, p) in packets.iter().enumerate() {
        let before = pcm.len();
        if let Err(e) = dec.decode_packet(p, &mut pcm) {
            // Match the harness: a failed packet becomes silence.
            if let Ok((toc, frames)) = celtdec::packet::split(p) {
                pcm.truncate(before);
                pcm.resize(before + 2 * toc.frame_size * frames.len(), 0.0);
            }
            if std::env::var_os("VERBOSE").is_some() {
                eprintln!("pkt {idx}: decode error: {e:?}");
            }
        }
    }
    if let Some(out) = files.get(1) {
        let mut f = std::io::BufWriter::new(std::fs::File::create(out).unwrap());
        for s in &pcm {
            f.write_all(&s.to_le_bytes()).unwrap();
        }
    }
}
