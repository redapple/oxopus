//! Decode-only throughput: decodes the file `reps` times from memory.
use celtdec::{decoder::CeltDecoder, ogg};
use std::time::Instant;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let reps: usize = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(20);
    let data = std::fs::read(&args[1]).unwrap();
    let pk: Vec<Vec<u8>> = if args[1].ends_with(".pkts") {
        // Length-prefixed raw packets (tools/ogg2pkts.py).
        let mut v = Vec::new();
        let mut p = 0;
        while p + 4 <= data.len() {
            let n = u32::from_le_bytes(data[p..p + 4].try_into().unwrap()) as usize;
            v.push(data[p + 4..p + 4 + n].to_vec());
            p += 4 + n;
        }
        v
    } else {
        ogg::parse(&data).unwrap().packets
    };
    let mut pcm = vec![0f32; 2 * 5760];
    let mut best = f64::MAX;
    let mut samples = 0;
    for _ in 0..reps {
        let mut dec = CeltDecoder::new();
        dec.set_fast(std::env::var_os("CELTDEC_FAST").is_some());
        let t = Instant::now();
        samples = 0;
        for p in &pk {
            samples += dec.decode_packet_into(p, &mut pcm).unwrap();
        }
        best = best.min(t.elapsed().as_secs_f64());
    }
    println!(
        "rust  {:.3} ms  ({:.0}x realtime)",
        best * 1e3,
        samples as f64 / 48000.0 / best
    );
}
