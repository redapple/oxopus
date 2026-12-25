//! Times FLAC decoding from memory: `flacbench in.flac reps`. Same arguments and output as
//! `tools/flac_bench.c` (libFLAC): best time and a hash of the interleaved samples.
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&args[1]).expect("read input");
    let reps: u32 = args[2].parse().expect("reps");
    let mut best = f64::INFINITY;
    let mut last = None;
    for _ in 0..reps.max(1) {
        drop(last.take());
        let t = Instant::now();
        let flac = oxopus::flac::decode(&data).unwrap_or_else(|e| {
            eprintln!("decode: {e}");
            std::process::exit(1)
        });
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
        last = Some(flac);
    }
    let f = last.unwrap();
    let hash =
        f.interleaved.iter().fold(0xcbf29ce484222325u64, |h, &s| (h ^ s as u32 as u64).wrapping_mul(0x100000001b3));
    println!(
        "{best:.1} ms  {} bit {} Hz {} ch  samples={} hash={hash:016x}",
        f.bits_per_sample,
        f.sample_rate,
        f.channels,
        f.interleaved.len()
    );
}
