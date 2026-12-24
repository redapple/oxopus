//! Dependency-free mutation fuzzer for the targets in `oxopus::fuzzing`, for
//! machines without nightly Rust or cargo-fuzz (the `fuzz/` crate runs the
//! same targets under libFuzzer in CI).
//!
//!     fuzzlite TARGET SECONDS [SEED] [--repro FILE]
//!
//! Inputs: mutations of seed inputs built from `tests/data` (real packets and
//! Ogg files), plus random bytes. A panic writes the input to
//! `fuzz-crash-TARGET-N.bin` and exits with 1; `--repro FILE` reruns one input.

use oxopus::fuzzing::TARGETS;
use std::panic;
use std::time::{Duration, Instant};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next() % n as u64) as usize
        }
    }
}

/// Seed inputs for each target from the regression data in tests/data.
fn seeds(target: &str) -> Vec<Vec<u8>> {
    let mut packets: Vec<Vec<u8>> = Vec::new();
    let mut files: Vec<Vec<u8>> = Vec::new();
    if let Ok(rd) = std::fs::read_dir("tests/data") {
        let mut paths: Vec<_> = rd.flatten().map(|e| e.path()).collect();
        paths.sort();
        for p in paths {
            let Ok(d) = std::fs::read(&p) else { continue };
            match p.extension().and_then(|e| e.to_str()) {
                Some("pkts") => {
                    let mut i = 0;
                    while i + 4 <= d.len() && packets.len() < 20_000 {
                        let n = u32::from_le_bytes([d[i], d[i + 1], d[i + 2], d[i + 3]]) as usize;
                        if i + 4 + n > d.len() {
                            break;
                        }
                        packets.push(d[i + 4..i + 4 + n].to_vec());
                        i += 4 + n;
                    }
                }
                Some("opus") => {
                    if let Ok(f) = oxopus::container::ogg::parse(&d) {
                        packets.extend(f.packets.into_iter().skip(2).take(2000));
                    }
                    files.push(d[..d.len().min(16384)].to_vec());
                }
                _ => {}
            }
        }
    }
    let mut out = Vec::new();
    match target {
        "decode_packet" => {
            // runs of consecutive packets, as [len u8][payload] (packets <= 255 bytes)
            let short: Vec<&Vec<u8>> = packets.iter().filter(|p| p.len() <= 255).collect();
            for (k, run) in short.chunks(8).enumerate().take(4000) {
                let mut s = vec![(k % 4) as u8];
                for p in run {
                    s.push(p.len() as u8);
                    s.extend_from_slice(p);
                }
                out.push(s);
            }
        }
        "ogg_parse" => out = files,
        _ => {}
    }
    if out.is_empty() {
        out.push(vec![0; 64]);
    }
    out
}

fn mutate(rng: &mut Rng, pool: &[Vec<u8>], max_len: usize) -> Vec<u8> {
    if rng.below(8) == 0 {
        let n = rng.below(max_len);
        return (0..n).map(|_| rng.next() as u8).collect();
    }
    let mut v = pool[rng.below(pool.len())].clone();
    for _ in 0..1 + rng.below(8) {
        let len = v.len();
        match rng.below(7) {
            0 if len > 0 => {
                let i = rng.below(len);
                v[i] ^= 1 << rng.below(8);
            }
            1 if len > 0 => {
                let i = rng.below(len);
                v[i] = rng.next() as u8;
            }
            2 if len > 0 => {
                let i = rng.below(len);
                v[i] = [0u8, 0xff, 0x7f, 0x80, 1][rng.below(5)];
            }
            3 => v.truncate(rng.below(len + 1)),
            4 => {
                let o = &pool[rng.below(pool.len())];
                if !o.is_empty() {
                    let a = rng.below(o.len());
                    let b = a + rng.below(o.len() - a + 1);
                    let at = rng.below(len + 1);
                    v.splice(at..at, o[a..b].iter().copied());
                }
            }
            5 if len > 0 => {
                // repeat a chunk
                let a = rng.below(len);
                let b = (a + 1 + rng.below(64)).min(len);
                let chunk = v[a..b].to_vec();
                v.splice(b..b, chunk);
            }
            _ => {
                for _ in 0..rng.below(16) {
                    v.push(rng.next() as u8);
                }
            }
        }
    }
    v.truncate(max_len);
    v
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: fuzzlite TARGET SECONDS [SEED] [--repro FILE]; targets: {:?}", TARGETS.map(|t| t.0));
        std::process::exit(2);
    }
    let Some(&(name, f)) = TARGETS.iter().find(|t| t.0 == args[1]) else {
        eprintln!("unknown target {}", args[1]);
        std::process::exit(2);
    };
    if let Some(i) = args.iter().position(|a| a == "--repro") {
        let data = std::fs::read(&args[i + 1]).expect("repro file");
        f(&data);
        println!("no panic");
        return;
    }
    let secs: u64 = args[2].parse().expect("seconds");
    let seed: u64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(0x9e37_79b9_7f4a_7c15);
    let mut rng = Rng(seed | 1);
    let mut pool = seeds(name);
    // encode/oggopus inputs are mostly sample data; longer inputs reach more frames.
    let max_len = match name {
        "encode" => 64 * 1024,
        "oggopus" => 48 * 1024,
        "ogg_parse" => 32 * 1024,
        _ => 8192,
    };
    panic::set_hook(Box::new(|_| {}));
    let t0 = Instant::now();
    let (mut execs, mut last) = (0u64, Instant::now());
    while t0.elapsed() < Duration::from_secs(secs) {
        let input = mutate(&mut rng, &pool, max_len);
        let r = panic::catch_unwind(|| f(&input));
        execs += 1;
        if let Err(e) = r {
            let msg = e
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            let path = format!("fuzz-crash-{name}-{execs}.bin");
            std::fs::write(&path, &input).unwrap();
            eprintln!("PANIC after {execs} execs: {msg}\ninput saved to {path}");
            std::process::exit(1);
        }
        // keep a few random new inputs as seeds (no coverage feedback, just variety)
        if pool.len() < 20_000 && rng.below(64) == 0 {
            pool.push(input);
        }
        if last.elapsed() > Duration::from_secs(60) {
            eprintln!("{name}: {execs} execs, {:.0} s", t0.elapsed().as_secs_f64());
            last = Instant::now();
        }
    }
    println!("{name}: {execs} execs in {secs} s, no panic");
}
