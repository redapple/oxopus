use std::io::Write;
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
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (which, file, reps) = (&a[1], &a[2], a[3].parse::<usize>().unwrap());
    let out = a.get(4);
    let pk = load(file);
    let mut best = f64::MAX;
    let mut pcm: Vec<f32> = Vec::new();
    let mut errs = 0usize;
    for r in 0..reps {
        pcm.clear();
        errs = 0;
        let t = Instant::now();
        match which.as_str() {
            "oxopus" => {
                let mut d = oxopus::opus::decoder::OpusDecoder::new();
                for p in &pk { if d.decode_packet(p, &mut pcm).is_err() { errs += 1; } }
            }
            "opusrs" => {
                let mut d = opus_rs::OpusDecoder::new(48000, 2).unwrap();
                let mut buf = vec![0f32; 5760 * 2];
                for p in &pk {
                    match d.decode(p, 5760, &mut buf) {
                        Ok(n) => pcm.extend_from_slice(&buf[..2 * n]),
                        Err(_) => errs += 1,
                    }
                }
            }
            "oxideav" => {
                let mut d = oxideav_opus::OpusDecoder::new();
                for p in &pk {
                    match d.decode_packet(p) {
                        Ok(au) => {
                            if au.channels == 2 { pcm.extend(au.pcm.iter().map(|&s| s as f32 / 32768.0)); }
                            else { for &s in &au.pcm { let f = s as f32 / 32768.0; pcm.push(f); pcm.push(f); } }
                        }
                        Err(_) => errs += 1,
                    }
                }
            }
            _ => panic!(),
        }
        let e = t.elapsed().as_secs_f64();
        if e < best { best = e; }
        let _ = r;
    }
    println!("{:8} {:9.3} ms  ({:.0}x realtime) errs={}", which, best * 1e3, pcm.len() as f64 / 2.0 / 48000.0 / best, errs);
    if let Some(o) = out {
        let mut f = std::io::BufWriter::new(std::fs::File::create(o).unwrap());
        for s in &pcm { f.write_all(&s.to_le_bytes()).unwrap(); }
    }
}
