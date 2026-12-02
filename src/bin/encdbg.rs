//! Front-end debug: `encdbg mono.f32 [frames]` dumps (OXOPUS_DBG=1) the
//! intermediate values of the first frames in the libopus OPUS_DBG format.
use oxopus::encoder::{dc_reject_mono, Dbg, Frontend};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let raw = std::fs::read(&a[1]).unwrap();
    let pcm: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let frames: usize = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(1);
    let dbg = Dbg::from_env();
    let mut fe = Frontend::new();
    let mut hp = 0.0f32;
    let mut buf = vec![0.0f32; 960];
    for f in 0..frames {
        dbg.one("frame", 960);
        dc_reject_mono(&pcm[f * 960..(f + 1) * 960], &mut buf, &mut hp);
        let _ = fe.analyze(&buf, 3, &dbg);
    }
}
