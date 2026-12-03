//! `[CH=2] andump in.f32 [frame_samples]`: runs only the tonality analysis and
//! prints `AnalysisInfo` per frame in the `OPUS_DBG` format of the C reference.
use oxopus::analysis::TonalityAnalysis;

fn hexf(v: f32) -> String {
    format!("{:08x}", v.to_bits())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let raw = std::fs::read(&a[1]).unwrap();
    let pcm: Vec<f32> = raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let n: usize = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(960);
    let ch: usize = std::env::var("CH").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    let mut t = TonalityAnalysis::new();
    for f in 0..pcm.len() / (n * ch) {
        let i = t.run(&pcm[f * n * ch..(f + 1) * n * ch], n, n, ch, 24);
        println!("an_valid: {}", i.valid as i32);
        if i.valid {
            println!("an_tonality: {}", hexf(i.tonality));
            println!("an_slope: {}", hexf(i.tonality_slope));
            println!("an_noisiness: {}", hexf(i.noisiness));
            println!("an_activity: {}", hexf(i.activity));
            println!("an_mprob: {}", hexf(i.music_prob));
            println!("an_mpmin: {}", hexf(i.music_prob_min));
            println!("an_mpmax: {}", hexf(i.music_prob_max));
            println!("an_bw: {}", i.bandwidth);
            println!("an_actp: {}", hexf(i.activity_probability));
            println!("an_mpr: {}", hexf(i.max_pitch_ratio));
            let l: Vec<String> = i.leak_boost.iter().map(|v| v.to_string()).collect();
            println!("an_leak: {}", l.join(" "));
        }
    }
}
