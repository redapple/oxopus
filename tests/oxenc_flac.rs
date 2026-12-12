//! `oxenc` on a FLAC file must write the same bytes as on a WAV holding the same decoded audio
//! (opusenc's FLAC reader scales by 2^(1-bits), exactly the WAV path's arithmetic).

use oxopus::flac::decode;
use std::process::Command;

fn wav(rate: u32, ch: u16, bits: u16, pcm: &[i32]) -> Vec<u8> {
    let bytes = (bits / 8) as usize;
    let mut data = Vec::new();
    for &s in pcm {
        data.extend_from_slice(&s.to_le_bytes()[..bytes]);
    }
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&ch.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * ch as u32 * bytes as u32).to_le_bytes());
    out.extend_from_slice(&(ch * bytes as u16).to_le_bytes());
    out.extend_from_slice(&bits.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&data);
    out
}

fn oxenc(input: &std::path::Path, out: &std::path::Path) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_oxenc"))
        .args(["--serial", "1", "--bitrate", "48", "--quiet"])
        .arg(input)
        .arg(out)
        .output()
        .unwrap()
}

#[test]
fn flac_and_wav_input_give_identical_opus() {
    let dir = std::env::temp_dir().join(format!("oxenc_flac_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for name in ["flac_st16.flac", "flac_mono24.flac", "flac_mono16w.flac"] {
        let path = format!("{}/tests/data/{name}", env!("CARGO_MANIFEST_DIR"));
        let f = decode(&std::fs::read(&path).unwrap()).unwrap();
        let w = dir.join("in.wav");
        std::fs::write(&w, wav(f.sample_rate, f.channels as u16, f.bits_per_sample as u16, &f.interleaved)).unwrap();
        let (a, b) = (dir.join("a.opus"), dir.join("b.opus"));
        let ra = oxenc(std::path::Path::new(&path), &a);
        let rb = oxenc(&w, &b);
        assert!(ra.status.success(), "{name}: {}", String::from_utf8_lossy(&ra.stderr));
        assert!(rb.status.success(), "{name}: {}", String::from_utf8_lossy(&rb.stderr));
        let (da, db) = (std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap());
        assert!(da.len() > 1000, "{name}: output too small");
        assert_eq!(da, db, "{name}: FLAC and WAV input differ");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bad_flac_is_a_clean_error() {
    let dir = std::env::temp_dir().join(format!("oxenc_flac_bad_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = format!("{}/tests/data/flac_st16.flac", env!("CARGO_MANIFEST_DIR"));
    let mut d = std::fs::read(&path).unwrap();
    d.truncate(d.len() / 2);
    let bad = dir.join("bad.flac");
    std::fs::write(&bad, d).unwrap();
    let r = oxenc(&bad, &dir.join("o.opus"));
    assert_eq!(r.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&r.stderr).contains("FLAC"));
    let _ = std::fs::remove_dir_all(&dir);
}
