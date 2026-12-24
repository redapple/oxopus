//! The vendored FLAC decoder (`oxopus::flac`) against fixtures made by the C `flac` encoder
//! (libFLAC master, `flac -8`, `-5`, `-0`) from signals generated with integer arithmetic here,
//! so the expected PCM is exact: no reference decoder is needed.

use oxopus::flac::{decode, FlacError};

/// `(left, right, lcg state)` per sample, the signal of `tests/oxenc.rs` at 8 kHz.
fn gen(n: usize) -> Vec<(i32, i32, u32)> {
    let rate = 8000usize;
    let mut st: u32 = 1;
    (0..n)
        .map(|i| {
            st = st.wrapping_mul(1103515245).wrapping_add(12345);
            let noise = ((st >> 16) & 0x3fff) as i32 - 8192;
            let t = (i * 37 % 4000) as i32;
            let tri = if t < 2000 { t } else { 4000 - t } - 1000;
            let t2 = (i * 53 % 3000) as i32;
            let tri2 = if t2 < 1500 { t2 } else { 3000 - t2 } - 750;
            let gate = if (i / (rate / 4)) % 5 == 3 { 0 } else { 1 };
            (gate * (tri * 8 + noise.div_euclid(4)), gate * (tri2 * 10 - noise.div_euclid(8)), st)
        })
        .collect()
}

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!("{}/tests/data/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

#[test]
fn stereo_16_bit_lpc_and_mid_side() {
    let f = decode(&fixture("flac_st16.flac")).unwrap();
    assert_eq!((f.channels, f.bits_per_sample, f.sample_rate), (2, 16, 8000));
    let want: Vec<i32> = gen(16000).iter().flat_map(|&(l, r, _)| [l, r]).collect();
    assert_eq!(f.interleaved, want);
}

#[test]
fn mono_24_bit() {
    let f = decode(&fixture("flac_mono24.flac")).unwrap();
    assert_eq!((f.channels, f.bits_per_sample, f.sample_rate), (1, 24, 8000));
    let want: Vec<i32> = gen(16000).iter().map(|&(l, _, st)| l * 256 + ((st >> 16) & 0xff) as i32).collect();
    assert_eq!(f.interleaved, want);
}

#[test]
fn mono_16_bit_fixed_predictors_and_wasted_bits() {
    let f = decode(&fixture("flac_mono16w.flac")).unwrap();
    assert_eq!((f.channels, f.bits_per_sample), (1, 16));
    let want: Vec<i32> = gen(8000).iter().map(|&(l, _, _)| (l >> 2) << 2).collect();
    assert_eq!(f.interleaved, want);
}

/// `(left, right)` per sample at 32 bits: near-opposite phases (the side channel needs 33 bits),
/// noise (verbatim), constants, then wasted bits.
fn gen32() -> Vec<i32> {
    let tri = |i: i32, step: i32, period: i32| {
        let t = (i * step) % period;
        (if t < period / 2 { t } else { period - t }) - period / 4
    };
    let mut st: u32 = 1;
    (0..6000)
        .flat_map(|i| {
            st = st.wrapping_mul(1103515245).wrapping_add(12345);
            let noise = (st >> 16) as i32 - 32768;
            match i {
                0..2000 => {
                    let l = tri(i, 37, 4000) * 2_147_000 + noise;
                    [l, -l + noise.div_euclid(4)]
                }
                2000..3000 => [(st ^ 0x8000_0000) as i32, (st ^ 0xda5a_5a5a) as i32],
                3000..4000 => [1_234_567_890, i32::MIN],
                _ => [tri(i, 53, 3000) << 20, tri(i, 37, 4000) << 20],
            }
        })
        .collect()
}

#[test]
fn stereo_32_bit() {
    let f = decode(&fixture("flac_st32.flac")).unwrap();
    assert_eq!((f.channels, f.bits_per_sample, f.sample_rate), (2, 32, 96000));
    assert_eq!(f.interleaved, gen32());
}

#[test]
fn damaged_32_bit_stream_does_not_panic() {
    let data = fixture("flac_st32.flac");
    for i in (42..data.len()).step_by(7) {
        let mut bad = data.clone();
        bad[i] ^= 1 << (i % 8);
        let _ = decode(&bad);
        assert!(decode(&data[..i]).is_err());
    }
}

#[test]
fn rejects_non_flac() {
    assert_eq!(decode(b"RIFF....WAVE").err(), Some(FlacError::NotFlac));
    assert_eq!(decode(b"").err(), Some(FlacError::NotFlac));
}

#[test]
fn truncation_is_an_error_not_a_panic() {
    let d = fixture("flac_st16.flac");
    for cut in [4, 8, 20, 42, 100, 1000, d.len() / 2, d.len() - 1] {
        let r = decode(&d[..cut]);
        assert!(r.is_err(), "cut at {cut} decoded");
    }
}

/// A cut between two frames leaves only valid frames; the STREAMINFO length must catch it.
#[test]
fn truncation_on_a_frame_boundary_is_an_error() {
    let d = fixture("flac_st16.flac");
    let mut p = 4;
    loop {
        let last = d[p] & 0x80 != 0;
        p += 4 + u32::from_be_bytes([0, d[p + 1], d[p + 2], d[p + 3]]) as usize;
        if last {
            break;
        }
    }
    let sync = [d[p], d[p + 1]];
    for cut in (p..d.len() - 1).filter(|&i| d[i..i + 2] == sync) {
        assert_eq!(decode(&d[..cut]).err(), Some(FlacError::Corrupt), "cut at {cut} decoded");
    }
}

/// Deterministic byte corruption: every outcome is fine (frame CRCs usually catch it), none may panic.
#[test]
fn corrupted_streams_do_not_panic() {
    for name in ["flac_st16.flac", "flac_mono24.flac", "flac_mono16w.flac"] {
        let orig = fixture(name);
        let mut st = 7u32;
        for round in 0..400 {
            let mut d = orig.clone();
            for _ in 0..1 + round % 4 {
                st = st.wrapping_mul(1664525).wrapping_add(1013904223);
                // Concentrate on headers and the first frames, where the structure is.
                let pos = (st >> 8) as usize % if round % 2 == 0 { 400 } else { d.len() };
                st = st.wrapping_mul(1664525).wrapping_add(1013904223);
                d[pos] ^= 1 << (st >> 24 & 7);
            }
            let _ = decode(&d);
        }
    }
}
