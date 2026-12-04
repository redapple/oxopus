//! Regression inputs for the fuzz targets (`src/fuzzing.rs`). Run with
//! overflow checks too: `cargo test --profile fuzz --test fuzz_regress` (CI does).

use oxopus::fuzzing;

/// Inputs built from a header and a deterministic noise-plus-tone body.
fn input(header: &[u8], frames: usize) -> Vec<u8> {
    let mut v = header.to_vec();
    let mut st: u32 = 7;
    for i in 0..frames * 960 * 2 {
        st = st.wrapping_mul(1664525).wrapping_add(1013904223);
        let tone = ((i as f32 * 0.07).sin() * 9000.0) as i32;
        let s = (tone + ((st >> 20) as i32 - 2048)) as i16;
        v.extend_from_slice(&s.to_le_bytes());
    }
    v
}

/// libFuzzer, 2026-12-03: `analysis.rs` computed a band index as
/// `b - NB_TBANDS + NB_TONAL_SKIP_BANDS` in usize, which underflows (and wraps
/// back in release builds) at complexity >= 7: every analysed frame panicked
/// with overflow checks on.
#[test]
fn analysis_band_index_underflow() {
    // encode: stereo, 20 ms, VBR, 16-bit samples, AUDIO; complexity 10; bitrate auto.
    fuzzing::encode(&input(&[0x47, 0x0a, 0x00], 6));
    // oggopus: stereo 44.1 kHz, complexity 10.
    fuzzing::oggopus(&input(&[0x0f, 0x0a, 0x00, 0x40], 4));
}

/// fuzzlite, 2026-12-04, forced SILK-only / hybrid switching to CELT every few frames: the
/// CELT redundancy frame of a SILK-only packet was coded with the requested bandwidth's end
/// band while the packet signalled the narrower one SILK ended up with (wrong final range at
/// the decoder). The decoder's `final_range` also lacked the redundancy frame's part
/// (`dec.rng ^ redundant_rng`).
#[test]
fn silk_redundancy_frame_follows_silk_bandwidth() {
    fuzzing::encode(include_bytes!("data/fuzz_encode_silk_redundancy.bin"));
}
