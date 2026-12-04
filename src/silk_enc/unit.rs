//! Byte-level entry points for `tools/silk_unit.sh`, which runs each SILK
//! encoder function here and in plain-C libopus (`tools/silk_unit.c`) on the
//! same input and compares the outputs. Not part of the API.
#![doc(hidden)]

fn i16s(b: &[u8]) -> Vec<i16> {
    b.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect()
}

/// Runs function `name` on `input`; see `tools/silk_unit.c` for the formats.
pub fn run(name: &str, args: &[String], input: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    match name {
        "resample" => {
            let hz: i32 = args.first().and_then(|a| a.parse().ok()).ok_or("resample OUT_HZ")?;
            let x = i16s(input);
            let mut r = super::resample::DownResampler::new(hz);
            let mut o = vec![0i16; 480];
            for blk in x.chunks_exact(480) {
                let m = 480 * hz as usize / 48000;
                r.process(&mut o[..m], blk);
                out.extend(o[..m].iter().flat_map(|v| v.to_le_bytes()));
            }
        }
        "vad" => {
            let fs: usize = args.first().and_then(|a| a.parse().ok()).ok_or("vad FS_KHZ MS")?;
            let ms: usize = args.get(1).and_then(|a| a.parse().ok()).ok_or("vad FS_KHZ MS")?;
            let x = i16s(input);
            let fl = fs * ms;
            let mut v = super::vad::Vad::new();
            for f in x.chunks_exact(fl) {
                let o = v.get_sa_q8(f, fl, fs);
                for w in [o.speech_activity_q8, o.input_tilt_q15].iter().chain(o.input_quality_bands_q15.iter()) {
                    out.extend(w.to_le_bytes());
                }
            }
        }
        _ => return Err(format!("unknown function {name}")),
    }
    Ok(out)
}
