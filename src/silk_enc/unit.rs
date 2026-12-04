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
        _ => return Err(format!("unknown function {name}")),
    }
    Ok(out)
}
