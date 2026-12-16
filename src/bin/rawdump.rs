//! Same output as `dump`, but reads length-prefixed raw packets.
use oxopus::celt::decoder as celt;
use oxopus::opus::packet;
use oxopus::rangecoder::dec::RangeDecoder;
use std::io::Write;
fn main() {
    let data = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let mut old_e = vec![0f32; 2 * oxopus::celt::tables::NB_EBANDS];
    let mut o = std::io::BufWriter::new(std::io::stdout().lock());
    let mut p = 0;
    while p + 4 <= data.len() {
        let n = u32::from_le_bytes(data[p..p + 4].try_into().unwrap()) as usize;
        let pkt = &data[p + 4..p + 4 + n];
        p += 4 + n;
        let Ok((toc, frames)) = packet::split(pkt) else {
            continue;
        };
        let c = if toc.stereo { 2 } else { 1 };
        for fr in frames {
            // libopus treats frames of <= 1 byte as lost (runs PLC instead).
            if fr.len() <= 1 {
                continue;
            }
            let mut dec = RangeDecoder::new(fr);
            let f = celt::decode_prefix(&mut dec, toc.lm(), c, 0, toc.end_band, &mut old_e);
            write!(
                o,
                "F len={} LM={} C={} end={} sil={} pf={},{},{} tr={} intra={} q=",
                fr.len(),
                toc.lm(),
                c,
                toc.end_band,
                f.silence as i32,
                f.pf_pitch,
                f.pf_gain,
                f.pf_tapset,
                f.transient as i32,
                f.intra as i32
            )
            .unwrap();
            for q in &f.coarse_q[..f.n_coarse] {
                write!(o, " {q}").unwrap();
            }
            write!(o, " tf=").unwrap();
            for t in &f.tf_res[..toc.end_band] {
                write!(o, "{t},").unwrap();
            }
            writeln!(o, " spread={} tell={}", f.spread, f.tell).unwrap();
        }
    }
}
