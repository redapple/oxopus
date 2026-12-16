//! Prints the milestone-1 symbols per CELT frame in the same format as the
//! instrumented libopus, and optionally writes raw packets for the C harness.

use oxopus::celt::decoder as celt;
use oxopus::container::ogg;
use oxopus::opus::packet;
use oxopus::rangecoder::dec::RangeDecoder;
use std::io::Write;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&args[1]).expect("read input");
    let ogg = ogg::parse(&data).expect("ogg");
    if let Some(out) = args.get(2) {
        let mut f = std::io::BufWriter::new(std::fs::File::create(out).unwrap());
        for p in &ogg.packets {
            f.write_all(&(p.len() as u32).to_le_bytes()).unwrap();
            f.write_all(p).unwrap();
        }
    }
    let mut old_e = vec![0f32; 2 * oxopus::celt::tables::NB_EBANDS];
    let stdout = std::io::stdout();
    let mut o = std::io::BufWriter::new(stdout.lock());
    for pkt in &ogg.packets {
        let (toc, frames) = packet::split(pkt).expect("packet");
        assert_eq!(toc.mode, packet::Mode::Celt, "non-CELT packet: config {}", toc.config);
        let c = if toc.stereo { 2 } else { 1 };
        for fr in frames {
            let mut dec = RangeDecoder::new(fr);
            let p = celt::decode_prefix(&mut dec, toc.lm(), c, 0, toc.end_band, &mut old_e);
            write!(
                o,
                "F len={} LM={} C={} end={} sil={} pf={},{},{} tr={} intra={} q=",
                fr.len(),
                toc.lm(),
                c,
                toc.end_band,
                p.silence as i32,
                p.pf_pitch,
                p.pf_gain,
                p.pf_tapset,
                p.transient as i32,
                p.intra as i32
            )
            .unwrap();
            for q in &p.coarse_q[..p.n_coarse] {
                write!(o, " {q}").unwrap();
            }
            write!(o, " tf=").unwrap();
            for t in &p.tf_res[..toc.end_band] {
                write!(o, "{t},").unwrap();
            }
            writeln!(o, " spread={} tell={}", p.spread, p.tell).unwrap();
        }
    }
}
