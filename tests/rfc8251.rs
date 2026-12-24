//! RFC 8251 conformance vectors (`testvector01..12.bit` with the reference `.dec` output).
//!
//! Skipped unless `OXOPUS_RFC_VECTORS` names the directory holding them (CI downloads
//! the archive, see `tools/fetch_rfc_vectors.sh`). Each vector must decode with the
//! stream's final range matching the `.bit` file on every packet, and the 16-bit output
//! must equal the reference `.dec` to within 1 LSB (the reference is the fixed-point
//! decoder; ours is bit-exact with float libopus, which differs by at most 1 LSB there).
use oxopus::opus::decoder::OpusDecoder;

fn rint_i16(x: f32) -> i32 {
    // float -> int16 as opus_decode does: scale, clamp, round half to even
    (x * 32768.0).clamp(-32768.0, 32767.0).round_ties_even() as i32
}

#[test]
fn rfc8251_vectors() {
    let Some(dir) = std::env::var_os("OXOPUS_RFC_VECTORS") else {
        eprintln!("OXOPUS_RFC_VECTORS not set: skipped");
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    for v in 1..=12 {
        let name = format!("testvector{v:02}");
        let bit = std::fs::read(dir.join(format!("{name}.bit"))).unwrap();
        let dec = std::fs::read(dir.join(format!("{name}.dec"))).unwrap();
        let reference: Vec<i16> = dec.as_chunks::<2>().0.iter().map(|b| i16::from_le_bytes(*b)).collect();
        let mut d = OpusDecoder::new();
        let mut pcm = vec![0f32; 2 * 5760];
        let mut out: Vec<i32> = Vec::with_capacity(reference.len());
        let (mut p, mut n) = (0usize, 0usize);
        while p + 8 <= bit.len() {
            let len = u32::from_be_bytes(bit[p..p + 4].try_into().unwrap()) as usize;
            let range = u32::from_be_bytes(bit[p + 4..p + 8].try_into().unwrap());
            p += 8;
            let got =
                d.decode_packet_into(&bit[p..p + len], &mut pcm).unwrap_or_else(|e| panic!("{name} packet {n}: {e:?}"));
            p += len;
            assert_eq!(d.final_range(), range, "{name} packet {n}: final range");
            out.extend(pcm[..2 * got].iter().map(|&x| rint_i16(x)));
            n += 1;
        }
        assert_eq!(out.len(), reference.len(), "{name}: length");
        let worst = out.iter().zip(&reference).map(|(&a, &b)| (a - b as i32).abs()).max().unwrap();
        assert!(worst <= 1, "{name}: max difference {worst} LSB");
        eprintln!("{name}: {n} packets, max difference {worst} LSB");
    }
}
