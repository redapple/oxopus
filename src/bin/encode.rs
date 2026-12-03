//! `encode in.f32 out.opus [bitrate=64000] [cx=9] [cbr|vbr|cvbr=vbr] [ch=2]`:
//! 48 kHz interleaved f32le -> Ogg Opus (CELT-only, 20 ms frames). Prints the
//! pure encode time (container writing excluded).
use oxopus::encoder::CeltEncoder;
use std::time::Instant;

fn crc_table() -> [u32; 256] {
    let mut t = [0u32; 256];
    for i in 0..256u32 {
        let mut r = i << 24;
        for _ in 0..8 {
            r = if r & 0x8000_0000 != 0 { (r << 1) ^ 0x04C1_1DB7 } else { r << 1 };
        }
        t[i as usize] = r;
    }
    t
}

struct Ogg {
    out: Vec<u8>,
    seq: u32,
    serial: u32,
    crc: [u32; 256],
}

impl Ogg {
    /// One page holding `packets` (each < 255*255 bytes); `granule`, flags per Ogg.
    fn page(&mut self, packets: &[&[u8]], granule: i64, flags: u8) {
        let mut segs = Vec::new();
        for p in packets {
            let mut l = p.len();
            while l >= 255 {
                segs.push(255u8);
                l -= 255;
            }
            segs.push(l as u8);
        }
        assert!(segs.len() <= 255);
        let mut h = Vec::new();
        h.extend_from_slice(b"OggS");
        h.push(0);
        h.push(flags);
        h.extend_from_slice(&granule.to_le_bytes());
        h.extend_from_slice(&self.serial.to_le_bytes());
        h.extend_from_slice(&self.seq.to_le_bytes());
        h.extend_from_slice(&[0; 4]);
        h.push(segs.len() as u8);
        h.extend_from_slice(&segs);
        for p in packets {
            h.extend_from_slice(p);
        }
        let mut c = 0u32;
        for &b in &h {
            c = (c << 8) ^ self.crc[((c >> 24) as u8 ^ b) as usize];
        }
        h[22..26].copy_from_slice(&c.to_le_bytes());
        self.out.extend_from_slice(&h);
        self.seq += 1;
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let raw = std::fs::read(&a[1]).unwrap();
    let bitrate: i32 = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(64000);
    let cx: i32 = a.get(4).map(|s| s.parse().unwrap()).unwrap_or(9);
    let mode = a.get(5).map(|s| s.as_str()).unwrap_or("vbr");
    let ch: usize = a.get(6).map(|s| s.parse().unwrap()).unwrap_or(2);
    let mut pcm: Vec<f32> = raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let total = pcm.len() / ch;
    let frames = total.div_ceil(960);
    pcm.resize(frames * 960 * ch, 0.0);

    let mut enc = CeltEncoder::with_channels(ch);
    enc.vbr = match mode {
        "vbr" => Some(false),
        "cvbr" => Some(true),
        _ => None,
    };
    enc.complexity = cx;
    let t = Instant::now();
    let packets: Vec<Vec<u8>> =
        (0..frames).map(|f| enc.encode_packet(&pcm[f * 960 * ch..(f + 1) * 960 * ch], bitrate)).collect();
    let el = t.elapsed().as_secs_f64();

    let pre_skip = 120u16; // RESTRICTED_LOWDELAY lookahead (Fs/400)
    let mut o = Ogg { out: Vec::new(), seq: 0, serial: 0x6f78_6f70, crc: crc_table() };
    let mut head = b"OpusHead".to_vec();
    head.extend_from_slice(&[1, ch as u8]);
    head.extend_from_slice(&pre_skip.to_le_bytes());
    head.extend_from_slice(&48000u32.to_le_bytes());
    head.extend_from_slice(&[0, 0, 0]);
    o.page(&[&head], 0, 2);
    let mut tags = b"OpusTags".to_vec();
    let vendor = b"oxopus";
    tags.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
    tags.extend_from_slice(vendor);
    tags.extend_from_slice(&0u32.to_le_bytes());
    o.page(&[&tags], 0, 0);
    let mut i = 0;
    while i < packets.len() {
        let mut j = i;
        let mut nseg = 0;
        while j < packets.len() && j - i < 50 && nseg + packets[j].len() / 255 < 255 {
            nseg += packets[j].len() / 255 + 1;
            j += 1;
        }
        let last = j == packets.len();
        let granule = if last { total as i64 + pre_skip as i64 } else { (j * 960) as i64 };
        let refs: Vec<&[u8]> = packets[i..j].iter().map(|p| &p[..]).collect();
        o.page(&refs, granule, if last { 4 } else { 0 });
        i = j;
    }
    std::fs::write(&a[2], &o.out).unwrap();
    let bytes: usize = packets.iter().map(|p| p.len()).sum();
    let secs = total as f64 / 48000.0;
    println!(
        "{frames} frames, {secs:.1} s audio, encode {:.1} ms ({:.0}x realtime), {bytes} B payload = {:.1} kb/s",
        el * 1e3,
        secs / el,
        bytes as f64 * 8.0 / secs / 1000.0
    );
}
