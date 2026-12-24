//! `oxopus::container::mp4`: the MP4 holds the Ogg file's packets unchanged, with the gapless signalling.

use oxopus::container::mp4::{from_ogg_opus, Mp4Options};
use oxopus::container::ogg;

/// Body of the first box at `path`, searched through container boxes.
fn find<'a>(mut data: &'a [u8], path: &[&str]) -> &'a [u8] {
    for name in path {
        data = boxes(data).into_iter().find(|b| b.0 == *name).unwrap_or_else(|| panic!("no {name} box")).1;
    }
    data
}

fn boxes(mut data: &[u8]) -> Vec<(&str, &[u8])> {
    let mut out = Vec::new();
    while !data.is_empty() {
        let n = be32(data, 0) as usize;
        out.push((std::str::from_utf8(&data[4..8]).unwrap(), &data[8..n]));
        data = &data[n..];
    }
    out
}

fn be32(d: &[u8], at: usize) -> u32 {
    u32::from_be_bytes(d[at..at + 4].try_into().unwrap())
}

/// `n` packets of 20 ms CELT (one byte of TOC and `i` as payload), `total` real samples.
fn input(n: usize, total: u64) -> (Vec<Vec<u8>>, Vec<u8>) {
    let packets: Vec<Vec<u8>> = (0..n).map(|i| vec![0xfc, i as u8, 0x55]).collect();
    let file = ogg::write_opus(&packets, 960, 2, 312, 44100, total, "t", 1);
    (packets, file)
}

const STBL: [&str; 5] = ["moov", "trak", "mdia", "minf", "stbl"];

#[test]
fn flat_layout() {
    let (packets, file) = input(120, 120 * 960 - 1000);
    let mp4 = from_ogg_opus(&file, &Mp4Options::default()).unwrap();
    assert_eq!(boxes(&mp4).iter().map(|b| b.0).collect::<Vec<_>>(), ["ftyp", "moov", "mdat"]);

    let elst = find(&mp4, &["moov", "trak", "edts", "elst"]);
    assert_eq!((be32(elst, 8), be32(elst, 12)), (120 * 960 - 1000, 312));
    // The last sample stops at the last real one.
    let stts = find(&mp4, &[&STBL[..], &["stts"]].concat());
    assert_eq!((be32(stts, 4), be32(stts, 8), be32(stts, 12)), (2, 119, 960));
    assert_eq!((be32(stts, 16), be32(stts, 20)), (1, 960 - (1000 - 312)));
    let sgpd = find(&mp4, &[&STBL[..], &["sgpd"]].concat());
    assert_eq!(&sgpd[16..18], &(-4i16).to_be_bytes());

    // The chunk offsets and sample sizes address exactly the input packets.
    let stco = find(&mp4, &[&STBL[..], &["stco"]].concat());
    let stsz = find(&mp4, &[&STBL[..], &["stsz"]].concat());
    assert_eq!(be32(stco, 4), 3); // 120 packets, 50 per second-long chunk
    assert_eq!(be32(stsz, 8) as usize, packets.len());
    let mut at = 0;
    for (i, p) in packets.iter().enumerate() {
        if i % 50 == 0 {
            at = be32(stco, 8 + 4 * (i / 50)) as usize;
        }
        let size = be32(stsz, 12 + 4 * i) as usize;
        assert_eq!(&mp4[at..at + size], &p[..]);
        at += size;
    }
}

#[test]
fn fragmented_layout_and_index() {
    let (packets, file) = input(130, 130 * 960 - 700);
    let mp4 = from_ogg_opus(&file, &Mp4Options { fragment: Some(48000) }).unwrap();
    let top = boxes(&mp4);
    let names: Vec<_> = top.iter().map(|b| b.0).collect();
    assert_eq!(names, ["ftyp", "moov", "sidx", "moof", "mdat", "moof", "mdat", "moof", "mdat"]);

    let sidx = top[2].1;
    assert_eq!(u16::from_be_bytes([sidx[22], sidx[23]]), 3);
    let mut durations = 0;
    for i in 0..3 {
        let at = 24 + 12 * i;
        let pair = &top[3 + 2 * i..5 + 2 * i];
        assert_eq!(be32(sidx, at) as usize, pair.iter().map(|b| b.1.len() + 8).sum::<usize>());
        durations += be32(sidx, at + 4);
    }
    assert_eq!(durations, 130 * 960 - (700 - 312));
    let audio: Vec<u8> = top.iter().filter(|b| b.0 == "mdat").flat_map(|b| b.1.to_vec()).collect();
    assert_eq!(audio, packets.concat());
}

#[test]
fn damaged_ogg_is_an_error() {
    let (_, file) = input(120, 120 * 960 - 1000);
    let opts = Mp4Options::default();
    // Truncated anywhere, page boundaries included.
    for cut in 0..file.len() {
        assert!(from_ogg_opus(&file[..cut], &opts).is_err(), "cut at {cut}");
    }
    // Any flipped bit is caught by the page CRC or the header checks.
    for i in 0..file.len() {
        let mut d = file.clone();
        d[i] ^= 1;
        assert!(from_ogg_opus(&d, &opts).is_err(), "flip at {i}");
    }
    let chained = [&file[..], &file[..]].concat();
    assert!(from_ogg_opus(&chained, &opts).is_err());
}

/// Header fields and lacing changed with the CRC repaired, so the checks behind it run: no panic.
#[test]
fn mutated_pages_with_valid_crcs_do_not_panic() {
    fn crc(page: &[u8]) -> u32 {
        page.iter().fold(0u32, |mut c, &b| {
            c ^= u32::from(b) << 24;
            for _ in 0..8 {
                c = (c << 1) ^ if c & 0x8000_0000 != 0 { 0x04c1_1db7 } else { 0 };
            }
            c
        })
    }
    let (_, file) = input(120, 120 * 960 - 1000);
    let pages: Vec<usize> = (0..file.len()).filter(|&i| file[i..].starts_with(b"OggS")).collect();
    let mut st = 1u32;
    for round in 0..20_000 {
        let mut d = file.clone();
        let p = round % pages.len();
        let (from, to) = (pages[p], pages.get(p + 1).copied().unwrap_or(file.len()));
        for _ in 0..1 + round % 3 {
            st = st.wrapping_mul(1664525).wrapping_add(1013904223);
            let at = from + 4 + (st >> 8) as usize % (to - from - 4).min(90);
            st = st.wrapping_mul(1664525).wrapping_add(1013904223);
            d[at] = if st & 1 == 0 { (st >> 24) as u8 } else { d[at] ^ (1 << (st >> 29)) };
        }
        // Repair the CRC over the page as it was laid out.
        d[from + 22..from + 26].fill(0);
        let c = crc(&d[from..to]);
        d[from + 22..from + 26].copy_from_slice(&c.to_le_bytes());
        for fragment in [None, Some(4800)] {
            let _ = from_ogg_opus(&d, &Mp4Options { fragment });
        }
    }
}

/// An end-of-stream granule below the start of a cut stream must not underflow.
#[test]
fn end_before_start_is_an_error() {
    let mut o = ogg::OggWriter::new(1);
    let mut head = b"OpusHead".to_vec();
    head.extend_from_slice(&[1, 2, 56, 1, 0x80, 0xbb, 0, 0, 0, 0, 0]);
    o.page(&[&head], 0, 0x02);
    o.page(&[b"OpusTags"], 0, 0);
    o.page(&[&[0xfc, 0, 0]], 100_000, 0);
    o.page(&[&[0xfc, 0, 0]], 5, 0x04);
    assert!(from_ogg_opus(&o.into_bytes(), &Mp4Options::default()).is_err());
}
