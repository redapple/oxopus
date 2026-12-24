//! Ogg Opus to MP4 (ISOBMFF) repackaging, without re-encoding, following
//! "Encapsulation of Opus in ISO Base Media File Format" (opus-codec.org, 0.6.8).
//!
//! Gapless playback: an edit list skips the `pre_skip` priming samples and ends
//! at the last real sample, and the last sample's duration is shortened to
//! match. Random access: every packet is a sync sample, with a `roll` group
//! asking for 80 ms of pre-roll. Two layouts:
//! - flat (default): `ftyp moov mdat`, the sample tables ahead of the audio;
//! - fragmented: `ftyp moov sidx (moof mdat)*`, one `sidx` indexing every fragment.
//!
//! The Ogg input is checked strictly (CRCs, page order, granule positions, end
//! of stream), so a damaged file is an error rather than a shorter MP4.

use crate::container::tags::{base64_decode, flac_picture};
use crate::opus::packet::Toc;

const RATE: u32 = 48000;
/// 80 ms, the pre-roll an Opus decoder needs after a seek.
const PRE_ROLL: u32 = 3840;
/// Audio per chunk in the flat layout.
const CHUNK: u32 = 48000;
const TRACK_ID: u32 = 1;

/// The flat layout's chunks, `(first packet, packet count)`, and their file offsets.
type Tables<'a> = (&'a [(usize, usize)], &'a [u32]);

/// Why [`from_ogg_opus`] refused its input. The text is for people, not for matching.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mp4Error(String);

impl std::fmt::Display for Mp4Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Mp4Error {}

/// Layout of the MP4 file.
#[derive(Clone, Copy, Debug, Default)]
pub struct Mp4Options {
    /// `Some(n)`: fragmented layout with fragments of at least `n` samples at
    /// 48 kHz (the last one may be shorter). `None`: flat layout.
    pub fragment: Option<u32>,
}

/// The parts of an Ogg Opus stream that go into the MP4.
struct Stream {
    head: Vec<u8>,
    /// The OpusTags packet.
    tags: Vec<u8>,
    packets: Vec<Vec<u8>>,
    /// Decoded samples of each packet, the last one shortened by the end trim.
    durations: Vec<u32>,
    pre_skip: u32,
    /// Samples that are played, after pre-skip and end trim.
    playable: u32,
    /// `roll_distance` magnitude, in packets.
    roll: u16,
}

fn packet_duration(p: &[u8]) -> Result<u32, String> {
    let toc = *p.first().ok_or("empty Opus packet")?;
    let frames = match toc & 3 {
        0 => 1,
        1 | 2 => 2,
        _ => u32::from(p.get(1).ok_or("truncated Opus packet")? & 0x3f),
    };
    let samples = frames * Toc::parse(toc).frame_size as u32;
    if samples == 0 || samples > 5760 {
        return Err("invalid Opus packet duration".into());
    }
    Ok(samples)
}

fn read_ogg(data: &[u8]) -> Result<Stream, String> {
    let mut packets: Vec<Vec<u8>> = Vec::new();
    let mut cur = Vec::new();
    let (mut pos, mut pageno, mut serial, mut eos) = (0usize, 0u32, 0u32, false);
    // Granule of the first decoded sample, decoded samples so far, last granule.
    let (mut start, mut decoded, mut end) = (None::<u64>, 0u64, 0u64);
    let mut durations: Vec<u32> = Vec::new();
    while pos < data.len() {
        if eos {
            return Err("data after the end of the stream (chained Ogg is not supported)".into());
        }
        let h = data.get(pos..pos + 27).ok_or("truncated Ogg page")?;
        if &h[..4] != b"OggS" || h[4] != 0 {
            return Err(format!("not an Ogg page at byte {pos}"));
        }
        let flags = h[5];
        let granule = u64::from_le_bytes(h[6..14].try_into().unwrap());
        let page_serial = u32::from_le_bytes(h[14..18].try_into().unwrap());
        let nseg = h[26] as usize;
        let lacing = data.get(pos + 27..pos + 27 + nseg).ok_or("truncated Ogg page")?;
        let len = 27 + nseg + lacing.iter().map(|&l| l as usize).sum::<usize>();
        let page = data.get(pos..pos + len).ok_or("truncated Ogg page")?;
        let crc = crate::container::ogg::crc(&[&page[..22], &[0; 4], &page[26..]]);
        if crc != u32::from_le_bytes(page[22..26].try_into().unwrap()) {
            return Err(format!("Ogg page {pageno}: bad CRC"));
        }
        if pageno == 0 {
            serial = page_serial;
        }
        if page_serial != serial || (flags & 0x02 != 0) != (pageno == 0) {
            return Err("multiplexed or chained Ogg is not supported".into());
        }
        if u32::from_le_bytes(page[18..22].try_into().unwrap()) != pageno {
            return Err(format!("Ogg page {pageno} is missing"));
        }
        if (flags & 0x01 != 0) != !cur.is_empty() {
            return Err(format!("Ogg page {pageno}: broken packet continuation"));
        }
        eos = flags & 0x04 != 0;
        let mut q = 27 + nseg;
        let mut completed = 0u64;
        for &l in lacing {
            cur.extend_from_slice(&page[q..q + l as usize]);
            q += l as usize;
            if l < 255 {
                if packets.len() >= 2 {
                    let d = packet_duration(&cur)?;
                    durations.push(d);
                    completed += u64::from(d);
                }
                packets.push(std::mem::take(&mut cur));
            }
        }
        if completed > 0 {
            // The first audio page fixes where the stream starts (RFC 7845 §4.5):
            // a granule above its duration means a cut stream.
            let first = match start {
                Some(s) => s,
                None if eos => 0,
                None => granule.checked_sub(completed).ok_or("first granule position is too small")?,
            };
            start = Some(first);
            decoded += completed;
            let expected = first.checked_add(decoded).ok_or("granule position overflow")?;
            if (!eos && granule != expected) || (eos && granule > expected) {
                return Err(format!("Ogg page {pageno}: gap or overlap in granule positions"));
            }
            end = granule;
        } else if eos && start.is_some() {
            end = granule.min(end);
        }
        pos += len;
        pageno += 1;
    }
    if !eos || !cur.is_empty() {
        return Err("truncated Ogg stream (no end of stream page)".into());
    }
    if packets.len() < 3 {
        return Err("no Opus audio packets".into());
    }
    let head = packets[0].clone();
    if head.len() < 19 || &head[..8] != b"OpusHead" || head[8] >> 4 != 0 {
        return Err("first packet is not a supported OpusHead".into());
    }
    if head[18] != 0 && head.len() < 21 + head[9] as usize {
        return Err("short channel mapping table".into());
    }
    let tags = std::mem::take(&mut packets[1]);
    if !tags.starts_with(b"OpusTags") {
        return Err("second packet is not OpusTags".into());
    }
    packets.drain(..2);
    let pre_skip = u32::from(u16::from_le_bytes([head[10], head[11]]));
    let length = end.checked_sub(start.unwrap_or(0)).ok_or("end of stream before its start")?;
    let playable = length.checked_sub(u64::from(pre_skip)).filter(|&n| n > 0).ok_or("no playable audio")?;
    // 32-bit box fields: about 24 hours.
    if decoded > u64::from(u32::MAX) {
        return Err("stream too long".into());
    }
    let min = durations.iter().copied().min().unwrap_or(960);
    let excess = (decoded - length) as u32;
    if let Some(last) = durations.last_mut() {
        if excess < *last {
            *last -= excess;
        }
    }
    Ok(Stream {
        head,
        tags,
        packets,
        durations,
        pre_skip,
        playable: playable as u32,
        roll: PRE_ROLL.div_ceil(min) as u16,
    })
}

fn be16(b: &mut Vec<u8>, v: u16) {
    b.extend_from_slice(&v.to_be_bytes());
}
fn be32(b: &mut Vec<u8>, v: u32) {
    b.extend_from_slice(&v.to_be_bytes());
}

/// Appends a box of type `kind` whose body is written by `f`.
fn atom(b: &mut Vec<u8>, kind: &[u8; 4], f: impl FnOnce(&mut Vec<u8>)) {
    let at = b.len();
    be32(b, 0);
    b.extend_from_slice(kind);
    f(b);
    let size = (b.len() - at) as u32;
    b[at..at + 4].copy_from_slice(&size.to_be_bytes());
}

/// A "full box": version and flags ahead of the body.
fn full(b: &mut Vec<u8>, kind: &[u8; 4], version: u8, flags: u32, f: impl FnOnce(&mut Vec<u8>)) {
    atom(b, kind, |b| {
        be32(b, u32::from(version) << 24 | flags);
        f(b);
    });
}

/// The unity transformation matrix of `mvhd` and `tkhd`.
fn matrix(b: &mut Vec<u8>) {
    for v in [0x1_0000, 0, 0, 0, 0x1_0000, 0, 0, 0, 0x4000_0000] {
        be32(b, v);
    }
}

fn ftyp(b: &mut Vec<u8>, fragmented: bool) {
    atom(b, b"ftyp", |b| {
        // iso2: roll groups; iso6: `default-base-is-moof`.
        let major: &[u8; 4] = if fragmented { b"iso6" } else { b"isom" };
        b.extend_from_slice(major);
        be32(b, 0x200);
        for brand in [major, b"iso2", b"mp41"] {
            b.extend_from_slice(brand);
        }
    });
}

/// `sgpd` and `sbgp` of type `roll`, covering `samples` samples.
fn roll_group(b: &mut Vec<u8>, roll: u16, samples: u32) {
    full(b, b"sgpd", 1, 0, |b| {
        b.extend_from_slice(b"roll");
        be32(b, 2); // default_length
        be32(b, 1); // entry_count
        be16(b, (-(roll as i16)) as u16);
    });
    full(b, b"sbgp", 0, 0, |b| {
        b.extend_from_slice(b"roll");
        be32(b, 1);
        be32(b, samples);
        be32(b, 1); // group_description_index
    });
}

fn sample_entry(b: &mut Vec<u8>, s: &Stream) {
    let h = &s.head;
    atom(b, b"Opus", |b| {
        b.extend_from_slice(&[0; 6]);
        be16(b, 1); // data_reference_index
        b.extend_from_slice(&[0; 8]);
        be16(b, u16::from(h[9]));
        be16(b, 16);
        be32(b, 0);
        be32(b, RATE << 16);
        // OpusHead with big-endian integers and version 0.
        atom(b, b"dOps", |b| {
            b.push(0);
            b.push(h[9]);
            be16(b, s.pre_skip as u16);
            be32(b, u32::from_le_bytes(h[12..16].try_into().unwrap()));
            be16(b, u16::from_le_bytes([h[16], h[17]]));
            b.push(h[18]);
            if h[18] != 0 {
                b.extend_from_slice(&h[19..21 + h[9] as usize]);
            }
        });
    });
}

/// Where the flat layout puts its chunks: `(first packet, packet count)`.
fn chunks(durations: &[u32], target: u32) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let (mut first, mut acc) = (0, 0u32);
    for (i, &d) in durations.iter().enumerate() {
        acc = acc.saturating_add(d);
        if acc >= target || i + 1 == durations.len() {
            out.push((first, i + 1 - first));
            first = i + 1;
            acc = 0;
        }
    }
    out
}

/// The `NAME=value` comments of an OpusTags packet. A damaged list ends early.
fn comments(tags: &[u8]) -> Vec<(String, &[u8])> {
    fn string<'a>(d: &mut &'a [u8]) -> Option<&'a [u8]> {
        let (n, rest) = d.split_first_chunk::<4>()?;
        let (s, rest) = rest.split_at_checked(u32::from_le_bytes(*n) as usize)?;
        *d = rest;
        Some(s)
    }
    let mut out = Vec::new();
    let mut d = tags.get(8..).unwrap_or_default();
    if string(&mut d).is_none() {
        return out; // vendor
    }
    let Some((n, rest)) = d.split_first_chunk::<4>() else { return out };
    d = rest;
    for _ in 0..u32::from_le_bytes(*n) {
        let Some(entry) = string(&mut d) else { break };
        if let Some(eq) = entry.iter().position(|&b| b == b'=') {
            out.push((String::from_utf8_lossy(&entry[..eq]).into_owned(), &entry[eq + 1..]));
        }
    }
    out
}

/// A `data` box of an iTunes metadata item.
fn data_box(kind: u32, value: &[u8]) -> Vec<u8> {
    let mut b = Vec::new();
    atom(&mut b, b"data", |b| {
        be32(b, kind);
        be32(b, 0); // locale
        b.extend_from_slice(value);
    });
    b
}

/// `udta`: the OpusTags as iTunes-style metadata. Common names get their own
/// atom, pictures go to `covr`, the rest become freeform (`----`) items.
fn metadata(b: &mut Vec<u8>, tags: &[u8]) {
    let all = comments(tags);
    let get = |names: &[&str]| {
        let v = all.iter().find(|(n, _)| names.iter().any(|x| n.eq_ignore_ascii_case(x)))?.1;
        std::str::from_utf8(v).ok()?.trim().parse::<u16>().ok()
    };
    // (atom name, data boxes), in order of first appearance.
    let mut items: Vec<([u8; 4], Vec<u8>)> = Vec::new();
    let mut freeform: Vec<(String, Vec<u8>)> = Vec::new();
    let mut add = |name: &[u8; 4], data: Vec<u8>| match items.iter_mut().find(|i| i.0 == *name) {
        Some(i) => i.1.extend(data),
        None => items.push((*name, data)),
    };
    // `trkn` and `disk` hold "number of total"; a total may come in its own tag.
    let pair = |value: &[u8], total: Option<u16>| {
        let text = std::str::from_utf8(value).ok()?;
        let (n, of) = match text.split_once('/') {
            Some((n, of)) => (n, of.trim().parse().ok()?),
            None => (text, total.unwrap_or(0)),
        };
        Some((n.trim().parse::<u16>().ok()?, of))
    };
    let (mut track, mut disc) = (false, false);
    for (name, value) in &all {
        let text = |a: &[u8; 4]| Some((*a, data_box(1, value)));
        let item = match name.to_ascii_uppercase().as_str() {
            "TITLE" => text(b"\xa9nam"),
            "ARTIST" => text(b"\xa9ART"),
            "ALBUM" => text(b"\xa9alb"),
            "ALBUMARTIST" => text(b"aART"),
            "DATE" => text(b"\xa9day"),
            "GENRE" => text(b"\xa9gen"),
            "COMPOSER" => text(b"\xa9wrt"),
            "COMMENT" => text(b"\xa9cmt"),
            "ENCODER" => text(b"\xa9too"),
            "TRACKNUMBER" if !track => pair(value, get(&["TRACKTOTAL", "TOTALTRACKS"])).map(|(n, of)| {
                track = true;
                let v = [0, 0, (n >> 8) as u8, n as u8, (of >> 8) as u8, of as u8, 0, 0];
                (*b"trkn", data_box(0, &v))
            }),
            "DISCNUMBER" if !disc => pair(value, get(&["DISCTOTAL", "TOTALDISCS"])).map(|(n, of)| {
                disc = true;
                let v = [0, 0, (n >> 8) as u8, n as u8, (of >> 8) as u8, of as u8];
                (*b"disk", data_box(0, &v))
            }),
            "METADATA_BLOCK_PICTURE" => {
                let block = base64_decode(value);
                let picture = block.as_deref().and_then(flac_picture).and_then(|(_, mime, _, image)| {
                    let kind = match mime {
                        "image/jpeg" => 13,
                        "image/png" => 14,
                        "image/gif" => 12,
                        _ => return None,
                    };
                    Some((*b"covr", data_box(kind, image)))
                });
                if let Some((n, d)) = picture {
                    add(&n, d);
                }
                continue;
            }
            _ => None,
        };
        match item {
            Some((n, d)) => add(&n, d),
            None => match freeform.iter_mut().find(|i| i.0.eq_ignore_ascii_case(name)) {
                Some(i) => i.1.extend(data_box(1, value)),
                None => freeform.push((name.clone(), data_box(1, value))),
            },
        }
    }
    if items.is_empty() && freeform.is_empty() {
        return;
    }
    atom(b, b"udta", |b| {
        full(b, b"meta", 0, 0, |b| {
            full(b, b"hdlr", 0, 0, |b| {
                be32(b, 0);
                b.extend_from_slice(b"mdirappl");
                b.extend_from_slice(&[0; 9]);
            });
            atom(b, b"ilst", |b| {
                for (name, data) in &items {
                    atom(b, name, |b| b.extend_from_slice(data));
                }
                for (name, data) in &freeform {
                    atom(b, b"----", |b| {
                        full(b, b"mean", 0, 0, |b| b.extend_from_slice(b"com.apple.iTunes"));
                        full(b, b"name", 0, 0, |b| b.extend_from_slice(name.as_bytes()));
                        b.extend_from_slice(data);
                    });
                }
            });
        });
    });
}

/// `moov`. `tables` holds the chunks and their file offsets; `None` for the
/// fragmented layout, whose sample tables stay empty.
fn moov(b: &mut Vec<u8>, s: &Stream, tables: Option<Tables>) {
    let media: u32 = s.durations.iter().sum();
    let (shown, media) = if tables.is_some() { (s.playable, media) } else { (0, 0) };
    atom(b, b"moov", |b| {
        full(b, b"mvhd", 0, 0, |b| {
            be32(b, 0); // creation_time
            be32(b, 0);
            be32(b, RATE);
            be32(b, shown);
            be32(b, 0x1_0000); // rate
            be16(b, 0x100); // volume
            b.extend_from_slice(&[0; 10]);
            matrix(b);
            b.extend_from_slice(&[0; 24]);
            be32(b, TRACK_ID + 1);
        });
        atom(b, b"trak", |b| {
            full(b, b"tkhd", 0, 7, |b| {
                be32(b, 0);
                be32(b, 0);
                be32(b, TRACK_ID);
                be32(b, 0);
                be32(b, shown);
                b.extend_from_slice(&[0; 8]);
                be16(b, 0); // layer
                be16(b, 0); // alternate_group
                be16(b, 0x100);
                be16(b, 0);
                matrix(b);
                be32(b, 0); // width
                be32(b, 0); // height
            });
            atom(b, b"edts", |b| {
                full(b, b"elst", 0, 0, |b| {
                    be32(b, 1);
                    be32(b, s.playable); // segment_duration
                    be32(b, s.pre_skip); // media_time
                    be32(b, 0x1_0000); // media_rate
                });
            });
            atom(b, b"mdia", |b| {
                full(b, b"mdhd", 0, 0, |b| {
                    be32(b, 0);
                    be32(b, 0);
                    be32(b, RATE);
                    be32(b, media);
                    be16(b, 0x55c4); // "und"
                    be16(b, 0);
                });
                full(b, b"hdlr", 0, 0, |b| {
                    be32(b, 0);
                    b.extend_from_slice(b"soun");
                    b.extend_from_slice(&[0; 12]);
                    b.extend_from_slice(b"SoundHandler\0");
                });
                atom(b, b"minf", |b| {
                    full(b, b"smhd", 0, 0, |b| be32(b, 0));
                    atom(b, b"dinf", |b| {
                        full(b, b"dref", 0, 0, |b| {
                            be32(b, 1);
                            full(b, b"url ", 0, 1, |_| {});
                        });
                    });
                    atom(b, b"stbl", |b| sample_table(b, s, tables));
                });
            });
        });
        if tables.is_none() {
            atom(b, b"mvex", |b| {
                full(b, b"mehd", 0, 0, |b| be32(b, s.playable));
                full(b, b"trex", 0, 0, |b| {
                    be32(b, TRACK_ID);
                    be32(b, 1); // sample_description_index
                    be32(b, 0);
                    be32(b, 0);
                    be32(b, 0x0200_0000); // depends on no other sample
                });
            });
        }
        metadata(b, &s.tags);
    });
}

fn sample_table(b: &mut Vec<u8>, s: &Stream, tables: Option<Tables>) {
    full(b, b"stsd", 0, 0, |b| {
        be32(b, 1);
        sample_entry(b, s);
    });
    let (chunks, offsets) = tables.unwrap_or((&[], &[]));
    let n = if tables.is_some() { s.packets.len() } else { 0 };
    // Run-length coded durations.
    let mut stts: Vec<(u32, u32)> = Vec::new();
    for &d in &s.durations[..n] {
        match stts.last_mut() {
            Some(e) if e.1 == d => e.0 += 1,
            _ => stts.push((1, d)),
        }
    }
    full(b, b"stts", 0, 0, |b| {
        be32(b, stts.len() as u32);
        for (count, d) in stts {
            be32(b, count);
            be32(b, d);
        }
    });
    // Runs of chunks with the same sample count.
    let mut stsc: Vec<(u32, u32)> = Vec::new();
    for (i, &(_, count)) in chunks.iter().enumerate() {
        if stsc.last().is_none_or(|e| e.1 != count as u32) {
            stsc.push((i as u32 + 1, count as u32));
        }
    }
    full(b, b"stsc", 0, 0, |b| {
        be32(b, stsc.len() as u32);
        for (first, count) in stsc {
            be32(b, first);
            be32(b, count);
            be32(b, 1);
        }
    });
    full(b, b"stsz", 0, 0, |b| {
        be32(b, 0);
        be32(b, n as u32);
        for p in &s.packets[..n] {
            be32(b, p.len() as u32);
        }
    });
    full(b, b"stco", 0, 0, |b| {
        be32(b, offsets.len() as u32);
        for &o in offsets {
            be32(b, o);
        }
    });
    if n > 0 {
        roll_group(b, s.roll, n as u32);
    }
}

fn mdat(b: &mut Vec<u8>, packets: &[Vec<u8>]) {
    atom(b, b"mdat", |b| {
        for p in packets {
            b.extend_from_slice(p);
        }
    });
}

fn flat(s: &Stream) -> Result<Vec<u8>, String> {
    let chunks = chunks(&s.durations, CHUNK);
    let mut out = Vec::new();
    ftyp(&mut out, false);
    // `moov` has the same size whatever the offsets: measure it, then fill them in.
    let mut offsets = vec![0u32; chunks.len()];
    let mut probe = Vec::new();
    moov(&mut probe, s, Some((&chunks, &offsets)));
    let mut at = (out.len() + probe.len() + 8) as u64;
    for (o, &(first, count)) in offsets.iter_mut().zip(&chunks) {
        *o = u32::try_from(at).map_err(|_| "file too large")?;
        at += s.packets[first..first + count].iter().map(|p| p.len() as u64).sum::<u64>();
    }
    u32::try_from(at).map_err(|_| "file too large")?;
    moov(&mut out, s, Some((&chunks, &offsets)));
    mdat(&mut out, &s.packets);
    Ok(out)
}

fn fragmented(s: &Stream, target: u32) -> Result<Vec<u8>, String> {
    let frags = chunks(&s.durations, target.max(1));
    if frags.len() > usize::from(u16::MAX) {
        return Err("too many fragments for one sidx: use longer fragments".into());
    }
    let mut body = Vec::new();
    // (size, duration) of each fragment.
    let mut refs = Vec::with_capacity(frags.len());
    let mut time = 0u64;
    for (seq, &(first, count)) in frags.iter().enumerate() {
        let packets = &s.packets[first..first + count];
        let durations = &s.durations[first..first + count];
        let at = body.len();
        let mut data_offset_at = 0;
        atom(&mut body, b"moof", |b| {
            full(b, b"mfhd", 0, 0, |b| be32(b, seq as u32 + 1));
            atom(b, b"traf", |b| {
                full(b, b"tfhd", 0, 0x02_0000, |b| be32(b, TRACK_ID)); // default-base-is-moof
                full(b, b"tfdt", 1, 0, |b| b.extend_from_slice(&time.to_be_bytes()));
                // data offset, sample durations and sizes
                full(b, b"trun", 0, 0x00_0301, |b| {
                    be32(b, count as u32);
                    data_offset_at = b.len();
                    be32(b, 0);
                    for (p, &d) in packets.iter().zip(durations) {
                        be32(b, d);
                        be32(b, p.len() as u32);
                    }
                });
                roll_group(b, s.roll, count as u32);
            });
        });
        let data_offset = (body.len() - at + 8) as u32;
        body[data_offset_at..data_offset_at + 4].copy_from_slice(&data_offset.to_be_bytes());
        mdat(&mut body, packets);
        let duration: u32 = durations.iter().sum();
        time += u64::from(duration);
        let size = u32::try_from(body.len() - at).ok().filter(|&n| n < 1 << 31).ok_or("fragment too large")?;
        refs.push((size, duration));
    }
    let mut out = Vec::new();
    ftyp(&mut out, true);
    moov(&mut out, s, None);
    full(&mut out, b"sidx", 0, 0, |b| {
        be32(b, TRACK_ID);
        be32(b, RATE);
        be32(b, 0); // earliest_presentation_time
        be32(b, 0); // first_offset: the first moof follows
        be16(b, 0);
        be16(b, refs.len() as u16);
        for &(size, duration) in &refs {
            be32(b, size);
            be32(b, duration);
            be32(b, 0x9000_0000); // starts with a SAP of type 1
        }
    });
    out.extend_from_slice(&body);
    Ok(out)
}

/// Repackages a complete Ogg Opus file as MP4. The Opus packets are copied
/// unchanged and the
/// OpusTags become iTunes-style metadata.
pub fn from_ogg_opus(ogg: &[u8], opts: &Mp4Options) -> Result<Vec<u8>, Mp4Error> {
    let s = read_ogg(ogg).map_err(Mp4Error)?;
    match opts.fragment {
        None => flat(&s),
        Some(target) => fragmented(&s, target),
    }
    .map_err(Mp4Error)
}
