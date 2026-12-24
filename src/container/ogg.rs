//! Ogg Opus files (RFC 3533, RFC 7845): [`OggOpusDecoder`] plays one, [`parse`] takes one apart,
//! [`OggWriter`] and [`write_opus`] build one.

mod decoder;
pub use decoder::{OggDecodeError, OggOpusDecoder};

/// The identification header (RFC 7845 section 5.1).
#[derive(Clone, Debug)]
pub struct OpusHead {
    /// Channels of the output.
    pub channels: u8,
    /// 48 kHz samples to drop from the start of the decoded audio.
    pub pre_skip: u16,
    /// Sample rate of the original input: for information, Opus decodes at 48 kHz.
    pub input_sample_rate: u32,
    /// Gain to apply to the output, in dB as Q7.8.
    pub output_gain: i16,
    /// 0 for mono and stereo, the only one this crate decodes.
    pub mapping_family: u8,
}

/// The first logical stream of an Ogg Opus file.
#[derive(Clone, Debug)]
pub struct OggOpus {
    /// The identification header.
    pub head: OpusHead,
    /// The audio packets, without the two header packets.
    pub packets: Vec<Vec<u8>>,
}

/// Why [`parse`] failed. Offsets are in bytes from the start of the input.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ParseError {
    /// No `OggS` where a page should start.
    BadCapturePattern {
        /// Where the page should start.
        offset: usize,
    },
    /// The input ends inside the segment table of the page at `offset`.
    TruncatedSegmentTable {
        /// Start of the page.
        offset: usize,
    },
    /// The input ends inside the segment that starts at `offset`.
    TruncatedPageBody {
        /// Start of the segment.
        offset: usize,
    },
    /// Fewer than the two header packets.
    MissingHeaders,
    /// The first packet is not a valid `OpusHead`.
    NotOpusHead,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ParseError::BadCapturePattern { offset } => write!(f, "bad capture pattern at {offset}"),
            ParseError::TruncatedSegmentTable { offset } => write!(f, "truncated segment table at {offset}"),
            ParseError::TruncatedPageBody { offset } => write!(f, "truncated page body at {offset}"),
            ParseError::MissingHeaders => f.write_str("missing Opus headers"),
            ParseError::NotOpusHead => f.write_str("first packet is not OpusHead"),
        }
    }
}

impl std::error::Error for ParseError {}

fn read_packets(data: &[u8]) -> Result<Vec<Vec<u8>>, ParseError> {
    let mut packets = Vec::new();
    let mut cur: Vec<u8> = Vec::new();
    let mut serial: Option<u32> = None;
    let mut p = 0usize;
    while p + 27 <= data.len() {
        if &data[p..p + 4] != b"OggS" {
            return Err(ParseError::BadCapturePattern { offset: p });
        }
        let page_serial = u32::from_le_bytes(data[p + 14..p + 18].try_into().unwrap());
        let nseg = data[p + 26] as usize;
        let lacing = data.get(p + 27..p + 27 + nseg).ok_or(ParseError::TruncatedSegmentTable { offset: p })?;
        let mut q = p + 27 + nseg;
        let ours = *serial.get_or_insert(page_serial) == page_serial;
        for &l in lacing {
            let seg = data.get(q..q + l as usize).ok_or(ParseError::TruncatedPageBody { offset: q })?;
            if ours {
                cur.extend_from_slice(seg);
                if l < 255 {
                    packets.push(std::mem::take(&mut cur));
                }
            }
            q += l as usize;
        }
        p = q;
    }
    Ok(packets)
}

/// Reads the first logical stream of a complete Ogg Opus file. Checksums are not verified.
pub fn parse(data: &[u8]) -> Result<OggOpus, ParseError> {
    let mut packets = read_packets(data)?;
    if packets.len() < 2 {
        return Err(ParseError::MissingHeaders);
    }
    let h = &packets[0];
    if h.len() < 19 || &h[..8] != b"OpusHead" {
        return Err(ParseError::NotOpusHead);
    }
    let head = OpusHead {
        channels: h[9],
        pre_skip: u16::from_le_bytes([h[10], h[11]]),
        input_sample_rate: u32::from_le_bytes(h[12..16].try_into().unwrap()),
        output_gain: i16::from_le_bytes([h[16], h[17]]),
        mapping_family: h[18],
    };
    packets.drain(..2);
    Ok(OggOpus { head, packets })
}

/// Granule position of the last page of the first logical stream that carries one: the
/// stream's length in 48 kHz samples, pre-skip included.
pub fn last_granule(data: &[u8]) -> Option<u64> {
    let (mut p, mut serial, mut last) = (0usize, None, None);
    while let Some(h) = data.get(p..p + 27).filter(|h| h.starts_with(b"OggS")) {
        let nseg = h[26] as usize;
        let lacing = data.get(p + 27..p + 27 + nseg)?;
        if *serial.get_or_insert(&h[14..18]) == &h[14..18] {
            let g = i64::from_le_bytes(h[6..14].try_into().unwrap());
            last = u64::try_from(g).ok().or(last);
        }
        p += 27 + nseg + lacing.iter().map(|&l| l as usize).sum::<usize>();
    }
    last
}

const fn crc_table() -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut r = (i as u32) << 24;
        let mut k = 0;
        while k < 8 {
            r = if r & 0x8000_0000 != 0 { (r << 1) ^ 0x04C1_1DB7 } else { r << 1 };
            k += 1;
        }
        t[i] = r;
        i += 1;
    }
    t
}

static CRC: [u32; 256] = crc_table();

/// Ogg page checksum over the concatenation of `parts` (the CRC field zeroed).
pub(crate) fn crc(parts: &[&[u8]]) -> u32 {
    parts.iter().flat_map(|p| p.iter()).fold(0, |c, &b| (c << 8) ^ CRC[((c >> 24) as u8 ^ b) as usize])
}

/// Ogg page writer for one logical stream (RFC 3533).
pub struct OggWriter {
    out: Vec<u8>,
    seq: u32,
    serial: u32,
}

impl OggWriter {
    /// A writer for the stream with this serial number.
    pub fn new(serial: u32) -> Self {
        OggWriter { out: Vec::new(), seq: 0, serial }
    }

    /// Appends one page holding `packets` (whole packets, at most 255 lacing
    /// segments in total). `flags`: 0x01 continued, 0x02 first page, 0x04 last page.
    pub fn page(&mut self, packets: &[&[u8]], granule: i64, flags: u8) {
        let mut segs = Vec::new();
        for p in packets {
            let mut l = p.len();
            while l >= 255 {
                segs.push(255u8);
                l -= 255;
            }
            segs.push(l as u8);
        }
        assert!(segs.len() <= 255, "too many lacing segments for one page");
        let start = self.out.len();
        let h = &mut self.out;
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
        for &b in &h[start..] {
            c = (c << 8) ^ CRC[((c >> 24) as u8 ^ b) as usize];
        }
        h[start + 22..start + 26].copy_from_slice(&c.to_le_bytes());
        self.seq += 1;
    }

    /// The pages written.
    pub fn into_bytes(self) -> Vec<u8> {
        self.out
    }
}

/// Builds a complete Ogg Opus file (RFC 7845) from equally long packets:
/// OpusHead (channel mapping family 0), OpusTags (only the vendor string) and
/// audio pages of up to 50 packets. `frame_samples` is the packet duration at
/// 48 kHz, `total_samples` the number of real input samples per channel (the
/// last page's granule position trims the padding of the final frame).
#[allow(clippy::too_many_arguments)]
pub fn write_opus(
    packets: &[Vec<u8>],
    frame_samples: usize,
    channels: u8,
    pre_skip: u16,
    input_sample_rate: u32,
    total_samples: u64,
    vendor: &str,
    serial: u32,
) -> Vec<u8> {
    let mut o = OggWriter::new(serial);
    let mut head = b"OpusHead".to_vec();
    head.extend_from_slice(&[1, channels]);
    head.extend_from_slice(&pre_skip.to_le_bytes());
    head.extend_from_slice(&input_sample_rate.to_le_bytes());
    head.extend_from_slice(&[0, 0, 0]);
    o.page(&[&head], 0, 0x02);
    let mut tags = b"OpusTags".to_vec();
    tags.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
    tags.extend_from_slice(vendor.as_bytes());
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
        let granule = if last { total_samples as i64 + pre_skip as i64 } else { (j * frame_samples) as i64 };
        let refs: Vec<&[u8]> = packets[i..j].iter().map(|p| &p[..]).collect();
        o.page(&refs, granule, if last { 0x04 } else { 0 });
        i = j;
    }
    o.into_bytes()
}
