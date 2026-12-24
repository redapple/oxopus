//! Opus packet framing: TOC byte and frame splitting (RFC 6716 §3).

/// The coding mode of a packet's frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// SILK alone: speech, up to wideband.
    Silk,
    /// SILK up to 8 kHz, CELT above.
    Hybrid,
    /// CELT alone: music and low delay.
    Celt,
}

/// The first byte of a packet, taken apart.
#[derive(Debug, Clone, Copy)]
pub struct Toc {
    /// The configuration number, 0 to 31.
    pub config: u8,
    /// The coding mode.
    pub mode: Mode,
    /// Whether the frames are coded in stereo.
    pub stereo: bool,
    /// Frame size in samples at 48 kHz.
    pub frame_size: usize,
    /// CELT end band implied by the bandwidth (13, 17, 19 or 21).
    pub end_band: usize,
}

impl Toc {
    /// Reads a TOC byte. Every value is valid.
    pub fn parse(b: u8) -> Toc {
        let config = b >> 3;
        let stereo = b & 4 != 0;
        let (mode, frame_size, end_band) = match config {
            0..=11 => (Mode::Silk, [480, 960, 1920, 2880][(config & 3) as usize], if config < 4 { 13 } else { 17 }),
            12..=15 => (Mode::Hybrid, [480, 960][(config & 1) as usize], if config < 14 { 19 } else { 21 }),
            _ => {
                let fs = [120, 240, 480, 960][(config & 3) as usize];
                let end = [13, 17, 19, 21][((config - 16) >> 2) as usize];
                (Mode::Celt, fs, end)
            }
        };
        Toc { config, mode, stereo, frame_size, end_band }
    }

    /// log2(frame_size / 120), i.e. the CELT `LM`.
    pub fn lm(&self) -> usize {
        match self.frame_size {
            120 => 0,
            240 => 1,
            480 => 2,
            _ => 3,
        }
    }
}

/// Why [`split`] rejected a packet: its framing breaks a rule of RFC 6716 section 3. The text is
/// for people, not for matching.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PacketError(&'static str);

impl std::fmt::Display for PacketError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for PacketError {}

/// Largest legal frame payload (RFC 6716 §3.2.1).
const MAX_FRAME: usize = 1275;

fn frame_len(d: &[u8], p: &mut usize) -> Result<usize, PacketError> {
    let b0 = *d.get(*p).ok_or(PacketError("truncated length"))? as usize;
    *p += 1;
    if b0 < 252 {
        Ok(b0)
    } else {
        let b1 = *d.get(*p).ok_or(PacketError("truncated length"))? as usize;
        *p += 1;
        Ok(b1 * 4 + b0) // at most 1275
    }
}

/// Splits a packet into its TOC and frame payloads.
pub fn split(pkt: &[u8]) -> Result<(Toc, Vec<&[u8]>), PacketError> {
    if pkt.is_empty() {
        return Err(PacketError("empty packet"));
    }
    let toc = Toc::parse(pkt[0]);
    let mut p = 1usize;
    let frames = match pkt[0] & 3 {
        0 => {
            if pkt.len() - 1 > MAX_FRAME {
                return Err(PacketError("frame longer than 1275 bytes"));
            }
            vec![&pkt[1..]]
        }
        1 => {
            let rest = &pkt[1..];
            if !rest.len().is_multiple_of(2) {
                return Err(PacketError("code 1 with odd length"));
            }
            let h = rest.len() / 2;
            if h > MAX_FRAME {
                return Err(PacketError("frame longer than 1275 bytes"));
            }
            vec![&rest[..h], &rest[h..]]
        }
        2 => {
            let n0 = frame_len(pkt, &mut p)?;
            if p + n0 > pkt.len() {
                return Err(PacketError("code 2 overflow"));
            }
            if pkt.len() - p - n0 > MAX_FRAME {
                return Err(PacketError("frame longer than 1275 bytes"));
            }
            vec![&pkt[p..p + n0], &pkt[p + n0..]]
        }
        _ => {
            let fc = *pkt.get(p).ok_or(PacketError("code 3 truncated"))?;
            p += 1;
            let vbr = fc & 0x80 != 0;
            let padded = fc & 0x40 != 0;
            let count = (fc & 0x3f) as usize;
            if count == 0 || count * toc.frame_size > 5760 {
                return Err(PacketError("bad frame count"));
            }
            let mut pad = 0usize;
            if padded {
                loop {
                    let b = *pkt.get(p).ok_or(PacketError("padding truncated"))? as usize;
                    p += 1;
                    pad += if b == 255 { 254 } else { b };
                    if b != 255 {
                        break;
                    }
                }
            }
            let end = pkt.len().checked_sub(pad).ok_or(PacketError("padding overflow"))?;
            let mut lens = Vec::with_capacity(count);
            if vbr {
                for _ in 0..count - 1 {
                    lens.push(frame_len(pkt, &mut p)?);
                }
                let used: usize = lens.iter().sum();
                lens.push(end.checked_sub(p + used).ok_or(PacketError("vbr overflow"))?);
            } else {
                let total = end.checked_sub(p).ok_or(PacketError("cbr overflow"))?;
                if total % count != 0 {
                    return Err(PacketError("cbr not divisible"));
                }
                lens.resize(count, total / count);
            }
            if lens.iter().any(|&l| l > MAX_FRAME) {
                return Err(PacketError("frame longer than 1275 bytes"));
            }
            let mut v = Vec::with_capacity(count);
            for l in lens {
                v.push(&pkt[p..p + l]);
                p += l;
            }
            v
        }
    };
    Ok((toc, frames))
}
