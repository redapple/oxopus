//! OpusTags content as `opusenc` builds it: comments and pictures carried over
//! from a FLAC input (opus-tools 0.2 `flac.c`), ReplayGain turned into the
//! header's output gain and `R128_TRACK_GAIN`, and `METADATA_BLOCK_PICTURE`
//! built from the image bytes (libopusenc 0.3 `picture.c`).

/// Tags gathered for one output file, in the order they are written.
#[derive(Clone, Debug, Default)]
pub struct Tags {
    /// `NAME=value` strings.
    pub comments: Vec<String>,
    /// OpusHead output gain, Q7.8 dB (from the album gain).
    pub gain: i16,
    /// Bit `type` set once a picture of type 1 or 2 is in (one of each allowed).
    icons: u32,
}

const PICTURE_TAG: &str = "METADATA_BLOCK_PICTURE=";

impl Tags {
    /// Adds a picture of `kind` (0..=20, 3 is the front cover) from image file
    /// bytes. JPEG, PNG and GIF; dimensions are read from the image.
    pub fn add_picture(&mut self, image: &[u8], kind: u32, description: &str) -> Result<(), &'static str> {
        if kind > 20 || (1..=2).contains(&kind) && self.icons & (1 << kind) != 0 {
            return Err("invalid picture type, or a second file icon");
        }
        let (mime, mut info) = if image.starts_with(b"\xff\xd8\xff") {
            ("image/jpeg", jpeg_info(image))
        } else if image.starts_with(b"\x89PNG\r\n\x1a\n") {
            ("image/png", png_info(image))
        } else if image.starts_with(b"GIF87a") || image.starts_with(b"GIF89a") {
            ("image/gif", gif_info(image))
        } else {
            return Err("not a JPEG, PNG or GIF image");
        };
        // Width, height and depth are all set or all zero.
        if info[..3].contains(&0) {
            info = [0; 4];
        }
        if kind == 1 && (info[0] != 32 || info[1] != 32 || mime != "image/png") {
            return Err("a type 1 icon must be a 32x32 PNG");
        }
        let len = u32::try_from(image.len()).map_err(|_| "picture too large")?;
        let mut b = Vec::with_capacity(32 + mime.len() + description.len() + image.len());
        for field in [kind, mime.len() as u32] {
            b.extend_from_slice(&field.to_be_bytes());
        }
        b.extend_from_slice(mime.as_bytes());
        b.extend_from_slice(&(description.len() as u32).to_be_bytes());
        b.extend_from_slice(description.as_bytes());
        for field in [info[0], info[1], info[2], info[3], len] {
            b.extend_from_slice(&field.to_be_bytes());
        }
        b.extend_from_slice(image);
        if (1..=2).contains(&kind) {
            self.icons |= 1 << kind;
        }
        self.comments.push(format!("{PICTURE_TAG}{}", base64_encode(&b)));
        Ok(())
    }

    /// Carries over FLAC metadata blocks `(type, body)`: VORBIS_COMMENT (4) and
    /// PICTURE (6). Returns warnings for what was left out.
    pub fn add_flac_metadata(&mut self, blocks: &[(u8, &[u8])], comments: bool, pictures: bool) -> Vec<String> {
        let mut warnings = Vec::new();
        for &(kind, body) in blocks {
            match kind {
                4 if comments => self.add_vorbis_comments(body, &mut warnings),
                6 if pictures => {
                    let res = match flac_picture(body) {
                        Some((_, "-->", _, _)) => Err("picture URLs are not supported"),
                        Some((kind, _, description, image)) => self.add_picture(image, kind, &description),
                        None => Err("damaged PICTURE block"),
                    };
                    if let Err(e) = res {
                        warnings.push(format!("skipping a picture: {e}"));
                    }
                }
                _ => {}
            }
        }
        warnings
    }

    fn add_vorbis_comments(&mut self, mut body: &[u8], warnings: &mut Vec<String>) {
        let parsed = (|| {
            string_le(&mut body)?; // vendor
            let n = u32::from_le_bytes(take(&mut body, 4)?.try_into().ok()?);
            (0..n).map(|_| string_le(&mut body)).collect::<Option<Vec<_>>>()
        })();
        let Some(entries) = parsed else {
            warnings.push("damaged VORBIS_COMMENT block: comments skipped".into());
            return;
        };
        let (mut reference, mut album, mut track) = (89.0f64, None, None);
        for entry in entries {
            // C strings: opusenc stops at a NUL.
            let raw = entry.split(|&b| b == 0).next().unwrap_or_default();
            let text = String::from_utf8_lossy(raw);
            let gain = |name: &str| {
                let head = text.get(..name.len())?;
                head.eq_ignore_ascii_case(name).then(|| leading_number(&text[name.len()..]))
            };
            let mut take_gain = |value: Option<f64>, into: &mut Option<f64>| match value {
                Some(v) => *into = Some(v),
                None => warnings.push(format!("invalid ReplayGain tag: {text}")),
            };
            if let Some(v) = gain("REPLAYGAIN_REFERENCE_LOUDNESS=") {
                let mut r = None;
                take_gain(v, &mut r);
                reference = r.unwrap_or(reference);
            } else if let Some(v) = gain("REPLAYGAIN_ALBUM_GAIN=") {
                take_gain(v, &mut album);
            } else if let Some(v) = gain("REPLAYGAIN_TRACK_GAIN=") {
                take_gain(v, &mut track);
            } else if gain("REPLAYGAIN_ALBUM_PEAK=").is_some() || gain("REPLAYGAIN_TRACK_PEAK=").is_some() {
            } else if !text.contains('=') {
                warnings.push(format!("discarding a comment not in the form name=value: {text}"));
            } else {
                self.comments.push(text.into_owned());
            }
        }
        // The header gain is the album gain, moved to the R128 reference level;
        // the track gain is relative to it.
        if let Some(a) = album {
            self.gain = q78(256.0 * (a + (84.0 - reference)) + 0.5);
        }
        if let Some(t) = track {
            let gain = q78(256.0 * (t - album.unwrap_or(0.0)) + 0.5);
            self.comments.push(format!("R128_TRACK_GAIN={gain}"));
        }
    }
}

fn q78(g: f64) -> i16 {
    if g < -32768.0 {
        -32768
    } else if g < 32767.0 {
        g.floor() as i16
    } else {
        32767
    }
}

/// The number a string starts with, as `strtod` reads `-6.50 dB`.
fn leading_number(s: &str) -> Option<f64> {
    let s = s.trim_start();
    let end = s.find(|c: char| !(c.is_ascii_digit() || "+-.eE".contains(c))).unwrap_or(s.len());
    (1..=end).rev().find_map(|n| s[..n].parse().ok())
}

fn take<'a>(data: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
    let (head, tail) = data.split_at_checked(n)?;
    *data = tail;
    Some(head)
}

fn string_le<'a>(data: &mut &'a [u8]) -> Option<&'a [u8]> {
    let n = u32::from_le_bytes(take(data, 4)?.try_into().ok()?);
    take(data, n as usize)
}

/// `(type, MIME type, description, image)` of a FLAC PICTURE block, which is
/// also what a `METADATA_BLOCK_PICTURE` tag holds.
pub(crate) fn flac_picture(mut body: &[u8]) -> Option<(u32, &str, String, &[u8])> {
    let be = |d: &mut &[u8]| Some(u32::from_be_bytes(take(d, 4)?.try_into().ok()?));
    let kind = be(&mut body)?;
    let n = be(&mut body)? as usize;
    let mime = std::str::from_utf8(take(&mut body, n)?).ok()?;
    let n = be(&mut body)? as usize;
    let description = String::from_utf8_lossy(take(&mut body, n)?).into_owned();
    take(&mut body, 16)?;
    let n = be(&mut body)? as usize;
    Some((kind, mime, description, take(&mut body, n)?))
}

fn be16_at(d: &[u8], at: usize) -> u32 {
    u32::from(u16::from_be_bytes([d[at], d[at + 1]]))
}

fn be32_at(d: &[u8], at: usize) -> u32 {
    u32::from_be_bytes([d[at], d[at + 1], d[at + 2], d[at + 3]])
}

/// `[width, height, depth, colors]`, zeros where not found.
fn jpeg_info(d: &[u8]) -> [u32; 4] {
    let mut at = 2;
    loop {
        while at < d.len() && d[at] != 0xff {
            at += 1;
        }
        while at < d.len() && d[at] == 0xff {
            at += 1;
        }
        let Some(&marker) = d.get(at) else { break };
        at += 1;
        if at >= d.len() || (0xd8..=0xda).contains(&marker) {
            break;
        }
        if (0xd0..=0xd7).contains(&marker) {
            continue;
        }
        if d.len() - at < 2 {
            break;
        }
        let len = be16_at(d, at) as usize;
        if len < 2 || d.len() - at < len {
            break;
        }
        if marker == 0xc0 || (marker > 0xc0 && marker < 0xd0 && marker & 3 != 0) {
            if len >= 8 {
                return [be16_at(d, at + 5), be16_at(d, at + 3), u32::from(d[at + 2]) * u32::from(d[at + 7]), 0];
            }
            break;
        }
        at += len;
    }
    [0; 4]
}

fn png_info(d: &[u8]) -> [u32; 4] {
    let mut info = [0; 4];
    let mut palette = false;
    let mut at = 8;
    while d.len() - at >= 12 {
        let len = be32_at(d, at) as usize;
        if len > d.len() - (at + 12) {
            break;
        }
        let name = &d[at + 4..at + 8];
        if len == 13 && name == b"IHDR" {
            info[0] = be32_at(d, at + 8);
            info[1] = be32_at(d, at + 12);
            let (bits, color) = (u32::from(d[at + 16]), d[at + 17]);
            if color == 3 {
                info[2] = 24;
                palette = true;
            } else {
                info[2] = bits
                    * match color {
                        0 => 1,
                        2 => 3,
                        4 => 2,
                        6 => 4,
                        _ => 0,
                    };
                break;
            }
        } else if palette && name == b"PLTE" {
            info[3] = (len / 3) as u32;
            break;
        }
        at += 12 + len;
    }
    info
}

fn gif_info(d: &[u8]) -> [u32; 4] {
    if d.len() < 14 {
        return [0; 4];
    }
    let le = |at: usize| u32::from(u16::from_le_bytes([d[at], d[at + 1]]));
    [le(6), le(8), 24, 1 << ((d[10] & 7) + 1)]
}

const BASE64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn base64_encode(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let v = c.iter().enumerate().fold(0u32, |v, (i, &b)| v | u32::from(b) << (16 - 8 * i));
        for i in 0..4 {
            out.push(if i <= c.len() { BASE64[(v >> (18 - 6 * i)) as usize & 63] as char } else { '=' });
        }
    }
    out
}

pub(crate) fn base64_decode(text: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let (mut acc, mut bits) = (0u32, 0);
    for &c in text.iter().take_while(|&&c| c != b'=') {
        acc = (acc << 6) | BASE64.iter().position(|&x| x == c)? as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Some(out)
}
