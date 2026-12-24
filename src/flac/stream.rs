//! FLAC decoding from a reader, for files that should not be held in memory.

use super::{metadata_blocks, BitReader, Decoder, FlacError, Info, Scratch};
use std::io::{ErrorKind, Read};

/// Bytes kept ahead of the read position; typical frames are 5 to 20 KB.
const WINDOW: usize = 256 << 10;
/// No frame is longer: 65535 samples of 8 channels at 33 bits, plus headers.
const MAX_FRAME: usize = 4 << 20;

/// [`Decoder`] over any [`Read`]: the same frames, with a window of the stream in memory.
pub struct StreamDecoder<R> {
    src: R,
    buf: Vec<u8>,
    /// Start of the next frame in `buf`.
    pos: usize,
    eof: bool,
    /// The bytes before the first frame (`fLaC` marker and metadata blocks).
    header: Vec<u8>,
    info: Info,
    scratch: Scratch,
    left: usize,
}

/// Reads until `buf` holds `want` bytes or the source ends; returns whether it ended.
fn fill(src: &mut impl Read, buf: &mut Vec<u8>, want: usize) -> Result<bool, FlacError> {
    while buf.len() < want {
        let missing = (want - buf.len()) as u64;
        match src.by_ref().take(missing).read_to_end(buf) {
            Ok(0) => return Ok(true),
            Ok(_) => {}
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(_) => return Err(FlacError::Read),
        }
    }
    Ok(false)
}

impl<R: Read> StreamDecoder<R> {
    /// Reads and parses the metadata.
    pub fn new(mut src: R) -> Result<Self, FlacError> {
        let mut buf = Vec::new();
        let mut want = WINDOW;
        loop {
            let eof = fill(&mut src, &mut buf, want)?;
            match Decoder::new(&buf) {
                Ok(d) => {
                    let (pos, info, left) = (d.br.byte_pos(), d.info, d.left);
                    let header = buf[..pos].to_vec();
                    return Ok(StreamDecoder { src, buf, pos, eof, header, info, scratch: Scratch::default(), left });
                }
                // cut inside the metadata (a large picture): read on
                Err(FlacError::Corrupt) if !eof => want *= 2,
                Err(e) => return Err(e),
            }
        }
    }

    pub fn info(&self) -> Info {
        self.info
    }

    /// The metadata blocks, as [`metadata_blocks`] gives them.
    pub fn metadata_blocks(&self) -> Vec<(u8, &[u8])> {
        metadata_blocks(&self.header)
    }

    /// [`Decoder::next_frame`]. After an error the samples of earlier frames stay valid and
    /// nothing is appended to `out`.
    pub fn next_frame(&mut self, out: &mut Vec<i32>) -> Result<bool, FlacError> {
        let start = out.len();
        let mut want = WINDOW;
        loop {
            if !self.eof && self.buf.len() - self.pos < want {
                self.buf.drain(..self.pos);
                self.pos = 0;
                self.eof = fill(&mut self.src, &mut self.buf, want + WINDOW)?;
            }
            let data = &self.buf[self.pos..];
            let mut d = Decoder {
                data,
                br: BitReader::new(data),
                info: self.info,
                scratch: std::mem::take(&mut self.scratch),
                left: self.left,
            };
            let r = d.next_frame(out);
            let (used, left) = (d.br.byte_pos(), d.left);
            self.scratch = d.scratch;
            match r {
                Ok(more) => {
                    self.pos += used;
                    self.left = left;
                    return Ok(more);
                }
                Err(e) => {
                    out.truncate(start);
                    // Perhaps only cut by the window: every frame is CRC-checked, so a cut one
                    // never decodes.
                    if self.eof || want >= MAX_FRAME {
                        return Err(e);
                    }
                    want *= 4;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Hands out a few bytes at a time.
    struct Drip<'a>(&'a [u8]);
    impl Read for Drip<'_> {
        fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
            let n = b.len().min(self.0.len()).min(1009);
            b[..n].copy_from_slice(&self.0[..n]);
            self.0 = &self.0[n..];
            Ok(n)
        }
    }

    /// The same samples, or the same error after the same samples, as [`Decoder`], on whole, cut
    /// and damaged files. The metadata is padded so that it outgrows the window.
    #[test]
    fn matches_the_in_memory_decoder() {
        let mut files = 0;
        for e in std::fs::read_dir("tests/data").unwrap() {
            let p = e.unwrap().path();
            if p.extension().is_none_or(|x| x != "flac") {
                continue;
            }
            files += 1;
            let whole = std::fs::read(&p).unwrap();
            let mut padded = whole[..4].to_vec();
            padded.extend(whole[4..42].iter()); // STREAMINFO
            padded[4] &= 0x7f;
            let last = whole[4] & 0x80;
            padded.extend([last | 1, 0x06, 0, 0]);
            padded.resize(padded.len() + 0x06_0000, 0);
            padded.extend(&whole[42..]);
            let mut bad = whole.clone();
            let at = whole.len() * 2 / 3;
            bad[at] ^= 0x55;
            for data in [&whole[..], &whole[..whole.len() / 2], &bad, &padded] {
                let all = |next: &mut dyn FnMut(&mut Vec<i32>) -> Result<bool, FlacError>| {
                    let mut out = Vec::new();
                    loop {
                        let n = out.len();
                        match next(&mut out) {
                            Ok(true) => {}
                            Ok(false) => return (out, None),
                            Err(e) => {
                                out.truncate(n);
                                return (out, Some(e));
                            }
                        }
                    }
                };
                let mut a = Decoder::new(data).unwrap();
                let mut b = StreamDecoder::new(Drip(data)).unwrap();
                assert_eq!(b.metadata_blocks(), metadata_blocks(data));
                let (x, y) = (all(&mut |o| a.next_frame(o)), all(&mut |o| b.next_frame(o)));
                assert!(x == y, "{p:?}: {} samples {:?}, {} samples {:?}", x.0.len(), x.1, y.0.len(), y.1);
            }
        }
        assert!(files > 0);
    }
}
