//! Playback of a whole Ogg Opus file.

use super::{last_granule, parse, OpusHead, ParseError};
use crate::opus::decoder::{DecodeError, OpusDecoder};
use crate::opus::packet;

/// Why [`OggOpusDecoder::new`] refused a file.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum OggDecodeError {
    /// Not a complete Ogg Opus file.
    Ogg(ParseError),
    /// Neither mono nor stereo (channel mapping family 0).
    UnsupportedChannels {
        /// Channels in the header.
        channels: u8,
        /// Mapping family in the header.
        mapping_family: u8,
    },
}

impl std::fmt::Display for OggDecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OggDecodeError::Ogg(e) => write!(f, "{e}"),
            OggDecodeError::UnsupportedChannels { channels, mapping_family } => {
                write!(f, "only mono and stereo are supported ({channels} channels, mapping family {mapping_family})")
            }
        }
    }
}

impl std::error::Error for OggDecodeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            OggDecodeError::Ogg(e) => Some(e),
            OggDecodeError::UnsupportedChannels { .. } => None,
        }
    }
}

impl From<ParseError> for OggDecodeError {
    fn from(e: ParseError) -> Self {
        OggDecodeError::Ogg(e)
    }
}

/// Decodes an Ogg Opus file as it is meant to be played: pre-skip and end padding removed, header
/// gain applied, in the channel count of the file, at 48 kHz.
///
/// Only the first logical stream of a chained file is decoded. The end is trimmed by the last
/// granule position, counted from the start of the file, so a cut from a longer stream that kept
/// its positions plays to the end of its last packet.
///
/// ```no_run
/// use oxopus::container::ogg::OggOpusDecoder;
///
/// let file = std::fs::read("in.opus")?;
/// let mut dec = OggOpusDecoder::new(&file)?;
/// let mut pcm = Vec::with_capacity(dec.samples() * dec.channels()); // interleaved f32
/// while dec.next_packet(&mut pcm)? {}
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct OggOpusDecoder {
    head: OpusHead,
    packets: std::vec::IntoIter<Vec<u8>>,
    dec: OpusDecoder,
    gain: f32,
    /// Samples per channel: decoded so far, and where playback starts and ends.
    at: usize,
    start: usize,
    end: usize,
    pcm: Vec<f32>,
}

/// Samples per channel a packet stands for, also when its audio does not decode.
fn duration(p: &[u8]) -> usize {
    packet::split(p).map_or(0, |(toc, frames)| toc.frame_size * frames.len())
}

impl OggOpusDecoder {
    /// Reads the headers and the packets of a complete file.
    pub fn new(file: &[u8]) -> Result<Self, OggDecodeError> {
        let ogg = parse(file)?;
        let OpusHead { channels, mapping_family, .. } = ogg.head;
        if mapping_family != 0 || !(1..=2).contains(&channels) {
            return Err(OggDecodeError::UnsupportedChannels { channels, mapping_family });
        }
        let total = ogg.packets.iter().map(|p| duration(p)).sum();
        let end = last_granule(file).map_or(total, |g| usize::try_from(g).unwrap_or(total).min(total));
        Ok(OggOpusDecoder {
            gain: 10f32.powf(f32::from(ogg.head.output_gain) / (20.0 * 256.0)),
            start: usize::from(ogg.head.pre_skip).min(end),
            end,
            at: 0,
            head: ogg.head,
            packets: ogg.packets.into_iter(),
            dec: OpusDecoder::new(),
            pcm: Vec::new(),
        })
    }

    /// The identification header.
    pub fn head(&self) -> &OpusHead {
        &self.head
    }

    /// Channels of the output, 1 or 2.
    pub fn channels(&self) -> usize {
        usize::from(self.head.channels)
    }

    /// Samples per channel of the whole output, at 48 kHz.
    pub fn samples(&self) -> usize {
        self.end - self.start
    }

    /// The decoder, for its settings.
    pub fn decoder_mut(&mut self) -> &mut OpusDecoder {
        &mut self.dec
    }

    /// Decodes the next packet and appends its interleaved samples to `out`, none if all of them
    /// are trimmed. Returns whether there was one.
    ///
    /// On an error silence takes the place of the packet, so the length stays right, and the next
    /// call goes on with the packet after it.
    pub fn next_packet(&mut self, out: &mut Vec<f32>) -> Result<bool, DecodeError> {
        let Some(p) = self.packets.next() else { return Ok(false) };
        self.pcm.clear();
        let result = self.dec.decode_packet(&p, &mut self.pcm);
        if result.is_err() {
            self.pcm.clear();
            self.pcm.resize(2 * duration(&p), 0.0);
        }
        let n = self.pcm.len() / 2;
        let from = self.start.clamp(self.at, self.at + n) - self.at;
        let to = self.end.clamp(self.at, self.at + n) - self.at;
        self.at += n;
        let frames = self.pcm.as_chunks::<2>().0[from.min(to)..to].iter();
        // mono: both channels are the same unless a packet was coded in stereo
        match (self.head.channels, self.head.output_gain) {
            (1, _) => out.extend(frames.map(|[l, r]| 0.5 * (l + r) * self.gain)),
            (_, 0) => out.extend(frames.flatten()),
            _ => out.extend(frames.flatten().map(|x| x * self.gain)),
        }
        result.map(|_| true)
    }
}
