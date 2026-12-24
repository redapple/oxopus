//! Fuzz target bodies, shared by the cargo-fuzz crate in `fuzz/` (libFuzzer,
//! nightly) and the dependency-free `fuzzlite` binary (stable). Each function
//! takes arbitrary bytes and panics only on a bug: a panic inside the library,
//! or a broken invariant checked here.
#![doc(hidden)]
#![allow(unknown_lints, clippy::chunks_exact_to_as_chunks)] // keep MSRV low

use crate::opus::decoder::{DecodeError, OpusDecoder};
use crate::opus::encoder::{
    Application, Bandwidth, Bitrate, EncodeError, EncoderConfig, ForceMode, OpusEncoder, RateMode,
};
use crate::opus::packet;
use crate::opusenc::writer::{OggOpusWriter, WriteError, WriterConfig};

/// Byte reader that yields zeros once the input is exhausted.
struct Bytes<'a>(&'a [u8]);

impl Bytes<'_> {
    fn u8(&mut self) -> u8 {
        match self.0.split_first() {
            Some((&b, rest)) => {
                self.0 = rest;
                b
            }
            None => 0,
        }
    }
    fn u16(&mut self) -> u16 {
        u16::from_le_bytes([self.u8(), self.u8()])
    }
    fn take(&mut self, n: usize) -> &[u8] {
        let n = n.min(self.0.len());
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        a
    }
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// Samples from raw bytes: either raw f32 bits (NaN, Inf, denormals, huge
/// values) or 16-bit PCM scaled to [-1, 1), chosen by `raw`.
fn samples(b: &[u8], raw: bool, out: &mut Vec<f32>) {
    out.clear();
    if raw {
        out.extend(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])));
    } else {
        out.extend(b.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0));
    }
}

/// `decode_packet`: a stream of packets (`[len: u8][payload]...`) through one
/// decoder. Each packet must decode to `frame_size * frames` samples per
/// channel, all finite, or be rejected; `decode_packet_into` must agree.
pub fn decode_packet(data: &[u8]) {
    let mut b = Bytes(data);
    let flags = b.u8();
    let mut dec = OpusDecoder::new();
    let mut dec2 = OpusDecoder::new();
    for d in [&mut dec, &mut dec2] {
        d.set_mono_shortcut(flags & 1 == 0);
        d.set_fast(flags & 2 != 0);
    }
    let mut out = Vec::new();
    let mut out2 = vec![0f32; 2 * 5760];
    while !b.is_empty() {
        let len = b.u8() as usize;
        let pkt = b.take(len);
        out.clear();
        let r = dec.decode_packet(pkt, &mut out);
        let r2 = dec2.decode_packet_into(pkt, &mut out2);
        match (&r, &r2) {
            (Ok(n), Ok(n2)) => {
                let (toc, frames) = packet::split(pkt).expect("decoded packet must split");
                assert_eq!(*n, toc.frame_size * frames.len(), "samples per channel");
                assert_eq!(n, n2);
                assert_eq!(out.len(), 2 * n);
                assert!(out.iter().all(|v| v.is_finite()), "non-finite output");
                assert!(out.iter().zip(&out2).all(|(a, b)| a.to_bits() == b.to_bits()), "decode_packet_into differs");
                assert_eq!(dec.final_range(), dec2.final_range());
            }
            (Err(_), Err(_)) => {}
            _ => panic!("decode_packet and decode_packet_into disagree: {r:?} vs {r2:?}"),
        }
    }
}

/// `ogg_parse`: arbitrary bytes, no panic (MP4 repackaging included); parsed packets decode without panic.
pub fn ogg_parse(data: &[u8]) {
    for fragment in [None, Some(4800)] {
        let _ = crate::container::mp4::from_ogg_opus(data, &crate::container::mp4::Mp4Options { fragment });
    }
    if let Ok(f) = crate::container::ogg::parse(data) {
        let mut dec = OpusDecoder::new();
        let mut out = Vec::new();
        for p in f.packets.iter().take(64) {
            out.clear();
            let _ = dec.decode_packet(p, &mut out);
        }
        // whole files keep to the length they announce, whatever their packets do
        if f.packets.len() <= 64 {
            if let Ok(mut file) = crate::container::ogg::OggOpusDecoder::new(data) {
                out.clear();
                while file.next_packet(&mut out).unwrap_or(true) {}
                assert_eq!(out.len(), file.samples() * file.channels());
            }
        }
    }
}

/// `encode`: an arbitrary configuration and frames. Every packet must fit the
/// buffer, decode, and leave the decoder with the encoder's final range.
pub fn encode(data: &[u8]) {
    let mut b = Bytes(data);
    let c0 = b.u8();
    let c1 = b.u8();
    let c2 = b.u8();
    let ch = 1 + (c0 & 1) as usize;
    let frame = [120usize, 240, 480, 960][(c0 >> 1 & 3) as usize];
    let rate_mode = [RateMode::Cbr, RateMode::Vbr, RateMode::Cvbr, RateMode::Cvbr][(c0 >> 3 & 3) as usize];
    let raw = c0 & 0x20 != 0;
    let audio = c0 & 0x40 != 0;
    let (mut forced, mut switch_every, mut auto) = (None, 0usize, false);
    let bitrate_alt = (c2 as u16) << 8 | c1 as u16;
    let complexity = (c1 % 11) as i32;
    let lsb_depth = 8 + (c1 >> 4) as i32 % 17;
    let bitrate = match c2 & 3 {
        0 => Bitrate::Auto,
        1 => Bitrate::Max,
        _ => Bitrate::Bits(b.u16() as i32 * 12 + 1),
    };
    let bw =
        [Bandwidth::Auto, Bandwidth::Narrowband, Bandwidth::Wideband, Bandwidth::SuperWideband, Bandwidth::Fullband]
            [(c2 >> 2) as usize % 5];
    let Ok(mut enc) = OpusEncoder::new(EncoderConfig { channels: ch, bitrate, complexity, rate_mode, lsb_depth })
    else {
        return;
    };
    // kernel mode from a hash of the header bytes (exact, stock, fast preset; no-ops without AVX2+FMA)
    match (c0 ^ c1 ^ c2) % 3 {
        1 => {
            enc.set_stock_x86_kernels(true);
        }
        2 => {
            enc.set_fast(true);
        }
        _ => {}
    }
    // SILK analysis: fixed-point in about half the cases
    if c0.wrapping_add(c2) & 4 != 0 {
        enc.set_silk_fixed(true);
    }
    if audio {
        enc.set_application(Application::Audio);
        enc.set_bandwidth(bw);
        if c2 & 0x80 != 0 {
            enc.set_force_celt(true);
        } else if c0 & 0x80 != 0 {
            // forced SILK-only / hybrid, optionally switching to CELT and back every few frames
            let c3 = b.u8();
            switch_every = (c3 >> 1 & 7) as usize;
            if c3 & 0x80 == 0 {
                forced = Some(if c3 & 1 == 0 { ForceMode::Silk } else { ForceMode::Hybrid });
                enc.set_force_mode(forced);
            }
        }
        // otherwise libopus's own mode, bandwidth and channel decisions; every few frames
        // (`switch_every`) the bitrate alternates so that they cross their thresholds
        auto = forced.is_none() && c2 & 0x80 == 0;
    }
    let mut dec = OpusDecoder::new();
    let mut pcm = Vec::new();
    let mut out = Vec::new();
    let mut packet = vec![0u8; 1276 * 3];
    let (mut frames, mut celt) = (0usize, false);
    while !b.is_empty() {
        let max = 1 + b.u16() as usize % packet.len();
        let need = frame * ch * if raw { 4 } else { 2 };
        let bytes = b.take(need);
        samples(bytes, raw, &mut pcm);
        pcm.resize(frame * ch, 0.0);
        match enc.encode_float(&pcm, &mut packet[..max]) {
            Ok(n) => {
                assert!(n >= 1 && n <= max, "packet size {n} outside 1..={max}");
                let p = &packet[..n];
                out.clear();
                match dec.decode_packet(p, &mut out) {
                    Ok(_) => {
                        // Only packets with coded data carry a final range: the TOC-only
                        // packets libopus emits when there is no room (padded or not) set
                        // the encoder's to 0 and are a lost frame to the decoder.
                        let coded = packet::split(p).is_ok_and(|(_, fr)| fr.iter().all(|f| f.len() > 1));
                        if coded && (p[0] >> 3 >= 16 || forced.is_some() || auto) {
                            assert_eq!(
                                dec.final_range(),
                                enc.final_range(),
                                "final range, {n}-byte packet {frames}, toc {:#04x}",
                                p[0]
                            );
                        }
                    }
                    // A mono/stereo or bandwidth change is fine. A mode switch whose redundancy
                    // frame did not fit is one the decoder cannot follow (it needs PLC).
                    Err(DecodeError::Unsupported(_)) if forced.is_some() || auto => dec = OpusDecoder::new(),
                    Err(e) => panic!("encoder packet does not decode: {e:?}"),
                }
            }
            Err(EncodeError::Unsupported) => {
                enc.reset();
                dec = OpusDecoder::new();
            }
            Err(e) => panic!("encode_float failed: {e:?}"),
        }
        frames += 1;
        if switch_every != 0 && frames.is_multiple_of(switch_every) {
            celt = !celt;
            if auto {
                let r = if celt { Bitrate::Bits(bitrate_alt as i32 * 12 + 1) } else { bitrate };
                let _ = enc.set_bitrate(r);
            } else {
                enc.set_force_mode(if celt { Some(ForceMode::Celt) } else { forced });
            }
        }
    }
}

/// `oggopus`: the opusenc-compatible writer at an arbitrary input rate; the
/// file must parse and decode.
pub fn oggopus(data: &[u8]) {
    let mut b = Bytes(data);
    let c0 = b.u8();
    let ch = 1 + (c0 & 1) as usize;
    let rates = [8000u32, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000, 192000];
    let rate = rates[(c0 >> 1) as usize % rates.len()];
    let rate_mode = [RateMode::Cbr, RateMode::Vbr, RateMode::Cvbr][(c0 >> 5) as usize % 3];
    let c1 = b.u8();
    let bitrate = 6000 + b.u16() as i32 * 4;
    let cfg = WriterConfig {
        rate,
        channels: ch,
        bitrate: bitrate.min(256_000 * ch as i32),
        rate_mode,
        complexity: (c1 % 11) as i32,
        lsb_depth: 16,
        serial: 1,
        muxing_delay: 48000,
        comment_padding: 512,
        output_gain: 0,
        vendor: "fuzz".into(),
        comments: vec![],
    };
    let mut w = OggOpusWriter::new(Vec::new(), cfg).expect("valid writer config");
    let mut pcm = Vec::new();
    let mut unsupported = false;
    while !b.is_empty() && !unsupported {
        let n = b.u8() as usize * 8;
        samples(b.take(n * ch * 2), false, &mut pcm);
        pcm.truncate(pcm.len() / ch * ch);
        match w.write_float(&pcm) {
            Ok(()) => {}
            Err(WriteError::Encode(EncodeError::Unsupported)) => unsupported = true,
            Err(e) => panic!("write_float: {e}"),
        }
    }
    if unsupported {
        return;
    }
    let file = match w.finish() {
        Ok(f) => f,
        Err(WriteError::Encode(EncodeError::Unsupported)) => return,
        Err(e) => panic!("finish: {e}"),
    };
    let f = crate::container::ogg::parse(&file).expect("writer output must parse");
    assert_eq!(f.head.channels as usize, ch);
    let mut dec = OpusDecoder::new();
    let mut out = Vec::new();
    for p in &f.packets {
        out.clear();
        if let Err(e) = dec.decode_packet(p, &mut out) {
            assert!(matches!(e, DecodeError::Unsupported(_)), "writer packet does not decode: {e:?}");
        }
    }
}

/// A fuzz target body.
pub type Target = fn(&[u8]);

/// Target names, for the `fuzzlite` driver.
pub const TARGETS: [(&str, Target); 4] =
    [("decode_packet", decode_packet), ("ogg_parse", ogg_parse), ("encode", encode), ("oggopus", oggopus)];
