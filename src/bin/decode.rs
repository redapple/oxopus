//! Decodes an Ogg Opus file (or length-prefixed raw packets with --raw) to
//! interleaved stereo f32le, including pre-skip, like the libopus harness.
//! With --wav24 (Ogg input only) the output is a playable 24-bit 48 kHz WAV instead: the
//! file's channel count, pre-skip and end padding trimmed, header gain applied.
use oxopus::container::ogg;
use oxopus::opus::decoder::{f32_to_i24, OpusDecoder};
use std::io::{BufWriter, Write};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let raw = args.iter().any(|a| a == "--raw");
    let files: Vec<&String> = args[1..].iter().filter(|a| !a.starts_with("--")).collect();
    let data = std::fs::read(files[0]).expect("read input");
    let packets: Vec<Vec<u8>> = if raw {
        let mut v = Vec::new();
        let mut p = 0;
        while p + 4 <= data.len() {
            let n = u32::from_le_bytes(data[p..p + 4].try_into().unwrap()) as usize;
            v.push(data[p + 4..p + 4 + n].to_vec());
            p += 4 + n;
        }
        v
    } else {
        ogg::parse(&data).expect("ogg").packets
    };
    let mut dec = OpusDecoder::new();
    dec.set_fast(args.iter().any(|a| a == "--fast"));
    // Samples per channel a packet stands for, also when its audio does not decode.
    let duration = |p: &[u8]| oxopus::opus::packet::split(p).map_or(0, |(toc, frames)| toc.frame_size * frames.len());
    let mut out =
        files.get(1).map(|path| BufWriter::with_capacity(1 << 16, std::fs::File::create(path).expect("create output")));
    // The part of the stream to write, in samples per channel, and how to write it.
    let (mut range, mut wav) = (0..usize::MAX, None);
    if args.iter().any(|a| a == "--wav24") {
        assert!(!raw, "--wav24 needs an Ogg Opus input");
        let head = ogg::parse(&data).expect("ogg").head;
        assert!(head.mapping_family == 0 && (1..=2).contains(&head.channels), "only mono and stereo");
        let total = packets.iter().map(|p| duration(p)).sum();
        let end = ogg::last_granule(&data).map_or(usize::MAX, |g| g as usize).min(total);
        range = usize::from(head.pre_skip).min(end)..end;
        let w = Wav24::new(head.channels, head.output_gain, range.len());
        out.as_mut().expect("output path").write_all(&w.header()).expect("write output");
        wav = Some(w);
    }
    let (mut pcm, mut bytes) = (Vec::new(), Vec::new());
    let mut at = 0usize;
    for (idx, p) in packets.iter().enumerate() {
        pcm.clear();
        if let Err(e) = dec.decode_packet(p, &mut pcm) {
            // Match the harness: a failed packet becomes silence.
            pcm.clear();
            pcm.resize(2 * duration(p), 0.0);
            if std::env::var_os("VERBOSE").is_some() {
                eprintln!("pkt {idx}: decode error: {e:?}");
            }
        }
        let n = pcm.len() / 2;
        let part = range.start.clamp(at, at + n) - at..range.end.clamp(at, at + n) - at;
        at += n;
        if let Some(out) = &mut out {
            let pcm = &pcm[2 * part.start.min(part.end)..2 * part.end];
            bytes.clear();
            match &wav {
                Some(w) => w.convert(pcm, &mut bytes),
                None => bytes.extend(pcm.iter().flat_map(|s| s.to_le_bytes())),
            }
            out.write_all(&bytes).expect("write output");
        }
    }
    if let Some(mut out) = out {
        if wav.is_some_and(|w| w.len & 1 == 1) {
            out.write_all(&[0]).expect("write output");
        }
        out.flush().expect("write output");
    }
}

/// A 24-bit 48 kHz WAV written from interleaved stereo f32.
struct Wav24 {
    channels: u8,
    gain: f32,
    /// Bytes in the data chunk.
    len: u32,
}

impl Wav24 {
    /// `gain_q8` is OpusHead's output gain in dB, `samples` the length per channel.
    fn new(channels: u8, gain_q8: i16, samples: usize) -> Self {
        let gain = 10f32.powf(f32::from(gain_q8) / (20.0 * 256.0));
        Wav24 { channels, gain, len: samples as u32 * u32::from(channels) * 3 }
    }

    fn header(&self) -> Vec<u8> {
        let (ch, len) = (u32::from(self.channels), self.len);
        let mut out = b"RIFF".to_vec();
        out.extend((36 + len + (len & 1)).to_le_bytes());
        out.extend(b"WAVEfmt ");
        out.extend(16u32.to_le_bytes());
        out.extend(1u16.to_le_bytes());
        out.extend(u16::from(self.channels).to_le_bytes());
        out.extend(48000u32.to_le_bytes());
        out.extend((48000 * ch * 3).to_le_bytes());
        out.extend((ch as u16 * 3).to_le_bytes());
        out.extend(24u16.to_le_bytes());
        out.extend(b"data");
        out.extend(len.to_le_bytes());
        out
    }

    fn convert(&self, stereo: &[f32], out: &mut Vec<u8>) {
        let mut put = |x: f32| {
            let v = f32_to_i24(x * self.gain).clamp(-8_388_608, 8_388_607);
            out.extend(&v.to_le_bytes()[..3]);
        };
        for f in stereo.as_chunks::<2>().0 {
            if self.channels == 1 {
                put(0.5 * (f[0] + f[1]));
            } else {
                put(f[0]);
                put(f[1]);
            }
        }
    }
}
