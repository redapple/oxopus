//! `OggOpusDecoder` and the `oxdec` tool: what a player would do with a file.

use oxopus::container::ogg::{self, OggDecodeError, OggOpusDecoder, OggWriter};
use oxopus::{Application, EncoderConfig, OpusDecoder, OpusEncoder};
use std::process::{Command, Output};

const FRAME: usize = 960;

fn encode(channels: usize, frames: usize) -> Vec<Vec<u8>> {
    let mut enc = OpusEncoder::new(EncoderConfig { channels, ..Default::default() }).unwrap();
    enc.set_application(Application::Audio);
    let mut packet = [0u8; 1276];
    (0..frames)
        .map(|k| {
            let pcm: Vec<f32> = (0..FRAME * channels)
                .map(|i| 0.4 * ((k * FRAME + i / channels) as f32 * (0.05 + 0.02 * (i % channels) as f32)).sin())
                .collect();
            let n = enc.encode_float(&pcm, &mut packet).unwrap();
            packet[..n].to_vec()
        })
        .collect()
}

/// A file by hand, for headers `ogg::write_opus` does not write.
fn file(packets: &[Vec<u8>], channels: u8, pre_skip: u16, gain: i16, family: u8, end: i64) -> Vec<u8> {
    let mut o = OggWriter::new(7);
    let mut head = b"OpusHead\x01".to_vec();
    head.push(channels);
    head.extend(pre_skip.to_le_bytes());
    head.extend(48_000u32.to_le_bytes());
    head.extend(gain.to_le_bytes());
    head.push(family);
    o.page(&[&head], 0, 2);
    o.page(&[b"OpusTags\0\0\0\0\0\0\0\0"], 0, 0);
    for (i, p) in packets.iter().enumerate() {
        let last = i + 1 == packets.len();
        o.page(&[p], if last { end } else { ((i + 1) * FRAME) as i64 }, if last { 4 } else { 0 });
    }
    o.into_bytes()
}

fn play(file: &[u8]) -> Vec<f32> {
    let mut dec = OggOpusDecoder::new(file).unwrap();
    let mut pcm = Vec::new();
    while dec.next_packet(&mut pcm).unwrap() {}
    assert_eq!(pcm.len(), dec.samples() * dec.channels());
    assert!(!dec.next_packet(&mut pcm).unwrap());
    pcm
}

fn raw(packets: &[Vec<u8>]) -> Vec<f32> {
    let (mut dec, mut pcm) = (OpusDecoder::new(), Vec::new());
    for p in packets {
        dec.decode_packet(p, &mut pcm).unwrap();
    }
    pcm
}

#[test]
fn trims_and_applies_the_gain() {
    let packets = encode(2, 10);
    let all = raw(&packets);
    // ends inside the last packet, on a packet boundary, in the first packet, beyond the audio
    for end in [9 * FRAME + 100, 10 * FRAME, 9 * FRAME, 400, 20 * FRAME] {
        let want = &all[2 * 312..2 * end.min(10 * FRAME)];
        assert_eq!(play(&file(&packets, 2, 312, 0, 0, end as i64)), want, "end {end}");
    }
    // pre-skip over more than a packet, and over everything
    assert_eq!(play(&file(&packets, 2, 2000, 0, 0, 9600)), &all[2 * 2000..]);
    assert!(play(&file(&packets, 2, 9700, 0, 0, 9600)).is_empty());
    // -6 dB
    let gain = 10f32.powf(-6.0 / 20.0);
    let want: Vec<f32> = all[2 * 312..].iter().map(|x| x * gain).collect();
    assert_eq!(play(&file(&packets, 2, 312, -6 * 256, 0, 9600)), want);
}

#[test]
fn mono_files_give_one_channel() {
    let packets = encode(1, 5);
    let want: Vec<f32> = raw(&packets).chunks(2).skip(312).map(|s| s[0]).collect();
    assert_eq!(play(&file(&packets, 1, 312, 0, 0, 4800)), want);
}

#[test]
fn a_corrupt_packet_is_silence() {
    let mut packets = encode(2, 4);
    packets[2] = vec![packets[2][0] | 3, 0]; // code 3 without frames: no duration either
    let f = file(&packets, 2, 0, 0, 0, 3 * FRAME as i64);
    let mut dec = OggOpusDecoder::new(&f).unwrap();
    assert_eq!(dec.samples(), 3 * FRAME);
    let mut pcm = Vec::new();
    let results: Vec<bool> = (0..4).map(|_| dec.next_packet(&mut pcm).is_ok()).collect();
    assert_eq!(results, [true, true, false, true]);
    assert_eq!(pcm.len(), 2 * 3 * FRAME);
}

#[test]
fn refuses_other_channel_layouts() {
    let packets = encode(2, 1);
    for (channels, mapping_family) in [(6, 1), (2, 1), (3, 0), (0, 0)] {
        let r = OggOpusDecoder::new(&file(&packets, channels, 0, 0, mapping_family, 960)).err();
        assert_eq!(r, Some(OggDecodeError::UnsupportedChannels { channels, mapping_family }));
    }
    assert!(matches!(OggOpusDecoder::new(b"RIFF").err(), Some(OggDecodeError::Ogg(_))));
}

#[test]
fn reset_is_a_new_decoder() {
    for channels in [1, 2] {
        let packets = encode(channels, 6);
        let mut dec = OpusDecoder::new();
        let mut first = Vec::new();
        packets.iter().for_each(|p| assert!(dec.decode_packet(p, &mut first).is_ok()));
        dec.reset();
        let mut again = Vec::new();
        packets.iter().for_each(|p| assert!(dec.decode_packet(p, &mut again).is_ok()));
        assert_eq!(first, again);
    }
}

fn oxdec(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_oxdec")).args(args).output().unwrap()
}

#[test]
fn the_tool_writes_wav_files() {
    let dir = std::env::temp_dir().join(format!("oxdec-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = |n: &str| dir.join(n).to_str().unwrap().to_string();
    // an odd number of 24-bit mono samples: the data chunk is padded
    let opus = file(&encode(1, 3), 1, 312, 0, 0, 2001);
    std::fs::write(path("in.opus"), &opus).unwrap();
    let pcm = play(&opus);
    assert_eq!(pcm.len(), 1689);
    for (bits, format, header) in [("16", 1u16, 44), ("24", 1, 44), ("32", 3, 58)] {
        let r = oxdec(&["--quiet", "--bits", bits, &path("in.opus"), &path("out.wav")]);
        assert!(r.status.success() && r.stderr.is_empty(), "{r:?}");
        let wav = std::fs::read(path("out.wav")).unwrap();
        let bytes = bits.parse::<usize>().unwrap() / 8;
        let u16_at = |i: usize| u16::from_le_bytes([wav[i], wav[i + 1]]);
        let u32_at = |i: usize| u32::from_le_bytes(wav[i..i + 4].try_into().unwrap()) as usize;
        assert_eq!((&wav[..4], u32_at(4)), (&b"RIFF"[..], wav.len() - 8));
        assert_eq!((u16_at(20), u16_at(22), u32_at(24)), (format, 1, 48_000));
        assert_eq!((&wav[header - 8..header - 4], u32_at(header - 4)), (&b"data"[..], bytes * pcm.len()));
        assert_eq!(wav.len(), header + (bytes * pcm.len()).next_multiple_of(2));
        for (s, x) in wav[header..].chunks_exact(bytes).zip(&pcm) {
            match bytes {
                2 => assert!((i16::from_le_bytes([s[0], s[1]]) as f32 - x * 32768.0).abs() <= 0.5),
                3 => assert!(((i32::from_le_bytes([0, s[0], s[1], s[2]]) >> 8) as f32 - x * 8_388_608.0).abs() <= 1.0),
                _ => assert_eq!(f32::from_le_bytes(s.try_into().unwrap()), *x),
            }
        }
        // the same on stdout
        assert_eq!(oxdec(&["--quiet", "--bits", bits, &path("in.opus"), "-"]).stdout, wav);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_tool_explains_itself() {
    for tool in [env!("CARGO_BIN_EXE_oxdec"), env!("CARGO_BIN_EXE_oxenc")] {
        let run = |args: &[&str]| Command::new(tool).args(args).output().unwrap();
        let text = |b: &[u8]| String::from_utf8(b.to_vec()).unwrap();
        for a in ["-h", "--help"] {
            let r = run(&[a]);
            assert!(r.status.success() && text(&r.stdout).starts_with("usage: ") && r.stderr.is_empty());
        }
        for a in ["-V", "--version"] {
            assert!(text(&run(&[a]).stdout).trim_end().ends_with(env!("CARGO_PKG_VERSION")));
        }
        for args in [&["--nonsense", "a", "b"][..], &["-x", "a", "b"], &["a"], &[]] {
            assert_eq!(run(args).status.code(), Some(2), "{args:?}");
        }
        let r = run(&["/nonexistent/in", "/nonexistent/out"]);
        assert_eq!(r.status.code(), Some(1));
        assert!(text(&r.stderr).contains("/nonexistent/in"));
    }
}

#[test]
fn errors_convert_and_print() {
    let e: Box<dyn std::error::Error> = Box::new(OggOpusDecoder::new(b"").err().unwrap());
    assert!(e.source().is_some() && !e.to_string().is_empty());
    let e = OpusDecoder::new().decode_packet(&[], &mut Vec::new()).unwrap_err();
    assert_eq!(e.to_string(), "invalid packet: empty packet");
    assert_eq!(ogg::parse(b"nope").err().map(|e| e.to_string()).as_deref(), Some("missing Opus headers"));
}
