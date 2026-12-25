//! Output must be bit-identical to libopus (float build, OPUS_DISABLE_INTRINSICS,
//! no FLOAT_APPROX). Hashes are FNV-1a over the f32le output of
//! `opus_decode_float` on a stereo 48 kHz decoder (tools/refdec.c).

use oxopus::container::ogg;
use oxopus::opus::decoder::OpusDecoder;

fn fnv1a(pcm: &[f32]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for s in pcm {
        for b in s.to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
    }
    h
}

fn check(name: &str, samples: usize, expect: u64) {
    let data = std::fs::read(format!("{}/tests/data/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap();
    let ogg = ogg::parse(&data).unwrap();
    let mut dec = OpusDecoder::new();
    let mut pcm = Vec::new();
    for p in &ogg.packets {
        dec.decode_packet(p, &mut pcm).unwrap();
    }
    assert_eq!(pcm.len(), samples, "{name}: length");
    assert_eq!(fnv1a(&pcm), expect, "{name}: output differs from libopus");
}

#[test]
fn stereo_64k_20ms() {
    check("stereo64.opus", 577920, 0xaeea2f754d6d0d37);
}

#[test]
fn mono_24k_5ms_lowdelay() {
    check("mono24_5ms.opus", 384480, 0xe576ed8dfd3e2981);
}

#[test]
fn wideband_160k_60ms_code3() {
    check("wb160_60ms.opus", 385920, 0x697c15b8549a515a);
}

/// Length-prefixed raw packets (u32le length + payload), see tools/ogg2pkts.py.
fn check_pkts(name: &str, samples: usize, expect: u64) {
    let data = std::fs::read(format!("{}/tests/data/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap();
    let mut dec = OpusDecoder::new();
    let mut pcm = Vec::new();
    let mut p = 0;
    while p + 4 <= data.len() {
        let n = u32::from_le_bytes(data[p..p + 4].try_into().unwrap()) as usize;
        dec.decode_packet(&data[p + 4..p + 4 + n], &mut pcm).unwrap();
        p += 4 + n;
    }
    assert_eq!(pcm.len(), samples, "{name}: length");
    assert_eq!(fnv1a(&pcm), expect, "{name}: output differs from libopus");
}

/// SILK-only, mono, WB 20 ms, 24 kbps speech (excerpt of a 22.05 kHz recording).
#[test]
fn silk_wb_20ms_speech() {
    check_pkts("silk_wb20_speech.pkts", 480000, 0xd795c3a17b2d07c9);
}

/// SILK-only NB, 60 ms frames (three 20 ms SILK frames per packet).
#[test]
fn silk_nb_60ms_speech() {
    check_pkts("silk_nb60_speech.pkts", 460800, 0xc4d5514feeb9bfd);
}

/// SILK-only MB, 10 ms frames (12 kHz internal rate, 120-sample frames).
#[test]
fn silk_mb_10ms() {
    check_pkts("silk_mb10_music.pkts", 384000, 0x46f6b1ebd4dffa55);
}

/// SILK with in-band FEC (LBRR) and a bandwidth switch, which makes the
/// encoder attach 5 ms CELT redundancy frames to the packets around it.
#[test]
fn silk_fec_and_redundancy() {
    check_pkts("silk_fec_bwswitch.pkts", 115200, 0x371ea8a4158439ad);
}

/// Fast mode is not bit-exact, but must stay within a few ulp of libopus:
/// check it against exact mode (which is libopus-identical) at > 120 dB SNR.
#[test]
fn fast_mode_close_to_exact() {
    let data = std::fs::read(format!("{}/tests/data/stereo64.opus", env!("CARGO_MANIFEST_DIR"))).unwrap();
    let ogg = ogg::parse(&data).unwrap();
    let (mut e, mut f) = (OpusDecoder::new(), OpusDecoder::new());
    f.set_fast(true);
    let (mut pe, mut pf) = (Vec::new(), Vec::new());
    for p in &ogg.packets {
        e.decode_packet(p, &mut pe).unwrap();
        f.decode_packet(p, &mut pf).unwrap();
    }
    let (mut sig, mut err) = (0f64, 0f64);
    for (a, b) in pe.iter().zip(&pf) {
        sig += (*a as f64).powi(2);
        err += (*a as f64 - *b as f64).powi(2);
    }
    let snr = 10.0 * (sig / err.max(1e-300)).log10();
    eprintln!("fast mode SNR {snr:.1} dB");
    assert!(snr > 120.0, "fast mode SNR {snr:.1} dB");
}

/// Hybrid (SILK WB + CELT from band 17), mono FB, 20 ms, 24 kbps radio.
#[test]
fn hybrid_mono_fb_20ms() {
    check_pkts("hyb_mono_fb20.pkts", 960000, 0x2bfffc41a545cf39);
}

/// Hybrid, mono SWB, 10 ms, 32 kbps radio.
#[test]
fn hybrid_mono_swb_10ms() {
    check_pkts("hyb_mono_swb10.pkts", 960000, 0x870d113e7422c19d);
}

/// Hybrid, stereo FB, 20 ms, 48 kbps radio (stereo SILK + stereo CELT).
#[test]
fn hybrid_stereo_fb_20ms() {
    check_pkts("hyb_stereo_fb20.pkts", 960000, 0x146391e085ca9fff);
}

/// SILK-only stereo WB 20 ms with in-band FEC (LBRR) and mid-only frames.
#[test]
fn silk_stereo_fec_20ms() {
    check_pkts("silk_stereo_fec20.pkts", 1440000, 0x4825e6d77d24e777);
}

/// Corrupt or truncated containers and packets must return errors, not panic.
#[test]
fn malformed_input_is_rejected() {
    let data = std::fs::read(format!("{}/tests/data/stereo64.opus", env!("CARGO_MANIFEST_DIR"))).unwrap();
    for cut in [0, 10, 100, 137, 30000, data.len() - 1] {
        let _ = ogg::parse(&data[..cut]);
    }
    // Implicit-length frames over 1275 bytes (code 0, code 2 second frame).
    assert!(oxopus::opus::packet::split(&vec![0u8; 1277]).is_err());
    let mut p = vec![0x02u8, 1];
    p.resize(2 + 1 + 1276, 0);
    assert!(oxopus::opus::packet::split(&p).is_err());
    assert!(oxopus::opus::packet::split(&vec![0u8; 1276]).is_ok());
}

/// `decode_packet_into` produces the same samples as `decode_packet`, and
/// rejects a buffer that is too small.
#[test]
fn decode_packet_into_matches_vec_api() {
    let data = std::fs::read(format!("{}/tests/data/silk_stereo_fec20.pkts", env!("CARGO_MANIFEST_DIR"))).unwrap();
    let (mut a, mut b) = (OpusDecoder::new(), OpusDecoder::new());
    let (mut va, mut buf) = (Vec::new(), vec![0f32; 2 * 5760]);
    let mut p = 0;
    while p + 4 <= data.len() {
        let n = u32::from_le_bytes(data[p..p + 4].try_into().unwrap()) as usize;
        let pkt = &data[p + 4..p + 4 + n];
        let before = va.len();
        let na = a.decode_packet(pkt, &mut va).unwrap();
        let nb = b.decode_packet_into(pkt, &mut buf).unwrap();
        assert_eq!(na, nb);
        assert_eq!(&va[before..], &buf[..2 * nb]);
        p += 4 + n;
    }
    let mut tiny = [0f32; 8];
    assert!(OpusDecoder::new().decode_packet_into(&data[4..4 + 40], &mut tiny).is_err());
}

/// A mono frame is synthesized once while both channels' state is identical.
/// Mono -> stereo -> mono -> hybrid-mono must still match the two-channel path.
#[test]
fn mono_shortcut_matches_two_channel_path() {
    let dir = format!("{}/tests/data", env!("CARGO_MANIFEST_DIR"));
    let mono = ogg::parse(&std::fs::read(format!("{dir}/mono24_5ms.opus")).unwrap()).unwrap().packets;
    let stereo = ogg::parse(&std::fs::read(format!("{dir}/stereo64.opus")).unwrap()).unwrap().packets;
    let mut stream: Vec<&[u8]> = Vec::new();
    stream.extend(mono[..150].iter().map(|p| &p[..]));
    stream.extend(stereo[..40].iter().map(|p| &p[..]));
    stream.extend(mono[150..300].iter().map(|p| &p[..]));
    stream.extend(stereo[40..60].iter().map(|p| &p[..]));
    stream.extend(mono[300..450].iter().map(|p| &p[..]));
    let run = |shortcut: bool| {
        let mut dec = OpusDecoder::new();
        dec.set_mono_shortcut(shortcut);
        let mut pcm = Vec::new();
        for p in &stream {
            dec.decode_packet(p, &mut pcm).unwrap();
        }
        pcm
    };
    let (a, b) = (run(true), run(false));
    assert!(a.len() > 100_000);
    assert_eq!(fnv1a(&a), fnv1a(&b), "mono shortcut changed the output");
}

#[test]
fn decode_errors_are_std_errors() {
    use oxopus::opus::decoder::{DecodeError, OpusDecoder};
    let mut dec = OpusDecoder::new();
    let e: Box<dyn std::error::Error> = dec.decode_packet(&[], &mut Vec::new()).unwrap_err().into();
    assert_eq!(e.to_string(), "invalid packet: empty packet");
    // One 2.5 ms CELT frame needs 240 output values.
    let e = dec.decode_packet_into(&[0xe0, 0], &mut [0.0; 239]).unwrap_err();
    assert!(matches!(e, DecodeError::BufferTooSmall), "{e:?}");
}

#[test]
fn ogg_parse_errors() {
    use oxopus::container::ogg::{parse, OggWriter, ParseError};
    let err = |data: &[u8]| parse(data).err().unwrap();
    assert_eq!(err(&[]), ParseError::MissingHeaders);
    assert_eq!(err(&[0; 27]), ParseError::BadCapturePattern { offset: 0 });
    let mut w = OggWriter::new(1);
    w.page(&[&[0u8; 19], b"tags"], 0, 0x02);
    let page = w.into_bytes();
    assert_eq!(err(&page), ParseError::NotOpusHead);
    assert_eq!(err(&page[..28]), ParseError::TruncatedSegmentTable { offset: 0 });
    assert_eq!(err(&page[..30]), ParseError::TruncatedPageBody { offset: 29 });
    let boxed: Box<dyn std::error::Error> = err(&[]).into();
    assert_eq!(boxed.to_string(), "missing Opus headers");
}

/// `decode_packet_i24` against `opus_decode24` of libopus 1.6.1 (`refdec x.pkts out.i32 24`).
/// The fixture goes past full scale, so this also pins the absence of a clamp.
#[test]
fn int24_output_matches_libopus() {
    let data = std::fs::read(format!("{}/tests/data/enc_syn_c2_20ms.pkts", env!("CARGO_MANIFEST_DIR"))).unwrap();
    let mut dec = OpusDecoder::new();
    let (mut pcm, mut p) = (Vec::new(), 0);
    while p + 4 <= data.len() {
        let n = u32::from_le_bytes(data[p..p + 4].try_into().unwrap()) as usize;
        dec.decode_packet_i24(&data[p + 4..p + 4 + n], &mut pcm).unwrap();
        p += 4 + n;
    }
    assert_eq!(pcm.len(), 96000);
    assert!(pcm.iter().any(|&v| !(-8_388_608..=8_388_607).contains(&v)));
    let hash = pcm
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .fold(0xcbf29ce484222325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100000001b3));
    assert_eq!(hash, 0x3f43d7e658797cf9);
}

/// Runs of SILK, hybrid and CELT packets spliced from forced-mode libopus streams (mono and
/// stereo, 2.5 to 60 ms), so that mode switches come without redundancy frames and are bridged
/// by concealment: SILK PLC and CNG, CELT noise and pitch concealment.
#[test]
fn mode_switches_without_redundancy() {
    check_pkts("switch_no_redundancy.pkts", 1171200, 0x7b89052755f253e1);
}
