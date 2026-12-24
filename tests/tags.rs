//! OpusTags as opusenc builds them, their MP4 form, and tag packets larger than a page.

use oxopus::container::mp4::{from_ogg_opus, Mp4Options};
use oxopus::container::tags::Tags;
use oxopus::opus::encoder::RateMode;
use oxopus::opusenc::writer::{OggOpusWriter, WriterConfig};

fn vorbis_block(entries: &[&str]) -> Vec<u8> {
    let mut b = 1u32.to_le_bytes().to_vec();
    b.push(b'v');
    b.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for e in entries {
        b.extend_from_slice(&(e.len() as u32).to_le_bytes());
        b.extend_from_slice(e.as_bytes());
    }
    b
}

#[test]
fn replaygain_as_opusenc() {
    let block = vorbis_block(&["TITLE=t", "REPLAYGAIN_TRACK_GAIN=-6.54 dB", "replaygain_album_gain=-7.02 dB", "bad"]);
    let mut tags = Tags::default();
    let warnings = tags.add_flac_metadata(&[(4, &block)], true, true);
    assert_eq!(tags.gain, -3077);
    assert_eq!(tags.comments, ["TITLE=t", "R128_TRACK_GAIN=123"]);
    assert_eq!(warnings.len(), 1);
}

#[test]
fn damaged_blocks_and_pictures_only_warn() {
    let block = vorbis_block(&["A=1", "B=2"]);
    for cut in 0..block.len() {
        let mut tags = Tags::default();
        assert_eq!(tags.add_flac_metadata(&[(4, &block[..cut]), (6, &block[..cut])], true, true).len(), 2);
        assert!(tags.comments.is_empty());
    }
    // Truncated image headers must not panic.
    let png = b"\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR\0\0\0\x20\0\0\0\x20\x08\x03\0\0\0\0\0\0\0";
    let jpeg = b"\xff\xd8\xff\xc0\0\x11\x08\0\x30\0\x40\x03\0\0";
    for image in [&png[..], &jpeg[..], b"GIF89a\x40\0\x30\0\x80\0\0"] {
        for cut in 0..=image.len() {
            let _ = Tags::default().add_picture(&image[..cut], 3, "d");
        }
    }
}

/// An OpusTags packet over one page (65025 bytes) is continued, and MP4 keeps it.
#[test]
fn large_picture_spans_pages() {
    let mut tags = Tags::default();
    let mut image = b"\xff\xd8\xff".to_vec();
    image.resize(200_000, 7);
    tags.add_picture(&image, 3, "").unwrap();
    tags.comments.push("title=Ti".into());
    tags.comments.push("ISRC=FRZ039800212".into());
    tags.comments.push("TRACKNUMBER=3/12".into());
    let cfg = WriterConfig {
        rate: 48000,
        channels: 1,
        bitrate: 64000,
        rate_mode: RateMode::Vbr,
        complexity: 0,
        lsb_depth: 16,
        serial: 1,
        muxing_delay: 48000,
        comment_padding: 512,
        output_gain: -256,
        vendor: "v".into(),
        comments: tags.comments,
    };
    let mut w = OggOpusWriter::new(Vec::new(), cfg).unwrap();
    w.write_float(&[0.25; 4800]).unwrap();
    w.write_float(&[]).unwrap();
    let ogg = w.finish().unwrap();
    let stream = oxopus::container::ogg::parse(&ogg).unwrap();
    assert!(!stream.packets.is_empty());

    for fragment in [None, Some(4800)] {
        let mp4 = from_ogg_opus(&ogg, &Mp4Options { fragment }).unwrap();
        let has = |needle: &[u8]| mp4.windows(needle.len()).any(|w| w == needle);
        assert!(has(&image), "cover art");
        assert!(has(b"covr") && has(b"\xa9nam") && has(b"trkn"));
        assert!(has(b"ISRC") && has(b"FRZ039800212"));
        assert!(!has(b"METADATA_BLOCK_PICTURE"));
        // dOps: version, channels, pre-skip, rate, gain.
        assert!(has(&[b'd', b'O', b'p', b's', 0, 1, 1, 56, 0, 0, 0xbb, 0x80, 0xff, 0]));
    }
}
