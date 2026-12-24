//! `oxdec [options] in.opus out.wav`: decodes an Ogg Opus file to a 48 kHz WAV file, as it is
//! meant to be played (pre-skip and end padding removed, header gain applied).

use oxopus::container::ogg::OggOpusDecoder;
use oxopus::opus::decoder::f32_to_i24;
use std::io::{BufWriter, Read, Write};
use std::process::exit;

const HELP: &str = "\
usage: oxdec [OPTIONS] INPUT OUTPUT

Decodes INPUT, an Ogg Opus file (mono or stereo), to OUTPUT, a 48 kHz WAV file. Pre-skip and end
padding are removed and the header gain is applied. - is stdin or stdout.

  --bits 16|24|32    sample format: 16 or 24-bit integer, or 32-bit float (default: 16)
                     integers are rounded to nearest without dither, and clipped
  --fast             a little faster, not bit-exact with libopus (about 140 dB SNR)
  --quiet            no summary
  -h, --help         this text
  -V, --version      the version

exit status: 0 done, 1 error (also when some packets were corrupt: they are silence in OUTPUT),
2 wrong usage";

#[derive(Clone, Copy, PartialEq)]
enum Format {
    I16,
    I24,
    F32,
}

impl Format {
    fn bytes(self) -> usize {
        match self {
            Format::I16 => 2,
            Format::I24 => 3,
            Format::F32 => 4,
        }
    }

    fn convert(self, pcm: &[f32], out: &mut Vec<u8>) {
        match self {
            // ties to even, NaN to 0
            Format::I16 => out.extend(pcm.iter().flat_map(|x| ((x * 32768.0).round_ties_even() as i16).to_le_bytes())),
            Format::I24 => {
                for &x in pcm {
                    let v = f32_to_i24(x).clamp(-8_388_608, 8_388_607);
                    out.extend(&v.to_le_bytes()[..3]);
                }
            }
            Format::F32 => out.extend(pcm.iter().flat_map(|x| x.to_le_bytes())),
        }
    }
}

/// The WAV header for `samples` per channel, or `None` where the sizes do not fit its 32 bits.
fn wav_header(channels: usize, samples: usize, format: Format) -> Option<Vec<u8>> {
    let frame = channels * format.bytes();
    let len = u32::try_from(samples as u64 * frame as u64).ok()?;
    let float = format == Format::F32;
    let mut out = b"RIFF".to_vec();
    // formats other than PCM carry an (empty) extension and a fact chunk
    let fmt_len = if float { 18u32 } else { 16 };
    let extra = if float { 12 } else { 0 };
    out.extend(len.checked_add(4 + 8 + fmt_len + extra + 8 + (len & 1))?.to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(fmt_len.to_le_bytes());
    out.extend((if float { 3u16 } else { 1 }).to_le_bytes());
    out.extend((channels as u16).to_le_bytes());
    out.extend(48_000u32.to_le_bytes());
    out.extend((48_000 * frame as u32).to_le_bytes());
    out.extend((frame as u16).to_le_bytes());
    out.extend((8 * format.bytes() as u16).to_le_bytes());
    if float {
        out.extend(0u16.to_le_bytes());
        out.extend(b"fact");
        out.extend(4u32.to_le_bytes());
        out.extend((samples as u32).to_le_bytes());
    }
    out.extend(b"data");
    out.extend(len.to_le_bytes());
    Some(out)
}

/// Writes the WAV file; returns the number of packets that did not decode, with the first reason.
fn decode(dec: &mut OggOpusDecoder, format: Format, out: &mut impl Write) -> Result<(usize, String), String> {
    let header = wav_header(dec.channels(), dec.samples(), format).ok_or("too long for a WAV file")?;
    let write = |out: &mut dyn Write, b: &[u8]| out.write_all(b).map_err(|e| e.to_string());
    write(out, &header)?;
    let (mut pcm, mut bytes) = (Vec::new(), Vec::new());
    let (mut failed, mut why, mut written) = (0, String::new(), 0usize);
    loop {
        pcm.clear();
        match dec.next_packet(&mut pcm) {
            Ok(false) => break,
            Ok(true) => {}
            Err(e) => {
                if failed == 0 {
                    why = e.to_string();
                }
                failed += 1;
            }
        }
        bytes.clear();
        format.convert(&pcm, &mut bytes);
        written += bytes.len();
        write(out, &bytes)?;
    }
    if written % 2 == 1 {
        write(out, &[0])?;
    }
    out.flush().map_err(|e| e.to_string())?;
    Ok((failed, why))
}

fn main() {
    let start = std::time::Instant::now();
    let usage = || -> ! {
        eprintln!("usage: oxdec [OPTIONS] INPUT OUTPUT (oxdec --help lists the options)");
        exit(2)
    };
    let (mut format, mut fast, mut quiet, mut files) = (Format::I16, false, false, Vec::new());
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--bits" => {
                format = match args.next().as_deref() {
                    Some("16") => Format::I16,
                    Some("24") => Format::I24,
                    Some("32") => Format::F32,
                    _ => {
                        eprintln!("--bits takes 16, 24 or 32");
                        exit(2)
                    }
                }
            }
            "--fast" => fast = true,
            "--quiet" => quiet = true,
            "-h" | "--help" => {
                println!("{HELP}");
                return;
            }
            "-V" | "--version" => {
                println!("oxdec {}", env!("CARGO_PKG_VERSION"));
                return;
            }
            s if s.starts_with('-') && s != "-" => {
                eprintln!("unknown option {s}");
                usage()
            }
            _ => files.push(a),
        }
    }
    let [input, output] = &files[..] else { usage() };
    let fail = |name: &str, e: &dyn std::fmt::Display| -> ! {
        eprintln!("oxdec: {name}: {e}");
        exit(1)
    };
    let mut data = Vec::new();
    let read = match input.as_str() {
        "-" => std::io::stdin().read_to_end(&mut data).map(|_| ()),
        path => std::fs::read(path).map(|d| data = d),
    };
    read.unwrap_or_else(|e| fail(input, &e));
    let mut dec = OggOpusDecoder::new(&data).unwrap_or_else(|e| fail(input, &e));
    drop(data);
    dec.decoder_mut().set_fast(fast);
    let result = if output == "-" {
        decode(&mut dec, format, &mut BufWriter::new(std::io::stdout().lock()))
    } else {
        let file = std::fs::File::create(output).unwrap_or_else(|e| fail(output, &e));
        decode(&mut dec, format, &mut BufWriter::with_capacity(1 << 16, file))
    };
    let (failed, why) = result.unwrap_or_else(|e| fail(output, &e));
    if !quiet {
        let (secs, wall) = (dec.samples() as f64 / 48_000.0, start.elapsed().as_secs_f64());
        let (m, s) = ((secs / 60.0) as u64, secs % 60.0);
        let ch = if dec.channels() == 1 { "mono" } else { "stereo" };
        eprintln!("Decoded {m} minutes and {s:.2} seconds, {ch}, in {wall:.2} seconds ({:.0}x realtime)", secs / wall);
    }
    if failed > 0 {
        eprintln!("oxdec: {input}: {failed} corrupt packets replaced by silence (the first: {why})");
        exit(1);
    }
}
