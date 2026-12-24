//! `oxenc [options] in.wav|in.flac out.opus|out.mp4`: encodes like opusenc (opus-tools 0.2 on
//! libopusenc 0.3) and writes the same Ogg Opus bytes, except the OpusTags
//! page, which names oxopus. WAV input: 16/24-bit PCM, 32-bit float; FLAC input: native
//! FLAC up to 32 bits (`oxopus::flac`, no Ogg FLAC); mono or stereo; any sample rate
//! (resampled to 48 kHz like opusenc). The input kind is told apart by its first bytes.
//!
//! MP4 output (`--mp4`, `--fragment SECONDS`, or an output name ending in `.mp4`
//! or `.m4a`): the same packets as the Ogg file, repackaged by `oxopus::container::mp4` with
//! gapless signalling. An Ogg Opus input is then repackaged without re-encoding.
//!
//! Options (subset of opusenc's): --bitrate KBPS, --vbr, --cvbr, --hard-cbr,
//! --comp N, --framesize 20, --serial N, --max-delay MS, --comment-padding N,
//! --quiet.

#![allow(unknown_lints, clippy::chunks_exact_to_as_chunks)] // keep MSRV low

use oxopus::container::mp4::{from_ogg_opus, Mp4Options};
use oxopus::container::tags::Tags;
use oxopus::flac::StreamDecoder;
use oxopus::opus::encoder::{EncodeError, RateMode};
use oxopus::opusenc::writer::{default_bitrate, OggOpusWriter, WriteError, WriterConfig};
use std::io::{BufReader, BufWriter, Read};
use std::process::exit;

/// The input file, or stdin.
type Input = Box<dyn Read + Send>;

struct Wav<R> {
    rate: u32,
    channels: usize,
    /// Bits used for `OPUS_SET_LSB_DEPTH` (opusenc's `samplesize`).
    samplesize: i32,
    /// Sample frames the header declares; 0 when it does not say (then until the end of the file).
    frames: u64,
    samples: Samples<R>,
}

/// The samples of a WAV data chunk, read and converted to f32 a block at a time.
struct Samples<R> {
    src: std::io::Take<R>,
    /// Bytes per sample.
    bytes: usize,
    raw: Vec<u8>,
}

impl<R: Read> Samples<R> {
    /// Replaces `out` with the next `n` samples, fewer at the end.
    fn read(&mut self, n: usize, out: &mut Vec<f32>) -> std::io::Result<()> {
        self.raw.clear();
        self.src.by_ref().take((n * self.bytes) as u64).read_to_end(&mut self.raw)?;
        out.clear();
        let raw = &self.raw[..];
        match self.bytes {
            2 => out.extend(raw.chunks_exact(2).map(|s| i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0)),
            3 => out.extend(
                raw.chunks_exact(3).map(|s| ((i32::from_le_bytes([0, s[0], s[1], s[2]]) >> 8) as f32) / 8388608.0),
            ),
            _ => out.extend(raw.chunks_exact(4).map(|s| f32::from_le_bytes([s[0], s[1], s[2], s[3]]))),
        }
        Ok(())
    }
}

fn u16le(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}
fn u32le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// Up to `n` bytes, fewer at the end of the input.
fn read_up_to(src: &mut impl Read, n: usize) -> Result<Vec<u8>, String> {
    let mut b = Vec::new();
    src.take(n as u64).read_to_end(&mut b).map_err(|e| e.to_string())?;
    Ok(b)
}

/// The subset of opus-tools' `wav_open`/`wav_read`/`wav_ieee_read` oxenc needs: reads up to the
/// samples of the data chunk.
fn read_wav<R: Read>(mut src: R) -> Result<Wav<R>, String> {
    let riff = read_up_to(&mut src, 12)?;
    if riff.len() < 12 || &riff[..4] != b"RIFF" || &riff[8..12] != b"WAVE" {
        return Err("not a RIFF/WAVE file".into());
    }
    let mut fmt: Option<(u16, usize, u32, u16, u16)> = None; // format, channels, rate, bits, validbits
    loop {
        let head = read_up_to(&mut src, 8)?;
        if head.len() < 8 {
            return Err("no data chunk".into());
        }
        let len = u32le(&head[4..]) as usize;
        if head.starts_with(b"data") {
            let (format, channels, rate, bits, valid) = fmt.ok_or("data before fmt")?;
            let ok = (format == 1 && (bits == 16 || bits == 24)) || (format == 3 && bits == 32);
            if !ok {
                return Err(format!("unsupported WAV format {format}, {bits} bits"));
            }
            if channels != 1 && channels != 2 {
                return Err(format!("{channels} channels: only mono and stereo are supported"));
            }
            let bytes = (bits / 8) as usize;
            // an implausible length (a stream written without seeking back): up to the end
            let plausible = len > channels * bytes * 4 && len < (1usize << 31) - 65536;
            let frames = if plausible { (len / (bytes * channels)) as u64 } else { 0 };
            let limit = if plausible { frames * (bytes * channels) as u64 } else { u64::MAX };
            let samples = Samples { src: src.take(limit), bytes, raw: Vec::new() };
            return Ok(Wav { rate, channels, samplesize: valid as i32, frames, samples });
        }
        let padded = len as u64 + (len & 1) as u64;
        let mut body = src.by_ref().take(padded);
        if head.starts_with(b"fmt ") {
            let b = read_up_to(&mut body, len.min(64))?;
            if b.len() < 16 {
                return Err("short fmt chunk".into());
            }
            let mut format = u16le(&b);
            let channels = u16le(&b[2..]) as usize;
            let rate = u32le(&b[4..]);
            let bits = u16le(&b[14..]);
            let mut valid = bits;
            if format == 0xfffe {
                if b.len() < 40 {
                    return Err("short WAVE_FORMAT_EXTENSIBLE chunk".into());
                }
                let v = u16le(&b[18..]);
                if v >= 1 && v <= bits {
                    valid = v;
                }
                format = u16le(&b[24..]);
            }
            if format == 3 {
                valid = 24;
            }
            fmt = Some((format, channels, rate, bits, valid));
        }
        std::io::copy(&mut body, &mut std::io::sink()).map_err(|e| e.to_string())?;
    }
}

/// Scale applied to FLAC samples: exactly `2^(1-bits)` like opusenc's FLAC reader
/// (`scale = (0x80000000 >> (bits-1)) / 2^31`), so a FLAC and the WAV of its decoded audio
/// encode to the same bytes.
fn flac_scale(bits: u32) -> f32 {
    1.0f32 / (1u32 << (bits - 1)) as f32
}

fn flac_decoder(src: Input) -> Result<StreamDecoder<Input>, String> {
    let d = StreamDecoder::new(src).map_err(|e| e.to_string())?;
    let c = d.info().channels;
    if c != 1 && c != 2 {
        return Err(format!("{c} channels: only mono and stereo are supported"));
    }
    Ok(d)
}

/// Native FLAC input decoded on a second thread while the caller encodes.
/// Calls `feed` with 960-frame chunks like the whole-file path; a corrupt stream is reported
/// after the audio before it has been encoded.
fn stream_flac(
    mut d: StreamDecoder<Input>,
    ch: usize,
    mut feed: impl FnMut(&[f32]) -> Result<(), Box<dyn std::error::Error>>,
) -> Result<(), Box<dyn std::error::Error>> {
    let info = d.info();
    let scale = flac_scale(info.bits_per_sample);
    let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<f32>>(4);
    std::thread::scope(|sc| {
        let h = sc.spawn(move || -> Result<(), String> {
            let mut frame = Vec::new();
            let mut batch: Vec<f32> = Vec::with_capacity(1 << 16);
            loop {
                frame.clear();
                let more = d.next_frame(&mut frame).map_err(|e| e.to_string())?;
                batch.extend(frame.iter().map(|&s| s as f32 * scale));
                if (!more || batch.len() >= 1 << 16)
                    && !batch.is_empty()
                    && tx.send(std::mem::replace(&mut batch, Vec::with_capacity(1 << 16))).is_err()
                {
                    return Ok(()); // the encoder side stopped
                }
                if !more {
                    return Ok(());
                }
            }
        });
        let step = 960 * ch;
        let mut pending: Vec<f32> = Vec::new();
        let mut res = Ok(());
        for batch in rx.iter() {
            pending.extend_from_slice(&batch);
            let whole = pending.len() / step * step;
            for c in pending[..whole].chunks(step) {
                if let Err(e) = feed(c) {
                    res = Err(e);
                    break;
                }
            }
            if res.is_err() {
                break;
            }
            pending.drain(..whole);
        }
        drop(rx);
        let dec = h.join().expect("decoder thread panicked");
        res?;
        if !pending.is_empty() {
            feed(&pending)?;
        }
        dec.map_err(|e| e.into())
    })
}

/// Like [`stream_flac`] on the calling thread: one FLAC frame at a time, 960-sample chunks out.
fn stream_flac_inline(
    mut d: StreamDecoder<Input>,
    ch: usize,
    mut feed: impl FnMut(&[f32]) -> Result<(), Box<dyn std::error::Error>>,
) -> Result<(), Box<dyn std::error::Error>> {
    let scale = flac_scale(d.info().bits_per_sample);
    let step = 960 * ch;
    let mut frame = Vec::new();
    let mut pending: Vec<f32> = Vec::new();
    loop {
        frame.clear();
        let more = d.next_frame(&mut frame).map_err(|e| e.to_string())?;
        pending.extend(frame.iter().map(|&s| s as f32 * scale));
        let whole = if more { pending.len() / step * step } else { pending.len() };
        for c in pending[..whole].chunks(step) {
            feed(c)?;
        }
        pending.drain(..whole);
        if !more {
            return Ok(());
        }
    }
}

const HELP: &str = "\
usage: oxenc [OPTIONS] INPUT OUTPUT

INPUT is a WAV (16 or 24 bit, 32-bit float) or native FLAC file, mono or stereo, at any sample
rate; - reads stdin. OUTPUT is an Ogg Opus file with the bytes opusenc would write, or an MP4 file.

encoding:
  --bitrate KBPS         target bitrate (default: as opusenc, 96 for 48 kHz stereo)
  --vbr | --cvbr | --hard-cbr
                         rate control (default: --vbr)
  --comp N               complexity, 0 to 10 (default: 10)
  --framesize 20         the only supported frame size, in ms
  --stock-x86            the bytes of opusenc with a stock x86 libopus instead of a plain-C one;
                         faster (needs AVX2 and FMA)
  --decode-thread        decode FLAC input on a second thread (same bytes)
container:
  --serial N             serial number of the Ogg stream (default: random)
  --max-delay MS         longest container delay (default: 1000)
  --comment-padding N    bytes of padding after the tags (default: 512)
  --mp4                  MP4 output (implied by a .mp4 or .m4a name); an Ogg Opus INPUT is then
                         repackaged without encoding it again
  --fragment SECONDS     fragmented MP4 with an index (implies --mp4)
tags (those of a FLAC input are copied):
  --title S  --artist S  --album S  --tracknumber S  --date S  --genre S
  --comment NAME=VALUE   any other tag
  --picture FILE|SPEC    cover art; SPEC is TYPE|MIME|DESCRIPTION|WxHxD|FILE
  --discard-comments     do not copy tags and pictures
  --discard-pictures     do not copy pictures
other:
  --quiet                no progress and no summary
  -h, --help             this text
  -V, --version          the version

exit status: 0 done, 1 error, 2 wrong usage, 3 input that needs an unsupported kind of frame";

fn usage() -> ! {
    eprintln!("usage: oxenc [OPTIONS] INPUT OUTPUT (oxenc --help lists the options)");
    exit(2)
}

/// `--picture`: an image file, or opusenc's `TYPE|MIME|DESCRIPTION|WxHxD|FILE`.
fn add_picture(tags: &mut Tags, spec: &str) {
    let fail = |e: &str| -> ! {
        eprintln!("--picture {spec}: {e}");
        exit(2)
    };
    let (mut kind, mut description, mut file) = (3, "", spec);
    if !std::path::Path::new(spec).is_file() && spec.contains('|') {
        let fields: Vec<&str> = spec.splitn(5, '|').collect();
        let [k, mime, desc, _dimensions, name] = fields[..] else { fail("not enough fields") };
        if !k.is_empty() {
            kind = k.parse().unwrap_or_else(|_| fail("invalid picture type"));
        }
        if mime == "-->" {
            fail("picture URLs are not supported");
        }
        (description, file) = (desc, name);
    }
    let image = std::fs::read(file).unwrap_or_else(|e| fail(&e.to_string()));
    tags.add_picture(&image, kind, description).unwrap_or_else(|e| fail(e));
}

/// Where the output of a run goes until it is complete: a `.part` file next to it, so a corrupt
/// input leaves neither half a file nor a truncated older one.
struct OutFile {
    /// `(part, final)`; `None` when writing straight to the output (a pipe or device, or a
    /// directory that takes no new file).
    rename: Option<(std::path::PathBuf, std::path::PathBuf)>,
}

impl OutFile {
    fn create(path: &str) -> std::io::Result<(std::fs::File, Self)> {
        let path = std::path::Path::new(path);
        let special = std::fs::metadata(path).is_ok_and(|m| !m.is_file());
        if !special {
            // through a symbolic link, to the file it names
            let target = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
            let mut part = target.clone().into_os_string();
            part.push(format!(".{}.part", std::process::id()));
            if let Ok(f) = std::fs::File::create_new(&part) {
                return Ok((f, OutFile { rename: Some((part.into(), target)) }));
            }
        }
        Ok((std::fs::File::create(path)?, OutFile { rename: None }))
    }
    fn commit(&self) -> std::io::Result<()> {
        self.rename.as_ref().map_or(Ok(()), |(part, to)| std::fs::rename(part, to))
    }
    fn discard(&self) {
        if let Some((part, _)) = &self.rename {
            let _ = std::fs::remove_file(part);
        }
    }
}

/// Writes `ogg` to `path` as an MP4 file.
fn write_mp4(path: &str, ogg: &[u8], opts: &Mp4Options) {
    let res = from_ogg_opus(ogg, opts)
        .map_err(|e| e.to_string())
        .and_then(|mp4| std::fs::write(path, mp4).map_err(|e| e.to_string()));
    if let Err(e) = res {
        eprintln!("oxenc: {path}: {e}");
        exit(1);
    }
}

/// Counts the bytes written through it.
struct CountW<W> {
    inner: W,
    n: std::sync::Arc<std::sync::atomic::AtomicU64>,
}
impl<W: std::io::Write> std::io::Write for CountW<W> {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        let k = self.inner.write(b)?;
        self.n.fetch_add(k as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(k)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// opusenc-style progress line on a terminal: `[===>   ] 54% 00:05:09.22 155x realtime, 105.7 kbit/s`.
struct Progress {
    on: bool,
    rate: f64,
    total: u64, // input frames, 0 = unknown
    done: u64,
    bytes: std::sync::Arc<std::sync::atomic::AtomicU64>,
    t: std::time::Instant,
    last: std::time::Instant,
}
impl Progress {
    fn add(&mut self, frames: usize) {
        self.done += frames as u64;
        if !self.on || self.last.elapsed().as_millis() < 100 {
            return;
        }
        self.last = std::time::Instant::now();
        let secs = self.done as f64 / self.rate;
        let wall = self.t.elapsed().as_secs_f64().max(1e-6);
        let kbps = self.bytes.load(std::sync::atomic::Ordering::Relaxed) as f64 * 8.0 / secs.max(1e-6) / 1000.0;
        let (h, m, sec) = ((secs / 3600.0) as u64, (secs / 60.0) as u64 % 60, secs % 60.0);
        let spin = ['|', '/', '-', '\\'][(self.t.elapsed().as_millis() / 100) as usize & 3];
        let bar = if self.total > 0 {
            format!("[{spin}] {:2}% ", ((self.done as f64 / self.total as f64).min(1.0) * 100.0) as u32)
        } else {
            format!("[{spin}] ")
        };
        eprint!("\r\x1b[K{bar}{h:02}:{m:02}:{sec:05.2} {:.0}x realtime, {kbps:.1} kbit/s", secs / wall);
    }
    fn finish(&self) {
        if self.on {
            eprint!("\r\x1b[K");
        }
    }
}

/// The audio to encode, read as the encoder asks for it.
enum Source {
    Wav(Box<Wav<Input>>),
    Flac(Box<StreamDecoder<Input>>),
}

/// The Ogg Opus stream for `source`, decoded as it goes, written to `out`.
fn encode<W: std::io::Write>(
    out: W,
    cfg: WriterConfig,
    stock: bool,
    source: Source,
    threaded: bool,
    show_progress: bool,
) -> Result<W, Box<dyn std::error::Error>> {
    use std::io::IsTerminal;
    let ch = cfg.channels;
    let bytes = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let total = match &source {
        Source::Flac(d) => d.info().total_samples,
        Source::Wav(w) => w.frames,
    };
    let mut prog = Progress {
        on: show_progress && std::io::stderr().is_terminal(),
        rate: cfg.rate as f64,
        total,
        done: 0,
        bytes: bytes.clone(),
        t: std::time::Instant::now(),
        last: std::time::Instant::now(),
    };
    let mut w = OggOpusWriter::new(CountW { inner: out, n: bytes }, cfg)?;
    if stock && !w.set_stock_x86_kernels(true) {
        return Err("--stock-x86 needs an x86-64 CPU with AVX2 and FMA".into());
    }
    // opusenc reads and writes 960 frames per call; the result does not
    // depend on the chunking, but keep it anyway.
    let mut feed = |c: &[f32]| {
        w.write_float(c)?;
        prog.add(c.len() / ch);
        Ok(())
    };
    match source {
        Source::Flac(d) if threaded => stream_flac(*d, ch, feed)?,
        Source::Flac(d) => stream_flac_inline(*d, ch, feed)?,
        Source::Wav(mut wav) => {
            let mut chunk = Vec::with_capacity(960 * ch);
            loop {
                wav.samples.read(960 * ch, &mut chunk)?;
                let whole = chunk.len() / ch * ch; // a cut last frame is dropped
                if whole > 0 {
                    feed(&chunk[..whole])?;
                }
                if chunk.len() < 960 * ch {
                    break;
                }
            }
        }
    }
    w.write_float(&[])?;
    let r = w.finish()?;
    prog.finish();
    Ok(r.inner)
}

fn main() {
    let start = std::time::Instant::now();
    let mut args = std::env::args().skip(1);
    let mut bitrate: Option<i32> = None;
    let mut mode = RateMode::Vbr;
    let mut comp = 10;
    let mut serial: Option<u32> = None;
    let mut max_delay = 48000u64;
    let mut padding = 512usize;
    let mut stock = false;
    let mut decode_thread = false;
    let mut quiet = false;
    let mut files = Vec::new();
    let mut mp4 = false;
    let mut mp4_opts = Mp4Options::default();
    let mut encoding_option = false;
    let mut tags = Tags::default();
    tags.comments.push(format!("ENCODER=oxenc {}", env!("CARGO_PKG_VERSION")));
    let (mut copy_comments, mut copy_pictures) = (true, true);
    while let Some(a) = args.next() {
        let mut val = |name: &str| {
            args.next().unwrap_or_else(|| {
                eprintln!("{name} needs a value");
                usage()
            })
        };
        encoding_option |= a.starts_with("--") && !matches!(a.as_str(), "--mp4" | "--fragment" | "--quiet");
        match a.as_str() {
            "--mp4" => mp4 = true,
            "--fragment" => {
                let s = val("--fragment").parse::<f64>().unwrap_or_else(|_| usage());
                if !(0.02..=3600.0).contains(&s) {
                    eprintln!("--fragment takes 0.02 to 3600 seconds");
                    exit(2);
                }
                mp4_opts.fragment = Some((s * 48000.0).round() as u32);
                mp4 = true;
            }
            // opusenc: (opus_int32)(atof(optarg)*1000.)
            "--bitrate" => {
                bitrate = Some((val("--bitrate").parse::<f64>().unwrap_or_else(|_| usage()) * 1000.0) as i32)
            }
            "--title" | "--artist" | "--album" | "--tracknumber" | "--date" | "--genre" => {
                let value = val(&a);
                tags.comments.push(format!("{}={value}", &a[2..]));
            }
            "--comment" => {
                let c = val("--comment");
                if !c.contains('=') {
                    eprintln!("--comment takes NAME=VALUE");
                    exit(2);
                }
                tags.comments.push(c);
            }
            "--picture" => add_picture(&mut tags, &val("--picture")),
            "--discard-comments" => (copy_comments, copy_pictures) = (false, false),
            "--discard-pictures" => copy_pictures = false,
            "--vbr" => mode = RateMode::Vbr,
            "--cvbr" => mode = RateMode::Cvbr,
            "--hard-cbr" => mode = RateMode::Cbr,
            "--comp" => comp = val("--comp").parse().unwrap_or_else(|_| usage()),
            "--serial" => serial = Some(val("--serial").parse::<i64>().unwrap_or_else(|_| usage()) as u32),
            "--max-delay" => {
                max_delay = (val("--max-delay").parse::<f64>().unwrap_or_else(|_| usage()) * 48.0).floor() as u64
            }
            "--padding" | "--comment-padding" => padding = val("--padding").parse().unwrap_or_else(|_| usage()),
            "--framesize" => {
                if val("--framesize") != "20" {
                    eprintln!("only --framesize 20 is supported");
                    exit(2);
                }
            }
            "--quiet" => quiet = true,
            "-h" | "--help" => {
                println!("{HELP}");
                return;
            }
            "-V" | "--version" => {
                println!("oxenc {}", env!("CARGO_PKG_VERSION"));
                return;
            }
            "--stock-x86" => stock = true,
            "--decode-thread" => decode_thread = true,
            s if s.starts_with('-') && s != "-" => {
                eprintln!("unknown option {s}");
                usage()
            }
            _ => files.push(a),
        }
    }
    if files.len() != 2 {
        usage();
    }
    let in_fail = |e: &dyn std::fmt::Display| -> ! {
        eprintln!("{}: {e}", files[0]);
        exit(1)
    };
    let mut src: Input = if files[0] == "-" {
        Box::new(std::io::stdin())
    } else {
        Box::new(BufReader::with_capacity(1 << 16, std::fs::File::open(&files[0]).unwrap_or_else(|e| in_fail(&e))))
    };
    // the first bytes tell the input kinds apart
    let magic = read_up_to(&mut src, 4).unwrap_or_else(|e| in_fail(&e));
    let is = |m: &[u8; 4]| magic == m;
    let (is_ogg, is_flac) = (is(b"OggS"), is(b"fLaC"));
    let mut src: Input = Box::new(std::io::Cursor::new(magic).chain(src));
    let ext = std::path::Path::new(&files[1]).extension().and_then(|e| e.to_str());
    mp4 |= ext.is_some_and(|e| e.eq_ignore_ascii_case("mp4") || e.eq_ignore_ascii_case("m4a"));
    if mp4 && is_ogg {
        if encoding_option {
            eprintln!("an Ogg Opus input is repackaged as is: encoding and tag options do not apply");
            exit(2);
        }
        let mut data = Vec::new();
        src.read_to_end(&mut data).unwrap_or_else(|e| in_fail(&e));
        write_mp4(&files[1], &data, &mp4_opts);
        return;
    }
    let source = if is_flac {
        Source::Flac(Box::new(flac_decoder(src).unwrap_or_else(|e| in_fail(&e))))
    } else {
        Source::Wav(Box::new(read_wav(src).unwrap_or_else(|e| in_fail(&e))))
    };
    let (rate, ch, samplesize) = match &source {
        Source::Flac(d) => (d.info().sample_rate, d.info().channels as usize, d.info().bits_per_sample as i32),
        Source::Wav(w) => (w.rate, w.channels, w.samplesize),
    };
    if !(100..=768_000).contains(&rate) {
        eprintln!("unsupported sample rate {rate} Hz");
        exit(1);
    }
    // Command-line tags come first, then the input file's, as in opusenc.
    if let Source::Flac(d) = &source {
        for w in tags.add_flac_metadata(&d.metadata_blocks(), copy_comments, copy_pictures) {
            eprintln!("oxenc: warning: {w}");
        }
    }
    let bitrate = bitrate.unwrap_or_else(|| default_bitrate(rate, ch));
    if bitrate > 1_024_000 * ch as i32 || bitrate < 500 {
        eprintln!("bitrate {bitrate} bits/sec is out of range");
        exit(1);
    }
    let stats_in = StatsIn { rate, channels: ch, bitrate, mode, t: start };
    let cfg = WriterConfig {
        rate,
        channels: ch,
        bitrate: bitrate.min(256_000 * ch as i32),
        rate_mode: mode,
        complexity: comp,
        lsb_depth: samplesize.clamp(8, 24),
        serial: serial.unwrap_or_else(|| {
            let t = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0);
            (t ^ (std::process::id() as u64).rotate_left(17)) as u32 & 0x7fff_ffff
        }),
        muxing_delay: max_delay,
        comment_padding: padding,
        vendor: format!("oxopus {}", env!("CARGO_PKG_VERSION")),
        output_gain: tags.gain,
        comments: tags.comments,
    };
    let fail = |e: Box<dyn std::error::Error>| -> ! {
        eprintln!("oxenc: {e}");
        // 3: libopus would code a 40/60 ms hybrid frame here (not ported yet).
        let unsupported = matches!(e.downcast_ref::<WriteError>(), Some(WriteError::Encode(EncodeError::Unsupported)));
        exit(if unsupported { 3 } else { 1 });
    };
    if mp4 {
        // MP4 is built from the whole Ogg stream, so that one is kept in memory.
        let ogg = encode(Vec::new(), cfg, stock, source, decode_thread, !quiet).unwrap_or_else(|e| fail(e));
        write_mp4(&files[1], &ogg, &mp4_opts);
        if !quiet {
            report(&ogg, &stats_in);
        }
    } else {
        let (out, part) = OutFile::create(&files[1]).unwrap_or_else(|e| {
            eprintln!("{}: {e}", files[1]);
            exit(1)
        });
        let res = encode(BufWriter::new(out), cfg, stock, source, decode_thread, !quiet)
            .and_then(|mut bw| Ok(std::io::Write::flush(&mut bw)?))
            .and_then(|()| Ok(part.commit()?));
        res.unwrap_or_else(|e| {
            part.discard();
            fail(e)
        });
        if !quiet {
            match std::fs::read(&files[1]) {
                Ok(ogg) => report(&ogg, &stats_in),
                Err(e) => eprintln!("oxenc: {}: {e}", files[1]),
            }
        }
    }
}

/// What the summary says about the input and the settings.
struct StatsIn {
    rate: u32,
    channels: usize,
    bitrate: i32,
    mode: RateMode,
    t: std::time::Instant,
}

/// opusenc-style summary of the finished Ogg Opus stream on stderr.
fn report(ogg: &[u8], i: &StatsIn) {
    let (mut pages, mut p) = (0usize, 0usize);
    while p + 27 <= ogg.len() && &ogg[p..p + 4] == b"OggS" {
        let n = ogg[p + 26] as usize;
        if p + 27 + n > ogg.len() {
            break;
        }
        let body: usize = ogg[p + 27..p + 27 + n].iter().map(|&b| b as usize).sum();
        pages += 1;
        p += 27 + n + body;
    }
    let Ok(o) = oxopus::container::ogg::parse(ogg) else { return };
    let sizes: Vec<usize> = o.packets.iter().map(|x| x.len()).collect();
    let payload: usize = sizes.iter().sum();
    // opusenc: samples coded in the packets (so lookahead included), not the granule position.
    let secs = sizes.len() as f64 * 960.0 / 48000.0;
    let (min, max) = (sizes.iter().copied().min().unwrap_or(0), sizes.iter().copied().max().unwrap_or(0));
    let kbps = |bytes: usize| bytes as f64 * 8.0 * 50.0 / 1000.0; // 20 ms packets
    let mode = match i.mode {
        RateMode::Vbr => "VBR",
        RateMode::Cvbr => "constrained VBR",
        _ => "hard CBR",
    };
    let wall = i.t.elapsed().as_secs_f64();
    let (m, s) = ((secs / 60.0) as u64, secs % 60.0);
    eprintln!("Encoding complete");
    eprintln!("-----------------------------------------------------");
    eprintln!("   Input: {} Hz, {} channel{}", i.rate, i.channels, if i.channels == 1 { "" } else { "s" });
    eprintln!("          20ms packets, {} kbit/s {mode}", i.bitrate / 1000);
    eprintln!(" Preskip: {}", o.head.pre_skip);
    eprintln!();
    eprintln!("       Encoded: {m} minutes and {s:.2} seconds");
    eprintln!("       Runtime: {wall:.2} seconds ({:.1}x realtime)", if wall > 0.0 { secs / wall } else { 0.0 });
    eprintln!("         Wrote: {} bytes, {} packets, {pages} pages", ogg.len(), sizes.len());
    if secs > 0.0 {
        eprintln!("       Bitrate: {:.3} kbit/s (without overhead)", payload as f64 * 8.0 / secs / 1000.0);
    }
    eprintln!("Instant rates: {:.1} to {:.1} kbit/s ({min} to {max} bytes per packet)", kbps(min), kbps(max));
    eprintln!(
        "      Overhead: {:.3}% (container+metadata)",
        (ogg.len() - payload.min(ogg.len())) as f64 * 100.0 / ogg.len() as f64
    );
}
