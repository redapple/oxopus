//! `oxenc [options] in.wav|in.flac out.opus|out.mp4`: encodes like opusenc (opus-tools 0.2 on
//! libopusenc 0.3) and writes the same Ogg Opus bytes, except the OpusTags
//! page, which names oxopus. WAV input: 16/24-bit PCM, 32-bit float; FLAC input: native
//! FLAC up to 24 bits (`oxopus::flac`, no Ogg FLAC); mono or stereo; any sample rate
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
use oxopus::opus::encoder::{EncodeError, RateMode};
use oxopus::opusenc::writer::{default_bitrate, OggOpusWriter, WriteError, WriterConfig};
use std::io::{BufWriter, Read};
use std::process::exit;

struct Wav<'a> {
    rate: u32,
    channels: usize,
    /// Bits used for `OPUS_SET_LSB_DEPTH` (opusenc's `samplesize`).
    samplesize: i32,
    samples: Samples<'a>,
}

/// The samples of a WAV data chunk, converted to f32 a chunk at a time.
#[derive(Clone, Copy)]
struct Samples<'a> {
    raw: &'a [u8],
    bytes: usize,
}

impl Samples<'_> {
    fn len(&self) -> usize {
        self.raw.len() / self.bytes
    }
    /// Appends samples `a..b` to `out`.
    fn read(&self, a: usize, b: usize, out: &mut Vec<f32>) {
        let raw = &self.raw[a * self.bytes..b * self.bytes];
        match self.bytes {
            2 => out.extend(raw.chunks_exact(2).map(|s| i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0)),
            3 => out.extend(
                raw.chunks_exact(3).map(|s| ((i32::from_le_bytes([0, s[0], s[1], s[2]]) >> 8) as f32) / 8388608.0),
            ),
            _ => out.extend(raw.chunks_exact(4).map(|s| f32::from_le_bytes([s[0], s[1], s[2], s[3]]))),
        }
    }
}

fn u16le(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}
fn u32le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// The subset of opus-tools' `wav_open`/`wav_read`/`wav_ieee_read` oxenc needs.
fn read_wav(data: &[u8]) -> Result<Wav<'_>, String> {
    if data.len() < 12 || &data[..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err("not a RIFF/WAVE file".into());
    }
    let mut pos = 12;
    let mut fmt: Option<(u16, usize, u32, u16, u16)> = None; // format, channels, rate, bits, validbits
    while pos + 8 <= data.len() {
        let id = &data[pos..pos + 4];
        let len = u32le(&data[pos + 4..]) as usize;
        let body = pos + 8;
        if id == b"fmt " {
            let b = &data[body..body + len.min(data.len() - body)];
            if b.len() < 16 {
                return Err("short fmt chunk".into());
            }
            let mut format = u16le(b);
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
        } else if id == b"data" {
            let (format, channels, rate, bits, valid) = fmt.ok_or("data before fmt")?;
            let ok = (format == 1 && (bits == 16 || bits == 24)) || (format == 3 && bits == 32);
            if !ok {
                return Err(format!("unsupported WAV format {format}, {bits} bits"));
            }
            if channels != 1 && channels != 2 {
                return Err(format!("{channels} channels: only mono and stereo are supported"));
            }
            let bytes = (bits / 8) as usize;
            let avail = data.len() - body;
            let plausible = len > channels * bytes * 4 && len < (1usize << 31) - 65536;
            let n = if plausible { len.min(avail) } else { avail } / (bytes * channels);
            let raw = &data[body..body + n * bytes * channels];
            let samples = Samples { raw, bytes };
            return Ok(Wav { rate, channels, samplesize: valid as i32, samples });
        }
        pos = body + len + (len & 1);
    }
    Err("no data chunk".into())
}

/// Scale applied to FLAC samples: exactly `2^(1-bits)` like opusenc's FLAC reader
/// (`scale = (0x80000000 >> (bits-1)) / 2^31`), so a FLAC and the WAV of its decoded audio
/// encode to the same bytes.
fn flac_scale(bits: u32) -> f32 {
    1.0f32 / (1u32 << (bits - 1)) as f32
}

fn flac_decoder(data: &[u8]) -> Result<oxopus::flac::Decoder<'_>, String> {
    let d = oxopus::flac::Decoder::new(data).map_err(|e| e.to_string())?;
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
    mut d: oxopus::flac::Decoder<'_>,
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
    mut d: oxopus::flac::Decoder<'_>,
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

fn usage() -> ! {
    eprintln!("usage: oxenc [--bitrate KBPS] [--vbr|--cvbr|--hard-cbr] [--comp N] [--serial N] [--max-delay MS] [--comment-padding N] [--stock-x86] [--decode-thread] [--mp4] [--fragment SECONDS] [TAG OPTIONS] [--quiet] in.wav|in.flac out.opus|out.mp4");
    eprintln!("  --decode-thread  FLAC input: decode on a second thread while encoding (same bytes; a corrupt file is then reported after the audio before it was encoded)");
    eprintln!("  --stock-x86  same bytes as opusenc over a stock x86 libopus (AVX2+FMA CPU) instead of plain-C libopus; faster");
    eprintln!("  --mp4        MP4 output (implied by a .mp4 or .m4a name); in.opus is then repackaged as is");
    eprintln!("  --fragment S fragmented MP4 with a sidx index, fragments of S seconds (implies --mp4)");
    eprintln!("  tags: --title S --artist S --album S --tracknumber S --date S --genre S --comment NAME=VALUE");
    eprintln!("        --picture FILE|SPEC (SPEC: TYPE|MIME|DESCRIPTION|WxHxD|FILE)");
    eprintln!("        --discard-comments --discard-pictures (FLAC tags are copied otherwise)");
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

/// Writes `ogg` to `path` as an MP4 file.
fn write_mp4(path: &str, ogg: &[u8], opts: &Mp4Options) {
    let res = from_ogg_opus(ogg, opts).and_then(|mp4| std::fs::write(path, mp4).map_err(|e| e.to_string()));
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

/// The Ogg Opus stream for `samples`, or for `stream` decoded as it goes, written to `out`.
fn encode<W: std::io::Write>(
    out: W,
    cfg: WriterConfig,
    stock: bool,
    samples: Samples<'_>,
    stream: Option<oxopus::flac::Decoder<'_>>,
    threaded: bool,
    show_progress: bool,
) -> Result<W, Box<dyn std::error::Error>> {
    use std::io::IsTerminal;
    let ch = cfg.channels;
    let bytes = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    let total = match &stream {
        Some(d) => d.info().total_samples,
        None => (samples.len() / ch) as u64,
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
    if let Some(d) = stream {
        let feed = |c: &[f32]| {
            w.write_float(c)?;
            prog.add(c.len() / ch);
            Ok(())
        };
        if threaded {
            stream_flac(d, ch, feed)?;
        } else {
            stream_flac_inline(d, ch, feed)?;
        }
    } else {
        let (mut chunk, n) = (Vec::with_capacity(960 * ch), samples.len());
        for a in (0..n).step_by(960 * ch) {
            chunk.clear();
            samples.read(a, (a + 960 * ch).min(n), &mut chunk);
            w.write_float(&chunk)?;
            prog.add(chunk.len() / ch);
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
            "--stock-x86" => stock = true,
            "--decode-thread" => decode_thread = true,
            s if s.starts_with("--") => {
                eprintln!("unknown option {s}");
                usage()
            }
            _ => files.push(a),
        }
    }
    if files.len() != 2 {
        usage();
    }
    let mut data = Vec::new();
    let res = if files[0] == "-" {
        std::io::stdin().read_to_end(&mut data)
    } else {
        std::fs::File::open(&files[0]).and_then(|mut f| f.read_to_end(&mut data))
    };
    if let Err(e) = res {
        eprintln!("{}: {e}", files[0]);
        exit(1);
    }
    let ext = std::path::Path::new(&files[1]).extension().and_then(|e| e.to_str());
    mp4 |= ext.is_some_and(|e| e.eq_ignore_ascii_case("mp4") || e.eq_ignore_ascii_case("m4a"));
    if mp4 && data.starts_with(b"OggS") {
        if encoding_option {
            eprintln!("an Ogg Opus input is repackaged as is: encoding and tag options do not apply");
            exit(2);
        }
        write_mp4(&files[1], &data, &mp4_opts);
        return;
    }
    let streamed = data.starts_with(b"fLaC");
    let (wav, stream) = if streamed {
        let d = flac_decoder(&data).unwrap_or_else(|e| {
            eprintln!("{}: {e}", files[0]);
            exit(1)
        });
        let i = d.info();
        let w = Wav {
            rate: i.sample_rate,
            channels: i.channels as usize,
            samplesize: i.bits_per_sample as i32,
            samples: Samples { raw: &[], bytes: 2 },
        };
        (w, Some(d))
    } else {
        let w = read_wav(&data).unwrap_or_else(|e| {
            eprintln!("{}: {e}", files[0]);
            exit(1)
        });
        (w, None)
    };
    if !(100..=768_000).contains(&wav.rate) {
        eprintln!("unsupported sample rate {} Hz", wav.rate);
        exit(1);
    }
    // Command-line tags come first, then the input file's, as in opusenc.
    for w in tags.add_flac_metadata(&oxopus::flac::metadata_blocks(&data), copy_comments, copy_pictures) {
        eprintln!("oxenc: warning: {w}");
    }
    let ch = wav.channels;
    let bitrate = bitrate.unwrap_or_else(|| default_bitrate(wav.rate, ch));
    if bitrate > 1_024_000 * ch as i32 || bitrate < 500 {
        eprintln!("bitrate {bitrate} bits/sec is out of range");
        exit(1);
    }
    let stats_in = StatsIn { rate: wav.rate, channels: ch, bitrate, mode, t: start };
    let cfg = WriterConfig {
        rate: wav.rate,
        channels: ch,
        bitrate: bitrate.min(256_000 * ch as i32),
        rate_mode: mode,
        complexity: comp,
        lsb_depth: wav.samplesize.clamp(8, 24),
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
        let ogg = encode(Vec::new(), cfg, stock, wav.samples, stream, decode_thread, !quiet).unwrap_or_else(|e| fail(e));
        write_mp4(&files[1], &ogg, &mp4_opts);
        if !quiet {
            report(&ogg, &stats_in);
        }
    } else {
        let out = std::fs::File::create(&files[1]).unwrap_or_else(|e| {
            eprintln!("{}: {e}", files[1]);
            exit(1)
        });
        let res = encode(BufWriter::new(out), cfg, stock, wav.samples, stream, decode_thread, !quiet)
            .and_then(|mut bw| Ok(std::io::Write::flush(&mut bw)?));
        res.unwrap_or_else(|e| fail(e));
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
