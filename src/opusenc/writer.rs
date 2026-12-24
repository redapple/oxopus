//! Ogg Opus writer that reproduces opusenc (opus-tools 0.2 on libopusenc 0.3)
//! byte for byte, apart from the OpusTags page. See `docs/OPUSENC_NOTES.md`.
//!
//! Layers, mirroring the C code:
//! - `MsStream`: the single-stream `opus_multistream_encode_native` path
//!   (rate allocation, CBR packet size, repacketizer);
//! - `OggPacker`: libopusenc's `ogg_packer.c`;
//! - [`OggOpusWriter`]: libopusenc's `opusenc.c` (2 s decision buffer, granules,
//!   LPC padding at the end, resampling of non-48 kHz input).

use crate::opus::encoder::{Application, Bitrate, EncodeError, EncoderConfig, OpusEncoder, RateMode};
use crate::opusenc::resampler::SpeexResampler;
use std::io::{self, Write};

const LPC_PADDING: usize = 120;
const LPC_ORDER: usize = 24;
const LPC_INPUT: usize = 480;
const LPC_GOERTZEL_CONST: f32 = 1.99931465;
const MAX_LOOKAHEAD: usize = 96000;
const BUFFER_EXTRA: usize = 24000;
const BUFFER_SAMPLES: usize = MAX_LOOKAHEAD + BUFFER_EXTRA;
const FRAME_SIZE: usize = 960;
/// `MS_FRAME_TMP` of opus_multistream_encoder.c.
const MS_FRAME_TMP: usize = 6 * 1275 + 12;

fn bits_to_bitrate(bits: i32, frame: i32) -> i32 {
    bits * (6 * 48000 / frame) / 6
}
fn bitrate_to_bits(bitrate: i32, frame: i32) -> i32 {
    bitrate * 6 / (6 * 48000 / frame)
}

/// One Opus stream driven the way `opus_multistream_encode_float` drives it
/// for mapping family 0 (mono or one coupled stereo stream).
pub(crate) struct MsStream {
    enc: OpusEncoder,
    ch: usize,
    /// Multistream `bitrate_bps` (explicit; opusenc always sets one).
    bitrate: i32,
    vbr: bool,
}

impl MsStream {
    pub fn new(
        ch: usize,
        bitrate: i32,
        rate_mode: RateMode,
        complexity: i32,
        lsb_depth: i32,
    ) -> Result<Self, EncodeError> {
        let mut enc =
            OpusEncoder::new(EncoderConfig { channels: ch, bitrate: Bitrate::Auto, complexity, rate_mode, lsb_depth })?;
        enc.set_application(Application::Audio);
        // OPUS_SET_BITRATE on the multistream encoder.
        let bitrate = bitrate.clamp(500 * ch as i32, 750_000 * ch as i32);
        Ok(MsStream { enc, ch, bitrate, vbr: rate_mode != RateMode::Cbr })
    }

    /// `OPUS_GET_LOOKAHEAD`.
    pub fn lookahead(&self) -> usize {
        self.enc.lookahead()
    }

    /// `surround_rate_allocation` for one stream at 48 kHz.
    fn stream_rate(&self, frame: i32) -> i32 {
        let ch = self.ch as i32;
        let (nb_coupled, nb_uncoupled) = if ch == 2 { (1, 0) } else { (0, 1) };
        let nb_normal = 2 * nb_coupled + nb_uncoupled;
        let channel_offset = 40 * 50.max(48000 / frame);
        let b = self.bitrate;
        let stream_offset = ((b - channel_offset * nb_normal) / nb_normal / 2).clamp(0, 20000);
        let total = (nb_uncoupled << 8) + 512 * nb_coupled;
        let channel_rate = (256 * (b - stream_offset * (nb_coupled + nb_uncoupled) - channel_offset * nb_normal) as i64
            / total as i64) as i32;
        let r = if nb_coupled == 1 {
            2 * channel_offset + 0.max(stream_offset + ((channel_rate * 512) >> 8))
        } else {
            channel_offset + 0.max(stream_offset + channel_rate)
        };
        r.max(500)
    }

    /// `opus_multistream_encode_float(pcm_ahead, analysis_frame_size, out, out.len())`
    /// with a 20 ms frame; `pcm_ahead` holds the frame plus look-ahead.
    pub fn encode(&mut self, pcm_ahead: &[f32], out: &mut [u8]) -> Result<usize, EncodeError> {
        let frame = FRAME_SIZE as i32;
        let mut max_data_bytes = out.len();
        let rate = self.stream_rate(frame);
        if !self.vbr {
            max_data_bytes = max_data_bytes.min(1.max((bitrate_to_bits(self.bitrate, frame) + 4) / 8) as usize);
        }
        self.enc.set_bitrate(Bitrate::Bits(rate))?;
        let curr_max = max_data_bytes.min(MS_FRAME_TMP);
        if !self.vbr {
            self.enc.set_bitrate(Bitrate::Bits(bits_to_bitrate(curr_max as i32 * 8, frame)))?;
        }
        let len = self.enc.encode_float_ahead(pcm_ahead, FRAME_SIZE, &mut out[..curr_max])?;
        // Repacketizer, one frame, not self-delimited, padded when CBR. The
        // stream encoder's own CBR padding already goes to `curr_max`, which is
        // `max_data_bytes` for a single stream.
        debug_assert!(self.vbr || len == max_data_bytes, "CBR packet {len} != {max_data_bytes}");
        Ok(len)
    }
}

/// `ogg_page_checksum_set`.
fn ogg_crc(page: &[u8]) -> u32 {
    static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let t = TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for (i, e) in t.iter_mut().enumerate() {
            let mut r = (i as u32) << 24;
            for _ in 0..8 {
                r = if r & 0x8000_0000 != 0 { (r << 1) ^ 0x04c1_1db7 } else { r << 1 };
            }
            *e = r;
        }
        t
    });
    page.iter().fold(0u32, |crc, &b| (crc << 8) ^ t[((crc >> 24) as u8 ^ b) as usize])
}

/// libopusenc's `oggpacker`: packets are collected until a page is flushed;
/// pages are written out as soon as they exist (`output_pages`).
pub(crate) struct OggPacker {
    serial: u32,
    data: Vec<u8>,
    lacing: Vec<u8>,
    muxing_delay: u64,
    is_eos: bool,
    curr_granule: u64,
    last_granule: u64,
    pageno: u32,
}

impl OggPacker {
    pub fn new(serial: u32, muxing_delay: u64) -> Self {
        OggPacker {
            serial,
            data: Vec::new(),
            lacing: Vec::new(),
            muxing_delay,
            is_eos: false,
            curr_granule: 0,
            last_granule: 0,
            pageno: 0,
        }
    }

    /// `oggp_commit_packet` followed by `output_pages`.
    pub fn commit<W: Write>(&mut self, out: &mut W, packet: &[u8], granulepos: u64, eos: bool) -> io::Result<()> {
        let nb_255s = packet.len() / 255;
        if self.lacing.len() + nb_255s + 1 > 255
            || (self.muxing_delay != 0 && granulepos.wrapping_sub(self.last_granule) > self.muxing_delay)
        {
            self.flush(out)?;
        }
        self.data.extend_from_slice(packet);
        self.lacing.extend(std::iter::repeat_n(255u8, nb_255s));
        self.lacing.push((packet.len() - 255 * nb_255s) as u8);
        self.curr_granule = granulepos;
        self.is_eos = eos;
        if self.muxing_delay != 0 && granulepos.wrapping_sub(self.last_granule) >= self.muxing_delay {
            self.flush(out)?;
        }
        Ok(())
    }

    /// `oggp_flush_page` + `output_pages`. A packet longer than one page holds
    /// (a large OpusTags, `commit` leaves it alone in the buffer) is continued
    /// over several; only the page that ends it has a granule position.
    pub fn flush<W: Write>(&mut self, out: &mut W) -> io::Result<()> {
        let (mut lacing, mut data) = (&self.lacing[..], &self.data[..]);
        let mut continued = 0u8;
        while !lacing.is_empty() {
            let segments = lacing.len().min(255);
            let last = segments == lacing.len();
            let size = if last { data.len() } else { lacing[..segments].iter().map(|&l| l as usize).sum() };
            let mut flags = continued;
            if last && self.is_eos {
                flags |= 0x04;
            }
            if self.pageno == 0 {
                flags |= 0x02;
            }
            let granule = if last { self.curr_granule } else { u64::MAX };
            let mut page = Vec::with_capacity(27 + segments + size);
            page.extend_from_slice(b"OggS");
            page.push(0);
            page.push(flags);
            page.extend_from_slice(&granule.to_le_bytes());
            page.extend_from_slice(&self.serial.to_le_bytes());
            page.extend_from_slice(&self.pageno.to_le_bytes());
            page.extend_from_slice(&[0; 4]);
            page.push(segments as u8);
            page.extend_from_slice(&lacing[..segments]);
            page.extend_from_slice(&data[..size]);
            let crc = ogg_crc(&page);
            page[22..26].copy_from_slice(&crc.to_le_bytes());
            out.write_all(&page)?;
            self.pageno += 1;
            self.last_granule = self.curr_granule;
            (lacing, data) = (&lacing[segments..], &data[size..]);
            continued = 0x01;
        }
        self.lacing.clear();
        self.data.clear();
        Ok(())
    }
}

/// `vorbis_lpc_from_data` (double precision, as in libopusenc).
fn lpc_from_data(data: &[f32], start: usize, n: usize, stride: usize) -> [f32; LPC_ORDER] {
    let d = |i: usize| data[start + i * stride];
    let mut aut = [0f64; LPC_ORDER + 1];
    for j in (0..=LPC_ORDER).rev() {
        let mut s = 0f64;
        for i in j..n {
            s += d(i) as f64 * d(i - j) as f64;
        }
        aut[j] = s;
    }
    // C: aut[i] -= aut[i]*(0.008f*0.008f)*i*i, the constant folded in float.
    let lag = (0.008f32 * 0.008f32) as f64;
    for (i, a) in aut.iter_mut().enumerate().skip(1) {
        *a -= *a * lag * i as f64 * i as f64;
    }
    let mut lpc = [0f64; LPC_ORDER];
    let mut error = aut[0] * (1.0 + 1e-7);
    let epsilon = 1e-6 * aut[0] + 1e-7;
    for i in 0..LPC_ORDER {
        let mut r = -aut[i + 1];
        if error < epsilon {
            for v in &mut lpc[i..] {
                *v = 0.0;
            }
            break;
        }
        for j in 0..i {
            r -= lpc[j] * aut[i - j];
        }
        r /= error;
        lpc[i] = r;
        let mut j = 0;
        while j < i / 2 {
            let tmp = lpc[j];
            lpc[j] += r * lpc[i - 1 - j];
            lpc[i - 1 - j] += r * tmp;
            j += 1;
        }
        if i & 1 != 0 {
            lpc[j] += lpc[j] * r;
        }
        error *= 1.0 - r * r;
    }
    let g = 0.999f64;
    let mut damp = g;
    for v in &mut lpc {
        *v *= damp;
        damp *= g;
    }
    let mut out = [0f32; LPC_ORDER];
    for (o, v) in out.iter_mut().zip(lpc) {
        *o = v as f32;
    }
    out
}

/// `extend_signal(x + pos*channels, before, after, channels)`: overwrite
/// `after` frames at `pos` with an LPC continuation of the frames before it.
fn extend_signal(x: &mut [f32], pos: usize, before: usize, after: usize, channels: usize) {
    if after == 0 {
        return;
    }
    let before = before.min(LPC_INPUT);
    if before < 4 * LPC_ORDER {
        for v in &mut x[pos * channels..(pos + after) * channels] {
            *v = 0.0;
        }
        return;
    }
    let mut window = [0f32; LPC_PADDING];
    let mut m0 = 1f32;
    let mut m1 = (0.5f64 * LPC_GOERTZEL_CONST as f64) as f32;
    let a1 = LPC_GOERTZEL_CONST;
    window[0] = 1.0;
    for i in 1..LPC_PADDING {
        window[i] = a1 * m0 - m1;
        m1 = m0;
        m0 = window[i];
    }
    for w in &mut window {
        *w = (0.5f64 + 0.5f64 * *w as f64) as f32;
    }
    for c in 0..channels {
        let lpc = lpc_from_data(x, (pos - before) * channels + c, before, channels);
        for i in 0..after {
            let mut sum = 0f32;
            for (j, &l) in lpc.iter().enumerate() {
                sum -= x[(pos + i - j - 1) * channels + c] * l;
            }
            x[(pos + i) * channels + c] = sum;
        }
        for (i, &w) in window.iter().enumerate().take(after) {
            x[(pos + i) * channels + c] *= w;
        }
    }
}

/// Settings for [`OggOpusWriter`]; `Default` is opusenc's defaults for stereo
/// 48 kHz, 16-bit input, except the bitrate (see [`default_bitrate`]).
#[derive(Clone, Debug)]
pub struct WriterConfig {
    /// Input sample rate (written to OpusHead; resampled to 48 kHz if different).
    pub rate: u32,
    /// 1 or 2.
    pub channels: usize,
    /// Bits per second.
    pub bitrate: i32,
    /// CBR, VBR or constrained VBR.
    pub rate_mode: RateMode,
    /// 0 to 10.
    pub complexity: i32,
    /// Significant bits of the input, 8 to 24.
    pub lsb_depth: i32,
    /// Serial number of the Ogg stream.
    pub serial: u32,
    /// `OPE_SET_MUXING_DELAY`, 48 kHz samples.
    pub muxing_delay: u64,
    /// `OPE_SET_COMMENT_PADDING`.
    pub comment_padding: usize,
    /// `OPE_SET_HEADER_GAIN`: OpusHead output gain, Q7.8 dB.
    pub output_gain: i16,
    /// The vendor string of OpusTags.
    pub vendor: String,
    /// `TAG=value` strings.
    pub comments: Vec<String>,
}

/// opusenc's default bitrate for a mono/stereo input at `rate` Hz.
pub fn default_bitrate(rate: u32, channels: usize) -> i32 {
    let (streams, coupled) = (1i32, (channels == 2) as i32);
    let r = if rate < 44100 { rate as i32 } else { 48000 };
    let b = ((64000 * streams + 32000 * coupled) * (48.min(8.max((r + 1000) / 1000)) + 16) + 32) >> 6;
    b.min(256_000 * channels as i32)
}

/// `OggOpusEnc` with one stream, written to `W` as pages become available.
pub struct OggOpusWriter<W: Write> {
    out: W,
    st: MsStream,
    oggp: OggPacker,
    rate: u32,
    channels: usize,
    buffer: Vec<f32>,
    buffer_start: usize,
    buffer_end: usize,
    re: Option<SpeexResampler>,
    decision_delay: usize,
    preskip: u64,
    curr_granule: u64,
    write_granule: u64,
    end_granule: u64,
    lpc_buffer: Vec<f32>,
    header: Vec<u8>,
    tags: Vec<u8>,
    stream_init: bool,
    done: bool,
    packet: Vec<u8>,
}

impl<W: Write> OggOpusWriter<W> {
    /// The encoder's stock x86 mode (`OpusEncoder::set_stock_x86_kernels`): the
    /// packets of opusenc linked against a stock x86 libopus instead of a plain-C
    /// one. Returns whether it is on (needs AVX2+FMA). Set it before writing.
    pub fn set_stock_x86_kernels(&mut self, on: bool) -> bool {
        self.st.enc.set_stock_x86_kernels(on)
    }

    /// Starts a file: the headers go out with the first audio.
    pub fn new(out: W, cfg: WriterConfig) -> Result<Self, EncodeError> {
        let ch = cfg.channels;
        let st = MsStream::new(ch, cfg.bitrate, cfg.rate_mode, cfg.complexity, cfg.lsb_depth)?;
        let preskip = st.lookahead() as u64;
        let mut header = Vec::with_capacity(19);
        header.extend_from_slice(b"OpusHead");
        header.push(1);
        header.push(ch as u8);
        header.extend_from_slice(&(preskip as u16).to_le_bytes());
        header.extend_from_slice(&cfg.rate.to_le_bytes());
        header.extend_from_slice(&cfg.output_gain.to_le_bytes());
        header.push(0);
        let mut tags = Vec::new();
        tags.extend_from_slice(b"OpusTags");
        tags.extend_from_slice(&(cfg.vendor.len() as u32).to_le_bytes());
        tags.extend_from_slice(cfg.vendor.as_bytes());
        tags.extend_from_slice(&(cfg.comments.len() as u32).to_le_bytes());
        for c in &cfg.comments {
            tags.extend_from_slice(&(c.len() as u32).to_le_bytes());
            tags.extend_from_slice(c.as_bytes());
        }
        if cfg.comment_padding > 0 {
            let newlen = (tags.len() + cfg.comment_padding + 255) / 255 * 255 - 1;
            tags.resize(newlen, 0);
        }
        let re = (cfg.rate != 48000).then(|| SpeexResampler::new(ch, cfg.rate, 48000, 5));
        Ok(OggOpusWriter {
            out,
            st,
            oggp: OggPacker::new(cfg.serial, cfg.muxing_delay),
            rate: cfg.rate,
            channels: ch,
            buffer: vec![0.0; BUFFER_SAMPLES * ch],
            buffer_start: 0,
            buffer_end: 0,
            lpc_buffer: if re.is_some() { vec![0.0; (LPC_INPUT + LPC_PADDING) * ch] } else { Vec::new() },
            re,
            decision_delay: MAX_LOOKAHEAD,
            preskip,
            curr_granule: 0,
            write_granule: 0,
            end_granule: 0,
            header,
            tags,
            stream_init: false,
            done: false,
            packet: vec![0; 1277 * 6 + 2],
        })
    }

    fn init_stream(&mut self) -> io::Result<()> {
        let h = std::mem::take(&mut self.header);
        self.oggp.commit(&mut self.out, &h, 0, false)?;
        self.oggp.flush(&mut self.out)?;
        let t = std::mem::take(&mut self.tags);
        self.oggp.commit(&mut self.out, &t, 0, false)?;
        self.oggp.flush(&mut self.out)?;
        self.stream_init = true;
        Ok(())
    }

    fn shift_buffer(&mut self) {
        if self.buffer_start > LPC_INPUT {
            let ch = self.channels;
            let from = ch * (self.buffer_start - LPC_INPUT);
            self.buffer.copy_within(from..ch * self.buffer_end, 0);
            self.buffer_end -= self.buffer_start - LPC_INPUT;
            self.buffer_start = LPC_INPUT;
        }
    }

    fn encode_buffer(&mut self) -> Result<(), WriteError> {
        let ch = self.channels;
        let end_granule48k = (self.end_granule * 48000).div_ceil(self.rate as u64) + self.preskip;
        while !self.done && self.buffer_end - self.buffer_start > FRAME_SIZE + self.decision_delay {
            let pcm = &self.buffer[ch * self.buffer_start..ch * self.buffer_end];
            let n = self.st.encode(pcm, &mut self.packet)?;
            self.curr_granule += FRAME_SIZE as u64;
            let eos = self.curr_granule >= end_granule48k;
            let granulepos = if eos { end_granule48k } else { self.curr_granule };
            self.oggp.commit(&mut self.out, &self.packet[..n], granulepos, eos)?;
            if eos {
                self.oggp.flush(&mut self.out)?;
                self.done = true;
                return Ok(());
            }
            self.buffer_start += FRAME_SIZE;
        }
        if self.buffer_end == BUFFER_SAMPLES {
            self.shift_buffer();
        }
        Ok(())
    }

    /// `ope_encoder_write_float`: interleaved samples at the input rate.
    pub fn write_float(&mut self, mut pcm: &[f32]) -> Result<(), WriteError> {
        let ch = self.channels;
        if !self.stream_init {
            self.init_stream()?;
        }
        let mut n = pcm.len() / ch;
        self.write_granule += n as u64;
        self.end_granule = self.write_granule;
        if self.re.is_some() {
            let lb = &mut self.lpc_buffer;
            if n < LPC_INPUT {
                lb.copy_within(n * ch..LPC_INPUT * ch, 0);
                lb[(LPC_INPUT - n) * ch..LPC_INPUT * ch].copy_from_slice(&pcm[..n * ch]);
            } else {
                lb[..LPC_INPUT * ch].copy_from_slice(&pcm[(n - LPC_INPUT) * ch..n * ch]);
            }
        }
        loop {
            let room = BUFFER_SAMPLES - self.buffer_end;
            let (inn, outn) = match &mut self.re {
                Some(re) => re.process_interleaved(pcm, n, &mut self.buffer[ch * self.buffer_end..], room),
                None => {
                    let c = n.min(room);
                    self.buffer[ch * self.buffer_end..ch * (self.buffer_end + c)].copy_from_slice(&pcm[..c * ch]);
                    (c, c)
                }
            };
            self.buffer_end += outn;
            pcm = &pcm[inn * ch..];
            n -= inn;
            self.encode_buffer()?;
            if n == 0 {
                break;
            }
        }
        Ok(())
    }

    /// `ope_encoder_drain`: pad, encode the rest, write the last page.
    pub fn finish(mut self) -> Result<W, WriteError> {
        let ch = self.channels;
        if !self.stream_init {
            self.init_stream()?;
        }
        let resampler_drain = self.re.as_ref().map_or(0, |r| r.output_latency());
        let mut pad = LPC_PADDING.max(self.preskip as usize + FRAME_SIZE + resampler_drain + 1);
        self.shift_buffer();
        assert!(self.buffer_end + pad <= BUFFER_SAMPLES);
        for v in &mut self.buffer[ch * self.buffer_end..ch * (self.buffer_end + pad)] {
            *v = 0.0;
        }
        if let Some(re) = &mut self.re {
            let lb = &mut self.lpc_buffer;
            extend_signal(lb, LPC_INPUT, LPC_INPUT, LPC_PADDING, ch);
            loop {
                let (_, outn) = re.process_interleaved(
                    &lb[LPC_INPUT * ch..],
                    LPC_PADDING,
                    &mut self.buffer[ch * self.buffer_end..],
                    pad,
                );
                self.buffer_end += outn;
                pad -= outn;
                for v in &mut lb[LPC_INPUT * ch..] {
                    *v = 0.0;
                }
                if pad == 0 {
                    break;
                }
            }
        } else {
            let end = self.buffer_end;
            extend_signal(&mut self.buffer, end, end, LPC_PADDING, ch);
            self.buffer_end += pad;
        }
        self.decision_delay = 0;
        self.encode_buffer()?;
        debug_assert!(self.done);
        Ok(self.out)
    }
}

/// Why [`OggOpusWriter`] stopped.
#[derive(Debug)]
#[non_exhaustive]
pub enum WriteError {
    /// The encoder refused the input.
    Encode(EncodeError),
    /// The output could not be written.
    Io(io::Error),
}

impl From<EncodeError> for WriteError {
    fn from(e: EncodeError) -> Self {
        WriteError::Encode(e)
    }
}
impl From<io::Error> for WriteError {
    fn from(e: io::Error) -> Self {
        WriteError::Io(e)
    }
}

impl std::fmt::Display for WriteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WriteError::Encode(e) => write!(f, "encoder: {e}"),
            WriteError::Io(e) => write!(f, "{e}"),
        }
    }
}
impl std::error::Error for WriteError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            WriteError::Encode(e) => Some(e),
            WriteError::Io(e) => Some(e),
        }
    }
}
