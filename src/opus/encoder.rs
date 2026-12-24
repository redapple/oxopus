//! The Opus encoder (`opus_encoder.c`), byte-identical with plain-C float libopus: settings,
//! mode and bandwidth decisions, SILK and hybrid framing, packet assembly and padding. The
//! transform codec itself is `celt::encoder`, the speech codec `silk::enc`, and the stream-level
//! decisions live in `opus::layer`.

use crate::analysis::{AnalysisInfo, TonalityAnalysis};
use crate::arch::scratch::Buf;
use crate::celt::encoder::{dc_reject, encode_frame, CeltState, Dbg, FrameParams, HybridIn};
use crate::celt::modes::WINDOW;
use crate::celt::tables::OVERLAP;
pub use crate::opus::config::{Application, Bandwidth, Bitrate, EncodeError, EncoderConfig, ForceMode, RateMode};

use crate::rangecoder::enc::RangeEncoder;

/// `compute_redundancy_bytes`: size of the 5 ms CELT redundancy frame (0: not worth it).
fn compute_redundancy_bytes(max_data: i32, bitrate: i32, frame_rate: i32, channels: i32) -> i32 {
    let base_bits = 40 * channels + 20;
    let rate = 3 * (bitrate + base_bits * (200 - frame_rate)) / 2;
    let bytes = rate / 1600;
    let available = max_data * 8 - 2 * base_bits;
    let cap = (available * 240 / (240 + 48000 / frame_rate) + base_bits) / 8;
    let bytes = bytes.min(cap);
    if bytes > 4 + 8 * channels {
        bytes.min(257)
    } else {
        0
    }
}

/// Mode transition of a frame (`redundancy`, `celt_to_silk`, `to_celt` of `opus_encode_native`).
#[derive(Clone, Copy, Default)]
struct Trans {
    /// a 5 ms CELT redundancy frame goes with this frame
    on: bool,
    /// the redundancy frame precedes the SILK/hybrid frame (CELT -> SILK/hybrid)
    celt_to_silk: bool,
    /// this SILK/hybrid frame is the delayed last one before a switch to CELT
    to_celt: bool,
    /// first frame at a new SILK internal rate: the redundancy frame precedes it and the
    /// SILK encoder is primed with `prefill = 2` (its rate control is kept)
    bw_switch: bool,
}

/// `st->mode`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Silk,
    Hybrid,
    Celt,
}

/// `bits_to_bitrate` / `bitrate_to_bits` of celt.h at 48 kHz.
/// `compute_frame_energy` (float build): mean square of the interleaved frame.
fn frame_energy(pcm: &[f32]) -> f32 {
    crate::arch::mathops::celt_inner_prod(pcm, pcm) / pcm.len() as f32
}

/// Whether `frame_energy(pcm) < limit` for certain, without the serial sum of exact mode
/// (`arch::bound`); `false` means "not known".
fn energy_below(pcm: &[f32], limit: f32) -> bool {
    use crate::arch::bound;
    pcm.len() <= bound::MAX_N && bound::enabled_long() && {
        let e = bound::dot(pcm, pcm) / pcm.len() as f32;
        bound::greater(limit, e, bound::REL * e) == Some(true)
    }
}

/// `gen_toc`: `framerate` is `Fs / frame_size` (integer division, so 16 for 60 ms).
fn gen_toc(mode: Mode, framerate: i32, bw: Bandwidth, channels: usize) -> u8 {
    let mut fr = framerate;
    let mut period = 0u8;
    while fr < 400 {
        fr <<= 1;
        period += 1;
    }
    let idx = match bw {
        Bandwidth::Narrowband => 0u8,
        Bandwidth::Mediumband => 1,
        Bandwidth::Wideband => 2,
        Bandwidth::SuperWideband => 3,
        Bandwidth::Auto | Bandwidth::Fullband => 4,
    };
    let toc = match mode {
        Mode::Silk => idx << 5 | (period - 2) << 3,
        Mode::Celt => 0x80 | idx.saturating_sub(1) << 5 | period << 3,
        Mode::Hybrid => 0x60 | (idx - 3) << 4 | (period - 2) << 3,
    };
    toc | ((channels == 2) as u8) << 2
}

fn bits_to_bitrate(bits: i32, frame: i32) -> i32 {
    bits * (6 * 48000 / frame) / 6
}
fn bitrate_to_bits(bitrate: i32, frame: i32) -> i32 {
    bitrate * 6 / (6 * 48000 / frame)
}

/// Persistent CELT encoder state (mono or stereo), the equivalent of a libopus
/// Samples of the Opus-layer delay compensation (`Fs/250`) and of its delay buffer (`Fs/100`).
pub(crate) const DELAY_COMP: usize = 192;
pub(crate) const ENCODER_BUFFER: usize = 480;

/// The settings of an encoder (what the setters change). `reset()` keeps them and
/// rebuilds everything else.
#[derive(Clone)]
struct Settings {
    ch: usize,
    /// `OPUS_SET_FORCE_CHANNELS` (stereo input only; `None` = auto, which is stereo until the automatic decision is ported).
    force_ch: Option<usize>,
    /// `OPUS_SET_FORCE_MODE`: skips the automatic CELT/SILK/hybrid decision.
    force_mode: Option<ForceMode>,
    /// Float kernel set (see `set_stock_x86_kernels`).
    kernels: crate::arch::stock_x86::KernelMode,
    /// The `set_fast` preset: overrides `kernels` with the stock set and, on aarch64, `silk_fixed`.
    fast: bool,
    /// Fixed-point SILK analysis (`set_silk_fixed`).
    silk_fixed: bool,
    complexity: i32,
    bitrate: Bitrate,
    lsb_depth: i32,
    application: Application,
    bandwidth: Bandwidth,
    rate_mode: RateMode,
    dbg: Dbg,
}

/// State of the Opus layer (`opus_encoder.c`'s `st->`): mode and bandwidth decisions, the stereo
/// width, the delay buffer, the SILK encoder and the analysis, carried from frame to frame.
struct OpusLayer {
    /// Channels coded in the stream (`st->stream_channels`): 1 or `ch`.
    stream_ch: usize,
    /// `st->prev_channels`: stream channels of the previous frame.
    prev_channels: usize,
    /// `st->prev_mode`: the mode the next frame transitions from (CELT after a
    /// delayed switch to CELT, whatever was coded); meaningless while `first`.
    prev_mode: Mode,
    /// CELT `force_intra` / `disable_pf` (`CELT_SET_PREDICTION(0)`: the frame after a
    /// mode switch is coded without inter-frame prediction).
    force_intra: bool,
    disable_pf: bool,
    /// SILK encoder state, created on the first SILK frame.
    silk: Option<Box<crate::silk::enc::enc_api::SilkEncoder>>,
    /// `st->silk_mode`.
    silk_ctl: crate::silk::enc::control::EncControl,
    /// `st->peak_signal_energy` (only tracked when SILK can be selected).
    peak_energy: f32,
    hp_mem: [f32; 2],
    /// `hybrid_stereo_width_Q14` of the Opus layer (stereo width reduction).
    width_q14: i32,
    analysis: TonalityAnalysis,
    cur_analysis: AnalysisInfo,
    /// `st->delay_buffer`: the last `ENCODER_BUFFER` input samples (after DC rejection), interleaved.
    delay_buf: Vec<f32>,
    /// `ec_tell` of the range coder after the last CELT frame
    last_tell: i32,
    /// `prev_HB_gain`: gain applied to the CELT part of the previous frame (hybrid)
    prev_hb_gain: f32,
    /// `st->bandwidth` after the last full frame (never `Auto`).
    last_bw: Bandwidth,
    /// `st->bandwidth`: persists between frames (SILK only re-decides when it may switch).
    st_bw: Bandwidth,
    /// `silk_bw_switch`: the previous SILK frame was the last at its internal rate.
    silk_bw_switch: bool,
    /// Bandwidth coded in the frame being encoded.
    cur_bw: Bandwidth,
    /// `st->auto_bandwidth`.
    auto_bw: Bandwidth,
    /// `st->first`: no frame coded yet.
    first: bool,
    /// `st->voice_ratio` (-1 unknown) and `st->detected_bandwidth`.
    voice_ratio: i32,
    detected_bw: Option<Bandwidth>,
    width_mem: crate::opus::layer::StereoWidth,
    /// `st->mode`: the mode of the last full frame (libopus starts in
    /// MODE_HYBRID), which gives the TOC of the "too little space" frames.
    mode: Mode,
    final_range: u32,
}

impl OpusLayer {
    fn new(ch: usize) -> Self {
        OpusLayer {
            stream_ch: ch,
            prev_channels: 0,
            prev_mode: Mode::Celt,
            force_intra: false,
            disable_pf: false,
            silk: None,
            silk_ctl: Default::default(),
            peak_energy: 0.0,
            hp_mem: [0.0; 2],
            width_q14: 16384,
            analysis: TonalityAnalysis::new(),
            cur_analysis: AnalysisInfo::default(),
            delay_buf: vec![0.0; ENCODER_BUFFER * ch],
            last_tell: 0,
            prev_hb_gain: 1.0,
            last_bw: Bandwidth::Fullband,
            st_bw: Bandwidth::Fullband,
            silk_bw_switch: false,
            cur_bw: Bandwidth::Fullband,
            auto_bw: Bandwidth::Fullband,
            first: true,
            voice_ratio: -1,
            detected_bw: None,
            width_mem: Default::default(),
            mode: Mode::Hybrid,
            final_range: 0,
        }
    }
}

/// An Opus encoder for 48 kHz mono or stereo input: the packets of plain-C float libopus 1.6.1 for
/// the same settings, byte for byte. No FEC, no DTX.
///
/// **A new encoder is CELT-only** ([`Application::RestrictedLowDelay`]). For speech, low bitrates or
/// what `opusenc` does, choose [`Application::Audio`] with [`set_application`](Self::set_application)
/// before the first frame.
///
/// ```
/// use oxopus::{Application, Bitrate, EncoderConfig, OpusEncoder};
///
/// let mut enc = OpusEncoder::new(EncoderConfig {
///     channels: 1,
///     bitrate: Bitrate::Bits(32_000),
///     ..Default::default()
/// })?;
/// enc.set_application(Application::Audio);
/// let mut packet = [0u8; 1276];
/// let n = enc.encode_float(&[0.0; 960], &mut packet)?; // 20 ms
/// assert!(n > 0);
/// # Ok::<(), oxopus::EncodeError>(())
/// ```
pub struct OpusEncoder {
    /// User settings: survive `reset()`.
    cfg: Settings,
    /// CELT encoder state.
    celt: CeltState,
    /// Opus layer state.
    opus: OpusLayer,
}

impl OpusEncoder {
    /// Creates an encoder; fails if a setting is out of range.
    pub fn new(cfg: EncoderConfig) -> Result<Self, EncodeError> {
        if cfg.channels != 1 && cfg.channels != 2 {
            return Err(EncodeError::InvalidChannels);
        }
        let mut e = Self::build(cfg.channels);
        e.set_complexity(cfg.complexity)?;
        e.set_bitrate(cfg.bitrate)?;
        e.set_rate_mode(cfg.rate_mode);
        e.set_lsb_depth(cfg.lsb_depth)?;
        Ok(e)
    }

    /// Complexity, 0 (fastest) to 10 (best), like `OPUS_SET_COMPLEXITY`.
    pub fn set_complexity(&mut self, complexity: i32) -> Result<(), EncodeError> {
        if !(0..=10).contains(&complexity) {
            return Err(EncodeError::InvalidComplexity);
        }
        self.cfg.complexity = complexity;
        Ok(())
    }

    /// Target bitrate, like `OPUS_SET_BITRATE`.
    pub fn set_bitrate(&mut self, bitrate: Bitrate) -> Result<(), EncodeError> {
        self.cfg.bitrate = match bitrate {
            Bitrate::Bits(b) if b <= 0 => return Err(EncodeError::InvalidBitrate),
            Bitrate::Bits(b) => Bitrate::Bits(b.clamp(500, 750_000 * self.cfg.ch as i32)),
            other => other,
        };
        Ok(())
    }

    /// CBR, VBR or constrained VBR.
    pub fn set_rate_mode(&mut self, mode: RateMode) {
        self.cfg.rate_mode = mode;
    }

    /// Selects the application; call it before the first frame (libopus refuses a change later).
    pub fn set_application(&mut self, application: Application) {
        self.cfg.application = application;
    }

    /// Forces the number of coded channels of a stereo input (`OPUS_SET_FORCE_CHANNELS`):
    /// `Some(1)` codes the downmix as mono.
    pub fn set_force_channels(&mut self, channels: Option<usize>) -> Result<(), EncodeError> {
        match channels {
            Some(c) if c < 1 || c > self.cfg.ch => return Err(EncodeError::InvalidChannels),
            _ => {}
        }
        self.cfg.force_ch = channels;
        Ok(())
    }

    /// Forces CELT-only coding (`OPUS_SET_FORCE_MODE`), whatever the signal and rate.
    pub fn set_force_celt(&mut self, on: bool) {
        self.cfg.force_mode = on.then_some(ForceMode::Celt);
    }

    /// `OPUS_SET_FORCE_MODE`; `None` restores the automatic decision.
    /// Has no effect with [`Application::RestrictedLowDelay`], which is always CELT. Forced SILK also
    /// takes frames of 40 and 60 ms, unless the bandwidth makes them hybrid
    /// ([`EncodeError::Unsupported`]).
    pub fn set_force_mode(&mut self, mode: Option<ForceMode>) {
        self.cfg.force_mode = mode;
    }

    /// Forces the coded bandwidth (`OPUS_SET_BANDWIDTH`). `Auto` lets [`Application::Audio`] choose
    /// and is fullband with [`Application::RestrictedLowDelay`].
    pub fn set_bandwidth(&mut self, bandwidth: Bandwidth) {
        self.cfg.bandwidth = bandwidth;
    }

    /// The bandwidth coded in this frame: the forced one, else fullband.
    fn bandwidth_now(&self) -> Bandwidth {
        match self.cfg.bandwidth {
            Bandwidth::Auto => Bandwidth::Fullband,
            b => b,
        }
    }

    /// Significant bits of the input, 8 to 24, like `OPUS_SET_LSB_DEPTH`.
    pub fn set_lsb_depth(&mut self, depth: i32) -> Result<(), EncodeError> {
        if !(8..=24).contains(&depth) {
            return Err(EncodeError::InvalidLsbDepth);
        }
        self.cfg.lsb_depth = depth;
        Ok(())
    }

    /// Prints the symbol/value trace of every stage to stderr in the format of
    /// the instrumented libopus (see `tools/trace_cmp.py`). Off by default.
    #[doc(hidden)]
    pub fn set_trace(&mut self, on: bool) {
        self.cfg.dbg.on = on;
    }

    /// Clears the coding state (like `OPUS_RESET_STATE`), keeping the settings.
    pub fn reset(&mut self) {
        let cfg = self.cfg.clone();
        *self = Self::build(cfg.ch);
        self.cfg = cfg;
    }

    /// Reproduces a **stock x86-64 libopus** (CMake defaults, AVX2+FMA CPU)
    /// instead of plain-C libopus: the float kernels that build dispatches to
    /// (`celt_inner_prod_sse`, `dual_inner_prod_sse`, `celt_pitch_xcorr_avx2`,
    /// `comb_filter_const_sse`, `op_pvq_search_sse2`,
    /// `silk_inner_product_FLP_avx2`; see `stock_x86.rs`) sum in a different
    /// order, use FMA, and the PVQ search uses `rcpps`/`rsqrtps`. Packets then
    /// match `opus_encode_float` of such a build on the same CPU (the hardware
    /// reciprocal estimates are implementation-defined; checked on Intel and on AMD Zen 3), are valid Opus for any
    /// decoder, and the encoder is faster. Returns whether the mode is on: it
    /// needs x86-64 with AVX2 and FMA, as stock libopus would otherwise pick
    /// other kernels. Off by default.
    pub fn set_stock_x86_kernels(&mut self, on: bool) -> bool {
        use crate::arch::stock_x86::KernelMode;
        let ok = on && crate::arch::stock_x86::supported();
        self.cfg.kernels = if ok { KernelMode::Stock } else { KernelMode::Exact };
        ok
    }

    /// Fast preset, the quickest settings that do not lower the complexity; returns whether it is
    /// on (it needs what [`set_stock_x86_kernels`](Self::set_stock_x86_kernels) needs).
    ///
    /// On x86-64 it is stock mode, packet for packet. On aarch64 it is stock arm64 mode (CELT-only
    /// packets are those of a stock arm64 libopus) with SILK's fixed-point analysis
    /// ([`set_silk_fixed`](Self::set_silk_fixed), faster there than the float one) and a gain
    /// correction no libopus build has: a subframe next to near digital silence keeps the gain of
    /// the unscaled signal's residual energy when the fixed-point energy gives more than twice that
    /// (it would play a burst below 200 Hz). SILK and hybrid packets there match no libopus build.
    pub fn set_fast(&mut self, on: bool) -> bool {
        self.cfg.fast = on && crate::arch::stock_x86::supported();
        self.cfg.fast
    }

    /// Runs SILK's **fixed-point analysis** (libopus `silk/fixed`, as in a libopus built with
    /// `OPUS_FIXED_POINT`) instead of the float one: SILK-only and hybrid frames then match
    /// that build at the SILK layer (the Opus top level, CELT and the SILK quantiser are
    /// unchanged). Takes effect when SILK's state is next initialised: before the first SILK
    /// frame, after [`reset`](Self::reset), or at a switch from CELT to SILK. Off by default;
    /// available on every target (integer code). Reference: `tools/silk_ref.c` over libopus built with
    /// `OPUS_FIXED_POINT` (`enc_sweep.sh silk-fix`); see docs/FIXED_SILK_PLAN.md.
    pub fn set_silk_fixed(&mut self, on: bool) {
        self.cfg.silk_fixed = on;
    }

    /// Final range coder state of the last packet (`OPUS_GET_FINAL_RANGE`);
    /// the decoder reproduces it, which makes it a cheap integrity check.
    pub fn final_range(&self) -> u32 {
        self.opus.final_range
    }

    /// Samples (48 kHz) of look-ahead the stream carries: the value for the
    /// Ogg `pre-skip` field (`OPUS_GET_LOOKAHEAD`).
    pub fn lookahead(&self) -> usize {
        match self.cfg.application {
            Application::RestrictedLowDelay => 120,
            Application::Audio => 120 + DELAY_COMP,
        }
    }

    /// Encodes one frame (`pcm`: interleaved 48 kHz f32 in [-1, 1], 120, 240,
    /// 480 or 960 samples per channel) into `out` and returns the packet size
    /// (TOC byte included), like `opus_encode_float`: `out.len()` is
    /// `max_data_bytes`, so a short buffer lowers the bitrate and, if it is too
    /// short to code anything, produces the same TOC-only/padded "PLC" packets.
    pub fn encode_float(&mut self, pcm: &[f32], out: &mut [u8]) -> Result<usize, EncodeError> {
        let ch = self.cfg.ch;
        if pcm.is_empty() || !pcm.len().is_multiple_of(ch) {
            return Err(EncodeError::InvalidPcmLength);
        }
        self.encode_float_ahead(pcm, pcm.len() / ch, out)
    }

    /// Like [`encode_float`](Self::encode_float), but `pcm` holds the frame to
    /// code (`frame_size` samples per channel) followed by any look-ahead. The
    /// tonality analysis reads all of it, as libopus does with
    /// `analysis_frame_size` (libopusenc passes its whole buffer, up to 2 s).
    pub fn encode_float_ahead(
        &mut self,
        pcm_ahead: &[f32],
        frame_size: usize,
        out: &mut [u8],
    ) -> Result<usize, EncodeError> {
        let _kernels = crate::arch::stock_x86::ModeGuard::new(if self.cfg.fast {
            crate::arch::stock_x86::KernelMode::Stock
        } else {
            self.cfg.kernels
        });
        let ch = self.cfg.ch;
        if !pcm_ahead.len().is_multiple_of(ch) || pcm_ahead.len() < frame_size * ch {
            return Err(EncodeError::InvalidPcmLength);
        }
        let frame = frame_size as i32;
        // 40 and 60 ms are single SILK-only frames; CELT/hybrid would need the repacketizer
        let silk_long = self.cfg.force_mode == Some(ForceMode::Silk)
            && self.cfg.application == Application::Audio
            && matches!(frame, 1920 | 2880);
        if !matches!(frame, 120 | 240 | 480 | 960) && !silk_long {
            return Err(EncodeError::InvalidFrameSize);
        }
        let pcm = &pcm_ahead[..frame_size * ch];
        // opus_encode_native: "just avoid insane packet sizes here".
        let mut max_data = out.len().min(1276 * 6) as i32;
        if max_data <= 0 {
            return Err(EncodeError::BufferTooSmall);
        }
        let out_data_bytes = max_data;
        // Opus layer: the tonality analysis runs on the raw input at complexity >= 7,
        // before any "too little space" early return.
        self.opus.cur_analysis = if self.cfg.complexity >= 7 {
            self.opus.analysis.run(pcm_ahead, pcm_ahead.len() / ch, frame as usize, ch, self.cfg.lsb_depth)
        } else {
            AnalysisInfo::default()
        };
        // `voice_ratio` is kept through digitally silent frames.
        let is_silence = {
            let m = crate::arch::mathops::maxabs_seq(pcm);
            m <= 1.0f32 / (1u32 << self.cfg.lsb_depth) as f32
        };
        if !is_silence {
            self.opus.voice_ratio = -1;
        }
        // Peak energy for the activity decision (only SILK uses it).
        if self.cfg.application == Application::Audio {
            let a = &self.opus.cur_analysis;
            if (!a.valid || a.activity_probability > 0.1f32) && !is_silence {
                let d = 0.999f32 * self.opus.peak_energy;
                self.opus.peak_energy = if energy_below(pcm, d) {
                    d
                } else {
                    let e = frame_energy(pcm);
                    if d > e {
                        d
                    } else {
                        e
                    }
                };
            }
        }
        // compute_stereo_width also advances its state on frames that end up TOC-only
        let stereo_w = if self.cfg.application == Application::Audio && ch == 2 && self.cfg.force_ch != Some(1) {
            self.opus.width_mem.update(pcm, frame as usize)
        } else {
            0.0
        };
        self.opus.detected_bw = None;
        if self.opus.cur_analysis.valid {
            let a = &self.opus.cur_analysis;
            let prob = if self.opus.first {
                a.music_prob
            } else if self.opus.prev_mode == Mode::Celt {
                a.music_prob_max
            } else {
                a.music_prob_min
            };
            self.opus.voice_ratio = (0.5f64 + (100.0f32 * (1.0f32 - prob)) as f64).floor() as i32;
            self.opus.detected_bw = crate::opus::layer::detected_bandwidth(true, a.bandwidth);
        }
        let frame_rate = 48000 / frame;
        // user_bitrate_to_bitrate
        let user = match self.cfg.bitrate {
            Bitrate::Auto => 60 * 48000 / frame + 48000 * ch as i32,
            Bitrate::Max => 1_500_000,
            Bitrate::Bits(b) => b,
        };
        let mut bitrate = user.min(bits_to_bitrate(max_data * 8, frame));
        let vbr = self.cfg.rate_mode != RateMode::Cbr;
        if !vbr {
            let cbr_bytes = ((bitrate_to_bits(bitrate, frame) + 4) / 8).min(max_data);
            bitrate = bits_to_bitrate(cbr_bytes * 8, frame);
            max_data = cbr_bytes.max(1);
        }
        if max_data < 3
            || bitrate < 3 * frame_rate * 8
            || (frame_rate < 50 && (max_data * frame_rate < 300 || bitrate < 2400))
        {
            // Too little space to code anything useful: a TOC-only ("PLC")
            // packet with the previous frame's mode and bandwidth, zero-padded
            // to max_data in CBR.
            let mut tocmode = self.opus.mode;
            let mut fr = frame_rate;
            let mut bw = self.opus.last_bw;
            let (mut packet_code, mut num_multiframes) = (0u8, 0u8);
            if fr > 100 {
                tocmode = Mode::Celt;
            }
            // 40 ms -> 2 x 20 ms if in CELT_ONLY or HYBRID mode
            if fr == 25 && tocmode != Mode::Silk {
                fr = 50;
                packet_code = 1;
            }
            // >= 60 ms frames: 1 x 60 ms, 2 x 40 ms, 2 x 60 ms
            if fr <= 16 {
                if out_data_bytes == 1 || (tocmode == Mode::Silk && fr != 10) {
                    tocmode = Mode::Silk;
                    packet_code = (fr <= 12) as u8;
                    fr = if fr == 12 { 25 } else { 16 };
                } else {
                    num_multiframes = (50 / fr) as u8;
                    fr = 50;
                    packet_code = 3;
                }
            }
            match tocmode {
                Mode::Silk if !matches!(bw, Bandwidth::Narrowband | Bandwidth::Mediumband | Bandwidth::Wideband) => {
                    bw = Bandwidth::Wideband
                }
                Mode::Celt if bw == Bandwidth::Mediumband => bw = Bandwidth::Narrowband,
                Mode::Hybrid
                    if matches!(
                        bw,
                        Bandwidth::Narrowband | Bandwidth::Mediumband | Bandwidth::Wideband | Bandwidth::SuperWideband
                    ) =>
                {
                    bw = Bandwidth::SuperWideband
                }
                _ => {}
            }
            self.opus.final_range = 0;
            out[0] = gen_toc(tocmode, fr, bw, self.opus.stream_ch) | packet_code;
            let mut ret = if packet_code <= 1 { 1 } else { 2 };
            if packet_code == 3 {
                out[1] = num_multiframes;
            }
            max_data = max_data.max(ret as i32);
            if vbr {
                return Ok(ret);
            }
            // opus_packet_pad(data, ret, max_data)
            let n = max_data as usize;
            if n > ret {
                let toc = out[0];
                let len = ret;
                ret = Self::pad_cbr_packet(out, toc, len, n);
            }
            return Ok(ret);
        }
        // Stream channels, bandwidth and (for AUDIO) mode of this frame. The
        // TOC-only early return above reports the previous frame's.
        use crate::opus::layer::{self as ol, EquivMode};
        let (mut sc, cur_bw);
        let mut mode = Mode::Celt;
        let mut red = Trans::default();
        let sel_bw;
        if self.cfg.application == Application::Audio {
            let w = stereo_w;
            let voice_est = ol::voice_estimate(self.opus.voice_ratio);
            let fr = frame_rate;
            let mut equiv =
                ol::compute_equiv_rate(bitrate, ch as i32, fr, vbr, EquivMode::Unknown, self.cfg.complexity);
            sc = match self.cfg.force_ch {
                Some(c) if ch == 2 => c,
                _ if ch == 2 => ol::stream_channels(equiv, voice_est, self.opus.stream_ch),
                _ => ch,
            };
            equiv = ol::compute_equiv_rate(bitrate, sc as i32, fr, vbr, EquivMode::Unknown, self.cfg.complexity);
            let prev_celt = (!self.opus.first).then_some(self.opus.prev_mode == Mode::Celt);
            mode = match self.cfg.force_mode {
                Some(ForceMode::Celt) => Mode::Celt,
                Some(ForceMode::Silk) => Mode::Silk,
                Some(ForceMode::Hybrid) => Mode::Hybrid,
                None if ol::mode_is_celt(equiv, voice_est, w, prev_celt, max_data, frame) => Mode::Celt,
                None => Mode::Silk,
            };
            // frames shorter than 10 ms cannot use SILK
            if mode != Mode::Celt && frame < 480 {
                mode = Mode::Celt;
            }
            // switching between CELT and SILK/hybrid: CELT redundancy frames; a switch to CELT
            // of a frame of 10 ms or more is delayed by one SILK/hybrid frame
            if !self.opus.first
                && ((mode != Mode::Celt && self.opus.prev_mode == Mode::Celt)
                    || (mode == Mode::Celt && self.opus.prev_mode != Mode::Celt))
            {
                red.on = true;
                red.celt_to_silk = mode != Mode::Celt;
                if !red.celt_to_silk {
                    if frame >= 480 {
                        mode = self.opus.prev_mode;
                        red.to_celt = true;
                    } else {
                        red.on = false;
                    }
                }
            }
            // delay a stereo -> mono transition by one frame so that SILK can downmix smoothly
            if sc == 1
                && self.opus.prev_channels == 2
                && !self.opus.silk_ctl.to_mono
                && mode != Mode::Celt
                && self.opus.prev_mode != Mode::Celt
            {
                self.opus.silk_ctl.to_mono = true;
                sc = 2;
            } else {
                self.opus.silk_ctl.to_mono = false;
            }
            // bandwidth: rate-dependent while CELT codes the frame or SILK may switch its
            // internal rate; otherwise the previous one stays
            let celt = mode == Mode::Celt;
            let equiv_mode = compute_equiv_rate_mode(bitrate, sc as i32, fr, vbr, celt, self.cfg.complexity);
            let mut bw = self.opus.st_bw;
            if celt || self.opus.first || self.opus.silk_ctl.allow_bandwidth_switch {
                let auto = ol::auto_bandwidth(
                    equiv_mode,
                    voice_est,
                    ch == 2 && self.cfg.force_ch != Some(1),
                    self.opus.first,
                    self.opus.auto_bw,
                );
                self.opus.auto_bw = auto;
                bw = auto;
                // no switch to SWB/FB before SILK has fully switched to WB with the variable LP off
                if !self.opus.first && !celt && !self.opus.silk_ctl.in_wb_mode_without_variable_lp && bw.above_wb() {
                    bw = Bandwidth::Wideband;
                }
            }
            if self.cfg.bandwidth != Bandwidth::Auto {
                bw = self.cfg.bandwidth;
            }
            // no hybrid at unsafe CBR / max_data_bytes rates
            if !celt && bits_to_bitrate(max_data * 8, frame) < 15000 && bw.above_wb() {
                bw = Bandwidth::Wideband;
            }
            if self.cfg.bandwidth == Bandwidth::Auto {
                if let Some(d) = self.opus.detected_bw {
                    bw = ol::limit_to_detected(bw, equiv_mode, d, sc as i32, celt);
                }
            }
            // CELT has no mediumband: libopus widens it to wideband
            if celt && bw == Bandwidth::Mediumband {
                bw = Bandwidth::Wideband;
            }
            self.opus.st_bw = bw;
            sel_bw = bw;
            // SILK-only up to wideband, hybrid above (never to/from CELT)
            if mode != Mode::Celt {
                mode = if bw.above_wb() { Mode::Hybrid } else { Mode::Silk };
            }
            // 40/60 ms hybrid frames are repacketized 20 ms frames
            if mode == Mode::Hybrid && frame > 960 {
                return Err(EncodeError::Unsupported);
            }
            cur_bw = sel_bw;
        } else {
            sc = match self.cfg.force_ch {
                Some(c) if ch == 2 => c,
                _ => ch,
            };
            cur_bw = self.bandwidth_now();
            self.opus.st_bw = cur_bw;
        }
        // CELT has no mediumband: libopus widens it to wideband
        let cur_bw = if mode == Mode::Celt && cur_bw == Bandwidth::Mediumband { Bandwidth::Wideband } else { cur_bw };
        self.opus.cur_bw = cur_bw;
        // first frame at a new SILK internal rate: CELT redundancy frame first, and SILK is
        // primed without resetting its rate control (a CELT frame drops the pending switch)
        let bw_switch = std::mem::take(&mut self.opus.silk_bw_switch);
        if bw_switch && mode != Mode::Celt {
            red.on = true;
            red.celt_to_silk = true;
            red.bw_switch = true;
        }
        if mode != Mode::Celt {
            return self.encode_silk_frame(
                pcm,
                frame,
                max_data,
                bitrate,
                vbr,
                is_silence,
                sc,
                mode == Mode::Hybrid,
                red,
                out,
            );
        }
        // Opus layer: stereo width reduction at low equivalent rates
        // (compute_equiv_rate, CELT-only).
        let equiv = ol::compute_equiv_rate(bitrate, sc as i32, frame_rate, vbr, EquivMode::Celt, self.cfg.complexity);
        let width = if equiv > 32000 {
            16384
        } else if equiv < 16000 {
            0
        } else {
            16384 - 2048 * (32000 - equiv) / (equiv - 14000)
        };
        // opus_encode_frame_native: the CELT frame gets max_data_bytes - 1 bytes
        // (at most 1275), the TOC takes the first byte.
        let nb_compr = (max_data.min(1276) - 1) as usize;
        self.opus.stream_ch = sc;
        self.opus.prev_channels = sc;
        // celt_encoder_ctl(OPUS_SET_BITRATE) caps the rate at 750000 per channel
        let vbr_bitrate = vbr.then(|| bitrate.min(750_000 * ch as i32));
        self.opus.force_intra = false;
        self.opus.disable_pf = false;
        self.celt.celt_ai = self.opus.cur_analysis;
        if !self.opus.first && self.opus.prev_mode != Mode::Celt {
            // switch from SILK/hybrid (frames < 10 ms): prime the CELT encoder
            let p = self.prefill_samples();
            self.celt_prefill(&p, vbr_bitrate, None);
        }
        let payload = self.encode_core(pcm, nb_compr, width, vbr_bitrate, None, false);
        self.opus.mode = Mode::Celt;
        self.opus.prev_mode = Mode::Celt;
        self.opus.final_range = self.celt.rng;
        self.opus.last_bw = cur_bw;
        self.opus.first = false;
        let toc = gen_toc(Mode::Celt, frame_rate, cur_bw, sc);
        let len = payload.len() + 1;
        out[0] = toc;
        out[1..len].copy_from_slice(&payload);
        Ok(Self::pad_cbr(out, toc, len, vbr, max_data))
    }

    /// CBR packets are padded to `max_data` bytes (`opus_packet_pad`: code 0
    /// becomes code 3 with zero padding). `out[..len]` holds the packet
    /// (TOC `toc` at `out[0]`); returns the final size.
    fn pad_cbr(out: &mut [u8], toc: u8, len: usize, vbr: bool, max_data: i32) -> usize {
        if !vbr && max_data as usize > len {
            let total = max_data as usize;
            let pad = total - (len - 1) - 2;
            if pad == 0 {
                out[0] = toc | 3;
                out.copy_within(1..len, 2);
                out[1] = 1;
            } else {
                let n255 = (pad - 1) / 255;
                let head = 2 + n255 + 1;
                out.copy_within(1..len, head);
                out[0] = toc | 3;
                out[1] = 1 | 0x40;
                out[2..2 + n255].fill(255);
                out[2 + n255] = (pad - 255 * n255 - 1) as u8;
                out[head + len - 1..total].fill(0);
            }
            return total;
        }
        len
    }

    /// `opus_packet_pad` of a packet whose frames are all empty (the TOC-only
    /// packets): code 3 with `n - 2` bytes of padding.
    fn pad_cbr_packet(out: &mut [u8], toc: u8, _len: usize, n: usize) -> usize {
        let nframes = match toc & 3 {
            0 => 1,
            3 => out[1] & 0x3f,
            _ => 2,
        };
        out[0] = (toc & !3) | 3;
        out[1] = nframes;
        if n > 2 {
            out[1] |= 0x40;
            let pad = n - 2;
            let n255 = (pad - 1) / 255;
            out[2..2 + n255].fill(255);
            out[2 + n255] = (pad - 255 * n255 - 1) as u8;
            out[3 + n255..n].fill(0);
        }
        n
    }

    /// SILK-only or hybrid frame (`opus_encode_frame_native` with `MODE_SILK_ONLY` /
    /// `MODE_HYBRID`), including the CELT redundancy frames of a mode switch.
    #[allow(clippy::too_many_arguments)]
    fn encode_silk_frame(
        &mut self,
        pcm: &[f32],
        frame: i32,
        max_data: i32,
        bitrate: i32,
        vbr: bool,
        is_silence: bool,
        sc: usize,
        hybrid: bool,
        red: Trans,
        out: &mut [u8],
    ) -> Result<usize, EncodeError> {
        let n = frame as usize;
        let max_f = max_data.min(1276);
        let frame_rate = 48000 / frame;
        // activity: VAD_NO_DECISION (-1) unless the analysis or silence tells
        let activity = if is_silence {
            0
        } else if self.opus.cur_analysis.valid {
            if self.opus.cur_analysis.activity_probability >= 0.1f32 {
                1
            } else {
                let noise = frame_energy(pcm);
                (self.opus.peak_energy < 316.23f32 * noise) as i32
            }
        } else {
            -1
        };
        // size of the 5 ms CELT redundancy frame (0: not worth it)
        let mut red_on = red.on;
        let mut red_bytes = 0;
        if red_on {
            red_bytes = compute_redundancy_bytes(max_f, bitrate, frame_rate, sc as i32);
            red_on = red_bytes != 0;
        }
        let bits_target = (8 * (max_f - red_bytes)).min(bitrate_to_bits(bitrate, frame)) - 8;
        let total_rate = bits_to_bitrate(bits_target, frame);
        let cur_bw = self.opus.cur_bw;
        // hybrid: SILK gets a share of the rate, the high band is faded out when
        // CELT gets few bits
        let mut silk_rate = total_rate;
        let mut hb_gain = 1.0f32;
        if hybrid {
            silk_rate = crate::opus::layer::silk_rate_for_hybrid(
                total_rate,
                cur_bw == Bandwidth::SuperWideband,
                frame == 960,
                vbr,
                false,
                sc as i32,
            );
            let celt_rate = total_rate - silk_rate;
            hb_gain = 1.0f32 - crate::arch::mathops::celt_exp2(-celt_rate as f32 * (1.0f32 / 1024.0f32));
        }
        let c = &mut self.opus.silk_ctl;
        c.n_channels_api = self.cfg.ch;
        c.n_channels_internal = sc;
        c.api_sample_rate = 48000;
        c.bit_rate = silk_rate;
        c.payload_size_ms = 1000 * frame / 48000;
        c.complexity = self.cfg.complexity;
        c.desired_internal_sample_rate = match self.opus.cur_bw {
            Bandwidth::Narrowband => 8000,
            Bandwidth::Mediumband => 12000,
            _ => 16000,
        };
        // hybrid never drops the SILK bandwidth below wideband
        c.min_internal_sample_rate = if hybrid { 16000 } else { 8000 };
        c.max_internal_sample_rate = 16000;
        let mut effective_max_rate = bits_to_bitrate(max_data * 8, frame);
        if frame_rate > 50 {
            effective_max_rate = effective_max_rate * 2 / 3;
        }
        if hybrid {
            effective_max_rate = i32::MAX;
        }
        if effective_max_rate < 8000 {
            c.max_internal_sample_rate = 12000;
            c.desired_internal_sample_rate = c.desired_internal_sample_rate.min(12000);
        }
        if effective_max_rate < 7000 {
            c.max_internal_sample_rate = 8000;
            c.desired_internal_sample_rate = c.desired_internal_sample_rate.min(8000);
        }
        c.use_cbr = !vbr;
        // ToC, redundancy bytes, and the redundancy position (and flag + size for hybrid)
        c.max_bits = (max_f - 1) * 8;
        if red_on && red_bytes >= 2 {
            c.max_bits -= red_bytes * 8 + 1;
            if hybrid {
                c.max_bits -= 20;
            }
        }
        if hybrid {
            if c.use_cbr {
                // CBR with non-SILK data to code: SILK becomes VBR and may steal up to
                // 25% of the remaining bits; CELT absorbs the variation
                let other_bits = ((c.max_bits - c.bit_rate * frame / 48000).max(0)) as i16 as i32;
                c.max_bits = (c.max_bits - other_bits * 3 / 4).max(0);
                c.use_cbr = false;
            } else {
                // SILK rate corresponding to the maximum number of bits
                let max_rate = crate::opus::layer::silk_rate_for_hybrid(
                    c.max_bits * 48000 / frame,
                    cur_bw == Bandwidth::SuperWideband,
                    frame == 960,
                    vbr,
                    false,
                    sc as i32,
                );
                c.max_bits = bitrate_to_bits(max_rate, frame);
            }
        }
        c.packet_loss_percentage = 0;
        c.use_in_band_fec = false;
        c.lbrr_coded = false;
        c.use_dtx = false;
        c.reduced_dependency = false;
        // dc_reject and the "ridiculous signal" filter, then the delay buffer
        let cc = self.cfg.ch;
        let mut buf = Buf::new(pcm.len());
        dc_reject(pcm, &mut buf, &mut self.opus.hp_mem, cc);
        {
            if crate::arch::mathops::sumsq_not_below(&buf, 1e9f32) {
                buf.fill(0.0);
                self.opus.hp_mem = [0.0; 2];
            }
        }
        // the CELT input is delayed by the delay compensation, taken before the prefill below
        // overwrites the delay buffer
        let mut celt_in = (red_on || hybrid || !self.opus.first && self.opus.prev_mode == Mode::Celt || red.bw_switch)
            .then(|| self.celt_input(&buf, n));
        // coming from CELT: fresh SILK state, primed with the (faded in) end of the delay buffer
        let prefill = if red.bw_switch {
            2
        } else if !self.opus.first && self.opus.prev_mode == Mode::Celt {
            1
        } else {
            0
        };
        if prefill == 1 {
            self.opus.silk = None;
        }
        let silk = self.opus.silk.get_or_insert_with(|| {
            // the fast preset on aarch64 takes the fixed-point analysis (faster there, see
            // docs/FIXED_SILK_PLAN.md F6) with its gain correction
            let fast = self.cfg.fast && cfg!(target_arch = "aarch64");
            let fixed = self.cfg.silk_fixed || fast;
            let mut e = crate::silk::enc::enc_api::SilkEncoder::new_with(fixed);
            e.set_gain_correction(fast);
            Box::new(e)
        });
        if prefill != 0 {
            let off = (ENCODER_BUFFER - DELAY_COMP - 120) * cc;
            gain_fade(&mut self.opus.delay_buf[off..off + 120 * cc], 0.0, 1.0, cc);
            self.opus.delay_buf[..off].fill(0.0);
            let mut unused = RangeEncoder::new(1);
            silk.encode(&mut self.opus.silk_ctl, &self.opus.delay_buf, ENCODER_BUFFER, &mut unused, prefill, activity)
                .map_err(|_| EncodeError::Unsupported)?;
            self.opus.silk_ctl.opus_can_switch = false;
        }
        let mut enc = RangeEncoder::new(max_data as usize - 1);
        let nb = silk
            .encode(&mut self.opus.silk_ctl, &buf, n, &mut enc, 0, activity)
            .map_err(|_| EncodeError::Unsupported)?;
        let curr_bw = if hybrid {
            cur_bw
        } else {
            match self.opus.silk_ctl.internal_sample_rate {
                8000 => Bandwidth::Narrowband,
                12000 => Bandwidth::Mediumband,
                _ => Bandwidth::Wideband,
            }
        };
        self.opus.silk_ctl.opus_can_switch = self.opus.silk_ctl.switch_ready;
        let mut red = red;
        if nb != 0 && self.opus.silk_ctl.opus_can_switch {
            // last frame at this internal rate: a CELT redundancy frame follows it and the next
            // frame starts at the new rate
            red_bytes = compute_redundancy_bytes(max_f, bitrate, frame_rate, sc as i32);
            red_on = red_bytes != 0;
            red.celt_to_silk = false;
            self.opus.silk_bw_switch = true;
            if red_on && celt_in.is_none() {
                celt_in = Some(self.celt_input(&buf, n));
            }
        }
        if hybrid {
            let celt_in = celt_in.take().unwrap();
            return self.finish_hybrid(
                &buf, celt_in, enc, nb, frame, max_data, bitrate, silk_rate, hb_gain, vbr, sc, red, red_on, red_bytes,
                out,
            );
        }
        // stereo width for the (redundancy) CELT frames
        let equiv = crate::opus::layer::compute_equiv_rate(
            bitrate,
            sc as i32,
            frame_rate,
            vbr,
            crate::opus::layer::EquivMode::Silk,
            self.cfg.complexity,
        );
        let width = if equiv > 32000 {
            16384
        } else if equiv < 16000 {
            0
        } else {
            16384 - 2048 * (32000 - equiv) / (equiv - 14000)
        };
        // the delay buffer keeps the last samples for a later CELT frame
        self.push_delay(&buf, n);
        self.fade_celt_input(celt_in.as_deref_mut(), 1.0, width);
        let toc = gen_toc(Mode::Silk, frame_rate, curr_bw, sc);
        // the CELT redundancy frames follow the bandwidth SILK ended up with
        self.opus.cur_bw = curr_bw;
        self.opus.stream_ch = sc;
        self.opus.prev_channels = sc;
        self.opus.mode = Mode::Silk;
        self.opus.prev_mode = if red.to_celt { Mode::Celt } else { Mode::Silk };
        self.opus.last_bw = self.opus.st_bw;
        self.opus.first = false;
        if nb == 0 {
            self.opus.final_range = 0;
            out[0] = toc;
            return Ok(1);
        }
        // the redundancy is inferred from the length in SILK-only mode
        let mut redundancy = red_on;
        if enc.tell() + 17 <= 8 * (max_f - 1) {
            if redundancy {
                enc.bit_logp(red.celt_to_silk, 1);
                let max_red = (max_f - 1) - ((enc.tell() + 7) >> 3);
                red_bytes = red_bytes.min(max_red).max(2).min(257);
            }
        } else {
            redundancy = false;
        }
        if !redundancy {
            red_bytes = 0;
            self.opus.silk_bw_switch = false;
        }
        let mut ret = ((enc.tell() + 7) >> 3) as usize;
        enc.done();
        let main_rng = enc.rng();
        let busted = enc.tell() > (max_f - 1) * 8;
        let bytes = enc.bytes();
        out[0] = toc;
        self.opus.final_range = main_rng;
        let (mut red_data, mut red_rng) = (Vec::new(), 0u32);
        if redundancy {
            // 5 ms CELT frame: before the SILK frame's data it was coded for (CELT -> SILK) it
            // leaves a fresh CELT state, after it (SILK -> CELT) the next frame continues from it
            let pb = celt_in.as_deref().unwrap();
            self.celt.celt_ai = self.opus.cur_analysis;
            if red.celt_to_silk {
                (red_data, red_rng) = self.celt_redundant(&pb[..240 * cc], red_bytes as usize);
                self.reset_celt();
            } else {
                (red_data, red_rng) = self.celt_redundant_after(pb, n, red_bytes as usize);
            }
        }
        if busted {
            // tell the decoder to call the PLC
            out[1] = 0;
            self.opus.final_range = 0;
            ret = 1;
        } else {
            out[1..1 + ret].copy_from_slice(&bytes[..ret]);
            if !redundancy {
                // trailing zero bytes are implicit in SILK-only packets
                while ret > 2 && out[ret] == 0 {
                    ret -= 1;
                }
            }
        }
        out[1 + ret..1 + ret + red_data.len()].copy_from_slice(&red_data);
        self.opus.final_range ^= red_rng;
        Ok(Self::pad_cbr(out, toc, ret + 1 + red_bytes as usize, vbr, max_data))
    }

    /// Second half of a hybrid frame: the CELT bands from 17 up are coded on the
    /// range coder that already holds the SILK frame.
    #[allow(clippy::too_many_arguments)]
    fn finish_hybrid(
        &mut self,
        buf: &[f32],
        mut celt_in: Buf,
        mut enc: RangeEncoder,
        silk_bytes: i32,
        frame: i32,
        max_data: i32,
        bitrate: i32,
        silk_rate: i32,
        hb_gain: f32,
        vbr: bool,
        sc: usize,
        red: Trans,
        red_on: bool,
        mut red_bytes: i32,
        out: &mut [u8],
    ) -> Result<usize, EncodeError> {
        use crate::opus::layer::{self as ol, EquivMode};
        let n = frame as usize;
        let cc = self.cfg.ch;
        let max_f = max_data.min(1276);
        let frame_rate = 48000 / frame;
        let cur_bw = self.opus.cur_bw;
        let toc = gen_toc(Mode::Hybrid, frame_rate, cur_bw, sc);
        self.opus.stream_ch = sc;
        let new_prev = if red.to_celt { Mode::Celt } else { Mode::Hybrid };
        if silk_bytes == 0 {
            // SILK DTX frame
            self.push_delay(buf, n);
            self.opus.prev_channels = sc;
            self.opus.mode = Mode::Hybrid;
            self.opus.prev_mode = new_prev;
            self.opus.last_bw = cur_bw;
            self.opus.first = false;
            self.opus.final_range = 0;
            out[0] = toc;
            return Ok(1);
        }
        // CELT priming after a mode switch reads the delay buffer before this frame enters it
        let switched = !self.opus.first && self.opus.prev_mode != Mode::Hybrid;
        let prefill_in = switched.then(|| self.prefill_samples());
        // the delay buffer is updated before the fades, which must not reach SILK
        self.push_delay(buf, n);
        // stereo width: SILK decides it for stereo streams
        let width = if sc == 2 {
            self.opus.silk_ctl.stereo_width_q14
        } else {
            let equiv =
                ol::compute_equiv_rate(bitrate, sc as i32, frame_rate, vbr, EquivMode::Silk, self.cfg.complexity);
            if equiv > 32000 {
                16384
            } else if equiv < 16000 {
                0
            } else {
                16384 - 2048 * (32000 - equiv) / (equiv - 14000)
            }
        };
        self.fade_celt_input(Some(&mut celt_in), hb_gain, width);
        // redundancy flag (and its position and size): only when there is room for it
        let mut redundancy = red_on;
        if enc.tell() + 17 + 20 <= 8 * (max_f - 1) {
            enc.bit_logp(redundancy, 12);
            if redundancy {
                enc.bit_logp(red.celt_to_silk, 1);
                // reserve the 8 bits for the redundancy length and a few bits for CELT
                let max_red = (max_f - 1) - ((enc.tell() + 8 + 3 + 7) >> 3);
                red_bytes = red_bytes.min(max_red).max(2).min(257);
                enc.uint((red_bytes - 2) as u32, 256);
            }
        } else {
            redundancy = false;
        }
        if !redundancy {
            red_bytes = 0;
        }
        let nb_compr = (max_f - 1 - red_bytes) as usize;
        enc.shrink(nb_compr);
        // CELT_SET_PREDICTION(2): normal inter-frame prediction
        self.opus.force_intra = false;
        self.opus.disable_pf = false;
        self.celt.celt_ai = self.opus.cur_analysis;
        self.celt.celt_silk = (self.opus.silk_ctl.signal_type, self.opus.silk_ctl.offset);
        let (mut red_data, mut red_rng) = (Vec::new(), 0u32);
        if redundancy && red.celt_to_silk {
            (red_data, red_rng) = self.celt_redundant(&celt_in[..240 * cc], red_bytes as usize);
        }
        // CELT rate: VBR gets what SILK leaves (unconstrained); CBR fills the packet
        let celt_rate = bitrate - silk_rate;
        let vbr_bitrate = if vbr && celt_rate > 500 { Some(celt_rate.min(750_000 * cc as i32)) } else { None };
        if let Some(p) = prefill_in {
            self.celt_prefill(&p, vbr_bitrate, Some(HybridIn { enc: None }));
        }
        let payload = if enc.tell() > 8 * nb_compr as i32 {
            // the SILK part busted the budget: CELT is skipped and the packet
            // becomes a PLC frame below
            self.opus.last_tell = enc.tell();
            Vec::new()
        } else {
            self.encode_core(&celt_in, nb_compr, width, vbr_bitrate, Some(HybridIn { enc: Some(enc) }), true)
        };
        let main_rng = self.celt.rng;
        if redundancy && !red.celt_to_silk {
            (red_data, red_rng) = self.celt_redundant_after(&celt_in, n, red_bytes as usize);
        }
        self.opus.prev_channels = sc;
        self.opus.mode = Mode::Hybrid;
        self.opus.prev_mode = new_prev;
        self.opus.last_bw = cur_bw;
        self.opus.first = false;
        self.opus.final_range = main_rng ^ red_rng;
        out[0] = toc;
        let mut ret = payload.len();
        if self.opus.last_tell > (max_f - 1) * 8 {
            // tell the decoder to call the PLC
            out[1] = 0;
            self.opus.final_range = 0;
            ret = 1;
        } else {
            out[1..1 + ret].copy_from_slice(&payload);
        }
        out[1 + ret..1 + ret + red_data.len()].copy_from_slice(&red_data);
        Ok(Self::pad_cbr(out, toc, ret + 1 + red_bytes as usize, vbr, max_data))
    }

    /// CELT `OPUS_RESET_STATE`: clears the coding state of the CELT encoder
    /// (everything from `rng` on) and keeps its settings; the Opus layer is untouched.
    fn reset_celt(&mut self) {
        self.celt = CeltState::new(self.cfg.ch);
    }

    /// The `Fs/400` samples (2.5 ms) of the delay buffer that precede the delay-compensated
    /// frame (`tmp_prefill`): the CELT encoder is primed with them after a mode switch.
    fn prefill_samples(&self) -> Vec<f32> {
        let cc = self.cfg.ch;
        let total = if self.cfg.application == Application::Audio { DELAY_COMP } else { 0 };
        self.opus.delay_buf[(ENCODER_BUFFER - total - 120) * cc..][..120 * cc].to_vec()
    }

    /// Prefill frame: one 2.5 ms frame coded into a 2-byte buffer, only for its effect on
    /// the CELT state.
    fn celt_prime(&mut self, samples: &[f32], vbr_bitrate: Option<i32>, hy: Option<HybridIn>) {
        let saved = self.opus.last_tell;
        self.encode_core(samples, 2, 16384, vbr_bitrate, hy, true);
        self.opus.last_tell = saved;
    }

    /// CELT prefill after a mode switch (`OPUS_RESET_STATE`, a prefill frame, then
    /// `CELT_SET_PREDICTION(0)` for the real frame).
    fn celt_prefill(&mut self, samples: &[f32], vbr_bitrate: Option<i32>, hy: Option<HybridIn>) {
        self.reset_celt();
        self.celt_prime(samples, vbr_bitrate, hy);
        self.opus.force_intra = true;
        self.opus.disable_pf = true;
    }

    /// SILK -> CELT redundancy frame of a SILK/hybrid frame of `n` samples whose
    /// delay-compensated, faded input is `pb`: fresh CELT state, prefilled with the 2.5 ms
    /// before the last 5 ms, which are then coded in `bytes` bytes.
    fn celt_redundant_after(&mut self, pb: &[f32], n: usize, bytes: usize) -> (Vec<u8>, u32) {
        let cc = self.cfg.ch;
        self.reset_celt();
        self.opus.force_intra = true;
        self.opus.disable_pf = true;
        let prime = pb[(n - 240 - 120) * cc..][..120 * cc].to_vec();
        self.celt_prime(&prime, None, None);
        self.celt_redundant(&pb[(n - 240) * cc..][..240 * cc], bytes)
    }

    /// Input of the CELT part of a SILK/hybrid frame (`pcm_buf`): the DC-rejected frame `buf`
    /// delayed by the delay compensation.
    fn celt_input(&self, buf: &[f32], n: usize) -> Buf {
        let cc = self.cfg.ch;
        let d = if self.cfg.application == Application::Audio { DELAY_COMP } else { 0 };
        let mut v = Buf::new(n * cc);
        v[..d.min(n) * cc].copy_from_slice(&self.opus.delay_buf[(ENCODER_BUFFER - d) * cc..][..d.min(n) * cc]);
        if n > d {
            v[d * cc..].copy_from_slice(&buf[..(n - d) * cc]);
        }
        v
    }

    /// High-band gain fade and stereo width reduction of the CELT input (`pb`, when it is
    /// needed) and the state they carry from frame to frame.
    fn fade_celt_input(&mut self, pb: Option<&mut [f32]>, hb_gain: f32, width: i32) {
        let cc = self.cfg.ch;
        let (g1, w1) = (self.opus.prev_hb_gain, self.opus.width_q14);
        self.opus.prev_hb_gain = hb_gain;
        let wide = cc == 2 && (w1 < 16384 || width < 16384);
        if wide {
            self.opus.width_q14 = width;
        }
        if let Some(pb) = pb {
            if g1 < 1.0 || hb_gain < 1.0 {
                gain_fade(pb, g1, hb_gain, cc);
            }
            if wide {
                stereo_fade(pb, w1 as f32 * (1.0f32 / 16384.0f32), width as f32 * (1.0f32 / 16384.0f32));
            }
        }
    }

    /// 5 ms CELT redundancy frame (start band 0, CBR, `bytes` bytes) of the 240 samples
    /// at `pcm`; returns its bytes and final range.
    fn celt_redundant(&mut self, pcm: &[f32], bytes: usize) -> (Vec<u8>, u32) {
        let saved = self.opus.last_tell;
        let out = self.encode_core(pcm, bytes, 16384, None, None, true);
        self.opus.last_tell = saved;
        (out, self.celt.rng)
    }

    /// The `DELAY_COMP` most recent samples of the delay buffer followed by `n` DC-rejected
    /// samples (`buf`): the input of a frame once delayed (`opus_encode_frame_native`).
    fn delay_line(&self, buf: &[f32], n: usize) -> Buf {
        let cc = self.cfg.ch;
        let mut pb = Buf::new((DELAY_COMP + n) * cc);
        pb[..DELAY_COMP * cc].copy_from_slice(&self.opus.delay_buf[(ENCODER_BUFFER - DELAY_COMP) * cc..]);
        pb[DELAY_COMP * cc..].copy_from_slice(buf);
        pb
    }

    /// Makes the last `ENCODER_BUFFER` samples of `delay_line`'s result the new delay buffer.
    fn store_delay(&mut self, pb: &[f32], n: usize) {
        let cc = self.cfg.ch;
        if ENCODER_BUFFER > n + DELAY_COMP {
            let keep = (ENCODER_BUFFER - n - DELAY_COMP) * cc;
            self.opus.delay_buf.copy_within(n * cc..n * cc + keep, 0);
            self.opus.delay_buf[keep..].copy_from_slice(pb);
        } else {
            self.opus.delay_buf.copy_from_slice(&pb[(n + DELAY_COMP - ENCODER_BUFFER) * cc..]);
        }
    }

    /// Appends `n` DC-rejected samples to the delay buffer (the part of
    /// `opus_encode_frame_native` that updates `st->delay_buffer`).
    fn push_delay(&mut self, buf: &[f32], n: usize) {
        let pb = self.delay_line(buf, n);
        self.store_delay(&pb, n);
    }

    /// The input of a CELT-only frame (the part of `opus_encode_native` and
    /// `opus_encode_frame_native` before `celt_encode_with_ec`): DC rejection, the NaN guard,
    /// the delay compensation of the `Audio` application, and the gain and stereo-width fades.
    fn condition_celt_input(&mut self, pcm: &[f32], width_q14: i32) -> Buf {
        let cc = self.cfg.ch;
        let n = pcm.len() / cc;
        let mut buf = Buf::new(pcm.len());
        dc_reject(pcm, &mut buf, &mut self.opus.hp_mem, cc);
        // opus_encode_native (float API): filters out NaNs and ridiculous signals
        // by clearing the frame and the high-pass memory.
        if crate::arch::mathops::sumsq_not_below(&buf, 1e9f32) {
            buf.fill(0.0);
            self.opus.hp_mem = [0.0; 2];
        }
        if self.cfg.application == Application::Audio {
            // the CELT frame is the input delayed by `delay_compensation`; the delay buffer
            // keeps the most recent samples
            let pb = self.delay_line(&buf, n);
            self.store_delay(&pb, n);
            buf.copy_from_slice(&pb[..n * cc]);
        }
        // a CELT frame after hybrid frames fades the high band back in
        if self.opus.prev_hb_gain < 1.0 {
            gain_fade(&mut buf, self.opus.prev_hb_gain, 1.0, cc);
        }
        self.opus.prev_hb_gain = 1.0;
        if cc == 2 && (self.opus.width_q14 < 16384 || width_q14 < 16384) {
            stereo_fade(
                &mut buf,
                self.opus.width_q14 as f32 * (1.0f32 / 16384.0f32),
                width_q14 as f32 * (1.0f32 / 16384.0f32),
            );
            self.opus.width_q14 = width_q14;
        }
        buf
    }

    fn build(ch: usize) -> Self {
        OpusEncoder {
            celt: CeltState::new(ch),
            opus: OpusLayer::new(ch),
            cfg: Settings {
                ch,
                force_ch: None,
                force_mode: None,
                kernels: crate::arch::stock_x86::KernelMode::Exact,
                fast: false,
                silk_fixed: false,
                complexity: 9,
                bitrate: Bitrate::Auto,
                lsb_depth: 24,
                application: Application::RestrictedLowDelay,
                bandwidth: Bandwidth::Auto,
                rate_mode: RateMode::Cvbr,
                dbg: Dbg { on: false },
            },
        }
    }

    /// Runs the CELT frame encoder (`celt::encoder::encode_frame`) on this encoder's state.
    /// `prepared`: `pcm` is already conditioned (hybrid and redundancy frames); otherwise it is
    /// the raw input of a CELT-only frame.
    fn encode_core(
        &mut self,
        pcm: &[f32],
        nbytes: usize,
        width_q14: i32,
        vbr_bitrate: Option<i32>,
        hy: Option<HybridIn>,
        prepared: bool,
    ) -> Vec<u8> {
        let conditioned;
        let pcm = if prepared || hy.is_some() {
            pcm
        } else {
            conditioned = self.condition_celt_input(pcm, width_q14);
            &conditioned
        };
        let params = FrameParams {
            input_channels: self.cfg.ch,
            stream_channels: self.opus.stream_ch,
            end_band: self.opus.cur_bw.end_band(),
            complexity: self.cfg.complexity,
            lsb_depth: self.cfg.lsb_depth,
            constrained_vbr: self.cfg.rate_mode == RateMode::Cvbr,
            force_intra: self.opus.force_intra,
            disable_pf: self.opus.disable_pf,
            dbg: &self.cfg.dbg,
        };
        let (packet, tell) = encode_frame(&mut self.celt, &params, pcm, nbytes, vbr_bitrate, hy);
        self.opus.last_tell = tell;
        packet
    }
}

/// `stereo_fade` (float build, 48 kHz): narrows the stereo image, fading from
/// width `g1` to `g2` over the overlap and holding `g2` afterwards.
fn stereo_fade(buf: &mut [f32], g1: f32, g2: f32) {
    let frame = buf.len() / 2;
    let g1 = 1.0f32 - g1;
    let g2 = 1.0f32 - g2;
    for i in 0..frame {
        let diff0 = 0.5f32 * (buf[2 * i] - buf[2 * i + 1]);
        let g = if i < OVERLAP {
            let w = WINDOW[i];
            let w = w * w;
            // MAC16_16(MULT16_16(w, g2), 1 - w, g1): fused in stock arm64 mode
            crate::arch::mathops::madd(w, g2, (1.0f32 - w) * g1, crate::arch::stock_x86::arm_fma())
        } else {
            g2
        };
        let diff = g * diff0;
        buf[2 * i] -= diff;
        buf[2 * i + 1] += diff;
    }
}

/// `gain_fade` of the Opus layer (float build, 48 kHz): crossfades the gain
/// `g1` -> `g2` over the CELT overlap, then holds `g2`.
fn gain_fade(buf: &mut [f32], g1: f32, g2: f32, channels: usize) {
    let fma = crate::arch::stock_x86::arm_fma();
    let frame = buf.len() / channels;
    let overlap = OVERLAP.min(frame);
    let (head, tail) = buf.split_at_mut(overlap * channels);
    for (i, s) in head.chunks_exact_mut(channels).enumerate() {
        let w = WINDOW[i];
        let w = w * w;
        // MAC16_16(MULT16_16(w, g2), 1 - w, g1): fused in stock arm64 mode
        let g = crate::arch::mathops::madd(w, g2, (1.0f32 - w) * g1, fma);
        for v in s {
            *v *= g;
        }
    }
    for v in &mut tail[..(frame - overlap) * channels] {
        *v *= g2;
    }
}

/// `compute_equiv_rate` once the mode is known (CELT-only or SILK/hybrid).
fn compute_equiv_rate_mode(
    bitrate: i32,
    channels: i32,
    frame_rate: i32,
    vbr: bool,
    celt: bool,
    complexity: i32,
) -> i32 {
    use crate::opus::layer::{compute_equiv_rate, EquivMode};
    compute_equiv_rate(
        bitrate,
        channels,
        frame_rate,
        vbr,
        if celt { EquivMode::Celt } else { EquivMode::Silk },
        complexity,
    )
}
