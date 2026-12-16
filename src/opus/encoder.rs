//! CELT-only Opus encoder, byte-identical with plain-C float libopus
//! (`OPUS_APPLICATION_RESTRICTED_LOWDELAY`, see docs/ENCODER_PLAN.md).
//!
//! Mono and stereo, all complexities, CBR/VBR/CVBR, 2.5-20 ms frames; the SILK and hybrid
//! encoder lives in `silk_enc`; the mode and bandwidth decisions live in `opus_layer`.

use crate::analysis::{AnalysisInfo, TonalityAnalysis};
use crate::arch::mathops::{celt_sqrt, floor_i32, max32, min32};
use crate::celt::band_decisions::{dynalloc_analysis, spreading_decision, tf_analysis};
use crate::celt::energy::{coarse_params, coarse_update, finalise_offset, fine_offset};
use crate::celt::frontend::{Frontend, PfState};
use crate::celt::modes::WINDOW;
use crate::celt::tables::{EBANDS, EMEANS, NB_EBANDS, OVERLAP};
pub use crate::opus::config::{Application, Bandwidth, Bitrate, EncodeError, EncoderConfig, ForceMode, RateMode};

/// `celt_log2` of the plain float build: `(float)(1.4426950408889634*log(x))`.
#[inline]
pub fn celt_log2(x: f32) -> f32 {
    (1.442695040888963387f64 * (x as f64).ln()) as f32
}

/// Debug dump of intermediate values in the format of the instrumented
/// libopus (`OPUS_DBG`): one `tag: hex hex ...` line per value group.
#[derive(Clone)]
pub struct Dbg {
    pub(crate) on: bool,
}

impl Dbg {
    pub fn from_env() -> Self {
        Dbg { on: std::env::var_os("OXOPUS_DBG").is_some() }
    }
    pub fn f(&self, tag: &str, v: &[f32]) {
        if !self.on {
            return;
        }
        let mut s = String::with_capacity(tag.len() + 2 + v.len() * 9);
        s.push_str(tag);
        s.push(':');
        for x in v {
            s.push_str(&format!(" {:08x}", x.to_bits()));
        }
        eprintln!("{s}");
    }
    pub fn i(&self, tag: &str, v: &[i32]) {
        if !self.on {
            return;
        }
        let mut s = format!("{tag}:");
        for x in v {
            s.push_str(&format!(" {x}"));
        }
        eprintln!("{s}");
    }
    pub fn one(&self, tag: &str, v: i32) {
        if self.on {
            eprintln!("{tag}: {v}");
        }
    }
}

/// `dc_reject` (float build): 3 Hz high-pass on 48 kHz interleaved input,
/// one memory per channel.
pub fn dc_reject(input: &[f32], out: &mut [f32], hp_mem: &mut [f32; 2], ch: usize) {
    let coef: f32 = 6.3f32 * 3.0f32 / 48000.0f32;
    let coef2: f32 = 1.0f32 - coef;
    const VERY_SMALL: f32 = 1e-30;
    // stock arm64: clang fuses `(coef*x + VERY_SMALL) + coef2*m` into two FMAs
    if crate::arch::stock_x86::arm_fma() {
        use crate::arch::mathops::madd;
        if ch == 2 {
            // two independent recurrences in lock-step (a fused add has a four-cycle latency)
            let (mut m0, mut m1) = (hp_mem[0], hp_mem[1]);
            for (o, x) in out.as_chunks_mut::<2>().0.iter_mut().zip(input.as_chunks::<2>().0) {
                let [x0, x1] = *x;
                o[0] = x0 - m0;
                o[1] = x1 - m1;
                m0 = madd(coef2, m0, madd(coef, x0, VERY_SMALL, true), true);
                m1 = madd(coef2, m1, madd(coef, x1, VERY_SMALL, true), true);
            }
            *hp_mem = [m0, m1];
            return;
        }
        for c in 0..ch {
            let mut m0 = hp_mem[c];
            let mut k = c;
            while k < input.len() {
                let x = input[k];
                out[k] = x - m0;
                m0 = madd(coef2, m0, madd(coef, x, VERY_SMALL, true), true);
                k += ch;
            }
            hp_mem[c] = m0;
        }
        return;
    }
    if ch == 2 {
        // both channels in lock-step: two independent recurrences, same per-channel order
        let (mut m0, mut m1) = (hp_mem[0], hp_mem[1]);
        for (o, x) in out.as_chunks_mut::<2>().0.iter_mut().zip(input.as_chunks::<2>().0) {
            let [x0, x1] = *x;
            o[0] = x0 - m0;
            o[1] = x1 - m1;
            m0 = coef * x0 + VERY_SMALL + coef2 * m0;
            m1 = coef * x1 + VERY_SMALL + coef2 * m1;
        }
        *hp_mem = [m0, m1];
        return;
    }
    for c in 0..ch {
        let mut m0 = hp_mem[c];
        let mut k = c;
        while k < input.len() {
            let x = input[k];
            out[k] = x - m0;
            m0 = coef * x + VERY_SMALL + coef2 * m0;
            k += ch;
        }
        hp_mem[c] = m0;
    }
}

/// `compute_band_energies` (float build) for one channel, `lm` = log2(M).
pub fn compute_band_energies(x: &[f32], band_e: &mut [f32], end: usize, lm: usize) {
    for i in 0..end {
        let lo = (EBANDS[i] as usize) << lm;
        let hi = (EBANDS[i + 1] as usize) << lm;
        let xy = crate::arch::mathops::celt_inner_prod(&x[lo..hi], &x[lo..hi]);
        band_e[i] = celt_sqrt(1e-27f32 + xy);
    }
}

/// `amp2Log2` (float build) for one channel.
pub fn amp2_log2(eff_end: usize, end: usize, band_e: &[f32], band_log_e: &mut [f32]) {
    for i in 0..eff_end {
        band_log_e[i] = celt_log2(band_e[i]) - EMEANS[i];
    }
    for v in &mut band_log_e[eff_end..end] {
        *v = -14.0;
    }
}

/// `normalise_bands` (float build) for one channel.
pub fn normalise_bands(freq: &[f32], x: &mut [f32], band_e: &[f32], end: usize, lm: usize) {
    for i in 0..end {
        let g = 1.0f32 / (1e-27f32 + band_e[i]);
        for j in (EBANDS[i] as usize) << lm..(EBANDS[i + 1] as usize) << lm {
            x[j] = freq[j] * g;
        }
    }
}

use crate::celt::tables::{PRED_COEF, SMALL_ENERGY_ICDF, SPREAD_ICDF, TF_SELECT_TABLE, TRIM_ICDF};
use crate::rangecoder::enc::RangeEncoder;

/// `loss_distortion` (float build), `c` channels back to back.
fn loss_distortion(e_bands: &[f32], old: &[f32], start: usize, end: usize, c: usize) -> f32 {
    let mut dist = 0.0f32;
    // stock arm64: clang vectorizes each channel's loop 8 wide with the sum unfused, the scalar
    // remainder fused
    let n = end.saturating_sub(start);
    let fused_from = match (crate::arch::stock_x86::arm_fma(), n >= 8) {
        (false, _) => n,
        (true, true) => n & !7,
        (true, false) => 0,
    };
    for ch in 0..c {
        for i in start..start + fused_from {
            let d = e_bands[i + ch * NB_EBANDS] - old[i + ch * NB_EBANDS];
            dist += d * d;
        }
        for i in start + fused_from..end {
            let d = e_bands[i + ch * NB_EBANDS] - old[i + ch * NB_EBANDS];
            dist = d.mul_add(d, dist);
        }
    }
    if dist < 200.0 {
        dist
    } else {
        200.0
    }
}

/// `quant_coarse_energy_impl` (float build), no LFE.
#[allow(clippy::too_many_arguments)]
fn quant_coarse_energy_impl(
    c: usize,
    start: usize,
    end: usize,
    e_bands: &[f32],
    old: &mut [f32],
    budget: i32,
    error: &mut [f32],
    enc: &mut RangeEncoder,
    lm: usize,
    intra: bool,
    max_decay: f32,
) -> i32 {
    let mut badness = 0;
    let mut prev = [0.0f32; 2];
    if enc.tell() + 3 <= budget {
        enc.bit_logp(intra, 3);
    }
    let (model, coef, beta) = coarse_params(lm, intra);
    for i in start..end {
        for ch in 0..c {
            let k = i + ch * NB_EBANDS;
            let x = e_bands[k];
            let old_e = max32(-9.0f32, old[k]);
            let f = crate::arch::mathops::madd(-coef, old_e, x, crate::arch::stock_x86::arm_fma()) - prev[ch];
            let mut qi = floor_i32(0.5f32 + f);
            let decay_bound = max32(-28.0f32, old[k]) - max_decay;
            if qi < 0 && x < decay_bound {
                qi += (decay_bound - x) as i32;
                if qi > 0 {
                    qi = 0;
                }
            }
            let qi0 = qi;
            let tell = enc.tell();
            let bits_left = budget - tell - 3 * c as i32 * (end - i) as i32;
            if i != start && bits_left < 30 {
                if bits_left < 24 {
                    qi = qi.min(1);
                }
                if bits_left < 16 {
                    qi = qi.max(-1);
                }
            }
            if budget - tell >= 15 {
                let pi = 2 * i.min(20);
                enc.laplace(&mut qi, (model[pi] as u32) << 7, (model[pi + 1] as i32) << 6);
            } else if budget - tell >= 2 {
                qi = qi.clamp(-1, 1);
                enc.icdf(((2 * qi) ^ -((qi < 0) as i32)) as usize, &SMALL_ENERGY_ICDF, 2);
            } else if budget - tell >= 1 {
                qi = qi.min(0);
                enc.bit_logp(-qi != 0, 1);
            } else {
                qi = -1;
            }
            error[k] = f - qi as f32;
            badness += (qi0 - qi).abs();
            let q = qi as f32;
            old[k] = coarse_update(old_e, &mut prev[ch], q, coef, beta);
        }
    }
    badness
}

/// Samples of the Opus-layer delay compensation (`Fs/250`) and of its delay buffer (`Fs/100`).
const DELAY_COMP: usize = 192;
const ENCODER_BUFFER: usize = 480;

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
/// The settings of an encoder (what the setters change). `reset()` keeps them and
/// rebuilds everything else.
#[derive(Clone)]
struct Settings {
    ch: usize,
    /// `OPUS_SET_FORCE_CHANNELS` (stereo input only; `None` = auto, which is stereo until the automatic decision is ported).
    force_ch: Option<usize>,
    /// `OPUS_SET_FORCE_MODE`: skips the automatic CELT/SILK/hybrid decision.
    force_mode: Option<ForceMode>,
    /// Float kernel set (see `set_stock_x86_kernels`, `set_fast`).
    kernels: crate::arch::stock_x86::KernelMode,
    complexity: i32,
    bitrate: Bitrate,
    lsb_depth: i32,
    application: Application,
    bandwidth: Bandwidth,
    rate_mode: RateMode,
    dbg: Dbg,
}

/// State of the CELT encoder proper (`celt_encoder.c`'s `st->`): the energies and decisions it
/// carries from frame to frame. Reset as a whole on a mode switch (`reset_celt`).
struct CeltState {
    fe: Frontend,
    old_band_e: [f32; 2 * NB_EBANDS],
    old_log_e: [f32; 2 * NB_EBANDS],
    old_log_e2: [f32; 2 * NB_EBANDS],
    energy_error: [f32; 2 * NB_EBANDS],
    delayed_intra: f32,
    spread_decision: i32,
    tonal_average: i32,
    hf_average: i32,
    tapset_decision: i32,
    intensity: i32,
    stereo_saving: f32,
    last_coded_bands: usize,
    consec_transient: i32,
    /// `st->rng`: final range coder state of the previous frame; seeds the
    /// folding noise of the resynthesising (complexity >= 8 stereo) band coder.
    rng: u32,
    pf: PfState,
    /// What the CELT encoder holds of it (`CELT_SET_ANALYSIS`, cleared by `OPUS_RESET_STATE`).
    celt_ai: AnalysisInfo,
    /// `CELT_SET_SILK_INFO`: SILK `signalType` / quantisation offset of the hybrid frame.
    celt_silk: (i32, i32),
    spec_avg: f32,
    vbr_reservoir: i32,
    vbr_drift: i32,
    vbr_offset: i32,
    vbr_count: i32,
}

impl CeltState {
    fn new(ch: usize) -> Self {
        CeltState {
            fe: Frontend::new(ch),
            old_band_e: [0.0; 2 * NB_EBANDS],
            old_log_e: [-28.0; 2 * NB_EBANDS],
            old_log_e2: [-28.0; 2 * NB_EBANDS],
            energy_error: [0.0; 2 * NB_EBANDS],
            delayed_intra: 1.0,
            spread_decision: 2,
            tonal_average: 256,
            hf_average: 0,
            tapset_decision: 0,
            intensity: 0,
            stereo_saving: 0.0,
            last_coded_bands: 0,
            consec_transient: 0,
            rng: 0,
            pf: PfState { period: 0, gain: 0.0, tapset: 0 },
            celt_ai: AnalysisInfo::default(),
            celt_silk: (0, 0),
            spec_avg: 0.0,
            vbr_reservoir: 0,
            vbr_drift: 0,
            vbr_offset: 0,
            vbr_count: 0,
        }
    }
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

/// `OpusEncoder` created with `OPUS_APPLICATION_RESTRICTED_LOWDELAY`, fullband
/// (CELT-only, no look-ahead delay compensation, no FEC/DTX).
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

    pub fn set_complexity(&mut self, complexity: i32) -> Result<(), EncodeError> {
        if !(0..=10).contains(&complexity) {
            return Err(EncodeError::InvalidComplexity);
        }
        self.cfg.complexity = complexity;
        Ok(())
    }

    pub fn set_bitrate(&mut self, bitrate: Bitrate) -> Result<(), EncodeError> {
        self.cfg.bitrate = match bitrate {
            Bitrate::Bits(b) if b <= 0 => return Err(EncodeError::InvalidBitrate),
            Bitrate::Bits(b) => Bitrate::Bits(b.clamp(500, 750_000 * self.cfg.ch as i32)),
            other => other,
        };
        Ok(())
    }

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
    /// Forced SILK-only/hybrid needs an explicit bandwidth and may switch to and from CELT
    /// between frames; SILK bandwidth switches, hybrid 40/60 ms and the automatic
    /// SILK/hybrid decision return [`EncodeError::Unsupported`].
    pub fn set_force_mode(&mut self, mode: Option<ForceMode>) {
        self.cfg.force_mode = mode;
    }

    /// Forces the coded bandwidth (`OPUS_SET_BANDWIDTH`); `Auto` for now means fullband.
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

    pub fn set_lsb_depth(&mut self, depth: i32) -> Result<(), EncodeError> {
        if !(8..=24).contains(&depth) {
            return Err(EncodeError::InvalidLsbDepth);
        }
        self.cfg.lsb_depth = depth;
        Ok(())
    }

    /// Prints the symbol/value trace of every stage to stderr in the format of
    /// the instrumented libopus (see `tools/trace_cmp.py`). Off by default.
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
    /// reciprocal estimates are implementation-defined), are valid Opus for any
    /// decoder, and the encoder is faster. Returns whether the mode is on: it
    /// needs x86-64 with AVX2 and FMA, as stock libopus would otherwise pick
    /// other kernels. Off by default.
    pub fn set_stock_x86_kernels(&mut self, on: bool) -> bool {
        use crate::arch::stock_x86::KernelMode;
        let ok = on && crate::arch::stock_x86::supported();
        // Fast mode already runs the stock kernels, so it stays on.
        if ok && self.cfg.kernels == KernelMode::Exact {
            self.cfg.kernels = KernelMode::Stock;
        } else if !on && self.cfg.kernels == KernelMode::Stock {
            self.cfg.kernels = KernelMode::Exact;
        }
        ok
    }

    /// **EXPERIMENTAL** fast mode (x86-64 with AVX2+FMA, or aarch64 with NEON; returns
    /// whether it is on): on x86 the stock x86 kernels, on aarch64 reassociated NEON FMA
    /// sums (inner products, pitch cross-correlation), plus on both FMA on the stride-1
    /// spreading rotation and blocked linear-recurrence scans for the IIR chains
    /// (transient analysis, analysis downsampler). Packets are valid Opus but match no libopus build and have no
    /// reference to be checked against; the mode may change or be removed.
    pub fn set_fast(&mut self, on: bool) -> bool {
        use crate::arch::stock_x86::KernelMode;
        let ok = on && crate::arch::stock_x86::fast_supported();
        if ok {
            self.cfg.kernels = KernelMode::Fast;
        } else if self.cfg.kernels == KernelMode::Fast {
            self.cfg.kernels = KernelMode::Exact;
        }
        ok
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
        let _kernels = crate::arch::stock_x86::ModeGuard::new(self.cfg.kernels);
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
                let e = frame_energy(pcm);
                let d = 0.999f32 * self.opus.peak_energy;
                self.opus.peak_energy = if d > e { d } else { e };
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
        let mut buf = vec![0.0f32; pcm.len()];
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
        let silk = self.opus.silk.get_or_insert_with(|| Box::new(crate::silk::enc::enc_api::SilkEncoder::new()));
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
        mut celt_in: Vec<f32>,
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
    fn celt_input(&self, buf: &[f32], n: usize) -> Vec<f32> {
        let cc = self.cfg.ch;
        let d = if self.cfg.application == Application::Audio { DELAY_COMP } else { 0 };
        let mut v = vec![0.0f32; n * cc];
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

    /// Appends `n` DC-rejected samples to the delay buffer (the part of
    /// `opus_encode_frame_native` that updates `st->delay_buffer`).
    fn push_delay(&mut self, buf: &[f32], n: usize) {
        let cc = self.cfg.ch;
        let mut pb = vec![0.0f32; (DELAY_COMP + n) * cc];
        pb[..DELAY_COMP * cc].copy_from_slice(&self.opus.delay_buf[(ENCODER_BUFFER - DELAY_COMP) * cc..]);
        pb[DELAY_COMP * cc..].copy_from_slice(buf);
        if ENCODER_BUFFER > n + DELAY_COMP {
            let keep = (ENCODER_BUFFER - n - DELAY_COMP) * cc;
            self.opus.delay_buf.copy_within(n * cc..n * cc + keep, 0);
            self.opus.delay_buf[keep..].copy_from_slice(&pb);
        } else {
            self.opus.delay_buf.copy_from_slice(&pb[(n + DELAY_COMP - ENCODER_BUFFER) * cc..]);
        }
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

    /// Frame encoder. CBR: `nbytes` payload bytes. VBR (`vbr_bitrate` set):
    /// `nbytes` is the cap; the size comes from `compute_vbr` and the reservoir.
    ///
    /// The body follows `celt_encode_with_ec` and runs in these phases (each starts with a
    /// `// ---- N. ... ----` header below); the order is the bitstream order and must not change:
    ///
    /// 1. Frame setup: geometry, channels, band range
    /// 2. Byte budget
    /// 3. Input conditioning: DC rejection, NaN guard, delay compensation, fades
    /// 4. Time-domain analysis, silence flag, range coder start
    /// 5. Prefilter (pitch search and comb filter)
    /// 6. Transient flag and forward MDCT
    /// 7. Inputs of the dynalloc analysis: second MDCT, temporal VBR, late transient patch
    /// 8. Dynalloc analysis
    /// 9. Coarse energy
    /// 10. TF resolution
    /// 11. Spreading decision
    /// 12. Dynalloc coding
    /// 13. Allocation trim
    /// 14. VBR: final size of the frame
    /// 15. Bit allocation
    /// 16. Fine energy, band quantisation, anti-collapse bit, leftover energy bits
    /// 17. State updates and output
    fn encode_core(
        &mut self,
        pcm: &[f32],
        nbytes: usize,
        width_q14: i32,
        vbr_bitrate: Option<i32>,
        hy: Option<HybridIn>,
        prepared: bool,
    ) -> Vec<u8> {
        // ---- 1. Frame setup: geometry, channels, band range ----
        let hybrid = hy.is_some();
        let prepared = prepared || hybrid;
        let (silk_signal_type, silk_offset) = self.celt.celt_silk;
        // hybrid: the range coder already holds the SILK frame, `pcm` is the
        // dc-rejected, delay-compensated, gain-faded input
        let mut hy_enc = hy.and_then(|h| h.enc);
        // `cc`: channels of the input (CELT `CC`), `ch`: channels coded in the
        // stream (CELT `C`); they differ when a stereo input is coded as mono.
        let cc = self.cfg.ch;
        let ch = self.opus.stream_ch;
        let an_info = self.celt.celt_ai;
        let n = pcm.len() / cc;
        let lm: usize = match n {
            120 => 0,
            240 => 1,
            480 => 2,
            960 => 3,
            _ => panic!("bad frame size"),
        };
        #[allow(non_snake_case)]
        let LM = lm;
        let end = self.opus.cur_bw.end_band();
        let start = if hybrid { 17usize } else { 0 };
        let (tell0, tell0_frac) = hy_enc.as_ref().map_or((1, 8), |e| (e.tell(), e.tell_frac() as i32));
        let nb_filled = if hybrid { (tell0 + 4) >> 3 } else { 0 };
        // ---- 2. Byte budget ----
        // Byte budget. VBR starts from the cap the Opus layer hands to CELT
        // (`nbytes`, at most 1275) and is cut down by the CVBR bound, by
        // silence, and finally by the VBR target.
        let constrained = !hybrid && self.cfg.rate_mode == RateMode::Cvbr;
        let (mut nb_compressed, storage, vbr_rate, effective_bytes, equiv_rate) = if let Some(bitrate) = vbr_bitrate {
            let vbr_rate = ((bitrate as i64 * 6 / (6 * 48000 / n as i64)) as i32) << 3;
            let nbc = nbytes as i32;
            let ov = (40 * ch as i32 + 20) * ((400 >> LM) - 50);
            let eq = ((nbc * 8 * 50) << (3 - LM)).min(i32::MAX) - ov;
            (nbc, nbytes, vbr_rate, vbr_rate >> 6, eq.min(bitrate - ov))
        } else {
            let ov = (40 * ch as i32 + 20) * ((400 >> LM) - 50);
            (nbytes as i32, nbytes, 0, nbytes as i32 - nb_filled, ((nbytes as i32 * 8 * 50) << (3 - LM)) - ov)
        };
        let mut nb_available_bytes = nb_compressed - nb_filled;
        let mut shrink_to: Option<usize> = None;
        if vbr_rate > 0 && constrained {
            let max_allowed = ((vbr_rate + vbr_rate - self.celt.vbr_reservoir) >> 6).max(2).min(nb_available_bytes);
            if max_allowed < nb_available_bytes {
                nb_compressed = nb_filled + max_allowed;
                nb_available_bytes = max_allowed;
                shrink_to = Some(max_allowed as usize);
            }
        }
        let mut total_bits = nb_compressed * 8;
        let mut effective_bytes = effective_bytes;
        let dbg = &self.cfg.dbg;
        dbg.one("frame", n as i32);
        // ---- 3. Input conditioning: DC rejection, NaN guard, delay compensation, fades ----
        let mut buf = vec![0.0f32; pcm.len()];
        if prepared {
            buf.copy_from_slice(pcm);
        } else {
            dc_reject(pcm, &mut buf, &mut self.opus.hp_mem, cc);
            // opus_encode_native (float API): filters out NaNs and ridiculous signals
            // by clearing the frame and the high-pass memory.
            if crate::arch::mathops::sumsq_not_below(&buf, 1e9f32) {
                buf.fill(0.0);
                self.opus.hp_mem = [0.0; 2];
            }
        }
        if !prepared && self.cfg.application == Application::Audio {
            // opus_encode_frame_native: the CELT frame is the input delayed by
            // `delay_compensation`; the delay buffer keeps the most recent samples.
            let mut pb = vec![0.0f32; (DELAY_COMP + n) * cc];
            pb[..DELAY_COMP * cc].copy_from_slice(&self.opus.delay_buf[(ENCODER_BUFFER - DELAY_COMP) * cc..]);
            pb[DELAY_COMP * cc..].copy_from_slice(&buf);
            if ENCODER_BUFFER > n + DELAY_COMP {
                let keep = (ENCODER_BUFFER - n - DELAY_COMP) * cc;
                self.opus.delay_buf.copy_within(n * cc..n * cc + keep, 0);
                self.opus.delay_buf[keep..].copy_from_slice(&pb);
            } else {
                self.opus.delay_buf.copy_from_slice(&pb[(n + DELAY_COMP - ENCODER_BUFFER) * cc..]);
            }
            buf.copy_from_slice(&pb[..n * cc]);
        }
        if !prepared {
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
        }
        // ---- 4. Time-domain analysis, silence flag, range coder start ----
        // Reduces the likelihood of energy instability on fricatives at low
        // bitrate in hybrid mode, while keeping real transients on vowels.
        let allow_weak = hybrid && effective_bytes < 15 && silk_signal_type != 2;
        let mut prep = self.celt.fe.prepare(&buf, self.cfg.complexity, self.cfg.lsb_depth, ch, allow_weak, dbg);
        // the silence flag only exists when the range coder is still empty
        let silence = prep.silence && tell0 == 1;
        let mut tf_estimate = prep.tf_estimate;
        let mut enc = hy_enc.take().unwrap_or_else(|| RangeEncoder::new(storage));
        if let Some(sz) = shrink_to {
            enc.shrink(sz);
        }
        if tell0 == 1 {
            enc.bit_logp(silence, 15); // silence flag
        }
        if silence {
            if vbr_rate > 0 {
                nb_compressed = nb_compressed.min(nb_filled + 2);
                effective_bytes = nb_compressed;
                total_bits = nb_compressed * 8;
                nb_available_bytes = 2;
                enc.shrink(nb_compressed as usize);
            }
            let t = total_bits - enc.tell();
            enc.add_nbits_total(t);
        }
        // ---- 5. Prefilter (pitch search and comb filter) ----
        // Prefilter: `tell` is 1 here unless silence moved it to the payload end.
        let pf_enabled = nb_available_bytes > 12 * ch as i32
            && !hybrid
            && !silence
            && enc.tell() + 16 <= total_bits
            && !self.opus.disable_pf;
        let tapset_decision = self.celt.tapset_decision as usize;
        let pf = self.celt.fe.run_prefilter(
            &mut prep,
            pf_enabled,
            self.cfg.complexity,
            nb_available_bytes,
            &mut self.celt.pf,
            tapset_decision,
            an_info.valid.then_some(an_info.max_pitch_ratio),
        );
        if !pf.pf_on {
            // C: `tell` is reset to the whole payload after a silence flag, so
            // no postfilter flag follows it (matters for the final `rng`).
            if !hybrid && !silence && enc.tell() + 16 <= total_bits {
                enc.bit_logp(false, 1);
            }
        } else {
            enc.bit_logp(true, 1);
            let pi = pf.pitch_index + 1;
            let octave = (32 - (pi as u32).leading_zeros()) as i32 - 5;
            enc.uint(octave as u32, 6);
            enc.bits((pi - (16 << octave)) as u32, (4 + octave) as u32);
            enc.bits(pf.qg as u32, 3);
            enc.icdf(tapset_decision, &[2, 1, 0], 2);
        }
        let pitch_change = (pf.gain1 > 0.4f32 || self.celt.pf.gain > 0.4f32)
            && (!an_info.valid || an_info.tonality as f64 > 0.3)
            && (pf.pitch_index as f64 > 1.26 * self.celt.pf.period as f64
                || (pf.pitch_index as f64) < 0.79 * self.celt.pf.period as f64);
        // ---- 6. Transient flag and forward MDCT ----
        let mut is_transient = prep.is_transient;
        let mut transient_got_disabled = false;
        if LM > 0 && enc.tell() + 3 <= total_bits {
            // short blocks iff transient
        } else {
            is_transient = false;
            transient_got_disabled = true;
        }
        let an = self.celt.fe.transform(&prep.inb, LM, is_transient, end, ch);
        dbg.f("freq", &an.freq);
        dbg.f("bandE", &an.band_e[..ch * NB_EBANDS]);
        dbg.f("bandLogE", &an.band_log_e[..ch * NB_EBANDS]);
        dbg.f("X", &an.x);
        let mut an = an;
        let mut band_log_e = an.band_log_e;
        let mut band_log_e2 = band_log_e;
        // ---- 7. Inputs of the dynalloc analysis: second MDCT, temporal VBR, late transient patch ----
        // Complexity >= 8: on transient frames the dynalloc analysis compares
        // against the energies of a second, long-block MDCT (`secondMdct`).
        if is_transient && self.cfg.complexity >= 8 {
            let long = self.celt.fe.transform(&prep.inb, LM, false, end, ch);
            band_log_e2 = long.band_log_e;
            for c in 0..ch {
                for i in 0..end {
                    band_log_e2[NB_EBANDS * c + i] = crate::arch::mathops::madd(
                        0.5f32,
                        LM as f32,
                        band_log_e2[NB_EBANDS * c + i],
                        crate::arch::stock_x86::arm_fma(),
                    );
                }
            }
        }
        // Temporal VBR (float build: the shifts are identities).
        let temporal_vbr = {
            let mut follow = -10.0f32;
            let mut frame_avg = 0.0f32;
            let offset = if is_transient { 0.5f32 * LM as f32 } else { 0.0 };
            for i in start..end {
                follow = max32(follow - 1.0f32, band_log_e[i] - offset);
                if ch == 2 {
                    follow = max32(follow, band_log_e[i + NB_EBANDS] - offset);
                }
                frame_avg += follow;
            }
            frame_avg /= (end - start) as f32;
            let tv = min32(3.0f32, max32(-1.5f32, frame_avg - self.celt.spec_avg));
            self.celt.spec_avg =
                crate::arch::mathops::madd(0.02f32, tv, self.celt.spec_avg, crate::arch::stock_x86::arm_fma());
            tv
        };
        // Last chance to catch a transient missed by the time-domain analysis.
        if LM > 0
            && enc.tell() + 3 <= total_bits
            && !is_transient
            && self.cfg.complexity >= 5
            && !hybrid
            && patch_transient_decision(&band_log_e, &self.celt.old_band_e, start, end, ch)
        {
            is_transient = true;
            an = self.celt.fe.transform(&prep.inb, LM, true, end, ch);
            band_log_e = an.band_log_e;
            for c in 0..ch {
                for i in 0..end {
                    band_log_e2[NB_EBANDS * c + i] = crate::arch::mathops::madd(
                        0.5f32,
                        LM as f32,
                        band_log_e2[NB_EBANDS * c + i],
                        crate::arch::stock_x86::arm_fma(),
                    );
                }
            }
            tf_estimate = 0.2f32;
        }
        if LM > 0 && enc.tell() + 3 <= total_bits {
            enc.bit_logp(is_transient, 3);
        }
        // ---- 8. Dynalloc analysis ----
        let d = dynalloc_analysis(
            ch,
            &band_log_e,
            &band_log_e2,
            &self.celt.old_band_e,
            LM,
            effective_bytes,
            is_transient,
            prep.tone_freq,
            prep.toneishness,
            if vbr_rate > 0 { Some(constrained) } else { None },
            self.cfg.lsb_depth,
            an_info.valid.then_some(&an_info.leak_boost),
            start,
            end,
        );
        dbg.i("offsets", &d.offsets);
        dbg.i("importance", &d.importance);
        dbg.i("spread_weight", &d.spread_weight);
        dbg.f("maxDepth", &[d.max_depth]);
        dbg.one("tot_boost", d.tot_boost);
        let mut tf_res = [0i32; NB_EBANDS];
        let mut tf_select = 0;
        // CC==2 && C==1: the downmix lives in channel 0
        let tf_chan = if cc == 2 && ch == 1 { 0 } else { prep.tf_chan };
        let enable_tf =
            effective_bytes >= 15 * ch as i32 && !hybrid && self.cfg.complexity >= 2 && prep.toneishness < 0.98f32;
        if enable_tf {
            let lambda = 80.max(20480 / effective_bytes + 2);
            tf_select = tf_analysis(
                end,
                is_transient,
                &mut tf_res,
                lambda,
                &an.x[tf_chan * n..(tf_chan + 1) * n],
                LM,
                tf_estimate,
                &d.importance,
            );
        } else if hybrid && prep.weak_transient {
            // weak transients: long window plus TF resolution, which is imperfect
            // enough not to collapse the energy at low bitrate
            for v in tf_res.iter_mut().take(end) {
                *v = 1;
            }
        } else if hybrid && effective_bytes < 15 && silk_signal_type != 2 {
            // low-bitrate hybrid: 5 ms rather than 2.5 ms temporal resolution
            for v in tf_res.iter_mut().take(end) {
                *v = 0;
            }
            tf_select = is_transient as i32;
        } else {
            for v in tf_res.iter_mut() {
                *v = is_transient as i32;
            }
        }
        for c in 0..ch {
            for i in start..end {
                let k = i + c * NB_EBANDS;
                if (band_log_e[k] - self.celt.old_band_e[k]).abs() < 2.0f32 {
                    band_log_e[k] = crate::arch::mathops::madd(
                        -0.25f32,
                        self.celt.energy_error[k],
                        band_log_e[k],
                        crate::arch::stock_x86::arm_fma(),
                    );
                }
            }
        }
        // ---- 9. Coarse energy ----
        // quant_coarse_energy (optionally two-pass for complexity >= 4)
        let mut error = [0.0f32; 2 * NB_EBANDS];
        {
            let mut two_pass = self.cfg.complexity >= 4;
            let mut intra = self.opus.force_intra
                || (!two_pass
                    && self.celt.delayed_intra > (2 * ch * (end - start)) as f32
                    && nb_available_bytes > (end - start) as i32 * ch as i32);
            let new_distortion = loss_distortion(&band_log_e, &self.celt.old_band_e, start, end, ch);
            if enc.tell() + 3 > total_bits {
                two_pass = false;
                intra = false;
            }
            let mut max_decay = 16.0f32;
            if end - start > 10 {
                let m = 0.125f32 * nb_available_bytes as f32;
                max_decay = if max_decay < m { max_decay } else { m };
            }
            let start_state = enc.clone();
            let mut old_intra = self.celt.old_band_e;
            let mut error_intra = [0.0f32; 2 * NB_EBANDS];
            let mut badness1 = 0;
            if two_pass || intra {
                badness1 = quant_coarse_energy_impl(
                    ch,
                    start,
                    end,
                    &band_log_e,
                    &mut old_intra,
                    total_bits,
                    &mut error_intra,
                    &mut enc,
                    LM,
                    true,
                    max_decay,
                );
            }
            if !intra {
                let intra_state = enc.clone();
                let tell_intra = enc.tell_frac();
                enc = start_state;
                let badness2 = quant_coarse_energy_impl(
                    ch,
                    start,
                    end,
                    &band_log_e,
                    &mut self.celt.old_band_e,
                    total_bits,
                    &mut error,
                    &mut enc,
                    LM,
                    false,
                    max_decay,
                );
                // loss_rate is 0, so intra_bias is 0.
                if two_pass
                    && (badness1 < badness2 || (badness1 == badness2 && enc.tell_frac() as i32 > tell_intra as i32))
                {
                    enc = intra_state;
                    self.celt.old_band_e = old_intra;
                    error = error_intra;
                    intra = true;
                }
            } else {
                self.celt.old_band_e = old_intra;
                error = error_intra;
            }
            if intra {
                self.celt.delayed_intra = new_distortion;
            } else {
                self.celt.delayed_intra = crate::arch::mathops::madd(
                    PRED_COEF[LM] * PRED_COEF[LM],
                    self.celt.delayed_intra,
                    new_distortion,
                    crate::arch::stock_x86::arm_fma(),
                );
            }
        }
        dbg.f("oldBandE", &self.celt.old_band_e[..ch * NB_EBANDS]);
        dbg.f("error", &error[..ch * NB_EBANDS]);
        // ---- 10. TF resolution ----
        // tf_encode
        {
            let mut budget = (enc.storage() * 8) as i32;
            let mut tell = enc.tell();
            let mut logp = if is_transient { 2 } else { 4 };
            let tf_select_rsv = LM > 0 && tell + logp < budget;
            budget -= tf_select_rsv as i32;
            let (mut curr, mut tf_changed) = (0i32, 0usize);
            for i in start..end {
                if tell + logp <= budget {
                    enc.bit_logp((tf_res[i] ^ curr) != 0, logp as u32);
                    tell = enc.tell();
                    curr = tf_res[i];
                    tf_changed |= curr as usize;
                } else {
                    tf_res[i] = curr;
                }
                logp = if is_transient { 4 } else { 5 };
            }
            let t = &TF_SELECT_TABLE[LM];
            let it = is_transient as usize;
            let mut sel = tf_select;
            if tf_select_rsv && t[4 * it + tf_changed] != t[4 * it + 2 + tf_changed] {
                enc.bit_logp(sel != 0, 1);
            } else {
                sel = 0;
            }
            for v in tf_res.iter_mut().take(end).skip(start) {
                *v = t[4 * it + 2 * sel as usize + *v as usize] as i32;
            }
        }
        dbg.i("tf_res", &tf_res);
        dbg.one("tf_select", tf_select);
        // ---- 11. Spreading decision ----
        // Spread decision: complexity 0 -> SPREAD_NONE.
        if enc.tell() + 4 <= total_bits {
            self.celt.spread_decision = if hybrid {
                if self.cfg.complexity == 0 {
                    0
                } else if is_transient {
                    2
                } else {
                    3
                }
            } else if is_transient || self.cfg.complexity < 3 || nb_available_bytes < 10 * ch as i32 {
                if self.cfg.complexity == 0 {
                    0
                } else {
                    2
                }
            } else {
                spreading_decision(
                    ch,
                    &an.x,
                    &mut self.celt.tonal_average,
                    self.celt.spread_decision,
                    &mut self.celt.hf_average,
                    &mut self.celt.tapset_decision,
                    pf.pf_on && !is_transient,
                    end,
                    LM,
                    &d.spread_weight,
                )
            };
            enc.icdf(self.celt.spread_decision as usize, &SPREAD_ICDF, 5);
        } else {
            self.celt.spread_decision = 2;
        }
        dbg.one("spread", self.celt.spread_decision);
        let mut cap = [0i32; NB_EBANDS];
        crate::celt::rate::init_caps(&mut cap, LM, ch);
        dbg.i("cap", &cap);
        // ---- 12. Dynalloc coding ----
        // Dynalloc coding
        let mut offsets = d.offsets;
        let mut dynalloc_logp = 6i32;
        let total_bits_f = total_bits << 3;
        let mut total_boost = 0i32;
        let mut tell = enc.tell_frac() as i32;
        for i in start..end {
            let width = (ch as i32 * (EBANDS[i + 1] - EBANDS[i]) as i32) << LM;
            let quanta = (width << 3).min((6 << 3).max(width));
            let mut loop_logp = dynalloc_logp;
            let mut boost = 0i32;
            let mut j = 0i32;
            while tell + (loop_logp << 3) < total_bits_f - total_boost && boost < cap[i] {
                let flag = j < offsets[i];
                enc.bit_logp(flag, loop_logp as u32);
                tell = enc.tell_frac() as i32;
                if !flag {
                    break;
                }
                boost += quanta;
                total_boost += quanta;
                loop_logp = 1;
                j += 1;
            }
            if j > 0 {
                dynalloc_logp = (dynalloc_logp - 1).max(2);
            }
            offsets[i] = boost;
        }
        dbg.i("offsets_final", &offsets);
        let mut dual_stereo = false;
        if ch == 2 {
            const THRESH: [f32; 21] =
                [1., 2., 3., 4., 5., 6., 7., 8., 16., 24., 36., 44., 50., 56., 62., 67., 72., 79., 88., 106., 134.];
            const HYST: [f32; 21] =
                [1., 1., 1., 1., 1., 1., 1., 2., 2., 2., 2., 2., 2., 2., 3., 3., 4., 5., 6., 8., 8.];
            // Always use MS for 2.5 ms frames until we can do a better analysis.
            if LM != 0 {
                dual_stereo = stereo_analysis(&an.x, LM, n);
            }
            self.celt.intensity = hysteresis_decision((equiv_rate / 1000) as f32, &THRESH, &HYST, self.celt.intensity);
            self.celt.intensity = self.celt.intensity.max(start as i32).min(end as i32);
        }
        // ---- 13. Allocation trim ----
        // Allocation trim
        let mut alloc_trim = 5i32;
        if tell + (6 << 3) <= total_bits_f - total_boost && start > 0 {
            self.celt.stereo_saving = 0.0;
            enc.icdf(alloc_trim as usize, &TRIM_ICDF, 7);
            tell = enc.tell_frac() as i32;
        } else if tell + (6 << 3) <= total_bits_f - total_boost {
            alloc_trim = alloc_trim_analysis(
                ch,
                &an.x,
                &band_log_e,
                end,
                LM,
                n,
                &mut self.celt.stereo_saving,
                tf_estimate,
                self.celt.intensity,
                equiv_rate,
                an_info.valid.then_some(an_info.tonality_slope),
            );
            enc.icdf(alloc_trim as usize, &TRIM_ICDF, 7);
            tell = enc.tell_frac() as i32;
            dbg.one("alloc_trim", alloc_trim);
            dbg.one("tell_after_trim", tell);
        }
        // ---- 14. VBR: final size of the frame ----
        // Variable bitrate: pick the final size of this frame.
        if vbr_rate > 0 {
            let mut min_allowed = ((tell + total_boost + (1 << 6) - 1) >> 6) + 2;
            if hybrid {
                // 37 bits must stay free to signal a redundancy frame
                min_allowed = min_allowed.max((tell0_frac + (37 << 3) + total_boost + (1 << 6) - 1) >> 6);
            }
            let lm_diff = 3 - LM as i32;
            nb_compressed = nb_compressed.min(1275 >> (3 - LM));
            let mut base_target = if hybrid {
                (vbr_rate - ((9 * ch as i32 + 4) << 3)).max(0)
            } else {
                vbr_rate - ((40 * ch as i32 + 20) << 3)
            };
            if constrained {
                base_target += self.celt.vbr_offset >> lm_diff;
            }
            let mut target = if hybrid {
                // tonal frames (small offset) need more bits than noisy ones
                let mut t = base_target;
                if silk_offset < 100 {
                    t += (12 << 3) >> (3 - LM);
                }
                if silk_offset > 100 {
                    t -= (18 << 3) >> (3 - LM);
                }
                // boost transients and vowels with significant temporal spikes
                t += ((tf_estimate - 0.25f32) * (50 << 3) as f32) as i32;
                // a strong transient needs enough bits for the first two bands
                if tf_estimate > 0.7f32 {
                    t = t.max(50 << 3);
                }
                t
            } else {
                compute_vbr(
                    base_target,
                    LM,
                    equiv_rate,
                    self.celt.last_coded_bands,
                    ch,
                    self.celt.intensity,
                    constrained,
                    self.celt.stereo_saving,
                    d.tot_boost,
                    tf_estimate,
                    pitch_change,
                    d.max_depth,
                    temporal_vbr,
                    an_info.valid.then_some((an_info.activity, an_info.tonality)),
                    dbg,
                )
            };
            dbg.one("vbr_target_pre", target);
            dbg.one("vbr_base", base_target);
            dbg.one("vbr_tell", tell);
            dbg.one("vbr_minallowed", min_allowed);
            // The current offset is removed from the target and the space used
            // so far is added.
            target += tell;
            let mut nb_avail = (target + (1 << 5)) >> 6;
            nb_avail = nb_avail.max(min_allowed).min(nb_compressed);
            let mut delta = target - vbr_rate;
            target = nb_avail << 6;
            if silence {
                nb_avail = 2;
                target = (2 * 8) << 3;
                delta = 0;
            }
            let alpha = if self.celt.vbr_count < 970 {
                self.celt.vbr_count += 1;
                1.0f32 / (self.celt.vbr_count + 20) as f32
            } else {
                0.001f32
            };
            if constrained {
                self.celt.vbr_reservoir += target - vbr_rate;
                self.celt.vbr_drift +=
                    (alpha * ((delta * (1 << lm_diff)) - self.celt.vbr_offset - self.celt.vbr_drift) as f32) as i32;
                self.celt.vbr_offset = -self.celt.vbr_drift;
                if self.celt.vbr_reservoir < 0 {
                    // Under the minimum: increase the rate, unless coding silence.
                    let adjust = (-self.celt.vbr_reservoir) / (8 << 3);
                    nb_avail += if silence { 0 } else { adjust };
                    self.celt.vbr_reservoir = 0;
                }
            }
            nb_compressed = nb_compressed.min(nb_avail);
            enc.shrink(nb_compressed as usize);
        }
        let nbytes = nb_compressed as usize;
        // ---- 15. Bit allocation ----
        // Bit allocation
        let mut bits = ((nbytes as i32) << 3 << 3) - enc.tell_frac() as i32 - 1;
        let anti_collapse_rsv = if is_transient && LM >= 2 && bits >= ((LM as i32 + 2) << 3) { 1 << 3 } else { 0 };
        bits -= anti_collapse_rsv;
        let mut ea = EncAlloc {
            enc: &mut enc,
            prev: self.celt.last_coded_bands as i32,
            signal_bandwidth: if an_info.valid {
                let c = ch as i32;
                let min_bw = if equiv_rate < 32000 * c {
                    13
                } else if equiv_rate < 48000 * c {
                    16
                } else if equiv_rate < 60000 * c {
                    18
                } else if equiv_rate < 80000 * c {
                    19
                } else {
                    20
                };
                an_info.bandwidth.max(min_bw)
            } else {
                end as i32 - 1
            },
            intensity: self.celt.intensity,
            dual_stereo,
        };
        let alloc =
            crate::celt::rate::compute_allocation(start, end, &offsets, &cap, alloc_trim, bits, ch, LM, &mut ea);
        self.celt.intensity = alloc.intensity;
        let dual_stereo = alloc.dual_stereo;
        dbg.i("pulses", &alloc.pulses);
        dbg.i("fine_quant", &alloc.fine_quant);
        dbg.i("fine_priority", &alloc.fine_priority);
        dbg.one("balance", alloc.balance);
        dbg.one("codedBands", alloc.coded_bands as i32);
        dbg.one("bits", bits);
        if self.celt.last_coded_bands != 0 {
            let lcb = self.celt.last_coded_bands;
            self.celt.last_coded_bands = (lcb + 1).min((lcb.max(1) - 1).max(alloc.coded_bands));
        } else {
            self.celt.last_coded_bands = alloc.coded_bands;
        }
        // ---- 16. Fine energy, band quantisation, anti-collapse bit, leftover energy bits ----
        quant_fine_energy(ch, start, end, &mut self.celt.old_band_e, &mut error, &alloc.fine_quant, &mut enc);
        let mut x = an.x;
        crate::celt::enc_bands::quant_all_bands(
            ch,
            start,
            end,
            &mut x,
            &an.band_e,
            &alloc.pulses,
            is_transient,
            self.celt.spread_decision as usize,
            dual_stereo,
            self.celt.intensity,
            &tf_res,
            (nbytes as i32) * (8 << 3) - anti_collapse_rsv,
            alloc.balance,
            &mut enc,
            LM as i32,
            alloc.coded_bands,
            self.cfg.complexity,
            &mut self.celt.rng,
        );
        if anti_collapse_rsv > 0 {
            enc.bits((self.celt.consec_transient < 2) as u32, 1);
        }
        let bits_left = (nbytes * 8) as i32 - enc.tell();
        quant_energy_finalise(
            ch,
            start,
            end,
            &mut self.celt.old_band_e,
            &mut error,
            &alloc.fine_quant,
            &alloc.fine_priority,
            bits_left,
            &mut enc,
        );
        // ---- 17. State updates and output ----
        // C clears the whole array (OPUS_CLEAR after quant_fine_energy), so bands
        // at or above `end` carry no stale error into a later wider frame.
        self.celt.energy_error = [0.0; 2 * NB_EBANDS];
        for c in 0..ch {
            for i in start..end {
                let e = error[i + c * NB_EBANDS];
                self.celt.energy_error[i + c * NB_EBANDS] = max32(-0.5f32, min32(0.5f32, e));
            }
        }
        if silence {
            self.celt.old_band_e = [-28.0; 2 * NB_EBANDS];
        }
        self.celt.pf.period = pf.pitch_index;
        self.celt.pf.gain = pf.gain1;
        self.celt.pf.tapset = tapset_decision;
        // State updates (non-transient frame).
        if !is_transient {
            self.celt.old_log_e2 = self.celt.old_log_e;
            self.celt.old_log_e = self.celt.old_band_e;
        } else {
            for i in 0..2 * NB_EBANDS {
                self.celt.old_log_e[i] = min32(self.celt.old_log_e[i], self.celt.old_band_e[i]);
            }
        }
        if cc == 2 && ch == 1 {
            self.celt.old_band_e.copy_within(0..NB_EBANDS, NB_EBANDS);
        }
        // In case `start` or `end` change between frames: bands outside restart from silence.
        for c in 0..cc {
            for i in 0..start {
                self.celt.old_band_e[c * NB_EBANDS + i] = 0.0;
                self.celt.old_log_e[c * NB_EBANDS + i] = -28.0;
                self.celt.old_log_e2[c * NB_EBANDS + i] = -28.0;
            }
            for i in end..NB_EBANDS {
                self.celt.old_band_e[c * NB_EBANDS + i] = 0.0;
                self.celt.old_log_e[c * NB_EBANDS + i] = -28.0;
                self.celt.old_log_e2[c * NB_EBANDS + i] = -28.0;
            }
        }
        if is_transient || transient_got_disabled {
            self.celt.consec_transient += 1;
        } else {
            self.celt.consec_transient = 0;
        }
        self.celt.rng = enc.rng();
        enc.done();
        self.opus.last_tell = enc.tell();
        enc.bytes()[..nbytes].to_vec()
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

/// Hybrid input of `encode_core`: the range coder holds the SILK frame already.
struct HybridIn {
    /// `None`: a fresh range coder (CELT prefill frame of a hybrid stream)
    enc: Option<RangeEncoder>,
}

/// `gain_fade` of the Opus layer (float build, 48 kHz): crossfades the gain
/// `g1` -> `g2` over the CELT overlap, then holds `g2`.
fn gain_fade(buf: &mut [f32], g1: f32, g2: f32, channels: usize) {
    let frame = buf.len() / channels;
    for i in 0..frame {
        let g = if i < OVERLAP {
            let w = WINDOW[i];
            let w = w * w;
            // MAC16_16(MULT16_16(w, g2), 1 - w, g1): fused in stock arm64 mode
            crate::arch::mathops::madd(w, g2, (1.0f32 - w) * g1, crate::arch::stock_x86::arm_fma())
        } else {
            g2
        };
        for c in 0..channels {
            buf[i * channels + c] *= g;
        }
    }
}

/// `hysteresis_decision` (float build).
fn hysteresis_decision(val: f32, thresholds: &[f32], hysteresis: &[f32], prev: i32) -> i32 {
    let n = thresholds.len() as i32;
    let mut i = 0i32;
    while i < n {
        if val < thresholds[i as usize] {
            break;
        }
        i += 1;
    }
    if i > prev && val < thresholds[prev as usize] + hysteresis[prev as usize] {
        i = prev;
    }
    if i < prev && val > thresholds[prev as usize - 1] - hysteresis[prev as usize - 1] {
        i = prev;
    }
    i
}

/// `stereo_analysis` (float build): true selects L/R ("dual stereo").
fn stereo_analysis(x: &[f32], lm: usize, n0: usize) -> bool {
    const EPSILON: f32 = 1e-15f32;
    let (mut sum_lr, mut sum_ms) = (EPSILON, EPSILON);
    for i in 0..13 {
        for j in (EBANDS[i] as usize) << lm..(EBANDS[i + 1] as usize) << lm {
            let l = x[j];
            let r = x[n0 + j];
            let m = l + r;
            let s = l - r;
            sum_lr += l.abs() + r.abs();
            sum_ms += m.abs() + s.abs();
        }
    }
    sum_ms *= 0.707107f32;
    let mut thetas = 13;
    // We don't need thetas for lower bands with LM<=1.
    if lm <= 1 {
        thetas -= 8;
    }
    let e13 = (EBANDS[13] as i32) << (lm + 1);
    (e13 + thetas) as f32 * sum_ms > e13 as f32 * sum_lr
}

/// `alloc_trim_analysis` (float build), no analysis info, no surround.
#[allow(clippy::too_many_arguments)]
fn alloc_trim_analysis(
    c: usize,
    x: &[f32],
    band_log_e: &[f32],
    end: usize,
    lm: usize,
    n0: usize,
    stereo_saving: &mut f32,
    tf_estimate: f32,
    intensity: i32,
    equiv_rate: i32,
    tonality_slope: Option<f32>,
) -> i32 {
    let mut trim = 5.0f32;
    if equiv_rate < 64000 {
        trim = 4.0f32;
    } else if equiv_rate < 80000 {
        let frac = (equiv_rate - 64000) >> 10;
        trim = crate::arch::mathops::madd(1.0f32 / 16.0f32, frac as f32, 4.0f32, crate::arch::stock_x86::arm_fma());
    }
    if c == 2 {
        let band = |i: usize| {
            let lo = (EBANDS[i] as usize) << lm;
            let hi = (EBANDS[i + 1] as usize) << lm;
            crate::arch::mathops::celt_inner_prod(&x[lo..hi], &x[n0 + lo..n0 + hi])
        };
        let mut sum = 0.0f32;
        for i in 0..8 {
            sum += band(i);
        }
        sum *= 0.125f32;
        sum = min32(1.0f32, sum.abs());
        let mut min_xc = sum;
        for i in 8..intensity.max(8) as usize {
            min_xc = min32(min_xc, band(i).abs());
        }
        min_xc = min32(1.0f32, min_xc.abs());
        let fma = crate::arch::stock_x86::arm_fma();
        let log_xc = celt_log2(crate::arch::mathops::madd(-sum, sum, 1.001f32, fma));
        let log_xc2 = max32(0.5f32 * log_xc, celt_log2(crate::arch::mathops::madd(-min_xc, min_xc, 1.001f32, fma)));
        trim += max32(-4.0f32, 0.75f32 * log_xc);
        *stereo_saving = min32(*stereo_saving + 0.25f32, -(0.5f32 * log_xc2));
    }
    let mut diff = 0.0f32;
    // stock arm64: clang vectorizes each channel's loop 8 wide with the sum unfused, the scalar
    // remainder fused
    let fma = crate::arch::stock_x86::arm_fma();
    let nb = end - 1;
    let fused_from = if !fma {
        nb
    } else if nb >= 8 {
        nb & !7
    } else {
        0
    };
    for ch in 0..c {
        for i in 0..fused_from {
            let (v, k) = (band_log_e[i + ch * NB_EBANDS], (2 + 2 * i as i32 - end as i32) as f32);
            diff += v * k;
        }
        for i in fused_from..nb {
            let (v, k) = (band_log_e[i + ch * NB_EBANDS], (2 + 2 * i as i32 - end as i32) as f32);
            diff = v.mul_add(k, diff);
        }
    }
    diff /= (c * (end - 1)) as f32;
    let t = (diff + 1.0f32) / 6.0f32;
    let t = if t < 2.0 { t } else { 2.0 };
    let t = if t > -2.0 { t } else { -2.0 };
    trim -= t;
    trim -= 0.0f32; // surround_trim
    trim -= 2.0f32 * tf_estimate;
    if let Some(sl) = tonality_slope {
        let v = 2.0f32 * (sl + 0.05f32);
        trim -= max32(-2.0f32, min32(2.0f32, v));
    }
    let idx = floor_i32(0.5f32 + trim);
    idx.clamp(0, 10)
}

/// Encoder side of the allocation symbols (`encode=1` branches of rate.c).
pub struct EncAlloc<'a> {
    pub enc: &'a mut RangeEncoder,
    pub prev: i32,
    pub signal_bandwidth: i32,
    pub intensity: i32,
    pub dual_stereo: bool,
}

impl crate::celt::rate::AllocIo for EncAlloc<'_> {
    fn skip(&mut self, j: usize, coded_bands: usize, start: usize, band_bits: i32, band_width: i32, lm: i32) -> bool {
        let depth_threshold = if coded_bands > 17 {
            if (j as i32) < self.prev {
                7
            } else {
                9
            }
        } else {
            0
        };
        if coded_bands <= start + 2
            || (band_bits > ((depth_threshold * band_width) << lm << 3) >> 4 && j as i32 <= self.signal_bandwidth)
        {
            self.enc.bit_logp(true, 1);
            true
        } else {
            self.enc.bit_logp(false, 1);
            false
        }
    }
    fn intensity(&mut self, intensity: &mut i32, coded_bands: usize, start: usize) {
        *intensity = (*intensity).min(coded_bands as i32);
        self.enc.uint((*intensity - start as i32) as u32, (coded_bands + 1 - start) as u32);
    }
    fn dual_stereo(&mut self, dual_stereo: &mut bool) {
        self.enc.bit_logp(*dual_stereo, 1);
    }
    fn intensity_in(&self) -> i32 {
        self.intensity
    }
    fn dual_stereo_in(&self) -> bool {
        self.dual_stereo
    }
}

/// `quant_fine_energy` (float build), mono, `prev_quant == NULL`.
/// `quant_fine_energy` (float build), `prev_quant == NULL`, `c` channels.
pub fn quant_fine_energy(
    c: usize,
    start: usize,
    end: usize,
    old: &mut [f32],
    error: &mut [f32],
    extra_quant: &[i32],
    enc: &mut RangeEncoder,
) {
    for i in start..end {
        let eq = extra_quant[i];
        if eq <= 0 {
            continue;
        }
        let extra = 1i32 << eq;
        if enc.tell() + c as i32 * eq > (enc.storage() * 8) as i32 {
            continue;
        }
        for ch in 0..c {
            let k = i + ch * NB_EBANDS;
            let mut q2 = floor_i32((error[k] * 1.0f32 + 0.5f32) * extra as f32);
            if q2 > extra - 1 {
                q2 = extra - 1;
            }
            if q2 < 0 {
                q2 = 0;
            }
            enc.bits(q2 as u32, eq as u32);
            let offset = fine_offset(q2, eq);
            old[k] += offset;
            error[k] -= offset;
        }
    }
}

/// `quant_energy_finalise` (float build), `c` channels.
#[allow(clippy::too_many_arguments)]
pub fn quant_energy_finalise(
    c: usize,
    start: usize,
    end: usize,
    old: &mut [f32],
    error: &mut [f32],
    fine_quant: &[i32],
    fine_priority: &[i32],
    mut bits_left: i32,
    enc: &mut RangeEncoder,
) {
    for prio in 0..2 {
        let mut i = start;
        while i < end && bits_left >= c as i32 {
            if fine_quant[i] >= 8 || fine_priority[i] != prio {
                i += 1;
                continue;
            }
            for ch in 0..c {
                let k = i + ch * NB_EBANDS;
                let q2 = if error[k] < 0.0 { 0 } else { 1 };
                enc.bits(q2 as u32, 1);
                let offset = finalise_offset(q2, fine_quant[i]);
                old[k] += offset;
                error[k] -= offset;
                bits_left -= 1;
            }
            i += 1;
        }
    }
}

/// `compute_vbr` (float build, no analysis info, no surround mask, no LFE).
#[allow(clippy::too_many_arguments)]
fn compute_vbr(
    base_target: i32,
    lm: usize,
    bitrate: i32,
    last_coded_bands: usize,
    c: usize,
    intensity: i32,
    constrained: bool,
    stereo_saving: f32,
    tot_boost: i32,
    tf_estimate: f32,
    pitch_change: bool,
    max_depth: f32,
    temporal_vbr: f32,
    analysis: Option<(f32, f32)>,
    dbg: &Dbg,
) -> i32 {
    dbg.f("vbr_tvbr", &[temporal_vbr]);
    dbg.f("vbr_tf", &[tf_estimate]);
    dbg.one("vbr_bitrate", bitrate);
    dbg.one("vbr_tot_boost", tot_boost);
    let coded_bands = if last_coded_bands != 0 { last_coded_bands } else { NB_EBANDS };
    let mut coded_bins = (EBANDS[coded_bands] as i32) << lm;
    if c == 2 {
        coded_bins += (EBANDS[(intensity as usize).min(coded_bands)] as i32) << lm;
    }
    let mut target = base_target;
    if let Some((activity, _)) = analysis {
        if activity < 0.4f32 {
            target -= (((coded_bins << 3) as f32) * (0.4f32 - activity)) as i32;
        }
    }
    if c == 2 {
        let csb = (intensity as usize).min(coded_bands);
        let dof = ((EBANDS[csb] as i32) << lm) - csb as i32;
        // Maximum fraction of the bits we can save if the signal is mono.
        let max_frac = (0.8f32 * dof as f32) / coded_bins as f32;
        let saving = min32(stereo_saving, 1.0f32);
        let a = max_frac * target as f32;
        let b = (saving - 0.1f32) * ((dof << 3) as f32);
        target -= (if a < b { a } else { b }) as i32;
    }
    // Boost according to dynalloc (minus the average), then the transient boost.
    target += tot_boost - (19 << lm);
    target += ((tf_estimate - 0.044f32) * target as f32) as i32;
    if let Some((_, tonality)) = analysis {
        // Tonality boost (compensating for the average).
        let tonal = max32(0.0f32, tonality - 0.15f32) - 0.12f32;
        let mut tonal_target = target + ((((coded_bins << 3) as f32) * 1.2f32) * tonal) as i32;
        if pitch_change {
            tonal_target += (((coded_bins << 3) as f32) * 0.8f32) as i32;
        }
        target = tonal_target;
    }
    {
        let bins = (EBANDS[NB_EBANDS - 2] as i32) << lm;
        let mut floor_depth = (((c as i32 * bins) << 3) as f32 * max_depth) as i32;
        floor_depth = floor_depth.max(target >> 2);
        target = target.min(floor_depth);
    }
    if constrained {
        target = base_target + (0.67f32 * (target - base_target) as f32) as i32;
    }
    if tf_estimate < 0.2f32 {
        let amount = 0.0000031f32 * (0.max(32000.min(96000 - bitrate))) as f32;
        let tvbr_factor = temporal_vbr * amount;
        target += (tvbr_factor * target as f32) as i32;
    }
    dbg.one("vbr_pre_double", target);
    target.min(2 * base_target)
}

/// `patch_transient_decision`.
fn patch_transient_decision(new_e: &[f32], old_e: &[f32], start: usize, end: usize, c: usize) -> bool {
    let mut spread_old = [0.0f32; 26];
    if c == 1 {
        spread_old[start] = old_e[start];
        for i in start + 1..end {
            spread_old[i] = max32(spread_old[i - 1] - 1.0f32, old_e[i]);
        }
    } else {
        spread_old[start] = max32(old_e[start], old_e[start + NB_EBANDS]);
        for i in start + 1..end {
            spread_old[i] = max32(spread_old[i - 1] - 1.0f32, max32(old_e[i], old_e[i + NB_EBANDS]));
        }
    }
    for i in (start..end - 1).rev() {
        spread_old[i] = max32(spread_old[i], spread_old[i + 1] - 1.0f32);
    }
    let mut mean_diff = 0.0f32;
    for ch in 0..c {
        for i in start.max(2)..end - 1 {
            let x1 = max32(0.0, new_e[i + ch * NB_EBANDS]);
            let x2 = max32(0.0, spread_old[i]);
            mean_diff += max32(0.0, x1 - x2);
        }
    }
    mean_diff /= (c * (end - 1 - start.max(2))) as f32;
    mean_diff > 1.0f32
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
