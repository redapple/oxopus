//! Byte-level entry points for `tools/silk_unit.sh`, which runs each SILK
//! encoder function here and in plain-C libopus (`tools/silk_unit.c`) on the
//! same input and compares the outputs. Not part of the API.
#![doc(hidden)]

fn i16s(b: &[u8]) -> Vec<i16> {
    b.as_chunks::<2>().0.iter().map(|c| i16::from_le_bytes(*c)).collect()
}

/// Runs function `name` on `input`; see `tools/silk_unit.c` for the formats.
pub fn run(name: &str, args: &[String], input: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    match name {
        "resample" => {
            let hz: i32 = args.first().and_then(|a| a.parse().ok()).ok_or("resample OUT_HZ")?;
            let x = i16s(input);
            let mut r = super::resample::DownResampler::new(hz);
            let mut o = vec![0i16; 480];
            for blk in x.as_chunks::<480>().0 {
                let m = 480 * hz as usize / 48000;
                r.process(&mut o[..m], blk);
                out.extend(o[..m].iter().flat_map(|v| v.to_le_bytes()));
            }
        }
        "stereo" => {
            let a: Vec<i32> = args.iter().map(|a| a.parse().unwrap_or(0)).collect();
            if a.len() < 5 {
                return Err("stereo FS_KHZ MS RATE ACT TOMONO".into());
            }
            let (fs, ms, rate, act, tomono) = (a[0], a[1], a[2], a[3], a[4] != 0);
            let fl = (fs * ms) as usize;
            let mut s = super::stereo::StereoEncState::default();
            s.mid_side_amp_q0[1] = 1;
            s.mid_side_amp_q0[3] = 1;
            s.smth_width_q14 = 1 << 14;
            let x = i16s(input);
            let ns = x.len() / 2;
            let (mut b1, mut b2) = (vec![0i16; fl + 2], vec![0i16; fl + 2]);
            let (mut p, mut fr) = (0, 0);
            while p + fl <= ns {
                for i in 0..fl {
                    b1[2 + i] = x[2 * (p + i)];
                    b2[2 + i] = x[2 * (p + i) + 1];
                }
                b1[0] = 77;
                b1[1] = 77;
                b2[0] = -33;
                b2[1] = -33;
                // C passes x1 + 2 and works on x1[-2..]: here b1 is that whole range
                let r = super::stereo::lr_to_ms(&mut s, &mut b1, &mut b2, 0, rate, act, tomono && fr % 7 == 3, fs, fl);
                let ix = s.pred_ix[0];
                let o: [i32; 16] = [
                    r[0],
                    r[1],
                    s.mid_only_flags[0] as i32,
                    ix[0][0] as i32,
                    ix[0][1] as i32,
                    ix[0][2] as i32,
                    ix[1][0] as i32,
                    ix[1][1] as i32,
                    ix[1][2] as i32,
                    s.pred_prev_q13[0] as i32,
                    s.pred_prev_q13[1] as i32,
                    s.width_prev_q14 as i32,
                    s.smth_width_q14 as i32,
                    s.silent_side_len as i32,
                    s.mid_side_amp_q0[0],
                    s.mid_side_amp_q0[1],
                ];
                out.extend(o.iter().flat_map(|v| v.to_le_bytes()));
                out.extend(s.mid_side_amp_q0[2].to_le_bytes());
                out.extend(s.mid_side_amp_q0[3].to_le_bytes());
                out.extend(b1.iter().flat_map(|v| v.to_le_bytes()));
                out.extend(b2.iter().flat_map(|v| v.to_le_bytes()));
                p += fl;
                fr += 1;
            }
        }
        "vad" => {
            let fs: usize = args.first().and_then(|a| a.parse().ok()).ok_or("vad FS_KHZ MS")?;
            let ms: usize = args.get(1).and_then(|a| a.parse().ok()).ok_or("vad FS_KHZ MS")?;
            let x = i16s(input);
            let fl = fs * ms;
            let mut v = super::vad::Vad::new();
            for f in x.chunks_exact(fl) {
                let o = v.get_sa_q8(f, fl, fs);
                for w in [o.speech_activity_q8, o.input_tilt_q15].iter().chain(o.input_quality_bands_q15.iter()) {
                    out.extend(w.to_le_bytes());
                }
            }
        }
        "pitch" => {
            let a: Vec<f32> = args.iter().map(|a| a.parse().unwrap_or(0.0)).collect();
            if a.len() < 5 {
                return Err("pitch FS_KHZ NB_SUBFR CX THR1 THR2".into());
            }
            let (fs, nb, cx) = (a[0] as usize, a[1] as usize, a[2] as usize);
            let f: Vec<f32> = i16s(input).iter().map(|&v| v as f32).collect();
            let (flen, hop) = ((20 + nb * 5) * fs, nb * 5 * fs);
            let (mut ltp, mut prev) = (0f32, 0i32);
            let mut p = 0;
            while p + flen <= f.len() {
                let o = super::pitch::pitch_analysis_core(&f[p..p + flen], &mut ltp, prev, a[3], a[4], fs, cx, nb);
                let w = [
                    o.voiced as i32,
                    o.pitch[0],
                    o.pitch[1],
                    o.pitch[2],
                    o.pitch[3],
                    o.lag_index as i32,
                    o.contour_index as i32,
                    ltp.to_bits() as i32,
                ];
                out.extend(w.iter().flat_map(|v| v.to_le_bytes()));
                prev = if o.voiced { o.pitch[nb - 1] } else { 0 };
                p += hop;
            }
        }
        "lpc" => {
            let a: Vec<f32> = args.iter().map(|a| a.parse().unwrap_or(0.0)).collect();
            if a.len() < 5 {
                return Err("lpc ORDER SUBFR NB_SUBFR INTERP MININV".into());
            }
            let (order, sub, nb) = (a[0] as usize, a[1] as usize, a[2] as usize);
            let mininv = a[4];
            let mut st = super::state::EncState::new();
            st.predict_lpc_order = order;
            st.subfr_length = sub;
            st.nb_subfr = nb;
            st.use_interpolated_nlsfs = a[3] != 0.0;
            st.first_frame_after_reset = true;
            let f: Vec<f32> = i16s(input).iter().map(|&v| v as f32 / 1000.0f32).collect();
            let flen = nb * (sub + order);
            let mut p = 0;
            while p + flen <= f.len() {
                let x = &f[p..p + flen];
                let mut ar = [0f32; 16];
                let nrg = super::pred::burg_modified(&mut ar, x, mininv, sub + order, nb, order);
                let mut nlsf = [0i16; 16];
                super::pred::find_lpc(&mut st, &mut nlsf, x, mininv);
                for v in &ar[..order] {
                    out.extend(v.to_bits().to_le_bytes());
                }
                out.extend(nrg.to_bits().to_le_bytes());
                for v in &nlsf[..order] {
                    out.extend((*v as i32).to_le_bytes());
                }
                out.extend((st.indices.nlsf_interp_coef_q2 as i32).to_le_bytes());
                st.prev_nlsfq_q15[..16].copy_from_slice(&nlsf);
                st.first_frame_after_reset = false;
                p += flen;
            }
        }
        "nlsf" => {
            let a: Vec<usize> = args.iter().map(|a| a.parse().unwrap_or(0)).collect();
            if a.len() < 3 {
                return Err("nlsf FS_KHZ NB_SUBFR SURVIVORS".into());
            }
            let (fs, nb) = (a[0], a[1]);
            let order = if fs == 16 { 16 } else { 10 };
            let sub = 5 * fs;
            let mut st = super::state::EncState::new();
            st.fs_khz = fs;
            st.predict_lpc_order = order;
            st.subfr_length = sub;
            st.nb_subfr = nb;
            st.use_interpolated_nlsfs = true;
            st.first_frame_after_reset = true;
            st.nlsf_msvq_survivors = a[2];
            let f: Vec<f32> = i16s(input).iter().map(|&v| v as f32 / 1000.0f32).collect();
            let flen = nb * (sub + order);
            let (mut p, mut fr) = (0, 0i32);
            while p + flen <= f.len() {
                let x = &f[p..p + flen];
                let mut nlsf = [0i16; 16];
                let mut pc = [[0i16; 16]; 2];
                st.speech_activity_q8 = (fr * 37) & 255;
                st.indices.signal_type = (fr % 3) as i8;
                super::pred::find_lpc(&mut st, &mut nlsf, x, 0.01);
                let prev = st.prev_nlsfq_q15;
                super::nlsf::process_nlsfs(&mut st, &mut pc, &mut nlsf, &prev);
                let mut o = vec![st.indices.nlsf_interp_coef_q2 as i32];
                o.extend((0..17).map(|i| if i <= order { st.indices.nlsf[i] as i32 } else { 0 }));
                o.extend((0..16).map(|i| if i < order { nlsf[i] as i32 } else { 0 }));
                for row in &pc {
                    o.extend((0..16).map(|i| if i < order { row[i] as i32 } else { 0 }));
                }
                out.extend(o.iter().flat_map(|v| v.to_le_bytes()));
                st.prev_nlsfq_q15 = nlsf;
                st.first_frame_after_reset = false;
                p += flen;
                fr += 1;
            }
        }
        "predcoef" => {
            let a: Vec<i32> = args.iter().map(|a| a.parse().unwrap_or(0)).collect();
            if a.len() < 5 {
                return Err("predcoef FS_KHZ NB_SUBFR SURV LOSS LBRR".into());
            }
            let (fs, nb) = (a[0] as usize, a[1] as usize);
            let order = if fs == 16 { 16 } else { 10 };
            let (sub, hist) = (5 * fs, 20 * fs);
            let flen = nb * sub;
            let mut st = super::state::EncState::new();
            st.fs_khz = fs;
            st.predict_lpc_order = order;
            st.subfr_length = sub;
            st.nb_subfr = nb;
            st.use_interpolated_nlsfs = true;
            st.first_frame_after_reset = true;
            st.nlsf_msvq_survivors = a[2] as usize;
            st.packet_loss_perc = a[3];
            st.lbrr_flag = a[4] as i8;
            st.n_frames_per_packet = 1;
            let f: Vec<f32> = i16s(input).iter().map(|&v| v as f32 / 1000.0f32).collect();
            let g: Vec<f32> = (0..f.len()).map(|i| if i > 0 { f[i] - 0.9f32 * f[i - 1] } else { f[i] }).collect();
            let (mut p, mut fr) = (hist, 0i32);
            while p + flen + 16 <= f.len() {
                let mut c = super::state::EncCtrl::new();
                for k in 0..nb {
                    let mut e = 0f64;
                    for i in 0..sub {
                        let v = f[p + k * sub + i];
                        e += (v * v) as f64;
                    }
                    c.gains[k] = (e / sub as f64).sqrt() as f32 + 0.5f32 + k as f32 * 0.01f32;
                    c.pitch_l[k] = 2 * fs as i32 + ((fr * 13 + k as i32 * 3) % (16 * fs as i32));
                }
                c.coding_quality = (fr % 10) as f32 / 10.0f32;
                st.speech_activity_q8 = (fr * 37) & 255;
                st.indices.signal_type = if fr % 4 != 0 {
                    2
                } else if fr & 4 != 0 {
                    1
                } else {
                    0
                };
                st.snr_db_q7 = 1500 + (fr * 211) % 3000;
                let cond = if fr % 3 == 0 { 0 } else { 2 };
                super::pred::find_pred_coefs(&mut st, &mut c, &g, p, &f, p, cond);
                let mut o: Vec<u32> = c.ltp_coef[..nb * 5].iter().map(|v| v.to_bits()).collect();
                o.push(st.indices.per_index as u32);
                o.extend(st.indices.ltp_index[..nb].iter().map(|&v| v as i32 as u32));
                o.push(st.indices.ltp_scale_index as u32);
                o.push(st.sum_log_gain_q7 as u32);
                o.push(c.ltp_red_cod_gain.to_bits());
                o.push(c.ltp_scale.to_bits());
                o.push(st.indices.nlsf_interp_coef_q2 as i32 as u32);
                o.extend(st.indices.nlsf[..=order].iter().map(|&v| v as i32 as u32));
                for j in 0..2 {
                    o.extend(c.pred_coef[j][..order].iter().map(|v| v.to_bits()));
                }
                o.extend(c.res_nrg[..nb].iter().map(|v| v.to_bits()));
                out.extend(o.iter().flat_map(|v| v.to_le_bytes()));
                st.first_frame_after_reset = false;
                p += flen;
                fr += 1;
            }
        }
        "chain" => {
            let a: Vec<i32> = args.iter().map(|a| a.parse().unwrap_or(0)).collect();
            if a.len() < 4 {
                return Err("chain FS_KHZ MS CX RATE".into());
            }
            let fs = a[0];
            let mut st = super::state::EncState::new();
            let mut ec = super::control::EncControl {
                n_channels_api: 1,
                n_channels_internal: 1,
                api_sample_rate: 48000,
                max_internal_sample_rate: fs * 1000,
                min_internal_sample_rate: fs * 1000,
                desired_internal_sample_rate: fs * 1000,
                payload_size_ms: a[1],
                bit_rate: a[3],
                complexity: a[2],
                ..Default::default()
            };
            super::control::control_encoder(&mut st, &mut ec, false, 0, 0).map_err(|e| format!("{e:?}"))?;
            super::shape::control_snr(&mut st, a[3]);
            let x = i16s(input);
            let fl = st.frame_length;
            let mut p = 0;
            let pi = |o: &mut Vec<u8>, v: i32| o.extend(v.to_le_bytes());
            let pf = |o: &mut Vec<u8>, v: f32| o.extend(v.to_bits().to_le_bytes());
            while p + fl <= x.len() {
                let mut c = super::state::EncCtrl::new();
                st.input_buf[1..1 + fl].copy_from_slice(&x[p..p + fl]);
                super::frame::do_vad(&mut st, -1);
                super::frame::analyze(&mut st, &mut c, 0);
                let (nb, order) = (st.nb_subfr, st.predict_lpc_order);
                let o = &mut out;
                pi(o, st.speech_activity_q8);
                pi(o, st.input_tilt_q15);
                pi(o, st.indices.signal_type as i32);
                pi(o, st.indices.quant_offset_type as i32);
                pi(o, st.indices.lag_index as i32);
                pi(o, st.indices.contour_index as i32);
                for k in 0..nb {
                    pi(o, c.pitch_l[k]);
                }
                pf(o, st.ltp_corr);
                pf(o, c.pred_gain);
                pf(o, c.input_quality);
                pf(o, c.coding_quality);
                for k in 0..nb * super::state::MAX_SHAPE_LPC_ORDER {
                    pf(o, c.ar[k]);
                }
                for k in 0..nb {
                    pf(o, c.lf_ma_shp[k]);
                    pf(o, c.lf_ar_shp[k]);
                    pf(o, c.tilt[k]);
                    pf(o, c.harm_shape_gain[k]);
                }
                for k in 0..nb * 5 {
                    pf(o, c.ltp_coef[k]);
                }
                pi(o, st.indices.per_index as i32);
                for k in 0..nb {
                    pi(o, st.indices.ltp_index[k] as i32);
                }
                pi(o, st.indices.ltp_scale_index as i32);
                pf(o, c.ltp_scale);
                pf(o, c.ltp_red_cod_gain);
                pi(o, st.sum_log_gain_q7);
                pi(o, st.indices.nlsf_interp_coef_q2 as i32);
                for k in 0..=order {
                    pi(o, st.indices.nlsf[k] as i32);
                }
                for j in 0..2 {
                    for k in 0..order {
                        pf(o, c.pred_coef[j][k]);
                    }
                }
                for k in 0..nb {
                    pf(o, c.res_nrg[k]);
                    pi(o, st.indices.gains[k] as i32);
                    pf(o, c.gains[k]);
                    pi(o, c.gains_unq_q16[k]);
                }
                pf(o, c.lambda);
                pi(o, c.last_gain_index_prev as i32);
                pi(o, st.last_gain_index as i32);
                if a.len() > 4 && a[4] != 0 {
                    let xf = st.x_buf;
                    let lm = st.ltp_mem_length;
                    super::nsq::nsq_wrapper(&mut st, &c, &xf[lm..]);
                    let n = &st.nsq;
                    o.extend(st.pulses[..fl].iter().map(|&v| v as u8));
                    pi(o, st.indices.seed as i32);
                    for &v in &n.xq[..st.ltp_mem_length] {
                        o.extend(v.to_le_bytes());
                    }
                    for &v in n.s_ltp_shp_q14[..st.ltp_mem_length].iter().chain(&n.s_lpc_q14[..16]).chain(&n.s_ar2_q14)
                    {
                        pi(o, v);
                    }
                    for v in
                        [n.s_lf_ar_shp_q14, n.s_diff_shp_q14, n.lag_prev, n.prev_gain_q16, n.rand_seed, n.rewhite_flag]
                    {
                        pi(o, v);
                    }
                }
                super::frame::finish(&mut st, &c);
                p += fl;
            }
        }
        "silkenc" => {
            let a: Vec<i32> = args.iter().map(|a| a.parse().unwrap_or(0)).collect();
            if a.len() < 5 {
                return Err("silkenc FS_KHZ MS CX RATE CBR".into());
            }
            let (fs, ms, rate, cbr) = (a[0], a[1], a[3], a[4] != 0);
            let x: Vec<f32> = input.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
            let fl = 48 * ms as usize;
            let mut e = super::enc_api::SilkEncoder::new_with(false);
            let mut c = super::control::EncControl::default();
            let mut p = 0;
            while p + fl <= x.len() {
                c.n_channels_api = 1;
                c.n_channels_internal = 1;
                c.api_sample_rate = 48000;
                c.max_internal_sample_rate = fs * 1000;
                c.min_internal_sample_rate = fs * 1000;
                c.desired_internal_sample_rate = fs * 1000;
                c.payload_size_ms = ms;
                c.bit_rate = rate;
                c.complexity = a[2];
                c.use_cbr = cbr;
                c.max_bits = if cbr { rate * ms / 1000 } else { 1275 * 8 };
                let mut enc = crate::rangecoder::enc::RangeEncoder::new(1275);
                let nb = e.encode(&mut c, &x[p..p + fl], fl, &mut enc, 0, -1).map_err(|e| format!("{e:?}"))?;
                enc.done();
                out.extend(nb.to_le_bytes());
                out.extend_from_slice(enc.bytes());
                p += fl;
            }
        }
        "encode" => {
            // Same arguments and output as tools/silk_ref.c: the SILK layer alone on int16 input.
            let a: Vec<i32> = args.iter().map(|a| a.parse().unwrap_or(0)).collect();
            if a.len() < 6 {
                return Err("encode FS_KHZ MS CX RATE CBR CH [API_HZ]".into());
            }
            let (fs, ms, cx, rate, cbr, ch) = (a[0], a[1], a[2], a[3], a[4] != 0, a[5]);
            let api = a.get(6).copied().unwrap_or(48000);
            if !matches!(ch, 1 | 2) || !matches!(ms, 10 | 20 | 40 | 60) {
                return Err("bad args".into());
            }
            let fixed = std::env::var_os("OXOPUS_SILK_FIXED").is_some_and(|v| v != "0");
            // INT16TORES of the float build: k/32768 is exact and converts back to k
            let x: Vec<f32> = i16s(input).iter().map(|&v| v as f32 * (1.0 / 32768.0)).collect();
            let (ch, fl) = (ch as usize, (api / 1000 * ms) as usize);
            let mut e = super::enc_api::SilkEncoder::new_with(fixed);
            // fast mode's gain correction (not in libopus: no reference; count on stderr)
            let gainfix = std::env::var_os("OXOPUS_SILK_GAINFIX").is_some_and(|v| v != "0");
            e.set_gain_correction(gainfix);
            let mut c = super::control::EncControl::default();
            let mut p = 0;
            while (p + fl) * ch <= x.len() {
                c.n_channels_api = ch;
                c.n_channels_internal = ch;
                c.api_sample_rate = api;
                c.max_internal_sample_rate = fs * 1000;
                c.min_internal_sample_rate = fs * 1000;
                c.desired_internal_sample_rate = fs * 1000;
                c.payload_size_ms = ms;
                c.bit_rate = rate;
                c.complexity = cx;
                c.use_cbr = cbr;
                c.max_bits = if cbr { rate * ms / 1000 } else { 1275 * 8 };
                let mut enc = crate::rangecoder::enc::RangeEncoder::new(1275);
                let nb = e
                    .encode(&mut c, &x[p * ch..(p + fl) * ch], fl, &mut enc, 0, -1)
                    .map_err(|e| format!("silk_Encode {e:?} at sample {p}"))?;
                enc.done();
                let front = enc.front();
                out.extend(nb.to_le_bytes());
                out.extend((front.len() as i32).to_le_bytes());
                out.extend_from_slice(front);
                p += fl;
            }
            if gainfix {
                eprintln!("gains corrected: {}", e.gains_corrected());
            }
        }
        "fix_wac" => {
            let a: Vec<i32> = args.iter().map(|a| a.parse().unwrap_or(0)).collect();
            let (warp, order, len) = (a[0], a[1] as usize, a[2] as usize);
            let x = i16s(input);
            let mut corr = [0i32; super::state::MAX_SHAPE_LPC_ORDER + 1];
            for blk in x.chunks_exact(len) {
                let scale = super::fix::sigproc::warped_autocorrelation(&mut corr, blk, warp, order);
                for v in &corr[..=order] {
                    out.extend(v.to_le_bytes());
                }
                out.extend(scale.to_le_bytes());
            }
        }
        "fix_autocorr" => {
            let a: Vec<usize> = args.iter().map(|a| a.parse().unwrap_or(0)).collect();
            let (len, count) = (a[0], a[1]);
            let x = i16s(input);
            let mut r = [0i32; 64];
            for blk in x.chunks_exact(len) {
                let scale = super::fix::sigproc::autocorr(&mut r, blk, count);
                for v in &r[..len.min(count)] {
                    out.extend(v.to_le_bytes());
                }
                out.extend(scale.to_le_bytes());
            }
        }
        "fix_burg" => {
            let a: Vec<i32> = args.iter().map(|a| a.parse().unwrap_or(0)).collect();
            let (subfr, nb, d, mininv, sh) = (a[0] as usize, a[1] as usize, a[2] as usize, a[3], a[4]);
            let x = i16s(input);
            let mut b = vec![0i16; subfr * nb];
            let mut aq = [0i32; 24];
            for blk in x.chunks_exact(subfr * nb) {
                for (o, &v) in b.iter_mut().zip(blk) {
                    *o = v >> sh;
                }
                let (nrg, q) = super::fix::lpc::burg_modified(&mut aq, &b, mininv, subfr, nb, d);
                out.extend(nrg.to_le_bytes());
                out.extend(q.to_le_bytes());
                for v in &aq[..d] {
                    out.extend(v.to_le_bytes());
                }
            }
        }
        "fix_shape" => {
            let a: Vec<i32> = args.iter().map(|a| a.parse().unwrap_or(0)).collect();
            if a.len() < 5 {
                return Err("fix_shape FS_KHZ MS CX RATE CBR".into());
            }
            let fs = a[0];
            let mut st = super::state::EncState::new_with(true);
            let mut ec = super::control::EncControl {
                n_channels_api: 1,
                n_channels_internal: 1,
                api_sample_rate: 48000,
                max_internal_sample_rate: fs * 1000,
                min_internal_sample_rate: fs * 1000,
                desired_internal_sample_rate: fs * 1000,
                payload_size_ms: a[1],
                bit_rate: a[3],
                complexity: a[2],
                use_cbr: a[4] != 0,
                ..Default::default()
            };
            super::control::control_encoder(&mut st, &mut ec, false, 0, 0).map_err(|e| format!("{e:?}"))?;
            super::shape::control_snr(&mut st, a[3]);
            st.use_cbr = a[4] != 0;
            let x = i16s(input);
            let fl = st.frame_length;
            let pi = |o: &mut Vec<u8>, v: i32| o.extend(v.to_le_bytes());
            let mut fr = 0i32;
            let mut p = 0;
            while p + fl <= x.len() {
                let mut c = super::fix::EncCtrlFix::new();
                st.input_buf[1..1 + fl].copy_from_slice(&x[p..p + fl]);
                super::frame::do_vad(&mut st, -1);
                super::fix::stage(&mut st);
                // synthetic pitch analysis outputs (as tools/silk_unit_fix.c)
                if st.indices.signal_type != 0 {
                    st.indices.signal_type = if fr % 3 != 0 { 2 } else { 1 };
                }
                st.fix.as_mut().unwrap().ltp_corr_q15 = (fr * 7919) % 32768;
                for k in 0..st.nb_subfr {
                    c.pitch_l[k] = 2 * fs + (fr * 13 + k as i32 * 5) % (16 * fs);
                }
                c.pred_gain_q16 = (1 + fr % 40) << 15;
                let xf = st.ltp_mem_length;
                let la = st.la_shape;
                let xb = st.fix.as_ref().unwrap().x_buf;
                super::fix::shape::noise_shape_analysis(&mut st, &mut c, &xb[xf..], &xb[xf - la..]);
                let nb = st.nb_subfr;
                let o = &mut out;
                pi(o, st.indices.quant_offset_type as i32);
                pi(o, c.input_quality_q14);
                pi(o, c.coding_quality_q14);
                for k in 0..nb {
                    pi(o, c.gains_q16[k]);
                }
                for v in &c.ar_q13[..nb * super::state::MAX_SHAPE_LPC_ORDER] {
                    o.extend(v.to_le_bytes());
                }
                for k in 0..nb {
                    pi(o, c.lf_shp_q14[k]);
                    pi(o, c.tilt_q14[k]);
                    pi(o, c.harm_shape_gain_q14[k]);
                }
                let f = st.fix.as_mut().unwrap();
                pi(o, f.harm_shape_gain_smth_q16);
                pi(o, f.tilt_smth_q16);
                let n = st.ltp_mem_length + super::state::LA_SHAPE_MS * st.fs_khz;
                f.x_buf.copy_within(fl..fl + n, 0);
                p += fl;
                fr += 1;
            }
        }
        "fix_pitch" => {
            let a: Vec<i32> = args.iter().map(|a| a.parse().unwrap_or(0)).collect();
            if a.len() < 4 {
                return Err("fix_pitch FS_KHZ MS CX RATE".into());
            }
            let fs = a[0];
            let mut st = super::state::EncState::new_with(true);
            let mut ec = super::control::EncControl {
                n_channels_api: 1,
                n_channels_internal: 1,
                api_sample_rate: 48000,
                max_internal_sample_rate: fs * 1000,
                min_internal_sample_rate: fs * 1000,
                desired_internal_sample_rate: fs * 1000,
                payload_size_ms: a[1],
                bit_rate: a[3],
                complexity: a[2],
                ..Default::default()
            };
            super::control::control_encoder(&mut st, &mut ec, false, 0, 0).map_err(|e| format!("{e:?}"))?;
            let x = i16s(input);
            let fl = st.frame_length;
            let buf_len = st.la_pitch + fl + st.ltp_mem_length;
            let pi = |o: &mut Vec<u8>, v: i32| o.extend(v.to_le_bytes());
            let mut p = 0;
            while p + fl <= x.len() {
                let mut c = super::fix::EncCtrlFix::new();
                let mut res = [0i16; 3 * crate::silk::define::MAX_FRAME_LENGTH];
                st.input_buf[1..1 + fl].copy_from_slice(&x[p..p + fl]);
                super::frame::do_vad(&mut st, -1);
                super::fix::stage(&mut st);
                let xb = st.fix.as_ref().unwrap().x_buf;
                super::fix::pitch::find_pitch_lags(&mut st, &mut c, &mut res, &xb);
                let o = &mut out;
                pi(o, c.pred_gain_q16);
                pi(o, st.indices.signal_type as i32);
                pi(o, st.indices.lag_index as i32);
                pi(o, st.indices.contour_index as i32);
                pi(o, st.fix.as_ref().unwrap().ltp_corr_q15);
                for k in 0..st.nb_subfr {
                    pi(o, c.pitch_l[k]);
                }
                for v in &res[..buf_len] {
                    o.extend(v.to_le_bytes());
                }
                st.prev_lag = c.pitch_l[st.nb_subfr - 1];
                st.prev_signal_type = st.indices.signal_type;
                st.first_frame_after_reset = false;
                let n = st.ltp_mem_length + super::state::LA_SHAPE_MS * st.fs_khz;
                st.fix.as_mut().unwrap().x_buf.copy_within(fl..fl + n, 0);
                p += fl;
            }
        }
        "fix_ltp" => {
            let a: Vec<usize> = args.iter().map(|a| a.parse().unwrap_or(0)).collect();
            let (subfr, nb) = (a[0], a[1]);
            let len = 300 + nb * subfr + 5;
            let x = i16s(input);
            for (blk, b) in x.chunks_exact(len).enumerate() {
                let mut xx = [0i32; 4 * 25];
                let mut xv = [0i32; 4 * 5];
                let mut lag = [0i32; 4];
                for k in 0..nb {
                    lag[k] = 32 + ((blk * 37 + k * 11) % 250) as i32;
                }
                super::fix::ltp::find_ltp(&mut xx, &mut xv, b, 300, &lag, subfr, nb);
                for v in xx[..nb * 25].iter().chain(&xv[..nb * 5]) {
                    out.extend(v.to_le_bytes());
                }
            }
        }
        "fix_predcoefs" => {
            let a: Vec<i32> = args.iter().map(|a| a.parse().unwrap_or(0)).collect();
            if a.len() < 4 {
                return Err("fix_predcoefs FS_KHZ MS CX RATE".into());
            }
            let fs = a[0];
            let mut st = super::state::EncState::new_with(true);
            let mut ec = super::control::EncControl {
                n_channels_api: 1,
                n_channels_internal: 1,
                api_sample_rate: 48000,
                max_internal_sample_rate: fs * 1000,
                min_internal_sample_rate: fs * 1000,
                desired_internal_sample_rate: fs * 1000,
                payload_size_ms: a[1],
                bit_rate: a[3],
                complexity: a[2],
                ..Default::default()
            };
            super::control::control_encoder(&mut st, &mut ec, false, 0, 0).map_err(|e| format!("{e:?}"))?;
            super::shape::control_snr(&mut st, a[3]);
            let x = i16s(input);
            let fl = st.frame_length;
            let nb = st.nb_subfr;
            let pi = |o: &mut Vec<u8>, v: i32| o.extend(v.to_le_bytes());
            let mut p = 0;
            let mut fr = 0;
            while p + fl <= x.len() {
                let mut c = super::fix::EncCtrlFix::new();
                let mut res_pitch = [0i16; 3 * crate::silk::define::MAX_FRAME_LENGTH];
                st.input_buf[1..1 + fl].copy_from_slice(&x[p..p + fl]);
                super::frame::do_vad(&mut st, -1);
                super::fix::stage(&mut st);
                let xb = st.fix.as_ref().unwrap().x_buf;
                let (xf, la, lm) = (st.ltp_mem_length, st.la_shape, st.ltp_mem_length);
                super::fix::pitch::find_pitch_lags(&mut st, &mut c, &mut res_pitch, &xb);
                super::fix::shape::noise_shape_analysis(&mut st, &mut c, &res_pitch[lm..], &xb[xf - la..]);
                let cond = if fr == 0 { 0 } else { 2 };
                super::fix::ltp::find_pred_coefs(&mut st, &mut c, &res_pitch, lm, &xb, xf, cond);
                let o = &mut out;
                for &v in &c.ltp_coef_q14[..nb * 5] {
                    pi(o, v as i32);
                }
                for k in 0..nb {
                    pi(o, st.indices.ltp_index[k] as i32);
                }
                pi(o, st.indices.per_index as i32);
                pi(o, st.sum_log_gain_q7);
                pi(o, c.ltp_red_cod_gain_q7);
                pi(o, c.ltp_scale_q14);
                pi(o, st.indices.ltp_scale_index as i32);
                for row in &c.pred_coef_q12 {
                    for v in row {
                        o.extend(v.to_le_bytes());
                    }
                }
                for i in 0..=st.predict_lpc_order {
                    pi(o, st.indices.nlsf[i] as i32);
                }
                pi(o, st.indices.nlsf_interp_coef_q2 as i32);
                for k in 0..nb {
                    pi(o, c.res_nrg[k]);
                    pi(o, c.res_nrg_q[k]);
                }
                for &v in &st.prev_nlsfq_q15 {
                    pi(o, v as i32);
                }
                st.prev_lag = c.pitch_l[nb - 1];
                st.prev_signal_type = st.indices.signal_type;
                st.first_frame_after_reset = false;
                let n = st.ltp_mem_length + super::state::LA_SHAPE_MS * st.fs_khz;
                st.fix.as_mut().unwrap().x_buf.copy_within(fl..fl + n, 0);
                p += fl;
                fr += 1;
            }
        }
        "fix_findlpc" => {
            let a: Vec<i32> = args.iter().map(|a| a.parse().unwrap_or(0)).collect();
            let (fs, nb, mininv) = (a[0] as usize, a[1] as usize, a[2]);
            let mut st = super::state::EncState::new_with(true);
            st.predict_lpc_order = if fs == 16 { 16 } else { 10 };
            st.subfr_length = 5 * fs;
            st.nb_subfr = nb;
            st.use_interpolated_nlsfs = true;
            st.first_frame_after_reset = true;
            let order = st.predict_lpc_order;
            let len = nb * (st.subfr_length + order);
            let x = i16s(input);
            for blk in x.chunks_exact(len) {
                let mut nlsf = [0i16; crate::silk::define::MAX_LPC_ORDER];
                super::fix::lpc::find_lpc(&mut st, &mut nlsf, blk, mininv);
                out.extend((st.indices.nlsf_interp_coef_q2 as i32).to_le_bytes());
                for v in &nlsf[..order] {
                    out.extend((*v as i32).to_le_bytes());
                }
                st.prev_nlsfq_q15 = nlsf;
                st.first_frame_after_reset = false;
            }
        }
        "fix_bench" => {
            // Kernel timings for the stop/go of docs/FIXED_SILK_PLAN.md F2: the float warped
            // autocorrelation and Burg (exact, and fast mode where supported) against the
            // fixed-point ports, on a synthetic 16 kHz speech-like signal. Text output.
            use crate::arch::stock_x86::{fast_supported, KernelMode, ModeGuard};
            use std::hint::black_box;
            use std::time::Instant;
            let reps: usize = args.first().and_then(|a| a.parse().ok()).unwrap_or(20000);
            let n = 16000 * 4;
            let mut seed = 1u32;
            let x16: Vec<i16> = (0..n)
                .map(|i| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let noise = ((seed >> 16) as i32 - 32768) as f64 / 32768.0;
                    let t = i as f64 / 16000.0;
                    let env = 0.5 + 0.5 * (2.0 * std::f64::consts::PI * 3.0 * t).sin();
                    let v = env * (6000.0 * (2.0 * std::f64::consts::PI * (120.0 + 40.0 * t) * t).sin() + 1500.0 * noise);
                    v as i16
                })
                .collect();
            let xf: Vec<f32> = x16.iter().map(|&v| v as f32).collect();
            let (win, order, warp_q16) = (240usize, 24usize, 15729i32);
            let blocks = n / win - 1;
            let mut report = String::new();
            let mut time = |name: &str, f: &mut dyn FnMut(usize)| {
                f(0);
                let t = Instant::now();
                for r in 0..reps {
                    f(r % blocks);
                }
                let ns = t.elapsed().as_nanos() as f64 / reps as f64;
                report += &format!("{name:<28} {ns:9.1} ns/call\n");
            };
            let mut cf = [0f32; super::state::MAX_SHAPE_LPC_ORDER + 1];
            let mut ci = [0i32; super::state::MAX_SHAPE_LPC_ORDER + 1];
            let modes: &[(&str, KernelMode)] =
                if fast_supported() { &[("exact", KernelMode::Exact), ("fast", KernelMode::Fast)] } else { &[("exact", KernelMode::Exact)] };
            for &(m, mode) in modes {
                let _g = ModeGuard::new(mode);
                time(&format!("wac float {m}"), &mut |b| {
                    super::shape::warped_autocorrelation(&mut cf, black_box(&xf[b * win..]), warp_q16 as f32 / 65536.0, win, order);
                    black_box(&cf);
                });
            }
            time("wac fixed", &mut |b| {
                black_box(super::fix::sigproc::warped_autocorrelation(&mut ci, black_box(&x16[b * win..(b + 1) * win]), warp_q16, order));
            });
            // Burg: 16 kHz, 20 ms, order 16: 4 blocks of 80 + 16 samples
            let (subfr, nb, d) = (96usize, 4usize, 16usize);
            let mut af = [0f32; 24];
            let mut aq = [0i32; 24];
            for &(m, mode) in modes {
                let _g = ModeGuard::new(mode);
                time(&format!("burg float {m}"), &mut |b| {
                    black_box(super::pred::burg_modified(&mut af, black_box(&xf[b * win..]), 1e-4, subfr, nb, d));
                });
            }
            time("burg fixed", &mut |b| {
                black_box(super::fix::lpc::burg_modified(&mut aq, black_box(&x16[b * win..]), 107_374, subfr, nb, d));
            });
            // pitch core: 16 kHz, 20 ms (640-sample buffer), complexity 2
            let plen = 640usize;
            let pblocks = n / plen - 1;
            for &(m, mode) in modes {
                let _g = ModeGuard::new(mode);
                time(&format!("pitch float {m}"), &mut |b| {
                    let mut lc = 0.5f32;
                    let b = b % pblocks;
                    black_box(super::pitch::pitch_analysis_core(
                        black_box(&xf[b * plen..(b + 1) * plen]),
                        &mut lc,
                        100,
                        0.8,
                        0.3,
                        16,
                        2,
                        4,
                    ));
                });
            }
            time("pitch fixed", &mut |b| {
                let mut lc = 16384i32;
                let b = b % pblocks;
                black_box(super::fix::pitch::pitch_analysis_core(
                    black_box(&x16[b * plen..(b + 1) * plen]),
                    &mut lc,
                    100,
                    52429,
                    2458,
                    16,
                    2,
                    4,
                ));
            });
            out.extend_from_slice(report.as_bytes());
        }
        _ => return Err(format!("unknown function {name}")),
    }
    Ok(out)
}
