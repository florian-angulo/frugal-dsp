// SPDX-License-Identifier: AGPL-3.0-or-later
//! Primitives DSP Rust pures pour frugal-dsp :
//! - `track_f0_cmndf_core` : suivi F0 CMNDF (YIN) par FFT exacte (`rustfft`), retrait DC
//!   anti-overflow, invariance d'échelle, masquage NaN/Inf par trame, centrage de plateaux
//!   et interpolation parabolique.
//! - `smooth_f0_median_core` : M-estimateur en espace log2 anti-vibrato préservant les sauts.
//! - `circular_local_maxima_prominence_core` : proéminence topologique exacte sur S^1.

use std::f64::consts::PI;

use rustfft::{num_complex::Complex, FftPlanner};

pub const MAX_N_FFT: usize = 1 << 20; // 1_048_576
pub const MAX_N_BINS: usize = 65_536;

/// Lisse une courbe F0 voisée en espace log2 (cents) autour de la médiane locale.
pub fn smooth_f0_median_core(
    f0_hz: &[f64],
    voiced_mask: &[bool],
    window_frames: usize,
    max_jump_cents: f64,
) -> Result<Vec<f64>, String> {
    if f0_hz.len() != voiced_mask.len() {
        return Err("f0_hz et voiced_mask doivent être des tableaux 1D de même longueur.".into());
    }
    if !max_jump_cents.is_finite() || max_jump_cents <= 0.0 {
        return Err("max_jump_cents doit être strictement positif et fini.".into());
    }

    let n = f0_hz.len();
    let mut out = f0_hz.to_vec();
    if n == 0 || window_frames <= 1 {
        return Ok(out);
    }

    let mut valid_mask = vec![false; n];
    let mut log_f0 = vec![f64::NAN; n];
    let mut any_valid = false;

    for i in 0..n {
        let v = f0_hz[i];
        if voiced_mask[i] && v.is_finite() && v > 0.0 {
            valid_mask[i] = true;
            log_f0[i] = v.log2();
            any_valid = true;
        }
    }

    if !any_valid {
        return Ok(out);
    }

    let max_jump_log2 = max_jump_cents / 1200.0;
    let half = (window_frames / 2).min(n);
    let mut win_buf = Vec::with_capacity(window_frames.min(n));

    for i in 0..n {
        if !valid_mask[i] {
            continue;
        }
        let lo = i.saturating_sub(half);
        let hi = i.saturating_add(half).saturating_add(1).min(n);

        win_buf.clear();
        for &lv in &log_f0[lo..hi] {
            if lv.is_finite() {
                win_buf.push(lv);
            }
        }

        if win_buf.len() <= 1 {
            out[i] = log_f0[i].exp2().min(f64::MAX);
            continue;
        }

        win_buf.sort_by(|a, b| a.total_cmp(b));
        let m = win_buf.len();
        let med = if m % 2 == 1 {
            win_buf[m / 2]
        } else {
            let a = win_buf[m / 2 - 1];
            let b = win_buf[m / 2];
            a + 0.5 * (b - a)
        };

        let mut sum = 0.0_f64;
        let mut count = 0_usize;
        for &lv in &win_buf {
            if (lv - med).abs() <= max_jump_log2 {
                sum += lv;
                count += 1;
            }
        }

        let smoothed = if count > 0 {
            sum / (count as f64)
        } else {
            med
        };
        out[i] = smoothed.exp2().min(f64::MAX);
    }

    Ok(out)
}

/// Suivi F0 trame par trame via CMNDF (YIN) calculée par FFT exacte (`rustfft`).
pub fn track_f0_cmndf_core(
    signal: &[f64],
    sr: usize,
    frame_length: usize,
    hop_length: usize,
    fmin_hz: f64,
    fmax_hz: f64,
    yin_threshold: f64,
) -> Result<(Vec<f64>, Vec<bool>), String> {
    if sr == 0 {
        return Err("sr doit être strictement positif.".into());
    }
    if !(64..=MAX_N_FFT).contains(&frame_length) || hop_length == 0 {
        return Err("frame_length dans [64, 1048576] et hop_length >= 1 requis.".into());
    }
    let sr_f = sr as f64;
    let nyq_upper = (sr_f / 2.0) * (1.0 - 1e-9);
    let clamp_hi = fmax_hz.min(nyq_upper);
    if !(fmin_hz.is_finite()
        && fmax_hz.is_finite()
        && yin_threshold.is_finite()
        && fmin_hz > 0.0
        && fmin_hz < clamp_hi
        && fmax_hz < sr_f / 2.0)
    {
        return Err(
            "Contraintes requises : 0 < fmin_hz < fmax_hz < sr / 2 et paramètres finis.".into(),
        );
    }
    if !(yin_threshold > 0.0 && yin_threshold < 1.0) {
        return Err("yin_threshold doit être dans (0, 1).".into());
    }

    let w = frame_length / 2;
    let w_f = w as f64;
    let min_periods_ceil = (sr_f / fmin_hz).ceil();
    if !min_periods_ceil.is_finite() || w_f <= min_periods_ceil + 2.0 {
        return Err(format!(
            "frame_length={frame_length} trop court pour fmin_hz={fmin_hz} à sr={sr} Hz."
        ));
    }

    if signal.len() < frame_length {
        return Ok((Vec::new(), Vec::new()));
    }

    let n_frames = (signal.len() - frame_length) / hop_length + 1;
    let mut f0s = vec![0.0_f64; n_frames];
    let mut voiced = vec![false; n_frames];

    let tau_min = ((sr_f / fmax_hz).floor() as usize).max(2);
    let tau_max = ((sr_f / fmin_hz).ceil() as usize).min(w - 1);
    let tau_eval_max = (tau_max + 1).min(w - 1);
    if tau_eval_max <= tau_min.saturating_add(1) {
        return Ok((f0s, voiced));
    }

    // Passe 1 : masquage NaN/Inf par trame + pic global fini après retrait DC normalisé
    let mut valid_frames = Vec::with_capacity(n_frames);
    let mut global_peak = 0.0_f64;
    let inv_n = 1.0 / (frame_length as f64);

    for idx in 0..n_frames {
        let start = idx * hop_length;
        let frame = &signal[start..start + frame_length];
        let mut raw_scale = 0.0_f64;
        let mut all_finite = true;
        for &v in frame {
            if !v.is_finite() {
                all_finite = false;
                break;
            }
            let av = v.abs();
            if av > raw_scale {
                raw_scale = av;
            }
        }
        if !all_finite {
            continue;
        }
        valid_frames.push(idx);
        if raw_scale == 0.0 {
            continue;
        }
        let mut sum_scaled = 0.0_f64;
        for &v in frame {
            sum_scaled += v / raw_scale;
        }
        let mean_scaled = sum_scaled * inv_n;
        let mut peak_scaled = 0.0_f64;
        for &v in frame {
            let c = (v / raw_scale - mean_scaled).abs();
            if c > peak_scaled {
                peak_scaled = c;
            }
        }
        let peak_abs = if peak_scaled <= f64::MAX / raw_scale {
            peak_scaled * raw_scale
        } else {
            f64::MAX
        };
        if peak_abs.is_finite() && peak_abs > global_peak {
            global_peak = peak_abs;
        }
    }

    if !global_peak.is_finite() || global_peak <= 0.0 {
        return Ok((f0s, voiced));
    }

    let silence_floor = (global_peak * 1e-6).max(f64::MIN_POSITIVE);
    let tol_low = fmin_hz * 0.995;
    let tol_high = (fmax_hz * 1.005).min(nyq_upper);

    // Plan FFT réutilisé + buffers scratch pré-alloués hors boucle (zéro allocation par trame)
    let fft_len = frame_length.next_power_of_two();
    let inv_fft_len = 1.0 / (fft_len as f64);
    let mut planner = FftPlanner::<f64>::new();
    let fft_fwd = planner.plan_fft_forward(fft_len);
    let fft_inv = planner.plan_fft_inverse(fft_len);

    let mut f_norm = vec![0.0_f64; frame_length];
    let mut csum = vec![0.0_f64; frame_length + 1];
    let mut buf_full = vec![Complex::new(0.0_f64, 0.0_f64); fft_len];
    let mut buf_win = vec![Complex::new(0.0_f64, 0.0_f64); fft_len];
    let mut scratch = vec![
        Complex::new(0.0_f64, 0.0_f64);
        fft_fwd
            .get_inplace_scratch_len()
            .max(fft_inv.get_inplace_scratch_len())
    ];
    let mut cmndf = vec![1.0_f64; tau_eval_max + 1];

    // Passe 2 : CMNDF FFT sur les trames finies
    for &idx in &valid_frames {
        let start = idx * hop_length;
        let frame = &signal[start..start + frame_length];

        let mut raw_scale = 0.0_f64;
        for &v in frame {
            let av = v.abs();
            if av > raw_scale {
                raw_scale = av;
            }
        }
        if raw_scale == 0.0 {
            continue;
        }
        let mut sum_scaled = 0.0_f64;
        for &v in frame {
            sum_scaled += v / raw_scale;
        }
        let mean_scaled = sum_scaled * inv_n;

        let mut peak_scaled = 0.0_f64;
        for (j, &v) in frame.iter().enumerate() {
            let c = v / raw_scale - mean_scaled;
            f_norm[j] = c;
            let ac = c.abs();
            if ac > peak_scaled {
                peak_scaled = ac;
            }
        }

        let peak_abs = if peak_scaled <= f64::MAX / raw_scale {
            peak_scaled * raw_scale
        } else {
            f64::MAX
        };
        if !peak_abs.is_finite() || peak_abs < silence_floor || peak_scaled <= 0.0 {
            continue;
        }

        let inv_peak = 1.0 / peak_scaled;
        let mut sum_sq = 0.0_f64;
        csum[0] = 0.0;
        for j in 0..frame_length {
            let x = f_norm[j] * inv_peak;
            f_norm[j] = x;
            let sq = x * x;
            sum_sq += sq;
            csum[j + 1] = sum_sq;
        }

        let rms = (sum_sq * inv_n).sqrt();
        if !rms.is_finite() || rms < 1e-6 {
            continue;
        }

        // Préparation des buffers FFT
        for j in 0..frame_length {
            buf_full[j] = Complex::new(f_norm[j], 0.0);
        }
        for z in &mut buf_full[frame_length..fft_len] {
            *z = Complex::new(0.0, 0.0);
        }
        for j in 0..w {
            buf_win[j] = Complex::new(f_norm[j], 0.0);
        }
        for z in &mut buf_win[w..fft_len] {
            *z = Complex::new(0.0, 0.0);
        }

        fft_fwd.process_with_scratch(&mut buf_full, &mut scratch);
        fft_fwd.process_with_scratch(&mut buf_win, &mut scratch);

        for j in 0..fft_len {
            buf_full[j] *= buf_win[j].conj();
        }
        fft_inv.process_with_scratch(&mut buf_full, &mut scratch);

        // Calcul de diff et CMNDF
        let energy_x = csum[w];
        let cum_floor = 1e-12 * energy_x.max(1e-30);
        cmndf[0] = 1.0;
        let mut cum = 0.0_f64;
        for tau in 1..=tau_eval_max {
            let acf = buf_full[tau].re * inv_fft_len;
            let energy_shifted = csum[w + tau] - csum[tau];
            let diff = (energy_x + energy_shifted - 2.0 * acf).max(0.0);
            cum += diff;
            if cum > cum_floor {
                cmndf[tau] = diff * (tau as f64) / cum;
            } else {
                cmndf[tau] = 1.0;
            }
        }

        // Recherche du premier minimum local sous yin_threshold dans [tau_min, tau_max]
        // avec gestion exacte des plateaux YIN et interpolation parabolique
        let mut t = tau_min;
        let mut found_tau = -1.0_f64;
        while t <= tau_max {
            let v = cmndf[t];
            if v < yin_threshold && v <= cmndf[t - 1] && v <= cmndf[t + 1] {
                if v == cmndf[t + 1] {
                    let mut t_end = t;
                    while t_end < tau_max && cmndf[t_end + 1] == v {
                        t_end += 1;
                    }
                    if cmndf[t - 1] > v && cmndf[t_end + 1] > v {
                        if t_end > t {
                            found_tau = 0.5 * ((t + t_end) as f64);
                        } else {
                            let y0 = cmndf[t - 1];
                            let y1 = v;
                            let y2 = cmndf[t + 1];
                            let denom = y0 - 2.0 * y1 + y2;
                            let delta = if denom.abs() > 1e-12 {
                                (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5)
                            } else {
                                0.0
                            };
                            found_tau = (t as f64) + delta;
                        }
                        break;
                    }
                    t = t_end + 1;
                } else {
                    let y0 = cmndf[t - 1];
                    let y1 = v;
                    let y2 = cmndf[t + 1];
                    let denom = y0 - 2.0 * y1 + y2;
                    let delta = if denom.abs() > 1e-12 {
                        (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5)
                    } else {
                        0.0
                    };
                    found_tau = (t as f64) + delta;
                    break;
                }
            } else {
                t += 1;
            }
        }

        if found_tau > 0.0 {
            let f0_val = sr_f / found_tau;
            if f0_val >= tol_low && f0_val <= tol_high {
                f0s[idx] = f0_val.clamp(fmin_hz, clamp_hi);
                voiced[idx] = true;
            }
        }
    }

    Ok((f0s, voiced))
}

/// Tuple représentant un maximum local circulaire :
/// `(center_idx, rep_start, rep_end, height, prominence)`.
pub type CircularPeak = (f64, usize, usize, f64, f64);

/// Différence finie saturée dans `[0, f64::MAX]` pour éviter `+inf` sur `[1e308, -1e308]`.
#[inline]
fn finite_prom(hi: f64, lo: f64) -> f64 {
    let d = hi - lo;
    if d.is_finite() {
        d.max(0.0)
    } else {
        f64::MAX
    }
}

/// Détecte les maxima locaux circulaires sur S^1 (avec centrage des plateaux)
/// et calcule leur proéminence topologique exacte en temps O(N) par pile monotone.
pub fn circular_local_maxima_prominence_core(y: &[f64]) -> Result<Vec<CircularPeak>, String> {
    let n = y.len();
    if n < 3 {
        return Ok(Vec::new());
    }

    let mut global_min = f64::INFINITY;
    let mut global_max = f64::NEG_INFINITY;
    for &v in y {
        if !v.is_finite() {
            return Err("density ne doit contenir que des valeurs finies.".into());
        }
        if v < global_min {
            global_min = v;
        }
        if v > global_max {
            global_max = v;
        }
    }

    let scale = global_max.abs().max(global_min.abs());
    if global_max == global_min || (global_max - global_min) <= 1e-15 * scale {
        return Ok(Vec::new());
    }

    // Point de transition pour dérouler S^1 sans couper de plateau
    let mut start_rot = 0_usize;
    for i in 0..n {
        let prev = if i == 0 { n - 1 } else { i - 1 };
        if y[i] != y[prev] {
            start_rot = i;
            break;
        }
    }

    let mut yr = Vec::with_capacity(n);
    yr.extend_from_slice(&y[start_rot..]);
    yr.extend_from_slice(&y[..start_rot]);

    // Segments contigus de valeurs égales
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut run_start = 0_usize;
    for i in 1..n {
        if yr[i] != yr[i - 1] {
            runs.push((run_start, i - 1));
            run_start = i;
        }
    }
    runs.push((run_start, n - 1));

    let r_len = runs.len();
    if r_len < 2 {
        return Ok(Vec::new());
    }

    // Dérouler les segments à partir d'un maximum global pour réduire S^1 à 1D sans bord
    let mut r_max = 0_usize;
    for (idx, &(a, _)) in runs.iter().enumerate() {
        if yr[a] == global_max {
            r_max = idx;
            break;
        }
    }

    let mut u_heights = Vec::with_capacity(r_len + 1);
    for k in 0..r_len {
        let orig_r = (r_max + k) % r_len;
        u_heights.push(yr[runs[orig_r].0]);
    }
    u_heights.push(global_max);

    // Passe gauche O(R) : min sur l'arc depuis le plus proche segment strictement supérieur à gauche
    let mut left_min = vec![global_min; r_len];
    let mut stack: Vec<(f64, f64)> = Vec::with_capacity(r_len);
    for k in 0..r_len {
        let h = u_heights[k];
        let mut acc_min = h;
        while let Some(&(top_h, top_m)) = stack.last() {
            if top_h <= h {
                stack.pop();
                if top_m < acc_min {
                    acc_min = top_m;
                }
            } else {
                break;
            }
        }
        left_min[k] = acc_min;
        stack.push((h, acc_min));
    }

    // Passe droite O(R) : min sur l'arc vers le plus proche segment strictement supérieur à droite
    let mut right_min = vec![global_min; r_len];
    stack.clear();
    for k in (0..=r_len).rev() {
        let h = u_heights[k];
        let mut acc_min = h;
        while let Some(&(top_h, top_m)) = stack.last() {
            if top_h <= h {
                stack.pop();
                if top_m < acc_min {
                    acc_min = top_m;
                }
            } else {
                break;
            }
        }
        if k < r_len {
            right_min[k] = acc_min;
        }
        stack.push((h, acc_min));
    }

    // Stockage par indice de run d'origine pour préserver strictement l'ordre de sortie
    let mut prom_by_run: Vec<Option<f64>> = vec![None; r_len];
    for k in 0..r_len {
        let orig_r = (r_max + k) % r_len;
        let (a, b) = runs[orig_r];
        let val = yr[a];
        let left_val = yr[(a + n - 1) % n];
        let right_val = yr[(b + 1) % n];
        if val > left_val && val > right_val {
            let prom = if val >= global_max {
                finite_prom(val, global_min)
            } else {
                finite_prom(val, left_min[k].max(right_min[k]))
            };
            prom_by_run[orig_r] = Some(prom);
        }
    }

    let mut results = Vec::new();
    for (orig_r, &(a, b)) in runs.iter().enumerate() {
        if let Some(prom) = prom_by_run[orig_r] {
            let val = yr[a];
            let center_idx = ((start_rot as f64) + 0.5 * ((a + b) as f64)) % (n as f64);
            let rep_start = (start_rot + a) % n;
            let rep_end = (start_rot + b) % n;
            results.push((center_idx, rep_start, rep_end, val, prom));
        }
    }

    Ok(results)
}

/// Calcule les comptes HPCP harmoniques (`counts` sur `n_bins` et `active_frame_count`)
/// par STFT haute résolution (`rustfft`), filtrage par platitude spectrale, pics locaux
/// raffinés paraboliquement en log-amplitude et splatting linéaire circulaire.
#[allow(clippy::too_many_arguments)]
pub fn compute_hpcp_counts_core(
    signal: &[f64],
    sr: usize,
    ref_hz: f64,
    n_fft: usize,
    hop_length: usize,
    fmin_hz: f64,
    fmax_hz: f64,
    step_cents: f64,
    n_bins: usize,
    n_harmonics: usize,
    harmonic_decay: f64,
) -> Result<(Vec<f64>, usize), String> {
    if sr == 0
        || !(512..=MAX_N_FFT).contains(&n_fft)
        || hop_length == 0
        || !(3..=MAX_N_BINS).contains(&n_bins)
    {
        return Err("Paramètres HPCP invalides (sr, n_fft, hop_length, n_bins).".into());
    }
    let sr_f = sr as f64;
    let nyq_upper = (sr_f / 2.0) * (1.0 - 1e-9);
    let clamp_hi = fmax_hz.min(nyq_upper);
    if !(ref_hz.is_finite()
        && ref_hz > 0.0
        && fmin_hz.is_finite()
        && fmax_hz.is_finite()
        && step_cents.is_finite()
        && step_cents >= 0.02
        && ((n_bins as f64) * step_cents - 1200.0).abs() <= 1e-6
        && harmonic_decay.is_finite()
        && harmonic_decay > 0.0
        && harmonic_decay <= 1.0
        && fmin_hz > 0.0
        && fmin_hz < clamp_hi
        && fmax_hz < sr_f / 2.0)
    {
        return Err("Paramètres flottants HPCP hors bornes ou non finis.".into());
    }
    if !(1..=32).contains(&n_harmonics) {
        return Err("n_harmonics doit être compris entre 1 et 32.".into());
    }

    let mut counts = Vec::new();
    counts
        .try_reserve_exact(n_bins)
        .map_err(|_| "Allocation mémoire refusée pour counts HPCP.".to_string())?;
    counts.resize(n_bins, 0.0_f64);
    if signal.len() < n_fft {
        return Ok((counts, 0));
    }

    let n_frames = (signal.len() - n_fft) / hop_length + 1;
    let inv_n = 1.0 / (n_fft as f64);
    let tiny_floor = f64::MIN_POSITIVE;

    // Passe 1 : masquage NaN/Inf par trame et pic centré global via raw_scale local
    let mut valid_frames = Vec::with_capacity(n_frames);
    let mut global_centered_peak = 0.0_f64;
    for idx in 0..n_frames {
        let start = idx * hop_length;
        let frame = &signal[start..start + n_fft];
        let mut raw_scale = 0.0_f64;
        let mut all_finite = true;
        for &v in frame {
            if !v.is_finite() {
                all_finite = false;
                break;
            }
            let av = v.abs();
            if av > raw_scale {
                raw_scale = av;
            }
        }
        if !all_finite {
            continue;
        }
        valid_frames.push(idx);
        if raw_scale == 0.0 {
            continue;
        }
        let mut sum_s = 0.0_f64;
        for &v in frame {
            sum_s += v / raw_scale;
        }
        let mean_s = sum_s * inv_n;
        let mut peak_s = 0.0_f64;
        for &v in frame {
            let c = (v / raw_scale - mean_s).abs();
            if c > peak_s {
                peak_s = c;
            }
        }
        let peak_abs = if peak_s <= f64::MAX / raw_scale {
            peak_s * raw_scale
        } else {
            f64::MAX
        };
        if peak_abs.is_finite() && peak_abs > global_centered_peak {
            global_centered_peak = peak_abs;
        }
    }

    if !global_centered_peak.is_finite() || global_centered_peak <= 0.0 {
        return Ok((counts, 0));
    }
    let silence_floor = (global_centered_peak * 1e-6).max(tiny_floor);

    let k_min = ((fmin_hz * (n_fft as f64) / sr_f).floor() as usize).max(1);
    let k_max = ((fmax_hz * (n_fft as f64) / sr_f).ceil() as usize).min(n_fft / 2 - 1);
    if k_max < k_min {
        return Ok((counts, 0));
    }

    // Fenêtre de Hann (identique à np.hanning(n_fft))
    let denom_win = (n_fft - 1) as f64;
    let window: Vec<f64> = (0..n_fft)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * (i as f64) / denom_win).cos())
        .collect();

    let harmonic_weights: Vec<f64> = (0..n_harmonics)
        .map(|h| harmonic_decay.powi(h as i32))
        .collect();
    let log2_ref = ref_hz.log2();
    let bin_to_hz = sr_f / (n_fft as f64);
    let band_len = (k_max - k_min + 1) as f64;
    let min_cand_hz = fmin_hz * 0.5;

    let mut planner = FftPlanner::<f64>::new();
    let fft_fwd = planner.plan_fft_forward(n_fft);
    let mut fft_buf = vec![Complex::new(0.0_f64, 0.0_f64); n_fft];
    let mut scratch = vec![Complex::new(0.0_f64, 0.0_f64); fft_fwd.get_inplace_scratch_len()];
    let mut mag = vec![0.0_f64; n_fft / 2 + 1];

    let mut active_frame_count = 0_usize;

    for &idx in &valid_frames {
        let start = idx * hop_length;
        let frame = &signal[start..start + n_fft];

        let mut raw_scale = 0.0_f64;
        for &v in frame {
            let av = v.abs();
            if av > raw_scale {
                raw_scale = av;
            }
        }
        if raw_scale == 0.0 {
            continue;
        }

        let mut sum_s = 0.0_f64;
        for &v in frame {
            sum_s += v / raw_scale;
        }
        let mean_s = sum_s * inv_n;

        let mut peak_s = 0.0_f64;
        for &v in frame {
            let c = (v / raw_scale - mean_s).abs();
            if c > peak_s {
                peak_s = c;
            }
        }
        let peak_abs = if peak_s <= f64::MAX / raw_scale {
            peak_s * raw_scale
        } else {
            f64::MAX
        };
        if !peak_abs.is_finite() || peak_abs < silence_floor || peak_s <= 0.0 {
            continue;
        }

        for j in 0..n_fft {
            let norm_v = (frame[j] / raw_scale - mean_s) / peak_s;
            fft_buf[j] = Complex::new(norm_v * window[j], 0.0);
        }
        fft_fwd.process_with_scratch(&mut fft_buf, &mut scratch);

        for (k, slot) in mag.iter_mut().enumerate().take(k_max + 2).skip(k_min - 1) {
            // norm_v est borné dans [-1, 1] : norm_sqr <= n_fft^2 <= 2^40 (sans débordement) et vectorisable
            *slot = fft_buf[k].norm_sqr().sqrt();
        }

        // Platitude spectrale (entropie de Wiener) + maximum de bande
        let mut sum_power = 0.0_f64;
        let mut sum_log_power = 0.0_f64;
        let mut frame_max = 0.0_f64;
        for &m in &mag[k_min..=k_max] {
            let p = m * m;
            sum_power += p;
            sum_log_power += (p + 1e-30).ln();
            if m > frame_max {
                frame_max = m;
            }
        }
        let mean_power = sum_power / band_len;
        if mean_power <= 0.0 || frame_max <= 0.0 {
            continue;
        }
        let flatness = (sum_log_power / band_len).exp() / (mean_power + 1e-30);
        if flatness > 0.35 {
            continue;
        }

        let peak_thresh = 0.08 * frame_max;
        let denom_mag = frame_max.max(1e-12);
        let mut frame_contributed = false;

        for k in k_min..=k_max {
            let m_cur = mag[k];
            let m_left = mag[k - 1];
            let m_right = mag[k + 1];
            if !(m_cur > m_left && m_cur >= m_right && m_cur >= peak_thresh) {
                continue;
            }

            let y0 = m_left.max(1e-12).ln();
            let y1 = m_cur.max(1e-12).ln();
            let y2 = m_right.max(1e-12).ln();
            let denom = y0 - 2.0 * y1 + y2;
            let delta = if denom.abs() > 1e-12 {
                (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5)
            } else {
                0.0
            };

            let freq = ((k as f64) + delta) * bin_to_hz;
            let base_w = (m_cur / denom_mag).sqrt();

            for (h_idx, &hw) in harmonic_weights.iter().enumerate() {
                let cf = freq / ((h_idx + 1) as f64);
                if cf < min_cand_hz {
                    continue;
                }
                frame_contributed = true;
                let cw = base_w * hw;
                let mut cents_mod = (1200.0 * (cf.log2() - log2_ref)).rem_euclid(1200.0);
                if cents_mod >= 1200.0 {
                    cents_mod = 0.0;
                }
                let pos_bin = cents_mod / step_cents;
                let fl = pos_bin.floor();
                let frac = pos_bin - fl;
                let i0 = (fl as usize) % n_bins;
                let i1 = (i0 + 1) % n_bins;
                counts[i0] += cw * (1.0 - frac);
                counts[i1] += cw * frac;
            }
        }

        if frame_contributed {
            active_frame_count += 1;
        }
    }

    Ok((counts, active_frame_count))
}

/// Calcule une STFT complexe unilatérale fenêtrée Hann (`n_frames x (n_fft/2 + 1)`)
/// en Rust pur (`rustfft`), zéro allocation par trame.
pub fn stft_hann_rfft_core(
    signal: &[f64],
    n_fft: usize,
    hop_length: usize,
    win_length: usize,
) -> Result<(Vec<Complex<f64>>, usize, usize), String> {
    if !(2..=MAX_N_FFT).contains(&n_fft) || hop_length == 0 || win_length == 0 || win_length > n_fft {
        return Err(
            "Paramètres STFT invalides (2 <= n_fft <= 1048576, hop >= 1, 1 <= win_length <= n_fft)."
                .into(),
        );
    }
    if !signal.iter().all(|v| v.is_finite()) {
        return Err("signal ne doit contenir que des valeurs finies.".into());
    }
    let n_bins = n_fft / 2 + 1;
    if signal.len() < win_length {
        return Ok((Vec::new(), 0, n_bins));
    }
    let n_frames = 1 + (signal.len() - win_length) / hop_length;
    let total_elems = n_frames
        .checked_mul(n_bins)
        .ok_or_else(|| "Débordement taille STFT.".to_string())?;

    let mut out = Vec::new();
    out.try_reserve_exact(total_elems)
        .map_err(|_| "Allocation mémoire refusée pour la STFT.".to_string())?;

    let window: Vec<f64> = if win_length == 1 {
        vec![1.0]
    } else {
        let denom = (win_length - 1) as f64;
        (0..win_length)
            .map(|i| 0.5 - 0.5 * (2.0 * PI * (i as f64) / denom).cos())
            .collect()
    };

    let mut planner = FftPlanner::<f64>::new();
    let fft_fwd = planner.plan_fft_forward(n_fft);
    let mut fft_buf = vec![Complex::new(0.0_f64, 0.0_f64); n_fft];
    let mut scratch = vec![Complex::new(0.0_f64, 0.0_f64); fft_fwd.get_inplace_scratch_len()];

    for f in 0..n_frames {
        let start = f * hop_length;
        let frame = &signal[start..start + win_length];
        let mut frame_scale = 0.0_f64;
        for &v in frame {
            let av = v.abs();
            if av > frame_scale {
                frame_scale = av;
            }
        }
        let needs_prescale = frame_scale > 1e100;
        let inv_scale = if needs_prescale { 1.0 / frame_scale } else { 1.0 };
        for j in 0..win_length {
            fft_buf[j] = Complex::new((frame[j] * inv_scale) * window[j], 0.0);
        }
        for z in &mut fft_buf[win_length..n_fft] {
            *z = Complex::new(0.0, 0.0);
        }
        fft_fwd.process_with_scratch(&mut fft_buf, &mut scratch);
        if needs_prescale {
            for z in &fft_buf[..n_bins] {
                let re = (z.re * frame_scale).clamp(-f64::MAX, f64::MAX);
                let im = (z.im * frame_scale).clamp(-f64::MAX, f64::MAX);
                out.push(Complex::new(re, im));
            }
        } else {
            out.extend_from_slice(&fft_buf[..n_bins]);
        }
    }

    Ok((out, n_frames, n_bins))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn test_track_f0_pure_sine() {
        let sr = 22050_usize;
        let freq = 440.0_f64;
        let n = sr; // 1 seconde
        let sig: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * freq * (i as f64) / (sr as f64)).sin())
            .collect();
        let (f0s, voiced) = track_f0_cmndf_core(&sig, sr, 2048, 512, 65.0, 1200.0, 0.15).unwrap();
        assert!(!f0s.is_empty());
        let voiced_f0s: Vec<f64> = f0s
            .iter()
            .zip(voiced.iter())
            .filter_map(|(&f, &v)| if v { Some(f) } else { None })
            .collect();
        assert!(voiced_f0s.len() > f0s.len() / 2);
        for f in voiced_f0s {
            assert!((f - freq).abs() < 1.0, "f0={f} trop loin de {freq}");
        }
    }

    #[test]
    fn test_track_f0_extreme_scales_and_nan() {
        let sr = 22050_usize;
        let freq = 220.0_f64;
        let n = 4096_usize;
        for scale in [1e-30_f64, 1e308_f64] {
            let mut sig: Vec<f64> = (0..n)
                .map(|i| scale * (2.0 * PI * freq * (i as f64) / (sr as f64)).sin())
                .collect();
            sig[0] = f64::NAN;
            let (f0s, voiced) =
                track_f0_cmndf_core(&sig, sr, 1024, 512, 80.0, 1200.0, 0.15).unwrap();
            assert!(!voiced[0], "La trame avec NaN doit être masquée");
            assert!(voiced.iter().skip(2).any(|&v| v));
            for (&f, &v) in f0s.iter().zip(voiced.iter()).skip(2) {
                if v {
                    assert!((f - freq).abs() < 1.5, "scale={scale}, f0={f}");
                }
            }
        }
    }

    #[test]
    fn test_circular_prominence_plateau() {
        let y = [1.0, 5.0, 5.0, 2.0, 0.0, 3.0, 2.0, 1.0];
        let res = circular_local_maxima_prominence_core(&y).unwrap();
        assert_eq!(res.len(), 2);
        // Premier pic : plateau [1, 2], centre 1.5, hauteur 5.0, proéminence 5.0 - 0.0 = 5.0
        assert!((res[0].0 - 1.5).abs() < 1e-12);
        assert_eq!(res[0].1, 1);
        assert_eq!(res[0].2, 2);
        assert!((res[0].4 - 5.0).abs() < 1e-12);
        // Second pic : bin 5, hauteur 3.0, proéminence 3.0 - max(0.0, 1.0) = 2.0
        assert!((res[1].0 - 5.0).abs() < 1e-12);
        assert!((res[1].4 - 2.0).abs() < 1e-12);
    }

    #[test]
    fn test_smooth_f0_median_vibrato_and_jump() {
        let mut f0 = vec![220.0; 24];
        for (i, slot) in f0.iter_mut().enumerate().take(12) {
            let cents = 40.0 * (2.0 * PI * (i as f64) / 8.0).sin();
            *slot = 220.0 * (cents / 1200.0_f64).exp2();
        }
        for v in &mut f0[12..24] {
            *v = 330.0;
        }
        let mask = vec![true; 24];
        let out = smooth_f0_median_core(&f0, &mask, 9, 80.0).unwrap();
        assert!((out[5] - 220.0).abs() < 2.0, "out[5]={}", out[5]);
        assert!((out[18] - 330.0).abs() < 1e-9);
    }

    #[test]
    fn test_redteam_dsp_guards_and_on_prominence() {
        // 1. MAX_N_FFT rejeté sur STFT, YIN, HPCP
        assert!(stft_hann_rfft_core(&[0.0; 10], 1 << 60, 512, 1024).is_err());
        assert!(track_f0_cmndf_core(&[0.0; 10], 22050, MAX_N_FFT + 1, 512, 65.0, 1200.0, 0.15).is_err());
        assert!(compute_hpcp_counts_core(
            &[0.0; 10], 22050, 220.0, MAX_N_FFT + 1, 512, 80.0, 2400.0, 5.0, 240, 4, 0.55
        ).is_err());

        // 2. fmin proche de Nyquist ne panique pas dans clamp()
        let sig = vec![0.1; 4096];
        let nyq = 11025.0_f64;
        assert!(track_f0_cmndf_core(
            &sig,
            22050,
            2048,
            512,
            nyq * (1.0 - 1e-10),
            nyq * (1.0 - 1e-11),
            0.15,
        )
        .is_err());

        // 3. Prominence O(N) : échelles extrêmes finies + rapidité sur N=24_000
        let ext = [1e308, -1e308, 0.0];
        let p_ext = circular_local_maxima_prominence_core(&ext).unwrap();
        assert_eq!(p_ext.len(), 1);
        assert!(p_ext[0].4.is_finite());

        let tiny = [0.0, 1e-100, 0.0, 0.0];
        let p_tiny = circular_local_maxima_prominence_core(&tiny).unwrap();
        assert_eq!(p_tiny.len(), 1);
        assert!((p_tiny[0].4 - 1e-100).abs() < 1e-112);

        let big: Vec<f64> = (0..24_000)
            .map(|i| if i % 2 == 0 { 1.0 + (i % 7) as f64 } else { 0.0 })
            .collect();
        let t0 = std::time::Instant::now();
        let p_big = circular_local_maxima_prominence_core(&big).unwrap();
        assert_eq!(p_big.len(), 12_000);
        assert!(t0.elapsed().as_millis() < 200, "prominence O(N) trop lente");
    }
}
