// SPDX-License-Identifier: AGPL-3.0-or-later
//! Primitives DSP avancées (P1 à P3) pour frugal-dsp :
//! - P1 : `track_f0_pyin_viterbi_core` — suivi F0 multi-candidats CMNDF + décodage Viterbi O(T*K^2)
//!   en espace log2 pour éliminer les erreurs d'octave.
//! - P2 : `hpss_harmonic_mask_core` — séparation Harmonique/Percussif par médian 1D séparable
//!   (masque souple de Wiener).
//! - P3 : `reassigned_stft_freqs_core` — spectrogramme réassigné (Auger & Flandrin 1995) via
//!   fenêtre de Hann et sa dérivée analytique (précision fréquentielle sub-cent).

use std::f64::consts::PI;

use rustfft::{num_complex::Complex, FftPlanner};

use crate::dsp::MAX_N_FFT;

const K_CANDIDATES: usize = 3;
const N_STATES: usize = K_CANDIDATES + 1; // 0..K-1 = candidats F0, K = état non-voisé

/// P1 : Suivi F0 probabiliste pYIN-Lite (K=3 candidats CMNDF + Viterbi en espace log2).
#[allow(clippy::too_many_arguments)]
pub fn track_f0_pyin_viterbi_core(
    signal: &[f64],
    sr: usize,
    frame_length: usize,
    hop_length: usize,
    fmin_hz: f64,
    fmax_hz: f64,
    yin_threshold: f64,
) -> Result<(Vec<f64>, Vec<bool>), String> {
    if sr == 0 || !(64..=MAX_N_FFT).contains(&frame_length) || hop_length == 0 {
        return Err(
            "Paramètres invalides (sr > 0, 64 <= frame_length <= 1048576, hop_length >= 1)."
                .into(),
        );
    }
    let sr_f = sr as f64;
    let nyq_upper = (sr_f / 2.0) * (1.0 - 1e-9);
    let clamp_hi = fmax_hz.min(nyq_upper);
    if !(fmin_hz.is_finite()
        && fmax_hz.is_finite()
        && yin_threshold.is_finite()
        && fmin_hz > 0.0
        && fmin_hz < clamp_hi
        && fmax_hz < sr_f / 2.0
        && yin_threshold > 0.0
        && yin_threshold < 1.0)
    {
        return Err("Contraintes requises : 0 < fmin_hz < fmax_hz < sr/2 et yin_threshold dans (0, 1).".into());
    }
    let w = frame_length / 2;
    let min_periods_ceil = (sr_f / fmin_hz).ceil();
    if !min_periods_ceil.is_finite() || (w as f64) <= min_periods_ceil + 2.0 {
        return Err("frame_length trop court pour fmin_hz à ce sr.".into());
    }
    if signal.len() < frame_length {
        return Ok((Vec::new(), Vec::new()));
    }

    let n_frames = (signal.len() - frame_length) / hop_length + 1;
    let tau_min = ((sr_f / fmax_hz).floor() as usize).max(2);
    let tau_max = ((sr_f / fmin_hz).ceil() as usize).min(w - 1);
    let tau_eval_max = (tau_max + 1).min(w - 1);
    if tau_eval_max <= tau_min.saturating_add(1) {
        return Ok((vec![0.0; n_frames], vec![false; n_frames]));
    }

    // Passe 1 : pic global fini après retrait DC normalisé
    let inv_n = 1.0 / (frame_length as f64);
    let mut global_peak = 0.0_f64;
    let mut frame_finite = vec![false; n_frames];
    for (idx, is_fin) in frame_finite.iter_mut().enumerate() {
        let start = idx * hop_length;
        let frame = &signal[start..start + frame_length];
        let mut raw_scale = 0.0_f64;
        let mut ok = true;
        for &v in frame {
            if !v.is_finite() {
                ok = false;
                break;
            }
            let av = v.abs();
            if av > raw_scale {
                raw_scale = av;
            }
        }
        if !ok {
            continue;
        }
        *is_fin = true;
        if raw_scale == 0.0 {
            continue;
        }
        let mean_s: f64 = frame.iter().map(|&v| v / raw_scale).sum::<f64>() * inv_n;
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
        if peak_abs.is_finite() && peak_abs > global_peak {
            global_peak = peak_abs;
        }
    }
    if !global_peak.is_finite() || global_peak <= 0.0 {
        return Ok((vec![0.0; n_frames], vec![false; n_frames]));
    }
    let silence_floor = (global_peak * 1e-6).max(f64::MIN_POSITIVE);
    let tol_low = fmin_hz * 0.995;
    let tol_high = (fmax_hz * 1.005).min(nyq_upper);

    // Extraction des K meilleurs candidats (f0_hz, cmndf_val) par trame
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
        fft_fwd.get_inplace_scratch_len().max(fft_inv.get_inplace_scratch_len())
    ];
    let mut cmndf = vec![1.0_f64; tau_eval_max + 1];

    // cand_f0[t][k] = 0.0 si absent ; cand_emit[t][k] = coût d'émission (f64::INFINITY si absent)
    let mut cand_f0 = vec![[0.0_f64; K_CANDIDATES]; n_frames];
    let mut cand_emit = vec![[f64::INFINITY; N_STATES]; n_frames];
    let mut local_mins: Vec<(f64, f64)> = Vec::with_capacity(16);

    for idx in 0..n_frames {
        // Coût par défaut de l'état non-voisé
        cand_emit[idx][K_CANDIDATES] = yin_threshold * 1.15;
        if !frame_finite[idx] {
            cand_emit[idx][K_CANDIDATES] = 0.0;
            continue;
        }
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
            cand_emit[idx][K_CANDIDATES] = 0.0;
            continue;
        }
        let mean_s: f64 = frame.iter().map(|&v| v / raw_scale).sum::<f64>() * inv_n;
        let mut peak_s = 0.0_f64;
        for (j, &v) in frame.iter().enumerate() {
            let c = v / raw_scale - mean_s;
            f_norm[j] = c;
            let ac = c.abs();
            if ac > peak_s {
                peak_s = ac;
            }
        }
        let peak_abs = if peak_s <= f64::MAX / raw_scale {
            peak_s * raw_scale
        } else {
            f64::MAX
        };
        if !peak_abs.is_finite() || peak_abs < silence_floor || peak_s <= 0.0 {
            cand_emit[idx][K_CANDIDATES] = 0.0;
            continue;
        }

        let inv_peak = 1.0 / peak_s;
        let mut sum_sq = 0.0_f64;
        csum[0] = 0.0;
        for j in 0..frame_length {
            let x = f_norm[j] * inv_peak;
            f_norm[j] = x;
            sum_sq += x * x;
            csum[j + 1] = sum_sq;
        }
        if (sum_sq * inv_n).sqrt() < 1e-6 {
            cand_emit[idx][K_CANDIDATES] = 0.0;
            continue;
        }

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

        let energy_x = csum[w];
        let cum_floor = 1e-12 * energy_x.max(1e-30);
        cmndf[0] = 1.0;
        let mut cum = 0.0_f64;
        for tau in 1..=tau_eval_max {
            let acf = buf_full[tau].re * inv_fft_len;
            let diff = (energy_x + (csum[w + tau] - csum[tau]) - 2.0 * acf).max(0.0);
            cum += diff;
            cmndf[tau] = if cum > cum_floor {
                diff * (tau as f64) / cum
            } else {
                1.0
            };
        }

        // Collecter tous les minima locaux CMNDF (avec gestion de plateaux) sous cand_thresh
        let cand_thresh = (yin_threshold * 2.0).max(yin_threshold).min(0.95);
        let strong_sub_thresh = (0.5 * yin_threshold).max(1e-3);
        local_mins.clear();
        let mut t = tau_min;
        while t <= tau_max {
            let v = cmndf[t];
            if v < cand_thresh && v < cmndf[t - 1] {
                let mut t_end = t;
                while t_end < tau_max && cmndf[t_end + 1] == v {
                    t_end += 1;
                }
                if cmndf[t_end + 1] > v {
                    let refined_tau = if t_end > t {
                        0.5 * ((t + t_end) as f64)
                    } else {
                        let y0 = cmndf[t - 1];
                        let y2 = cmndf[t + 1];
                        let denom = y0 - 2.0 * v + y2;
                        let delta = if denom.abs() > 1e-12 {
                            (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5)
                        } else {
                            0.0
                        };
                        (t as f64) + delta
                    };
                    if refined_tau > 0.0 {
                        let raw_f0 = sr_f / refined_tau;
                        if raw_f0 >= tol_low && raw_f0 <= tol_high {
                            let f0_val = raw_f0.clamp(fmin_hz, clamp_hi);
                            // Biais sous-harmonique calibré : pénalise 2*T0 / 3*T0 si la sous-période est déjà très périodique
                            let mut subharm_pen =
                                0.02 * yin_threshold * (refined_tau / (tau_max as f64));
                            for div in [2_usize, 3_usize] {
                                let sub_tau = (refined_tau / (div as f64)).round() as usize;
                                if sub_tau >= tau_min
                                    && sub_tau <= tau_max
                                    && cmndf[sub_tau] < strong_sub_thresh
                                {
                                    subharm_pen += 0.25;
                                    break;
                                }
                            }
                            local_mins.push((v + subharm_pen, f0_val));
                        }
                    }
                    t = t_end + 1;
                    continue;
                }
                t = t_end + 1;
            } else {
                t += 1;
            }
        }
        local_mins.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (k, &(cm_val, f0_val)) in local_mins.iter().take(K_CANDIDATES).enumerate() {
            cand_f0[idx][k] = f0_val;
            cand_emit[idx][k] = cm_val;
        }
    }

    // Décodage Viterbi O(T * N_STATES^2) en espace log2 (normalisé par trame anti-overflow)
    let mut dp = vec![[f64::INFINITY; N_STATES]; n_frames];
    let mut backptr = vec![[K_CANDIDATES; N_STATES]; n_frames];
    dp[0] = cand_emit[0];
    let min0 = dp[0]
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::INFINITY, f64::min);
    if min0.is_finite() {
        for v in &mut dp[0] {
            if v.is_finite() {
                *v -= min0;
            }
        }
    }

    let switch_penalty = 0.08_f64;
    let pitch_jump_weight = 0.35_f64; // coût par octave de saut entre trames adjacentes

    for t in 1..n_frames {
        let mut row_min = f64::INFINITY;
        for cur in 0..N_STATES {
            let emit = cand_emit[t][cur];
            if !emit.is_finite() {
                continue;
            }
            let mut best_cost = f64::INFINITY;
            let mut best_prev = K_CANDIDATES;
            for prev in 0..N_STATES {
                let prev_cost = dp[t - 1][prev];
                if !prev_cost.is_finite() {
                    continue;
                }
                let trans = match (prev < K_CANDIDATES, cur < K_CANDIDATES) {
                    (true, true) => {
                        let f_prev = cand_f0[t - 1][prev];
                        let f_cur = cand_f0[t][cur];
                        let oct_diff = (f_cur.log2() - f_prev.log2()).abs();
                        // Pénalité linéaire en log2-fréquence bornée à 2 octaves
                        pitch_jump_weight * oct_diff.min(2.0)
                    }
                    (false, false) => 0.0,
                    _ => switch_penalty,
                };
                let total = prev_cost + trans + emit;
                if total < best_cost {
                    best_cost = total;
                    best_prev = prev;
                }
            }
            dp[t][cur] = best_cost;
            backptr[t][cur] = best_prev;
            if best_cost < row_min {
                row_min = best_cost;
            }
        }
        if row_min.is_finite() {
            for v in &mut dp[t] {
                if v.is_finite() {
                    *v -= row_min;
                }
            }
        }
    }

    // Backtracking
    let mut best_last = K_CANDIDATES;
    let mut best_last_cost = f64::INFINITY;
    for (s, &cost) in dp[n_frames - 1].iter().enumerate() {
        if cost < best_last_cost {
            best_last_cost = cost;
            best_last = s;
        }
    }

    let mut f0s = vec![0.0_f64; n_frames];
    let mut voiced = vec![false; n_frames];
    let mut state = best_last;
    for t in (0..n_frames).rev() {
        if state < K_CANDIDATES && cand_f0[t][state] > 0.0 {
            f0s[t] = cand_f0[t][state];
            voiced[t] = true;
        }
        state = backptr[t][state];
    }

    Ok((f0s, voiced))
}

/// Médiane exacte en temps linéaire `O(m)` via `select_nth_unstable_by` (zéro allocation).
#[inline]
fn median_in_place(buf: &mut [f64]) -> f64 {
    let m = buf.len();
    debug_assert!(m > 0);
    if m == 1 {
        return buf[0];
    }
    let mid = m / 2;
    let (left, med_ref, _) = buf.select_nth_unstable_by(mid, f64::total_cmp);
    let hi_val = *med_ref;
    if m % 2 == 1 {
        hi_val
    } else {
        let lo_val = left
            .iter()
            .copied()
            .max_by(f64::total_cmp)
            .unwrap_or(hi_val);
        lo_val + 0.5 * (hi_val - lo_val)
    }
}

/// P2 : Séparation Harmonique / Percussif (HPSS) par filtre médian 1D séparable.
/// Tuilage L1d sur l'axe temps (`B_TILE = 32`, `T_TILE = 64`) et fusion en place du ratio de
/// Wiener lors de la passe fréquence (1 seule matrice de sortie allouée au lieu de 3).
pub fn hpss_harmonic_mask_core(
    mag: &[f64],
    n_frames: usize,
    n_bins: usize,
    kernel_time: usize,
    kernel_freq: usize,
    power: f64,
) -> Result<Vec<f64>, String> {
    let total = n_frames
        .checked_mul(n_bins)
        .ok_or_else(|| "Débordement taille HPSS.".to_string())?;
    if n_frames == 0 || n_bins == 0 || mag.len() != total {
        return Err("Dimensions mag incohérentes pour HPSS.".into());
    }
    if kernel_time == 0 || kernel_freq == 0 || !power.is_finite() || power <= 0.0 || power > 100.0 {
        return Err("kernel_time >= 1, kernel_freq >= 1 et power dans (0, 100] requis.".into());
    }
    if !mag.iter().all(|v| v.is_finite() && *v >= 0.0) {
        return Err("mag doit contenir uniquement des réels finis >= 0.".into());
    }

    let ht = (kernel_time / 2).min(n_frames);
    let hf = (kernel_freq / 2).min(n_bins);

    // Tampon unique : stocke H (passe 1), puis est converti en place en masque de Wiener (passe 2)
    let mut mask = Vec::new();
    mask.try_reserve_exact(total)
        .map_err(|_| "Allocation mémoire refusée pour HPSS (mask).".to_string())?;
    mask.resize(total, 0.0_f64);

    let mut buf = Vec::with_capacity(
        (ht.saturating_mul(2).saturating_add(1).min(n_frames))
            .max(hf.saturating_mul(2).saturating_add(1).min(n_bins)),
    );

    // Passe 1 : filtre médian le long de l'axe temps, tuilé pour tenir dans le cache L1d
    const B_TILE: usize = 32;
    const T_TILE: usize = 64;
    if ht >= n_frames {
        // Cas limite (ex. kernel_time >= 2 * n_frames) : fenêtre [0, n_frames) identique pour tout t
        let mut tile_cols = vec![0.0_f64; B_TILE * n_frames];
        for b0 in (0..n_bins).step_by(B_TILE) {
            let bw = (n_bins - b0).min(B_TILE);
            for t in 0..n_frames {
                let row = &mag[t * n_bins + b0..t * n_bins + b0 + bw];
                for bi in 0..bw {
                    tile_cols[bi * n_frames + t] = row[bi];
                }
            }
            let mut col_meds = [0.0_f64; B_TILE];
            for bi in 0..bw {
                col_meds[bi] = median_in_place(&mut tile_cols[bi * n_frames..(bi + 1) * n_frames]);
            }
            for t in 0..n_frames {
                mask[t * n_bins + b0..t * n_bins + b0 + bw].copy_from_slice(&col_meds[..bw]);
            }
        }
    } else if ht <= 128 {
        // Régime standard (kernel_time <= 257) : tuilage 2D (T_TILE x B_TILE) dans le cache L1d
        let max_r_len = (T_TILE + 2 * ht).min(n_frames);
        let mut tile_in = vec![0.0_f64; B_TILE * max_r_len];
        let mut tile_out = vec![0.0_f64; T_TILE * B_TILE];

        for b0 in (0..n_bins).step_by(B_TILE) {
            let bw = (n_bins - b0).min(B_TILE);
            for t0 in (0..n_frames).step_by(T_TILE) {
                let t1 = (t0 + T_TILE).min(n_frames);
                let tw = t1 - t0;
                let r_lo = t0.saturating_sub(ht);
                let r_hi = t1.saturating_add(ht).min(n_frames);
                let r_len = r_hi - r_lo;

                // Lecture séquentielle par lignes (stride-1 sur bw bins) -> transposition en tuile L1d
                for tt in r_lo..r_hi {
                    let row = &mag[tt * n_bins + b0..tt * n_bins + b0 + bw];
                    let rel_t = tt - r_lo;
                    for bi in 0..bw {
                        tile_in[bi * r_len + rel_t] = row[bi];
                    }
                }

                // Médiane sur tranche 100 % contiguë en cache L1d
                for bi in 0..bw {
                    let col = &tile_in[bi * r_len..(bi + 1) * r_len];
                    for t in t0..t1 {
                        let lo = t.saturating_sub(ht) - r_lo;
                        let hi = t.saturating_add(ht).saturating_add(1).min(n_frames) - r_lo;
                        buf.clear();
                        buf.extend_from_slice(&col[lo..hi]);
                        tile_out[(t - t0) * bw + bi] = median_in_place(&mut buf);
                    }
                }

                // Écriture séquentielle par lignes dans mask
                for dt in 0..tw {
                    let dst = &mut mask[(t0 + dt) * n_bins + b0..(t0 + dt) * n_bins + b0 + bw];
                    dst.copy_from_slice(&tile_out[dt * bw..(dt + 1) * bw]);
                }
            }
        }
    } else {
        // Grand noyau (128 < ht < n_frames) : tuilage par bande étroite de 8 colonnes
        const B_WIDE: usize = 8;
        let mut tile_cols = vec![0.0_f64; B_WIDE * n_frames];
        let mut tile_res = vec![0.0_f64; B_WIDE * n_frames];
        for b0 in (0..n_bins).step_by(B_WIDE) {
            let bw = (n_bins - b0).min(B_WIDE);
            for t in 0..n_frames {
                let row = &mag[t * n_bins + b0..t * n_bins + b0 + bw];
                for bi in 0..bw {
                    tile_cols[bi * n_frames + t] = row[bi];
                }
            }
            for bi in 0..bw {
                let col = &tile_cols[bi * n_frames..(bi + 1) * n_frames];
                for t in 0..n_frames {
                    let lo = t.saturating_sub(ht);
                    let hi = t.saturating_add(ht).saturating_add(1).min(n_frames);
                    buf.clear();
                    buf.extend_from_slice(&col[lo..hi]);
                    tile_res[t * bw + bi] = median_in_place(&mut buf);
                }
            }
            for t in 0..n_frames {
                mask[t * n_bins + b0..t * n_bins + b0 + bw]
                    .copy_from_slice(&tile_res[t * bw..(t + 1) * bw]);
            }
        }
    }

    // Passe 2 : filtre médian le long de l'axe fréquence + fusion en place du masque de Wiener
    for t in 0..n_frames {
        let row = &mag[t * n_bins..(t + 1) * n_bins];
        let mask_row = &mut mask[t * n_bins..(t + 1) * n_bins];
        for (b, h_slot) in mask_row.iter_mut().enumerate() {
            let lo = b.saturating_sub(hf);
            let hi = b.saturating_add(hf).saturating_add(1).min(n_bins);
            buf.clear();
            buf.extend_from_slice(&row[lo..hi]);
            let p_val = median_in_place(&mut buf);
            let h_val = *h_slot;
            let m_scale = h_val.max(p_val);
            *h_slot = if m_scale > 0.0 {
                let hp = (h_val / m_scale).powf(power);
                let pp = (p_val / m_scale).powf(power);
                let denom = hp + pp;
                if denom > 0.0 && denom.is_finite() {
                    hp / denom
                } else {
                    0.5
                }
            } else {
                0.5
            };
        }
    }

    Ok(mask)
}

/// P3 : Spectrogramme réassigné (Auger & Flandrin 1995) sur fenêtre de Hann.
/// Retourne `(mag, inst_freq_hz, n_frames, n_bins)` à plat.
pub fn reassigned_stft_freqs_core(
    signal: &[f64],
    sr: usize,
    n_fft: usize,
    hop_length: usize,
) -> Result<(Vec<f64>, Vec<f64>, usize, usize), String> {
    if sr == 0 || !(64..=MAX_N_FFT).contains(&n_fft) || hop_length == 0 {
        return Err("sr > 0, 64 <= n_fft <= 1048576 et hop_length >= 1 requis.".into());
    }
    if !signal.iter().all(|v| v.is_finite()) {
        return Err("signal ne doit contenir que des valeurs finies.".into());
    }
    let n_bins = n_fft / 2 + 1;
    if signal.len() < n_fft {
        return Ok((Vec::new(), Vec::new(), 0, n_bins));
    }

    let n_frames = 1 + (signal.len() - n_fft) / hop_length;
    let total = n_frames
        .checked_mul(n_bins)
        .ok_or_else(|| "Débordement taille STFT réassignée.".to_string())?;

    let sr_f = sr as f64;
    let denom = (n_fft - 1) as f64;
    let two_pi = 2.0 * PI;
    let win_h: Vec<f64> = (0..n_fft)
        .map(|i| 0.5 - 0.5 * (two_pi * (i as f64) / denom).cos())
        .collect();
    // Dérivée analytique de la fenêtre de Hann par rapport à l'indice échantillon
    let win_dh: Vec<f64> = (0..n_fft)
        .map(|i| 0.5 * (two_pi / denom) * (two_pi * (i as f64) / denom).sin())
        .collect();

    let mut planner = FftPlanner::<f64>::new();
    let fft_fwd = planner.plan_fft_forward(n_fft);
    let mut buf_h = vec![Complex::new(0.0_f64, 0.0_f64); n_fft];
    let mut buf_dh = vec![Complex::new(0.0_f64, 0.0_f64); n_fft];
    let mut scratch = vec![Complex::new(0.0_f64, 0.0_f64); fft_fwd.get_inplace_scratch_len()];

    let mut mag_out = Vec::new();
    mag_out
        .try_reserve_exact(total)
        .map_err(|_| "Allocation mémoire refusée pour mag STFT réassignée.".to_string())?;
    let mut freq_out = Vec::new();
    freq_out
        .try_reserve_exact(total)
        .map_err(|_| "Allocation mémoire refusée pour freq STFT réassignée.".to_string())?;
    let bin_hz = sr_f / (n_fft as f64);

    for f in 0..n_frames {
        let start = f * hop_length;
        let frame = &signal[start..start + n_fft];
        let mut frame_scale = 0.0_f64;
        for &v in frame {
            let av = v.abs();
            if av > frame_scale {
                frame_scale = av;
            }
        }
        if frame_scale == 0.0 {
            for k in 0..n_bins {
                mag_out.push(0.0);
                freq_out.push((k as f64) * bin_hz);
            }
            continue;
        }

        let inv_scale = 1.0 / frame_scale;
        for j in 0..n_fft {
            let scaled = frame[j] * inv_scale;
            buf_h[j] = Complex::new(scaled * win_h[j], 0.0);
            buf_dh[j] = Complex::new(scaled * win_dh[j], 0.0);
        }
        fft_fwd.process_with_scratch(&mut buf_h, &mut scratch);
        fft_fwd.process_with_scratch(&mut buf_dh, &mut scratch);

        for k in 0..n_bins {
            let xh = buf_h[k];
            let xdh = buf_dh[k];
            let mag2_rel = xh.norm_sqr();
            let mag_rel = mag2_rel.sqrt();
            let mag = if mag_rel <= f64::MAX / frame_scale {
                mag_rel * frame_scale
            } else {
                f64::MAX
            };
            mag_out.push(mag);
            let base_hz = (k as f64) * bin_hz;
            if mag2_rel > 1e-24 {
                // omega_hat = omega - Im(X_Dh * conj(X_h) / |X_h|^2)
                let corr_rad = (xdh * xh.conj()).im / mag2_rel;
                if corr_rad.is_finite() {
                    let corr_hz = -(corr_rad / two_pi) * sr_f;
                    let inst_hz = (base_hz + corr_hz).clamp(0.0, sr_f * 0.5);
                    freq_out.push(inst_hz);
                } else {
                    freq_out.push(base_hz);
                }
            } else {
                freq_out.push(base_hz);
            }
        }
    }

    Ok((mag_out, freq_out, n_frames, n_bins))
}

/// Résultat de la réduction spectrale par trame en une passe (*Stream Fusion* L1d).
#[derive(Debug)]
pub struct StreamArtifactReduction {
    pub hf_env: Vec<f64>,
    pub lf_env: Vec<f64>,
    pub mean_power: Vec<f64>,
    pub hf_phase_coherence: f64,
    pub lf_phase_coherence: f64,
    pub hf_phase_anomaly: f64,
    pub hf_energy_ratio: f64,
    pub active_frame_count: usize,
}

/// P4 : Réduction spectrale en une passe (*Stream Fusion* L1d) pour la Question 2 MIR.
/// Calcule en un seul balayage FFT (zéro matrice STFT 2D matérialisée) les enveloppes
/// d'énergie HF/BF par trame active, le spectre de puissance moyen `mean_power` et la
/// cohérence de phase différentielle d'ordre 2 par tampon circulaire L1d de 3 trames.
#[allow(clippy::too_many_arguments)]
pub fn stream_artifact_spectral_core(
    signal: &[f64],
    sr: usize,
    n_fft: usize,
    hop_length: usize,
    win_length: usize,
    hf_low_hz: f64,
    hf_high_hz: f64,
    lf_low_hz: f64,
    lf_high_hz: f64,
    frame_step: usize,
    active_rms_ratio: f64,
    compute_phase: bool,
) -> Result<StreamArtifactReduction, String> {
    if sr == 0
        || !(2..=MAX_N_FFT).contains(&n_fft)
        || hop_length == 0
        || win_length == 0
        || win_length > n_fft
        || frame_step == 0
    {
        return Err(
            "Paramètres invalides (sr > 0, 2 <= n_fft <= 1048576, hop >= 1, 1 <= win_length <= n_fft, frame_step >= 1)."
                .into(),
        );
    }
    let sr_f = sr as f64;
    let nyq = 0.5 * sr_f;
    if !(hf_low_hz.is_finite()
        && hf_high_hz.is_finite()
        && lf_low_hz.is_finite()
        && lf_high_hz.is_finite()
        && active_rms_ratio.is_finite()
        && hf_low_hz > 0.0
        && hf_low_hz <= hf_high_hz
        && hf_high_hz <= nyq + 1e-9
        && lf_low_hz >= 0.0
        && lf_low_hz <= lf_high_hz
        && lf_high_hz <= nyq + 1e-9
        && (0.0..1.0).contains(&active_rms_ratio))
    {
        return Err("Bornes fréquentielles ou active_rms_ratio invalides pour Stream Fusion.".into());
    }

    let n_bins = n_fft / 2 + 1;
    let mut global_max_abs = 0.0_f64;
    for &v in signal {
        if !v.is_finite() {
            return Err("signal ne doit contenir que des valeurs finies.".into());
        }
        let av = v.abs();
        if av > global_max_abs {
            global_max_abs = av;
        }
    }

    let empty = || StreamArtifactReduction {
        hf_env: Vec::new(),
        lf_env: Vec::new(),
        mean_power: vec![0.0_f64; n_bins],
        hf_phase_coherence: 1.0,
        lf_phase_coherence: 1.0,
        hf_phase_anomaly: 0.0,
        hf_energy_ratio: 0.0,
        active_frame_count: 0,
    };

    if signal.len() < win_length || global_max_abs <= 0.0 {
        return Ok(empty());
    }

    let n_frames = 1 + (signal.len() - win_length) / hop_length;
    let window: Vec<f64> = if win_length == 1 {
        vec![1.0]
    } else {
        let denom = (win_length - 1) as f64;
        (0..win_length)
            .map(|i| 0.5 - 0.5 * (2.0 * PI * (i as f64) / denom).cos())
            .collect()
    };

    // Présélection des trames actives en domaine temporel (énergie fenêtrée Parseval, 0 FFT)
    let needs_prescale = global_max_abs > 1e100 || global_max_abs < 1e-100;
    let inv_scale = if needs_prescale {
        1.0 / global_max_abs
    } else {
        1.0
    };

    let mut frame_energies = Vec::new();
    frame_energies
        .try_reserve_exact(n_frames)
        .map_err(|_| "Allocation mémoire refusée pour les énergies de trame.".to_string())?;
    let mut max_energy = 0.0_f64;
    for f in 0..n_frames {
        let start = f * hop_length;
        let frame = &signal[start..start + win_length];
        let mut e = 0.0_f64;
        for j in 0..win_length {
            let xw = (frame[j] * inv_scale) * window[j];
            e += xw * xw;
        }
        frame_energies.push(e);
        if e > max_energy {
            max_energy = e;
        }
    }
    if !max_energy.is_finite() || max_energy <= 0.0 {
        return Ok(empty());
    }

    let energy_thresh = (active_rms_ratio * active_rms_ratio) * max_energy;
    let active_frame_count = frame_energies
        .iter()
        .filter(|&&e| e > energy_thresh)
        .count();
    if active_frame_count == 0 {
        return Ok(empty());
    }

    // Indices de bins HF [hf_low_hz, hf_high_hz] et BF [lf_low_hz, lf_high_hz)
    let n_fft_f = n_fft as f64;
    let mut hf_mask = vec![false; n_bins];
    let mut lf_mask = vec![false; n_bins];
    let mut hf_count = 0_usize;
    let mut lf_count = 0_usize;
    for k in 0..n_bins {
        let fk = ((k as f64) * sr_f) / n_fft_f;
        if fk >= hf_low_hz && fk <= hf_high_hz {
            hf_mask[k] = true;
            hf_count += 1;
        }
        if fk >= lf_low_hz && fk < lf_high_hz {
            lf_mask[k] = true;
            lf_count += 1;
        }
    }
    let phase_bins: Vec<usize> = if compute_phase {
        (0..n_bins).filter(|&k| hf_mask[k] || lf_mask[k]).collect()
    } else {
        Vec::new()
    };

    // Passe FFT unique en Stream Fusion L1d (aucune matrice STFT 2D allouée)
    let mut planner = FftPlanner::<f64>::new();
    let fft_fwd = planner.plan_fft_forward(n_fft);
    let mut fft_buf = vec![Complex::new(0.0_f64, 0.0_f64); n_fft];
    let mut scratch = vec![Complex::new(0.0_f64, 0.0_f64); fft_fwd.get_inplace_scratch_len()];

    let mut hf_env = Vec::new();
    hf_env
        .try_reserve_exact(active_frame_count)
        .map_err(|_| "Allocation mémoire refusée pour hf_env.".to_string())?;
    let mut lf_env = Vec::new();
    lf_env
        .try_reserve_exact(active_frame_count)
        .map_err(|_| "Allocation mémoire refusée pour lf_env.".to_string())?;
    let mut mean_power = vec![0.0_f64; n_bins];

    let step = if compute_phase && active_frame_count >= 4_usize.saturating_mul(frame_step) {
        frame_step
    } else {
        1
    };

    // Tampon circulaire L1d de 3 trames pour la cohérence de phase différentielle d'ordre 2
    let mut prev2_mag = if compute_phase { vec![0.0_f64; n_bins] } else { Vec::new() };
    let mut prev1_mag = if compute_phase { vec![0.0_f64; n_bins] } else { Vec::new() };
    let mut prev2_phase = if compute_phase { vec![0.0_f64; n_bins] } else { Vec::new() };
    let mut prev1_phase = if compute_phase { vec![0.0_f64; n_bins] } else { Vec::new() };
    let mut acc_re = if compute_phase { vec![0.0_f64; n_bins] } else { Vec::new() };
    let mut acc_im = if compute_phase { vec![0.0_f64; n_bins] } else { Vec::new() };
    let mut acc_w = if compute_phase { vec![0.0_f64; n_bins] } else { Vec::new() };

    let mut total_energy_acc = 0.0_f64;
    let mut hf_energy_acc = 0.0_f64;
    let mut active_idx = 0_usize;
    let mut sub_count = 0_usize;

    let inv_hf_count = if hf_count > 0 {
        1.0 / (hf_count as f64)
    } else {
        0.0
    };
    let inv_lf_count = if lf_count > 0 {
        1.0 / (lf_count as f64)
    } else {
        0.0
    };

    for (f, &e) in frame_energies.iter().enumerate() {
        if e <= energy_thresh {
            continue;
        }
        let start = f * hop_length;
        let frame = &signal[start..start + win_length];
        for j in 0..win_length {
            fft_buf[j] = Complex::new((frame[j] * inv_scale) * window[j], 0.0);
        }
        for z in &mut fft_buf[win_length..n_fft] {
            *z = Complex::new(0.0, 0.0);
        }
        fft_fwd.process_with_scratch(&mut fft_buf, &mut scratch);

        let mut hf_sum = 0.0_f64;
        let mut lf_sum = 0.0_f64;
        for k in 0..n_bins {
            let p = fft_buf[k].norm_sqr();
            mean_power[k] += p;
            total_energy_acc += p;
            if hf_mask[k] {
                hf_sum += p;
                hf_energy_acc += p;
            }
            if lf_mask[k] {
                lf_sum += p;
            }
        }
        let hf_val = if hf_count > 0 {
            (hf_sum * inv_hf_count + 1e-18).sqrt()
        } else {
            0.0
        };
        let lf_val = if lf_count > 0 {
            (lf_sum * inv_lf_count + 1e-18).sqrt()
        } else {
            0.0
        };
        hf_env.push(hf_val);
        lf_env.push(lf_val);

        if compute_phase && active_idx.is_multiple_of(step) {
            for &k in &phase_bins {
                let z = fft_buf[k];
                let m = z.norm_sqr().sqrt();
                let ph = z.im.atan2(z.re);
                if sub_count >= 2 {
                    let w = (prev2_mag[k] * prev1_mag[k] * m).cbrt();
                    let d2 = ph - 2.0 * prev1_phase[k] + prev2_phase[k];
                    let (s, c) = d2.sin_cos();
                    acc_re[k] += w * c;
                    acc_im[k] += w * s;
                    acc_w[k] += w;
                }
                prev2_mag[k] = prev1_mag[k];
                prev1_mag[k] = m;
                prev2_phase[k] = prev1_phase[k];
                prev1_phase[k] = ph;
            }
            sub_count += 1;
        }
        active_idx += 1;
    }

    let inv_active = 1.0 / (active_frame_count as f64);
    if needs_prescale {
        let scale_sq = if global_max_abs <= f64::MAX.sqrt() {
            global_max_abs * global_max_abs
        } else {
            f64::MAX
        };
        for mp in &mut mean_power {
            let v = (*mp * inv_active) * scale_sq;
            *mp = if v.is_finite() { v } else { f64::MAX };
        }
        for v in &mut hf_env {
            let sv = *v * global_max_abs;
            *v = if sv.is_finite() { sv } else { f64::MAX };
        }
        for v in &mut lf_env {
            let sv = *v * global_max_abs;
            *v = if sv.is_finite() { sv } else { f64::MAX };
        }
    } else {
        for mp in &mut mean_power {
            *mp *= inv_active;
        }
    }

    let hf_energy_ratio = if total_energy_acc > 0.0 && total_energy_acc.is_finite() {
        (hf_energy_acc / total_energy_acc).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let band_coherence = |mask: &[bool]| -> f64 {
        if !compute_phase || sub_count < 4 {
            return 1.0;
        }
        let mut total_w = 0.0_f64;
        let mut max_w = 0.0_f64;
        for k in 0..n_bins {
            if mask[k] {
                let w = acc_w[k];
                total_w += w;
                if w > max_w {
                    max_w = w;
                }
            }
        }
        if total_w <= 1e-12 || max_w <= 0.0 {
            return 1.0;
        }
        let w_thresh = 1e-6 * max_w;
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for k in 0..n_bins {
            if mask[k] && acc_w[k] > w_thresh {
                let r_k = (acc_re[k] * acc_re[k] + acc_im[k] * acc_im[k]).sqrt() / acc_w[k];
                num += r_k * acc_w[k];
                den += acc_w[k];
            }
        }
        if den > 0.0 && num.is_finite() && den.is_finite() {
            (num / den).clamp(0.0, 1.0)
        } else {
            1.0
        }
    };

    let hf_phase_coherence = if hf_count > 0 && hf_energy_ratio >= 1e-5 {
        band_coherence(&hf_mask)
    } else {
        1.0
    };
    let lf_phase_coherence = if lf_count > 0 && hf_energy_ratio >= 1e-5 {
        band_coherence(&lf_mask)
    } else {
        1.0
    };
    let hf_phase_anomaly = if !compute_phase
        || active_frame_count < 4
        || hf_count == 0
        || hf_energy_ratio < 1e-5
    {
        0.0
    } else {
        let hf_anom = 1.0 - hf_phase_coherence;
        let lf_anom = if lf_count > 0 {
            1.0 - lf_phase_coherence
        } else {
            0.0
        };
        (hf_anom - lf_anom).clamp(0.0, 1.0)
    };

    Ok(StreamArtifactReduction {
        hf_env,
        lf_env,
        mean_power,
        hf_phase_coherence,
        lf_phase_coherence,
        hf_phase_anomaly,
        hf_energy_ratio,
        active_frame_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pyin_viterbi_pure_sine() {
        let sr = 22050_usize;
        let sig: Vec<f64> = (0..sr)
            .map(|i| (2.0 * PI * 330.0 * (i as f64) / (sr as f64)).sin())
            .collect();
        let (f0s, voiced) =
            track_f0_pyin_viterbi_core(&sig, sr, 2048, 512, 65.0, 1200.0, 0.15).unwrap();
        let valid: Vec<f64> = f0s
            .iter()
            .zip(voiced.iter())
            .filter_map(|(&f, &v)| if v { Some(f) } else { None })
            .collect();
        assert!(valid.len() > f0s.len() / 2);
        for f in valid {
            assert!((f - 330.0).abs() < 1.5, "f0={f}");
        }
    }

    #[test]
    fn test_hpss_separates_horizontal_vs_vertical() {
        let n_frames = 15;
        let n_bins = 15;
        let mut mag = vec![0.0_f64; n_frames * n_bins];
        // Ligne horizontale (harmonique) au bin 5
        for t in 0..n_frames {
            mag[t * n_bins + 5] = 10.0;
        }
        // Colonne verticale (percussif) à la trame 7
        for b in 0..n_bins {
            mag[7 * n_bins + b] = 10.0;
        }
        let mask = hpss_harmonic_mask_core(&mag, n_frames, n_bins, 7, 7, 2.0).unwrap();
        assert!(mask[2 * n_bins + 5] > 0.9, "Harmonique doit être > 0.9");
        assert!(mask[7 * n_bins + 12] < 0.1, "Percussif doit être < 0.1");
    }

    #[test]
    fn test_reassigned_stft_sub_cent_accuracy() {
        let sr = 22050_usize;
        let target_hz = 443.7_f64; // entre deux bins FFT
        let sig: Vec<f64> = (0..4096)
            .map(|i| (2.0 * PI * target_hz * (i as f64) / (sr as f64)).sin())
            .collect();
        let (mag, freqs, n_frames, n_bins) =
            reassigned_stft_freqs_core(&sig, sr, 2048, 512).unwrap();
        assert!(n_frames > 0);
        // Trouver le bin de pic de la trame 0
        let mut best_k = 0;
        let mut best_m = -1.0;
        for (k, &m) in mag.iter().enumerate().take(n_bins) {
            if m > best_m {
                best_m = m;
                best_k = k;
            }
        }
        assert!(
            (freqs[best_k] - target_hz).abs() < 0.25,
            "inst_freq={} vs target={target_hz}",
            freqs[best_k]
        );
    }

    #[test]
    fn test_redteam_pyin_70hz_low_thresh_and_octave_step() {
        let sr = 22050_usize;
        // 70 Hz pur à yin_threshold = 0.02 doit rester voisé
        let sig70: Vec<f64> = (0..sr)
            .map(|i| (2.0 * PI * 70.0 * (i as f64) / (sr as f64)).sin())
            .collect();
        let (f0_70, v_70) =
            track_f0_pyin_viterbi_core(&sig70, sr, 2048, 512, 65.0, 1200.0, 0.02).unwrap();
        let voiced_70: Vec<f64> = f0_70
            .iter()
            .zip(v_70.iter())
            .filter_map(|(&f, &v)| if v { Some(f) } else { None })
            .collect();
        assert!(voiced_70.len() > f0_70.len() / 2, "70 Hz rejeté à thresh=0.02");
        for f in voiced_70 {
            assert!((f - 70.0).abs() < 1.5, "f0={f}");
        }

        // Saut montant 220 Hz -> 440 Hz : la 2e moitié doit suivre 440 Hz sans rester à 220 Hz
        let mut step_sig = Vec::with_capacity(sr * 2);
        for i in 0..sr {
            step_sig.push((2.0 * PI * 220.0 * (i as f64) / (sr as f64)).sin());
        }
        for i in 0..sr {
            step_sig.push((2.0 * PI * 440.0 * (i as f64) / (sr as f64)).sin());
        }
        let (f0_s, v_s) =
            track_f0_pyin_viterbi_core(&step_sig, sr, 2048, 512, 65.0, 1200.0, 0.15).unwrap();
        let n_f = f0_s.len();
        let second_half: Vec<f64> = f0_s[(n_f * 3 / 4)..]
            .iter()
            .zip(v_s[(n_f * 3 / 4)..].iter())
            .filter_map(|(&f, &v)| if v { Some(f) } else { None })
            .collect();
        assert!(!second_half.is_empty());
        let ok_440 = second_half.iter().filter(|&&f| (f - 440.0).abs() < 5.0).count();
        assert!(
            ok_440 * 2 > second_half.len(),
            "Saut montant 220->440 bloqué sur sous-harmonique : {second_half:?}"
        );
    }

    #[test]
    fn test_redteam_hpss_and_reassigned_extremes() {
        // kernel_time = usize::MAX sans panic et invariance [1e-200, 1e200]
        let base: Vec<f64> = (0..100).map(|i| if i % 10 == 3 { 10.0 } else { 0.1 }).collect();
        let m1 = hpss_harmonic_mask_core(&base, 10, 10, usize::MAX, 5, 2.0).unwrap();
        assert!(m1.iter().all(|v| v.is_finite()));

        for scale in [1e-200_f64, 1e200_f64] {
            let scaled: Vec<f64> = base.iter().map(|&v| v * scale).collect();
            let ms = hpss_harmonic_mask_core(&scaled, 10, 10, 5, 5, 2.0).unwrap();
            let mref = hpss_harmonic_mask_core(&base, 10, 10, 5, 5, 2.0).unwrap();
            for (a, b) in ms.iter().zip(mref.iter()) {
                assert!(a.is_finite() && (a - b).abs() < 1e-12);
            }
        }

        // reassigned_stft_freqs_core : MAX_N_FFT rejeté et échelles extrêmes finies
        assert!(reassigned_stft_freqs_core(&[0.0; 10], 22050, 1 << 60, 512).is_err());
        let sr = 22050_usize;
        for scale in [1e-100_f64, 1e200_f64] {
            let sig: Vec<f64> = (0..4096)
                .map(|i| scale * (2.0 * PI * 443.7 * (i as f64) / (sr as f64)).sin())
                .collect();
            let (mag, freqs, _, n_bins) = reassigned_stft_freqs_core(&sig, sr, 2048, 512).unwrap();
            assert!(mag.iter().all(|v| v.is_finite()));
            assert!(freqs.iter().all(|v| v.is_finite()));
            let best_k = mag[..n_bins]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            assert!((freqs[best_k] - 443.7).abs() < 0.25);
        }
    }

    #[test]
    fn test_hpss_tiled_parity_non_multiple_and_all_regimes() {
        // Dimensions non multiples de B_TILE=32 / T_TILE=64 pour tester tous les bords de tuiles
        let n_frames = 73_usize;
        let n_bins = 69_usize;
        let mag: Vec<f64> = (0..n_frames * n_bins)
            .map(|i| (((i * 37 + 13) % 101) as f64) * 0.1 + if i % n_bins == 11 { 8.0 } else { 0.0 })
            .collect();

        // Vérification exacte contre référence scalaire sur (kt=17, kf=9)
        let tiled = hpss_harmonic_mask_core(&mag, n_frames, n_bins, 17, 9, 2.0).unwrap();
        let ht = 17 / 2;
        let hf = 9 / 2;
        for t in 0..n_frames {
            for b in 0..n_bins {
                let mut col: Vec<f64> = (t.saturating_sub(ht)..=(t + ht).min(n_frames - 1))
                    .map(|tt| mag[tt * n_bins + b])
                    .collect();
                col.sort_by(f64::total_cmp);
                let h = if col.len() % 2 == 1 {
                    col[col.len() / 2]
                } else {
                    let a = col[col.len() / 2 - 1];
                    a + 0.5 * (col[col.len() / 2] - a)
                };
                let mut row: Vec<f64> = (b.saturating_sub(hf)..=(b + hf).min(n_bins - 1))
                    .map(|bb| mag[t * n_bins + bb])
                    .collect();
                row.sort_by(f64::total_cmp);
                let p = if row.len() % 2 == 1 {
                    row[row.len() / 2]
                } else {
                    let a = row[row.len() / 2 - 1];
                    a + 0.5 * (row[row.len() / 2] - a)
                };
                let m = h.max(p);
                let expected = if m > 0.0 {
                    let hp = (h / m).powf(2.0);
                    let pp = (p / m).powf(2.0);
                    hp / (hp + pp)
                } else {
                    0.5
                };
                assert!(
                    (tiled[t * n_bins + b] - expected).abs() < 1e-12,
                    "écart HPSS en ({t}, {b}): {} vs {expected}",
                    tiled[t * n_bins + b]
                );
            }
        }

        // Régime ht >= n_frames (kernel_time = 2 * n_frames) et grand noyau (128 < ht < n_frames)
        let big_t = 270_usize;
        let big_b = 11_usize;
        let big_mag: Vec<f64> = (0..big_t * big_b)
            .map(|i| (((i * 19 + 7) % 53) as f64) * 0.2)
            .collect();
        let wide_mask = hpss_harmonic_mask_core(&big_mag, big_t, big_b, 261, 5, 2.0).unwrap();
        assert_eq!(wide_mask.len(), big_t * big_b);
        assert!(wide_mask.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));
    }

    #[test]
    fn test_stream_artifact_spectral_coherent_sine_and_extremes() {
        let sr = 22050_usize;
        let sig: Vec<f64> = (0..sr)
            .map(|i| {
                let t = (i as f64) / (sr as f64);
                0.6 * (2.0 * PI * 440.0 * t).sin() + 0.3 * (2.0 * PI * 4800.0 * t).sin()
            })
            .collect();
        let res = stream_artifact_spectral_core(
            &sig, sr, 512, 128, 512, 3000.0, 8500.0, 150.0, 2500.0, 2, 1e-3, true,
        )
        .unwrap();
        assert!(res.active_frame_count > 100);
        assert_eq!(res.hf_env.len(), res.active_frame_count);
        assert_eq!(res.lf_env.len(), res.active_frame_count);
        assert_eq!(res.mean_power.len(), 257);
        assert!(res.hf_phase_coherence > 0.95, "sinus pur doit être cohérent : {}", res.hf_phase_coherence);
        assert!(res.hf_phase_anomaly < 0.05, "anomalie attendue ~0 : {}", res.hf_phase_anomaly);
        assert!(res.hf_energy_ratio > 0.1 && res.hf_energy_ratio < 0.5);

        // Invariance d'échelle extrême (1e-200 et 1e200) + rejet NaN
        for scale in [1e-200_f64, 1e200_f64] {
            let scaled: Vec<f64> = sig.iter().map(|&v| v * scale).collect();
            let rs = stream_artifact_spectral_core(
                &scaled, sr, 512, 128, 512, 3000.0, 8500.0, 150.0, 2500.0, 2, 1e-3, true,
            )
            .unwrap();
            assert_eq!(rs.active_frame_count, res.active_frame_count);
            assert!((rs.hf_phase_anomaly - res.hf_phase_anomaly).abs() < 1e-12);
            assert!((rs.hf_energy_ratio - res.hf_energy_ratio).abs() < 1e-12);
        }
        assert!(stream_artifact_spectral_core(
            &[0.0, f64::NAN, 1.0], sr, 512, 128, 512, 3000.0, 8500.0, 150.0, 2500.0, 2, 1e-3, true
        )
        .is_err());
    }
}
