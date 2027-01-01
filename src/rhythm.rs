// SPDX-License-Identifier: AGPL-3.0-or-later
//! Wave 3: tempo estimation (autocorrelation + log-tempo prior), Ellis DP beat tracking,
//! and octave-band spectral contrast (`0 unsafe`, pure `f64`).

/// Estimate global tempo (BPM) from an onset-strength envelope via lag autocorrelation
/// weighted by a Gaussian log-tempo prior centered at `start_bpm`.
pub fn estimate_tempo(
    onset_env: &[f64],
    sr: u32,
    hop_length: usize,
    start_bpm: f64,
    bpm_min: f64,
    bpm_max: f64,
) -> f64 {
    if onset_env.len() < 4 || sr == 0 || hop_length == 0 {
        return start_bpm;
    }
    let fps = (sr as f64) / (hop_length as f64);
    let min_b = bpm_min.max(20.0);
    let max_b = bpm_max.max(min_b + 1.0);
    let lag_min = ((fps * 60.0 / max_b).floor() as usize).max(1);
    let lag_max = ((fps * 60.0 / min_b).ceil() as usize).min(onset_env.len() - 1);
    if lag_min >= lag_max {
        return start_bpm;
    }

    // Zero-mean envelope (ignoring non-finite values)
    let mut sum = 0.0_f64;
    let mut count = 0usize;
    for &v in onset_env {
        if v.is_finite() {
            sum += v;
            count += 1;
        }
    }
    if count == 0 {
        return start_bpm;
    }
    let mean = sum / (count as f64);
    let centered: Vec<f64> = onset_env
        .iter()
        .map(|&v| if v.is_finite() { v - mean } else { 0.0 })
        .collect();

    let log_prior_center = start_bpm.max(20.0).log2();
    let sigma = 1.0_f64; // octaves

    let mut best_lag = lag_min;
    let mut best_score = f64::NEG_INFINITY;
    for lag in lag_min..=lag_max {
        let mut acc = 0.0_f64;
        let n = centered.len() - lag;
        for i in 0..n {
            acc += centered[i] * centered[i + lag];
        }
        let ac = acc / (n as f64);
        let bpm = fps * 60.0 / (lag as f64);
        let z = (bpm.log2() - log_prior_center) / sigma;
        let prior = (-0.5 * z * z).exp();
        let score = ac * prior;
        if score > best_score {
            best_score = score;
            best_lag = lag;
        }
    }
    fps * 60.0 / (best_lag as f64)
}

/// Ellis dynamic-programming beat tracker on an onset-strength envelope.
/// Returns sorted beat frame indices.
pub fn beat_track(
    onset_env: &[f64],
    sr: u32,
    hop_length: usize,
    bpm: f64,
    tightness: f64,
) -> Vec<usize> {
    let n = onset_env.len();
    if n < 2 || sr == 0 || hop_length == 0 || bpm <= 0.0 {
        return Vec::new();
    }
    let fps = (sr as f64) / (hop_length as f64);
    let period = (fps * 60.0 / bpm).round().max(2.0) as usize;
    let max_val = onset_env
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .fold(0.0_f64, f64::max);
    if max_val <= 1e-18 {
        return Vec::new();
    }

    let w_lo = (period / 2).max(1);
    let w_hi = (period * 2).min(n);
    let mut cum_score = vec![0.0_f64; n];
    let mut backlink = vec![usize::MAX; n];
    let t_weight = tightness.max(1.0);
    let log_period = (period as f64).ln();

    for i in 0..n {
        let env_i = if onset_env[i].is_finite() {
            onset_env[i].max(0.0) / max_val
        } else {
            0.0
        };
        let mut best_prev = f64::NEG_INFINITY;
        let mut best_idx = usize::MAX;
        if i >= w_lo {
            let start = i.saturating_sub(w_hi);
            let end = i - w_lo;
            for j in start..=end {
                let d = (i - j) as f64;
                let pen = -t_weight * (d.ln() - log_period).powi(2);
                let cand = cum_score[j] + pen;
                if cand > best_prev {
                    best_prev = cand;
                    best_idx = j;
                }
            }
        }
        if best_idx != usize::MAX && best_prev > 0.0 {
            cum_score[i] = env_i + best_prev;
            backlink[i] = best_idx;
        } else {
            cum_score[i] = env_i;
        }
    }

    let mut cur = 0usize;
    let mut best_end = f64::NEG_INFINITY;
    for (i, &s) in cum_score.iter().enumerate() {
        if s >= best_end {
            best_end = s;
            cur = i;
        }
    }

    let mut beats = Vec::new();
    while cur != usize::MAX {
        beats.push(cur);
        cur = backlink[cur];
    }
    beats.reverse();
    beats
}

/// Octave-band spectral contrast (peaks minus valleys in dB) of shape `(n_bands + 1, n_frames)`.
/// Returns `0.0` on silent bands instead of `NaN`/`-Inf`.
pub fn spectral_contrast(
    mag: &[f64],
    n_bins: usize,
    n_frames: usize,
    sr: u32,
    n_fft: usize,
    fmin: f64,
    n_bands: usize,
    quantile: f64,
) -> Vec<f64> {
    if n_bins == 0 || n_frames == 0 || n_fft == 0 || sr == 0 || mag.len() != n_bins * n_frames {
        return Vec::new();
    }
    let rows = n_bands + 1;
    let df = (sr as f64) / (n_fft as f64);
    let q = quantile.clamp(0.01, 0.49);
    let mut out = vec![0.0_f64; rows * n_frames];
    let mut band_vals: Vec<f64> = Vec::with_capacity(n_bins);

    for b in 0..rows {
        let lo_hz = if b == 0 { 0.0 } else { fmin * 2.0_f64.powi((b - 1) as i32) };
        let hi_hz = fmin * 2.0_f64.powi(b as i32);
        let k_lo = ((lo_hz / df).floor() as usize).min(n_bins - 1);
        let k_hi = ((hi_hz / df).ceil() as usize).min(n_bins);
        if k_lo >= k_hi {
            continue;
        }
        for t in 0..n_frames {
            band_vals.clear();
            for k in k_lo..k_hi {
                let v = mag[k * n_frames + t];
                if v.is_finite() && v > 0.0 {
                    band_vals.push(v);
                }
            }
            if band_vals.is_empty() {
                continue;
            }
            band_vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let m = band_vals.len();
            let kq = ((m as f64 * q).ceil() as usize).clamp(1, m);
            let valley = band_vals[..kq].iter().sum::<f64>() / (kq as f64);
            let peak = band_vals[(m - kq)..].iter().sum::<f64>() / (kq as f64);
            let valley_db = 20.0 * valley.max(1e-10).log10();
            let peak_db = 20.0 * peak.max(1e-10).log10();
            out[b * n_frames + t] = (peak_db - valley_db).max(0.0);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tempo_and_beat_track_periodic_pulse() {
        // 120 BPM at sr=22050, hop=512 -> ~21.53 frames/beat
        let fps: f64 = 22050.0 / 512.0;
        let period = (fps * 60.0 / 120.0).round() as usize;
        let n = period * 10;
        let mut env = vec![0.0_f64; n];
        for i in (0..n).step_by(period) {
            env[i] = 1.0;
        }
        let bpm = estimate_tempo(&env, 22050, 512, 120.0, 60.0, 200.0);
        assert!((bpm - 120.0).abs() < 8.0, "estimated bpm={bpm}");

        let beats = beat_track(&env, 22050, 512, bpm, 100.0);
        assert!(beats.len() >= 8, "beats={beats:?}");
    }

    #[test]
    fn test_spectral_contrast_silent_and_peak() {
        let n_bins = 65;
        let n_frames = 2;
        let mut mag = vec![0.0_f64; n_bins * n_frames];
        // Frame 0: flat noise floor + sharp peak inside band
        for k in 0..n_bins {
            mag[k * n_frames] = 0.01;
        }
        mag[20 * n_frames] = 10.0;
        let sc = spectral_contrast(&mag, n_bins, n_frames, 16000, 128, 200.0, 4, 0.1);
        assert_eq!(sc.len(), 5 * n_frames);
        assert!(sc.iter().all(|v| v.is_finite() && *v >= 0.0));
        // Frame 1 is silent -> all 0.0
        for b in 0..5 {
            assert_eq!(sc[b * n_frames + 1], 0.0);
        }
    }
}
