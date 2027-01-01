// SPDX-License-Identifier: AGPL-3.0-or-later
//! Wave 5: Constant-Q Transform (CQT) magnitude spectrogram with arbitrary
//! microtonal `bins_per_octave` resolution (`0 unsafe`, pure `f64`).

use std::f64::consts::PI;

/// Compute a Hann-windowed Constant-Q Transform (CQT) magnitude spectrogram of shape
/// `(n_bins, n_frames)` directly in the time domain with log-spaced frequencies.
/// Supports arbitrary microtonal grids (e.g., `bins_per_octave = 12, 24, 36, 240`).
pub fn cqt_mag(
    signal: &[f64],
    sr: u32,
    hop_length: usize,
    fmin: f64,
    n_bins: usize,
    bins_per_octave: usize,
    filter_scale: f64,
) -> Vec<f64> {
    if signal.is_empty() || sr == 0 || hop_length == 0 || n_bins == 0 || bins_per_octave == 0 || fmin <= 0.0 {
        return Vec::new();
    }
    let n_frames = 1 + (signal.len().saturating_sub(1)) / hop_length;
    let sr_f = sr as f64;
    let q = (filter_scale.max(0.1)) / (2.0_f64.powf(1.0 / (bins_per_octave as f64)) - 1.0);
    let nyq = sr_f * 0.5;
    let mut out = vec![0.0_f64; n_bins * n_frames];

    for b in 0..n_bins {
        let freq = fmin * 2.0_f64.powf((b as f64) / (bins_per_octave as f64));
        if freq >= nyq {
            continue;
        }
        let win_len = ((q * sr_f / freq).ceil() as usize).max(8).min(signal.len().max(8));
        let half = win_len / 2;
        let omega = 2.0 * PI * freq / sr_f;
        let win_inv = 2.0 * PI / (win_len as f64);

        // Precompute L1 window norm for consistent magnitude scaling across octaves
        let mut w_sum = 0.0_f64;
        for n in 0..win_len {
            w_sum += 0.5 - 0.5 * (win_inv * (n as f64)).cos();
        }
        let norm = if w_sum > 1e-18 { 2.0 / w_sum } else { 0.0 };

        for t in 0..n_frames {
            let center = t * hop_length;
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for n in 0..win_len {
                let sig_idx_signed = (center as isize) + (n as isize) - (half as isize);
                if sig_idx_signed < 0 || (sig_idx_signed as usize) >= signal.len() {
                    continue;
                }
                let x = signal[sig_idx_signed as usize];
                if !x.is_finite() {
                    continue;
                }
                let w = 0.5 - 0.5 * (win_inv * (n as f64)).cos();
                let angle = omega * (n as f64);
                let xw = x * w;
                re += xw * angle.cos();
                im -= xw * angle.sin();
            }
            out[b * n_frames + t] = (re * re + im * im).sqrt() * norm;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cqt_detects_440hz_tone() {
        let sr = 8000u32;
        let n = 4000usize;
        let sig: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * 440.0 * (i as f64) / (sr as f64)).sin())
            .collect();
        // fmin = 220 Hz, 24 bins @ 12 bpo -> bin 12 is 440 Hz
        let cqt = cqt_mag(&sig, sr, 512, 220.0, 24, 12, 1.0);
        let n_frames = 1 + (n - 1) / 512;
        assert_eq!(cqt.len(), 24 * n_frames);
        let mid_frame = n_frames / 2;
        let mut best_bin = 0usize;
        let mut best_val = -1.0_f64;
        for b in 0..24 {
            let v = cqt[b * n_frames + mid_frame];
            if v > best_val {
                best_val = v;
                best_bin = b;
            }
        }
        assert_eq!(best_bin, 12, "expected 440 Hz at bin 12, got {best_bin}");
    }
}
