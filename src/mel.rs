// SPDX-License-Identifier: AGPL-3.0-or-later
//! Slaney-normalized Mel filterbank, Mel spectrogram, orthogonal DCT-II MFCC,
//! and half-wave-rectified spectral-flux onset strength (`0 unsafe`, pure `f64`).

use std::f64::consts::PI;

/// Convert frequency in Hz to Mel scale (Slaney / O'Shaughnessy or HTK).
#[inline]
fn hz_to_mel(hz: f64, htk: bool) -> f64 {
    if htk {
        2595.0 * (1.0 + hz / 700.0).log10()
    } else {
        const F_SP: f64 = 200.0 / 3.0;
        const MIN_LOG_HZ: f64 = 1000.0;
        const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP;
        let logstep = (6.4_f64).ln() / 27.0;
        if hz >= MIN_LOG_HZ {
            MIN_LOG_MEL + (hz / MIN_LOG_HZ).ln() / logstep
        } else {
            hz / F_SP
        }
    }
}

/// Convert Mel scale back to Hz.
#[inline]
fn mel_to_hz(mel: f64, htk: bool) -> f64 {
    if htk {
        700.0 * (10.0_f64.powf(mel / 2595.0) - 1.0)
    } else {
        const F_SP: f64 = 200.0 / 3.0;
        const MIN_LOG_HZ: f64 = 1000.0;
        const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP;
        let logstep = (6.4_f64).ln() / 27.0;
        if mel >= MIN_LOG_MEL {
            MIN_LOG_HZ * (logstep * (mel - MIN_LOG_MEL)).exp()
        } else {
            F_SP * mel
        }
    }
}

/// Build a Slaney-normalized triangular Mel filterbank of shape `(n_mels, n_fft/2 + 1)`.
/// Guards against zero-width bands (returns `0.0` instead of `NaN`/`Inf`).
pub fn mel_filterbank(
    sr: u32,
    n_fft: usize,
    n_mels: usize,
    fmin: f64,
    fmax: f64,
    htk: bool,
    slaney_norm: bool,
) -> Vec<f64> {
    let n_bins = n_fft / 2 + 1;
    if sr == 0 || n_fft == 0 || n_mels == 0 {
        return Vec::new();
    }
    let nyq = (sr as f64) * 0.5;
    let f_lo = fmin.max(0.0).min(nyq);
    let f_hi = fmax.max(f_lo + 1e-6).min(nyq);

    let mel_lo = hz_to_mel(f_lo, htk);
    let mel_hi = hz_to_mel(f_hi, htk);
    let n_pts = n_mels + 2;
    let mel_f: Vec<f64> = (0..n_pts)
        .map(|i| mel_to_hz(mel_lo + (mel_hi - mel_lo) * (i as f64) / ((n_pts - 1) as f64), htk))
        .collect();

    let fft_f: Vec<f64> = (0..n_bins)
        .map(|k| (k as f64) * (sr as f64) / (n_fft as f64))
        .collect();

    let mut weights = vec![0.0_f64; n_mels * n_bins];
    for m in 0..n_mels {
        let f_left = mel_f[m];
        let f_center = mel_f[m + 1];
        let f_right = mel_f[m + 2];
        let denom_l = f_center - f_left;
        let denom_r = f_right - f_center;
        let enorm = if slaney_norm && (f_right - f_left) > 1e-12 {
            2.0 / (f_right - f_left)
        } else {
            1.0
        };
        for k in 0..n_bins {
            let fk = fft_f[k];
            let lower = if denom_l > 1e-12 { (fk - f_left) / denom_l } else { 0.0 };
            let upper = if denom_r > 1e-12 { (f_right - fk) / denom_r } else { 0.0 };
            let w = lower.min(upper).max(0.0) * enorm;
            weights[m * n_bins + k] = w;
        }
    }
    weights
}

/// Project a power/magnitude spectrogram `(n_bins, n_frames)` onto a Mel filterbank `(n_mels, n_bins)`.
/// Output shape: `(n_mels, n_frames)`.
pub fn melspectrogram(
    power: &[f64],
    n_bins: usize,
    n_frames: usize,
    sr: u32,
    n_fft: usize,
    n_mels: usize,
    fmin: f64,
    fmax: f64,
    htk: bool,
    slaney_norm: bool,
) -> Vec<f64> {
    if n_bins != n_fft / 2 + 1 || n_frames == 0 || power.len() != n_bins * n_frames {
        return Vec::new();
    }
    let fb = mel_filterbank(sr, n_fft, n_mels, fmin, fmax, htk, slaney_norm);
    let mut out = vec![0.0_f64; n_mels * n_frames];
    for m in 0..n_mels {
        let row = &fb[m * n_bins..(m + 1) * n_bins];
        for k in 0..n_bins {
            let w = row[k];
            if w == 0.0 {
                continue;
            }
            let src = &power[k * n_frames..(k + 1) * n_frames];
            let dst = &mut out[m * n_frames..(m + 1) * n_frames];
            crate::simd::mel_accum_row_f64(dst, src, w);
        }
    }
    out
}

/// Compute orthogonal DCT-II MFCCs of shape `(n_mfcc, n_frames)` from a Mel power spectrogram `(n_mels, n_frames)`.
pub fn mfcc_from_mel(mel_power: &[f64], n_mels: usize, n_frames: usize, n_mfcc: usize, amin: f64) -> Vec<f64> {
    if n_mels == 0 || n_frames == 0 || n_mfcc == 0 || mel_power.len() != n_mels * n_frames {
        return Vec::new();
    }
    let k_out = n_mfcc.min(n_mels);
    let floor = amin.max(1e-20);
    let inv_n = 1.0 / (n_mels as f64);
    let s0 = (inv_n).sqrt();
    let sk = (2.0 * inv_n).sqrt();

    let mut out = vec![0.0_f64; k_out * n_frames];
    let mut log_col = vec![0.0_f64; n_mels];
    let mut cos_table = vec![0.0_f64; k_out * n_mels];
    for c in 0..k_out {
        for m in 0..n_mels {
            let angle = PI * ((m as f64) + 0.5) * (c as f64) * inv_n;
            cos_table[c * n_mels + m] = angle.cos();
        }
    }

    for t in 0..n_frames {
        for m in 0..n_mels {
            let p = mel_power[m * n_frames + t];
            let v = if p.is_finite() { p.max(floor) } else { floor };
            log_col[m] = 10.0 * v.log10();
        }
        for c in 0..k_out {
            let scale = if c == 0 { s0 } else { sk };
            let cos_row = &cos_table[c * n_mels..(c + 1) * n_mels];
            let sum = crate::simd::dot_f64(&log_col, cos_row);
            out[c * n_frames + t] = scale * sum;
        }
    }
    out
}

/// Half-wave-rectified spectral-flux onset strength envelope (length `n_frames`, `0.0` at frame `0`).
pub fn onset_strength(mag: &[f64], n_bins: usize, n_frames: usize, amin: f64) -> Vec<f64> {
    if n_bins == 0 || n_frames == 0 || mag.len() != n_bins * n_frames {
        return Vec::new();
    }
    let floor = amin.max(1e-20);
    let inv_bins = 1.0 / (n_bins as f64);
    let mut out = vec![0.0_f64; n_frames];
    for t in 1..n_frames {
        let mut flux = 0.0_f64;
        for k in 0..n_bins {
            let cur_raw = mag[k * n_frames + t];
            let prev_raw = mag[k * n_frames + (t - 1)];
            let cur = (if cur_raw.is_finite() { cur_raw.max(floor) } else { floor }).ln();
            let prev = (if prev_raw.is_finite() { prev_raw.max(floor) } else { floor }).ln();
            let diff = cur - prev;
            if diff > 0.0 {
                flux += diff;
            }
        }
        out[t] = flux * inv_bins;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mel_filterbank_non_negative_and_no_nan() {
        let fb = mel_filterbank(22050, 512, 40, 0.0, 11025.0, false, true);
        assert_eq!(fb.len(), 40 * 257);
        assert!(fb.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!(fb.iter().copied().fold(0.0_f64, f64::max) > 0.0);
    }

    #[test]
    fn test_melspectrogram_and_mfcc_shapes() {
        let n_fft = 64;
        let n_bins = n_fft / 2 + 1;
        let n_frames = 4;
        let n_mels = 16;
        let power = vec![1.0_f64; n_bins * n_frames];
        let mel = melspectrogram(&power, n_bins, n_frames, 16000, n_fft, n_mels, 0.0, 8000.0, false, true);
        assert_eq!(mel.len(), n_mels * n_frames);
        assert!(mel.iter().all(|v| v.is_finite() && *v >= 0.0));

        let mfcc = mfcc_from_mel(&mel, n_mels, n_frames, 13, 1e-10);
        assert_eq!(mfcc.len(), 13 * n_frames);
        assert!(mfcc.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_onset_strength_impulse() {
        let n_bins = 4;
        let n_frames = 3;
        // Frame 0: silence, Frame 1: jump, Frame 2: sustain
        let mag = vec![
            0.0, 10.0, 10.0,
            0.0, 10.0, 10.0,
            0.0, 10.0, 10.0,
            0.0, 10.0, 10.0,
        ];
        let env = onset_strength(&mag, n_bins, n_frames, 1e-6);
        assert_eq!(env.len(), 3);
        assert_eq!(env[0], 0.0);
        assert!(env[1] > 1.0);
        assert!(env[2].abs() < 1e-12);
    }
}
