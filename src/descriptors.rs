// SPDX-License-Identifier: AGPL-3.0-or-later
//! High-throughput, zero-`unsafe` spectral and time-domain descriptors aligned with `librosa`,
//! with silent-frame `NaN` guards, log-domain flatness (no underflow), and NOLA-safe `istft`.

use rustfft::num_complex::Complex64;
use rustfft::FftPlanner;
use std::f64::consts::PI;

/// Exact periodic Hann window of length `win_len`.
#[inline]
fn hann_window(win_len: usize) -> Vec<f64> {
    if win_len <= 1 {
        return vec![1.0; win_len];
    }
    let inv = 2.0 * PI / (win_len as f64);
    (0..win_len).map(|n| 0.5 - 0.5 * (inv * (n as f64)).cos()).collect()
}

/// Overlap-add inverse STFT (Hann window) with NOLA (Nonzero Overlap-Add) normalization.
/// Fixes silent boundary attenuation when `sum(w^2)` approaches zero.
pub fn istft_hann_irfft(
    stft: &[Complex64],
    n_bins: usize,
    n_frames: usize,
    n_fft: usize,
    hop_length: usize,
    win_length: usize,
    length: Option<usize>,
) -> Vec<f64> {
    let expected_bins = n_fft / 2 + 1;
    if n_fft == 0 || hop_length == 0 || n_frames == 0 || n_bins != expected_bins || stft.len() != n_bins * n_frames {
        return Vec::new();
    }
    let wlen = win_length.clamp(1, n_fft);
    let win = hann_window(wlen);
    let pad = (n_fft - wlen) / 2;

    let out_len_full = n_fft + (n_frames - 1) * hop_length;
    let mut y = vec![0.0_f64; out_len_full];
    let mut win_sum_sq = vec![0.0_f64; out_len_full];

    let mut planner = FftPlanner::<f64>::new();
    let ifft = planner.plan_fft_inverse(n_fft);
    let mut buf = vec![Complex64::new(0.0, 0.0); n_fft];
    let inv_n = 1.0 / (n_fft as f64);

    for t in 0..n_frames {
        for k in 0..expected_bins {
            buf[k] = stft[k * n_frames + t];
        }
        // Hermitian symmetry for real inverse FFT
        for k in 1..(n_fft - expected_bins + 1) {
            buf[n_fft - k] = buf[k].conj();
        }
        ifft.process(&mut buf);

        let start = t * hop_length;
        for i in 0..wlen {
            let w = win[i];
            let idx = start + pad + i;
            y[idx] += buf[pad + i].re * inv_n * w;
            win_sum_sq[idx] += w * w;
        }
    }

    // NOLA-safe normalization (avoid blowing up numerical noise at frame edges)
    const EPS: f64 = 1e-11;
    for i in 0..out_len_full {
        if win_sum_sq[i] > EPS {
            y[i] /= win_sum_sq[i];
        } else {
            y[i] = 0.0;
        }
    }

    match length {
        Some(target) if target <= y.len() => y[..target].to_vec(),
        Some(target) => {
            y.resize(target, 0.0);
            y
        }
        None => y,
    }
}

/// Frame-wise RMS energy (zero 2D matrix allocation).
pub fn rms_frames(signal: &[f64], frame_length: usize, hop_length: usize) -> Vec<f64> {
    if signal.is_empty() || frame_length == 0 || hop_length == 0 {
        return Vec::new();
    }
    let n_frames = if signal.len() < frame_length {
        1
    } else {
        1 + (signal.len() - frame_length) / hop_length
    };
    let mut out = Vec::with_capacity(n_frames);
    let inv_len = 1.0 / (frame_length as f64);
    for t in 0..n_frames {
        let start = t * hop_length;
        let end = (start + frame_length).min(signal.len());
        let mut sum_sq = 0.0_f64;
        for &x in &signal[start..end] {
            if x.is_finite() {
                sum_sq += x * x;
            }
        }
        out.push((sum_sq * inv_len).sqrt());
    }
    out
}

/// Frame-wise Zero-Crossing Rate (strict sign transitions, ignoring exact-zero jitter).
pub fn zero_crossing_rate_frames(signal: &[f64], frame_length: usize, hop_length: usize) -> Vec<f64> {
    if signal.len() < 2 || frame_length < 2 || hop_length == 0 {
        return Vec::new();
    }
    let n_frames = if signal.len() < frame_length {
        1
    } else {
        1 + (signal.len() - frame_length) / hop_length
    };
    let mut out = Vec::with_capacity(n_frames);
    let denom = (frame_length - 1) as f64;
    for t in 0..n_frames {
        let start = t * hop_length;
        let end = (start + frame_length).min(signal.len());
        let mut crossings = 0usize;
        let mut prev_sign = 0i8;
        for &x in &signal[start..end] {
            let s = if x > 0.0 {
                1i8
            } else if x < 0.0 {
                -1i8
            } else {
                0i8
            };
            if s != 0 {
                if prev_sign != 0 && s != prev_sign {
                    crossings += 1;
                }
                prev_sign = s;
            }
        }
        out.push((crossings as f64) / denom);
    }
    out
}

/// Spectral centroid per frame in Hz (returns `0.0` on silent frames instead of `NaN`).
pub fn spectral_centroid(mag: &[f64], n_bins: usize, n_frames: usize, sr: u32, n_fft: usize) -> Vec<f64> {
    if n_bins == 0 || n_frames == 0 || n_fft == 0 || mag.len() != n_bins * n_frames {
        return Vec::new();
    }
    let df = (sr as f64) / (n_fft as f64);
    let mut out = vec![0.0_f64; n_frames];
    for t in 0..n_frames {
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for k in 0..n_bins {
            let m = mag[k * n_frames + t].max(0.0);
            if m.is_finite() {
                num += (k as f64) * df * m;
                den += m;
            }
        }
        out[t] = if den > 1e-18 { num / den } else { 0.0 };
    }
    out
}

/// Spectral bandwidth (order-`p` weighted spread around centroid) in Hz (`0.0` on silent frames).
pub fn spectral_bandwidth(
    mag: &[f64],
    n_bins: usize,
    n_frames: usize,
    sr: u32,
    n_fft: usize,
    p: f64,
) -> Vec<f64> {
    if n_bins == 0 || n_frames == 0 || n_fft == 0 || p <= 0.0 || mag.len() != n_bins * n_frames {
        return Vec::new();
    }
    let centroids = spectral_centroid(mag, n_bins, n_frames, sr, n_fft);
    let df = (sr as f64) / (n_fft as f64);
    let inv_p = 1.0 / p;
    let mut out = vec![0.0_f64; n_frames];
    for t in 0..n_frames {
        let c = centroids[t];
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for k in 0..n_bins {
            let m = mag[k * n_frames + t].max(0.0);
            if m.is_finite() {
                let d = ((k as f64) * df - c).abs();
                num += m * d.powf(p);
                den += m;
            }
        }
        out[t] = if den > 1e-18 { (num / den).powf(inv_p) } else { 0.0 };
    }
    out
}

/// Spectral roll-off frequency in Hz for cumulative energy fraction `roll_percent` in `(0, 1]`.
pub fn spectral_rolloff(
    mag: &[f64],
    n_bins: usize,
    n_frames: usize,
    sr: u32,
    n_fft: usize,
    roll_percent: f64,
) -> Vec<f64> {
    if n_bins == 0 || n_frames == 0 || n_fft == 0 || mag.len() != n_bins * n_frames {
        return Vec::new();
    }
    let rp = roll_percent.clamp(0.0, 1.0);
    let df = (sr as f64) / (n_fft as f64);
    let mut out = vec![0.0_f64; n_frames];
    for t in 0..n_frames {
        let mut total = 0.0_f64;
        for k in 0..n_bins {
            let m = mag[k * n_frames + t].max(0.0);
            if m.is_finite() {
                total += m;
            }
        }
        if total <= 1e-18 {
            continue;
        }
        let target = total * rp;
        let mut cum = 0.0_f64;
        for k in 0..n_bins {
            let m = mag[k * n_frames + t].max(0.0);
            if m.is_finite() {
                cum += m;
            }
            if cum >= target {
                out[t] = (k as f64) * df;
                break;
            }
        }
    }
    out
}

/// Spectral flatness (Wiener entropy) computed in the log domain to avoid `f64` underflow/overflow.
pub fn spectral_flatness(mag: &[f64], n_bins: usize, n_frames: usize, amin: f64) -> Vec<f64> {
    if n_bins == 0 || n_frames == 0 || mag.len() != n_bins * n_frames {
        return Vec::new();
    }
    let floor = amin.max(1e-20);
    let inv_bins = 1.0 / (n_bins as f64);
    let mut out = vec![0.0_f64; n_frames];
    for t in 0..n_frames {
        let mut log_sum = 0.0_f64;
        let mut arith_sum = 0.0_f64;
        for k in 0..n_bins {
            let raw = mag[k * n_frames + t];
            let v = if raw.is_finite() { raw.max(floor) } else { floor };
            log_sum += v.ln();
            arith_sum += v;
        }
        let geom = (log_sum * inv_bins).exp();
        let arith = arith_sum * inv_bins;
        out[t] = (geom / arith).clamp(0.0, 1.0);
    }
    out
}

/// Safe `power_to_db` conversion: `10 * log10(max(S, amin) / max(ref_val, amin))`, optionally clipped at `top_db`.
pub fn power_to_db(power: &[f64], ref_val: f64, amin: f64, top_db: Option<f64>) -> Vec<f64> {
    if power.is_empty() {
        return Vec::new();
    }
    let floor = amin.max(1e-20);
    let ref_clamped = ref_val.abs().max(floor);
    let mut out = Vec::with_capacity(power.len());
    let mut max_db = f64::NEG_INFINITY;
    for &p in power {
        let v = if p.is_finite() { p.max(floor) } else { floor };
        let db = 10.0 * (v / ref_clamped).log10();
        if db > max_db {
            max_db = db;
        }
        out.push(db);
    }
    if let Some(top) = top_db {
        if top >= 0.0 && max_db.is_finite() {
            let min_db = max_db - top;
            for db in &mut out {
                if *db < min_db {
                    *db = min_db;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rms_and_zcr_basic() {
        let sig = vec![1.0, -1.0, 1.0, -1.0, 0.0, 0.0, 1.0, 1.0];
        let rms = rms_frames(&sig, 4, 4);
        assert_eq!(rms.len(), 2);
        assert!((rms[0] - 1.0).abs() < 1e-12);
        assert!((rms[1] - (0.5_f64).sqrt()).abs() < 1e-12);

        let zcr = zero_crossing_rate_frames(&sig, 4, 4);
        assert_eq!(zcr.len(), 2);
        assert!((zcr[0] - 1.0).abs() < 1e-12);
        assert!((zcr[1] - 0.0).abs() < 1e-12);
    }

    #[test]
    fn test_spectral_descriptors_silent_and_tone() {
        let n_bins = 5;
        let n_frames = 2;
        // Frame 0: pure energy at bin 2; Frame 1: silence
        let mag = vec![
            0.0, 0.0,
            0.0, 0.0,
            10.0, 0.0,
            0.0, 0.0,
            0.0, 0.0,
        ];
        let sr = 8000;
        let n_fft = 8;
        let c = spectral_centroid(&mag, n_bins, n_frames, sr, n_fft);
        assert!((c[0] - 2000.0).abs() < 1e-9);
        assert_eq!(c[1], 0.0);

        let bw = spectral_bandwidth(&mag, n_bins, n_frames, sr, n_fft, 2.0);
        assert!(bw[0].abs() < 1e-9);
        assert_eq!(bw[1], 0.0);

        let ro = spectral_rolloff(&mag, n_bins, n_frames, sr, n_fft, 0.85);
        assert!((ro[0] - 2000.0).abs() < 1e-9);
        assert_eq!(ro[1], 0.0);
    }

    #[test]
    fn test_flatness_and_power_to_db() {
        let flat = vec![2.0; 8];
        let sf = spectral_flatness(&flat, 8, 1, 1e-10);
        assert!((sf[0] - 1.0).abs() < 1e-9);

        let db = power_to_db(&[1.0, 0.1, 1e-12], 1.0, 1e-10, Some(80.0));
        assert!((db[0] - 0.0).abs() < 1e-9);
        assert!((db[1] + 10.0).abs() < 1e-9);
        assert!((db[2] + 80.0).abs() < 1e-9);
    }
}
