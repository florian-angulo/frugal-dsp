// SPDX-License-Identifier: AGPL-3.0-or-later
//! Wave 4: silence trimming, local-regression temporal delta features, and safe RMS normalization
//! (`0 unsafe`, pure `f64`).

/// Trim leading and trailing samples whose frame RMS falls more than `top_db` below the peak RMS.
/// Returns `(trimmed_signal, start_sample, end_sample)` (exclusive).
pub fn trim_silence(
    signal: &[f64],
    top_db: f64,
    frame_length: usize,
    hop_length: usize,
) -> (Vec<f64>, usize, usize) {
    if signal.is_empty() || frame_length == 0 || hop_length == 0 {
        return (Vec::new(), 0, 0);
    }
    let flen = frame_length.min(signal.len());
    let n_frames = 1 + (signal.len() - flen) / hop_length;
    let mut rms = Vec::with_capacity(n_frames);
    let mut max_rms = 0.0_f64;
    let inv_len = 1.0 / (flen as f64);

    for t in 0..n_frames {
        let start = t * hop_length;
        let end = (start + flen).min(signal.len());
        let mut sum_sq = 0.0_f64;
        for &x in &signal[start..end] {
            if x.is_finite() {
                sum_sq += x * x;
            }
        }
        let r = (sum_sq * inv_len).sqrt();
        if r > max_rms {
            max_rms = r;
        }
        rms.push(r);
    }

    if max_rms <= 1e-18 {
        return (Vec::new(), 0, 0);
    }
    let thresh = max_rms * 10.0_f64.powf(-top_db.abs() / 20.0);
    let first = rms.iter().position(|&r| r >= thresh);
    let last = rms.iter().rposition(|&r| r >= thresh);
    match (first, last) {
        (Some(f), Some(l)) => {
            let start_idx = (f * hop_length).min(signal.len());
            let end_idx = (l * hop_length + flen).min(signal.len());
            (signal[start_idx..end_idx].to_vec(), start_idx, end_idx)
        }
        _ => (Vec::new(), 0, 0),
    }
}

/// First-order temporal derivative (delta) via centered linear regression over `width` frames
/// (forced odd >= 3) with edge-clamped boundary padding. Output shape: `(n_features, n_frames)`.
pub fn delta_features(data: &[f64], n_features: usize, n_frames: usize, width: usize) -> Vec<f64> {
    if n_features == 0 || n_frames == 0 || data.len() != n_features * n_frames {
        return Vec::new();
    }
    let w = if width < 3 {
        3
    } else if width.is_multiple_of(2) {
        width + 1
    } else {
        width
    };
    let half = (w / 2) as isize;
    let denom: f64 = (1..=half).map(|n| 2.0 * (n as f64) * (n as f64)).sum();
    let mut out = vec![0.0_f64; n_features * n_frames];
    let max_t = (n_frames - 1) as isize;

    for f in 0..n_features {
        let row = &data[f * n_frames..(f + 1) * n_frames];
        let dst = &mut out[f * n_frames..(f + 1) * n_frames];
        for t in 0..n_frames {
            let ti = t as isize;
            let mut num = 0.0_f64;
            for n in 1..=half {
                let p_idx = (ti + n).clamp(0, max_t) as usize;
                let m_idx = (ti - n).clamp(0, max_t) as usize;
                let vp = if row[p_idx].is_finite() { row[p_idx] } else { 0.0 };
                let vm = if row[m_idx].is_finite() { row[m_idx] } else { 0.0 };
                num += (n as f64) * (vp - vm);
            }
            dst[t] = num / denom;
        }
    }
    out
}

/// Safe RMS normalization to `target_db` (dBFS) with optional peak limiting at `ceiling_db`.
/// Returns an all-zero copy on silent input instead of `NaN`/`Inf`.
pub fn normalize_rms(signal: &[f64], target_db: f64, ceiling_db: f64) -> Vec<f64> {
    if signal.is_empty() {
        return Vec::new();
    }
    let mut sum_sq = 0.0_f64;
    let mut peak = 0.0_f64;
    for &x in signal {
        if x.is_finite() {
            sum_sq += x * x;
            let a = x.abs();
            if a > peak {
                peak = a;
            }
        }
    }
    let rms = (sum_sq / (signal.len() as f64)).sqrt();
    if rms <= 1e-18 || peak <= 1e-18 {
        return vec![0.0_f64; signal.len()];
    }
    let target_rms = 10.0_f64.powf(target_db / 20.0);
    let ceiling = 10.0_f64.powf(ceiling_db / 20.0);
    let gain = (target_rms / rms).min(ceiling / peak);
    signal
        .iter()
        .map(|&x| if x.is_finite() { x * gain } else { 0.0 })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_trim_silence() {
        let mut sig = vec![0.0_f64; 100];
        for x in &mut sig[30..70] {
            *x = 1.0;
        }
        let (trimmed, s, e) = trim_silence(&sig, 20.0, 10, 10);
        assert_eq!(s, 30);
        assert_eq!(e, 70);
        assert_eq!(trimmed.len(), 40);

        let (empty, es, ee) = trim_silence(&vec![0.0; 50], 20.0, 10, 10);
        assert!(empty.is_empty());
        assert_eq!((es, ee), (0, 0));
    }

    #[test]
    fn test_delta_linear_ramp() {
        // Constant slope = 2.0 per frame
        let data = vec![0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0];
        let d = delta_features(&data, 1, 7, 3);
        assert_eq!(d.len(), 7);
        for t in 1..6 {
            assert!((d[t] - 2.0).abs() < 1e-12, "d[{t}]={}", d[t]);
        }
    }

    #[test]
    fn test_normalize_rms_and_silence() {
        let sig = vec![0.1, -0.1, 0.1, -0.1];
        let out = normalize_rms(&sig, -6.0, -1.0);
        let peak = out.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        assert!((peak - 10.0_f64.powf(-6.0 / 20.0)).abs() < 1e-9);

        let silent = normalize_rms(&[0.0; 8], -14.0, -1.0);
        assert!(silent.iter().all(|&v| v == 0.0));
    }
}
