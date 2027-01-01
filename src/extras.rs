// SPDX-License-Identifier: AGPL-3.0-or-later
//! Wave 7 (librosa gap-closure): `amplitude_to_db`, `preemphasis`/`deemphasis`,
//! and peak-picking `onset_detect` (`0 unsafe`, pure `f64`).

/// Safe `amplitude_to_db`: `20 * log10(max(|x|, amin) / max(|ref_val|, amin))`, optionally clipped at `top_db`.
pub fn amplitude_to_db(amp: &[f64], ref_val: f64, amin: f64, top_db: Option<f64>) -> Vec<f64> {
    if amp.is_empty() {
        return Vec::new();
    }
    let floor = amin.max(1e-20);
    let ref_clamped = ref_val.abs().max(floor);
    let mut out = Vec::with_capacity(amp.len());
    let mut max_db = f64::NEG_INFINITY;
    for &a in amp {
        let v = if a.is_finite() { a.abs().max(floor) } else { floor };
        let db = 20.0 * (v / ref_clamped).log10();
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

/// First-order pre-emphasis filter: `y[n] = x[n] - coef * x[n - 1]`.
pub fn preemphasis(signal: &[f64], coef: f64) -> Vec<f64> {
    if signal.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(signal.len());
    out.push(if signal[0].is_finite() { signal[0] } else { 0.0 });
    for i in 1..signal.len() {
        let x = if signal[i].is_finite() { signal[i] } else { 0.0 };
        let prev = if signal[i - 1].is_finite() { signal[i - 1] } else { 0.0 };
        out.push(x - coef * prev);
    }
    out
}

/// Exact inverse de-emphasis filter: `y[n] = x[n] + coef * y[n - 1]`.
pub fn deemphasis(signal: &[f64], coef: f64) -> Vec<f64> {
    if signal.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(signal.len());
    let mut prev = if signal[0].is_finite() { signal[0] } else { 0.0 };
    out.push(prev);
    for &raw in &signal[1..] {
        let x = if raw.is_finite() { raw } else { 0.0 };
        let y = x + coef * prev;
        out.push(y);
        prev = y;
    }
    out
}

/// Peak-picking onset detector on a 1D onset-strength envelope.
/// A frame `i` is reported if it is a strict local maximum above `threshold` and separated
/// from the previous onset by at least `wait` frames.
pub fn onset_detect(onset_env: &[f64], threshold: f64, wait: usize) -> Vec<usize> {
    let n = onset_env.len();
    if n < 3 {
        return Vec::new();
    }
    let mut onsets = Vec::new();
    let mut last_onset: Option<usize> = None;
    for i in 1..(n - 1) {
        let cur = onset_env[i];
        let prev = onset_env[i - 1];
        let next = onset_env[i + 1];
        if !(cur.is_finite() && prev.is_finite() && next.is_finite()) {
            continue;
        }
        if cur > threshold && cur >= prev && cur > next {
            let ok = match last_onset {
                Some(lo) => i.saturating_sub(lo) >= wait,
                None => true,
            };
            if ok {
                onsets.push(i);
                last_onset = Some(i);
            }
        }
    }
    onsets
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_amplitude_to_db() {
        let db = amplitude_to_db(&[1.0, 0.1, 1e-12], 1.0, 1e-5, Some(80.0));
        assert!((db[0] - 0.0).abs() < 1e-9);
        assert!((db[1] + 20.0).abs() < 1e-9);
        assert!((db[2] + 80.0).abs() < 1e-9);
    }

    #[test]
    fn test_preemphasis_deemphasis_roundtrip() {
        let sig = vec![0.2, -0.5, 0.8, 0.1, -0.3, 0.4];
        let pre = preemphasis(&sig, 0.97);
        let rec = deemphasis(&pre, 0.97);
        for (a, b) in sig.iter().zip(rec.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn test_onset_detect_refractory() {
        let env = vec![0.0, 0.8, 0.2, 0.9, 0.1, 0.0, 0.7, 0.1];
        let onsets = onset_detect(&env, 0.5, 3);
        assert_eq!(onsets, vec![1, 6]);
    }
}
