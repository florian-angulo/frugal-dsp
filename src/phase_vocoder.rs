// SPDX-License-Identifier: AGPL-3.0-or-later
//! Wave 6: Phase vocoder time-stretching on a complex STFT matrix (`0 unsafe`, pure `f64`).

use rustfft::num_complex::Complex64;
use std::f64::consts::PI;

/// Wrap phase difference into `[-PI, PI]`.
#[inline]
fn wrap_phase(x: f64) -> f64 {
    let two_pi = 2.0 * PI;
    let mut y = (x + PI).rem_euclid(two_pi) - PI;
    if y == -PI && x > 0.0 {
        y = PI;
    }
    y
}

/// Phase-vocoder time stretch of a complex STFT `(n_bins, n_frames)` by factor `rate`.
/// `rate > 1.0` speeds up (shorter output); `rate < 1.0` slows down (longer output).
/// Returns `(out_data, n_out_frames)` in row-major `(n_bins, n_out_frames)` order.
pub fn phase_vocoder(
    stft: &[Complex64],
    n_bins: usize,
    n_frames: usize,
    hop_length: usize,
    rate: f64,
) -> (Vec<Complex64>, usize) {
    if n_bins == 0 || n_frames < 2 || hop_length == 0 || rate <= 0.0 || !rate.is_finite() || stft.len() != n_bins * n_frames {
        return (Vec::new(), 0);
    }
    let n_out = ((n_frames as f64) / rate).floor().max(1.0) as usize;
    let n_fft = (n_bins - 1) * 2;
    let two_pi = 2.0 * PI;
    let phi_advance: Vec<f64> = (0..n_bins)
        .map(|k| two_pi * (hop_length as f64) * (k as f64) / (n_fft as f64))
        .collect();

    let mut phase_acc: Vec<f64> = (0..n_bins).map(|k| stft[k * n_frames].arg()).collect();
    let mut out = vec![Complex64::new(0.0, 0.0); n_bins * n_out];

    for t_out in 0..n_out {
        let t_pos = (t_out as f64) * rate;
        let t0 = (t_pos.floor() as usize).min(n_frames - 2);
        let alpha = (t_pos - (t0 as f64)).clamp(0.0, 1.0);
        let t1 = t0 + 1;

        for k in 0..n_bins {
            let c0 = stft[k * n_frames + t0];
            let c1 = stft[k * n_frames + t1];
            let m0 = c0.norm();
            let m1 = c1.norm();
            let mag = (1.0 - alpha) * m0 + alpha * m1;

            out[k * n_out + t_out] = Complex64::from_polar(mag, phase_acc[k]);

            // Advance phase accumulator
            let dphase = c1.arg() - c0.arg() - phi_advance[k];
            let wrapped = wrap_phase(dphase);
            phase_acc[k] += phi_advance[k] + wrapped;
        }
    }
    (out, n_out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_phase_vocoder_lengths_and_magnitude() {
        let n_bins = 9; // n_fft = 16
        let n_frames = 10;
        let mut stft = vec![Complex64::new(0.0, 0.0); n_bins * n_frames];
        for t in 0..n_frames {
            stft[2 * n_frames + t] = Complex64::from_polar(1.0, (t as f64) * 0.5);
        }
        let (out_fast, nf_fast) = phase_vocoder(&stft, n_bins, n_frames, 4, 2.0);
        assert_eq!(nf_fast, 5);
        assert_eq!(out_fast.len(), n_bins * nf_fast);
        for t in 0..nf_fast {
            assert!((out_fast[2 * nf_fast + t].norm() - 1.0).abs() < 1e-9);
        }
        let (out_slow, nf_slow) = phase_vocoder(&stft, n_bins, n_frames, 4, 0.5);
        assert_eq!(nf_slow, 20);
        assert_eq!(out_slow.len(), n_bins * nf_slow);
    }
}
