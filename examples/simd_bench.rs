// SPDX-License-Identifier: AGPL-3.0-or-later
//! Reproducible single-core CPU benchmark for frugal-dsp v0.2 (portable safe SIMD, 0 unsafe).
//! Run with: `cargo run --release --example simd_bench`

use std::time::Instant;

use frugal_dsp::{
    advanced::hpss_harmonic_mask_core,
    dsp::{compute_hpcp_counts_core, track_f0_cmndf_core},
    mel::{melspectrogram, mfcc_from_mel},
};

fn main() {
    let sr = 44_100_usize;
    let duration_s = 10;
    let n_samples = sr * duration_s;
    let signal: Vec<f64> = (0..n_samples)
        .map(|i| {
            let t = i as f64 / sr as f64;
            0.5 * (2.0 * std::f64::consts::PI * 220.0 * t).sin()
                + 0.25 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()
                + 0.1 * (2.0 * std::f64::consts::PI * 880.0 * t).sin()
        })
        .collect();

    // 1. CMNDF (YIN)
    let t0 = Instant::now();
    let (f0, _) = track_f0_cmndf_core(&signal, sr, 2048, 512, 60.0, 1200.0, 0.15).unwrap();
    let dt_cmndf = t0.elapsed().as_secs_f64() * 1e3;
    println!("CMNDF (10s @ 44.1kHz, {} frames): {:.2} ms", f0.len(), dt_cmndf);

    // 2. HPCP
    let t1 = Instant::now();
    let (hpcp, n_used) = compute_hpcp_counts_core(
        &signal, sr, 440.0, 4096, 512, 60.0, 3500.0, 10.0, 120, 8, 0.6,
    )
    .unwrap();
    let dt_hpcp = t1.elapsed().as_secs_f64() * 1e3;
    println!("HPCP ({} bins, {} frames): {:.2} ms", hpcp.len(), n_used, dt_hpcp);

    // 3. HPSS (Wiener mask)
    let n_frames = 400;
    let n_bins = 513;
    let mag: Vec<f64> = (0..n_frames * n_bins)
        .map(|i| ((i % 97) as f64 + 1.0) * 0.01)
        .collect();
    let t2 = Instant::now();
    let mask = hpss_harmonic_mask_core(&mag, n_frames, n_bins, 31, 31, 2.0).unwrap();
    let dt_hpss = t2.elapsed().as_secs_f64() * 1e3;
    println!("HPSS ({}x{}, {} elems): {:.2} ms", n_frames, n_bins, mask.len(), dt_hpss);

    // 4. Melspectrogram + MFCC
    let power: Vec<f64> = (0..n_bins * n_frames)
        .map(|i| ((i % 53) as f64 + 0.5) * 0.02)
        .collect();
    let t3 = Instant::now();
    let mel = melspectrogram(&power, n_bins, n_frames, sr as u32, 1024, 128, 0.0, 22050.0, false, true);
    let mfcc = mfcc_from_mel(&mel, 128, n_frames, 20, 1e-10);
    let dt_mel = t3.elapsed().as_secs_f64() * 1e3;
    println!("Mel+MFCC ({}x{}, {} mfcc): {:.2} ms", 128, n_frames, mfcc.len(), dt_mel);
}
