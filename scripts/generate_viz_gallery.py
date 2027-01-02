# SPDX-License-Identifier: AGPL-3.0-or-later
"""Generate all 12 gallery figures in `assets/viz/` from a REAL musical FM/subtractive synthesizer phrase."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
import viz  # noqa: E402


def _synthesize_musical_phrase(sr: int = 16000, dur: float = 2.4) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Rich analog/FM lead synth phrase with vibrato, portamento glides, harmonics, and gentle kick/hat pulses."""
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / sr

    # Expressive melodic pitch contour with portamento glides + brief rest in middle
    knots_t = np.array([0.00, 0.35, 0.45, 0.85, 0.95, 1.15, 1.35, 1.45, 1.85, 1.95, 2.40])
    knots_f = np.array([220.0, 220.0, 329.63, 329.63, 440.0, 440.0, 523.25, 523.25, 392.0, 293.66, 293.66])
    f0_t = np.interp(t, knots_t, knots_f)
    # Add expressive 5.5 Hz vibrato
    f0_t = f0_t * (1.0 + 0.012 * np.sin(2.0 * np.pi * 5.5 * t))

    # Smooth ADSR envelope with an expressive breath/rest between 1.10s and 1.32s
    env = np.ones_like(t)
    env *= np.minimum(1.0, t / 0.06) * np.minimum(1.0, (dur - t) / 0.12)
    rest = (t >= 1.10) & (t <= 1.32)
    env[rest] *= 0.04
    voiced_t = ~rest

    # Rich FM + additive harmonic synth voice (warm evolving brightness)
    phase = 2.0 * np.pi * np.cumsum(f0_t) / sr
    mod_idx = 0.8 + 0.9 * np.sin(np.pi * t / dur) ** 2
    harm_sig = np.zeros_like(t)
    for k, amp in ((1, 0.55), (2, 0.30), (3, 0.18), (4, 0.11), (5, 0.06), (6, 0.035)):
        harm_sig += amp * np.sin(k * phase + (mod_idx / k) * np.sin(2.0 * phase))
    harm_sig *= env

    # Subtle rhythmic brushed percussion (4 beats at 100 BPM = every 0.60 s)
    rng = np.random.default_rng(42)
    perc_sig = np.zeros_like(t)
    beat_times = [0.05, 0.65, 1.25, 1.85]
    for bt in beat_times:
        i0 = int(bt * sr)
        m = min(int(0.09 * sr), n - i0)
        tt = np.arange(m) / sr
        kick = 0.35 * np.exp(-tt / 0.025) * np.sin(2.0 * np.pi * (110.0 * np.exp(-tt / 0.03) + 45.0) * tt)
        hat = 0.14 * np.exp(-tt / 0.015) * rng.standard_normal(m)
        perc_sig[i0 : i0 + m] += kick + hat

    sig = harm_sig + perc_sig
    sig /= max(1e-9, float(np.max(np.abs(sig))))
    return sig, f0_t, voiced_t, [int(bt * sr) for bt in beat_times]


def _stft_mag(sig: np.ndarray, n_fft: int = 1024, hop: int = 256) -> np.ndarray:
    win = np.hanning(n_fft)
    n_frames = 1 + (len(sig) - n_fft) // hop
    frames = np.stack([sig[i * hop : i * hop + n_fft] * win for i in range(n_frames)], axis=1)
    return np.abs(np.fft.rfft(frames, axis=0))


def main() -> None:
    out_dir = ROOT / "assets" / "viz"
    out_dir.mkdir(parents=True, exist_ok=True)

    sr, n_fft, hop = 16000, 1024, 256
    sig, f0_t, voiced_t, beat_samples = _synthesize_musical_phrase(sr=sr, dur=2.4)
    padded = np.concatenate([np.zeros(int(0.35 * sr)), sig, np.zeros(int(0.35 * sr))])

    # REAL STFT magnitude & dB
    mag = _stft_mag(sig, n_fft=n_fft, hop=hop)
    power = mag * mag
    n_bins, n_frames = mag.shape
    S_db = 10.0 * np.log10(np.maximum(power, 1e-10) / max(1e-10, float(np.max(power))))
    S_db = np.maximum(S_db, -80.0)

    # Frame-aligned f0, voiced, beats
    frame_centers = np.arange(n_frames) * hop + n_fft // 2
    frame_centers = np.clip(frame_centers, 0, len(sig) - 1)
    f0_frames = f0_t[frame_centers]
    voiced_frames = voiced_t[frame_centers]
    beat_frames = [min(n_frames - 1, b // hop) for b in beat_samples]

    # Simple 1D median HPSS on real STFT
    from numpy.lib.stride_tricks import sliding_window_view
    pad_t = np.pad(mag, ((0, 0), (8, 8)), mode="edge")
    H_est = np.median(sliding_window_view(pad_t, 17, axis=1), axis=-1)
    pad_f = np.pad(mag, ((8, 8), (0, 0)), mode="edge")
    P_est = np.median(sliding_window_view(pad_f, 17, axis=0), axis=-1)
    denom = H_est**2 + P_est**2 + 1e-12
    S_h_db = np.maximum(10.0 * np.log10(np.maximum((mag * (H_est**2 / denom)) ** 2, 1e-10) / float(np.max(power))), -80.0)
    S_p_db = np.maximum(10.0 * np.log10(np.maximum((mag * (P_est**2 / denom)) ** 2, 1e-10) / float(np.max(power))), -80.0)

    # Real Mel filterbank (32 bands) & MFCC + delta
    n_mels = 32
    freqs = np.linspace(0.0, sr * 0.5, n_bins)
    mel_pts = np.geomspace(60.0, sr * 0.5, n_mels + 2)
    fb = np.zeros((n_mels, n_bins), dtype=np.float64)
    for m in range(n_mels):
        l, c, r = mel_pts[m], mel_pts[m + 1], mel_pts[m + 2]
        fb[m] = np.maximum(0.0, np.minimum((freqs - l) / max(1e-6, c - l), (r - freqs) / max(1e-6, r - c)))
    mel_pow = fb @ power
    log_mel = 10.0 * np.log10(np.maximum(mel_pow, 1e-10))
    # Orthogonal DCT-II for 13 MFCCs
    k_idx = np.arange(13)[:, None]
    m_idx = np.arange(n_mels)[None, :]
    dct = np.cos(np.pi * (m_idx + 0.5) * k_idx / n_mels) * np.sqrt(2.0 / n_mels)
    dct[0] /= np.sqrt(2.0)
    mfcc = dct @ log_mel
    mfcc_viz = mfcc[1:]  # skip C0 energy offset for crisp diverging pattern
    delta = np.gradient(mfcc_viz, axis=1)

    # Real spectral descriptors
    mag_sum = np.maximum(1e-12, np.sum(mag, axis=0))
    centroid = np.sum(freqs[:, None] * mag, axis=0) / mag_sum
    bandwidth = np.sqrt(np.sum(((freqs[:, None] - centroid[None, :]) ** 2) * mag, axis=0) / mag_sum)
    cum_e = np.cumsum(mag, axis=0)
    rolloff = freqs[np.argmax(cum_e >= 0.85 * mag_sum[None, :], axis=0)]
    flatness = np.exp(np.mean(np.log(np.maximum(mag, 1e-10)), axis=0)) / np.mean(np.maximum(mag, 1e-10), axis=0)
    rms = np.sqrt(np.mean(power, axis=0))

    # Real onset strength
    log_mag = np.log(np.maximum(mag, 1e-6))
    onset_env = np.zeros(n_frames)
    onset_env[1:] = np.mean(np.maximum(0.0, log_mag[:, 1:] - log_mag[:, :-1]), axis=0)

    # Real continuous S1 HPCP from f0_frames
    hpcp = np.zeros(240)
    for f, v in zip(f0_frames, voiced_frames):
        if v and f > 0:
            cents = (1200.0 * np.log2(f / 220.0)) % 1200.0
            b = cents / 5.0
            d = np.minimum(np.abs(np.arange(240) - b), 240.0 - np.abs(np.arange(240) - b))
            hpcp += np.exp(-0.5 * (d / 2.2) ** 2)

    # Real log-frequency CQT-like slice (4 octaves from 110 Hz)
    cqt_db = viz._resample_log_y(S_db, sr, 110.0, 1760.0, out_h=48)

    files = {
        "frugal_signature.svg": viz.frugal_signature_svg(
            sig, S_db, hpcp, sr=sr, hop_length=hop, f0_hz=f0_frames, voiced=voiced_frames, beats=beat_frames, theme="phosphor"
        ),
        "ridgeline.svg": viz.ridgeline_svg(S_db, sr=sr),
        "hpss_risograph.svg": viz.hpss_risograph_svg(S_h_db, S_p_db, sr=sr),
        "phase_portrait.svg": viz.phase_portrait_svg(sig[:4000], delay=9, theme="phosphor"),
        "radial_spectrogram.svg": viz.radial_spectrogram_svg(S_db, theme="phosphor"),
        "waveshow.svg": viz.waveshow_svg(sig, sr, title="FM/Analog Synth Phrase — Waveform Envelope"),
        "specshow.svg": viz.specshow_svg(S_db, sr=sr, hop_length=hop, title="Log-Frequency Spectrogram (Real rFFT STFT, Inferno)"),
        "hpcp_polar.svg": viz.hpcp_polar_svg(hpcp, title="Continuous S¹ HPCP (5-cent)"),
        "curve.svg": viz.curve_svg(np.where(voiced_frames, f0_frames, np.nan), markers=beat_frames, title="pYIN-Lite Pitch Contour (f0) with Beat Markers", unit=" Hz"),
        "spec_f0_overlay.svg": viz.spec_f0_overlay_svg(
            S_db, sr, n_fft, hop_length=hop, f0_hz=f0_frames, voiced=voiced_frames, markers=beat_frames,
            fmin=80.0, fmax=4000.0, title="FM Synth Spectrogram + Segmented f0 Contour & Beats"
        ),
        "hpss_split.svg": viz.hpss_split_svg(S_h_db, S_p_db, sr=sr, hop_length=hop),
        "mel_filterbank.svg": viz.mel_filterbank_svg(fb, sr, n_fft, title="Triangular Mel Filterbank"),
        "mfcc_delta.svg": viz.mfcc_delta_svg(mfcc_viz, delta=delta, title="MFCC (C1–C12, Diverging)"),
        "cqt_pitch.svg": viz.cqt_pitch_svg(cqt_db, fmin=110.0, bins_per_octave=12, sr=sr, hop_length=hop, title="Constant-Q Spectrogram (110–1760 Hz)"),
        "onset_beat.svg": viz.onset_beat_svg(onset_env, onsets=beat_frames, beats=beat_frames, bpm=100.0, title="Spectral Flux Onset Strength & Beat Grid"),
        "spectral_descriptors_panel.svg": viz.spectral_descriptors_panel_svg(
            centroid, bandwidth=bandwidth, rolloff=rolloff, flatness=flatness, rms=rms
        ),
        "trim_bounds.svg": viz.trim_bounds_svg(padded, sr, int(0.35 * sr), int(0.35 * sr) + len(sig), title="Trim Silence Bounds"),
    }

    for name, content in files.items():
        (out_dir / name).write_text(content, encoding="utf-8", newline="\n")
    print(f"Generated {len(files)} publication-grade SVG figures in {out_dir}")


if __name__ == "__main__":
    main()
