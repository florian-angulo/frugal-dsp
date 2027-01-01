# SPDX-License-Identifier: AGPL-3.0-or-later
"""Generate all 12 real editorial SVG gallery figures in `assets/viz/` using `python/viz.py`."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
import viz  # noqa: E402


def main() -> None:
    out_dir = ROOT / "assets" / "viz"
    out_dir.mkdir(parents=True, exist_ok=True)

    sr = 16000
    t = np.arange(sr, dtype=np.float64) / sr
    # Synthetic harmonic + percussive + microtonal test signal
    harm = 0.55 * np.sin(2.0 * np.pi * 440.0 * t) + 0.30 * np.sin(2.0 * np.pi * 880.0 * t) + 0.15 * np.sin(2.0 * np.pi * 1320.0 * t)
    perc = np.zeros_like(t)
    for beat_t in (0.15, 0.40, 0.65, 0.90):
        idx = int(beat_t * sr)
        n = min(400, sr - idx)
        perc[idx : idx + n] += 0.9 * np.exp(-np.arange(n) / 45.0) * np.sin(2.0 * np.pi * 2400.0 * np.arange(n) / sr)
    sig = harm + perc
    padded = np.concatenate([np.zeros(2400), sig, np.zeros(2400)])

    # Synthetic 2D spectrogram matrices (n_bins, n_frames)
    n_bins, n_frames = 64, 80
    tt = np.linspace(0.0, 1.0, n_frames)
    ff = np.linspace(0.0, 1.0, n_bins)[:, None]
    S_h = -75.0 + 68.0 * (np.exp(-((ff - 0.18) / 0.03) ** 2) + 0.7 * np.exp(-((ff - 0.36) / 0.03) ** 2))
    S_h = np.broadcast_to(S_h, (n_bins, n_frames)).copy()
    S_p = np.full((n_bins, n_frames), -78.0)
    for c in (12, 32, 52, 72):
        S_p[:, max(0, c - 1) : min(n_frames, c + 2)] = -12.0
    S_db = np.maximum(S_h, S_p)

    # f0 with unvoiced gap
    f0 = 440.0 + 45.0 * np.sin(2.0 * np.pi * 2.0 * tt)
    voiced = np.ones(n_frames, dtype=bool)
    voiced[34:46] = False

    # Continuous S1 HPCP (240 bins = 5-cent resolution)
    bins = np.arange(240, dtype=np.float64)
    hpcp = (
        np.exp(-0.5 * ((bins - 40.0) / 4.0) ** 2)
        + 0.75 * np.exp(-0.5 * ((bins - 110.0) / 4.5) ** 2)
        + 0.60 * np.exp(-0.5 * ((bins - 177.0) / 5.0) ** 2)
    )

    # Triangular Mel filterbank (24 bands x 129 bins)
    fb = np.zeros((24, 129), dtype=np.float64)
    centers = np.geomspace(2, 126, 26)
    for m in range(24):
        l, c, r = centers[m], centers[m + 1], centers[m + 2]
        ks = np.arange(129, dtype=np.float64)
        fb[m] = np.maximum(0.0, np.minimum((ks - l) / max(1e-6, c - l), (r - ks) / max(1e-6, r - c)))

    # Signed MFCC & delta
    mfcc = 18.0 * np.cos(np.outer(np.linspace(0.5, 4.0, 13), tt * np.pi))
    delta = np.gradient(mfcc, axis=1)

    # CQT (48 bins = 4 octaves @ 12 bpo)
    cqt = -70.0 + 62.0 * np.exp(-0.5 * ((np.arange(48)[:, None] - (18.0 + 6.0 * np.sin(2 * np.pi * tt))) / 2.0) ** 2)

    # Onset strength & descriptors
    env = 0.15 + 0.85 * np.maximum(0.0, np.sin(2.0 * np.pi * 4.0 * tt) ** 8)
    onsets = [12, 32, 52, 72]
    beats = [12, 32, 52, 72]

    files = {
        "waveshow.svg": viz.waveshow_svg(sig, sr, title="waveshow_svg — Waveform Envelope"),
        "specshow.svg": viz.specshow_svg(S_db, title="specshow_svg — CVD-Safe Spectrogram (dB)"),
        "hpcp_polar.svg": viz.hpcp_polar_svg(hpcp, title="hpcp_polar_svg — Continuous S¹ HPCP"),
        "curve.svg": viz.curve_svg(f0, markers=onsets, title="curve_svg — 1D Contour + Markers", unit=" Hz"),
        "spec_f0_overlay.svg": viz.spec_f0_overlay_svg(
            S_db, sr, 512, f0_hz=f0, voiced=voiced, markers=beats, title="spec_f0_overlay_svg — Spectrogram + f0 + Beats"
        ),
        "hpss_split.svg": viz.hpss_split_svg(S_h, S_p),
        "mel_filterbank.svg": viz.mel_filterbank_svg(fb, sr, 256, title="mel_filterbank_svg — Triangular Mel Bank"),
        "mfcc_delta.svg": viz.mfcc_delta_svg(mfcc, delta=delta, title="mfcc_delta_svg — MFCC & Temporal Delta"),
        "cqt_pitch.svg": viz.cqt_pitch_svg(cqt, fmin=65.41, bins_per_octave=12, title="cqt_pitch_svg — CQT Octave Grid"),
        "onset_beat.svg": viz.onset_beat_svg(env, onsets=onsets, beats=beats, bpm=120.0, title="onset_beat_svg — Onsets & Beats"),
        "spectral_descriptors_panel.svg": viz.spectral_descriptors_panel_svg(
            900.0 + 350.0 * env,
            bandwidth=220.0 + 80.0 * env,
            rolloff=2400.0 + 600.0 * env,
            flatness=0.12 + 0.25 * env,
            rms=0.10 + 0.40 * env,
        ),
        "trim_bounds.svg": viz.trim_bounds_svg(padded, sr, 2400, 2400 + sr, title="trim_bounds_svg — Trim Silence Bounds"),
    }

    for name, content in files.items():
        (out_dir / name).write_text(content, encoding="utf-8", newline="\n")
    print(f"Generated {len(files)} SVG figures in {out_dir}")


if __name__ == "__main__":
    main()
