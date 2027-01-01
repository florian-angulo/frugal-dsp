# SPDX-License-Identifier: AGPL-3.0-or-later
"""Smoke and parity tests for Waves 1–7 exported by `frugal_dsp` (34 primitives)."""
from __future__ import annotations

import numpy as np
import pytest

frugal_dsp = pytest.importorskip("frugal_dsp")


def test_wave1_descriptors_and_istft() -> None:
    sr = 8000
    t = np.arange(sr // 2, dtype=np.float64) / sr
    sig = np.sin(2.0 * np.pi * 440.0 * t)
    stft = np.ascontiguousarray(frugal_dsp.stft_hann_rfft_rs(sig, 512, 128).T)
    mag = np.abs(stft)

    rec = frugal_dsp.istft_hann_irfft_rs(stft, 512, 128, 512, len(sig))
    assert rec.shape == sig.shape
    assert np.all(np.isfinite(rec))

    rms = frugal_dsp.rms_rs(sig, 512, 128)
    zcr = frugal_dsp.zero_crossing_rate_rs(sig, 512, 128)
    assert rms.ndim == 1 and zcr.ndim == 1
    assert np.all(rms >= 0.0) and np.all((zcr >= 0.0) & (zcr <= 1.0))

    c = frugal_dsp.spectral_centroid_rs(mag, sr, 512)
    bw = frugal_dsp.spectral_bandwidth_rs(mag, sr, 512, 2.0)
    ro = frugal_dsp.spectral_rolloff_rs(mag, sr, 512, 0.85)
    sf = frugal_dsp.spectral_flatness_rs(mag, 1e-10)
    assert np.all(np.isfinite(c)) and np.all(np.isfinite(bw))
    assert np.all(np.isfinite(ro)) and np.all((sf >= 0.0) & (sf <= 1.0))

    db = frugal_dsp.power_to_db_rs(np.array([1.0, 0.1, 1e-12]), 1.0, 1e-10, 80.0)
    assert abs(float(db[0])) < 1e-9
    assert abs(float(db[1]) + 10.0) < 1e-9
    assert abs(float(db[2]) + 80.0) < 1e-9


def test_wave2_to_7_mel_rhythm_effects_cqt_pv_extras() -> None:
    sr = 8000
    t = np.arange(sr, dtype=np.float64) / sr
    sig = np.sin(2.0 * np.pi * 440.0 * t)
    stft = np.ascontiguousarray(frugal_dsp.stft_hann_rfft_rs(sig, 512, 128).T)
    mag = np.abs(stft)
    power = mag * mag

    # Wave 2: Mel / MFCC / Onset strength
    fb = frugal_dsp.mel_filterbank_rs(sr, 512, 32, 0.0, 4000.0, False, True)
    mel = frugal_dsp.melspectrogram_rs(power, sr, 512, 32, 0.0, 4000.0, False, True)
    mfcc = frugal_dsp.mfcc_rs(mel, 13, 1e-10)
    onset_env = frugal_dsp.onset_strength_rs(mag, 1e-10)
    assert fb.shape == (32, 257)
    assert mel.shape[0] == 32
    assert mfcc.shape[0] == 13
    assert onset_env.shape == (mag.shape[1],)

    # Wave 3: Tempo / Beat track / Spectral contrast
    bpm = frugal_dsp.tempo_rs(onset_env, sr, 128, 120.0, 40.0, 240.0)
    assert 40.0 <= bpm <= 240.0
    beats = frugal_dsp.beat_track_rs(onset_env, sr, 128, bpm, 100.0)
    assert isinstance(beats, list)
    sc = frugal_dsp.spectral_contrast_rs(mag, sr, 512, 200.0, 4, 0.02)
    assert sc.shape == (5, mag.shape[1])

    # Wave 4: Trim / Delta / Normalize
    padded = np.concatenate([np.zeros(1000), sig, np.zeros(1000)])
    trimmed, s, e = frugal_dsp.trim_silence_rs(padded, 40.0, 256, 128)
    assert s < e and len(trimmed) == e - s
    delta = frugal_dsp.delta_features_rs(mfcc, 5)
    assert delta.shape == mfcc.shape
    norm = frugal_dsp.normalize_rms_rs(sig, -14.0, -1.0)
    assert norm.shape == sig.shape and np.all(np.isfinite(norm))

    # Wave 5: CQT
    cqt = frugal_dsp.cqt_mag_rs(sig[:4000], sr, 512, 220.0, 24, 12, 1.0)
    assert cqt.shape[0] == 24 and np.all(np.isfinite(cqt))

    # Wave 6: Phase vocoder
    pv = frugal_dsp.phase_vocoder_rs(stft, 128, 1.5)
    assert pv.shape[0] == stft.shape[0] and pv.shape[1] >= 1

    # Wave 7: Amplitude to dB / Pre & De-emphasis / Onset detect
    adb = frugal_dsp.amplitude_to_db_rs(np.array([1.0, 0.1]), 1.0, 1e-5, 80.0)
    assert abs(float(adb[1]) + 20.0) < 1e-9
    pre = frugal_dsp.preemphasis_rs(sig, 0.97)
    rec = frugal_dsp.deemphasis_rs(pre, 0.97)
    assert np.allclose(sig, rec, atol=1e-10)
    onsets = frugal_dsp.onset_detect_rs(np.array([0.0, 0.8, 0.2, 0.9, 0.1]), 0.5, 2)
    assert onsets == [1, 3]
