# SPDX-License-Identifier: AGPL-3.0-or-later
import sys
from pathlib import Path

import frugal_dsp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
import compat  # noqa: E402


def test_smoke_yin_and_reassigned_stft() -> None:
    sr = 22050
    t = np.arange(sr, dtype=np.float64) / sr
    sig = np.sin(2.0 * np.pi * 440.0 * t)
    f0, voiced = frugal_dsp.track_f0_pyin_viterbi_rs(sig, sr)
    assert np.any(voiced)
    assert abs(float(np.median(f0[voiced])) - 440.0) < 1.5
    mag, freqs = frugal_dsp.reassigned_stft_freqs_rs(sig[:4096], sr, 2048, 512)
    best_k = int(np.argmax(mag[0]))
    assert abs(float(freqs[0, best_k]) - 440.0) < 0.25


def test_compat_shim_and_efficiency_card() -> None:
    sr = 22050
    t = np.arange(sr, dtype=np.float64) / sr
    sig = np.sin(2.0 * np.pi * 220.0 * t)

    (f0, voiced, probs), metrics = compat.measure_efficiency(
        lambda: compat.pyin(sig, fmin=65.0, fmax=1200.0, sr=sr, shadow_verify=False),
        audio_duration_s=1.0,
    )
    assert np.any(voiced)
    assert abs(float(np.nanmedian(f0)) - 220.0) < 1.5
    assert probs.shape == f0.shape
    assert metrics.rtf > 0.0

    spec = compat.stft(sig, n_fft=2048, hop_length=512)
    assert spec.shape[0] == 1025
    mask = compat.hpss_harmonic_mask(np.abs(spec), kernel_size=7)
    assert mask.shape == spec.shape

    tex = compat.efficiency_card_latex(metrics)
    assert "\\begin{table}" in tex and "MIR Efficiency Card" in tex


def test_compat_redteam_guards_and_latex_escaping(monkeypatch) -> None:
    import pytest

    sr = 22050
    t = np.arange(sr // 2, dtype=np.float64) / sr
    sig = np.sin(2.0 * np.pi * 220.0 * t)

    # Rejet des types invalides (bool/complex/tuple mal formé)
    with pytest.raises(ValueError):
        compat.stft(sig, n_fft=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        compat.hpss_harmonic_mask(np.ones((8, 8)), kernel_size=(3,))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        compat.measure_efficiency(lambda: None, audio_duration_s=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        compat.measure_efficiency(lambda: None, audio_duration_s=1.0, nominal_tdp_watts=-5.0)

    # Échappement LaTeX + TDP personnalisé + tracemalloc réel
    _, m = compat.measure_efficiency(lambda: [0] * 1000, audio_duration_s=1.0, nominal_tdp_watts=25.0)
    assert m.nominal_tdp_watts == 25.0
    assert m.peak_heap_mb >= 0.01
    tex = compat.efficiency_card_latex(m, pipeline_name="a_b%c$d#e&f\\g", grid_g_co2_per_kwh=100.0)
    assert r"a\_b\%c\$d\#e\&f\textbackslash{}g" in tex
    assert "25\\,W TDP" in tex

    # Vérification que Shadow Diff émet bien RuntimeWarning hors tolérance
    fake_rep = compat.ShadowDiffReport("pyin", 5.0, 2.5, False, 1e-4)
    monkeypatch.setattr(compat, "_run_shadow_check_pyin", lambda *a, **kw: fake_rep)
    with pytest.warns(RuntimeWarning, match="Shadow diff pyin hors tolérance"):
        compat.pyin(sig, sr=sr, shadow_verify=True, shadow_atol=1e-4)
