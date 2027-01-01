# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Drop-in compatibility shim for `librosa`-style workflows with optional Shadow Diff verification
and automated LaTeX `MIR Efficiency Card` reporting.

Usage:
    import compat as librosa_fast  # or from frugal_dsp_compat import load, pyin, stft, efficiency_card_latex
    y, sr = librosa_fast.load("track.ogg", sr=22050)
    f0, voiced, probs = librosa_fast.pyin(y, fmin=65.0, fmax=1200.0, sr=sr)
"""
from __future__ import annotations

import os
import time
import tracemalloc
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import frugal_dsp as _rs
except ImportError as exc:
    raise ImportError(
        "L'extension Rust `frugal_dsp` doit être compilée (`uvx maturin develop --release`)."
    ) from exc

_LATEX_ESCAPE_MAP = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "$": r"\$",
    "&": r"\&",
    "#": r"\#",
    "^": r"\textasciicircum{}",
    "_": r"\_",
    "~": r"\textasciitilde{}",
    "%": r"\%",
}


def _escape_latex(text: str) -> str:
    return "".join(_LATEX_ESCAPE_MAP.get(ch, ch) for ch in text)


def _check_int(val: object, name: str) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} doit être un entier (bool interdit).")
    return int(val)


def _check_float(val: object, name: str) -> float:
    if isinstance(val, (bool, np.bool_, complex, np.complexfloating)):
        raise ValueError(f"{name} doit être un réel (bool/complex interdits).")
    try:
        out = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} doit être un réel valide.") from exc
    if not np.isfinite(out):
        raise ValueError(f"{name} doit être fini.")
    return out


def _check_real_array(arr_like: object, name: str, ndim: int) -> np.ndarray:
    raw = np.asarray(arr_like)
    if raw.dtype == np.bool_ or np.iscomplexobj(raw) or raw.dtype.kind not in ("f", "i", "u"):
        raise ValueError(f"{name} doit être un tableau numérique réel (bool/complex interdits).")
    if raw.ndim != ndim:
        raise ValueError(f"{name} doit être un tableau {ndim}D.")
    return np.ascontiguousarray(raw, dtype=np.float64)


@dataclass(frozen=True)
class ShadowDiffReport:
    """Rapport d'écart numérique entre `frugal_dsp` et un oracle tiers (ex. `librosa`)."""

    function: str
    max_abs_diff: float
    mean_abs_diff: float
    within_tol: bool
    tol: float


@dataclass(frozen=True)
class EfficiencyMetrics:
    """Métriques de sobriété CPU mesurées sur une passe d'extraction."""

    audio_duration_s: float
    wall_time_s: float
    rtf: float
    speed_x_rt: float
    energy_mwh_per_min: float
    peak_heap_mb: float
    nominal_tdp_watts: float = 15.0


def load(
    path: str | Path,
    *,
    sr: int = 22050,
    mono: bool = True,
) -> tuple[np.ndarray, int]:
    """
    Signature compatible `librosa.load(path, sr=22050, mono=True)` sans sous-processus `ffmpeg`.
    Utilise le décodeur Rust `symphonia` + rééchantillonneur Kaiser-Bessel adaptatif (> 81 dB).
    """
    if not isinstance(mono, bool):
        raise ValueError("mono doit être un booléen.")
    if not mono:
        raise ValueError("frugal_dsp.decode_audio_mono décode exclusivement en mono.")
    sr_i = _check_int(sr, "sr")
    audio = np.asarray(_rs.decode_audio_mono(str(path), sr_i), dtype=np.float64)
    return audio, sr_i


def stft(
    y: np.ndarray,
    *,
    n_fft: int = 2048,
    hop_length: int | None = None,
    win_length: int | None = None,
) -> np.ndarray:
    """
    STFT unilatérale fenêtrée Hann en Rust pur (`rustfft`, GIL relâché).
    Retourne `(n_bins, n_frames)` pour compatibilité directe avec la convention `librosa.stft`.
    """
    n_fft_i = _check_int(n_fft, "n_fft")
    hop = n_fft_i // 4 if hop_length is None else _check_int(hop_length, "hop_length")
    wlen = n_fft_i if win_length is None else _check_int(win_length, "win_length")
    arr = _check_real_array(y, "y", ndim=1)
    spec_t_f = np.asarray(_rs.stft_hann_rfft_rs(arr, n_fft_i, hop, wlen), dtype=np.complex128)
    return spec_t_f.T


def pyin(
    y: np.ndarray,
    *,
    fmin: float = 65.0,
    fmax: float = 1200.0,
    sr: int = 22050,
    frame_length: int = 2048,
    hop_length: int | None = None,
    yin_threshold: float = 0.15,
    shadow_verify: bool | None = None,
    shadow_atol: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Signature compatible `librosa.pyin(...)` utilisant pYIN-Lite Viterbi O(T*K^2) en Rust.
    Retourne `(f0_hz_with_nan, voiced_flag, voiced_probs_proxy)`.
    Si `shadow_verify=True` (ou `frugal-dsp_SHADOW_VERIFY=1`) et `librosa` est installé, vérifie la
    cohérence sur la piste voisée et émet un `RuntimeWarning` en cas d'écart.
    """
    sr_i = _check_int(sr, "sr")
    fl_i = _check_int(frame_length, "frame_length")
    hop = fl_i // 4 if hop_length is None else _check_int(hop_length, "hop_length")
    fmin_f = _check_float(fmin, "fmin")
    fmax_f = _check_float(fmax, "fmax")
    yin_f = _check_float(yin_threshold, "yin_threshold")
    tol_f = _check_float(shadow_atol, "shadow_atol")
    if tol_f < 0.0:
        raise ValueError("shadow_atol doit être >= 0.")
    if shadow_verify is not None and not isinstance(shadow_verify, bool):
        raise ValueError("shadow_verify doit être un booléen ou None.")

    arr = _check_real_array(y, "y", ndim=1)
    f0_raw, voiced = _rs.track_f0_pyin_viterbi_rs(arr, sr_i, fl_i, hop, fmin_f, fmax_f, yin_f)
    f0_raw = np.asarray(f0_raw, dtype=np.float64)
    voiced = np.asarray(voiced, dtype=bool)
    f0_out = np.where(voiced, f0_raw, np.nan)
    probs = voiced.astype(np.float64)

    do_shadow = (
        shadow_verify
        if shadow_verify is not None
        else os.environ.get("frugal-dsp_SHADOW_VERIFY", "0").strip() == "1"
    )
    if do_shadow:
        rep = _run_shadow_check_pyin(
            arr,
            f0_out,
            voiced,
            sr=sr_i,
            fmin=fmin_f,
            fmax=fmax_f,
            frame_length=fl_i,
            hop_length=hop,
            tol=tol_f,
        )
        if rep is not None and not rep.within_tol:
            warnings.warn(
                f"Shadow diff pyin hors tolérance : max_abs_diff={rep.max_abs_diff:.6g} > tol={rep.tol:.6g}",
                RuntimeWarning,
                stacklevel=2,
            )

    return f0_out, voiced, probs


def _run_shadow_check_pyin(
    y: np.ndarray,
    f0_rs: np.ndarray,
    voiced_rs: np.ndarray,
    *,
    sr: int,
    fmin: float,
    fmax: float,
    frame_length: int = 2048,
    hop_length: int = 512,
    tol: float = 1e-4,
) -> ShadowDiffReport | None:
    """Compare optionnellement la piste F0 voisée contre `librosa.pyin` si installé."""
    try:
        import librosa  # type: ignore[import-not-found]
    except ImportError:
        return None
    f0_lib, voiced_lib, _ = librosa.pyin(
        y,
        fmin=fmin,
        fmax=fmax,
        sr=sr,
        frame_length=frame_length,
        hop_length=hop_length,
        center=False,
    )
    f0_lib_arr = np.asarray(f0_lib, dtype=np.float64)
    voiced_lib_arr = np.asarray(voiced_lib, dtype=bool)
    m = min(f0_rs.size, f0_lib_arr.size)
    if m == 0:
        return ShadowDiffReport("pyin", 0.0, 0.0, True, tol)
    both = (
        voiced_rs[:m]
        & voiced_lib_arr[:m]
        & np.isfinite(f0_rs[:m])
        & np.isfinite(f0_lib_arr[:m])
    )
    if not np.any(both):
        return ShadowDiffReport("pyin", 0.0, 0.0, True, tol)
    diffs = np.abs(f0_rs[:m][both] - f0_lib_arr[:m][both])
    max_d = float(np.max(diffs))
    mean_d = float(np.mean(diffs))
    return ShadowDiffReport("pyin", max_d, mean_d, max_d <= tol, tol)


def hpss_harmonic_mask(
    mag_f_t: np.ndarray,
    *,
    kernel_size: int | tuple[int, int] = 17,
    power: float = 2.0,
) -> np.ndarray:
    """Masque souple harmonique HPSS (entrée `(n_bins, n_frames)`, sortie `(n_bins, n_frames)`)."""
    if isinstance(kernel_size, tuple):
        if len(kernel_size) != 2:
            raise ValueError("kernel_size tuple doit contenir exactement 2 entiers (kt, kf).")
        kt = _check_int(kernel_size[0], "kernel_size[0]")
        kf = _check_int(kernel_size[1], "kernel_size[1]")
    else:
        kt = kf = _check_int(kernel_size, "kernel_size")
    power_f = _check_float(power, "power")
    mag_f_t_arr = _check_real_array(mag_f_t, "mag_f_t", ndim=2)
    mag_t_f = np.ascontiguousarray(mag_f_t_arr.T, dtype=np.float64)
    mask_t_f = np.asarray(_rs.hpss_harmonic_mask_rs(mag_t_f, kt, kf, power_f), dtype=np.float64)
    return mask_t_f.T


def measure_efficiency(
    fn: Any,
    audio_duration_s: float,
    *,
    nominal_tdp_watts: float = 15.0,
) -> tuple[Any, EfficiencyMetrics]:
    """Chronomètre une fonction d'extraction CPU, mesure le pic heap Python et estime `mWh / min`."""
    if not callable(fn):
        raise ValueError("fn doit être appelable.")
    dur_f = _check_float(audio_duration_s, "audio_duration_s")
    tdp_f = _check_float(nominal_tdp_watts, "nominal_tdp_watts")
    if dur_f <= 0.0:
        raise ValueError("audio_duration_s doit être strictement positif.")
    if tdp_f <= 0.0:
        raise ValueError("nominal_tdp_watts doit être strictement positif.")

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()
    try:
        t0 = time.perf_counter()
        result = fn()
        wall_s = max(time.perf_counter() - t0, 1e-9)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()

    peak_heap_mb = max(peak_bytes / (1024.0 * 1024.0), 0.01)
    rtf = wall_s / dur_f
    speed = 1.0 / rtf
    # 1 minute d'audio traitée en (60 * rtf) secondes à tdp_f => Wh = W * s / 3600 => mWh = W * s / 3.6
    energy_mwh_per_min = (tdp_f * (60.0 * rtf)) / 3.6
    return result, EfficiencyMetrics(
        audio_duration_s=dur_f,
        wall_time_s=wall_s,
        rtf=rtf,
        speed_x_rt=speed,
        energy_mwh_per_min=energy_mwh_per_min,
        peak_heap_mb=peak_heap_mb,
        nominal_tdp_watts=tdp_f,
    )


def efficiency_card_latex(
    metrics: EfficiencyMetrics,
    *,
    pipeline_name: str = "frugal-dsp (Rust CPU)",
    grid_g_co2_per_kwh: float = 380.0,
) -> str:
    """Génère un encart LaTeX `MIR Efficiency Card` prêt à coller dans un article ISMIR / TISMIR."""
    grid_f = _check_float(grid_g_co2_per_kwh, "grid_g_co2_per_kwh")
    if grid_f < 0.0:
        raise ValueError("grid_g_co2_per_kwh doit être >= 0.")
    safe_name = _escape_latex(str(pipeline_name))
    co2_mg_per_min = metrics.energy_mwh_per_min * (grid_f / 1000.0)
    return (
        "\\begin{table}[h]\n"
        "\\centering\n"
        "\\footnotesize\n"
        f"\\caption{{MIR Efficiency Card --- {safe_name}.}}\n"
        "\\begin{tabular}{lc}\n"
        "\\toprule\n"
        "\\textbf{Metric} & \\textbf{Measured Value (Single-Core CPU)} \\\\\n"
        "\\midrule\n"
        f"Audio analyzed & {metrics.audio_duration_s:.2f}\\,s \\\\\n"
        f"Real-Time Factor (RTF) & {metrics.rtf:.5f} ({metrics.speed_x_rt:.1f}$\\times$ RT) \\\\\n"
        f"Parametric Energy ({metrics.nominal_tdp_watts:g}\\,W TDP) & "
        f"{metrics.energy_mwh_per_min:.4f}\\,mWh/min \\\\\n"
        f"Est.\\ Carbon ({grid_f:.0f}\\,g/kWh) & {co2_mg_per_min:.3f}\\,mgCO$_2$e/min \\\\\n"
        f"Python Heap Overhead & $\\le$ {metrics.peak_heap_mb:.2f}\\,MB \\\\\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}"
    )


# ---------------------------------------------------------------------------
# Drop-in librosa-named wrappers (Waves 1–7)
# ---------------------------------------------------------------------------


def istft(
    stft_matrix: np.ndarray,
    *,
    hop_length: int = 512,
    win_length: int | None = None,
    length: int | None = None,
) -> np.ndarray:
    """Overlap-add inverse STFT with NOLA normalization (`(n_bins, n_frames)` input)."""
    mat = np.ascontiguousarray(stft_matrix, dtype=np.complex128)
    n_fft = (mat.shape[0] - 1) * 2
    return frugal_dsp.istft_hann_irfft_rs(mat, n_fft, hop_length, win_length, length)


def rms(y: np.ndarray, *, frame_length: int = 2048, hop_length: int = 512) -> np.ndarray:
    return frugal_dsp.rms_rs(np.ascontiguousarray(y, dtype=np.float64), frame_length, hop_length)


def zero_crossing_rate(
    y: np.ndarray, *, frame_length: int = 2048, hop_length: int = 512
) -> np.ndarray:
    return frugal_dsp.zero_crossing_rate_rs(
        np.ascontiguousarray(y, dtype=np.float64), frame_length, hop_length
    )


def spectral_centroid(S: np.ndarray, *, sr: int = 22050, n_fft: int = 2048) -> np.ndarray:
    return frugal_dsp.spectral_centroid_rs(np.ascontiguousarray(S, dtype=np.float64), sr, n_fft)


def spectral_bandwidth(
    S: np.ndarray, *, sr: int = 22050, n_fft: int = 2048, p: float = 2.0
) -> np.ndarray:
    return frugal_dsp.spectral_bandwidth_rs(
        np.ascontiguousarray(S, dtype=np.float64), sr, n_fft, p
    )


def spectral_rolloff(
    S: np.ndarray, *, sr: int = 22050, n_fft: int = 2048, roll_percent: float = 0.85
) -> np.ndarray:
    return frugal_dsp.spectral_rolloff_rs(
        np.ascontiguousarray(S, dtype=np.float64), sr, n_fft, roll_percent
    )


def spectral_flatness(S: np.ndarray, *, amin: float = 1e-10) -> np.ndarray:
    return frugal_dsp.spectral_flatness_rs(np.ascontiguousarray(S, dtype=np.float64), amin)


def spectral_contrast(
    S: np.ndarray,
    *,
    sr: int = 22050,
    n_fft: int = 2048,
    fmin: float = 200.0,
    n_bands: int = 6,
    quantile: float = 0.02,
) -> np.ndarray:
    return frugal_dsp.spectral_contrast_rs(
        np.ascontiguousarray(S, dtype=np.float64), sr, n_fft, fmin, n_bands, quantile
    )


def power_to_db(
    S: np.ndarray, *, ref: float = 1.0, amin: float = 1e-10, top_db: float | None = 80.0
) -> np.ndarray:
    arr = np.asarray(S, dtype=np.float64)
    flat = frugal_dsp.power_to_db_rs(np.ascontiguousarray(arr.ravel()), ref, amin, top_db)
    return flat.reshape(arr.shape)


def amplitude_to_db(
    S: np.ndarray, *, ref: float = 1.0, amin: float = 1e-5, top_db: float | None = 80.0
) -> np.ndarray:
    arr = np.asarray(S, dtype=np.float64)
    flat = frugal_dsp.amplitude_to_db_rs(np.ascontiguousarray(arr.ravel()), ref, amin, top_db)
    return flat.reshape(arr.shape)


def melspectrogram(
    S: np.ndarray,
    *,
    sr: int = 22050,
    n_fft: int = 2048,
    n_mels: int = 128,
    fmin: float = 0.0,
    fmax: float | None = None,
    htk: bool = False,
) -> np.ndarray:
    return frugal_dsp.melspectrogram_rs(
        np.ascontiguousarray(S, dtype=np.float64), sr, n_fft, n_mels, fmin, fmax, htk, True
    )


def mfcc(S_mel: np.ndarray, *, n_mfcc: int = 20, amin: float = 1e-10) -> np.ndarray:
    return frugal_dsp.mfcc_rs(np.ascontiguousarray(S_mel, dtype=np.float64), n_mfcc, amin)


def onset_strength(S: np.ndarray, *, amin: float = 1e-10) -> np.ndarray:
    return frugal_dsp.onset_strength_rs(np.ascontiguousarray(S, dtype=np.float64), amin)


def onset_detect(
    onset_envelope: np.ndarray, *, threshold: float = 0.1, wait: int = 5
) -> list[int]:
    return frugal_dsp.onset_detect_rs(
        np.ascontiguousarray(onset_envelope, dtype=np.float64), threshold, wait
    )


def tempo(
    onset_envelope: np.ndarray,
    *,
    sr: int = 22050,
    hop_length: int = 512,
    start_bpm: float = 120.0,
) -> float:
    return frugal_dsp.tempo_rs(
        np.ascontiguousarray(onset_envelope, dtype=np.float64), sr, hop_length, start_bpm, 40.0, 240.0
    )


def beat_track(
    onset_envelope: np.ndarray,
    *,
    sr: int = 22050,
    hop_length: int = 512,
    bpm: float | None = None,
    tightness: float = 100.0,
) -> tuple[float, list[int]]:
    est_bpm = bpm if bpm is not None else tempo(onset_envelope, sr=sr, hop_length=hop_length)
    beats = frugal_dsp.beat_track_rs(
        np.ascontiguousarray(onset_envelope, dtype=np.float64), sr, hop_length, est_bpm, tightness
    )
    return est_bpm, beats


def trim(
    y: np.ndarray, *, top_db: float = 60.0, frame_length: int = 2048, hop_length: int = 512
) -> tuple[np.ndarray, tuple[int, int]]:
    trimmed, s, e = frugal_dsp.trim_silence_rs(
        np.ascontiguousarray(y, dtype=np.float64), top_db, frame_length, hop_length
    )
    return trimmed, (s, e)


def delta(data: np.ndarray, *, width: int = 9) -> np.ndarray:
    return frugal_dsp.delta_features_rs(np.ascontiguousarray(data, dtype=np.float64), width)


def cqt(
    y: np.ndarray,
    *,
    sr: int = 22050,
    hop_length: int = 512,
    fmin: float = 32.70319566,
    n_bins: int = 84,
    bins_per_octave: int = 12,
) -> np.ndarray:
    return frugal_dsp.cqt_mag_rs(
        np.ascontiguousarray(y, dtype=np.float64), sr, hop_length, fmin, n_bins, bins_per_octave, 1.0
    )


def phase_vocoder(D: np.ndarray, *, rate: float, hop_length: int = 512) -> np.ndarray:
    return frugal_dsp.phase_vocoder_rs(np.ascontiguousarray(D, dtype=np.complex128), hop_length, rate)


def preemphasis(y: np.ndarray, *, coef: float = 0.97) -> np.ndarray:
    return frugal_dsp.preemphasis_rs(np.ascontiguousarray(y, dtype=np.float64), coef)


def deemphasis(y: np.ndarray, *, coef: float = 0.97) -> np.ndarray:
    return frugal_dsp.deemphasis_rs(np.ascontiguousarray(y, dtype=np.float64), coef)
