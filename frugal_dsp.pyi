# SPDX-License-Identifier: AGPL-3.0-or-later
"""Type stubs for `frugal_dsp` native Rust/PyO3 extension."""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

type RealArray1D = (
    NDArray[np.float64] | NDArray[np.float32] | NDArray[np.int64] | NDArray[np.int32]
)

def decode_audio_mono(path: str, target_sr: int | None = 22050) -> NDArray[np.float64]: ...
def track_f0_cmndf_rs(
    signal: RealArray1D,
    sr: int,
    frame_length: int | None = 2048,
    hop_length: int | None = 512,
    fmin_hz: float | None = 65.0,
    fmax_hz: float | None = 1200.0,
    yin_threshold: float | None = 0.15,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]: ...
def track_f0_pyin_viterbi_rs(
    signal: RealArray1D,
    sr: int,
    frame_length: int | None = 2048,
    hop_length: int | None = 512,
    fmin_hz: float | None = 65.0,
    fmax_hz: float | None = 1200.0,
    yin_threshold: float | None = 0.15,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]: ...
def smooth_f0_median_rs(
    f0_hz: RealArray1D,
    voiced_mask: NDArray[np.bool_],
    window_frames: int | None = 9,
    max_jump_cents: float | None = 80.0,
) -> NDArray[np.float64]: ...
def circular_local_maxima_prominence_rs(
    density: RealArray1D,
) -> list[tuple[float, int, int, float, float]]: ...
def compute_hpcp_counts_rs(
    signal: RealArray1D,
    sr: int,
    ref_hz: float | None = 220.0,
    n_fft: int | None = 8192,
    hop_length: int | None = 1024,
    fmin_hz: float | None = 80.0,
    fmax_hz: float | None = 2400.0,
    step_cents: float | None = 5.0,
    n_bins: int | None = 240,
    n_harmonics: int | None = 4,
    harmonic_decay: float | None = 0.55,
) -> tuple[NDArray[np.float64], int]: ...
def stft_hann_rfft_rs(
    signal: RealArray1D,
    n_fft: int,
    hop_length: int,
    win_length: int | None = None,
) -> NDArray[np.complex128]: ...
def hpss_harmonic_mask_rs(
    mag: NDArray[np.float64],
    kernel_time: int | None = 17,
    kernel_freq: int | None = 17,
    power: float | None = 2.0,
) -> NDArray[np.float64]: ...
def reassigned_stft_freqs_rs(
    signal: RealArray1D,
    sr: int,
    n_fft: int | None = 2048,
    hop_length: int | None = 512,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def stream_artifact_spectral_rs(
    signal: RealArray1D,
    sr: int,
    n_fft: int,
    hop_length: int,
    win_length: int | None = None,
    hf_low_hz: float | None = None,
    hf_high_hz: float | None = None,
    lf_low_hz: float | None = None,
    lf_high_hz: float | None = None,
    frame_step: int | None = None,
    active_rms_ratio: float | None = None,
    compute_phase: bool | None = None,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    float,
    float,
    float,
    float,
    int,
]: ...
def istft_hann_irfft_rs(
    stft: NDArray[np.complex128],
    n_fft: int,
    hop_length: int,
    win_length: int | None = None,
    length: int | None = None,
) -> NDArray[np.float64]: ...
def rms_rs(
    signal: NDArray[np.float64],
    frame_length: int | None = 2048,
    hop_length: int | None = 512,
) -> NDArray[np.float64]: ...
def zero_crossing_rate_rs(
    signal: NDArray[np.float64],
    frame_length: int | None = 2048,
    hop_length: int | None = 512,
) -> NDArray[np.float64]: ...
def spectral_centroid_rs(
    mag: NDArray[np.float64],
    sr: int,
    n_fft: int,
) -> NDArray[np.float64]: ...
def spectral_bandwidth_rs(
    mag: NDArray[np.float64],
    sr: int,
    n_fft: int,
    p: float | None = 2.0,
) -> NDArray[np.float64]: ...
def spectral_rolloff_rs(
    mag: NDArray[np.float64],
    sr: int,
    n_fft: int,
    roll_percent: float | None = 0.85,
) -> NDArray[np.float64]: ...
def spectral_flatness_rs(
    mag: NDArray[np.float64],
    amin: float | None = 1e-10,
) -> NDArray[np.float64]: ...
def power_to_db_rs(
    power: NDArray[np.float64],
    ref_val: float | None = 1.0,
    amin: float | None = 1e-10,
    top_db: float | None = 80.0,
) -> NDArray[np.float64]: ...
def mel_filterbank_rs(
    sr: int,
    n_fft: int,
    n_mels: int | None = 128,
    fmin: float | None = 0.0,
    fmax: float | None = None,
    htk: bool | None = False,
    slaney_norm: bool | None = True,
) -> NDArray[np.float64]: ...
def melspectrogram_rs(
    power: NDArray[np.float64],
    sr: int,
    n_fft: int,
    n_mels: int | None = 128,
    fmin: float | None = 0.0,
    fmax: float | None = None,
    htk: bool | None = False,
    slaney_norm: bool | None = True,
) -> NDArray[np.float64]: ...
def mfcc_rs(
    mel_power: NDArray[np.float64],
    n_mfcc: int | None = 20,
    amin: float | None = 1e-10,
) -> NDArray[np.float64]: ...
def onset_strength_rs(
    mag: NDArray[np.float64],
    amin: float | None = 1e-10,
) -> NDArray[np.float64]: ...
def tempo_rs(
    onset_env: NDArray[np.float64],
    sr: int,
    hop_length: int,
    start_bpm: float | None = 120.0,
    bpm_min: float | None = 40.0,
    bpm_max: float | None = 240.0,
) -> float: ...
def beat_track_rs(
    onset_env: NDArray[np.float64],
    sr: int,
    hop_length: int,
    bpm: float,
    tightness: float | None = 100.0,
) -> list[int]: ...
def spectral_contrast_rs(
    mag: NDArray[np.float64],
    sr: int,
    n_fft: int,
    fmin: float | None = 200.0,
    n_bands: int | None = 6,
    quantile: float | None = 0.02,
) -> NDArray[np.float64]: ...
def trim_silence_rs(
    signal: NDArray[np.float64],
    top_db: float | None = 60.0,
    frame_length: int | None = 2048,
    hop_length: int | None = 512,
) -> tuple[NDArray[np.float64], int, int]: ...
def delta_features_rs(
    data: NDArray[np.float64],
    width: int | None = 9,
) -> NDArray[np.float64]: ...
def normalize_rms_rs(
    signal: NDArray[np.float64],
    target_db: float | None = -14.0,
    ceiling_db: float | None = -1.0,
) -> NDArray[np.float64]: ...
def cqt_mag_rs(
    signal: NDArray[np.float64],
    sr: int,
    hop_length: int | None = 512,
    fmin: float | None = 32.70319566,
    n_bins: int | None = 84,
    bins_per_octave: int | None = 12,
    filter_scale: float | None = 1.0,
) -> NDArray[np.float64]: ...
def phase_vocoder_rs(
    stft: NDArray[np.complex128],
    hop_length: int,
    rate: float,
) -> NDArray[np.complex128]: ...
def amplitude_to_db_rs(
    amp: NDArray[np.float64],
    ref_val: float | None = 1.0,
    amin: float | None = 1e-5,
    top_db: float | None = 80.0,
) -> NDArray[np.float64]: ...
def preemphasis_rs(
    signal: NDArray[np.float64],
    coef: float | None = 0.97,
) -> NDArray[np.float64]: ...
def deemphasis_rs(
    signal: NDArray[np.float64],
    coef: float | None = 0.97,
) -> NDArray[np.float64]: ...
def onset_detect_rs(
    onset_env: NDArray[np.float64],
    threshold: float | None = 0.1,
    wait: int | None = 5,
) -> list[int]: ...
