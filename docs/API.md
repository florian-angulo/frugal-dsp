# `frugal-dsp` — Flat API Reference

![Schematic Spectrogram and Continuous S1 Pitch-Class Circle](../assets/spectrogram_s1.svg)

One page. Zero nested sub-modules. All **34 safe Rust (`0 unsafe`) functions** exported by `frugal_dsp` (`v0.1.1`) are documented below with exact signatures, defaults, return types, and examples.

| Group | Functions |
| :--- | :--- |
| **1. Audio I/O** | [`decode_audio_mono`](#decode_audio_mono) |
| **2. Pitch Tracking** | [`track_f0_cmndf_rs`](#track_f0_cmndf_rs) · [`track_f0_pyin_viterbi_rs`](#track_f0_pyin_viterbi_rs) · [`smooth_f0_median_rs`](#smooth_f0_median_rs) |
| **3. Continuous Harmony (S¹)** | [`compute_hpcp_counts_rs`](#compute_hpcp_counts_rs) · [`circular_local_maxima_prominence_rs`](#circular_local_maxima_prominence_rs) |
| **4. Spectral & Separation** | [`stft_hann_rfft_rs`](#stft_hann_rfft_rs) · [`hpss_harmonic_mask_rs`](#hpss_harmonic_mask_rs) · [`reassigned_stft_freqs_rs`](#reassigned_stft_freqs_rs) · [`stream_artifact_spectral_rs`](#stream_artifact_spectral_rs) |
| **5. Time & Spectral Descriptors** | [`istft_hann_irfft_rs`](#5-time--spectral-descriptors-wave-1) · `rms_rs` · `zero_crossing_rate_rs` · `spectral_centroid_rs` · `spectral_bandwidth_rs` · `spectral_rolloff_rs` · `spectral_flatness_rs` · `power_to_db_rs` |
| **6. Mel, MFCC & Onset** | [`mel_filterbank_rs`](#6-mel-mfcc--onset-strength-wave-2) · `melspectrogram_rs` · `mfcc_rs` · `onset_strength_rs` |
| **7. Rhythm & Contrast** | [`tempo_rs`](#7-rhythm--spectral-contrast-wave-3) · `beat_track_rs` · `spectral_contrast_rs` |
| **8. Utilities & Delta** | [`trim_silence_rs`](#8-utilities--temporal-delta-wave-4) · `delta_features_rs` · `normalize_rms_rs` |
| **9. Constant-Q Transform** | [`cqt_mag_rs`](#9-constant-q-transform-wave-5) |
| **10. Phase Vocoder** | [`phase_vocoder_rs`](#10-phase-vocoder-wave-6) |
| **11. Filters, dB & Onset Detect** | [`amplitude_to_db_rs`](#11-filters-db-conversion--onset-detection-wave-7) · `preemphasis_rs` · `deemphasis_rs` · `onset_detect_rs` |

> **Parity guarantee:** All numerical kernels match the pure-NumPy dual oracle in `python/compat.py` within `atol <= 1e-6`.
> **Input array type:** `RealArray1D` accepts 1D contiguous `float64`, `float32`, `int64`, or `int32` NumPy arrays.

---

## 1. Audio I/O

### `decode_audio_mono`

```python
decode_audio_mono(path: str, target_sr: int | None = 22050) -> NDArray[np.float64]
```

Decodes `WAV`, `FLAC`, `OGG/Vorbis`, `MP3`, or `PCM` files into a mono `float64` waveform without invoking `ffmpeg`, with built-in path-traversal and RAM-cap guards and multi-stage Kaiser–Bessel resampling (`>75–81 dB` stopband rejection).

- **`path`**: Local file path to decode.
- **`target_sr`** *(default `22050`)*: Target sampling rate in Hz, or `None` to keep the native rate.
- **Returns**: 1D `float64` mono waveform in `[-1.0, 1.0]`.

```python
import frugal_dsp
y = frugal_dsp.decode_audio_mono("sample.flac", target_sr=22050)
```

---

## 2. Pitch Tracking

### `track_f0_cmndf_rs`

```python
track_f0_cmndf_rs(
    signal: RealArray1D,
    sr: int,
    frame_length: int | None = 2048,
    hop_length: int | None = 512,
    fmin_hz: float | None = 65.0,
    fmax_hz: float | None = 1200.0,
    yin_threshold: float | None = 0.15,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]
```

Estimates fundamental frequency (`f0`) using the YIN Cumulative Mean Normalized Difference Function (CMNDF).

- **Returns**: `(f0_hz, voiced_mask)` — both 1D arrays of length `n_frames`.

### `track_f0_pyin_viterbi_rs`

```python
track_f0_pyin_viterbi_rs(
    signal: RealArray1D,
    sr: int,
    frame_length: int | None = 2048,
    hop_length: int | None = 512,
    fmin_hz: float | None = 65.0,
    fmax_hz: float | None = 1200.0,
    yin_threshold: float | None = 0.15,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]
```

Sparse `O(TK²)` Viterbi **pYIN-Lite** pitch tracker. Avoids dense `O(TB²)` transition matrices and Numba JIT cold starts while preserving smooth octave-consistent contours.

- **Returns**: `(f0_hz, voiced_mask)` — both 1D arrays of length `n_frames`.

```python
f0, voiced = frugal_dsp.track_f0_pyin_viterbi_rs(y, sr=22050)
```

### `smooth_f0_median_rs`

```python
smooth_f0_median_rs(
    f0_hz: RealArray1D,
    voiced_mask: NDArray[np.bool_],
    window_frames: int | None = 9,
    max_jump_cents: float | None = 80.0,
) -> NDArray[np.float64]
```

Applies voiced-aware median smoothing to suppress isolated octave jumps while preserving vibrato and expressive pitch glides.

- **`window_frames`** *(default `9`)*: Sliding median window size in frames.
- **`max_jump_cents`** *(default `80.0`)*: Maximum allowed deviation in cents before correction.
- **Returns**: 1D `float64` smoothed `f0` contour.

---

## 3. Continuous Harmony (S¹)

### `compute_hpcp_counts_rs`

```python
compute_hpcp_counts_rs(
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
) -> tuple[NDArray[np.float64], int]
```

Computes a continuous Harmonic Pitch Class Profile (HPCP) on the circle `S¹` without forcing a 12-TET piano grid or `A4 = 440 Hz`.

- **`ref_hz`** *(default `220.0`)*: Reference tuning frequency in Hz.
- **`step_cents` / `n_bins`** *(default `5.0` / `240`)*: Angular resolution (`240 × 5 cents = 1200 cents`, one octave).
- **Returns**: `(hpcp_counts, n_active_frames)`.

### `circular_local_maxima_prominence_rs`

```python
circular_local_maxima_prominence_rs(
    density: RealArray1D,
) -> list[tuple[float, int, int, float, float]]
```

Exact `O(N)` circular peak-finding and topological prominence on `S¹` (handles wrap-around seamlessly across 0 / 1200 cents).

- **Returns**: List of `(prominence, peak_idx, left_idx, left_val, right_val)` tuples sorted by prominence.

---

## 4. Spectral & Separation

### `stft_hann_rfft_rs`

```python
stft_hann_rfft_rs(
    signal: RealArray1D,
    n_fft: int,
    hop_length: int,
    win_length: int | None = None,
) -> NDArray[np.complex128]
```

Computes a Hann-windowed real-input Short-Time Fourier Transform via `rustfft`.

- **Returns**: Complex STFT matrix of shape `(n_frames, n_fft // 2 + 1)` (`complex128`).
  > **Shape note:** `stft_hann_rfft_rs` is time-first `(n_frames, n_bins)`. Pass `np.ascontiguousarray(stft.T)` when feeding `(n_bins, n_frames)` routines (`istft_hann_irfft_rs`, `spectral_*_rs`, `melspectrogram_rs`, `onset_strength_rs`, `phase_vocoder_rs`).

### `hpss_harmonic_mask_rs`

```python
hpss_harmonic_mask_rs(
    mag: NDArray[np.float64],
    kernel_time: int | None = 17,
    kernel_freq: int | None = 17,
    power: float | None = 2.0,
) -> NDArray[np.float64]
```

L1d-tiled 1D median Harmonic-Percussive Source Separation (HPSS) returning the soft harmonic Wiener mask in `[0, 1]`.

- **Returns**: `float64` mask with the same shape as `mag`.

### `reassigned_stft_freqs_rs`

```python
reassigned_stft_freqs_rs(
    signal: RealArray1D,
    sr: int,
    n_fft: int | None = 2048,
    hop_length: int | None = 512,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]
```

Two-FFT sub-cent Auger–Flandrin frequency reassignment.

- **Returns**: `(magnitudes, instantaneous_freqs_hz)`.

### `stream_artifact_spectral_rs`

```python
stream_artifact_spectral_rs(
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
]
```

One-pass L1d fused spectral envelope & artifact analyzer (zero materialized 2D STFT matrix).

- **Returns**: `(hf_env, lf_env, phase_env, hf_peak, lf_peak, hf_ratio, lf_ratio, active_frames)`.

---

## Scope vs. `librosa`

`frugal-dsp` now exports **34 safe Rust (`0 unsafe`) primitives**. Visual plotting (`display.*`) is intentionally kept out of the headless Rust core.

---

## 11. Filters, dB Conversion & Onset Detection (Wave 7)

- **`amplitude_to_db_rs(amp, ref_val=1.0, amin=1e-5, top_db=80.0)`** — Safe `20 log10(|x|/ref)` conversion clipped at `max_db - top_db`.
- **`preemphasis_rs(signal, coef=0.97)`** / **`deemphasis_rs(signal, coef=0.97)`** — First-order pre-emphasis and exact inverse de-emphasis filters.
- **`onset_detect_rs(onset_env, threshold=0.1, wait=5)`** — Peak-picking onset detector with refractory window `wait` frames.

---

## 12. Optional Editorial SVG Visualization (`python/viz.py`, zero `matplotlib`)

**29 standalone, WCAG 2.2 AA/AAA, CVD-safe SVG generators** (**15 orthogonal visual themes** + **16 signature, vintage & experimental prints**) using only NumPy + stdlib (reproducible via `scripts/generate_viz_gallery.py` and browsable interactively in [`docs/viz_showcase.html`](viz_showcase.html)). Default theme: `"phosphor"`.

### Core Analytical Plots (12)

- **`waveshow_svg(y, sr)`** — `O(width)` min/max envelope waveform.
  ![waveshow_svg](../assets/viz/waveshow.svg)
- **`specshow_svg(S_db)`** — Downsampled CVD-safe spectrogram heatmap (slate → teal → amber).
  ![specshow_svg](../assets/viz/specshow.svg)
- **`hpcp_polar_svg(hpcp)`** — Continuous `S¹` polar pitch-class polygon.
  ![hpcp_polar_svg](../assets/viz/hpcp_polar.svg)
- **`curve_svg(values, markers=None)`** — 1D contour (`f0`, `rms`, `zcr`, `spectral_*`, `onset_strength`) with optional event pins.
  ![curve_svg](../assets/viz/curve.svg)
- **`spec_f0_overlay_svg(S_db, sr, n_fft, f0_hz=None, voiced=None, markers=None)`** — Spectrogram + segmented `f0` contour (splits unvoiced gaps) + beat/onset markers.
  ![spec_f0_overlay_svg](../assets/viz/spec_f0_overlay.svg)
- **`hpss_split_svg(S_harm_db, S_perc_db)`** — Stacked Harmonic vs. Percussive split spectrograms.
  ![hpss_split_svg](../assets/viz/hpss_split.svg)
- **`mel_filterbank_svg(fb, sr, n_fft)`** — Overlapping triangular Mel filter bands across Hz.
  ![mel_filterbank_svg](../assets/viz/mel_filterbank.svg)
- **`mfcc_delta_svg(mfcc, delta=None)`** — Zero-centered diverging heatmap (blue ← paper → rust) for signed MFCC / delta / contrast matrices.
  ![mfcc_delta_svg](../assets/viz/mfcc_delta.svg)
- **`cqt_pitch_svg(C_db, fmin=32.703, bins_per_octave=12)`** — Log-frequency CQT spectrogram with labeled octave reference grid.
  ![cqt_pitch_svg](../assets/viz/cqt_pitch.svg)
- **`onset_beat_svg(onset_env, onsets=None, beats=None, bpm=None)`** — Onset curve with distinct onset pins, beat grid, and BPM label.
  ![onset_beat_svg](../assets/viz/onset_beat.svg)
- **`spectral_descriptors_panel_svg(centroid, bandwidth=None, rolloff=None, flatness=None, rms=None)`** — Synchronized multi-track descriptor dashboard.
  ![spectral_descriptors_panel_svg](../assets/viz/spectral_descriptors_panel.svg)
- **`trim_bounds_svg(y, sr, start_idx, end_idx)`** — Waveform with shaded trimmed silence regions and start/end markers.
  ![trim_bounds_svg](../assets/viz/trim_bounds.svg)

### Signature, Vintage & Experimental Prints (17)

- **`frugal_signature_svg(...)`** — Flagship 4-panel acoustic portrait (waveform, log-frequency spectrogram, segmented `f0`, continuous `S¹` compass).
- **`ridgeline_svg(...)`** — Joy-Division / stacked spectral waterfall ridgeline.
- **`hpss_risograph_svg(...)`** — Two-ink Risograph duotone overprint for Harmonic vs. Percussive separation.
- **`graphic_score_xenakis_svg(...)`** — Iannis Xenakis / UPIC-inspired vector graphic score from `f0` & spectral envelopes.
- **`copperplate_engraving_svg(...)`** — 19th-century intaglio copperplate cross-hatching spectrogram.
- **`teletype_strip_svg(...)`** — Perforated ASCII/teletype paper-tape spectral printout.
- **`lissajous_scope_svg(...)`** — Analog X–Y phosphor oscilloscope Lissajous phase portrait.
- Plus 10 additional experimental prints (woodblock, seismograph, punch-card, brass astrolabe, blueprint, thermal, etc.) and **15 orthogonal themes** (`phosphor`, `mineral`, `cyanotype`, `bauhaus`, `ukiyoe`, `braun`, `swiss`, `botanical`, `neon_noir`, `risograph`, `blueprint`, `sepia`, `amber_crt`, `nordic`, `inkwash`) — all inspectable in [`docs/viz_showcase.html`](viz_showcase.html).

---

## 10. Phase Vocoder (Wave 6)

- **`phase_vocoder_rs(stft, hop_length, rate)`** — Time-stretches a complex STFT `(n_bins, n_frames)` by `rate` (`> 1.0` faster, `< 1.0` slower) with exact `[-π, π]` phase unwrapping. Pair with `istft_hann_irfft_rs` for end-to-end time-stretching.

---

## 9. Constant-Q Transform (Wave 5)

- **`cqt_mag_rs(signal, sr, hop_length=512, fmin=32.70319566, n_bins=84, bins_per_octave=12, filter_scale=1.0)`** — Direct Hann-windowed log-frequency CQT magnitude spectrogram `(n_bins, n_frames)` supporting arbitrary microtonal `bins_per_octave` grids.

---

## 8. Utilities & Temporal Delta (Wave 4)

- **`trim_silence_rs(signal, top_db=60.0, frame_length=2048, hop_length=512)`** — Trims leading/trailing silence below `top_db` vs. peak RMS; returns `(trimmed, start_idx, end_idx)`.
- **`delta_features_rs(data, width=9)`** — First-order local-regression temporal derivative (edge-clamped, odd `width >= 3`).
- **`normalize_rms_rs(signal, target_db=-14.0, ceiling_db=-1.0)`** — Safe RMS normalization with peak ceiling (returns zeros on silence instead of `NaN`/`Inf`).

---

## 7. Rhythm & Spectral Contrast (Wave 3)

- **`tempo_rs(onset_env, sr, hop_length, start_bpm=120.0, bpm_min=40.0, bpm_max=240.0)`** — Global BPM estimate via lag autocorrelation with a Gaussian log-tempo prior (reduces half/double-time errors).
- **`beat_track_rs(onset_env, sr, hop_length, bpm, tightness=100.0)`** — Ellis dynamic-programming beat tracker returning sorted beat frame indices.
- **`spectral_contrast_rs(mag, sr, n_fft, fmin=200.0, n_bands=6, quantile=0.02)`** — Octave-band peak-minus-valley contrast in dB (`0.0` on silent bands instead of `NaN`/`-Inf`).

---

## 6. Mel, MFCC & Onset Strength (Wave 2)

- **`mel_filterbank_rs(sr, n_fft, n_mels=128, fmin=0.0, fmax=None, htk=False, slaney_norm=True)`** — Slaney-normalized triangular Mel filterbank `(n_mels, n_fft // 2 + 1)`, safe against zero-width bands.
- **`melspectrogram_rs(power, sr, n_fft, n_mels=128, fmin=0.0, fmax=None, htk=False, slaney_norm=True)`** — Projects a power spectrogram onto the Mel filterbank in one pass (skips zero weights).
- **`mfcc_rs(mel_power, n_mfcc=20, amin=1e-10)`** — Orthogonal DCT-II MFCCs from log-Mel power (zero SciPy dependency).
- **`onset_strength_rs(mag, amin=1e-10)`** — Half-wave-rectified log-magnitude spectral flux onset envelope.

---

## 5. Time & Spectral Descriptors (Wave 1)

All descriptors return `0.0` (never `NaN`) on silent frames, avoid `O(TN)` intermediate allocations, and compute flatness in the log domain to prevent `f64` underflow/overflow.

- **`istft_hann_irfft_rs(stft, n_fft, hop_length, win_length=None, length=None)`** — Overlap-add inverse STFT with NOLA-safe normalization (prevents silent boundary attenuation).
- **`rms_rs(signal, frame_length=2048, hop_length=512)`** — Frame-wise RMS energy.
- **`zero_crossing_rate_rs(signal, frame_length=2048, hop_length=512)`** — Strict sign-change rate (ignores exact-zero jitter).
- **`spectral_centroid_rs(mag, sr, n_fft)`** — Weighted mean frequency in Hz (`0.0` on silence).
- **`spectral_bandwidth_rs(mag, sr, n_fft, p=2.0)`** — Order-`p` weighted spread around centroid in Hz.
- **`spectral_rolloff_rs(mag, sr, n_fft, roll_percent=0.85)`** — Frequency below which `roll_percent` of spectral energy lies.
- **`spectral_flatness_rs(mag, amin=1e-10)`** — Log-domain Wiener entropy clamped to `[0, 1]`.
- **`power_to_db_rs(power, ref_val=1.0, amin=1e-10, top_db=80.0)`** — Safe dB scaling clipped at `max_db - top_db`.
