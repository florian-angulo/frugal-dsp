// SPDX-License-Identifier: AGPL-3.0-or-later
//! Bindings PyO3 pour le micro-noyau Rust `frugal_dsp`.
#![allow(clippy::too_many_arguments, clippy::needless_range_loop, clippy::manual_range_contains)]

pub mod advanced;
mod audio;
mod cqt;
mod descriptors;
pub mod dsp;
mod effects;
mod extras;
pub mod mel;
mod phase_vocoder;
mod rhythm;
mod simd;

use audio::AudioError;
use dsp::CircularPeak;
use numpy::{
    Complex64, IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyFileNotFoundError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBool;

type PyF0Track<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<bool>>);
type PyReassigned<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>);
type PyStreamArtifact<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    f64,
    f64,
    f64,
    f64,
    usize,
);

/// Construit un `Array2<T>` en vérifiant l'absence de débordement d'octets (`<= isize::MAX`).
fn checked_array2<T>(
    n_frames: usize,
    n_bins: usize,
    data: Vec<T>,
    ctx: &str,
) -> PyResult<numpy::ndarray::Array2<T>> {
    let bytes_ok = n_frames
        .checked_mul(n_bins)
        .and_then(|elems| elems.checked_mul(std::mem::size_of::<T>()))
        .is_some_and(|b| b <= (isize::MAX as usize));
    if !bytes_ok {
        return Err(PyValueError::new_err(format!(
            "Dimensions {ctx} ({n_frames}x{n_bins}) dépassent la capacité mémoire adressable."
        )));
    }
    numpy::ndarray::Array2::from_shape_vec((n_frames, n_bins), data)
        .map_err(|e| PyValueError::new_err(format!("Erreur shape {ctx} : {e}")))
}

/// Détecte `bool` Python et scalaires booléens NumPy (`np.bool_`, `dtype.kind == "b"`).
fn is_bool_like(obj: &Bound<'_, PyAny>) -> bool {
    if obj.is_instance_of::<PyBool>() {
        return true;
    }
    obj.getattr("dtype")
        .and_then(|d| d.getattr("kind"))
        .and_then(|k| k.extract::<String>())
        .is_ok_and(|k| k == "b")
}

/// Vérifie l'alignement mémoire NumPy avant emprunt zéro-copie (`as_slice` exige l'alignement Rust).
fn require_aligned_array(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<()> {
    if let Ok(flags) = obj.getattr("flags") {
        if let Ok(aligned) = flags.getattr("aligned").and_then(|a| a.extract::<bool>()) {
            if !aligned {
                return Err(PyValueError::new_err(format!(
                    "{name} doit être un tableau NumPy aligné en mémoire (flags.aligned=True)."
                )));
            }
        }
    }
    Ok(())
}

/// Extrait un `usize` en rejetant explicitement `bool`/`np.bool_` et les valeurs négatives par `ValueError`.
fn extract_strict_usize(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<usize> {
    if is_bool_like(obj) {
        return Err(PyValueError::new_err(format!(
            "{name} ne doit pas être un booléen."
        )));
    }
    obj.extract::<usize>().map_err(|_| {
        PyValueError::new_err(format!(
            "{name} doit être un entier non négatif valide."
        ))
    })
}

/// Extrait un `f64` en rejetant explicitement `bool`/`np.bool_` par `ValueError`.
fn extract_strict_f64(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<f64> {
    if is_bool_like(obj) {
        return Err(PyValueError::new_err(format!(
            "{name} ne doit pas être un booléen."
        )));
    }
    obj.extract::<f64>()
        .map_err(|_| PyValueError::new_err(format!("{name} doit être un réel valide.")))
}

/// Entrée 1D numérique réelle zéro-copie lorsque déjà `float64` C-contigu.
enum Signal1D<'py> {
    Borrowed(PyReadonlyArray1<'py, f64>),
    Owned(Vec<f64>),
}

impl<'py> Signal1D<'py> {
    fn as_slice(&self, name: &str) -> PyResult<&[f64]> {
        match self {
            Signal1D::Borrowed(arr) => arr.as_slice().map_err(|_| {
                PyValueError::new_err(format!("{name} doit être un tableau NumPy 1D contigu."))
            }),
            Signal1D::Owned(v) => Ok(v.as_slice()),
        }
    }
}

/// Vérifie qu'un objet NumPy n'est ni `bool` ni `complex` avant emprunt zéro-copie (`f64`)
/// ou conversion contrôlée (`f32`/`i64`/`i32`).
fn extract_f64_1d<'py>(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Signal1D<'py>> {
    if let Ok(dtype) = obj.getattr("dtype") {
        if let Ok(kind_obj) = dtype.getattr("kind") {
            if let Ok(kind) = kind_obj.extract::<String>() {
                if kind == "b" || kind == "c" || kind == "U" || kind == "S" || kind == "O" {
                    return Err(PyValueError::new_err(format!(
                        "{name} ne doit pas être de type booléen, complexe ou texte (dtype.kind={kind})."
                    )));
                }
            }
        }
    }

    require_aligned_array(obj, name)?;

    let non_contig = || {
        PyValueError::new_err(format!(
            "{name} doit être un tableau NumPy 1D contigu."
        ))
    };

    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, f64>>() {
        let _ = arr.as_slice().map_err(|_| non_contig())?;
        return Ok(Signal1D::Borrowed(arr));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, f32>>() {
        return Ok(Signal1D::Owned(
            arr.as_slice()
                .map_err(|_| non_contig())?
                .iter()
                .map(|&v| v as f64)
                .collect(),
        ));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, i64>>() {
        return Ok(Signal1D::Owned(
            arr.as_slice()
                .map_err(|_| non_contig())?
                .iter()
                .map(|&v| v as f64)
                .collect(),
        ));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, i32>>() {
        return Ok(Signal1D::Owned(
            arr.as_slice()
                .map_err(|_| non_contig())?
                .iter()
                .map(|&v| v as f64)
                .collect(),
        ));
    }

    Err(PyValueError::new_err(format!(
        "{name} doit être un tableau NumPy 1D numérique réel (float64/float32/int)."
    )))
}

/// Emprunte un masque booléen 1D strict sans copie.
fn extract_bool_1d<'py>(
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<PyReadonlyArray1<'py, bool>> {
    require_aligned_array(obj, name)?;
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, bool>>() {
        let _ = arr.as_slice().map_err(|_| {
            PyValueError::new_err(format!("{name} doit être un tableau NumPy 1D contigu."))
        })?;
        return Ok(arr);
    }
    Err(PyValueError::new_err(format!(
        "{name} doit être un tableau NumPy 1D de booléens."
    )))
}

/// Décode un fichier audio (OGG/Vorbis, FLAC, WAV, MP3) en signal mono float64.
#[pyfunction]
#[pyo3(signature = (path, target_sr=None))]
fn decode_audio_mono<'py>(
    py: Python<'py>,
    path: String,
    target_sr: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let sr = match target_sr {
        Some(obj) => extract_strict_usize(obj, "target_sr")?,
        None => 22050,
    };
    let samples = py
        .allow_threads(move || audio::decode_audio_mono_core(&path, sr))
        .map_err(|e| match e {
            AudioError::NotFound(msg) => PyFileNotFoundError::new_err(msg),
            AudioError::Invalid(msg) => PyValueError::new_err(msg),
        })?;
    Ok(samples.into_pyarray(py))
}

/// Suivi F0 CMNDF (YIN) par FFT exacte (`rustfft`).
#[pyfunction]
#[pyo3(signature = (signal, sr, frame_length=None, hop_length=None, fmin_hz=None, fmax_hz=None, yin_threshold=None))]
#[allow(clippy::too_many_arguments)]
fn track_f0_cmndf_rs<'py>(
    py: Python<'py>,
    signal: &Bound<'py, PyAny>,
    sr: &Bound<'py, PyAny>,
    frame_length: Option<&Bound<'py, PyAny>>,
    hop_length: Option<&Bound<'py, PyAny>>,
    fmin_hz: Option<&Bound<'py, PyAny>>,
    fmax_hz: Option<&Bound<'py, PyAny>>,
    yin_threshold: Option<&Bound<'py, PyAny>>,
) -> PyResult<PyF0Track<'py>> {
    let sig = extract_f64_1d(signal, "signal")?;
    let sr_val = extract_strict_usize(sr, "sr")?;
    let fl_val = match frame_length {
        Some(o) => extract_strict_usize(o, "frame_length")?,
        None => 2048,
    };
    let hop_val = match hop_length {
        Some(o) => extract_strict_usize(o, "hop_length")?,
        None => 512,
    };
    let fmin_val = match fmin_hz {
        Some(o) => extract_strict_f64(o, "fmin_hz")?,
        None => 65.0,
    };
    let fmax_val = match fmax_hz {
        Some(o) => extract_strict_f64(o, "fmax_hz")?,
        None => 1200.0,
    };
    let yin_val = match yin_threshold {
        Some(o) => extract_strict_f64(o, "yin_threshold")?,
        None => 0.15,
    };

    let (f0s, voiced) = match sig {
        Signal1D::Borrowed(arr) => {
            let slice = arr.as_slice().map_err(|_| {
                PyValueError::new_err("signal doit être un tableau NumPy 1D contigu.")
            })?;
            dsp::track_f0_cmndf_core(slice, sr_val, fl_val, hop_val, fmin_val, fmax_val, yin_val)
        }
        Signal1D::Owned(vec) => py.allow_threads(move || {
            dsp::track_f0_cmndf_core(&vec, sr_val, fl_val, hop_val, fmin_val, fmax_val, yin_val)
        }),
    }
    .map_err(PyValueError::new_err)?;
    Ok((f0s.into_pyarray(py), voiced.into_pyarray(py)))
}

/// Lissage M-estimateur en espace log2 anti-vibrato préservant les transitions de notes.
#[pyfunction]
#[pyo3(signature = (f0_hz, voiced_mask, window_frames=None, max_jump_cents=None))]
fn smooth_f0_median_rs<'py>(
    py: Python<'py>,
    f0_hz: &Bound<'py, PyAny>,
    voiced_mask: &Bound<'py, PyAny>,
    window_frames: Option<&Bound<'py, PyAny>>,
    max_jump_cents: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let f0 = extract_f64_1d(f0_hz, "f0_hz")?;
    let mask = extract_bool_1d(voiced_mask, "voiced_mask")?;
    let win_val = match window_frames {
        Some(o) => extract_strict_usize(o, "window_frames")?,
        None => 9,
    };
    let jump_val = match max_jump_cents {
        Some(o) => extract_strict_f64(o, "max_jump_cents")?,
        None => 80.0,
    };
    let f0_slice = f0.as_slice("f0_hz")?;
    let mask_slice = mask.as_slice().map_err(|_| {
        PyValueError::new_err("voiced_mask doit être un tableau NumPy 1D contigu.")
    })?;
    let out = dsp::smooth_f0_median_core(f0_slice, mask_slice, win_val, jump_val)
        .map_err(PyValueError::new_err)?;
    Ok(out.into_pyarray(py))
}

/// Détection de maxima locaux circulaires et proéminence topologique exacte sur S^1.
#[pyfunction]
fn circular_local_maxima_prominence_rs(
    py: Python<'_>,
    density: &Bound<'_, PyAny>,
) -> PyResult<Vec<CircularPeak>> {
    let y = extract_f64_1d(density, "density")?;
    match y {
        Signal1D::Borrowed(arr) => {
            let slice = arr.as_slice().map_err(|_| {
                PyValueError::new_err("density doit être un tableau NumPy 1D contigu.")
            })?;
            dsp::circular_local_maxima_prominence_core(slice)
        }
        Signal1D::Owned(vec) => {
            py.allow_threads(move || dsp::circular_local_maxima_prominence_core(&vec))
        }
    }
    .map_err(PyValueError::new_err)
}

/// Calcule les comptes HPCP harmoniques (`counts`, `active_frame_count`) par STFT haute résolution.
#[pyfunction]
#[pyo3(signature = (signal, sr, ref_hz=None, n_fft=None, hop_length=None, fmin_hz=None, fmax_hz=None, step_cents=None, n_bins=None, n_harmonics=None, harmonic_decay=None))]
#[allow(clippy::too_many_arguments)]
fn compute_hpcp_counts_rs<'py>(
    py: Python<'py>,
    signal: &Bound<'py, PyAny>,
    sr: &Bound<'py, PyAny>,
    ref_hz: Option<&Bound<'py, PyAny>>,
    n_fft: Option<&Bound<'py, PyAny>>,
    hop_length: Option<&Bound<'py, PyAny>>,
    fmin_hz: Option<&Bound<'py, PyAny>>,
    fmax_hz: Option<&Bound<'py, PyAny>>,
    step_cents: Option<&Bound<'py, PyAny>>,
    n_bins: Option<&Bound<'py, PyAny>>,
    n_harmonics: Option<&Bound<'py, PyAny>>,
    harmonic_decay: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, usize)> {
    let sig = extract_f64_1d(signal, "signal")?;
    let sr_val = extract_strict_usize(sr, "sr")?;
    let ref_val = match ref_hz {
        Some(o) => extract_strict_f64(o, "ref_hz")?,
        None => 220.0,
    };
    let nfft_val = match n_fft {
        Some(o) => extract_strict_usize(o, "n_fft")?,
        None => 8192,
    };
    let hop_val = match hop_length {
        Some(o) => extract_strict_usize(o, "hop_length")?,
        None => 1024,
    };
    let fmin_val = match fmin_hz {
        Some(o) => extract_strict_f64(o, "fmin_hz")?,
        None => 80.0,
    };
    let fmax_val = match fmax_hz {
        Some(o) => extract_strict_f64(o, "fmax_hz")?,
        None => 2400.0,
    };
    let step_val = match step_cents {
        Some(o) => extract_strict_f64(o, "step_cents")?,
        None => 5.0,
    };
    let nbins_val = match n_bins {
        Some(o) => extract_strict_usize(o, "n_bins")?,
        None => 240,
    };
    let nharm_val = match n_harmonics {
        Some(o) => extract_strict_usize(o, "n_harmonics")?,
        None => 4,
    };
    let decay_val = match harmonic_decay {
        Some(o) => extract_strict_f64(o, "harmonic_decay")?,
        None => 0.55,
    };

    let (counts, active_count) = match sig {
        Signal1D::Borrowed(arr) => {
            let slice = arr.as_slice().map_err(|_| {
                PyValueError::new_err("signal doit être un tableau NumPy 1D contigu.")
            })?;
            dsp::compute_hpcp_counts_core(
                slice,
                sr_val,
                ref_val,
                nfft_val,
                hop_val,
                fmin_val,
                fmax_val,
                step_val,
                nbins_val,
                nharm_val,
                decay_val,
            )
        }
        Signal1D::Owned(vec) => py.allow_threads(move || {
            dsp::compute_hpcp_counts_core(
                &vec,
                sr_val,
                ref_val,
                nfft_val,
                hop_val,
                fmin_val,
                fmax_val,
                step_val,
                nbins_val,
                nharm_val,
                decay_val,
            )
        }),
    }
    .map_err(PyValueError::new_err)?;
    Ok((counts.into_pyarray(py), active_count))
}

/// Calcule une STFT complexe unilatérale fenêtrée Hann `(n_frames, n_fft // 2 + 1)`.
#[pyfunction]
#[pyo3(signature = (signal, n_fft, hop_length, win_length=None))]
fn stft_hann_rfft_rs<'py>(
    py: Python<'py>,
    signal: &Bound<'py, PyAny>,
    n_fft: &Bound<'py, PyAny>,
    hop_length: &Bound<'py, PyAny>,
    win_length: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyArray2<Complex64>>> {
    let sig = extract_f64_1d(signal, "signal")?;
    let nfft_val = extract_strict_usize(n_fft, "n_fft")?;
    let hop_val = extract_strict_usize(hop_length, "hop_length")?;
    let wlen_val = match win_length {
        Some(o) => extract_strict_usize(o, "win_length")?,
        None => nfft_val,
    };
    let (data, n_frames, n_bins) = match sig {
        Signal1D::Borrowed(arr) => {
            let slice = arr.as_slice().map_err(|_| {
                PyValueError::new_err("signal doit être un tableau NumPy 1D contigu.")
            })?;
            dsp::stft_hann_rfft_core(slice, nfft_val, hop_val, wlen_val)
        }
        Signal1D::Owned(vec) => {
            py.allow_threads(move || dsp::stft_hann_rfft_core(&vec, nfft_val, hop_val, wlen_val))
        }
    }
    .map_err(PyValueError::new_err)?;
    let arr = checked_array2(n_frames, n_bins, data, "STFT")?;
    Ok(arr.into_pyarray(py))
}

/// P1 : Suivi F0 probabiliste pYIN-Lite (K=3 candidats CMNDF + Viterbi en espace log2).
#[pyfunction]
#[pyo3(signature = (signal, sr, frame_length=None, hop_length=None, fmin_hz=None, fmax_hz=None, yin_threshold=None))]
#[allow(clippy::too_many_arguments)]
fn track_f0_pyin_viterbi_rs<'py>(
    py: Python<'py>,
    signal: &Bound<'py, PyAny>,
    sr: &Bound<'py, PyAny>,
    frame_length: Option<&Bound<'py, PyAny>>,
    hop_length: Option<&Bound<'py, PyAny>>,
    fmin_hz: Option<&Bound<'py, PyAny>>,
    fmax_hz: Option<&Bound<'py, PyAny>>,
    yin_threshold: Option<&Bound<'py, PyAny>>,
) -> PyResult<PyF0Track<'py>> {
    let sig = extract_f64_1d(signal, "signal")?;
    let sr_val = extract_strict_usize(sr, "sr")?;
    let fl_val = match frame_length {
        Some(o) => extract_strict_usize(o, "frame_length")?,
        None => 2048,
    };
    let hop_val = match hop_length {
        Some(o) => extract_strict_usize(o, "hop_length")?,
        None => 512,
    };
    let fmin_val = match fmin_hz {
        Some(o) => extract_strict_f64(o, "fmin_hz")?,
        None => 65.0,
    };
    let fmax_val = match fmax_hz {
        Some(o) => extract_strict_f64(o, "fmax_hz")?,
        None => 1200.0,
    };
    let yin_val = match yin_threshold {
        Some(o) => extract_strict_f64(o, "yin_threshold")?,
        None => 0.15,
    };
    let (f0s, voiced) = match sig {
        Signal1D::Borrowed(arr) => {
            let slice = arr.as_slice().map_err(|_| {
                PyValueError::new_err("signal doit être un tableau NumPy 1D contigu.")
            })?;
            advanced::track_f0_pyin_viterbi_core(
                slice, sr_val, fl_val, hop_val, fmin_val, fmax_val, yin_val,
            )
        }
        Signal1D::Owned(vec) => py.allow_threads(move || {
            advanced::track_f0_pyin_viterbi_core(
                &vec, sr_val, fl_val, hop_val, fmin_val, fmax_val, yin_val,
            )
        }),
    }
    .map_err(PyValueError::new_err)?;
    Ok((f0s.into_pyarray(py), voiced.into_pyarray(py)))
}

/// P2 : Masque souple harmonique HPSS par filtre médian 1D séparable (emprunt zéro-copie).
#[pyfunction]
#[pyo3(signature = (mag, kernel_time=None, kernel_freq=None, power=None))]
fn hpss_harmonic_mask_rs<'py>(
    py: Python<'py>,
    mag: &Bound<'py, PyAny>,
    kernel_time: Option<&Bound<'py, PyAny>>,
    kernel_freq: Option<&Bound<'py, PyAny>>,
    power: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    if let Ok(dtype) = mag.getattr("dtype") {
        if let Ok(kind_obj) = dtype.getattr("kind") {
            if let Ok(kind) = kind_obj.extract::<String>() {
                if kind == "b" || kind == "c" || kind == "U" || kind == "S" || kind == "O" {
                    return Err(PyValueError::new_err(format!(
                        "mag ne doit pas être de type booléen, complexe ou texte (dtype.kind={kind})."
                    )));
                }
            }
        }
    }
    require_aligned_array(mag, "mag")?;
    let arr = mag.extract::<PyReadonlyArray2<'_, f64>>().map_err(|_| {
        PyValueError::new_err("mag doit être un tableau NumPy 2D float64 C-contigu.")
    })?;
    if !arr.as_array().is_standard_layout() {
        return Err(PyValueError::new_err(
            "mag doit être un tableau NumPy 2D float64 C-contigu (utilisez np.ascontiguousarray).",
        ));
    }
    let shape = arr.shape();
    let (n_frames, n_bins) = (shape[0], shape[1]);
    let data = arr
        .as_slice()
        .map_err(|_| PyValueError::new_err("mag doit être C-contigu."))?;
    let kt = match kernel_time {
        Some(o) => extract_strict_usize(o, "kernel_time")?,
        None => 17,
    };
    let kf = match kernel_freq {
        Some(o) => extract_strict_usize(o, "kernel_freq")?,
        None => 17,
    };
    let p_val = match power {
        Some(o) => extract_strict_f64(o, "power")?,
        None => 2.0,
    };
    let mask = advanced::hpss_harmonic_mask_core(data, n_frames, n_bins, kt, kf, p_val)
        .map_err(PyValueError::new_err)?;
    let out = checked_array2(n_frames, n_bins, mask, "HPSS")?;
    Ok(out.into_pyarray(py))
}

/// P3 : Spectrogramme réassigné (Auger & Flandrin 1995) retournant `(mag, inst_freq_hz)`.
#[pyfunction]
#[pyo3(signature = (signal, sr, n_fft=None, hop_length=None))]
fn reassigned_stft_freqs_rs<'py>(
    py: Python<'py>,
    signal: &Bound<'py, PyAny>,
    sr: &Bound<'py, PyAny>,
    n_fft: Option<&Bound<'py, PyAny>>,
    hop_length: Option<&Bound<'py, PyAny>>,
) -> PyResult<PyReassigned<'py>> {
    let sig = extract_f64_1d(signal, "signal")?;
    let sr_val = extract_strict_usize(sr, "sr")?;
    let nfft_val = match n_fft {
        Some(o) => extract_strict_usize(o, "n_fft")?,
        None => 2048,
    };
    let hop_val = match hop_length {
        Some(o) => extract_strict_usize(o, "hop_length")?,
        None => 512,
    };
    let (mag, freqs, n_frames, n_bins) = match sig {
        Signal1D::Borrowed(arr) => {
            let slice = arr.as_slice().map_err(|_| {
                PyValueError::new_err("signal doit être un tableau NumPy 1D contigu.")
            })?;
            advanced::reassigned_stft_freqs_core(slice, sr_val, nfft_val, hop_val)
        }
        Signal1D::Owned(vec) => py.allow_threads(move || {
            advanced::reassigned_stft_freqs_core(&vec, sr_val, nfft_val, hop_val)
        }),
    }
    .map_err(PyValueError::new_err)?;
    let mag_arr = checked_array2(n_frames, n_bins, mag, "mag STFT réassignée")?;
    let freq_arr = checked_array2(n_frames, n_bins, freqs, "freqs STFT réassignée")?;
    Ok((mag_arr.into_pyarray(py), freq_arr.into_pyarray(py)))
}

/// P4 : Réduction spectrale Question 2 en une passe (*Stream Fusion* L1d, zéro STFT 2D).
/// Retourne `(hf_env, lf_env, mean_power, hf_phase_coh, lf_phase_coh, hf_phase_anom, hf_ratio, active_frames)`.
#[pyfunction]
#[pyo3(signature = (
    signal,
    sr,
    n_fft,
    hop_length,
    win_length=None,
    hf_low_hz=None,
    hf_high_hz=None,
    lf_low_hz=None,
    lf_high_hz=None,
    frame_step=None,
    active_rms_ratio=None,
    compute_phase=None
))]
#[allow(clippy::too_many_arguments)]
fn stream_artifact_spectral_rs<'py>(
    py: Python<'py>,
    signal: &Bound<'py, PyAny>,
    sr: &Bound<'py, PyAny>,
    n_fft: &Bound<'py, PyAny>,
    hop_length: &Bound<'py, PyAny>,
    win_length: Option<&Bound<'py, PyAny>>,
    hf_low_hz: Option<&Bound<'py, PyAny>>,
    hf_high_hz: Option<&Bound<'py, PyAny>>,
    lf_low_hz: Option<&Bound<'py, PyAny>>,
    lf_high_hz: Option<&Bound<'py, PyAny>>,
    frame_step: Option<&Bound<'py, PyAny>>,
    active_rms_ratio: Option<&Bound<'py, PyAny>>,
    compute_phase: Option<&Bound<'py, PyAny>>,
) -> PyResult<PyStreamArtifact<'py>> {
    let sig = extract_f64_1d(signal, "signal")?;
    let sr_val = extract_strict_usize(sr, "sr")?;
    let nfft_val = extract_strict_usize(n_fft, "n_fft")?;
    let hop_val = extract_strict_usize(hop_length, "hop_length")?;
    let wlen_val = match win_length {
        Some(o) => extract_strict_usize(o, "win_length")?,
        None => nfft_val,
    };
    let nyq = 0.5 * (sr_val as f64);
    let hf_lo = match hf_low_hz {
        Some(o) => extract_strict_f64(o, "hf_low_hz")?,
        None => 3000.0,
    };
    let hf_hi = match hf_high_hz {
        Some(o) => extract_strict_f64(o, "hf_high_hz")?,
        None => (8500.0_f64).min(0.85 * nyq),
    };
    let lf_lo = match lf_low_hz {
        Some(o) => extract_strict_f64(o, "lf_low_hz")?,
        None => 150.0,
    };
    let lf_hi = match lf_high_hz {
        Some(o) => extract_strict_f64(o, "lf_high_hz")?,
        None => (2500.0_f64).min(hf_lo),
    };
    let step_val = match frame_step {
        Some(o) => extract_strict_usize(o, "frame_step")?,
        None => (nfft_val / 2_usize.saturating_mul(hop_val.max(1))).max(1),
    };
    let rms_ratio = match active_rms_ratio {
        Some(o) => extract_strict_f64(o, "active_rms_ratio")?,
        None => 1e-3,
    };
    let do_phase = match compute_phase {
        Some(o) => {
            if !o.is_instance_of::<PyBool>() {
                return Err(PyValueError::new_err("compute_phase doit être un booléen."));
            }
            o.extract::<bool>()?
        }
        None => true,
    };

    let res = match sig {
        Signal1D::Borrowed(arr) => {
            let slice = arr.as_slice().map_err(|_| {
                PyValueError::new_err("signal doit être un tableau NumPy 1D contigu.")
            })?;
            advanced::stream_artifact_spectral_core(
                slice, sr_val, nfft_val, hop_val, wlen_val, hf_lo, hf_hi, lf_lo, lf_hi, step_val,
                rms_ratio, do_phase,
            )
        }
        Signal1D::Owned(vec) => py.allow_threads(move || {
            advanced::stream_artifact_spectral_core(
                &vec, sr_val, nfft_val, hop_val, wlen_val, hf_lo, hf_hi, lf_lo, lf_hi, step_val,
                rms_ratio, do_phase,
            )
        }),
    }
    .map_err(PyValueError::new_err)?;

    Ok((
        res.hf_env.into_pyarray(py),
        res.lf_env.into_pyarray(py),
        res.mean_power.into_pyarray(py),
        res.hf_phase_coherence,
        res.lf_phase_coherence,
        res.hf_phase_anomaly,
        res.hf_energy_ratio,
        res.active_frame_count,
    ))
}

#[pyfunction]
#[pyo3(signature = (stft, n_fft, hop_length, win_length = None, length = None))]
fn istft_hann_irfft_rs<'py>(
    py: Python<'py>,
    stft: PyReadonlyArray2<'py, Complex64>,
    n_fft: usize,
    hop_length: usize,
    win_length: Option<usize>,
    length: Option<usize>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let shape = stft.shape();
    let (n_bins, n_frames) = (shape[0], shape[1]);
    let slice = stft
        .as_slice()
        .map_err(|_| PyValueError::new_err("stft doit être un tableau NumPy 2D contigu."))?;
    let wlen = win_length.unwrap_or(n_fft);
    let out = descriptors::istft_hann_irfft(slice, n_bins, n_frames, n_fft, hop_length, wlen, length);
    Ok(out.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (signal, frame_length = 2048, hop_length = 512))]
fn rms_rs<'py>(
    py: Python<'py>,
    signal: PyReadonlyArray1<'py, f64>,
    frame_length: usize,
    hop_length: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = signal
        .as_slice()
        .map_err(|_| PyValueError::new_err("signal doit être un tableau NumPy 1D contigu."))?;
    Ok(descriptors::rms_frames(slice, frame_length, hop_length).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (signal, frame_length = 2048, hop_length = 512))]
fn zero_crossing_rate_rs<'py>(
    py: Python<'py>,
    signal: PyReadonlyArray1<'py, f64>,
    frame_length: usize,
    hop_length: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = signal
        .as_slice()
        .map_err(|_| PyValueError::new_err("signal doit être un tableau NumPy 1D contigu."))?;
    Ok(descriptors::zero_crossing_rate_frames(slice, frame_length, hop_length).into_pyarray(py))
}

#[pyfunction]
fn spectral_centroid_rs<'py>(
    py: Python<'py>,
    mag: PyReadonlyArray2<'py, f64>,
    sr: u32,
    n_fft: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let shape = mag.shape();
    let slice = mag
        .as_slice()
        .map_err(|_| PyValueError::new_err("mag doit être un tableau NumPy 2D contigu."))?;
    Ok(descriptors::spectral_centroid(slice, shape[0], shape[1], sr, n_fft).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (mag, sr, n_fft, p = 2.0))]
fn spectral_bandwidth_rs<'py>(
    py: Python<'py>,
    mag: PyReadonlyArray2<'py, f64>,
    sr: u32,
    n_fft: usize,
    p: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let shape = mag.shape();
    let slice = mag
        .as_slice()
        .map_err(|_| PyValueError::new_err("mag doit être un tableau NumPy 2D contigu."))?;
    Ok(descriptors::spectral_bandwidth(slice, shape[0], shape[1], sr, n_fft, p).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (mag, sr, n_fft, roll_percent = 0.85))]
fn spectral_rolloff_rs<'py>(
    py: Python<'py>,
    mag: PyReadonlyArray2<'py, f64>,
    sr: u32,
    n_fft: usize,
    roll_percent: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let shape = mag.shape();
    let slice = mag
        .as_slice()
        .map_err(|_| PyValueError::new_err("mag doit être un tableau NumPy 2D contigu."))?;
    Ok(descriptors::spectral_rolloff(slice, shape[0], shape[1], sr, n_fft, roll_percent).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (mag, amin = 1e-10))]
fn spectral_flatness_rs<'py>(
    py: Python<'py>,
    mag: PyReadonlyArray2<'py, f64>,
    amin: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let shape = mag.shape();
    let slice = mag
        .as_slice()
        .map_err(|_| PyValueError::new_err("mag doit être un tableau NumPy 2D contigu."))?;
    Ok(descriptors::spectral_flatness(slice, shape[0], shape[1], amin).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (power, ref_val = 1.0, amin = 1e-10, top_db = Some(80.0)))]
fn power_to_db_rs<'py>(
    py: Python<'py>,
    power: PyReadonlyArray1<'py, f64>,
    ref_val: f64,
    amin: f64,
    top_db: Option<f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = power
        .as_slice()
        .map_err(|_| PyValueError::new_err("power doit être un tableau NumPy 1D contigu."))?;
    Ok(descriptors::power_to_db(slice, ref_val, amin, top_db).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (sr, n_fft, n_mels = 128, fmin = 0.0, fmax = None, htk = false, slaney_norm = true))]
fn mel_filterbank_rs<'py>(
    py: Python<'py>,
    sr: u32,
    n_fft: usize,
    n_mels: usize,
    fmin: f64,
    fmax: Option<f64>,
    htk: bool,
    slaney_norm: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let n_bins = n_fft / 2 + 1;
    let f_hi = fmax.unwrap_or((sr as f64) * 0.5);
    let data = mel::mel_filterbank(sr, n_fft, n_mels, fmin, f_hi, htk, slaney_norm);
    PyArray2::from_vec2(
        py,
        &data.chunks(n_bins).map(|r| r.to_vec()).collect::<Vec<_>>(),
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (power, sr, n_fft, n_mels = 128, fmin = 0.0, fmax = None, htk = false, slaney_norm = true))]
fn melspectrogram_rs<'py>(
    py: Python<'py>,
    power: PyReadonlyArray2<'py, f64>,
    sr: u32,
    n_fft: usize,
    n_mels: usize,
    fmin: f64,
    fmax: Option<f64>,
    htk: bool,
    slaney_norm: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let shape = power.shape();
    let (n_bins, n_frames) = (shape[0], shape[1]);
    let slice = power
        .as_slice()
        .map_err(|_| PyValueError::new_err("power doit être un tableau NumPy 2D contigu."))?;
    let f_hi = fmax.unwrap_or((sr as f64) * 0.5);
    let data = mel::melspectrogram(slice, n_bins, n_frames, sr, n_fft, n_mels, fmin, f_hi, htk, slaney_norm);
    PyArray2::from_vec2(
        py,
        &data.chunks(n_frames).map(|r| r.to_vec()).collect::<Vec<_>>(),
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (mel_power, n_mfcc = 20, amin = 1e-10))]
fn mfcc_rs<'py>(
    py: Python<'py>,
    mel_power: PyReadonlyArray2<'py, f64>,
    n_mfcc: usize,
    amin: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let shape = mel_power.shape();
    let (n_mels, n_frames) = (shape[0], shape[1]);
    let slice = mel_power
        .as_slice()
        .map_err(|_| PyValueError::new_err("mel_power doit être un tableau NumPy 2D contigu."))?;
    let data = mel::mfcc_from_mel(slice, n_mels, n_frames, n_mfcc, amin);
    PyArray2::from_vec2(
        py,
        &data.chunks(n_frames).map(|r| r.to_vec()).collect::<Vec<_>>(),
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (mag, amin = 1e-10))]
fn onset_strength_rs<'py>(
    py: Python<'py>,
    mag: PyReadonlyArray2<'py, f64>,
    amin: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let shape = mag.shape();
    let slice = mag
        .as_slice()
        .map_err(|_| PyValueError::new_err("mag doit être un tableau NumPy 2D contigu."))?;
    Ok(mel::onset_strength(slice, shape[0], shape[1], amin).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (onset_env, sr, hop_length, start_bpm = 120.0, bpm_min = 40.0, bpm_max = 240.0))]
fn tempo_rs(
    onset_env: PyReadonlyArray1<'_, f64>,
    sr: u32,
    hop_length: usize,
    start_bpm: f64,
    bpm_min: f64,
    bpm_max: f64,
) -> PyResult<f64> {
    let slice = onset_env
        .as_slice()
        .map_err(|_| PyValueError::new_err("onset_env doit être un tableau NumPy 1D contigu."))?;
    Ok(rhythm::estimate_tempo(slice, sr, hop_length, start_bpm, bpm_min, bpm_max))
}

#[pyfunction]
#[pyo3(signature = (onset_env, sr, hop_length, bpm, tightness = 100.0))]
fn beat_track_rs(
    onset_env: PyReadonlyArray1<'_, f64>,
    sr: u32,
    hop_length: usize,
    bpm: f64,
    tightness: f64,
) -> PyResult<Vec<usize>> {
    let slice = onset_env
        .as_slice()
        .map_err(|_| PyValueError::new_err("onset_env doit être un tableau NumPy 1D contigu."))?;
    Ok(rhythm::beat_track(slice, sr, hop_length, bpm, tightness))
}

#[pyfunction]
#[pyo3(signature = (mag, sr, n_fft, fmin = 200.0, n_bands = 6, quantile = 0.02))]
fn spectral_contrast_rs<'py>(
    py: Python<'py>,
    mag: PyReadonlyArray2<'py, f64>,
    sr: u32,
    n_fft: usize,
    fmin: f64,
    n_bands: usize,
    quantile: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let shape = mag.shape();
    let (n_bins, n_frames) = (shape[0], shape[1]);
    let slice = mag
        .as_slice()
        .map_err(|_| PyValueError::new_err("mag doit être un tableau NumPy 2D contigu."))?;
    let data = rhythm::spectral_contrast(slice, n_bins, n_frames, sr, n_fft, fmin, n_bands, quantile);
    PyArray2::from_vec2(
        py,
        &data.chunks(n_frames).map(|r| r.to_vec()).collect::<Vec<_>>(),
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (signal, top_db = 60.0, frame_length = 2048, hop_length = 512))]
fn trim_silence_rs<'py>(
    py: Python<'py>,
    signal: PyReadonlyArray1<'py, f64>,
    top_db: f64,
    frame_length: usize,
    hop_length: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, usize, usize)> {
    let slice = signal
        .as_slice()
        .map_err(|_| PyValueError::new_err("signal doit être un tableau NumPy 1D contigu."))?;
    let (trimmed, s, e) = effects::trim_silence(slice, top_db, frame_length, hop_length);
    Ok((trimmed.into_pyarray(py), s, e))
}

#[pyfunction]
#[pyo3(signature = (data, width = 9))]
fn delta_features_rs<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    width: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let shape = data.shape();
    let (n_features, n_frames) = (shape[0], shape[1]);
    let slice = data
        .as_slice()
        .map_err(|_| PyValueError::new_err("data doit être un tableau NumPy 2D contigu."))?;
    let out = effects::delta_features(slice, n_features, n_frames, width);
    PyArray2::from_vec2(
        py,
        &out.chunks(n_frames).map(|r| r.to_vec()).collect::<Vec<_>>(),
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (signal, target_db = -14.0, ceiling_db = -1.0))]
fn normalize_rms_rs<'py>(
    py: Python<'py>,
    signal: PyReadonlyArray1<'py, f64>,
    target_db: f64,
    ceiling_db: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = signal
        .as_slice()
        .map_err(|_| PyValueError::new_err("signal doit être un tableau NumPy 1D contigu."))?;
    Ok(effects::normalize_rms(slice, target_db, ceiling_db).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (signal, sr, hop_length = 512, fmin = 32.70319566, n_bins = 84, bins_per_octave = 12, filter_scale = 1.0))]
fn cqt_mag_rs<'py>(
    py: Python<'py>,
    signal: PyReadonlyArray1<'py, f64>,
    sr: u32,
    hop_length: usize,
    fmin: f64,
    n_bins: usize,
    bins_per_octave: usize,
    filter_scale: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let slice = signal
        .as_slice()
        .map_err(|_| PyValueError::new_err("signal doit être un tableau NumPy 1D contigu."))?;
    let n_frames = if slice.is_empty() || hop_length == 0 {
        0
    } else {
        1 + (slice.len().saturating_sub(1)) / hop_length
    };
    let out = cqt::cqt_mag(slice, sr, hop_length, fmin, n_bins, bins_per_octave, filter_scale);
    if n_frames == 0 || out.is_empty() {
        return Ok(PyArray2::zeros(py, [0, 0], false));
    }
    PyArray2::from_vec2(
        py,
        &out.chunks(n_frames).map(|r| r.to_vec()).collect::<Vec<_>>(),
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (stft, hop_length, rate))]
fn phase_vocoder_rs<'py>(
    py: Python<'py>,
    stft: PyReadonlyArray2<'py, Complex64>,
    hop_length: usize,
    rate: f64,
) -> PyResult<Bound<'py, PyArray2<Complex64>>> {
    let shape = stft.shape();
    let (n_bins, n_frames) = (shape[0], shape[1]);
    let slice = stft
        .as_slice()
        .map_err(|_| PyValueError::new_err("stft doit être un tableau NumPy 2D contigu."))?;
    let (out, n_out) = phase_vocoder::phase_vocoder(slice, n_bins, n_frames, hop_length, rate);
    if n_out == 0 || out.is_empty() {
        return Ok(PyArray2::zeros(py, [0, 0], false));
    }
    PyArray2::from_vec2(
        py,
        &out.chunks(n_out).map(|r| r.to_vec()).collect::<Vec<_>>(),
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (amp, ref_val = 1.0, amin = 1e-5, top_db = Some(80.0)))]
fn amplitude_to_db_rs<'py>(
    py: Python<'py>,
    amp: PyReadonlyArray1<'py, f64>,
    ref_val: f64,
    amin: f64,
    top_db: Option<f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = amp
        .as_slice()
        .map_err(|_| PyValueError::new_err("amp doit être un tableau NumPy 1D contigu."))?;
    Ok(extras::amplitude_to_db(slice, ref_val, amin, top_db).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (signal, coef = 0.97))]
fn preemphasis_rs<'py>(
    py: Python<'py>,
    signal: PyReadonlyArray1<'py, f64>,
    coef: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = signal
        .as_slice()
        .map_err(|_| PyValueError::new_err("signal doit être un tableau NumPy 1D contigu."))?;
    Ok(extras::preemphasis(slice, coef).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (signal, coef = 0.97))]
fn deemphasis_rs<'py>(
    py: Python<'py>,
    signal: PyReadonlyArray1<'py, f64>,
    coef: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = signal
        .as_slice()
        .map_err(|_| PyValueError::new_err("signal doit être un tableau NumPy 1D contigu."))?;
    Ok(extras::deemphasis(slice, coef).into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (onset_env, threshold = 0.1, wait = 5))]
fn onset_detect_rs(
    onset_env: PyReadonlyArray1<'_, f64>,
    threshold: f64,
    wait: usize,
) -> PyResult<Vec<usize>> {
    let slice = onset_env
        .as_slice()
        .map_err(|_| PyValueError::new_err("onset_env doit être un tableau NumPy 1D contigu."))?;
    Ok(extras::onset_detect(slice, threshold, wait))
}

#[pymodule]
fn frugal_dsp(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(decode_audio_mono, m)?)?;
    m.add_function(wrap_pyfunction!(track_f0_cmndf_rs, m)?)?;
    m.add_function(wrap_pyfunction!(smooth_f0_median_rs, m)?)?;
    m.add_function(wrap_pyfunction!(circular_local_maxima_prominence_rs, m)?)?;
    m.add_function(wrap_pyfunction!(compute_hpcp_counts_rs, m)?)?;
    m.add_function(wrap_pyfunction!(stft_hann_rfft_rs, m)?)?;
    m.add_function(wrap_pyfunction!(track_f0_pyin_viterbi_rs, m)?)?;
    m.add_function(wrap_pyfunction!(hpss_harmonic_mask_rs, m)?)?;
    m.add_function(wrap_pyfunction!(reassigned_stft_freqs_rs, m)?)?;
    m.add_function(wrap_pyfunction!(stream_artifact_spectral_rs, m)?)?;
    m.add_function(wrap_pyfunction!(istft_hann_irfft_rs, m)?)?;
    m.add_function(wrap_pyfunction!(rms_rs, m)?)?;
    m.add_function(wrap_pyfunction!(zero_crossing_rate_rs, m)?)?;
    m.add_function(wrap_pyfunction!(spectral_centroid_rs, m)?)?;
    m.add_function(wrap_pyfunction!(spectral_bandwidth_rs, m)?)?;
    m.add_function(wrap_pyfunction!(spectral_rolloff_rs, m)?)?;
    m.add_function(wrap_pyfunction!(spectral_flatness_rs, m)?)?;
    m.add_function(wrap_pyfunction!(power_to_db_rs, m)?)?;
    m.add_function(wrap_pyfunction!(mel_filterbank_rs, m)?)?;
    m.add_function(wrap_pyfunction!(melspectrogram_rs, m)?)?;
    m.add_function(wrap_pyfunction!(mfcc_rs, m)?)?;
    m.add_function(wrap_pyfunction!(onset_strength_rs, m)?)?;
    m.add_function(wrap_pyfunction!(tempo_rs, m)?)?;
    m.add_function(wrap_pyfunction!(beat_track_rs, m)?)?;
    m.add_function(wrap_pyfunction!(spectral_contrast_rs, m)?)?;
    m.add_function(wrap_pyfunction!(trim_silence_rs, m)?)?;
    m.add_function(wrap_pyfunction!(delta_features_rs, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_rms_rs, m)?)?;
    m.add_function(wrap_pyfunction!(cqt_mag_rs, m)?)?;
    m.add_function(wrap_pyfunction!(phase_vocoder_rs, m)?)?;
    m.add_function(wrap_pyfunction!(amplitude_to_db_rs, m)?)?;
    m.add_function(wrap_pyfunction!(preemphasis_rs, m)?)?;
    m.add_function(wrap_pyfunction!(deemphasis_rs, m)?)?;
    m.add_function(wrap_pyfunction!(onset_detect_rs, m)?)?;
    Ok(())
}
