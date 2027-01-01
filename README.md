<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg" />
    <img src="assets/logo-light.svg" alt="frugal-dsp logo" width="440" />
  </picture>
</p>

# frugal-dsp

**A safe Rust micro-kernel (`0 unsafe`) with a pure-NumPy dual oracle for frugal Music Information Retrieval and bioacoustics.**

[![License: AGPL-3.0-or-later](https://img.shields.io/badge/license-AGPL--3.0--or--later-004488.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-0%20unsafe%20%7C%20PyO3%20abi3-006B54.svg)](Cargo.toml)
[![Python](https://img.shields.io/badge/python-3.11%2B-B84700.svg)](pyproject.toml)
[![Preprint](https://img.shields.io/badge/paper-8%20pages%20PDF-4A305C.svg)](paper/paper.pdf)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25870842-004488.svg)](https://doi.org/10.5281/zenodo.25870842)
[![API Docs](https://img.shields.io/badge/docs-flat%20API%20reference-006B54.svg)](docs/API.md)

`frugal-dsp` provides drop-in, low-overhead spectral and pitch analysis primitives designed to run at scale on a single commodity CPU core—without `ffmpeg` subprocesses, JIT cold starts, or mandatory 12-TET piano-grid quantization. A pure-NumPy implementation remains in-tree as both an executable specification (`atol <= 1e-6`) and a seamless runtime fallback.

---

## Documentation (Diátaxis — Flat, Zero Sub-Branches)

| Start here | Task-oriented | Complete Lookup | Concepts |
| :--- | :--- | :--- | :--- |
| [**Tutorial**](docs/TUTORIAL.md) — 5-min quickstart | [**How-To Guides**](docs/HOW_TO.md) — `librosa` migration & recipes | [**API Reference**](docs/API.md) — all 34 functions | [**Explanation**](docs/EXPLANATION.md) — design & architecture |

---

## Benchmarks vs. `librosa` (1 CPU Core)

| Metric | `librosa` | `frugal-dsp` | Gain |
| :--- | :---: | :---: | :---: |
| Real-time throughput | Baseline | **2,662.5×** | **3.4×–5.4× Pareto shift** |
| Python heap allocations | 12.82 MB | **0.04 MB** | **−99.7%** |
| L1/L2 scratch working set | O(TN) heap | **52–228 KiB** | Constant O(N) |
| Continuous `S¹` chroma MAE | 12-TET quantized | **0.48 cents** | Microtonal-ready |
| Energy per audio minute | Baseline | **0.094 mWh/min** | ~154 Paris–NY flights/yr eq. |

Full experimental methodology and ablation studies are detailed in [`paper/paper.pdf`](paper/paper.pdf).

---

## Features

- **Pitch & Harmony:** Sparse O(TK²) Viterbi **pYIN-Lite**, continuous pitch-class KDE/HPCP on S¹ with O(N) circular prominence, and two-FFT sub-cent **Auger–Flandrin reassigned STFT**.
- **Source Separation & Streaming:** L1d-tiled 1D median **HPSS** and one-pass L1d fused spectral envelopes (zero materialized 2D STFT matrix).
- **Bioacoustics & Edge:** Causal `f64` and `no_std` Q16.16 **PCEN** suitable for low-power autonomous sensors.
- **`ffmpeg`-Free Audio I/O:** Memory-safe decoding (`WAV`, `FLAC`, `OGG/Vorbis`, `MP3`, `PCM`) via `symphonia` with multi-stage Kaiser–Bessel resampling (`>75–81 dB` stopband rejection across 16 Hz–768 kHz).
- **Dual-Oracle Parity:** Every Rust kernel is validated against a readable pure-NumPy reference implementation (`python/compat.py`) with strict numerical parity (`atol <= 1e-6`).

---

## Quickstart

### Build from source (Python + Rust)

```bash
git clone https://github.com/florian-angulo/frugal-dsp.git
cd frugal-dsp
maturin develop --release
```

### Run Rust unit tests

```bash
cargo test --no-default-features --lib
```

### Run Python smoke tests

```bash
pytest tests/test_smoke.py
```

---

## Repository Layout

```text
frugal-dsp/
├── src/                      # Safe Rust micro-kernel (0 unsafe, 34 exported primitives)
│   ├── lib.rs                # PyO3 module bindings
│   ├── dsp.rs                # Pitch tracking (YIN), S¹ HPCP & circular prominence
│   ├── advanced.rs           # pYIN-Lite, L1d-tiled HPSS, reassigned STFT, stream fusion
│   ├── audio.rs              # symphonia decoding, Kaiser–Bessel resampling, RAM/UNC guards
│   ├── descriptors.rs        # NOLA-safe iSTFT, RMS, ZCR, centroid/bandwidth/rolloff/flatness, power_to_db
│   ├── mel.rs                # Slaney/HTK Mel filterbank, melspectrogram, DCT-II MFCC, onset_strength
│   ├── rhythm.rs             # Tempo (log-prior), Ellis DP beat_track, octave spectral_contrast
│   ├── effects.rs            # Silence trimming, local-regression delta, safe RMS normalization
│   ├── cqt.rs                # Microtonal Constant-Q Transform (arbitrary bins_per_octave)
│   ├── phase_vocoder.rs      # Complex STFT phase vocoder time-stretching
│   └── extras.rs             # amplitude_to_db, preemphasis/deemphasis, onset_detect
├── python/
│   ├── compat.py             # Drop-in librosa-style shim & pure-NumPy dual oracle
│   └── viz.py                # Optional zero-matplotlib editorial SVG plots (12 helpers)
├── frugal_dsp.pyi            # Complete type stubs (34 functions)
├── tests/                    # Smoke, red-team & Waves 1–7 parity test suites
├── assets/                   # Light/dark SVG logos, favicon & architecture diagram
├── docs/                     # Flat Diátaxis docs (Tutorial, How-To, API, Explanation)
├── paper/                    # Camera-ready 8-page preprint & LaTeX sources
└── .github/workflows/        # Multi-OS CI (Linux/macOS/Windows) & abi3 wheels
```

---

## Citation

If you use `frugal-dsp` in your research, please cite the accompanying preprint ([`paper/paper.pdf`](paper/paper.pdf)):

```bibtex
@misc{angulo2027frugaldsp,
  title  = {Beyond Discrete Chroma on Frugal CPUs: A Dual-Oracle Python-to-Rust Architecture for Continuous Pitch, Bioacoustic, and Spectral Analysis},
  author = {Angulo, Florian},
  year   = {2027},
  doi    = {10.5281/zenodo.25870842},
  url    = {https://zenodo.org/records/25870842}
}
```

---

## License & Author

- **License:** [AGPL-3.0-or-later](LICENSE)
- **Author:** Florian Angulo — Independent Researcher
