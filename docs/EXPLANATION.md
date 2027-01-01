# Explanation — Architecture & Design Choices

Why `frugal-dsp` is built the way it is.

## 1. Dual-Oracle Methodology (Safe Rust + Pure NumPy)

![frugal-dsp Dual-Oracle Architecture](../assets/architecture.svg)

Every numerical kernel in `src/` has a readable pure-NumPy counterpart in `python/compat.py`. This keeps the library **verifiable** (`atol <= 1e-6` parity checks), **inspectable** for teaching and research, and **functional even without compiling Rust**.

## 2. Zero `unsafe` Rust

`frugal-dsp` uses `0 unsafe` blocks across all DSP and audio I/O modules (`rustfft`, `symphonia`, `PyO3`), removing entire classes of memory-corruption bugs and subprocess (`ffmpeg`) vulnerabilities.

## 3. Constant `O(N)` Working Set & Cache Locality

Standard Python pipelines materialize `O(TN)` intermediate arrays that spill out of CPU L2/L3 cache. `frugal-dsp` uses L1d-tiled 1D median filtering for HPSS, sparse `O(TK²)` Viterbi transitions for pYIN-Lite, and one-pass fused streaming envelopes—staying inside a **52–228 KiB** scratch footprint.

## 4. Continuous `S¹` vs. Discrete `12-TET`

Quantizing pitch classes onto 12 equal-tempered piano bins distorts microtonal scales, vocal vibrato, and bioacoustic signals. Representing pitch classes on the continuous circle `S¹` (e.g., 5-cent bins with `O(N)` circular prominence) preserves fine interval structure with **0.48 cents** Chamfer MAE.

See [`../paper/paper.pdf`](../paper/paper.pdf) for formal proofs, benchmarks, and ablations.
