# Changelog

## [0.2.0] - 2027-01-02

### Added
- Vectorisation SIMD portable 100 % safe (`0 unsafe`) via `wide::f64x4` dans `src/simd.rs` :
  - `all_finite_max_abs`, `max_abs_f64`, `sum_scaled_f64`, `peak_centered_f64` pour CMNDF et HPCP (`src/dsp.rs`).
  - `mel_accum_row_f64` et `dot_f64` avec pré-calcul de la table cosinus DCT-II pour `melspectrogram` et `mfcc_from_mel` (`src/mel.rs`).
  - `wiener_mask_row_f64` pour la fusion Wiener HPSS (`src/advanced.rs`, spécialisation `power == 2.0`).
- Benchmark reproductible 1 cœur CPU dans `examples/simd_bench.rs`.
