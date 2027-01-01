# Tutorial — Your First 5 Minutes with `frugal-dsp`

![5-Minute Tutorial Pipeline](../assets/pipeline_tutorial.svg)

**Goal:** Decode an audio file without `ffmpeg`, extract a continuous pitch contour (`f0`), compute a microtonal pitch-class profile on `S¹`, and find its dominant peaks.

## 1. Install

```bash
git clone https://github.com/florian-angulo/frugal-dsp.git
cd frugal-dsp
maturin develop --release
```

Verify the Rust core compiles and passes all unit tests:

```bash
cargo test --no-default-features --lib
```

## 2. Decode audio (no `ffmpeg`)

```python
import frugal_dsp

y = frugal_dsp.decode_audio_mono("sample.flac", target_sr=22050)
print(y.shape, y.dtype)  # (n_samples,) float64
```

## 3. Track fundamental frequency (`f0`)

```python
f0, voiced = frugal_dsp.track_f0_pyin_viterbi_rs(y, sr=22050)
f0_smooth = frugal_dsp.smooth_f0_median_rs(f0, voiced, window_frames=9, max_jump_cents=80.0)
```

## 4. Compute a continuous `S¹` pitch-class profile

```python
hpcp, n_active = frugal_dsp.compute_hpcp_counts_rs(
    y, sr=22050, ref_hz=440.0, step_cents=5.0, n_bins=240
)
peaks = frugal_dsp.circular_local_maxima_prominence_rs(hpcp)
print(f"Top peak: bin {peaks[0][1]} ({peaks[0][1] * 5.0:.1f} cents), prominence={peaks[0][0]:.3f}")
```

Next: browse [How-To Guides](HOW_TO.md) for specific tasks or the flat [API Reference](API.md).
