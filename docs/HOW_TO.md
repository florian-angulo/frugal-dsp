# How-To Guides

Short, copy-pasteable recipes for common tasks.

## Analyze non-440 Hz / microtonal music (Maqam, Raga, Just Intonation)

Set `ref_hz` to the tonic or reference frequency of the piece and keep `step_cents=5.0` (`n_bins=240`):

```python
import frugal_dsp

y = frugal_dsp.decode_audio_mono("maqam.ogg", target_sr=22050)
hpcp, _ = frugal_dsp.compute_hpcp_counts_rs(
    y, sr=22050, ref_hz=220.0, step_cents=5.0, n_bins=240, n_harmonics=4
)
peaks = frugal_dsp.circular_local_maxima_prominence_rs(hpcp)
```

## Compute a soft harmonic HPSS mask

```python
import numpy as np
import frugal_dsp

stft = frugal_dsp.stft_hann_rfft_rs(y, n_fft=2048, hop_length=512)
mag = np.abs(stft)
harmonic_mask = frugal_dsp.hpss_harmonic_mask_rs(mag, kernel_time=17, kernel_freq=17, power=2.0)
harmonic_stft = stft * harmonic_mask
```

## Measure sub-cent instantaneous frequencies

```python
mag, inst_freq_hz = frugal_dsp.reassigned_stft_freqs_rs(y, sr=22050, n_fft=2048, hop_length=512)
```

## Verify parity against the pure-NumPy oracle

```bash
pytest tests/test_smoke.py
```

The reference implementation lives in `python/compat.py` and enforces `atol <= 1e-6`.
