# SPDX-License-Identifier: AGPL-3.0-or-later
"""Optional, zero-matplotlib, WCAG-safe editorial SVG visualization helpers for `frugal-dsp`.

Produces crisp vector SVGs (waveform, spectrogram heatmap, continuous S¹ polar HPCP)
using only NumPy and the Python standard library — keeping the Rust core 100% headless.
"""
from __future__ import annotations

import html
import numpy as np

# Editorial paper/charcoal + CVD-safe perceptual ramp (deep slate -> teal -> amber)
_BG = "#f6f4ee"
_SURFACE = "#fcfbf7"
_INK = "#141412"
_MUTED = "#4a4740"
_ACCENT = "#134e4a"
_BORDER = "#cbc5b8"


def _ramp(t: float) -> str:
    """Monotonic CVD-safe color ramp in [0, 1]: dark slate -> teal -> warm amber."""
    t = max(0.0, min(1.0, float(t)))
    if t < 0.5:
        u = t * 2.0
        r = int(20 + u * (19 - 20))
        g = int(20 + u * (110 - 20))
        b = int(32 + u * (96 - 32))
    else:
        u = (t - 0.5) * 2.0
        r = int(19 + u * (217 - 19))
        g = int(110 + u * (119 - 110))
        b = int(96 + u * (6 - 96))
    return f"#{r:02x}{g:02x}{b:02x}"


def waveshow_svg(
    y: np.ndarray,
    sr: int,
    *,
    width: int = 820,
    height: int = 180,
    title: str = "Waveform",
) -> str:
    """Render a crisp O(width) min/max envelope waveform as a standalone SVG."""
    sig = np.asarray(y, dtype=np.float64).ravel()
    pad_l, pad_r, pad_t, pad_b = 46, 20, 32, 28
    plot_w = max(10, width - pad_l - pad_r)
    plot_h = max(10, height - pad_t - pad_b)
    mid_y = pad_t + plot_h * 0.5
    peak = float(np.max(np.abs(sig))) if sig.size else 1.0
    if not np.isfinite(peak) or peak <= 1e-18:
        peak = 1.0

    bars: list[str] = []
    if sig.size > 0:
        n_cols = min(plot_w, sig.size)
        edges = np.linspace(0, sig.size, n_cols + 1, dtype=int)
        for i in range(n_cols):
            seg = sig[edges[i] : max(edges[i] + 1, edges[i + 1])]
            lo = float(np.min(seg)) / peak
            hi = float(np.max(seg)) / peak
            x = pad_l + (i / max(1, n_cols - 1)) * plot_w
            y1 = mid_y - hi * (plot_h * 0.45)
            y2 = mid_y - lo * (plot_h * 0.45)
            if y2 - y1 < 0.8:
                y1 -= 0.4
                y2 += 0.4
            bars.append(
                f'<line x1="{x:.1f}" y1="{y1:.1f}" x2="{x:.1f}" y2="{y2:.1f}" '
                f'stroke="{_ACCENT}" stroke-width="1.2"/>'
            )

    dur = (sig.size / float(sr)) if sr > 0 else 0.0
    safe_title = html.escape(title)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{safe_title}">'
        f'<rect width="{width}" height="{height}" rx="2" fill="{_BG}" stroke="{_BORDER}"/>'
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="{_SURFACE}" stroke="{_BORDER}"/>'
        f'<line x1="{pad_l}" y1="{mid_y:.1f}" x2="{pad_l + plot_w}" y2="{mid_y:.1f}" stroke="{_BORDER}" stroke-dasharray="3 3"/>'
        f'<text x="{pad_l}" y="20" font-family="ui-monospace,Consolas,monospace" font-size="11" font-weight="700" fill="{_INK}">{safe_title}</text>'
        + "".join(bars)
        + f'<text x="{pad_l}" y="{height - 10}" font-family="ui-monospace,Consolas,monospace" font-size="10" fill="{_MUTED}">0.00 s</text>'
        f'<text x="{pad_l + plot_w}" y="{height - 10}" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="10" fill="{_MUTED}">{dur:.2f} s · {sr} Hz</text>'
        "</svg>"
    )


def specshow_svg(
    S_db: np.ndarray,
    *,
    width: int = 820,
    height: int = 240,
    title: str = "Spectrogram (dB)",
    max_cols: int = 120,
    max_rows: int = 64,
) -> str:
    """Render a downsampled CVD-safe spectrogram heatmap `(n_bins, n_frames)` as a crisp SVG."""
    mat = np.asarray(S_db, dtype=np.float64)
    if mat.ndim != 2 or mat.size == 0:
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}"></svg>'

    n_bins, n_frames = mat.shape
    r_idx = np.linspace(0, n_bins - 1, min(max_rows, n_bins), dtype=int)
    c_idx = np.linspace(0, n_frames - 1, min(max_cols, n_frames), dtype=int)
    sub = mat[np.ix_(r_idx, c_idx)]
    finite = sub[np.isfinite(sub)]
    vmin = float(np.min(finite)) if finite.size else 0.0
    vmax = float(np.max(finite)) if finite.size else 1.0
    span = max(1e-12, vmax - vmin)

    pad_l, pad_r, pad_t, pad_b = 46, 20, 32, 26
    plot_w = max(10, width - pad_l - pad_r)
    plot_h = max(10, height - pad_t - pad_b)
    nr, nc = sub.shape
    cw = plot_w / nc
    ch = plot_h / nr

    cells: list[str] = []
    for r in range(nr):
        y = pad_t + plot_h - (r + 1) * ch
        for c in range(nc):
            v = sub[r, c]
            t = 0.0 if not np.isfinite(v) else (v - vmin) / span
            x = pad_l + c * cw
            cells.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{cw + 0.4:.1f}" height="{ch + 0.4:.1f}" fill="{_ramp(t)}"/>'
            )

    safe_title = html.escape(title)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{safe_title}">'
        f'<rect width="{width}" height="{height}" rx="2" fill="{_BG}" stroke="{_BORDER}"/>'
        f'<text x="{pad_l}" y="20" font-family="ui-monospace,Consolas,monospace" font-size="11" font-weight="700" fill="{_INK}">{safe_title}</text>'
        + "".join(cells)
        + f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="none" stroke="{_INK}" stroke-width="0.8"/>'
        f'<text x="{pad_l}" y="{height - 8}" font-family="ui-monospace,Consolas,monospace" font-size="10" fill="{_MUTED}">min {vmin:.1f} dB · max {vmax:.1f} dB</text>'
        "</svg>"
    )


def hpcp_polar_svg(
    hpcp: np.ndarray,
    *,
    size: int = 280,
    title: str = "Continuous S¹ HPCP",
) -> str:
    """Render a continuous S¹ pitch-class profile as a crisp polar SVG polygon."""
    vals = np.asarray(hpcp, dtype=np.float64).ravel()
    cx = cy = size * 0.5
    r_max = size * 0.34
    peak = float(np.max(vals)) if vals.size else 1.0
    if not np.isfinite(peak) or peak <= 1e-18:
        peak = 1.0

    pts: list[str] = []
    n = vals.size
    for i in range(n):
        ang = (2.0 * np.pi * i / n) - np.pi * 0.5
        rad = (max(0.0, float(vals[i])) / peak) * r_max
        pts.append(f"{cx + rad * np.cos(ang):.1f},{cy + rad * np.sin(ang):.1f}")
    poly = " ".join(pts)
    safe_title = html.escape(title)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" '
        f'width="{size}" height="{size}" role="img" aria-label="{safe_title}">'
        f'<rect width="{size}" height="{size}" rx="2" fill="{_BG}" stroke="{_BORDER}"/>'
        f'<text x="{cx:.1f}" y="22" text-anchor="middle" font-family="ui-monospace,Consolas,monospace" font-size="11" font-weight="700" fill="{_INK}">{safe_title}</text>'
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_max:.1f}" fill="{_SURFACE}" stroke="{_INK}" stroke-width="1"/>'
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_max * 0.5:.1f}" fill="none" stroke="{_BORDER}" stroke-dasharray="3 3"/>'
        f'<polygon points="{poly}" fill="{_ACCENT}" fill-opacity="0.28" stroke="{_ACCENT}" stroke-width="1.8"/>'
        "</svg>"
    )


def curve_svg(
    values: np.ndarray,
    *,
    markers: list[int] | np.ndarray | None = None,
    width: int = 820,
    height: int = 160,
    title: str = "Time-Series Curve",
    unit: str = "",
) -> str:
    """Render any 1D contour (`f0`, `rms`, `zcr`, `spectral_*`, `onset_strength`) with optional event markers."""
    vals = np.asarray(values, dtype=np.float64).ravel()
    pad_l, pad_r, pad_t, pad_b = 46, 20, 32, 26
    plot_w = max(10, width - pad_l - pad_r)
    plot_h = max(10, height - pad_t - pad_b)
    finite = vals[np.isfinite(vals)]
    vmin = float(np.min(finite)) if finite.size else 0.0
    vmax = float(np.max(finite)) if finite.size else 1.0
    span = max(1e-12, vmax - vmin)

    def _xy(i: int, v: float) -> tuple[float, float]:
        x = pad_l + (i / max(1, vals.size - 1)) * plot_w
        y = pad_t + plot_h - ((v - vmin) / span) * plot_h
        return x, y

    pts = [f"{_xy(i, float(v))[0]:.1f},{_xy(i, float(v))[1]:.1f}" for i, v in enumerate(vals) if np.isfinite(v)]
    polyline = (
        f'<polyline fill="none" stroke="{_ACCENT}" stroke-width="1.8" points="{" ".join(pts)}"/>'
        if len(pts) >= 2
        else ""
    )

    vlines = ""
    if markers is not None and vals.size > 0:
        for idx in markers:
            if 0 <= int(idx) < vals.size:
                mx = pad_l + (int(idx) / max(1, vals.size - 1)) * plot_w
                vlines += f'<line x1="{mx:.1f}" y1="{pad_t}" x2="{mx:.1f}" y2="{pad_t + plot_h}" stroke="#b84700" stroke-width="1.2" stroke-dasharray="3 2"/>'

    safe_title = html.escape(title)
    safe_unit = html.escape(unit)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{safe_title}">'
        f'<rect width="{width}" height="{height}" rx="2" fill="{_BG}" stroke="{_BORDER}"/>'
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="{_SURFACE}" stroke="{_BORDER}"/>'
        f'<text x="{pad_l}" y="20" font-family="ui-monospace,Consolas,monospace" font-size="11" font-weight="700" fill="{_INK}">{safe_title}</text>'
        + vlines
        + polyline
        + f'<text x="{pad_l}" y="{height - 8}" font-family="ui-monospace,Consolas,monospace" font-size="10" fill="{_MUTED}">min {vmin:.3g}{safe_unit} · max {vmax:.3g}{safe_unit}</text>'
        "</svg>"
    )


def spec_f0_overlay_svg(
    S_db: np.ndarray,
    sr: int,
    n_fft: int,
    *,
    f0_hz: np.ndarray | None = None,
    voiced: np.ndarray | None = None,
    markers: list[int] | np.ndarray | None = None,
    width: int = 820,
    height: int = 240,
    title: str = "Spectrogram + f0 Overlay",
    max_cols: int = 120,
    max_rows: int = 64,
) -> str:
    """Render a spectrogram SVG with an optional overlaid `f0` contour and beat/onset markers."""
    base = specshow_svg(S_db, width=width, height=height, title=title, max_cols=max_cols, max_rows=max_rows)
    if not base.endswith("</svg>"):
        return base
    mat = np.asarray(S_db, dtype=np.float64)
    if mat.ndim != 2 or mat.size == 0:
        return base

    _, n_frames = mat.shape
    pad_l, pad_r, pad_t, pad_b = 46, 20, 32, 26
    plot_w = max(10, width - pad_l - pad_r)
    plot_h = max(10, height - pad_t - pad_b)
    nyq = max(1.0, float(sr) * 0.5)
    overlay: list[str] = []

    if markers is not None and n_frames > 1:
        for idx in markers:
            if 0 <= int(idx) < n_frames:
                mx = pad_l + (int(idx) / (n_frames - 1)) * plot_w
                overlay.append(
                    f'<line x1="{mx:.1f}" y1="{pad_t}" x2="{mx:.1f}" y2="{pad_t + plot_h}" '
                    f'stroke="#ffffff" stroke-opacity="0.7" stroke-width="1.2" stroke-dasharray="3 3"/>'
                )

    if f0_hz is not None:
        f0 = np.asarray(f0_hz, dtype=np.float64).ravel()
        vmask = (
            np.asarray(voiced, dtype=bool).ravel()
            if voiced is not None
            else (np.isfinite(f0) & (f0 > 0.0))
        )
        n = min(f0.size, vmask.size)
        if n > 1:
            # Split into contiguous voiced segments so unvoiced gaps are never bridged
            segments: list[list[str]] = []
            cur: list[str] = []
            for i in range(n):
                if vmask[i] and np.isfinite(f0[i]) and 0.0 < f0[i] <= nyq:
                    x = pad_l + (i / (n - 1)) * plot_w
                    y = pad_t + plot_h - (f0[i] / nyq) * plot_h
                    cur.append(f"{x:.1f},{y:.1f}")
                elif cur:
                    segments.append(cur)
                    cur = []
            if cur:
                segments.append(cur)
            for seg in segments:
                if len(seg) >= 2:
                    pstr = " ".join(seg)
                    overlay.append(f'<polyline fill="none" stroke="#141412" stroke-width="3.6" stroke-linecap="round" points="{pstr}"/>')
                    overlay.append(f'<polyline fill="none" stroke="#f8fafc" stroke-width="1.8" stroke-linecap="round" points="{pstr}"/>')

    return base[:-6] + "".join(overlay) + "</svg>"
