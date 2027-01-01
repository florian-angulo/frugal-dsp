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


def _diverging_ramp(t: float) -> str:
    """Zero-centered CVD-safe diverging ramp in [-1, 1]: deep blue -> paper -> warm rust."""
    t = max(-1.0, min(1.0, float(t)))
    if t < 0.0:
        u = -t
        r = int(252 + u * (0 - 252))
        g = int(251 + u * (68 - 251))
        b = int(247 + u * (136 - 247))
    else:
        u = t
        r = int(252 + u * (184 - 252))
        g = int(251 + u * (71 - 251))
        b = int(247 + u * (0 - 247))
    return f"#{r:02x}{g:02x}{b:02x}"


def hpss_split_svg(
    S_harm_db: np.ndarray,
    S_perc_db: np.ndarray,
    *,
    width: int = 820,
    panel_height: int = 180,
) -> str:
    """Stacked Harmonic vs. Percussive spectrogram comparison SVG."""
    h_svg = specshow_svg(S_harm_db, width=width, height=panel_height, title="HPSS — Harmonic Component (dB)")
    p_svg = specshow_svg(S_perc_db, width=width, height=panel_height, title="HPSS — Percussive Component (dB)")
    gap = 12
    total_h = panel_height * 2 + gap
    # Strip outer <svg ...> and </svg> wrappers to compose cleanly
    inner_h = h_svg[h_svg.find(">") + 1 : -6]
    inner_p = p_svg[p_svg.find(">") + 1 : -6]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {total_h}" '
        f'width="{width}" height="{total_h}" role="img" aria-label="HPSS Harmonic vs Percussive">'
        f"<g>{inner_h}</g>"
        f'<g transform="translate(0,{panel_height + gap})">{inner_p}</g>'
        "</svg>"
    )


def mel_filterbank_svg(
    fb: np.ndarray,
    sr: int,
    n_fft: int,
    *,
    width: int = 820,
    height: int = 190,
    title: str = "Triangular Mel Filterbank",
) -> str:
    """Plot overlapping triangular Mel filter bands `(n_mels, n_bins)` across frequency (Hz)."""
    mat = np.asarray(fb, dtype=np.float64)
    pad_l, pad_r, pad_t, pad_b = 46, 20, 32, 26
    plot_w = max(10, width - pad_l - pad_r)
    plot_h = max(10, height - pad_t - pad_b)
    safe_title = html.escape(title)
    if mat.ndim != 2 or mat.size == 0:
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="{safe_title}"></svg>'

    n_mels, n_bins = mat.shape
    finite = mat[np.isfinite(mat)]
    vmax = float(np.max(finite)) if finite.size else 1.0
    if vmax <= 1e-18:
        vmax = 1.0
    nyq = max(1.0, float(sr) * 0.5)
    palette = ["#004488", "#134e4a", "#b84700", "#4a305c"]

    paths: list[str] = []
    for m in range(n_mels):
        row = mat[m]
        pts: list[str] = []
        for k in range(n_bins):
            v = row[k]
            if not np.isfinite(v):
                continue
            if v > 0.0 or (k > 0 and row[k - 1] > 0.0) or (k + 1 < n_bins and row[k + 1] > 0.0):
                x = pad_l + (k / max(1, n_bins - 1)) * plot_w
                y = pad_t + plot_h - (max(0.0, v) / vmax) * plot_h
                pts.append(f"{x:.1f},{y:.1f}")
        if len(pts) >= 2:
            col = palette[m % len(palette)]
            paths.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.2" stroke-opacity="0.85" points="{" ".join(pts)}"/>')

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{safe_title}">'
        f'<rect width="{width}" height="{height}" rx="2" fill="{_BG}" stroke="{_BORDER}"/>'
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="{_SURFACE}" stroke="{_BORDER}"/>'
        f'<text x="{pad_l}" y="20" font-family="ui-monospace,Consolas,monospace" font-size="11" font-weight="700" fill="{_INK}">{safe_title} ({n_mels} bands)</text>'
        + "".join(paths)
        + f'<text x="{pad_l}" y="{height - 8}" font-family="ui-monospace,Consolas,monospace" font-size="10" fill="{_MUTED}">0 Hz</text>'
        f'<text x="{pad_l + plot_w}" y="{height - 8}" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="10" fill="{_MUTED}">{nyq:.0f} Hz (n_fft={n_fft})</text>'
        "</svg>"
    )


def mfcc_delta_svg(
    mfcc: np.ndarray,
    *,
    delta: np.ndarray | None = None,
    width: int = 820,
    height: int = 200,
    title: str = "MFCC (Zero-Centered Diverging)",
    max_cols: int = 120,
) -> str:
    """Render signed MFCC (and optional delta) with a zero-centered blue/paper/rust diverging ramp."""
    def _panel(mat_in: np.ndarray, panel_title: str) -> str:
        mat = np.asarray(mat_in, dtype=np.float64)
        pad_l, pad_r, pad_t, pad_b = 46, 20, 32, 26
        plot_w = max(10, width - pad_l - pad_r)
        plot_h = max(10, height - pad_t - pad_b)
        st = html.escape(panel_title)
        if mat.ndim != 2 or mat.size == 0:
            return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="{st}"></svg>'
        nr, nc_full = mat.shape
        c_idx = np.linspace(0, nc_full - 1, min(max_cols, nc_full), dtype=int)
        sub = mat[:, c_idx]
        finite = sub[np.isfinite(sub)]
        amax = float(np.max(np.abs(finite))) if finite.size else 1.0
        if amax <= 1e-18:
            amax = 1.0
        nc = sub.shape[1]
        cw = plot_w / nc
        ch = plot_h / nr
        cells: list[str] = []
        for r in range(nr):
            y = pad_t + plot_h - (r + 1) * ch
            for c in range(nc):
                v = sub[r, c]
                t = 0.0 if not np.isfinite(v) else (v / amax)
                cells.append(
                    f'<rect x="{pad_l + c * cw:.1f}" y="{y:.1f}" width="{cw + 0.4:.1f}" height="{ch + 0.4:.1f}" fill="{_diverging_ramp(t)}"/>'
                )
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" role="img" aria-label="{st}">'
            f'<rect width="{width}" height="{height}" rx="2" fill="{_BG}" stroke="{_BORDER}"/>'
            f'<text x="{pad_l}" y="20" font-family="ui-monospace,Consolas,monospace" font-size="11" font-weight="700" fill="{_INK}">{st}</text>'
            + "".join(cells)
            + f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="none" stroke="{_INK}" stroke-width="0.8"/>'
            f'<text x="{pad_l}" y="{height - 8}" font-family="ui-monospace,Consolas,monospace" font-size="10" fill="{_MUTED}">-{amax:.2f} (blue) · 0 · +{amax:.2f} (rust)</text>'
            "</svg>"
        )

    top = _panel(mfcc, title)
    if delta is None:
        return top
    bot = _panel(delta, f"{title} — Temporal Delta")
    gap = 12
    total_h = height * 2 + gap
    in_t = top[top.find(">") + 1 : -6]
    in_b = bot[bot.find(">") + 1 : -6]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {total_h}" '
        f'width="{width}" height="{total_h}" role="img" aria-label="{html.escape(title)}">'
        f"<g>{in_t}</g>"
        f'<g transform="translate(0,{height + gap})">{in_b}</g>'
        "</svg>"
    )


def cqt_pitch_svg(
    C_db: np.ndarray,
    *,
    fmin: float = 32.70319566,
    bins_per_octave: int = 12,
    width: int = 820,
    height: int = 240,
    title: str = "Constant-Q Spectrogram (Log-Frequency)",
) -> str:
    """Render a CQT spectrogram with labeled octave reference grid lines."""
    base = specshow_svg(C_db, width=width, height=height, title=title)
    mat = np.asarray(C_db, dtype=np.float64)
    if mat.ndim != 2 or mat.size == 0 or bins_per_octave <= 0 or not base.endswith("</svg>"):
        return base
    n_bins = mat.shape[0]
    pad_l, pad_r, pad_t, pad_b = 46, 20, 32, 26
    plot_w = max(10, width - pad_l - pad_r)
    plot_h = max(10, height - pad_t - pad_b)
    guides: list[str] = []
    for b in range(0, n_bins, bins_per_octave):
        freq = fmin * (2.0 ** (b / float(bins_per_octave)))
        y = pad_t + plot_h - (b / max(1, n_bins - 1)) * plot_h
        guides.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + plot_w}" y2="{y:.1f}" '
            f'stroke="#ffffff" stroke-opacity="0.45" stroke-width="0.9" stroke-dasharray="3 3"/>'
        )
        guides.append(
            f'<text x="{pad_l - 4}" y="{y + 3:.1f}" text-anchor="end" '
            f'font-family="ui-monospace,Consolas,monospace" font-size="9" fill="{_MUTED}">{freq:.0f}Hz</text>'
        )
    return base[:-6] + "".join(guides) + "</svg>"


def onset_beat_svg(
    onset_env: np.ndarray,
    *,
    onsets: list[int] | np.ndarray | None = None,
    beats: list[int] | np.ndarray | None = None,
    bpm: float | None = None,
    width: int = 820,
    height: int = 175,
    title: str = "Onset Strength & Beat Grid",
) -> str:
    """Render onset-strength envelope with distinct onset pins (rust) and beat grid (blue)."""
    label = f"{title} ({bpm:.1f} BPM)" if bpm is not None and np.isfinite(bpm) else title
    base = curve_svg(onset_env, markers=onsets, width=width, height=height, title=label)
    if beats is None or not base.endswith("</svg>"):
        return base
    n = np.asarray(onset_env).size
    if n < 2:
        return base
    pad_l, pad_r, pad_t, pad_b = 46, 20, 32, 26
    plot_w = max(10, width - pad_l - pad_r)
    plot_h = max(10, height - pad_t - pad_b)
    blines: list[str] = []
    for idx in beats:
        if 0 <= int(idx) < n:
            mx = pad_l + (int(idx) / (n - 1)) * plot_w
            blines.append(
                f'<line x1="{mx:.1f}" y1="{pad_t}" x2="{mx:.1f}" y2="{pad_t + plot_h}" '
                f'stroke="#004488" stroke-width="1.6" stroke-opacity="0.85"/>'
            )
    return base[:-6] + "".join(blines) + "</svg>"


def spectral_descriptors_panel_svg(
    centroid: np.ndarray,
    *,
    bandwidth: np.ndarray | None = None,
    rolloff: np.ndarray | None = None,
    flatness: np.ndarray | None = None,
    rms: np.ndarray | None = None,
    width: int = 820,
    panel_height: int = 135,
) -> str:
    """Synchronized multi-track editorial SVG stacking centroid, bandwidth, roll-off, flatness, and RMS."""
    tracks: list[tuple[str, np.ndarray, str]] = [("Spectral Centroid", centroid, " Hz")]
    if bandwidth is not None:
        tracks.append(("Spectral Bandwidth", bandwidth, " Hz"))
    if rolloff is not None:
        tracks.append(("Spectral Roll-Off", rolloff, " Hz"))
    if flatness is not None:
        tracks.append(("Spectral Flatness", flatness, ""))
    if rms is not None:
        tracks.append(("RMS Energy", rms, ""))

    gap = 10
    total_h = len(tracks) * panel_height + max(0, len(tracks) - 1) * gap
    groups: list[str] = []
    for idx, (tname, arr, unit) in enumerate(tracks):
        sub = curve_svg(arr, width=width, height=panel_height, title=tname, unit=unit)
        inner = sub[sub.find(">") + 1 : -6]
        groups.append(f'<g transform="translate(0,{idx * (panel_height + gap)})">{inner}</g>')
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {total_h}" '
        f'width="{width}" height="{total_h}" role="img" aria-label="Spectral Descriptors Panel">'
        + "".join(groups)
        + "</svg>"
    )


def trim_bounds_svg(
    y: np.ndarray,
    sr: int,
    start_idx: int,
    end_idx: int,
    *,
    width: int = 820,
    height: int = 180,
    title: str = "Trim Silence Bounds",
) -> str:
    """Render waveform with shaded trimmed silence regions and start/end boundary markers."""
    base = waveshow_svg(y, sr, width=width, height=height, title=title)
    n = np.asarray(y).size
    if n < 2 or not base.endswith("</svg>"):
        return base
    pad_l, pad_r, pad_t, pad_b = 46, 20, 32, 28
    plot_w = max(10, width - pad_l - pad_r)
    plot_h = max(10, height - pad_t - pad_b)
    x_s = pad_l + (max(0, min(n, start_idx)) / (n - 1)) * plot_w
    x_e = pad_l + (max(0, min(n, end_idx)) / (n - 1)) * plot_w
    shades = (
        f'<rect x="{pad_l:.1f}" y="{pad_t}" width="{max(0.0, x_s - pad_l):.1f}" height="{plot_h}" fill="#141412" fill-opacity="0.12"/>'
        f'<rect x="{x_e:.1f}" y="{pad_t}" width="{max(0.0, pad_l + plot_w - x_e):.1f}" height="{plot_h}" fill="#141412" fill-opacity="0.12"/>'
        f'<line x1="{x_s:.1f}" y1="{pad_t}" x2="{x_s:.1f}" y2="{pad_t + plot_h}" stroke="#b84700" stroke-width="1.8"/>'
        f'<line x1="{x_e:.1f}" y1="{pad_t}" x2="{x_e:.1f}" y2="{pad_t + plot_h}" stroke="#b84700" stroke-width="1.8"/>'
    )
    return base[:-6] + shades + "</svg>"
