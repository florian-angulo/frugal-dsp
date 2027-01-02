# SPDX-License-Identifier: AGPL-3.0-or-later
"""Optional, zero-matplotlib, publication-grade editorial SVG visualization suite for `frugal-dsp`.

Combines lossless inline PNG heatmaps (pure Python `zlib` + `struct`, zero PIL/matplotlib)
with razor-sharp vector SVG axes, log-frequency ticks, colorbars, and overlays following
Wilke (Fundamentals of Data Visualization) and Rougier (Scientific Visualization).
"""
from __future__ import annotations

import base64
import html
import struct
import zlib

import numpy as np

# Editorial paper/ink palette (WCAG 2.2 AA/AAA)
_BG = "#faf8f4"
_SURFACE = "#ffffff"
_INK = "#171717"
_MUTED = "#57534e"
_GRID = "#e7e5e4"
_SPINE = "#44403c"
_ACCENT = "#0f766e"
_RUST = "#c2410c"
_BLUE = "#1d4ed8"

# Perceptually uniform Inferno-inspired 8-stop LUT (256 x 3 uint8)
_INFERNO_STOPS = np.array(
    [
        [0.00, 11, 9, 20],
        [0.14, 38, 17, 74],
        [0.30, 90, 24, 110],
        [0.46, 147, 38, 103],
        [0.62, 201, 67, 72],
        [0.78, 238, 121, 38],
        [0.91, 250, 187, 57],
        [1.00, 252, 246, 186],
    ],
    dtype=np.float64,
)

# Zero-centered diverging LUT (deep navy -> warm ivory -> burnt rust)
_DIVERGING_STOPS = np.array(
    [
        [0.00, 15, 58, 117],
        [0.25, 76, 134, 189],
        [0.50, 250, 248, 244],
        [0.75, 224, 122, 72],
        [1.00, 154, 38, 18],
    ],
    dtype=np.float64,
)


def _build_lut(stops: np.ndarray) -> np.ndarray:
    x = np.linspace(0.0, 1.0, 256)
    r = np.interp(x, stops[:, 0], stops[:, 1])
    g = np.interp(x, stops[:, 0], stops[:, 2])
    b = np.interp(x, stops[:, 0], stops[:, 3])
    return np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)


_LUT_INFERNO = _build_lut(_INFERNO_STOPS)
_LUT_DIVERGING = _build_lut(_DIVERGING_STOPS)

# Signature frugal-dsp "Mineral Ink on Warm Paper" LUT (silence = paper #f8f6f1, peaks = deep teal -> midnight -> copper)
_MINERAL_STOPS = np.array(
    [
        [0.00, 248, 246, 241],  # archival warm paper (silence disappears!)
        [0.18, 228, 236, 233],  # soft mineral mist
        [0.36, 153, 209, 201],  # seafoam sage
        [0.54, 45, 148, 138],   # deep frugal teal
        [0.72, 17, 78, 99],     # abyssal cyan-slate
        [0.88, 15, 29, 54],     # midnight ink
        [1.00, 194, 65, 12],    # burnished copper crest
    ],
    dtype=np.float64,
)
_LUT_MINERAL = _build_lut(_MINERAL_STOPS)

# Theme 4 (DEFAULT): Phosphor Studio Analyzer (matte obsidian -> mint phosphor -> coral f0)
_PHOSPHOR_STOPS = np.array(
    [
        [0.00, 11, 14, 17],
        [0.25, 8, 42, 36],
        [0.52, 16, 130, 98],
        [0.78, 52, 211, 153],
        [0.93, 167, 243, 208],
        [1.00, 236, 253, 245],
    ],
    dtype=np.float64,
)
_LUT_PHOSPHOR = _build_lut(_PHOSPHOR_STOPS)

# Theme 2: Cyanotype Blueprint (Prussian blue -> ice cyan -> white, amber f0)
_CYANOTYPE_STOPS = np.array(
    [
        [0.00, 11, 37, 69],
        [0.35, 20, 66, 114],
        [0.68, 56, 152, 216],
        [0.90, 186, 230, 253],
        [1.00, 255, 255, 255],
    ],
    dtype=np.float64,
)
_LUT_CYANOTYPE = _build_lut(_CYANOTYPE_STOPS)

THEMES: dict[str, dict[str, object]] = {
    "phosphor": {
        "lut": _LUT_PHOSPHOR,
        "paper": "#0b0e11",
        "surface": "#11161b",
        "ink": "#ecfdf5",
        "muted": "#6ee7b7",
        "accent": "#34d399",
        "f0": "#fb7185",
        "halo": "#0b0e11",
        "hair": "#1f2933",
        "label": "phosphor studio analyzer · mint spectrum · coral f0",
    },
    "mineral": {
        "lut": _LUT_MINERAL,
        "paper": "#f8f6f1",
        "surface": "#ffffff",
        "ink": "#14191f",
        "muted": "#57534e",
        "accent": "#0f766e",
        "f0": "#ea580c",
        "halo": "#f8f6f1",
        "hair": "#d6d3cb",
        "label": "mineral-ink on archival paper · teal spectrum · copper f0",
    },
    "cyanotype": {
        "lut": _LUT_CYANOTYPE,
        "paper": "#0b2545",
        "surface": "#10315a",
        "ink": "#f0f9ff",
        "muted": "#93c5fd",
        "accent": "#38bdf8",
        "f0": "#fbbf24",
        "halo": "#0b2545",
        "hair": "#1e3a5f",
        "label": "cyanotype blueprint · prussian blue · amber f0",
    },
    "amber_crt": {
        "lut": _build_lut(np.array([[0.0, 18, 14, 10], [0.3, 74, 38, 10], [0.65, 217, 119, 6], [0.9, 253, 211, 77], [1.0, 255, 251, 235]], dtype=float)),
        "paper": "#120e0a",
        "surface": "#1c150f",
        "ink": "#fef3c7",
        "muted": "#fbbf24",
        "accent": "#f59e0b",
        "f0": "#38bdf8",
        "halo": "#120e0a",
        "hair": "#36271a",
        "label": "vintage amber CRT · analog tape console · cyan f0",
    },
    "botanical": {
        "lut": _build_lut(np.array([[0.0, 244, 245, 239], [0.3, 187, 214, 184], [0.6, 56, 128, 79], [0.85, 20, 83, 45], [1.0, 180, 83, 9]], dtype=float)),
        "paper": "#f4f5ef",
        "surface": "#fbfcf8",
        "ink": "#14261a",
        "muted": "#4b6352",
        "accent": "#15803d",
        "f0": "#be123c",
        "halo": "#f4f5ef",
        "hair": "#cfd9cc",
        "label": "botanical field plate · bioacoustics · crimson f0",
    },
    "noir_silver": {
        "lut": _build_lut(np.array([[0.0, 255, 255, 255], [0.35, 196, 196, 200], [0.7, 74, 74, 80], [1.0, 9, 9, 11]], dtype=float)),
        "paper": "#ffffff",
        "surface": "#fafafa",
        "ink": "#09090b",
        "muted": "#52525b",
        "accent": "#18181b",
        "f0": "#dc2626",
        "halo": "#ffffff",
        "hair": "#d4d4d8",
        "label": "silver gelatin monochrome · print-safe B&W · vermilion f0",
    },
    "infrared": {
        "lut": _build_lut(np.array([[0.0, 9, 11, 26], [0.28, 49, 27, 146], [0.58, 194, 24, 91], [0.85, 255, 111, 0], [1.0, 255, 249, 196]], dtype=float)),
        "paper": "#090b1a",
        "surface": "#12162e",
        "ink": "#f8fafc",
        "muted": "#c4b5fd",
        "accent": "#f43f5e",
        "f0": "#a3e635",
        "halo": "#090b1a",
        "hair": "#272b4a",
        "label": "infrared thermal telemetry · FLIR palette · lime f0",
    },
    "terracotta": {
        "lut": _build_lut(np.array([[0.0, 247, 241, 232], [0.32, 232, 196, 168], [0.65, 194, 92, 48], [0.88, 124, 45, 18], [1.0, 41, 21, 14]], dtype=float)),
        "paper": "#f7f1e8",
        "surface": "#fcf9f4",
        "ink": "#29150e",
        "muted": "#7c5a4a",
        "accent": "#9a3412",
        "f0": "#1d4ed8",
        "halo": "#f7f1e8",
        "hair": "#decbb8",
        "label": "terracotta clay · architectural earth · cobalt f0",
    },
    "batlow": {
        "lut": _build_lut(np.array([[0.0, 1, 25, 89], [0.25, 28, 90, 98], [0.50, 104, 123, 62], [0.78, 210, 147, 67], [1.0, 250, 204, 250]], dtype=float)),
        "paper": "#011959",
        "surface": "#08246b",
        "ink": "#f8fafc",
        "muted": "#93c5fd",
        "accent": "#d29343",
        "f0": "#faccfa",
        "halo": "#011959",
        "hair": "#1b3a7a",
        "label": "Crameri batlow · CVD-safe scientific gold standard",
    },
    "ukiyoe": {
        "lut": _build_lut(np.array([[0.0, 237, 228, 205], [0.28, 160, 216, 239], [0.58, 30, 80, 162], [0.84, 15, 35, 80], [1.0, 143, 46, 20]], dtype=float)),
        "paper": "#ede4cd",
        "surface": "#f7f1e1",
        "ink": "#0f2350",
        "muted": "#5c5346",
        "accent": "#1e50a2",
        "f0": "#8f2e14",
        "halo": "#ede4cd",
        "hair": "#d1c4a8",
        "label": "Ukiyo-e Edo woodblock · Hokusai indigo & persimmon",
    },
    "bauhaus": {
        "lut": _build_lut(np.array([[0.0, 244, 241, 234], [0.35, 130, 165, 201], [0.68, 0, 69, 134], [0.90, 17, 17, 17], [1.0, 244, 195, 0]], dtype=float)),
        "paper": "#f4f1ea",
        "surface": "#ffffff",
        "ink": "#111111",
        "muted": "#525252",
        "accent": "#004586",
        "f0": "#e52421",
        "halo": "#f4f1ea",
        "hair": "#d4d0c7",
        "label": "Bauhaus 1920s · primary red, blue, yellow on canvas",
    },
    "gruvbox": {
        "lut": _build_lut(np.array([[0.0, 29, 32, 33], [0.30, 69, 133, 136], [0.58, 152, 151, 26], [0.82, 215, 153, 33], [1.0, 235, 219, 178]], dtype=float)),
        "paper": "#1d2021",
        "surface": "#282828",
        "ink": "#ebdbb2",
        "muted": "#a89984",
        "accent": "#d79921",
        "f0": "#d65d0e",
        "halo": "#1d2021",
        "hair": "#3c3836",
        "label": "Gruvbox dark hard · retro-groove earthy spectrum",
    },
    "nord": {
        "lut": _build_lut(np.array([[0.0, 46, 52, 64], [0.30, 67, 76, 94], [0.58, 94, 129, 172], [0.82, 136, 192, 208], [1.0, 236, 239, 244]], dtype=float)),
        "paper": "#2e3440",
        "surface": "#3b4252",
        "ink": "#eceff4",
        "muted": "#d8dee9",
        "accent": "#88c0d0",
        "f0": "#bf616a",
        "halo": "#2e3440",
        "hair": "#4c566a",
        "label": "Nord arctic frost · polar night & aurora red f0",
    },
    "rose_pine": {
        "lut": _build_lut(np.array([[0.0, 25, 23, 36], [0.28, 49, 116, 143], [0.55, 156, 207, 216], [0.80, 196, 167, 231], [1.0, 246, 193, 119]], dtype=float)),
        "paper": "#191724",
        "surface": "#1f1d2e",
        "ink": "#e0def4",
        "muted": "#908caa",
        "accent": "#9ccfd8",
        "f0": "#eb6f92",
        "halo": "#191724",
        "hair": "#26233a",
        "label": "Rosé Pine · twilight pine, foam, iris & love f0",
    },
    "catppuccin": {
        "lut": _build_lut(np.array([[0.0, 30, 30, 46], [0.28, 69, 71, 90], [0.55, 137, 180, 250], [0.80, 203, 166, 247], [1.0, 245, 224, 220]], dtype=float)),
        "paper": "#1e1e2e",
        "surface": "#313244",
        "ink": "#cdd6f4",
        "muted": "#a6adc8",
        "accent": "#94e2d5",
        "f0": "#f38ba8",
        "halo": "#1e1e2e",
        "hair": "#45475a",
        "label": "Catppuccin Mocha · soothing pastel high-contrast",
    },
}


def _encode_png_b64(rgb: np.ndarray) -> str:
    """Encode an `(H, W, 3)` uint8 RGB array as a base64 PNG using only stdlib `zlib`."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw, 6)) + _chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def _resample_log_y(mat: np.ndarray, sr: int, fmin: float, fmax: float, out_h: int) -> np.ndarray:
    """Resample linear-bin spectrogram `(n_bins, n_frames)` onto a smooth log-frequency grid."""
    n_bins, n_frames = mat.shape
    if n_bins < 2:
        return mat
    nyq = max(1.0, sr * 0.5)
    f_lo = max(20.0, min(fmin, nyq * 0.5))
    f_hi = min(nyq, max(fmax, f_lo * 2.0))
    freqs_src = np.linspace(0.0, nyq, n_bins)
    freqs_dst = np.geomspace(f_lo, f_hi, out_h)
    idx_f = np.interp(freqs_dst, freqs_src, np.arange(n_bins, dtype=np.float64))
    i0 = np.clip(np.floor(idx_f).astype(int), 0, n_bins - 1)
    i1 = np.clip(i0 + 1, 0, n_bins - 1)
    alpha = (idx_f - i0)[:, None]
    return (1.0 - alpha) * mat[i0] + alpha * mat[i1]


def _colorbar_svg(x: float, y: float, w: float, h: float, vmin: float, vmax: float, lut: np.ndarray, unit: str = " dB") -> str:
    """Render a crisp vertical colorbar with inline 1×256 PNG gradient and tick labels."""
    strip = lut[::-1, None, :]  # (256, 1, 3) top=max, bottom=min
    b64 = _encode_png_b64(strip)
    mid = 0.5 * (vmin + vmax)
    return (
        f'<image x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" preserveAspectRatio="none" '
        f'href="data:image/png;base64,{b64}"/>'
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="none" stroke="{_SPINE}" stroke-width="0.7"/>'
        f'<text x="{x + w + 5:.1f}" y="{y + 8:.1f}" font-family="ui-monospace,Consolas,monospace" font-size="9.5" fill="{_MUTED}">{vmax:.0f}{unit}</text>'
        f'<text x="{x + w + 5:.1f}" y="{y + h * 0.5 + 3:.1f}" font-family="ui-monospace,Consolas,monospace" font-size="9.5" fill="{_MUTED}">{mid:.0f}{unit}</text>'
        f'<text x="{x + w + 5:.1f}" y="{y + h:.1f}" font-family="ui-monospace,Consolas,monospace" font-size="9.5" fill="{_MUTED}">{vmin:.0f}{unit}</text>'
    )


def waveshow_svg(
    y: np.ndarray,
    sr: int,
    *,
    width: int = 860,
    height: int = 190,
    title: str = "Waveform Envelope",
) -> str:
    """Render a crisp, high-resolution filled min/max waveform envelope SVG."""
    sig = np.asarray(y, dtype=np.float64).ravel()
    pad_l, pad_r, pad_t, pad_b = 54, 24, 38, 34
    plot_w = max(10, width - pad_l - pad_r)
    plot_h = max(10, height - pad_t - pad_b)
    mid_y = pad_t + plot_h * 0.5
    finite = sig[np.isfinite(sig)]
    peak = float(np.max(np.abs(finite))) if finite.size else 1.0
    if peak <= 1e-18:
        peak = 1.0

    poly_svg = ""
    if sig.size > 1:
        n_cols = min(plot_w, sig.size)
        edges = np.linspace(0, sig.size, n_cols + 1, dtype=int)
        top_pts: list[str] = []
        bot_pts: list[str] = []
        for i in range(n_cols):
            seg = sig[edges[i] : max(edges[i] + 1, edges[i + 1])]
            fseg = seg[np.isfinite(seg)]
            lo = float(np.min(fseg)) / peak if fseg.size else 0.0
            hi = float(np.max(fseg)) / peak if fseg.size else 0.0
            x = pad_l + (i / max(1, n_cols - 1)) * plot_w
            top_pts.append(f"{x:.1f},{mid_y - hi * (plot_h * 0.44):.1f}")
            bot_pts.append(f"{x:.1f},{mid_y - lo * (plot_h * 0.44):.1f}")
        pts = " ".join(top_pts + bot_pts[::-1])
        poly_svg = f'<polygon points="{pts}" fill="{_ACCENT}" fill-opacity="0.72" stroke="{_ACCENT}" stroke-width="0.8"/>'

    dur = (sig.size / float(sr)) if sr > 0 else 0.0
    ticks = ""
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        tx = pad_l + frac * plot_w
        ticks += (
            f'<line x1="{tx:.1f}" y1="{pad_t + plot_h}" x2="{tx:.1f}" y2="{pad_t + plot_h + 4}" stroke="{_SPINE}" stroke-width="0.8"/>'
            f'<text x="{tx:.1f}" y="{pad_t + plot_h + 16}" text-anchor="middle" font-family="ui-monospace,Consolas,monospace" font-size="9.5" fill="{_MUTED}">{dur * frac:.2f}s</text>'
        )
    safe_title = html.escape(title)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{safe_title}"><title>{safe_title}</title>'
        f'<rect width="{width}" height="{height}" fill="{_BG}"/>'
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="{_SURFACE}"/>'
        f'<line x1="{pad_l}" y1="{mid_y:.1f}" x2="{pad_l + plot_w}" y2="{mid_y:.1f}" stroke="{_GRID}" stroke-width="1"/>'
        f'<text x="{pad_l}" y="22" font-family="Georgia,Palatino,serif" font-size="14" font-weight="700" fill="{_INK}">{safe_title}</text>'
        f'<text x="{pad_l + plot_w}" y="22" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="9.5" fill="{_MUTED}">{sr} Hz · peak {peak:.2f}</text>'
        + poly_svg
        + f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="{_SPINE}" stroke-width="0.9"/>'
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" stroke="{_SPINE}" stroke-width="0.9"/>'
        f'<text x="{pad_l - 6}" y="{pad_t + 8}" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="9" fill="{_MUTED}">+1</text>'
        f'<text x="{pad_l - 6}" y="{mid_y + 3:.1f}" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="9" fill="{_MUTED}">0</text>'
        f'<text x="{pad_l - 6}" y="{pad_t + plot_h}" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="9" fill="{_MUTED}">-1</text>'
        + ticks
        + "</svg>"
    )


def specshow_svg(
    S_db: np.ndarray,
    *,
    sr: int = 16000,
    hop_length: int = 256,
    log_freq: bool = True,
    show_y_ticks: bool = True,
    fmin: float = 55.0,
    fmax: float | None = None,
    width: int = 860,
    height: int = 270,
    title: str = "Spectrogram (dB)",
) -> str:
    """Render a silky-smooth lossless-PNG Inferno spectrogram inside a crisp vector SVG frame."""
    mat = np.asarray(S_db, dtype=np.float64)
    safe_title = html.escape(title)
    if mat.ndim != 2 or mat.size == 0:
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="{safe_title}"><title>{safe_title}</title></svg>'

    nyq = max(1.0, sr * 0.5)
    f_hi = min(nyq, fmax) if fmax is not None else nyq
    f_lo = max(20.0, min(fmin, f_hi * 0.5))

    pad_l, pad_r, pad_t, pad_b = 58, 66, 38, 34
    plot_w = max(10, width - pad_l - pad_r)
    plot_h = max(10, height - pad_t - pad_b)

    img_mat = _resample_log_y(mat, sr, f_lo, f_hi, out_h=min(220, max(64, plot_h))) if log_freq else mat
    finite = img_mat[np.isfinite(img_mat)]
    vmin = float(np.percentile(finite, 2)) if finite.size else -80.0
    vmax = float(np.max(finite)) if finite.size else 0.0
    if vmax - vmin < 1e-6:
        vmax = vmin + 1.0

    norm = np.clip((np.nan_to_num(img_mat, nan=vmin) - vmin) / (vmax - vmin), 0.0, 1.0)
    idx = (norm * 255.0).astype(np.uint8)
    rgb = _LUT_INFERNO[idx[::-1]]  # flip vertically so low freq is at bottom
    b64 = _encode_png_b64(rgb)

    # Frequency ticks
    y_ticks = ""
    if show_y_ticks and log_freq:
        cand = [60, 125, 250, 500, 1000, 2000, 4000, 8000]
        log_lo, log_hi = np.log2(f_lo), np.log2(f_hi)
        for fq in cand:
            if f_lo <= fq <= f_hi:
                frac = (np.log2(fq) - log_lo) / max(1e-9, log_hi - log_lo)
                yy = pad_t + plot_h * (1.0 - frac)
                lbl = f"{fq // 1000}k" if fq >= 1000 else f"{fq}"
                y_ticks += (
                    f'<line x1="{pad_l - 4}" y1="{yy:.1f}" x2="{pad_l}" y2="{yy:.1f}" stroke="{_SPINE}" stroke-width="0.8"/>'
                    f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l + plot_w}" y2="{yy:.1f}" stroke="#ffffff" stroke-opacity="0.14" stroke-width="0.7" stroke-dasharray="2 3"/>'
                    f'<text x="{pad_l - 7}" y="{yy + 3:.1f}" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="9.5" fill="{_MUTED}">{lbl} Hz</text>'
                )
    elif show_y_ticks:
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            yy = pad_t + plot_h * (1.0 - frac)
            fq = nyq * frac
            lbl = f"{fq / 1000:.1f}k" if fq >= 1000 else f"{fq:.0f}"
            y_ticks += (
                f'<line x1="{pad_l - 4}" y1="{yy:.1f}" x2="{pad_l}" y2="{yy:.1f}" stroke="{_SPINE}" stroke-width="0.8"/>'
                f'<text x="{pad_l - 7}" y="{yy + 3:.1f}" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="9.5" fill="{_MUTED}">{lbl} Hz</text>'
            )

    # Time ticks
    dur = (mat.shape[1] * hop_length / float(sr)) if sr > 0 else float(mat.shape[1])
    x_ticks = ""
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        xx = pad_l + frac * plot_w
        x_ticks += (
            f'<line x1="{xx:.1f}" y1="{pad_t + plot_h}" x2="{xx:.1f}" y2="{pad_t + plot_h + 4}" stroke="{_SPINE}" stroke-width="0.8"/>'
            f'<text x="{xx:.1f}" y="{pad_t + plot_h + 16}" text-anchor="middle" font-family="ui-monospace,Consolas,monospace" font-size="9.5" fill="{_MUTED}">{dur * frac:.2f}s</text>'
        )

    cbar = _colorbar_svg(pad_l + plot_w + 10, pad_t, 12, plot_h, vmin, vmax, _LUT_INFERNO, " dB")
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{safe_title}"><title>{safe_title}</title>'
        f'<rect width="{width}" height="{height}" fill="{_BG}"/>'
        f'<text x="{pad_l}" y="23" font-family="Georgia,Palatino,serif" font-size="14" font-weight="700" fill="{_INK}">{safe_title}</text>'
        f'<image x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" preserveAspectRatio="none" href="data:image/png;base64,{b64}"/>'
        + y_ticks
        + x_ticks
        + f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="none" stroke="{_SPINE}" stroke-width="0.9"/>'
        + cbar
        + "</svg>"
    )


def hpcp_polar_svg(
    hpcp: np.ndarray,
    *,
    size: int = 380,
    title: str = "Continuous S¹ HPCP (5-cent)",
) -> str:
    """Render a continuous S¹ pitch-class profile with subtle radial grid and 12-pitch compass labels."""
    vals = np.asarray(hpcp, dtype=np.float64).ravel()
    cx = size * 0.5
    cy = size * 0.54
    r_max = size * 0.33
    finite = vals[np.isfinite(vals)]
    peak = float(np.max(finite)) if finite.size else 1.0
    if peak <= 1e-18:
        peak = 1.0

    pts: list[str] = []
    n = vals.size
    for i in range(n):
        ang = (2.0 * np.pi * i / n) - np.pi * 0.5
        v = float(vals[i]) if np.isfinite(vals[i]) else 0.0
        rad = (max(0.0, v) / peak) * r_max
        pts.append(f"{cx + rad * np.cos(ang):.1f},{cy + rad * np.sin(ang):.1f}")

    labels = ["A", "A♯", "B", "C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯"]
    spokes = ""
    for k, lbl in enumerate(labels):
        ang = (2.0 * np.pi * k / 12.0) - np.pi * 0.5
        x2 = cx + r_max * np.cos(ang)
        y2 = cy + r_max * np.sin(ang)
        lx = cx + (r_max + 15) * np.cos(ang)
        ly = cy + (r_max + 15) * np.sin(ang) + 3.5
        spokes += (
            f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{_GRID}" stroke-width="0.8"/>'
            f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="middle" font-family="ui-monospace,Consolas,monospace" font-size="9.5" fill="{_MUTED}">{lbl}</text>'
        )

    safe_title = html.escape(title)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" width="{size}" height="{size}" role="img" aria-label="{safe_title}"><title>{safe_title}</title>'
        f'<rect width="{size}" height="{size}" fill="{_BG}"/>'
        f'<text x="{cx:.1f}" y="22" text-anchor="middle" font-family="Georgia,Palatino,serif" font-size="13.5" font-weight="700" fill="{_INK}">{safe_title}</text>'
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_max:.1f}" fill="{_SURFACE}" stroke="{_SPINE}" stroke-width="1"/>'
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_max * 0.66:.1f}" fill="none" stroke="{_GRID}" stroke-dasharray="2 3"/>'
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_max * 0.33:.1f}" fill="none" stroke="{_GRID}" stroke-dasharray="2 3"/>'
        + spokes
        + f'<polygon points="{" ".join(pts)}" fill="{_ACCENT}" fill-opacity="0.28" stroke="{_ACCENT}" stroke-width="2" stroke-linejoin="round"/>'
        "</svg>"
    )


def curve_svg(
    values: np.ndarray,
    *,
    markers: list[int] | np.ndarray | None = None,
    width: int = 860,
    height: int = 165,
    title: str = "Time-Series Contour",
    unit: str = "",
) -> str:
    """Render any 1D contour (`f0`, `rms`, `zcr`, `spectral_*`, `onset_strength`) with optional event markers."""
    vals = np.asarray(values, dtype=np.float64).ravel()
    pad_l, pad_r, pad_t, pad_b = 58, 24, 34, 28
    plot_w = max(10, width - pad_l - pad_r)
    plot_h = max(10, height - pad_t - pad_b)
    finite = vals[np.isfinite(vals)]
    vmin = float(np.min(finite)) if finite.size else 0.0
    vmax = float(np.max(finite)) if finite.size else 1.0
    span = max(1e-12, vmax - vmin)

    # Split into contiguous finite segments
    segments: list[list[str]] = []
    cur: list[str] = []
    for i, v in enumerate(vals):
        if np.isfinite(v):
            x = pad_l + (i / max(1, vals.size - 1)) * plot_w
            y = pad_t + plot_h - ((float(v) - vmin) / span) * plot_h
            cur.append(f"{x:.1f},{y:.1f}")
        elif cur:
            segments.append(cur)
            cur = []
    if cur:
        segments.append(cur)

    polylines = "".join(
        f'<polyline fill="none" stroke="{_ACCENT}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" points="{" ".join(seg)}"/>'
        for seg in segments
        if len(seg) >= 2
    )

    vlines = ""
    if markers is not None and vals.size > 1:
        for idx in markers:
            if 0 <= int(idx) < vals.size:
                mx = pad_l + (int(idx) / (vals.size - 1)) * plot_w
                vlines += f'<line x1="{mx:.1f}" y1="{pad_t}" x2="{mx:.1f}" y2="{pad_t + plot_h}" stroke="{_RUST}" stroke-width="1.3" stroke-dasharray="3 2"/>'

    safe_title = html.escape(title)
    safe_unit = html.escape(unit)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{safe_title}"><title>{safe_title}</title>'
        f'<rect width="{width}" height="{height}" fill="{_BG}"/>'
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="{_SURFACE}"/>'
        f'<line x1="{pad_l}" y1="{pad_t + plot_h * 0.5:.1f}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h * 0.5:.1f}" stroke="{_GRID}" stroke-dasharray="2 3"/>'
        f'<text x="{pad_l}" y="21" font-family="Georgia,Palatino,serif" font-size="13.5" font-weight="700" fill="{_INK}">{safe_title}</text>'
        + vlines
        + polylines
        + f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="{_SPINE}" stroke-width="0.9"/>'
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" stroke="{_SPINE}" stroke-width="0.9"/>'
        f'<text x="{pad_l - 6}" y="{pad_t + 8}" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="9" fill="{_MUTED}">{vmax:.3g}{safe_unit}</text>'
        f'<text x="{pad_l - 6}" y="{pad_t + plot_h}" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="9" fill="{_MUTED}">{vmin:.3g}{safe_unit}</text>'
        "</svg>"
    )


def spec_f0_overlay_svg(
    S_db: np.ndarray,
    sr: int,
    n_fft: int,
    *,
    hop_length: int = 256,
    f0_hz: np.ndarray | None = None,
    voiced: np.ndarray | None = None,
    markers: list[int] | np.ndarray | None = None,
    fmin: float = 55.0,
    fmax: float | None = None,
    width: int = 860,
    height: int = 280,
    title: str = "Log-Frequency Spectrogram with f0 Contour & Beats",
) -> str:
    """Render a silky log-frequency Inferno spectrogram with segmented `f0` contour and beat markers."""
    nyq = max(1.0, sr * 0.5)
    f_hi = min(nyq, fmax) if fmax is not None else nyq
    f_lo = max(20.0, min(fmin, f_hi * 0.5))
    base = specshow_svg(S_db, sr=sr, hop_length=hop_length, log_freq=True, fmin=f_lo, fmax=f_hi, width=width, height=height, title=title)
    mat = np.asarray(S_db, dtype=np.float64)
    if mat.ndim != 2 or mat.size == 0 or not base.endswith("</svg>"):
        return base

    _, n_frames = mat.shape
    pad_l, pad_r, pad_t, pad_b = 58, 66, 38, 34
    plot_w = max(10, width - pad_l - pad_r)
    plot_h = max(10, height - pad_t - pad_b)
    log_lo, log_hi = np.log2(f_lo), np.log2(f_hi)
    overlay: list[str] = []

    if markers is not None and n_frames > 1:
        for idx in markers:
            if 0 <= int(idx) < n_frames:
                mx = pad_l + (int(idx) / (n_frames - 1)) * plot_w
                overlay.append(
                    f'<line x1="{mx:.1f}" y1="{pad_t}" x2="{mx:.1f}" y2="{pad_t + plot_h}" '
                    f'stroke="#ffffff" stroke-opacity="0.55" stroke-width="1.1" stroke-dasharray="4 3"/>'
                )

    if f0_hz is not None:
        f0 = np.asarray(f0_hz, dtype=np.float64).ravel()
        vmask = np.asarray(voiced, dtype=bool).ravel() if voiced is not None else (np.isfinite(f0) & (f0 > 0.0))
        n = min(f0.size, vmask.size)
        if n > 1:
            segments: list[list[str]] = []
            cur: list[str] = []
            for i in range(n):
                if vmask[i] and np.isfinite(f0[i]) and f_lo <= f0[i] <= f_hi:
                    x = pad_l + (i / (n - 1)) * plot_w
                    frac = (np.log2(f0[i]) - log_lo) / max(1e-9, log_hi - log_lo)
                    y = pad_t + plot_h * (1.0 - frac)
                    cur.append(f"{x:.1f},{y:.1f}")
                elif cur:
                    segments.append(cur)
                    cur = []
            if cur:
                segments.append(cur)
            for seg in segments:
                if len(seg) >= 2:
                    pstr = " ".join(seg)
                    overlay.append(f'<polyline fill="none" stroke="#0b0914" stroke-width="4.2" stroke-linecap="round" stroke-linejoin="round" points="{pstr}"/>')
                    overlay.append(f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" points="{pstr}"/>')

    return base[:-6] + "".join(overlay) + "</svg>"


def hpss_split_svg(
    S_harm_db: np.ndarray,
    S_perc_db: np.ndarray,
    *,
    sr: int = 16000,
    hop_length: int = 256,
    width: int = 860,
    panel_height: int = 210,
) -> str:
    """Stacked Harmonic vs. Percussive log-frequency spectrograms."""
    h_svg = specshow_svg(S_harm_db, sr=sr, hop_length=hop_length, width=width, height=panel_height, title="HPSS — Harmonic Partials (dB)")
    p_svg = specshow_svg(S_perc_db, sr=sr, hop_length=hop_length, width=width, height=panel_height, title="HPSS — Percussive Transients (dB)")
    gap = 8
    total_h = panel_height * 2 + gap
    in_h = h_svg[h_svg.find(">") + 1 : -6]
    in_p = p_svg[p_svg.find(">") + 1 : -6]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {total_h}" width="{width}" height="{total_h}" role="img" aria-label="HPSS Harmonic vs Percussive"><title>HPSS Harmonic vs Percussive</title>'
        f"<g>{in_h}</g>"
        f'<g transform="translate(0,{panel_height + gap})">{in_p}</g>'
        "</svg>"
    )


def mel_filterbank_svg(
    fb: np.ndarray,
    sr: int,
    n_fft: int,
    *,
    width: int = 860,
    height: int = 200,
    title: str = "Triangular Mel Filterbank",
) -> str:
    """Plot overlapping triangular Mel filter bands `(n_mels, n_bins)` across frequency (Hz)."""
    mat = np.asarray(fb, dtype=np.float64)
    pad_l, pad_r, pad_t, pad_b = 54, 24, 38, 32
    plot_w = max(10, width - pad_l - pad_r)
    plot_h = max(10, height - pad_t - pad_b)
    safe_title = html.escape(title)
    if mat.ndim != 2 or mat.size == 0:
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="{safe_title}"><title>{safe_title}</title></svg>'

    n_mels, n_bins = mat.shape
    finite = mat[np.isfinite(mat)]
    vmax = float(np.max(finite)) if finite.size else 1.0
    if vmax <= 1e-18:
        vmax = 1.0
    nyq = max(1.0, float(sr) * 0.5)
    palette = ["#0f766e", "#1d4ed8", "#c2410c", "#6d28d9"]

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
            paths.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.35" stroke-opacity="0.85" points="{" ".join(pts)}"/>')

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{safe_title}"><title>{safe_title}</title>'
        f'<rect width="{width}" height="{height}" fill="{_BG}"/>'
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="{_SURFACE}"/>'
        f'<text x="{pad_l}" y="23" font-family="Georgia,Palatino,serif" font-size="14" font-weight="700" fill="{_INK}">{safe_title} ({n_mels} bands)</text>'
        + "".join(paths)
        + f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="{_SPINE}" stroke-width="0.9"/>'
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" stroke="{_SPINE}" stroke-width="0.9"/>'
        f'<text x="{pad_l}" y="{height - 10}" font-family="ui-monospace,Consolas,monospace" font-size="9.5" fill="{_MUTED}">0 Hz</text>'
        f'<text x="{pad_l + plot_w}" y="{height - 10}" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="9.5" fill="{_MUTED}">{nyq:.0f} Hz (n_fft={n_fft})</text>'
        "</svg>"
    )


def mfcc_delta_svg(
    mfcc: np.ndarray,
    *,
    delta: np.ndarray | None = None,
    width: int = 860,
    height: int = 200,
    title: str = "MFCC (Zero-Centered Diverging)",
) -> str:
    """Render signed MFCC (and optional delta) using a smooth zero-centered blue/ivory/rust PNG heatmap."""
    def _panel(mat_in: np.ndarray, panel_title: str) -> str:
        mat = np.asarray(mat_in, dtype=np.float64)
        pad_l, pad_r, pad_t, pad_b = 58, 66, 36, 28
        plot_w = max(10, width - pad_l - pad_r)
        plot_h = max(10, height - pad_t - pad_b)
        st = html.escape(panel_title)
        if mat.ndim != 2 or mat.size == 0:
            return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="{st}"><title>{st}</title></svg>'
        finite = mat[np.isfinite(mat)]
        amax = float(np.max(np.abs(finite))) if finite.size else 1.0
        if amax <= 1e-18:
            amax = 1.0
        norm = np.clip((np.nan_to_num(mat, nan=0.0) / amax + 1.0) * 0.5, 0.0, 1.0)
        rgb = _LUT_DIVERGING[(norm * 255.0).astype(np.uint8)[::-1]]
        b64 = _encode_png_b64(rgb)
        cbar = _colorbar_svg(pad_l + plot_w + 10, pad_t, 12, plot_h, -amax, amax, _LUT_DIVERGING, "")
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{st}"><title>{st}</title>'
            f'<rect width="{width}" height="{height}" fill="{_BG}"/>'
            f'<text x="{pad_l}" y="22" font-family="Georgia,Palatino,serif" font-size="13.5" font-weight="700" fill="{_INK}">{st}</text>'
            f'<image x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" preserveAspectRatio="none" href="data:image/png;base64,{b64}"/>'
            f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="none" stroke="{_SPINE}" stroke-width="0.9"/>'
            + cbar
            + "</svg>"
        )

    top = _panel(mfcc, title)
    if delta is None:
        return top
    bot = _panel(delta, f"{title} — Temporal Delta")
    gap = 8
    total_h = height * 2 + gap
    in_t = top[top.find(">") + 1 : -6]
    in_b = bot[bot.find(">") + 1 : -6]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {total_h}" width="{width}" height="{total_h}" role="img" aria-label="{html.escape(title)}"><title>{html.escape(title)}</title>'
        f"<g>{in_t}</g>"
        f'<g transform="translate(0,{height + gap})">{in_b}</g>'
        "</svg>"
    )


def cqt_pitch_svg(
    C_db: np.ndarray,
    *,
    fmin: float = 32.70319566,
    bins_per_octave: int = 12,
    sr: int = 16000,
    hop_length: int = 256,
    width: int = 860,
    height: int = 260,
    title: str = "Constant-Q Spectrogram (Log-Frequency)",
) -> str:
    """Render a smooth CQT spectrogram with labeled octave reference grid lines."""
    base = specshow_svg(C_db, sr=sr, hop_length=hop_length, log_freq=False, show_y_ticks=False, width=width, height=height, title=title)
    mat = np.asarray(C_db, dtype=np.float64)
    if mat.ndim != 2 or mat.size == 0 or bins_per_octave <= 0 or not base.endswith("</svg>"):
        return base
    n_bins = mat.shape[0]
    pad_l, pad_r, pad_t, pad_b = 58, 66, 38, 34
    plot_w = max(10, width - pad_l - pad_r)
    plot_h = max(10, height - pad_t - pad_b)
    guides: list[str] = []
    for b in range(0, n_bins, bins_per_octave):
        freq = fmin * (2.0 ** (b / float(bins_per_octave)))
        y = pad_t + plot_h - (b / max(1, n_bins - 1)) * plot_h
        guides.append(
            f'<line x1="{pad_l - 4}" y1="{y:.1f}" x2="{pad_l}" y2="{y:.1f}" stroke="{_SPINE}" stroke-width="0.8"/>'
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + plot_w}" y2="{y:.1f}" '
            f'stroke="#ffffff" stroke-opacity="0.35" stroke-width="0.8" stroke-dasharray="3 3"/>'
        )
        guides.append(
            f'<text x="{pad_l - 7}" y="{y + 3:.1f}" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="9.5" fill="{_MUTED}">{freq:.0f} Hz</text>'
        )
    return base[:-6] + "".join(guides) + "</svg>"


def onset_beat_svg(
    onset_env: np.ndarray,
    *,
    onsets: list[int] | np.ndarray | None = None,
    beats: list[int] | np.ndarray | None = None,
    bpm: float | None = None,
    width: int = 860,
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
    pad_l, pad_r, pad_t, pad_b = 58, 24, 34, 28
    plot_w = max(10, width - pad_l - pad_r)
    plot_h = max(10, height - pad_t - pad_b)
    blines = "".join(
        f'<line x1="{pad_l + (int(idx) / (n - 1)) * plot_w:.1f}" y1="{pad_t}" '
        f'x2="{pad_l + (int(idx) / (n - 1)) * plot_w:.1f}" y2="{pad_t + plot_h}" '
        f'stroke="{_BLUE}" stroke-width="1.6" stroke-opacity="0.8"/>'
        for idx in beats
        if 0 <= int(idx) < n
    )
    return base[:-6] + blines + "</svg>"


def spectral_descriptors_panel_svg(
    centroid: np.ndarray,
    *,
    bandwidth: np.ndarray | None = None,
    rolloff: np.ndarray | None = None,
    flatness: np.ndarray | None = None,
    rms: np.ndarray | None = None,
    width: int = 860,
    panel_height: int = 140,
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
    gap = 6
    total_h = len(tracks) * panel_height + max(0, len(tracks) - 1) * gap
    groups: list[str] = []
    for idx, (tname, arr, unit) in enumerate(tracks):
        sub = curve_svg(arr, width=width, height=panel_height, title=tname, unit=unit)
        inner = sub[sub.find(">") + 1 : -6]
        groups.append(f'<g transform="translate(0,{idx * (panel_height + gap)})">{inner}</g>')
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {total_h}" width="{width}" height="{total_h}" role="img" aria-label="Spectral Descriptors Panel"><title>Spectral Descriptors Panel</title>'
        + "".join(groups)
        + "</svg>"
    )


def trim_bounds_svg(
    y: np.ndarray,
    sr: int,
    start_idx: int,
    end_idx: int,
    *,
    width: int = 860,
    height: int = 190,
    title: str = "Trim Silence Bounds",
) -> str:
    """Render waveform with shaded trimmed silence regions and start/end boundary markers."""
    base = waveshow_svg(y, sr, width=width, height=height, title=title)
    n = np.asarray(y).size
    if n < 2 or not base.endswith("</svg>"):
        return base
    pad_l, pad_r, pad_t, pad_b = 54, 24, 38, 34
    plot_w = max(10, width - pad_l - pad_r)
    plot_h = max(10, height - pad_t - pad_b)
    x_s = pad_l + (max(0, min(n, start_idx)) / (n - 1)) * plot_w
    x_e = pad_l + (max(0, min(n, end_idx)) / (n - 1)) * plot_w
    shades = (
        f'<rect x="{pad_l:.1f}" y="{pad_t}" width="{max(0.0, x_s - pad_l):.1f}" height="{plot_h}" fill="#171717" fill-opacity="0.10"/>'
        f'<rect x="{x_e:.1f}" y="{pad_t}" width="{max(0.0, pad_l + plot_w - x_e):.1f}" height="{plot_h}" fill="#171717" fill-opacity="0.10"/>'
        f'<line x1="{x_s:.1f}" y1="{pad_t}" x2="{x_s:.1f}" y2="{pad_t + plot_h}" stroke="{_RUST}" stroke-width="1.8"/>'
        f'<line x1="{x_e:.1f}" y1="{pad_t}" x2="{x_e:.1f}" y2="{pad_t + plot_h}" stroke="{_RUST}" stroke-width="1.8"/>'
    )
    return base[:-6] + shades + "</svg>"


def frugal_signature_svg(
    y: np.ndarray,
    S_db: np.ndarray,
    hpcp: np.ndarray,
    *,
    sr: int = 16000,
    hop_length: int = 256,
    f0_hz: np.ndarray | None = None,
    voiced: np.ndarray | None = None,
    beats: list[int] | np.ndarray | None = None,
    fmin: float = 80.0,
    fmax: float = 4000.0,
    theme: str = "phosphor",
    title: str = "frugal-dsp — Acoustic Portrait",
    subtitle: str = "Log-frequency STFT · Segmented pYIN-Lite f0 · Continuous S¹ Pitch Compass",
) -> str:
    """Signature `frugal-dsp` brand visual supporting orthogonal themes:
    `"phosphor"` (default matte obsidian studio scope), `"mineral"` (ink on archival paper),
    and `"cyanotype"` (Prussian blue architectural print)."""
    th = THEMES.get(theme, THEMES["phosphor"])
    lut: np.ndarray = th["lut"]  # type: ignore[assignment]
    width, height = 980, 390
    paper = str(th["paper"])
    surface = str(th["surface"])
    ink = str(th["ink"])
    muted = str(th["muted"])
    teal = str(th["accent"])
    copper = str(th["f0"])
    halo = str(th["halo"])
    hair = str(th["hair"])
    theme_label = str(th["label"])

    mat = np.asarray(S_db, dtype=np.float64)
    sig = np.asarray(y, dtype=np.float64).ravel()
    hp = np.asarray(hpcp, dtype=np.float64).ravel()

    # Layout geometry
    pad_l = 56.0
    spec_w = 605.0
    wave_y, wave_h = 62.0, 44.0
    spec_y, spec_h = 116.0, 214.0
    cbar_x, cbar_w = pad_l + spec_w + 10.0, 9.0
    polar_cx, polar_cy, polar_r = 860.0, 218.0, 88.0

    # 1. Top waveform ribbon (filled mineral teal)
    wave_svg = ""
    if sig.size > 1:
        f_sig = sig[np.isfinite(sig)]
        peak = float(np.max(np.abs(f_sig))) if f_sig.size else 1.0
        peak = peak if peak > 1e-18 else 1.0
        n_cols = min(int(spec_w), sig.size)
        edges = np.linspace(0, sig.size, n_cols + 1, dtype=int)
        mid = wave_y + wave_h * 0.5
        top_p, bot_p = [], []
        for i in range(n_cols):
            seg = sig[edges[i] : max(edges[i] + 1, edges[i + 1])]
            lo = float(np.min(seg)) / peak
            hi = float(np.max(seg)) / peak
            xx = pad_l + (i / max(1, n_cols - 1)) * spec_w
            top_p.append(f"{xx:.1f},{mid - hi * wave_h * 0.44:.1f}")
            bot_p.append(f"{xx:.1f},{mid - lo * wave_h * 0.44:.1f}")
        wave_svg = (
            f'<line x1="{pad_l}" y1="{mid:.1f}" x2="{pad_l + spec_w}" y2="{mid:.1f}" stroke="{hair}" stroke-width="0.7"/>'
            f'<polygon points="{" ".join(top_p + bot_p[::-1])}" fill="{teal}" fill-opacity="0.28" stroke="{teal}" stroke-width="1.0"/>'
        )

    # 2. Center Mineral-Ink log-frequency spectrogram (silence melts into paper!)
    nyq = max(1.0, sr * 0.5)
    f_hi = min(nyq, fmax)
    f_lo = max(20.0, min(fmin, f_hi * 0.5))
    img_mat = _resample_log_y(mat, sr, f_lo, f_hi, out_h=220) if mat.ndim == 2 and mat.size else np.zeros((32, 32))
    finite = img_mat[np.isfinite(img_mat)]
    vmin = float(np.percentile(finite, 12)) if finite.size else -72.0
    vmax = float(np.max(finite)) if finite.size else 0.0
    if vmax - vmin < 1e-6:
        vmax = vmin + 1.0
    norm = np.clip((np.nan_to_num(img_mat, nan=vmin) - vmin) / (vmax - vmin), 0.0, 1.0)
    rgb = lut[(norm * 255.0).astype(np.uint8)[::-1]]
    spec_b64 = _encode_png_b64(rgb)

    # Log-frequency ticks & ultra-subtle hairlines
    log_lo, log_hi = np.log2(f_lo), np.log2(f_hi)
    y_ticks = ""
    for fq in (125, 250, 500, 1000, 2000, 4000):
        if f_lo <= fq <= f_hi:
            frac = (np.log2(fq) - log_lo) / max(1e-9, log_hi - log_lo)
            yy = spec_y + spec_h * (1.0 - frac)
            lbl = f"{fq // 1000}k" if fq >= 1000 else f"{fq}"
            y_ticks += (
                f'<line x1="{pad_l - 4}" y1="{yy:.1f}" x2="{pad_l}" y2="{yy:.1f}" stroke="{ink}" stroke-width="0.8"/>'
                f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l + spec_w}" y2="{yy:.1f}" stroke="{ink}" stroke-opacity="0.08" stroke-width="0.7" stroke-dasharray="2 4"/>'
                f'<text x="{pad_l - 7}" y="{yy + 3:.1f}" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="9" fill="{muted}">{lbl} Hz</text>'
            )

    # Time ticks
    n_frames = mat.shape[1] if mat.ndim == 2 else 1
    dur = (n_frames * hop_length / float(sr)) if sr > 0 else float(n_frames)
    x_ticks = ""
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        xx = pad_l + frac * spec_w
        x_ticks += (
            f'<line x1="{xx:.1f}" y1="{spec_y + spec_h}" x2="{xx:.1f}" y2="{spec_y + spec_h + 4}" stroke="{ink}" stroke-width="0.8"/>'
            f'<text x="{xx:.1f}" y="{spec_y + spec_h + 16}" text-anchor="middle" font-family="ui-monospace,Consolas,monospace" font-size="9" fill="{muted}">{dur * frac:.2f}s</text>'
        )

    # Beat markers (subtle vertical ink hairlines across BOTH waveform & spectrogram)
    beat_svg = ""
    if beats is not None and n_frames > 1:
        for idx in beats:
            if 0 <= int(idx) < n_frames:
                mx = pad_l + (int(idx) / (n_frames - 1)) * spec_w
                beat_svg += (
                    f'<line x1="{mx:.1f}" y1="{wave_y}" x2="{mx:.1f}" y2="{spec_y + spec_h}" '
                    f'stroke="{copper}" stroke-opacity="0.32" stroke-width="1.0" stroke-dasharray="3 3"/>'
                )

    # Segmented vermilion-copper f0 contour with ivory halo
    f0_svg = ""
    if f0_hz is not None:
        f0 = np.asarray(f0_hz, dtype=np.float64).ravel()
        vm = np.asarray(voiced, dtype=bool).ravel() if voiced is not None else (np.isfinite(f0) & (f0 > 0.0))
        n = min(f0.size, vm.size)
        if n > 1:
            segs: list[list[str]] = []
            cur: list[str] = []
            for i in range(n):
                if vm[i] and np.isfinite(f0[i]) and f_lo <= f0[i] <= f_hi:
                    xx = pad_l + (i / (n - 1)) * spec_w
                    frac = (np.log2(f0[i]) - log_lo) / max(1e-9, log_hi - log_lo)
                    yy = spec_y + spec_h * (1.0 - frac)
                    cur.append(f"{xx:.1f},{yy:.1f}")
                elif cur:
                    segs.append(cur)
                    cur = []
            if cur:
                segs.append(cur)
            for seg in segs:
                if len(seg) >= 2:
                    pstr = " ".join(seg)
                    f0_svg += f'<polyline fill="none" stroke="{halo}" stroke-width="4.4" stroke-linecap="round" stroke-linejoin="round" points="{pstr}"/>'
                    f0_svg += f'<polyline fill="none" stroke="{copper}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" points="{pstr}"/>'

    # 3. Right-hand Continuous S1 Polar Pitch Compass
    hp_fin = hp[np.isfinite(hp)]
    hp_peak = float(np.max(hp_fin)) if hp_fin.size else 1.0
    hp_peak = hp_peak if hp_peak > 1e-18 else 1.0
    p_pts = []
    for i in range(hp.size):
        ang = (2.0 * np.pi * i / hp.size) - np.pi * 0.5
        rad = (max(0.0, float(hp[i])) / hp_peak) * polar_r
        p_pts.append(f"{polar_cx + rad * np.cos(ang):.1f},{polar_cy + rad * np.sin(ang):.1f}")
    notes = ["A", "A♯", "B", "C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯"]
    spokes = ""
    for k, lbl in enumerate(notes):
        ang = (2.0 * np.pi * k / 12.0) - np.pi * 0.5
        spokes += (
            f'<line x1="{polar_cx:.1f}" y1="{polar_cy:.1f}" x2="{polar_cx + polar_r * np.cos(ang):.1f}" y2="{polar_cy + polar_r * np.sin(ang):.1f}" stroke="{hair}" stroke-width="0.7"/>'
            f'<text x="{polar_cx + (polar_r + 14) * np.cos(ang):.1f}" y="{polar_cy + (polar_r + 14) * np.sin(ang) + 3.2:.1f}" text-anchor="middle" font-family="ui-monospace,Consolas,monospace" font-size="9" fill="{muted}">{lbl}</text>'
        )

    cbar = _colorbar_svg(cbar_x, spec_y, cbar_w, spec_h, vmin, vmax, lut, " dB")
    st = html.escape(title)
    ss = html.escape(subtitle)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{st}"><title>{st}</title>'
        f'<rect width="{width}" height="{height}" fill="{paper}"/>'
        f'<rect x="0" y="0" width="{width}" height="3" fill="{teal}"/>'
        f'<text x="{pad_l}" y="29" font-family="Georgia,Palatino,serif" font-size="16" font-weight="700" fill="{ink}">{st}</text>'
        f'<text x="{pad_l}" y="46" font-family="ui-monospace,Consolas,monospace" font-size="9.5" fill="{muted}">{ss}</text>'
        f'<text x="{polar_cx:.1f}" y="96" text-anchor="middle" font-family="ui-monospace,Consolas,monospace" font-size="9.5" font-weight="700" fill="{teal}">CONTINUOUS S¹ COMPASS</text>'
        + wave_svg
        + f'<image x="{pad_l}" y="{spec_y}" width="{spec_w}" height="{spec_h}" preserveAspectRatio="none" href="data:image/png;base64,{spec_b64}"/>'
        + beat_svg
        + y_ticks
        + x_ticks
        + f0_svg
        + f'<line x1="{pad_l}" y1="{spec_y}" x2="{pad_l}" y2="{spec_y + spec_h}" stroke="{ink}" stroke-width="1"/>'
        + f'<line x1="{pad_l}" y1="{spec_y + spec_h}" x2="{pad_l + spec_w}" y2="{spec_y + spec_h}" stroke="{ink}" stroke-width="1"/>'
        + cbar
        + f'<circle cx="{polar_cx:.1f}" cy="{polar_cy:.1f}" r="{polar_r:.1f}" fill="{surface}" stroke="{ink}" stroke-width="1"/>'
        + f'<circle cx="{polar_cx:.1f}" cy="{polar_cy:.1f}" r="{polar_r * 0.66:.1f}" fill="none" stroke="{hair}" stroke-dasharray="2 3"/>'
        + f'<circle cx="{polar_cx:.1f}" cy="{polar_cy:.1f}" r="{polar_r * 0.33:.1f}" fill="none" stroke="{hair}" stroke-dasharray="2 3"/>'
        + spokes
        + f'<polygon points="{" ".join(p_pts)}" fill="{teal}" fill-opacity="0.28" stroke="{teal}" stroke-width="2" stroke-linejoin="round"/>'
        + f'<line x1="{pad_l}" y1="{height - 26}" x2="{width - 24}" y2="{height - 26}" stroke="{hair}" stroke-width="0.8"/>'
        + f'<text x="{pad_l}" y="{height - 10}" font-family="ui-monospace,Consolas,monospace" font-size="9" fill="{muted}">frugal-dsp · 0 unsafe Rust · zero matplotlib</text>'
        + f'<text x="{width - 24}" y="{height - 10}" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="9" fill="{teal}">{html.escape(theme_label)}</text>'
        "</svg>"
    )


def ridgeline_svg(
    S_db: np.ndarray,
    *,
    sr: int = 16000,
    fmin: float = 80.0,
    fmax: float = 3200.0,
    n_ridges: int = 26,
    width: int = 860,
    height: int = 260,
    title: str = "Topographic Spectral Ridgeline (100% Vector)",
) -> str:
    """Direction 3: Pure-vector stacked elevation contours (zero raster heatmap)."""
    mat = np.asarray(S_db, dtype=np.float64)
    st = html.escape(title)
    if mat.ndim != 2 or mat.size == 0:
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="{st}"><title>{st}</title></svg>'
    img_r = _resample_log_y(mat, sr, fmin, fmax, max(4, n_ridges))
    fin = img_r[np.isfinite(img_r)]
    vmin = float(np.percentile(fin, 5)) if fin.size else -75.0
    vmax = float(np.max(fin)) if fin.size else 0.0
    norm = np.clip((np.nan_to_num(img_r, nan=vmin) - vmin) / max(1e-6, vmax - vmin), 0.0, 1.0)
    nr, nf = norm.shape
    pl, pt, pw, ph = 46.0, 48.0, float(width - 70), float(height - 72)
    ridges = []
    for row in range(nr - 1, -1, -1):
        base_y = pt + (nr - 1 - row) * (ph / nr) + 12.0
        pts = [f"{pl + (c / max(1, nf - 1)) * pw:.1f},{base_y - norm[row, c] * 22.0:.1f}" for c in range(nf)]
        poly = f"{pl:.1f},{base_y:.1f} " + " ".join(pts) + f" {pl + pw:.1f},{base_y:.1f}"
        ridges.append(f'<polygon points="{poly}" fill="#f5f2eb" stroke="#1c1917" stroke-width="1.1" stroke-linejoin="round"/>')
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{st}"><title>{st}</title>'
        f'<rect width="{width}" height="{height}" fill="#f5f2eb"/>'
        f'<text x="{pl}" y="24" font-family="Georgia,Palatino,serif" font-size="14" font-weight="700" fill="#1c1917">{st}</text>'
        f'<text x="{pl}" y="38" font-family="ui-monospace,Consolas,monospace" font-size="9.5" fill="#57534e">Log-frequency {fmin:.0f}–{fmax:.0f} Hz · {nr} pure-vector elevation bands</text>'
        + "".join(ridges)
        + "</svg>"
    )


def hpss_risograph_svg(
    S_harm_db: np.ndarray,
    S_perc_db: np.ndarray,
    *,
    sr: int = 16000,
    fmin: float = 80.0,
    fmax: float = 4000.0,
    width: int = 860,
    height: int = 240,
    title: str = "Swiss Risograph HPSS (Harmonic Klein Blue × Percussive Vermilion)",
) -> str:
    """Direction 5: Single-image subtractive risograph overprint separating Harmonic (blue) vs Percussive (vermilion)."""
    sh = np.asarray(S_harm_db, dtype=np.float64)
    sp = np.asarray(S_perc_db, dtype=np.float64)
    st = html.escape(title)
    if sh.ndim != 2 or sp.ndim != 2 or sh.size == 0 or sp.size == 0:
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="{st}"><title>{st}</title></svg>'
    hn = np.clip((_resample_log_y(sh, sr, fmin, fmax, 180) + 70.0) / 70.0, 0.0, 1.0)
    pn = np.clip((_resample_log_y(sp, sr, fmin, fmax, 180) + 70.0) / 70.0, 0.0, 1.0)
    r = np.clip(252.0 - hn * 215.0 - pn * 25.0, 18.0, 252.0)
    g = np.clip(250.0 - hn * 175.0 - pn * 205.0, 18.0, 250.0)
    b = np.clip(242.0 - hn * 22.0 - pn * 195.0, 18.0, 242.0)
    b64 = _encode_png_b64(np.stack([r, g, b], axis=-1).astype(np.uint8)[::-1])
    pl, pt, pw, ph = 52, 46, width - 76, height - 74
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{st}"><title>{st}</title>'
        f'<rect width="{width}" height="{height}" fill="#fcfaf2"/>'
        f'<text x="{pl}" y="23" font-family="Georgia,Palatino,serif" font-size="14" font-weight="700" fill="#141412">{st}</text>'
        f'<text x="{pl}" y="38" font-family="ui-monospace,Consolas,monospace" font-size="9.5" fill="#57534e">Subtractive duotone overprint · {fmin:.0f}–{fmax:.0f} Hz log scale</text>'
        f'<image x="{pl}" y="{pt}" width="{pw}" height="{ph}" preserveAspectRatio="none" href="data:image/png;base64,{b64}"/>'
        f'<rect x="{pl}" y="{pt}" width="{pw}" height="{ph}" fill="none" stroke="#141412" stroke-width="1"/>'
        "</svg>"
    )


def phase_portrait_svg(
    y: np.ndarray,
    *,
    delay: int = 8,
    max_points: int = 1800,
    size: int = 380,
    theme: str = "phosphor",
    title: str = "Delay-Embedding Phase Portrait",
) -> str:
    """Takens delay-embedding attractor `(y[n], y[n + delay])` in pure vector SVG."""
    th = THEMES.get(theme, THEMES["phosphor"])
    paper, surface, ink, muted, accent, hair = str(th["paper"]), str(th["surface"]), str(th["ink"]), str(th["muted"]), str(th["accent"]), str(th["hair"])
    sig = np.asarray(y, dtype=np.float64).ravel()
    st = html.escape(title)
    cx, cy, r = size * 0.5, size * 0.54, size * 0.36
    pts: list[str] = []
    if sig.size > delay + 2:
        step = max(1, (sig.size - delay) // max_points)
        x_raw = sig[:-delay:step]
        y_raw = sig[delay::step]
        fin = np.isfinite(x_raw) & np.isfinite(y_raw)
        x_v, y_v = x_raw[fin], y_raw[fin]
        peak = float(np.max(np.abs(np.concatenate([x_v, y_v])))) if x_v.size else 1.0
        peak = peak if peak > 1e-18 else 1.0
        pts = [f"{cx + (xv / peak) * r:.1f},{cy - (yv / peak) * r:.1f}" for xv, yv in zip(x_v, y_v)]
    poly = f'<polyline fill="none" stroke="{accent}" stroke-opacity="0.72" stroke-width="1.0" points="{" ".join(pts)}"/>' if len(pts) >= 2 else ""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" width="{size}" height="{size}" role="img" aria-label="{st}"><title>{st}</title>'
        f'<rect width="{size}" height="{size}" fill="{paper}"/>'
        f'<rect x="{cx - r:.1f}" y="{cy - r:.1f}" width="{2 * r:.1f}" height="{2 * r:.1f}" fill="{surface}" stroke="{hair}"/>'
        f'<line x1="{cx - r:.1f}" y1="{cy:.1f}" x2="{cx + r:.1f}" y2="{cy:.1f}" stroke="{hair}" stroke-dasharray="2 3"/>'
        f'<line x1="{cx:.1f}" y1="{cy - r:.1f}" x2="{cx:.1f}" y2="{cy + r:.1f}" stroke="{hair}" stroke-dasharray="2 3"/>'
        f'<text x="{cx:.1f}" y="24" text-anchor="middle" font-family="Georgia,Palatino,serif" font-size="13.5" font-weight="700" fill="{ink}">{st}</text>'
        f'<text x="{cx:.1f}" y="39" text-anchor="middle" font-family="ui-monospace,Consolas,monospace" font-size="9" fill="{muted}">Takens attractor (y[n], y[n+{delay}])</text>'
        + poly
        + "</svg>"
    )


def radial_spectrogram_svg(
    S_db: np.ndarray,
    *,
    size: int = 400,
    theme: str = "phosphor",
    title: str = "Radial Vinyl Spectrogram",
) -> str:
    """Circular polar spectrogram: time sweeps 0°→360°, frequency radiates outward from center to rim."""
    th = THEMES.get(theme, THEMES["phosphor"])
    lut: np.ndarray = th["lut"]  # type: ignore[assignment]
    paper, ink, muted, accent = str(th["paper"]), str(th["ink"]), str(th["muted"]), str(th["accent"])
    mat = np.asarray(S_db, dtype=np.float64)
    st = html.escape(title)
    if mat.ndim != 2 or mat.size == 0:
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" role="img" aria-label="{st}"><title>{st}</title></svg>'

    res = 260
    yy, xx = np.mgrid[0:res, 0:res]
    dx = (xx - res * 0.5) / (res * 0.46)
    dy = (yy - res * 0.5) / (res * 0.46)
    rad = np.sqrt(dx * dx + dy * dy)
    ang = (np.arctan2(dy, dx) + np.pi * 0.5) % (2.0 * np.pi)

    fin = mat[np.isfinite(mat)]
    vmin = float(np.percentile(fin, 10)) if fin.size else -80.0
    vmax = float(np.max(fin)) if fin.size else 0.0
    norm = np.clip((np.nan_to_num(mat, nan=vmin) - vmin) / max(1e-6, vmax - vmin), 0.0, 1.0)
    nb, nf = norm.shape
    r_inner = 0.20
    b_idx = np.clip(((rad - r_inner) / (1.0 - r_inner) * (nb - 1)).astype(int), 0, nb - 1)
    t_idx = np.clip((ang / (2.0 * np.pi) * (nf - 1)).astype(int), 0, nf - 1)
    sampled = norm[b_idx, t_idx]
    rgb = lut[(sampled * 255.0).astype(np.uint8)]

    # Mask outside disc and inner vinyl spindle hole with theme paper color
    pr, pg, pb = int(paper[1:3], 16), int(paper[3:5], 16), int(paper[5:7], 16)
    mask = (rad > 1.0) | (rad < r_inner)
    rgb[mask] = [pr, pg, pb]
    b64 = _encode_png_b64(rgb)
    cx, cy, img_s = size * 0.5, size * 0.55, size * 0.78
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" width="{size}" height="{size}" role="img" aria-label="{st}"><title>{st}</title>'
        f'<rect width="{size}" height="{size}" fill="{paper}"/>'
        f'<text x="{cx:.1f}" y="24" text-anchor="middle" font-family="Georgia,Palatino,serif" font-size="14" font-weight="700" fill="{ink}">{st}</text>'
        f'<text x="{cx:.1f}" y="39" text-anchor="middle" font-family="ui-monospace,Consolas,monospace" font-size="9" fill="{muted}">time: 0°→360° clockwise · freq: inner→outer</text>'
        f'<image x="{cx - img_s * 0.5:.1f}" y="{cy - img_s * 0.5:.1f}" width="{img_s:.1f}" height="{img_s:.1f}" href="data:image/png;base64,{b64}"/>'
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{img_s * 0.46:.1f}" fill="none" stroke="{accent}" stroke-opacity="0.5" stroke-width="1.2"/>'
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{img_s * 0.46 * r_inner:.1f}" fill="none" stroke="{accent}" stroke-opacity="0.6" stroke-width="1"/>'
        "</svg>"
    )


def piano_roll_engraving_svg(
    S_db: np.ndarray,
    *,
    sr: int = 16000,
    fmin: float = 110.0,
    fmax: float = 1760.0,
    n_notes: int = 36,
    threshold_db: float = -28.0,
    width: int = 860,
    height: int = 230,
    title: str = "Player-Piano Punched Roll (1905)",
) -> str:
    """Vintage Welte-Mignon perforated paper roll: active pitch-time cells punched as dark slots on aged cream paper."""
    mat = np.asarray(S_db, dtype=np.float64)
    st = html.escape(title)
    if mat.ndim != 2 or mat.size == 0:
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="{st}"><title>{st}</title></svg>'
    roll = _resample_log_y(mat, sr, fmin, fmax, max(8, n_notes))
    nr, nf = roll.shape
    pl, pt, pw, ph = 36.0, 50.0, float(width - 72), float(height - 84)
    cw, ch = pw / max(1, nf), ph / max(1, nr)

    # Sprocket holes along top and bottom margins
    sprockets = "".join(
        f'<circle cx="{pl + i * 24:.1f}" cy="{pt - 10:.1f}" r="3.2" fill="#2c241b" fill-opacity="0.75"/>'
        f'<circle cx="{pl + i * 24:.1f}" cy="{pt + ph + 10:.1f}" r="3.2" fill="#2c241b" fill-opacity="0.75"/>'
        for i in range(int(pw // 24) + 1)
    )
    slots: list[str] = []
    for r in range(nr):
        yy = pt + ph - (r + 1) * ch + 0.8
        for c in range(nf):
            if np.isfinite(roll[r, c]) and roll[r, c] >= threshold_db:
                xx = pl + c * cw
                slots.append(f'<rect x="{xx:.1f}" y="{yy:.1f}" width="{max(2.2, cw + 0.4):.1f}" height="{max(2.0, ch - 1.4):.1f}" rx="1.2" fill="#231c14"/>')
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{st}"><title>{st}</title>'
        f'<rect width="{width}" height="{height}" fill="#efe6d2"/>'
        f'<rect x="{pl - 8}" y="{pt - 18}" width="{pw + 16}" height="{ph + 36}" fill="#f6efe0" stroke="#bba88a" stroke-width="1"/>'
        f'<text x="{pl}" y="22" font-family="Georgia,Palatino,serif" font-size="14" font-weight="700" fill="#231c14">{st}</text>'
        f'<text x="{width - pl}" y="22" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="9" fill="#6b5b45">perforated roll · {fmin:.0f}–{fmax:.0f} Hz · {n_notes} tracks</text>'
        + sprockets
        + "".join(slots)
        + "</svg>"
    )


def seismograph_drum_svg(
    y: np.ndarray,
    *,
    n_lines: int = 6,
    width: int = 860,
    height: int = 240,
    title: str = "Acoustic Kymograph / Seismograph Drum (1890)",
) -> str:
    """Marey kymograph / seismograph millimeter-paper multi-line fountain-pen needle trace."""
    sig = np.asarray(y, dtype=np.float64).ravel()
    st = html.escape(title)
    pl, pt, pw, ph = 36.0, 42.0, float(width - 72), float(height - 60)
    # Fine millimeter graph grid in vintage faded rose-rust
    grid = "".join(
        f'<line x1="{pl + x:.1f}" y1="{pt}" x2="{pl + x:.1f}" y2="{pt + ph}" stroke="#e2b9b0" stroke-width="0.5"/>'
        for x in range(0, int(pw) + 1, 16)
    ) + "".join(
        f'<line x1="{pl}" y1="{pt + yy:.1f}" x2="{pl + pw}" y2="{pt + yy:.1f}" stroke="#e2b9b0" stroke-width="0.5"/>'
        for yy in range(0, int(ph) + 1, 16)
    )
    traces = ""
    if sig.size > n_lines * 4:
        fin = sig[np.isfinite(sig)]
        peak = float(np.max(np.abs(fin))) if fin.size else 1.0
        peak = peak if peak > 1e-18 else 1.0
        chunk = sig.size // n_lines
        row_h = ph / n_lines
        for row in range(n_lines):
            seg = sig[row * chunk : (row + 1) * chunk]
            step = max(1, seg.size // 420)
            s_sub = seg[::step]
            cy = pt + (row + 0.5) * row_h
            pts = [
                f"{pl + (i / max(1, s_sub.size - 1)) * pw:.1f},{cy - (float(v) / peak) * (row_h * 0.44):.1f}"
                for i, v in enumerate(s_sub)
                if np.isfinite(v)
            ]
            if len(pts) >= 2:
                traces += f'<polyline fill="none" stroke="#182030" stroke-width="0.95" points="{" ".join(pts)}"/>'
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{st}"><title>{st}</title>'
        f'<rect width="{width}" height="{height}" fill="#f7f1e6"/>'
        f'<rect x="{pl}" y="{pt}" width="{pw}" height="{ph}" fill="#fbf7ef" stroke="#c99b91" stroke-width="1"/>'
        f'<text x="{pl}" y="25" font-family="Georgia,Palatino,serif" font-size="14" font-weight="700" fill="#182030">{st}</text>'
        f'<text x="{width - pl}" y="25" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="9" fill="#7c564f">{n_lines} continuous needle sweeps · millimeter paper</text>'
        + grid
        + traces
        + "</svg>"
    )


def halftone_woodcut_svg(
    S_db: np.ndarray,
    *,
    sr: int = 16000,
    fmin: float = 80.0,
    fmax: float = 4000.0,
    cols: int = 72,
    rows: int = 24,
    width: int = 860,
    height: int = 240,
    title: str = "Vintage Newspaper Halftone Engraving (1930)",
) -> str:
    """100% pure-vector Ben-Day halftone dot screen: circle radius encodes spectral dB on warm newsprint."""
    mat = np.asarray(S_db, dtype=np.float64)
    st = html.escape(title)
    if mat.ndim != 2 or mat.size == 0:
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="{st}"><title>{st}</title></svg>'
    sub_y = _resample_log_y(mat, sr, fmin, fmax, rows)
    c_idx = np.linspace(0, sub_y.shape[1] - 1, min(cols, sub_y.shape[1]), dtype=int)
    grid = sub_y[:, c_idx]
    fin = grid[np.isfinite(grid)]
    vmin = float(np.percentile(fin, 15)) if fin.size else -75.0
    vmax = float(np.max(fin)) if fin.size else 0.0
    norm = np.clip((np.nan_to_num(grid, nan=vmin) - vmin) / max(1e-6, vmax - vmin), 0.0, 1.0)
    pl, pt, pw, ph = 38.0, 44.0, float(width - 76), float(height - 64)
    nr, nc = norm.shape
    dx, dy = pw / nc, ph / nr
    max_r = min(dx, dy) * 0.48
    dots: list[str] = []
    for r in range(nr):
        yy = pt + ph - (r + 0.5) * dy
        for c in range(nc):
            rad = float(norm[r, c]) ** 1.15 * max_r
            if rad >= 0.65:
                xx = pl + (c + 0.5) * dx
                dots.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="{rad:.2f}" fill="#1b1917"/>')
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{st}"><title>{st}</title>'
        f'<rect width="{width}" height="{height}" fill="#f3ede0"/>'
        f'<rect x="{pl}" y="{pt}" width="{pw}" height="{ph}" fill="#f8f4ea" stroke="#1b1917" stroke-width="1"/>'
        f'<text x="{pl}" y="25" font-family="Georgia,Palatino,serif" font-size="14" font-weight="700" fill="#1b1917">{st}</text>'
        f'<text x="{width - pl}" y="25" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="9" fill="#57534e">100% vector Ben-Day screen · radius = dB energy</text>'
        + "".join(dots)
        + "</svg>"
    )


def cymatics_mandala_svg(
    hpcp: np.ndarray,
    *,
    size: int = 380,
    title: str = "Chladni Cymatics Plate (1787)",
) -> str:
    """Chladni vibrating brass-plate interference mandala driven by continuous S¹ harmonic weights."""
    vals = np.asarray(hpcp, dtype=np.float64).ravel()
    st = html.escape(title)
    cx, cy, r_max = size * 0.5, size * 0.54, size * 0.36
    fin = vals[np.isfinite(vals)]
    peak = float(np.max(fin)) if fin.size else 1.0
    peak = peak if peak > 1e-18 else 1.0
    # Extract top 5 harmonic angles from continuous S1 HPCP
    n = max(1, vals.size)
    theta = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    rings = ""
    for k, scale in ((1, 0.92), (2, 0.72), (3, 0.52), (4, 0.34)):
        # Modulate each Chladni nodal ring by harmonic Fourier components of HPCP
        mod = np.zeros_like(theta)
        for m in range(1, 7):
            idx = (m * k * n // 12) % n
            amp = (max(0.0, float(vals[idx])) / peak) if vals.size else 0.3
            mod += amp * np.cos((m + k) * theta)
        mod_norm = mod / max(1e-6, float(np.max(np.abs(mod))) + 1.5)
        rad = r_max * scale * (1.0 + 0.22 * mod_norm)
        pts = " ".join(f"{cx + rr * np.cos(a):.1f},{cy + rr * np.sin(a):.1f}" for rr, a in zip(rad, theta))
        rings += f'<polygon points="{pts}" fill="none" stroke="#e8d5a3" stroke-opacity="{0.45 + 0.12 * k:.2f}" stroke-width="{1.6 - 0.2 * k:.2f}"/>'
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" width="{size}" height="{size}" role="img" aria-label="{st}"><title>{st}</title>'
        f'<rect width="{size}" height="{size}" fill="#141210"/>'
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_max + 8:.1f}" fill="#1c1814" stroke="#b08d57" stroke-width="1.2"/>'
        f'<text x="{cx:.1f}" y="24" text-anchor="middle" font-family="Georgia,Palatino,serif" font-size="13.5" font-weight="700" fill="#f3e5c0">{st}</text>'
        f'<text x="{cx:.1f}" y="39" text-anchor="middle" font-family="ui-monospace,Consolas,monospace" font-size="9" fill="#b08d57">sand-plate nodal interference from continuous S¹</text>'
        + rings
        + f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3" fill="#e8d5a3"/>'
        "</svg>"
    )


def optical_soundtrack_svg(
    y: np.ndarray,
    *,
    width: int = 860,
    height: int = 190,
    title: str = "35mm Variable-Area Optical Soundtrack (1927)",
) -> str:
    """Classic 1927 cinema 35mm filmstrip with sprocket holes and symmetrical variable-area optical audio track."""
    sig = np.asarray(y, dtype=np.float64).ravel()
    st = html.escape(title)
    pl, pt, pw, ph = 26.0, 48.0, float(width - 52), float(height - 76)
    mid = pt + ph * 0.5
    # Authentic rectangular 35mm film sprockets along top & bottom edges
    sprockets = "".join(
        f'<rect x="{pl + i * 28:.1f}" y="{pt - 15:.1f}" width="14" height="9" rx="2" fill="#f5f0e1"/>'
        f'<rect x="{pl + i * 28:.1f}" y="{pt + ph + 6:.1f}" width="14" height="9" rx="2" fill="#f5f0e1"/>'
        for i in range(int(pw // 28))
    )
    poly = ""
    if sig.size > 4:
        n_cols = min(500, sig.size)
        edges = np.linspace(0, sig.size, n_cols + 1, dtype=int)
        fin = sig[np.isfinite(sig)]
        peak = float(np.max(np.abs(fin))) if fin.size else 1.0
        peak = peak if peak > 1e-18 else 1.0
        top_p, bot_p = [], []
        for i in range(n_cols):
            seg = sig[edges[i] : max(edges[i] + 1, edges[i + 1])]
            amp = float(np.sqrt(np.mean(seg * seg))) / peak if seg.size else 0.0
            xx = pl + (i / max(1, n_cols - 1)) * pw
            h_amp = max(1.5, min(1.0, amp * 1.45) * (ph * 0.44))
            top_p.append(f"{xx:.1f},{mid - h_amp:.1f}")
            bot_p.append(f"{xx:.1f},{mid + h_amp:.1f}")
        poly = f'<polygon points="{" ".join(top_p + bot_p[::-1])}" fill="#f5f0e1"/>'
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{st}"><title>{st}</title>'
        f'<rect width="{width}" height="{height}" fill="#1a1816"/>'
        f'<rect x="12" y="{pt - 20}" width="{width - 24}" height="{ph + 40}" rx="3" fill="#090807" stroke="#3a352f"/>'
        f'<text x="{pl}" y="22" font-family="Georgia,Palatino,serif" font-size="14" font-weight="700" fill="#f5f0e1">{st}</text>'
        f'<text x="{width - pl}" y="22" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="9" fill="#a8a29e">Movietone bilateral optical track · 35mm film</text>'
        + sprockets
        + f'<rect x="{pl}" y="{pt}" width="{pw}" height="{ph}" fill="#050505"/>'
        + poly
        + "</svg>"
    )


def radar_sonar_svg(
    S_db: np.ndarray,
    *,
    size: int = 380,
    title: str = "Submarine PPI Sonar Scope (1955)",
) -> str:
    """Plan Position Indicator (PPI) circular sonar display with range rings, sweep beam, and glowing spectral blips."""
    mat = np.asarray(S_db, dtype=np.float64)
    st = html.escape(title)
    cx, cy, r_max = size * 0.5, size * 0.54, size * 0.37
    rings = "".join(
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_max * f:.1f}" fill="none" stroke="#10b981" stroke-opacity="0.28" stroke-width="0.9"/>'
        for f in (0.25, 0.5, 0.75, 1.0)
    )
    spokes = "".join(
        f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{cx + r_max * np.cos(a):.1f}" y2="{cy + r_max * np.sin(a):.1f}" stroke="#10b981" stroke-opacity="0.18" stroke-width="0.8"/>'
        for a in np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    )
    blips: list[str] = []
    if mat.ndim == 2 and mat.size > 0:
        sub = _resample_log_y(mat, 16000, 80.0, 4000.0, 18)
        c_idx = np.linspace(0, sub.shape[1] - 1, min(36, sub.shape[1]), dtype=int)
        g = sub[:, c_idx]
        fin = g[np.isfinite(g)]
        vmin = float(np.percentile(fin, 45)) if fin.size else -60.0
        vmax = float(np.max(fin)) if fin.size else 0.0
        nr, nc = g.shape
        for r in range(nr):
            rad = r_max * (0.14 + 0.84 * (r / max(1, nr - 1)))
            for c in range(nc):
                val = g[r, c]
                if np.isfinite(val) and val > vmin:
                    inten = min(1.0, (val - vmin) / max(1e-6, vmax - vmin))
                    ang = (2.0 * np.pi * c / nc) - np.pi * 0.5
                    bx, by = cx + rad * np.cos(ang), cy + rad * np.sin(ang)
                    blips.append(
                        f'<circle cx="{bx:.1f}" cy="{by:.1f}" r="{1.2 + 2.6 * inten:.1f}" fill="#34d399" fill-opacity="{0.25 + 0.72 * inten:.2f}"/>'
                    )
    # Sweep beam at 35 degrees
    sa = -np.pi * 0.3
    sweep = f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{cx + r_max * np.cos(sa):.1f}" y2="{cy + r_max * np.sin(sa):.1f}" stroke="#a7f3d0" stroke-width="2" stroke-opacity="0.85"/>'
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" width="{size}" height="{size}" role="img" aria-label="{st}"><title>{st}</title>'
        f'<rect width="{size}" height="{size}" fill="#030d09"/>'
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_max + 4:.1f}" fill="#041911" stroke="#10b981" stroke-width="1.4"/>'
        f'<text x="{cx:.1f}" y="24" text-anchor="middle" font-family="Georgia,Palatino,serif" font-size="13.5" font-weight="700" fill="#d1fae5">{st}</text>'
        f'<text x="{cx:.1f}" y="38" text-anchor="middle" font-family="ui-monospace,Consolas,monospace" font-size="9" fill="#34d399">bearing = time · range = log-frequency</text>'
        + rings + spokes + "".join(blips) + sweep
        + f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3" fill="#a7f3d0"/>'
        "</svg>"
    )


def punch_card_ibm_svg(
    S_db: np.ndarray,
    *,
    sr: int = 16000,
    width: int = 860,
    height: int = 230,
    title: str = "IBM 029 80-Column Acoustic Punch Card (1964)",
) -> str:
    """Iconic 1964 manila mainframe punch card with top-left chamfered corner and 12×80 rectangular punch grid."""
    mat = np.asarray(S_db, dtype=np.float64)
    st = html.escape(title)
    if mat.ndim != 2 or mat.size == 0:
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="{st}"><title>{st}</title></svg>'
    sub = _resample_log_y(mat, sr, 100.0, 3500.0, 12)
    c_idx = np.linspace(0, sub.shape[1] - 1, min(80, sub.shape[1]), dtype=int)
    grid = sub[:, c_idx]
    fin = grid[np.isfinite(grid)]
    thresh = float(np.percentile(fin, 68)) if fin.size else -30.0
    pl, pt, pw, ph = 38.0, 56.0, float(width - 76), float(height - 84)
    nr, nc = grid.shape
    dx, dy = pw / nc, ph / nr

    # Chamfered top-left card outline
    card_poly = f"36,14 {width - 14},14 {width - 14},{height - 14} 14,{height - 14} 14,36"
    punches: list[str] = []
    for r in range(nr):
        yy = pt + ph - (r + 1) * dy + 2.0
        for c in range(nc):
            if np.isfinite(grid[r, c]) and grid[r, c] >= thresh:
                xx = pl + c * dx + 1.2
                punches.append(f'<rect x="{xx:.1f}" y="{yy:.1f}" width="{max(2.5, dx - 2.6):.1f}" height="{max(5.0, dy - 4.0):.1f}" fill="#1f1b16"/>')
    # Faint printed row numbers along left margin
    row_lbls = "".join(
        f'<text x="26" y="{pt + (i + 0.7) * dy:.1f}" font-family="ui-monospace,Consolas,monospace" font-size="8" fill="#8c7a5b">{i % 10}</text>'
        for i in range(nr)
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{st}"><title>{st}</title>'
        f'<rect width="{width}" height="{height}" fill="#2b2620"/>'
        f'<polygon points="{card_poly}" fill="#f4e8c1" stroke="#b8a374" stroke-width="1.2"/>'
        f'<text x="48" y="36" font-family="ui-monospace,Consolas,monospace" font-size="11.5" font-weight="700" fill="#2c241b">{st}</text>'
        f'<text x="{width - 30}" y="36" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="8.5" fill="#7c6a4a">FORM FRUGAL-DSP 80×12</text>'
        f'<line x1="24" y1="45" x2="{width - 24}" y2="45" stroke="#c9b486" stroke-width="0.8"/>'
        + row_lbls
        + "".join(punches)
        + "</svg>"
    )


def stained_glass_voronoi_svg(
    S_db: np.ndarray,
    *,
    sr: int = 16000,
    cols: int = 24,
    rows: int = 8,
    width: int = 860,
    height: int = 230,
    title: str = "Art Deco Stained-Glass Acoustic Mosaic",
) -> str:
    """Leaded stained-glass mosaic: jewel-tone acoustic panes framed in bold cathedral lead lines."""
    mat = np.asarray(S_db, dtype=np.float64)
    st = html.escape(title)
    if mat.ndim != 2 or mat.size == 0:
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="{st}"><title>{st}</title></svg>'
    sub = _resample_log_y(mat, sr, 80.0, 4000.0, rows)
    c_idx = np.linspace(0, sub.shape[1] - 1, min(cols, sub.shape[1]), dtype=int)
    grid = sub[:, c_idx]
    fin = grid[np.isfinite(grid)]
    vmin = float(np.percentile(fin, 10)) if fin.size else -75.0
    vmax = float(np.max(fin)) if fin.size else 0.0
    jewels = ["#1e1b4b", "#1e3a8a", "#0f766e", "#15803d", "#b45309", "#be123c", "#f59e0b"]
    pl, pt, pw, ph = 24.0, 42.0, float(width - 48), float(height - 58)
    nr, nc = grid.shape
    dx, dy = pw / nc, ph / nr
    panes: list[str] = []
    for r in range(nr):
        yy = pt + ph - (r + 1) * dy
        for c in range(nc):
            v = grid[r, c]
            t = 0.0 if not np.isfinite(v) else np.clip((v - vmin) / max(1e-6, vmax - vmin), 0.0, 0.999)
            col = jewels[int(t * len(jewels))]
            # Slight Art Deco diagonal facet split on high-energy panes
            xx = pl + c * dx
            panes.append(f'<rect x="{xx:.1f}" y="{yy:.1f}" width="{dx:.1f}" height="{dy:.1f}" fill="{col}" stroke="#121110" stroke-width="2.4"/>')
            if t > 0.65:
                panes.append(f'<line x1="{xx:.1f}" y1="{yy:.1f}" x2="{xx + dx:.1f}" y2="{yy + dy:.1f}" stroke="#121110" stroke-width="1.6"/>')
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{st}"><title>{st}</title>'
        f'<rect width="{width}" height="{height}" fill="#121110"/>'
        f'<text x="{pl}" y="25" font-family="Georgia,Palatino,serif" font-size="14" font-weight="700" fill="#fef3c7">{st}</text>'
        f'<text x="{width - pl}" y="25" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="9" fill="#d6d3d1">cathedral lead lines · jewel-tone spectral energy</text>'
        + "".join(panes)
        + "</svg>"
    )


def graphic_score_xenakis_svg(
    S_db: np.ndarray,
    *,
    sr: int = 16000,
    width: int = 860,
    height: int = 240,
    title: str = "Graphic Score — Stochastic Clouds (1958)",
) -> str:
    """Mid-century avant-garde orchestral score: glissando vectors, dynamics clouds & time-grid."""
    mat = np.asarray(S_db, dtype=np.float64)
    st = html.escape(title)
    if mat.ndim != 2 or mat.size == 0:
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="{st}"><title>{st}</title></svg>'
    sub = _resample_log_y(mat, sr, 65.0, 4000.0, 18)
    fin = sub[np.isfinite(sub)]
    vmin = float(np.percentile(fin, 12)) if fin.size else -75.0
    vmax = float(np.max(fin)) if fin.size else 0.0
    thresh = vmin + 0.52 * (vmax - vmin)
    pl, pt, pw, ph = 52.0, 44.0, float(width - 78), float(height - 72)
    nr, nc = sub.shape
    grid_lines: list[str] = []
    for i in range(11):
        gx = pl + i * (pw / 10.0)
        grid_lines.append(f'<line x1="{gx:.1f}" y1="{pt:.1f}" x2="{gx:.1f}" y2="{pt + ph:.1f}" stroke="#d6d0c4" stroke-width="0.6"/>')
    for j in range(5):
        gy = pt + j * (ph / 4.0)
        grid_lines.append(f'<line x1="{pl:.1f}" y1="{gy:.1f}" x2="{pl + pw:.1f}" y2="{gy:.1f}" stroke="#d6d0c4" stroke-width="0.6"/>')
    marks: list[str] = []
    step_c = max(1, nc // 36)
    for r in range(nr):
        y = pt + ph - (r + 0.5) * (ph / nr)
        run_start = None
        for c in range(0, nc, step_c):
            v = sub[r, c]
            active = bool(np.isfinite(v) and v >= thresh)
            x = pl + (c / max(1, nc - 1)) * pw
            if active:
                norm = float(np.clip((v - thresh) / max(1e-6, vmax - thresh), 0.0, 1.0))
                if run_start is None:
                    run_start = (x, y, norm)
                if norm > 0.72:
                    marks.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{1.5 + 3.2 * norm:.1f}" fill="#141412" opacity="0.82"/>')
                else:
                    marks.append(f'<line x1="{x - 3:.1f}" y1="{y:.1f}" x2="{x + 3:.1f}" y2="{y - 2.0 * norm:.1f}" stroke="#8f211c" stroke-width="{0.8 + 1.4 * norm:.1f}"/>')
            elif run_start is not None:
                sx, sy, sn = run_start
                if x - sx > 12:
                    marks.append(f'<line x1="{sx:.1f}" y1="{sy:.1f}" x2="{x:.1f}" y2="{sy - 4.0 * sn:.1f}" stroke="#141412" stroke-width="{1.0 + 1.8 * sn:.1f}" stroke-linecap="round"/>')
                run_start = None
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{st}"><title>{st}</title>'
        f'<rect width="{width}" height="{height}" fill="#f6f3eb"/>'
        f'<text x="{pl}" y="25" font-family="Georgia,Palatino,serif" font-size="14" font-weight="700" fill="#141412">{st}</text>'
        f'<text x="{width - 26}" y="25" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="8.5" fill="#57534e">ff · mf · p — glissandi &amp; pitch clouds</text>'
        + "".join(grid_lines)
        + "".join(marks)
        + f'<rect x="{pl:.1f}" y="{pt:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="none" stroke="#141412" stroke-width="1.0"/>'
        + f'<text x="{pl - 6:.1f}" y="{pt + 8:.1f}" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="8" fill="#57534e">4 kHz</text>'
        + f'<text x="{pl - 6:.1f}" y="{pt + ph * 0.5 + 3:.1f}" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="8" fill="#57534e">500 Hz</text>'
        + f'<text x="{pl - 6:.1f}" y="{pt + ph:.1f}" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="8" fill="#57534e">65 Hz</text>'
        + f'<text x="{pl}" y="{height - 12}" font-family="ui-monospace,Consolas,monospace" font-size="8.5" fill="#57534e">0 s</text>'
        + f'<text x="{pl + pw}" y="{height - 12}" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="8.5" fill="#57534e">tempo →</text>'
        + "</svg>"
    )


def copperplate_engraving_svg(
    S_db: np.ndarray,
    *,
    sr: int = 16000,
    width: int = 860,
    height: int = 230,
    title: str = "Copperplate Burin Engraving (1850)",
) -> str:
    """19th-century scientific plate: energy-modulated horizontal burin hatching on vellum."""
    mat = np.asarray(S_db, dtype=np.float64)
    st = html.escape(title)
    if mat.ndim != 2 or mat.size == 0:
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="{st}"><title>{st}</title></svg>'
    sub = _resample_log_y(mat, sr, 70.0, 4200.0, 22)
    fin = sub[np.isfinite(sub)]
    vmin = float(np.percentile(fin, 10)) if fin.size else -75.0
    vmax = float(np.max(fin)) if fin.size else 0.0
    pl, pt, pw, ph = 34.0, 44.0, float(width - 68), float(height - 68)
    nr, nc = sub.shape
    c_step = max(1, nc // 64)
    strokes: list[str] = []
    for r in range(nr):
        y = pt + ph - (r + 0.5) * (ph / nr)
        for c in range(0, nc - c_step, c_step):
            v = sub[r, c]
            if not np.isfinite(v):
                continue
            norm = float(np.clip((v - vmin) / max(1e-6, vmax - vmin), 0.0, 1.0))
            if norm < 0.12:
                continue
            x0 = pl + (c / max(1, nc - 1)) * pw
            x1 = pl + ((c + c_step) / max(1, nc - 1)) * pw
            sw = 0.35 + 2.6 * (norm ** 1.4)
            strokes.append(f'<line x1="{x0:.1f}" y1="{y:.1f}" x2="{x1:.1f}" y2="{y:.1f}" stroke="#231c14" stroke-width="{sw:.2f}" stroke-linecap="butt"/>')
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{st}"><title>{st}</title>'
        f'<rect width="{width}" height="{height}" fill="#f2ebd9"/>'
        f'<rect x="14" y="10" width="{width - 28}" height="{height - 20}" fill="none" stroke="#3b2f22" stroke-width="1.2"/>'
        f'<rect x="18" y="14" width="{width - 36}" height="{height - 28}" fill="none" stroke="#3b2f22" stroke-width="0.5"/>'
        f'<text x="{width / 2:.1f}" y="33" text-anchor="middle" font-family="Georgia,Palatino,serif" font-size="13.5" font-weight="700" letter-spacing="0.8" fill="#231c14">{st}</text>'
        + "".join(strokes)
        + f'<text x="{width / 2:.1f}" y="{height - 16}" text-anchor="middle" font-family="Georgia,Palatino,serif" font-style="italic" font-size="9" fill="#4f4030">Fig. IV — Planche gravée au burin · échelle logarithmique</text>'
        + "</svg>"
    )


def teletype_strip_svg(
    signal: np.ndarray,
    *,
    width: int = 860,
    height: int = 190,
    title: str = "Oscillograph Paper Strip (1943)",
) -> str:
    """Sprocket-holed ivory chart paper with pale-red millimeter grid and blue fountain-pen trace."""
    y = np.asarray(signal, dtype=np.float64).ravel()
    st = html.escape(title)
    if y.size == 0:
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="{st}"><title>{st}</title></svg>'
    fin = y[np.isfinite(y)]
    peak = float(np.max(np.abs(fin))) if fin.size else 1.0
    if peak < 1e-12:
        peak = 1.0
    n_pts = min(420, y.size)
    idx = np.linspace(0, y.size - 1, n_pts, dtype=int)
    pl, pt, pw, ph = 32.0, 38.0, float(width - 64), float(height - 76)
    mid = pt + ph / 2.0
    pts = []
    for k, ii in enumerate(idx):
        val = 0.0 if not np.isfinite(y[ii]) else float(y[ii]) / peak
        xx = pl + (k / max(1, n_pts - 1)) * pw
        yy = mid - val * (ph * 0.42)
        pts.append(f"{xx:.1f},{yy:.1f}")
    grid: list[str] = []
    for i in range(0, int(pw) + 1, 20):
        grid.append(f'<line x1="{pl + i:.1f}" y1="{pt:.1f}" x2="{pl + i:.1f}" y2="{pt + ph:.1f}" stroke="#e2a7a1" stroke-width="0.6"/>')
    for j in range(0, int(ph) + 1, 16):
        grid.append(f'<line x1="{pl:.1f}" y1="{pt + j:.1f}" x2="{pl + pw:.1f}" y2="{pt + j:.1f}" stroke="#e2a7a1" stroke-width="0.6"/>')
    holes: list[str] = []
    for hx in range(28, width - 20, 26):
        holes.append(f'<circle cx="{hx}" cy="16" r="4.2" fill="#2c2a27"/>')
        holes.append(f'<circle cx="{hx}" cy="{height - 16}" r="4.2" fill="#2c2a27"/>')
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{st}"><title>{st}</title>'
        f'<rect width="{width}" height="{height}" fill="#fbf4e2"/>'
        + "".join(holes)
        + "".join(grid)
        + f'<line x1="{pl:.1f}" y1="{mid:.1f}" x2="{pl + pw:.1f}" y2="{mid:.1f}" stroke="#c96b63" stroke-width="0.9" stroke-dasharray="4 3"/>'
        + f'<polyline points="{" ".join(pts)}" fill="none" stroke="#16427a" stroke-width="1.35" stroke-linejoin="round"/>'
        + f'<text x="{pl}" y="{pt - 6}" font-family="ui-monospace,Consolas,monospace" font-size="9.5" font-weight="700" fill="#7a2a24">{st}</text>'
        + f'<text x="{width - pl}" y="{pt - 6}" text-anchor="end" font-family="ui-monospace,Consolas,monospace" font-size="8.5" fill="#7a2a24">CHART NO. 43-B · BLUE INK</text>'
        + "</svg>"
    )


def lissajous_scope_svg(
    signal: np.ndarray,
    *,
    delay_samples: int = 12,
    size: int = 280,
    title: str = "Lissajous CRT Vectorscope (1962)",
) -> str:
    """Phosphor CRT vectorscope plotting (x[n], x[n+d]) phase trajectory inside a graticule."""
    y = np.asarray(signal, dtype=np.float64).ravel()
    st = html.escape(title)
    if y.size <= delay_samples + 4:
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" role="img" aria-label="{st}"><title>{st}</title></svg>'
    d = max(1, min(delay_samples, y.size // 4))
    x0, x1 = y[:-d], y[d:]
    mask = np.isfinite(x0) & np.isfinite(x1)
    x0, x1 = x0[mask], x1[mask]
    peak = float(max(np.max(np.abs(x0)) if x0.size else 1.0, np.max(np.abs(x1)) if x1.size else 1.0, 1e-12))
    n_pts = min(650, x0.size)
    idx = np.linspace(0, max(0, x0.size - 1), n_pts, dtype=int)
    cx = size / 2.0
    cy = size / 2.0 + 6.0
    rad = size * 0.37
    pts = [f"{cx + (float(x0[i]) / peak) * rad:.1f},{cy - (float(x1[i]) / peak) * rad:.1f}" for i in idx]
    poly = " ".join(pts)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" width="{size}" height="{size}" role="img" aria-label="{st}"><title>{st}</title>'
        f'<rect width="{size}" height="{size}" rx="18" fill="#07130d"/>'
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad + 8:.1f}" fill="#0a1f14" stroke="#1f5c3a" stroke-width="2"/>'
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad * 0.66:.1f}" fill="none" stroke="#194a30" stroke-width="0.7" stroke-dasharray="3 3"/>'
        f'<line x1="{cx - rad:.1f}" y1="{cy:.1f}" x2="{cx + rad:.1f}" y2="{cy:.1f}" stroke="#1f5c3a" stroke-width="0.8"/>'
        f'<line x1="{cx:.1f}" y1="{cy - rad:.1f}" x2="{cx:.1f}" y2="{cy + rad:.1f}" stroke="#1f5c3a" stroke-width="0.8"/>'
        f'<text x="{cx + rad + 4:.1f}" y="{cy + 3:.1f}" font-family="ui-monospace,Consolas,monospace" font-size="7.5" fill="#4ade80">x[n]</text>'
        f'<text x="{cx + 4:.1f}" y="{cy - rad + 8:.1f}" font-family="ui-monospace,Consolas,monospace" font-size="7.5" fill="#4ade80">x[n+{d}]</text>'
        f'<polyline points="{poly}" fill="none" stroke="#22c55e" stroke-width="3.2" opacity="0.22" stroke-linejoin="round"/>'
        f'<polyline points="{poly}" fill="none" stroke="#86efac" stroke-width="1.2" opacity="0.92" stroke-linejoin="round"/>'
        f'<text x="{cx:.1f}" y="22" text-anchor="middle" font-family="ui-monospace,Consolas,monospace" font-size="10.5" font-weight="700" fill="#86efac">{st}</text>'
        + "</svg>"
    )
