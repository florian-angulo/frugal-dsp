# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit & red-team tests for optional zero-matplotlib SVG helpers (`python/viz.py`)."""
from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
import viz  # noqa: E402


def _assert_valid_svg(svg_text: str) -> ET.Element:
    root = ET.fromstring(svg_text)
    assert root.tag.endswith("svg")
    return root


def test_all_five_svg_helpers_valid_xml() -> None:
    sr = 8000
    t = np.arange(sr // 2, dtype=np.float64) / sr
    sig = np.sin(2.0 * np.pi * 440.0 * t)
    S_db = np.linspace(-80.0, 0.0, 32 * 20).reshape(32, 20)
    hpcp = np.abs(np.sin(np.linspace(0, 2 * np.pi, 240)))
    f0 = np.full(20, 440.0)
    voiced = np.array([True] * 6 + [False] * 6 + [True] * 8)

    _assert_valid_svg(viz.waveshow_svg(sig, sr, title="A < B & C"))
    _assert_valid_svg(viz.specshow_svg(S_db, title="Spec"))
    _assert_valid_svg(viz.hpcp_polar_svg(hpcp, title="HPCP"))
    _assert_valid_svg(viz.curve_svg(f0, markers=[2, 10, 18], title="f0", unit=" Hz"))

    ov = viz.spec_f0_overlay_svg(S_db, sr, 512, f0_hz=f0, voiced=voiced, markers=[4, 15])
    root = _assert_valid_svg(ov)
    # 2 voiced runs -> 4 polylines (2 halo + 2 foreground), never 1 bridged polyline
    polylines = [el for el in root.iter() if el.tag.endswith("polyline")]
    assert len(polylines) == 4


def test_viz_edge_cases_empty_silent_nan() -> None:
    _assert_valid_svg(viz.waveshow_svg(np.array([]), 22050))
    _assert_valid_svg(viz.waveshow_svg(np.zeros(64), 22050))
    _assert_valid_svg(viz.specshow_svg(np.zeros((8, 8))))
    _assert_valid_svg(viz.specshow_svg(np.full((4, 4), np.nan)))
    _assert_valid_svg(viz.hpcp_polar_svg(np.zeros(12)))
    _assert_valid_svg(viz.curve_svg(np.array([np.nan, np.inf, 0.0]), markers=[-1, 999]))
