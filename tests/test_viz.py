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


def test_seven_specialized_analytical_viz_helpers() -> None:
    sr = 8000
    sig = np.concatenate([np.zeros(400), np.sin(2 * np.pi * 440 * np.arange(800) / sr), np.zeros(400)])
    S_h = np.linspace(-80.0, -5.0, 32 * 24).reshape(32, 24)
    S_p = np.linspace(-70.0, 0.0, 32 * 24).reshape(32, 24)
    fb = np.eye(16, 33)
    mfcc = np.linspace(-20.0, 20.0, 13 * 24).reshape(13, 24)
    delta = np.linspace(-3.0, 3.0, 13 * 24).reshape(13, 24)
    cqt = np.linspace(-60.0, 0.0, 36 * 20).reshape(36, 20)
    env = np.abs(np.sin(np.linspace(0, 6 * np.pi, 40)))

    _assert_valid_svg(viz.hpss_split_svg(S_h, S_p))
    _assert_valid_svg(viz.mel_filterbank_svg(fb, sr, 64))
    _assert_valid_svg(viz.mfcc_delta_svg(mfcc, delta=delta))
    _assert_valid_svg(viz.cqt_pitch_svg(cqt, fmin=65.4, bins_per_octave=12))
    _assert_valid_svg(viz.onset_beat_svg(env, onsets=[5, 15, 25], beats=[6, 16, 26], bpm=120.0))
    _assert_valid_svg(
        viz.spectral_descriptors_panel_svg(
            env * 1000.0, bandwidth=env * 200.0, rolloff=env * 2000.0, flatness=env, rms=env * 0.5
        )
    )
    _assert_valid_svg(viz.trim_bounds_svg(sig, sr, 400, 1200))
    for th in viz.THEMES:
        _assert_valid_svg(viz.frugal_signature_svg(sig, S_h, np.ones(240), sr=sr, hop_length=256, f0_hz=np.full(24, 440.0), theme=th))
    _assert_valid_svg(viz.ridgeline_svg(S_h, sr=sr))
    _assert_valid_svg(viz.hpss_risograph_svg(S_h, S_p, sr=sr))
    _assert_valid_svg(viz.phase_portrait_svg(sig, delay=8, theme="phosphor"))
    _assert_valid_svg(viz.radial_spectrogram_svg(S_h, theme="phosphor"))
    _assert_valid_svg(viz.piano_roll_engraving_svg(S_h, sr=sr))
    _assert_valid_svg(viz.seismograph_drum_svg(sig))
    _assert_valid_svg(viz.halftone_woodcut_svg(S_h, sr=sr))
    _assert_valid_svg(viz.cymatics_mandala_svg(np.ones(240)))
    _assert_valid_svg(viz.optical_soundtrack_svg(sig))
    _assert_valid_svg(viz.radar_sonar_svg(S_h))
    _assert_valid_svg(viz.punch_card_ibm_svg(S_h, sr=sr))
    _assert_valid_svg(viz.stained_glass_voronoi_svg(S_h, sr=sr))
