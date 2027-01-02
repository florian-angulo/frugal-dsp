# SPDX-License-Identifier: AGPL-3.0-or-later
"""Generate `docs/viz_showcase.html` — interactive zero-CDN gallery showcasing 3 real viz plots per theme (all 8 THEMES + special geometries)."""
from __future__ import annotations

import html
import pathlib
import sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
import generate_viz_gallery as gen  # noqa: E402
import viz  # noqa: E402


def main() -> None:
    sr, n_fft, hop = 16000, 1024, 256
    sig, f0_t, voiced_t, beat_samples = gen._synthesize_musical_phrase(sr=sr, dur=2.4)
    mag = gen._stft_mag(sig, n_fft=n_fft, hop=hop)
    power = mag * mag
    n_bins, n_frames = mag.shape
    S_db = np.maximum(10.0 * np.log10(np.maximum(power, 1e-10) / max(1e-10, float(np.max(power)))), -80.0)
    fc = np.clip(np.arange(n_frames) * hop + n_fft // 2, 0, len(sig) - 1)
    f0_f, v_f = f0_t[fc], voiced_t[fc]
    beats = [min(n_frames - 1, b // hop) for b in beat_samples]

    # HPSS for Risograph
    H_e = np.median(sliding_window_view(np.pad(mag, ((0, 0), (8, 8)), mode="edge"), 17, axis=1), axis=-1)
    P_e = np.median(sliding_window_view(np.pad(mag, ((8, 8), (0, 0)), mode="edge"), 17, axis=0), axis=-1)
    denom = H_e**2 + P_e**2 + 1e-12
    S_h_db = np.maximum(10.0 * np.log10(np.maximum((mag * (H_e**2 / denom)) ** 2, 1e-10) / float(np.max(power))), -80.0)
    S_p_db = np.maximum(10.0 * np.log10(np.maximum((mag * (P_e**2 / denom)) ** 2, 1e-10) / float(np.max(power))), -80.0)

    # Continuous S1 HPCP
    hpcp = np.zeros(240)
    for f, v in zip(f0_f, v_f):
        if v and f > 0:
            b = ((1200.0 * np.log2(f / 220.0)) % 1200.0) / 5.0
            d = np.minimum(np.abs(np.arange(240) - b), 240.0 - np.abs(np.arange(240) - b))
            hpcp += np.exp(-0.5 * (d / 2.2) ** 2)

    buttons: list[str] = []
    panels: list[str] = []

    for idx, (tkey, tmeta) in enumerate(viz.THEMES.items()):
        active = "true" if idx == 0 else "false"
        hidden = "" if idx == 0 else " hidden"
        buttons.append(
            f'<button type="button" class="tab" data-tab="{tkey}" aria-pressed="{active}">{html.escape(tkey)}</button>'
        )
        sig_svg = viz.frugal_signature_svg(
            sig, S_db, hpcp, sr=sr, hop_length=hop, f0_hz=f0_f, voiced=v_f, beats=beats,
            theme=tkey, title=f"frugal-dsp — {tkey} (Acoustic Portrait)"
        )
        phase_svg = viz.phase_portrait_svg(sig[:4000], delay=9, theme=tkey, title=f"Phase Portrait ({tkey})")
        radial_svg = viz.radial_spectrogram_svg(S_db, theme=tkey, title=f"Radial Vinyl ({tkey})")
        panels.append(
            f'<section class="panel" id="panel-{tkey}"{hidden}>'
            f'<div class="meta-bar"><strong>theme="{html.escape(tkey)}"</strong> · {html.escape(str(tmeta["label"]))}</div>'
            f'<div class="hero-svg">{sig_svg}</div>'
            f'<div class="pair"><div class="box">{phase_svg}</div><div class="box">{radial_svg}</div></div>'
            "</section>"
        )

    # Extra tab: Special Geometries (Ridgeline + Swiss Risograph)
    buttons.append('<button type="button" class="tab" data-tab="special" aria-pressed="false">ridgeline &amp; risograph</button>')
    ridge = viz.ridgeline_svg(S_db, sr=sr)
    riso = viz.hpss_risograph_svg(S_h_db, S_p_db, sr=sr)
    panels.append(
        '<section class="panel" id="panel-special" hidden>'
        '<div class="meta-bar"><strong>Non-rectangular &amp; overprint geometries</strong> · 100% pure-vector Ridgeline &amp; subtractive Swiss Risograph HPSS</div>'
        f'<div class="hero-svg">{ridge}</div>'
        f'<div class="hero-svg" style="margin-top:14px">{riso}</div>'
        "</section>"
    )

    # Extra tab: Vintage & Unclassifiable (Piano Roll 1905, Seismograph 1890, Halftone 1930, Chladni 1787)
    buttons.append('<button type="button" class="tab" data-tab="vintage" aria-pressed="false">vintage &amp; unclassifiable</button>')
    proll = viz.piano_roll_engraving_svg(S_db, sr=sr)
    seismo = viz.seismograph_drum_svg(sig)
    halftone = viz.halftone_woodcut_svg(S_db, sr=sr)
    chladni = viz.cymatics_mandala_svg(hpcp)
    panels.append(
        '<section class="panel" id="panel-vintage" hidden>'
        '<div class="meta-bar"><strong>Vintage &amp; Unclassifiable Acoustic Prints</strong> · 1905 Player-Piano Roll · 1890 Marey Kymograph · 1930 Halftone Woodcut · 1787 Chladni Plate</div>'
        f'<div class="hero-svg">{proll}</div>'
        f'<div class="hero-svg" style="margin-top:14px">{seismo}</div>'
        f'<div class="hero-svg" style="margin-top:14px">{halftone}</div>'
        f'<div class="pair"><div class="box">{chladni}</div></div>'
        "</section>"
    )

    # Extra tab: Experimental & Surreal (35mm Cinema 1927, PPI Sonar 1955, IBM Punch Card 1964, Art Deco Stained Glass)
    buttons.append('<button type="button" class="tab" data-tab="surreal" aria-pressed="false">experimental &amp; surreal</button>')
    film = viz.optical_soundtrack_svg(sig)
    sonar = viz.radar_sonar_svg(S_db)
    punch = viz.punch_card_ibm_svg(S_db, sr=sr)
    glass = viz.stained_glass_voronoi_svg(S_db, sr=sr)
    panels.append(
        '<section class="panel" id="panel-surreal" hidden>'
        '<div class="meta-bar"><strong>Experimental &amp; Surreal Acoustic Artifacts</strong> · 1927 35mm Optical Film · 1955 Submarine PPI Sonar · 1964 IBM 029 Punch Card · Art Deco Stained Glass</div>'
        f'<div class="hero-svg">{film}</div>'
        f'<div class="hero-svg" style="margin-top:14px">{punch}</div>'
        f'<div class="hero-svg" style="margin-top:14px">{glass}</div>'
        f'<div class="pair"><div class="box">{sonar}</div></div>'
        "</section>"
    )

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>frugal-dsp — Orthogonal Visual Themes Showcase</title>
<style>
  :root {{
    --bg: #f6f4ee; --surface: #fcfbf7; --ink: #141412; --muted: #4a4740;
    --accent: #134e4a; --border: #cbc5b8; --border-strong: #1f1e1b;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: var(--bg); color: var(--ink); font-family: system-ui, -apple-system, "Segoe UI", sans-serif; line-height: 1.5; }}
  header, main {{ max-width: 1020px; margin: 0 auto; padding: 1.25rem 1rem; }}
  header {{ border-bottom: 1px solid var(--border-strong); }}
  h1 {{ margin: 0 0 .25rem; font-family: "Iowan Old Style", Palatino, Charter, Georgia, serif; font-size: 1.75rem; }}
  .sub {{ margin: 0 0 1rem; color: var(--muted); font-size: .9rem; }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .tab {{
    padding: 6px 11px; border: 1px solid var(--border-strong); border-radius: 2px;
    background: var(--surface); color: var(--ink); cursor: pointer;
    font-family: ui-monospace, Consolas, monospace; font-size: .8rem; font-weight: 600;
  }}
  .tab[aria-pressed="true"] {{ background: var(--ink); color: var(--bg); }}
  .tab:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}
  .meta-bar {{
    margin: .25rem 0 .85rem; padding: .5rem .75rem; border-left: 3px solid var(--accent);
    background: var(--surface); font-family: ui-monospace, Consolas, monospace; font-size: .82rem; color: var(--muted);
  }}
  .meta-bar strong {{ color: var(--ink); }}
  .hero-svg svg, .box svg {{ display: block; width: 100%; height: auto; border: 1px solid var(--border); }}
  .pair {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 14px; margin-top: 14px; }}
  @media (prefers-reduced-motion: reduce) {{ * {{ transition: none !important; }} }}
</style>
</head>
<body>
<header>
  <h1>frugal-dsp — 12 Orthogonal Visual Styles Showcase</h1>
  <p class="sub">Zero <code>matplotlib</code> · 3 real plots per theme (Acoustic Portrait + Takens Phase Portrait + Radial Vinyl Spectrogram) + Ridgeline &amp; Swiss Risograph.</p>
  <nav class="tabs" aria-label="Visual themes">{"".join(buttons)}</nav>
</header>
<main>{"".join(panels)}</main>
<script>
const tabs = document.querySelectorAll(".tab");
const panels = document.querySelectorAll(".panel");
tabs.forEach(btn => btn.addEventListener("click", () => {{
  const id = btn.dataset.tab;
  tabs.forEach(b => b.setAttribute("aria-pressed", String(b === btn)));
  panels.forEach(p => p.hidden = (p.id !== "panel-" + id));
}}));
</script>
</body>
</html>
"""
    out = ROOT / "docs" / "viz_showcase.html"
    out.write_text(page, encoding="utf-8", newline="\n")
    print(f"Wrote {out} ({out.stat().st_size // 1024} KiB)")


if __name__ == "__main__":
    main()
