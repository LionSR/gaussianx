"""Render split 1-to-1 gallery WebP figures for Sala et al. (arXiv:1805.05190) Figs. 2 & 3.

Reads the saved full-scale N = 100 electric-flux trajectories from
``benchmarks/lgt/fig2_3_u1_dynamics.csv`` and renders two separate spacious figures:
  - ``docs/assets/benchmarks/sala_2018_lgt/repro_fig2_u1_static_string.webp`` (1x3)
  - ``docs/assets/benchmarks/sala_2018_lgt/repro_fig3_u1_free_string.webp`` (2x3)
"""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.figure import Figure

matplotlib.use("Agg")

from docs.scripts.render_figure import render_figure_to_webp
from gaussianx import plotting

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
ASSET_DIR = REPO / "docs" / "assets" / "benchmarks" / "sala_2018_lgt"

REGIMES = [
    ("m0_g0", r"$m = 0,\; g = 0$"),
    ("m0.1_g1", r"$m = 0.1,\; g = 1$"),
    ("m3_g3.5", r"$m = 3,\; g = 3.5$"),
]


def _load_flux_grids() -> tuple[list[float], list[int], dict[tuple[str, str], np.ndarray]]:
    with (HERE / "fig2_3_u1_dynamics.csv").open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    ts = sorted({float(r["t"]) for r in rows})
    links = sorted({int(r["link"]) for r in rows})
    t_idx = {t: i for i, t in enumerate(ts)}
    l_idx = {lk: i for i, lk in enumerate(links)}

    fields = ("flux_static", "flux_free_int", "flux_free_bare")
    grids: dict[tuple[str, str], np.ndarray] = {
        (tag, field): np.zeros((len(links), len(ts)), dtype=np.float64)
        for tag, _ in REGIMES
        for field in fields
    }
    for r in rows:
        tag = r["regime"]
        li = l_idx[int(r["link"])]
        ti = t_idx[float(r["t"])]
        for field in fields:
            grids[(tag, field)][li, ti] = float(r[field])
    return ts, links, grids


def _save_fig_to_webp(fig: Figure, dst_name: str, *, dpi: int = 220, max_width: int = 1400) -> Path:
    with tempfile.TemporaryDirectory() as tmpdir:
        pdf_path = Path(tmpdir) / "fig.pdf"
        plotting.savepdf(fig, pdf_path)
        return render_figure_to_webp(
            pdf_path, ASSET_DIR / dst_name, dpi=dpi, max_width=max_width
        )


@plotting.style()
def render_fig2_static(ts: list[float], links: list[int], grids: dict[tuple[str, str], np.ndarray]) -> Path:
    fig = Figure(figsize=(10.2, 3.25))
    axes = fig.subplots(1, 3, sharex=True, sharey=True)
    cmap = plotting.signed_colors()["cmap"]
    panel_tags = ["(a)", "(b)", "(c)"]

    im = None
    for ci, (tag, col_title) in enumerate(REGIMES):
        ax = axes[ci]
        mat = grids[(tag, "flux_static")]
        im = ax.imshow(
            np.clip(mat, -1.0, 1.0),
            aspect="auto",
            origin="upper",
            extent=[ts[0], ts[-1], links[-1], links[0]],
            cmap=cmap,
            vmin=-1.0,
            vmax=1.0,
        )
        ax.set_title(f"{panel_tags[ci]} {col_title}", fontsize=9.5)
        ax.set_xlabel(r"$t\varepsilon$")
        if ci == 0:
            ax.set_ylabel("Static string (int. vac.)\nlink $n$", fontsize=8.8)

    if im is not None:
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.88, pad=0.02)
        cbar.set_label(r"$\langle L_n \rangle$ (clamped to $[-1, 1]$)", fontsize=8.5)

    return _save_fig_to_webp(fig, "repro_fig2_u1_static_string.webp")


@plotting.style()
def render_fig3_free(ts: list[float], links: list[int], grids: dict[tuple[str, str], np.ndarray]) -> Path:
    fig = Figure(figsize=(10.2, 5.75))
    axes = fig.subplots(2, 3, sharex=True, sharey=True)
    cmap = plotting.signed_colors()["cmap"]
    row_specs = [
        ("flux_free_int", "Interacting vacuum\nlink $n$", ["(a)", "(b)", "(c)"]),
        ("flux_free_bare", "Bare vacuum\nlink $n$", ["(d)", "(e)", "(f)"]),
    ]

    im = None
    for ri, (field_key, ylabel, ptags) in enumerate(row_specs):
        for ci, (tag, col_title) in enumerate(REGIMES):
            ax = axes[ri, ci]
            mat = grids[(tag, field_key)]
            im = ax.imshow(
                np.clip(mat, -1.0, 1.0),
                aspect="auto",
                origin="upper",
                extent=[ts[0], ts[-1], links[-1], links[0]],
                cmap=cmap,
                vmin=-1.0,
                vmax=1.0,
            )
            title = f"{ptags[ci]} {col_title}" if ri == 0 else ptags[ci]
            ax.set_title(title, fontsize=9.5)
            if ci == 0:
                ax.set_ylabel(ylabel, fontsize=8.8)
            if ri == 1:
                ax.set_xlabel(r"$t\varepsilon$")

    if im is not None:
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.72, pad=0.02)
        cbar.set_label(r"$\langle L_n \rangle$ (clamped to $[-1, 1]$)", fontsize=8.5)

    return _save_fig_to_webp(fig, "repro_fig3_u1_free_string.webp")


def main() -> None:
    ts, links, grids = _load_flux_grids()
    outs = [
        render_fig2_static(ts, links, grids),
        render_fig3_free(ts, links, grids),
    ]
    for p in outs:
        print(f"Wrote {p.relative_to(REPO)} ({p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
