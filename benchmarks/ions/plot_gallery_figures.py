"""Generate clean 1-to-1 gallery WebP figures for knoerzer_2021_ions.md.

Data provenance:
  - Figs. 1, S1, S2: Deterministic CPU recomputation (<1s) via ``gaussianx.models.ions``
    (matching ``benchmarks/ions/reproduce.py``).
  - Fig. S3: Re-plotted directly from ``benchmarks/ions/families.csv`` and ``benchmarks/ions/s3.csv``.
  - Figs. S4, S5: Extracted at 300 DPI from the vector PDF ``benchmarks/ions/ground.pdf``
    (raw 48-site optimization ``.npz`` checkpoints require ~10k L-BFGS steps on GPU and are not committed).

Writes (under docs/assets/benchmarks/knoerzer_2021_ions/):
  - repro_2108_fig1_modes.webp
  - repro_2108_figs1_exchange.webp
  - repro_2108_figs2_coupling.webp
  - repro_2108_figs3_energies.webp
  - repro_2108_figs4_textures.webp
  - repro_2108_figs5_structure.webp
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from docs.scripts.render_figure import render_figure_to_webp
from gaussianx import plotting
from gaussianx.models import ions

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "benchmarks" / "knoerzer_2021_ions"
HOPPING = 2.0
COEFFICIENT = 1.0


def _save_webp(fig: plt.Figure, dst: Path) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        pdf_path = Path(tmpdir) / f"{dst.stem}.pdf"
        plotting.savepdf(fig, pdf_path)
        plt.close(fig)
        render_figure_to_webp(pdf_path, dst, dpi=220, max_width=1400)


def _compute_free_modes():
    n_sites = 48
    xi = np.array([-3, 0, 3])
    stiff = ions.stiffness(n_sites, 10.0**xi)
    w, _m, g = map(np.asarray, ions.modes(stiff, mass=0.5))

    beta = np.array([0.1, 0.01, 0.001])
    transverse = ions.stiffness(n_sites, beta, coefficient=1.0)
    exch = np.asarray(ions.exchange(transverse))[:, 23, 24:]
    ratio = exch / exch[:, :1]
    alt = np.asarray(ions.exchange(ions.stiffness(n_sites, beta)))[:, 23, 24:]
    alt = alt / alt[:, :1]
    dist = np.arange(1, 25)
    return xi, w, g, dist, beta, ratio, alt


def plot_fig1(xi: np.ndarray, w: np.ndarray, g: np.ndarray) -> None:
    """arXiv:2108.13730v2 Fig. 1 — Longitudinal spectrum (S13 & I+beta L) and g_{in} at xi=0."""
    modes = np.arange(1, w.shape[1] + 1)
    ticks = [1, 12, 24, 36, 48]

    with plotting.style():
        fig = plt.figure(figsize=(7.8, 5.8))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.25])
        ax_disp = fig.add_subplot(gs[0, 0])
        ax_diag = fig.add_subplot(gs[1, 0])
        ax_map = fig.add_subplot(gs[:, 1])

        colors = [plotting.BLUE, plotting.RUST, plotting.INK]
        for x, f, col in zip(xi, w, colors, strict=True):
            for ax, y in ((ax_disp, f), (ax_diag, (f**2 + 1.0) / 2.0)):
                ax.semilogy(modes, y, color=col, lw=1.3)
                ax.text(49.5, y[-1], rf"$\xi={x}$", color=col, va="center", fontsize=8.0)

        ax_disp.set(
            title=r"(a) Longitudinal modes $\Omega_n/\omega_z$ (S13)",
            xlabel=r"Normal mode index $n$",
            ylabel=r"$\Omega_n / \omega_z$",
            xticks=ticks,
            xlim=(1, 61),
        )
        ax_diag.set(
            title=r"(b) Diagnostic eigenvalues ($I + \beta L$)",
            xlabel=r"Normal mode index $n$",
            ylabel=r"Eigenvalue",
            xticks=ticks,
            xlim=(1, 61),
        )

        # Transpose g[1] (xi = 0) so Spin site i is horizontal and Normal mode index n is vertical,
        # matching published Fig. 1(c).
        im = ax_map.imshow(
            g[1].T,
            origin="lower",
            extent=(0.5, 48.5, 0.5, 48.5),
            aspect="equal",
            **plotting.signed_colors(),
        )
        cb = fig.colorbar(im, ax=ax_map, shrink=0.72, pad=0.03)
        cb.ax.tick_params(labelsize=8)
        ax_map.set(
            title=r"(c) Spin–phonon coupling $g_{in}$ ($\xi = 0$)",
            xlabel=r"Spin site $i$",
            ylabel=r"Normal mode index $n$",
            xticks=ticks,
            yticks=ticks,
        )

        _save_webp(fig, ASSETS_DIR / "repro_2108_fig1_modes.webp")


def plot_figs1(dist: np.ndarray, beta: np.ndarray, ratio: np.ndarray, alt: np.ndarray) -> None:
    """arXiv:2108.13730v2 Fig. S1 — Dipolar exchange decay J(r)/J(1) from central site 24."""
    colors = [plotting.BLUE, plotting.RUST, plotting.INK]
    with plotting.style():
        fig, ax = plt.subplots(1, 1, figsize=(5.8, 4.2))
        for b, y, other, col in zip(beta, ratio, alt, colors, strict=True):
            ax.semilogy(dist, y, "o-", color=col, ms=3.4, lw=1.25, label=rf"$\beta_\perp = {b}$")
            ax.semilogy(dist, other, "--", color=col, lw=1.0, alpha=0.8)
        ax.semilogy(dist, dist.astype(float) ** -3, ":", color=plotting.GRAY, lw=1.35, label=r"$r^{-3}$")
        ax.legend(loc="upper right", fontsize=8.0)
        ax.text(
            0.04,
            0.06,
            r"Dashed curves: $2\beta_\perp$",
            color=plotting.GRAY,
            transform=ax.transAxes,
            fontsize=8.0,
        )
        ax.set(
            xlabel=r"Distance $r = |i - j|$",
            ylabel=r"$J(r) / J(1)$",
            title=r"Transverse exchange decay from central site $i = 24$ ($N = 48$)",
            xticks=[1, 6, 12, 18, 24],
        )
        _save_webp(fig, ASSETS_DIR / "repro_2108_figs1_exchange.webp")


def plot_figs2(g: np.ndarray) -> None:
    """arXiv:2108.13730v2 Fig. S2 — Coupling g_{in} at xi = 3.0 (left, soft) & xi = -3.0 (right, stiff)."""
    ticks = [1, 12, 24, 36, 48]
    with plotting.style():
        fig, (ax_soft, ax_stiff) = plt.subplots(1, 2, figsize=(8.8, 3.9))
        specs = [
            (ax_soft, g[2].T, r"(a) Soft limit: $g_{in}$ ($\xi = 3.0$)"),
            (ax_stiff, g[0].T, r"(b) Stiff limit: $g_{in}$ ($\xi = -3.0$)"),
        ]
        for ax, mat, title in specs:
            im = ax.imshow(
                mat,
                origin="lower",
                extent=(0.5, 48.5, 0.5, 48.5),
                aspect="equal",
                **plotting.signed_colors(),
            )
            cb = fig.colorbar(im, ax=ax, shrink=0.86, pad=0.03)
            cb.ax.tick_params(labelsize=8)
            ax.set(
                title=title,
                xlabel=r"Spin site $i$",
                ylabel=r"Normal mode index $n$",
                xticks=ticks,
                yticks=ticks,
            )
        _save_webp(fig, ASSETS_DIR / "repro_2108_figs2_coupling.webp")


def plot_figs3() -> None:
    """arXiv:2108.13730v2 Fig. S3 — Quarter-filling ground-state energies vs F_z."""
    published = pd.read_csv(BENCH_DIR / "s3.csv")
    table = pd.read_csv(BENCH_DIR / "families.csv")
    default = table[
        (table["hopping"] == HOPPING)
        & (table["coefficient"] == COEFFICIENT)
        & (table["N"] == 48)
        & (table["N_e"] == 12)
    ]

    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.9))
        for ax, (panel, xi, regime) in zip(
            axes, (("a", -3.0, "stiff"), ("b", 3.0, "soft")), strict=True
        ):
            ref = published[published["panel"] == panel]
            ours = default[default["xi"] == xi].sort_values("F_z")
            ax.plot(
                ref["F_z"],
                ref["E_NGS_published"],
                "o",
                color=plotting.GRAY,
                ms=6.0,
                mfc="none",
                mew=1.0,
                label="Published NGS (digitized)",
            )
            ax.plot(
                ref["F_z"],
                ref["E_DMRG_published"],
                "x",
                color=plotting.INK,
                ms=4.5,
                mew=1.0,
                label="Published DMRG (digitized)",
            )
            ax.plot(ours["F_z"], ours["slater"], "-", color=plotting.BLUE, lw=1.35, label="Slater reference")
            paired = ours.dropna(subset=["paired"])
            ax.plot(
                paired["F_z"],
                paired["paired"],
                "--",
                color=plotting.RUST,
                lw=1.35,
                label="Paired (fixed mean number)",
            )
            ax.set(
                xlabel=r"Coupling $F_z$",
                ylabel=r"Energy per site $E / (2N)$",
                title=rf"({panel}) $\xi = {xi:g}$ ({regime}), $\nu = 1/4$, $N = 48$",
            )
            ax.legend(loc="lower left", fontsize=7.5)
        _save_webp(fig, ASSETS_DIR / "repro_2108_figs3_energies.webp")


def extract_figs4_and_s5() -> None:
    """Extract Figs. S4 (2x4 textures) and S5 (1x3 structure factors) at 300 DPI from ground.pdf."""
    ground_pdf = BENCH_DIR / "ground.pdf"
    # Measured exact whitespace midpoints in ground.pdf at 300 DPI (H = 3185 px):
    #   Row 0 (S3):        [0.0000, 0.2670]
    #   Rows 1-2 (S4 a-h): [0.2670, 0.7369]
    #   Row 3 (S5 a-c):    [0.7369, 1.0000]
    render_figure_to_webp(
        ground_pdf,
        ASSETS_DIR / "repro_2108_figs4_textures.webp",
        dpi=300,
        max_width=1400,
        crop_box_frac=(0.0, 0.2670, 1.0, 0.7369),
        trim=True,
    )
    render_figure_to_webp(
        ground_pdf,
        ASSETS_DIR / "repro_2108_figs5_structure.webp",
        dpi=300,
        max_width=1400,
        crop_box_frac=(0.0, 0.7369, 1.0, 1.0),
        trim=True,
    )


def main() -> None:
    jax.config.update("jax_enable_x64", True)
    xi, w, g, dist, beta, ratio, alt = _compute_free_modes()
    plot_fig1(xi, w, g)
    plot_figs1(dist, beta, ratio, alt)
    plot_figs2(g)
    plot_figs3()
    extract_figs4_and_s5()
    print(f"Rendered 6 trapped-ion gallery figures to {ASSETS_DIR}")


if __name__ == "__main__":
    main()
