"""Generate clean 1-to-1 gallery WebP figures for arXiv:1707.05902 Fig. 14 tangent-space validation.

Reads:
  - benchmarks/tangent/hop0.6/bond.csv
  - benchmarks/tangent/hop0.2/bond.csv

Writes (under docs/assets/benchmarks/shi_2018_ngs/):
  - repro_fig14_tangent_hop06.webp
  - repro_fig14_tangent_hop02.webp
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from docs.scripts.render_figure import render_figure_to_webp
from gaussianx import plotting

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "benchmarks" / "shi_2018_ngs"
LEVELS = 6


def _plot_hop(csv_path: Path, dst: Path, hop_label: str) -> None:
    frame = pd.read_csv(csv_path)
    g = frame["g"]

    with plotting.style():
        fig, (left, right) = plt.subplots(1, 2, figsize=(8.8, 3.8))

        for k in range(1, LEVELS + 1):
            left.plot(
                g,
                frame[f"exact_{k}"],
                color=plotting.GRAY,
                lw=0.85,
                label="exact levels" if k == 1 else None,
            )
        for name, label, color, marker in (
            ("tdvp", "linearized flow", plotting.BLUE, "o"),
            ("quasiparticle", "quasiparticle sums", plotting.RUST, "x"),
        ):
            columns = frame.filter(regex=rf"^{name}_\d")
            for k, key in enumerate(columns):
                left.plot(
                    g,
                    frame[key],
                    marker,
                    color=color,
                    mfc="none",
                    ms=4.0,
                    label=label if k == 0 else None,
                )
        left.set(
            xlabel=r"Coupling $g$",
            ylabel=r"Excitation energy $/\,\omega_b$",
            title=rf"(a) Excitation spectrum (${hop_label}$)",
        )
        left.legend(loc="upper left", fontsize=7.6)

        for levels, label, color, ls in (
            ((1, 2), "exact levels 1, 2", plotting.BLUE, "-"),
            ((3, 4), "levels 3, 4", plotting.RUST, "-"),
            (range(5, LEVELS + 1), f"levels 5, {LEVELS}", plotting.GRAY, "--"),
        ):
            for k in levels:
                right.plot(
                    g,
                    frame[f"captured_{k}"],
                    color=color,
                    ls=ls,
                    lw=1.25,
                    label=label if k == levels[0] else None,
                )
        right.legend(loc="lower left", fontsize=7.6)
        right.set(
            xlabel=r"Coupling $g$",
            ylabel=r"Weight in $\mathrm{span}\{\Psi,\,$tangent$\}$",
            ylim=(-0.02, 1.03),
            title=rf"(b) Tangent-space capture (${hop_label}$)",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = Path(tmpdir) / f"{dst.stem}.pdf"
            plotting.savepdf(fig, pdf_path)
            plt.close(fig)
            render_figure_to_webp(pdf_path, dst, dpi=220, max_width=1400)


def main() -> None:
    _plot_hop(
        BENCH_DIR / "hop0.6" / "bond.csv",
        ASSETS_DIR / "repro_fig14_tangent_hop06.webp",
        r"t = 0.6",
    )
    _plot_hop(
        BENCH_DIR / "hop0.2" / "bond.csv",
        ASSETS_DIR / "repro_fig14_tangent_hop02.webp",
        r"t = 0.2",
    )
    print(f"Rendered 2 tangent-space gallery figures to {ASSETS_DIR}")


if __name__ == "__main__":
    main()
