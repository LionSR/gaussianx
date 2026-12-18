"""Gallery image of the dressed-bond spectra (arXiv:1707.05902, Fig. 14)."""

import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from gaussianx import plotting

LEVELS = 6


def plot(frame: pd.DataFrame, dst: Path, hop_label: str) -> None:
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
            plotting.render_webp(pdf_path, dst, dpi=220, max_width=1400)


if __name__ == "__main__":
    data, hop, path = sys.argv[1:]
    plot(pd.read_csv(data), Path(path), f"t = {hop}")
