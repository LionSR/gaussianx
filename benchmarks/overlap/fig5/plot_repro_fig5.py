"""Plot a clean standalone 1-to-1 VarGaussX reproduction of Shi, Demler & Cirac (1707.05902) Fig. 5.

Computes the four N = 50 LLP vacuum-injection polaron spectral functions (Holstein g = 0.5, 1.0
at k = 0; SSH g = 0.5 at k = 0 and g = 1.0 at k = 0.88) using ``benchmarks.overlap.spectrum``
and renders a standalone 1x2 figure in ``vargaussx.plotting.style()`` matching Fig. 5(a–b).
"""

from __future__ import annotations

from pathlib import Path

import jax
import matplotlib.pyplot as plt

from benchmarks.overlap import spectrum
from vargaussx import operator, plotting, vqs

HERE = Path(__file__).resolve().parent


def _compute_spectrum(H: operator.Polaron, n: int = 50, stride: int = 4):
    vacuum = vqs.BosonGaussian.vacuum(n)
    y = spectrum.trajectory(vacuum, H, stride)
    w, _, A = spectrum.transform(y.C, eta=spectrum.ETA)
    return w, A


def main() -> None:
    with jax.enable_x64():
        w_hb, A_hb = _compute_spectrum(operator.Polaron(0.0, 0.5))
        w_hr, A_hr = _compute_spectrum(operator.Polaron(0.0, 1.0))
        w_sb, A_sb = _compute_spectrum(operator.Polaron(0.0, 0.5, ssh=True))
        w_sr, A_sr = _compute_spectrum(operator.Polaron(0.88, 1.0, ssh=True))

    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.95), sharex=True)
        mask = (w_hb >= -4.0) & (w_hb <= 0.0)

        # (a) Holstein (k = 0)
        ax = axes[0]
        ax.axhline(0.0, color=plotting.GRAY, linewidth=0.55)
        ax.plot(w_hb[mask], A_hb[mask], color=plotting.BLUE, label=r"$g=0.5,\; k=0$")
        ax.plot(
            w_hr[mask],
            A_hr[mask],
            color=plotting.RUST,
            linestyle="-.",
            label=r"$g=1.0,\; k=0$",
        )
        ax.set(
            title=r"(a) 1D Holstein ($N=50,\; \omega_0=0.5\,t_0$)",
            xlabel=r"$\omega/t_0$",
            ylabel=r"$t_0\,A(\omega)$",
            xlim=(-4.0, 0.0),
            xticks=[-4, -3, -2, -1, 0],
        )
        ax.legend(loc="upper right")

        # (b) SSH (k = 0 for g = 0.5, k = 0.88 for g = 1.0)
        ax = axes[1]
        ax.axhline(0.0, color=plotting.GRAY, linewidth=0.55)
        ax.plot(w_sb[mask], A_sb[mask], color=plotting.BLUE, label=r"$g=0.5,\; k=0$")
        ax.plot(
            w_sr[mask],
            A_sr[mask],
            color=plotting.RUST,
            linestyle="-.",
            label=r"$g=1.0,\; k=0.88$",
        )
        ax.set(
            title=r"(b) 1D SSH ($N=50,\; \omega_0=0.5\,t_0$)",
            xlabel=r"$\omega/t_0$",
            ylabel=r"$t_0\,A(\omega)$",
            xlim=(-4.0, 0.0),
            xticks=[-4, -3, -2, -1, 0],
        )
        ax.legend(loc="upper right")

        plotting.savepdf(fig, HERE / "fig5_spectra.pdf")
        plt.close(fig)


if __name__ == "__main__":
    main()
