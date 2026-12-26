"""Redraw published curves for the open-problem pages.

The CSV files hold values read from the vector figures of the cited papers:
etrych_width.csv (arXiv:2508.06493v2, Fig. 2), yan_width.csv and yan_resolution.csv
(arXiv:1904.02685v3, Fig. 3B), dodge_conductivity.csv (arXiv:2210.01114v4, Fig. 4), and zhang_tc.csv
(arXiv:2203.07380v5, Fig. 1).

The website draws two more tables itself (docs/gallery.yml): bornet_squeezing.csv, read from Fig. A2 of
arXiv:2303.08053, and guo_total_spin.csv. The column `measured` of the latter is the released data of
arXiv:2603.27627, Fig. 1g; `model` is the calculation in https://github.com/LionSR/physics
(reproductions/guo-2026-dicke).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from gaussianx import plotting

HERE = Path(__file__).parent
ASSETS = HERE.parents[1] / "docs/assets/open_problems"


def points(ax, x, y, rows, **kwargs):
    if rows.empty:
        raise ValueError("No rows match this series.")
    ax.errorbar(rows[x], rows[y], yerr=rows[["err_lo", "err_hi"]].T.to_numpy(),
                fmt="o", elinewidth=0.7, **kwargs)


def polaron_width():
    fig, (left, right) = plt.subplots(1, 2, figsize=(7, 2.9))
    yan = pd.read_csv(HERE / "yan_width.csv").query("inv_kna_peak == -0.3")
    points(left, "t_over_tc", "width_over_en", yan, color=plotting.INK)
    band = pd.read_csv(HERE / "yan_resolution.csv")
    left.fill_between(band.t_over_tc, band.half_width_over_en, color=plotting.GRAY, alpha=0.2, lw=0,
                      label="Resolution")
    left.legend(loc="upper left")
    left.axvline(1, color=plotting.GRAY, lw=0.7, ls=":")
    left.set(title=r"Yan et al., peak $1/k_na=-0.3$", xlabel=r"Local $T/T_c$",
             ylabel=r"Half width $\hbar\Gamma/E_n$", xlim=(0, 2.7), ylim=(0, 4.8))
    etrych = pd.read_csv(HERE / "etrych_width.csv")
    baths = {"BEC": (r"$T<0.1\,T_c$", plotting.BLUE), "near Tc": (r"$T\approx T_c$", plotting.GOLD),
             "thermal": (r"$T\approx 4\,T_c$", plotting.RUST)}
    for bath, (label, color) in baths.items():
        points(right, "inv_kna", "width_over_en", etrych[etrych.bath == bath], color=color, label=label)
    right.axvline(-0.3, color=plotting.GRAY, lw=0.7, ls=":")
    right.set(title="Etrych et al.", xlabel=r"$1/k_na$", ylim=(0, 1.2))
    right.legend()
    return fig


def photoexcited_conductivity():
    rows = pd.read_csv(HERE / "dodge_conductivity.csv")
    styles = {"P_exp": ("Exponential profile", plotting.BLUE),
              "P_sat": ("Saturating profile", plotting.RUST)}
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.9))
    for ax, part in zip(axes, ("real", "imaginary"), strict=True):
        for profile, (label, color) in styles.items():
            data = rows.query("part == @part and profile == @profile and kind == 'data'")
            if data.empty:
                raise ValueError("No rows match this series.")
            ax.plot(data.energy_mev, data.sigma_s_per_mohm_cm, "o", color=color, label=label)
        fit = rows.query("part == @part and profile == 'equilibrium'")
        ax.plot(fit.energy_mev, fit.sigma_s_per_mohm_cm, color=plotting.GRAY, label="Equilibrium (fit)")
        ax.axhline(0, color=plotting.GRAY, lw=0.55)
        ax.set(xscale="log", xlabel="Photon energy (meV)", title=f"{part.capitalize()} part")
        ax.set_xticks([5, 10, 20, 50], ["5", "10", "20", "50"])
        ax.minorticks_off()
    axes[0].set_ylabel(r"Conductivity (m$\Omega^{-1}$ cm$^{-1}$)")
    axes[1].legend()
    return fig


def bipolaron_tc():
    rows = pd.read_csv(HERE / "zhang_tc.csv", dtype={"t_over_omega": str})
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    for series, label, color in (
        ("bond-Peierls bipolaron", "Bond Peierls", plotting.BLUE),
        ("Holstein bipolaron", "Holstein", plotting.RUST),
    ):
        data = rows[(rows.series == series) & (rows.t_over_omega == "2")]
        points(ax, "lambda", "tc_over_omega", data, color=color, label=label)
    ax.set(xlabel=r"Coupling $\lambda$", ylabel=r"$T_c/\Omega$", ylim=(0, 0.2))
    ax.legend()
    return fig


if __name__ == "__main__":
    with plotting.style():
        for draw in (polaron_width, photoexcited_conductivity, bipolaron_tc):
            plotting.savefig(draw(), webp=ASSETS / f"{draw.__name__}.webp", close=True)
