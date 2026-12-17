"""Reproduce 1907.04837 Figs. 1 and 4: ground-state energies and fixed-density Higgs/continuum gap.

Outputs in `benchmarks/bose_hubbard/`:
  - `fig1_ground_energy.pdf`, `fig1_ground.csv`
  - `fig4_higgs_gap.pdf`, `fig4_higgs.csv`
"""

from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import jax
import numpy as np
from matplotlib.figure import Figure

from vargaussx import plotting
from vargaussx.models import bose_hubbard as bh
from vargaussx.observable import low_rank as lr

HERE = Path(__file__).parent

AMBER = "#C68623"
TEAL = "#1F8A70"


def run_fig1() -> list[dict[str, float]]:
    """Compute Fig. 1 (1D N=501, U=1 and U=20, mu in [-2, 10])."""
    N = 501
    mus = np.linspace(-2.0, 10.0, 61)
    # Ensure exact anchor points including mu = 4.0 are present:
    mus = np.unique(np.concatenate([mus, np.array([-2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0])]))

    rows: list[dict[str, float]] = []
    for U in (1.0, 20.0):
        for mu in mus:
            eps = bh.dispersion_cubic((N,), mu=float(mu), J=1.0)
            bog = bh.bogoliubov_ground_state(eps, U)
            st = bh.solve_bloch(eps, (N,), U=U, T=0.0)
            E_g = float(st.energy_from_dispersion(eps, U)) / N
            rows.append(
                {
                    "U": float(U),
                    "mu": float(mu),
                    "E_coh_per_site": float(bog["E_coh_per_site"]),
                    "E_bog_per_site": float(bog["E_bog_per_site"]),
                    "E_g_per_site": E_g,
                    "n0": float(st.beta0 * st.beta0) / N,
                    "density": float(st.density),
                }
            )

    csv_path = HERE / "fig1_ground.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Verification printout at mu = 4, U = 1:
    anchor = [r for r in rows if abs(r["U"] - 1.0) < 1e-12 and abs(r["mu"] - 4.0) < 1e-12][0]
    print(
        f"[Fig. 1] 1D N=501, U=1, mu=4: "
        f"E_coh/N = {anchor['E_coh_per_site']:.6f}, "
        f"E_g/N = {anchor['E_g_per_site']:.6f}, "
        f"E_bog/N = {anchor['E_bog_per_site']:.6f}"
    )
    assert anchor["E_coh_per_site"] > anchor["E_g_per_site"] > anchor["E_bog_per_site"]
    return rows


@plotting.style()
def plot_fig1(rows: list[dict[str, float]]) -> None:
    fig = Figure(figsize=(5.6, 4.35))
    ax_top, ax_bot = fig.subplots(2, 1, sharex=True)

    mark_mus = np.array([-2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0])

    for ax, U_val in ((ax_top, 1.0), (ax_bot, 20.0)):
        sub = [r for r in rows if abs(r["U"] - U_val) < 1e-12]
        mu = np.array([r["mu"] for r in sub])
        ecoh = np.array([r["E_coh_per_site"] for r in sub])
        ebog = np.array([r["E_bog_per_site"] for r in sub])
        eg = np.array([r["E_g_per_site"] for r in sub])

        if U_val == 20.0:
            ax.axvspan(1.5, 10.2, color="#E6E9EC", zorder=0)
            ax.text(-1.6, -9.8, "superfluid", fontsize=8.5, color=plotting.INK)
            ax.text(2.1, -9.8, "Mott insulator (exact)", fontsize=8.5, color=plotting.INK)
        else:
            ax.text(-1.6, -71.0, "superfluid", fontsize=8.5, color=plotting.INK)

        ax.plot(mu, ecoh, color=plotting.BLUE, lw=1.35, label=r"$E_{|\beta_0^c\rangle}/N$ (coherent)")
        ax.plot(mu, ebog, color=AMBER, lw=1.35, label=r"$E_{\mathrm{Bog}}/N$ (non-variational)")
        ax.plot(mu, eg, color=plotting.RUST, lw=1.15, ls="--", alpha=0.85)
        mask_m = np.isin(np.round(mu, 6), mark_mus)
        ax.plot(
            mu[mask_m],
            eg[mask_m],
            "x",
            color=plotting.RUST,
            ms=5.5,
            mew=1.4,
            label=r"$E_{|\psi_g\rangle}/N$ (Gaussian TDVP, $N=501$)",
        )
        ax.text(
            0.97,
            0.88,
            rf"$U = {int(U_val)}$",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9.5,
            color=plotting.INK,
        )
        ax.set_ylabel(r"$E / N$")

    ax_top.set_ylim(-82, 5)
    ax_bot.set_ylim(-11.0, 0.8)
    ax_bot.set_xlim(-2.2, 10.2)
    ax_bot.set_xticks([-2, 0, 2, 4, 6, 8, 10])
    ax_bot.set_xlabel(r"Chemical potential $\mu$")
    ax_top.set_title("Ground-state energy per site in 1D ($N = 501$, $J = 1$)")
    ax_top.legend(loc="lower left", bbox_to_anchor=(0.0, 0.14), fontsize=7.8)

    # Inset zooming at mu = 4, U = 1 showing E_coh > E_g > E_bog ordering:
    sub1 = [r for r in rows if abs(r["U"] - 1.0) < 1e-12]
    mu1 = np.array([r["mu"] for r in sub1])
    ecoh1 = np.array([r["E_coh_per_site"] for r in sub1])
    ebog1 = np.array([r["E_bog_per_site"] for r in sub1])
    eg1 = np.array([r["E_g_per_site"] for r in sub1])
    anchor = [r for r in sub1 if abs(r["mu"] - 4.0) < 1e-12][0]

    axins = ax_top.inset_axes([0.52, 0.45, 0.25, 0.50])
    axins.plot(mu1, ecoh1, color=plotting.BLUE, lw=1.35)
    axins.plot(mu1, ebog1, color=AMBER, lw=1.35)
    axins.plot(mu1, eg1, color=plotting.RUST, lw=1.0, ls="--", alpha=0.85)
    axins.plot(4.0, anchor["E_g_per_site"], "x", color=plotting.RUST, ms=5.5, mew=1.4)
    axins.set_xlim(3.92, 4.08)
    axins.set_ylim(-20.25, -17.55)
    axins.set_xticks([4.0])
    axins.set_yticks([-18, -19, -20])
    axins.tick_params(labelsize=7)
    axins.spines["top"].set_visible(True)
    axins.spines["right"].set_visible(True)
    axins.text(4.006, -17.90, f"{anchor['E_coh_per_site']:.2f}", fontsize=6.6, color=plotting.BLUE, va="bottom")
    axins.text(4.006, -19.16, f"{anchor['E_g_per_site']:.3f}", fontsize=6.6, color=plotting.RUST, va="bottom")
    axins.text(3.994, -19.62, f"{anchor['E_bog_per_site']:.3f}", fontsize=6.6, color=AMBER, ha="right", va="top")
    ax_top.annotate(
        "",
        xy=(4.0, anchor["E_g_per_site"]),
        xytext=(4.95, -18.0),
        arrowprops=dict(arrowstyle="->", color=plotting.GRAY, lw=0.65, shrinkA=0, shrinkB=4),
    )

    plotting.savepdf(fig, HERE / "fig1_ground_energy.pdf")


def run_fig4() -> list[dict[str, float]]:
    """Compute Fig. 4: fixed-density n=1 continuum lower edge 2E_0/U and exact TDVP omega_1(0)/U."""
    inv_Us = np.geomspace(1.2, 5000.0, 38)
    inv_Us = np.unique(np.concatenate([inv_Us, np.array([1.2, 5.0, 10.0, 50.0, 100.0, 500.0, 1000.0, 5000.0])]))

    configs = [
        (1, (101,)),
        (1, (201,)),
        (1, (501,)),
        (1, (1001,)),
        (2, (11, 11)),
        (2, (21, 21)),
        (2, (51, 51)),
        (2, (101, 101)),
    ]

    rows: list[dict[str, float]] = []
    for dim, shape in configs:
        N = math.prod(shape)
        L = shape[0]
        asym = 2.0 * (2.0 ** (1.0 / 3.0)) * (N ** (-1.0 / 3.0))
        t0 = time.perf_counter()
        for invU in inv_Us:
            U = 1.0 / float(invU)
            st, mu = bh.solve_bloch_fixed_density(shape, U, n=1.0, T=0.0, J=1.0, tol=1e-13)
            modes = lr.bh_isolated_modes(st, U, (0,) * dim, is_pure=True)
            two_e0_u = modes["continuum_min"] / U
            w1 = modes["omega_lowest_positive"]
            w1_u = float("nan") if w1 is None else (w1 / U)
            assert math.isfinite(w1_u) and w1_u >= two_e0_u - 1e-9, (
                f"Unexpected omega_1/U={w1_u} < 2E_0/U={two_e0_u} at {shape}, 1/U={invU}"
            )
            rows.append(
                {
                    "dim": dim,
                    "L": L,
                    "N": N,
                    "inv_U": float(invU),
                    "U": U,
                    "mu": mu,
                    "two_E0_over_U": two_e0_u,
                    "omega1_over_U": w1_u,
                    "asymptote": asym,
                }
            )
        dt = time.perf_counter() - t0
        last = rows[-1]
        print(
            f"[Fig. 4] {dim}D N={N:5d} ({dt:.2f}s) @ 1/U=5000: "
            f"2E_0/U={last['two_E0_over_U']:.6f}, omega_1(0)/U={last['omega1_over_U']:.6f}, "
            f"Eq.(15) asymptote={asym:.6f}"
        )

    csv_path = HERE / "fig4_higgs.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


@plotting.style()
def plot_fig4(rows: list[dict[str, float]]) -> None:
    fig = Figure(figsize=(5.6, 4.7))
    ax1, ax2 = fig.subplots(2, 1, sharex=True)

    palette = [plotting.BLUE, AMBER, TEAL, plotting.RUST]
    specs = [
        (ax1, 1, [101, 201, 501, 1001], [r"$N=101$", r"$N=201$", r"$N=501$", r"$N=1001$"], 1001),
        (
            ax2,
            2,
            [11, 21, 51, 101],
            [r"$N=11^2$", r"$N=21^2$", r"$N=51^2$", r"$N=101^2$"],
            101 * 101,
        ),
    ]

    for ax, dim, Ls, labels, N_asym in specs:
        for col, L, lab in zip(palette, Ls, labels):
            sub = [r for r in rows if int(r["dim"]) == dim and int(r["L"]) == L]
            invU = np.array([r["inv_U"] for r in sub])
            e0 = np.array([r["two_E0_over_U"] for r in sub])
            w1 = np.array([r["omega1_over_U"] for r in sub])
            ax.plot(invU, w1, color=col, lw=1.35, label=lab)
            ax.plot(invU, e0, color=col, lw=0.95, ls="--", alpha=0.72)

        asym = 2.0 * (2.0 ** (1.0 / 3.0)) * (N_asym ** (-1.0 / 3.0))
        ax.plot([650.0, 5000.0], [asym, asym], color=plotting.INK, ls=":", lw=1.25, label="Eq. (15) asymptote")
        if dim == 1:
            ax.text(
                4800.0,
                asym - 0.04,
                rf"$2\cdot 2^{{1/3}} N^{{-1/3}} = {asym:.4f}$",
                ha="right",
                va="top",
                fontsize=7.3,
                color=plotting.INK,
            )
        else:
            ax.text(
                580.0,
                asym,
                rf"$2\cdot 2^{{1/3}} N^{{-1/3}} = {asym:.4f}$",
                ha="right",
                va="center",
                fontsize=7.3,
                color=plotting.INK,
            )
        ax.text(0.03, 0.14, r"$n = 1$", transform=ax.transAxes, fontsize=9, color=plotting.INK)
        ax.text(
            1.02,
            0.5,
            rf"$\dim = {dim}$",
            transform=ax.transAxes,
            rotation=90,
            va="center",
            ha="left",
            fontsize=9,
            color=plotting.INK,
        )
        ax.set_xscale("log")
        ax.set_xlim(1.2, 5000.0)
        ax.set_ylim(0.0, 1.92)
        ax.set_ylabel(r"$E_{\mathrm{Higgs}} / U$")
        ax.legend(loc="upper right", ncol=2, fontsize=7.5, columnspacing=1.0)

    ax1.set_title(r"Fixed-density $k=0$ gap: solid $\omega_1(0)/U$, dashed $2E_0/U$")
    ax2.set_xticks([5, 10, 50, 100, 500, 1000, 5000])
    ax2.set_xticklabels(["5", "10", "50", "100", "500", "1000", "5000"])
    ax2.set_xlabel(r"$1 / U$")

    plotting.savepdf(fig, HERE / "fig4_higgs_gap.pdf")


def main() -> None:
    t0 = time.perf_counter()
    with jax.enable_x64():
        rows1 = run_fig1()
        plot_fig1(rows1)
        rows4 = run_fig4()
        plot_fig4(rows4)
    print(f"Done ground_and_gap.py in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
