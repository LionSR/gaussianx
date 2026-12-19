"""Generate standalone 1-to-1 figures for Knörzer et al. (arXiv:2108.13730v2).

Generates individual PDFs matching the published layouts of arXiv:2108.13730v2:

- ``fig1_2108_modes.pdf``: Figs. 1(b) normal-mode spectrum (xi = 3, 0, -0.9, -3)
  and 1(c) real-space coupling g_{in} at xi = 0 (x = site i, y = mode n).
- ``figS1_2108_exchange.pdf``: Fig. S1 normalized transverse exchange decay from site 24.
- ``figS2_2108_couplings.pdf``: Fig. S2 coupling matrices g_{in} at xi = 3.0 and xi = -3.0.
- ``figS3_2108_energies.pdf``: Fig. S3 ground-state energies E/(2N) at nu = 1/4 vs digitized NGS/DMRG.
- ``figS4_2108_textures.pdf``: Fig. S4 (and Fig. 3 NGS counterpart) polaron correlators Pi_{ji}
  and site densities <c_i^dag c_i> for the four quarter-filling regimes.
- ``figS5_2108_structure.pdf``: Fig. S5 density structure factors S(q)/4 for panels (a, b, c).
- ``figS6_2108_domain_wall.pdf``: Fig. S6 phase-separated domain-wall profile (a) and
  domain-wall width W_z vs F_z (b) across N <= 96 at nu = 1/2, xi = 3.
- ``fig2_2108_phase_diagram.pdf``: Fig. 2 variational NGS phase diagram boundaries at nu = 1/2 and 1/4.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gaussianx import plotting
from gaussianx.models import ions

HERE = Path(__file__).resolve().parent


def plot_fig1() -> None:
    """1-to-1 match to arXiv:2108.13730v2 Fig. 1(b, c) (panel (a) is schematic)."""
    N = 48
    xis = [3.0, 0.0, -0.9, -3.0]
    styles = [
        (plotting.RUST, "--", "o"),
        (plotting.GOLD, "-.", "o"),
        (plotting.BLUE, ":", "o"),
        (plotting.INK, "-", "o"),
    ]
    modes_idx = np.arange(1, N + 1)

    with plotting.style():
        fig, (ax_b, ax_c) = plt.subplots(
            1, 2, figsize=(9.4, 3.85), gridspec_kw={"width_ratios": [1.05, 1.08]}
        )

        # (b) Normal-mode spectrum: plot both eig(I + beta L) (matching published 4200 scale)
        # and literal frequencies sqrt(eig(I + beta L))
        for sp in ("top", "right"):
            ax_b.spines[sp].set_visible(True)
        for xi, (col, ls, mk) in zip(xis, styles):
            K = ions.stiffness(N, 10.0**xi, coefficient=1.0)
            w, _, _ = ions.modes(K, mass=0.5)
            w_np = np.asarray(w)
            eig_np = w_np**2
            ax_b.semilogy(
                modes_idx,
                eig_np,
                ls=ls,
                color=col,
                marker=mk,
                ms=2.6,
                markevery=1,
                lw=1.1,
                label=rf"$\xi={xi:g}$ ($\Omega_n^2/\omega_z^2$)",
            )
            if xi == 3.0:
                ax_b.semilogy(
                    modes_idx,
                    w_np,
                    ls="-",
                    color=plotting.TEAL,
                    lw=1.35,
                    label=r"$\xi=3$ (literal $\Omega_n/\omega_z$)",
                )
        ax_b.set_xlim(1, 48)
        ax_b.set_ylim(0.85, 5500)
        ax_b.set_xticks([1, 10, 20, 30, 40])
        ax_b.set_xlabel(r"Normal mode index $n$")
        ax_b.set_ylabel(r"$\Omega_n^2/\omega_z^2$  (and literal $\Omega_n/\omega_z$)")
        ax_b.set_title(r"(b) Normal-mode spectrum ($K = I + 10^\xi L$)", fontsize=9.5)
        ax_b.legend(loc="center right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.92)

        # (c) Coupling g_{in} at xi = 0 with x = Spin site i, y = Normal mode index n
        K0 = ions.stiffness(N, 1.0, coefficient=1.0)
        _, _, g0 = ions.modes(K0, mass=0.5)
        g0_np = np.asarray(g0)  # shape (N_site, N_mode); transpose for y=mode, x=site
        vmax = float(np.max(np.abs(g0_np)))
        im = ax_c.imshow(
            g0_np.T,
            origin="lower",
            extent=(0.5, N + 0.5, 0.5, N + 0.5),
            cmap="coolwarm",
            vmin=-vmax,
            vmax=vmax,
            aspect="equal",
        )
        cbar = fig.colorbar(im, ax=ax_c, fraction=0.046, pad=0.03)
        cbar.set_ticks([-0.2, -0.1, 0.0, 0.1, 0.2])
        ax_c.set_xticks([1, 10, 20, 30, 40])
        ax_c.set_yticks([1, 10, 20, 30, 40])
        ax_c.set_xlabel(r"Spin site $i$")
        ax_c.set_ylabel(r"Normal mode index $n$")
        ax_c.set_title(r"(c) Coupling $g_{in}$ ($\xi = 0$)", fontsize=9.5)

        plotting.savepdf(fig, HERE / "fig1_2108_modes.pdf")
        plt.close(fig)


def plot_figS1() -> None:
    """1-to-1 match to arXiv:2108.13730v2 Fig. S1 (exchange decay from site 24)."""
    N = 48
    betas = np.array([0.1, 0.01, 0.001])
    # Printed S4 uses coefficient=1; published Fig. S1 upper green curve matches coefficient=2
    J1 = np.asarray(ions.exchange(ions.stiffness(N, betas, coefficient=1.0)))[:, 23, 24:47]
    r1 = J1 / J1[:, :1]
    J2 = np.asarray(ions.exchange(ions.stiffness(N, betas, coefficient=2.0)))[:, 23, 24:47]
    r2 = J2 / J2[:, :1]
    j = np.arange(1, 24)

    with plotting.style():
        fig, ax = plt.subplots(figsize=(5.5, 4.0))
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(True)
        # Plot coefficient=2 (matching published curves) and coefficient=1 (printed S4)
        ax.semilogy(j, r2[0], ":", color=plotting.TEAL, lw=1.5, label=r"$\log\beta_{x,y}=-1$ ($2\beta$)")
        ax.semilogy(j, r1[0], ":", color=plotting.TEAL, lw=1.0, alpha=0.55, label=r"$\log\beta_{x,y}=-1$ ($\beta$, S4)")
        ax.semilogy(j, r2[1], "--", color=plotting.INK, lw=1.4, label=r"$\log\beta_{x,y}=-2$")
        ax.semilogy(j, r2[2], "-", color=plotting.BLUE, lw=1.4, label=r"$\log\beta_{x,y}=-3$")
        ax.semilogy(j, j.astype(float) ** -3, "o", color=plotting.BLUE, ms=4.0, label=r"$1/j^3$")
        ax.set_xlim(0, 24)
        ax.set_ylim(5e-5, 1.5)
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.set_xlabel(r"$j$")
        ax.set_ylabel(r"$J_{i, i+j} / J_{i, i+1}$")
        ax.set_title(r"Transverse exchange decay from site $i = 24$ ($N = 48$)", fontsize=9.5)
        ax.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)
        plotting.savepdf(fig, HERE / "figS1_2108_exchange.pdf")
        plt.close(fig)


def plot_figS2() -> None:
    """1-to-1 match to arXiv:2108.13730v2 Fig. S2 (g_{in} at xi = 3.0 and -3.0)."""
    N = 48
    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.7))
        for ax, xi in zip(axes, (3.0, -3.0)):
            K = ions.stiffness(N, 10.0**xi, coefficient=1.0)
            _, _, g = ions.modes(K, mass=0.5)
            g_np = np.asarray(g)  # (site i, mode n)
            vmax = float(np.max(np.abs(g_np)))
            vmin = float(np.min(g_np))
            # Match published Fig. S2: soft panel colorbar spans [min, max], stiff is symmetric
            im = ax.imshow(
                g_np.T,
                origin="lower",
                extent=(0.5, N + 0.5, 0.5, N + 0.5),
                cmap="coolwarm",
                vmin=vmin if xi > 0 else -vmax,
                vmax=vmax,
                aspect="equal",
            )
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            ax.set_xticks([1, 10, 20, 30, 40])
            ax.set_yticks([1, 10, 20, 30, 40])
            ax.set_xlabel(r"Spin site $i$")
            ax.set_ylabel(r"Normal mode index $n$")
            ax.set_title(rf"$\xi = {xi:.1f}$", loc="center", fontsize=10)
        plotting.savepdf(fig, HERE / "figS2_2108_couplings.pdf")
        plt.close(fig)


def plot_figS3() -> None:
    """1-to-1 match to arXiv:2108.13730v2 Fig. S3 (ground-state energies at nu = 1/4)."""
    pub = pd.read_csv(HERE / "s3.csv")
    eng = pd.read_csv(HERE / "energies.csv")
    eng = eng[(eng["N"] == 48) & (eng["N_e"] == 12) & (eng["hopping"] == 2.0) & (eng["coefficient"] == 1.0)]

    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.1))
        for ax, (panel, xi, ylim) in zip(
            axes, (("a", -3.0, (-6.0, -1.0)), ("b", 3.0, (9.0, 10.5)))
        ):
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(True)
            ref = pub[pub["panel"] == panel].sort_values("F_z")
            ours = eng[eng["xi"] == xi].sort_values("F_z")

            ax.plot(
                ref["F_z"],
                ref["E_NGS_published"],
                "o",
                color=plotting.RUST,
                mfc="none",
                ms=6.0,
                mew=1.1,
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
            ax.plot(
                ours["F_z"],
                ours["slater"],
                "-",
                color=plotting.BLUE,
                lw=1.5,
                label="gaussianx Slater",
            )
            paired = ours.dropna(subset=["paired"])
            if len(paired) > 0:
                style_p = "--" if len(paired) > 3 else "D"
                ax.plot(
                    paired["F_z"],
                    paired["paired"],
                    style_p,
                    color=plotting.TEAL,
                    lw=1.5,
                    ms=4.5,
                    label=r"gaussianx Paired (fixed $\langle N\rangle$)",
                )
            ax.set_xlim(1.85, 3.55)
            ax.set_ylim(*ylim)
            ax.set_xlabel(r"Coupling $F_z$")
            ax.set_title(rf"({panel}) $\xi = {xi:.1f}$ ($\nu = 1/4, N = 48$)", fontsize=9.5)
            ax.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.92)
        axes[0].set_ylabel(r"Ground-state energy $E_{\mathrm{GS}} / (2N)$")
        plotting.savepdf(fig, HERE / "figS3_2108_energies.pdf")
        plt.close(fig)


def plot_figS4(npz_path: Path) -> None:
    """1-to-1 match to arXiv:2108.13730v2 Fig. S4 (and NGS counterpart of Fig. 3)."""
    data = np.load(npz_path)
    specs = [
        ("a", "e", 1.6, 2.1, "SC"),
        ("b", "f", 0.6, -2.1, ""),
        ("c", "g", 1.2, -2.1, "CDW"),
        ("d", "h", 1.5, -2.1, "pCDW"),
    ]
    sites = np.arange(1, 49)
    with plotting.style():
        fig = plt.figure(figsize=(11.2, 5.8))
        gs = fig.add_gridspec(3, 4, height_ratios=[0.08, 1.0, 1.0], hspace=0.22, wspace=0.14)
        for col, (lbl_top, lbl_bot, Fz, xi, tag_txt) in enumerate(specs):
            Pi = data[f"Pi_{lbl_top}"]
            dens = data[f"dens_{lbl_top}"]
            cax = fig.add_subplot(gs[0, col])
            ax_top = fig.add_subplot(gs[1, col])
            ax_bot = fig.add_subplot(gs[2, col])
            for sp in ("top", "right"):
                ax_top.spines[sp].set_visible(True)
                ax_bot.spines[sp].set_visible(True)

            if col == 0:
                im = ax_top.imshow(
                    Pi,
                    origin="lower",
                    extent=(0.5, 48.5, 0.5, 48.5),
                    cmap="Reds",
                    vmin=0.0,
                    vmax=max(float(np.max(Pi)), 1e-4),
                    aspect="equal",
                )
                cb = fig.colorbar(im, cax=cax, orientation="horizontal")
            else:
                vmax = 0.10 if col == 2 else max(float(np.max(np.abs(Pi))), 1e-4)
                im = ax_top.imshow(
                    Pi,
                    origin="lower",
                    extent=(0.5, 48.5, 0.5, 48.5),
                    cmap="bwr",
                    vmin=-vmax,
                    vmax=vmax,
                    aspect="equal",
                )
                cb = fig.colorbar(
                    im,
                    cax=cax,
                    orientation="horizontal",
                    extend="both" if col == 2 and float(np.max(np.abs(Pi))) > vmax else "neither",
                )
            cb.ax.xaxis.set_ticks_position("top")
            cb.ax.tick_params(labelsize=7.5)
            cb.locator = plt.MaxNLocator(nbins=3)
            cb.update_ticks()

            ax_top.set_xticks([10, 20, 30, 40])
            ax_top.set_xticklabels([])
            ax_top.set_yticks([10, 20, 30, 40])
            if col > 0:
                ax_top.set_yticklabels([])
            else:
                ax_top.set_ylabel(r"Phonon index $j$")
            ax_top.text(
                0.05,
                0.93,
                f"({lbl_top})",
                transform=ax_top.transAxes,
                va="top",
                fontsize=9,
                bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 1.0},
            )
            if tag_txt:
                ax_top.text(0.92, 0.08, tag_txt, transform=ax_top.transAxes, ha="right", va="bottom", fontsize=9)

            ax_bot.plot(sites, dens, "x--", color=plotting.RUST, ms=3.5, lw=0.8, label="gaussianx Slater")
            if f"dens_{lbl_top}_paired" in data:
                ax_bot.plot(
                    sites,
                    data[f"dens_{lbl_top}_paired"],
                    "-",
                    color=plotting.BLUE,
                    lw=1.0,
                    alpha=0.8,
                    label="gaussianx Paired",
                )
            ax_bot.set_xlim(1, 48)
            ax_bot.set_ylim(-0.02, 1.02)
            ax_bot.set_xticks([10, 20, 30, 40])
            ax_bot.set_yticks([0.0, 0.25, 0.5, 0.75])
            if col > 0:
                ax_bot.set_yticklabels([])
            else:
                ax_bot.set_ylabel(r"$\langle c_i^\dagger c_i \rangle$")
                ax_bot.legend(loc="upper right", fontsize=6.8)
            ax_bot.set_xlabel(r"Spin index $i$")
            ax_bot.text(
                0.05,
                0.93,
                f"({lbl_bot})",
                transform=ax_bot.transAxes,
                va="top",
                fontsize=9,
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 1.0},
            )

        plotting.savepdf(fig, HERE / "figS4_2108_textures.pdf")
        plt.close(fig)


def plot_fig3(npz_path: Path) -> None:
    """1-to-1 NGS comparison matching arXiv:2108.13730v2 Fig. 3 layout (published Fig. 3 is DMRG)."""
    data = np.load(npz_path)
    specs = [
        ("a", "e", 1.6, 2.1, "SC"),
        ("b", "f", 0.6, -2.1, ""),
        ("c", "g", 1.2, -2.1, "CDW"),
        ("d", "h", 1.5, -2.1, "pCDW"),
    ]
    sites = np.arange(1, 49)
    with plotting.style():
        fig = plt.figure(figsize=(11.2, 5.8))
        gs = fig.add_gridspec(3, 4, height_ratios=[0.08, 1.0, 1.0], hspace=0.22, wspace=0.14)
        for col, (lbl_top, lbl_bot, Fz, xi, tag_txt) in enumerate(specs):
            Pi = data[f"Pi_{lbl_top}"]
            dens = data[f"dens_{lbl_top}"]
            cax = fig.add_subplot(gs[0, col])
            ax_top = fig.add_subplot(gs[1, col])
            ax_bot = fig.add_subplot(gs[2, col])
            for sp in ("top", "right"):
                ax_top.spines[sp].set_visible(True)
                ax_bot.spines[sp].set_visible(True)

            vmax = 0.10 if col == 2 else max(float(np.max(np.abs(Pi))), 1e-4)
            im = ax_top.imshow(
                Pi,
                origin="lower",
                extent=(0.5, 48.5, 0.5, 48.5),
                cmap="bwr",
                vmin=-vmax,
                vmax=vmax,
                aspect="equal",
            )
            cb = fig.colorbar(
                im,
                cax=cax,
                orientation="horizontal",
                extend="both" if col == 2 and float(np.max(np.abs(Pi))) > vmax else "neither",
            )
            cb.ax.xaxis.set_ticks_position("top")
            cb.ax.tick_params(labelsize=7.5)
            cb.locator = plt.MaxNLocator(nbins=3)
            cb.update_ticks()

            ax_top.set_xticks([10, 20, 30, 40])
            ax_top.set_xticklabels([])
            ax_top.set_yticks([10, 20, 30, 40])
            if col > 0:
                ax_top.set_yticklabels([])
            else:
                ax_top.set_ylabel(r"Phonon index $j$")
            ax_top.text(
                0.05,
                0.93,
                f"({lbl_top})",
                transform=ax_top.transAxes,
                va="top",
                fontsize=9,
                bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 1.0},
            )
            if tag_txt:
                ax_top.text(0.92, 0.08, tag_txt, transform=ax_top.transAxes, ha="right", va="bottom", fontsize=9)

            ax_bot.plot(sites, dens, "o-", color=plotting.INK, ms=3.0, lw=0.8, label="gaussianx NGS")
            ax_bot.set_xlim(1, 48)
            ax_bot.set_ylim(-0.02, 1.02)
            ax_bot.set_xticks([10, 20, 30, 40])
            ax_bot.set_yticks([0.0, 0.25, 0.5, 0.75])
            if col > 0:
                ax_bot.set_yticklabels([])
            else:
                ax_bot.set_ylabel(r"$\langle 1 + \sigma_i^z \rangle / 2$")
                ax_bot.legend(loc="upper right", fontsize=6.8)
            ax_bot.set_xlabel(r"Spin index $i$")
            ax_bot.text(
                0.05,
                0.93,
                f"({lbl_bot})",
                transform=ax_bot.transAxes,
                va="top",
                fontsize=9,
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 1.0},
            )

        plotting.savepdf(fig, HERE / "fig3_2108_textures.pdf")
        plt.close(fig)


def plot_figS5(npz_path: Path) -> None:
    """1-to-1 match to arXiv:2108.13730v2 Fig. S5 (structure factor S(q)/4)."""
    data = np.load(npz_path)
    specs = [
        ("a", r"$\nu=1/2, \xi=-2.4, F_z=2.1$", (np.pi - 0.4, np.pi + 0.4), [np.pi - 0.4, np.pi, np.pi + 0.4], [r"$\pi-0.4$", r"$\pi$", r"$\pi+0.4$"]),
        ("b", r"$\nu=1/4, \xi=-2.1, F_z=0.6$", (0.5, 2 * np.pi - 0.5), [np.pi / 2, np.pi, 1.5 * np.pi], [r"$\pi/2$", r"$\pi$", r"$3\pi/2$"]),
        ("c", r"$\nu=1/4, \xi=-2.1, F_z=1.2$", (0.5, 2 * np.pi - 0.5), [np.pi / 2, np.pi, 1.5 * np.pi], [r"$\pi/2$", r"$\pi$", r"$3\pi/2$"]),
    ]
    with plotting.style():
        fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.65))
        for ax, (lbl, desc, xlim, xticks, xlbls) in zip(axes, specs):
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(True)
            q = data[f"q_{lbl}"]
            S = data[f"S_{lbl}"] / 4.0
            mask = (q >= xlim[0]) & (q <= xlim[1])
            ax.plot(q[mask], S[mask], color=plotting.BLUE, lw=1.4)
            ax.set_xlim(*xlim)
            ax.set_ylim(bottom=0.0)
            ax.set_xticks(xticks)
            ax.set_xticklabels(xlbls)
            ax.set_xlabel(r"Momentum $q$")
            ax.set_title(f"({lbl}) {desc}", fontsize=8.8)
        axes[0].set_ylabel(r"Structure factor $S(q)/4$")
        plotting.savepdf(fig, HERE / "figS5_2108_structure.pdf")
        plt.close(fig)


def plot_figS6(csv_path: Path, profile_npz: Path) -> None:
    """1-to-1 match to arXiv:2108.13730v2 Fig. S6 (domain-wall profile and width W_z)."""
    df = pd.read_csv(csv_path)
    prof = np.load(profile_npz)
    dens = prof["density_profile"]
    N_prof = len(dens)
    sites = np.arange(1, N_prof + 1)
    # Orient so left is 0 and right is 1 (matching published Fig. S6(a))
    if dens[: N_prof // 4].mean() > dens[-N_prof // 4 :].mean():
        dens = dens[::-1]

    with plotting.style():
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(9.6, 4.1))
        for sp in ("top", "right"):
            ax_a.spines[sp].set_visible(True)
            ax_b.spines[sp].set_visible(True)

        # (a) Domain wall profile at N = 48 with yellow shaded transition zone
        in_wall = (dens > 0.03) & (dens < 0.97)
        if np.any(in_wall):
            i_lo = int(sites[in_wall].min()) - 0.5
            i_hi = int(sites[in_wall].max()) + 0.5
            ax_a.axvspan(i_lo, i_hi, color="#FDE68A", alpha=0.65, lw=0)
            ax_a.annotate(
                "",
                xy=(i_lo, 0.5),
                xytext=(i_hi, 0.5),
                arrowprops={"arrowstyle": "<->", "color": plotting.INK, "lw": 1.3},
            )
            ax_a.text(0.5 * (i_lo + i_hi) + 3.2, 0.43, r"$W_z$", ha="center", va="top", fontsize=10)
        ax_a.plot(sites, dens, "o-", color=plotting.GRAY, ms=3.5, lw=0.9)
        ax_a.set_xlim(1, N_prof)
        ax_a.set_ylim(-0.04, 1.04)
        ax_a.set_xticks([1, 10, 20, 30, 40])
        ax_a.set_yticks([0.0, 1.0])
        ax_a.set_xlabel(r"Site $i$")
        ax_a.set_ylabel(r"$\langle 1 + \sigma_i^z \rangle / 2$")
        Fz_prof = float(prof["F_z_profile"])
        ax_a.set_title(rf"(a) Domain wall ($N = {N_prof}, \nu = 1/2, \xi = 3, F_z = {Fz_prof:g}$)", fontsize=9.0)

        # (b) Domain wall width W_z vs F_z across N in {32, 48, 64, 96}
        colors = {32: plotting.PLUM, 48: plotting.BLUE, 64: plotting.TEAL, 96: plotting.RUST}
        markers = {32: "D", 48: "o", 64: "s", 96: "^"}
        for N_val, grp in df.groupby("N"):
            grp = grp.sort_values("F_z")
            col = colors.get(int(N_val), plotting.INK)
            mk = markers.get(int(N_val), "o")
            ax_b.plot(
                grp["F_z"],
                grp["W_z_rms"],
                f"{mk}--",
                color=col,
                ms=4.3,
                lw=1.3,
                label=rf"$N = {int(N_val)}$ ($\sqrt{{W_{{z,\mathrm{{S46}}}}}}$)",
            )
            # Rows whose saved gradient norm exceeds 1e-2 are not converged: draw them hollow.
            bad = grp[grp["grad"] > 1e-2]
            if len(bad) > 0:
                ax_b.plot(bad["F_z"], bad["W_z_rms"], mk, color=col, mfc="white", ms=5.2, mew=1.2, ls="none", zorder=5)
        ax_b.plot([], [], "o", color=plotting.INK, mfc="white", ms=5.2, mew=1.2, ls="none", label=r"hollow: gradient norm $>10^{-2}$")
        # Overlay unweighted transition count W_l1 at N = 48 for reference
        g48 = df[df["N"] == 48].sort_values("F_z")
        if len(g48) > 0:
            ax_b.plot(
                g48["F_z"],
                g48["W_z_l1"],
                ":",
                color=plotting.GRAY,
                lw=1.2,
                label=r"$N = 48$ ($\sum(1 - |\langle\sigma_n^z\rangle|)$)",
            )
        ax_b.set_xlim(3.2, 10.2)
        ax_b.set_ylim(0.0, 14.0)
        ax_b.set_xlabel(r"Coupling $F_z$")
        ax_b.set_ylabel(r"Domain-wall width $W_z$")
        ax_b.set_title(r"(b) Width $W_z$ vs $F_z$ ($\xi = 3, \nu = 1/2$)", fontsize=9.0)
        ax_b.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.92)

        plotting.savepdf(fig, HERE / "figS6_2108_domain_wall.pdf")
        plt.close(fig)


def plot_fig2(csv_path: Path) -> None:
    """1-to-1 match to arXiv:2108.13730v2 Fig. 2 (phase diagram at nu = 1/2 and 1/4)."""
    df = pd.read_csv(csv_path)
    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4), sharey=True)
        for ax, nu, title in zip(axes, (0.5, 0.25), (r"$\nu = 1/2$", r"$\nu = 1/4$")):
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(True)
            sub = df[np.isclose(df["nu"], nu)]
            ps = sub[(sub["boundary"] == "PS") & sub["F_z_c"].notna()].sort_values("xi")
            if len(ps) > 1:
                xis_ps = ps["xi"].to_numpy()
                fzs_ps = ps["F_z_c"].to_numpy()
                # Extend shading smoothly across the full [-3.05, 3.05] vertical axis
                xi_top = xis_ps[-1] + (4.05 - fzs_ps[-1]) * (xis_ps[-1] - xis_ps[-2]) / max(fzs_ps[-1] - fzs_ps[-2], 1e-6)
                xi_top = min(max(xi_top, xis_ps[-1] + 0.05), 3.05)
                xis_fill = np.concatenate(([-3.05], xis_ps, [xi_top, 3.05]))
                fzs_fill = np.concatenate(([fzs_ps[0]], fzs_ps, [4.05, 4.05]))
                ax.fill_betweenx(xis_fill, 0.85, fzs_fill, color="#DBEAFE", alpha=0.65, zorder=1)
                ax.fill_betweenx(xis_fill, fzs_fill, 4.10, color="#FEE2E2", alpha=0.65, zorder=1)
                ax.plot(
                    fzs_ps,
                    xis_ps,
                    "o--",
                    color=plotting.BLUE,
                    ms=4.5,
                    lw=1.35,
                    label=r"NGS Slater ($N=32$)",
                    zorder=4,
                )
            pcdw = sub[(sub["boundary"] == "pCDW") & sub["F_z_c"].notna()].sort_values("xi")
            if len(pcdw) > 1:
                xis_p = pcdw["xi"].to_numpy()
                fzs_p = pcdw["F_z_c"].to_numpy()
                # Match PS curve on overlapping xi to shade the pCDW wedge white/cream
                ps_interp = np.interp(xis_p, xis_ps, fzs_ps)
                ax.fill_betweenx(xis_p, fzs_p, ps_interp, color="#FEF9C3", alpha=0.85, zorder=2)
                ax.plot(
                    fzs_p,
                    xis_p,
                    "s-",
                    color=plotting.GOLD,
                    ms=4.2,
                    lw=1.35,
                    label=r"CDW–pCDW ($N=32$)",
                    zorder=4,
                )

            # Hand-placed N = 48 markers, not read from a file. 2.85 is the midpoint of the grid interval
            # F_z in (2.8, 2.9) in which the two branches of energies.csv exchange order at xi = -3;
            # 4.62 is the linear interpolation between F_z = 4.5 and 4.75 at xi = 3 (off this axis, so the
            # marker sits at the frame edge). The phase labels SC / PS / CDW / pCDW and the dashed tick
            # at xi = -1 are fixed annotations copied from the published layout, not computed.
            if nu == 0.25:
                ax.plot(
                    [2.85],
                    [-3.0],
                    "*",
                    color=plotting.RUST,
                    ms=9.0,
                    label=r"$N=48$: $2.8<F_z^c<2.9$ ($\xi=-3$)",
                    zorder=5,
                )
                ax.text(1.15, 2.3, "SC", fontsize=11, fontweight="bold")
                ax.text(2.25, 0.25, "PS", fontsize=11, fontweight="bold")
                ax.text(0.95, -2.75, "CDW", fontsize=10, fontweight="bold")
                ax.text(1.52, -2.75, "pCDW", fontsize=10, fontweight="bold")
                ax.axhline(-1.0, xmin=0.0, xmax=0.14, color=plotting.GRAY, ls="--", lw=0.9)
            else:
                ax.plot(
                    [3.95],
                    [2.85],
                    ">",
                    color=plotting.RUST,
                    ms=6.5,
                    label=r"$N=48$ ($\xi=3 \to F_z=4.62$)",
                    zorder=5,
                )
                ax.text(1.25, 2.3, "SC", fontsize=11, fontweight="bold")
                ax.text(2.65, 0.2, "PS", fontsize=11, fontweight="bold")
                ax.text(1.15, -2.5, "CDW", fontsize=11, fontweight="bold")
                ax.axhline(-1.0, xmin=0.0, xmax=0.16, color=plotting.GRAY, ls="--", lw=0.9)

            ax.set_xlim(0.90, 4.05)
            ax.set_ylim(-3.05, 3.05)
            ax.set_xticks([1.0, 2.0, 3.0, 4.0])
            ax.set_yticks([-3, -2, -1, 0, 1, 2, 3])
            ax.set_xlabel(r"Coupling strength $F_z$")
            ax.set_title(title, loc="center", fontsize=10)
            ax.legend(loc="center right", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.92)
        axes[0].set_ylabel(r"$\xi = \log_{10}\beta$")
        plotting.savepdf(fig, HERE / "fig2_2108_phase_diagram.pdf")
        plt.close(fig)


@jax.enable_x64()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--free-only", action="store_true")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    plot_fig1()
    plot_figS1()
    plot_figS2()
    plot_figS3()
    print("Wrote fig1_2108_modes.pdf, figS1_2108_exchange.pdf, figS2_2108_couplings.pdf, figS3_2108_energies.pdf")
    if not args.free_only:
        s4_npz = HERE / "s4_textures.npz"
        s5_npz = HERE / "s5_structure.npz"
        s6_csv = HERE / "s6_domain_wall.csv"
        s6_npz = HERE / "s6_profile.npz"
        f2_csv = HERE / "fig2_boundaries.csv"
        if s4_npz.exists():
            plot_fig3(s4_npz)
            plot_figS4(s4_npz)
            print("Wrote fig3_2108_textures.pdf and figS4_2108_textures.pdf")
        if s5_npz.exists():
            plot_figS5(s5_npz)
            print("Wrote figS5_2108_structure.pdf")
        if s6_csv.exists() and s6_npz.exists():
            plot_figS6(s6_csv, s6_npz)
            print("Wrote figS6_2108_domain_wall.pdf")
        if f2_csv.exists():
            plot_fig2(f2_csv)
            print("Wrote fig2_2108_phase_diagram.pdf")


if __name__ == "__main__":
    main()
