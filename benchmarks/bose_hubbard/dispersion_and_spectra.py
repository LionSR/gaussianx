"""Reproduce 1907.04837 Figs. 2, 3, 5, 6, 7, 8 + finite-T thermal Landau-scattering extension.

Outputs in `benchmarks/bose_hubbard/`:
  - `fig2_3_dispersion.pdf`, `fig2_dispersion.csv`, `fig3_merge_zoom.csv`
  - `fig5_6_spectra.pdf`, `fig5_slices.csv`, `fig6_k0_ward.csv`
  - `fig7_8_merge_beliaev.pdf`, `fig7_merge_spectra.csv`, `fig8_beliaev_survival.csv`
  - `fig_thermal_extension.pdf`, `fig_thermal_branches.csv`, `fig_thermal_landau.csv`
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec

from gaussianx import plotting
from gaussianx.models import bose_hubbard as bh
from gaussianx.observable import low_rank as lr
from gaussianx.experiment import write_rows

HERE = Path(__file__).parent

AMBER = "#C68623"
TEAL = "#1F8A70"
PURPLE = "#6A4C93"
OLIVE = "#5B7F2B"
APRICOT = "#F6D9BD"
LIGHT_BLUE = "#D7E8F5"
LIGHT_RED = "#F5D0CE"


def _k_vec(dim: int, kx: int) -> tuple[int, ...]:
    return (int(kx),) + (0,) * (dim - 1)


def _format_pi_ticks(ax) -> None:
    ax.set_xlim(0.0, np.pi)
    ax.set_xticks([0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi])
    ax.set_xticklabels([r"$0$", r"$\frac{\pi}{4}$", r"$\frac{\pi}{2}$", r"$\frac{3\pi}{4}$", r"$\pi$"])


# ---------------------------------------------------------------------------
# Figs. 2 & 3: Excitation dispersion in 1D / 2D / 3D + U = 0.01 merge zoom
# ---------------------------------------------------------------------------


def run_fig2_3():
    """Compute Fig. 2 (d=1,2,3 x U=0.1,1.0) and Fig. 3 (1D N=501, mu=0, U=0.01)."""
    fig2_specs = [
        (1, (501,), np.unique(np.concatenate([np.arange(0, 251, 5), [250]]))),
        (2, (101, 101), np.arange(0, 51, 1)),
        (3, (41, 41, 41), np.arange(0, 21, 1)),
    ]
    rows2: list[dict] = []
    data2: dict[tuple[int, float], dict[str, np.ndarray]] = {}
    timings2: dict[tuple[int, float], float] = {}

    for dim, shape, kxs in fig2_specs:
        Lx = shape[0]
        eps = bh.dispersion_cubic(shape, mu=0.0, J=1.0)
        bog = bh.bogoliubov_ground_state(eps, 1.0)
        Ec_arr = np.asarray(bog["E_c_k"]).reshape(shape)
        for U in (0.1, 1.0):
            t0 = time.perf_counter()
            st = bh.solve_bloch(eps, shape, U=U, T=0.0)
            thetas, c_min, c_max, w_G, w_D, E_c = [], [], [], [], [], []
            for kx in kxs:
                kv = _k_vec(dim, int(kx))
                modes = lr.bh_isolated_modes(st, U, kv, is_pure=True)
                th = 2.0 * math.pi * int(kx) / Lx
                ec = float(Ec_arr[kv])
                wg = np.nan if modes["omega_G"] is None else float(modes["omega_G"])
                wd = np.nan if modes["omega_D"] is None else float(modes["omega_D"])
                thetas.append(th)
                c_min.append(modes["continuum_min"])
                c_max.append(modes["continuum_max"])
                w_G.append(wg)
                w_D.append(wd)
                E_c.append(ec)
                rows2.append(
                    {
                        "dim": dim,
                        "N": st.n_sites,
                        "U": U,
                        "kx": int(kx),
                        "theta": th,
                        "E_c_k": ec,
                        "omega_G": wg,
                        "continuum_min": modes["continuum_min"],
                        "continuum_max": modes["continuum_max"],
                        "omega_D": wd,
                    }
                )
            dt = time.perf_counter() - t0
            timings2[(dim, U)] = dt
            data2[(dim, U)] = {
                "theta": np.array(thetas),
                "c_min": np.array(c_min),
                "c_max": np.array(c_max),
                "w_G": np.array(w_G),
                "w_D": np.array(w_D),
                "E_c": np.array(E_c),
            }
            print(
                f"[Fig. 2] {dim}D N={st.n_sites:5d}, U={U:3.1f} ({len(kxs)} k-pts): {dt:.3f}s | "
                f"2E_0={c_min[0]:.4f}, c_max(0)={c_max[0]:.4f}, w_D(0)={w_D[0]:.4f}"
            )

    write_rows(HERE / "fig2_dispersion.csv", rows2)

    # Fig. 3: 1D N=501, mu=0, U=0.01 dense merge strip
    N3 = 501
    U3 = 0.01
    eps3 = bh.dispersion_cubic((N3,), mu=0.0, J=1.0)
    st3 = bh.solve_bloch(eps3, (N3,), U=U3, T=0.0)
    Ec3 = np.asarray(bh.bogoliubov_ground_state(eps3, U3)["E_c_k"])
    kxs3 = np.unique(np.concatenate([np.arange(0, 251, 2), [250]]))
    rows3: list[dict] = []
    th3, cm3, cx3, wg3, wd3, ec3, bog2_min3, bog_n_min3 = [], [], [], [], [], [], [], []
    p_all = np.arange(N3)
    for kx in kxs3:
        modes = lr.bh_isolated_modes(st3, U3, int(kx), is_pure=True)
        th = 2.0 * math.pi * int(kx) / N3
        q_idx = (int(kx) - p_all) % N3
        b2_min = float(np.min(Ec3 + Ec3[q_idx]))
        # 1D n-particle Bogoliubov lower bound (1907.04837 Eq. (A15)): min(E_k^c, sqrt(4 + 2 mu) * theta)
        bn_min = min(float(Ec3[int(kx)]), 2.0 * th)
        wg = np.nan if modes["omega_G"] is None else float(modes["omega_G"])
        wd = np.nan if modes["omega_D"] is None else float(modes["omega_D"])
        th3.append(th)
        cm3.append(modes["continuum_min"])
        cx3.append(modes["continuum_max"])
        wg3.append(wg)
        wd3.append(wd)
        ec3.append(float(Ec3[int(kx)]))
        bog2_min3.append(b2_min)
        bog_n_min3.append(bn_min)
        rows3.append(
            {
                "kx": int(kx),
                "theta": th,
                "E_c_k": float(Ec3[int(kx)]),
                "omega_G": wg,
                "continuum_min": modes["continuum_min"],
                "continuum_max": modes["continuum_max"],
                "omega_D": wd,
                "bog_2p_min": b2_min,
                "bog_np_min": bn_min,
            }
        )
    write_rows(HERE / "fig3_merge_zoom.csv", rows3)

    data3 = {
        "theta": np.array(th3),
        "c_min": np.array(cm3),
        "c_max": np.array(cx3),
        "w_G": np.array(wg3),
        "w_D": np.array(wd3),
        "E_c": np.array(ec3),
        "bog2_min": np.array(bog2_min3),
        "bogn_min": np.array(bog_n_min3),
    }
    neg_mask = data3["c_min"] < data3["E_c"]
    print(
        f"[Fig. 3] 1D N=501, mu=0, U=0.01: 2E_0={cm3[0]:.4f}, 2E_pi={cx3[0]:.4f}, "
        f"c_min < E_k^c for 2pi k/N in [{data3['theta'][neg_mask][0]/math.pi:.3f}pi, "
        f"{data3['theta'][neg_mask][-1]/math.pi:.3f}pi]"
    )
    return data2, data3, timings2


@plotting.style()
def plot_fig2_3(data2, data3) -> None:
    fig = Figure(figsize=(7.6, 8.9))
    gs = GridSpec(4, 2, figure=fig, height_ratios=[1.0, 1.0, 1.0, 1.18], hspace=0.30, wspace=0.14)

    ylims = {1: (0.0, 13.0), 2: (0.0, 24.5), 3: (0.0, 36.5)}
    size_tags = {1: r"$\dim = 1$ ($N=501$)", 2: r"$\dim = 2$ ($N=101^2$)", 3: r"$\dim = 3$ ($N=41^3$)"}

    handles_top, labels_top = None, None
    for row_i, dim in enumerate((1, 2, 3)):
        for col_i, U in enumerate((0.1, 1.0)):
            ax = fig.add_subplot(gs[row_i, col_i])
            d = data2[(dim, U)]
            th = d["theta"]
            ax.fill_between(th, d["c_min"], d["c_max"], color=APRICOT, alpha=0.88, label="2-particle continuum (TDVP)")
            ax.plot(th, d["c_min"], color=plotting.INK, lw=0.8, label="Continuum boundary")
            ax.plot(th, d["c_max"], color=plotting.INK, lw=0.8)
            ax.plot(th, d["w_G"], color=TEAL, lw=1.6, label="Goldstone mode (TDVP)")
            ax.plot(th, d["E_c"], color=plotting.RUST, lw=1.25, ls="--", label="Bogoliubov $E_k^c$")
            ax.plot(th, d["w_D"], color=plotting.BLUE, lw=1.55, label="Doublon mode (TDVP)")

            _format_pi_ticks(ax)
            ax.set_ylim(*ylims[dim])
            if row_i == 0:
                ax.set_title(rf"$U = {U:g},\ \mu = 0$", loc="center", fontsize=10)
            if col_i == 0:
                ax.set_ylabel(r"$\omega$")
            else:
                ax.set_yticklabels([])
                ax.text(
                    1.03,
                    0.5,
                    size_tags[dim],
                    transform=ax.transAxes,
                    rotation=90,
                    va="center",
                    ha="left",
                    fontsize=8.5,
                    color=plotting.INK,
                )
            if row_i < 2:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(r"$2\pi k_x / N_x$")

            if row_i == 0 and col_i == 0:
                handles_top, labels_top = ax.get_legend_handles_labels()

    if handles_top is not None:
        fig.legend(
            handles_top,
            labels_top,
            loc="outside upper center",
            ncol=3,
            fontsize=7.6,
            columnspacing=1.2,
            handlelength=1.6,
        )

    # Bottom row: Fig. 3 (1D N=501, mu=0, U=0.01) full + zoom strip
    ax3a = fig.add_subplot(gs[3, 0])
    th = data3["theta"]
    ax3a.fill_between(th, data3["c_min"], data3["c_max"], color=APRICOT, alpha=0.85)
    ax3a.plot(th, data3["c_min"], color=plotting.INK, lw=0.85)
    ax3a.plot(th, data3["c_max"], color=plotting.INK, lw=0.85)
    ax3a.plot(th, data3["w_G"], color=TEAL, lw=1.55, label="Goldstone (TDVP)")
    ax3a.plot(th, data3["E_c"], color=plotting.RUST, lw=1.2, ls="--", label="Bogoliubov $E_k^c$")
    ax3a.plot(th, data3["w_D"], color=plotting.BLUE, lw=1.45, label="Doublon (TDVP)")
    _format_pi_ticks(ax3a)
    ax3a.set_ylim(0.0, 12.2)
    ax3a.set_ylabel(r"$\omega$")
    ax3a.set_xlabel(r"$2\pi k / N$")
    ax3a.set_title(r"Fig. 3 (left): 1D $N=501,\ \mu=0,\ U=0.01$", fontsize=9.2)

    ax3b = fig.add_subplot(gs[3, 1])
    c_rel = data3["c_min"] - data3["E_c"]
    b2_rel = data3["bog2_min"] - data3["E_c"]
    bn_rel = data3["bogn_min"] - data3["E_c"]
    wg_rel = data3["w_G"] - data3["E_c"]

    ax3b.fill_between(th, bn_rel, b2_rel, color=LIGHT_BLUE, alpha=0.85, label="Bog. $n$-particle")
    ax3b.fill_between(th, b2_rel, c_rel, where=(c_rel > b2_rel), color=LIGHT_RED, alpha=0.72, label="Bog. 2-particle")
    ax3b.fill_between(th, c_rel, 1.0, color=APRICOT, alpha=0.88, label="TDVP continuum")
    ax3b.plot(th, bn_rel, color=plotting.GRAY, lw=0.65)
    ax3b.plot(th, c_rel, color=plotting.INK, lw=1.05)
    ax3b.axhline(0.0, color=plotting.RUST, lw=1.2, ls="--", label=r"Bog. $E_k^c$")
    ax3b.plot(th, wg_rel, color=TEAL, lw=1.45, label="Goldstone (TDVP)")
    ax3b.annotate(
        r"Bare $E_k^c$ inside continuum",
        xy=(0.48 * np.pi, 0.0), xytext=(0.5 * np.pi, 0.48),
        arrowprops=dict(arrowstyle="->", color=plotting.INK, lw=0.8),
        fontsize=8.0, ha="center", color=plotting.INK,
    )
    _format_pi_ticks(ax3b)
    ax3b.set_ylim(-1.12, 0.90)
    ax3b.set_ylabel(r"$\omega - E_k^c$")
    ax3b.set_xlabel(r"$2\pi k / N$")
    ax3b.set_title(r"Fig. 3 (zoom): strip around $E_k^c$", fontsize=9.2)
    ax3b.legend(loc="lower center", fontsize=6.4, ncol=2, columnspacing=0.8, handlelength=1.25)

    plotting.savepdf(fig, HERE / "fig2_3_dispersion.pdf")


# ---------------------------------------------------------------------------
# Figs. 5 & 6: Spectral functions (density & kinetic) in 1D/2D/3D + Ward ID
# ---------------------------------------------------------------------------


def run_fig5_6():
    """Compute Fig. 5 (1D/2D/3D, mu=0, U=0.1, density & kinetic) and Fig. 6 (k=0 Ward vs kinetic)."""
    U = 0.1
    specs = [
        (1, (501,), np.unique(np.concatenate([np.arange(1, 251, 5), [250]])), 13.0, 0.08),
        (2, (101, 101), np.arange(1, 51, 2), 24.5, 0.12),
        (3, (41, 41, 41), np.arange(1, 21, 1), 36.0, 0.18),
    ]
    slice_fracs = [0.05, 0.38, 0.86]

    heatmaps: dict[tuple[int, str], dict] = {}
    slices: dict[tuple[int, str], list[dict]] = {}
    rows_slices: list[dict] = []
    rows_fig6: list[dict] = []
    fig6_data: dict[int, dict] = {}
    timings5: dict[int, float] = {}

    for dim, shape, kxs, w_max, eta_map in specs:
        Lx = shape[0]
        t0 = time.perf_counter()
        eps = bh.dispersion_cubic(shape, mu=0.0, J=1.0)
        st = bh.solve_bloch(eps, shape, U=U, T=0.0)

        w_map = np.linspace(0.05, w_max, 140)
        z_map = jnp.asarray(w_map + 1j * eta_map)
        w_slice = np.linspace(0.04, w_max, 420)
        eta_slice = 0.008 if dim == 1 else (0.015 if dim == 2 else 0.025)
        z_slice = jnp.asarray(w_slice + 1j * eta_slice)

        for probe in ("density", "kinetic"):
            Z_grid = np.empty((len(kxs), len(w_map)), dtype=np.float64)
            for ik, kx in enumerate(kxs):
                chi = np.asarray(
                    lr.bh_woodbury_susceptibility(
                        st, U, _k_vec(dim, int(kx)), z_map, probe_A=probe, is_pure=True, freq_chunk=32
                    )
                )
                Z_grid[ik] = np.maximum(-chi.imag / math.pi, 1e-18)
            heatmaps[(dim, probe)] = {
                "theta": 2.0 * math.pi * kxs / Lx,
                "w": w_map,
                "Z": Z_grid,
            }

            sl_list = []
            for frac in slice_fracs:
                kx_s = max(1, int(round(frac * Lx / 2.0)))
                th_s = 2.0 * math.pi * kx_s / Lx
                chi_s = np.asarray(
                    lr.bh_woodbury_susceptibility(
                        st, U, _k_vec(dim, kx_s), z_slice, probe_A=probe, is_pure=True, freq_chunk=32
                    )
                )
                Z_s = np.maximum(-chi_s.imag / math.pi, 1e-18)
                sl_list.append({"frac": frac, "kx": kx_s, "theta": th_s, "w": w_slice, "Z": Z_s})
                for wi, zi in zip(w_slice[::4], Z_s[::4]):
                    rows_slices.append(
                        {"dim": dim, "probe": probe, "frac_pi": frac, "kx": kx_s, "omega": float(wi), "Z": float(zi)}
                    )
            slices[(dim, probe)] = sl_list

        # Fig. 6: k = 0 lattice modulation vs k = 0 density (Ward ID!) vs k = 2pi/L density!
        w6 = np.linspace(0.1, w_max, 260)
        eta6 = 0.15 if dim == 1 else (0.25 if dim == 2 else 0.35)
        z6 = jnp.asarray(w6 + 1j * eta6)
        chi0_den = np.asarray(
            lr.bh_woodbury_susceptibility(st, U, _k_vec(dim, 0), z6, probe_A="density", is_pure=True, freq_chunk=32)
        )
        chi0_kin = np.asarray(
            lr.bh_woodbury_susceptibility(st, U, _k_vec(dim, 0), z6, probe_A="kinetic", is_pure=True, freq_chunk=32)
        )
        chi1_den = np.asarray(
            lr.bh_woodbury_susceptibility(st, U, _k_vec(dim, 1), z6, probe_A="density", is_pure=True, freq_chunk=32)
        )
        ward_max = float(np.max(np.abs(chi0_den)))
        assert ward_max < 1e-10, f"Ward violation in {dim}D: {ward_max}"
        Z0_kin = np.maximum(-chi0_kin.imag / math.pi, 0.0)
        Z1_den = np.maximum(-chi1_den.imag / math.pi, 0.0)
        fig6_data[dim] = {"w": w6, "Z0_kin": Z0_kin, "Z1_den": Z1_den, "ward_max": ward_max}
        for wi, zk, zd, c0 in zip(w6, Z0_kin, Z1_den, np.abs(chi0_den)):
            rows_fig6.append(
                {
                    "dim": dim,
                    "N": st.n_sites,
                    "omega": float(wi),
                    "Z_kinetic_k0": float(zk),
                    "Z_density_k1": float(zd),
                    "abs_chi_density_k0": float(c0),
                }
            )
        dt = time.perf_counter() - t0
        timings5[dim] = dt
        print(
            f"[Figs. 5-6] {dim}D N={st.n_sites:5d}: {dt:.2f}s | "
            f"Ward max|chi_nn(k=0)|={ward_max:.2e}, "
            f"max Z_kin(k=0)={Z0_kin.max():.3e}, max Z_den(k1)={Z1_den.max():.3e}"
        )

    write_rows(HERE / "fig5_slices.csv", rows_slices)
    write_rows(HERE / "fig6_k0_ward.csv", rows_fig6)
    return heatmaps, slices, fig6_data, timings5


@plotting.style()
def plot_fig5_6(heatmaps, slices, fig6_data) -> None:
    fig = Figure(figsize=(10.5, 8.8))
    gs = GridSpec(4, 4, figure=fig, height_ratios=[1.0, 1.0, 1.0, 1.05], hspace=0.34, wspace=0.22)

    slice_colors = [TEAL, AMBER, plotting.BLUE]
    ylims = {1: (0.0, 13.0), 2: (0.0, 24.5), 3: (0.0, 36.0)}
    size_tags = {1: r"$\dim=1$ ($501$)", 2: r"$\dim=2$ ($101^2$)", 3: r"$\dim=3$ ($41^3$)"}

    pcm_ref = None
    for row_i, dim in enumerate((1, 2, 3)):
        for p_idx, (probe, p_title) in enumerate((("density", "(a) Density variation"), ("kinetic", "(b) Lattice modulation"))):
            ax_sl = fig.add_subplot(gs[row_i, 2 * p_idx])
            ax_hm = fig.add_subplot(gs[row_i, 2 * p_idx + 1])

            for col, sl in zip(slice_colors, slices[(dim, probe)]):
                ax_sl.plot(sl["Z"], sl["w"], color=col, lw=1.05, label=rf"${sl['frac']:.2f}\pi$")
            ax_sl.set_xscale("log")
            ax_sl.set_xlim(1e-8, 1e4)
            ax_sl.set_ylim(*ylims[dim])
            ax_sl.set_xticks([1e-6, 1e-3, 1.0, 1e3])
            if row_i == 0:
                ax_sl.set_title(f"{p_title} — slices", fontsize=8.8)
            if p_idx == 0:
                ax_sl.set_ylabel(r"$\omega$")
            else:
                ax_sl.set_yticklabels([])
            if row_i < 2:
                ax_sl.set_xticklabels([])
            else:
                ax_sl.set_xlabel(r"$Z_k(\omega)$")
            if row_i == 0 and p_idx == 0:
                ax_sl.legend(loc="upper right", fontsize=6.5, handlelength=1.2, title=r"$2\pi k_x/N_x$", title_fontsize=6.5)

            hm = heatmaps[(dim, probe)]
            pcm = ax_hm.pcolormesh(
                hm["theta"],
                hm["w"],
                hm["Z"].T,
                norm=LogNorm(vmin=1e-7, vmax=1e2),
                cmap="magma_r",
                shading="auto",
                rasterized=True,
            )
            pcm_ref = pcm
            for col, sl in zip(slice_colors, slices[(dim, probe)]):
                ax_hm.axvline(sl["theta"], color=col, lw=0.95, alpha=0.9)
            _format_pi_ticks(ax_hm)
            ax_hm.set_ylim(*ylims[dim])
            ax_hm.set_yticklabels([])
            if row_i == 0:
                ax_hm.set_title(f"{p_title} ($U=0.1$)", fontsize=8.8)
            if row_i < 2:
                ax_hm.set_xticklabels([])
            else:
                ax_hm.set_xlabel(r"$2\pi k_x / N_x$")
            if p_idx == 1:
                ax_hm.text(
                    1.04,
                    0.5,
                    size_tags[dim],
                    transform=ax_hm.transAxes,
                    rotation=90,
                    va="center",
                    ha="left",
                    fontsize=8.2,
                    color=plotting.INK,
                )

    # Colorbar alongside top 3 rows? Place cleanly on right of row 0..2 via figure colorbar:
    # Bottom row (Fig. 6): 3 wide panels spanning the 4 columns using subgridspec!
    gs_bot = gs[3, :].subgridspec(1, 3, wspace=0.22)
    for col_i, dim in enumerate((1, 2, 3)):
        ax6 = fig.add_subplot(gs_bot[0, col_i])
        d6 = fig6_data[dim]
        w6 = d6["w"]
        # Exclude the k=1 Goldstone peak below the k=0 continuum edge when showing continuum comparison,
        # OR show full spectrum on log scale so BOTH the k=0 kinetic continuum and k=2pi/L density are crystal-clear!
        ax6.plot(w6, np.maximum(d6["Z0_kin"], 1e-9), color=AMBER, lw=1.35, label=r"$Z_0^{\mathrm{kinetic}}(\omega)$ ($k=0$)")
        ax6.plot(
            w6,
            np.maximum(d6["Z1_den"], 1e-9),
            color=plotting.BLUE,
            lw=1.15,
            ls="--",
            label=r"$Z_{k_1}^{\mathrm{density}}(\omega)$ ($k_1 = 2\pi/L$)",
        )
        ax6.set_yscale("log")
        ax6.set_ylim(1e-5, 1e3)
        ax6.set_xlim(0.0, ylims[dim][1])
        ax6.set_xlabel(r"$\omega$")
        if col_i == 0:
            ax6.set_ylabel(r"$Z(\omega)$")
        ax6.set_title(rf"Fig. 6 ($\dim={dim}$): $k=0$ modulation vs Ward ID", fontsize=8.6)
        ax6.text(
            0.97,
            0.06,
            r"Ward ID ($k=0$):" + "\n" + rf"$\max|\chi_{{nn}}(0)| = {d6['ward_max']:.1e}$",
            transform=ax6.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.0,
            color=plotting.RUST,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=plotting.GRAY, lw=0.45, alpha=0.92),
        )
        if col_i == 0:
            ax6.legend(loc="upper right", fontsize=6.8)

    if pcm_ref is not None:
        cbar = fig.colorbar(pcm_ref, ax=fig.axes[:12], shrink=0.68, pad=0.04, aspect=32)
        cbar.set_label(r"$Z_k(\omega) = -\frac{1}{\pi}\mathrm{Im}\,\chi_k(\omega + i\eta)$", fontsize=8)

    plotting.savepdf(fig, HERE / "fig5_6_spectra.pdf")


# ---------------------------------------------------------------------------
# Figs. 7 & 8: Peak merging into continuum + Real-time Beliaev survival W_k(t)
# ---------------------------------------------------------------------------


def run_fig7_8():
    """Compute Fig. 7 (density spectra k=2,30,60,90) and Fig. 8 (Beliaev survival W_k(t))."""
    N = 501
    U = 0.01
    eps = bh.dispersion_cubic((N,), mu=0.0, J=1.0)
    st = bh.solve_bloch(eps, (N,), U=U, T=0.0)

    # Fig. 7: density response at k = 2, 30, 60, 90 with sharp pole-clustered grid
    w7_base = np.linspace(0.005, 11.8, 1800)
    eta7 = 0.0018
    ks7 = [2, 30, 60, 90]
    data7: dict[int, dict] = {}
    rows7: list[dict] = []

    t0 = time.perf_counter()
    for k in ks7:
        modes = lr.bh_isolated_modes(st, U, k, is_pure=True)
        # Cluster fine points around exact Goldstone and doublon poles so spikes are never missed:
        extras = [w7_base]
        for wp in (modes["omega_G"], modes["omega_D"], modes["continuum_min"]):
            if wp is not None and wp > 0.005:
                offsets = np.array([-8, -4, -2, -1, -0.4, 0.0, 0.4, 1, 2, 4, 8]) * eta7
                pts = wp + offsets
                extras.append(pts[(pts > 0.004) & (pts < 11.85)])
        w7_k = np.unique(np.concatenate(extras))
        z7_k = jnp.asarray(w7_k + 1j * eta7)
        chi = np.asarray(
            lr.bh_woodbury_susceptibility(st, U, k, z7_k, probe_A="density", is_pure=True, freq_chunk=64)
        )
        Z = np.maximum(-chi.imag / math.pi, 1e-10)
        im = int(np.argmax(Z))
        data7[k] = {"w": w7_k, "Z": Z, "modes": modes, "peak_w": float(w7_k[im]), "peak_Z": float(Z[im])}
        print(
            f"[Fig. 7] k={k:2d} ({2*k/N:.3f}pi): peak_w={w7_k[im]:.4f}, "
            f"c=[{modes['continuum_min']:.4f}, {modes['continuum_max']:.4f}], w_D={modes['omega_D']}"
        )
        for wi, zi in zip(w7_k[::2], Z[::2]):
            rows7.append({"k": k, "theta": 2.0 * math.pi * k / N, "omega": float(wi), "Z_density": float(zi)})
    write_rows(HERE / "fig7_merge_spectra.csv", rows7)
    print(f"[Fig. 7] computed in {time.perf_counter() - t0:.2f}s")

    # Fig. 8: real-time 1-particle survival probability W_k(t) via O(N) bh_beliaev_survival
    t_grid = np.linspace(0.0, 500.0, 251)
    # Paper inset momenta (50, 75, 88, 125) plus two momenta bracketing the crossing of the bare dispersion near 0.271pi (60, 69):
    ks8 = [50, 60, 69, 75, 88, 125]
    data8: dict[int, np.ndarray] = {}
    rows8: list[dict] = []
    t1 = time.perf_counter()
    for k in ks8:
        tk0 = time.perf_counter()
        W = np.asarray(lr.bh_beliaev_survival(st, U, k, jnp.asarray(t_grid), steps=160))
        data8[k] = W
        imin = int(np.argmin(W))
        print(
            f"[Fig. 8] k={k:3d} ({2*k/N:.3f}pi) [{time.perf_counter()-tk0:.2f}s]: "
            f"W(0)={W[0]:.4f}, W_min={W[imin]:.4f}@t={t_grid[imin]:.0f}, W(500)={W[-1]:.4f}"
        )
    for it, ti in enumerate(t_grid):
        row = {"t": float(ti)}
        for k in ks8:
            row[f"W_k{k}"] = float(data8[k][it])
        rows8.append(row)
    write_rows(HERE / "fig8_beliaev_survival.csv", rows8)
    print(f"[Fig. 8] all {len(ks8)} curves computed in {time.perf_counter() - t1:.2f}s")

    # Compact continuum envelope for insets of Figs. 7 and 8:
    k_env = np.arange(0, 251, 2)
    E_p = np.asarray(st.E_k)
    p_all = np.arange(N)
    cmin_env = np.array([float(np.min(E_p + E_p[(int(k) - p_all) % N])) for k in k_env])
    cmax_env = np.array([float(np.max(E_p + E_p[(int(k) - p_all) % N])) for k in k_env])
    env = {"theta": 2.0 * math.pi * k_env / N, "c_min": cmin_env, "c_max": cmax_env}
    return data7, data8, t_grid, env


@plotting.style()
def plot_fig7_8(data7, data8, t_grid, env) -> None:
    N = 501
    fig = Figure(figsize=(9.8, 4.68))
    ax7, ax8 = fig.subplots(1, 2)

    # Panel (a): Fig. 7 — peak merging into continuum
    cols7 = {2: plotting.BLUE, 30: TEAL, 60: AMBER, 90: PURPLE}
    for k in (2, 30, 60, 90):
        d = data7[k]
        ax7.plot(d["w"], d["Z"], color=cols7[k], lw=1.1, label=rf"$k={k}\ ({2*k/N:.2f}\pi)$")
    ax7.set_yscale("log")
    ax7.set_xlim(0.0, 11.8)
    ax7.set_ylim(2e-6, 4e5)
    ax7.set_xlabel(r"$\omega$")
    ax7.set_ylabel(r"$Z_k^{\mathrm{density}}(\omega)$")
    ax7.set_title(r"Fig. 7: Peak merging into continuum ($N=501,\ U=0.01$)")
    ax7.legend(loc="upper center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.50, -0.15))
    ax7.annotate(
        "Broadened Beliaev\nresonance ($k=90$)",
        xy=(2.43, 2.5e3),
        xytext=(3.2, 4.5e4),
        arrowprops=dict(arrowstyle="->", color=PURPLE, lw=0.8),
        fontsize=7.2,
        color=PURPLE,
    )
    ax7.annotate(
        "Doublon spikes",
        xy=(10.67, 8e-3),
        xytext=(7.6, 8e-2),
        arrowprops=dict(arrowstyle="->", color=PURPLE, lw=0.75),
        fontsize=7.2,
        color=PURPLE,
    )

    ins7 = ax7.inset_axes([0.56, 0.56, 0.41, 0.39])
    ins7.fill_between(env["theta"], env["c_min"], env["c_max"], color=APRICOT, alpha=0.88)
    ins7.plot(env["theta"], env["c_min"], color=plotting.INK, lw=0.6)
    ins7.plot(env["theta"], env["c_max"], color=plotting.INK, lw=0.6)
    for k in (2, 30, 60, 90):
        ins7.axvline(2.0 * math.pi * k / N, color=cols7[k], lw=1.1)
    ins7.set_xlim(0.0, np.pi)
    ins7.set_ylim(0.0, 12.2)
    ins7.set_xticks([0.0, np.pi / 2, np.pi])
    ins7.set_xticklabels([r"$0$", r"$\pi/2$", r"$\pi$"], fontsize=6.8)
    ins7.set_yticks([0, 6, 12])
    ins7.tick_params(labelsize=6.8)
    ins7.set_ylabel(r"$\omega$", fontsize=7)
    ins7.spines["top"].set_visible(True)
    ins7.spines["right"].set_visible(True)

    # Panel (b): Fig. 8 — Beliaev damping survival probability W_k(t)
    # Paper inset momenta (1907.04837 Fig. 8): 0.20pi, 0.30pi, 0.35pi, 0.50pi -> k = 50, 75, 88, 125.
    # k = 60 and k = 69 are additional momenta on either side of the crossing of the bare dispersion near 0.271pi.
    plot_specs8 = [
        (50, plotting.BLUE, "-", r"$0.20\pi\ (k=50)$ [paper]"),
        (60, TEAL, "-", r"$0.24\pi\ (k=60)$"),
        (69, AMBER, "-", r"$0.275\pi\ (k=69)$"),
        (75, OLIVE, "-.", r"$0.30\pi\ (k=75)$ [paper]"),
        (88, plotting.RUST, "--", r"$0.35\pi\ (k=88)$ [paper]"),
        (125, PURPLE, "-", r"$0.50\pi\ (k=125)$ [paper]"),
    ]
    for k, col, ls, lab in plot_specs8:
        ax8.plot(t_grid, data8[k], color=col, ls=ls, lw=1.25, label=lab)
    ax8.set_xlim(0.0, 500.0)
    ax8.set_ylim(-0.02, 1.08)
    ax8.set_xlabel(r"Time $t$")
    ax8.set_ylabel(r"$W_k(t) = |\langle \psi_k(0) | e^{K_k t} | \psi_k(0) \rangle_h|^2$")
    ax8.set_title(r"Fig. 8: Real-time 1-particle survival & Beliaev damping")
    ax8.legend(loc="upper center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.50, -0.15))

    ins8 = ax8.inset_axes([0.55, 0.34, 0.42, 0.38])
    ins8.fill_between(env["theta"], env["c_min"], env["c_max"], color=APRICOT, alpha=0.88)
    ins8.plot(env["theta"], env["c_min"], color=plotting.INK, lw=0.6)
    ins8.plot(env["theta"], env["c_max"], color=plotting.INK, lw=0.6)
    for k, col, ls, _ in plot_specs8:
        ins8.axvline(2.0 * math.pi * k / N, color=col, ls=ls, lw=1.0)
    ins8.set_xlim(0.0, np.pi)
    ins8.set_ylim(0.0, 12.2)
    ins8.set_xticks([0.0, np.pi / 2, np.pi])
    ins8.set_xticklabels([r"$0$", r"$\pi/2$", r"$\pi$"], fontsize=6.8)
    ins8.set_yticks([0, 6, 12])
    ins8.tick_params(labelsize=6.8)
    ins8.set_ylabel(r"$\omega$", fontsize=7)
    ins8.spines["top"].set_visible(True)
    ins8.spines["right"].set_visible(True)

    plotting.savepdf(fig, HERE / "fig7_8_merge_beliaev.pdf")


# ---------------------------------------------------------------------------
# Thermal Extension: First-order branch crossing + Landau scattering band
# ---------------------------------------------------------------------------


def landau_state(eps, shape, T, rows):
    """Record all stationary free energies used to select a spectrum."""
    branches = bh.solve_bloch_branches(eps, shape, U=1.0, T=T)
    free = {name: float(st.free_energy(eps, 1.0, T)) / np.prod(shape)
            for name, st in branches.items()}
    chosen = min(free, key=free.get)
    for name, value in free.items():
        rows.append(dict(dim=len(shape), L=shape[0], T=T, branch=name,
                         F_per_site=float(value), selected=name == chosen))
    return branches[chosen]


def run_thermal_extension():
    """Compute finite-T branch competition F_SF(T) vs F_normal(T) and thermal Landau spectra."""
    # (a) 1D N=101, U=1, mu=0 across T in [0, 3.6]
    N_a = 101
    U_a = 1.0
    eps_a = bh.dispersion_cubic((N_a,), mu=0.0, J=1.0)
    Ts = np.unique(np.concatenate([np.linspace(0.0, 3.5, 71), np.linspace(2.0, 2.6, 31)]))

    rows_br: list[dict] = []
    F_sf_list, F_nm_list, n0_sf_list = [], [], []
    for T in Ts:
        br = bh.solve_bloch_branches(eps_a, (N_a,), U=U_a, T=float(T))
        f_sf = float(br["superfluid"].free_energy(eps_a, U_a, float(T))) / N_a if "superfluid" in br else np.nan
        n0_sf = float(br["superfluid"].beta0 ** 2) / N_a if "superfluid" in br else np.nan
        f_nm = float(br["normal"].free_energy(eps_a, U_a, float(T))) / N_a if "normal" in br else np.nan
        eq = bh.solve_bloch(eps_a, (N_a,), U=U_a, T=float(T))
        F_sf_list.append(f_sf)
        F_nm_list.append(f_nm)
        n0_sf_list.append(n0_sf)
        rows_br.append(
            {
                "T": float(T),
                "F_sf_per_site": f_sf,
                "F_normal_per_site": f_nm,
                "n0_sf": n0_sf,
                "eq_phase": eq.phase,
                "eq_n0": float(eq.beta0 ** 2) / N_a,
            }
        )
    write_rows(HERE / "fig_thermal_branches.csv", rows_br)

    # Locate exact first-order crossing T_c and spinodal T_spin:
    F_sf_arr = np.array(F_sf_list)
    F_nm_arr = np.array(F_nm_list)
    diff = F_sf_arr - F_nm_arr
    valid = np.isfinite(diff)
    idx_v = np.where(valid)[0]
    T_c = float("nan")
    for a, b in zip(idx_v[:-1], idx_v[1:]):
        if diff[a] <= 0.0 < diff[b]:
            frac = -diff[a] / (diff[b] - diff[a])
            T_c = float(Ts[a] + frac * (Ts[b] - Ts[a]))
            break
    T_spin = float(Ts[np.where(np.isfinite(F_sf_arr))[0][-1]])
    print(f"[Thermal (a)] 1D N=101, U=1, mu=0: first-order T_c = {T_c:.4f}, SF spinodal T_spin = {T_spin:.4f}")

    # (b, c) Density spectral function across T = 0, 0.5, 1.5, 4.0 in 1D (N=201) and 2D (51^2)
    T_list = [0.0, 0.5, 1.5, 4.0]
    landau_specs = [
        (1, (201,), (30,), np.linspace(0.04, 12.5, 480), 0.015),
        (2, (51, 51), (8, 0), np.linspace(0.04, 24.0, 480), 0.018),
    ]
    landau_data: dict[int, dict] = {}
    rows_l: list[dict] = []
    branch_rows = []
    for dim, shape, k_t, w_grid, eta in landau_specs:
        eps = bh.dispersion_cubic(shape, mu=0.0, J=1.0)
        z_grid = jnp.asarray(w_grid + 1j * eta)
        curves = {}
        bounds = {}
        for T in T_list:
            st = landau_state(eps, shape, T, branch_rows)
            Ep = np.asarray(st.E_k)
            # E is even in momentum, so E(k - p) = E(p - k).
            Eq = np.roll(Ep.reshape(shape), k_t, axis=tuple(range(dim))).ravel()
            chi = np.asarray(
                lr.bh_woodbury_susceptibility(
                    st, 1.0, k_t, z_grid, probe_A="density", is_pure=(T == 0.0), freq_chunk=32
                )
            )
            Z = np.maximum(-chi.imag / math.pi, 1e-10)
            curves[T] = {"Z": Z, "phase": st.phase, "n0": float(st.beta0 ** 2) / st.n_sites}
            bounds[T] = {
                "landau_max": float(np.max(np.abs(Ep - Eq))),
                "pair_min": float(np.min(Ep + Eq)),
                "pair_max": float(np.max(Ep + Eq)),
            }
            for wi, zi in zip(w_grid[::2], Z[::2]):
                rows_l.append(
                    {
                        "dim": dim,
                        "T": T,
                        "phase": st.phase,
                        "omega": float(wi),
                        "Z_density": float(zi),
                        "landau_max": bounds[T]["landau_max"],
                        "pair_min": bounds[T]["pair_min"],
                        "pair_max": bounds[T]["pair_max"],
                    }
                )
        landau_data[dim] = {"w": w_grid, "curves": curves, "bounds": bounds, "k": k_t, "shape": shape}

    write_rows(HERE / "fig_thermal_landau.csv", rows_l)
    write_rows(HERE / "fig_thermal_selection.csv", branch_rows, lineterminator="\n")
    return {
        "Ts": Ts,
        "F_sf": F_sf_arr,
        "F_nm": F_nm_arr,
        "n0_sf": np.array(n0_sf_list),
        "T_c": T_c,
        "T_spin": T_spin,
    }, landau_data


@plotting.style()
def plot_thermal_extension(branch_data, landau_data) -> None:
    fig = Figure(figsize=(10.4, 3.65))
    ax_a, ax_b, ax_c = fig.subplots(1, 3)

    # Panel (a): Free-energy branch crossing F_SF(T) vs F_normal(T)
    Ts = branch_data["Ts"]
    F_sf = branch_data["F_sf"]
    F_nm = branch_data["F_nm"]
    T_c = branch_data["T_c"]
    T_spin = branch_data["T_spin"]

    sf_stable = np.isfinite(F_sf) & (Ts <= T_c + 1e-9)
    sf_meta = np.isfinite(F_sf) & (Ts >= T_c - 1e-9)
    nm_valid = np.isfinite(F_nm)

    ax_a.axvspan(T_c, T_spin, color="#FBE8D3", alpha=0.8, zorder=0, label="Metastable SF window")
    ax_a.plot(Ts[sf_stable], F_sf[sf_stable], color=plotting.BLUE, lw=1.6, label=r"$F_{\mathrm{SF}}/N$ (stable)")
    ax_a.plot(Ts[sf_meta], F_sf[sf_meta], color=plotting.BLUE, lw=1.35, ls="--", label=r"$F_{\mathrm{SF}}/N$ (metastable)")
    ax_a.plot(Ts[nm_valid], F_nm[nm_valid], color=plotting.RUST, lw=1.55, label=r"$F_{\mathrm{normal}}/N$")
    ax_a.axvline(T_c, color=plotting.INK, ls=":", lw=0.9)
    ax_a.text(T_c - 0.06, -4.45, rf"$T_c \approx {T_c:.2f}$", ha="right", fontsize=7.6, color=plotting.INK)
    ax_a.set_xlim(0.0, 3.5)
    ax_a.set_ylim(-4.65, -0.95)
    ax_a.set_xlabel(r"Temperature $T$")
    ax_a.set_ylabel(r"Free energy per site $F / N$")
    ax_a.set_title(r"(a) First-order crossing (1D $N=101,\ U=1$)", fontsize=8.8)
    ax_a.legend(loc="lower left", fontsize=6.8)

    # Inset showing discontinuous jump in condensate density n_0(T):
    ins_a = ax_a.inset_axes([0.55, 0.56, 0.41, 0.36])
    eq_n0 = np.where(Ts <= T_c, branch_data["n0_sf"], 0.0)
    ins_a.plot(Ts[sf_meta], branch_data["n0_sf"][sf_meta], color=plotting.BLUE, ls="--", lw=1.0)
    ins_a.plot(Ts, eq_n0, color=plotting.BLUE, lw=1.25)
    ins_a.axvline(T_c, color=plotting.INK, ls=":", lw=0.75)
    ins_a.set_xlim(0.0, 3.2)
    ins_a.set_ylim(-0.1, 2.35)
    ins_a.set_xticks([0, 1, 2, 3])
    ins_a.set_yticks([0, 1, 2])
    ins_a.tick_params(labelsize=6.5)
    ins_a.set_ylabel(r"$n_0$", fontsize=7)
    ins_a.set_xlabel(r"$T$", fontsize=7)
    ins_a.spines["top"].set_visible(True)
    ins_a.spines["right"].set_visible(True)

    # Panels (b) and (c): Thermal Landau scattering band in 1D and 2D
    t_colors = {0.0: plotting.INK, 0.5: plotting.BLUE, 1.5: AMBER, 4.0: plotting.RUST}
    panel_meta = [
        (ax_b, 1, r"(b) 1D $N=201,\ k=30\ (0.30\pi)$", 12.2),
        (ax_c, 2, r"(c) 2D $51^2,\ \mathbf{k}=(8,0)\ (0.31\pi)$", 14.5),
    ]
    for ax, dim, title, w_hi in panel_meta:
        ld = landau_data[dim]
        w = ld["w"]
        b15 = ld["bounds"][1.5]
        ax.axvspan(0.0, b15["landau_max"], color=LIGHT_BLUE, alpha=0.65, zorder=0)
        ax.axvspan(b15["pair_min"], w_hi, color=APRICOT, alpha=0.55, zorder=0)
        for T in (0.0, 0.5, 1.5, 4.0):
            c = ld["curves"][T]
            tag = "SF" if c["phase"] == "superfluid" else "normal"
            ls = "--" if T == 0.0 else "-"
            ax.plot(w, c["Z"], color=t_colors[T], ls=ls, lw=1.2, label=rf"$T={T:g}$ ({tag})")
        ax.set_yscale("log")
        ax.set_xlim(0.0, w_hi)
        ax.set_ylim(2e-4, 30.0)
        ax.set_xlabel(r"$\omega$")
        if dim == 1:
            ax.set_ylabel(r"$Z_k^{\mathrm{density}}(\omega)$")
        ax.set_title(title, fontsize=8.8)
        ax.text(
            0.18,
            4e-4,
            "Landau\n" + r"$|E_p - E_{k-p}|$",
            ha="left",
            va="bottom",
            fontsize=6.4,
            color=plotting.BLUE,
        )
        ax.text(
            0.5 * (b15["pair_min"] + w_hi),
            4e-4,
            "Pair creation\n" + r"$E_p + E_{k-p}$",
            ha="center",
            va="bottom",
            fontsize=6.6,
            color=plotting.INK,
        )
        ax.legend(loc="upper right", fontsize=6.8)

    plotting.savepdf(fig, HERE / "fig_thermal_extension.pdf")


def main() -> None:
    t0 = time.perf_counter()
    with jax.enable_x64():
        data2, data3, _ = run_fig2_3()
        plot_fig2_3(data2, data3)

        heatmaps, slices, fig6_data, _ = run_fig5_6()
        plot_fig5_6(heatmaps, slices, fig6_data)

        data7, data8, t_grid, env = run_fig7_8()
        plot_fig7_8(data7, data8, t_grid, env)

        branch_data, landau_data = run_thermal_extension()
        plot_thermal_extension(branch_data, landau_data)
    print(f"Done dispersion_and_spectra.py in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
