"""Reproduce arXiv:2306.09075 Figs. 1, 5, 6, 7, and 8 using `BeyondBogoliubovBosePolaron`.

Supports modular execution (`--task fig5|fig6|fig1_7|fig8|all`) and instant `--plot-only`
re-rendering from per-figure cached NetCDF files:
  - data_2306_fig5.nc   -> fig_2306_5_cs_gs_de.pdf
  - data_2306_fig6.nc   -> fig_2306_6_lics_phase.pdf
  - data_2306_fig1_7.nc -> fig_2306_1_overview.pdf, fig_2306_7_stab_diag.pdf
  - data_2306_fig8.nc   -> fig_2306_8_gs_vs_de.pdf
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import jax
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.gridspec import GridSpec
import numpy as np
import xarray as xr

from gaussianx import plotting
from gaussianx.experiment import Config, Run, read_arrays, sweep, write_arrays
from gaussianx.models import bose_polaron as bp
from gaussianx.quadrature import QuadratureGrid
from gaussianx.results import NotConverged


OUT = Path(__file__).resolve().parent
ASSETS = OUT.parents[1] / "docs" / "assets" / "benchmarks" / "christianen_bose_polaron"
# Dimension names of the cached arrays of each figure. Arrays left out are scalars.
_VAC_5 = ["E_dimer", *(f"E_{kind}_{tag}" for tag in ("15", "27") for kind in ("tri", "c1", "c2"))]
DIMS = {
    "fig5": {
        **{name: ("n0_exps",) for name in ("n0_exps", "ac_inv_15", "E_pol_ac_15", "E_clu_ac_15")},
        **{f"inv_a_{tag}": (f"inv_a_{tag}",) for tag in ("15", "27")},
        **{f"E_{kind}_{tag}": ("n0_exps", f"inv_a_{tag}") for tag in ("15", "27") for kind in ("gs", "de")},
        **{name: ("inv_a_vac",) for name in ("inv_a_vac", *_VAC_5)},
    },
    "fig6": {
        **{name: ("aB_curves",) for name in ("aB_curves", "n0_end_a", "ac_end_a")},
        "n0_grid_a": ("n0_grid_a",),
        "ac_panel_a": ("aB_curves", "n0_grid_a"),
        "ia_grid_bc": ("ia_grid_bc",),
        **{name: ("n0_grid_b",) for name in ("n0_grid_b", "ac_b", "a1_b")},
        "E_map_b": ("ia_grid_bc", "n0_grid_b"),
        **{name: ("aB_grid_c",) for name in ("aB_grid_c", "ac_c", "a1_c")},
        "E_map_c": ("ia_grid_bc", "aB_grid_c"),
    },
    "fig1_7": {
        **{name: ("f1a_lvdw_a",) for name in ("f1a_lvdw_a", "f1a_E_gs", "f1a_E_de")},
        "f1a_clu_lvdw": ("f1a_clu_lvdw",),
        "f1a_clu_E": ("f1a_clu_lvdw",),
        "mass_grid": ("mass_grid",),
        "ab_grid": ("ab_grid",),
        **{f"ac_map_{tag}": ("mass_grid", "ab_grid") for tag in ("1e6", "1e5", "1e4")},
        **{f"ab_bound_{tag}": ("mass_grid",) for tag in ("1e6", "1e5", "1e4")},
    },
    "fig8": {
        "inv_a_rows": ("inv_a_rows",),
        "mass_grid": ("mass_grid",),
        "ab_grid": ("ab_grid",),
        "E_gs": ("inv_a_rows", "mass_grid", "ab_grid"),
        "E_de": ("inv_a_rows", "mass_grid", "ab_grid"),
    },
}


def _make_sweep_template(
    L_U: float, *, L_g: float = 1.0, n_grid: int = 20, l_max: int = 3
) -> bp.BeyondBogoliubovBosePolaron:
    """Build one model whose radial kernels and compiled solver serve every (M, n0, a_B, inv_a) of a sweep."""
    k_grid = bp.SphericalMomentumGrid.log_mapped(int(n_grid), cutoff=9.0 / L_g, k_min=1e-3 / L_g)
    r_bps = [0.0, 1.5 * L_U, 4.0 * L_U, 8.0 * L_U, 20.0 * L_U, 55.0 * L_U, 150.0 * L_g, 280.0 * L_g]
    r_grid = QuadratureGrid.composite_gauss_legendre(r_bps, 8)
    return bp.BeyondBogoliubovBosePolaron.create(
        1.0, 0.0, 1e-5, 1.0, L_g=L_g, L_U=L_U, l_max=l_max, grid=k_grid, r_grid=r_grid
    )


def hysteresis_sweep(
    model: bp.BeyondBogoliubovBosePolaron,
    inv_a_grid: np.ndarray,
    *,
    refine_steps: int,
    find_first_order: bool = False,
) -> dict[str, np.ndarray | float | bool]:
    r"""Follow the Gaussian polaron forward and the cluster backward over `inv_a_grid`, and locate the instability.

    `E_fwd` holds the energies of the forward sweep. If the two sweeps differ (`has_instability`), `inv_a_instab`
    is the point where the polaron stops being a minimum, from `refine_steps` bisections, with the energies
    `E_pol_ac` and `E_clu_ac` of both states there. With `find_first_order`, `inv_a_first` is the point where the
    energies cross. NaN stands for a point outside of the grid and for the energy of an unfinished cluster.
    """

    def solve(inv_a, init=None, branch="polaron"):
        try:
            return model.with_params(inv_a_IB=float(inv_a)).solve_gaussian(init=init, branch=branch)
        except NotConverged as error:
            # Clusters of hundreds of bosons converge slowly, but any state this low tells them from the polaron.
            if error.result.aux["N_ex"] < 40.0:
                raise
            return error.result

    def energy(found):
        return found.objective if found.converged else float("nan")

    def is_cluster(E_c, N_c, E_p, N_p):
        """Whether a state of energy `E_c` with `N_c` bosons is a cluster next to the polaron (`E_p`, `N_p`)."""
        return (E_c < 1.25 * E_p) & (np.abs(E_c - E_p) > 0.20 * np.abs(E_p)) & (N_c - N_p > 1.2)

    n = len(inv_a_grid)
    forward = []
    for inv_a in inv_a_grid:
        forward.append(solve(inv_a, init=forward[-1].value if forward else None))
    E_fwd, N_fwd = np.array([(g.objective, g.aux["N_ex"]) for g in forward]).T
    E_bwd, N_bwd = E_fwd.copy(), N_fwd.copy()

    # Backward from the lower of the two states at the end, until the cluster has turned into the polaron.
    cluster = min(solve(inv_a_grid[-1], branch="cluster"), forward[-1], key=lambda g: g.objective)
    E_bwd[-1], N_bwd[-1] = cluster.objective, cluster.aux["N_ex"]
    differed = False
    for i in reversed(range(n - 1)):
        cluster = solve(inv_a_grid[i], init=cluster.value)
        E_bwd[i], N_bwd[i] = cluster.objective, cluster.aux["N_ex"]
        merged = abs(E_bwd[i] - E_fwd[i]) < 0.05 * abs(E_fwd[i]) and abs(N_bwd[i] - N_fwd[i]) < 0.5
        if is_cluster(E_bwd[i], N_bwd[i], E_fwd[i], N_fwd[i]):
            differed = True
        elif (differed and merged) or (N_bwd[-1] <= 3.0 and N_bwd[i] < 1.5):
            break

    hysteresis = is_cluster(E_bwd, N_bwd, E_fwd, N_fwd)
    ratios = np.abs(E_fwd[1:]) / np.maximum(np.abs(E_fwd[:-1]), 1e-30)
    jump = int(np.argmax(ratios))
    if not hysteresis.any() and ratios[jump] > 2.2 and N_fwd[jump + 1] - N_fwd[jump] > 2.5:
        # A hysteresis narrower than the spacing of the grid shows between the two points of a jump.
        middle = 0.5 * (inv_a_grid[jump] + inv_a_grid[jump + 1])
        polaron, cluster = solve(middle, init=forward[jump].value), solve(middle, init=forward[jump + 1].value)
        if cluster.objective < 1.20 * polaron.objective and cluster.aux["N_ex"] - polaron.aux["N_ex"] > 1.5:
            hysteresis[jump] = True

    out = {"has_instability": False, "E_fwd": np.array([energy(g) for g in forward])}
    out |= dict.fromkeys(("inv_a_instab", "inv_a_first", "E_pol_ac", "E_clu_ac"), float("nan"))
    inside = np.flatnonzero(hysteresis & (N_fwd < 40.0))
    if inside.size == 0:
        inside = np.flatnonzero(hysteresis)
    if inside.size == 0:
        return out
    breaks = np.flatnonzero(np.diff(inside) > 1)
    first, last = int(inside[0]), int(inside[breaks[0]] if breaks.size else inside[-1])

    if last + 1 < n:
        (lo, hi), (polaron, cluster) = inv_a_grid[last : last + 2], forward[last : last + 2]
        for _ in range(refine_steps):
            middle = 0.5 * (lo + hi)
            found = solve(middle, init=polaron.value)
            to_polaron, to_cluster = (
                abs(math.log(max(abs(found.objective), 1e-30) / max(abs(g.objective), 1e-30))) for g in (polaron, cluster)
            )
            gained, step = found.aux["N_ex"] - polaron.aux["N_ex"], cluster.aux["N_ex"] - polaron.aux["N_ex"]
            if to_polaron <= to_cluster and gained < 0.5 * max(2.0, step):
                lo, polaron = middle, found
            else:
                hi, cluster = middle, found
        cluster = solve(lo, init=cluster.value)
        if cluster.objective >= 1.15 * polaron.objective or cluster.aux["N_ex"] - polaron.aux["N_ex"] <= 1.2:
            return out
        out |= {"inv_a_instab": 0.5 * (lo + hi), "E_pol_ac": polaron.objective, "E_clu_ac": energy(cluster)}
    out["has_instability"] = True

    if find_first_order and first == 0:
        out["inv_a_first"] = inv_a_grid[0]
    elif find_first_order:
        cluster = solve(inv_a_grid[first], branch="cluster")
        previous, gap = inv_a_grid[first], E_bwd[first] - E_fwd[first]
        out["inv_a_first"] = previous
        for inv_a in np.linspace(inv_a_grid[first], inv_a_grid[first - 1], 7)[1:]:
            cluster = solve(inv_a, init=cluster.value)
            new_gap = cluster.objective - np.interp(inv_a, inv_a_grid, E_fwd)
            if cluster.aux["N_ex"] < N_fwd[first] + 1.0 or new_gap >= 0.0:
                fraction = gap / (gap - new_gap) if gap < 0.0 < new_gap else 0.5
                out["inv_a_first"] = previous + fraction * (inv_a - previous)
                break
            previous, gap = inv_a, new_gap
    return out


def bisect_instability_end(model_at, lo: float, hi: float, ac_lo: float, inv_a_grid) -> tuple[float, float, float]:
    r"""Bisect four times between a parameter `lo` with an instability, at $a_c^{-1}$ = `ac_lo`, and `hi` without one.

    `model_at(x)` is the model at the parameter `x`. Returns the last `lo`, `hi` and `ac_lo`.
    """
    for _ in range(4):
        middle = 0.5 * (lo + hi)
        found = hysteresis_sweep(model_at(middle), inv_a_grid, refine_steps=4)
        if found["has_instability"]:
            lo, ac_lo = middle, float(found["inv_a_instab"])
        else:
            hi = middle
    return lo, hi, ac_lo


# ==========================================================================
# Task A: arXiv:2306.09075 Fig. 5 (Multi-density GS & DE + dimer/trimer/clusters)
# ==========================================================================


def compute_fig5() -> dict[str, np.ndarray]:
    t0 = time.perf_counter()
    M = 6.0 / 133.0
    L_U = 2.3
    n_grid, l_max = 26, 3
    n0_exps = np.array([-5.5, -5.0, -4.5, -4.0, -3.5, -3.0], dtype=np.float64)
    n0_vals = 10.0 ** n0_exps

    inv_a_15 = np.linspace(-0.70, 0.20, 33)
    inv_a_27 = np.linspace(-0.40, 0.50, 33)

    out: dict[str, np.ndarray] = {
        "n0_exps": n0_exps,
        "inv_a_15": inv_a_15,
        "inv_a_27": inv_a_27,
    }

    # 1. Vacuum dimer, trimer, cluster 1 (phi=0), cluster 2 (phi!=0):
    k_vac = bp.SphericalMomentumGrid.gauss_legendre(36, cutoff=9.0)
    r_vac = QuadratureGrid.composite_gauss_legendre([0.0, 0.5, 1.5, 3.5, 8.0, 18.0, 40.0, 100.0, 220.0], 9)
    vac_tpl = bp.BeyondBogoliubovBosePolaron.create(
        M, 0.0, 0.0, 1.5, L_g=1.0, L_U=L_U, l_max=4, grid=k_vac, r_grid=r_vac
    )
    inv_a_vac = np.linspace(-0.45, 0.50, 39)
    out["inv_a_vac"] = inv_a_vac

    E_dimer = np.full(inv_a_vac.size, np.nan)
    for i, ia in enumerate(inv_a_vac):
        if ia <= 1e-4:
            continue
        mod = vac_tpl.with_params(inv_a_IB=float(ia))
        e_d = mod.solve_double_excitation(sector="single").objective * M
        if e_d < -1e-6:
            E_dimer[i] = e_d
    out["E_dimer"] = E_dimer

    for tag, aB in [("15", 1.5), ("27", 2.7)]:
        E_tri = np.full(inv_a_vac.size, np.nan)
        E_c1 = np.full(inv_a_vac.size, np.nan)
        E_c2 = np.full(inv_a_vac.size, np.nan)
        prev_tri = None
        prev_c1 = None
        prev_c2 = None
        for i in range(inv_a_vac.size - 1, -1, -1):
            ia = float(inv_a_vac[i])
            mod = vac_tpl.with_params(inv_a_IB=ia, a_B=aB)
            res_t = mod.solve_double_excitation(sector="pair", init=prev_tri)
            if res_t.objective * M < -1e-5:
                E_tri[i] = res_t.objective * M
                prev_tri = res_t.value
            g1 = mod.solve_gaussian(init=prev_c1, branch="cluster", fix_phi_zero=True, tol=1e-8)
            if g1.objective * M < -1e-5 and g1.aux["N_ex"] > 0.15:
                E_c1[i] = g1.objective * M
                prev_c1 = g1.value
            else:
                prev_c1 = None
            g2 = mod.solve_gaussian(init=prev_c2, branch="cluster", tol=1e-8)
            if g2.objective * M < -1e-5 and g2.aux["N_ex"] > 0.4:
                E_c2[i] = g2.objective * M
                prev_c2 = g2.value
            else:
                prev_c2 = None
        out[f"E_tri_{tag}"] = E_tri
        out[f"E_c1_{tag}"] = E_c1
        out[f"E_c2_{tag}"] = E_c2
        print(f"  Fig. 5 vacuum a_B={aB}: done ({time.perf_counter() - t0:.1f}s)")

    # 2. Finite-density GS and DE sweeps across 6 densities for a_B = 1.5 and 2.7:
    for tag, aB, ia_grid, find_instab in [("15", 1.5, inv_a_15, True), ("27", 2.7, inv_a_27, False)]:
        E_gs_all = np.zeros((n0_vals.size, ia_grid.size))
        E_de_all = np.zeros((n0_vals.size, ia_grid.size))
        ac_inv_arr = np.full(n0_vals.size, np.nan)
        E_pol_ac_arr = np.full(n0_vals.size, np.nan)
        E_clu_ac_arr = np.full(n0_vals.size, np.nan)

        for d_idx, n0 in enumerate(n0_vals):
            ref_mod = bp.BeyondBogoliubovBosePolaron.create(M, 0.0, float(n0), aB, L_g=1.0, L_U=L_U, n_grid=n_grid, l_max=l_max)

            # DE sweep
            prev_de = None
            for i, ia in enumerate(ia_grid):
                mod = ref_mod.with_params(inv_a_IB=float(ia))
                de = mod.solve_double_excitation(init=prev_de)
                prev_de = de.value
                E_de_all[d_idx, i] = de.objective * M

            # GS sweep (+ hysteresis instability refinement for a_B = 1.5)
            if find_instab:
                hs = hysteresis_sweep(ref_mod, ia_grid, refine_steps=7)
                E_gs_all[d_idx] = hs["E_fwd"] * M
                if hs["has_instability"]:
                    ac_inv_arr[d_idx] = hs["inv_a_instab"]
                    E_pol_ac_arr[d_idx] = hs["E_pol_ac"] * M
                    E_clu_ac_arr[d_idx] = hs["E_clu_ac"] * M
                    print(
                        f"  Fig. 5a n0=10^{n0_exps[d_idx]:.1f}: INSTABILITY at a_c^-1={hs['inv_a_instab']:.4f} "
                        f"(E_pol*M={hs['E_pol_ac']*M:.2e} -> E_clu*M={hs['E_clu_ac']*M:.2e})"
                    )
                else:
                    print(f"  Fig. 5a n0=10^{n0_exps[d_idx]:.1f}: smooth crossover")
            else:
                prev_gs = None
                for i, ia in enumerate(ia_grid):
                    mod = ref_mod.with_params(inv_a_IB=float(ia))
                    g = mod.solve_gaussian(init=prev_gs, tol=1e-7)
                    prev_gs = g.value
                    E_gs_all[d_idx, i] = g.objective * M

        out[f"E_gs_{tag}"] = E_gs_all
        out[f"E_de_{tag}"] = E_de_all
        if find_instab:
            out["ac_inv_15"] = ac_inv_arr
            out["E_pol_ac_15"] = E_pol_ac_arr
            out["E_clu_ac_15"] = E_clu_ac_arr

    write_arrays(OUT / "data_2306_fig5.nc", out, DIMS["fig5"])
    print(f"=== Fig. 5 computed & cached in {time.perf_counter() - t0:.2f} s ===")
    return out


def render_fig5(data: dict[str, np.ndarray]) -> None:
    """Render strict 1-to-1 1x4 PDF for arXiv:2306.09075 Fig. 5."""
    with plotting.style():
        fig = plt.figure(figsize=(10.8, 4.15), constrained_layout=False)
        gs = GridSpec(1, 4, figure=fig, wspace=0.14, left=0.08, right=0.985, top=0.72, bottom=0.15)
        axes = [fig.add_subplot(gs[0, i]) for i in range(4)]
        for ax in axes:
            plotting.box_spines(ax)

        n0_exps = data["n0_exps"]
        dens_cols = ["#22C55E", "#0EA5E9", "#1D4ED8", "#7E22CE", "#C2185B", "#C2610C"]
        ia_vac = data["inv_a_vac"]
        E_dimer = data["E_dimer"]

        specs = [
            (0, "15", "gs", "a)", r"$a_B = 1.5\,L_g$", (-0.70, 0.20)),
            (1, "27", "gs", "b)", r"$a_B = 2.7\,L_g$", (-0.40, 0.50)),
            (2, "15", "de", "c)", r"$a_B = 1.5\,L_g$", (-0.70, 0.20)),
            (3, "27", "de", "d)", r"$a_B = 2.7\,L_g$", (-0.40, 0.50)),
        ]
        leg_handles = {}
        for idx, tag, kind, plbl, subttl, xlim in specs:
            ax = axes[idx]
            ia = data[f"inv_a_{tag}"]
            E_mat = data[f"E_{kind}_{tag}"]
            ls_line = "-" if kind == "gs" else "-."

            # Vacuum curves:
            m_d = np.isfinite(E_dimer)
            h_dim, = ax.plot(ia_vac[m_d], np.abs(E_dimer[m_d]), color="black", ls="--", lw=1.15)
            E_tri = data[f"E_tri_{tag}"]
            m_t = np.isfinite(E_tri)
            h_tri, = ax.plot(ia_vac[m_t], np.abs(E_tri[m_t]), color="black", ls="--", lw=1.1, marker="v", ms=3.5, markevery=3)
            E_c1 = data[f"E_c1_{tag}"]
            m_1 = np.isfinite(E_c1)
            h_c1, = ax.plot(ia_vac[m_1], np.abs(E_c1[m_1]), color="black", ls="-", lw=0.95)
            E_c2 = data[f"E_c2_{tag}"]
            m_2 = np.isfinite(E_c2)
            h_c2, = ax.plot(ia_vac[m_2], np.abs(E_c2[m_2]), color="black", ls="-", lw=2.2)
            if idx == 0:
                leg_handles["dimer"] = h_dim
                leg_handles["trimer"] = h_tri
                leg_handles["c1"] = h_c1
                leg_handles["c2"] = h_c2

            for d_idx, col in enumerate(dens_cols):
                y_abs = np.abs(E_mat[d_idx])
                if idx == 0 and np.isfinite(data["ac_inv_15"][d_idx]):
                    ac = float(data["ac_inv_15"][d_idx])
                    ep = abs(float(data["E_pol_ac_15"][d_idx]))
                    ec = abs(float(data["E_clu_ac_15"][d_idx]))
                    m_pre = ia < ac
                    m_post = ia > ac
                    h_d, = ax.plot(np.append(ia[m_pre], ac), np.append(y_abs[m_pre], ep), color=col, ls="-", lw=1.35)
                    ax.plot(np.insert(ia[m_post], 0, ac), np.insert(y_abs[m_post], 0, ec), color=col, ls="-", lw=1.35)
                    ax.plot([ac, ac], [ep, ec], color=col, ls=":", lw=1.25)
                    ax.scatter([ac, ac], [ep, ec], color=col, s=22, zorder=6)
                else:
                    h_d, = ax.plot(ia, y_abs, color=col, ls=ls_line, lw=1.35)
                if idx == 0:
                    leg_handles[f"d{d_idx}"] = h_d

            ax.set_yscale("log")
            ax.set_xlim(*xlim)
            ax.set_ylim(4.5, 2.5e-5)
            ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1e0])
            if idx == 0:
                ax.set_yticklabels([r"$-10^{-4}$", r"$-10^{-3}$", r"$-10^{-2}$", r"$-10^{-1}$", r"$-10^{0}$"])
                ax.set_ylabel(r"Energy ($M^{-1} L_g^{-2}$)", fontsize=10)
            else:
                plt.setp(ax.get_yticklabels(), visible=False)
            ax.set_xlabel(r"$a^{-1} L_g$", fontsize=10)
            ax.set_title(subttl, fontsize=9.8, loc="center", pad=4)
            ax.text(0.95, 0.94, plbl, transform=ax.transAxes, ha="right", va="top", fontsize=9.8)

        fig.text(0.30, 0.80, "Gaussian state", ha="center", fontsize=10.8, style="italic")
        fig.text(0.76, 0.80, "Double excitation", ha="center", fontsize=10.8, style="italic")

        handles = [
            leg_handles["dimer"],
            leg_handles["trimer"],
            leg_handles["c1"],
            leg_handles["c2"],
        ] + [leg_handles[f"d{i}"] for i in range(6)]
        labels = [
            "dimer",
            "trimer",
            "cluster 1",
            "cluster 2",
        ] + [rf"$n_0 L_g^3 = 10^{{{e:.1f}}}$" for e in n0_exps]
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.53, 0.995),
            ncol=5,
            frameon=True,
            facecolor="white",
            edgecolor="#CBD2D9",
            fontsize=8.3,
            columnspacing=1.0,
            handlelength=1.9,
        )
        plotting.savefig(fig, OUT / "fig_2306_5_cs_gs_de.pdf", webp=ASSETS / "repro_2306_fig5_cs_gs_de.webp")
        plt.close(fig)


# ==========================================================================
# Task B: arXiv:2306.09075 Fig. 6 (Li-Cs phase diagram: a_c(n0, a_B) & colormaps)
# ==========================================================================


def compute_fig6() -> dict[str, np.ndarray]:
    t0 = time.perf_counter()
    M = 6.0 / 133.0
    L_U = 2.3
    tpl = _make_sweep_template(L_U, n_grid=20, l_max=3)

    # Panel (a): a_c^{-1} vs n0 for 6 values of a_B
    aB_curves = np.array([0.6, 0.9, 1.2, 1.5, 1.8, 2.1], dtype=np.float64)
    n0_grid_a = np.geomspace(1e-6, 1e-2, 13)
    ia_scan_a = np.linspace(-0.92, 0.0, 20)
    ac_panel_a = np.full((aB_curves.size, n0_grid_a.size), np.nan)
    n0_end_a = np.full(aB_curves.size, np.nan)
    ac_end_a = np.full(aB_curves.size, np.nan)

    for k_idx, aB in enumerate(aB_curves):
        last_ok = -1
        for j, n0 in enumerate(n0_grid_a):
            hs = hysteresis_sweep(tpl.with_params(M_over_m=M, n0=float(n0), a_B=float(aB)), ia_scan_a, refine_steps=5)
            if hs["has_instability"]:
                ac_panel_a[k_idx, j] = hs["inv_a_instab"]
                last_ok = j
            elif last_ok >= 0:
                lo_l, hi_l = math.log10(float(n0_grid_a[last_ok])), math.log10(float(n0))
                ac_last = float(ac_panel_a[k_idx, last_ok])
                lo_l, _, ac_end_a[k_idx] = bisect_instability_end(
                    lambda x: tpl.with_params(M_over_m=M, n0=10.0**x, a_B=float(aB)), lo_l, hi_l, ac_last, ia_scan_a
                )
                n0_end_a[k_idx] = 10.0**lo_l
                break
        if last_ok == n0_grid_a.size - 1:
            n0_end_a[k_idx] = float(n0_grid_a[-1])
            ac_end_a[k_idx] = float(ac_panel_a[k_idx, -1])
        print(f"  Fig. 6a a_B={aB:.1f}: endpoint n0={n0_end_a[k_idx]:.2e}, a_c^-1={ac_end_a[k_idx]:.3f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Panel (b): Colormap vs (n0, a^-1) at fixed a_B = 1.2 L_g
    n0_grid_b = np.geomspace(1e-6, 1e-2, 16)
    ia_grid_bc = np.linspace(-0.92, 0.0, 24)
    E_map_b = np.zeros((ia_grid_bc.size, n0_grid_b.size))
    ac_b = np.full(n0_grid_b.size, np.nan)
    a1_b = np.full(n0_grid_b.size, np.nan)
    for j, n0 in enumerate(n0_grid_b):
        model = tpl.with_params(M_over_m=M, n0=float(n0), a_B=1.2)
        hs = hysteresis_sweep(model, ia_grid_bc, refine_steps=5, find_first_order=True)
        E_map_b[:, j] = np.abs(hs["E_fwd"]) * M
        if hs["has_instability"]:
            ac_b[j] = hs["inv_a_instab"]
            a1_b[j] = hs["inv_a_first"]
    print(f"  Fig. 6b colormap (a_B=1.2) done ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Panel (c): Colormap vs (a_B, a^-1) at fixed n0 = 10^-4.5
    aB_grid_c = np.linspace(0.35, 2.70, 16)
    E_map_c = np.zeros((ia_grid_bc.size, aB_grid_c.size))
    ac_c = np.full(aB_grid_c.size, np.nan)
    a1_c = np.full(aB_grid_c.size, np.nan)
    n0_c = 10.0 ** (-4.5)
    for j, aB in enumerate(aB_grid_c):
        model = tpl.with_params(M_over_m=M, n0=n0_c, a_B=float(aB))
        hs = hysteresis_sweep(model, ia_grid_bc, refine_steps=5, find_first_order=True)
        E_map_c[:, j] = np.abs(hs["E_fwd"]) * M
        if hs["has_instability"]:
            ac_c[j] = hs["inv_a_instab"]
            a1_c[j] = hs["inv_a_first"]
    ok_c = np.where(np.isfinite(ac_c))[0]
    aB_end_c = float(aB_grid_c[ok_c[-1]]) if ok_c.size > 0 else float("nan")
    ac_end_c = float(ac_c[ok_c[-1]]) if ok_c.size > 0 else float("nan")
    if ok_c.size > 0 and ok_c[-1] + 1 < aB_grid_c.size:
        lo_ab, hi_ab = float(aB_grid_c[ok_c[-1]]), float(aB_grid_c[ok_c[-1] + 1])
        aB_end_c, _, ac_end_c = bisect_instability_end(
            lambda x: tpl.with_params(M_over_m=M, n0=n0_c, a_B=x), lo_ab, hi_ab, ac_end_c, ia_grid_bc
        )
    print(f"  Fig. 6c colormap (n0=10^-4.5) endpoint a_B={aB_end_c:.3f}, a_c^-1={ac_end_c:.3f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    out = {
        "aB_curves": aB_curves,
        "n0_grid_a": n0_grid_a,
        "ac_panel_a": ac_panel_a,
        "n0_end_a": n0_end_a,
        "ac_end_a": ac_end_a,
        "n0_grid_b": n0_grid_b,
        "ia_grid_bc": ia_grid_bc,
        "E_map_b": E_map_b,
        "ac_b": ac_b,
        "a1_b": a1_b,
        "aB_grid_c": aB_grid_c,
        "E_map_c": E_map_c,
        "ac_c": ac_c,
        "a1_c": a1_c,
        "aB_end_c": np.array(aB_end_c),
        "ac_end_c": np.array(ac_end_c),
    }
    write_arrays(OUT / "data_2306_fig6.nc", out, DIMS["fig6"])
    print(f"=== Fig. 6 computed & cached in {time.perf_counter() - t0:.2f} s ===")
    return out


def render_fig6(data: dict[str, np.ndarray]) -> None:
    """Render strict 1-to-1 1x3 PDF for arXiv:2306.09075 Fig. 6."""
    with plotting.style():
        fig = plt.figure(figsize=(10.2, 3.65), constrained_layout=False)
        gs = GridSpec(
            1, 4, figure=fig,
            width_ratios=[1.0, 1.0, 1.0, 0.06],
            wspace=0.14,
            left=0.08, right=0.91, top=0.95, bottom=0.17,
        )
        ax6a = fig.add_subplot(gs[0, 0])
        ax6b = fig.add_subplot(gs[0, 1], sharey=ax6a)
        ax6c = fig.add_subplot(gs[0, 2], sharey=ax6a)
        cax6 = fig.add_subplot(gs[0, 3])
        for ax in (ax6a, ax6b, ax6c):
            plotting.box_spines(ax)

        # Panel (a)
        aB_curves = data["aB_curves"]
        n0_a = data["n0_grid_a"]
        cols6 = ["#C2185B", "#8B1EBC", "#1D28D8", "#0E87C9", "#18B488", "#22C522"]
        for k, (aB, col) in enumerate(zip(aB_curves, cols6)):
            y = data["ac_panel_a"][k]
            m = np.isfinite(y)
            xs_line = n0_a[m]
            ys_line = y[m]
            if np.isfinite(data["n0_end_a"][k]) and np.isfinite(data["ac_end_a"][k]):
                if xs_line.size == 0 or data["n0_end_a"][k] > xs_line[-1]:
                    xs_line = np.append(xs_line, data["n0_end_a"][k])
                    ys_line = np.append(ys_line, data["ac_end_a"][k])
                ax6a.scatter([data["n0_end_a"][k]], [data["ac_end_a"][k]], color=col, marker="s", s=28, zorder=6)
            ax6a.plot(xs_line, ys_line, color=col, lw=1.55, label=f"{aB:.1f}")
        ax6a.set_xscale("log")
        ax6a.set_xlim(1e-6, 1e-2)
        ax6a.set_ylim(0.0, -0.92)  # Inverted y-axis matching published Fig. 6
        ax6a.set_xlabel(r"$n_0 L_g^3$", fontsize=10)
        ax6a.set_ylabel(r"$a^{-1} L_g$", fontsize=10)
        ax6a.text(0.04, 0.95, "a)", transform=ax6a.transAxes, ha="left", va="top", fontsize=10)
        ax6a.legend(title=r"$a_B L_g^{-1}=$", title_fontsize=9.2, loc="upper left", bbox_to_anchor=(0.0, 0.88), fontsize=8.8, frameon=False)

        # Panel (b)
        n0_b = data["n0_grid_b"]
        ia_bc = data["ia_grid_bc"]
        NB, IAB = np.meshgrid(n0_b, ia_bc)
        E_b = np.clip(data["E_map_b"], 1e-6, 1e2)
        pcm = ax6b.pcolormesh(NB, IAB, E_b, shading="gouraud", cmap="viridis", norm=LogNorm(vmin=1e-6, vmax=1e2), rasterized=True)
        m_b = np.isfinite(data["ac_b"])
        if np.any(m_b):
            xb = n0_b[m_b]
            yb_ac = data["ac_b"][m_b]
            yb_a1 = data["a1_b"][m_b]
            # Append exact a_B=1.2 endpoint from panel (a):
            end_n0_12 = float(data["n0_end_a"][2])
            end_ac_12 = float(data["ac_end_a"][2])
            if np.isfinite(end_n0_12) and end_n0_12 >= xb[-1]:
                xb_ext = np.append(xb, end_n0_12)
                yb_ac_ext = np.append(yb_ac, end_ac_12)
                yb_a1_ext = np.append(yb_a1, end_ac_12)
            else:
                xb_ext, yb_ac_ext, yb_a1_ext = xb, yb_ac, yb_a1
            ax6b.plot(xb_ext, yb_ac_ext, color="#EF4444", lw=2.2, zorder=5)
            ax6b.plot(xb_ext, yb_a1_ext, color="white", ls=":", lw=1.6, zorder=5)
            ax6b.scatter([xb_ext[-1]], [yb_ac_ext[-1]], color="#EF4444", marker="s", s=34, zorder=6)
        ax6b.set_xscale("log")
        ax6b.set_xlim(1e-6, 1e-2)
        ax6b.set_xlabel(r"$n_0 L_g^3$", fontsize=10)
        ax6b.text(0.04, 0.95, "b)", transform=ax6b.transAxes, ha="left", va="top", color="white", fontsize=10)
        ax6b.text(0.55, 0.80, "polaron", transform=ax6b.transAxes, ha="center", color="white", fontsize=10)
        ax6b.text(0.25, 0.40, "metastable", transform=ax6b.transAxes, ha="center", color="white", fontsize=9.5)
        ax6b.text(0.36, 0.22, "instability", transform=ax6b.transAxes, ha="center", color="#EF4444", fontsize=9.5)
        ax6b.text(0.55, 0.08, "cluster", transform=ax6b.transAxes, ha="center", color="black", fontsize=10)
        ax6b.text(0.84, 0.65, "crossover", transform=ax6b.transAxes, ha="center", color="black", fontsize=9.2)
        ax6b.annotate("", xy=(0.86, 0.36), xytext=(0.86, 0.58), xycoords="axes fraction", arrowprops=dict(arrowstyle="->", color="black", lw=1.5))
        plt.setp(ax6b.get_yticklabels(), visible=False)

        # Panel (c)
        aB_c = data["aB_grid_c"]
        ABC, IAC = np.meshgrid(aB_c, ia_bc)
        E_c = np.clip(data["E_map_c"], 1e-6, 1e2)
        ax6c.pcolormesh(ABC, IAC, E_c, shading="gouraud", cmap="viridis", norm=LogNorm(vmin=1e-6, vmax=1e2), rasterized=True)
        m_c = np.isfinite(data["ac_c"])
        if np.any(m_c):
            xc = aB_c[m_c]
            yc_ac = data["ac_c"][m_c]
            yc_a1 = data["a1_c"][m_c]
            end_ab = float(data["aB_end_c"])
            end_ac = float(data["ac_end_c"])
            if np.isfinite(end_ab) and end_ab >= xc[-1]:
                xc_ext = np.append(xc, end_ab)
                yc_ac_ext = np.append(yc_ac, end_ac)
                yc_a1_ext = np.append(yc_a1, end_ac)
            else:
                xc_ext, yc_ac_ext, yc_a1_ext = xc, yc_ac, yc_a1
            ax6c.plot(xc_ext, yc_ac_ext, color="#EF4444", lw=2.2, zorder=5)
            # Only show first-order crossing curve where strictly inside [-0.915, 0] (exits cleanly at top edge):
            m_a1c = yc_a1_ext > -0.915
            if np.any(m_a1c):
                ax6c.plot(xc_ext[m_a1c], yc_a1_ext[m_a1c], color="white", ls=":", lw=1.6, zorder=5)
            ax6c.scatter([xc_ext[-1]], [yc_ac_ext[-1]], color="#EF4444", marker="s", s=34, zorder=6)
        ax6c.set_xlim(0.35, 2.70)
        ax6c.set_xlabel(r"$a_B L_g^{-1}$", fontsize=10)
        ax6c.text(0.04, 0.95, "c)", transform=ax6c.transAxes, ha="left", va="top", color="white", fontsize=10)
        ax6c.text(0.55, 0.80, "polaron", transform=ax6c.transAxes, ha="center", color="white", fontsize=10)
        ax6c.text(0.22, 0.43, "metastable", transform=ax6c.transAxes, ha="center", color="white", fontsize=9.2)
        ax6c.text(0.26, 0.26, "instability", transform=ax6c.transAxes, ha="center", color="#EF4444", fontsize=9.5)
        ax6c.text(0.30, 0.08, "cluster", transform=ax6c.transAxes, ha="center", color="black", fontsize=10)
        ax6c.text(0.82, 0.32, "crossover", transform=ax6c.transAxes, ha="center", color="white", fontsize=9.2)
        ax6c.annotate("", xy=(0.82, 0.08), xytext=(0.82, 0.27), xycoords="axes fraction", arrowprops=dict(arrowstyle="->", color="white", lw=1.5))
        plt.setp(ax6c.get_yticklabels(), visible=False)

        cb6 = fig.colorbar(pcm, cax=cax6)
        cb6.set_label(r"$-\mathrm{Energy}\ (M^{-1} L_g^{-2})$", fontsize=9.5)
        plotting.savefig(fig, OUT / "fig_2306_6_lics_phase.pdf", webp=ASSETS / "repro_2306_fig6_lics_phase.webp")
        plt.close(fig)


# ==========================================================================
# Task C: arXiv:2306.09075 Figs. 1 & 7 (Stability diagrams at n0=1e-6, 1e-5, 1e-4 + Fig. 1a)
# ==========================================================================


def _solve_fig1a_curves(n_grid_1a: int) -> dict[str, np.ndarray]:
    """Compute high-resolution Fig. 1(a) instability & crossover curves."""
    lvdw_a_grid = np.linspace(-0.20, 0.10, 31)
    inv_a_1a = 2.0 * lvdw_a_grid  # L_g / a = 2 L_vdW / a
    M_inst, aB_inst = 0.068, 0.50
    mu_inst = M_inst / (1.0 + M_inst)
    tpl_1a = _make_sweep_template(1.0, n_grid=n_grid_1a, l_max=3)
    mod_inst = tpl_1a.with_params(M_over_m=M_inst, n0=1e-5, a_B=aB_inst)
    hs_1a = hysteresis_sweep(mod_inst, inv_a_1a, refine_steps=9)
    ac_1a_lvdw = 0.5 * float(hs_1a["inv_a_instab"])
    E_pol_1a = hs_1a["E_fwd"] * (mu_inst / 4.0)
    E_pol_ac_1a = float(hs_1a["E_pol_ac"]) * (mu_inst / 4.0)
    E_clu_ac_1a = float(hs_1a["E_clu_ac"]) * (mu_inst / 4.0)

    # Trace cluster branch backward for Fig. 1a dash-dotted curve:
    bwd_a_1a = np.linspace(float(hs_1a["inv_a_instab"]), -0.38, 28)
    clu_lvdw_list, clu_E_list = [], []
    seed_c = None
    for ia in bwd_a_1a:
        gc = mod_inst.with_params(inv_a_IB=float(ia)).solve_gaussian(init=seed_c, branch="cluster", tol=1e-7)
        seed_c = gc.value
        e_c_sc = gc.objective * (mu_inst / 4.0)
        e_p_sc = float(np.interp(0.5 * ia, lvdw_a_grid, E_pol_1a))
        if gc.aux["N_ex"] < 3.0 or e_c_sc > e_p_sc * 0.98:
            break
        clu_lvdw_list.append(0.5 * float(ia))
        clu_E_list.append(e_c_sc)

    # DE crossover curve at black cross (M/m = 0.45, a_B = 1.25):
    M_xo, aB_xo = 0.45, 1.25
    mu_xo = M_xo / (1.0 + M_xo)
    ref_xo = bp.BeyondBogoliubovBosePolaron.create(M_xo, 0.0, 1e-5, aB_xo, L_g=1.0, L_U=1.0, n_grid=n_grid_1a, l_max=3)
    E_de_1a = np.zeros(lvdw_a_grid.size)
    prev_de = None
    for i, ia in enumerate(inv_a_1a):
        de = ref_xo.with_params(inv_a_IB=float(ia)).solve_double_excitation(init=prev_de)
        prev_de = de.value
        E_de_1a[i] = de.objective * (mu_xo / 4.0)

    return {
        "f1a_lvdw_a": lvdw_a_grid,
        "f1a_E_gs": E_pol_1a,
        "f1a_ac_lvdw": np.array(ac_1a_lvdw),
        "f1a_E_pol_ac": np.array(E_pol_ac_1a),
        "f1a_E_clu_ac": np.array(E_clu_ac_1a),
        "f1a_clu_lvdw": np.array(clu_lvdw_list[::-1]),
        "f1a_clu_E": np.array(clu_E_list[::-1]),
        "f1a_E_de": E_de_1a,
    }


def _solve_stability_row(
    tpl: bp.BeyondBogoliubovBosePolaron,
    n0: float,
    mass_r: float,
    ab_grid: np.ndarray,
    ia_scan: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Compute one M/m row of the stability diagram for a given density n0."""
    ac_row = np.full(ab_grid.size, np.nan, dtype=np.float64)
    ab_bound = 0.0
    last_ok_j = -1
    for j, ab_val in enumerate(ab_grid):
        hs = hysteresis_sweep(tpl.with_params(M_over_m=mass_r, n0=n0, a_B=ab_val), ia_scan, refine_steps=5)
        if hs["has_instability"]:
            ac_row[j] = hs["inv_a_instab"]
            last_ok_j = j
        else:
            if last_ok_j >= 0:
                lo_ab, hi_ab, _ = bisect_instability_end(
                    lambda a_B: tpl.with_params(M_over_m=mass_r, n0=n0, a_B=a_B),
                    ab_grid[last_ok_j],
                    ab_val,
                    ac_row[last_ok_j],
                    ia_scan,
                )
                ab_bound = 0.5 * (lo_ab + hi_ab)
            break
    else:
        ab_bound = float(ab_grid[-1])
    return ac_row, ab_bound


class Fig17Task(Config):
    """One cached unit of work for arXiv:2306.09075 Figs. 1 and 7."""

    kind: str  # "fig1a" or "stability_row"
    tag: str = ""
    n0: float = 0.0
    row_index: int = -1
    mass_ratio: float = 0.0
    n_grid_1a: int = 30
    ia_scan: tuple[float, ...] = ()


_FIG17_AB_GRID = np.linspace(0.05, 1.70, 14)


def _compute_fig17_task(cfg: Fig17Task, run: Run) -> dict[str, float]:
    with jax.enable_x64():
        if cfg.kind == "fig1a":
            out = _solve_fig1a_curves(cfg.n_grid_1a)
            ds = xr.Dataset(
                {
                    "f1a_E_gs": ("f1a_lvdw_a", np.asarray(out["f1a_E_gs"]), {"units": "hbar^2/(mu L_g^2)"}),
                    "f1a_E_de": ("f1a_lvdw_a", np.asarray(out["f1a_E_de"]), {"units": "hbar^2/(mu L_g^2)"}),
                    "f1a_clu_E": ("f1a_clu_lvdw", np.asarray(out["f1a_clu_E"]), {"units": "hbar^2/(mu L_g^2)"}),
                },
                coords={
                    "f1a_lvdw_a": ("f1a_lvdw_a", np.asarray(out["f1a_lvdw_a"]), {"units": "1"}),
                    "f1a_clu_lvdw": ("f1a_clu_lvdw", np.asarray(out["f1a_clu_lvdw"]), {"units": "1"}),
                },
                attrs={"source": "arXiv:2306.09075", "kind": "fig1a"},
            )
            write_arrays(run.arrays_path, ds)
            return {
                "f1a_ac_lvdw": float(out["f1a_ac_lvdw"]),
                "f1a_E_pol_ac": float(out["f1a_E_pol_ac"]),
                "f1a_E_clu_ac": float(out["f1a_E_clu_ac"]),
            }
        ia_scan = np.asarray(cfg.ia_scan, dtype=np.float64)
        tpl = _make_sweep_template(1.0, n_grid=18, l_max=3)
        ac_row, ab_bound = _solve_stability_row(tpl, cfg.n0, cfg.mass_ratio, _FIG17_AB_GRID, ia_scan)
        ds = xr.Dataset(
            {"ac_row": ("ab_grid", np.asarray(ac_row), {"units": "1/L_g"})},
            coords={"ab_grid": ("ab_grid", _FIG17_AB_GRID, {"units": "L_U"})},
            attrs={
                "source": "arXiv:2306.09075",
                "kind": "stability_row",
                "tag": cfg.tag,
                "n0": cfg.n0,
                "mass_ratio": cfg.mass_ratio,
            },
        )
        write_arrays(run.arrays_path, ds)
        return {"ab_bound": float(ab_bound)}


def compute_fig1_and_7(*, workers: int = 1) -> dict[str, np.ndarray]:
    t0 = time.perf_counter()
    mass_grid = np.geomspace(0.016, 1.8, 13)
    ab_grid = _FIG17_AB_GRID
    ia_scan = tuple(np.linspace(-0.90, 0.14, 24).tolist())
    dens_specs = [("1e6", 1e-6), ("1e5", 1e-5), ("1e4", 1e-4)]

    tasks = [Fig17Task(kind="fig1a", n_grid_1a=28)] + [
        Fig17Task(
            kind="stability_row",
            tag=tag,
            n0=n0,
            row_index=i,
            mass_ratio=float(m_r),
            ia_scan=ia_scan,
        )
        for tag, n0 in dens_specs
        for i, m_r in enumerate(mass_grid)
    ]
    runs = sweep(tasks, _compute_fig17_task, root=OUT / "runs" / "fig1_7", workers=workers)

    fig1a_run = runs[0]
    fig1a_arr = fig1a_run.load_arrays()
    fig1a_met = fig1a_run.metrics
    out: dict[str, np.ndarray] = {
        "f1a_lvdw_a": fig1a_arr["f1a_lvdw_a"],
        "f1a_E_gs": fig1a_arr["f1a_E_gs"],
        "f1a_E_de": fig1a_arr["f1a_E_de"],
        "f1a_clu_lvdw": fig1a_arr["f1a_clu_lvdw"],
        "f1a_clu_E": fig1a_arr["f1a_clu_E"],
        "f1a_ac_lvdw": np.asarray(fig1a_met["f1a_ac_lvdw"], dtype=np.float64),
        "f1a_E_pol_ac": np.asarray(fig1a_met["f1a_E_pol_ac"], dtype=np.float64),
        "f1a_E_clu_ac": np.asarray(fig1a_met["f1a_E_clu_ac"], dtype=np.float64),
        "mass_grid": mass_grid,
        "ab_grid": ab_grid,
    }
    maps = {tag: np.full((mass_grid.size, ab_grid.size), np.nan) for tag, _ in dens_specs}
    bounds = {tag: np.zeros(mass_grid.size) for tag, _ in dens_specs}
    for cfg, run in zip(tasks[1:], runs[1:], strict=True):
        maps[cfg.tag][cfg.row_index] = run.load_arrays()["ac_row"]
        bounds[cfg.tag][cfg.row_index] = float(run.metrics["ab_bound"])
    for tag, _ in dens_specs:
        out[f"ac_map_{tag}"] = maps[tag]
        out[f"ab_bound_{tag}"] = bounds[tag]

    write_arrays(OUT / "data_2306_fig1_7.nc", out, DIMS["fig1_7"])
    print(f"=== Figs. 1 & 7 computed & cached in {time.perf_counter() - t0:.2f} s ===")
    return out


def _fill_row_rightward(mat: np.ndarray, fill_empty: float) -> np.ndarray:
    out = mat.copy()
    for i in range(out.shape[0]):
        ok = np.where(np.isfinite(out[i]))[0]
        if ok.size > 0:
            out[i, ok[-1] + 1 :] = out[i, ok[-1]]
        else:
            out[i, :] = fill_empty
    return out


def render_fig1_and_7(data: dict[str, np.ndarray]) -> None:
    """Render strict 1-to-1 PDFs for arXiv:2306.09075 Fig. 1 and Fig. 7."""
    mass_grid = data["mass_grid"]
    ab_grid = data["ab_grid"]

    with plotting.style():
        # ------------------------------------------------------------------
        # 2306.09075 Fig. 1: Overview (1x2: a) E vs L_vdW/a, b) stability diagram)
        # ------------------------------------------------------------------
        fig1 = plt.figure(figsize=(9.2, 3.85), constrained_layout=False)
        gs1 = GridSpec(1, 3, figure=fig1, width_ratios=[1.02, 1.0, 0.06], wspace=0.36, left=0.10, right=0.90, top=0.95, bottom=0.16)
        ax1a = fig1.add_subplot(gs1[0, 0])
        ax1b = fig1.add_subplot(gs1[0, 1])
        cax1 = fig1.add_subplot(gs1[0, 2])
        plotting.box_spines(ax1a)
        plotting.box_spines(ax1b)

        xa = data["f1a_lvdw_a"]
        ac = float(data["f1a_ac_lvdw"])
        ep = abs(float(data["f1a_E_pol_ac"]))
        ec = abs(float(data["f1a_E_clu_ac"]))
        y_gs = np.abs(data["f1a_E_gs"])
        m_pre = xa < ac
        m_post = xa > ac
        ax1a.plot(np.append(xa[m_pre], ac), np.append(y_gs[m_pre], ep), color="black", ls="-", lw=2.0)
        ax1a.plot(np.insert(xa[m_post], 0, ac), np.insert(y_gs[m_post], 0, ec), color="black", ls="-", lw=2.0)
        ax1a.plot(data["f1a_clu_lvdw"], np.abs(data["f1a_clu_E"]), color="black", ls="-.", lw=1.6)
        ax1a.plot(xa, np.abs(data["f1a_E_de"]), color="black", ls="--", lw=1.5)
        ax1a.vlines(ac, ep, 0.35, color="black", ls=":", lw=1.3)
        ax1a.scatter([ac, ac], [ep, ec], color="black", s=34, zorder=6)
        ax1a.annotate(
            "",
            xy=(ac + 0.004, ec * 0.72),
            xytext=(ac + 0.004, ep * 1.45),
            arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.22", color="#DC2626", lw=1.5),
        )
        ax1a.text(ac + 0.026, math.sqrt(ep * ec) * 1.2, "instability", color="#DC2626", fontsize=9.8)
        ax1a.annotate(
            "",
            xy=(0.015, 3.0e-4),
            xytext=(-0.09, 6.2e-5),
            arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.12", color="black", lw=1.2),
        )
        ax1a.text(-0.035, 5.0e-5, "crossover", color="black", fontsize=9.8, ha="center")
        ax1a.text(-0.15, 1.3e-5, "polaron", color="black", fontsize=9.8)
        ax1a.text(-0.19, 1.2e-2, "cluster", color="black", fontsize=9.8)
        ax1a.text(0.06, 2.8e-4, "molecule", color="black", fontsize=9.8, ha="center")
        ax1a.text(ac - 0.008, 2.0e-1, r"$a_c^{-1}$", color="black", fontsize=9.8, ha="right")
        ax1a.set_yscale("log")
        ax1a.set_xlim(-0.20, 0.10)
        ax1a.set_ylim(2.6e-1, 3.0e-6)
        ax1a.set_yticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
        ax1a.set_yticklabels([r"$-10^{-5}$", r"$-10^{-4}$", r"$-10^{-3}$", r"$-10^{-2}$", r"$-10^{-1}$"])
        ax1a.set_xlabel(r"$L_{\mathrm{vdw}}/a$", fontsize=10)
        ax1a.set_ylabel(r"Energy ($\mu^{-1} L_{\mathrm{vdw}}^{-2}$)", fontsize=10)
        ax1a.text(0.95, 0.94, "a)", transform=ax1a.transAxes, ha="right", va="top", fontsize=10)

        # Panel (b): stability diagram at n0 = 1e-5 in L_vdW = 0.5 L_g units
        ac_1e5_lvdw = 0.5 * data["ac_map_1e5"]
        ab_vdw = 2.0 * ab_grid
        bound_vdw = 2.0 * data["ab_bound_1e5"]
        AB1, MM1 = np.meshgrid(ab_vdw, mass_grid)
        ac_fill = _fill_row_rightward(ac_1e5_lvdw, -0.005)
        pcm1 = ax1b.pcolormesh(AB1, MM1, ac_fill, shading="gouraud", cmap="Reds_r", vmin=-0.19, vmax=-0.005, rasterized=True)
        ax1b.fill_betweenx(mass_grid, bound_vdw, 3.5, facecolor="white", edgecolor="none", zorder=3)
        # Mark the two crosses corresponding to panel (a):
        ax1b.scatter([1.0], [0.068], color="white", marker="x", s=45, lw=1.8, zorder=6)
        ax1b.scatter([1.0], [0.068], facecolors="none", edgecolors="white", s=150, lw=1.0, zorder=6)
        ax1b.scatter([2.5], [0.45], color="black", marker="x", s=45, lw=1.8, zorder=6)
        ax1b.scatter([2.5], [0.45], facecolors="none", edgecolors="black", ls="--", s=150, lw=1.0, zorder=6)
        ax1b.set_yscale("log")
        ax1b.set_xlim(0.10, 3.40)
        ax1b.set_ylim(0.016, 1.80)
        ax1b.set_xlabel(r"$a_B / L_{\mathrm{vdw}}$", fontsize=10)
        ax1b.set_ylabel(r"mass ratio $M/m$", fontsize=10)
        ax1b.text(0.95, 0.94, "b)", transform=ax1b.transAxes, ha="right", va="top", fontsize=10)
        ax1b.text(2.25, 0.25, "crossover regime", ha="center", color="black", fontsize=9.8, zorder=6)
        ax1b.text(1.15, 0.032, "instability regime", ha="center", color="white", fontsize=9.8, zorder=6)
        cb1 = fig1.colorbar(pcm1, cax=cax1)
        cb1.set_ticks([-0.15, -0.10, -0.05])
        cb1.ax.set_xlabel(r"$L_{\mathrm{vdw}}/a_c$", fontsize=9.5, labelpad=6)
        plotting.savefig(fig1, OUT / "fig_2306_1_overview.pdf", webp=ASSETS / "repro_2306_fig1_overview.webp")
        plt.close(fig1)

        # ------------------------------------------------------------------
        # 2306.09075 Fig. 7: Stability diagrams at n0 = 10^-6 and 10^-4 (1x2)
        # ------------------------------------------------------------------
        fig7 = plt.figure(figsize=(7.6, 3.8), constrained_layout=False)
        gs7 = GridSpec(1, 3, figure=fig7, width_ratios=[1.0, 1.0, 0.06], wspace=0.10, left=0.10, right=0.89, top=0.95, bottom=0.16)
        ax7a = fig7.add_subplot(gs7[0, 0])
        ax7b = fig7.add_subplot(gs7[0, 1], sharey=ax7a)
        cax7 = fig7.add_subplot(gs7[0, 2])
        AB7, MM7 = np.meshgrid(ab_grid, mass_grid)

        for ax, tag, lbl, txt_col in [
            (ax7a, "1e6", r"a) $n_0 L_g^3 = 10^{-6}$", "black"),
            (ax7b, "1e4", r"b) $n_0 L_g^3 = 10^{-4}$", "white"),
        ]:
            plotting.box_spines(ax)
            ac_fill = _fill_row_rightward(data[f"ac_map_{tag}"], -0.005)
            pcm7 = ax.pcolormesh(AB7, MM7, ac_fill, shading="gouraud", cmap="Reds_r", vmin=-0.50, vmax=-0.01, rasterized=True)
            ax.fill_betweenx(mass_grid, data[f"ab_bound_{tag}"], 1.75, facecolor="white", edgecolor="none", zorder=3)
            ax.set_yscale("log")
            ax.set_xlim(0.05, 1.70)
            ax.set_ylim(0.016, 1.80)
            ax.set_xlabel(r"$a_B / L_U$", fontsize=10)
            ax.text(0.95, 0.94, lbl, transform=ax.transAxes, ha="right", va="top", fontsize=9.8, zorder=6)
            ax.text(1.18, 0.30, "crossover\nregime", ha="center", color="black", fontsize=9.8, zorder=6)
            ax.text(0.42, 0.025, "instability\nregime", ha="center", color=txt_col, fontsize=9.8, zorder=6)
        ax7a.set_ylabel(r"$M / m$", fontsize=10)
        plt.setp(ax7b.get_yticklabels(), visible=False)
        cb7 = fig7.colorbar(pcm7, cax=cax7)
        cb7.set_ticks([-0.5, -0.4, -0.3, -0.2, -0.1])
        cb7.ax.set_xlabel(r"$L_g / a_c$", fontsize=9.5, labelpad=6)
        plotting.savefig(fig7, OUT / "fig_2306_7_stab_diag.pdf", webp=ASSETS / "repro_2306_fig7_stab_diag.webp")
        plt.close(fig7)


# ==========================================================================
# Task D: arXiv:2306.09075 Fig. 8 (3x3 GS vs DE energy comparison colormaps)
# ==========================================================================


def compute_fig8() -> dict[str, np.ndarray]:
    t0 = time.perf_counter()
    n0 = 1e-5
    n_grid, l_max = 22, 3
    inv_a_rows = np.array([-0.05, 0.0, 0.05], dtype=np.float64)
    mass_grid = np.geomspace(0.02, 100.0, 17)
    ab_grid = np.linspace(0.10, 1.90, 17)

    E_gs = np.zeros((3, mass_grid.size, ab_grid.size), dtype=np.float64)
    E_de = np.zeros((3, mass_grid.size, ab_grid.size), dtype=np.float64)
    ab_templates = [
        bp.BeyondBogoliubovBosePolaron.create(1.0, 0.0, n0, float(ab_val), L_g=1.0, L_U=1.0, n_grid=n_grid, l_max=l_max)
        for ab_val in ab_grid
    ]

    for r_idx, inv_a in enumerate(inv_a_rows):
        t_row = time.perf_counter()
        for i, mass_r in enumerate(mass_grid):
            mu_r = float(mass_r) / (1.0 + float(mass_r))
            # Sweep DE and polaron-GS downward from high a_B (weak cluster tendency) to low a_B:
            prev_de = None
            prev_pol = None
            e_pol_row = np.zeros(ab_grid.size)
            for j in range(ab_grid.size - 1, -1, -1):
                mod = ab_templates[j].with_params(M_over_m=float(mass_r), inv_a_IB=float(inv_a))
                de = mod.solve_double_excitation(init=prev_de)
                prev_de = de.value
                E_de[r_idx, i, j] = abs(de.objective) * mu_r

                gp = mod.solve_gaussian(init=prev_pol, tol=1e-7)
                prev_pol = gp.value
                e_pol_row[j] = gp.objective

            # Sweep cluster-GS upward from low a_B for M/m <= 3.0 to ensure true GS ground state in cluster region:
            e_clu_row = np.full(ab_grid.size, np.inf)
            if mass_r <= 3.5:
                prev_clu = None
                for j in range(ab_grid.size):
                    mod = ab_templates[j].with_params(M_over_m=float(mass_r), inv_a_IB=float(inv_a))
                    gc = mod.solve_gaussian(init=prev_clu, branch="cluster", tol=1e-7)
                    prev_clu = gc.value
                    e_clu_row[j] = gc.objective
                    if gc.objective >= e_pol_row[j] * 0.999 and gc.aux["N_ex"] < 3.0:
                        break
            E_gs[r_idx, i, :] = np.abs(np.minimum(e_pol_row, e_clu_row)) * mu_r
        print(f"  Fig. 8 row inv_a={inv_a:+.2f} done in {time.perf_counter()-t_row:.1f}s")

    out = {
        "inv_a_rows": inv_a_rows,
        "mass_grid": mass_grid,
        "ab_grid": ab_grid,
        "E_gs": E_gs,
        "E_de": E_de,
    }
    write_arrays(OUT / "data_2306_fig8.nc", out, DIMS["fig8"])
    print(f"=== Fig. 8 computed & cached in {time.perf_counter() - t0:.2f} s ===")
    return out


def render_fig8(data: dict[str, np.ndarray]) -> None:
    """Render strict 1-to-1 3x3 PDF for arXiv:2306.09075 Fig. 8."""
    mass_grid = data["mass_grid"]
    ab_grid = data["ab_grid"]
    E_gs = data["E_gs"]
    E_de = data["E_de"]
    AB, MM = np.meshgrid(ab_grid, mass_grid)

    with plotting.style():
        fig = plt.figure(figsize=(6.8, 9.5), constrained_layout=False)
        gs = GridSpec(
            4, 3, figure=fig,
            height_ratios=[0.09, 1.0, 1.0, 1.0],
            hspace=0.40,
            wspace=0.14,
            left=0.12, right=0.97, top=0.93, bottom=0.06,
        )
        cax_e = fig.add_subplot(gs[0, 0:2])
        cax_r = fig.add_subplot(gs[0, 2])

        norm_e = LogNorm(vmin=5e-4, vmax=1.0)
        norm_r = LogNorm(vmin=0.1, vmax=10.0)
        pan_labels = [["a)", "b)", "c)"], ["d)", "e)", "f)"], ["g)", "h)", "i)"]]
        row_titles = [r"$a^{-1} L_g = -0.05$", r"$a^{-1} L_g = 0$", r"$a^{-1} L_g = 0.05$"]
        col_titles = ["Gaussian state", "Double excitation", "ratio"]

        pcm_e = None
        pcm_r = None
        for r_idx in range(3):
            eg = np.clip(E_gs[r_idx], 5e-4, 1.0)
            ed = np.clip(E_de[r_idx], 5e-4, 1.0)
            ratio = np.clip(E_gs[r_idx] / np.maximum(E_de[r_idx], 1e-30), 0.1, 10.0)

            axes_row = [fig.add_subplot(gs[r_idx + 1, c]) for c in range(3)]
            for c_idx, ax in enumerate(axes_row):
                plotting.box_spines(ax)
                if c_idx == 0:
                    pcm_e = ax.pcolormesh(AB, MM, eg, shading="gouraud", cmap="Spectral_r", norm=norm_e, rasterized=True)
                    txt_col = "white"
                elif c_idx == 1:
                    ax.pcolormesh(AB, MM, ed, shading="gouraud", cmap="Spectral_r", norm=norm_e, rasterized=True)
                    txt_col = "white"
                else:
                    pcm_r = ax.pcolormesh(AB, MM, ratio, shading="gouraud", cmap="bwr", norm=norm_r, rasterized=True)
                    txt_col = "black"
                ax.set_yscale("log")
                ax.set_xlim(0.10, 1.90)
                ax.set_ylim(0.02, 100.0)
                ax.set_yticks([1e0, 1e2])
                ax.set_title(col_titles[c_idx], fontsize=9.6, style="italic", loc="center", pad=3)
                ax.text(0.95, 0.94, pan_labels[r_idx][c_idx], transform=ax.transAxes, ha="right", va="top", color=txt_col, fontsize=9.8)
                if c_idx == 0:
                    ax.set_ylabel(r"$M / m$", fontsize=10)
                else:
                    plt.setp(ax.get_yticklabels(), visible=False)
                if r_idx == 2:
                    ax.set_xlabel(r"$a_B / L_U$", fontsize=10)
                else:
                    plt.setp(ax.get_xticklabels(), visible=False)

            # Row header centered above the middle column:
            pos_mid = axes_row[1].get_position()
            fig.text(0.5 * (pos_mid.x0 + pos_mid.x1), pos_mid.y1 + 0.032, row_titles[r_idx], ha="center", va="bottom", fontsize=10.2)

        cb_e = fig.colorbar(pcm_e, cax=cax_e, orientation="horizontal", extend="max")
        cb_e.ax.xaxis.set_ticks_position("top")
        cb_e.ax.xaxis.set_label_position("top")
        cb_e.set_label(r"$E\mu L_g^{-2}$", fontsize=10, labelpad=4)

        cb_r = fig.colorbar(pcm_r, cax=cax_r, orientation="horizontal", extend="max")
        cb_r.ax.xaxis.set_ticks_position("top")
        cb_r.ax.xaxis.set_label_position("top")
        cb_r.set_label(r"$E_{\mathrm{GS}} / E_{\mathrm{DE}}$", fontsize=10, labelpad=4)
        cb_r.set_ticks([0.1, 1.0, 10.0])

        plotting.savefig(fig, OUT / "fig_2306_8_gs_vs_de.pdf", webp=ASSETS / "repro_2306_fig8_gs_vs_de.webp")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce arXiv:2306.09075 Figs. 1, 5, 6, 7, 8.")
    parser.add_argument("--task", choices=["fig5", "fig6", "fig1_7", "fig8", "all"], default="all")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes for fig1_7 rows.")
    args = parser.parse_args()

    tasks = ["fig5", "fig6", "fig1_7", "fig8"] if args.task == "all" else [args.task]
    with jax.enable_x64():
        for t in tasks:
            if t == "fig5":
                p = OUT / "data_2306_fig5.nc"
                d = read_arrays(p, as_dict=True) if (args.plot_only and p.exists()) else compute_fig5()
                render_fig5(d)
            elif t == "fig6":
                p = OUT / "data_2306_fig6.nc"
                d = read_arrays(p, as_dict=True) if (args.plot_only and p.exists()) else compute_fig6()
                render_fig6(d)
            elif t == "fig1_7":
                p = OUT / "data_2306_fig1_7.nc"
                d = (
                    read_arrays(p, as_dict=True)
                    if (args.plot_only and p.exists())
                    else compute_fig1_and_7(workers=args.workers)
                )
                render_fig1_and_7(d)
            elif t == "fig8":
                p = OUT / "data_2306_fig8.nc"
                d = read_arrays(p, as_dict=True) if (args.plot_only and p.exists()) else compute_fig8()
                render_fig8(d)


if __name__ == "__main__":
    main()
