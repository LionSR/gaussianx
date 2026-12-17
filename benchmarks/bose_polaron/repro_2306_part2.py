"""Reproduce arXiv:2306.09075 Figs. 1, 5, 6, 7, and 8 using `BeyondBogoliubovBosePolaron`.

Supports modular execution (`--task fig5|fig6|fig1_7|fig8|all`) and instant `--plot-only`
re-rendering from per-figure cached NPZ files:
  - data_2306_fig5.npz   -> fig_2306_5_cs_gs_de.pdf
  - data_2306_fig6.npz   -> fig_2306_6_lics_phase.pdf
  - data_2306_fig1_7.npz -> fig_2306_1_overview.pdf, fig_2306_7_stab_diag.pdf
  - data_2306_fig8.npz   -> fig_2306_8_gs_vs_de.pdf
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.gridspec import GridSpec
import numpy as np

from gaussianx import minimizers, plotting
from gaussianx.models import bose_polaron as bp
from gaussianx.models.bose_polaron.beyond_bogoliubov import (
    _BBParams,
    _eta_to_xiGF,
    _gs_energy_jax,
    _solve_gaussian_jit,
)
from gaussianx.quadrature import QuadratureGrid


class _FastBBWorkspace:
    """Zero-rebuild, zero-re-JIT workspace reusing invariant (T, K_unit, W_pair_unit, V_IB/g) across (M, n0, a_B, inv_a)."""

    def __init__(self, L_U: float, *, L_g: float = 1.0, n_grid: int = 20, l_max: int = 3) -> None:
        self.L_g = float(L_g)
        self.L_U = float(L_U)
        self.l_max = int(l_max)
        # Fixed-shape momentum & radial quadrature grids -> XLA compiles _solve_gaussian_jit ONCE!
        k_grid = bp.SphericalMomentumGrid.log_mapped(int(n_grid), cutoff=9.0 / self.L_g, k_min=1e-3 / self.L_g)
        r_bps = [0.0, 1.5 * self.L_U, 4.0 * self.L_U, 8.0 * self.L_U, 20.0 * self.L_U, 55.0 * self.L_U, 150.0 * self.L_g, 280.0 * self.L_g]
        r_grid = QuadratureGrid.composite_gauss_legendre(r_bps, 8)
        tpl = bp.BeyondBogoliubovBosePolaron.create(
            1.0, 0.0, 1e-5, 1.0, L_g=self.L_g, L_U=self.L_U, l_max=self.l_max, grid=k_grid, r_grid=r_grid
        )
        self.k = tpl.k
        self.w = tpl.w
        self.Nk = tpl.Nk
        self.mult = tpl.mult
        self.k2 = self.k * self.k
        self.kk = np.outer(self.k, self.k)
        self.V_IB_unit = tpl.V_IB / tpl.g
        self.f_unit = (math.sqrt(math.pi) * self.L_g / (2.0 * math.sqrt(2.0))) * np.sqrt(self.w) * self.k * np.exp(
            -0.25 * (self.k * self.L_g) ** 2
        )
        self.exp_bb = 0.5 * (math.pi**1.5) * self.L_U * np.exp(-0.25 * (self.k * self.L_U) ** 2)
        j = lambda x: jnp.asarray(x, dtype=jnp.float64)  # noqa: E731
        self.mult_j = j(tpl.mult)
        self.ls_j = j(tpl._ls)
        self.T_j = j(tpl.T)
        self.T_phi_j = j(tpl.T_phi)
        self.K_unit_j = j(tpl.K_unit)
        self.W_pair_unit_j = j(tpl.W_pair_unit)
        # Precomputed cluster seed profile:
        prof = np.exp(-0.5 * (self.k * self.L_g) ** 2)
        prof /= max(float(np.linalg.norm(prof)), 1e-30)
        self.clu_phi0 = jnp.asarray(2.5 * prof, dtype=jnp.float64)
        self.clu_xi0 = jnp.asarray(
            (0.55 ** (np.arange(self.l_max + 1, dtype=np.float64) + 1.0))[:, None, None] * np.outer(prof, prof)[None],
            dtype=jnp.float64,
        )
        self.zero_xi = jnp.zeros((self.l_max + 1, self.Nk, self.Nk), dtype=jnp.float64)

    def make_params(self, M_over_m: float, inv_a: float, n0: float, a_B: float) -> tuple[_BBParams, np.ndarray, np.ndarray, np.ndarray]:
        mu_r = float(M_over_m) / (1.0 + float(M_over_m))
        inv_M = 1.0 / float(M_over_m)
        g = float(bp.gaussian_attraction_mug(float(inv_a) * self.L_g)) / mu_r
        U = float(bp.gaussian_repulsion_mU(float(a_B) / self.L_U)) if a_B > 0.0 else 0.0
        U_B = (8.0 * float(a_B)) / (math.sqrt(math.pi) * self.L_U) if a_B > 0.0 else 0.0
        E0 = 0.5 * (math.pi**1.5) * g * self.L_g * float(n0)
        f_vec = g * math.sqrt(float(n0)) * self.f_unit
        h1 = np.broadcast_to(np.diag(self.k2 / (2.0 * mu_r)), (self.l_max + 1, self.Nk, self.Nk)).copy() + g * self.V_IB_unit
        Vk2 = U_B * self.exp_bb
        j = lambda x: jnp.asarray(x, dtype=jnp.float64)  # noqa: E731
        params = _BBParams(
            E0=j(E0),
            n0=j(float(n0)),
            U3=j(U_B),
            U4=j(U),
            f_vec=j(f_vec),
            h1=j(h1),
            Vk2=j(Vk2),
            mult=self.mult_j,
            ls=self.ls_j,
            kk_M=j(self.kk * inv_M),
            T=self.T_j,
            T_phi=self.T_phi_j,
            K_unit=self.K_unit_j,
            W_pair_unit=self.W_pair_unit_j,
            l_max=self.l_max,
            hybrid_born=True,
        )
        return params, h1[0], f_vec, Vk2

    def solve_gs(
        self,
        M_over_m: float,
        inv_a: float,
        n0: float,
        a_B: float,
        *,
        init: tuple[np.ndarray, np.ndarray] | None = None,
        branch: str = "polaron",
        max_iter: int = 320,
        tol: float = 1e-7,
    ) -> dict[str, float | tuple[np.ndarray, np.ndarray]]:
        p, h1_0, f_vec, Vk2 = self.make_params(M_over_m, inv_a, n0, a_B)
        if init is not None:
            phi0 = jnp.asarray(init[0], dtype=jnp.float64)
            xi0 = jnp.asarray(init[1], dtype=jnp.float64)
        elif branch == "cluster":
            phi0, xi0 = self.clu_phi0, self.clu_xi0
        else:
            A0 = h1_0 + np.diag(2.0 * float(n0) * Vk2)
            if float(np.linalg.eigvalsh(A0)[0]) > 1e-6:
                p0 = np.linalg.solve(A0, -f_vec)
                nrm = float(np.linalg.norm(p0))
                if nrm > 20.0:
                    p0 *= 2.0 / nrm
            else:
                p0 = np.zeros(self.Nk, dtype=np.float64)
            phi0, xi0 = jnp.asarray(p0, dtype=jnp.float64), self.zero_xi
        raw = _solve_gaussian_jit(phi0, xi0, p, jnp.asarray(float(tol)), jnp.asarray(int(max_iter), dtype=jnp.int32))
        phi = np.asarray(raw["phi"], dtype=np.float64)
        xi = np.asarray(raw["xi"], dtype=np.float64)
        G = np.asarray(raw["G"], dtype=np.float64)
        N_ex = float(np.sum(phi * phi) + np.sum(self.mult * np.trace(G, axis1=1, axis2=2)))
        return {"E": float(raw["E"]), "N_ex": N_ex, "state": (phi, xi)}

OUT = Path(__file__).resolve().parent


def _box_spines(ax) -> None:
    for sp in ("top", "right", "bottom", "left"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#202C35")
        ax.spines[sp].set_linewidth(0.75)


def _solve_pure_gaussian_cluster(
    mod: bp.BeyondBogoliubovBosePolaron,
    init_eta: np.ndarray | None = None,
    max_iter: int = 450,
    tol: float = 1e-8,
) -> tuple[float, np.ndarray, float]:
    """Solve phi=0 pure-Gaussian vacuum cluster (`cluster 1` in 2306.09075 Fig. 5)."""
    p = mod._params_jax()
    L1, Nk = mod.l_max + 1, mod.Nk
    d_E = jnp.diagonal(p.h1, axis1=1, axis2=2)
    d_xi = jnp.sqrt(jnp.maximum(d_E[:, :, None] + d_E[:, None, :], 1e-2))
    if init_eta is None:
        prof = np.exp(-0.5 * (mod.k * mod.L_g) ** 2)
        prof /= max(float(np.linalg.norm(prof)), 1e-30)
        xi0 = (0.55 ** (np.arange(L1, dtype=np.float64) + 1.0))[:, None, None] * np.outer(prof, prof)[None]
        eta0 = np.arctanh(np.clip(xi0, -0.99, 0.99))
    else:
        eta0 = init_eta
    zero_phi = jnp.zeros(Nk, dtype=jnp.float64)
    sol = minimizers.lbfgs(
        lambda z: _gs_energy_jax(zero_phi, *_eta_to_xiGF(z / d_xi)[1:], p),
        d_xi * jnp.asarray(eta0, dtype=jnp.float64),
        gtol=tol,
        max_steps=max_iter,
        memory=15,
    )
    eta_opt = np.asarray(sol.x / d_xi, dtype=np.float64)
    _, G, F = _eta_to_xiGF(sol.x / d_xi)
    E_val = float(_gs_energy_jax(zero_phi, G, F, p))
    N_ex = float(np.sum(mod.mult * np.trace(np.asarray(G), axis1=1, axis2=2)))
    return E_val, eta_opt, N_ex


def _hysteresis_sweep(
    M_over_m: float,
    n0: float,
    a_B: float,
    L_U: float,
    inv_a_grid: np.ndarray,
    *,
    n_grid: int = 20,
    l_max: int = 3,
    gs_max_iter: int = 320,
    refine_steps: int = 6,
    ws: _FastBBWorkspace | None = None,
    find_first_order: bool = True,
) -> dict[str, np.ndarray | float | bool]:
    """Fast forward (polaron) + early-stopping backward (cluster) GS hysteresis sweep."""
    if ws is None:
        ws = _FastBBWorkspace(L_U, n_grid=n_grid, l_max=l_max)

    n_pts = inv_a_grid.size
    E_fwd = np.zeros(n_pts, dtype=np.float64)
    N_fwd = np.zeros(n_pts, dtype=np.float64)
    fwd_states = []
    prev = None
    for i, inv_a in enumerate(inv_a_grid):
        g = ws.solve_gs(M_over_m, float(inv_a), n0, a_B, init=prev, branch="polaron", max_iter=gs_max_iter, tol=1e-7)
        prev = g["state"]
        E_fwd[i] = g["E"]
        N_fwd[i] = g["N_ex"]
        fwd_states.append(g["state"])

    # Backward cluster sweep from inv_a_grid[-1] downward with early exit once cluster returns to polaron:
    E_bwd = E_fwd.copy()
    N_bwd = N_fwd.copy()
    g_end = ws.solve_gs(M_over_m, float(inv_a_grid[-1]), n0, a_B, branch="cluster", max_iter=gs_max_iter, tol=1e-7)
    if E_fwd[-1] < g_end["E"]:
        seed_bwd = fwd_states[-1]
        E_bwd[-1], N_bwd[-1] = E_fwd[-1], N_fwd[-1]
    else:
        seed_bwd = g_end["state"]
        E_bwd[-1], N_bwd[-1] = g_end["E"], g_end["N_ex"]

    saw_cluster = N_bwd[-1] > 3.0
    saw_hyst = False
    for i in range(n_pts - 2, -1, -1):
        g = ws.solve_gs(M_over_m, float(inv_a_grid[i]), n0, a_B, init=seed_bwd, branch="cluster", max_iter=gs_max_iter, tol=1e-7)
        seed_bwd = g["state"]
        E_bwd[i] = g["E"]
        N_bwd[i] = g["N_ex"]
        is_h_i = (E_bwd[i] < E_fwd[i] * 1.25) and (abs(E_bwd[i] - E_fwd[i]) > 0.20 * abs(E_fwd[i])) and ((N_bwd[i] - N_fwd[i]) > 1.2)
        if is_h_i:
            saw_hyst = True
        elif saw_hyst and abs(E_bwd[i] - E_fwd[i]) < 0.05 * abs(E_fwd[i]) and abs(N_bwd[i] - N_fwd[i]) < 0.5:
            # Cluster already jumped back to polaron branch -> stop backward sweep early!
            break
        elif not saw_cluster and N_bwd[i] < 1.5:
            break

    # Hysteresis window: cluster branch strictly below polaron branch by >25% with distinct cloud size
    hyst = (E_bwd < E_fwd * 1.25) & (np.abs(E_bwd - E_fwd) > 0.20 * np.abs(E_fwd)) & ((N_bwd - N_fwd) > 1.2)
    ratios = np.abs(E_fwd[1:]) / np.maximum(np.abs(E_fwd[:-1]), 1e-30)
    max_rat_idx = int(np.argmax(ratios))
    has_hyst = bool(np.any(hyst))
    if not has_hyst and ratios[max_rat_idx] > 2.2 and (N_fwd[max_rat_idx + 1] - N_fwd[max_rat_idx]) > 2.5:
        mid_a = 0.5 * float(inv_a_grid[max_rat_idx] + inv_a_grid[max_rat_idx + 1])
        g_pf = ws.solve_gs(M_over_m, mid_a, n0, a_B, init=fwd_states[max_rat_idx], branch="polaron", max_iter=gs_max_iter, tol=1e-7)
        g_cb = ws.solve_gs(M_over_m, mid_a, n0, a_B, init=fwd_states[max_rat_idx + 1], branch="cluster", max_iter=gs_max_iter, tol=1e-7)
        if g_cb["E"] < g_pf["E"] * 1.20 and (g_cb["N_ex"] - g_pf["N_ex"]) > 1.5:
            has_hyst = True
            hyst[max_rat_idx] = True

    inv_a_instab = float("nan")
    inv_a_first = float("nan")
    E_pol_ac = float("nan")
    E_clu_ac = float("nan")

    if has_hyst:
        # Select the FIRST contiguous hysteresis block leaving the polaron branch (ignore deep cluster-to-cluster jumps):
        h_idx = np.where(hyst & (N_fwd < 40.0))[0]
        if h_idx.size == 0:
            h_idx = np.where(hyst)[0]
        gaps = np.where(np.diff(h_idx) > 1)[0]
        if gaps.size > 0:
            h_idx = h_idx[: int(gaps[0]) + 1]
        last_h = int(h_idx[-1])
        if last_h + 1 < n_pts:
            lo_a, hi_a = float(inv_a_grid[last_h]), float(inv_a_grid[last_h + 1])
            st_lo = fwd_states[last_h]
            E_lo, N_lo = float(E_fwd[last_h]), float(N_fwd[last_h])
            E_hi, N_hi = float(E_fwd[last_h + 1]), float(N_fwd[last_h + 1])
            st_hi = fwd_states[last_h + 1]
            for _ in range(refine_steps):
                mid = 0.5 * (lo_a + hi_a)
                gm = ws.solve_gs(M_over_m, mid, n0, a_B, init=st_lo, branch="polaron", max_iter=gs_max_iter, tol=1e-7)
                d_pol = abs(math.log(max(abs(gm["E"]), 1e-30)) - math.log(max(abs(E_lo), 1e-30)))
                d_clu = abs(math.log(max(abs(gm["E"]), 1e-30)) - math.log(max(abs(E_hi), 1e-30)))
                if d_pol <= d_clu and (gm["N_ex"] - N_lo) < 0.5 * max(2.0, N_hi - N_lo):
                    lo_a = mid
                    st_lo = gm["state"]
                    E_lo, N_lo = float(gm["E"]), float(gm["N_ex"])
                else:
                    hi_a = mid
                    st_hi = gm["state"]
                    E_hi, N_hi = float(gm["E"]), float(gm["N_ex"])
            gc_chk = ws.solve_gs(M_over_m, lo_a, n0, a_B, init=st_hi, branch="cluster", max_iter=gs_max_iter, tol=1e-7)
            if gc_chk["E"] < E_lo * 1.15 and (gc_chk["N_ex"] - N_lo) > 1.2:
                inv_a_instab = 0.5 * (lo_a + hi_a)
                E_pol_ac = E_lo
                E_clu_ac = float(gc_chk["E"])
            else:
                has_hyst = False

        if has_hyst and find_first_order:
            first_h = int(h_idx[0])
            if first_h > 0:
                lo_1, hi_1 = float(inv_a_grid[first_h - 1]), float(inv_a_grid[first_h])
                inv_a_first = hi_1
                gc_s = ws.solve_gs(M_over_m, hi_1, n0, a_B, branch="cluster", max_iter=gs_max_iter, tol=1e-7)
                st_c = gc_s["state"]
                sub_a = np.linspace(hi_1, lo_1, 7)
                prev_a, prev_diff = hi_1, float(E_bwd[first_h] - E_fwd[first_h])
                for sa in sub_a[1:]:
                    gc_s = ws.solve_gs(M_over_m, float(sa), n0, a_B, init=st_c, branch="cluster", max_iter=gs_max_iter, tol=1e-7)
                    st_c = gc_s["state"]
                    e_pol_s = float(np.interp(sa, inv_a_grid, E_fwd))
                    diff_s = float(gc_s["E"] - e_pol_s)
                    if gc_s["N_ex"] < N_fwd[first_h] + 1.0 or diff_s >= 0.0:
                        if diff_s > 0.0 and prev_diff < 0.0:
                            frac = -prev_diff / (diff_s - prev_diff)
                            inv_a_first = prev_a + frac * (float(sa) - prev_a)
                        else:
                            inv_a_first = 0.5 * (prev_a + float(sa))
                        break
                    prev_a, prev_diff = float(sa), diff_s
            else:
                inv_a_first = float(inv_a_grid[0])

    return {
        "has_instability": has_hyst,
        "inv_a_instab": inv_a_instab,
        "inv_a_first": inv_a_first,
        "E_pol_ac": E_pol_ac,
        "E_clu_ac": E_clu_ac,
        "E_fwd": E_fwd,
        "E_bwd": E_bwd,
        "N_fwd": N_fwd,
        "N_bwd": N_bwd,
    }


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
    inv_a_vac = np.linspace(-0.45, 0.50, 39)
    out["inv_a_vac"] = inv_a_vac

    E_dimer = np.full(inv_a_vac.size, np.nan)
    for i, ia in enumerate(inv_a_vac):
        if ia <= 1e-4:
            continue
        mod = bp.BeyondBogoliubovBosePolaron.create(M, float(ia), 0.0, 1.5, L_g=1.0, L_U=L_U, l_max=4, grid=k_vac, r_grid=r_vac)
        e_d = mod.solve_double_excitation(sector="single")["E"] * M
        if e_d < -1e-6:
            E_dimer[i] = e_d
    out["E_dimer"] = E_dimer

    for tag, aB in [("15", 1.5), ("27", 2.7)]:
        E_tri = np.full(inv_a_vac.size, np.nan)
        E_c1 = np.full(inv_a_vac.size, np.nan)
        E_c2 = np.full(inv_a_vac.size, np.nan)
        prev_tri = None
        prev_eta1 = None
        prev_c2 = None
        for i in range(inv_a_vac.size - 1, -1, -1):
            ia = float(inv_a_vac[i])
            mod = bp.BeyondBogoliubovBosePolaron.create(M, ia, 0.0, aB, L_g=1.0, L_U=L_U, l_max=4, grid=k_vac, r_grid=r_vac)
            res_t = mod.solve_double_excitation(sector="pair", init_vec=prev_tri, max_iter=120, tol=1e-9)
            if res_t["E"] * M < -1e-5:
                E_tri[i] = res_t["E"] * M
                prev_tri = res_t["vec"]
            e1, eta1, n1 = _solve_pure_gaussian_cluster(mod, init_eta=prev_eta1, max_iter=350, tol=1e-8)
            if e1 * M < -1e-5 and n1 > 0.15:
                E_c1[i] = e1 * M
                prev_eta1 = eta1
            else:
                prev_eta1 = None
            g2 = mod.solve_gaussian(init=prev_c2, branch="cluster", max_iter=450, tol=1e-8)
            if g2["E"] * M < -1e-5 and g2["N_ex"] > 0.4:
                E_c2[i] = g2["E"] * M
                prev_c2 = g2["state"]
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
            k_grid, r_grid = ref_mod.grid, ref_mod.r_grid

            # DE sweep
            prev_de = None
            for i, ia in enumerate(ia_grid):
                mod = bp.BeyondBogoliubovBosePolaron.create(M, float(ia), float(n0), aB, L_g=1.0, L_U=L_U, l_max=l_max, grid=k_grid, r_grid=r_grid)
                de = mod.solve_double_excitation(init_vec=prev_de, max_iter=110, tol=1e-9)
                prev_de = de["vec"]
                E_de_all[d_idx, i] = de["E"] * M

            # GS sweep (+ hysteresis instability refinement for a_B = 1.5)
            if find_instab:
                hs = _hysteresis_sweep(M, float(n0), aB, L_U, ia_grid, n_grid=n_grid, l_max=l_max, gs_max_iter=420, refine_steps=7)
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
                    mod = bp.BeyondBogoliubovBosePolaron.create(M, float(ia), float(n0), aB, L_g=1.0, L_U=L_U, l_max=l_max, grid=k_grid, r_grid=r_grid)
                    g = mod.solve_gaussian(init=prev_gs, branch="polaron", max_iter=420, tol=1e-7)
                    prev_gs = g["state"]
                    E_gs_all[d_idx, i] = g["E"] * M

        out[f"E_gs_{tag}"] = E_gs_all
        out[f"E_de_{tag}"] = E_de_all
        if find_instab:
            out["ac_inv_15"] = ac_inv_arr
            out["E_pol_ac_15"] = E_pol_ac_arr
            out["E_clu_ac_15"] = E_clu_ac_arr

    np.savez(OUT / "data_2306_fig5.npz", **out)
    print(f"=== Fig. 5 computed & cached in {time.perf_counter() - t0:.2f} s ===")
    return out


def render_fig5(data: dict[str, np.ndarray]) -> None:
    """Render strict 1-to-1 1x4 PDF for arXiv:2306.09075 Fig. 5."""
    with plotting.style():
        fig = plt.figure(figsize=(10.8, 4.15), constrained_layout=False)
        gs = GridSpec(1, 4, figure=fig, wspace=0.14, left=0.08, right=0.985, top=0.72, bottom=0.15)
        axes = [fig.add_subplot(gs[0, i]) for i in range(4)]
        for ax in axes:
            _box_spines(ax)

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
        plotting.savepdf(fig, OUT / "fig_2306_5_cs_gs_de.pdf")
        plt.close(fig)


# ==========================================================================
# Task B: arXiv:2306.09075 Fig. 6 (Li-Cs phase diagram: a_c(n0, a_B) & colormaps)
# ==========================================================================


def compute_fig6() -> dict[str, np.ndarray]:
    t0 = time.perf_counter()
    M = 6.0 / 133.0
    L_U = 2.3
    ws = _FastBBWorkspace(L_U, n_grid=20, l_max=3)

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
            hs = _hysteresis_sweep(
                M, float(n0), float(aB), L_U, ia_scan_a, ws=ws, gs_max_iter=300, refine_steps=5, find_first_order=False
            )
            if hs["has_instability"]:
                ac_panel_a[k_idx, j] = hs["inv_a_instab"]
                last_ok = j
            elif last_ok >= 0:
                lo_l, hi_l = math.log10(float(n0_grid_a[last_ok])), math.log10(float(n0))
                ac_last = float(ac_panel_a[k_idx, last_ok])
                for _ in range(4):
                    mid_l = 0.5 * (lo_l + hi_l)
                    hs_m = _hysteresis_sweep(
                        M, 10.0**mid_l, float(aB), L_U, ia_scan_a, ws=ws, gs_max_iter=300, refine_steps=4, find_first_order=False
                    )
                    if hs_m["has_instability"]:
                        lo_l = mid_l
                        ac_last = float(hs_m["inv_a_instab"])
                    else:
                        hi_l = mid_l
                n0_end_a[k_idx] = 10.0**lo_l
                ac_end_a[k_idx] = ac_last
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
        hs = _hysteresis_sweep(M, float(n0), 1.2, L_U, ia_grid_bc, ws=ws, gs_max_iter=320, refine_steps=5, find_first_order=True)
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
        hs = _hysteresis_sweep(M, n0_c, float(aB), L_U, ia_grid_bc, ws=ws, gs_max_iter=320, refine_steps=5, find_first_order=True)
        E_map_c[:, j] = np.abs(hs["E_fwd"]) * M
        if hs["has_instability"]:
            ac_c[j] = hs["inv_a_instab"]
            a1_c[j] = hs["inv_a_first"]
    ok_c = np.where(np.isfinite(ac_c))[0]
    aB_end_c = float(aB_grid_c[ok_c[-1]]) if ok_c.size > 0 else float("nan")
    ac_end_c = float(ac_c[ok_c[-1]]) if ok_c.size > 0 else float("nan")
    if ok_c.size > 0 and ok_c[-1] + 1 < aB_grid_c.size:
        lo_ab, hi_ab = float(aB_grid_c[ok_c[-1]]), float(aB_grid_c[ok_c[-1] + 1])
        for _ in range(4):
            mid_ab = 0.5 * (lo_ab + hi_ab)
            hs_m = _hysteresis_sweep(M, n0_c, mid_ab, L_U, ia_grid_bc, ws=ws, gs_max_iter=300, refine_steps=4, find_first_order=False)
            if hs_m["has_instability"]:
                lo_ab = mid_ab
                ac_end_c = float(hs_m["inv_a_instab"])
            else:
                hi_ab = mid_ab
        aB_end_c = lo_ab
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
    np.savez(OUT / "data_2306_fig6.npz", **out)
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
            _box_spines(ax)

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
        ax6a.set_ylim(0.0, -0.92)  # Inverted y-axis matching published Fig. 6!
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
        plotting.savepdf(fig, OUT / "fig_2306_6_lics_phase.pdf")
        plt.close(fig)


# ==========================================================================
# Task C: arXiv:2306.09075 Figs. 1 & 7 (Stability diagrams at n0=1e-6, 1e-5, 1e-4 + Fig. 1a)
# ==========================================================================


def compute_fig1_and_7() -> dict[str, np.ndarray]:
    t0 = time.perf_counter()
    # 1. High-resolution Fig. 1(a) curves (L_g = L_U = 2 L_vdW, n0 = 1e-5 L_g^-3)
    # White cross: a_B/L_vdW = 1.0 (a_B = 0.5 L_U), M/m = 0.068 (Li-Rb)
    # Black cross: a_B/L_vdW = 2.5 (a_B = 1.25 L_U), M/m = 0.45
    lvdw_a_grid = np.linspace(-0.20, 0.10, 31)
    inv_a_1a = 2.0 * lvdw_a_grid  # L_g / a = 2 L_vdW / a
    M_inst, aB_inst = 0.068, 0.50
    mu_inst = M_inst / (1.0 + M_inst)
    hs_1a = _hysteresis_sweep(M_inst, 1e-5, aB_inst, 1.0, inv_a_1a, n_grid=30, l_max=3, gs_max_iter=450, refine_steps=9)
    ac_1a_lvdw = 0.5 * float(hs_1a["inv_a_instab"])
    E_pol_1a = hs_1a["E_fwd"] * (mu_inst / 4.0)
    E_pol_ac_1a = float(hs_1a["E_pol_ac"]) * (mu_inst / 4.0)
    E_clu_ac_1a = float(hs_1a["E_clu_ac"]) * (mu_inst / 4.0)

    # Trace cluster branch backward for Fig. 1a dash-dotted curve:
    ref_1a = bp.BeyondBogoliubovBosePolaron.create(M_inst, 0.0, 1e-5, aB_inst, L_g=1.0, L_U=1.0, n_grid=30, l_max=3)
    bwd_a_1a = np.linspace(float(hs_1a["inv_a_instab"]), -0.38, 28)
    clu_lvdw_list, clu_E_list = [], []
    seed_c = None
    for ia in bwd_a_1a:
        mod = bp.BeyondBogoliubovBosePolaron.create(M_inst, float(ia), 1e-5, aB_inst, L_g=1.0, L_U=1.0, l_max=3, grid=ref_1a.grid, r_grid=ref_1a.r_grid)
        gc = mod.solve_gaussian(init=seed_c, branch="cluster", max_iter=450, tol=1e-7)
        seed_c = gc["state"]
        e_c_sc = float(gc["E"]) * (mu_inst / 4.0)
        e_p_sc = float(np.interp(0.5 * ia, lvdw_a_grid, E_pol_1a))
        if gc["N_ex"] < 3.0 or e_c_sc > e_p_sc * 0.98:
            break
        clu_lvdw_list.append(0.5 * float(ia))
        clu_E_list.append(e_c_sc)

    # DE crossover curve at black cross (M/m = 0.45, a_B = 1.25):
    M_xo, aB_xo = 0.45, 1.25
    mu_xo = M_xo / (1.0 + M_xo)
    ref_xo = bp.BeyondBogoliubovBosePolaron.create(M_xo, 0.0, 1e-5, aB_xo, L_g=1.0, L_U=1.0, n_grid=30, l_max=3)
    E_de_1a = np.zeros(lvdw_a_grid.size)
    prev_de = None
    for i, ia in enumerate(inv_a_1a):
        mod = bp.BeyondBogoliubovBosePolaron.create(M_xo, float(ia), 1e-5, aB_xo, L_g=1.0, L_U=1.0, l_max=3, grid=ref_xo.grid, r_grid=ref_xo.r_grid)
        de = mod.solve_double_excitation(init_vec=prev_de, max_iter=110, tol=1e-9)
        prev_de = de["vec"]
        E_de_1a[i] = de["E"] * (mu_xo / 4.0)
    print(f"  Fig. 1a curves done: L_vdW/a_c = {ac_1a_lvdw:.4f} ({time.perf_counter()-t0:.1f}s)")

    # 2. Stability diagrams (M/m vs a_B/L_U) for n0 = 1e-6 (Fig 7a), 1e-5 (Fig 1b), 1e-4 (Fig 7b):
    mass_grid = np.geomspace(0.016, 1.8, 13)
    ab_grid = np.linspace(0.05, 1.70, 14)
    ia_scan = np.linspace(-0.52, 0.14, 17)
    ws_17 = _FastBBWorkspace(1.0, n_grid=18, l_max=3)

    out: dict[str, np.ndarray] = {
        "f1a_lvdw_a": lvdw_a_grid,
        "f1a_E_gs": E_pol_1a,
        "f1a_ac_lvdw": np.array(ac_1a_lvdw),
        "f1a_E_pol_ac": np.array(E_pol_ac_1a),
        "f1a_E_clu_ac": np.array(E_clu_ac_1a),
        "f1a_clu_lvdw": np.array(clu_lvdw_list[::-1]),
        "f1a_clu_E": np.array(clu_E_list[::-1]),
        "f1a_E_de": E_de_1a,
        "mass_grid": mass_grid,
        "ab_grid": ab_grid,
    }

    for tag, n0 in [("1e6", 1e-6), ("1e5", 1e-5), ("1e4", 1e-4)]:
        t_map = time.perf_counter()
        ac_map = np.full((mass_grid.size, ab_grid.size), np.nan)
        ab_bound = np.zeros(mass_grid.size)
        for i, mass_r in enumerate(mass_grid):
            last_ok_j = -1
            for j, ab_val in enumerate(ab_grid):
                hs = _hysteresis_sweep(
                    float(mass_r), n0, float(ab_val), 1.0, ia_scan, ws=ws_17, gs_max_iter=260, refine_steps=5, find_first_order=False
                )
                if hs["has_instability"]:
                    ac_map[i, j] = hs["inv_a_instab"]
                    last_ok_j = j
                else:
                    if last_ok_j >= 0:
                        lo_ab, hi_ab = float(ab_grid[last_ok_j]), float(ab_val)
                        for _ in range(4):
                            mid_ab = 0.5 * (lo_ab + hi_ab)
                            hs_m = _hysteresis_sweep(
                                float(mass_r), n0, mid_ab, 1.0, ia_scan, ws=ws_17, gs_max_iter=260, refine_steps=4, find_first_order=False
                            )
                            if hs_m["has_instability"]:
                                lo_ab = mid_ab
                            else:
                                hi_ab = mid_ab
                        ab_bound[i] = 0.5 * (lo_ab + hi_ab)
                    break
            else:
                ab_bound[i] = float(ab_grid[-1])
        out[f"ac_map_{tag}"] = ac_map
        out[f"ab_bound_{tag}"] = ab_bound
        print(
            f"  Stability map n0={n0:.0e} done in {time.perf_counter()-t_map:.1f}s | "
            f"a_B_crit(M=0.016)={ab_bound[0]:.2f}, a_B_crit(M=0.1)={ab_bound[np.argmin(np.abs(mass_grid-0.1))]:.2f}",
            flush=True,
        )

    np.savez(OUT / "data_2306_fig1_7.npz", **out)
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
        _box_spines(ax1a)
        _box_spines(ax1b)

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
        plotting.savepdf(fig1, OUT / "fig_2306_1_overview.pdf")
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
            _box_spines(ax)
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
        plotting.savepdf(fig7, OUT / "fig_2306_7_stab_diag.pdf")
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

    for r_idx, inv_a in enumerate(inv_a_rows):
        t_row = time.perf_counter()
        for i, mass_r in enumerate(mass_grid):
            mu_r = float(mass_r) / (1.0 + float(mass_r))
            # Sweep DE and polaron-GS downward from high a_B (weak cluster tendency) to low a_B:
            prev_de = None
            prev_pol = None
            e_pol_row = np.zeros(ab_grid.size)
            for j in range(ab_grid.size - 1, -1, -1):
                ab_val = float(ab_grid[j])
                mod = bp.BeyondBogoliubovBosePolaron.create(
                    float(mass_r), float(inv_a), n0, ab_val, L_g=1.0, L_U=1.0, n_grid=n_grid, l_max=l_max
                )
                de = mod.solve_double_excitation(init_vec=prev_de, max_iter=100, tol=1e-9)
                prev_de = de["vec"]
                E_de[r_idx, i, j] = abs(de["E"]) * mu_r

                gp = mod.solve_gaussian(init=prev_pol, branch="polaron", max_iter=350, tol=1e-7)
                prev_pol = gp["state"]
                e_pol_row[j] = gp["E"]

            # Sweep cluster-GS upward from low a_B for M/m <= 3.0 to ensure true GS ground state in cluster region:
            e_clu_row = np.full(ab_grid.size, np.inf)
            if mass_r <= 3.5:
                prev_clu = None
                for j, ab_val in enumerate(ab_grid):
                    mod = bp.BeyondBogoliubovBosePolaron.create(
                        float(mass_r), float(inv_a), n0, float(ab_val), L_g=1.0, L_U=1.0, n_grid=n_grid, l_max=l_max
                    )
                    gc = mod.solve_gaussian(init=prev_clu, branch="cluster", max_iter=350, tol=1e-7)
                    prev_clu = gc["state"]
                    e_clu_row[j] = gc["E"]
                    if gc["E"] >= e_pol_row[j] * 0.999 and gc["N_ex"] < 3.0:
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
    np.savez(OUT / "data_2306_fig8.npz", **out)
    print(f"=== Fig. 8 computed & cached in {time.perf_counter() - t0:.2f} s ===")
    return out


def render_fig8(data: dict[str, np.ndarray]) -> None:
    """Render strict 1-to-1 3x3 PDF for arXiv:2306.09075 Fig. 8."""
    inv_a_rows = data["inv_a_rows"]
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
                _box_spines(ax)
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

        plotting.savepdf(fig, OUT / "fig_2306_8_gs_vs_de.pdf")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce arXiv:2306.09075 Figs. 1, 5, 6, 7, 8.")
    parser.add_argument("--task", choices=["fig5", "fig6", "fig1_7", "fig8", "all"], default="all")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    tasks = ["fig5", "fig6", "fig1_7", "fig8"] if args.task == "all" else [args.task]
    with jax.enable_x64():
        for t in tasks:
            if t == "fig5":
                p = OUT / "data_2306_fig5.npz"
                d = dict(np.load(p)) if (args.plot_only and p.exists()) else compute_fig5()
                render_fig5(d)
            elif t == "fig6":
                p = OUT / "data_2306_fig6.npz"
                d = dict(np.load(p)) if (args.plot_only and p.exists()) else compute_fig6()
                render_fig6(d)
            elif t == "fig1_7":
                p = OUT / "data_2306_fig1_7.npz"
                d = dict(np.load(p)) if (args.plot_only and p.exists()) else compute_fig1_and_7()
                render_fig1_and_7(d)
            elif t == "fig8":
                p = OUT / "data_2306_fig8.npz"
                d = dict(np.load(p)) if (args.plot_only and p.exists()) else compute_fig8()
                render_fig8(d)


if __name__ == "__main__":
    main()
