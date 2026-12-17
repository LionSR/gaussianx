"""Reproduce arXiv:2306.09075 Figs. 2, 3, 4, 13 and zero-density tangent equivalence.

Caches all numerical data in `data_2306_part1.npz` and renders strict 1-to-1 standalone PDFs:
  - fig_2306_2_infmass.pdf      (Infinite-mass impurity E, rho/n0, dN/dR for GS/CS1/CS2/CS3)
  - fig_2306_3_ansatz_cmp.pdf   (Li-Cs CS/GS/DE energy comparison, a_B = 1.5 and 2.7 L_g)
  - fig_2306_4_clusterwf.pdf    (Zero-density unitary cluster wave functions dN/dR vs a_B)
  - fig_2306_13_app_wf.pdf      (Appendix C infinite-mass dN/dR for GS, GSU, CS1, CS3, DE)
  - fig_zero_density_tangent.pdf (Independent gaussianx check: T_0 M_GS = H_1 (+) H_2)

Pass `--plot-only` to re-render all PDFs instantaneously from `data_2306_part1.npz`.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

from gaussianx import plotting
from gaussianx.models import bose_polaron as bp
from gaussianx.operator import BosePolaronRecoil
from gaussianx.quadrature import QuadratureGrid

OUT = Path(__file__).resolve().parent
CACHE_NPZ = OUT / "data_2306_part1.npz"


def _box_spines(ax) -> None:
    for sp in ("top", "right", "bottom", "left"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color("#202C35")
        ax.spines[sp].set_linewidth(0.75)


def _pchip_interp(x: np.ndarray, y: np.ndarray, xq: np.ndarray) -> np.ndarray:
    """Shape-preserving monotone cubic Hermite (Fritsch–Carlson PCHIP) interpolation in pure NumPy."""
    h = np.diff(x)
    delta = np.diff(y) / h
    d = np.zeros_like(y)
    # Interior slopes via weighted harmonic mean when adjacent secants share sign:
    same = (delta[:-1] * delta[1:]) > 0.0
    w1 = 2.0 * h[1:] + h[:-1]
    w2 = h[1:] + 2.0 * h[:-1]
    d_int = np.where(same, (w1 + w2) / (w1 / np.where(same, delta[:-1], 1.0) + w2 / np.where(same, delta[1:], 1.0)), 0.0)
    d[1:-1] = d_int
    # Endpoint slopes:
    d0 = ((2.0 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1])
    if d0 * delta[0] <= 0.0:
        d0 = 0.0
    elif delta[0] * delta[1] < 0.0 and abs(d0) > abs(3.0 * delta[0]):
        d0 = 3.0 * delta[0]
    dn = ((2.0 * h[-1] + h[-2]) * delta[-1] - h[-1] * delta[-2]) / (h[-1] + h[-2])
    if dn * delta[-1] <= 0.0:
        dn = 0.0
    elif delta[-1] * delta[-2] < 0.0 and abs(dn) > abs(3.0 * delta[-1]):
        dn = 3.0 * delta[-1]
    d[0], d[-1] = d0, dn

    idx = np.clip(np.searchsorted(x, xq, side="right") - 1, 0, x.size - 2)
    hk = h[idx]
    t = (xq - x[idx]) / hk
    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    return h00 * y[idx] + h10 * hk * d[idx] + h01 * y[idx + 1] + h11 * hk * d[idx + 1]


def _eval_radial_profiles_smooth(
    mod: bp.BeyondBogoliubovBosePolaron,
    r_eval: np.ndarray,
    *,
    cs: dict | None = None,
    gs: dict | None = None,
    de: dict | None = None,
) -> dict[str, np.ndarray]:
    """Alias-free radial density `rho(r)` & `dN/dR` via PCHIP dense-k spherical Bessel transform."""
    cutoff = float(mod.grid.cutoff)
    k_ir_end = min(0.35, 0.25 * cutoff)
    k_dense = np.concatenate(
        [np.linspace(0.0, k_ir_end, 1600, endpoint=False), np.linspace(k_ir_end, cutoff, 4401)]
    )
    # Trapezoidal weights on k_dense:
    w_dense = np.zeros_like(k_dense)
    dk = np.diff(k_dense)
    w_dense[0] = 0.5 * dk[0]
    w_dense[-1] = 0.5 * dk[-1]
    w_dense[1:-1] = 0.5 * (dk[:-1] + dk[1:])

    k_nodes = np.concatenate([[0.0], mod.k, [cutoff]])
    inv_sw = 1.0 / np.sqrt(mod.w)

    def _interp_amp(vec: np.ndarray) -> np.ndarray:
        vals = vec * inv_sw
        y_nodes = np.concatenate([[0.0], vals, [vals[-1] * math.exp(-0.5 * (cutoff - mod.k[-1]))]])
        return _pchip_interp(k_nodes, y_nodes, k_dense)

    jl_dense = bp._sph_bessel_j(mod.l_max, np.outer(r_eval, k_dense))  # (L+1, Nr, Nk_dense)
    wk_dense = w_dense * k_dense * math.sqrt(2.0 / math.pi)
    T0_phi = jl_dense[0] * (wk_dense / math.sqrt(4.0 * math.pi))[None, :]

    def _transform_sym_diag(M_blk: np.ndarray) -> np.ndarray:
        """Compute diagonal sum_l (2l+1)/(4pi) [T_l M_l T_l^T]_{rr} without quadrature aliasing."""
        acc = np.zeros(r_eval.size, dtype=np.float64)
        for l_idx in range(mod.l_max + 1):
            evals, evecs = np.linalg.eigh(0.5 * (M_blk[l_idx] + M_blk[l_idx].T))
            keep = np.abs(evals) > 1e-11 * max(1.0, float(np.max(np.abs(evals))))
            if not np.any(keep):
                continue
            ev_k = evals[keep]
            V_k = evecs[:, keep]  # (Nk, m)
            V_dense = np.column_stack([_interp_amp(V_k[:, c]) for c in range(V_k.shape[1])])
            V_r = jl_dense[l_idx] @ (wk_dense[:, None] * V_dense)  # (Nr, m)
            acc += (mod.mult[l_idx] / (4.0 * math.pi)) * np.sum((V_r * V_r) * ev_k[None, :], axis=1)
        return acc

    sn0 = math.sqrt(mod.n0)
    fac = 4.0 * math.pi * (r_eval**2)

    out: dict[str, np.ndarray] = {}
    if cs is not None:
        phi_r = T0_phi @ _interp_amp(cs["phi"])
        rho = (sn0 + phi_r) ** 2
        out["rho_cs"] = rho
        out["dNdR_cs"] = fac * (rho - mod.n0)
    if gs is not None:
        phi_r = T0_phi @ _interp_amp(gs["phi"])
        rho = (sn0 + phi_r) ** 2 + _transform_sym_diag(gs["G"])
        out["rho_gs"] = rho
        out["dNdR_gs"] = fac * (rho - mod.n0)
    if de is not None:
        mean_k = float(de["b0"]) * de["b1"] + math.sqrt(2.0) * (de["a2"][0] @ de["b1"])
        mean_r = T0_phi @ _interp_amp(mean_k)
        beta_r = T0_phi @ _interp_amp(de["b1"])
        a2_sq = np.matmul(de["a2"], de["a2"])
        # Note DE 2-boson term has 1/(2*pi) * sum_l [T_l a2^2 T_l^T] (no 2l+1 because a2 is already normalized per l)
        diag_2b = np.zeros(r_eval.size, dtype=np.float64)
        for l_idx in range(mod.l_max + 1):
            evals, evecs = np.linalg.eigh(0.5 * (a2_sq[l_idx] + a2_sq[l_idx].T))
            keep = evals > 1e-11 * max(1.0, float(np.max(evals)))
            if not np.any(keep):
                continue
            V_k = evecs[:, keep]
            V_dense = np.column_stack([_interp_amp(V_k[:, c]) for c in range(V_k.shape[1])])
            V_r = jl_dense[l_idx] @ (wk_dense[:, None] * V_dense)
            diag_2b += (1.0 / (2.0 * math.pi)) * np.sum((V_r * V_r) * evals[keep][None, :], axis=1)
        rho = mod.n0 + 2.0 * sn0 * mean_r + beta_r * beta_r + diag_2b
        out["rho_de"] = rho
        out["dNdR_de"] = fac * (rho - mod.n0)
    return out


def compute_fig2_and_fig13() -> dict[str, np.ndarray]:
    """Compute infinite-mass impurity benchmark (Figs. 2 and 13): M=inf, n0=1e-5, a_B=L_g=L_U=1."""
    t0 = time.perf_counter()
    n0 = 1e-5
    kn = (6.0 * (math.pi**2) * n0) ** (1.0 / 3.0)
    En = 0.5 * kn * kn
    n_grid, l_max = 56, 3

    # Use piecewise Gauss-Legendre dense in IR [0, 0.5] so spherical-Bessel dN/dR is ripple-free out to R*k_n = 50:
    k_grid = bp.SphericalMomentumGrid.piecewise_gauss_legendre(
        cutoff=9.0,
        breakpoints=(0.0, 0.0005, 0.0015, 0.004, 0.01, 0.025, 0.06, 0.16, 0.40, 1.0),
        n_per_segment=9,
    )
    r_grid = QuadratureGrid.composite_gauss_legendre(
        [0.0, 0.5, 1.5, 4.0, 10.0, 25.0, 60.0, 140.0, 320.0, 650.0], 10
    )
    n_grid = k_grid.size
    ref_mod = bp.BeyondBogoliubovBosePolaron.create(
        float("inf"), 0.0, n0, 1.0, L_g=1.0, L_U=1.0, l_max=l_max, grid=k_grid, r_grid=r_grid
    )
    k_grid, r_grid = ref_mod.grid, ref_mod.r_grid

    inv_akn_grid = np.unique(np.sort(np.concatenate([np.linspace(-5.0, 5.0, 21), np.array([-2.0, 0.0, 2.0])])))
    E_GS = np.zeros(inv_akn_grid.size)
    E_CS1 = np.zeros(inv_akn_grid.size)
    E_CS2 = np.zeros(inv_akn_grid.size)
    E_CS3 = np.zeros(inv_akn_grid.size)

    r_eval = np.geomspace(1e-2 / kn, 60.0 / kn, 220)
    Rkn_eval = r_eval * kn
    sel_akn = np.array([2.0, 0.0, -2.0])  # panels c, d, e
    rho_gs_sel = np.zeros((3, r_eval.size))
    dNdR_gs_sel = np.zeros((3, r_eval.size))
    dNdR_cs1_sel = np.zeros((3, r_eval.size))
    dNdR_cs2_sel = np.zeros((3, r_eval.size))
    dNdR_cs3_sel = np.zeros((3, r_eval.size))
    dNdR_gsu_m2 = np.zeros(r_eval.size)
    dNdR_de_m2 = np.zeros(r_eval.size)

    prev_gs = None
    prev_cs = {"CS1": None, "CS2": None, "CS3": None}

    for i, akn in enumerate(inv_akn_grid):
        mod = bp.BeyondBogoliubovBosePolaron.create(
            float("inf"), float(akn) * kn, n0, 1.0, L_g=1.0, L_U=1.0, l_max=l_max, grid=k_grid, r_grid=r_grid
        )
        cs1 = mod.solve_coherent(mode="CS1", init_phi=prev_cs["CS1"])
        cs2 = mod.solve_coherent(mode="CS2", init_phi=prev_cs["CS2"])
        cs3 = mod.solve_coherent(mode="CS3", init_phi=prev_cs["CS3"])
        gs = mod.solve_gaussian(init=prev_gs, branch="polaron", max_iter=450, tol=1e-8)
        prev_cs["CS1"], prev_cs["CS2"], prev_cs["CS3"] = cs1["phi"], cs2["phi"], cs3["phi"]
        prev_gs = gs["state"]

        E_GS[i] = gs["E"] / En
        E_CS1[i] = cs1["E"] / En
        E_CS2[i] = cs2["E"] / En
        E_CS3[i] = cs3["E"] / En

        for s_idx, target in enumerate(sel_akn):
            if abs(float(akn) - float(target)) < 1e-9:
                p_gs = _eval_radial_profiles_smooth(mod, r_eval, gs=gs)
                p_c1 = _eval_radial_profiles_smooth(mod, r_eval, cs=cs1)
                p_c2 = _eval_radial_profiles_smooth(mod, r_eval, cs=cs2)
                p_c3 = _eval_radial_profiles_smooth(mod, r_eval, cs=cs3)
                rho_gs_sel[s_idx] = p_gs["rho_gs"] / n0
                dNdR_gs_sel[s_idx] = p_gs["dNdR_gs"] / kn
                dNdR_cs1_sel[s_idx] = p_c1["dNdR_cs"] / kn
                dNdR_cs2_sel[s_idx] = p_c2["dNdR_cs"] / kn
                dNdR_cs3_sel[s_idx] = p_c3["dNdR_cs"] / kn

                if abs(float(target) + 2.0) < 1e-9:
                    # Appendix Fig. 13: GSU (modified Gaussian with U_2 = U_3 = U instead of U_B) and DE
                    mod_gsu = bp.BeyondBogoliubovBosePolaron.create(
                        float("inf"), float(akn) * kn, n0, 1.0, L_g=1.0, L_U=1.0, l_max=l_max, grid=k_grid, r_grid=r_grid
                    )
                    mod_gsu.U_B = mod_gsu.U
                    mod_gsu.V_BB_k_UB = mod_gsu.V_BB_k_U
                    mod_gsu._jax_params = None
                    gsu = mod_gsu.solve_gaussian(init=(cs3["phi"], gs["xi"]), branch="polaron", max_iter=450, tol=1e-8)
                    de = mod.solve_double_excitation(max_iter=140, tol=1e-9)
                    dNdR_gsu_m2 = _eval_radial_profiles_smooth(mod_gsu, r_eval, gs=gsu)["dNdR_gs"] / kn
                    dNdR_de_m2 = _eval_radial_profiles_smooth(mod, r_eval, de=de)["dNdR_de"] / kn
                    print(
                        f"  Fig. 13 (ak_n)^-1=-2: E/En GS={gs['E']/En:.4f}, GSU={gsu['E']/En:.4f}, DE={de['E']/En:.4f} | "
                        f"max dN/dR/kn: GS={dNdR_gs_sel[s_idx].max():.3f}, GSU={dNdR_gsu_m2.max():.3f}, "
                        f"CS1={dNdR_cs1_sel[s_idx].max():.3f}, CS3={dNdR_cs3_sel[s_idx].max():.3f}, DE={dNdR_de_m2.max():.3f}"
                    )

    print(
        f"=== Figs. 2 & 13 (M=inf, n_grid={n_grid}) done in {time.perf_counter() - t0:.2f} s | "
        f"unitarity E/En: GS={E_GS[inv_akn_grid==0][0]:.4f}, CS1={E_CS1[inv_akn_grid==0][0]:.4f}, "
        f"CS2={E_CS2[inv_akn_grid==0][0]:.4f}, CS3={E_CS3[inv_akn_grid==0][0]:.4f} ==="
    )
    return {
        "f2_inv_akn": inv_akn_grid,
        "f2_E_GS": E_GS,
        "f2_E_CS1": E_CS1,
        "f2_E_CS2": E_CS2,
        "f2_E_CS3": E_CS3,
        "f2_Rkn": Rkn_eval,
        "f2_rho_gs": rho_gs_sel,
        "f2_dNdR_gs": dNdR_gs_sel,
        "f2_dNdR_cs1": dNdR_cs1_sel,
        "f2_dNdR_cs2": dNdR_cs2_sel,
        "f2_dNdR_cs3": dNdR_cs3_sel,
        "f13_dNdR_gsu": dNdR_gsu_m2,
        "f13_dNdR_de": dNdR_de_m2,
    }


def compute_fig3() -> dict[str, np.ndarray]:
    """Compute Li-Cs CS/GS/DE comparison (Fig. 3): M/m=6/133, n0=1e-5, L_U=2.3, a_B=1.5 & 2.7."""
    t0 = time.perf_counter()
    M = 6.0 / 133.0
    n0 = 1e-5
    L_U = 2.3
    n_grid, l_max = 36, 3

    inv_a_grid = np.unique(
        np.sort(
            np.concatenate(
                [
                    np.linspace(-0.50, -0.32, 7),
                    np.linspace(-0.32, -0.14, 15),
                    np.linspace(-0.14, 0.12, 13),
                    np.linspace(0.12, 0.50, 11),
                    np.array([0.0]),
                ]
            )
        )
    )
    out: dict[str, np.ndarray] = {"f3_inv_a": inv_a_grid}

    for tag, aB, track_cluster in [("aB15", 1.5, True), ("aB27", 2.7, False)]:
        ref_mod = bp.BeyondBogoliubovBosePolaron.create(M, 0.0, n0, aB, L_g=1.0, L_U=L_U, n_grid=n_grid, l_max=l_max)
        k_grid, r_grid = ref_mod.grid, ref_mod.r_grid

        E_CS = np.zeros(inv_a_grid.size)
        E_DE = np.zeros(inv_a_grid.size)
        E_GS = np.zeros(inv_a_grid.size)
        gs_states = []
        prev_cs, prev_de, prev_gs = None, None, None

        for i, inv_a in enumerate(inv_a_grid):
            mod = bp.BeyondBogoliubovBosePolaron.create(
                M, float(inv_a), n0, aB, L_g=1.0, L_U=L_U, l_max=l_max, grid=k_grid, r_grid=r_grid
            )
            cs = mod.solve_coherent(mode="CS1", init_phi=prev_cs)
            de = mod.solve_double_excitation(init_vec=prev_de, max_iter=120, tol=1e-9)
            gs = mod.solve_gaussian(init=prev_gs, branch="polaron", max_iter=550, tol=1e-7)
            prev_cs, prev_de, prev_gs = cs["phi"], de["vec"], gs["state"]
            E_CS[i] = cs["E"] * M
            E_DE[i] = de["E"] * M
            E_GS[i] = gs["E"] * M
            gs_states.append(gs)

        out[f"f3_{tag}_E_CS"] = E_CS
        out[f"f3_{tag}_E_DE"] = E_DE
        out[f"f3_{tag}_E_GS"] = E_GS

        if track_cluster:
            # Locate instability jump and refine a_c^{-1} by bisection!
            ratios = np.abs(E_GS[1:]) / np.maximum(np.abs(E_GS[:-1]), 1e-30)
            j_idx = int(np.argmax(ratios))
            lo_a, hi_a = float(inv_a_grid[j_idx]), float(inv_a_grid[j_idx + 1])
            st_pol = gs_states[j_idx]["state"]
            E_pol_ac = float(E_GS[j_idx])
            E_clu_ac = float(E_GS[j_idx + 1])
            st_clu_ac = gs_states[j_idx + 1]["state"]
            for _ in range(10):
                mid = 0.5 * (lo_a + hi_a)
                mod_m = bp.BeyondBogoliubovBosePolaron.create(
                    M, mid, n0, aB, L_g=1.0, L_U=L_U, l_max=l_max, grid=k_grid, r_grid=r_grid
                )
                g_m = mod_m.solve_gaussian(init=st_pol, branch="polaron", max_iter=550, tol=1e-7)
                if abs(g_m["E"] * M) < 5.0 * abs(E_pol_ac):
                    lo_a = mid
                    st_pol = g_m["state"]
                    E_pol_ac = float(g_m["E"] * M)
                else:
                    hi_a = mid
                    E_clu_ac = float(g_m["E"] * M)
                    st_clu_ac = g_m["state"]
            a_c_inv = 0.5 * (lo_a + hi_a)
            print(
                f"  Fig. 3a instability refined: a_c^-1 * L_g = {a_c_inv:.4f}, "
                f"E_pol*M = {E_pol_ac:.5e}, E_clu*M = {E_clu_ac:.5e}"
            )

            # Backward trace cluster branch from a_c^{-1} to lower a^{-1} until E_clu >= E_pol:
            clu_a_list = [a_c_inv]
            clu_E_list = [E_clu_ac]
            seed_c = st_clu_ac
            back_grid = np.linspace(a_c_inv - 0.008, -0.45, 56)
            for inv_a_b in back_grid:
                mod_b = bp.BeyondBogoliubovBosePolaron.create(
                    M, float(inv_a_b), n0, aB, L_g=1.0, L_U=L_U, l_max=l_max, grid=k_grid, r_grid=r_grid
                )
                gc = mod_b.solve_gaussian(init=seed_c, branch="cluster", max_iter=550, tol=1e-7)
                seed_c = gc["state"]
                E_pol_interp = float(np.interp(inv_a_b, inv_a_grid, E_GS))
                if gc["N_ex"] < 3.0 or gc["E"] * M > E_pol_interp * 0.98:
                    break
                clu_a_list.append(float(inv_a_b))
                clu_E_list.append(float(gc["E"] * M))

            out["f3_ac_inv"] = np.array(a_c_inv)
            out["f3_E_pol_ac"] = np.array(E_pol_ac)
            out["f3_E_clu_ac"] = np.array(E_clu_ac)
            out["f3_clu_inv_a"] = np.array(clu_a_list[::-1])
            out["f3_clu_E"] = np.array(clu_E_list[::-1])

    print(f"=== Fig. 3 (Li-Cs, n_grid={n_grid}) done in {time.perf_counter() - t0:.2f} s ===")
    return out


def compute_fig4() -> dict[str, np.ndarray]:
    """Compute zero-density unitary cluster wave functions (Fig. 4): M/m=6/133, n0=0, a^-1=0, L_U=2.3."""
    t0 = time.perf_counter()
    M = 6.0 / 133.0
    aB_vals = np.array([0.90, 1.20, 1.50, 1.80, 2.10], dtype=np.float64)
    # Gauss-Legendre momentum grid with unit-norm radial Bessel grid so V_BB acts on every k mode:
    k_grid = bp.SphericalMomentumGrid.gauss_legendre(40, cutoff=9.0)
    r_grid = QuadratureGrid.composite_gauss_legendre([0.0, 0.5, 1.5, 3.5, 8.0, 18.0, 40.0, 100.0, 250.0], 10)
    r_eval = np.geomspace(1e-2, 50.0, 240)
    dNdR_mat = np.zeros((aB_vals.size, r_eval.size), dtype=np.float64)
    E_mat = np.zeros(aB_vals.size, dtype=np.float64)

    seed = None
    for i, aB in enumerate(aB_vals):
        mod = bp.BeyondBogoliubovBosePolaron.create(
            M, 0.0, 0.0, float(aB), L_g=1.0, L_U=2.3, l_max=4, grid=k_grid, r_grid=r_grid
        )
        gs = mod.solve_gaussian(init=seed, branch="cluster", max_iter=650, tol=1e-9)
        seed = gs["state"]
        prof = _eval_radial_profiles_smooth(mod, r_eval, gs=gs)
        dNdR_mat[i] = prof["dNdR_gs"]
        E_mat[i] = gs["E"] * M
        print(
            f"  Fig. 4 a_B={aB:.2f}: E*M={E_mat[i]:.4f}, max dN/dR={dNdR_mat[i].max():.2f} "
            f"at R={r_eval[np.argmax(dNdR_mat[i])]:.3f}"
        )

    print(f"=== Fig. 4 (n0=0 unitary clusters) done in {time.perf_counter() - t0:.2f} s ===")
    return {
        "f4_aB_vals": aB_vals,
        "f4_r": r_eval,
        "f4_dNdR": dNdR_mat,
        "f4_E_M": E_mat,
    }


def compute_zero_density_tangent() -> dict[str, np.ndarray]:
    """Verify exact zero-density T_0 M_GS = H_1 (+) H_2 tangent equivalence."""
    k_vec = np.array([-1.35, -0.55, 0.15, 0.85, 1.55], dtype=np.float64)
    mu_r = 1.0 * 0.5 / 1.5
    omega = (k_vec**2) / (2.0 * mu_r) + 0.25
    u_sw = np.exp(-0.35 * k_vec**2)
    u_sw /= np.linalg.norm(u_sw)
    V_mat = -2.4 * np.outer(u_sw, u_sw) + 0.08 * np.diag(np.cos(k_vec))
    W_rec = np.outer(k_vec, k_vec) / 0.5
    H_vac = BosePolaronRecoil(
        omega=jnp.asarray(omega, dtype=jnp.float64),
        V=jnp.asarray(V_mat, dtype=jnp.float64),
        W=jnp.asarray(W_rec, dtype=jnp.float64),
    )
    times = np.linspace(0.0, 10.0, 161, dtype=np.float64)
    res = bp.verify_zero_density_tangent_equivalence(H_vac, times=times)
    print(
        f"=== Zero-density tangent check: max_err={res['max_gaussian_err']:.3e}, "
        f"pair_wt(GS)={res['pair_weight_captured_gaussian']:.12f}, "
        f"pair_wt(CS)={res['pair_weight_captured_coherent']:.12f} ==="
    )
    return {
        "tan_t": times,
        "tan_ed_1": np.abs(res["surv_ed_1"]),
        "tan_g_1": np.abs(res["surv_g1"]),
        "tan_c_1": np.abs(res["surv_c1"]),
        "tan_ed_2": np.abs(res["surv_ed_2"]),
        "tan_g_2": np.abs(res["surv_g2"]),
        "tan_c_2": np.abs(res["surv_c2"]),
        "tan_err_g1": np.maximum(np.abs(res["surv_g1"] - res["surv_ed_1"]), 1e-16),
        "tan_err_g2": np.maximum(np.abs(res["surv_g2"] - res["surv_ed_2"]), 1e-16),
        "tan_err_c2": np.maximum(np.abs(res["surv_c2"] - res["surv_ed_2"]), 1e-16),
        "tan_max_err": np.array(res["max_gaussian_err"]),
    }


def render_all(data: dict[str, np.ndarray]) -> None:
    """Render standalone 1-to-1 PDFs for Figs. 2, 3, 4, 13 and zero-density tangent check."""
    with plotting.style():
        # ------------------------------------------------------------------
        # 2306.09075 Fig. 2: Infinite-mass impurity (left 2x1, right 3x1)
        # ------------------------------------------------------------------
        fig2 = plt.figure(figsize=(6.8, 6.4), constrained_layout=False)
        gs_left = GridSpec(2, 1, figure=fig2, left=0.12, right=0.50, top=0.96, bottom=0.10, hspace=0.32)
        gs_right = GridSpec(3, 1, figure=fig2, left=0.63, right=0.98, top=0.96, bottom=0.10, hspace=0.15)

        ax2a = fig2.add_subplot(gs_left[0, 0])
        ax2b = fig2.add_subplot(gs_left[1, 0])
        ax2c = fig2.add_subplot(gs_right[0, 0])
        ax2d = fig2.add_subplot(gs_right[1, 0], sharex=ax2c)
        ax2e = fig2.add_subplot(gs_right[2, 0], sharex=ax2c)
        for ax in (ax2a, ax2b, ax2c, ax2d, ax2e):
            _box_spines(ax)

        x2a = data["f2_inv_akn"]
        ax2a.plot(x2a, np.abs(data["f2_E_GS"]), color="black", ls="-", lw=1.6, label="GS")
        ax2a.plot(x2a, np.abs(data["f2_E_CS1"]), color="black", ls="--", lw=1.45, label="CS1")
        ax2a.plot(x2a, np.abs(data["f2_E_CS2"]), color="black", ls="-.", lw=1.45, label="CS2")
        ax2a.plot(x2a, np.abs(data["f2_E_CS3"]), color="black", ls=":", lw=1.45, label="CS3")
        ax2a.set_yscale("log")
        ax2a.set_xlim(-5.5, 5.5)
        ax2a.set_ylim(38.0, 2.5e-2)  # Inverted log axis so deeper negative energies go down
        ax2a.set_yticks([1e-1, 1e0, 1e1])
        ax2a.set_yticklabels([r"$-10^{-1}$", r"$-10^{0}$", r"$-10^{1}$"])
        ax2a.set_xlabel(r"$(a k_n)^{-1}$", fontsize=10)
        ax2a.set_ylabel(r"Energy ($k_n^2 / 2m$)", fontsize=10)
        ax2a.text(0.95, 0.94, "a)", transform=ax2a.transAxes, ha="right", va="top", fontsize=10)
        ax2a.legend(loc="lower left", fontsize=8.8, frameon=False, handlelength=2.1)

        Rkn = data["f2_Rkn"]
        cols2 = ["#C2185B", "#5B21B6", "#0284C7"]
        lbls2 = ["2", "0", r"$-2$"]
        for s_idx, (col, lbl) in enumerate(zip(cols2, lbls2)):
            ax2b.plot(Rkn, data["f2_rho_gs"][s_idx], color=col, lw=1.6, label=lbl)
        ax2b.set_xscale("log")
        ax2b.set_yscale("log")
        ax2b.set_xlim(1e-2, 45.0)
        ax2b.set_ylim(0.7, 3000.0)
        ax2b.set_xlabel(r"$R k_n$", fontsize=10)
        ax2b.set_ylabel(r"$\rho / n_0$", fontsize=10)
        ax2b.text(0.95, 0.94, "b)", transform=ax2b.transAxes, ha="right", va="top", fontsize=10)
        ax2b.legend(title=r"$(a k_n)^{-1}=$", title_fontsize=9.2, loc="center right", fontsize=9.0, frameon=False)

        ylims_cde = [(0.0, 1.5), (0.0, 0.65), (0.0, 0.30)]
        pans_cde = ["c)", "d)", "e)"]
        for s_idx, (ax, col, yl, pl) in enumerate(zip((ax2c, ax2d, ax2e), cols2, ylims_cde, pans_cde)):
            ax.plot(Rkn, data["f2_dNdR_gs"][s_idx], color=col, ls="-", lw=1.65)
            ax.plot(Rkn, data["f2_dNdR_cs1"][s_idx], color=col, ls="--", lw=1.45)
            ax.plot(Rkn, data["f2_dNdR_cs2"][s_idx], color=col, ls="-.", lw=1.45)
            ax.plot(Rkn, data["f2_dNdR_cs3"][s_idx], color=col, ls=":", lw=1.45)
            ax.set_xscale("log")
            ax.set_xlim(1e-2, 50.0)
            ax.set_ylim(*yl)
            ax.set_ylabel(r"$\partial N/\partial R\ (k_n)$", fontsize=9.5)
            ax.text(0.96, 0.93, pl, transform=ax.transAxes, ha="right", va="top", fontsize=10)
        plt.setp(ax2c.get_xticklabels(), visible=False)
        plt.setp(ax2d.get_xticklabels(), visible=False)
        ax2e.set_xlabel(r"$R k_n$", fontsize=10)
        plotting.savepdf(fig2, OUT / "fig_2306_2_infmass.pdf")
        plt.close(fig2)

        # ------------------------------------------------------------------
        # 2306.09075 Fig. 13: Appendix C infinite-mass dN/dR at (ak_n)^-1 = -2
        # ------------------------------------------------------------------
        fig13, ax13 = plt.subplots(figsize=(5.3, 4.15))
        _box_spines(ax13)
        ax13.plot(Rkn, data["f2_dNdR_gs"][2], color="#DC2626", ls="-", lw=1.75, label="GS")
        ax13.plot(Rkn, data["f13_dNdR_gsu"], color="#DC2626", ls="-.", lw=1.65, label="GSU")
        ax13.plot(Rkn, data["f2_dNdR_cs1"][2], color="black", ls="--", lw=1.55, label="CS1")
        ax13.plot(Rkn, data["f2_dNdR_cs3"][2], color="black", ls=":", lw=1.55, label="CS3")
        ax13.plot(Rkn, data["f13_dNdR_de"], color="#1D4ED8", ls=(0, (6, 3)), lw=1.65, label="DE")
        ax13.set_xscale("log")
        ax13.set_xlim(1e-2, 50.0)
        ax13.set_ylim(0.0, 0.30)
        ax13.set_xlabel(r"$R k_n$", fontsize=10)
        ax13.set_ylabel(r"$\partial N/\partial R\ (k_n)$", fontsize=10)
        ax13.legend(loc="upper left", fontsize=9.5, frameon=False, handlelength=2.2)
        plotting.savepdf(fig13, OUT / "fig_2306_13_app_wf.pdf")
        plt.close(fig13)

        # ------------------------------------------------------------------
        # 2306.09075 Fig. 3: Li-Cs CS / GS / DE comparison (1x2)
        # ------------------------------------------------------------------
        fig3 = plt.figure(figsize=(8.0, 3.85), constrained_layout=False)
        gs3 = GridSpec(1, 2, figure=fig3, wspace=0.14, left=0.11, right=0.98, top=0.80, bottom=0.15)
        ax3a = fig3.add_subplot(gs3[0, 0])
        ax3b = fig3.add_subplot(gs3[0, 1], sharey=ax3a)
        _box_spines(ax3a)
        _box_spines(ax3b)

        xa = data["f3_inv_a"]
        ac_inv = float(data["f3_ac_inv"])
        e_pol_ac = abs(float(data["f3_E_pol_ac"]))
        e_clu_ac = abs(float(data["f3_E_clu_ac"]))

        # Panel (a): a_B = 1.5 L_g
        l_cs, = ax3a.plot(xa, np.abs(data["f3_aB15_E_CS"]), color="black", ls="--", lw=1.45, label="CS")
        l_de, = ax3a.plot(xa, np.abs(data["f3_aB15_E_DE"]), color="#1D4ED8", ls="-.", lw=1.6, label="DE")
        m_pre = xa < ac_inv
        m_post = xa > ac_inv
        x_pre = np.append(xa[m_pre], ac_inv)
        y_pre = np.append(np.abs(data["f3_aB15_E_GS"][m_pre]), e_pol_ac)
        x_post = np.insert(xa[m_post], 0, ac_inv)
        y_post = np.insert(np.abs(data["f3_aB15_E_GS"][m_post]), 0, e_clu_ac)
        l_gs, = ax3a.plot(x_pre, y_pre, color="#DC2626", ls="-", lw=1.75, label="GS")
        ax3a.plot(x_post, y_post, color="#DC2626", ls="-", lw=1.75)
        ax3a.plot([ac_inv, ac_inv], [e_pol_ac, e_clu_ac], color="#DC2626", ls=":", lw=1.55)
        ax3a.scatter([ac_inv, ac_inv], [e_pol_ac, e_clu_ac], color="#DC2626", s=34, zorder=6)
        l_clu, = ax3a.plot(data["f3_clu_inv_a"], np.abs(data["f3_clu_E"]), color="#DC2626", ls=(0, (5, 3)), lw=1.5, label="GS (cluster)")

        ax3a.set_yscale("log")
        ax3a.set_xlim(-0.50, 0.50)
        ax3a.set_ylim(5.0, 9e-5)  # Inverted log axis matching published Fig. 3
        ax3a.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1e0])
        ax3a.set_yticklabels([r"$-10^{-4}$", r"$-10^{-3}$", r"$-10^{-2}$", r"$-10^{-1}$", r"$-10^{0}$"])
        ax3a.set_xlabel(r"$a^{-1} L_g$", fontsize=10)
        ax3a.set_ylabel(r"Energy ($M^{-1} L_g^{-2}$)", fontsize=10)
        ax3a.set_title(r"$a_B = 1.5\,L_g$", fontsize=10.5, loc="center", pad=5)
        ax3a.text(0.95, 0.94, "a)", transform=ax3a.transAxes, ha="right", va="top", fontsize=10)

        # Panel (b): a_B = 2.7 L_g
        ax3b.plot(xa, np.abs(data["f3_aB27_E_CS"]), color="black", ls="--", lw=1.45)
        ax3b.plot(xa, np.abs(data["f3_aB27_E_DE"]), color="#1D4ED8", ls="-.", lw=1.6)
        ax3b.plot(xa, np.abs(data["f3_aB27_E_GS"]), color="#DC2626", ls="-", lw=1.75)
        ax3b.set_xlim(-0.50, 0.50)
        ax3b.set_xlabel(r"$a^{-1} L_g$", fontsize=10)
        ax3b.set_title(r"$a_B = 2.7\,L_g$", fontsize=10.5, loc="center", pad=5)
        ax3b.text(0.95, 0.94, "b)", transform=ax3b.transAxes, ha="right", va="top", fontsize=10)
        plt.setp(ax3b.get_yticklabels(), visible=False)

        fig3.legend(
            handles=[l_cs, l_de, l_gs, l_clu],
            loc="upper center",
            bbox_to_anchor=(0.54, 0.99),
            ncol=4,
            frameon=True,
            facecolor="white",
            edgecolor="#CBD2D9",
            fontsize=9.2,
            columnspacing=1.2,
            handlelength=2.1,
        )
        plotting.savepdf(fig3, OUT / "fig_2306_3_ansatz_cmp.pdf")
        plt.close(fig3)

        # ------------------------------------------------------------------
        # 2306.09075 Fig. 4: Zero-density unitary cluster wave functions
        # ------------------------------------------------------------------
        fig4, ax4 = plt.subplots(figsize=(5.7, 3.85))
        _box_spines(ax4)
        cols4 = ["#8B1EBC", "#1D28D8", "#0E87C9", "#18B488", "#22C522"]
        for i, (aB, col) in enumerate(zip(data["f4_aB_vals"], cols4)):
            ax4.plot(data["f4_r"], data["f4_dNdR"][i], color=col, lw=1.75, label=f"{aB:.2f}")
        ax4.set_xscale("log")
        ax4.set_xlim(1e-2, 50.0)
        ax4.set_ylim(-3.0, max(75.0, float(np.max(data["f4_dNdR"])) * 1.07))
        ax4.set_xlabel(r"$R L_g^{-1}$", fontsize=10)
        ax4.set_ylabel(r"$\partial N/\partial R\ (L_g^{-1})$", fontsize=10)
        ax4.legend(
            title=r"$a_B L_g^{-1} =$",
            title_fontsize=9.5,
            loc="upper right",
            fontsize=9.2,
            frameon=False,
        )
        plotting.savepdf(fig4, OUT / "fig_2306_4_clusterwf.pdf")
        plt.close(fig4)

        # ------------------------------------------------------------------
        # Independent validation: Zero-density T_0 M_GS = H_1 (+) H_2 check
        # ------------------------------------------------------------------
        fig_t, (axt1, axt2) = plt.subplots(
            2, 1, figsize=(6.2, 4.4), sharex=True, gridspec_kw={"height_ratios": [0.64, 0.36], "hspace": 0.14}
        )
        t_arr = data["tan_t"]
        max_g_err = float(data["tan_max_err"])
        axt1.plot(t_arr, data["tan_ed_1"], color=plotting.INK, lw=1.4, label=r"ED $|s_1\rangle \in \mathcal{H}_1$")
        axt1.plot(t_arr[::6], data["tan_g_1"][::6], color=plotting.BLUE, ls="none", marker="o", ms=3.5, label=r"Gauss $T_0\mathcal{M}$ ($|s_1\rangle$)")
        axt1.plot(t_arr[::10], data["tan_c_1"][::10], color=plotting.GRAY, ls="none", marker="x", ms=4.0, label=r"Coherent ($|s_1\rangle$)")
        axt1.plot(t_arr, data["tan_ed_2"], color=plotting.RUST, lw=1.5, label=r"ED $|s_2\rangle \in \mathcal{H}_2$ (pair)")
        axt1.plot(t_arr[::6], data["tan_g_2"][::6], color=plotting.TEAL, ls="none", marker="^", ms=3.8, label=r"Gauss $T_0\mathcal{M}$ ($|s_2\rangle$)")
        axt1.plot(t_arr, data["tan_c_2"], color=plotting.GRAY, ls="--", lw=1.35, label=r"Coherent ($|s_2\rangle$: 0 wt)")
        axt1.set_ylim(-0.08, 1.48)
        axt1.set_yticks([0.0, 0.5, 1.0])
        axt1.set_xlim(t_arr[0], t_arr[-1])
        axt1.set_ylabel(r"$|\langle s|e^{-it(H-E_0)}|s\rangle|$", fontsize=9.5)
        exp_i = int(math.floor(math.log10(max(max_g_err, 1e-30))))
        mant = max_g_err / (10.0**exp_i)
        axt1.set_title(
            rf"Zero-density $T_0\mathcal{{M}}_{{\mathrm{{GS}}}}=\mathcal{{H}}_1\oplus\mathcal{{H}}_2$ equivalence (max err $= {mant:.2f}\times 10^{{{exp_i}}}$)",
            fontsize=9.5,
            loc="left",
        )
        axt1.legend(loc="upper center", ncol=3, fontsize=7.5, columnspacing=0.9, handlelength=1.4)

        axt2.semilogy(t_arr, data["tan_err_g1"], color=plotting.BLUE, lw=1.2, label=r"Gauss $|s_1\rangle$")
        axt2.semilogy(t_arr, data["tan_err_g2"], color=plotting.TEAL, lw=1.2, label=r"Gauss $|s_2\rangle$")
        axt2.semilogy(t_arr, data["tan_err_c2"], color=plotting.RUST, ls="--", lw=1.3, label=r"Coh $|s_2\rangle$ (missed)")
        axt2.axhline(1e-11, color=plotting.GRAY, ls=":", lw=0.8)
        axt2.set_ylim(1e-16, 4.0)
        axt2.set_yticks([1e-15, 1e-10, 1e-5, 1.0])
        axt2.set_xlabel(r"Time $t$", fontsize=9.5)
        axt2.set_ylabel(r"$|\Delta A(t)|$", fontsize=9.5)
        axt2.legend(loc="center right", ncol=3, fontsize=7.6, columnspacing=0.9)
        plotting.savepdf(fig_t, OUT / "fig_zero_density_tangent.pdf")
        plt.close(fig_t)


def main() -> None:
    if "--plot-only" in sys.argv and CACHE_NPZ.exists():
        data = dict(np.load(CACHE_NPZ))
    else:
        with jax.enable_x64():
            data = {}
            data.update(compute_fig2_and_fig13())
            data.update(compute_fig3())
            data.update(compute_fig4())
            data.update(compute_zero_density_tangent())
        np.savez(CACHE_NPZ, **data)
        print(f"Saved {CACHE_NPZ.name}.")
    render_all(data)
    print("Rendered fig_2306_{2,3,4,13}_*.pdf and fig_zero_density_tangent.pdf.")


if __name__ == "__main__":
    main()
