r"""1-to-1 reproduction of Windt, Jahn, Eisert & Hackl (SciPost Phys. 10, 066, 2021; arXiv:2009.11884).

Reproduces:
  1. Table V (Conjecture 1): Gaussian vs exact Fock-space non-Gaussian EoP for N_A = N_B = 1,
     N_{A'} = N_{B'} = 1 at d in {10, 30, 50, 70, 90} on the N = 100 Ising ring (both the
     published `XYoddcmRes` erratum state and the true critical even-parity ground state `XYcmRes`).
  2. Table VI (Conjecture 2): All 90 published Gaussian EoP entries across 9 purification
     partitions (1+1; 1+2, 2+1; 1+3, 2+2, 3+1; 2+2: 1+3, 2+2, 3+1) and 5 distances
     d in {10, 30, 50, 70, 90} for both 1D periodic Klein-Gordon (N = 100, m/delta = 0.1)
     and critical transverse-field Ising (N = 100, J = h = 1).
  3. All 4 ancillary `GaussianOptimizationExamples.nb` benchmarks (Bosonic EoP, Bosonic CoP,
     Fermionic EoP, Fermionic CoP — verifying the 1/sqrt(2) erratum in `GOCoPFerm`),
     distance-dependent CoP curves, Sec. VI.C analytical bounds, and Cayley GD vs RCG convergence.

Usage:
  python benchmarks/gaussian_purification/reproduce_2009_11884.py
  python benchmarks/gaussian_purification/reproduce_2009_11884.py --plot-only
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import time

import jax
import jax.numpy as jnp
import numpy as np

import gaussianx as ng
from gaussianx.experiment import read_arrays, write_arrays, write_rows
from gaussianx.models import gaussian_purification as gp
from gaussianx.observable import purification as pur


HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
REPO_ROOT = HERE.parents[1]
ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "benchmarks" / "windt_2021_gaussian_opt"
DEFAULT_PDF: Path | None = (
    Path(os.environ["GAUSSIANX_2009_11884_PDF"])
    if "GAUSSIANX_2009_11884_PDF" in os.environ
    else None
)


# ---------------------------------------------------------------------------
# Published reference data transcribed verbatim from arXiv:2009.11884 TeX
# ---------------------------------------------------------------------------

DISTANCES = (10, 30, 50, 70, 90)

# Table V (lines 2313-2317 of local_optimization.tex)
PUBLISHED_TABLE5_NG = {
    10: 0.00306129,
    30: 0.00038316,
    50: 0.00000166,
    70: 0.00046825,
    90: 0.00434489,
}
PUBLISHED_TABLE5_G = {
    10: 0.00306101,
    30: 0.00038291,
    50: 0.00000151,
    70: 0.00046801,
    90: 0.00434461,
}

# Table VI columns: (n_A, n_B, n_Ap, n_Bp)
TABLE6_PARTITIONS: tuple[tuple[int, int, int, int], ...] = (
    (1, 1, 1, 1),
    (1, 2, 1, 2),
    (1, 2, 2, 1),
    (1, 3, 1, 3),
    (1, 3, 2, 2),
    (1, 3, 3, 1),
    (2, 2, 1, 3),
    (2, 2, 2, 2),
    (2, 2, 3, 1),
)

# Table VI Klein-Gordon (lines 2334-2338 of local_optimization.tex)
PUBLISHED_TABLE6_KG = np.array(
    [
        [0.01861871, 0.02073452, 0.11482986, 0.02187326, 0.02371109, 0.17471765, 0.11708904, 0.02307170, 0.11708905],
        [0.00022978, 0.00026256, 0.09482403, 0.00028175, 0.00223536, 0.15435431, 0.09486090, 0.00029999, 0.09486090],
        [0.00001590, 0.00002022, 0.09458539, 0.00002412, 0.00197901, 0.15410719, 0.09459102, 0.00002588, 0.09459102],
        [0.00034749, 0.00048793, 0.09504583, 0.00064375, 0.00259556, 0.15470108, 0.09523927, 0.00068457, 0.09523927],
        [0.03052751, 0.04357474, 0.13688870, 0.05929784, 0.06093414, 0.20883147, 0.15464517, 0.06226844, 0.15464518],
    ],
    dtype=np.float64,
)

# Table VI Critical transverse-field Ising (lines 2343-2347 of local_optimization.tex)
PUBLISHED_TABLE6_ISING = np.array(
    [
        [0.00288040, 0.00639951, 0.06677170, 0.00933387, 0.01324964, 0.11126531, 0.07202181, 0.01234729, 0.07202181],
        [0.00057335, 0.00135921, 0.06301066, 0.00210074, 0.00604134, 0.10643203, 0.06426257, 0.00276998, 0.06426256],
        [0.00040596, 0.00098339, 0.06273091, 0.00155212, 0.00549403, 0.10606776, 0.06367226, 0.00204620, 0.06367227],
        [0.00062304, 0.00153900, 0.06314448, 0.00247813, 0.00641779, 0.10668275, 0.06466840, 0.00326765, 0.06466840],
        [0.00408126, 0.01078810, 0.07007032, 0.01883801, 0.02269729, 0.11772862, 0.08218632, 0.02506887, 0.08218632],
    ],
    dtype=np.float64,
)

# Ancillary GaussianOptimizationExamples.nb published outputs
PUBLISHED_NOTEBOOK = {
    "boson_eop": 0.07776657679774632,
    "boson_cop": 0.9804720650989469,
    "fermion_eop": 0.10020517433316484,
    "fermion_cop_nb_erratum": 1.0433954040694269,
}


def _hardware_label() -> str:
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        if out:
            return out
    except Exception:
        pass
    return platform.processor() or platform.machine()


# ---------------------------------------------------------------------------
# Stage 1: Table V (Conjecture 1 — Gaussian vs exact Fock non-Gaussian EoP)
# ---------------------------------------------------------------------------


def run_table5() -> dict[str, np.ndarray]:
    n_d = len(DISTANCES)
    keys = (
        "odd_gauss",
        "odd_ng_parity",
        "odd_ng_u4_pinched",
        "odd_ng_u4_qubit",
        "odd_mi_half",
        "even_gauss",
        "even_ng_parity",
        "even_ng_u4_pinched",
        "even_ng_u4_qubit",
        "even_mi_half",
    )
    out = {k: np.zeros(n_d, dtype=np.float64) for k in keys}

    for i, d in enumerate(DISTANCES):
        for prefix, sector in (("odd", "odd_notebook_erratum"), ("even", "even")):
            Gm = gp.xy_interval_covariance(100, 1, 1, d, J=1.0, h=1.0, gamma=1.0, sector=sector)
            r_g = pur.gaussian_eop_fermion(Gm, 1, 1, 1, 1, n_restarts=12, tol=1e-11, max_steps=400, seed=10 + i)
            r_par = gp.exact_fermion_nongaussian_eop(
                Gm, mode="parity_preserving", n_restarts=12, tol=1e-11, max_steps=400, seed=20 + i
            )
            r_pin = gp.exact_fermion_nongaussian_eop(
                Gm, mode="full_u4_pinched", n_restarts=12, tol=1e-11, max_steps=400, seed=30 + i
            )
            r_qbt = gp.exact_fermion_nongaussian_eop(
                Gm, mode="full_u4_qubit", n_restarts=12, tol=1e-11, max_steps=400, seed=40 + i
            )
            bnds = pur.eop_analytical_bounds_fermion(Gm, 1, 1)
            out[f"{prefix}_gauss"][i] = float(r_g.objective)
            out[f"{prefix}_ng_parity"][i] = float(r_par.objective)
            out[f"{prefix}_ng_u4_pinched"][i] = float(r_pin.objective)
            out[f"{prefix}_ng_u4_qubit"][i] = float(r_qbt.objective)
            out[f"{prefix}_mi_half"][i] = float(bnds["mutual_info_half"])
    return out


# ---------------------------------------------------------------------------
# Stage 2: Table VI (Conjecture 2 — all 90 KG + Ising Gaussian EoP entries)
# ---------------------------------------------------------------------------


def run_table6() -> dict[str, np.ndarray]:
    n_d = len(DISTANCES)
    n_p = len(TABLE6_PARTITIONS)
    kg_vals = np.zeros((n_d, n_p), dtype=np.float64)
    kg_res = np.zeros((n_d, n_p), dtype=np.float64)
    ising_vals = np.zeros((n_d, n_p), dtype=np.float64)
    ising_res = np.zeros((n_d, n_p), dtype=np.float64)

    # Precompute full ring covariances once!
    Gb_ring = gp.klein_gordon_ring_covariance(100, mass=0.1, spacing=1.0)
    Gm_ring = gp.xy_ring_covariance(100, J=1.0, h=1.0, gamma=1.0, sector="even")
    zero_r = jnp.zeros((200,), dtype=jnp.float64)

    for j, (n_A, n_B, n_Ap, n_Bp) in enumerate(TABLE6_PARTITIONS):
        n_restarts = 8 if (n_A + n_B) <= 3 else 10
        for i, d in enumerate(DISTANCES):
            sites = tuple(range(n_A)) + tuple(range(n_A + d, n_A + d + n_B))
            _, Gb_ab = ng.gaussian.metaplectic.restrict_boson_covariance(zero_r, Gb_ring, sites)
            Gm_ab = ng.gaussian.metaplectic.restrict_majorana_covariance(Gm_ring, sites)

            res_b = pur.gaussian_eop_boson(
                Gb_ab, n_A, n_B, n_Ap, n_Bp,
                n_restarts=n_restarts, init_scale=0.5, tol=1e-10, max_steps=500, seed=100 * j + i,
            )
            res_f = pur.gaussian_eop_fermion(
                Gm_ab, n_A, n_B, n_Ap, n_Bp,
                n_restarts=n_restarts, init_scale=1.0, tol=1e-10, max_steps=500, seed=200 * j + i,
            )
            kg_vals[i, j] = float(res_b.objective)
            kg_res[i, j] = float(res_b.residual)
            ising_vals[i, j] = float(res_f.objective)
            ising_res[i, j] = float(res_f.residual)

    # Also test extra-ancilla invariance (1+1 -> 2+2 vs 1+1 -> 1+1 at d=10)
    sites_11_10 = (0, 11)
    _, Gb_11 = ng.gaussian.metaplectic.restrict_boson_covariance(zero_r, Gb_ring, sites_11_10)
    Gm_11 = ng.gaussian.metaplectic.restrict_majorana_covariance(Gm_ring, sites_11_10)
    kg_extra = float(
        pur.gaussian_eop_boson(Gb_11, 1, 1, 2, 2, n_restarts=8, tol=1e-10, max_steps=500, seed=77).objective
    )
    ising_extra = float(
        pur.gaussian_eop_fermion(Gm_11, 1, 1, 2, 2, n_restarts=8, tol=1e-10, max_steps=500, seed=78).objective
    )

    # Analytical bounds (Sec. VI.C) for (1+1) across all 5 distances
    bound_keys = ("mutual_info_half", "hashing_bound", "canonical_upper", "symmetric_upper", "min_marginal_upper")
    kg_bounds = {k: np.zeros(n_d, dtype=np.float64) for k in bound_keys}
    ising_bounds = {k: np.zeros(n_d, dtype=np.float64) for k in bound_keys}
    for i, d in enumerate(DISTANCES):
        sites = (0, 1 + d)
        _, Gb_ab = ng.gaussian.metaplectic.restrict_boson_covariance(zero_r, Gb_ring, sites)
        Gm_ab = ng.gaussian.metaplectic.restrict_majorana_covariance(Gm_ring, sites)
        bb = pur.eop_analytical_bounds_boson(Gb_ab, 1, 1)
        bf = pur.eop_analytical_bounds_fermion(Gm_ab, 1, 1)
        for k in bound_keys:
            kg_bounds[k][i] = float(bb[k])
            ising_bounds[k][i] = float(bf[k])

    out = {
        "kg_vals": kg_vals,
        "kg_res": kg_res,
        "ising_vals": ising_vals,
        "ising_res": ising_res,
        "kg_extra_22_d10": np.asarray(kg_extra),
        "ising_extra_22_d10": np.asarray(ising_extra),
    }
    for k in bound_keys:
        out[f"kg_bound_{k}"] = kg_bounds[k]
        out[f"ising_bound_{k}"] = ising_bounds[k]
    return out


# ---------------------------------------------------------------------------
# Stage 3: Ancillary notebook EoP/CoP benchmarks, CoP(d) curves & convergence
# ---------------------------------------------------------------------------


def _historical_descent_trace(
    manifold: pur.SymplecticGroupManifold | pur.OrthogonalGroupManifold,
    obj_fn,
    M0: jax.Array,
    *,
    method: str = "windt_gd",
    max_steps: int = 120,
    tol: float = 1.0e-12,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Reproduce the two historical descent curves in panels (c) and (d).

    The quantity compared here is the sequence of iterates itself. These
    runs are independent of the minimizations for Tables V and VI.

    Compares the Windt et al. (2021) normalized-step Cayley gradient descent (Eq. 159,
    initial step $s = \|\mathrm{grad}\|/2$ with halving backtracking, matching `GOOptimize`)
    against Polak–Ribière+ Riemannian conjugate gradient (`rcg`) from the same starting point `M0`.
    """
    vg = jax.jit(jax.value_and_grad(obj_fn))
    obj_jit = jax.jit(obj_fn)
    M = M0
    val, euc_g = vg(M)
    G = manifold.riemannian_grad(M, euc_g)
    gn = float(jnp.sqrt(jnp.maximum(manifold.inner(M, G, G), 0.0)))
    vals = [float(val)]
    gnorms = [gn]

    if method == "windt_gd":
        for _ in range(max_steps):
            if gn <= tol:
                break
            K_unit = -G / max(gn, 1.0e-30)
            s = min(0.5 * gn, 1.0)
            accepted = False
            for _ in range(30):
                M_try = manifold.retract_step(M, K_unit, s)
                val_try = float(obj_jit(M_try))
                if np.isfinite(val_try) and val_try < vals[-1]:
                    M = M_try
                    accepted = True
                    break
                s *= 0.5
            if not accepted:
                break
            val, euc_g = vg(M)
            G = manifold.riemannian_grad(M, euc_g)
            gn = float(jnp.sqrt(jnp.maximum(manifold.inner(M, G, G), 0.0)))
            vals.append(float(val))
            gnorms.append(gn)
    elif method == "rcg":
        D = -G
        alpha = 1.0
        G_prev = G
        for step in range(max_steps):
            if gn <= tol:
                break
            if step > 0 and (step % 20) != 0:
                num = float(manifold.inner(M, G, G - G_prev))
                den = max(float(manifold.inner(M, G_prev, G_prev)), 1.0e-30)
                beta = max(0.0, num / den)
                D = -G + beta * D
                if float(manifold.inner(M, G, D)) >= 0.0:
                    D = -G
            else:
                D = -G
            g0 = float(manifold.inner(M, G, D))
            a = alpha
            accepted = False
            for _ in range(25):
                M_try = manifold.retract_step(M, D, a)
                val_try = float(obj_jit(M_try))
                if np.isfinite(val_try) and val_try <= vals[-1] + 1.0e-4 * a * g0:
                    M = M_try
                    accepted = True
                    break
                a *= 0.5
            if not accepted:
                break
            G_prev = G
            val, euc_g = vg(M)
            G = manifold.riemannian_grad(M, euc_g)
            gn = float(jnp.sqrt(jnp.maximum(manifold.inner(M, G, G), 0.0)))
            g1 = float(manifold.inner(M, G, D))
            dg = g1 - g0
            if dg > 1.0e-30:
                alpha = float(np.clip(a * (-g0 / dg), 0.25 * a, min(2.0 * a, 8.0)))
            else:
                alpha = min(1.5 * a, 8.0)
            vals.append(float(val))
            gnorms.append(gn)
    else:
        raise ValueError(f"Unknown method {method!r}; expected 'windt_gd' or 'rcg'.")

    return np.asarray(vals, dtype=np.float64), np.asarray(gnorms, dtype=np.float64)


def run_notebook_and_diagnostics() -> dict[str, np.ndarray]:
    # 1. Bosonic EoP: KG L=100, l=1, m=0.1, (1,3, d=5) -> (1,3)
    Gb_eop = gp.klein_gordon_interval_covariance(100, 1, 3, 5, mass=0.1, spacing=1.0)
    r_b_eop = pur.gaussian_eop_boson(Gb_eop, 1, 3, 1, 3, n_restarts=10, tol=1e-10, max_steps=500, seed=1)

    # 2. Bosonic CoP: KG L=100, l=1, m=0.1, (1,3, d=5), n_anc=4
    r_b_cop = pur.gaussian_cop_boson(Gb_eop, n_anc=4, n_restarts=8, tol=1e-10, max_steps=500, seed=2)

    # 3. Fermionic EoP: XY L=100, J=1.7, h=1, gamma=1, (1,3, d=1) -> (1,3)
    Gm_eop = gp.xy_interval_covariance(100, 1, 3, 1, J=1.7, h=1.0, gamma=1.0, sector="even")
    r_f_eop = pur.gaussian_eop_fermion(Gm_eop, 1, 3, 1, 3, n_restarts=10, tol=1e-10, max_steps=500, seed=3)

    # 4. Fermionic CoP: XY L=100, J=2.5, h=2, gamma=1, (1,3, d=5), n_anc=4
    Gm_cop = gp.xy_interval_covariance(100, 1, 3, 5, J=2.5, h=2.0, gamma=1.0, sector="even")
    r_f_cop = pur.gaussian_cop_fermion(Gm_cop, n_anc=4, n_restarts=8, tol=1e-10, max_steps=500, seed=4)

    # 5. Distance-dependent CoP(d) curves for KG (m=0.1) and XY (J=2.5, h=2) on (1+3)
    cop_dists = np.array([1, 5, 10, 20, 30, 50], dtype=np.int32)
    cop_kg = np.zeros(len(cop_dists), dtype=np.float64)
    cop_xy = np.zeros(len(cop_dists), dtype=np.float64)
    Gb_ring = gp.klein_gordon_ring_covariance(100, mass=0.1, spacing=1.0)
    Gm_ring_xy = gp.xy_ring_covariance(100, J=2.5, h=2.0, gamma=1.0, sector="even")
    zero_r = jnp.zeros((200,), dtype=jnp.float64)
    for idx_d, d in enumerate(cop_dists):
        sites = (0, 1 + int(d), 2 + int(d), 3 + int(d))
        _, Gb_sub = ng.gaussian.metaplectic.restrict_boson_covariance(zero_r, Gb_ring, sites)
        Gm_sub = ng.gaussian.metaplectic.restrict_majorana_covariance(Gm_ring_xy, sites)
        cop_kg[idx_d] = float(
            pur.gaussian_cop_boson(Gb_sub, n_anc=4, n_restarts=6, tol=1e-10, max_steps=400, seed=300 + idx_d).objective
        )
        cop_xy[idx_d] = float(
            pur.gaussian_cop_fermion(Gm_sub, n_anc=4, n_restarts=6, tol=1e-10, max_steps=400, seed=400 + idx_d).objective
        )

    # 6. Convergence traces: Windt Cayley GD vs RCG from identical starting points
    # (a) Bosonic EoP on KG (1,3, d=5)
    Gb_pure0, _, _ = pur.boson_canonical_purification(Gb_eop, n_anc=4)

    def obj_b_eop(M):
        # Modes (A, B, A', B') = (1, 3, 1, 3): A and A' are modes 0 and 4.
        G_f = pur.transform_ancilla(Gb_pure0, M, 4, 4)
        _, G_aa = ng.gaussian.metaplectic.restrict_boson_covariance(jnp.zeros(16), G_f, (0, 4))
        return pur.boson_gaussian_entropy(G_aa)

    M0_b = jnp.eye(8, dtype=jnp.float64)
    man_sp = pur.SymplecticGroupManifold()
    tr_b_gd_v, tr_b_gd_g = _historical_descent_trace(man_sp, obj_b_eop, M0_b, method="windt_gd", max_steps=180, tol=1e-11)
    tr_b_rcg_v, tr_b_rcg_g = _historical_descent_trace(man_sp, obj_b_eop, M0_b, method="rcg", max_steps=180, tol=1e-11)

    # (b) Fermionic CoP on XY (1,3, d=5)
    Gm_pure0, _, _ = pur.fermion_canonical_purification(Gm_cop, n_anc=4)
    zero8, eye8 = jnp.zeros((8, 8)), jnp.eye(8)
    Gm_R = jnp.block([[zero8, -eye8], [eye8, zero8]])  # product vacuum

    def obj_f_cop_sq(M):
        G_t = pur.transform_ancilla(Gm_pure0, M, 4, 4)
        return pur.fermion_gaussian_complexity_sq(G_t, Gm_R)

    man_o = pur.OrthogonalGroupManifold()
    K0_f = man_o.project_algebra(jax.random.normal(jax.random.PRNGKey(9), (2, 8, 8), dtype=jnp.float64)[1])
    M0_f = jax.scipy.linalg.expm(0.8 * K0_f / jnp.linalg.norm(K0_f))
    tr_f_gd_v, tr_f_gd_g = _historical_descent_trace(man_o, obj_f_cop_sq, M0_f, method="windt_gd", max_steps=150, tol=1e-11)
    tr_f_rcg_v, tr_f_rcg_g = _historical_descent_trace(man_o, obj_f_cop_sq, M0_f, method="rcg", max_steps=150, tol=1e-11)

    return {
        "nb_boson_eop": np.asarray(float(r_b_eop.objective)),
        "nb_boson_cop": np.asarray(float(r_b_cop.objective)),
        "nb_fermion_eop": np.asarray(float(r_f_eop.objective)),
        "nb_fermion_cop": np.asarray(float(r_f_cop.objective)),
        "nb_fermion_cop_div_sqrt2": np.asarray(float(r_f_cop.objective) / math.sqrt(2.0)),
        "cop_dists": cop_dists,
        "cop_kg": cop_kg,
        "cop_xy": cop_xy,
        "tr_b_gd_v": tr_b_gd_v,
        "tr_b_gd_g": tr_b_gd_g,
        "tr_b_rcg_v": tr_b_rcg_v,
        "tr_b_rcg_g": tr_b_rcg_g,
        "tr_f_gd_v": np.sqrt(np.maximum(tr_f_gd_v, 0.0)),
        "tr_f_gd_g": tr_f_gd_g,
        "tr_f_rcg_v": np.sqrt(np.maximum(tr_f_rcg_v, 0.0)),
        "tr_f_rcg_g": tr_f_rcg_g,
    }


# ---------------------------------------------------------------------------
# Save CSV tables + render published PDF snapshots + matched figures
# ---------------------------------------------------------------------------


def save_csvs(t5: dict[str, np.ndarray], t6: dict[str, np.ndarray], nb: dict[str, np.ndarray]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    write_rows(
        DATA_DIR / "table5_conjecture1.csv",
        (
            [
                d,
                f"{PUBLISHED_TABLE5_NG[d]:.8f}",
                f"{PUBLISHED_TABLE5_G[d]:.8f}",
                f"{t5['odd_gauss'][i]:.10f}",
                f"{t5['odd_ng_parity'][i]:.10f}",
                f"{t5['odd_ng_u4_pinched'][i]:.10f}",
                f"{t5['odd_ng_u4_qubit'][i]:.10f}",
                f"{t5['odd_mi_half'][i]:.10f}",
                f"{t5['even_gauss'][i]:.10f}",
                f"{t5['even_ng_parity'][i]:.10f}",
                f"{t5['even_ng_u4_pinched'][i]:.10f}",
                f"{t5['even_ng_u4_qubit'][i]:.10f}",
                f"{t5['even_mi_half'][i]:.10f}",
            ]
            for i, d in enumerate(DISTANCES)
        ),
        [
            "d",
            "pub_ng", "pub_g",
            "gx_odd_gauss", "gx_odd_ng_parity", "gx_odd_ng_u4_pinched", "gx_odd_ng_u4_qubit", "gx_odd_mi_half",
            "gx_even_gauss", "gx_even_ng_parity", "gx_even_ng_u4_pinched", "gx_even_ng_u4_qubit", "gx_even_mi_half",
        ],
    )

    write_rows(
        DATA_DIR / "table6_conjecture2.csv",
        (
            [
                model_name, d, n_A, n_B, n_Ap, n_Bp,
                f"{pub_v:.8f}", f"{gx_v:.10f}", f"{gx_v - pub_v:+.3e}", f"{float(res_mat[i, j]):.2e}",
            ]
            for model_name, pub_mat, gx_mat, res_mat in (
                ("klein_gordon", PUBLISHED_TABLE6_KG, t6["kg_vals"], t6["kg_res"]),
                ("critical_ising", PUBLISHED_TABLE6_ISING, t6["ising_vals"], t6["ising_res"]),
            )
            for i, d in enumerate(DISTANCES)
            for j, (n_A, n_B, n_Ap, n_Bp) in enumerate(TABLE6_PARTITIONS)
            for pub_v, gx_v in [(float(pub_mat[i, j]), float(gx_mat[i, j]))]
        ),
        ["model", "d", "n_A", "n_B", "n_Ap", "n_Bp", "published", "gaussianx", "diff", "residual"],
    )

    notebook = [
        ("Bosonic EoP (KG 1+3, d=5)", PUBLISHED_NOTEBOOK["boson_eop"], float(nb["nb_boson_eop"]), float(nb["nb_boson_eop"])),
        ("Bosonic CoP (KG 1+3, d=5)", PUBLISHED_NOTEBOOK["boson_cop"], float(nb["nb_boson_cop"]), float(nb["nb_boson_cop"])),
        ("Fermionic EoP (XY J=1.7,h=1, 1+3, d=1)", PUBLISHED_NOTEBOOK["fermion_eop"], float(nb["nb_fermion_eop"]), float(nb["nb_fermion_eop"])),
        ("Fermionic CoP (XY J=2.5,h=2, 1+3, d=5)", PUBLISHED_NOTEBOOK["fermion_cop_nb_erratum"], float(nb["nb_fermion_cop"]), float(nb["nb_fermion_cop_div_sqrt2"])),
    ]
    write_rows(
        DATA_DIR / "notebook_cop_eop.csv",
        (
            [label, f"{pub_v:.10f}", f"{gx_v:.10f}", f"{eq_v:.10f}", f"{eq_v - pub_v:+.3e}"]
            for label, pub_v, gx_v, eq_v in notebook
        ),
        ["benchmark", "published_notebook", "gaussianx_exact", "gaussianx_erratum_equiv", "diff"],
    )


def render_published_table_snapshots(pdf_path: Path | None) -> None:
    if pdf_path is None or not pdf_path.exists():
        print(f"[warn] Source PDF not found at {pdf_path}; skipping orig_2009_table*.webp crops.")
        return
    import tempfile
    from PIL import Image

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    def _crop_region(page_num_1based: int, rect_frac: tuple[float, float, float, float], out_name: str):
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / "page"
            subprocess.run(
                ["pdftoppm", "-png", "-r", "260", "-f", str(page_num_1based), "-l", str(page_num_1based), str(pdf_path), str(prefix)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            pngs = sorted(Path(tmp).glob("page-*.png"))
            if not pngs:
                raise RuntimeError(f"pdftoppm produced no output for page {page_num_1based}")
            img = Image.open(pngs[0]).convert("RGB")
            w, h = img.size
            box = (
                int(rect_frac[0] * w),
                int(rect_frac[1] * h),
                int(rect_frac[2] * w),
                int(rect_frac[3] * h),
            )
            img = img.crop(box)
            arr = np.asarray(img)
            nonwhite = np.any(arr < 248, axis=-1)
            ys, xs = np.where(nonwhite)
            if ys.size and xs.size:
                pad = 18
                y0 = max(0, int(ys.min()) - pad)
                y1 = min(arr.shape[0], int(ys.max()) + pad)
                x0 = max(0, int(xs.min()) - pad)
                x1 = min(arr.shape[1], int(xs.max()) + pad)
                img = img.crop((x0, y0, x1, y1))
            img.save(ASSETS_DIR / out_name, format="WEBP", quality=95, method=6)

    # Page 27: Table V + caption only (right column top; exclude col-1 edge & Sec. VI.B below)
    _crop_region(27, (0.520, 0.055, 0.955, 0.278), "orig_2009_table5.webp")
    # Page 28: Table VI + caption only (full width top; exclude body text below caption)
    _crop_region(28, (0.045, 0.055, 0.955, 0.372), "orig_2009_table6.webp")


def render_figures(t5: dict[str, np.ndarray], t6: dict[str, np.ndarray], nb: dict[str, np.ndarray]) -> None:
    import matplotlib.pyplot as plt

    C = ng.plotting
    ds = np.asarray(DISTANCES, dtype=np.float64)

    # ------------------------------------------------------------------
    # Figure 1: Table V (Conjecture 1 — Published XYoddcmRes vs Exact Critical Ising)
    # ------------------------------------------------------------------
    with ng.plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.45), sharey=True)

        ax = axes[0]
        pub_ng = np.array([PUBLISHED_TABLE5_NG[d] for d in DISTANCES])
        ax.semilogy(ds, t5["odd_gauss"], "-", color=C.BLUE, lw=1.6, label=r"Gaussian $\mathrm{O}(4)$ (gaussianx)")
        ax.semilogy(ds, t5["odd_ng_parity"], "o", color=C.TEAL, ms=5.5, mfc="none", mew=1.25,
                    label=r"Non-Gaussian $\mathrm{U}(2)\oplus\mathrm{U}(2)$ (exact Fock)")
        ax.semilogy(ds, t5["odd_ng_u4_qubit"], "+", color=C.INK, ms=6.2, mew=1.15,
                    label=r"Non-Gaussian full $\mathrm{U}(4)$ (qubit trace)")
        ax.semilogy(ds, pub_ng, "s", color=C.RUST, ms=4.2, alpha=0.88, label="Published Table V (Non-Gaussian)")
        ax.semilogy(ds, t5["odd_mi_half"], "--", color=C.GRAY, lw=1.15, label=r"Lower bound $\frac{1}{2} I(A:B)$")
        ax.set_title("(a) Table V state (XYoddcmRes erratum)")
        ax.set_xlabel(r"Interval separation $d$ ($N = 100$ ring)")
        ax.set_ylabel(r"Entanglement of Purification $E_P$ (nats)")
        ax.set_xticks(DISTANCES)
        ax.set_ylim(4e-8, 3.5e-2)
        ax.legend(loc="upper center", fontsize=6.9, bbox_to_anchor=(0.50, 0.99))

        ax = axes[1]
        pub_t6_11 = PUBLISHED_TABLE6_ISING[:, 0]
        ax.semilogy(ds, t5["even_gauss"], "-", color=C.BLUE, lw=1.6, label=r"Gaussian $\mathrm{O}(4)$ (gaussianx)")
        ax.semilogy(ds, t5["even_ng_parity"], "o", color=C.TEAL, ms=5.5, mfc="none", mew=1.25,
                    label=r"Non-Gaussian $\mathrm{U}(2)\oplus\mathrm{U}(2)$ (exact Fock)")
        ax.semilogy(ds, t5["even_ng_u4_qubit"], "+", color=C.INK, ms=6.2, mew=1.15,
                    label=r"Non-Gaussian full $\mathrm{U}(4)$ (qubit trace)")
        ax.semilogy(ds, pub_t6_11, "D", color=C.GOLD, ms=4.3, label=r"Published Table VI ($1+1$; $1+1$)")
        ax.semilogy(ds, t5["even_mi_half"], "--", color=C.GRAY, lw=1.15, label=r"Lower bound $\frac{1}{2} I(A:B)$")
        ax.set_title("(b) Exact critical Ising GS (XYcmRes, even parity)")
        ax.set_xlabel(r"Interval separation $d$ ($N = 100$ ring)")
        ax.set_xticks(DISTANCES)
        ax.legend(loc="lower center", fontsize=6.9, bbox_to_anchor=(0.50, 0.02))

        ng.plotting.savefig(fig, HERE / "repro_2009_table5_conjecture1.pdf", webp=ASSETS_DIR / "repro_2009_table5_conjecture1.webp")
        plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Table VI (Conjecture 2 — All 90 entries across KG & Ising)
    # ------------------------------------------------------------------
    with ng.plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.1), sharex=True)

        specs_left = [
            (1, r"$1+2 \to 1+2$ (opt.)", C.BLUE, "-"),
            (2, r"$1+2 \to 2+1$", C.BLUE, "--"),
            (3, r"$1+3 \to 1+3$ (opt.)", C.RUST, "-"),
            (4, r"$1+3 \to 2+2$", C.GOLD, "-."),
            (5, r"$1+3 \to 3+1$", C.RUST, ":"),
        ]
        specs_right = [
            (0, r"$1+1 \to 1+1$ (opt.)", C.TEAL, "-"),
            (7, r"$2+2 \to 2+2$ (opt.)", C.PLUM, "-"),
            (6, r"$2+2 \to 1+3$", C.PLUM, "--"),
            (8, r"$2+2 \to 3+1$", C.GRAY, ":"),
        ]

        rows = [
            ("Klein–Gordon ($m/\\delta = 0.1$)", PUBLISHED_TABLE6_KG, t6["kg_vals"], (6e-6, 0.45)),
            ("Critical Ising ($J = h = 1$)", PUBLISHED_TABLE6_ISING, t6["ising_vals"], (1.6e-4, 0.28)),
        ]
        for r_idx, (m_title, pub_mat, gx_mat, ylim) in enumerate(rows):
            for c_idx, (specs, sub_tag) in enumerate([(specs_left, "asymmetric $1+2, 1+3$"), (specs_right, "symmetric $1+1, 2+2$")]):
                ax = axes[r_idx, c_idx]
                for col_i, lbl, col, ls in specs:
                    ax.semilogy(ds, gx_mat[:, col_i], ls, color=col, lw=1.45, label=lbl)
                    ax.semilogy(ds, pub_mat[:, col_i], "o", color=col, ms=4.3, mfc="white", mew=1.0)
                panel_letter = "abcd"[2 * r_idx + c_idx]
                ax.set_title(f"({panel_letter}) {m_title} — {sub_tag}", fontsize=9.2)
                ax.set_ylim(*ylim)
                ax.set_xticks(DISTANCES)
                if c_idx == 0:
                    ax.set_ylabel(r"Gaussian EoP $E_P^G$ (nats)")
                if r_idx == 1:
                    ax.set_xlabel(r"Interval separation $d$ ($N = 100$ ring)")

                # Place each legend cleanly in open whitespace with zero curve crossings
                if r_idx == 0 and c_idx == 0:
                    ax.legend(loc="center", bbox_to_anchor=(0.50, 0.67), ncol=2, fontsize=6.6, columnspacing=0.9)
                elif r_idx == 0 and c_idx == 1:
                    ax.legend(loc="center", bbox_to_anchor=(0.50, 0.56), ncol=1, fontsize=6.9)
                elif r_idx == 1 and c_idx == 0:
                    ax.legend(loc="center", bbox_to_anchor=(0.50, 0.66), ncol=2, fontsize=6.6, columnspacing=0.9)
                else:
                    ax.legend(loc="center", bbox_to_anchor=(0.50, 0.58), ncol=1, fontsize=6.9)

        fig.text(
            0.5, -0.015,
            "Gaussian minima (curves) and published Table VI values (open circles, all 90 entries)",
            ha="center", va="top", fontsize=7.6, color=C.GRAY,
        )
        ng.plotting.savefig(fig, HERE / "repro_2009_table6_conjecture2.pdf", webp=ASSETS_DIR / "repro_2009_table6_conjecture2.webp")
        plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Ancillary CoP(d), Sec. VI.C bounds, and Cayley GD vs RCG convergence
    # ------------------------------------------------------------------
    with ng.plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.0))

        # (a) CoP(d) curves + notebook anchors
        ax = axes[0, 0]
        cd = nb["cop_dists"]
        ax.plot(cd, nb["cop_kg"], "-o", color=C.BLUE, ms=4.2, label=r"Klein–Gordon ($m=0.1$, $1+3$)")
        ax.plot(cd, nb["cop_xy"], "-s", color=C.RUST, ms=4.2, label=r"XY/Ising ($J=2.5, h=2$, Eq. 180)")
        ax.plot(cd, nb["cop_xy"] / math.sqrt(2.0), "--", color=C.GOLD, lw=1.25,
                label=r"XY/Ising Eq. (180) $/ \sqrt{2}$ (GOCoPFerm)")
        ax.plot(5, PUBLISHED_NOTEBOOK["boson_cop"], "D", color=C.INK, ms=5.6, mfc="none", mew=1.25,
                label="Notebook CoP anchor ($d=5$)")
        ax.plot(5, PUBLISHED_NOTEBOOK["fermion_cop_nb_erratum"], "D", color=C.INK, ms=5.6, mfc="none", mew=1.25)
        ax.set_title(r"(a) Gaussian Complexity of Purification $C_P(d)$")
        ax.set_xlabel(r"Interval separation $d$ ($N = 100$ ring)")
        ax.set_ylabel(r"Complexity $C_P$")
        ax.set_ylim(0.88, 1.58)
        ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.57), fontsize=6.9)

        # (b) Sec. VI.C Analytical sandwich bounds on (1+1) EoP
        ax = axes[0, 1]
        ax.semilogy(ds, t6["kg_bound_min_marginal_upper"], ":", color=C.GRAY, lw=1.15, label=r"Upper $\min(S_A, S_B)$")
        ax.semilogy(ds, t6["kg_bound_symmetric_upper"], "--", color=C.GOLD, lw=1.25, label=r"Eq. (192) $T_{AB}\oplus T_{AB}$ (KG)")
        ax.semilogy(ds, t6["kg_vals"][:, 0], "-o", color=C.BLUE, ms=4.0, label=r"Optimal $E_P^G$ (KG $1+1$)")
        ax.semilogy(ds, t6["kg_bound_mutual_info_half"], "-.", color=C.TEAL, lw=1.2, label=r"Lower $\frac{1}{2} I(A:B)$ (KG)")
        ax.semilogy(ds, t6["ising_vals"][:, 0], "-s", color=C.RUST, ms=3.8, label=r"Optimal $E_P^G$ (Ising $1+1$)")
        ax.semilogy(ds, t6["ising_bound_mutual_info_half"], ":", color=C.RUST, lw=1.15, label=r"Lower $\frac{1}{2} I(A:B)$ (Ising)")
        ax.set_title(r"(b) Analytical bounds vs. optimal EoP ($1+1$)")
        ax.set_xlabel(r"Interval separation $d$ ($N = 100$ ring)")
        ax.set_ylabel(r"Entropy / EoP (nats)")
        ax.set_xticks(DISTANCES)
        ax.set_ylim(5e-7, 2.2)
        ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.87), ncol=2, fontsize=6.4, columnspacing=0.8)

        # (c) Bosonic EoP convergence: Windt Cayley GD vs RCG
        ax = axes[1, 0]
        s_star_b = float(nb["nb_boson_eop"])
        err_b_gd = np.maximum(nb["tr_b_gd_v"] - s_star_b, 1e-15)
        err_b_rcg = np.maximum(nb["tr_b_rcg_v"] - s_star_b, 1e-15)
        ax.semilogy(np.arange(len(err_b_gd)), err_b_gd, "--", color=C.RUST, lw=1.35, label="Windt Cayley GD (Eq. 159)")
        ax.semilogy(np.arange(len(err_b_rcg)), err_b_rcg, "-", color=C.BLUE, lw=1.55, label="Polak-Ribiere+ CG")
        ax.axhline(1e-8, color=C.GRAY, ls=":", lw=0.95, label=r"Notebook Etol ($10^{-8}$)")
        ax.set_title(r"(c) Bosonic EoP convergence (KG $1+3$, $d=5$)")
        ax.set_xlabel("Iteration")
        ax.set_ylabel(r"Excess $S_{AA'} - E_P^*$ (nats)")
        ax.set_ylim(1e-15, 2.0)
        ax.legend(loc="center", bbox_to_anchor=(0.45, 0.42), fontsize=7.0)

        # (d) Fermionic CoP convergence: Windt Cayley GD vs RCG
        ax = axes[1, 1]
        c_star_f = float(nb["nb_fermion_cop"])
        err_f_gd = np.maximum(nb["tr_f_gd_v"] - c_star_f, 1e-15)
        err_f_rcg = np.maximum(nb["tr_f_rcg_v"] - c_star_f, 1e-15)
        ax.semilogy(np.arange(len(err_f_gd)), err_f_gd, "--", color=C.RUST, lw=1.35, label="Windt Cayley GD (Eq. 159)")
        ax.semilogy(np.arange(len(err_f_rcg)), err_f_rcg, "-", color=C.BLUE, lw=1.55, label="Polak-Ribiere+ CG")
        ax.set_title(r"(d) Fermionic CoP convergence (XY $1+3$, $d=5$)")
        ax.set_xlabel("Iteration")
        ax.set_ylabel(r"Excess $C_P - C_P^*$")
        ax.set_xlim(0, 50)
        ax.set_ylim(1e-15, 1.0)
        ax.legend(loc="upper right", fontsize=7.0)

        ng.plotting.savefig(fig, HERE / "repro_2009_cop_and_convergence.pdf", webp=ASSETS_DIR / "repro_2009_cop_and_convergence.webp")
        plt.close(fig)


def print_summary(t5: dict[str, np.ndarray], t6: dict[str, np.ndarray], nb: dict[str, np.ndarray], timings: dict) -> None:
    print("\n================ TABLE V (Conjecture 1) ================")
    for i, d in enumerate(DISTANCES):
        print(
            f"d={d:2d} | pub_NG={PUBLISHED_TABLE5_NG[d]:.8f} pub_G={PUBLISHED_TABLE5_G[d]:.8f} | "
            f"gx_odd_G={t5['odd_gauss'][i]:.8f} gx_odd_par={t5['odd_ng_parity'][i]:.8f} "
            f"gx_odd_u4q={t5['odd_ng_u4_qubit'][i]:.8f} | "
            f"gx_even_G={t5['even_gauss'][i]:.8f} gx_even_par={t5['even_ng_parity'][i]:.8f}"
        )
    max_t5_g = max(abs(t5["odd_gauss"][i] - PUBLISHED_TABLE5_G[d]) for i, d in enumerate(DISTANCES))
    max_t5_c1_odd = float(np.max(np.abs(t5["odd_ng_parity"] - t5["odd_gauss"])))
    max_t5_c1_even = float(np.max(np.abs(t5["even_ng_parity"] - t5["even_gauss"])))
    print(f"Max |gx_odd_G - pub_G(TabV)| = {max_t5_g:.3e}")
    print(f"Max |NG_parity - G| (odd/TabV) = {max_t5_c1_odd:.3e}, (even/TabVI) = {max_t5_c1_even:.3e}")

    print("\n================ TABLE VI (Conjecture 2, 90 entries) ================")
    diff_kg = t6["kg_vals"] - PUBLISHED_TABLE6_KG
    diff_ising = t6["ising_vals"] - PUBLISHED_TABLE6_ISING
    print(f"Klein-Gordon (45 entries): max|diff|={np.max(np.abs(diff_kg)):.3e}, min(gx-pub)={np.min(diff_kg):+.3e}, max(gx-pub)={np.max(diff_kg):+.3e}")
    print(f"Critical Ising (45 entries): max|diff|={np.max(np.abs(diff_ising)):.3e}, min(gx-pub)={np.min(diff_ising):+.3e}, max(gx-pub)={np.max(diff_ising):+.3e}")
    for r_i, d in enumerate(DISTANCES):
        print(f"  KG d={d:2d} max|diff|={np.max(np.abs(diff_kg[r_i])):.2e} | Ising d={d:2d} max|diff|={np.max(np.abs(diff_ising[r_i])):.2e}")
    print(
        f"Extra-ancilla test d=10 (1+1 -> 2+2 vs 1+1 -> 1+1): "
        f"KG diff={float(t6['kg_extra_22_d10']) - t6['kg_vals'][0, 0]:+.3e}, "
        f"Ising diff={float(t6['ising_extra_22_d10']) - t6['ising_vals'][0, 0]:+.3e}"
    )

    print("\n================ ANCILLARY NOTEBOOK BENCHMARKS ================")
    print(f"Bosonic EoP (KG 1+3, d=5):    gx={float(nb['nb_boson_eop']):.10f} vs pub={PUBLISHED_NOTEBOOK['boson_eop']:.10f} (diff={float(nb['nb_boson_eop'])-PUBLISHED_NOTEBOOK['boson_eop']:+.2e})")
    print(f"Bosonic CoP (KG 1+3, d=5):    gx={float(nb['nb_boson_cop']):.10f} vs pub={PUBLISHED_NOTEBOOK['boson_cop']:.10f} (diff={float(nb['nb_boson_cop'])-PUBLISHED_NOTEBOOK['boson_cop']:+.2e})")
    print(f"Fermionic EoP (XY 1+3, d=1):  gx={float(nb['nb_fermion_eop']):.10f} vs pub={PUBLISHED_NOTEBOOK['fermion_eop']:.10f} (diff={float(nb['nb_fermion_eop'])-PUBLISHED_NOTEBOOK['fermion_eop']:+.2e})")
    print(f"Fermionic CoP (XY 1+3, d=5):  gx_exact={float(nb['nb_fermion_cop']):.10f}, gx/sqrt(2)={float(nb['nb_fermion_cop_div_sqrt2']):.10f} vs pub={PUBLISHED_NOTEBOOK['fermion_cop_nb_erratum']:.10f} (diff={float(nb['nb_fermion_cop_div_sqrt2'])-PUBLISHED_NOTEBOOK['fermion_cop_nb_erratum']:+.2e})")
    print("\n================ TIMINGS ================")
    print(json.dumps(timings, indent=2))


def cache_dims(packed: dict[str, np.ndarray]) -> dict[str, tuple[str, ...]]:
    """Dimension names of the cached arrays; scalars are left out.

    "distance" runs over DISTANCES and "partition" over TABLE6_PARTITIONS. Each optimizer
    trace has its own length, shared by its values ("_v") and gradient norms ("_g").
    """
    dims: dict[str, tuple[str, ...]] = {}
    for name, value in packed.items():
        if name.startswith("nb_tr_"):
            dims[name] = (f"{name[:-2]}_step",)
        elif name.startswith("nb_cop_"):
            dims[name] = ("nb_cop_dists",)
        elif np.ndim(value) == 2:
            dims[name] = ("distance", "partition")
        elif np.ndim(value) == 1:
            dims[name] = ("distance",)
    return dims


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce arXiv:2009.11884 (Windt et al., 2021)")
    parser.add_argument("--plot-only", action="store_true", help="Load cached .nc data and regenerate figures only.")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF, help="Path to 2009.11884.pdf for cropping published tables.")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DATA_DIR / "results_2009_11884.nc"
    timing_path = DATA_DIR / "timings.json"

    if args.plot_only and cache_path.exists():
        raw = read_arrays(cache_path, as_dict=True)
        t5 = {k[3:]: v for k, v in raw.items() if k.startswith("t5_")}
        t6 = {k[3:]: v for k, v in raw.items() if k.startswith("t6_")}
        nb = {k[3:]: v for k, v in raw.items() if k.startswith("nb_")}
        timings = json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.exists() else {}
    else:
        with jax.enable_x64():
            t_start = time.perf_counter()

            t0 = time.perf_counter()
            t5 = run_table5()
            dt_t5 = time.perf_counter() - t0

            t0 = time.perf_counter()
            t6 = run_table6()
            dt_t6 = time.perf_counter() - t0

            t0 = time.perf_counter()
            nb = run_notebook_and_diagnostics()
            dt_nb = time.perf_counter() - t0

            dt_compute = time.perf_counter() - t_start

        packed = {}
        for k, v in t5.items():
            packed[f"t5_{k}"] = v
        for k, v in t6.items():
            packed[f"t6_{k}"] = v
        for k, v in nb.items():
            packed[f"nb_{k}"] = v
        write_arrays(cache_path, packed, cache_dims(packed))
        save_csvs(t5, t6, nb)

        t0 = time.perf_counter()
        render_published_table_snapshots(args.pdf)
        render_figures(t5, t6, nb)
        dt_plot = time.perf_counter() - t0

        timings = {
            "hardware": _hardware_label(),
            "backend": jax.default_backend(),
            "table5_conjecture1_s": round(dt_t5, 2),
            "table6_conjecture2_s": round(dt_t6, 2),
            "notebook_cop_and_traces_s": round(dt_nb, 2),
            "compute_total_s": round(dt_compute, 2),
            "plotting_and_crops_s": round(dt_plot, 2),
            "wall_total_s": round(dt_compute + dt_plot, 2),
        }
        timing_path.write_text(json.dumps(timings, indent=2) + "\n", encoding="utf-8")
        print_summary(t5, t6, nb, timings)
        return

    render_published_table_snapshots(args.pdf)
    render_figures(t5, t6, nb)
    print_summary(t5, t6, nb, timings)


if __name__ == "__main__":
    main()
