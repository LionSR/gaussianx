r"""1-to-1 Reproduction of Boutin & Bauer (arXiv:2105.01088, PRR 3, 033188, 2021).

Reproduces ALL 7 numerical figures of:
    S. Boutin and B. Bauer, *Quantum impurity models using superpositions of
    fermionic Gaussian states: Practical methods and applications*,
    Phys. Rev. Research **3**, 033188 (2021), arXiv:2105.01088.

Uses ``gaussianx`` APIs throughout:
- ``gaussianx.minimizers.minimize_gaussian_sum(..., strategy="boutin_bauer")``
- ``gaussianx.operator.Hubbard``, ``fermion_quadratic_word``, ``fermion_spin_exchange_word``
- ``gaussianx.operator.contraction.energy_variance``, ``spin_spin_correlations``
- ``gaussianx.observable.entanglement.gaussian_sum_renyi2_entropy``
- ``gaussianx.vqs.GaussianSum``, ``SpinSlater``
- ``gaussianx.plotting.style``, ``savepdf``

Plus a lightweight, ED-verified (<1e-14) unfolded 2-site DMRG reference solver
for Figs. 2(a) and 3(a--c) so every published DMRG vs. SGS comparison is reproduced
with genuine MPS data on the exact same SIAM Hamiltonian.

Figures reproduced (7 / 7 numerical figures; 0 schematics; 0 tables):
- Fig. 1 (``fig1_2105_convergence.pdf``): SIAM variance delta_H^2 vs rank R for 6
  iteration budgets n, and linear extrapolation E_0(delta_H^2) -> E* +/- sigma_{E*}.
- Fig. 2 (``fig2_2105_benchmark.pdf``): E_0 - E* for (a) DMRG vs bond dimension m
  and (b) SGS vs rank R, with horizontal dashed benchmark line at best DMRG energy.
- Fig. 3 (``fig3_2105_spinspin.pdf``): SIAM spin-spin correlations |C^o(r)|, |C^e(r)|,
  and integrated screening cloud Sigma(j) comparing SGS (R=1,4,8,16) vs DMRG.
- Fig. 4 (``fig4_2105_k1_collapse.pdf``): SIAM screening cloud -C^o(r) with Wilson tail,
  scaling collapse -C^o(r) xi_K vs r/xi_K with power-law crossover fits, and
  sqrt(U Gamma) xi_K vs U/Gamma comparing xi_K, xi_0.1, and xi_{K,S}.
- Fig. 5 (``fig5_2105_entropy.pdf``): SIAM Rényi-2 entropy S_2(l) with/without impurity
  and Sørensen uniform parts, S_imp(l)/ln(2), and near-impurity scaling collapse.
- Fig. 6 (``fig6_2105_2ck_ku.pdf``): Symmetric 2CK uniform spin-spin correlation K_U(r)
  on symlog axis across g in [0.15, 1.5], showing sign reversal at g* ~ 0.7.
- Fig. 7 (``fig7_2105_2ck_xi.pdf``): Symmetric 2CK staggered correlation scaling collapse
  xi_2CK K_{2k_F}(r) vs r/xi_2CK and exponential scaling xi_2CK(g) vs 1/g.

Usage::

    OMP_NUM_THREADS=2 PYTHONPATH=src .venv/bin/python \\
        benchmarks/lcgs_impurity/reproduce_2105_01088.py

    # Re-plot all 7 PDFs & WebP assets from cached data_2105/:
    OMP_NUM_THREADS=2 PYTHONPATH=src .venv/bin/python \\
        benchmarks/lcgs_impurity/reproduce_2105_01088.py --plot-only

    # Full published cluster bath sizes (L=500, 1000+20, 400; 2CK 2L=400, R=25):
    PYTHONPATH=src .venv/bin/python \\
        benchmarks/lcgs_impurity/reproduce_2105_01088.py --cluster
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import scipy.optimize as spopt
import scipy.sparse.linalg as spla

import gaussianx as ng
from gaussianx.minimizers import minimize_gaussian_sum
from gaussianx.observable.entanglement import gaussian_sum_renyi2_entropy
from gaussianx.operator import (
    Hubbard,
    contraction,
    fermion_quadratic_word,
    fermion_spin_exchange_word,
)
from gaussianx.vqs import GaussianSum, SpinSlater


BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
DATA_DIR = BENCH_DIR / "data_2105"
ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "benchmarks" / "boutin_bauer_2021_impurity"


# ---------------------------------------------------------------------------
# Regime configuration (local CPU vs --cluster published sizes)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReproConfig:
    cluster: bool = False
    # Figs 1-3: SIAM U=t=1, U/Gamma=5
    siam_L: int = 40
    siam_R_max: int = 16
    siam_n_list: tuple[int, ...] = (10, 20, 35, 50, 75, 100)
    dmrg_bonds: tuple[int, ...] = (8, 12, 16, 20, 24, 28, 32)
    dmrg_plot_bonds: tuple[int, ...] = (16, 24, 32)
    dmrg_ref_bond: int = 64
    dmrg_sweeps: int = 3
    # Fig 4: SIAM + Wilson tail scaling collapse
    fig4_L_uni: int = 60
    fig4_L_wilson: int = 20
    fig4_lambda: float = 1.2
    fig4_R: int = 10
    fig4_ug_list: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0)
    fig4_steps: int = 120
    # Fig 5: SIAM Rényi-2 entropy
    fig5_L: int = 40
    fig5_R: int = 8
    fig5_ug_list: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0)
    fig5_full_ugs: tuple[float, ...] = (2.0, 4.0, 8.0, 12.0)
    fig5_collapse_lmin: int = 3
    fig5_collapse_lmax: int = 11
    fig5_steps: int = 110
    # Figs 6-7: Symmetric 2CK
    tck_L_ch: int = 16  # total sites = 2 * L_ch = 32
    tck_R: int = 14
    tck_g_list: tuple[float, ...] = (
        0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
        0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 1.00, 1.50,
    )
    tck_init_steps: int = 220
    tck_cont_steps: int = 140


def make_config(cluster: bool) -> ReproConfig:
    if not cluster:
        return ReproConfig(cluster=False)
    return ReproConfig(
        cluster=True,
        siam_L=500,
        siam_R_max=16,
        siam_n_list=(50, 75, 100, 150, 200, 250),
        dmrg_bonds=(600, 800, 1000, 1200, 1500, 2000, 2500, 3000),
        dmrg_plot_bonds=(1000, 2000, 3000),
        dmrg_ref_bond=3000,
        dmrg_sweeps=5,
        fig4_L_uni=1000,
        fig4_L_wilson=20,
        fig4_lambda=1.2,
        fig4_R=14,
        fig4_steps=200,
        fig5_L=400,
        fig5_R=8,
        fig5_collapse_lmin=3,
        fig5_collapse_lmax=25,
        fig5_steps=200,
        tck_L_ch=200,  # total 2L = 400 sites
        tck_R=25,
        tck_init_steps=350,
        tck_cont_steps=220,
    )


# ---------------------------------------------------------------------------
# Hamiltonian builders & GaussianSum state seeding / rank expansion
# ---------------------------------------------------------------------------


def build_siam_mats(
    L_uni: int,
    U: float,
    u_over_gamma: float,
    t: float = 1.0,
    L_wilson: int = 0,
    lam: float = 1.2,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Particle-hole symmetric SIAM (2105.01088 Eqs. 15-16), optional Wilson tail."""
    L_tot = L_uni + L_wilson
    gamma = U / u_over_gamma
    t_prime = math.sqrt(gamma * t)
    t_mat = np.zeros((L_tot, L_tot), dtype=np.float64)
    t_mat[0, 0] = -0.5 * U
    t_mat[0, 1] = t_mat[1, 0] = -t_prime
    for r in range(2, L_uni):
        t_mat[r - 1, r] = t_mat[r, r - 1] = -t
    for n in range(1, L_wilson + 1):
        r = L_uni - 1 + n
        tn = t * (lam ** (-n))
        t_mat[r - 1, r] = t_mat[r, r - 1] = -tn
    U_vec = np.zeros((L_tot,), dtype=np.float64)
    U_vec[0] = U
    return t_mat, U_vec, t_prime


def build_2ck_hopping(L_ch: int, t: float = 0.5) -> np.ndarray:
    """Symmetric 2CK closed-ring hopping on 2*L_ch sites (2105.01088 Eqs. 20-22)."""
    n_sites = 2 * L_ch
    t_mat = np.zeros((n_sites, n_sites), dtype=np.float64)
    for r in range(1, L_ch - 1):
        t_mat[r, r + 1] = t_mat[r + 1, r] = -t
        t_mat[L_ch + r - 1, L_ch + r] = t_mat[L_ch + r, L_ch + r - 1] = -t
    b_site = n_sites - 1
    t_mat[L_ch - 1, b_site] = t_mat[b_site, L_ch - 1] = -t
    t_mat[2 * L_ch - 2, b_site] = t_mat[b_site, 2 * L_ch - 2] = -t
    return t_mat


def _frob_orth_rotation(n: int, rng: np.random.Generator, scale: float) -> np.ndarray:
    """Exact SO(n) Cayley rotation Q with ||Q - I||_F ~ scale."""
    if n <= 1:
        return np.eye(n, dtype=np.float64)
    G = rng.normal(size=(n, n))
    A = G - G.T
    na = float(np.linalg.norm(A))
    if na > 0.0:
        A = (scale / na) * A
    return np.linalg.solve(np.eye(n) - 0.5 * A, np.eye(n) + 0.5 * A)


def siam_seed_rank1(t_mat: np.ndarray) -> GaussianSum:
    """Spin-broken UHF initial seed (rank 1) for particle-hole symmetric SIAM."""
    L = t_mat.shape[0]
    K = L // 2
    hd = t_mat.copy()
    hu = t_mat.copy()
    hd[0, 0] -= 0.45
    hu[0, 0] += 0.45
    Ud0 = np.linalg.eigh(hd)[1][:, :K]
    Uu0 = np.linalg.eigh(hu)[1][:, :K]
    return GaussianSum.from_branches(
        jnp.array([1.0], dtype=jnp.float64),
        [SpinSlater(down=jnp.asarray(Ud0), up=jnp.asarray(Uu0))],
    )


def siam_expand_by_one(
    prev: GaussianSum,
    rng: np.random.Generator,
    *,
    scale: float = 0.35,
    win: int = 16,
) -> GaussianSum:
    """Grow SIAM GaussianSum rank by 1 (Sec. III.C): spin-flip at R=1->2, localized SO(win) for R>=2."""
    m = prev.n_branches
    L = int(prev.branches.down.shape[-2])
    w = min(L, win)
    branches = [prev.branch(i) for i in range(m)]
    if m == 1:
        b0 = branches[0]
        nb = SpinSlater(down=b0.up, up=b0.down)
    else:
        coeffs_abs = np.abs(np.asarray(prev.coeffs))
        idx = int(np.argmax(coeffs_abs))
        parent = branches[idx]
        Qd = _frob_orth_rotation(w, rng, scale)
        Qu = _frob_orth_rotation(w, rng, scale)
        dn = np.asarray(parent.down).copy()
        up = np.asarray(parent.up).copy()
        dn[:w, :] = Qd @ dn[:w, :]
        up[:w, :] = Qu @ up[:w, :]
        nb = SpinSlater(down=jnp.asarray(dn), up=jnp.asarray(up))
    branches.append(nb)
    return GaussianSum.from_branches(jnp.ones((m + 1,), dtype=jnp.float64), branches)


def tck_seed_state(t_mat: np.ndarray, R: int, seed: int = 7) -> GaussianSum:
    """Spin-paired exact n_0 = 1 initial seed for symmetric 2CK on 2*L_ch sites."""
    n_sites = t_mat.shape[0]
    L_ch = n_sites // 2
    _, v_bath = np.linalg.eigh(t_mat[1:, 1:])
    Ud0 = np.zeros((n_sites, L_ch), dtype=np.float64)
    Ud0[0, 0] = 1.0
    Ud0[1:, 1:] = v_bath[:, : L_ch - 1]
    Uu0 = np.zeros((n_sites, L_ch), dtype=np.float64)
    Uu0[1:, :] = v_bath[:, :L_ch]
    rng = np.random.default_rng(seed)
    branches: list[SpinSlater] = []
    n_pairs = (R + 1) // 2
    for k in range(n_pairs):
        Ud, Uu = Ud0.copy(), Uu0.copy()
        if k > 0:
            Qd = _frob_orth_rotation(n_sites - 1, rng, 0.85)
            Qu = _frob_orth_rotation(n_sites - 1, rng, 0.85)
            Ud[1:, 1:] = Qd @ Ud0[1:, 1:]
            Uu[1:, :] = Qu @ Uu0[1:, :]
        branches.append(SpinSlater(down=jnp.asarray(Ud), up=jnp.asarray(Uu)))
        if len(branches) < R:
            branches.append(SpinSlater(down=jnp.asarray(Uu), up=jnp.asarray(Ud)))
    return GaussianSum.from_branches(jnp.ones((R,), dtype=jnp.float64), branches[:R])


# ---------------------------------------------------------------------------
# Compiled gaussianx solvers (compiled once per (L, R), reused across couplings/n)
# ---------------------------------------------------------------------------


_SIAM_SOLVER_CACHE: dict[tuple[int, int, bool, bool], Any] = {}


def get_siam_solver(L: int, R: int, *, with_var: bool = True, with_corr: bool = True):
    key = (int(L), int(R), bool(with_var), bool(with_corr))
    if key not in _SIAM_SOLVER_CACHE:
        chunk = 16 if R >= 16 else None

        @jax.jit
        def _solve(t_mat: jax.Array, U_vec: jax.Array, init_st: GaussianSum, max_steps: jax.Array):
            H = Hubbard(t_mat, U_vec)
            sol = minimize_gaussian_sum(
                H,
                init_st,
                strategy="boutin_bauer",
                max_steps=max_steps,
                tol=1.0e-10,
                lr=0.25,
                chunk_size=chunk,
            )
            var = (
                contraction.energy_variance(H, sol.x, chunk_size=chunk)
                if with_var
                else jnp.asarray(0.0, dtype=jnp.float64)
            )
            C_r = (
                contraction.spin_spin_correlations(sol.x, source_site=0, chunk_size=chunk)
                if with_corr
                else jnp.zeros((L,), dtype=jnp.float64)
            )
            return sol.x, sol.value, var, C_r, sol.steps

        _SIAM_SOLVER_CACHE[key] = _solve
    return _SIAM_SOLVER_CACHE[key]


_TCK_SOLVER_CACHE: dict[tuple[int, int], Any] = {}


def get_tck_solver(L_ch: int, R: int, t: float = 0.5):
    key = (int(L_ch), int(R))
    if key not in _TCK_SOLVER_CACHE:
        n_sites = 2 * L_ch
        t_j = jnp.asarray(build_2ck_hopping(L_ch, t=t))
        n0_op = fermion_quadratic_word(jnp.zeros((n_sites, n_sites)).at[0, 0].set(1.0))
        chunk = 16 if R >= 20 else None

        @jax.jit
        def _solve(J_val: jax.Array, init_st: GaussianSum, max_steps: jax.Array):
            J_m = (
                jnp.zeros((n_sites, n_sites), dtype=jnp.float64)
                .at[0, 1]
                .set(J_val)
                .at[1, 0]
                .set(J_val)
                .at[0, L_ch]
                .set(J_val)
                .at[L_ch, 0]
                .set(J_val)
            )
            H = fermion_quadratic_word(t_j) + fermion_spin_exchange_word(J_m)
            sol = minimize_gaussian_sum(
                H,
                init_st,
                strategy="boutin_bauer",
                max_steps=max_steps,
                tol=1.0e-9,
                lr=0.25,
                chunk_size=chunk,
            )
            C_r = contraction.spin_spin_correlations(sol.x, source_site=0, chunk_size=chunk)
            n0_v = sol.x.expect(n0_op)
            return sol.x, sol.value, C_r, n0_v, sol.steps

        _TCK_SOLVER_CACHE[key] = _solve
    return _TCK_SOLVER_CACHE[key]


# ---------------------------------------------------------------------------
# Pure-NumPy unfolded 2-site DMRG reference for SIAM (Figs. 2a and 3)
# Verified against L=6 exact diagonalization to < 1e-14 (energy & C(r)).
# ---------------------------------------------------------------------------


def _build_siam_unfolded_mpo(L: int, U: float, u_over_gamma: float, t: float = 1.0) -> list[np.ndarray]:
    """Unfolded spin-orbital chain [dn(L-1)..dn(0), up(0)..up(L-1)], d=2, D_MPO=5."""
    gamma = U / u_over_gamma
    tp = math.sqrt(gamma * t)
    N = 2 * L
    I2 = np.eye(2)
    n_op = np.array([[0.0, 0.0], [0.0, 1.0]])
    sp = np.array([[0.0, 0.0], [1.0, 0.0]])
    sm = np.array([[0.0, 1.0], [0.0, 0.0]])
    W_list = []
    for j in range(N):
        W = np.zeros((5, 5, 2, 2), dtype=np.float64)
        W[0, 0] = I2
        W[4, 4] = I2
        if j == L - 1 or j == L:
            W[0, 4] = -0.5 * U * n_op
        if j < L - 2 or (j >= L + 1 and j < N - 1):
            W[0, 1] = -t * sp
            W[0, 2] = -t * sm
        elif j == L - 2 or j == L:
            W[0, 1] = -tp * sp
            W[0, 2] = -tp * sm
        elif j == L - 1:
            W[0, 3] = U * n_op
        if j > 0 and j != L:
            W[1, 4] = sm
            W[2, 4] = sp
        elif j == L:
            W[3, 4] = n_op
        if j == 0:
            W = W[0:1, :, :, :]
        elif j == N - 1:
            W = W[:, 4:5, :, :]
        W_list.append(W)
    return W_list


def _dmrg_L_step(Lj: np.ndarray, Aj: np.ndarray, Wj: np.ndarray) -> np.ndarray:
    t1 = np.tensordot(Lj, Aj, axes=([2], [0]))
    t2 = np.tensordot(t1, Wj, axes=([1, 2], [0, 3]))
    return np.tensordot(Aj, t2, axes=([0, 1], [0, 3])).transpose(0, 2, 1)


def _dmrg_R_step(Rj: np.ndarray, Aj: np.ndarray, Wj: np.ndarray) -> np.ndarray:
    t1 = np.tensordot(Aj, Rj, axes=([2], [2]))
    t2 = np.tensordot(Wj, t1, axes=([1, 3], [3, 1]))
    return np.tensordot(Aj, t2, axes=([1, 2], [1, 3])).transpose(0, 1, 2)


def _dmrg_sweep(
    mps: list[np.ndarray],
    W: list[np.ndarray],
    max_bond: int,
    n_sweeps: int = 3,
    eig_tol: float = 1.0e-9,
) -> tuple[float, list[np.ndarray]]:
    N = len(mps)
    for j in range(N - 1, 0, -1):
        cl, d, cr = mps[j].shape
        U_m, S_m, Vt = np.linalg.svd(mps[j].reshape(cl, d * cr), full_matrices=False)
        mps[j] = Vt.reshape(-1, d, cr)
        mps[j - 1] = np.tensordot(mps[j - 1], U_m * S_m, axes=([2], [0]))
    mps[0] = mps[0] / np.linalg.norm(mps[0])

    R_env: list[np.ndarray] = [np.empty(0)] * N
    R_env[N - 1] = np.ones((1, 1, 1), dtype=np.float64)
    for j in range(N - 1, 0, -1):
        R_env[j - 1] = _dmrg_R_step(R_env[j], mps[j], W[j])
    L_env: list[np.ndarray] = [np.empty(0)] * N
    L_env[0] = np.ones((1, 1, 1), dtype=np.float64)

    def _step(j: int, direction: str) -> float:
        Lj, Rj = L_env[j], R_env[j + 1]
        W1, W2 = W[j], W[j + 1]
        cl, d1, _ = mps[j].shape
        _, d2, cr = mps[j + 1].shape
        theta0 = np.tensordot(mps[j], mps[j + 1], axes=([2], [0]))

        def matvec(v: np.ndarray) -> np.ndarray:
            th = v.reshape(cl, d1, d2, cr)
            t1 = np.tensordot(Lj, th, axes=([2], [0]))
            t2 = np.tensordot(t1, W1, axes=([1, 2], [0, 3]))
            t3 = np.tensordot(t2, W2, axes=([3, 1], [0, 3]))
            return np.tensordot(t3, Rj, axes=([3, 1], [1, 2])).ravel()

        dim = cl * d1 * d2 * cr
        if dim <= 24:
            H_loc = np.column_stack([matvec(np.eye(dim)[k]) for k in range(dim)])
            evals, evecs = np.linalg.eigh(0.5 * (H_loc + H_loc.T))
            E_loc, v_opt = float(evals[0]), evecs[:, 0]
        else:
            op = spla.LinearOperator((dim, dim), matvec=matvec, dtype=np.float64)
            evals, evecs = spla.eigsh(op, k=1, which="SA", v0=theta0.ravel(), tol=eig_tol, maxiter=30)
            E_loc, v_opt = float(evals[0]), evecs[:, 0]

        U_m, S_m, Vt = np.linalg.svd(v_opt.reshape(cl * d1, d2 * cr), full_matrices=False)
        k_keep = max(1, min(max_bond, int(np.sum(S_m > 1.0e-14))))
        U_m, S_m, Vt = U_m[:, :k_keep], S_m[:k_keep], Vt[:k_keep, :]
        S_m = S_m / np.linalg.norm(S_m)
        if direction == "R":
            mps[j] = U_m.reshape(cl, d1, k_keep)
            mps[j + 1] = (S_m[:, None] * Vt).reshape(k_keep, d2, cr)
            L_env[j + 1] = _dmrg_L_step(L_env[j], mps[j], W[j])
        else:
            mps[j] = (U_m * S_m[None, :]).reshape(cl, d1, k_keep)
            mps[j + 1] = Vt.reshape(k_keep, d2, cr)
            R_env[j] = _dmrg_R_step(R_env[j + 1], mps[j + 1], W[j + 1])
        return E_loc

    E_last = 0.0
    for _ in range(n_sweeps):
        for j in range(N - 1):
            E_last = _step(j, "R")
        for j in range(N - 2, -1, -1):
            E_last = _step(j, "L")
    return E_last, mps


def _mps_siam_correlations(mps: list[np.ndarray], L: int) -> np.ndarray:
    """Exact <S_0 . S_r> for r = 0..L-1 from unfolded SIAM MPS."""
    N = 2 * L
    I2 = np.eye(2)
    n_op = np.array([[0.0, 0.0], [0.0, 1.0]])
    Z_op = np.array([[1.0, 0.0], [0.0, -1.0]])
    cd = np.array([[0.0, 0.0], [1.0, 0.0]])
    c = np.array([[0.0, 1.0], [0.0, 0.0]])

    def step_L(M, A, op):
        t1 = np.tensordot(M, A, axes=([1], [0]))
        t2 = np.tensordot(t1, op, axes=([1], [1]))
        return np.tensordot(A, t2, axes=([0, 1], [0, 2]))

    def step_R(M, A, op):
        t1 = np.tensordot(A, M, axes=([2], [1]))
        t2 = np.tensordot(op, t1, axes=([1], [1]))
        return np.tensordot(A, t2, axes=([1, 2], [0, 2]))

    L_id = [np.ones((1, 1))]
    for j in range(N):
        L_id.append(step_L(L_id[-1], mps[j], I2))
    R_id: list[np.ndarray] = [np.empty(0)] * (N + 1)
    R_id[N] = np.ones((1, 1))
    for j in range(N - 1, -1, -1):
        R_id[j] = step_R(R_id[j + 1], mps[j], I2)
    norm2 = float(L_id[N][0, 0])

    L_I = L_id[L]
    L_0n = step_L(L_id[L - 1], mps[L - 1], n_op)
    R_I = R_id[L]
    R_0n = step_R(R_id[L + 1], mps[L], n_op)

    n_dn0 = float(np.sum(L_0n * R_I)) / norm2
    n_up0 = float(np.sum(L_I * R_0n)) / norm2
    n_dn0_up0 = float(np.sum(L_0n * R_0n)) / norm2
    C = np.zeros(L, dtype=np.float64)
    C[0] = 0.75 * (n_dn0 + n_up0 - 2.0 * n_dn0_up0)

    for r in range(1, L):
        jd = L - 1 - r
        ju = L + r
        ml_n = step_L(L_id[jd], mps[jd], n_op)
        ml_h = step_L(L_id[jd], mps[jd], cd)
        for j in range(jd + 1, L - 1):
            ml_n = step_L(ml_n, mps[j], I2)
            ml_h = step_L(ml_h, mps[j], Z_op)
        ml_nI = step_L(ml_n, mps[L - 1], I2)
        ml_nn = step_L(ml_n, mps[L - 1], n_op)
        ml_hc = step_L(ml_h, mps[L - 1], c)

        mr_n = step_R(R_id[ju + 1], mps[ju], n_op)
        mr_h = step_R(R_id[ju + 1], mps[ju], c)
        for j in range(ju - 1, L, -1):
            mr_n = step_R(mr_n, mps[j], I2)
            mr_h = step_R(mr_h, mps[j], Z_op)
        mr_In = step_R(mr_n, mps[L], I2)
        mr_nn = step_R(mr_n, mps[L], n_op)
        mr_hc = step_R(mr_h, mps[L], cd)

        e_dd = float(np.sum(ml_nn * R_I)) / norm2
        e_du = float(np.sum(ml_nI * R_0n)) / norm2
        e_ud = float(np.sum(L_0n * mr_In)) / norm2
        e_uu = float(np.sum(L_I * mr_nn)) / norm2
        e_zz = 0.25 * (e_uu + e_dd - e_ud - e_du)
        e_pm = -float(np.sum(ml_hc * mr_hc)) / norm2
        C[r] = e_zz + e_pm
    return C


# ---------------------------------------------------------------------------
# Analysis helpers: Sørensen uniform/staggered separation & scaling collapse
# ---------------------------------------------------------------------------


def sorensen_uniform_staggered(
    x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Sørensen et al. (JSTAT 2007 P08003) local cubic opposite-parity interpolation.

    Separates y(x) = y_U(x) + (-1)^x y_A(x) on consecutive integer coordinates x.
    Uses 4-point cubic Lagrange interpolation (-1/16, 9/16, 9/16, -1/16) in the
    interior and local quadratic/linear interpolation near boundaries.
    """
    x_i = np.asarray(x, dtype=np.int64)
    y_f = np.asarray(y, dtype=np.float64)
    n = y_f.size
    y_opp = np.empty_like(y_f)
    for k in range(n):
        if 3 <= k <= n - 4:
            y_opp[k] = (
                -y_f[k - 3] + 9.0 * y_f[k - 1] + 9.0 * y_f[k + 1] - y_f[k + 3]
            ) / 16.0
        elif k == 0:
            y_opp[k] = 1.5 * y_f[1] - 0.5 * y_f[3] if n > 3 else y_f[1]
        elif k == n - 1:
            y_opp[k] = 1.5 * y_f[n - 2] - 0.5 * y_f[n - 4] if n > 3 else y_f[n - 2]
        elif k == 1:
            y_opp[k] = (
                (3.0 * y_f[0] + 6.0 * y_f[2] - y_f[4]) / 8.0
                if n > 4
                else 0.5 * (y_f[0] + y_f[2])
            )
        elif k == n - 2:
            y_opp[k] = (
                (3.0 * y_f[n - 1] + 6.0 * y_f[n - 3] - y_f[n - 5]) / 8.0
                if n > 4
                else 0.5 * (y_f[n - 1] + y_f[n - 3])
            )
        elif k == 2:
            y_opp[k] = (
                (3.0 * y_f[1] + 6.0 * y_f[3] - y_f[5]) / 8.0
                if n > 5
                else 0.5 * (y_f[1] + y_f[3])
            )
        else:  # k == n - 3
            y_opp[k] = (
                (3.0 * y_f[n - 2] + 6.0 * y_f[n - 4] - y_f[n - 6]) / 8.0
                if n > 5
                else 0.5 * (y_f[n - 2] + y_f[n - 4])
            )
    y_u = 0.5 * (y_f + y_opp)
    y_a = 0.5 * ((-1.0) ** x_i) * (y_f - y_opp)
    return y_u, y_a


def scaling_collapse_loglog(
    r_list: list[np.ndarray],
    y_list: list[np.ndarray],
    *,
    multiply_y_by_xi: bool = True,
    poly_deg: int = 4,
    anchor_idx: int = 0,
    anchor_xi: float = 1.0,
) -> tuple[np.ndarray, float]:
    """Boutin & Bauer footnote scaling collapse via polynomial residual minimization.

    Minimizes sum_k sum_r [Y_k(r) - P(ln(r/xi_k))]^2 where:
    - If multiply_y_by_xi=True: Y_k(r) = ln(xi_k * y_k(r)) (for C^o and K_{2k_F})
    - If multiply_y_by_xi=False: Y_k(r) = y_k(r) (for S_imp / ln 2)
    """
    K = len(r_list)
    log_r = [np.log(np.asarray(r, dtype=np.float64)) for r in r_list]
    if multiply_y_by_xi:
        y_base = [np.log(np.maximum(np.asarray(y, dtype=np.float64), 1.0e-30)) for y in y_list]
    else:
        y_base = [np.asarray(y, dtype=np.float64) for y in y_list]

    free_idx = [i for i in range(K) if i != anchor_idx]

    def _unpack(params: np.ndarray) -> np.ndarray:
        log_xi = np.zeros(K, dtype=np.float64)
        log_xi[anchor_idx] = math.log(anchor_xi)
        for p, idx in zip(params, free_idx, strict=True):
            log_xi[idx] = p
        return log_xi

    def _loss(params: np.ndarray) -> float:
        log_xi = _unpack(params)
        xs = np.concatenate([log_r[k] - log_xi[k] for k in range(K)])
        if multiply_y_by_xi:
            ys = np.concatenate([y_base[k] + log_xi[k] for k in range(K)])
        else:
            ys = np.concatenate([y_base[k] for k in range(K)])
        # Fit polynomial of degree poly_deg in shifted x for numerical stability
        x_mean = float(np.mean(xs))
        x_std = max(float(np.std(xs)), 1.0e-8)
        xn = (xs - x_mean) / x_std
        V = np.vander(xn, N=poly_deg + 1)
        coef, *_ = np.linalg.lstsq(V, ys, rcond=None)
        resid = ys - V @ coef
        return float(np.mean(resid * resid))

    # Sequential pairwise warm initialization for global basin reliability
    init_log_xi = np.zeros(K, dtype=np.float64)
    init_log_xi[anchor_idx] = math.log(anchor_xi)
    # Sweep outward from anchor_idx
    order = list(range(anchor_idx + 1, K)) + list(range(anchor_idx - 1, -1, -1))
    for k in order:
        nbr = k - 1 if k > anchor_idx else k + 1
        # Coarse 1D search aligning curve k to neighbor nbr
        grid = np.linspace(init_log_xi[nbr] - 1.5, init_log_xi[nbr] + 2.5, 41)
        best_l, best_s = float("inf"), init_log_xi[nbr]
        for s in grid:
            xs = np.concatenate([log_r[nbr] - init_log_xi[nbr], log_r[k] - s])
            if multiply_y_by_xi:
                ys = np.concatenate([y_base[nbr] + init_log_xi[nbr], y_base[k] + s])
            else:
                ys = np.concatenate([y_base[nbr], y_base[k]])
            xn = (xs - np.mean(xs)) / max(float(np.std(xs)), 1.0e-8)
            V = np.vander(xn, N=min(poly_deg, 3) + 1)
            c, *_ = np.linalg.lstsq(V, ys, rcond=None)
            err = float(np.mean((ys - V @ c) ** 2))
            if err < best_l:
                best_l, best_s = err, float(s)
        init_log_xi[k] = best_s

    p0 = np.array([init_log_xi[i] for i in free_idx], dtype=np.float64)
    res = spopt.minimize(_loss, p0, method="BFGS", options={"gtol": 1e-8, "maxiter": 600})
    res2 = spopt.minimize(_loss, res.x, method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-10, "maxiter": 4000})
    best_p = res2.x if res2.fun < res.fun else res.x
    log_xi = _unpack(best_p)
    return np.exp(log_xi), float(min(res.fun, res2.fun))


# ---------------------------------------------------------------------------
# Compute drivers for each figure group
# ---------------------------------------------------------------------------


def compute_figs123(cfg: ReproConfig, force: bool = False) -> dict[str, Any]:
    """Compute SIAM L=siam_L, U/Gamma=5 convergence (Fig. 1), DMRG (Fig. 2a), and C(r) (Fig. 3)."""
    cache_path = DATA_DIR / f"figs123_L{cfg.siam_L}.npz"
    if cache_path.exists() and not force:
        print(f"[Figs 1-3] Loading cached {cache_path}")
        return dict(np.load(cache_path, allow_pickle=True))

    L = cfg.siam_L
    R_max = cfg.siam_R_max
    n_list = cfg.siam_n_list
    t_mat, U_vec, t_prime = build_siam_mats(L, U=1.0, u_over_gamma=5.0, t=1.0)
    t_j, U_j = jnp.asarray(t_mat), jnp.asarray(U_vec)

    print(f"=== [Figs 1-3] SIAM L={L}, U=t=1, U/Gamma=5, R=1..{R_max}, n={n_list} ===")
    E_grid = np.zeros((len(n_list), R_max), dtype=np.float64)
    var_grid = np.zeros((len(n_list), R_max), dtype=np.float64)
    C_sgs_map: dict[int, np.ndarray] = {}
    sgs_plot_ranks = (1, 4, 8, R_max)

    # Exact spin-restricted paramagnetic RHF stationary point (matches 2105.01088 Figs. 1-3 R=1:
    # var = U^2/16 = 0.0625, C^e(r) == 0, Sigma(L-1) == 0).
    t_rhf = t_mat.copy()
    t_rhf[0, 0] = 0.0
    U_rhf = np.linalg.eigh(t_rhf)[1][:, : L // 2]
    st_rhf = GaussianSum.from_branches(
        jnp.array([1.0], dtype=jnp.float64),
        [SpinSlater(down=jnp.asarray(U_rhf), up=jnp.asarray(U_rhf))],
    )
    H_siam = Hubbard(t_j, U_j)
    E_rhf = float(st_rhf.expect(H_siam))
    var_rhf = float(contraction.energy_variance(H_siam, st_rhf))
    C_rhf = np.asarray(contraction.spin_spin_correlations(st_rhf, source_site=0), dtype=np.float64)
    print(f"  RHF R=1 (saddle): E={E_rhf:.8f}, var={var_rhf:.6f}, max|Ce|={np.max(np.abs(C_rhf[2::2])):.2e}")
    C_sgs_map[1] = C_rhf

    # Also solve lower-energy spin-broken UHF minimum (used to seed singlet-paired R=2 growth)
    t0 = time.perf_counter()
    st1_init = siam_seed_rank1(t_mat)
    solve1 = get_siam_solver(L, 1, with_var=True, with_corr=False)
    st1, E1, v1, _, _ = solve1(t_j, U_j, st1_init, jnp.asarray(200, dtype=jnp.int32))
    jax.block_until_ready(E1)
    E_uhf, var_uhf = float(E1), float(v1)
    print(f"  UHF R=1 (min):    E={E_uhf:.8f}, var={var_uhf:.3e} ({time.perf_counter()-t0:.1f}s)")

    for ni, n_it in enumerate(n_list):
        t_n0 = time.perf_counter()
        rng = np.random.default_rng(100 + 37 * ni)
        st_cur = st1
        # Store RHF at R=1 to match published Figs. 1-3 paramagnetic R=1 baseline
        E_grid[ni, 0] = E_rhf
        var_grid[ni, 0] = max(var_rhf, 1.0e-15)
        for R in range(2, R_max + 1):
            st_cur = siam_expand_by_one(st_cur, rng, scale=0.35, win=16)
            solver_R = get_siam_solver(L, R, with_var=True, with_corr=False)
            st_cur, E_R, v_R, _, _ = solver_R(
                t_j, U_j, st_cur, jnp.asarray(n_it, dtype=jnp.int32)
            )
            jax.block_until_ready(E_R)
            E_grid[ni, R - 1] = float(E_R)
            var_grid[ni, R - 1] = max(float(v_R), 1.0e-15)
            if (ni == len(n_list) - 1) and (R in sgs_plot_ranks):
                chunk = 16 if R >= 16 else None
                C_sgs_map[R] = np.asarray(
                    contraction.spin_spin_correlations(st_cur, source_site=0, chunk_size=chunk),
                    dtype=np.float64,
                )
        print(
            f"  n={n_it:3d}: R={R_max} E={E_grid[ni,-1]:.8f}, var={var_grid[ni,-1]:.2e} "
            f"({time.perf_counter()-t_n0:.1f}s)"
        )

    # Linear extrapolation E_0(delta_H^2) -> E* on points with smallest variance
    all_v = var_grid.ravel()
    all_e = E_grid.ravel()
    thresh = 4.0e-5
    mask = all_v < thresh
    if int(np.sum(mask)) < 8:
        order = np.argsort(all_v)
        mask = np.zeros_like(all_v, dtype=bool)
        mask[order[: max(12, len(order) // 4)]] = True
        thresh = float(np.max(all_v[mask]))
    vx, ey = all_v[mask], all_e[mask]
    # OLS linear fit: ey = E_star + slope * vx
    A_fit = np.column_stack([np.ones_like(vx), vx])
    coef, *_ = np.linalg.lstsq(A_fit, ey, rcond=None)
    E_star, slope_fit = float(coef[0]), float(coef[1])
    resid = ey - A_fit @ coef
    s2_res = float(np.sum(resid * resid)) / max(len(vx) - 2, 1)
    cov_fit = s2_res * np.linalg.inv(A_fit.T @ A_fit)
    sigma_E_star = float(np.sqrt(max(cov_fit[0, 0], 0.0)))
    print(f"  Extrapolated E* = {E_star:.8f} +/- {sigma_E_star:.2e} (n_pts={len(vx)}, thresh={thresh:.1e})")

    # Genuine unfolded 2-site DMRG benchmark on the exact same SIAM
    print(f"=== [Figs 2a & 3] Unfolded 2-site DMRG on SIAM L={L}, bonds={cfg.dmrg_bonds} ===")
    W_mpo = _build_siam_unfolded_mpo(L, U=1.0, u_over_gamma=5.0, t=1.0)
    rng_d = np.random.default_rng(123)
    mps = [
        rng_d.normal(size=(1 if j == 0 else 8, 2, 1 if j == 2 * L - 1 else 8))
        for j in range(2 * L)
    ]
    dmrg_E = np.zeros(len(cfg.dmrg_bonds), dtype=np.float64)
    dmrg_C_map: dict[int, np.ndarray] = {}
    for bi, m_bond in enumerate(cfg.dmrg_bonds):
        t_d = time.perf_counter()
        E_m, mps = _dmrg_sweep(mps, W_mpo, max_bond=m_bond, n_sweeps=cfg.dmrg_sweeps, eig_tol=1.0e-9)
        dmrg_E[bi] = E_m
        msg = f"  DMRG m={m_bond:3d}: E={E_m:.8f} ({time.perf_counter()-t_d:.1f}s)"
        if m_bond in cfg.dmrg_plot_bonds:
            C_m = _mps_siam_correlations(mps, L)
            dmrg_C_map[m_bond] = C_m
            sig_m = 1.0 + float(np.sum(C_m[1:])) / float(C_m[0])
            msg += f", Sig={sig_m:.2e}, min(Ce)={float(np.min(C_m[2::2])):+.2e}"
        print(msg)

    # High-m exact reference check (m=64 at L=40)
    if cfg.dmrg_ref_bond > max(cfg.dmrg_bonds):
        t_ref = time.perf_counter()
        E_dmrg_ref, mps_ref = _dmrg_sweep(
            mps, W_mpo, max_bond=cfg.dmrg_ref_bond, n_sweeps=cfg.dmrg_sweeps, eig_tol=1.0e-10
        )
        print(
            f"  DMRG ref m={cfg.dmrg_ref_bond}: E={E_dmrg_ref:.8f}, "
            f"|E* - E_ref|={abs(E_star - E_dmrg_ref):.2e} ({time.perf_counter()-t_ref:.1f}s)"
        )
    else:
        E_dmrg_ref = float(dmrg_E[-1])

    out: dict[str, Any] = {
        "L": np.asarray(L),
        "R_vals": np.arange(1, R_max + 1, dtype=np.int32),
        "n_list": np.asarray(n_list, dtype=np.int32),
        "E_grid": E_grid,
        "var_grid": var_grid,
        "E_rhf": np.asarray(E_rhf),
        "var_rhf": np.asarray(var_rhf),
        "E_uhf": np.asarray(E_uhf),
        "var_uhf": np.asarray(var_uhf),
        "E_star": np.asarray(E_star),
        "sigma_E_star": np.asarray(sigma_E_star),
        "slope_fit": np.asarray(slope_fit),
        "fit_thresh": np.asarray(thresh),
        "dmrg_bonds": np.asarray(cfg.dmrg_bonds, dtype=np.int32),
        "dmrg_E": dmrg_E,
        "E_dmrg_ref": np.asarray(E_dmrg_ref),
        "sgs_plot_ranks": np.asarray(sgs_plot_ranks, dtype=np.int32),
        "dmrg_plot_bonds": np.asarray(cfg.dmrg_plot_bonds, dtype=np.int32),
    }
    for r in sgs_plot_ranks:
        out[f"C_sgs_R{r}"] = C_sgs_map[r]
    for m in cfg.dmrg_plot_bonds:
        out[f"C_dmrg_m{m}"] = dmrg_C_map[m]

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **out)
    return out


def compute_fig4(cfg: ReproConfig, force: bool = False) -> dict[str, Any]:
    """Compute SIAM + Wilson tail spin-spin correlations across 1/Gamma = 1..10 (Fig. 4)."""
    cache_path = DATA_DIR / f"fig4_L{cfg.fig4_L_uni}_W{cfg.fig4_L_wilson}_R{cfg.fig4_R}.npz"
    if cache_path.exists() and not force:
        print(f"[Fig 4] Loading cached {cache_path}")
        return dict(np.load(cache_path, allow_pickle=True))

    L_uni, L_w, lam, R = cfg.fig4_L_uni, cfg.fig4_L_wilson, cfg.fig4_lambda, cfg.fig4_R
    L_tot = L_uni + L_w
    ug_list = cfg.fig4_ug_list
    print(f"=== [Fig 4] SIAM L={L_uni}+L_W={L_w} (lam={lam}), R={R}, U/Gamma={ug_list} ===")

    # Build clean R-branch state at U/Gamma = 5.0 via staged growth 1 -> 2 -> 4 -> ... -> R
    t0 = time.perf_counter()
    tm5, U_vec, _ = build_siam_mats(L_uni, 1.0, 5.0, t=1.0, L_wilson=L_w, lam=lam)
    U_j = jnp.asarray(U_vec)
    rng = np.random.default_rng(42)
    st = siam_seed_rank1(tm5)
    stages = [r for r in (1, 2, 4, 6, 8, 10, 12) if r < R] + [R]
    for r_st in stages:
        while st.n_branches < r_st:
            st = siam_expand_by_one(st, rng, scale=0.35, win=16)
        solver_r = get_siam_solver(L_tot, r_st, with_var=False, with_corr=False)
        n_st = 140 if r_st == R else 70
        st, E_st, _, _, _ = solver_r(jnp.asarray(tm5), U_j, st, jnp.asarray(n_st, dtype=jnp.int32))
        jax.block_until_ready(E_st)
    st_mid = st
    print(f"  Staged seed at U/G=5.0 R={R} done in {time.perf_counter()-t0:.1f}s (E={float(E_st):.6f})")

    solver_R = get_siam_solver(L_tot, R, with_var=False, with_corr=True)
    C_all = np.zeros((len(ug_list), L_tot), dtype=np.float64)
    E_all = np.zeros(len(ug_list), dtype=np.float64)
    Sig_end = np.zeros(len(ug_list), dtype=np.float64)
    xi_01 = np.zeros(len(ug_list), dtype=np.float64)

    # Sweep from anchor U/G=5 upward (5..10) and downward (4..1) using continuation
    idx_5 = ug_list.index(5.0)
    sweeps = [list(range(idx_5, len(ug_list))), list(range(idx_5 - 1, -1, -1))]
    for sweep in sweeps:
        st_cur = st_mid
        for k in sweep:
            ug = ug_list[k]
            tk = time.perf_counter()
            tm, _, _ = build_siam_mats(L_uni, 1.0, ug, t=1.0, L_wilson=L_w, lam=lam)
            st_cur, E_k, _, C_k, _ = solver_R(
                jnp.asarray(tm), U_j, st_cur, jnp.asarray(cfg.fig4_steps, dtype=jnp.int32)
            )
            jax.block_until_ready(E_k)
            C_np = np.asarray(C_k, dtype=np.float64)
            C_all[k] = C_np
            E_all[k] = float(E_k)
            Sig = 1.0 + np.cumsum(C_np[1:]) / C_np[0]
            Sig_end[k] = float(Sig[-1])
            # Linear interpolation for Sigma(xi_0.1) = 0.1 using uniform part of Sigma
            # (or direct first crossing of Sigma(r) <= 0.1, matching Eq. 19)
            r_grid = np.arange(1, L_tot, dtype=np.float64)
            below = np.where(Sig <= 0.1)[0]
            if len(below) > 0:
                ib = int(below[0])
                if ib == 0:
                    xi_01[k] = 1.0
                else:
                    s0, s1 = float(Sig[ib - 1]), float(Sig[ib])
                    frac = (s0 - 0.1) / max(s0 - s1, 1.0e-12)
                    xi_01[k] = float(r_grid[ib - 1] + np.clip(frac, 0.0, 1.0))
            else:
                xi_01[k] = float(L_tot - 1)
            print(
                f"  U/G={ug:4.1f}: E={E_all[k]:.6f}, -Co(1)={-C_np[1]:.4f}, "
                f"xi_0.1={xi_01[k]:.2f}, Sig_end={Sig_end[k]:.2e} ({time.perf_counter()-tk:.1f}s)"
            )

    # Scaling collapse of -C^o(r) on uniform sites r = 1, 3, ..., L_uni - 5
    # (trimming last 4 uniform sites adjacent to the Wilson-tail junction to avoid junction reflection)
    r_odd = np.arange(1, L_uni - 4, 2, dtype=np.int32)
    r_list = [r_odd.astype(np.float64) for _ in ug_list]
    y_list = [-C_all[k, r_odd] for k in range(len(ug_list))]
    xi_K_raw, loss_4 = scaling_collapse_loglog(
        r_list,
        y_list,
        multiply_y_by_xi=True,
        poly_deg=4,
        anchor_idx=idx_5,
        anchor_xi=float(xi_01[idx_5]),
    )
    print(f"  Fig. 4(b) C^o collapse MSE={loss_4:.3e}, xi_K={np.round(xi_K_raw, 2)}")

    out = {
        "L_uni": np.asarray(L_uni),
        "L_wilson": np.asarray(L_w),
        "lam": np.asarray(lam),
        "R": np.asarray(R),
        "ug_list": np.asarray(ug_list, dtype=np.float64),
        "E_all": E_all,
        "C_all": C_all,
        "Sig_end": Sig_end,
        "r_odd": r_odd,
        "xi_01": xi_01,
        "xi_K": xi_K_raw,
        "collapse_mse": np.asarray(loss_4),
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **out)
    return out


def compute_fig5(cfg: ReproConfig, force: bool = False) -> dict[str, Any]:
    """Compute SIAM Rényi-2 entanglement entropy S_2(l) and collapse (Fig. 5)."""
    cache_path = DATA_DIR / f"fig5_L{cfg.fig5_L}_R{cfg.fig5_R}.npz"
    if cache_path.exists() and not force:
        print(f"[Fig 5] Loading cached {cache_path}")
        return dict(np.load(cache_path, allow_pickle=True))

    L, R = cfg.fig5_L, cfg.fig5_R
    ug_list = cfg.fig5_ug_list
    full_ugs = set(cfg.fig5_full_ugs)
    print(f"=== [Fig 5] SIAM Rényi-2 Entropy L={L}, R={R}, U/Gamma={ug_list} ===")

    # Free bath open chain of L sites (half-filled)
    K = L // 2
    t_free = np.zeros((L, L), dtype=np.float64)
    for r in range(1, L):
        t_free[r - 1, r] = t_free[r, r - 1] = -1.0
    U_free = np.linalg.eigh(t_free)[1][:, :K]
    free_state = SpinSlater(down=jnp.asarray(U_free), up=jnp.asarray(U_free))
    l_all = np.arange(1, L, dtype=np.int32)
    S2_free = np.array(
        [float(gaussian_sum_renyi2_entropy(free_state, list(range(int(lv))))) for lv in l_all],
        dtype=np.float64,
    )
    S2_free_U, _ = sorensen_uniform_staggered(l_all, S2_free)

    # Compiled per-cut S2 evaluators for rank-R states (compile once per cut l!)
    s2_fn_cache: dict[int, Any] = {}

    def eval_s2(st: GaussianSum, lv: int) -> float:
        if lv not in s2_fn_cache:
            sites = tuple(range(lv))
            s2_fn_cache[lv] = jax.jit(lambda s, ss=sites: gaussian_sum_renyi2_entropy(s, ss))
        return float(s2_fn_cache[lv](st))

    # Build clean R-branch state at U/Gamma = 6.0 then sweep outward
    t0 = time.perf_counter()
    tm6, U_vec, _ = build_siam_mats(L, 1.0, 6.0, t=1.0)
    U_j = jnp.asarray(U_vec)
    rng = np.random.default_rng(77)
    st = siam_seed_rank1(tm6)
    stages = [r for r in (1, 2, 4, 6, 8) if r < R] + [R]
    for r_st in stages:
        while st.n_branches < r_st:
            st = siam_expand_by_one(st, rng, scale=0.35, win=16)
        solver_r = get_siam_solver(L, r_st, with_var=False, with_corr=False)
        st, E_st, _, _, _ = solver_r(
            jnp.asarray(tm6), U_j, st, jnp.asarray(120 if r_st == R else 70, dtype=jnp.int32)
        )
        jax.block_until_ready(E_st)
    st_mid = st
    print(f"  Staged seed at U/G=6.0 R={R} done in {time.perf_counter()-t0:.1f}s")

    solver_R = get_siam_solver(L, R, with_var=False, with_corr=False)
    # Need cuts up to collapse_lmax + 3 (for cubic interpolation) for all couplings,
    # and ALL cuts 1..L-1 for full_ugs (2, 4, 8, 12).
    l_short_max = min(L - 1, cfg.fig5_collapse_lmax + 4)
    S2_raw = np.full((len(ug_list), L - 1), np.nan, dtype=np.float64)
    S2_U = np.full((len(ug_list), L - 1), np.nan, dtype=np.float64)
    S_imp_over_ln2 = np.full((len(ug_list), L - 1), np.nan, dtype=np.float64)

    idx_6 = ug_list.index(6.0)
    sweeps = [list(range(idx_6, len(ug_list))), list(range(idx_6 - 1, -1, -1))]
    for sweep in sweeps:
        st_cur = st_mid
        for k in sweep:
            ug = ug_list[k]
            tk = time.perf_counter()
            tm, _, _ = build_siam_mats(L, 1.0, ug, t=1.0)
            st_cur, E_k, _, _, _ = solver_R(
                jnp.asarray(tm), U_j, st_cur, jnp.asarray(cfg.fig5_steps, dtype=jnp.int32)
            )
            jax.block_until_ready(E_k)
            t_opt = time.perf_counter() - tk
            l_max_k = L - 1 if ug in full_ugs else l_short_max
            s2_k = np.array([eval_s2(st_cur, lv) for lv in range(1, l_max_k + 1)], dtype=np.float64)
            S2_raw[k, :l_max_k] = s2_k
            su_k, _ = sorensen_uniform_staggered(np.arange(1, l_max_k + 1), s2_k)
            S2_U[k, :l_max_k] = su_k
            S_imp_over_ln2[k, :l_max_k] = (su_k - S2_free_U[:l_max_k]) / math.log(2.0)
            print(
                f"  U/G={ug:4.1f} (cuts={l_max_k:2d}): E={float(E_k):.6f}, "
                f"S_imp(l=3)/ln2={S_imp_over_ln2[k, 2]:.4f} "
                f"(opt={t_opt:.1f}s, s2={time.perf_counter()-tk-t_opt:.1f}s)"
            )

    # Scaling collapse of S_imp(l)/ln(2) on l in [lmin, lmax]
    l_col = np.arange(cfg.fig5_collapse_lmin, cfg.fig5_collapse_lmax + 1, dtype=np.int32)
    idx_col = l_col - 1  # 0-based index into S_imp_over_ln2
    idx_5 = ug_list.index(5.0)
    r_list_s = [l_col.astype(np.float64) for _ in ug_list]
    y_list_s = [S_imp_over_ln2[k, idx_col] for k in range(len(ug_list))]
    xi_KS_unit, loss_5 = scaling_collapse_loglog(
        r_list_s,
        y_list_s,
        multiply_y_by_xi=False,
        poly_deg=4,
        anchor_idx=idx_5,
        anchor_xi=1.0,
    )
    print(f"  Fig. 5(c) S_imp collapse MSE={loss_5:.3e}, xi_KS(unit@5)={np.round(xi_KS_unit, 3)}")

    out = {
        "L": np.asarray(L),
        "R": np.asarray(R),
        "ug_list": np.asarray(ug_list, dtype=np.float64),
        "full_ugs": np.asarray(sorted(full_ugs), dtype=np.float64),
        "l_all": l_all,
        "S2_free": S2_free,
        "S2_free_U": S2_free_U,
        "S2_raw": S2_raw,
        "S2_U": S2_U,
        "S_imp_over_ln2": S_imp_over_ln2,
        "l_col": l_col,
        "xi_KS_unit": xi_KS_unit,
        "collapse_mse": np.asarray(loss_5),
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **out)
    return out


def compute_figs67(cfg: ReproConfig, force: bool = False) -> dict[str, Any]:
    """Compute symmetric 2CK correlations across all 15 g values (Figs. 6 & 7)."""
    cache_path = DATA_DIR / f"figs67_2L{2 * cfg.tck_L_ch}_R{cfg.tck_R}.npz"
    if cache_path.exists() and not force:
        print(f"[Figs 6-7] Loading cached {cache_path}")
        return dict(np.load(cache_path, allow_pickle=True))

    L_ch, R = cfg.tck_L_ch, cfg.tck_R
    g_list = cfg.tck_g_list
    t_hop = 0.5
    tm = build_2ck_hopping(L_ch, t=t_hop)
    solver = get_tck_solver(L_ch, R, t=t_hop)
    print(f"=== [Figs 6-7] Symmetric 2CK 2L={2 * L_ch}, R={R}, g={g_list} ===")

    r_vals = np.arange(1, L_ch, dtype=np.int32)
    K_all = np.zeros((len(g_list), len(r_vals)), dtype=np.float64)
    K_U_all = np.zeros((len(g_list), len(r_vals)), dtype=np.float64)
    K_2kf_all = np.zeros((len(g_list), len(r_vals)), dtype=np.float64)
    E_all = np.zeros(len(g_list), dtype=np.float64)
    n0_all = np.zeros(len(g_list), dtype=np.float64)

    # Anchor at g = 0.50 (mid-coupling) and sweep downward (0.45..0.15) and upward (0.55..1.50)
    idx_mid = g_list.index(0.50)
    st_seed = tck_seed_state(tm, R, seed=7)
    t0 = time.perf_counter()
    st_mid, E_mid, C_mid, n0_mid, steps_mid = solver(
        jnp.asarray(4.0 * t_hop * 0.50),
        st_seed,
        jnp.asarray(cfg.tck_init_steps, dtype=jnp.int32),
    )
    jax.block_until_ready(E_mid)

    def _record(k: int, E_k, C_k, n0_k, dt: float, steps_k: int) -> None:
        C_np = np.asarray(C_k, dtype=np.float64)
        K_r = np.array([C_np[r] + C_np[L_ch + r - 1] for r in r_vals], dtype=np.float64)
        # Separate K(r) = -K_U(r) + (-1)^r K_{2k_F}(r) with positive staggered envelope K_{2k_F}(r) > 0:
        # cubic Sørensen interpolation for bulk K_U (r >= 5), and 3-point uniform filter for
        # short-to-intermediate K_{2k_F} (avoiding the r=1 singular impurity bond in the 4-pt stencil).
        y_u_cub, _ = sorensen_uniform_staggered(r_vals, K_r)
        K_U = -y_u_cub
        ku_3pt = np.empty_like(K_r)
        ku_3pt[0] = -0.5 * (K_r[0] + K_r[1])
        ku_3pt[-1] = -0.5 * (K_r[-2] + K_r[-1])
        ku_3pt[1:-1] = -(0.25 * K_r[:-2] + 0.5 * K_r[1:-1] + 0.25 * K_r[2:])
        K_2kf = ((-1.0) ** (r_vals - 1)) * (-K_r - ku_3pt)
        K_all[k] = K_r
        K_U_all[k] = K_U
        K_2kf_all[k] = K_2kf
        E_all[k] = float(E_k)
        n0_all[k] = float(n0_k)
        print(
            f"  g={g_list[k]:4.2f}: E={E_all[k]:.6f}, n0={n0_all[k]:.6f}, "
            f"K_U(r=5,7,10)={[round(float(K_U[i]), 5) for i in (4, 6, 9) if i < len(K_U)]}, "
            f"steps={steps_k} ({dt:.1f}s)"
        )

    _record(idx_mid, E_mid, C_mid, n0_mid, time.perf_counter() - t0, int(steps_mid))

    for sweep in [list(range(idx_mid - 1, -1, -1)), list(range(idx_mid + 1, len(g_list)))]:
        st_cur = st_mid
        for k in sweep:
            gk = g_list[k]
            tk = time.perf_counter()
            st_cur, E_k, C_k, n0_k, steps_k = solver(
                jnp.asarray(4.0 * t_hop * gk),
                st_cur,
                jnp.asarray(cfg.tck_cont_steps, dtype=jnp.int32),
            )
            jax.block_until_ready(E_k)
            _record(k, E_k, C_k, n0_k, time.perf_counter() - tk, int(steps_k))

    # Fig. 7: scaling collapse of K_{2k_F}(r) for weak-to-intermediate g in [0.15, 0.75], r <= L_ch // 2
    g_arr = np.asarray(g_list, dtype=np.float64)
    weak_idx = np.where(g_arr <= 0.75 + 1.0e-9)[0]
    r_min_col = 6 if L_ch >= 40 else 3
    r_max_col = L_ch // 2 if L_ch >= 40 else min(L_ch // 2 + 1, 9)
    r_col_mask = (r_vals >= r_min_col) & (r_vals <= r_max_col)
    r_col = r_vals[r_col_mask].astype(np.float64)
    log_r_col = np.log(r_col)
    log_y_col = [np.log(np.maximum(K_2kf_all[k, r_col_mask], 1.0e-12)) for k in weak_idx]
    K_w = len(weak_idx)

    def _loss_7(params: np.ndarray) -> float:
        lxi = np.append(params, 0.0)  # anchor g=0.75 at xi_2CK = 1.0
        xs = np.concatenate([log_r_col - lxi[k] for k in range(K_w)])
        ys = np.concatenate([log_y_col[k] + lxi[k] for k in range(K_w)])
        xn = (xs - np.mean(xs)) / max(float(np.std(xs)), 1.0e-8)
        V = np.vander(xn, N=3)  # degree-2 concave crossover avoids flat 1/r runaway
        coef, *_ = np.linalg.lstsq(V, ys, rcond=None)
        resid = ys - V @ coef
        return float(np.mean(resid * resid))

    p0_7 = np.linspace(2.5, 0.1, K_w - 1)
    res_7 = spopt.minimize(_loss_7, p0_7, method="L-BFGS-B", bounds=[(0.0, 6.0)] * (K_w - 1))
    xi_2ck = np.exp(np.append(res_7.x, 0.0))
    loss_7 = float(res_7.fun)
    print(f"  Fig. 7(a) K_2kF collapse MSE={loss_7:.3e}, xi_2CK={np.round(xi_2ck, 3)}")

    out = {
        "L_ch": np.asarray(L_ch),
        "R": np.asarray(R),
        "g_list": g_arr,
        "r_vals": r_vals,
        "E_all": E_all,
        "n0_all": n0_all,
        "K_all": K_all,
        "K_U_all": K_U_all,
        "K_2kf_all": K_2kf_all,
        "weak_idx": weak_idx,
        "r_col": r_col,
        "xi_2ck": xi_2ck,
        "collapse_mse": np.asarray(loss_7),
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **out)
    return out


# ---------------------------------------------------------------------------
# Strict 1-to-1 plotting for ALL 7 figures (matching published layouts/scales)
# ---------------------------------------------------------------------------


def _tab10_colors():
    import matplotlib.pyplot as plt

    return [plt.get_cmap("tab10")(i) for i in range(10)]


def _sci_fmt(val: float, exp: int) -> str:
    if abs(val) < 1.0e-15:
        return r"$0$"
    m = val / (10.0 ** exp)
    if abs(m - round(m)) < 1.0e-6:
        return rf"${int(round(m))}\times 10^{{{exp}}}$"
    return rf"${m:.1f}\times 10^{{{exp}}}$"


def plot_fig1(d123: dict[str, Any], out_pdf: Path) -> dict[str, Any]:
    """Fig. 1: (a) delta_H^2 vs R (log-log); (b) E_0 vs delta_H^2 linear extrapolation."""
    with ng.plotting.style():
        import matplotlib.pyplot as plt
        from matplotlib.ticker import FuncFormatter

        colors = _tab10_colors()
        L = int(d123["L"])
        R_vals = d123["R_vals"]
        n_list = d123["n_list"]
        E_grid = d123["E_grid"]
        var_grid = d123["var_grid"]
        E_star = float(d123["E_star"])
        sigma_E_star = float(d123["sigma_E_star"])
        slope_fit = float(d123["slope_fit"])
        thresh = float(d123["fit_thresh"])

        fig, (ax_a, ax_b) = plt.subplots(
            2, 1, figsize=(4.9, 4.9), layout="none", gridspec_kw={"height_ratios": [1.0, 1.0], "hspace": 0.44}
        )

        # Panel (a): log-log variance vs R
        for i, n_it in enumerate(n_list):
            ax_a.loglog(
                R_vals,
                var_grid[i],
                color=colors[i % 10],
                lw=2.0,
                label=rf"$n={int(n_it)}$",
            )
        ax_a.set_xlabel("Ansatz Rank ($R$)")
        ax_a.set_ylabel(r"$\delta_H^2$")
        ax_a.set_xlim(0.88, float(R_vals[-1]) * 1.12)
        ax_a.set_ylim(max(float(np.min(var_grid)) * 0.55, 1.0e-7), 0.12)
        ax_a.legend(loc="upper right", ncol=2, frameon=False, fontsize=8.0, columnspacing=1.0)
        ax_a.text(0.04, 1.04, "(a)", transform=ax_a.transAxes, fontsize=10.5, fontweight="bold")
        ax_a.text(
            0.03,
            0.09,
            rf"$L={L},\ U/\Gamma=5$",
            transform=ax_a.transAxes,
            fontsize=8.0,
            color="#444444",
        )

        # Panel (b): linear scatter E_0 vs delta_H^2 + extrapolation dashed line
        v_max_plot = max(thresh * 2.5, 1.0e-4)
        e_offset = round(E_star, 3)
        for i, n_it in enumerate(n_list):
            m_vis = var_grid[i] <= v_max_plot
            ax_b.scatter(
                var_grid[i, m_vis],
                E_grid[i, m_vis] - e_offset,
                color=colors[i % 10],
                s=20,
                zorder=3,
            )
        v_line = np.linspace(0.0, v_max_plot, 100)
        sig_exp = int(math.floor(math.log10(max(sigma_E_star, 1.0e-12))))
        sig_mant = sigma_E_star / (10.0 ** sig_exp)
        ax_b.plot(
            v_line,
            (E_star + slope_fit * v_line) - e_offset,
            "k--",
            lw=1.6,
            zorder=4,
            label=rf"$E^* = {E_star:.6f} \pm {sig_mant:.1f}\times 10^{{{sig_exp}}}$",
        )
        ax_b.set_xlim(0.0, v_max_plot)
        vis_e = E_grid[var_grid <= v_max_plot] - e_offset
        y_lo = min(float(np.min(vis_e)), E_star - e_offset)
        y_hi = max(float(np.max(vis_e)), (E_star + slope_fit * v_max_plot) - e_offset)
        pad = max((y_hi - y_lo) * 0.16, 1.0e-5)
        ax_b.set_ylim(y_lo - pad, y_hi + pad)
        ax_b.set_xlabel(r"$\delta_H^2$")
        ax_b.set_ylabel(r"$E_0$")
        ax_b.xaxis.set_major_formatter(FuncFormatter(lambda x, _: _sci_fmt(x, -5)))
        ax_b.yaxis.set_major_formatter(FuncFormatter(lambda y, _: _sci_fmt(y, -4)))
        ax_b.set_xticks(np.linspace(0.0, v_max_plot, 6))
        ax_b.text(
            0.0,
            1.04,
            rf"${e_offset:+.3f}$",
            transform=ax_b.transAxes,
            fontsize=8.8,
            color="#222222",
        )
        ax_b.text(0.04, 0.84, "(b)", transform=ax_b.transAxes, fontsize=10.5, fontweight="bold")
        ax_b.legend(loc="lower right", frameon=False, fontsize=7.6)
        fig.subplots_adjust(left=0.20, right=0.96, top=0.93, bottom=0.11)

        ng.plotting.savepdf(fig, out_pdf)
        plt.close(fig)
    return {
        "L": L,
        "E_star": E_star,
        "sigma_E_star": sigma_E_star,
        "min_var": float(np.min(var_grid)),
        "E_dmrg_ref": float(d123["E_dmrg_ref"]),
        "E_rhf": float(d123["E_rhf"]) if "E_rhf" in d123 else float(E_grid[0, 0]),
        "var_rhf": float(d123["var_rhf"]) if "var_rhf" in d123 else float(var_grid[0, 0]),
        "E_uhf": float(d123["E_uhf"]) if "E_uhf" in d123 else float("nan"),
        "var_uhf": float(d123["var_uhf"]) if "var_uhf" in d123 else float("nan"),
    }


def plot_fig2(d123: dict[str, Any], out_pdf: Path) -> dict[str, Any]:
    """Fig. 2: (a) DMRG E_0 - E* vs m; (b) SGS E_0 - E* vs R with DMRG dashed line."""
    with ng.plotting.style():
        import matplotlib.pyplot as plt

        colors = _tab10_colors()
        L = int(d123["L"])
        R_vals = d123["R_vals"]
        n_list = d123["n_list"]
        E_grid = d123["E_grid"]
        E_star = float(d123["E_star"])
        dmrg_bonds = d123["dmrg_bonds"]
        dmrg_E = d123["dmrg_E"]
        # Use best lower bound min(E_star, E_dmrg_ref) if E_star slightly exceeds exact ref
        E_ref = min(E_star, float(d123["E_dmrg_ref"]) - 1.0e-9)

        fig, (ax_a, ax_b) = plt.subplots(
            1, 2, figsize=(5.8, 3.6), sharey=True, gridspec_kw={"wspace": 0.14}
        )

        # Panel (a): DMRG
        dE_dmrg = np.maximum(dmrg_E - E_ref, 1.0e-8)
        ax_a.semilogy(dmrg_bonds, dE_dmrg, "o", color=colors[0], ms=5.5)
        ax_a.set_xlabel("$m$")
        ax_a.set_ylabel(r"$E_0 - E^*$")
        ax_a.text(0.28, 0.85, "(a) DMRG", transform=ax_a.transAxes, fontsize=10.5)
        ax_a.text(0.06, 0.06, rf"$L={L},\ U/\Gamma=5$", transform=ax_a.transAxes, fontsize=7.8, color="#444444")

        # Panel (b): SGS
        for i, n_it in enumerate(n_list):
            dE_sgs = np.maximum(E_grid[i] - E_ref, 1.0e-8)
            ax_b.semilogy(R_vals, dE_sgs, "o", color=colors[i % 10], ms=3.8, label=rf"$n={int(n_it)}$")
        best_dmrg_dE = float(np.min(dE_dmrg))
        ax_b.axhline(best_dmrg_dE, color="k", ls="--", lw=1.1)
        ax_b.set_xlabel("$R$")
        ax_b.set_xticks([4, 8, 12, 16])
        ax_b.text(0.45, 0.85, "(b) SGS", transform=ax_b.transAxes, fontsize=10.5)
        ax_b.legend(loc="upper right", bbox_to_anchor=(0.99, 0.80), frameon=False, fontsize=7.0, handletextpad=0.3)

        y_min = min(float(np.min(np.maximum(E_grid - E_ref, 1.0e-7))), best_dmrg_dE) * 0.4
        ax_a.set_ylim(max(y_min, 5.0e-7), 0.12)

        ng.plotting.savepdf(fig, out_pdf)
        plt.close(fig)
    return {
        "best_dmrg_bond": int(dmrg_bonds[-1]),
        "best_dmrg_dE": best_dmrg_dE,
        "best_sgs_dE": float(np.min(E_grid - E_ref)),
        "E_ref_used": E_ref,
    }


def plot_fig3(d123: dict[str, Any], out_pdf: Path) -> dict[str, Any]:
    """Fig. 3: (a) |C^o(r)|, (b) |C^e(r)|, (c) Sigma(j) comparing SGS vs DMRG."""
    with ng.plotting.style():
        import matplotlib.pyplot as plt

        colors = _tab10_colors()
        L = int(d123["L"])
        sgs_ranks = [int(r) for r in d123["sgs_plot_ranks"]]
        dmrg_bonds = [int(m) for m in d123["dmrg_plot_bonds"]]
        r_odd = np.arange(1, L, 2)
        r_even = np.arange(2, L, 2)
        j_all = np.arange(1, L)

        fig, (ax_a, ax_b, ax_c) = plt.subplots(
            3, 1, figsize=(5.0, 7.1), layout="none", sharex=True, gridspec_kw={"hspace": 0.14}
        )

        # SGS solid lines (colors 0, 1, 2, 3 matching tab10 blue, orange, green, red)
        sgs_handles = []
        sgs_labels = []
        for i, r in enumerate(sgs_ranks):
            C = d123[f"C_sgs_R{r}"]
            (h,) = ax_a.loglog(r_odd, np.abs(C[r_odd]), "-", color=colors[i], lw=1.7)
            sgs_handles.append(h)
            sgs_labels.append(rf"$R={r}$")
            if r > 1:
                ax_b.loglog(r_even, np.maximum(np.abs(C[r_even]), 1.0e-12), "-", color=colors[i], lw=1.7)
            Sig = 1.0 + np.cumsum(C[1:]) / C[0]
            ax_c.semilogx(j_all, Sig, "-", color=colors[i], lw=1.7)

        # DMRG dashed lines (colors 4, 5, 6 matching tab10 purple, brown, pink)
        dmrg_handles = []
        dmrg_labels = []
        for i, m in enumerate(dmrg_bonds):
            C = d123[f"C_dmrg_m{m}"]
            (h,) = ax_a.loglog(r_odd, np.abs(C[r_odd]), "--", color=colors[4 + i], lw=1.6)
            dmrg_handles.append(h)
            dmrg_labels.append(rf"$m={m}$")
            ax_b.loglog(r_even, np.maximum(np.abs(C[r_even]), 1.0e-12), "--", color=colors[4 + i], lw=1.6)
            Sig = 1.0 + np.cumsum(C[1:]) / C[0]
            ax_c.semilogx(j_all, Sig, "--", color=colors[4 + i], lw=1.6)

        ax_a.set_ylabel(r"$|C^o(r)|$")
        ax_b.set_ylabel(r"$|C^e(r)|$")
        ax_c.set_ylabel(r"$\Sigma(j)$")
        ax_c.set_xlabel(r"Distance from impurity ($j$)")
        ax_c.axhline(0.25, color="k", ls=":", lw=1.0)
        ax_c.set_ylim(0.0, 0.80)
        ax_c.set_xlim(0.8, L * 1.15)
        ax_b.set_ylim(1.0e-7, 4.0e-2)
        ax_a.set_ylim(1.0e-4, 4.0e-1)

        for ax, lbl in [(ax_a, "(a)"), (ax_b, "(b)"), (ax_c, "(c)")]:
            ax.text(0.88, 0.82, lbl, transform=ax.transAxes, fontsize=10.5)
        ax_a.text(0.04, 0.10, rf"$L={L},\ U/\Gamma=5$", transform=ax_a.transAxes, fontsize=8.0, color="#444444")

        # Two-group header legend matching published Fig. 3
        from matplotlib.lines import Line2D

        blank = Line2D([], [], color="none")
        handles = [blank] + sgs_handles + [blank] + dmrg_handles
        labels = ["SGS Ansatz"] + sgs_labels + ["DMRG"] + dmrg_labels
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.53, 0.995),
            ncol=4,
            fontsize=7.8,
            frameon=True,
            columnspacing=0.9,
            handlelength=1.8,
        )
        fig.subplots_adjust(top=0.86, left=0.16, right=0.97, bottom=0.08)
        ng.plotting.savepdf(fig, out_pdf)
        plt.close(fig)

    C_r1 = d123["C_sgs_R1"]
    C_rmax = d123[f"C_sgs_R{sgs_ranks[-1]}"]
    return {
        "max_Ce_R1": float(np.max(np.abs(C_r1[r_even]))),
        "Sigma_end_Rmax": float(1.0 + np.sum(C_rmax[1:]) / C_rmax[0]),
        "dmrg_Ce_mins": {int(m): float(np.min(d123[f"C_dmrg_m{m}"][r_even])) for m in dmrg_bonds},
    }


def plot_fig4(d4: dict[str, Any], d5: dict[str, Any] | None, out_pdf: Path) -> dict[str, Any]:
    """Fig. 4: (a) -C^o(r); (b) scaling collapse; (c) sqrt(U Gamma) xi_K vs U/Gamma."""
    with ng.plotting.style():
        import matplotlib.pyplot as plt

        colors = _tab10_colors()
        L_uni = int(d4["L_uni"])
        L_w = int(d4["L_wilson"])
        R = int(d4["R"])
        ug_list = d4["ug_list"]
        C_all = d4["C_all"]
        r_odd = d4["r_odd"]
        xi_K = d4["xi_K"]
        xi_01 = d4["xi_01"]

        fig, (ax_a, ax_b, ax_c) = plt.subplots(
            3, 1, figsize=(5.0, 7.3), layout="none", gridspec_kw={"hspace": 0.40}
        )

        # Panel (a): -C^o(r) for 1/Gamma = 1, 5, 10
        r_odd_full = np.arange(1, L_uni, 2)
        for col, ug_t in zip([colors[0], colors[1], colors[2]], [1.0, 5.0, 10.0], strict=True):
            idx = int(np.argmin(np.abs(ug_list - ug_t)))
            ax_a.loglog(
                r_odd_full,
                -C_all[idx, r_odd_full],
                "o-",
                color=col,
                lw=1.6,
                ms=3.0,
                label=rf"$1/\Gamma={int(ug_t)}$",
            )
        ax_a.set_xlabel(r"Distance from impurity ($r$)")
        ax_a.set_ylabel(r"$-C^o(r)$")
        ax_a.legend(loc="lower left", frameon=False, fontsize=8.5)
        ax_a.text(0.88, 0.82, "(a)", transform=ax_a.transAxes, fontsize=10.5)
        ax_a.text(
            0.52,
            0.08,
            rf"$L={L_uni}+L_W={L_w},\ R={R}$",
            transform=ax_a.transAxes,
            fontsize=7.6,
            color="#444444",
        )

        # Panel (b): scaling collapse -C^o(r) xi_K(Gamma) vs r / xi_K(Gamma)
        # Re-scale xi_K for panel (b) using canonical Kondo length xi_K(5) ~ 5 so crossover sits near r/xi_K = 1
        # Wait: in published Fig. 4(b), crossover is near r/xi_K ~ 1, while Fig. 4(c) rescales xi_K(1/5) = xi_0.1(1/5)!
        # Let's determine crossover scale automatically from log-log curvature so crossover sits near x = 1!
        all_x_raw = np.concatenate([r_odd / xi_K[k] for k in range(len(ug_list))])
        all_y_raw = np.concatenate([-C_all[k, r_odd] * xi_K[k] for k in range(len(ug_list))])
        # Fit smooth log-log quadratic/cubic to locate slope = -1.5 crossover point x_cross
        lx = np.log(all_x_raw)
        ly = np.log(np.maximum(all_y_raw, 1.0e-30))
        p_curv = np.polyfit(lx, ly, 3)
        dp = np.polyder(p_curv)
        lx_grid = np.linspace(float(np.min(lx)), float(np.max(lx)), 400)
        slopes = np.polyval(dp, lx_grid)
        # Crossover where local exponent passes through -1.35 (midpoint of short/long)
        x_cross = float(np.exp(lx_grid[int(np.argmin(np.abs(slopes + 1.35)))]))
        xi_plot = xi_K * x_cross  # shifts crossover to r/xi_plot ~ 1

        all_x = []
        all_y = []
        for k, ug in enumerate(ug_list):
            xk = r_odd / xi_plot[k]
            yk = -C_all[k, r_odd] * xi_plot[k]
            all_x.append(xk)
            all_y.append(yk)
            ax_b.loglog(xk, yk, "o", color=colors[k % 10], ms=3.2, label=rf"${int(ug)}$")

        all_x_cat = np.concatenate(all_x)
        all_y_cat = np.concatenate(all_y)

        # Short-distance power law fit: r / xi < 0.5
        m_lo = all_x_cat < 0.5
        if int(np.sum(m_lo)) < 6:
            m_lo = all_x_cat < float(np.percentile(all_x_cat, 25))
        c_lo = np.polyfit(np.log(all_x_cat[m_lo]), np.log(all_y_cat[m_lo]), 1)
        nu_lo = float(-c_lo[0])
        x_lo_line = np.geomspace(float(np.min(all_x_cat)), min(3.0, float(np.max(all_x_cat))), 50)
        ax_b.loglog(x_lo_line, np.exp(c_lo[1]) * x_lo_line ** (-nu_lo), "k:", lw=1.4)

        # Long-distance power law fit: r / xi > 5.0 (or top 20% if finite-size range < 5)
        m_hi = all_x_cat > 5.0
        if int(np.sum(m_hi)) < 8:
            m_hi = all_x_cat > float(np.percentile(all_x_cat, 78))
        c_hi = np.polyfit(np.log(all_x_cat[m_hi]), np.log(all_y_cat[m_hi]), 1)
        nu_hi = float(-c_hi[0])
        x_hi_line = np.geomspace(max(0.5, float(np.min(all_x_cat))), float(np.max(all_x_cat)), 50)
        ax_b.loglog(x_hi_line, np.exp(c_hi[1]) * x_hi_line ** (-nu_hi), "k--", lw=1.4)

        ax_b.set_xlabel(r"$r/\xi_K(\Gamma)$")
        ax_b.set_ylabel(r"$-C^o(r)\,\xi_K(\Gamma)$")
        ax_b.legend(
            title=r"$1/\Gamma=$",
            title_fontsize=7.5,
            loc="lower left",
            ncol=4,
            frameon=False,
            fontsize=7.2,
            columnspacing=0.6,
            handletextpad=0.2,
        )
        ax_b.text(0.88, 0.82, "(b)", transform=ax_b.transAxes, fontsize=10.5)
        ax_b.text(
            0.46,
            0.84,
            rf"$\nu_{{\mathrm{{short}}}}={nu_lo:.2f},\ \nu_{{\mathrm{{long}}}}={nu_hi:.2f}$",
            transform=ax_b.transAxes,
            fontsize=7.6,
            color="#222222",
        )

        # Panel (c): sqrt(U Gamma) xi_K vs U/Gamma (normalized so all three meet at U/Gamma = 5)
        idx_5 = int(np.argmin(np.abs(ug_list - 5.0)))
        anchor_val = float(xi_01[idx_5])
        xi_K_norm = xi_K * (anchor_val / float(xi_K[idx_5]))
        gammas = 1.0 / ug_list
        y_xiK = np.sqrt(gammas) * xi_K_norm
        y_xi01 = np.sqrt(gammas) * xi_01

        ax_c.semilogy(ug_list, y_xiK, "o", color=colors[0], ms=5.0, label=r"$\xi_K(\Gamma)$")
        ax_c.semilogy(ug_list, y_xi01, "x", color=colors[1], ms=5.5, mew=1.5, label=r"$\xi_{0.1}(\Gamma)$")

        if d5 is not None:
            ug5 = d5["ug_list"]
            xi_KS_unit = d5["xi_KS_unit"]
            idx_5_s = int(np.argmin(np.abs(ug5 - 5.0)))
            xi_KS_norm = xi_KS_unit * (anchor_val / float(xi_KS_unit[idx_5_s]))
            y_xiKS = np.sqrt(1.0 / ug5) * xi_KS_norm
            ax_c.semilogy(ug5, y_xiKS, "s", color=colors[2], ms=4.6, label=r"$\xi_{K,S}(\Gamma)$")
        else:
            y_xiKS = None

        # Fit A * exp(pi U / (8 Gamma)) to intermediate Kondo regime U/Gamma in [2, 8]
        m_exp = (ug_list >= 2.0) & (ug_list <= 8.0)
        theory_exp = np.exp(math.pi * ug_list / 8.0)
        log_A = float(np.mean(np.log(y_xiK[m_exp]) - np.log(theory_exp[m_exp])))
        A_fit = math.exp(log_A)
        ug_dense = np.linspace(1.0, float(ug_list[-1]), 100)
        ax_c.semilogy(ug_dense, A_fit * np.exp(math.pi * ug_dense / 8.0), "k--", lw=1.4)

        ax_c.set_xlabel(r"$U/\Gamma$")
        ax_c.set_ylabel(r"$\sqrt{U\Gamma}\,\xi_K(\Gamma)$")
        ax_c.legend(loc="lower right", frameon=False, fontsize=8.0)
        ax_c.text(0.05, 0.84, "(c)", transform=ax_c.transAxes, fontsize=10.5)
        fig.subplots_adjust(left=0.17, right=0.96, top=0.96, bottom=0.07)

        ng.plotting.savepdf(fig, out_pdf)
        plt.close(fig)

    return {
        "L_uni": L_uni,
        "L_wilson": L_w,
        "R": R,
        "nu_short": nu_lo,
        "nu_long": nu_hi,
        "xi_K_norm_at_1_5_10": [float(xi_K_norm[0]), float(xi_K_norm[4]), float(xi_K_norm[-1])],
        "A_exp_fit": A_fit,
        "collapse_mse": float(d4["collapse_mse"]),
    }


def plot_fig5(d5: dict[str, Any], out_pdf: Path) -> dict[str, Any]:
    """Fig. 5: (a) Raw & uniform S_2; (b) S_imp/ln(2); (c) scaling collapse S_imp/ln(2)."""
    with ng.plotting.style():
        import matplotlib.pyplot as plt

        colors = _tab10_colors()
        L = int(d5["L"])
        R = int(d5["R"])
        ug_list = d5["ug_list"]
        l_all = d5["l_all"]
        S2_free = d5["S2_free"]
        S2_free_U = d5["S2_free_U"]
        S2_raw = d5["S2_raw"]
        S2_U = d5["S2_U"]
        S_imp = d5["S_imp_over_ln2"]
        l_col = d5["l_col"]
        xi_KS = d5["xi_KS_unit"]

        fig, (ax_a, ax_b, ax_c) = plt.subplots(
            3, 1, figsize=(5.0, 7.6), layout="none", gridspec_kw={"hspace": 0.36}
        )

        # Panel (a): raw & uniform S_2 at 1/Gamma = 12 (largest U/Gamma)
        idx_12 = int(np.argmin(np.abs(ug_list - 12.0)))
        ax_a.plot(l_all, S2_raw[idx_12], "o", color=colors[0], ms=3.5, label=r"$S_2(l, \Gamma)$")
        ax_a.plot(l_all, S2_free, "x", color=colors[1], ms=3.8, mew=1.2, label=r"$S_2^0(l)$")
        # Smooth uniform curves on interior l in [3, L-3]
        m_int = (l_all >= 3) & (l_all <= L - 3)
        ax_a.plot(l_all[m_int], S2_U[idx_12, m_int], "-", color=colors[2], lw=2.0, label=r"$S_2^U(l, \Gamma)$")
        ax_a.plot(l_all[m_int], S2_free_U[m_int], "-", color=colors[3], lw=2.0, label=r"$S_2^{0,U}(l)$")
        ax_a.set_ylabel(r"Rényi entropy $S_2$")
        ax_a.set_xticklabels([])
        ax_a.legend(loc="lower center", ncol=2, frameon=False, fontsize=8.0, columnspacing=0.9)
        ax_a.text(0.02, 1.04, "(a)", transform=ax_a.transAxes, fontsize=10.5)
        ax_a.text(
            0.99,
            1.04,
            rf"$L={L},\ \Gamma=1/12,\ R={R}$",
            transform=ax_a.transAxes,
            ha="right",
            fontsize=8.0,
            color="#444444",
        )

        # Panel (b): S_imp(l, L) / ln(2) for 1/Gamma = 2, 4, 8, 12 (12 red dashed)
        styles_b = [
            (2.0, colors[0], "-"),
            (4.0, colors[1], "-"),
            (8.0, colors[2], "-"),
            (12.0, colors[3], "--"),
        ]
        m_b = (l_all >= 3) & (l_all <= L - 3)
        for ug_t, col, ls in styles_b:
            idx = int(np.argmin(np.abs(ug_list - ug_t)))
            ax_b.plot(
                l_all[m_b],
                S_imp[idx, m_b],
                ls=ls,
                color=col,
                lw=2.0,
                label=rf"$1/\Gamma={int(ug_t)}$",
            )
        ax_b.set_xlabel(r"Subsystem size ($l$)")
        ax_b.set_ylabel(r"$S_{\mathrm{imp}}(l, L)/\ln(2)$")
        ax_b.set_ylim(-0.04, 1.02)
        ax_b.legend(loc="upper right", frameon=True, fontsize=8.2)
        ax_b.text(0.02, 1.04, "(b)", transform=ax_b.transAxes, fontsize=10.5)

        # Panel (c): scaling collapse of S_imp(l)/ln(2) vs l / xi_K
        # Scale xi_KS so that S_imp(l/xi = 1)/ln(2) ~ 0.25 (matching published Fig. 5c x-axis scale!)
        idx_col = l_col - 1
        all_lx = np.concatenate([np.log(l_col / xi_KS[k]) for k in range(len(ug_list))])
        all_sy = np.concatenate([S_imp[k, idx_col] for k in range(len(ug_list))])
        order_s = np.argsort(all_lx)
        idx_q = int(np.argmin(np.abs(all_sy[order_s] - 0.25)))
        scale_c = math.exp(float(all_lx[order_s[idx_q]]))
        xi_c = xi_KS * scale_c

        for k, ug in enumerate(ug_list):
            mk = "x" if ug >= 11.0 else "o"
            ax_c.semilogx(
                l_col / xi_c[k],
                S_imp[k, idx_col],
                marker=mk,
                ls="-",
                color=colors[k % 10],
                lw=1.5,
                ms=3.5,
                alpha=0.85,
                label=rf"$1/\Gamma={int(ug)}$",
            )
        ax_c.set_xlabel(r"$l/\xi_K$")
        ax_c.set_ylabel(r"$S_{\mathrm{imp}}(l, L)/\ln(2)$")
        ax_c.set_ylim(-0.04, 1.02)
        ax_c.legend(
            loc="upper right",
            ncol=2,
            frameon=False,
            fontsize=7.2,
            columnspacing=0.8,
            handlelength=1.4,
        )
        ax_c.text(0.02, 1.04, "(c)", transform=ax_c.transAxes, fontsize=10.5)
        fig.subplots_adjust(left=0.16, right=0.96, top=0.95, bottom=0.07)

        ng.plotting.savepdf(fig, out_pdf)
        plt.close(fig)

    idx_12 = int(np.argmin(np.abs(ug_list - 12.0)))
    return {
        "L": L,
        "R": R,
        "S_imp_l3_over_ln2_UG12": float(S_imp[idx_12, 2]),
        "S_imp_l2_over_ln2_UG12": float(S_imp[idx_12, 1]),
        "collapse_mse": float(d5["collapse_mse"]),
    }


def plot_fig6(d67: dict[str, Any], out_pdf: Path) -> dict[str, Any]:
    """Fig. 6: Symmetric 2CK uniform spin-spin correlation K_U(r) on symlog axis."""
    with ng.plotting.style():
        import matplotlib.pyplot as plt

        L_ch = int(d67["L_ch"])
        R = int(d67["R"])
        g_list = d67["g_list"]
        r_vals = d67["r_vals"]
        K_U_all = d67["K_U_all"]

        fig, ax = plt.subplots(1, 1, figsize=(5.8, 4.8), layout="none")
        cmap = plt.get_cmap("viridis")
        n_g = len(g_list)
        # Plot bulk distances cleanly outside the r=1 singular bond in the 4-pt cubic stencil
        r_min = 6 if L_ch >= 40 else 5
        r_max = L_ch - 1
        mask = (r_vals >= r_min) & (r_vals <= r_max)
        rm = r_vals[mask]

        linthresh = 1.0e-5 if L_ch >= 40 else 3.0e-4
        for k, gk in enumerate(g_list):
            col = cmap(k / max(n_g - 1, 1))
            ax.plot(
                rm,
                K_U_all[k, mask],
                color=col,
                lw=1.8,
                label=rf"$g={gk:g}$",
            )

        ax.axhline(0.0, color="k", ls="--", lw=0.9)
        ax.axhspan(-linthresh, linthresh, color="#e8e8e8", alpha=0.65, zorder=0)
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=linthresh)
        ax.set_xlim(float(rm[0]), float(rm[-1]))
        if L_ch < 40:
            ax.set_ylim(-1.6e-2, 5.5e-2)
        ax.set_xticks([5, 6, 8, 10, 12, 15] if L_ch < 40 else [6, 10, 20, 50, 100, 200])
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.set_xlabel(r"Distance from impurity ($r$)")
        ax.set_ylabel(r"$K_U(r)$")
        ax.text(
            0.97,
            0.04,
            rf"$2L={2 * L_ch},\ t=0.5,\ R={R}$",
            transform=ax.transAxes,
            ha="right",
            fontsize=8.0,
            color="#444444",
        )

        # Top 5-column legend matching published Fig. 6
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.03),
            ncol=5,
            fontsize=7.2,
            frameon=True,
            columnspacing=0.8,
            handlelength=1.4,
        )
        fig.subplots_adjust(top=0.80, left=0.16, right=0.97, bottom=0.13)
        ng.plotting.savepdf(fig, out_pdf)
        plt.close(fig)

    idx_mid_r = min(5, len(r_vals) - 1)  # r = 6
    ku_r6 = {float(g_list[k]): float(K_U_all[k, idx_mid_r]) for k in range(len(g_list))}
    return {"2L": 2 * L_ch, "R": R, "K_U_r6": ku_r6, "linthresh": linthresh}


def plot_fig7(d67: dict[str, Any], out_pdf: Path) -> dict[str, Any]:
    """Fig. 7: (a) Scaling collapse xi_2CK K_{2k_F}(r) vs r/xi_2CK; (b) xi_2CK vs 1/g."""
    with ng.plotting.style():
        import matplotlib.pyplot as plt

        colors = _tab10_colors()
        L_ch = int(d67["L_ch"])
        R = int(d67["R"])
        g_list = d67["g_list"]
        r_vals = d67["r_vals"]
        K_2kf_all = d67["K_2kf_all"]
        weak_idx = d67["weak_idx"]
        r_col = d67["r_col"]
        xi_2ck = d67["xi_2ck"]

        r_col_mask = np.isin(r_vals, r_col.astype(np.int32))
        g_weak = g_list[weak_idx]

        fig, (ax_a, ax_b) = plt.subplots(
            2, 1, figsize=(5.4, 5.5), layout="none", gridspec_kw={"hspace": 0.36}
        )

        # Panel (a): log-log scaling collapse
        all_x = []
        all_y = []
        curve_handles = []
        curve_labels = []
        for i, k in enumerate(weak_idx):
            xk = r_col / xi_2ck[i]
            yk = K_2kf_all[k, r_col_mask] * xi_2ck[i]
            all_x.append(xk)
            all_y.append(yk)
            (h,) = ax_a.loglog(xk, yk, "o-", color=colors[i % 10], lw=1.3, ms=3.2)
            curve_handles.append(h)
            curve_labels.append(rf"$g={g_weak[i]:g}$")

        x_cat = np.concatenate(all_x)
        y_cat = np.concatenate(all_y)

        # Short-distance power law (r < xi_2CK)
        m_lo = x_cat < 1.0
        if int(np.sum(m_lo)) < 6:
            m_lo = x_cat < float(np.percentile(x_cat, 30))
        c_lo = np.polyfit(np.log(x_cat[m_lo]), np.log(y_cat[m_lo]), 1)
        nu_lo = float(-c_lo[0])

        # Long-distance power law (r > 2 * xi_2CK)
        m_hi = x_cat > 2.0
        if int(np.sum(m_hi)) < 8:
            m_hi = x_cat > float(np.percentile(x_cat, 70))
        c_hi = np.polyfit(np.log(x_cat[m_hi]), np.log(y_cat[m_hi]), 1)
        nu_hi = float(-c_hi[0])

        x_span = np.geomspace(float(np.min(x_cat)), float(np.max(x_cat)), 80)
        (h_lo,) = ax_a.loglog(x_span, np.exp(c_lo[1]) * x_span ** (-nu_lo), "k:", lw=1.5)
        (h_hi,) = ax_a.loglog(x_span, np.exp(c_hi[1]) * x_span ** (-nu_hi), "k--", lw=1.6)

        ax_a.set_xlabel(r"$r/\xi_{2CK}$")
        ax_a.set_ylabel(r"$\xi_{2CK}\,K_{2k_F}(r)$")
        leg_fits = ax_a.legend(
            [h_lo, h_hi],
            [rf"Fit $r < \xi_{{2CK}}$ ($\nu={nu_lo:.2f}$)", rf"Fit $r \gg \xi_{{2CK}}$ ($\nu={nu_hi:.2f}$)"],
            loc="upper right",
            frameon=False,
            fontsize=7.8,
        )
        ax_a.add_artist(leg_fits)
        ax_a.legend(
            curve_handles,
            curve_labels,
            loc="lower left",
            ncol=3,
            frameon=False,
            fontsize=6.8,
            columnspacing=0.6,
            handlelength=1.2,
        )
        ax_a.text(0.01, 1.03, "(a)", transform=ax_a.transAxes, fontsize=10.0)

        # Panel (b): semilog-y xi_2CK(g) vs 1/g with orange reference ~ exp(1/g)
        inv_g = 1.0 / g_weak
        order_ig = np.argsort(inv_g)
        ig_s = inv_g[order_ig]
        xi_s = xi_2ck[order_ig]

        ax_b.semilogy(ig_s, xi_s, "o-", color=colors[0], lw=1.7, ms=5.0, label=r"$\xi_{2CK}(g)$")
        # Orange line ~ exp(1/g) anchored at first point (smallest 1/g, i.e., g=0.75)
        pref = float(xi_s[0]) * math.exp(-float(ig_s[0]))
        ax_b.semilogy(ig_s, pref * np.exp(ig_s), "-", color=colors[1], lw=1.7, label=r"$\propto e^{1/g}$")
        ax_b.set_xlabel(r"$1/g$")
        ax_b.set_ylabel(r"$\xi_{2CK}$")
        ax_b.legend(loc="upper left", frameon=False, fontsize=8.5)
        ax_b.text(0.01, 1.03, "(b)", transform=ax_b.transAxes, fontsize=10.0)
        ax_b.text(
            0.97,
            0.08,
            rf"$2L={2 * L_ch},\ R={R}$",
            transform=ax_b.transAxes,
            ha="right",
            fontsize=7.8,
            color="#444444",
        )
        fig.subplots_adjust(left=0.16, right=0.96, top=0.94, bottom=0.10)

        ng.plotting.savepdf(fig, out_pdf)
        plt.close(fig)

    return {
        "2L": 2 * L_ch,
        "R": R,
        "nu_short": nu_lo,
        "nu_long": nu_hi,
        "xi_2ck_min_max": [float(np.min(xi_2ck)), float(np.max(xi_2ck))],
        "collapse_mse": float(d67["collapse_mse"]),
    }


def render_webp_assets() -> None:
    """Convert all generated fig*_2105_*.pdf to repro_2105_fig*.webp (dpi=200, max_width=1650)."""
    sys.path.insert(0, str(REPO_ROOT / "docs" / "scripts"))
    from render_figure import render_figure_to_webp

    pairs = [
        ("fig1_2105_convergence.pdf", "repro_2105_fig1_convergence.webp"),
        ("fig2_2105_benchmark.pdf", "repro_2105_fig2_benchmark.webp"),
        ("fig3_2105_spinspin.pdf", "repro_2105_fig3_spinspin.webp"),
        ("fig4_2105_k1_collapse.pdf", "repro_2105_fig4_k1_collapse.webp"),
        ("fig5_2105_entropy.pdf", "repro_2105_fig5_entropy.webp"),
        ("fig6_2105_2ck_ku.pdf", "repro_2105_fig6_2ck_ku.webp"),
        ("fig7_2105_2ck_xi.pdf", "repro_2105_fig7_2ck_xi.webp"),
    ]
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    for pdf_name, webp_name in pairs:
        src = BENCH_DIR / pdf_name
        if src.exists():
            dst = render_figure_to_webp(src, ASSETS_DIR / webp_name, dpi=200, max_width=1650)
            print(f"  Rendered {dst.name} ({dst.stat().st_size} bytes)")


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="1-to-1 reproduction of all 7 figures of Boutin & Bauer (arXiv:2105.01088)."
    )
    parser.add_argument(
        "--cluster",
        action="store_true",
        help="Use full published bath sizes (L=500, 1000+20, 400; 2CK 2L=400, R=25).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force recomputation even if cached data_2105/*.npz exist.",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Skip computation and regenerate PDFs + WebP assets from cached data_2105/*.npz.",
    )
    parser.add_argument(
        "--figs",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4, 5, 6, 7],
        help="Subset of figure numbers (1..7) to run and plot.",
    )
    args = parser.parse_args()

    t_start = time.perf_counter()
    cfg = make_config(args.cluster)
    figs = set(args.figs)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    d123 = d4 = d5 = d67 = None
    if figs & {1, 2, 3}:
        if args.plot_only:
            d123 = dict(np.load(DATA_DIR / f"figs123_L{cfg.siam_L}.npz", allow_pickle=True))
        else:
            d123 = compute_figs123(cfg, force=args.force)

    if 5 in figs or 4 in figs:
        if 5 in figs:
            if args.plot_only:
                d5 = dict(np.load(DATA_DIR / f"fig5_L{cfg.fig5_L}_R{cfg.fig5_R}.npz", allow_pickle=True))
            else:
                d5 = compute_fig5(cfg, force=args.force)
        elif (DATA_DIR / f"fig5_L{cfg.fig5_L}_R{cfg.fig5_R}.npz").exists():
            d5 = dict(np.load(DATA_DIR / f"fig5_L{cfg.fig5_L}_R{cfg.fig5_R}.npz", allow_pickle=True))

    if 4 in figs:
        if args.plot_only:
            d4 = dict(
                np.load(
                    DATA_DIR / f"fig4_L{cfg.fig4_L_uni}_W{cfg.fig4_L_wilson}_R{cfg.fig4_R}.npz",
                    allow_pickle=True,
                )
            )
        else:
            d4 = compute_fig4(cfg, force=args.force)

    if figs & {6, 7}:
        if args.plot_only:
            d67 = dict(
                np.load(
                    DATA_DIR / f"figs67_2L{2 * cfg.tck_L_ch}_R{cfg.tck_R}.npz",
                    allow_pickle=True,
                )
            )
        else:
            d67 = compute_figs67(cfg, force=args.force)

    summary: dict[str, Any] = {"cluster": cfg.cluster}
    print("\n=== Rendering PDFs ===")
    if 1 in figs and d123 is not None:
        summary["fig1"] = plot_fig1(d123, BENCH_DIR / "fig1_2105_convergence.pdf")
    if 2 in figs and d123 is not None:
        summary["fig2"] = plot_fig2(d123, BENCH_DIR / "fig2_2105_benchmark.pdf")
    if 3 in figs and d123 is not None:
        summary["fig3"] = plot_fig3(d123, BENCH_DIR / "fig3_2105_spinspin.pdf")
    if 4 in figs and d4 is not None:
        summary["fig4"] = plot_fig4(d4, d5, BENCH_DIR / "fig4_2105_k1_collapse.pdf")
    if 5 in figs and d5 is not None:
        summary["fig5"] = plot_fig5(d5, BENCH_DIR / "fig5_2105_entropy.pdf")
    if 6 in figs and d67 is not None:
        summary["fig6"] = plot_fig6(d67, BENCH_DIR / "fig6_2105_2ck_ku.pdf")
    if 7 in figs and d67 is not None:
        summary["fig7"] = plot_fig7(d67, BENCH_DIR / "fig7_2105_2ck_xi.pdf")

    print("\n=== Converting PDFs -> WebP ===")
    render_webp_assets()

    summary_path = DATA_DIR / "summary_metrics.json"
    if summary_path.exists() and len(figs) < 7:
        prev = json.loads(summary_path.read_text(encoding="utf-8"))
        prev.update(summary)
        summary = prev
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved summary -> {summary_path}")
    print(json.dumps(summary, indent=2))
    print(f"Total elapsed: {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
