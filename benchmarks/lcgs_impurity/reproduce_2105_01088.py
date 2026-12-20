r"""Figures 1-7 of Boutin & Bauer (arXiv:2105.01088, PRR 3, 033188, 2021).

S. Boutin and B. Bauer, *Quantum impurity models using superpositions of fermionic
Gaussian states: Practical methods and applications*, Phys. Rev. Research **3**, 033188
(2021). The comparison with the published figures lives in the benchmark record.

- Figs. 1-3: SIAM rank growth with ``minimize_gaussian_sum(..., strategy="boutin_bauer")``,
  the E(delta_H^2) extrapolation, and an unfolded two-site DMRG reference (``gaussianx.tn``).
- Fig. 4: screening cloud with a Wilson tail and its scaling collapse.
- Fig. 5: Rényi-2 entropy (``gaussian_sum_renyi2_entropy``).
- Figs. 6-7: symmetric two-channel Kondo correlations.

Usage::

    # Default sizes (L = 40 for Figs. 1-3), all figures, about 15 minutes on two cores.
    python benchmarks/lcgs_impurity/reproduce_2105_01088.py

    # Redraw from data_2105/ (needs pdftoppm for the WebP copies).
    python benchmarks/lcgs_impurity/reproduce_2105_01088.py --plot-only --figs 1 2 3

    # Published sizes (--cluster; 2CK 2L = 200 of the published 400, R = 25). Figs. 1-3 at L = 500 run as
    # separate jobs, one per iteration budget (shards 0-5, about 11 h on one core for the largest) plus the
    # DMRG scan; each checkpoints under data_2105/figs123_L500/ and resumes. The last command assembles
    # the fit and draws the figures.
    python benchmarks/lcgs_impurity/reproduce_2105_01088.py --cluster --stage sgs --shard 0
    python benchmarks/lcgs_impurity/reproduce_2105_01088.py --cluster --stage dmrg
    python benchmarks/lcgs_impurity/reproduce_2105_01088.py --cluster --figs 1 2 3
    python benchmarks/lcgs_impurity/reproduce_2105_01088.py --cluster --figs 4 5 6 7

    # Seed check of Figs. 1-3: shard k on the rotation seed of shard k + 3 (files *_seed3*), then
    # assemble figs123_L500_seed3.nc; figures and summary_metrics.json stay on seed 0.
    python benchmarks/lcgs_impurity/reproduce_2105_01088.py --cluster --stage sgs --shard 0 --seed-shift 3
    python benchmarks/lcgs_impurity/reproduce_2105_01088.py --cluster --figs 1 2 3 --seed-shift 3
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import scipy.optimize as spopt

import gaussianx as ng
from gaussianx import tn
from gaussianx.experiment import Config, Run, cache_or_run, read_arrays, write_arrays
from gaussianx.minimizers import minimize_gaussian_sum
from gaussianx.models import lcgs_impurity
from gaussianx.observable.entanglement import gaussian_sum_renyi2_profile
from gaussianx.results import SolveResult
from gaussianx.operator import (
    Hubbard,
    contraction,
    fermion_density_density_word,
    fermion_quadratic_word,
)
from gaussianx.vqs import GaussianSum, SpinSlater


BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
DATA_DIR = BENCH_DIR / "data_2105"
ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "benchmarks" / "boutin_bauer_2021_impurity"

# Dimension names of the assembled figure caches. Each scan runs over its couplings (`ug_list`
# or `g_list`); "site" is the chain site, "dmrg_run" every DMRG run including the reference,
# and "weak" the weak couplings `weak_idx` of the two-channel collapse. Arrays left out are scalars.
_GRID_123 = ("n_list", "R_vals")
_UG, _G = ("ug_list",), ("g_list",)
_RECORD = ("steps_all", "residual_all", "converged_all")
DIMS = {
    "figs123": {
        "R_vals": ("R_vals",),
        "n_list": ("n_list",),
        **{name: _GRID_123 for name in ("E_grid", "var_grid", "sgs_wall", "steps_grid", "residual_grid", "converged_grid")},
        "dmrg_bonds": ("dmrg_bonds",),
        "dmrg_E": ("dmrg_bonds",),
        **{f"dmrg_{name}": ("dmrg_run",) for name in ("wall", "max_bond", "converged")},
        "sgs_plot_ranks": ("sgs_plot_ranks",),
        "dmrg_plot_bonds": ("dmrg_plot_bonds",),
    },
    "fig4": {
        **{name: _UG for name in ("ug_list", "E_all", "Sig_end", "xi_01", "xi_K", *_RECORD)},
        "C_all": ("ug_list", "site"),
        "r_odd": ("r_odd",),
    },
    "fig5": {
        **{name: _UG for name in ("ug_list", "xi_KS_unit", *_RECORD)},
        "full_ugs": ("full_ugs",),
        **{name: ("l_all",) for name in ("l_all", "S2_free", "S2_free_U")},
        **{name: ("ug_list", "l_all") for name in ("S2_raw", "S2_U", "S_imp_over_ln2")},
        "l_col": ("l_col",),
    },
    "figs67": {
        **{name: _G for name in ("g_list", "E_all", "n0_all", *_RECORD)},
        "r_vals": ("r_vals",),
        **{name: ("g_list", "r_vals") for name in ("K_all", "K_U_all", "K_2kf_all")},
        "weak_idx": ("weak",),
        "xi_2ck": ("weak",),
        "r_col": ("r_col",),
    },
}


def _figs123_dims(names) -> dict[str, tuple[str, ...]]:
    """Dimension names of a Figs. 1-3 cache, whose correlation functions `C_*` depend on the plotted ranks and bonds."""
    return DIMS["figs123"] | {name: ("site",) for name in names if name.startswith("C_")}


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
    dmrg_sweeps: int = 10  # cap in full sweeps; a bond dimension that reaches it is flagged unconverged
    dmrg_tol: float = 1.0e-10  # absolute energy change between half-sweeps
    siam_chunk: int = 16  # branch pairs per batch; bounds memory (about 0.5 GB per pair at L = 500)
    fit_threshold: float = 4.0e-5  # E(delta_H^2) fit window; the paper uses 2e-5
    siam_seed_shift: int = 0  # shard k takes the rotation seed of shard k + shift (seed-sensitivity rerun)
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
        # DMRG is the paper's reference method, recomputed only where it is cheap (about an
        # hour on one core); the published m = 600-3000 runs are not repeated.
        dmrg_bonds=(32, 48, 64, 96, 128),
        dmrg_plot_bonds=(64, 96, 128),
        dmrg_ref_bond=128,
        dmrg_tol=1.0e-9,
        siam_chunk=4,
        fit_threshold=2.0e-5,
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
        tck_L_ch=100,  # total 2L = 200 sites; the published 2L = 400 costs > 400 s per step on 8 cores
        tck_R=25,
        tck_init_steps=350,
        tck_cont_steps=220,
    )


# ---------------------------------------------------------------------------
# Hamiltonian builders & GaussianSum state seeding / rank expansion
# ---------------------------------------------------------------------------


def siam_expand_by_one(
    prev: GaussianSum,
    rng: np.random.Generator,
    *,
    scale: float = 0.35,
    win: int = 16,
) -> GaussianSum:
    """Grow SIAM GaussianSum rank by 1 (Sec. III.C): spin-flip at R=1->2, localized SO(win) for R>=2."""
    m = prev.n_branches
    branches = [prev.branch(i) for i in range(m)]
    if m == 1:
        b0 = branches[0]
        nb = SpinSlater(down=b0.up, up=b0.down)
    else:
        parent = branches[int(np.argmax(np.abs(np.asarray(prev.coeffs))))]
        nb = lcgs_impurity.rotated_branch(parent, rng, scale=scale, win=win)
    branches.append(nb)
    return GaussianSum.from_branches(jnp.ones((m + 1,), dtype=jnp.float64), branches)


# ---------------------------------------------------------------------------
# Compiled gaussianx solvers (compiled once per (L, R), reused across couplings/n)
# ---------------------------------------------------------------------------


_SIAM_SOLVER_CACHE: dict[tuple[int, int, bool, bool, int | None], Any] = {}


def pair_chunk(R: int, chunk: int = 16) -> int | None:
    """Branch pairs evaluated at once: `chunk` of the R^2 pairs, or all of them when they fit in one chunk."""
    return chunk if R * R > chunk else None


def get_siam_solver(
    L: int, R: int, *, with_var: bool = True, with_corr: bool = True, chunk: int = 16
):
    chunk = pair_chunk(R, chunk)
    key = (int(L), int(R), bool(with_var), bool(with_corr), chunk)
    if key not in _SIAM_SOLVER_CACHE:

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
                contraction.energy_variance(H, sol.value, chunk_size=chunk)
                if with_var
                else jnp.asarray(0.0, dtype=jnp.float64)
            )
            C_r = (
                contraction.spin_spin_correlations(sol.value, source_site=0, chunk_size=chunk)
                if with_corr
                else jnp.zeros((L,), dtype=jnp.float64)
            )
            return sol.value, sol.objective, var, C_r, sol.steps, sol.residual, sol.converged

        _SIAM_SOLVER_CACHE[key] = _solve
    return _SIAM_SOLVER_CACHE[key]


def siam_staged_seed(
    tm: np.ndarray, U_j: jax.Array, R: int, rng: np.random.Generator, ladder: tuple[int, ...], final_steps: int
) -> GaussianSum:
    """Grow a SIAM state from the UHF seed through the ranks in `ladder` to R (70 steps per rank, `final_steps` at R)."""
    st = lcgs_impurity.siam_seed(tm)
    for r_st in [r for r in ladder if r < R] + [R]:
        while st.n_branches < r_st:
            st = siam_expand_by_one(st, rng, scale=0.35, win=16)
        solver_r = get_siam_solver(tm.shape[0], r_st, with_var=False, with_corr=False)
        st, E_st, *_ = solver_r(
            jnp.asarray(tm), U_j, st, jnp.asarray(final_steps if r_st == R else 70, dtype=jnp.int32)
        )
        jax.block_until_ready(E_st)
    return st


def siam_shape_like(tm: np.ndarray, R: int) -> GaussianSum:
    """An unoptimized R-branch SIAM state, only as the structure for loading checkpoints."""
    st, rng = lcgs_impurity.siam_seed(tm), np.random.default_rng(0)
    while st.n_branches < R:
        st = siam_expand_by_one(st, rng, scale=0.35, win=16)
    return st


class SiamRefStage(Config):
    L: int


class SgsShardStage(Config):
    L: int
    R_max: int
    n_it: int
    seed_idx: int
    plot_ranks: tuple[int, ...]


class DmrgStage(Config):
    L: int
    bonds: tuple[int, ...]
    plot_bonds: tuple[int, ...]
    ref_bond: int
    sweeps: int
    tol: float


class Fig4SweepStage(Config):
    L_uni: int
    L_wilson: int
    lam: float
    R: int
    ug_list: tuple[float, ...]
    steps: int


class Fig5SweepStage(Config):
    L: int
    R: int
    ug_list: tuple[float, ...]
    full_ugs: tuple[float, ...]
    collapse_lmax: int
    steps: int


class Figs67SweepStage(Config):
    L_ch: int
    R: int
    g_list: tuple[float, ...]
    init_steps: int
    cont_steps: int


def _pack_rng(rng: np.random.Generator) -> np.ndarray:
    """Pack a PCG64 generator state into a fixed-shape `(6,)` uint64 array for `Run.checkpointed`."""
    s = rng.bit_generator.state
    st, inc = int(s["state"]["state"]), int(s["state"]["inc"])
    mask = (1 << 64) - 1
    return np.array(
        [st & mask, st >> 64, inc & mask, inc >> 64, int(s["has_uint32"]), int(s["uinteger"])],
        dtype=np.uint64,
    )


def _unpack_rng(arr: np.ndarray) -> np.random.Generator:
    """Restore a PCG64 generator packed by `_pack_rng`."""
    vals = [int(v) for v in arr]
    rng = np.random.default_rng()
    rng.bit_generator.state = {
        "bit_generator": "PCG64",
        "state": {"state": vals[0] | (vals[1] << 64), "inc": vals[2] | (vals[3] << 64)},
        "has_uint32": vals[4],
        "uinteger": vals[5],
    }
    return rng


def _pack_mps(mps: Any, max_bond: int) -> tuple[np.ndarray, np.ndarray]:
    """Pack a real `quimb` MPS into fixed-shape padded site tensors and bond dimensions."""
    arrs = tn.extract_mps_arrays(mps)
    n_sites = len(arrs)
    data = np.zeros((n_sites, max_bond, 2, max_bond), dtype=np.float64)
    bonds = np.ones(n_sites + 1, dtype=np.int32)
    for k, arr in enumerate(arrs):
        bl, d, br = arr.shape
        bonds[k], bonds[k + 1] = bl, br
        data[k, :bl, :d, :br] = arr
    return data, bonds


def _unpack_mps(data: np.ndarray, bonds: np.ndarray) -> Any:
    """Restore a `quimb` MPS packed by `_pack_mps`."""
    import quimb.tensor as qtn

    n_sites = data.shape[0]
    arrs = []
    for k in range(n_sites):
        arr = data[k, : int(bonds[k]), :, : int(bonds[k + 1])]
        if k == 0:
            arr = arr[0]
        elif k == n_sites - 1:
            arr = arr[:, :, 0]
        arrs.append(arr)
    return qtn.MatrixProductState(arrs, shape="lpr")


def _cleanup_empty_dir(path: Path) -> None:
    try:
        path.rmdir()
    except OSError:
        pass


def _update_row(state: dict[str, Any], idx: Any, updates: dict[str, Any], **scalars: Any) -> dict[str, Any]:
    """Return a copy of `state` with each array in `updates` updated at index `idx`, plus `scalars`."""
    out = dict(state)
    for key, val in updates.items():
        arr = state[key].copy()
        arr[idx] = val
        out[key] = arr
    out.update(scalars)
    return out


_TCK_SOLVER_CACHE: dict[tuple[int, int], Any] = {}


def get_tck_solver(L_ch: int, R: int, t: float = 0.5):
    key = (int(L_ch), int(R))
    if key not in _TCK_SOLVER_CACHE:
        n_sites = 2 * L_ch
        t_j = jnp.asarray(lcgs_impurity.two_channel_kondo_hopping(L_ch, t=t))
        n0_op = fermion_quadratic_word(jnp.zeros((n_sites, n_sites)).at[0, 0].set(1.0))
        chunk = 16 if R * R > 16 else None

        @jax.jit
        def _solve(J_val: jax.Array, init_st: GaussianSum, max_steps: jax.Array):
            H = lcgs_impurity.two_channel_kondo(t_j, J_val)
            sol = minimize_gaussian_sum(
                H,
                init_st,
                strategy="boutin_bauer",
                max_steps=max_steps,
                tol=1.0e-9,
                lr=0.25,
                chunk_size=chunk,
            )
            C_r = contraction.spin_spin_correlations(sol.value, source_site=0, chunk_size=chunk)
            n0_v = sol.value.expect(n0_op)
            return sol.value, sol.objective, C_r, n0_v, sol.steps, sol.residual, sol.converged

        _TCK_SOLVER_CACHE[key] = _solve
    return _TCK_SOLVER_CACHE[key]


# ---------------------------------------------------------------------------
# Unfolded 2-site DMRG reference for SIAM (Figs. 2a and 3): gaussianx.tn + quimb DMRG2
# ---------------------------------------------------------------------------


def _siam_unfolded_mpo(t_mat: np.ndarray, U: float) -> Any:
    """SIAM MPO on the unfolded spin-orbital chain [dn(L-1)..dn(0), up(0)..up(L-1)] (d=2)."""
    L = t_mat.shape[0]
    V = np.zeros((2 * L, 2 * L), dtype=np.float64)
    V[0, L] = V[L, 0] = U
    H = fermion_quadratic_word(jnp.asarray(np.kron(np.eye(2), t_mat))) + fermion_density_density_word(
        jnp.asarray(V)
    )
    order = [*range(L - 1, -1, -1), *range(L, 2 * L)]
    return tn.build_mpo(H, [tn.SpinlessFermionSite()] * (2 * L), site_order=order)


def _dmrg_sweep(
    mps: Any, H_mpo: Any, max_bond: int, n_sweeps: int, eig_tol: float, tol: float
) -> SolveResult:
    """Warm-started DMRG2 at fixed bond dimension; one sweep is a right-then-left pass."""
    return tn.solve_dmrg2(
        H_mpo,
        max_bond=max_bond,
        cutoffs=1.0e-14,
        tol=tol,
        p0=mps,
        max_sweeps=2 * n_sweeps,
        local_eig_tol=eig_tol,
    )


def _mps_siam_correlations(psi: Any, L: int) -> np.ndarray:
    """Exact <S_0 . S_r> for r = 0..L-1 from unfolded SIAM MPS via `tn.MPSTransfer`."""
    site = tn.SpinlessFermionSite()
    n_op = np.asarray(site.op("n"), dtype=np.float64)
    Z_op = np.asarray(site.op("F"), dtype=np.float64)
    cd = np.asarray(site.op("c_dag"), dtype=np.float64)
    c = np.asarray(site.op("c"), dtype=np.float64)

    T = tn.MPSTransfer.from_mps(psi)
    R_dd = T.step_right(T.right[L], L - 1, n_op)
    R_up0 = T.step_right(T.right[L + 1], L, n_op)
    n_dn0 = float(np.real(np.sum(T.left[L - 1] * R_dd)))
    n_up0 = float(np.real(np.sum(T.left[L] * R_up0)))

    # Right-half density pairs <n_{L-1} n_q> and <n_L n_q> for q >= L in O(L m^3) via MPSTransfer.pairs.
    W = np.zeros((2, 2 * L), dtype=np.float64)
    W[0, L - 1] = 1.0
    W[1, L] = 1.0
    nn_right = np.real(T.pairs([n_op], [n_op], weights=W)[:, 0, 0])
    n_dn0_up0 = float(nn_right[0, L])

    C = np.zeros(L, dtype=np.float64)
    C[0] = 0.75 * (n_dn0 + n_up0 - 2.0 * n_dn0_up0)
    if L == 1:
        return C

    e_ud = nn_right[0, L + 1 :]
    e_uu = nn_right[1, L + 1 :]

    # Left-half density pairs <n_{L-1-r} n_{L-1}> and <n_{L-1-r} n_L> in O(L m^3) via step_right.
    R_n = np.stack([R_dd, T.step_right(R_up0, L - 1)])
    e_dd = np.empty(L - 1, dtype=np.float64)
    e_du = np.empty(L - 1, dtype=np.float64)
    for r in range(1, L):
        jd = L - 1 - r
        e_dd[r - 1], e_du[r - 1] = np.real(
            np.einsum("ij,kij->k", T.left[jd], T.step_right(R_n, jd, n_op))
        )
        if jd > 0:
            R_n = T.step_right(R_n, jd)

    # 4-site spin-flip term <S_0^+ S_r^-> = -<(c^\dag_{jd} Z...Z c_{L-1})(c^\dag_L Z...Z c_{ju})>
    # across bond L, swept in memory-bounded batches via step_left and step_right.
    chi = max(max(a.shape[0], a.shape[2]) for a in T.bra)
    block = max(1, (1 << 27) // (max(1, chi * chi) * T.dtype.itemsize))
    e_pm = np.empty(L - 1, dtype=np.float64)
    for r0 in range(1, L, block):
        r1 = min(L, r0 + block)
        E_h: np.ndarray | None = None
        for k in range(L - r1, L - 1):
            if E_h is not None:
                E_h = T.step_left(E_h, k, Z_op)
            if k <= L - 1 - r0:
                new = T.step_left(T.left[k], k, cd)[None]
                E_h = new if E_h is None else np.concatenate([E_h, new], axis=0)
        assert E_h is not None
        ml_hc = T.step_left(E_h, L - 1, c)[::-1]

        R_h: np.ndarray | None = None
        for k in range(L + r1 - 1, L, -1):
            if R_h is not None:
                R_h = T.step_right(R_h, k, Z_op)
            if k >= L + r0:
                new = T.step_right(T.right[k + 1], k, c)[None]
                R_h = new if R_h is None else np.concatenate([R_h, new], axis=0)
        assert R_h is not None
        mr_hc = T.step_right(R_h, L, cd)[::-1]
        e_pm[r0 - 1 : r1 - 1] = -np.real(np.einsum("rij,rij->r", ml_hc, mr_hc))

    C[1:] = 0.25 * (e_uu + e_dd - e_ud - e_du) + e_pm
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


def _figs123_dir(cfg: ReproConfig) -> Path:
    """Per-shard results of Figs. 1-3: one `experiment.Run` per iteration budget n, one for the DMRG scan."""
    return DATA_DIR / f"figs123_L{cfg.siam_L}"


def _seed_tag(cfg: ReproConfig) -> str:
    """File-name suffix of a seed-shifted rank growth; the DMRG scan and rank-1 states are shared."""
    return f"_seed{cfg.siam_seed_shift}" if cfg.siam_seed_shift else ""


def _sgs_plot_ranks(cfg: ReproConfig) -> tuple[int, ...]:
    return tuple(r for r in dict.fromkeys((1, 4, 8, cfg.siam_R_max)) if r <= cfg.siam_R_max)


def siam_reference(cfg: ReproConfig, force: bool = False) -> dict[str, Any]:
    """Rank-1 states of Figs. 1-3, computed once and shared by all shards.

    The paramagnetic RHF saddle is the published R = 1 point (var = U^2/16, C^e(r) = 0,
    Sigma(L-1) = 0); the lower spin-broken UHF minimum seeds the rank growth.
    """
    L = cfg.siam_L
    t_mat, U_vec, _ = lcgs_impurity.siam_chain(L, U=1.0, u_over_gamma=5.0, t=1.0)
    like = lcgs_impurity.siam_seed(t_mat)

    def _compute(_run: Run):
        t_j, U_j = jnp.asarray(t_mat), jnp.asarray(U_vec)
        H = Hubbard(t_j, U_j)
        t_rhf = t_mat.copy()
        t_rhf[0, 0] = 0.0
        U_rhf = jnp.asarray(np.linalg.eigh(t_rhf)[1][:, : L // 2])
        st_rhf = GaussianSum.from_branches(jnp.ones((1,)), [SpinSlater(down=U_rhf, up=U_rhf)])
        solve1 = get_siam_solver(L, 1, with_var=True, with_corr=False, chunk=cfg.siam_chunk)
        st_uhf, E_uhf, var_uhf, _, _, _, uhf_ok = solve1(
            t_j, U_j, like, jnp.asarray(200, dtype=jnp.int32)
        )
        if not bool(uhf_ok):
            raise RuntimeError(f"UHF seed did not converge in 200 steps at L = {L}")
        C_rhf = np.asarray(contraction.spin_spin_correlations(st_rhf, source_site=0))
        metrics = {
            "E_rhf": float(st_rhf.expect(H)),
            "var_rhf": float(contraction.energy_variance(H, st_rhf)),
            "E_uhf": float(E_uhf),
            "var_uhf": float(var_uhf),
        }
        print(
            f"  RHF R=1 (saddle): E={metrics['E_rhf']:.8f}, var={metrics['var_rhf']:.6f}, "
            f"max|Ce|={np.max(np.abs(C_rhf[2::2])):.2e}\n"
            f"  UHF R=1 (min):    E={metrics['E_uhf']:.8f}, var={metrics['var_uhf']:.3e}"
        )
        return metrics, {"C_rhf": C_rhf}, jax.device_get(st_uhf)

    run = cache_or_run(
        SiamRefStage(L=L),
        _compute,
        root=_figs123_dir(cfg),
        force=force,
        state_like=like,
    )
    return {**run.metrics, "C_rhf": run.load_arrays()["C_rhf"], "st_uhf": run.load_state(like)}


def sgs_sequence(cfg: ReproConfig, ni: int, force: bool = False) -> dict[str, Any]:
    """Rank growth R = 2..R_max from the UHF state with n_list[ni] steps per rank (Sec. III C).

    Checkpointed after every rank via `experiment.Run.checkpointed`, so a resubmitted job resumes at
    the next rank.
    """
    L, R_max, n_it = cfg.siam_L, cfg.siam_R_max, cfg.siam_n_list[ni]
    seed_idx = (ni + cfg.siam_seed_shift) % len(cfg.siam_n_list)
    plot_ranks = _sgs_plot_ranks(cfg)
    plot_gt1 = tuple(r for r in plot_ranks if r > 1)
    stage = SgsShardStage(L=L, R_max=R_max, n_it=n_it, seed_idx=seed_idx, plot_ranks=plot_ranks)

    def _compute(run: Run):
        if force:
            run.state_path("checkpoint.eqx").unlink(missing_ok=True)
        ref = siam_reference(cfg)
        t_mat, U_vec, _ = lcgs_impurity.siam_chain(L, U=1.0, u_over_gamma=5.0, t=1.0)
        t_j, U_j = jnp.asarray(t_mat), jnp.asarray(U_vec)
        st_uhf = ref["st_uhf"]
        k_occ = int(st_uhf.branches.down.shape[2])

        coeffs0 = np.zeros((R_max,), dtype=np.float64)
        down0 = np.zeros((R_max, L, k_occ), dtype=np.float64)
        up0 = np.zeros((R_max, L, k_occ), dtype=np.float64)
        coeffs0[:1] = np.asarray(st_uhf.coeffs)
        down0[:1] = np.asarray(st_uhf.branches.down)
        up0[:1] = np.asarray(st_uhf.branches.up)

        E0 = np.zeros(R_max, dtype=np.float64)
        var0 = np.zeros(R_max, dtype=np.float64)
        # The published R = 1 point is the paramagnetic RHF saddle; growth starts from UHF.
        E0[0], var0[0] = ref["E_rhf"], max(ref["var_rhf"], 1.0e-15)
        init = {
            "R": np.int32(1),
            "coeffs": coeffs0,
            "down": down0,
            "up": up0,
            "rng": _pack_rng(np.random.default_rng(100 + 37 * seed_idx)),
            "E": E0,
            "var": var0,
            "wall": np.zeros(R_max, dtype=np.float64),
            "steps": np.zeros(R_max, dtype=np.int32),
            "residual": np.zeros(R_max, dtype=np.float64),
            "converged": np.zeros(R_max, dtype=bool),
            "C_plot": np.zeros((len(plot_gt1), L), dtype=np.float64),
        }

        def advance(state: dict[str, Any]) -> dict[str, Any]:
            R_prev = int(state["R"])
            R = R_prev + 1
            rng = _unpack_rng(state["rng"])
            st_prev = GaussianSum(
                coeffs=jnp.asarray(state["coeffs"][:R_prev]),
                branches=SpinSlater(
                    down=jnp.asarray(state["down"][:R_prev]),
                    up=jnp.asarray(state["up"][:R_prev]),
                ),
            )
            t0 = time.perf_counter()
            st_cur = siam_expand_by_one(st_prev, rng, scale=0.35, win=16)
            solver_R = get_siam_solver(L, R, with_var=True, with_corr=False, chunk=cfg.siam_chunk)
            # A fixed budget of n steps per rank is the paper's protocol (Sec. III C): these points are not
            # meant to converge, E* comes from the E(delta_H^2) extrapolation, so each energy is saved
            # with its exact variance; steps, residual and converged are kept only as diagnostics.
            st_cur, E_R, v_R, _, steps_R, res_R, conv_R = solver_R(
                t_j, U_j, st_cur, jnp.asarray(n_it, dtype=jnp.int32)
            )
            wall_R = time.perf_counter() - t0
            e_val, v_val = float(E_R), max(float(v_R), 1.0e-15)
            updates: dict[str, Any] = {
                "E": e_val,
                "var": v_val,
                "wall": wall_R,
                "steps": int(steps_R),
                "residual": float(res_R),
                "converged": bool(conv_R),
            }
            extras: dict[str, Any] = {"R": np.int32(R), "rng": _pack_rng(rng)}
            if R in plot_gt1:
                c_plot = state["C_plot"].copy()
                c_plot[plot_gt1.index(R)] = np.asarray(
                    contraction.spin_spin_correlations(
                        st_cur, source_site=0, chunk_size=pair_chunk(R, cfg.siam_chunk)
                    )
                )
                extras["C_plot"] = c_plot
            for key, src in (("coeffs", st_cur.coeffs), ("down", st_cur.branches.down), ("up", st_cur.branches.up)):
                buf = state[key].copy()
                buf[:R] = np.asarray(src)
                extras[key] = buf
            print(f"  n={n_it:3d} R={R:2d}: E={e_val:.8f}, var={v_val:.2e} ({wall_R:.1f}s)", flush=True)
            return _update_row(state, R - 1, updates, **extras)

        state = run.checkpointed(init, advance, lambda s: int(s["R"]) >= R_max)
        arrays = {k: state[k] for k in ("E", "var", "wall", "steps", "residual", "converged")}
        arrays |= {f"C_sgs_R{r}": state["C_plot"][i] for i, r in enumerate(plot_gt1)}
        metrics = {"E_final": float(state["E"][-1]), "var_final": float(state["var"][-1])}
        return metrics, arrays

    run = cache_or_run(stage, _compute, root=_figs123_dir(cfg), force=force)
    return run.load_arrays()


def dmrg_scan(cfg: ReproConfig, force: bool = False) -> dict[str, Any]:
    """Unfolded 2-site DMRG reference of Figs. 2(a) and 3, warm-started in increasing m.

    Checkpointed (state and MPS) after every bond dimension via `experiment.Run.checkpointed`.
    """
    L = cfg.siam_L
    bonds = list(cfg.dmrg_bonds)
    if cfg.dmrg_ref_bond > max(bonds):
        bonds.append(cfg.dmrg_ref_bond)
    plot_bonds = tuple(m for m in cfg.dmrg_plot_bonds if m in bonds)
    stage = DmrgStage(
        L=L,
        bonds=tuple(bonds),
        plot_bonds=plot_bonds,
        ref_bond=cfg.dmrg_ref_bond,
        sweeps=cfg.dmrg_sweeps,
        tol=cfg.dmrg_tol,
    )

    def _compute(run: Run):
        if force:
            run.state_path("checkpoint.eqx").unlink(missing_ok=True)
        t_mat, U_vec, _ = lcgs_impurity.siam_chain(L, U=1.0, u_over_gamma=5.0, t=1.0)
        W_mpo = _siam_unfolded_mpo(t_mat, float(U_vec[0]))
        bond_cap = max(max(bonds), 8)
        mps_data0, mps_bonds0 = _pack_mps(tn.random_mps([2] * (2 * L), bond_dim=8, seed=123), bond_cap)
        init = {
            "done": np.int32(0),
            "E": np.zeros(len(bonds), dtype=np.float64),
            "wall": np.zeros(len(bonds), dtype=np.float64),
            "max_bond": np.zeros(len(bonds), dtype=np.int32),
            "converged": np.zeros(len(bonds), dtype=bool),
            "C_plot": np.zeros((len(plot_bonds), L), dtype=np.float64),
            "mps_data": mps_data0,
            "mps_bonds": mps_bonds0,
        }

        def advance(state: dict[str, Any]) -> dict[str, Any]:
            bi = int(state["done"])
            m_bond = bonds[bi]
            t_d = time.perf_counter()
            eig_tol = 1.0e-10 if m_bond == cfg.dmrg_ref_bond else 1.0e-9
            mps_in = _unpack_mps(state["mps_data"], state["mps_bonds"])
            res = _dmrg_sweep(mps_in, W_mpo, m_bond, cfg.dmrg_sweeps, eig_tol, cfg.dmrg_tol)
            E_m, mps, conv = res.objective, res.value, res.converged
            msg = f"  DMRG m={m_bond:4d}: E={E_m:.10f}{'' if conv else ' (sweep cap reached)'}"
            C_plot = state["C_plot"].copy()
            if m_bond in plot_bonds:
                C_m = _mps_siam_correlations(mps, L)
                C_plot[plot_bonds.index(m_bond)] = C_m
                msg += (
                    f", Sig={1.0 + float(np.sum(C_m[1:])) / float(C_m[0]):.2e}, "
                    f"min(Ce)={float(np.min(C_m[2::2])):+.2e}"
                )
            wall_b = time.perf_counter() - t_d
            mb = mps.max_bond()
            mps_data, mps_bonds = _pack_mps(mps, bond_cap)
            print(f"{msg} (max bond {mb}, {wall_b:.1f}s)", flush=True)
            return _update_row(
                state,
                bi,
                {"E": E_m, "wall": wall_b, "max_bond": mb, "converged": conv},
                done=np.int32(bi + 1),
                C_plot=C_plot,
                mps_data=mps_data,
                mps_bonds=mps_bonds,
            )

        state = run.checkpointed(init, advance, lambda s: int(s["done"]) >= len(bonds))
        arrays = {
            "bonds": np.asarray(bonds, dtype=np.int32),
            "E": state["E"],
            "wall": state["wall"],
            "max_bond": state["max_bond"],
            "converged": state["converged"],
        }
        arrays |= {f"C_dmrg_m{m}": state["C_plot"][i] for i, m in enumerate(plot_bonds)}
        metrics = {"E_ref": float(state["E"][-1]), "ref_bond": int(bonds[-1])}
        return metrics, arrays

    run = cache_or_run(stage, _compute, root=_figs123_dir(cfg), force=force)
    return run.load_arrays()


def compute_figs123(cfg: ReproConfig, force: bool = False) -> dict[str, Any]:
    """Assemble SIAM L=siam_L, U/Gamma=5 convergence (Fig. 1), DMRG (Fig. 2a), and C(r) (Fig. 3).

    Missing shards (`siam_reference`, one `sgs_sequence` per n, `dmrg_scan`) are computed in-process;
    on a cluster run them as separate jobs with `--stage sgs --shard k` and `--stage dmrg` first.
    """
    cache_path = DATA_DIR / f"figs123_L{cfg.siam_L}{_seed_tag(cfg)}.nc"
    if cache_path.exists() and not force:
        print(f"[Figs 1-3] Loading cached {cache_path}")
        return read_arrays(cache_path, as_dict=True)

    L, n_list = cfg.siam_L, cfg.siam_n_list
    print(f"=== [Figs 1-3] SIAM L={L}, U=t=1, U/Gamma=5, R=1..{cfg.siam_R_max}, n={n_list} ===")
    shared_force = force and not cfg.siam_seed_shift  # a seed check reuses the rank-1 states and DMRG scan
    ref = siam_reference(cfg, force=shared_force)
    seqs = [sgs_sequence(cfg, ni, force=force) for ni in range(len(n_list))]
    E_grid = np.stack([s["E"] for s in seqs])
    var_grid = np.stack([s["var"] for s in seqs])

    # Linear extrapolation E_0(delta_H^2) -> E* on points with smallest variance
    all_v = var_grid.ravel()
    all_e = E_grid.ravel()
    thresh = cfg.fit_threshold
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

    print(f"=== [Figs 2a & 3] Unfolded 2-site DMRG on SIAM L={L}, bonds={cfg.dmrg_bonds} ===")
    dm = dmrg_scan(cfg, force=shared_force)
    n_bonds = len(cfg.dmrg_bonds)
    E_dmrg_ref = float(dm["E"][-1])
    print(f"  DMRG ref m={int(dm['bonds'][-1])}: E={E_dmrg_ref:.8f}, |E* - E_ref|={abs(E_star - E_dmrg_ref):.2e}")

    sgs_plot_ranks = _sgs_plot_ranks(cfg)
    out: dict[str, Any] = {
        "L": np.asarray(L),
        "R_vals": np.arange(1, cfg.siam_R_max + 1, dtype=np.int32),
        "n_list": np.asarray(n_list, dtype=np.int32),
        "E_grid": E_grid,
        "var_grid": var_grid,
        "sgs_wall": np.stack([s["wall"] for s in seqs]),
        # Optimizer record per (n, R); shards from before it was kept lack it. R = 1 is the RHF saddle.
        **{f"{k}_grid": np.stack([s[k] for s in seqs]) for k in ("steps", "residual", "converged") if all(k in s for s in seqs)},
        "E_rhf": np.asarray(ref["E_rhf"]),
        "var_rhf": np.asarray(ref["var_rhf"]),
        "E_uhf": np.asarray(ref["E_uhf"]),
        "var_uhf": np.asarray(ref["var_uhf"]),
        "E_star": np.asarray(E_star),
        "sigma_E_star": np.asarray(sigma_E_star),
        "slope_fit": np.asarray(slope_fit),
        "fit_thresh": np.asarray(thresh),
        "dmrg_bonds": dm["bonds"][:n_bonds],
        "dmrg_E": dm["E"][:n_bonds],
        "dmrg_wall": dm["wall"],
        "dmrg_max_bond": dm["max_bond"],
        "dmrg_converged": dm["converged"],
        "E_dmrg_ref": np.asarray(E_dmrg_ref),
        "dmrg_ref_bond": dm["bonds"][-1],
        "sgs_plot_ranks": np.asarray(sgs_plot_ranks, dtype=np.int32),
        "dmrg_plot_bonds": np.asarray(cfg.dmrg_plot_bonds, dtype=np.int32),
        "C_sgs_R1": ref["C_rhf"],
    }
    out |= {f"C_sgs_R{r}": seqs[-1][f"C_sgs_R{r}"] for r in sgs_plot_ranks if r > 1}
    out |= {f"C_dmrg_m{m}": dm[f"C_dmrg_m{m}"] for m in cfg.dmrg_plot_bonds}
    write_arrays(cache_path, out, _figs123_dims(out))
    return out


def compute_fig4(cfg: ReproConfig, force: bool = False) -> dict[str, Any]:
    """Compute SIAM + Wilson tail spin-spin correlations across 1/Gamma = 1..10 (Fig. 4)."""
    cache_path = DATA_DIR / f"fig4_L{cfg.fig4_L_uni}_W{cfg.fig4_L_wilson}_R{cfg.fig4_R}.nc"
    if cache_path.exists() and not force:
        print(f"[Fig 4] Loading cached {cache_path}")
        return read_arrays(cache_path, as_dict=True)

    L_uni, L_w, lam, R = cfg.fig4_L_uni, cfg.fig4_L_wilson, cfg.fig4_lambda, cfg.fig4_R
    L_tot = L_uni + L_w
    ug_list = cfg.fig4_ug_list
    print(f"=== [Fig 4] SIAM L={L_uni}+L_W={L_w} (lam={lam}), R={R}, U/Gamma={ug_list} ===")

    n_u = len(ug_list)
    tm5, U_vec, _ = lcgs_impurity.siam_chain(L_uni, 1.0, 5.0, t=1.0, L_wilson=L_w, lam=lam)
    U_j = jnp.asarray(U_vec)
    like = siam_shape_like(tm5, R)
    idx_5 = ug_list.index(5.0)
    order = [*range(idx_5, n_u), *range(idx_5 - 1, -1, -1)]
    restart_at = n_u - idx_5
    solver_R = get_siam_solver(L_tot, R, with_var=False, with_corr=True)

    run = Run.of(
        Fig4SweepStage(
            L_uni=L_uni,
            L_wilson=L_w,
            lam=lam,
            R=R,
            ug_list=tuple(ug_list),
            steps=cfg.fig4_steps,
        ),
        root=DATA_DIR / "checkpoints",
    )
    if force:
        run.state_path("checkpoint.eqx").unlink(missing_ok=True)

    init = {
        "step": np.int32(-1),
        "st_mid": like,
        "st_cur": like,
        "C_all": np.zeros((n_u, L_tot), dtype=np.float64),
        "E_all": np.zeros(n_u, dtype=np.float64),
        "Sig_end": np.zeros(n_u, dtype=np.float64),
        "xi_01": np.zeros(n_u, dtype=np.float64),
        "steps_all": np.zeros(n_u, dtype=np.int32),
        "residual_all": np.zeros(n_u, dtype=np.float64),
        "converged_all": np.zeros(n_u, dtype=bool),
    }

    def advance(state: dict[str, Any]) -> dict[str, Any]:
        step_i = int(state["step"])
        if step_i < 0:
            t0 = time.perf_counter()
            st_mid = jax.device_get(
                siam_staged_seed(tm5, U_j, R, np.random.default_rng(42), (1, 2, 4, 6, 8, 10, 12), 140)
            )
            print(f"  Staged seed at U/G=5.0 R={R} done in {time.perf_counter() - t0:.1f}s")
            return {**state, "step": np.int32(0), "st_mid": st_mid, "st_cur": st_mid}

        k = order[step_i]
        st_in = state["st_mid"] if step_i == restart_at else state["st_cur"]
        ug = ug_list[k]
        tk = time.perf_counter()
        tm, _, _ = lcgs_impurity.siam_chain(L_uni, 1.0, ug, t=1.0, L_wilson=L_w, lam=lam)
        st_cur, E_k, _, C_k, steps_k, res_k, conv_k = solver_R(
            jnp.asarray(tm), U_j, st_in, jnp.asarray(cfg.fig4_steps, dtype=jnp.int32)
        )
        jax.block_until_ready(E_k)
        C_np = np.asarray(C_k, dtype=np.float64)
        Sig = 1.0 + np.cumsum(C_np[1:]) / C_np[0]
        # Linear interpolation for Sigma(xi_0.1) = 0.1 using uniform part of Sigma
        # (or direct first crossing of Sigma(r) <= 0.1, matching Eq. 19)
        r_grid = np.arange(1, L_tot, dtype=np.float64)
        below = np.where(Sig <= 0.1)[0]
        if len(below) > 0:
            ib = int(below[0])
            if ib == 0:
                xi_k = 1.0
            else:
                s0, s1 = float(Sig[ib - 1]), float(Sig[ib])
                frac = (s0 - 0.1) / max(s0 - s1, 1.0e-12)
                xi_k = float(r_grid[ib - 1] + np.clip(frac, 0.0, 1.0))
        else:
            xi_k = float(L_tot - 1)

        e_val, sig_val, res_val = float(E_k), float(Sig[-1]), float(res_k)
        print(
            f"  U/G={ug:4.1f}: E={e_val:.6f}, -Co(1)={-C_np[1]:.4f}, "
            f"xi_0.1={xi_k:.2f}, Sig_end={sig_val:.2e}, residual={res_val:.1e} "
            f"({time.perf_counter() - tk:.1f}s)"
        )
        return _update_row(
            state,
            k,
            {
                "C_all": C_np,
                "E_all": e_val,
                "Sig_end": sig_val,
                "xi_01": xi_k,
                "steps_all": int(steps_k),
                "residual_all": res_val,
                "converged_all": bool(conv_k),
            },
            step=np.int32(step_i + 1),
            st_cur=jax.device_get(st_cur),
        )

    state = run.checkpointed(init, advance, lambda s: int(s["step"]) >= n_u)
    _cleanup_empty_dir(run.path)
    C_all, E_all, Sig_end, xi_01 = (state[k] for k in ("C_all", "E_all", "Sig_end", "xi_01"))
    steps_all, residual_all, converged_all = (
        state[k] for k in ("steps_all", "residual_all", "converged_all")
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
        "steps_all": steps_all,
        "residual_all": residual_all,
        "converged_all": converged_all,
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    write_arrays(cache_path, out, DIMS["fig4"])
    return out


def compute_fig5(cfg: ReproConfig, force: bool = False) -> dict[str, Any]:
    """Compute SIAM Rényi-2 entanglement entropy S_2(l) and collapse (Fig. 5)."""
    cache_path = DATA_DIR / f"fig5_L{cfg.fig5_L}_R{cfg.fig5_R}.nc"
    if cache_path.exists() and not force:
        print(f"[Fig 5] Loading cached {cache_path}")
        return read_arrays(cache_path, as_dict=True)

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
    S2_free = np.asarray(gaussian_sum_renyi2_profile(free_state, l_all), dtype=np.float64)
    S2_free_U, _ = sorensen_uniform_staggered(l_all, S2_free)

    # All cuts l = 1..l_max in one compiled scan (one compilation per number of cuts)
    s2_profile = jax.jit(gaussian_sum_renyi2_profile)

    # Need cuts up to collapse_lmax + 3 (for cubic interpolation) for all couplings,
    # and ALL cuts 1..L-1 for full_ugs (2, 4, 8, 12).
    l_short_max = min(L - 1, cfg.fig5_collapse_lmax + 4)
    n_u = len(ug_list)
    tm6, U_vec, _ = lcgs_impurity.siam_chain(L, 1.0, 6.0, t=1.0)
    U_j = jnp.asarray(U_vec)
    like = siam_shape_like(tm6, R)
    idx_6 = ug_list.index(6.0)
    order = [*range(idx_6, n_u), *range(idx_6 - 1, -1, -1)]
    restart_at = n_u - idx_6
    solver_R = get_siam_solver(L, R, with_var=False, with_corr=False)

    run = Run.of(
        Fig5SweepStage(
            L=L,
            R=R,
            ug_list=tuple(ug_list),
            full_ugs=tuple(sorted(full_ugs)),
            collapse_lmax=cfg.fig5_collapse_lmax,
            steps=cfg.fig5_steps,
        ),
        root=DATA_DIR / "checkpoints",
    )
    if force:
        run.state_path("checkpoint.eqx").unlink(missing_ok=True)

    init = {
        "step": np.int32(-1),
        "st_mid": like,
        "st_cur": like,
        "S2_raw": np.full((n_u, L - 1), np.nan, dtype=np.float64),
        "S2_U": np.full((n_u, L - 1), np.nan, dtype=np.float64),
        "S_imp_over_ln2": np.full((n_u, L - 1), np.nan, dtype=np.float64),
        "steps_all": np.zeros(n_u, dtype=np.int32),
        "residual_all": np.zeros(n_u, dtype=np.float64),
        "converged_all": np.zeros(n_u, dtype=bool),
    }

    def advance(state: dict[str, Any]) -> dict[str, Any]:
        step_i = int(state["step"])
        if step_i < 0:
            t0 = time.perf_counter()
            st_mid = jax.device_get(
                siam_staged_seed(tm6, U_j, R, np.random.default_rng(77), (1, 2, 4, 6, 8), 120)
            )
            print(f"  Staged seed at U/G=6.0 R={R} done in {time.perf_counter() - t0:.1f}s")
            return {**state, "step": np.int32(0), "st_mid": st_mid, "st_cur": st_mid}

        k = order[step_i]
        st_in = state["st_mid"] if step_i == restart_at else state["st_cur"]
        ug = ug_list[k]
        tk = time.perf_counter()
        tm, _, _ = lcgs_impurity.siam_chain(L, 1.0, ug, t=1.0)
        st_cur, E_k, _, _, steps_k, res_k, conv_k = solver_R(
            jnp.asarray(tm), U_j, st_in, jnp.asarray(cfg.fig5_steps, dtype=jnp.int32)
        )
        jax.block_until_ready(E_k)
        t_opt = time.perf_counter() - tk
        l_max_k = L - 1 if ug in full_ugs else l_short_max
        s2_k = np.asarray(s2_profile(st_cur, jnp.arange(1, l_max_k + 1)), dtype=np.float64)
        su_k, _ = sorensen_uniform_staggered(np.arange(1, l_max_k + 1), s2_k)

        s_imp_k = (su_k - S2_free_U[:l_max_k]) / math.log(2.0)
        res_val = float(res_k)
        print(
            f"  U/G={ug:4.1f} (cuts={l_max_k:2d}): E={float(E_k):.6f}, "
            f"S_imp(l=3)/ln2={s_imp_k[2]:.4f}, residual={res_val:.1e} "
            f"(opt={t_opt:.1f}s, s2={time.perf_counter() - tk - t_opt:.1f}s)"
        )
        nxt = _update_row(
            state,
            (k, slice(None, l_max_k)),
            {"S2_raw": s2_k, "S2_U": su_k, "S_imp_over_ln2": s_imp_k},
            step=np.int32(step_i + 1),
            st_cur=jax.device_get(st_cur),
        )
        return _update_row(
            nxt,
            k,
            {"steps_all": int(steps_k), "residual_all": res_val, "converged_all": bool(conv_k)},
        )

    state = run.checkpointed(init, advance, lambda s: int(s["step"]) >= n_u)
    _cleanup_empty_dir(run.path)
    S2_raw, S2_U, S_imp_over_ln2 = (state[k] for k in ("S2_raw", "S2_U", "S_imp_over_ln2"))
    steps_all, residual_all, converged_all = (
        state[k] for k in ("steps_all", "residual_all", "converged_all")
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
        "steps_all": steps_all,
        "residual_all": residual_all,
        "converged_all": converged_all,
        "l_col": l_col,
        "xi_KS_unit": xi_KS_unit,
        "collapse_mse": np.asarray(loss_5),
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    write_arrays(cache_path, out, DIMS["fig5"])
    return out


def compute_figs67(cfg: ReproConfig, force: bool = False) -> dict[str, Any]:
    """Compute symmetric 2CK correlations across all 15 g values (Figs. 6 & 7)."""
    cache_path = DATA_DIR / f"figs67_2L{2 * cfg.tck_L_ch}_R{cfg.tck_R}.nc"
    if cache_path.exists() and not force:
        print(f"[Figs 6-7] Loading cached {cache_path}")
        return read_arrays(cache_path, as_dict=True)

    L_ch, R = cfg.tck_L_ch, cfg.tck_R
    g_list = cfg.tck_g_list
    t_hop = 0.5
    tm = lcgs_impurity.two_channel_kondo_hopping(L_ch, t=t_hop)
    solver = get_tck_solver(L_ch, R, t=t_hop)
    print(f"=== [Figs 6-7] Symmetric 2CK 2L={2 * L_ch}, R={R}, g={g_list} ===")

    r_vals = np.arange(1, L_ch, dtype=np.int32)
    n_g, n_r = len(g_list), len(r_vals)
    # Anchor at g = 0.50 (mid-coupling) and sweep downward (0.45..0.15) and upward (0.55..1.50)
    idx_mid = g_list.index(0.50)
    order = [idx_mid, *range(idx_mid - 1, -1, -1), *range(idx_mid + 1, n_g)]
    restart_at = idx_mid + 1
    st_seed = lcgs_impurity.two_channel_kondo_seed(tm, R, seed=7)

    run = Run.of(
        Figs67SweepStage(
            L_ch=L_ch,
            R=R,
            g_list=tuple(g_list),
            init_steps=cfg.tck_init_steps,
            cont_steps=cfg.tck_cont_steps,
        ),
        root=DATA_DIR / "checkpoints",
    )
    if force:
        run.state_path("checkpoint.eqx").unlink(missing_ok=True)

    init = {
        "step": np.int32(0),
        "st_mid": st_seed,
        "st_cur": st_seed,
        "K_all": np.zeros((n_g, n_r), dtype=np.float64),
        "K_U_all": np.zeros((n_g, n_r), dtype=np.float64),
        "K_2kf_all": np.zeros((n_g, n_r), dtype=np.float64),
        "E_all": np.zeros(n_g, dtype=np.float64),
        "n0_all": np.zeros(n_g, dtype=np.float64),
        "steps_all": np.zeros(n_g, dtype=np.int32),
        "residual_all": np.zeros(n_g, dtype=np.float64),
        "converged_all": np.zeros(n_g, dtype=bool),
    }

    def advance(state: dict[str, Any]) -> dict[str, Any]:
        step_i = int(state["step"])
        k = order[step_i]
        gk = g_list[k]
        st_in = state["st_mid"] if step_i in (0, restart_at) else state["st_cur"]
        budget = cfg.tck_init_steps if step_i == 0 else cfg.tck_cont_steps
        tk = time.perf_counter()
        st_cur, E_k, C_k, n0_k, steps_k, res_k, conv_k = solver(
            jnp.asarray(4.0 * t_hop * gk),
            st_in,
            jnp.asarray(budget, dtype=jnp.int32),
        )
        jax.block_until_ready(E_k)
        dt = time.perf_counter() - tk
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

        e_val, n0_val, st_val, res_val = float(E_k), float(n0_k), int(steps_k), float(res_k)
        print(
            f"  g={gk:4.2f}: E={e_val:.6f}, n0={n0_val:.6f}, "
            f"K_U(r=5,7,10)={[round(float(K_U[i]), 5) for i in (4, 6, 9) if i < len(K_U)]}, "
            f"steps={st_val}, residual={res_val:.1e} ({dt:.1f}s)"
        )
        st_host = jax.device_get(st_cur)
        return _update_row(
            state,
            k,
            {
                "K_all": K_r,
                "K_U_all": K_U,
                "K_2kf_all": K_2kf,
                "E_all": e_val,
                "n0_all": n0_val,
                "steps_all": st_val,
                "residual_all": res_val,
                "converged_all": bool(conv_k),
            },
            step=np.int32(step_i + 1),
            st_mid=st_host if step_i == 0 else state["st_mid"],
            st_cur=st_host,
        )

    state = run.checkpointed(init, advance, lambda s: int(s["step"]) >= n_g)
    _cleanup_empty_dir(run.path)
    K_all, K_U_all, K_2kf_all, E_all, n0_all = (
        state[k] for k in ("K_all", "K_U_all", "K_2kf_all", "E_all", "n0_all")
    )
    steps_all, residual_all, converged_all = (
        state[k] for k in ("steps_all", "residual_all", "converged_all")
    )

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
        "steps_all": steps_all,
        "residual_all": residual_all,
        "converged_all": converged_all,
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    write_arrays(cache_path, out, DIMS["figs67"])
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


def plot_fig1(d123: dict[str, Any], out_pdf: Path, *, webp: Path | None = None) -> dict[str, Any]:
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

        ng.plotting.savefig(fig, out_pdf, webp=webp, dpi=200, max_width=1650)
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


def plot_fig2(d123: dict[str, Any], out_pdf: Path, *, webp: Path | None = None) -> dict[str, Any]:
    """Fig. 2: (a) DMRG E_0 - E* vs m; (b) SGS E_0 - E* vs R with DMRG dashed line."""
    with ng.plotting.style():
        import matplotlib.pyplot as plt

        colors = _tab10_colors()
        L = int(d123["L"])
        R_vals = d123["R_vals"]
        n_list = d123["n_list"]
        E_grid = d123["E_grid"]
        dmrg_bonds = d123["dmrg_bonds"]
        dmrg_E = d123["dmrg_E"]
        E_star = float(d123["E_star"])
        # Energies at or below E* (within the fit error) have no place on the log axis; they are
        # left out and counted in the summary rather than clamped.
        dE_dmrg = dmrg_E - E_star
        dE_grid = E_grid - E_star

        fig, (ax_a, ax_b) = plt.subplots(
            1, 2, figsize=(5.8, 3.6), sharey=True, gridspec_kw={"wspace": 0.14}
        )

        # Panel (a): DMRG
        above = dE_dmrg > 0
        ax_a.semilogy(dmrg_bonds[above], dE_dmrg[above], "o", color=colors[0], ms=5.5)
        ax_a.set_xlabel("$m$")
        ax_a.set_ylabel(r"$E_0 - E^*$")
        ax_a.text(0.28, 0.85, "(a) DMRG", transform=ax_a.transAxes, fontsize=10.5)
        ax_a.text(0.06, 0.06, rf"$L={L},\ U/\Gamma=5$", transform=ax_a.transAxes, fontsize=7.8, color="#444444")

        # Panel (b): SGS
        for i, n_it in enumerate(n_list):
            row = dE_grid[i] > 0
            ax_b.semilogy(R_vals[row], dE_grid[i][row], "o", color=colors[i % 10], ms=3.8, label=rf"$n={int(n_it)}$")
        best_dmrg_dE = float(dE_dmrg[-1])
        ax_b.axhline(best_dmrg_dE, color="k", ls="--", lw=1.1)
        ax_b.set_xlabel("$R$")
        ax_b.set_xticks([4, 8, 12, 16])
        ax_b.text(0.45, 0.85, "(b) SGS", transform=ax_b.transAxes, fontsize=10.5)
        ax_b.legend(loc="upper right", bbox_to_anchor=(0.99, 0.80), frameon=False, fontsize=7.0, handletextpad=0.3)

        y_min = min(float(np.min(dE_grid[dE_grid > 0])), best_dmrg_dE) * 0.4
        ax_a.set_ylim(max(y_min, 5.0e-7), 0.12)

        ng.plotting.savefig(fig, out_pdf, webp=webp, dpi=200, max_width=1650)
        plt.close(fig)
    return {
        "best_dmrg_bond": int(dmrg_bonds[-1]),
        "best_dmrg_dE": best_dmrg_dE,
        "best_sgs_dE": float(np.min(dE_grid)),
        "n_sgs_at_or_below_E_star": int(np.sum(dE_grid <= 0)),
        "n_dmrg_at_or_below_E_star": int(np.sum(dE_dmrg <= 0)),
    }


def plot_fig3(d123: dict[str, Any], out_pdf: Path, *, webp: Path | None = None) -> dict[str, Any]:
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
        ng.plotting.savefig(fig, out_pdf, webp=webp, dpi=200, max_width=1650)
        plt.close(fig)

    C_r1 = d123["C_sgs_R1"]
    C_rmax = d123[f"C_sgs_R{sgs_ranks[-1]}"]
    return {
        "max_Ce_R1": float(np.max(np.abs(C_r1[r_even]))),
        "Sigma_end_Rmax": float(1.0 + np.sum(C_rmax[1:]) / C_rmax[0]),
        "dmrg_Ce_mins": {int(m): float(np.min(d123[f"C_dmrg_m{m}"][r_even])) for m in dmrg_bonds},
    }


def plot_fig4(d4: dict[str, Any], d5: dict[str, Any] | None, out_pdf: Path, *, webp: Path | None = None) -> dict[str, Any]:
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

        ng.plotting.savefig(fig, out_pdf, webp=webp, dpi=200, max_width=1650)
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


def plot_fig5(d5: dict[str, Any], out_pdf: Path, *, webp: Path | None = None) -> dict[str, Any]:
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

        ng.plotting.savefig(fig, out_pdf, webp=webp, dpi=200, max_width=1650)
        plt.close(fig)

    idx_12 = int(np.argmin(np.abs(ug_list - 12.0)))
    return {
        "L": L,
        "R": R,
        "S_imp_l3_over_ln2_UG12": float(S_imp[idx_12, 2]),
        "S_imp_l2_over_ln2_UG12": float(S_imp[idx_12, 1]),
        "collapse_mse": float(d5["collapse_mse"]),
    }


def plot_fig6(d67: dict[str, Any], out_pdf: Path, *, webp: Path | None = None) -> dict[str, Any]:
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
        ng.plotting.savefig(fig, out_pdf, webp=webp, dpi=200, max_width=1650)
        plt.close(fig)

    idx_mid_r = min(5, len(r_vals) - 1)  # r = 6
    ku_r6 = {float(g_list[k]): float(K_U_all[k, idx_mid_r]) for k in range(len(g_list))}
    return {"2L": 2 * L_ch, "R": R, "K_U_r6": ku_r6, "linthresh": linthresh}


def plot_fig7(d67: dict[str, Any], out_pdf: Path, *, webp: Path | None = None) -> dict[str, Any]:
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

        ng.plotting.savefig(fig, out_pdf, webp=webp, dpi=200, max_width=1650)
        plt.close(fig)

    return {
        "2L": 2 * L_ch,
        "R": R,
        "nu_short": nu_lo,
        "nu_long": nu_hi,
        "xi_2ck_min_max": [float(np.min(xi_2ck)), float(np.max(xi_2ck))],
        "collapse_mse": float(d67["collapse_mse"]),
    }


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Figures of Boutin & Bauer (arXiv:2105.01088)."
    )
    parser.add_argument(
        "--cluster",
        action="store_true",
        help="Use cluster bath sizes (published L=500, 1000+20, 400; 2CK 2L=200 of 400, R=25).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force recomputation even if cached data_2105/*.nc exist.",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Skip computation and regenerate PDFs + WebP assets from cached data_2105/*.nc.",
    )
    parser.add_argument(
        "--figs",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4, 5, 6, 7],
        help="Subset of figure numbers (1..7) to run and plot.",
    )
    parser.add_argument(
        "--stage",
        choices=("all", "sgs", "dmrg"),
        default="all",
        help="Figs. 1-3 shards for separate jobs: 'sgs' grows the rank for one iteration budget "
        "(--shard indexes the n list), 'dmrg' runs the DMRG scan; 'all' computes what is missing and plots.",
    )
    parser.add_argument("--shard", type=int, default=0, help="Index into the n list for --stage sgs.")
    parser.add_argument(
        "--seed-shift",
        type=int,
        default=0,
        help="Figs. 1-3 seed check: shard k uses the rotation seed of shard k + shift; results get a _seed<shift> suffix.",
    )
    args = parser.parse_args()
    assemble_only = args.stage == "all" and not args.plot_only and set(args.figs) <= {1, 2, 3}
    if args.seed_shift and args.stage != "sgs" and not assemble_only:
        parser.error("--seed-shift only reruns the Figs. 1-3 rank growth: use it with --stage sgs or --figs 1 2 3")
    with jax.enable_x64(True):
        cfg = replace(make_config(args.cluster), siam_seed_shift=args.seed_shift)
        if args.stage == "sgs":
            sgs_sequence(cfg, args.shard, force=args.force)
        elif args.stage == "dmrg":
            dmrg_scan(cfg, force=args.force)
        elif args.seed_shift:
            compute_figs123(cfg, force=args.force)  # seed-check data only: figures and summary stay on seed 0
        else:
            run(cfg, args)


def run(cfg: ReproConfig, args: argparse.Namespace) -> None:
    t_start = time.perf_counter()
    figs = set(args.figs)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    d123 = d4 = d5 = d67 = None
    if figs & {1, 2, 3}:
        if args.plot_only:
            d123 = read_arrays(DATA_DIR / f"figs123_L{cfg.siam_L}.nc", as_dict=True)
        else:
            d123 = compute_figs123(cfg, force=args.force)

    if 5 in figs or 4 in figs:
        if 5 in figs:
            if args.plot_only:
                d5 = read_arrays(DATA_DIR / f"fig5_L{cfg.fig5_L}_R{cfg.fig5_R}.nc", as_dict=True)
            else:
                d5 = compute_fig5(cfg, force=args.force)
        elif (DATA_DIR / f"fig5_L{cfg.fig5_L}_R{cfg.fig5_R}.nc").exists():
            d5 = read_arrays(DATA_DIR / f"fig5_L{cfg.fig5_L}_R{cfg.fig5_R}.nc", as_dict=True)

    if 4 in figs:
        if args.plot_only:
            d4 = read_arrays(DATA_DIR / f"fig4_L{cfg.fig4_L_uni}_W{cfg.fig4_L_wilson}_R{cfg.fig4_R}.nc", as_dict=True)
        else:
            d4 = compute_fig4(cfg, force=args.force)

    if figs & {6, 7}:
        if args.plot_only:
            d67 = read_arrays(DATA_DIR / f"figs67_2L{2 * cfg.tck_L_ch}_R{cfg.tck_R}.nc", as_dict=True)
        else:
            d67 = compute_figs67(cfg, force=args.force)

    summary: dict[str, Any] = {}
    print("\n=== Rendering PDFs + WebP assets ===")
    if 1 in figs and d123 is not None:
        summary["fig1"] = plot_fig1(
            d123,
            BENCH_DIR / "fig1_2105_convergence.pdf",
            webp=ASSETS_DIR / "repro_2105_fig1_convergence.webp",
        )
    if 2 in figs and d123 is not None:
        summary["fig2"] = plot_fig2(
            d123,
            BENCH_DIR / "fig2_2105_benchmark.pdf",
            webp=ASSETS_DIR / "repro_2105_fig2_benchmark.webp",
        )
    if 3 in figs and d123 is not None:
        summary["fig3"] = plot_fig3(
            d123,
            BENCH_DIR / "fig3_2105_spinspin.pdf",
            webp=ASSETS_DIR / "repro_2105_fig3_spinspin.webp",
        )
    if 4 in figs and d4 is not None:
        summary["fig4"] = plot_fig4(
            d4,
            d5,
            BENCH_DIR / "fig4_2105_k1_collapse.pdf",
            webp=ASSETS_DIR / "repro_2105_fig4_k1_collapse.webp",
        )
    if 5 in figs and d5 is not None:
        summary["fig5"] = plot_fig5(
            d5,
            BENCH_DIR / "fig5_2105_entropy.pdf",
            webp=ASSETS_DIR / "repro_2105_fig5_entropy.webp",
        )
    if 6 in figs and d67 is not None:
        summary["fig6"] = plot_fig6(
            d67,
            BENCH_DIR / "fig6_2105_2ck_ku.pdf",
            webp=ASSETS_DIR / "repro_2105_fig6_2ck_ku.webp",
        )
    if 7 in figs and d67 is not None:
        summary["fig7"] = plot_fig7(
            d67,
            BENCH_DIR / "fig7_2105_2ck_xi.pdf",
            webp=ASSETS_DIR / "repro_2105_fig7_2ck_xi.webp",
        )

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
