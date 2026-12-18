"""Benchmark three exact-entropy Fock estimators on the open 2x4 Hubbard model.

Implements Issue #20 using `gaussianx.experiment` (`Config`, `Resources`, `Run`,
`cache_or_run`, `run_cli`; zero `argparse`) on the open 2x4 square Hubbard
lattice (`L = 8`, `pbc = False`, `t = 1.0`, half filling `n_dn = 4, n_up = 4`,
`U/t in {4.0, 8.0}`) at both ground state (`T = 0`, `SpinSlater` +
`SpinControlledRotation`, exact `S = 0`) and finite temperature (`T/t = 1.0`,
`CanonicalSpinSlater` + `SpinControlledRotation`, exact unitary entropy
preservation `S(U rho_0 U^dag) = S(rho_0)`).

Stages
------
1. Exact reference & Gaussian baseline:
   - Exact `T = 0` ground state via `gaussianx.fock` (`FermionFock(16, (4, 4))`,
     `compile_operator(..., mode="matvec")`, `fock.ground_state`).
   - Exact full 4900-state spectrum via Z2^3 (`R_x x R_y x Z_spin`) symmetry
     block diagonalization of the same Hamiltonian (verified against Lanczos
     `E0`, `Tr(H)`, and `Tr(H^2)`), giving exact `T = 0` and `T = 1` energies,
     free energies, entropies, doublon densities, and spin/density correlations.
   - Gaussian `SpinSlater` (`T = 0`, via `driver.GroundState`) and
     `CanonicalSpinSlater` (`T = 1`, via `minimizers.lbfgs`) baselines.
2. Paired frozen-snapshot agreement across all three exact-entropy estimators:
   - Joint physical/eigenlabel samples (`fock_covariance_force` & division-free
     `fock_connected_ket_force(..., mode="sampled")`).
   - Physical rows with eigenlabels summed (`fock_collapsed_kernel_force(...,
     kernel="full_fock")`).
   - Down-only marginalization (`fock_collapsed_kernel_force(...,
     kernel="down_marginal")`).
   Evaluated on the same frozen snapshot and exact Born draws (`sample_joint`,
   `rejected_moves = 0`) for energy, a changed-control parameter (`B_k`), and a
   layer-angle parameter (`B_0`), with paired differences, paired standard
   errors, post-JIT wall time, and `tracemalloc` peak host memory. Automatically
   doubles sample count (`512 -> 1024 -> 2048`) if any discrepancy remains
   unresolved, and gates Stage 4 programmatically.
3. Moving-node qualification probe on the open 2x4 Hubbard lattice:
   Four-rung controlled-rotation state with exact moving Fock nodes at
   `alpha = pi/2`, near-nodal `pi/2 - 1e-2`, and regular `pi/3`, verified with
   `qualify_node_support`, `fock_covariance_force`, `fock_connected_ket_force`,
   and `fock_collapsed_kernel_force`.
4. Damped natural-gradient (SR) training & 4096-draw validation:
   20 damped natural-gradient updates using `fock_collapsed_kernel_force(...,
   kernel="down_marginal")` + regularized `fock_lift_gram` across 3 independent
   seeds, validated on 4096 fresh uncorrelated Born draws (cross-checking
   `down_marginal` against `joint`) with exact entropy, doublons, NN spin
   correlations `<S_i^z S_j^z>`, and same-spin vs opposite-spin covariances.

Usage
-----
    python benchmarks/hubbard_2x4/benchmark_estimators.py
    python benchmarks/hubbard_2x4/benchmark_estimators.py --force
    python -m gaussianx.experiment list --root benchmarks/hubbard_2x4/runs
"""

from __future__ import annotations

import functools
import math
from pathlib import Path
import time
import tracemalloc
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg
from jax import Array
from jax.scipy.linalg import expm

from gaussianx import driver, fock, minimizers, operator, vqs
from gaussianx.experiment import Config, Resources, Run, cache_or_run, run_cli
from gaussianx.geometry.tangent import real_chart
from gaussianx.observable.fock_estimators import (
    FockSamples,
    fock_collapsed_kernel_force,
    fock_connected_ket_force,
    fock_covariance_force,
    fock_lift_gram,
    qualify_node_support,
)
from gaussianx.operator.fock_hubbard import (
    down_marginal_energy,
    exact_density_correlations_down,
    local_energy,
)
from gaussianx.transformations import SpinControlledRotation

HERE = Path(__file__).resolve().parent
LATTICE_SHAPE: tuple[int, int] = (2, 4)
N_SITES: int = 8
N_DN: int = 4
N_UP: int = 4
N_SKEW: int = N_SITES * (N_SITES - 1) // 2  # 28 real skew-symmetric generators
MAX_DOWN_CONFIGS: int = math.comb(N_SITES, N_DN)  # 70

_TRI_I_NP, _TRI_J_NP = np.triu_indices(N_SITES, k=1)
_TRI_I = jnp.asarray(_TRI_I_NP, dtype=jnp.int32)
_TRI_J = jnp.asarray(_TRI_J_NP, dtype=jnp.int32)


# ---------------------------------------------------------------------------
# Declarative experiment configurations (`gaussianx.experiment`)
# ---------------------------------------------------------------------------


class MovingNodeConfig(Config):
    """Content-addressed specification for the 2x4 open-Hubbard moving-node probe."""

    U: float = 4.0
    n_samples: int = 512
    seed: int = 42
    near_delta: float = 1.0e-2
    resources: Resources = Resources()

    @property
    def slug(self) -> str:
        return f"moving-node-U{self.U:g}-N{self.n_samples}"


class RegimeConfig(Config):
    """Content-addressed specification for one (U, T) open 2x4 Hubbard regime."""

    U: float
    T: float
    n_paired: int = 512
    max_paired: int = 2048
    n_chunks: int = 16
    z_tol: float = 3.5
    n_steps: int = 20
    n_train_samples: int = 512
    n_val_samples: int = 4096
    seeds: tuple[int, ...] = (42, 43, 44)
    snapshot_seed: int = 101
    resources: Resources = Resources()

    @property
    def slug(self) -> str:
        return f"hubbard2x4-U{self.U:g}-T{self.T:g}"


class BenchmarkConfig(Config):
    """Top-level CLI configuration parsed via `gaussianx.experiment.run_cli`."""

    U_values: tuple[float, ...] = (4.0, 8.0)
    T_values: tuple[float, ...] = (0.0, 1.0)
    n_paired: int = 512
    max_paired: int = 2048
    n_chunks: int = 16
    z_tol: float = 3.5
    n_steps: int = 20
    n_train_samples: int = 512
    n_val_samples: int = 4096
    seeds: tuple[int, ...] = (42, 43, 44)
    snapshot_seed: int = 101
    force: bool = False
    runs_dir: str = str(HERE / "runs")
    resources: Resources = Resources()


# ---------------------------------------------------------------------------
# Lattice, skew-matrix Lie chart, and sample utilities
# ---------------------------------------------------------------------------


def open_2x4_hubbard(U: float, t: float = 1.0) -> operator.Hubbard:
    """Construct the open 2x4 square Hubbard Hamiltonian (L = 8, pbc = False)."""
    return operator.Hubbard.square(LATTICE_SHAPE, U=U, t=t, pbc=False)


def open_2x4_edges(H: operator.Hubbard | None = None) -> list[tuple[int, int]]:
    """Return sorted nearest-neighbor undirected bond list for open 2x4 (10 bonds)."""
    h_mat = np.asarray((open_2x4_hubbard(0.0) if H is None else H).hopping)
    return [
        (i, j)
        for i in range(N_SITES)
        for j in range(i + 1, N_SITES)
        if abs(float(h_mat[i, j])) > 0.0
    ]


def skew_matrix_from_vec(v: Array) -> Array:
    """Map real vector(s) of shape `(..., 28)` to skew-symmetric `(..., 8, 8)` matrices."""
    mat = jnp.zeros(v.shape[:-1] + (N_SITES, N_SITES), dtype=v.dtype)
    mat = mat.at[..., _TRI_I, _TRI_J].set(v)
    return mat - jnp.swapaxes(mat, -1, -2)


def _edge_skew_index(i: int, j: int) -> int:
    """Return index in `[0, 28)` corresponding to upper-triangular pair `(min(i,j), max(i,j))`."""
    a, b = (i, j) if i < j else (j, i)
    matches = np.where((_TRI_I_NP == a) & (_TRI_J_NP == b))[0]
    if len(matches) != 1:
        raise ValueError(f"Invalid pair ({i}, {j}) for skew matrix of size {N_SITES}.")
    return int(matches[0])


def dedup_down_samples(
    s_dn_idx: Array,
    *,
    max_unique: int = MAX_DOWN_CONFIGS,
) -> FockSamples:
    """Losslessly aggregate identical spin-down Fock draws into fixed-shape weighted `FockSamples`.

    For fixed `(L = 8, n_dn = 4)`, at most `C(8, 4) = 70` distinct spin-down
    configurations exist. Aggregating repeated draws into their exact empirical
    frequencies and padding unused slots with `weight = 0.0` (pointing to an
    actually sampled configuration so `p_dn > 0` on every row) produces a static
    XLA shape `(70, 4)` whose `down_marginal` energy, force, and `force_var`
    match the unaggregated `N`-sample call to machine precision (`~1e-15`).
    """
    arr = np.asarray(s_dn_idx, dtype=np.int32)
    uniq, counts = np.unique(arr, axis=0, return_counts=True)
    m = int(uniq.shape[0])
    if m > max_unique:
        raise ValueError(f"Found {m} unique down configs exceeding max_unique={max_unique}.")
    pad = max_unique - m
    if pad > 0:
        uniq_pad = np.concatenate([uniq, np.repeat(uniq[:1], pad, axis=0)], axis=0)
        w_pad = np.concatenate(
            [counts.astype(np.float64), np.zeros(pad, dtype=np.float64)], axis=0
        )
    else:
        uniq_pad = uniq
        w_pad = counts.astype(np.float64)
    w_pad = w_pad / np.sum(w_pad)
    u_j = jnp.asarray(uniq_pad, dtype=jnp.int32)
    return FockSamples(s_dn_idx=u_j, s_up_idx=u_j, weights=jnp.asarray(w_pad, dtype=jnp.float64))


# ---------------------------------------------------------------------------
# Module-level PyTree-traced ansatz & cached JAX kernels (zero recompile churn)
# ---------------------------------------------------------------------------


def ansatz_state(
    base_ref: vqs.SpinSlater | vqs.CanonicalSpinSlater,
    params: dict[str, Array],
) -> vqs.NonGaussian:
    """Construct exact-unitary `NonGaussian(ref, SpinControlledRotation)` around `base_ref`."""
    U_rot = SpinControlledRotation(
        B_k=skew_matrix_from_vec(params["bk"]),
        B_0=skew_matrix_from_vec(params["b0"]),
    )
    if isinstance(base_ref, vqs.CanonicalSpinSlater):
        ref = vqs.CanonicalSpinSlater(
            V_dn=base_ref.V_dn @ expm(skew_matrix_from_vec(params["a_dn"])),
            V_up=base_ref.V_up @ expm(skew_matrix_from_vec(params["a_up"])),
            x_dn=params["x_dn"] - jnp.mean(params["x_dn"]),
            x_up=params["x_up"] - jnp.mean(params["x_up"]),
            n_dn=N_DN,
            n_up=N_UP,
        )
    else:
        ref = vqs.SpinSlater(
            down=expm(skew_matrix_from_vec(params["a_dn"])) @ base_ref.down,
            up=expm(skew_matrix_from_vec(params["a_up"])) @ base_ref.up,
        )
    return vqs.NonGaussian(ref, U_rot)


@functools.partial(jax.jit, static_argnames=("n_samples",))
def _jit_sample_joint(base_ref, params, key: Array, *, n_samples: int):
    st = ansatz_state(base_ref, params)
    return st.transformation.sample_joint(key, st.reference, n_samples=n_samples)


@functools.partial(jax.jit, static_argnames=("stale_control",))
def _jit_eval_cov(H, base_ref, params, samp, *, stale_control: bool = False):
    return fock_covariance_force(
        H, lambda p: ansatz_state(base_ref, p), params, samp, stale_control=stale_control
    )


@functools.partial(jax.jit, static_argnames=("stale_control",))
def _jit_eval_ck(H, base_ref, params, samp, *, stale_control: bool = False):
    return fock_connected_ket_force(
        H,
        lambda p: ansatz_state(base_ref, p),
        params,
        samp,
        mode="sampled",
        stale_control=stale_control,
    )


@jax.jit
def _jit_eval_ff(H, base_ref, params, samp):
    return fock_collapsed_kernel_force(
        H, lambda p: ansatz_state(base_ref, p), params, samp, kernel="full_fock", mode="sampled"
    )


@functools.partial(jax.jit, static_argnames=("stale_control",))
def _jit_eval_dm(H, base_ref, params, samp, *, stale_control: bool = False):
    return fock_collapsed_kernel_force(
        H,
        lambda p: ansatz_state(base_ref, p),
        params,
        samp,
        kernel="down_marginal",
        mode="sampled",
        stale_control=stale_control,
    )


@functools.partial(jax.jit, static_argnames=("is_thermal",))
def _jit_sr_step(
    H,
    base_ref,
    params,
    vel: Array,
    raw_samp,
    fs_dedup: FockSamples,
    dt: Array,
    T_val: Array,
    damping: Array,
    *,
    is_thermal: bool,
):
    sfn = lambda p: ansatz_state(base_ref, p)
    res = fock_collapsed_kernel_force(
        H, sfn, params, fs_dedup, kernel="down_marginal", mode="sampled"
    )
    g_flat = res.force_flat
    if is_thermal:
        S_val, g_S_tree = jax.value_and_grad(lambda q: sfn(q).reference.entropy())(params)
        g_S_flat, _ = real_chart(g_S_tree)
        g_flat = g_flat - T_val * g_S_flat
        obj = res.energy - T_val * S_val
    else:
        S_val = jnp.asarray(0.0, dtype=res.energy.dtype)
        obj = res.energy

    gram_res = fock_lift_gram(sfn, params, raw_samp, mode="sampled", lift="purified")
    G = gram_res.gram
    M = G + damping * jnp.eye(G.shape[0], dtype=G.dtype)
    delta = jnp.linalg.solve(M, g_flat)
    beta_mom = jnp.asarray(0.45, dtype=G.dtype)
    new_vel = beta_mom * vel + (jnp.asarray(1.0, dtype=G.dtype) - beta_mom) * delta

    fs_norm = jnp.sqrt(jnp.maximum(jnp.dot(new_vel, M @ new_vel), 1e-24))
    scale_fs = jnp.minimum(1.0, 0.25 / jnp.maximum(dt * fs_norm, 1e-12))
    step_vec = dt * scale_fs * new_vel
    euc_norm = jnp.linalg.norm(step_vec)
    step_vec = step_vec * jnp.minimum(1.0, 0.25 / jnp.maximum(euc_norm, 1e-12))
    th, restore = real_chart(params)
    return restore(th - step_vec), new_vel, obj, res.energy, S_val, gram_res.rank


@jax.jit
def _jit_val_eval(H, base_ref, params, val_samp):
    st = ansatz_state(base_ref, params)
    ref = st.reference
    U_rot = st.transformation

    e_dm = down_marginal_energy(H, st, val_samp.bits_dn).real
    e_joint = local_energy(
        H,
        st,
        val_samp.s_dn_idx,
        val_samp.s_up_idx,
        val_samp.a_dn_idx,
        val_samp.a_up_idx,
    ).real

    if isinstance(ref, vqs.SpinSlater):
        P0_up = ref.up @ ref.up.conj().T
        orth_err = jnp.maximum(
            jnp.max(jnp.abs(ref.down.conj().T @ ref.down - jnp.eye(N_DN))),
            jnp.max(jnp.abs(ref.up.conj().T @ ref.up - jnp.eye(N_UP))),
        )
        S_val = jnp.asarray(0.0, dtype=e_dm.dtype)
    else:
        _, P0_up = ref.one_body_density()
        orth_err = jnp.maximum(
            jnp.max(jnp.abs(ref.V_dn.conj().T @ ref.V_dn - jnp.eye(N_SITES))),
            jnp.max(jnp.abs(ref.V_up.conj().T @ ref.V_up - jnp.eye(N_SITES))),
        )
        S_val = ref.entropy()

    R_all = U_rot.rotation_matrix(val_samp.bits_dn)
    P_up_rot = R_all @ P0_up[None, :, :] @ jnp.swapaxes(R_all.conj(), -1, -2)
    n_up_cond = jnp.diagonal(P_up_rot, axis1=-2, axis2=-1).real
    dbl_rb = jnp.mean(val_samp.bits_dn.astype(jnp.float64) * n_up_cond, axis=-1)
    eye_b = jnp.eye(N_SITES, dtype=R_all.dtype)[None, :, :]
    u_err = jnp.max(jnp.abs(jnp.swapaxes(R_all.conj(), -1, -2) @ R_all - eye_b))
    cov_dd_exact = exact_density_correlations_down(st)
    return e_dm, e_joint, S_val, dbl_rb, orth_err, u_err, cov_dd_exact


# ---------------------------------------------------------------------------
# Stage 1: Exact Fock ED (`gaussianx.fock`) & Gaussian Slater Baselines
# ---------------------------------------------------------------------------


_EXACT_SYMMETRY_CACHE: dict[str, Any] = {}
_EXACT_REF_CACHE: dict[tuple[float, float, bool], dict[str, Any]] = {}


def _down_fock_samples(samp, weights: Array | None = None) -> FockSamples:
    """Normalize samples for `down_marginal` (eigenlabel-free `FockSamples` with explicit `weights`)."""
    n = int(samp.s_dn_idx.shape[0])
    w = (
        jnp.full((n,), 1.0 / n, dtype=jnp.float64)
        if weights is None
        else jnp.asarray(weights, dtype=jnp.float64)
    )
    return FockSamples(
        s_dn_idx=samp.s_dn_idx,
        s_up_idx=samp.s_up_idx,
        a_dn_idx=None,
        a_up_idx=None,
        weights=w,
        log_prob=None,
    )


def _get_2x4_symmetry_data() -> dict[str, Any]:
    """Precompute single-spin hopping matrix and exact Z2^3 (`R_x x R_y x Z_spin`) sector bases."""
    if _EXACT_SYMMETRY_CACHE:
        return _EXACT_SYMMETRY_CACHE

    sp_full = fock.FermionFock(2 * N_SITES, (N_DN, N_UP))
    h_site = np.asarray(open_2x4_hubbard(0.0).hopping, dtype=np.float64)
    occ70 = np.asarray(sp_full.as_spin_sector().occ_dn, dtype=np.int32)  # (70, 8)
    masks70 = (occ70 @ (1 << np.arange(N_SITES))).astype(int)
    mask_to_idx = {int(m): i for i, m in enumerate(masks70)}

    # Build 70x70 single-spin hopping matrix directly in exact JW convention (< 2 ms)
    h70 = np.zeros((70, 70), dtype=np.float64)
    edges = open_2x4_edges()
    for col in range(70):
        bits = occ70[col]
        mask = int(masks70[col])
        for i, j in edges:
            t_ij = h_site[i, j]
            for src, dst in ((i, j), (j, i)):
                if bits[src] == 1 and bits[dst] == 0:
                    lo, hi = (src, dst) if src < dst else (dst, src)
                    sgn = -1.0 if (int(np.sum(bits[lo + 1 : hi])) % 2) else 1.0
                    row = mask_to_idx[mask ^ (1 << src) ^ (1 << dst)]
                    h70[row, col] += t_ij * sgn

    def _perm_op_70(site_perm: list[int]) -> np.ndarray:
        P = np.zeros((70, 70), dtype=np.float64)
        for col in range(70):
            occ_sites = [i for i in range(N_SITES) if occ70[col, i]]
            mapped = [site_perm[i] for i in occ_sites]
            inv = sum(
                1
                for a in range(len(mapped))
                for b in range(a + 1, len(mapped))
                if mapped[a] > mapped[b]
            )
            sgn = -1.0 if (inv % 2) else 1.0
            new_mask = sum(1 << s for s in mapped)
            P[mask_to_idx[new_mask], col] = sgn
        return P

    perm_x = [(1 - (s // 4)) * 4 + (s % 4) for s in range(N_SITES)]
    perm_y = [(s // 4) * 4 + (3 - (s % 4)) for s in range(N_SITES)]
    Px = _perm_op_70(perm_x)
    Py = _perm_op_70(perm_y)
    px_map = np.argmax(np.abs(Px), axis=0)
    px_sgn = Px[px_map, np.arange(70)]
    py_map = np.argmax(np.abs(Py), axis=0)
    py_sgn = Py[py_map, np.arange(70)]

    def _act_g(idx: int, gx: int, gy: int, gs: int) -> tuple[int, float]:
        d, u = divmod(idx, 70)
        sgn = 1.0
        if gx:
            sgn *= float(px_sgn[d] * px_sgn[u])
            d, u = int(px_map[d]), int(px_map[u])
        if gy:
            sgn *= float(py_sgn[d] * py_sgn[u])
            d, u = int(py_map[d]), int(py_map[u])
        if gs:
            d, u = u, d
        return d * 70 + u, sgn

    dim = 4900
    visited = np.zeros(dim, dtype=bool)
    sector_vecs: dict[tuple[int, int, int], list[list[tuple[int, float]]]] = {
        (sx, sy, ss): [] for sx in (1, -1) for sy in (1, -1) for ss in (1, -1)
    }
    for idx in range(dim):
        if visited[idx]:
            continue
        orbit: dict[tuple[int, int, int], tuple[int, float]] = {}
        for gx in (0, 1):
            for gy in (0, 1):
                for gs in (0, 1):
                    j, sgn = _act_g(idx, gx, gy, gs)
                    visited[j] = True
                    orbit[(gx, gy, gs)] = (j, sgn)
        for sx in (1, -1):
            for sy in (1, -1):
                for ss in (1, -1):
                    coeffs: dict[int, float] = {}
                    for (gx, gy, gs), (j, sgn) in orbit.items():
                        ch = (sx if gx else 1) * (sy if gy else 1) * (ss if gs else 1)
                        coeffs[j] = coeffs.get(j, 0.0) + ch * sgn
                    norm2 = sum(v * v for v in coeffs.values())
                    if norm2 > 1e-12:
                        inv_n = 1.0 / math.sqrt(norm2)
                        sector_vecs[(sx, sy, ss)].append(
                            [(j, v * inv_n) for j, v in coeffs.items() if abs(v) > 1e-12]
                        )

    B_blocks: list[np.ndarray] = []
    for vecs in sector_vecs.values():
        B = np.zeros((dim, len(vecs)), dtype=np.float64)
        for col, entries in enumerate(vecs):
            for row, val in entries:
                B[row, col] = val
        B_blocks.append(B)

    occ_f = occ70.astype(np.float64)
    doublons = (occ_f @ occ_f.T).ravel()
    eye70 = np.eye(70, dtype=np.float64)
    H_kin = np.kron(h70, eye70) + np.kron(eye70, h70)
    occ_d_full = np.repeat(occ_f, 70, axis=0)
    occ_u_full = np.tile(occ_f, (70, 1))

    _EXACT_SYMMETRY_CACHE.update(
        {
            "space": sp_full,
            "H_kin": H_kin,
            "doublons": doublons,
            "B_blocks": B_blocks,
            "occ_d_full": occ_d_full,
            "occ_u_full": occ_u_full,
        }
    )
    return _EXACT_SYMMETRY_CACHE


def _exact_diag_observables(
    probs: np.ndarray,
    occ_d: np.ndarray,
    occ_u: np.ndarray,
    edges: list[tuple[int, int]],
) -> dict[str, float]:
    """Compute exact diagonal observables from Fock probabilities `probs` `(4900,)`."""
    n_d = probs @ occ_d  # (8,)
    n_u = probs @ occ_u  # (8,)
    cd = occ_d - n_d[None, :]
    cu = occ_u - n_u[None, :]
    cov_dd = (cd * probs[:, None]).T @ cd
    cov_uu = (cu * probs[:, None]).T @ cu
    cov_du = (cd * probs[:, None]).T @ cu

    sz = 0.5 * (occ_u - occ_d)
    nn_sz = float(np.mean([np.sum(probs * sz[:, i] * sz[:, j]) for i, j in edges]))
    doublon = float(np.mean(probs @ (occ_d * occ_u)))
    off_mask = ~np.eye(N_SITES, dtype=bool)
    return {
        "doublon_density": doublon,
        "nn_sz_sz": nn_sz,
        "cov_dn_dn_nn": float(np.mean([cov_dd[i, j] for i, j in edges])),
        "cov_up_up_nn": float(np.mean([cov_uu[i, j] for i, j in edges])),
        "max_offdiag_cov_dn_dn": float(np.max(cov_dd[off_mask])),
        "max_offdiag_cov_up_up": float(np.max(cov_uu[off_mask])),
        "cov_dn_up_onsite": float(np.mean(np.diag(cov_du))),
        "cov_dn_up_nn": float(np.mean([cov_du[i, j] for i, j in edges])),
    }


def exact_hubbard_2x4_reference(
    U: float,
    *,
    T: float = 1.0,
    include_full_spectrum: bool = True,
) -> dict[str, Any]:
    """Compute exact open 2x4 Hubbard references via `gaussianx.fock`."""
    cache_key = (float(U), float(T), bool(include_full_spectrum))
    if cache_key in _EXACT_REF_CACHE:
        return _EXACT_REF_CACHE[cache_key]

    H = open_2x4_hubbard(U)
    edges = open_2x4_edges(H)
    sym = _get_2x4_symmetry_data()
    sp = sym["space"]

    t0 = time.perf_counter()
    op_matvec = fock.compile_operator(H, sp, mode="matvec")
    e0_lanczos, psi0_lanczos = fock.ground_state(
        op_matvec, m=45, max_restarts=6, tol=1e-11, seed=42
    )
    t_lanczos = time.perf_counter() - t0
    p0_lanczos = np.asarray(jnp.abs(psi0_lanczos) ** 2, dtype=np.float64)
    obs_t0 = _exact_diag_observables(p0_lanczos, sym["occ_d_full"], sym["occ_u_full"], edges)

    out: dict[str, Any] = {
        "U": float(U),
        "dim": int(sp.dim),
        "T0": {
            "energy": float(e0_lanczos),
            "free_energy": float(e0_lanczos),
            "entropy": 0.0,
            "lanczos_time_s": float(t_lanczos),
            **obs_t0,
        },
    }

    if not include_full_spectrum:
        _EXACT_REF_CACHE[cache_key] = out
        return out

    t1 = time.perf_counter()
    H_mat = sym["H_kin"] + np.diag(float(U) * sym["doublons"])
    all_evals: list[np.ndarray] = []
    block_data: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for B in sym["B_blocks"]:
        Hb = B.T @ (H_mat @ B)
        ev, evec = scipy.linalg.eigh(Hb)
        all_evals.append(ev)
        block_data.append((B, ev, evec))

    evals = np.sort(np.concatenate(all_evals))
    e0_dense = float(evals[0])
    lanczos_vs_dense_err = abs(float(e0_lanczos) - e0_dense)
    tr_err = abs(float(np.sum(evals) - np.trace(H_mat)))
    tr2_err = abs(float(np.sum(evals**2) - np.sum(H_mat * H_mat)))
    if lanczos_vs_dense_err > 1e-10 or tr_err > 1e-9:
        raise RuntimeError(
            f"Exact spectrum consistency check failed: |E0_lanczos - E0_dense|={lanczos_vs_dense_err:.3e}, "
            f"tr_err={tr_err:.3e}."
        )

    beta = 1.0 / float(T)
    boltz = np.exp(-beta * (evals - e0_dense))
    Z = float(np.sum(boltz))
    F_T = e0_dense - float(T) * math.log(Z)
    E_T = float(np.sum(boltz * evals) / Z)
    S_T = (E_T - F_T) / float(T)

    p_T = np.zeros(int(sp.dim), dtype=np.float64)
    for B, ev, evec in block_data:
        w_b = np.exp(-beta * (ev - e0_dense)) / Z
        Psi_b = B @ evec
        p_T += (Psi_b**2) @ w_b
    obs_T = _exact_diag_observables(p_T, sym["occ_d_full"], sym["occ_u_full"], edges)
    t_dense = time.perf_counter() - t1

    out["T0"]["dense_e0_diff"] = float(lanczos_vs_dense_err)
    out["T_finite"] = {
        "T": float(T),
        "energy": E_T,
        "free_energy": F_T,
        "entropy": S_T,
        "dense_time_s": float(t_dense),
        "trace_err": float(tr_err),
        "trace2_err": float(tr2_err),
        **obs_T,
    }
    _EXACT_REF_CACHE[cache_key] = out
    return out


def _gaussian_reference_observables(
    ref: vqs.SpinSlater | vqs.CanonicalSpinSlater,
    H: operator.Hubbard,
    T: float,
) -> dict[str, float]:
    """Exact analytic energy, free energy, entropy, doublons, spin, and density covariances of a Gaussian reference."""
    edges = open_2x4_edges(H)
    if isinstance(ref, vqs.SpinSlater):
        P_dn = np.asarray(ref.down @ ref.down.conj().T).real
        P_up = np.asarray(ref.up @ ref.up.conj().T).real
        S_val = 0.0
    else:
        P_dn_j, P_up_j = ref.one_body_density()
        P_dn = np.asarray(P_dn_j).real
        P_up = np.asarray(P_up_j).real
        S_val = float(ref.entropy())

    E_val = float(ref.expect(H))
    n_dn = np.diag(P_dn)
    n_up = np.diag(P_up)
    cov_dd = np.asarray(exact_density_correlations_down(ref)).real
    if isinstance(ref, vqs.SpinSlater):
        cov_uu = np.diag(n_up) - P_up * P_up
    else:
        swapped = vqs.CanonicalSpinSlater(
            V_dn=ref.V_up, V_up=ref.V_dn, x_dn=ref.x_up, x_up=ref.x_dn, n_dn=ref.n_up, n_up=ref.n_dn
        )
        cov_uu = np.asarray(exact_density_correlations_down(swapped)).real

    sz_mean = 0.5 * (n_up - n_dn)
    nn_sz_sz = float(
        np.mean(
            [
                sz_mean[i] * sz_mean[j] + 0.25 * (cov_dd[i, j] + cov_uu[i, j])
                for i, j in edges
            ]
        )
    )
    off_mask = ~np.eye(N_SITES, dtype=bool)
    return {
        "energy": E_val,
        "free_energy": E_val - float(T) * S_val,
        "entropy": S_val,
        "doublon_density": float(np.mean(n_dn * n_up)),
        "nn_sz_sz": nn_sz_sz,
        "cov_dn_dn_nn": float(np.mean([cov_dd[i, j] for i, j in edges])),
        "cov_up_up_nn": float(np.mean([cov_uu[i, j] for i, j in edges])),
        "max_offdiag_cov_dn_dn": float(np.max(cov_dd[off_mask])),
        "max_offdiag_cov_up_up": float(np.max(cov_uu[off_mask])),
        "cov_dn_up_onsite": 0.0,
        "cov_dn_up_nn": 0.0,
    }


@jax.jit
def _jit_solve_canonical_lbfgs(H, Vd0, Vu0, p0, T_arr):
    def _build(p):
        return vqs.CanonicalSpinSlater(
            V_dn=Vd0 @ expm(skew_matrix_from_vec(p["a_dn"])),
            V_up=Vu0 @ expm(skew_matrix_from_vec(p["a_up"])),
            x_dn=p["x_dn"] - jnp.mean(p["x_dn"]),
            x_up=p["x_up"] - jnp.mean(p["x_up"]),
            n_dn=N_DN,
            n_up=N_UP,
        )

    res = minimizers.lbfgs(
        lambda p: _build(p).free_energy(H, T_arr), p0, gtol=1e-10, max_steps=300
    )
    return _build(res.x)


_GAUSSIAN_BASELINE_CACHE: dict[tuple[float, float], tuple[Any, dict[str, float]]] = {}


def solve_gaussian_baseline(
    H: operator.Hubbard,
    T: float,
) -> tuple[vqs.SpinSlater | vqs.CanonicalSpinSlater, dict[str, float]]:
    """Compute the converged Gaussian Slater (`T = 0`) or `CanonicalSpinSlater` (`T > 0`) baseline."""
    u_key = float(jnp.mean(jnp.asarray(H.U)))
    cache_key = (u_key, float(T))
    if cache_key in _GAUSSIAN_BASELINE_CACHE:
        return _GAUSSIAN_BASELINE_CACHE[cache_key]

    x_g, y_g = np.indices(LATTICE_SHAPE)
    parity = (1.0 - 2.0 * ((x_g + y_g) % 2)).ravel()
    rng = np.random.default_rng(123)

    if T == 0.0:
        h_dn = H.hopping + jnp.diag(1.5 * parity + 0.05 * rng.normal(size=N_SITES))
        h_up = H.hopping + jnp.diag(-1.5 * parity + 0.05 * rng.normal(size=N_SITES))
        sl0 = vqs.SpinSlater(
            down=jnp.linalg.eigh(h_dn)[1][:, :N_DN],
            up=jnp.linalg.eigh(h_up)[1][:, :N_UP],
        )
        sol = driver.GroundState(H, sl0, solver="riemannian_bb", dt=0.2).solve(
            tol=1e-10, max_steps=600
        )
        out = (sol.state, _gaussian_reference_observables(sol.state, H, 0.0))
        _GAUSSIAN_BASELINE_CACHE[cache_key] = out
        return out

    h_dn = H.hopping + jnp.diag(2.0 * parity + 0.05 * rng.normal(size=N_SITES))
    h_up = H.hopping + jnp.diag(-2.0 * parity + 0.05 * rng.normal(size=N_SITES))
    e_dn, Vd0 = jnp.linalg.eigh(h_dn)
    e_up, Vu0 = jnp.linalg.eigh(h_up)
    p0 = {
        "a_dn": jnp.zeros((N_SKEW,), dtype=jnp.float64),
        "a_up": jnp.zeros((N_SKEW,), dtype=jnp.float64),
        "x_dn": (e_dn - jnp.mean(e_dn)) / float(T),
        "x_up": (e_up - jnp.mean(e_up)) / float(T),
    }
    st = _jit_solve_canonical_lbfgs(H, Vd0, Vu0, p0, jnp.asarray(float(T), dtype=jnp.float64))
    out = (st, _gaussian_reference_observables(st, H, float(T)))
    _GAUSSIAN_BASELINE_CACHE[cache_key] = out
    return out


# ---------------------------------------------------------------------------
# Ansatz parameterization helpers
# ---------------------------------------------------------------------------


def build_ansatz(
    base_ref: vqs.SpinSlater | vqs.CanonicalSpinSlater,
    T: float,
) -> tuple[Any, Any, dict[str, int]]:
    """Build `(state_fn, make_params, probe_indices)` for `base_ref` and temperature `T`."""
    is_thermal = T > 0.0
    if is_thermal:
        assert isinstance(base_ref, vqs.CanonicalSpinSlater)
        x_dn0, x_up0 = base_ref.x_dn, base_ref.x_up

        def make_params(
            seed: int,
            *,
            b0_scale: float = 0.01,
            bk_scale: float = 0.01,
            a_scale: float = 0.0,
        ) -> dict[str, Array]:
            rng = np.random.default_rng(seed)
            return {
                "a_dn": jnp.asarray(rng.normal(scale=a_scale, size=(N_SKEW,)), dtype=jnp.float64),
                "a_up": jnp.asarray(rng.normal(scale=a_scale, size=(N_SKEW,)), dtype=jnp.float64),
                "b0": jnp.asarray(rng.normal(scale=b0_scale, size=(N_SKEW,)), dtype=jnp.float64),
                "bk": jnp.asarray(
                    rng.normal(scale=bk_scale, size=(N_SITES, N_SKEW)), dtype=jnp.float64
                ),
                "x_dn": jnp.asarray(x_dn0, dtype=jnp.float64),
                "x_up": jnp.asarray(x_up0, dtype=jnp.float64),
            }

    else:
        assert isinstance(base_ref, vqs.SpinSlater)

        def make_params(
            seed: int,
            *,
            b0_scale: float = 0.01,
            bk_scale: float = 0.01,
            a_scale: float = 0.0,
        ) -> dict[str, Array]:
            rng = np.random.default_rng(seed)
            return {
                "a_dn": jnp.asarray(rng.normal(scale=a_scale, size=(N_SKEW,)), dtype=jnp.float64),
                "a_up": jnp.asarray(rng.normal(scale=a_scale, size=(N_SKEW,)), dtype=jnp.float64),
                "b0": jnp.asarray(rng.normal(scale=b0_scale, size=(N_SKEW,)), dtype=jnp.float64),
                "bk": jnp.asarray(
                    rng.normal(scale=bk_scale, size=(N_SITES, N_SKEW)), dtype=jnp.float64
                ),
            }

    def state_fn(params: dict[str, Array]) -> vqs.NonGaussian:
        return ansatz_state(base_ref, params)

    bond_01_idx = _edge_skew_index(0, 1)
    p_zero = make_params(0, b0_scale=0.0, bk_scale=0.0, a_scale=0.0)
    p_b0_probe = {**p_zero, "b0": p_zero["b0"].at[bond_01_idx].set(1.0)}
    p_bk_probe = {**p_zero, "bk": p_zero["bk"].at[0, bond_01_idx].set(1.0)}
    th_zero, _ = real_chart(p_zero)
    th_b0, _ = real_chart(p_b0_probe)
    th_bk, _ = real_chart(p_bk_probe)
    idx_layer_angle = int(jnp.argmax(jnp.abs(th_b0 - th_zero)))
    idx_changed_control = int(jnp.argmax(jnp.abs(th_bk - th_zero)))
    if idx_layer_angle == idx_changed_control:
        raise RuntimeError(
            "Probe indices for layer_angle and changed_control collided; check real_chart mapping."
        )

    probe_indices = {
        "layer_angle": idx_layer_angle,
        "changed_control": idx_changed_control,
        "n_params": int(th_b0.shape[0]),
    }
    return state_fn, make_params, probe_indices


# ---------------------------------------------------------------------------
# Stage 2: Paired Frozen-Snapshot Agreement Across All 3 Estimators
# ---------------------------------------------------------------------------


def _slice_joint_samples(samp, start: int, stop: int) -> FockSamples:
    return FockSamples(
        s_dn_idx=samp.s_dn_idx[start:stop],
        s_up_idx=samp.s_up_idx[start:stop],
        a_dn_idx=None if samp.a_dn_idx is None else samp.a_dn_idx[start:stop],
        a_up_idx=None if samp.a_up_idx is None else samp.a_up_idx[start:stop],
    )


def _time_and_mem(fn, *args) -> tuple[Any, float, float]:
    """Warm up once, then measure post-JIT wall time (s) and `tracemalloc` peak host memory (MB)."""
    warm = fn(*args)
    jax.block_until_ready(warm)

    tracemalloc.start()
    t0 = time.perf_counter()
    out = fn(*args)
    jax.block_until_ready(out)
    elapsed_s = time.perf_counter() - t0
    _host_copy = jax.tree.map(lambda x: np.array(x, copy=True), jax.device_get(out))
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del _host_copy
    return out, float(elapsed_s), float(peak_bytes) / (1024.0 * 1024.0)


def _paired_chunk_se(a_chunks: np.ndarray, b_chunks: np.ndarray) -> float:
    diff = a_chunks - b_chunks
    k = len(diff)
    if k <= 1:
        return 0.0
    return float(np.std(diff, ddof=1) / math.sqrt(k))


def run_paired_snapshot_benchmark(
    H: operator.Hubbard,
    base_ref: vqs.SpinSlater | vqs.CanonicalSpinSlater,
    params: dict[str, Array],
    probe_indices: dict[str, int],
    *,
    n_paired: int = 512,
    max_paired: int = 2048,
    n_chunks: int = 16,
    z_tol: float = 3.5,
    seed: int = 101,
    stale_control: bool = False,
) -> dict[str, Any]:
    """Evaluate all 3 exact-entropy estimators on the same frozen snapshot and paired Born draws.

    Uses module-level PyTree-traced JAX kernels so compilation is amortized
    across all `U` values and snapshots. Automatically doubles `n_paired` up to
    `max_paired` if any pairwise energy or probe-force discrepancy exceeds
    `z_tol` paired standard errors.
    """
    idx_ctrl = probe_indices["changed_control"]
    idx_ang = probe_indices["layer_angle"]

    n_cur = int(n_paired)
    attempt = 0
    report: dict[str, Any] = {}

    while True:
        attempt += 1
        k_eff = min(n_chunks, max(4, n_cur // 16))
        if n_cur % k_eff != 0:
            raise ValueError(f"n_paired={n_cur} must be divisible by n_chunks={k_eff}.")
        chunk_size = n_cur // k_eff

        samp_raw = _jit_sample_joint(
            base_ref, params, jax.random.PRNGKey(seed + 1000 * attempt), n_samples=n_cur
        )
        jax.block_until_ready(samp_raw.s_dn_idx)
        w_unif = jnp.full((n_cur,), 1.0 / n_cur, dtype=jnp.float64)
        samp = FockSamples(
            s_dn_idx=samp_raw.s_dn_idx,
            s_up_idx=samp_raw.s_up_idx,
            a_dn_idx=samp_raw.a_dn_idx,
            a_up_idx=samp_raw.a_up_idx,
            weights=w_unif,
            log_prob=None,
        )
        samp_dm = _down_fock_samples(samp_raw, weights=w_unif)
        rejected_moves = 0

        cov_res, cov_t, cov_mem = _time_and_mem(
            lambda s: _jit_eval_cov(H, base_ref, params, s, stale_control=stale_control), samp
        )
        ck_res, ck_t, ck_mem = _time_and_mem(
            lambda s: _jit_eval_ck(H, base_ref, params, s, stale_control=stale_control), samp
        )
        ff_res, ff_t, ff_mem = _time_and_mem(
            lambda s: _jit_eval_ff(H, base_ref, params, s), samp_dm
        )
        dm_res, dm_t, dm_mem = _time_and_mem(
            lambda s: _jit_eval_dm(H, base_ref, params, s, stale_control=stale_control), samp_dm
        )

        e_cov_vec = np.asarray(cov_res.E_loc.real, dtype=np.float64)
        e_ck_vec = np.asarray((ck_res.Hpsi / ck_res.psi).real, dtype=np.float64)
        e_ff_vec = np.asarray(ff_res.local_energy.real, dtype=np.float64)
        e_dm_vec = np.asarray(dm_res.local_energy.real, dtype=np.float64)

        bessel = chunk_size / max(chunk_size - 1, 1)
        f_chunks = {
            "joint_cov": np.zeros((k_eff, 2), dtype=np.float64),
            "joint_conn_ket": np.zeros((k_eff, 2), dtype=np.float64),
            "collapsed_full_fock": np.zeros((k_eff, 2), dtype=np.float64),
            "collapsed_down_marginal": np.zeros((k_eff, 2), dtype=np.float64),
        }
        use_weight_mask = n_cur <= 128
        for b in range(k_eff):
            start_b, stop_b = b * chunk_size, (b + 1) * chunk_size
            if use_weight_mask:
                w_np = np.zeros(n_cur, dtype=np.float64)
                w_np[start_b:stop_b] = 1.0 / chunk_size
                w_j = jnp.asarray(w_np, dtype=jnp.float64)
                sl = FockSamples(
                    s_dn_idx=samp_raw.s_dn_idx,
                    s_up_idx=samp_raw.s_up_idx,
                    a_dn_idx=samp_raw.a_dn_idx,
                    a_up_idx=samp_raw.a_up_idx,
                    weights=w_j,
                    log_prob=None,
                )
                sl_dm = _down_fock_samples(samp_raw, weights=w_j)
            else:
                sl_raw = _slice_joint_samples(samp_raw, start_b, stop_b)
                w_c = jnp.full((chunk_size,), 1.0 / chunk_size, dtype=jnp.float64)
                sl = FockSamples(
                    s_dn_idx=sl_raw.s_dn_idx,
                    s_up_idx=sl_raw.s_up_idx,
                    a_dn_idx=sl_raw.a_dn_idx,
                    a_up_idx=sl_raw.a_up_idx,
                    weights=w_c,
                    log_prob=None,
                )
                sl_dm = _down_fock_samples(sl_raw, weights=w_c)
            rc = _jit_eval_cov(H, base_ref, params, sl, stale_control=stale_control)
            rk = _jit_eval_ck(H, base_ref, params, sl, stale_control=stale_control)
            rf = _jit_eval_ff(H, base_ref, params, sl_dm)
            rd = _jit_eval_dm(H, base_ref, params, sl_dm, stale_control=stale_control)
            f_chunks["joint_cov"][b] = [
                float(rc.force_flat[idx_ctrl]) * bessel,
                float(rc.force_flat[idx_ang]) * bessel,
            ]
            f_chunks["joint_conn_ket"][b] = [
                float(rk.force_flat[idx_ctrl]),
                float(rk.force_flat[idx_ang]),
            ]
            f_chunks["collapsed_full_fock"][b] = [
                float(rf.force_flat[idx_ctrl]),
                float(rf.force_flat[idx_ang]),
            ]
            f_chunks["collapsed_down_marginal"][b] = [
                float(rd.force_flat[idx_ctrl]),
                float(rd.force_flat[idx_ang]),
            ]

        est_objs = {
            "joint_cov": (cov_res, e_cov_vec, cov_t, cov_mem, float(cov_res.min_abs_amp)),
            "joint_conn_ket": (ck_res, e_ck_vec, ck_t, ck_mem, float(ck_res.min_abs_amp)),
            "collapsed_full_fock": (
                ff_res,
                e_ff_vec,
                ff_t,
                ff_mem,
                float(math.sqrt(max(float(ff_res.min_diag_prob), 0.0))),
            ),
            "collapsed_down_marginal": (
                dm_res,
                e_dm_vec,
                dm_t,
                dm_mem,
                float(math.sqrt(max(float(dm_res.min_diag_prob), 0.0))),
            ),
        }

        estimators_summary: dict[str, dict[str, float]] = {}
        for name, (res, e_vec, wt, mem_mb, min_amp) in est_objs.items():
            f_flat = np.asarray(res.force_flat, dtype=np.float64)
            f_var = np.asarray(res.force_var, dtype=np.float64)
            estimators_summary[name] = {
                "energy": float(res.energy),
                "energy_se": float(np.std(e_vec, ddof=1) / math.sqrt(n_cur)),
                "force_changed_control": float(f_flat[idx_ctrl]),
                "force_changed_control_se": float(math.sqrt(max(f_var[idx_ctrl], 0.0) / n_cur)),
                "force_layer_angle": float(f_flat[idx_ang]),
                "force_layer_angle_se": float(math.sqrt(max(f_var[idx_ang], 0.0) / n_cur)),
                "max_force_var": float(np.max(f_var)),
                "median_force_var": float(np.median(f_var)),
                "second_moment": float(res.second_moment),
                "min_abs_amp": min_amp,
                "wall_time_s": wt,
                "peak_mem_mb": mem_mb,
                "rejected_moves": rejected_moves,
            }

        pair_names = [
            ("joint_cov", "collapsed_full_fock"),
            ("joint_cov", "collapsed_down_marginal"),
            ("joint_conn_ket", "collapsed_down_marginal"),
            ("collapsed_full_fock", "collapsed_down_marginal"),
            ("joint_cov", "joint_conn_ket"),
        ]
        e_vecs = {
            "joint_cov": e_cov_vec,
            "joint_conn_ket": e_ck_vec,
            "collapsed_full_fock": e_ff_vec,
            "collapsed_down_marginal": e_dm_vec,
        }
        pairwise: dict[str, dict[str, float | bool]] = {}
        all_agree = True
        max_z_overall = 0.0

        for a_name, b_name in pair_names:
            key_str = f"{a_name}__vs__{b_name}"
            de_vec = e_vecs[a_name] - e_vecs[b_name]
            de = float(
                estimators_summary[a_name]["energy"] - estimators_summary[b_name]["energy"]
            )
            de_se = float(np.std(de_vec, ddof=1) / math.sqrt(n_cur))
            z_e = 0.0 if abs(de) <= 1e-11 else abs(de) / max(de_se, 1e-12)

            d_ctrl = float(
                estimators_summary[a_name]["force_changed_control"]
                - estimators_summary[b_name]["force_changed_control"]
            )
            se_ctrl = _paired_chunk_se(f_chunks[a_name][:, 0], f_chunks[b_name][:, 0])
            z_ctrl = 0.0 if abs(d_ctrl) <= 1e-10 else abs(d_ctrl) / max(se_ctrl, 1e-12)

            d_ang = float(
                estimators_summary[a_name]["force_layer_angle"]
                - estimators_summary[b_name]["force_layer_angle"]
            )
            se_ang = _paired_chunk_se(f_chunks[a_name][:, 1], f_chunks[b_name][:, 1])
            z_ang = 0.0 if abs(d_ang) <= 1e-10 else abs(d_ang) / max(se_ang, 1e-12)

            fa = np.asarray(est_objs[a_name][0].force_flat, dtype=np.float64)
            fb = np.asarray(est_objs[b_name][0].force_flat, dtype=np.float64)
            max_abs_vec_diff = float(np.max(np.abs(fa - fb)))

            pair_max_z = max(z_e, z_ctrl, z_ang)
            max_z_overall = max(max_z_overall, pair_max_z)
            pair_ok = (
                math.isfinite(pair_max_z)
                and z_e <= z_tol
                and z_ctrl <= z_tol
                and z_ang <= z_tol
            )
            if not pair_ok:
                all_agree = False
            pairwise[key_str] = {
                "energy_diff": de,
                "energy_paired_se": de_se,
                "energy_z": float(z_e),
                "changed_control_diff": d_ctrl,
                "changed_control_paired_se": se_ctrl,
                "changed_control_z": float(z_ctrl),
                "layer_angle_diff": d_ang,
                "layer_angle_paired_se": se_ang,
                "layer_angle_z": float(z_ang),
                "max_abs_force_vec_diff": max_abs_vec_diff,
                "agreed": pair_ok,
            }

        finite_ok = all(
            math.isfinite(d["energy"])
            and math.isfinite(d["force_changed_control"])
            and math.isfinite(d["force_layer_angle"])
            and d["min_abs_amp"] > 1e-8
            for d in estimators_summary.values()
        )
        gate_passed = bool(all_agree and finite_ok)

        report = {
            "n_paired_used": n_cur,
            "n_chunks": k_eff,
            "attempts": attempt,
            "rejected_moves": rejected_moves,
            "z_tol": float(z_tol),
            "max_z_overall": float(max_z_overall),
            "gate_passed": gate_passed,
            "probe_indices": probe_indices,
            "estimators": estimators_summary,
            "pairwise": pairwise,
        }

        if gate_passed or (n_cur * 2 > max_paired):
            break
        n_cur *= 2

    return report


# ---------------------------------------------------------------------------
# Stage 3: Open 2x4 Moving-Node Qualification Probe
# ---------------------------------------------------------------------------


def _make_rung_probe_objects() -> tuple[vqs.SpinSlater, Array, Array]:
    W_rung = np.zeros((N_SITES, N_DN), dtype=np.float64)
    for r in range(4):
        W_rung[r, r] = 1.0 / math.sqrt(2.0)
        W_rung[r + 4, r] = 1.0 / math.sqrt(2.0)
    ref_rung = vqs.SpinSlater(
        down=jnp.asarray(W_rung, dtype=jnp.float64),
        up=jnp.asarray(W_rung, dtype=jnp.float64),
    )
    G_rung = np.zeros((N_SITES, N_SITES, N_SITES), dtype=np.float64)
    for r in range(4):
        i, j = r, r + 4
        G_rung[i, i, j] = -1.0
        G_rung[i, j, i] = 1.0
        G_rung[j, i, j] = 1.0
        G_rung[j, j, i] = -1.0
    return (
        ref_rung,
        jnp.asarray(G_rung, dtype=jnp.float64),
        jnp.zeros((N_SITES, N_SITES), dtype=jnp.float64),
    )


def run_moving_node_probe(
    U: float = 4.0,
    *,
    n_samples: int = 512,
    seed: int = 42,
    near_delta: float = 1.0e-2,
    run_qualify: bool = True,
) -> dict[str, Any]:
    """Verify exact moving-node failure of covariance/full_fock and recovery by connected-ket & down-marginal."""
    H = open_2x4_hubbard(U)
    ref_rung, G_rung_j, B0_zero = _make_rung_probe_objects()

    def rung_state_fn(alpha: Array) -> vqs.NonGaussian:
        th = alpha - jnp.asarray(0.25 * math.pi, dtype=jnp.float64)
        return vqs.NonGaussian(ref_rung, SpinControlledRotation(B_k=th * G_rung_j, B_0=B0_zero))

    sample_rung = jax.jit(
        lambda a, k: rung_state_fn(a).transformation.sample_joint(
            k, ref_rung, n_samples=n_samples
        )
    )
    cov_j = jax.jit(lambda a, s: fock_covariance_force(H, rung_state_fn, a, s))
    ck_j = jax.jit(lambda a, s: fock_connected_ket_force(H, rung_state_fn, a, s, mode="sampled"))
    ff_j = jax.jit(
        lambda a, s: fock_collapsed_kernel_force(
            H, rung_state_fn, a, s, kernel="full_fock", mode="sampled"
        )
    )
    dm_j = jax.jit(
        lambda a, s: fock_collapsed_kernel_force(
            H, rung_state_fn, a, s, kernel="down_marginal", mode="sampled"
        )
    )

    cases = [
        ("exact_node", 0.5 * math.pi),
        ("near_node", 0.5 * math.pi - float(near_delta)),
        ("regular", math.pi / 3.0),
    ]
    results: dict[str, dict[str, Any]] = {}

    for idx, (label, alpha_val) in enumerate(cases):
        a = jnp.asarray(alpha_val, dtype=jnp.float64)
        samp = sample_rung(a, jax.random.PRNGKey(seed + idx))
        cov_r = cov_j(a, samp)
        ck_r = ck_j(a, samp)
        ff_r = ff_j(a, samp)
        dm_r = dm_j(a, samp)

        if label == "exact_node" and run_qualify:
            try:
                rep = qualify_node_support(
                    H, rung_state_fn, a, samp, max_exact_dim=None, strict=True
                )
                qualify_passed = bool(rep.passed)
                qualify_abs_diff = float(rep.force_abs_diff)
                qualify_reasons = list(rep.reasons)
                strict_raised = False
            except ValueError as exc:
                qualify_passed = False
                qualify_abs_diff = abs(float(cov_r.force) - float(ck_r.force))
                qualify_reasons = [str(exc)]
                strict_raised = True
        else:
            # Fast check from already-compiled cov_r vs ck_r (avoids redundant eager recompilations)
            qualify_abs_diff = abs(float(cov_r.force) - float(ck_r.force))
            tol_chk = 1e-4 + 1e-2 * abs(float(ck_r.force))
            qualify_passed = qualify_abs_diff <= tol_chk
            strict_raised = not qualify_passed
            qualify_reasons = (
                []
                if qualify_passed
                else [f"Covariance vs connected-ket diff = {qualify_abs_diff:.3e} > {tol_chk:.3e}."]
            )

        exact_E = 4.0 * (U * (math.cos(alpha_val) ** 2) - 2.0 * math.sin(2.0 * alpha_val))
        exact_g = 4.0 * (-U * math.sin(2.0 * alpha_val) - 4.0 * math.cos(2.0 * alpha_val))
        results[label] = {
            "alpha": float(alpha_val),
            "exact_energy": float(exact_E),
            "exact_force": float(exact_g),
            "rejected_moves": 0,
            "cov_energy": float(cov_r.energy),
            "cov_force": float(cov_r.force),
            "cov_force_var": float(cov_r.force_var[0]),
            "cov_min_abs_amp": float(cov_r.min_abs_amp),
            "conn_ket_energy": float(ck_r.energy),
            "conn_ket_force": float(ck_r.force),
            "conn_ket_force_var": float(ck_r.force_var[0]),
            "collapsed_ff_energy": float(ff_r.energy),
            "collapsed_ff_force": float(ff_r.force),
            "collapsed_ff_force_var": float(ff_r.force_var[0]),
            "collapsed_dm_energy": float(dm_r.energy),
            "collapsed_dm_force": float(dm_r.force),
            "collapsed_dm_force_var": float(dm_r.force_var[0]),
            "qualify_passed": qualify_passed,
            "qualify_strict_raised": bool(strict_raised),
            "qualify_force_abs_diff": qualify_abs_diff,
            "qualify_reasons": qualify_reasons,
        }

    return {
        "U": float(U),
        "n_samples": int(n_samples),
        "near_delta": float(near_delta),
        "cases": results,
    }


# ---------------------------------------------------------------------------
# Stage 4: 20 Damped Natural-Gradient Updates & 4096-Draw Validation
# ---------------------------------------------------------------------------


def evaluate_state_validation(
    H: operator.Hubbard,
    base_ref: vqs.SpinSlater | vqs.CanonicalSpinSlater,
    params: dict[str, Array],
    T: float,
    *,
    n_val_samples: int = 4096,
    seed: int = 9999,
) -> dict[str, float]:
    """Evaluate a state on `n_val_samples` fresh uncorrelated Born draws using cached JAX kernels."""
    edges = open_2x4_edges(H)
    val_samp = _jit_sample_joint(
        base_ref, params, jax.random.PRNGKey(seed), n_samples=n_val_samples
    )
    e_dm_j, e_joint_j, S_j, dbl_rb_j, orth_j, u_err_j, cov_dd_j = _jit_val_eval(
        H, base_ref, params, val_samp
    )
    e_dm = np.asarray(e_dm_j, dtype=np.float64)
    e_joint = np.asarray(e_joint_j, dtype=np.float64)
    dbl_rb_np = np.asarray(dbl_rb_j, dtype=np.float64)
    cov_dd_exact = np.asarray(cov_dd_j, dtype=np.float64)

    e_dm_mean = float(np.mean(e_dm))
    e_dm_se = float(np.std(e_dm, ddof=1) / math.sqrt(n_val_samples))
    e_joint_mean = float(np.mean(e_joint))
    e_joint_se = float(np.std(e_joint, ddof=1) / math.sqrt(n_val_samples))
    de_val = e_dm - e_joint
    val_pair_diff = float(e_dm_mean - e_joint_mean)
    val_pair_se = float(np.std(de_val, ddof=1) / math.sqrt(n_val_samples))

    S_val = float(S_j)
    F_dm = e_dm_mean - float(T) * S_val
    F_joint = e_joint_mean - float(T) * S_val

    d_bits = np.asarray(val_samp.bits_dn, dtype=np.float64)
    u_bits = np.asarray(val_samp.bits_up, dtype=np.float64)
    dbl_joint_vec = np.mean(d_bits * u_bits, axis=1)
    sz = 0.5 * (u_bits - d_bits)
    nn_sz_per_sample = np.mean([sz[:, i] * sz[:, j] for i, j in edges], axis=0)

    cd = d_bits - np.mean(d_bits, axis=0, keepdims=True)
    cu = u_bits - np.mean(u_bits, axis=0, keepdims=True)
    cov_dd_samp = (cd.T @ cd) / float(n_val_samples)
    cov_uu_samp = (cu.T @ cu) / float(n_val_samples)
    cov_du_samp = (cd.T @ cu) / float(n_val_samples)

    off_mask = ~np.eye(N_SITES, dtype=bool)
    return {
        "n_val_samples": int(n_val_samples),
        "rejected_moves": 0,
        "energy_dm": e_dm_mean,
        "energy_dm_se": e_dm_se,
        "energy_joint": e_joint_mean,
        "energy_joint_se": e_joint_se,
        "energy_dm_minus_joint": val_pair_diff,
        "energy_dm_minus_joint_se": val_pair_se,
        "entropy": S_val,
        "free_energy_dm": F_dm,
        "free_energy_joint": F_joint,
        "doublon_rb": float(np.mean(dbl_rb_np)),
        "doublon_rb_se": float(np.std(dbl_rb_np, ddof=1) / math.sqrt(n_val_samples)),
        "doublon_joint": float(np.mean(dbl_joint_vec)),
        "doublon_joint_se": float(np.std(dbl_joint_vec, ddof=1) / math.sqrt(n_val_samples)),
        "nn_sz_sz": float(np.mean(nn_sz_per_sample)),
        "nn_sz_sz_se": float(np.std(nn_sz_per_sample, ddof=1) / math.sqrt(n_val_samples)),
        "cov_dn_dn_nn_exact": float(np.mean([cov_dd_exact[i, j] for i, j in edges])),
        "cov_dn_dn_nn_samp": float(np.mean([cov_dd_samp[i, j] for i, j in edges])),
        "max_offdiag_cov_dn_dn_exact": float(np.max(cov_dd_exact[off_mask])),
        "cov_up_up_nn_samp": float(np.mean([cov_uu_samp[i, j] for i, j in edges])),
        "max_offdiag_cov_up_up_samp": float(np.max(cov_uu_samp[off_mask])),
        "cov_dn_up_onsite_samp": float(np.mean(np.diag(cov_du_samp))),
        "cov_dn_up_nn_samp": float(np.mean([cov_du_samp[i, j] for i, j in edges])),
        "orthonormality_err": float(orth_j),
        "unitarity_err": float(u_err_j),
    }


def train_damped_sr_multi_seed(
    H: operator.Hubbard,
    base_ref: vqs.SpinSlater | vqs.CanonicalSpinSlater,
    T: float,
    U: float,
    *,
    n_steps: int = 20,
    n_train_samples: int = 512,
    n_val_samples: int = 4096,
    seeds: tuple[int, ...] = (42, 43, 44),
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run `n_steps` damped natural-gradient (SR) updates across `seeds` and validate on `n_val_samples` draws."""
    _, make_params, _ = build_ansatz(base_ref, T)
    is_thermal = T > 0.0
    damping = 0.125 * float(U)
    dt0 = 0.6 / (float(U) * (1.0 + float(U) / 8.0))
    T_arr = jnp.asarray(float(T), dtype=jnp.float64)
    damp_arr = jnp.asarray(damping, dtype=jnp.float64)

    seed_records: list[dict[str, Any]] = []
    trajectories = np.zeros((len(seeds), n_steps), dtype=np.float64)

    for s_idx, seed in enumerate(seeds):
        t_seed = time.perf_counter()
        p = make_params(seed, b0_scale=0.01, bk_scale=0.01, a_scale=0.0)
        init_val = evaluate_state_validation(
            H, base_ref, p, T, n_val_samples=n_val_samples, seed=10_000 + 100 * seed
        )

        th0, _ = real_chart(p)
        vel = jnp.zeros_like(th0)
        ranks: list[int] = []
        for step in range(n_steps):
            raw = _jit_sample_joint(
                base_ref, p, jax.random.PRNGKey(20_000 + 1000 * seed + step), n_samples=n_train_samples
            )
            fs = dedup_down_samples(raw.s_dn_idx)
            decay = 0.5 * (1.0 + math.cos(math.pi * step / max(n_steps, 1))) * 0.6 + 0.4
            p, vel, obj_s, _, _, rank_s = _jit_sr_step(
                H,
                base_ref,
                p,
                vel,
                raw,
                fs,
                jnp.asarray(dt0 * decay, dtype=jnp.float64),
                T_arr,
                damp_arr,
                is_thermal=is_thermal,
            )
            trajectories[s_idx, step] = float(obj_s)
            ranks.append(int(rank_s))

        final_val = evaluate_state_validation(
            H, base_ref, p, T, n_val_samples=n_val_samples, seed=30_000 + 100 * seed
        )
        seed_records.append(
            {
                "seed": int(seed),
                "wall_time_s": float(time.perf_counter() - t_seed),
                "mean_gram_rank": float(np.mean(ranks)),
                "initial": init_val,
                "final": final_val,
            }
        )

    def _agg(section: str, key: str) -> tuple[float, float]:
        vals = np.array([rec[section][key] for rec in seed_records], dtype=np.float64)
        mean = float(np.mean(vals))
        se = float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0
        return mean, se

    def _pooled_mc_se(section: str, key_se: str) -> float:
        ses = np.array([rec[section][key_se] for rec in seed_records], dtype=np.float64)
        return float(math.sqrt(float(np.sum(ses**2))) / len(ses))

    agg_summary = {
        "n_seeds": len(seeds),
        "n_steps": int(n_steps),
        "n_train_samples": int(n_train_samples),
        "n_val_samples": int(n_val_samples),
        "damping": float(damping),
        "dt0": float(dt0),
        "initial_objective_mean": _agg("initial", "free_energy_dm")[0],
        "initial_objective_seed_se": _agg("initial", "free_energy_dm")[1],
        "initial_objective_mc_se": _pooled_mc_se("initial", "energy_dm_se"),
        "final_objective_mean": _agg("final", "free_energy_dm")[0],
        "final_objective_seed_se": _agg("final", "free_energy_dm")[1],
        "final_objective_mc_se": _pooled_mc_se("final", "energy_dm_se"),
        "final_objective_joint_mean": _agg("final", "free_energy_joint")[0],
        "final_objective_joint_mc_se": _pooled_mc_se("final", "energy_joint_se"),
        "final_energy_mean": _agg("final", "energy_dm")[0],
        "final_energy_seed_se": _agg("final", "energy_dm")[1],
        "final_entropy_mean": _agg("final", "entropy")[0],
        "final_entropy_seed_se": _agg("final", "entropy")[1],
        "final_doublon_mean": _agg("final", "doublon_rb")[0],
        "final_doublon_seed_se": _agg("final", "doublon_rb")[1],
        "final_doublon_joint_mean": _agg("final", "doublon_joint")[0],
        "final_nn_sz_sz_mean": _agg("final", "nn_sz_sz")[0],
        "final_nn_sz_sz_seed_se": _agg("final", "nn_sz_sz")[1],
        "final_cov_dn_dn_nn_exact_mean": _agg("final", "cov_dn_dn_nn_exact")[0],
        "final_max_offdiag_cov_dn_dn_exact": float(
            max(rec["final"]["max_offdiag_cov_dn_dn_exact"] for rec in seed_records)
        ),
        "final_cov_up_up_nn_samp_mean": _agg("final", "cov_up_up_nn_samp")[0],
        "final_max_offdiag_cov_up_up_samp": float(
            max(rec["final"]["max_offdiag_cov_up_up_samp"] for rec in seed_records)
        ),
        "final_cov_dn_up_onsite_mean": _agg("final", "cov_dn_up_onsite_samp")[0],
        "final_cov_dn_up_nn_mean": _agg("final", "cov_dn_up_nn_samp")[0],
        "max_orthonormality_err": float(
            max(rec["final"]["orthonormality_err"] for rec in seed_records)
        ),
        "max_unitarity_err": float(
            max(rec["final"]["unitarity_err"] for rec in seed_records)
        ),
    }

    return (
        {
            "summary": agg_summary,
            "seeds": seed_records,
        },
        {"trajectories": trajectories},
    )


# ---------------------------------------------------------------------------
# End-to-end cached regime runner & CLI entrypoint
# ---------------------------------------------------------------------------


def execute_regime(cfg: RegimeConfig) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run all benchmark stages for a single `(U, T)` regime with programmatic estimator gating."""
    H = open_2x4_hubbard(cfg.U)

    exact_ref = exact_hubbard_2x4_reference(
        cfg.U, T=1.0 if cfg.T == 0.0 else cfg.T, include_full_spectrum=(cfg.T > 0.0)
    )
    ref_entry = exact_ref["T0"] if cfg.T == 0.0 else exact_ref["T_finite"]
    base_ref, gaussian_obs = solve_gaussian_baseline(H, cfg.T)

    _, make_params, probe_indices = build_ansatz(base_ref, cfg.T)
    snap_params = make_params(cfg.snapshot_seed, b0_scale=0.08, bk_scale=0.08, a_scale=0.04)
    paired_report = run_paired_snapshot_benchmark(
        H,
        base_ref,
        snap_params,
        probe_indices,
        n_paired=cfg.n_paired,
        max_paired=cfg.max_paired,
        n_chunks=cfg.n_chunks,
        z_tol=cfg.z_tol,
        seed=cfg.snapshot_seed,
    )

    if not paired_report["gate_passed"]:
        raise RuntimeError(
            f"Paired 3-estimator agreement gate FAILED for (U={cfg.U}, T={cfg.T}) "
            f"after {paired_report['n_paired_used']} paired draws "
            f"(max_z={paired_report['max_z_overall']:.3f} > z_tol={cfg.z_tol}); "
            "refusing to proceed to variational training."
        )

    training_report, arrays = train_damped_sr_multi_seed(
        H,
        base_ref,
        cfg.T,
        cfg.U,
        n_steps=cfg.n_steps,
        n_train_samples=cfg.n_train_samples,
        n_val_samples=cfg.n_val_samples,
        seeds=cfg.seeds,
    )

    exact_obj = float(ref_entry["free_energy"])
    gauss_obj = float(gaussian_obs["free_energy"])
    final_obj = float(training_report["summary"]["final_objective_mean"])
    init_obj = float(training_report["summary"]["initial_objective_mean"])

    training_report["summary"]["exact_objective"] = exact_obj
    training_report["summary"]["gaussian_objective"] = gauss_obj
    training_report["summary"]["remaining_bias_vs_exact"] = final_obj - exact_obj
    training_report["summary"]["improvement_vs_gaussian"] = gauss_obj - final_obj
    training_report["summary"]["improvement_vs_initial"] = init_obj - final_obj

    metrics = {
        "U": float(cfg.U),
        "T": float(cfg.T),
        "exact_reference": ref_entry,
        "gaussian_baseline": gaussian_obs,
        "paired_snapshot": paired_report,
        "training": training_report,
    }
    return metrics, arrays


def _print_summary(regime_runs: list[Run], node_run: Run) -> None:
    """Print concise factual summary tables from cached `Run` records."""
    print("\n=== Open 2x4 Hubbard (L=8, n_dn=4, n_up=4) — Paired Frozen-Snapshot Benchmark ===")
    for run in regime_runs:
        m = run.metrics
        ps = m["paired_snapshot"]
        print(
            f"\nRegime U={m['U']:g}, T={m['T']:g} "
            f"(N_paired={ps['n_paired_used']}, rejected_moves={ps['rejected_moves']}, "
            f"gate_passed={ps['gate_passed']}, max_z={ps['max_z_overall']:.2f})"
        )
        print(
            f"  {'Estimator':26s} {'Energy':>12s} {'g(ctrl)':>11s} {'g(angle)':>11s} "
            f"{'maxFVar':>10s} {'time(s)':>8s} {'mem(MB)':>8s}"
        )
        for name, est in ps["estimators"].items():
            print(
                f"  {name:26s} {est['energy']:+12.5f} {est['force_changed_control']:+11.5f} "
                f"{est['force_layer_angle']:+11.5f} {est['max_force_var']:10.2e} "
                f"{est['wall_time_s']:8.4f} {est['peak_mem_mb']:8.3f}"
            )
        for pk, pv in ps["pairwise"].items():
            print(
                f"    pair {pk:46s}: dE={pv['energy_diff']:+.4f}±{pv['energy_paired_se']:.4f} (z={pv['energy_z']:.2f}), "
                f"dg_ctrl={pv['changed_control_diff']:+.4f}±{pv['changed_control_paired_se']:.4f} (z={pv['changed_control_z']:.2f}), "
                f"dg_ang={pv['layer_angle_diff']:+.4f}±{pv['layer_angle_paired_se']:.4f} (z={pv['layer_angle_z']:.2f})"
            )

    nm = node_run.metrics
    print(f"\n=== Moving-Node Qualification Probe (Open 2x4 Hubbard, U={nm['U']:g}, N={nm['n_samples']}) ===")
    for label, c in nm["cases"].items():
        print(
            f"  {label:12s} (alpha={c['alpha']:.4f}): exact_g={c['exact_force']:+8.4f} | "
            f"cov={c['cov_force']:+8.4f} | ck={c['conn_ket_force']:+8.4f} | "
            f"ff={c['collapsed_ff_force']:+8.4f} | dm={c['collapsed_dm_force']:+8.4f} | "
            f"qualify_passed={c['qualify_passed']} (strict_raised={c['qualify_strict_raised']})"
        )

    print("\n=== 20 Damped SR Updates (3 Seeds, 4096 Fresh Validation Draws) ===")
    print(
        f"  {'(U, T)':10s} {'Exact':>10s} {'Gauss':>10s} {'Init':>10s} {'Post-20':>18s} "
        f"{'Bias':>8s} {'S':>7s} {'Dbl':>7s} {'NN SzSz':>9s} {'Cov(du,0)':>10s}"
    )
    for run in regime_runs:
        m = run.metrics
        ts = m["training"]["summary"]
        print(
            f"  ({m['U']:g}, {m['T']:g})     "
            f"{ts['exact_objective']:+10.5f} {ts['gaussian_objective']:+10.5f} "
            f"{ts['initial_objective_mean']:+10.5f} "
            f"{ts['final_objective_mean']:+10.5f}±{ts['final_objective_seed_se']:.4f} "
            f"{ts['remaining_bias_vs_exact']:+8.4f} {ts['final_entropy_mean']:7.4f} "
            f"{ts['final_doublon_mean']:7.4f} {ts['final_nn_sz_sz_mean']:+9.5f} "
            f"{ts['final_cov_dn_up_onsite_mean']:+10.5f}"
        )


def run_benchmark(cfg: BenchmarkConfig) -> tuple[list[Run], Run]:
    """Execute the complete Issue #20 benchmark suite with content-addressed `Run` caching."""
    jax.config.update("jax_enable_x64", True)
    runs_root = Path(cfg.runs_dir)

    node_cfg = MovingNodeConfig(
        U=cfg.U_values[0],
        n_samples=cfg.n_paired,
        seed=cfg.seeds[0],
        resources=cfg.resources,
    )
    node_run = cache_or_run(
        node_cfg,
        lambda _run: run_moving_node_probe(
            U=node_cfg.U, n_samples=node_cfg.n_samples, seed=node_cfg.seed
        ),
        root=runs_root,
        force=cfg.force,
    )

    regime_runs: list[Run] = []
    for U in cfg.U_values:
        for T in cfg.T_values:
            rcfg = RegimeConfig(
                U=U,
                T=T,
                n_paired=cfg.n_paired,
                max_paired=cfg.max_paired,
                n_chunks=cfg.n_chunks,
                z_tol=cfg.z_tol,
                n_steps=cfg.n_steps,
                n_train_samples=cfg.n_train_samples,
                n_val_samples=cfg.n_val_samples,
                seeds=cfg.seeds,
                snapshot_seed=cfg.snapshot_seed,
                resources=cfg.resources,
            )
            run = cache_or_run(
                rcfg,
                lambda _run, _rcfg=rcfg: execute_regime(_rcfg),
                root=runs_root,
                force=cfg.force,
            )
            regime_runs.append(run)

    _print_summary(regime_runs, node_run)
    return regime_runs, node_run


if __name__ == "__main__":
    run_cli(BenchmarkConfig, run_benchmark, prog="benchmark_estimators.py")
