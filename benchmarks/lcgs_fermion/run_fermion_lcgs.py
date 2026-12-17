r"""LCGS Phase 3 — Fermionic LCGS Variance & Landmark Benchmarks.

Reproducible, content-addressed benchmark driver built on ``flowngs.experiment``
(``Config`` / ``Choice`` / ``Resources`` / ``Run`` / ``cache_or_run`` / ``records`` /
``run_cli``; zero ``argparse``) implementing two landmark fermionic LCGS studies:

1. **Cruz, Cirac & Wild (arXiv:2611.19313)** — Interacting 1D spinless $t\text{--}V$ chain
   (half-filled periodic rings $L = 8, 10$ at $V/t = 1.5$ Luttinger liquid and
   $V/t = 2.5$ gapped CDW):

   - Ground-state ``GaussianSum`` of ``SlaterKet`` ($M = 1, 2, 4, 8$) via
     ``minimize_gaussian_sum(..., strategy="greedy_fed")`` + ``varpro`` polish,
     tracking both exact energy error $(E_M - E_{\mathrm{ED}})/L$ and exact
     analytical energy variance $\operatorname{Var}_M(H)/L$ from
     ``flowngs.operator.contraction.energy_variance``.
   - Finite-temperature canonical ensemble ``GaussianMixture`` of ``SlaterKet``
     ($M = 1, 2, 4, 8$, $T/t \in [0.2, 2.0]$) minimizing both von Neumann free
     energy $F(T) = E - T S_{\mathrm{vN}}$ and Rényi-2 free energy
     $F_2(T) = E - T S_2$, benchmarked against exact canonical thermal Fock ED
     and the exact global Rényi-2 minimum $F_{2,\mathrm{ED}}^*(T)$.

2. **Rodríguez-Guzmán, Jiménez-Hoyos & Scuseria (arXiv:1408.2567)** — Repulsive 2D
   Hubbard model at half filling ($2\times 4$ exact ED and $4\times 4$ periodic
   torus, $U/t = 4.0, 8.0$):

   - Non-orthogonal ``SpinSlater`` ``GaussianSum`` ($M = 1, 2, 4, 8$) via
     ``minimize_gaussian_sum`` plus $O(Q)$ ``project_translation`` ($\mathbf{k} = 0$)
     momentum-projected variation-after-projection (VAP), demonstrating monotonic
     zero-sign-problem correlation-energy recovery beyond UHF ($M = 1$) and exact
     analytical energy variance suppression toward exact ED.

Run from the repository root::

    .venv/bin/python benchmarks/lcgs_fermion/run_fermion_lcgs.py
    .venv/bin/python benchmarks/lcgs_fermion/run_fermion_lcgs.py --suite plot
    .venv/bin/python -m flowngs.experiment list --root benchmarks/lcgs_fermion/runs
"""

from __future__ import annotations

import csv
import math
import time
from itertools import combinations
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh

import flowngs as ng
from flowngs.experiment import (
    Choice,
    Config,
    Resources,
    Run,
    cache_or_run,
    records,
    replace,
    run_cli,
)
from flowngs.minimizers import (
    _lcgs_bb_minimize,
    _lcgs_descent_and_slope,
    _lcgs_retract,
    minimize_gaussian_sum,
    solve_generalized_eigen,
)
from flowngs.operator import (
    Hubbard,
    contraction,
    fermion_density_density_word,
    fermion_quadratic_word,
)
from flowngs.vqs import (
    GaussianMixture,
    GaussianSum,
    SlaterKet,
    SpinSlater,
    project_translation,
)
from flowngs.vqs.gaussian_sum import _translation_inverse_perms


BENCH_DIR = Path(__file__).resolve().parent

# Published exact diagonalization benchmarks for 4x4 periodic half-filled Hubbard
# (t = 1, unshifted H = -t sum c† c + U sum n_dn n_up):
# Parola et al., PRB 42, 6877 (1990); Dagotto et al., PRB 45, 10741 (1992);
# Rodríguez-Guzmán, Jiménez-Hoyos & Scuseria, PRB 90, 195110 (2014), arXiv:1408.2567.
HUBBARD_4X4_PUBLISHED_ED_PER_SITE: dict[float, float] = {
    4.0: -0.85137,
    8.0: -0.52931,
}


# ---------------------------------------------------------------------------
# Typed experiment configurations (flowngs.experiment)
# ---------------------------------------------------------------------------


class BenchmarkTask(Choice):
    """Tagged union base for fermionic LCGS benchmark tasks."""


class TVGroundState(BenchmarkTask):
    """1D periodic spinless t-V ground-state GaussianSum benchmark."""

    L: int = 8
    V: float = 1.5
    M: int = 1
    seed: int = 42


class TVThermal(BenchmarkTask):
    """1D periodic spinless t-V canonical finite-T GaussianMixture benchmark."""

    L: int = 8
    V: float = 1.5
    T: float = 0.5
    M: int = 1
    objective: str = "vn"  # "vn" or "renyi2"
    seed: int = 42


class Hubbard2D(BenchmarkTask):
    """2D periodic half-filled repulsive Hubbard SpinSlater LCGS benchmark."""

    Lx: int = 2
    Ly: int = 4
    U: float = 4.0
    M: int = 1
    projected: bool = False
    seed: int = 7


type AnyTask = TVGroundState | TVThermal | Hubbard2D


class RunSpec(Config):
    """Single cached point in the content-addressed experiment store."""

    task: AnyTask
    max_steps: int = 240
    tol: float = 1.0e-8
    resources: Resources = Resources()

    @property
    def slug(self) -> str:
        t = self.task
        if isinstance(t, TVGroundState):
            return f"tv-gs-L{t.L}-V{t.V:g}-M{t.M}"
        if isinstance(t, TVThermal):
            return f"tv-th-L{t.L}-V{t.V:g}-T{t.T:g}-M{t.M}-{t.objective}"
        if isinstance(t, Hubbard2D):
            tag = "pk0" if t.projected else "unp"
            return f"hub2d-{t.Lx}x{t.Ly}-U{t.U:g}-M{t.M}-{tag}"
        return "fermion-lcgs"

    @property
    def identity(self) -> RunSpec:
        return replace(self, max_steps=0)


class SuiteConfig(Config):
    """CLI configuration for running and plotting the fermionic LCGS benchmark suite."""

    suite: str = "all"  # "all", "tv_gs", "tv_thermal", "hubbard", or "plot"
    force: bool = False
    plot: bool = True
    runs_dir: str = str(BENCH_DIR / "runs")
    resources: Resources = Resources()


# ---------------------------------------------------------------------------
# Exact Fock-space ED references (spinless t-V and 2x4 Hubbard)
# ---------------------------------------------------------------------------

_TV_ED_CACHE: dict[tuple[int, float], np.ndarray] = {}
_HUBBARD_2X4_ED_CACHE: dict[float, tuple[float, float]] = {}


def tv_exact_spectrum(L: int, V: float) -> np.ndarray:
    """Exact sorted eigenvalues of the half-filled periodic 1D spinless t-V chain."""
    key = (int(L), float(V))
    if key in _TV_ED_CACHE:
        return _TV_ED_CACHE[key]
    K = L // 2
    lat = ng.lattice.PeriodicLattice.chain(L)
    t_mat = np.asarray(lat.hopping_matrix(t=1.0), dtype=np.float64)
    V_mat = float(V) * np.asarray(lat.adjacency_matrix(), dtype=np.float64)

    basis = list(combinations(range(L), K))
    idx_map = {occ: k for k, occ in enumerate(basis)}
    dim = len(basis)
    H = np.zeros((dim, dim), dtype=np.float64)
    for col, occ in enumerate(basis):
        occ_set = set(occ)
        n_vec = np.zeros(L, dtype=np.float64)
        n_vec[list(occ)] = 1.0
        H[col, col] = 0.5 * float(n_vec @ V_mat @ n_vec)
        for pos_j, j in enumerate(occ):
            for i in range(L):
                if i == j or i in occ_set or t_mat[i, j] == 0.0:
                    continue
                rem = list(occ)
                rem.pop(pos_j)
                pos_i = 0
                while pos_i < len(rem) and rem[pos_i] < i:
                    pos_i += 1
                rem.insert(pos_i, i)
                sign = -1.0 if ((pos_j + pos_i) % 2) else 1.0
                H[idx_map[tuple(rem)], col] += sign * t_mat[i, j]
    evals = np.linalg.eigvalsh(H)
    _TV_ED_CACHE[key] = evals
    return evals


def tv_exact_thermal(evals: np.ndarray, T: float, M: int) -> dict[str, float]:
    """Exact canonical Gibbs and global Rényi-2 free-energy benchmarks from full spectrum."""
    e0 = float(evals[0])
    w = np.exp(-(evals - e0) / T)
    Z = float(np.sum(w))
    p = w / Z
    F_ed = e0 - T * math.log(Z)
    E_gibbs = float(np.sum(p * evals))
    S_vn_ed = (E_gibbs - F_ed) / T
    S2_gibbs = -math.log(float(np.sum(p * p)))
    F2_gibbs = E_gibbs - T * S2_gibbs

    # Exact rank-<=M truncated Gibbs lower bound on F_vN over all rank-M density matrices
    w_m = np.exp(-(evals[:M] - e0) / T)
    F_rank_m = e0 - T * math.log(float(np.sum(w_m)))

    # Exact global minimum of F_2(rho; T) = Tr(rho H) + T log Tr(rho^2) via KKT on active prefix
    best_F2 = e0
    best_S2 = 0.0
    dim = len(evals)
    for k in range(1, dim + 1):
        ek = evals[:k]
        mean_e = float(np.mean(ek))
        var_e = float(np.mean((ek - mean_e) ** 2))
        disc = T * T - var_e
        if disc < 0.0:
            continue
        mu = mean_e + T + math.sqrt(disc)
        if mu < float(ek[-1]) - 1e-13:
            continue
        p_k = np.maximum(mu - ek, 0.0)
        s_pk = float(np.sum(p_k))
        if s_pk <= 0.0:
            continue
        p_k = p_k / s_pk
        E_k = float(np.sum(p_k * ek))
        S2_k = -math.log(float(np.sum(p_k * p_k)))
        F2_k = E_k - T * S2_k
        if F2_k < best_F2:
            best_F2 = F2_k
            best_S2 = S2_k

    return {
        "F_ed": F_ed,
        "E_gibbs": E_gibbs,
        "S_vn_ed": S_vn_ed,
        "S2_gibbs": S2_gibbs,
        "F2_gibbs": F2_gibbs,
        "F_rank_m_ed": F_rank_m,
        "F2_opt_ed": best_F2,
        "S2_opt_ed": best_S2,
    }


def hubbard_2x4_exact_ed(U: float) -> tuple[float, float]:
    """Exact ground-state energy (total, gap) of half-filled 2x4 periodic Hubbard via sparse Lanczos."""
    key = float(U)
    if key in _HUBBARD_2X4_ED_CACHE:
        return _HUBBARD_2X4_ED_CACHE[key]
    H_hub = Hubbard.square((2, 4), U=key, t=1.0, pbc=True)
    t_mat = np.asarray(H_hub.hopping, dtype=np.float64)
    n_sites, k_spin = 8, 4
    basis = list(combinations(range(n_sites), k_spin))
    idx_map = {b: i for i, b in enumerate(basis)}
    dim1 = len(basis)
    rows, cols, data = [], [], []
    occ_mat = np.zeros((dim1, n_sites), dtype=np.float64)
    for col, occ in enumerate(basis):
        occ_set = set(occ)
        occ_mat[col, list(occ)] = 1.0
        for pos_j, j in enumerate(occ):
            for i in range(n_sites):
                if i == j or i in occ_set or t_mat[i, j] == 0.0:
                    continue
                rem = list(occ)
                rem.pop(pos_j)
                pos_i = 0
                while pos_i < len(rem) and rem[pos_i] < i:
                    pos_i += 1
                rem.insert(pos_i, i)
                sign = -1.0 if ((pos_j + pos_i) % 2) else 1.0
                rows.append(idx_map[tuple(rem)])
                cols.append(col)
                data.append(sign * t_mat[i, j])
    H1 = sparse.csr_matrix((data, (rows, cols)), shape=(dim1, dim1))
    I70 = sparse.eye(dim1, format="csr")
    H_kin = sparse.kron(H1, I70, format="csr") + sparse.kron(I70, H1, format="csr")
    doublon = (occ_mat @ occ_mat.T).ravel()
    H_tot = H_kin + sparse.diags(key * doublon, format="csr")
    evals, _ = eigsh(H_tot, k=2, which="SA", tol=1.0e-12)
    evals = np.sort(evals)
    res = (float(evals[0]), float(evals[1] - evals[0]))
    _HUBBARD_2X4_ED_CACHE[key] = res
    return res


# ---------------------------------------------------------------------------
# Benchmark 1A: 1D t-V Ground State (Cruz–Cirac–Wild arXiv:2611.19313)
# ---------------------------------------------------------------------------


def _build_tv_hamiltonian(L: int, V: float):
    lat = ng.lattice.PeriodicLattice.chain(L)
    t_mat = lat.hopping_matrix(t=1.0)
    V_mat = jnp.asarray(V, dtype=t_mat.dtype) * lat.adjacency_matrix()
    return fermion_quadratic_word(t_mat) + fermion_density_density_word(V_mat), t_mat


def _run_tv_ground_state(
    spec: RunSpec,
    *,
    runs_root: Path,
    force: bool,
    prev_state: GaussianSum | None,
) -> tuple[Run, GaussianSum]:
    t = spec.task
    assert isinstance(t, TVGroundState)
    L, K, V, M = t.L, t.L // 2, t.V, t.M
    H, t_mat = _build_tv_hamiltonian(L, V)
    template = GaussianSum(
        coeffs=jnp.zeros((M,), dtype=jnp.float64),
        branches=SlaterKet(orbitals=jnp.zeros((M, L, K), dtype=jnp.float64)),
    )

    def _compute(_run: Run):
        t0 = time.perf_counter()
        evals = tv_exact_spectrum(L, V)
        E_ed = float(evals[0])

        if M == 1:
            stagger = np.array([(-1.0) ** i for i in range(L)], dtype=np.float64)
            rng = np.random.default_rng(t.seed)
            noise = 0.05 * rng.normal(size=(L, L))
            noise = 0.5 * (noise + noise.T)
            ket0 = SlaterKet.fermi_sea(
                t_mat + 0.30 * jnp.diag(jnp.asarray(stagger)) + jnp.asarray(noise),
                n_occ=K,
            )
            init = GaussianSum.from_branches(jnp.array([1.0], dtype=jnp.float64), [ket0])
            sol = jax.jit(
                lambda st: minimize_gaussian_sum(
                    H, st, strategy="varpro", tol=spec.tol, max_steps=spec.max_steps, lr=0.2
                )
            )(init)
            state_opt = sol.x
            E_opt = float(sol.value)
            steps = int(sol.steps)
        else:
            assert prev_state is not None
            fed = jax.jit(
                lambda st: minimize_gaussian_sum(
                    H,
                    st,
                    strategy="greedy_fed",
                    target_branches=M,
                    freeze_init=True,
                    tol=spec.tol,
                    max_steps=min(spec.max_steps, 180),
                    lr=0.2,
                    seed=t.seed + 100 * M,
                )
            )(prev_state)
            pol = jax.jit(
                lambda st: minimize_gaussian_sum(
                    H,
                    st,
                    strategy="varpro",
                    tol=spec.tol,
                    max_steps=spec.max_steps,
                    lr=0.2,
                )
            )(fed.x)
            state_opt = pol.x
            E_opt = float(pol.value)
            steps = int(fed.steps) + int(pol.steps)

        var_tot = float(jax.jit(lambda s: contraction.energy_variance(H, s))(state_opt))
        var_tot = max(var_tot, 0.0)
        eff_rank = int(state_opt.effective_rank())
        wall = time.perf_counter() - t0
        metrics = {
            "E_total": E_opt,
            "E_per_site": E_opt / L,
            "E_ed_total": E_ed,
            "E_ed_per_site": E_ed / L,
            "err_per_site": (E_opt - E_ed) / L,
            "var_total": var_tot,
            "var_per_site": var_tot / L,
            "effective_rank": eff_rank,
            "steps": steps,
            "wall_s": wall,
        }
        return metrics, {"coeffs": np.asarray(state_opt.coeffs)}, state_opt

    run = cache_or_run(
        spec,
        _compute,
        root=runs_root,
        force=force,
        state_like=template,
    )
    loaded = run.load_state(template)
    return run, loaded


# ---------------------------------------------------------------------------
# Benchmark 1B: 1D t-V Canonical Finite-T GaussianMixture (Cruz–Cirac–Wild)
# ---------------------------------------------------------------------------


_THERMAL_OPT_CACHE: dict[tuple, Any] = {}


def _get_thermal_opt_fn(L: int, V: float, M: int, objective: str, tol: float, max_steps: int):
    key = (int(L), float(V), int(M), str(objective), float(tol), int(max_steps))
    if key not in _THERMAL_OPT_CACHE:
        H, _ = _build_tv_hamiltonian(L, V)

        @jax.jit
        def _opt(init_mix: GaussianMixture, T_arr: jax.Array):
            return _optimize_slater_mixture(
                H, init_mix, T_arr, objective, tol=tol, max_steps=max_steps
            )

        _THERMAL_OPT_CACHE[key] = _opt
    return _THERMAL_OPT_CACHE[key]


def _optimize_slater_mixture(
    H,
    init_mix: GaussianMixture,
    T_arr: jax.Array,
    objective: str,
    *,
    tol: float,
    max_steps: int,
):
    T_val = jnp.asarray(T_arr, dtype=init_mix.logits.dtype)

    def obj_fn(m: GaussianMixture):
        E = m.expect(H)
        S = m.entropy() if objective == "vn" else m.renyi2_entropy()
        return jnp.real(E - T_val * S)

    def vg_fn(m: GaussianMixture):
        val, g = jax.value_and_grad(obj_fn)(m)
        v_logits = (-jnp.real(g.logits)).astype(m.logits.dtype)
        v_logits = v_logits - jnp.mean(v_logits)
        v_br, sl_br = _lcgs_descent_and_slope(m.branches, g.branches, None)
        slope = jnp.real(jnp.sum(g.logits * v_logits)) + sl_br
        return val, GaussianMixture(logits=v_logits, branches=v_br), slope

    def ret_fn(m: GaussianMixture, v: GaussianMixture, step):
        nl = m.logits + step * v.logits
        nl = nl - jnp.max(nl)
        nb = _lcgs_retract(m.branches, v.branches, step, None)
        return GaussianMixture(logits=nl, branches=nb)

    return _lcgs_bb_minimize(
        obj_fn, vg_fn, ret_fn, init_mix, tol=tol, max_steps=max_steps, alpha0=0.25
    )


def _tv_seed_kets(L: int, K: int, t_mat: jax.Array, count: int) -> list[SlaterKet]:
    stagger = np.array([(-1.0) ** i for i in range(L)], dtype=np.float64)
    eps, vecs = np.linalg.eigh(np.asarray(t_mat, dtype=np.float64) + 0.08 * np.diag(stagger))
    combos = list(combinations(range(L), K))
    combos.sort(key=lambda c: sum(eps[i] for i in c))
    return [SlaterKet(jnp.asarray(vecs[:, list(c)], dtype=jnp.float64)) for c in combos[:count]]


def _run_tv_thermal(
    spec: RunSpec,
    *,
    runs_root: Path,
    force: bool,
    prev_mix: GaussianMixture | None,
) -> tuple[Run, GaussianMixture]:
    t = spec.task
    assert isinstance(t, TVThermal)
    L, K, V, T, M, obj = t.L, t.L // 2, t.V, t.T, t.M, t.objective
    H, t_mat = _build_tv_hamiltonian(L, V)
    template = GaussianMixture(
        logits=jnp.zeros((M,), dtype=jnp.float64),
        branches=SlaterKet(orbitals=jnp.zeros((M, L, K), dtype=jnp.float64)),
    )

    def _compute(_run: Run):
        t0 = time.perf_counter()
        evals = tv_exact_spectrum(L, V)
        ref = tv_exact_thermal(evals, T, M)
        seed_kets = _tv_seed_kets(L, K, t_mat, max(M, 8))

        # Candidate 1: Boltzmann-weighted lowest-M orthogonal Slater determinants
        e_seeds = np.array([float(k.expect(H)) for k in seed_kets[:M]], dtype=np.float64)
        logits_boltz = np.clip(-(e_seeds - np.min(e_seeds)) / T, -10.0, 0.0)
        cand_fresh = GaussianMixture(
            logits=jnp.asarray(logits_boltz, dtype=jnp.float64),
            branches=GaussianMixture.from_weights(np.ones(M) / M, seed_kets[:M]).branches,
        )

        opt_fn = _get_thermal_opt_fn(L, V, M, obj, spec.tol, spec.max_steps)
        T_arr = jnp.asarray(T, dtype=jnp.float64)
        sol_best = opt_fn(cand_fresh, T_arr)

        # Candidate 2 (if M > 1): warm-start from converged M/2 mixture + new excited determinants
        # Guarantees monotonic decrease F_M <= F_{M/2} even at low temperatures!
        if prev_mix is not None and prev_mix.n_branches < M:
            m_prev = prev_mix.n_branches
            n_add = M - m_prev
            prev_kets = [prev_mix.branch(i) for i in range(m_prev)]
            extra_kets = seed_kets[m_prev : m_prev + n_add]
            prev_logits = np.asarray(prev_mix.logits, dtype=np.float64)
            prev_logits = prev_logits - np.max(prev_logits)
            # Start extra branches with modest weight so gradient is active without harming F_{M/2}
            add_logits = np.full((n_add,), -3.0, dtype=np.float64)
            cand_warm = GaussianMixture(
                logits=jnp.asarray(np.concatenate([prev_logits, add_logits]), dtype=jnp.float64),
                branches=GaussianMixture.from_weights(
                    np.ones(M) / M, prev_kets + extra_kets
                ).branches,
            )
            sol_warm = opt_fn(cand_warm, T_arr)
            if float(sol_warm.value) < float(sol_best.value):
                sol_best = sol_warm

        mix_opt = sol_best.x
        E_val = float(mix_opt.expect(H))
        S_vn = float(mix_opt.entropy())
        S_2 = float(mix_opt.renyi2_entropy())
        F_vn = E_val - T * S_vn
        F_2 = E_val - T * S_2
        var_val = max(float(contraction.energy_variance(H, mix_opt)), 0.0)
        wall = time.perf_counter() - t0
        metrics = {
            "F_obj_per_site": float(sol_best.value) / L,
            "F_vn_per_site": F_vn / L,
            "F_2_per_site": F_2 / L,
            "E_per_site": E_val / L,
            "S_vn": S_vn,
            "S_2": S_2,
            "var_per_site": var_val / L,
            "F_ed_per_site": ref["F_ed"] / L,
            "F_rank_m_ed_per_site": ref["F_rank_m_ed"] / L,
            "F2_gibbs_per_site": ref["F2_gibbs"] / L,
            "F2_opt_ed_per_site": ref["F2_opt_ed"] / L,
            "E_gibbs_per_site": ref["E_gibbs"] / L,
            "S_vn_ed": ref["S_vn_ed"],
            "steps": int(sol_best.steps),
            "wall_s": wall,
        }
        return metrics, {"probabilities": np.asarray(mix_opt.probabilities)}, mix_opt

    run = cache_or_run(
        spec,
        _compute,
        root=runs_root,
        force=force,
        state_like=template,
    )
    return run, run.load_state(template)


# ---------------------------------------------------------------------------
# Benchmark 2: Repulsive 2D Hubbard (Jiménez-Hoyos & Scuseria arXiv:1408.2567)
# ---------------------------------------------------------------------------


def _bond_excitation_seed(
    b0: SpinSlater,
    H_hub: Hubbard,
    site_i: int,
    site_j: int,
    strength: float,
    rng: np.random.Generator,
) -> SpinSlater:
    """Create a real-space bond spin-exchange / doublon-holon seed around UHF state b0."""
    t_np = np.asarray(H_hub.hopping, dtype=np.float64)
    U = float(H_hub.U)
    N, K = b0.down.shape
    Ud0, Uu0 = np.asarray(b0.down, dtype=np.float64), np.asarray(b0.up, dtype=np.float64)
    nd0 = np.sum(Ud0**2, axis=1)
    nu0 = np.sum(Uu0**2, axis=1)
    h_dn = t_np + np.diag(U * nu0)
    h_up = t_np + np.diag(U * nd0)

    d_dn = np.zeros((N, N), dtype=np.float64)
    d_up = np.zeros((N, N), dtype=np.float64)
    diff_i = U * (nd0[site_i] - nu0[site_i])
    diff_j = U * (nd0[site_j] - nu0[site_j])
    d_dn[site_i, site_i] += strength * diff_i
    d_dn[site_j, site_j] += strength * diff_j
    d_up[site_i, site_i] -= strength * diff_i
    d_up[site_j, site_j] -= strength * diff_j
    d_dn[site_i, site_j] = d_dn[site_j, site_i] = -0.30 * strength
    d_up[site_i, site_j] = d_up[site_j, site_i] = -0.30 * strength

    n_dn = 0.02 * rng.normal(size=(N, N))
    n_dn = 0.5 * (n_dn + n_dn.T)
    n_up = 0.02 * rng.normal(size=(N, N))
    n_up = 0.5 * (n_up + n_up.T)
    Ud = np.linalg.eigh(h_dn + d_dn + n_dn)[1][:, :K]
    Uu = np.linalg.eigh(h_up + d_up + n_up)[1][:, :K]
    return SpinSlater(down=jnp.asarray(Ud, dtype=jnp.float64), up=jnp.asarray(Uu, dtype=jnp.float64))


def _make_projected_hubbard_kernels(H: Hubbard, lat: ng.lattice.PeriodicLattice, k_index: int = 0):
    """Build O(M^2 Q) momentum-projected (S, H, H^2) kernels for SpinSlater GaussianSum."""
    N = lat.n_sites
    inv_perm = jnp.asarray(_translation_inverse_perms(lat), dtype=jnp.int32)
    w_q = jnp.real(jnp.conj(lat.F_qr[k_index]) / math.sqrt(N))  # real for k = 0

    def _shift_branch(b: SpinSlater) -> SpinSlater:
        return SpinSlater(
            down=jax.vmap(lambda idx: b.down[idx, :])(inv_perm),
            up=jax.vmap(lambda idx: b.up[idx, :])(inv_perm),
        )

    def sh_mats(branches: SpinSlater) -> tuple[jax.Array, jax.Array]:
        shifted = jax.vmap(_shift_branch)(branches)

        def pair_sh(a: SpinSlater, b_sh: SpinSlater):
            sq, hq = jax.vmap(
                lambda bs: contraction._overlap_and_matrix_element(H, a, bs)
            )(b_sh)
            return jnp.sum(w_q * sq), jnp.sum(w_q * hq)

        S_p, H_p = jax.vmap(lambda a: jax.vmap(lambda b_sh: pair_sh(a, b_sh))(shifted))(branches)
        return 0.5 * (S_p + S_p.conj().mT), 0.5 * (H_p + H_p.conj().mT)

    def sh2_eval(branches: SpinSlater) -> tuple[jax.Array, jax.Array, jax.Array]:
        shifted = jax.vmap(_shift_branch)(branches)

        def pair_all(a: SpinSlater, b_sh: SpinSlater):
            sq, hq, h2q = jax.vmap(
                lambda bs: contraction._overlap_h_h2_pair(H, a, bs)
            )(b_sh)
            return jnp.sum(w_q * sq), jnp.sum(w_q * hq), jnp.sum(w_q * h2q)

        S_p, H_p, H2_p = jax.vmap(
            lambda a: jax.vmap(lambda b_sh: pair_all(a, b_sh))(shifted)
        )(branches)
        S_p = 0.5 * (S_p + S_p.conj().mT)
        H_p = 0.5 * (H_p + H_p.conj().mT)
        H2_p = 0.5 * (H2_p + H2_p.conj().mT)
        E_p, c_p = solve_generalized_eigen(H_p, S_p, rtol=1.0e-10)
        E2_p = jnp.real(jnp.vdot(c_p, H2_p @ c_p))
        return E_p, E2_p - E_p * E_p, c_p

    return sh_mats, sh2_eval


def _hubbard_bonds(Lx: int, Ly: int) -> list[tuple[int, int]]:
    """Return a diverse list of nearest-neighbor and short-range pairs on an Lx x Ly torus."""
    def site(x: int, y: int) -> int:
        return (x % Lx) * Ly + (y % Ly)

    if (Lx, Ly) == (2, 4):
        return [
            (site(0, 0), site(0, 1)),
            (site(0, 0), site(1, 0)),
            (site(0, 2), site(0, 3)),
            (site(0, 2), site(1, 2)),
            (site(1, 1), site(1, 2)),
            (site(0, 1), site(1, 1)),
            (site(1, 3), site(1, 0)),
        ]
    return [
        (site(0, 0), site(0, 1)),
        (site(0, 0), site(1, 0)),
        (site(1, 1), site(1, 2)),
        (site(1, 1), site(2, 1)),
        (site(2, 2), site(2, 3)),
        (site(2, 2), site(3, 2)),
        (site(0, 2), site(1, 2)),
    ]


def _hubbard_ed_per_site(Lx: int, Ly: int, U: float) -> tuple[float, str]:
    if (Lx, Ly) == (2, 4):
        e0, _ = hubbard_2x4_exact_ed(U)
        return e0 / 8.0, "exact_ed_local"
    if (Lx, Ly) == (4, 4) and float(U) in HUBBARD_4X4_PUBLISHED_ED_PER_SITE:
        return HUBBARD_4X4_PUBLISHED_ED_PER_SITE[float(U)], "published_ed_dagotto_jhs"
    raise ValueError(f"No ED reference configured for {(Lx, Ly)} U={U}.")


def _run_hubbard_2d(
    spec: RunSpec,
    *,
    runs_root: Path,
    force: bool,
    uhf_branch: SpinSlater | None,
    uhf_energy_per_site: float | None,
    prev_state: GaussianSum | None,
) -> tuple[Run, GaussianSum]:
    t = spec.task
    assert isinstance(t, Hubbard2D)
    Lx, Ly, N, K = t.Lx, t.Ly, t.Lx * t.Ly, (t.Lx * t.Ly) // 2
    U, M, projected = t.U, t.M, t.projected
    lat = ng.lattice.PeriodicLattice.hypercube((Lx, Ly))
    H = Hubbard.square((Lx, Ly), U=U, t=1.0, pbc=True)
    E_ed_site, ed_source = _hubbard_ed_per_site(Lx, Ly, U)

    template = GaussianSum(
        coeffs=jnp.zeros((M,), dtype=jnp.float64),
        branches=SpinSlater(
            down=jnp.zeros((M, N, K), dtype=jnp.float64),
            up=jnp.zeros((M, N, K), dtype=jnp.float64),
        ),
    )

    def _compute(_run: Run):
        t0 = time.perf_counter()
        rng = np.random.default_rng(t.seed + 31 * M + (1000 if projected else 0))
        coords = np.asarray(lat.coords)
        stagger = (-1.0) ** np.sum(coords, axis=1)
        t_np = np.asarray(H.hopping, dtype=np.float64)
        bonds = _hubbard_bonds(Lx, Ly)
        strengths = [0.70, 0.70, 0.85, 0.80, 0.60, 0.90, 0.75]

        if not projected:
            if M == 1:
                nd = 0.03 * rng.normal(size=(N, N))
                nd = 0.5 * (nd + nd.T)
                nu = 0.03 * rng.normal(size=(N, N))
                nu = 0.5 * (nu + nu.T)
                Ud = np.linalg.eigh(t_np + np.diag(0.8 * stagger) + nd)[1][:, :K]
                Uu = np.linalg.eigh(t_np - np.diag(0.8 * stagger) + nu)[1][:, :K]
                ket0 = SpinSlater(
                    down=jnp.asarray(Ud, dtype=jnp.float64),
                    up=jnp.asarray(Uu, dtype=jnp.float64),
                )
                init = GaussianSum.from_branches(jnp.array([1.0], dtype=jnp.float64), [ket0])
            else:
                assert prev_state is not None and uhf_branch is not None
                existing = [prev_state.branch(i) for i in range(prev_state.n_branches)]
                extra: list[SpinSlater] = []
                for idx_b in range(prev_state.n_branches - 1, M - 1):
                    si, sj = bonds[idx_b % len(bonds)]
                    extra.append(
                        _bond_excitation_seed(
                            uhf_branch, H, si, sj, strengths[idx_b % len(strengths)], rng
                        )
                    )
                init = GaussianSum.from_branches(
                    jnp.ones((M,), dtype=jnp.float64), existing + extra
                )

            sol = jax.jit(
                lambda st: minimize_gaussian_sum(
                    H, st, strategy="varpro", tol=spec.tol, max_steps=spec.max_steps, lr=0.2
                )
            )(init)
            state_opt = sol.x
            E_opt = float(sol.value)
            var_tot = max(
                float(jax.jit(lambda s: contraction.energy_variance(H, s))(state_opt)), 0.0
            )
            steps = int(sol.steps)
        else:
            # Momentum-projected VAP (k = 0) using O(Q) project_translation (M=1) and O(M^2 Q) (M>1)
            assert uhf_branch is not None
            if M == 1:
                def vap1_e(b: SpinSlater):
                    return jnp.real(project_translation(b, lat, k_index=0).expect(H))

                def vap1_vg(b: SpinSlater):
                    val, g = jax.value_and_grad(vap1_e)(b)
                    v, sl = _lcgs_descent_and_slope(b, g, None)
                    return val, v, sl

                sol1 = jax.jit(
                    lambda b: _lcgs_bb_minimize(
                        vap1_e,
                        vap1_vg,
                        lambda x, v, a: _lcgs_retract(x, v, a, None),
                        b,
                        tol=spec.tol,
                        max_steps=min(spec.max_steps, 120),
                        alpha0=0.2,
                    )
                )(uhf_branch)
                proj_opt = project_translation(sol1.x, lat, k_index=0)
                E_opt = float(sol1.value)
                var_tot = max(
                    float(jax.jit(lambda p: contraction.energy_variance(H, p))(proj_opt)), 0.0
                )
                state_opt = GaussianSum.from_branches(
                    jnp.array([1.0], dtype=jnp.float64), [sol1.x]
                )
                steps = int(sol1.steps)
            else:
                assert prev_state is not None
                sh_mats, sh2_eval = _make_projected_hubbard_kernels(H, lat, k_index=0)
                existing = [prev_state.branch(i) for i in range(prev_state.n_branches)]
                extra = []
                # Distinct translation-inequivalent bond excitations for k=0 VAP!
                vap_bonds = (
                    [(0, 1), (0, 4), (0, 5), (0, 2), (0, 6), (0, 3), (0, 7)]
                    if (Lx, Ly) == (2, 4)
                    else [(0, 1), (0, 4), (0, 5), (0, 2), (0, 6), (0, 8), (0, 9)]
                )
                for idx_b in range(prev_state.n_branches - 1, M - 1):
                    si, sj = vap_bonds[idx_b % len(vap_bonds)]
                    extra.append(
                        _bond_excitation_seed(
                            uhf_branch, H, si, sj, strengths[idx_b % len(strengths)], rng
                        )
                    )
                b_init = GaussianSum.from_branches(
                    jnp.ones((M,), dtype=jnp.float64), existing + extra
                ).branches

                def e_fn(b: SpinSlater):
                    Sp, Hp = sh_mats(b)
                    return solve_generalized_eigen(Hp, Sp, rtol=1.0e-10)[0]

                def vg_fn(b: SpinSlater):
                    def fwd(bb: SpinSlater):
                        Sp, Hp = sh_mats(bb)
                        _, c_opt = solve_generalized_eigen(Hp, Sp, rtol=1.0e-10)
                        cf = jax.lax.stop_gradient(c_opt)
                        return jnp.real(jnp.vdot(cf, Hp @ cf)) / jnp.real(jnp.vdot(cf, Sp @ cf))

                    val, g = jax.value_and_grad(fwd)(b)
                    v, sl = _lcgs_descent_and_slope(b, g, None)
                    return val, v, sl

                sol_v = jax.jit(
                    lambda b: _lcgs_bb_minimize(
                        e_fn,
                        vg_fn,
                        lambda x, v, a: _lcgs_retract(x, v, a, None),
                        b,
                        tol=max(spec.tol, 1.0e-6),
                        max_steps=min(spec.max_steps, 100),
                        alpha0=0.2,
                    )
                )(b_init)
                E_p, var_p, c_p = jax.jit(sh2_eval)(sol_v.x)
                E_opt = float(E_p)
                var_tot = max(float(var_p), 0.0)
                state_opt = GaussianSum(coeffs=jnp.real(c_p), branches=sol_v.x)
                steps = int(sol_v.steps)

        E_site = E_opt / N
        e_uhf_ref = E_site if uhf_energy_per_site is None else uhf_energy_per_site
        e_corr_tot = e_uhf_ref - E_ed_site
        corr_rec_pct = (
            0.0 if abs(e_corr_tot) < 1e-14 else 100.0 * (e_uhf_ref - E_site) / e_corr_tot
        )
        wall = time.perf_counter() - t0
        metrics = {
            "E_total": E_opt,
            "E_per_site": E_site,
            "E_uhf_per_site": e_uhf_ref,
            "E_ed_per_site": E_ed_site,
            "ed_source": ed_source,
            "err_per_site": E_site - E_ed_site,
            "corr_recovery_pct": corr_rec_pct,
            "var_total": var_tot,
            "var_per_site": var_tot / N,
            "steps": steps,
            "wall_s": wall,
        }
        return metrics, {"coeffs": np.asarray(state_opt.coeffs)}, state_opt

    run = cache_or_run(
        spec,
        _compute,
        root=runs_root,
        force=force,
        state_like=template,
    )
    return run, run.load_state(template)


# ---------------------------------------------------------------------------
# Summary CSV export and publication-grade 2x2 figure
# ---------------------------------------------------------------------------


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in columns})


def export_summary_csvs(runs_root: Path) -> tuple[list[dict], list[dict], list[dict]]:
    """Aggregate cached Run records via flowngs.experiment.records and write summary CSVs."""
    all_rows = records(root=runs_root)

    tv_gs = sorted(
        [r for r in all_rows if r.get("task.type") == "TVGroundState"],
        key=lambda r: (int(r["task.L"]), float(r["task.V"]), int(r["task.M"])),
    )
    tv_th = sorted(
        [r for r in all_rows if r.get("task.type") == "TVThermal"],
        key=lambda r: (
            int(r["task.L"]),
            float(r["task.V"]),
            str(r["task.objective"]),
            float(r["task.T"]),
            int(r["task.M"]),
        ),
    )
    hub_2d = sorted(
        [r for r in all_rows if r.get("task.type") == "Hubbard2D"],
        key=lambda r: (
            int(r["task.Lx"]),
            int(r["task.Ly"]),
            float(r["task.U"]),
            bool(r["task.projected"]),
            int(r["task.M"]),
        ),
    )

    if tv_gs:
        _write_csv(
            BENCH_DIR / "tv_ground_state.csv",
            tv_gs,
            [
                "run",
                "task.L",
                "task.V",
                "task.M",
                "E_per_site",
                "E_ed_per_site",
                "err_per_site",
                "var_per_site",
                "effective_rank",
                "steps",
                "wall_s",
            ],
        )
    if tv_th:
        _write_csv(
            BENCH_DIR / "tv_thermal.csv",
            tv_th,
            [
                "run",
                "task.L",
                "task.V",
                "task.T",
                "task.M",
                "task.objective",
                "F_vn_per_site",
                "F_2_per_site",
                "E_per_site",
                "S_vn",
                "S_2",
                "var_per_site",
                "F_ed_per_site",
                "F_rank_m_ed_per_site",
                "F2_opt_ed_per_site",
                "F2_gibbs_per_site",
                "steps",
                "wall_s",
            ],
        )
    if hub_2d:
        _write_csv(
            BENCH_DIR / "hubbard_2d.csv",
            hub_2d,
            [
                "run",
                "task.Lx",
                "task.Ly",
                "task.U",
                "task.M",
                "task.projected",
                "E_per_site",
                "E_uhf_per_site",
                "E_ed_per_site",
                "err_per_site",
                "corr_recovery_pct",
                "var_per_site",
                "ed_source",
                "steps",
                "wall_s",
            ],
        )
    return tv_gs, tv_th, hub_2d


def render_figure(
    tv_gs: list[dict], tv_th: list[dict], hub_2d: list[dict], out_path: Path
) -> None:
    """Render publication-grade 2x2 PDF using flowngs.plotting.style()."""
    with ng.plotting.style():
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D

        BLUE = ng.plotting.BLUE
        RUST = ng.plotting.RUST
        TEAL = ng.plotting.TEAL
        GOLD = ng.plotting.GOLD
        INK = ng.plotting.INK
        GRAY = ng.plotting.GRAY

        fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.2))
        ax_a, ax_b, ax_c, ax_d = axes.ravel()

        # --- Panel (a): 1D t-V Ground-State Energy Error & Exact Variance ---
        tv_specs = [
            (8, 1.5, BLUE, "o", r"$L=8,\ V/t=1.5$"),
            (8, 2.5, RUST, "s", r"$L=8,\ V/t=2.5$"),
            (10, 1.5, TEAL, "^", r"$L=10,\ V/t=1.5$"),
            (10, 2.5, GOLD, "D", r"$L=10,\ V/t=2.5$"),
        ]
        for L, V, color, marker, label in tv_specs:
            sub = [r for r in tv_gs if int(r["task.L"]) == L and math.isclose(float(r["task.V"]), V)]
            if not sub:
                continue
            Ms = np.array([int(r["task.M"]) for r in sub])
            errs = np.maximum(np.array([float(r["err_per_site"]) for r in sub]), 1e-12)
            vars_ = np.maximum(np.array([float(r["var_per_site"]) for r in sub]), 1e-12)
            ax_a.plot(Ms, errs, color=color, marker=marker, ls="-", lw=1.35, ms=4.5, label=label)
            ax_a.plot(
                Ms,
                vars_,
                color=color,
                marker=marker,
                ls="--",
                lw=1.0,
                ms=4.0,
                mfc="white",
                alpha=0.88,
            )

        ax_a.set_xscale("log", base=2)
        ax_a.set_yscale("log")
        ax_a.set_xticks([1, 2, 4, 8])
        ax_a.set_xticklabels(["1", "2", "4", "8"])
        ax_a.set_xlabel(r"Slater branches $M$")
        ax_a.set_ylabel(r"Error $\Delta E/L$ (solid), $\mathrm{Var}(H)/L$ (dashed)")
        ax_a.set_title(r"(a) 1D $t\mathrm{-}V$ ground state (Cruz–Cirac–Wild)")
        leg_a1 = ax_a.legend(loc="lower left", fontsize=7.5, handlelength=1.4, frameon=False)
        style_handles = [
            Line2D([0], [0], color=INK, ls="-", marker="o", ms=4, label=r"$(E_M - E_{\mathrm{ED}})/L$"),
            Line2D([0], [0], color=INK, ls="--", marker="o", mfc="white", ms=4, label=r"$\mathrm{Var}_M(H)/L$"),
        ]
        ax_a.legend(handles=style_handles, loc="upper right", fontsize=7.3, handlelength=1.8, frameon=False)
        ax_a.add_artist(leg_a1)

        # --- Panel (b): 1D t-V Canonical Finite-T GaussianMixture ---
        vn_rows = [r for r in tv_th if r["task.objective"] == "vn"]
        r2_rows = [r for r in tv_th if r["task.objective"] == "renyi2"]
        if vn_rows:
            Ts_all = sorted({float(r["task.T"]) for r in vn_rows})
            F_ed_curve = []
            F2_opt_curve = []
            for Tval in Ts_all:
                r0 = next(r for r in vn_rows if math.isclose(float(r["task.T"]), Tval))
                F_ed_curve.append(float(r0["F_ed_per_site"]))
                F2_opt_curve.append(float(r0["F2_opt_ed_per_site"]))
            ax_b.plot(Ts_all, F_ed_curve, color=INK, lw=1.6, ls="-", label=r"Exact Gibbs $F_{\mathrm{ED}}/L$")
            ax_b.plot(
                Ts_all,
                F2_opt_curve,
                color=GRAY,
                lw=1.2,
                ls=":",
                label=r"Exact Rényi-2 min $F_2^*/L$",
            )

            m_colors = {1: GRAY, 2: GOLD, 4: TEAL, 8: BLUE}
            m_markers = {1: "v", 2: "s", 4: "^", 8: "o"}
            for M in (1, 2, 4, 8):
                sub = sorted(
                    [r for r in vn_rows if int(r["task.M"]) == M],
                    key=lambda r: float(r["task.T"]),
                )
                if not sub:
                    continue
                ax_b.plot(
                    [float(r["task.T"]) for r in sub],
                    [float(r["F_vn_per_site"]) for r in sub],
                    color=m_colors[M],
                    marker=m_markers[M],
                    ls="-",
                    lw=1.2,
                    ms=4.0,
                    label=rf"$F_{{\mathrm{{vN}}}}$ ($M={M}$)",
                )
            sub_r2 = sorted(
                [r for r in r2_rows if int(r["task.M"]) == 8],
                key=lambda r: float(r["task.T"]),
            )
            if sub_r2:
                ax_b.plot(
                    [float(r["task.T"]) for r in sub_r2],
                    [float(r["F_2_per_site"]) for r in sub_r2],
                    color=RUST,
                    marker="D",
                    mfc="white",
                    ls="--",
                    lw=1.25,
                    ms=4.2,
                    label=r"$F_2$ ($M=8$)",
                )
        ax_b.set_xlabel(r"Temperature $T/t$")
        ax_b.set_ylabel(r"Free energy per site $F(T)/L$ ($t$)")
        ax_b.set_title(r"(b) 1D $t\mathrm{-}V$ canonical mixture ($L=8,\ V/t=1.5$)")
        ax_b.legend(loc="lower left", fontsize=7.2, ncol=2, columnspacing=0.9, handlelength=1.5, frameon=False)

        # --- Panel (c): 2D Hubbard Correlation-Energy Recovery ---
        hub_specs = [
            (2, 4, 4.0, BLUE, "o", r"$2\times 4,\ U/t=4$"),
            (2, 4, 8.0, RUST, "s", r"$2\times 4,\ U/t=8$"),
            (4, 4, 4.0, TEAL, "^", r"$4\times 4,\ U/t=4$"),
            (4, 4, 8.0, GOLD, "D", r"$4\times 4,\ U/t=8$"),
        ]
        for Lx, Ly, U, color, marker, label in hub_specs:
            sub_p = [
                r
                for r in hub_2d
                if int(r["task.Lx"]) == Lx
                and int(r["task.Ly"]) == Ly
                and math.isclose(float(r["task.U"]), U)
                and bool(r["task.projected"])
            ]
            sub_u = [
                r
                for r in hub_2d
                if int(r["task.Lx"]) == Lx
                and int(r["task.Ly"]) == Ly
                and math.isclose(float(r["task.U"]), U)
                and not bool(r["task.projected"])
            ]
            if sub_p:
                ax_c.plot(
                    [int(r["task.M"]) for r in sub_p],
                    [float(r["corr_recovery_pct"]) for r in sub_p],
                    color=color,
                    marker=marker,
                    ls="-",
                    lw=1.4,
                    ms=4.6,
                    label=label,
                )
            if sub_u:
                ax_c.plot(
                    [int(r["task.M"]) for r in sub_u],
                    [float(r["corr_recovery_pct"]) for r in sub_u],
                    color=color,
                    marker=marker,
                    mfc="white",
                    ls="--",
                    lw=1.0,
                    ms=4.0,
                    alpha=0.85,
                )

        ax_c.axhline(100.0, color=GRAY, ls=":", lw=0.9)
        ax_c.set_xscale("log", base=2)
        ax_c.set_xticks([1, 2, 4, 8])
        ax_c.set_xticklabels(["1", "2", "4", "8"])
        ax_c.set_ylim(-3.0, 106.0)
        ax_c.set_xlabel(r"SpinSlater branches $M$")
        ax_c.set_ylabel(r"Correlation recovery $(E_{\mathrm{UHF}} - E_M)/(E_{\mathrm{UHF}} - E_{\mathrm{ED}})$ (%)")
        ax_c.set_title(r"(c) 2D Hubbard recovery (Jiménez-Hoyos–Scuseria)")
        leg_c1 = ax_c.legend(loc="upper left", fontsize=7.4, handlelength=1.4, frameon=False)
        proj_handles = [
            Line2D([0], [0], color=INK, ls="-", marker="o", ms=4, label=r"$\hat{P}_{\mathbf{k}=0}$ VAP"),
            Line2D([0], [0], color=INK, ls="--", marker="o", mfc="white", ms=4, label="Unprojected"),
        ]
        ax_c.legend(handles=proj_handles, loc="lower right", fontsize=7.3, handlelength=1.8, frameon=False)
        ax_c.add_artist(leg_c1)

        # --- Panel (d): 2D Hubbard Exact Variance vs Energy Error ---
        for Lx, Ly, U, color, marker, label in hub_specs:
            sub_p = [
                r
                for r in hub_2d
                if int(r["task.Lx"]) == Lx
                and int(r["task.Ly"]) == Ly
                and math.isclose(float(r["task.U"]), U)
                and bool(r["task.projected"])
            ]
            sub_u = [
                r
                for r in hub_2d
                if int(r["task.Lx"]) == Lx
                and int(r["task.Ly"]) == Ly
                and math.isclose(float(r["task.U"]), U)
                and not bool(r["task.projected"])
            ]
            if sub_p:
                vx = [float(r["var_per_site"]) for r in sub_p]
                ey = [float(r["err_per_site"]) for r in sub_p]
                ax_d.plot(vx, ey, color=color, marker=marker, ls="-", lw=1.4, ms=4.8, label=label)
                if (Lx, Ly) == (2, 4) and math.isclose(U, 4.0):
                    ax_d.annotate(
                        r"$M=1$",
                        xy=(vx[0], ey[0]),
                        xytext=(-12, 7),
                        textcoords="offset points",
                        fontsize=7.2,
                        color=color,
                    )
                    ax_d.annotate(
                        r"$M=8$",
                        xy=(vx[-1], ey[-1]),
                        xytext=(6, -3),
                        textcoords="offset points",
                        fontsize=7.2,
                        color=color,
                    )
            if sub_u:
                ax_d.plot(
                    [float(r["var_per_site"]) for r in sub_u],
                    [float(r["err_per_site"]) for r in sub_u],
                    color=color,
                    marker=marker,
                    mfc="white",
                    ls="--",
                    lw=1.0,
                    ms=3.8,
                    alpha=0.80,
                )

        ax_d.axhline(0.0, color=GRAY, ls=":", lw=0.8)
        ax_d.axvline(0.0, color=GRAY, ls=":", lw=0.8)
        ax_d.set_xlim(left=0.0)
        ax_d.set_ylim(bottom=0.0, top=0.125)
        ax_d.set_xlabel(r"Exact energy variance per site $\mathrm{Var}_M(H)/N$ ($t^2$)")
        ax_d.set_ylabel(r"Energy error $(E_M - E_{\mathrm{ED}})/N$ ($t$)")
        ax_d.set_title(r"(d) 2D Hubbard exact variance vs. energy error")
        leg_d1 = ax_d.legend(loc="upper left", fontsize=7.4, handlelength=1.4, frameon=False)
        ax_d.legend(handles=proj_handles, loc="lower right", fontsize=7.3, handlelength=1.8, frameon=False)
        ax_d.add_artist(leg_d1)

        ng.plotting.savepdf(fig, out_path)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Suite runner (CLI entrypoint via flowngs.experiment.run_cli)
# ---------------------------------------------------------------------------


def run_suite(cfg: SuiteConfig) -> None:
    """Execute requested benchmark suites, cache runs, export CSVs, and render PDF figure."""
    runs_root = Path(cfg.runs_dir)
    runs_root.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    with jax.enable_x64():
        if cfg.suite in ("all", "tv_gs"):
            print("=== [1A] 1D t-V Ground State (Cruz-Cirac-Wild arXiv:2611.19313) ===")
            for L in (8, 10):
                for V in (1.5, 2.5):
                    prev: GaussianSum | None = None
                    for M in (1, 2, 4, 8):
                        spec = RunSpec(
                            task=TVGroundState(L=L, V=V, M=M, seed=42),
                            max_steps=260,
                            tol=1.0e-8,
                            resources=cfg.resources,
                        )
                        run, prev = _run_tv_ground_state(
                            spec, runs_root=runs_root, force=cfg.force, prev_state=prev
                        )
                        m = run.metrics
                        print(
                            f"  L={L:2d} V={V:.1f} M={M}: "
                            f"E/L={m['E_per_site']:.6f} (ED={m['E_ed_per_site']:.6f}), "
                            f"err={m['err_per_site']:.2e}, var/L={m['var_per_site']:.2e} "
                            f"[{run.id}, {m['wall_s']:.2f}s]"
                        )

        if cfg.suite in ("all", "tv_thermal"):
            print("\n=== [1B] 1D t-V Canonical Thermal Mixture (L=8, V=1.5) ===")
            for obj in ("vn", "renyi2"):
                for T in (0.2, 0.4, 0.7, 1.0, 1.5, 2.0):
                    prev_m: GaussianMixture | None = None
                    for M in (1, 2, 4, 8):
                        spec = RunSpec(
                            task=TVThermal(L=8, V=1.5, T=T, M=M, objective=obj, seed=42),
                            max_steps=260,
                            tol=1.0e-7,
                            resources=cfg.resources,
                        )
                        run, prev_m = _run_tv_thermal(
                            spec, runs_root=runs_root, force=cfg.force, prev_mix=prev_m
                        )
                        m = run.metrics
                        if M in (1, 8):
                            print(
                                f"  obj={obj:6s} T={T:.1f} M={M}: "
                                f"F_vN/L={m['F_vn_per_site']:.5f}, F_2/L={m['F_2_per_site']:.5f} "
                                f"(ED={m['F_ed_per_site']:.5f}, F2*={m['F2_opt_ed_per_site']:.5f}) "
                                f"[{run.id}]"
                            )

        if cfg.suite in ("all", "hubbard"):
            print("\n=== [2] 2D Repulsive Hubbard (Jimenez-Hoyos-Scuseria arXiv:1408.2567) ===")
            for Lx, Ly in ((2, 4), (4, 4)):
                for U in (4.0, 8.0):
                    # First M=1 UHF baseline
                    uhf_spec = RunSpec(
                        task=Hubbard2D(Lx=Lx, Ly=Ly, U=U, M=1, projected=False, seed=7),
                        max_steps=240,
                        tol=1.0e-8,
                        resources=cfg.resources,
                    )
                    uhf_run, uhf_state = _run_hubbard_2d(
                        uhf_spec,
                        runs_root=runs_root,
                        force=cfg.force,
                        uhf_branch=None,
                        uhf_energy_per_site=None,
                        prev_state=None,
                    )
                    uhf_branch = uhf_state.branch(0)
                    uhf_e_site = float(uhf_run.metrics["E_per_site"])
                    um = uhf_run.metrics
                    print(
                        f"  {Lx}x{Ly} U={U:.1f} M=1 unp: E/N={um['E_per_site']:.6f} "
                        f"(ED={um['E_ed_per_site']:.5f}), var/N={um['var_per_site']:.5f} [{uhf_run.id}]"
                    )

                    # Unprojected M=2, 4, 8
                    prev_u: GaussianSum | None = uhf_state
                    for M in (2, 4, 8):
                        spec = RunSpec(
                            task=Hubbard2D(Lx=Lx, Ly=Ly, U=U, M=M, projected=False, seed=7),
                            max_steps=240,
                            tol=1.0e-7,
                            resources=cfg.resources,
                        )
                        run, prev_u = _run_hubbard_2d(
                            spec,
                            runs_root=runs_root,
                            force=cfg.force,
                            uhf_branch=uhf_branch,
                            uhf_energy_per_site=uhf_e_site,
                            prev_state=prev_u,
                        )
                        m = run.metrics
                        print(
                            f"  {Lx}x{Ly} U={U:.1f} M={M} unp: E/N={m['E_per_site']:.6f} "
                            f"({m['corr_recovery_pct']:5.1f}% E_corr), var/N={m['var_per_site']:.5f} "
                            f"[{run.id}, {m['wall_s']:.2f}s]"
                        )

                    # Momentum-projected (k = 0) VAP M=1, 2, 4, 8
                    prev_p: GaussianSum | None = None
                    for M in (1, 2, 4, 8):
                        spec = RunSpec(
                            task=Hubbard2D(Lx=Lx, Ly=Ly, U=U, M=M, projected=True, seed=7),
                            max_steps=160,
                            tol=1.0e-7,
                            resources=cfg.resources,
                        )
                        run, prev_p = _run_hubbard_2d(
                            spec,
                            runs_root=runs_root,
                            force=cfg.force,
                            uhf_branch=uhf_branch,
                            uhf_energy_per_site=uhf_e_site,
                            prev_state=prev_p,
                        )
                        m = run.metrics
                        print(
                            f"  {Lx}x{Ly} U={U:.1f} M={M} pk0: E/N={m['E_per_site']:.6f} "
                            f"({m['corr_recovery_pct']:5.1f}% E_corr), var/N={m['var_per_site']:.5f} "
                            f"[{run.id}, {m['wall_s']:.2f}s]"
                        )

    tv_gs, tv_th, hub_2d = export_summary_csvs(runs_root)
    if cfg.plot or cfg.suite == "plot":
        fig_path = BENCH_DIR / "fig1_fermion_lcgs.pdf"
        render_figure(tv_gs, tv_th, hub_2d, fig_path)
        print(f"\nRendered figure -> {fig_path}")
    print(f"Total elapsed: {time.perf_counter() - t_start:.1f}s")


def main() -> None:
    run_cli(SuiteConfig, run_suite, prog="run_fermion_lcgs.py")


if __name__ == "__main__":
    main()
