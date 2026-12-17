r"""Boutin & Bauer (arXiv:2105.01088) Quantum Impurity LCGS Benchmark Suite.

Reproducible, content-addressed benchmark driver built exclusively on
``vargaussx.experiment`` (``Config`` / ``Choice`` / ``Resources`` / ``Run`` /
``cache_or_run`` / ``records`` / ``run_cli``; zero ``argparse``) reproducing
the physics of Boutin & Bauer (*Phys. Rev. Research* **3**, 033188, 2021;
``arXiv:2105.01088``) using VarGaussX's ``SpinSlater`` ``GaussianSum``,
``strategy="boutin_bauer"``, exact division-free ``fermion_spin_exchange_word``
and ``spin_spin_correlations``, and exact ``gaussian_sum_renyi2_entropy``:

1. **Panel (a) — SIAM Energy Convergence & Screening Cloud** ($L = 16$,
   $U = t = 1$, $U/\Gamma = 5$): ``boutin_bauer`` vs. ``greedy_fed`` + ``varpro``
   across $M = 1, 2, 4, 8$, plus integrated Kondo cloud $\Sigma(x) \to 0$.
2. **Panel (b) — SIAM Impurity Rényi-2 Entanglement Entropy** ($L = 16$,
   $U = t = 1$, $U/\Gamma \in \{5, 10, 20\}$, $M = 8$): exact subsystem
   $S_{\mathrm{imp}}(l) = S_2^U(l) - S_2^{0,U}(l)$ approaching $\ln 2$ near the
   impurity and decaying over the Kondo screening length $\xi_K$.
3. **Panel (c) — Symmetric Two-Channel Kondo (2CK) Fixed-Point Sign Reversal**
   ($2L = 16$ sites, $t = 0.5$, $g = J / (4t) \in \{0.25, 0.5, 0.7, 1.0, 1.5\}$):
   uniform spin–spin correlation $K_U(r)$ reversing sign across the
   intermediate-coupling non-Fermi-liquid fixed point $g^* \approx 0.7$
   (Fig. 6 of ``2105.01088``).
4. **Panel (d) — Exact Fock-Space ED Verification**: exponential decay of
   $|E_M - E_{\mathrm{ED}}|$ vs. rank $M$ on $L = 6$ SIAM and $2L = 6$ 2CK
   ($\dim = 400$ fixed-sector exact diagonalization).

Run from the VarGaussX repository root::

    .venv/bin/python benchmarks/lcgs_impurity/run_boutin_bauer.py --suite quick
    .venv/bin/python benchmarks/lcgs_impurity/run_boutin_bauer.py --suite plot
    .venv/bin/python benchmarks/lcgs_impurity/run_boutin_bauer.py --suite hpc
    .venv/bin/python -m vargaussx.experiment list --root benchmarks/lcgs_impurity/runs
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

import vargaussx as ng
from vargaussx.experiment import (
    Choice,
    Config,
    Resources,
    Run,
    cache_or_run,
    records,
    replace,
    run_cli,
    runs,
)
from vargaussx.minimizers import minimize_gaussian_sum
from vargaussx.observable.entanglement import gaussian_sum_renyi2_entropy
from vargaussx.operator import (
    Hubbard,
    contraction,
    fermion_density_density_word,
    fermion_quadratic_word,
    fermion_spin_exchange_word,
)
from vargaussx.vqs import GaussianSum, SpinSlater


BENCH_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Typed experiment configurations (vargaussx.experiment)
# ---------------------------------------------------------------------------


class ImpurityTask(Choice):
    """Tagged union base for Boutin–Bauer quantum impurity benchmark tasks."""


class SIAMTask(ImpurityTask):
    """Particle-hole symmetric Single-Impurity Anderson Model (2105.01088 Sec. IV)."""

    L: int = 16
    U: float = 1.0
    t: float = 1.0
    u_over_gamma: float = 5.0
    M: int = 8
    method: str = "boutin_bauer"  # "boutin_bauer" or "greedy_fed_varpro"
    compute_entropy: bool = False
    seed: int = 42


class TwoChannelKondoTask(ImpurityTask):
    """Symmetric Two-Channel Kondo model on 2*L sites (2105.01088 Sec. V)."""

    L: int = 8  # total sites = 2 * L
    t: float = 0.5
    g: float = 0.5  # dimensionless coupling g = J / (4 t)
    M: int = 12
    seed: int = 7


class EDVerificationTask(ImpurityTask):
    """Exact 6-site Fock-ED convergence benchmark for SIAM (L=6) and 2CK (2L=6)."""

    model: str = "siam"  # "siam" or "2ck"
    M: int = 8
    seed: int = 17


type AnyImpurityTask = SIAMTask | TwoChannelKondoTask | EDVerificationTask


class RunSpec(Config):
    """Single content-addressed run point."""

    task: AnyImpurityTask
    max_steps: int = 240
    tol: float = 1.0e-9
    resources: Resources = Resources()

    @property
    def slug(self) -> str:
        t = self.task
        if isinstance(t, SIAMTask):
            tag = "bb" if t.method == "boutin_bauer" else "fedvp"
            ent = "-ent" if t.compute_entropy else ""
            return f"siam-L{t.L}-UG{t.u_over_gamma:g}-M{t.M}-{tag}{ent}"
        if isinstance(t, TwoChannelKondoTask):
            return f"2ck-2L{2 * t.L}-g{t.g:g}-M{t.M}"
        if isinstance(t, EDVerificationTask):
            return f"ed-{t.model}-M{t.M}"
        return "lcgs-impurity"

    @property
    def identity(self) -> RunSpec:
        return replace(self, max_steps=0)


class SuiteConfig(Config):
    """CLI configuration for running and plotting the Boutin–Bauer impurity suite."""

    suite: str = "quick"  # "quick", "hpc", or "plot"
    force: bool = False
    plot: bool = True
    runs_dir: str = str(BENCH_DIR / "runs")
    resources: Resources = Resources()


# ---------------------------------------------------------------------------
# Model builders & exact small-cluster Fock ED (dim = 400 for 6 sites)
# ---------------------------------------------------------------------------


def build_siam_hamiltonian(L: int, U: float, u_over_gamma: float, t: float = 1.0):
    """Particle-hole symmetric SIAM (2105.01088 Eqs. 362-372)."""
    gamma = U / u_over_gamma
    t_prime = math.sqrt(gamma * t)
    t_mat = np.zeros((L, L), dtype=np.float64)
    t_mat[0, 0] = -0.5 * U
    t_mat[0, 1] = t_mat[1, 0] = -t_prime
    for r in range(2, L):
        t_mat[r - 1, r] = t_mat[r, r - 1] = -t
    U_vec = np.zeros((L,), dtype=np.float64)
    U_vec[0] = U
    return Hubbard(jnp.asarray(t_mat), jnp.asarray(U_vec)), t_mat, U_vec, t_prime


def build_2ck_hamiltonian(L: int, g: float, t: float = 0.5):
    """Symmetric Two-Channel Kondo on 2*L sites (2105.01088 Eqs. 577-600)."""
    n_sites = 2 * L
    J = 4.0 * t * g
    t_mat = np.zeros((n_sites, n_sites), dtype=np.float64)
    for r in range(1, L - 1):
        t_mat[r, r + 1] = t_mat[r + 1, r] = -t
        t_mat[L + r - 1, L + r] = t_mat[L + r, L + r - 1] = -t
    b_site = n_sites - 1
    t_mat[L - 1, b_site] = t_mat[b_site, L - 1] = -t
    t_mat[2 * L - 2, b_site] = t_mat[b_site, 2 * L - 2] = -t

    J_mat = np.zeros((n_sites, n_sites), dtype=np.float64)
    J_mat[0, 1] = J_mat[1, 0] = J
    J_mat[0, L] = J_mat[L, 0] = J
    H_op = fermion_quadratic_word(jnp.asarray(t_mat)) + fermion_spin_exchange_word(
        jnp.asarray(J_mat)
    )
    return H_op, t_mat, J_mat, J


def _uniform_filter(vals: np.ndarray) -> np.ndarray:
    """Sørensen 3-point uniform filter (1/4, 1/2, 1/4) removing (-1)^r Friedel oscillations."""
    v = np.asarray(vals, dtype=np.float64)
    out = np.empty_like(v)
    if v.size == 1:
        return v.copy()
    out[0] = 0.5 * (v[0] + v[1])
    out[-1] = 0.5 * (v[-2] + v[-1])
    if v.size > 2:
        out[1:-1] = 0.25 * v[:-2] + 0.5 * v[1:-1] + 0.25 * v[2:]
    return out


_ED_CACHE: dict[str, tuple[float, np.ndarray]] = {}


def _exact_spin_sector_ed(
    t_mat: np.ndarray,
    U_vec: np.ndarray | None,
    J_mat: np.ndarray | None,
    k_dn: int,
    k_up: int,
) -> tuple[float, np.ndarray]:
    """Exact ground-state energy and C(r) = <S_0 . S_r> in fixed (k_dn, k_up) sector."""
    n_sites = t_mat.shape[0]
    b_dn = list(combinations(range(n_sites), k_dn))
    b_up = list(combinations(range(n_sites), k_up))
    idx_dn = {b: i for i, b in enumerate(b_dn)}
    idx_up = {b: i for i, b in enumerate(b_up)}
    d_dn, d_up = len(b_dn), len(b_up)

    def _hop_mat(basis, idx_map):
        d = len(basis)
        M = np.zeros((d, d), dtype=np.float64)
        for col, occ in enumerate(basis):
            occ_set = set(occ)
            for s in occ:
                M[col, col] += t_mat[s, s]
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
                    sgn = -1.0 if ((pos_j + pos_i) % 2) else 1.0
                    M[idx_map[tuple(rem)], col] += sgn * t_mat[i, j]
        return M

    def _c_dag_c(basis, idx_map, i, j):
        d = len(basis)
        M = np.zeros((d, d), dtype=np.float64)
        for col, occ in enumerate(basis):
            if j not in occ:
                continue
            if i == j:
                M[col, col] = 1.0
                continue
            if i in occ:
                continue
            pos_j = occ.index(j)
            rem = list(occ)
            rem.pop(pos_j)
            pos_i = 0
            while pos_i < len(rem) and rem[pos_i] < i:
                pos_i += 1
            rem.insert(pos_i, i)
            sgn = -1.0 if ((pos_j + pos_i) % 2) else 1.0
            M[idx_map[tuple(rem)], col] = sgn
        return M

    H1_dn = _hop_mat(b_dn, idx_dn)
    H1_up = _hop_mat(b_up, idx_up)
    H = np.kron(H1_dn, np.eye(d_up)) + np.kron(np.eye(d_dn), H1_up)

    occ_dn = np.zeros((d_dn, n_sites), dtype=np.float64)
    for r, occ in enumerate(b_dn):
        occ_dn[r, list(occ)] = 1.0
    occ_up = np.zeros((d_up, n_sites), dtype=np.float64)
    for r, occ in enumerate(b_up):
        occ_up[r, list(occ)] = 1.0

    sz_full = (-0.5 * occ_dn)[:, None, :] + (0.5 * occ_up)[None, :, :]

    if U_vec is not None:
        H = H + np.diag(np.einsum("ai,bi,i->ab", occ_dn, occ_up, U_vec).ravel())

    if J_mat is not None:
        J_sym = 0.5 * (J_mat + J_mat.T)
        H = H + np.diag(0.5 * np.einsum("abi,ij,abj->ab", sz_full, J_sym, sz_full).ravel())
        for i in range(n_sites):
            for j in range(n_sites):
                if i == j or abs(J_sym[i, j]) == 0.0:
                    continue
                H = H - 0.5 * J_sym[i, j] * np.kron(
                    _c_dag_c(b_dn, idx_dn, j, i), _c_dag_c(b_up, idx_up, i, j)
                )

    evals, evecs = np.linalg.eigh(H)
    psi0 = evecs[:, 0]
    p0 = psi0 * psi0
    psi_mat = psi0.reshape(d_dn, d_up)
    C_ed = np.zeros(n_sites, dtype=np.float64)
    for r in range(n_sites):
        if r == 0:
            s0_sq = (0.75 * (occ_up[None, :, 0] + occ_dn[:, None, 0] - 2.0 * occ_up[None, :, 0] * occ_dn[:, None, 0])).ravel()
            C_ed[0] = float(np.sum(p0 * s0_sq))
        else:
            val = float(np.sum(p0 * (sz_full[:, :, 0] * sz_full[:, :, r]).ravel()))
            d0r = _c_dag_c(b_dn, idx_dn, r, 0)
            u0r = _c_dag_c(b_up, idx_up, 0, r)
            dr0 = _c_dag_c(b_dn, idx_dn, 0, r)
            ur0 = _c_dag_c(b_up, idx_up, r, 0)
            val -= 0.5 * float(np.sum(psi_mat * (d0r @ psi_mat @ u0r.T + dr0 @ psi_mat @ ur0.T)))
            C_ed[r] = val
    return float(evals[0]), C_ed


def get_ed_reference(model: str) -> tuple[float, np.ndarray]:
    if model in _ED_CACHE:
        return _ED_CACHE[model]
    if model == "siam":
        _, t_mat, U_vec, _ = build_siam_hamiltonian(L=6, U=2.0, u_over_gamma=2.0 / 0.36, t=1.0)
        res = _exact_spin_sector_ed(t_mat, U_vec, None, k_dn=3, k_up=3)
    elif model == "2ck":
        _, t_mat, J_mat, _ = build_2ck_hamiltonian(L=3, g=0.5, t=0.5)
        res = _exact_spin_sector_ed(t_mat, None, J_mat, k_dn=3, k_up=3)
    else:
        raise ValueError(f"Unknown ED model {model!r}.")
    _ED_CACHE[model] = res
    return res


# ---------------------------------------------------------------------------
# Initial state builders (spin-flipped bath-preserving seeds for rapid convergence)
# ---------------------------------------------------------------------------


def _frob_orth_rotation(n: int, rng: np.random.Generator, scale: float) -> np.ndarray:
    """Build exact SO(n) Cayley rotation Q with ||Q - I||_F ~ scale (independent of n)."""
    if n <= 1:
        return np.eye(n, dtype=np.float64)
    G = rng.normal(size=(n, n))
    A = G - G.T
    norm_a = float(np.linalg.norm(A))
    if norm_a > 0.0:
        A = (scale / norm_a) * A
    return np.linalg.solve(np.eye(n) - 0.5 * A, np.eye(n) + 0.5 * A)


def _siam_expand_state(prev: GaussianSum, M_target: int, seed: int, scale: float = 0.35) -> GaussianSum:
    """Expand a converged SpinSlater GaussianSum to M_target branches via impurity-localized rotations."""
    m_cur = prev.n_branches
    L = int(prev.branches.down.shape[-2])
    win = min(L, 16)
    branches = [prev.branch(i) for i in range(m_cur)]
    if m_cur == 1 and M_target >= 2:
        b0 = branches[0]
        branches.append(SpinSlater(down=b0.up, up=b0.down))
    rng = np.random.default_rng(seed)
    while len(branches) < M_target:
        parent = branches[len(branches) % max(len(branches), 1)]
        Qd_w = _frob_orth_rotation(win, rng, scale)
        Qu_w = _frob_orth_rotation(win, rng, scale)
        down_np = np.asarray(parent.down).copy()
        up_np = np.asarray(parent.up).copy()
        down_np[:win, :] = Qd_w @ down_np[:win, :]
        up_np[:win, :] = Qu_w @ up_np[:win, :]
        nb = SpinSlater(down=jnp.asarray(down_np), up=jnp.asarray(up_np))
        branches.append(nb)
        if len(branches) < M_target:
            branches.append(SpinSlater(down=nb.up, up=nb.down))
    return GaussianSum.from_branches(jnp.ones((M_target,), dtype=jnp.float64), branches[:M_target])


def _siam_seed_state(t_mat: np.ndarray, M: int, seed: int) -> GaussianSum:
    L = t_mat.shape[0]
    K = L // 2
    hd = t_mat.copy()
    hu = t_mat.copy()
    hd[0, 0] -= 0.45
    hu[0, 0] += 0.45
    Ud0 = np.linalg.eigh(hd)[1][:, :K]
    Uu0 = np.linalg.eigh(hu)[1][:, :K]
    base = GaussianSum.from_branches(
        jnp.array([1.0], dtype=jnp.float64),
        [SpinSlater(jnp.asarray(Ud0), jnp.asarray(Uu0))],
    )
    if M == 1:
        return base
    return _siam_expand_state(base, M, seed=seed, scale=0.35)


def _2ck_seed_state(t_mat: np.ndarray, M: int, seed: int) -> GaussianSum:
    n_sites = t_mat.shape[0]
    L = n_sites // 2
    h_bath = t_mat[1:, 1:]
    _, v_bath = np.linalg.eigh(h_bath)
    Ud0 = np.zeros((n_sites, L), dtype=np.float64)
    Ud0[0, 0] = 1.0
    Ud0[1:, 1:] = v_bath[:, : L - 1]
    Uu0 = np.zeros((n_sites, L), dtype=np.float64)
    Uu0[1:, :] = v_bath[:, :L]

    rng = np.random.default_rng(seed)
    branches: list[SpinSlater] = []
    n_pairs = (M + 1) // 2
    for k in range(n_pairs):
        Ud, Uu = Ud0.copy(), Uu0.copy()
        if k > 0:
            Qd = _frob_orth_rotation(n_sites - 1, rng, 0.85)
            Qu = _frob_orth_rotation(n_sites - 1, rng, 0.85)
            Ud[1:, 1:] = Qd @ Ud0[1:, 1:]
            Uu[1:, :] = Qu @ Uu0[1:, :]
        branches.append(SpinSlater(jnp.asarray(Ud), jnp.asarray(Uu)))
        if len(branches) < M:
            branches.append(SpinSlater(jnp.asarray(Uu), jnp.asarray(Ud)))
    return GaussianSum.from_branches(jnp.ones((M,), dtype=jnp.float64), branches)


# ---------------------------------------------------------------------------
# Compiled JIT caches (avoid recompilation across coupling sweeps)
# ---------------------------------------------------------------------------

_2CK_SOLVER_CACHE: dict[tuple[int, int, int, float], Any] = {}


def _get_2ck_solver(L: int, M: int, max_steps: int, tol: float, t: float = 0.5):
    key = (int(L), int(M), int(max_steps), float(tol))
    if key not in _2CK_SOLVER_CACHE:
        n_sites = 2 * L
        _, t_mat, _, _ = build_2ck_hamiltonian(L=L, g=0.5, t=t)
        t_j = jnp.asarray(t_mat)
        n0_op = fermion_quadratic_word(jnp.zeros((n_sites, n_sites)).at[0, 0].set(1.0))
        V_2n = (
            jnp.zeros((2 * n_sites, 2 * n_sites))
            .at[0, n_sites]
            .set(2.0)
            .at[n_sites, 0]
            .set(2.0)
        )
        n0_sq_op = n0_op + fermion_density_density_word(V_2n)
        chunk = 16 if M >= 16 else None

        @jax.jit
        def _solve(J_val: jax.Array, init_st: GaussianSum):
            J_m = (
                jnp.zeros((n_sites, n_sites), dtype=t_j.dtype)
                .at[0, 1]
                .set(J_val)
                .at[1, 0]
                .set(J_val)
                .at[0, L]
                .set(J_val)
                .at[L, 0]
                .set(J_val)
            )
            H_op = fermion_quadratic_word(t_j) + fermion_spin_exchange_word(J_m)
            sol = minimize_gaussian_sum(
                H_op,
                init_st,
                strategy="boutin_bauer",
                max_steps=max_steps,
                tol=tol,
                lr=0.25,
                chunk_size=chunk,
            )
            C_r = contraction.spin_spin_correlations(sol.x, source_site=0, chunk_size=chunk)
            n0_v = sol.x.expect(n0_op)
            n0_sq = sol.x.expect(n0_sq_op)
            return sol.x, sol.value, sol.steps, sol.gradient, C_r, n0_v, n0_sq

        _2CK_SOLVER_CACHE[key] = _solve
    return _2CK_SOLVER_CACHE[key]


# ---------------------------------------------------------------------------
# Task runners (content-addressed via cache_or_run)
# ---------------------------------------------------------------------------


def _run_siam_task(
    spec: RunSpec,
    *,
    runs_root: Path,
    force: bool,
    prev_state: GaussianSum | None = None,
) -> tuple[Run, GaussianSum]:
    task = spec.task
    assert isinstance(task, SIAMTask)
    L, K, M = task.L, task.L // 2, task.M
    H, t_mat, _, t_prime = build_siam_hamiltonian(L, task.U, task.u_over_gamma, task.t)
    template = GaussianSum(
        coeffs=jnp.zeros((M,), dtype=jnp.float64),
        branches=SpinSlater(
            down=jnp.zeros((M, L, K), dtype=jnp.float64),
            up=jnp.zeros((M, L, K), dtype=jnp.float64),
        ),
    )

    def _compute(_run: Run):
        t0 = time.perf_counter()
        chunk = 16 if M >= 16 else None

        if task.method == "boutin_bauer":
            if prev_state is not None and prev_state.n_branches < M:
                init_st = _siam_expand_state(prev_state, M, seed=task.seed + 17 * M, scale=0.35)
                sol = jax.jit(
                    lambda st: minimize_gaussian_sum(
                        H,
                        st,
                        strategy="boutin_bauer",
                        max_steps=spec.max_steps,
                        tol=spec.tol,
                        lr=0.25,
                        chunk_size=chunk,
                    )
                )(init_st)
                state_opt = sol.x
                E_opt = float(sol.value)
                steps = int(sol.steps)
                grad_norm = float(sol.gradient)
            elif M == 1:
                init_st = _siam_seed_state(t_mat, 1, task.seed)
                sol = jax.jit(
                    lambda st: minimize_gaussian_sum(
                        H,
                        st,
                        strategy="boutin_bauer",
                        max_steps=spec.max_steps,
                        tol=spec.tol,
                        lr=0.25,
                        chunk_size=chunk,
                    )
                )(init_st)
                state_opt = sol.x
                E_opt = float(sol.value)
                steps = int(sol.steps)
                grad_norm = float(sol.gradient)
            else:
                # Staged rank growth 1 -> 2 -> ... -> M without amplitude collapse
                st_cur = _siam_seed_state(t_mat, 1, task.seed)
                s1 = jax.jit(
                    lambda st: minimize_gaussian_sum(
                        H, st, strategy="boutin_bauer", max_steps=140, tol=spec.tol, lr=0.25
                    )
                )(st_cur)
                st_cur = s1.x
                steps = int(s1.steps)
                ranks = [r for r in (2, 4, 8, 16) if r < M] + [M]
                sol_last = s1
                for r_next in ranks:
                    st_exp = _siam_expand_state(
                        st_cur, r_next, seed=task.seed + 17 * r_next, scale=0.35
                    )
                    n_st = spec.max_steps if r_next == M else min(spec.max_steps, 180)
                    sol_last = jax.jit(
                        lambda st, ns=n_st: minimize_gaussian_sum(
                            H,
                            st,
                            strategy="boutin_bauer",
                            max_steps=ns,
                            tol=spec.tol,
                            lr=0.25,
                            chunk_size=16 if r_next >= 16 else None,
                        )
                    )(st_exp)
                    st_cur = sol_last.x
                    steps += int(sol_last.steps)
                state_opt = st_cur
                E_opt = float(sol_last.value)
                grad_norm = float(sol_last.gradient)
        elif task.method == "greedy_fed_varpro":
            if M == 1 or prev_state is None:
                init_st = _siam_seed_state(t_mat, M, task.seed)
                sol = jax.jit(
                    lambda st: minimize_gaussian_sum(
                        H,
                        st,
                        strategy="varpro",
                        max_steps=spec.max_steps,
                        tol=spec.tol,
                        lr=0.25,
                        chunk_size=chunk,
                    )
                )(init_st)
                state_opt = sol.x
                E_opt = float(sol.value)
                steps = int(sol.steps)
                grad_norm = float(sol.gradient)
            else:
                # Expand with spin-flipped / Frobenius-rotated seeds then run greedy_fed + varpro polish
                init_exp = _siam_expand_state(prev_state, M, seed=task.seed + 100 * M, scale=0.35)
                if prev_state.n_branches == 1 and M == 2:
                    fed = jax.jit(
                        lambda st: minimize_gaussian_sum(
                            H,
                            st,
                            strategy="greedy_fed",
                            target_branches=2,
                            freeze_init=False,
                            max_steps=min(spec.max_steps, 120),
                            tol=spec.tol,
                            lr=0.25,
                        )
                    )(init_exp)
                else:
                    # Freeze previous branches and optimize each new branch incrementally via greedy_fed
                    fed = jax.jit(
                        lambda st: minimize_gaussian_sum(
                            H,
                            st,
                            strategy="greedy_fed",
                            target_branches=M,
                            freeze_init=True,
                            max_steps=min(spec.max_steps, 120),
                            tol=spec.tol,
                            lr=0.25,
                            seed=task.seed + 100 * M,
                        )
                    )(prev_state)
                    # If random greedy_fed didn't improve over Frobenius expansion, polish the better seed
                    if float(fed.value) > float(init_exp.expect(H)):
                        fed_x = init_exp
                    else:
                        fed_x = fed.x
                    pol = jax.jit(
                        lambda st: minimize_gaussian_sum(
                            H,
                            st,
                            strategy="varpro",
                            max_steps=spec.max_steps,
                            tol=spec.tol,
                            lr=0.25,
                            chunk_size=chunk,
                        )
                    )(fed_x)
                    state_opt = pol.x
                    E_opt = float(pol.value)
                    steps = int(fed.steps) + int(pol.steps)
                    grad_norm = float(pol.gradient)
                    fed = None
                if fed is not None:
                    pol = jax.jit(
                        lambda st: minimize_gaussian_sum(
                            H,
                            st,
                            strategy="varpro",
                            max_steps=spec.max_steps,
                            tol=spec.tol,
                            lr=0.25,
                            chunk_size=chunk,
                        )
                    )(fed.x)
                    state_opt = pol.x
                    E_opt = float(pol.value)
                    steps = int(fed.steps) + int(pol.steps)
                    grad_norm = float(pol.gradient)
        else:
            raise ValueError(f"Unsupported SIAM method {task.method!r}.")

        var_tot = max(
            float(jax.jit(lambda st: contraction.energy_variance(H, st, chunk_size=chunk))(state_opt)),
            0.0,
        )
        C_r = np.asarray(
            jax.jit(lambda st: contraction.spin_spin_correlations(st, source_site=0, chunk_size=chunk))(
                state_opt
            ),
            dtype=np.float64,
        )
        Sigma_r = np.empty(L, dtype=np.float64)
        Sigma_r[0] = 1.0
        Sigma_r[1:] = 1.0 + np.cumsum(C_r[1:]) / C_r[0]
        eff_rank = int(state_opt.effective_rank())

        arrays: dict[str, np.ndarray] = {
            "coeffs": np.asarray(state_opt.coeffs),
            "C_r": C_r,
            "Sigma_r": Sigma_r,
        }
        s_imp_l1 = float("nan")
        if task.compute_entropy:
            # Subsystem A(l) = {0, 1, ..., l} (impurity + l bath sites, l = 0..L-2)
            l_vals = np.arange(0, L - 1, dtype=np.int32)
            s2_imp = np.array(
                [float(gaussian_sum_renyi2_entropy(state_opt, list(range(int(lv) + 1)))) for lv in l_vals],
                dtype=np.float64,
            )
            # Free bath open chain of L sites at half filling (l = 0..L-2 sites)
            t_free = np.zeros((L, L), dtype=np.float64)
            for r in range(1, L):
                t_free[r - 1, r] = t_free[r, r - 1] = -task.t
            U_free = np.linalg.eigh(t_free)[1][:, :K]
            free_state = SpinSlater(jnp.asarray(U_free), jnp.asarray(U_free))
            s2_free = np.array(
                [0.0]
                + [float(gaussian_sum_renyi2_entropy(free_state, list(range(int(lv))))) for lv in l_vals[1:]],
                dtype=np.float64,
            )
            s_imp_u = _uniform_filter(s2_imp[1:]) - _uniform_filter(s2_free[1:])
            arrays["l_vals"] = l_vals
            arrays["S2_imp"] = s2_imp
            arrays["S2_free"] = s2_free
            arrays["S_imp_U"] = s_imp_u
            s_imp_l1 = float(s_imp_u[0])

        wall = time.perf_counter() - t0
        metrics = {
            "E_total": E_opt,
            "t_prime": t_prime,
            "var_total": var_tot,
            "C0": float(C_r[0]),
            "Sigma_end": float(Sigma_r[-1]),
            "S_imp_l1": s_imp_l1,
            "effective_rank": eff_rank,
            "gradient": grad_norm,
            "steps": steps,
            "wall_s": wall,
        }
        return metrics, arrays, state_opt

    run = cache_or_run(spec, _compute, root=runs_root, force=force, state_like=template)
    return run, run.load_state(template)


def _run_2ck_task(spec: RunSpec, *, runs_root: Path, force: bool) -> Run:
    task = spec.task
    assert isinstance(task, TwoChannelKondoTask)
    L, M = task.L, task.M
    n_sites = 2 * L
    J_val = 4.0 * task.t * task.g
    _, t_mat, _, _ = build_2ck_hamiltonian(L=L, g=task.g, t=task.t)
    template = GaussianSum(
        coeffs=jnp.zeros((M,), dtype=jnp.float64),
        branches=SpinSlater(
            down=jnp.zeros((M, n_sites, L), dtype=jnp.float64),
            up=jnp.zeros((M, n_sites, L), dtype=jnp.float64),
        ),
    )

    def _compute(_run: Run):
        t0 = time.perf_counter()
        init_st = _2ck_seed_state(t_mat, M, task.seed)
        solver = _get_2ck_solver(L, M, spec.max_steps, spec.tol, t=task.t)
        state_opt, E_val, steps, grad_norm, C_r, n0_v, n0_sq = solver(
            jnp.asarray(J_val, dtype=jnp.float64), init_st
        )
        C_np = np.asarray(C_r, dtype=np.float64)
        # Channel-summed correlation K(r) = <S_0 . (S_1(r) + S_2(r))> for r = 1..L-1
        r_vals = np.arange(1, L, dtype=np.int32)
        K_r = np.array([C_np[r] + C_np[L + r - 1] for r in r_vals], dtype=np.float64)
        # K(r) = -K_U(r) - (-1)^r K_{2k_F}(r) (2105.01088 Eq. 635)
        K_U = -_uniform_filter(K_r)
        K_2kf = np.array([((-1) ** int(r)) * (-K_r[i] - K_U[i]) for i, r in enumerate(r_vals)])
        n0_mean = float(n0_v)
        var_n0 = max(float(n0_sq) - n0_mean * n0_mean, 0.0)
        wall = time.perf_counter() - t0
        metrics = {
            "J": J_val,
            "E_total": float(E_val),
            "n0_mean": n0_mean,
            "var_n0": var_n0,
            "C0": float(C_np[0]),
            "K1": float(K_r[0]),
            "K_U_r3": float(K_U[2]) if K_U.size > 2 else float("nan"),
            "K_U_mid": float(K_U[L // 2 - 1]) if K_U.size > 2 else float("nan"),
            "gradient": float(grad_norm),
            "steps": int(steps),
            "wall_s": wall,
        }
        arrays = {
            "coeffs": np.asarray(state_opt.coeffs),
            "C_r": C_np,
            "r_vals": r_vals,
            "K_r": K_r,
            "K_U": K_U,
            "K_2kf": K_2kf,
        }
        return metrics, arrays, state_opt

    return cache_or_run(spec, _compute, root=runs_root, force=force, state_like=template)


def _run_ed_verification_task(
    spec: RunSpec,
    *,
    runs_root: Path,
    force: bool,
    prev_state: GaussianSum | None = None,
) -> tuple[Run, GaussianSum]:
    task = spec.task
    assert isinstance(task, EDVerificationTask)
    M = task.M
    n_sites = 6
    K = 3
    template = GaussianSum(
        coeffs=jnp.zeros((M,), dtype=jnp.float64),
        branches=SpinSlater(
            down=jnp.zeros((M, n_sites, K), dtype=jnp.float64),
            up=jnp.zeros((M, n_sites, K), dtype=jnp.float64),
        ),
    )

    def _compute(_run: Run):
        t0 = time.perf_counter()
        E_ed, C_ed = get_ed_reference(task.model)
        if task.model == "siam":
            H, t_mat, _, _ = build_siam_hamiltonian(L=6, U=2.0, u_over_gamma=2.0 / 0.36, t=1.0)
            if prev_state is not None and prev_state.n_branches < M:
                init_st = _siam_expand_state(prev_state, M, seed=task.seed + 13 * M, scale=0.35)
            else:
                init_st = _siam_seed_state(t_mat, M, task.seed)
        elif task.model == "2ck":
            H, t_mat, _, _ = build_2ck_hamiltonian(L=3, g=0.5, t=0.5)
            init_st = _2ck_seed_state(t_mat, M, task.seed)
        else:
            raise ValueError(f"Unsupported ED model {task.model!r}.")

        sol = jax.jit(
            lambda st: minimize_gaussian_sum(
                H,
                st,
                strategy="boutin_bauer",
                max_steps=spec.max_steps,
                tol=spec.tol,
                lr=0.3,
            )
        )(init_st)
        E_opt = float(sol.value)
        C_ng = np.asarray(contraction.spin_spin_correlations(sol.x, source_site=0), dtype=np.float64)
        abs_err = max(E_opt - E_ed, 1.0e-15)
        max_c_err = float(np.max(np.abs(C_ng - C_ed)))
        wall = time.perf_counter() - t0
        metrics = {
            "E_total": E_opt,
            "E_ed": E_ed,
            "abs_err": abs_err,
            "rel_err": abs_err / abs(E_ed),
            "max_C_err": max_c_err,
            "steps": int(sol.steps),
            "wall_s": wall,
        }
        return metrics, {"C_r": C_ng, "C_ed": C_ed}, sol.x

    run = cache_or_run(spec, _compute, root=runs_root, force=force, state_like=template)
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


def export_summary_csvs(runs_root: Path):
    """Aggregate cached Run records via vargaussx.experiment.records and export CSVs."""
    all_rows = records(root=runs_root)
    run_map = {r.id: r for r in runs(root=runs_root)}

    siam_conv = sorted(
        [r for r in all_rows if r.get("task.type") == "SIAMTask" and not bool(r.get("task.compute_entropy"))],
        key=lambda r: (int(r["task.L"]), float(r["task.u_over_gamma"]), str(r["task.method"]), int(r["task.M"])),
    )
    siam_ent_runs = sorted(
        [r for r in all_rows if r.get("task.type") == "SIAMTask" and bool(r.get("task.compute_entropy"))],
        key=lambda r: (int(r["task.L"]), float(r["task.u_over_gamma"]), int(r["task.M"])),
    )
    kondo_runs = sorted(
        [r for r in all_rows if r.get("task.type") == "TwoChannelKondoTask"],
        key=lambda r: (int(r["task.L"]), float(r["task.g"]), int(r["task.M"])),
    )
    ed_runs = sorted(
        [r for r in all_rows if r.get("task.type") == "EDVerificationTask"],
        key=lambda r: (str(r["task.model"]), int(r["task.M"])),
    )

    if siam_conv:
        _write_csv(
            BENCH_DIR / "siam_convergence.csv",
            siam_conv,
            [
                "run",
                "task.L",
                "task.U",
                "task.u_over_gamma",
                "task.M",
                "task.method",
                "E_total",
                "var_total",
                "C0",
                "Sigma_end",
                "effective_rank",
                "steps",
                "wall_s",
            ],
        )

    # Expand per-cut entropy rows into siam_entropy.csv
    ent_rows: list[dict[str, Any]] = []
    for r in siam_ent_runs:
        arrs = run_map[r["run"]].load_arrays()
        l_vals = arrs["l_vals"]
        s2_imp = arrs["S2_imp"]
        s2_free = arrs["S2_free"]
        s_imp_u = arrs["S_imp_U"]
        for i, lv in enumerate(l_vals):
            ent_rows.append(
                {
                    "run": r["run"],
                    "L": int(r["task.L"]),
                    "u_over_gamma": float(r["task.u_over_gamma"]),
                    "M": int(r["task.M"]),
                    "l": int(lv),
                    "S2_imp": float(s2_imp[i]),
                    "S2_free": float(s2_free[i]),
                    "S_imp_U": float(s_imp_u[i - 1]) if i >= 1 else float(s2_imp[0]),
                }
            )
    if ent_rows:
        _write_csv(
            BENCH_DIR / "siam_entropy.csv",
            ent_rows,
            ["run", "L", "u_over_gamma", "M", "l", "S2_imp", "S2_free", "S_imp_U"],
        )

    # Expand per-distance 2CK correlation rows into two_channel_kondo.csv
    kondo_csv_rows: list[dict[str, Any]] = []
    for r in kondo_runs:
        arrs = run_map[r["run"]].load_arrays()
        for i, rv in enumerate(arrs["r_vals"]):
            kondo_csv_rows.append(
                {
                    "run": r["run"],
                    "L": int(r["task.L"]),
                    "n_sites": 2 * int(r["task.L"]),
                    "g": float(r["task.g"]),
                    "J": float(r["J"]),
                    "M": int(r["task.M"]),
                    "r": int(rv),
                    "K_r": float(arrs["K_r"][i]),
                    "K_U": float(arrs["K_U"][i]),
                    "K_2kf": float(arrs["K_2kf"][i]),
                    "E_total": float(r["E_total"]),
                    "n0_mean": float(r["n0_mean"]),
                    "var_n0": float(r["var_n0"]),
                }
            )
    if kondo_csv_rows:
        _write_csv(
            BENCH_DIR / "two_channel_kondo.csv",
            kondo_csv_rows,
            [
                "run",
                "L",
                "n_sites",
                "g",
                "J",
                "M",
                "r",
                "K_r",
                "K_U",
                "K_2kf",
                "E_total",
                "n0_mean",
                "var_n0",
            ],
        )

    if ed_runs:
        _write_csv(
            BENCH_DIR / "ed_verification.csv",
            ed_runs,
            [
                "run",
                "task.model",
                "task.M",
                "E_total",
                "E_ed",
                "abs_err",
                "rel_err",
                "max_C_err",
                "steps",
                "wall_s",
            ],
        )

    return siam_conv, siam_ent_runs, kondo_runs, ed_runs


def render_figure(
    siam_conv: list[dict],
    siam_ent_runs: list[dict],
    kondo_runs: list[dict],
    ed_runs: list[dict],
    runs_root: Path,
    out_path: Path,
) -> None:
    """Render publication-grade 2x2 PDF using vargaussx.plotting.style() and savepdf()."""
    run_map = {r.id: r for r in runs(root=runs_root)}
    with ng.plotting.style():
        import matplotlib.pyplot as plt
        from mpl_toolkits.axes_grid1.inset_locator import inset_axes

        BLUE = ng.plotting.BLUE
        RUST = ng.plotting.RUST
        TEAL = ng.plotting.TEAL
        GOLD = ng.plotting.GOLD
        PLUM = ng.plotting.PLUM
        INK = ng.plotting.INK
        GRAY = ng.plotting.GRAY

        fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.7))
        ax_a, ax_b, ax_c, ax_d = axes.ravel()

        # --- Panel (a): SIAM L=16 convergence (boutin_bauer vs greedy_fed+varpro) + Sigma(x) inset ---
        siam16 = [
            r
            for r in siam_conv
            if int(r["task.L"]) == 16 and math.isclose(float(r["task.u_over_gamma"]), 5.0)
        ]
        bb_rows = [r for r in siam16 if r["task.method"] == "boutin_bauer"]
        fv_rows = [r for r in siam16 if r["task.method"] == "greedy_fed_varpro"]
        if bb_rows:
            e_ref = min(float(r["E_total"]) for r in siam16)
            for rows, color, marker, ls, label in [
                (bb_rows, BLUE, "o", "-", "Boutin–Bauer"),
                (fv_rows, RUST, "s", "--", "Greedy FED + VarPro"),
            ]:
                if not rows:
                    continue
                Ms = np.array([int(r["task.M"]) for r in rows])
                # Plot exact Hamiltonian variance delta_H^2 (2105.01088 Fig. 1a) and energy gain
                vars_ = np.maximum(np.array([float(r["var_total"]) for r in rows]), 1.0e-12)
                raw_dEs = np.array([float(r["E_total"]) - e_ref for r in rows])
                ax_a.plot(
                    Ms,
                    vars_,
                    color=color,
                    marker=marker,
                    ls=ls,
                    lw=1.45,
                    ms=4.8,
                    label=label + r" ($\delta_H^2$)",
                )
                # Show energy above best M=8 reference wherever strictly positive
                mask = raw_dEs > 1.0e-9
                if np.any(mask):
                    ax_a.plot(
                        Ms[mask],
                        raw_dEs[mask],
                        color=color,
                        marker=marker,
                        mfc="white",
                        ls=":",
                        lw=1.05,
                        ms=4.3,
                        alpha=0.90,
                        label=label + r" ($E_M - E_{\mathrm{ref}}$)",
                    )

            # Inset: Integrated Kondo screening cloud Sigma(x) -> 0 for M=1 vs M=8 (in open upper-right)
            ax_in = inset_axes(ax_a, width="43%", height="38%", loc="upper right", borderpad=1.0)
            ax_in.set_facecolor("white")
            r_m1 = next((r for r in bb_rows if int(r["task.M"]) == 1), None)
            r_m8 = next((r for r in bb_rows if int(r["task.M"]) == 8), None)
            xs = np.arange(16)
            if r_m1 is not None:
                sig1 = run_map[r_m1["run"]].load_arrays()["Sigma_r"]
                ax_in.plot(xs, sig1, color=GRAY, ls="--", lw=1.05, label=r"$M=1$")
            if r_m8 is not None:
                sig8 = run_map[r_m8["run"]].load_arrays()["Sigma_r"]
                ax_in.plot(xs, sig8, color=BLUE, ls="-", lw=1.35, label=r"$M=8$")
            ax_in.axhline(0.0, color=INK, ls=":", lw=0.75)
            ax_in.set_xticks([0, 5, 10, 15])
            ax_in.set_yticks([0.0, 0.5, 1.0])
            ax_in.set_xlabel(r"$x$", fontsize=7, labelpad=1)
            ax_in.set_ylabel(r"$\Sigma(x)$", fontsize=7, labelpad=1)
            ax_in.tick_params(labelsize=6.5)
            ax_in.set_ylim(-0.08, 1.08)
            ax_in.legend(loc="upper right", fontsize=6.5, frameon=False, handlelength=1.2)

        ax_a.set_xscale("log", base=2)
        ax_a.set_yscale("log")
        ax_a.set_xticks([1, 2, 4, 8])
        ax_a.set_xticklabels(["1", "2", "4", "8"])
        ax_a.set_ylim(2.0e-6, 0.35)
        ax_a.set_xlabel(r"Gaussian rank $M$")
        ax_a.set_ylabel(r"Variance $\delta_H^2$ (solid) & $E_M - E_{\mathrm{ref}}$ (dotted)")
        ax_a.set_title(r"(a) SIAM convergence & screening cloud ($L=16,\ U/\Gamma=5$)")
        ax_a.legend(loc="lower left", fontsize=6.9, frameon=False, handlelength=1.6)

        # --- Panel (b): SIAM Impurity Rényi-2 Entanglement Entropy S_imp(l) ---
        ent_palette = {5.0: (BLUE, "o"), 10.0: (TEAL, "s"), 20.0: (RUST, "^")}
        for r in siam_ent_runs:
            if int(r["task.L"]) != 16:
                continue
            ug = float(r["task.u_over_gamma"])
            color, marker = ent_palette.get(ug, (INK, "o"))
            arrs = run_map[r["run"]].load_arrays()
            ls_b = arrs["l_vals"][1:]  # l = 1 .. L-2
            s_imp_u = arrs["S_imp_U"]
            ax_b.plot(
                ls_b,
                s_imp_u,
                color=color,
                marker=marker,
                lw=1.4,
                ms=4.3,
                label=rf"$U/\Gamma = {ug:g}$ ($M={int(r['task.M'])}$)",
            )
        ax_b.axhline(math.log(2.0), color=INK, ls="--", lw=1.0, label=r"$\ln 2$ (Kondo singlet)")
        ax_b.axhline(0.0, color=GRAY, ls=":", lw=0.8)
        ax_b.set_xlim(0.7, 14.3)
        ax_b.set_ylim(-0.06, 0.78)
        ax_b.set_xlabel(r"Bath cut length $l$ (sites)")
        ax_b.set_ylabel(r"Impurity Rényi-2 entropy $S_{\mathrm{imp}}(l)$ (nats)")
        ax_b.set_title(r"(b) SIAM impurity Rényi-2 entropy ($L=16,\ U=t=1$)")
        ax_b.legend(
            loc="upper right",
            bbox_to_anchor=(0.99, 0.87),
            fontsize=7.4,
            frameon=False,
        )

        # --- Panel (c): 2CK Uniform Spin-Spin Correlation K_U(r) Sign Reversal ---
        g_styles = {
            0.25: (BLUE, "o", "-"),
            0.50: (TEAL, "s", "-"),
            0.70: (GOLD, "D", "--"),
            1.00: (RUST, "^", "-"),
            1.50: (PLUM, "v", "-"),
        }
        kondo16 = [r for r in kondo_runs if int(r["task.L"]) == 8]
        for r in kondo16:
            gv = round(float(r["task.g"]), 2)
            color, marker, ls = g_styles.get(gv, (INK, "o", "-"))
            arrs = run_map[r["run"]].load_arrays()
            rv = arrs["r_vals"]
            ku = arrs["K_U"]
            # Focus on bulk distances r >= 3 away from direct impurity bond r=1 (2105.01088 Fig. 6)
            mask = rv >= 3
            tag = r" ($\approx g^*$)" if abs(gv - 0.7) < 1e-6 else ""
            ax_c.plot(
                rv[mask],
                ku[mask],
                color=color,
                marker=marker,
                ls=ls,
                lw=1.45,
                ms=4.8,
                label=rf"$g = {gv:g}${tag}",
            )
        ax_c.axhline(0.0, color=INK, ls=":", lw=0.9)
        ax_c.set_yscale("symlog", linthresh=0.01)
        ax_c.axhspan(-0.01, 0.01, color=GRAY, alpha=0.10, zorder=0)
        ax_c.set_ylim(-0.07, 0.36)
        ax_c.set_xticks([3, 4, 5, 6, 7])
        ax_c.set_xlabel(r"Distance from impurity $r$")
        ax_c.set_ylabel(r"Uniform spin correlation $K_U(r)$")
        ax_c.set_title(r"(c) 2CK sign reversal across $g^* \approx 0.7$ ($2L=16,\ M=12$)")
        ax_c.legend(loc="upper right", fontsize=7.2, ncol=2, columnspacing=0.8, frameon=False)
        ax_c.annotate(
            r"Weak ($g < g^*$): $K_U > 0$",
            xy=(3.05, 0.085),
            fontsize=7.2,
            color=BLUE,
        )
        ax_c.annotate(
            r"Strong ($g > g^*$): $K_U < 0$",
            xy=(3.05, -0.052),
            fontsize=7.2,
            color=PLUM,
        )

        # --- Panel (d): Exact 6-site Fock-ED Verification (SIAM L=6 & 2CK 2L=6) ---
        siam_ed = [r for r in ed_runs if r["task.model"] == "siam"]
        kondo_ed = [r for r in ed_runs if r["task.model"] == "2ck"]
        if siam_ed:
            ax_d.plot(
                [int(r["task.M"]) for r in siam_ed],
                [float(r["abs_err"]) for r in siam_ed],
                color=BLUE,
                marker="o",
                lw=1.5,
                ms=5.0,
                label=r"SIAM ($L=6,\ U=2,\ t'=0.6$)",
            )
        if kondo_ed:
            ax_d.plot(
                [int(r["task.M"]) for r in kondo_ed],
                [float(r["abs_err"]) for r in kondo_ed],
                color=RUST,
                marker="s",
                lw=1.5,
                ms=5.0,
                label=r"2CK ($2L=6,\ t=0.5,\ J=1.0$)",
            )
        ax_d.set_yscale("log")
        ax_d.set_xticks([1, 2, 4, 8, 12, 16])
        ax_d.set_xlabel(r"Gaussian rank $M$")
        ax_d.set_ylabel(r"Ground-state energy error $E_M - E_{\mathrm{ED}}$")
        ax_d.set_title(r"(d) Exact Fock-ED verification ($\dim = 400$)")
        ax_d.legend(loc="upper right", fontsize=7.6, frameon=False)

        ng.plotting.savepdf(fig, out_path)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Suite runner (CLI entrypoint via vargaussx.experiment.run_cli)
# ---------------------------------------------------------------------------


def run_suite(cfg: SuiteConfig) -> None:
    """Execute requested Boutin–Bauer impurity suites, cache runs, export CSVs, and render PDF."""
    runs_root = Path(cfg.runs_dir)
    runs_root.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    with jax.enable_x64():
        if cfg.suite == "quick":
            print("=== [Panel a] SIAM L=16 (U=1, t=1, U/Gamma=5) Convergence & Screening Cloud ===")
            for method in ("boutin_bauer", "greedy_fed_varpro"):
                prev: GaussianSum | None = None
                for M in (1, 2, 4, 8):
                    spec = RunSpec(
                        task=SIAMTask(
                            L=16,
                            U=1.0,
                            t=1.0,
                            u_over_gamma=5.0,
                            M=M,
                            method=method,
                            compute_entropy=False,
                            seed=42,
                        ),
                        max_steps=200,
                        tol=1.0e-9,
                        resources=cfg.resources,
                    )
                    run, prev = _run_siam_task(
                        spec, runs_root=runs_root, force=cfg.force, prev_state=prev
                    )
                    m = run.metrics
                    print(
                        f"  {method:17s} M={M}: E={m['E_total']:.7f}, var={m['var_total']:.2e}, "
                        f"Sigma(L-1)={m['Sigma_end']:.2e} [{run.id}, {m['wall_s']:.2f}s]"
                    )

            print("\n=== [Panel b] SIAM L=16 Impurity Rényi-2 Entanglement Entropy ===")
            for ug in (5.0, 10.0, 20.0):
                spec = RunSpec(
                    task=SIAMTask(
                        L=16,
                        U=1.0,
                        t=1.0,
                        u_over_gamma=ug,
                        M=8,
                        method="boutin_bauer",
                        compute_entropy=True,
                        seed=42,
                    ),
                    max_steps=200,
                    tol=1.0e-9,
                    resources=cfg.resources,
                )
                run, _ = _run_siam_task(spec, runs_root=runs_root, force=cfg.force)
                m = run.metrics
                print(
                    f"  U/Gamma={ug:4.1f} M=8: E={m['E_total']:.7f}, S_imp(l=1)={m['S_imp_l1']:.4f} "
                    f"(ln2={math.log(2):.4f}), Sigma(L-1)={m['Sigma_end']:.2e} [{run.id}, {m['wall_s']:.2f}s]"
                )

            print("\n=== [Panel c] Symmetric 2CK 2L=16 (t=0.5) K_U(r) Sign Reversal ===")
            for g in (0.25, 0.5, 0.7, 1.0, 1.5):
                spec = RunSpec(
                    task=TwoChannelKondoTask(L=8, t=0.5, g=g, M=12, seed=7),
                    max_steps=260,
                    tol=1.0e-8,
                    resources=cfg.resources,
                )
                run = _run_2ck_task(spec, runs_root=runs_root, force=cfg.force)
                m = run.metrics
                print(
                    f"  g={g:4.2f} (J={m['J']:4.2f}) M=12: E={m['E_total']:.6f}, "
                    f"K_U(r=3)={m['K_U_r3']:+.4f}, n0={m['n0_mean']:.6f}, var(n0)={m['var_n0']:.1e} "
                    f"[{run.id}, {m['wall_s']:.2f}s]"
                )

            print("\n=== [Panel d] Exact 6-Site Fock-ED Verification (SIAM L=6 & 2CK 2L=6) ===")
            for model, m_list in [("siam", (1, 2, 4, 8, 12)), ("2ck", (2, 4, 8, 12, 16))]:
                prev_ed: GaussianSum | None = None
                for M in m_list:
                    spec = RunSpec(
                        task=EDVerificationTask(model=model, M=M, seed=17 if model == "siam" else 7),
                        max_steps=450 if model == "2ck" else 260,
                        tol=1.0e-10,
                        resources=cfg.resources,
                    )
                    run, prev_ed = _run_ed_verification_task(
                        spec, runs_root=runs_root, force=cfg.force, prev_state=prev_ed
                    )
                    m = run.metrics
                    print(
                        f"  {model:4s} M={M:2d}: E={m['E_total']:.8f} (ED={m['E_ed']:.8f}), "
                        f"err={m['abs_err']:.2e}, max|dC|={m['max_C_err']:.2e} "
                        f"[{run.id}, {m['wall_s']:.2f}s]"
                    )

        elif cfg.suite == "hpc":
            print("=== [HPC] Large-Bath SIAM (L=60, 100) & 2CK (2L=60, 100) ===")
            for L in (60, 100):
                for ug in (5.0, 10.0):
                    for M in (1, 4, 8, 16):
                        spec = RunSpec(
                            task=SIAMTask(
                                L=L,
                                U=1.0,
                                t=1.0,
                                u_over_gamma=ug,
                                M=M,
                                method="boutin_bauer",
                                compute_entropy=(M == 16),
                                seed=42,
                            ),
                            max_steps=300,
                            tol=1.0e-8,
                            resources=cfg.resources,
                        )
                        run, _ = _run_siam_task(spec, runs_root=runs_root, force=cfg.force)
                        m = run.metrics
                        print(
                            f"  SIAM L={L:3d} U/G={ug:4.1f} M={M:2d}: E={m['E_total']:.7f}, "
                            f"var={m['var_total']:.2e}, Sigma={m['Sigma_end']:.2e} [{run.id}, {m['wall_s']:.1f}s]"
                        )
            for L in (30, 50):
                for g in (0.25, 0.5, 0.7, 1.0, 1.5):
                    spec = RunSpec(
                        task=TwoChannelKondoTask(L=L, t=0.5, g=g, M=24, seed=7),
                        max_steps=350,
                        tol=1.0e-8,
                        resources=cfg.resources,
                    )
                    run = _run_2ck_task(spec, runs_root=runs_root, force=cfg.force)
                    m = run.metrics
                    print(
                        f"  2CK 2L={2 * L:3d} g={g:4.2f} M=24: E={m['E_total']:.6f}, "
                        f"K_U(r=3)={m['K_U_r3']:+.4f} [{run.id}, {m['wall_s']:.1f}s]"
                    )
        elif cfg.suite != "plot":
            raise ValueError(f"Unsupported suite {cfg.suite!r}; expected 'quick', 'hpc', or 'plot'.")

    siam_conv, siam_ent_runs, kondo_runs, ed_runs = export_summary_csvs(runs_root)
    if cfg.plot or cfg.suite == "plot":
        fig_path = BENCH_DIR / "fig1_boutin_bauer_impurity.pdf"
        render_figure(siam_conv, siam_ent_runs, kondo_runs, ed_runs, runs_root, fig_path)
        print(f"\nRendered figure -> {fig_path}")
    print(f"Total elapsed: {time.perf_counter() - t_start:.1f}s")


def main() -> None:
    run_cli(SuiteConfig, run_suite, prog="run_boutin_bauer.py")


if __name__ == "__main__":
    main()
