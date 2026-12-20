r"""Equilibrium fermionic Gaussian states beyond mean-field for the 2D $t\text{--}V$ model (`arXiv:2611.19313`).

Implements the microcanonical and canonical non-Gaussian variational methods of
Cruz, Cirac & Wild ([`arXiv:2611.19313`](https://arxiv.org/abs/2611.19313)) for
spinless fermions on a periodic 2D square lattice:

$$
H = J \sum_{\langle i, j \rangle} \left(a_i^\dagger a_j + a_j^\dagger a_i\right)
  + V \sum_{\langle i, j \rangle} \left(n_i - \tfrac{1}{2}\right)\left(n_j - \tfrac{1}{2}\right),
$$

including:

1. **Minimum variance at fixed energy:** minimization of $\operatorname{Var}_H(P)$ over the
   Slater Grassmannian ($P^2 = P$, $\operatorname{Tr} P = N/2$) with $E(P) = E(P_0)$, by L-BFGS
   in charts of the energy shell.
2. **Real-time TDVP Krylov Gaussian subspace** $V_\Psi = \operatorname{span}\{|\Psi_G(k\Delta t)\rangle\}$
   with greedy orthogonal filtering ($\|(I - \Pi_\Psi)|\Psi_G^k\rangle\|^2 > \eta_{\mathrm{tol}}$)
   and exact variance-minimizing superposition $|\mu_\Psi\rangle$ from
   $K_\Psi \mathbf{c} = \lambda S \mathbf{c}$ using Layer-2 `hamiltonian_squared_matrix`.
3. **Thermal Gaussian mean-field** $P = (I + e^{\beta h(P)})^{-1}$ and exact
   Levitov–Lesovik cumulants $(\kappa_1, \kappa_2, \kappa_3, \kappa_4)$ for the
   staggered density order parameter $M_2 = \langle m^2\rangle$ and Binder cumulant
   $U_4 = 1 - \langle m^4\rangle / (3 M_2^2)$.
4. **Canonical Gaussian sampling** (`iGasampling` via vectorized imaginary-time TDVP
   with exact log-norm $\ln\|\Psi_G(\beta/2)\|^2 = -2\int_0^{\beta/2} E(\tau)\,\mathrm{d}\tau$,
   and `rGasampling` via Krylov-subspace Boltzmann weighting).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from .. import dynamics, solvers
from .._compat import replace
from ..driver.mcmc import metropolis_scan
from ..gaussian import fermions, transition
from ..gaussian.fermion_overlap import slater_overlap
from ..geometry.manifolds import GrassmannManifold, polar_retract, project_grassmann
from ..lattice import PeriodicLattice, dispersion_cubic
from ..minimizers import ManifoldProblem, SolveResult, minimize
from ..operator.contraction import hamiltonian_squared_matrix
from ..operator.terms import OperatorSum, fermion_density_density_word, fermion_quadratic_word
from ..vqs.gaussian_sum import GaussianSum, SlaterKet


# ---------------------------------------------------------------------------
# Lattice specification
# ---------------------------------------------------------------------------


@lru_cache(maxsize=32)
def _lattice(Lx: int, Ly: int) -> PeriodicLattice:
    """Row-major periodic square lattice (site index `x * Ly + y`)."""
    with jax.enable_x64():
        return PeriodicLattice.hypercube((Lx, Ly))


@dataclass(frozen=True)
class TVLatticeSpec:
    r"""Periodic 2D square-lattice spinless $t\text{--}V$ model specification."""

    Lx: int
    Ly: int
    J: float = 1.0
    V: float = 1.0

    @property
    def n_sites(self) -> int:
        return self.Lx * self.Ly

    @property
    def n_occ(self) -> int:
        return self.n_sites // 2

    @property
    def lattice(self) -> PeriodicLattice:
        """Periodic lattice with site index `x * Ly + y`."""
        return _lattice(self.Lx, self.Ly)

    @property
    def adjacency(self) -> Array:
        """`(N, N)` adjacency matrix; a length-two axis has one bond per pair of sites."""
        return self.lattice.adjacency_matrix(double_bonds=False)

    def as_operator_sum(self) -> OperatorSum:
        r"""Build Layer-2 `OperatorSum` for exact `hamiltonian_squared_matrix` contractions."""
        A = self.adjacency
        t_mat = float(self.J) * A
        # fermion_density_density_word represents (1/2) sum_{ij} V_{ij} (n_i + o_i)(n_j + o_j)
        V_mat = float(self.V) * A
        offset = jnp.full((self.n_sites,), -0.5, dtype=jnp.float64)
        return fermion_quadratic_word(t_mat) + fermion_density_density_word(V_mat, offset=offset)


# ---------------------------------------------------------------------------
# Exact O(N^2) pure-Slater & thermal-Gaussian energy, variance, and cumulants
# ---------------------------------------------------------------------------


def tv_energy_and_mf(
    P: Array,
    adj: Array,
    *,
    J: float | Array = 1.0,
    V: float | Array = 1.0,
) -> tuple[Array, Array]:
    r"""Return exact energy $E(P)$ and Hartree–Fock Hamiltonian $h(P)$ for 1-RDM $P_{ij} = \langle a_j^\dagger a_i \rangle$."""
    q = jnp.real(jnp.diag(P)) - 0.5
    e_hop = J * jnp.real(jnp.sum(adj * P.T))
    e_hartree = 0.5 * V * jnp.dot(q, adj @ q)
    e_fock = -0.5 * V * jnp.sum(adj * (P.real**2 + P.imag**2))
    E = e_hop + e_hartree + e_fock

    hartree_diag = V * (adj @ q)
    h = J * adj - V * (adj * P) + jnp.diag(hartree_diag)
    h = 0.5 * (h + h.conj().T)
    return E, h


def tv_variance_pure(
    P: Array,
    adj: Array,
    edges: Array,
    *,
    J: float | Array = 1.0,
    V: float | Array = 1.0,
) -> Array:
    r"""Exact energy variance $\operatorname{Var}_H(P)$ for a pure Slater 1-RDM ($P^2 = P$) in $O(|E|^2) = O(N^2)$."""
    N = P.shape[0]
    Q = jnp.eye(N, dtype=P.dtype) - P
    _, h = tv_energy_and_mf(P, adj, J=J, V=V)

    # 1p-1h connected contribution: ||Q h P||_F^2
    qhp = Q @ h @ P
    var_1 = jnp.real(jnp.sum(qhp * qhp.conj()))

    # 2p-2h connected contribution summed over all pairs of undirected edges e=(i,j), e'=(k,l)
    # Using P_{ab} = <a_b^dag a_a>, <a_i^dag a_k> = P_{ki} and <a_i a_k^dag> = Q_{ik}.
    ei = edges[:, 0]
    ej = edges[:, 1]
    # det([[P_{ki}, P_{li}], [P_{kj}, P_{lj}]]) with shape (n_edges, n_edges)
    P_ki = P[ei[None, :], ei[:, None]]
    P_li = P[ej[None, :], ei[:, None]]
    P_kj = P[ei[None, :], ej[:, None]]
    P_lj = P[ej[None, :], ej[:, None]]
    det_P = P_ki * P_lj - P_li * P_kj

    Q_ik = Q[ei[:, None], ei[None, :]]
    Q_il = Q[ei[:, None], ej[None, :]]
    Q_jk = Q[ej[:, None], ei[None, :]]
    Q_jl = Q[ej[:, None], ej[None, :]]
    det_Q = Q_ik * Q_jl - Q_il * Q_jk

    var_2 = (V**2) * jnp.real(jnp.sum(det_P * det_Q))
    return var_1 + var_2


def tv_staggered_moments(P: Array, eta: Array) -> tuple[Array, Array]:
    r"""Exact Wick moments $(M_2, \langle m^4 \rangle)$ of $m = \frac{1}{N}\sum_i \eta_i n_i$ via Levitov–Lesovik cumulants.

    Works identically for both pure Slater determinants ($P^2 = P$) and thermal
    Gaussian states ($0 \preceq P \preceq I$).
    """
    N = P.shape[0]
    # M(lambda) = I + (cosh lambda - 1) P + sinh(lambda) P D with D = diag(eta), D^2 = I.
    A1 = P * eta[None, :]  # P D
    A2 = P
    A1_sq = A1 @ A1
    k1 = jnp.real(jnp.trace(A1))
    k2 = jnp.real(jnp.trace(A2) - jnp.trace(A1_sq))
    A2_A1 = A2 @ A1
    k3 = jnp.real(k1 - 3.0 * jnp.trace(A2_A1) + 2.0 * jnp.sum(A1_sq * A1.T))
    k4 = jnp.real(
        jnp.trace(A2)
        - 4.0 * jnp.trace(A1_sq)
        - 3.0 * jnp.sum(A2 * A2.T)
        + 12.0 * jnp.sum(A2 * A1_sq.T)
        - 6.0 * jnp.sum(A1_sq * A1_sq.T)
    )
    x2 = k1**2 + k2
    x4 = k4 + 4.0 * k3 * k1 + 3.0 * k2**2 + 6.0 * k2 * k1**2 + k1**4
    inv_n2 = 1.0 / float(N * N)
    return x2 * inv_n2, x4 * (inv_n2 * inv_n2)


def tv_subsystem_entropy(P: Array, sub_sites: Array) -> Array:
    r"""Exact von Neumann entanglement entropy $S(\rho_A)$ of a fermionic Gaussian state on `sub_sites`."""
    return fermions.entropy(fermions.normal_covariance(P[jnp.ix_(sub_sites, sub_sites)]))


# ---------------------------------------------------------------------------
# 1. Minimum variance at fixed energy (Sec. III.A / App. A)
# ---------------------------------------------------------------------------


def _fixed_energy_problem(E0: Array, adj: Array, edges: Array, J: Array, V: Array) -> ManifoldProblem:
    r"""Variance over Slater frames $U$ with $E(UU^\dagger) = E_0$, in charts that stay on this energy shell."""
    manifold = GrassmannManifold()

    def energy_gradient(U: Array) -> Array:
        """Half of the Riemannian gradient of the energy."""
        return project_grassmann(U, tv_energy_and_mf(U @ U.conj().T, adj, J=J, V=V)[1] @ U)

    def excess(step: Array, U: Array, xi: Array) -> Array:
        X = manifold.retract_step(U, xi, step)
        return tv_energy_and_mf(X @ X.conj().T, adj, J=J, V=V)[0] - E0

    def chart(U: Array):
        def point(K: Array) -> Array:
            X = manifold.retract_step(U, manifold.project_tangent(U, K), 1.0)
            # Return to the energy shell along the energy gradient.
            xi = energy_gradient(X)
            step, _, error = solvers.newton(excess, jnp.zeros_like(E0), X, xi, atol=1e-10, max_steps=20)
            # Without a root the objective is not finite and the line search takes a shorter step.
            step = jnp.where(error <= 1e-10, step, jnp.nan)
            return manifold.retract_step(X, xi, step)

        return point

    def residual(U: Array, grad: Array) -> Array:
        g = manifold.riemannian_grad(U, grad)
        xi = energy_gradient(U)
        norm2 = jnp.sum(xi.real**2 + xi.imag**2)
        along = jnp.real(jnp.vdot(xi, g)) / jnp.where(norm2 > 1e-24, norm2, 1.0)
        # The norm of the generator B in the flow dP/dt = [B, P] of the paper.
        return jnp.linalg.norm(g - along * xi) / math.sqrt(2.0)

    def variance(U: Array) -> Array:
        return tv_variance_pure(U @ U.conj().T, adj, edges, J=J, V=V)

    return ManifoldProblem(variance, chart, residual)


@partial(jax.jit, static_argnames="max_steps")
def _minimize_variance(U0, adj, edges, J, V, grad_tol, max_steps) -> SolveResult:
    E0, _ = tv_energy_and_mf(U0 @ U0.conj().T, adj, J=J, V=V)
    problem = _fixed_energy_problem(E0, adj, edges, J, V)
    result = minimize(problem, U0, tol=grad_tol, max_steps=max_steps)
    P = result.value @ result.value.conj().T
    return replace(result, value=P, aux={**result.aux, "energy": tv_energy_and_mf(P, adj, J=J, V=V)[0]})


def minimize_variance(
    P0: Array,
    spec: TVLatticeSpec,
    *,
    max_steps: int = 2000,
    grad_tol: float = 1e-6,
) -> SolveResult:
    r"""Minimize $\operatorname{Var}_H(P)$ over Slater determinants with the mean energy of the projector $P_0$.

    Uses `minimizers.minimize` (L-BFGS) in charts of the Grassmannian that return to the energy
    shell $E(P) = E(P_0)$. The variance has many local minima: compare several `P0`.

    Returns a `SolveResult` with the projector as `value`, the variance as `objective` and
    the mean energy as `aux["energy"]`. It has converged when `residual`, the norm of the
    gradient at fixed energy, is at most `grad_tol`.
    """
    U0 = orbitals_from_1rdm(jnp.asarray(P0, dtype=jnp.complex128), spec.n_occ)
    edges = jnp.asarray(spec.lattice.edges(), dtype=jnp.int32)
    return _minimize_variance(U0, spec.adjacency, edges, spec.J, spec.V, grad_tol, max_steps)


# ---------------------------------------------------------------------------
# 2. Real-time & Imaginary-time TDVP for Slater states
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _build_rt_tdvp_jit(Lx: int, Ly: int, n_steps: int, sub_steps: int):
    @jax.jit
    def _run(U_start: Array, adj: Array, dt: Array, J: Array, V: Array) -> Array:
        def _rhs(U: Array) -> Array:
            P = U @ U.conj().T
            _, hm = tv_energy_and_mf(P, adj, J=J, V=V)
            return -1j * (hm @ U)

        def _step(U: Array, h: Array) -> Array:
            return polar_retract(dynamics.rk4_step(_rhs, U, h))

        dts = jnp.full((n_steps, sub_steps), dt / sub_steps)
        return dynamics.record_steps(_step, U_start, dts, lambda U: U)[1]

    return _run


def tdvp_real_time_orbitals(
    U0: Array,
    spec: TVLatticeSpec,
    *,
    dt: float,
    n_steps: int,
    sub_steps: int = 4,
) -> Array:
    r"""Evolve orthonormal Slater orbitals $U(t) \in \mathbb{C}^{N \times N_e}$ under real-time TDVP $\dot{U} = -i h(U U^\dagger) U$.

    Uses 4th-order RK4 with polar re-orthonormalization preserving $U^\dagger U = I$
    and mean energy $E(t) = E(0)$. Compiled kernels are cached per `(Lx, Ly, n_steps, sub_steps)`.
    """
    adj = spec.adjacency
    U_init = jnp.asarray(U0, dtype=jnp.complex128)
    fn = _build_rt_tdvp_jit(spec.Lx, spec.Ly, int(n_steps), int(sub_steps))
    return fn(
        U_init,
        adj,
        jnp.asarray(dt, dtype=jnp.float64),
        jnp.asarray(spec.J, dtype=jnp.float64),
        jnp.asarray(spec.V, dtype=jnp.float64),
    )


def tdvp_imag_time_1rdm(
    P0: Array,
    adj: Array,
    *,
    tau_final: float | Array,
    n_steps: int,
    J: float | Array = 1.0,
    V: float | Array = 1.0,
) -> tuple[Array, Array]:
    r"""Evolve pure Slater 1-RDM under imaginary-time TDVP $\dot{P} = -\{(I - P), h(P) P\}$ and accumulate exact log-norm.

    Returns final 1-RDM `P(tau_final)` and exact TDVP log-squared-norm
    $\ln\|\Psi_G(\tau_{\mathrm{final}})\|^2 = -2 \int_0^{\tau_{\mathrm{final}}} E(P(\tau))\,\mathrm{d}\tau$
    integrated via RK4. This is a fixed-time evolution: the log-norm depends on
    `tau_final`, so no residual stops it early.
    """
    dt = tau_final / float(int(n_steps))

    def _deriv(state: tuple[Array, Array]) -> tuple[Array, Array]:
        P, _ = state
        E, h = tv_energy_and_mf(P, adj, J=J, V=V)
        hP = h @ P
        Ph = P @ h
        dP = -(hP + Ph) + 2.0 * (P @ hP)
        dP = 0.5 * (dP + dP.conj().T)
        return dP, -2.0 * E

    def _step(carry: tuple[Array, Array], _) -> tuple[Array, Array]:
        P_new, log_w_new = dynamics.rk4_step(_deriv, carry, dt)
        P_new = 0.5 * (P_new + P_new.conj().T)
        # McWeeny purification P <- 3 P^2 - 2 P^3 keeps P^2 = P to machine precision
        P2 = P_new @ P_new
        P_new = 3.0 * P2 - 2.0 * (P2 @ P_new)
        return P_new, log_w_new

    start = (P0, jnp.asarray(0.0, dtype=jnp.float64))
    n_steps = int(n_steps)
    xs = dynamics.strided(n_steps, max(n_steps, 1))[0]
    return dynamics.record_steps(_step, start, xs, lambda _: None)[0]


def orbitals_from_1rdm(P: Array, n_occ: int) -> Array:
    r"""Extract orthonormal occupied Slater orbitals $U \in \mathbb{C}^{N \times N_e}$ from pure 1-RDM $P$."""
    evals, evecs = jnp.linalg.eigh(0.5 * (P + P.conj().T))
    return evecs[:, -n_occ:]


def random_half_filled_slater(n_sites: int, *, seed: int = 0) -> Array:
    r"""Draw a Haar-random half-filled Slater orbital matrix $U \in \mathbb{C}^{N \times N/2}$."""
    rng = np.random.default_rng(seed)
    n_occ = n_sites // 2
    Z = rng.normal(size=(n_sites, n_occ)) + 1j * rng.normal(size=(n_sites, n_occ))
    Q, _ = np.linalg.qr(Z)
    return jnp.asarray(Q, dtype=jnp.complex128)


# ---------------------------------------------------------------------------
# 3. Krylov Gaussian subspace |mu_Psi> (Sec. III.B / App. B)
# ---------------------------------------------------------------------------


def select_krylov_orbitals(
    U_traj: Array,
    *,
    eta_tol: float = 1e-3,
    max_dim: int | None = None,
) -> tuple[Array, np.ndarray]:
    r"""Greedily retain linearly independent Slater snapshots with $\|(I - \Pi_\Psi)|\Psi_G^k\rangle\|^2 > \eta_{\mathrm{tol}}$.

    Returns selected orbital stack of shape `(K, N, N_e)` and original snapshot indices.
    """
    U_np = np.asarray(U_traj, dtype=np.complex128)
    n_snap = U_np.shape[0]
    selected: list[int] = [0]
    S_sel = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    L_sel = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    use_eigh = False
    ev_keep = np.array([1.0], dtype=np.float64)
    vec_keep = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    eig_floor = max(1e-13, 1e-3 * float(eta_tol))

    for k in range(1, n_snap):
        if max_dim is not None and len(selected) >= max_dim:
            break
        Uk = U_np[k]
        U_prev = U_np[selected]  # (m, N, Ne)
        ov_mats = np.einsum("mni,nj->mij", U_prev.conj(), Uk)
        s_vec = np.linalg.det(ov_mats)  # (m,)
        if not use_eigh:
            y = np.linalg.solve(L_sel, s_vec)
            resid = float(1.0 - np.real(np.vdot(y, y)))
        else:
            proj = vec_keep.conj().T @ s_vec
            resid = float(1.0 - np.sum((np.abs(proj) ** 2) / ev_keep))

        if resid > eta_tol:
            selected.append(k)
            m = len(selected)
            S_new = np.zeros((m, m), dtype=np.complex128)
            S_new[:-1, :-1] = S_sel
            S_new[:-1, -1] = s_vec
            S_new[-1, :-1] = s_vec.conj()
            S_new[-1, -1] = 1.0
            S_sel = S_new
            if not use_eigh and resid >= 1e-6:
                L_new = np.zeros((m, m), dtype=np.complex128)
                L_new[:-1, :-1] = L_sel
                L_new[-1, :-1] = y.conj()
                L_new[-1, -1] = math.sqrt(resid)
                L_sel = L_new
            else:
                use_eigh = True
                ev, vec = np.linalg.eigh(0.5 * (S_sel + S_sel.conj().T))
                mask = ev > eig_floor * max(float(ev[-1]), 1.0)
                ev_keep = ev[mask]
                vec_keep = vec[:, mask]

    idx = np.asarray(selected, dtype=np.int32)
    return jnp.asarray(U_np[idx], dtype=jnp.complex128), idx


@jax.jit
def _slater_gram_matrix_jit(U_stack: Array) -> Array:
    r"""Compute exact Slater overlap Gram matrix $S_{ab} = \det(U_a^\dagger U_b)$ in blocks of rows.

    Blocks of 16 rows bound the intermediate overlap matrices to $16 K N_e^2$ entries, so trajectories of
    thousands of snapshots fit in memory.
    """
    return jax.lax.map(lambda U_a: slater_overlap(U_a, U_stack), U_stack, batch_size=16)


def krylov_subspace_dimension(
    U_traj: Array,
    snap_indices: list[int] | np.ndarray,
    *,
    tol: float = 1e-10,
) -> np.ndarray:
    r"""Compute exact linear-independence rank $\dim V_\Psi(t_{\max})$ at each prefix snapshot index."""
    snaps = [min(int(k), int(U_traj.shape[0]) - 1) for k in snap_indices]
    k_max = max(snaps)
    S_full = np.asarray(_slater_gram_matrix_jit(jnp.asarray(U_traj[: k_max + 1], dtype=jnp.complex128)))
    S_full = 0.5 * (S_full + S_full.conj().T)
    dims = np.zeros(len(snaps), dtype=np.int32)
    for i, k in enumerate(snaps):
        ev = np.linalg.eigvalsh(S_full[: k + 1, : k + 1])
        dims[i] = int(np.sum(ev > tol * max(float(ev[-1]), 1.0)))
    return dims


def build_krylov_gram_matrices(
    U_basis: Array,
    spec: TVLatticeSpec,
    *,
    chunk_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Build exact Hermitian `(S, H, H2)` Gram matrices on a `SlaterKet` Krylov basis `U_basis`."""
    K = int(U_basis.shape[0])
    op = spec.as_operator_sum()
    gsum = GaussianSum(branches=SlaterKet(orbitals=U_basis), coeffs=jnp.ones((K,), dtype=jnp.complex128))
    S_mat, H_mat, H2_mat = hamiltonian_squared_matrix(op, gsum, chunk_size=chunk_size)
    S_np = np.asarray(0.5 * (S_mat + S_mat.conj().T), dtype=np.complex128)
    H_np = np.asarray(0.5 * (H_mat + H_mat.conj().T), dtype=np.complex128)
    H2_np = np.asarray(0.5 * (H2_mat + H2_mat.conj().T), dtype=np.complex128)
    return S_np, H_np, H2_np


def solve_krylov_from_matrices(
    S_np: np.ndarray,
    H_np: np.ndarray,
    H2_np: np.ndarray,
    *,
    E_target: float | None = None,
    s_eig_cut: float = 1e-10,
) -> dict[str, Any]:
    r"""Solve $K_\Psi \mathbf{c} = \lambda S \mathbf{c}$ for $|\mu_\Psi\rangle$ from precomputed `(S, H, H2)`."""
    if E_target is None:
        E_target = float(np.real(H_np[0, 0] / S_np[0, 0]))

    K_np = H2_np - 2.0 * E_target * H_np + (E_target**2) * S_np
    K_np = 0.5 * (K_np + K_np.conj().T)

    # Canonical Löwdin orthogonalization of S_np
    s_vals, s_vecs = np.linalg.eigh(S_np)
    keep = s_vals > s_eig_cut * max(float(s_vals[-1]), 1.0)
    X = s_vecs[:, keep] / np.sqrt(s_vals[keep])[None, :]
    K_orth = X.conj().T @ K_np @ X
    K_orth = 0.5 * (K_orth + K_orth.conj().T)
    k_vals, k_vecs = np.linalg.eigh(K_orth)
    c = X @ k_vecs[:, 0]
    norm = math.sqrt(max(float(np.real(np.vdot(c, S_np @ c))), 1e-30))
    c = c / norm

    E_mu = float(np.real(np.vdot(c, H_np @ c)))
    E2_mu = float(np.real(np.vdot(c, H2_np @ c)))
    var_mu = max(0.0, E2_mu - E_mu**2)
    return {
        "coeffs": jnp.asarray(c, dtype=jnp.complex128),
        "S": S_np,
        "H": H_np,
        "H2": H2_np,
        "E_target": E_target,
        "E": E_mu,
        "variance": var_mu,
        "lambda_min": float(np.real(k_vals[0])),
        "eff_dim": int(np.sum(keep)),
    }


def solve_krylov_min_variance(
    U_basis: Array,
    spec: TVLatticeSpec,
    *,
    E_target: float | None = None,
    s_eig_cut: float = 1e-10,
    chunk_size: int | None = None,
) -> dict[str, Any]:
    r"""Build exact $(S, H, H^2)$ on `U_basis` and solve $K_\Psi \mathbf{c} = \lambda S \mathbf{c}$ for $|\mu_\Psi\rangle$.

    Uses Layer-2 `hamiltonian_squared_matrix` (division-free even at exact
    orthogonality $S_{ab} = 0$) and canonical Löwdin orthogonalization with
    eigenvalue cutoff `s_eig_cut`.
    """
    S_np, H_np, H2_np = build_krylov_gram_matrices(U_basis, spec, chunk_size=chunk_size)
    return solve_krylov_from_matrices(S_np, H_np, H2_np, E_target=E_target, s_eig_cut=s_eig_cut)


@jax.jit
def _krylov_m2_matrix_jit(U_basis: Array, eta_arr: Array) -> Array:
    N = U_basis.shape[1]
    h_1 = jnp.eye(N, dtype=jnp.float64)
    V_2 = 2.0 * (jnp.outer(eta_arr, eta_arr) - h_1)

    def _pair_m2(Ua: Array, Ub: Array) -> Array:
        tr = transition.slater_transition(Ua, Ub)
        return transition.slater_1body(tr, h_1) + transition.slater_2body_density(tr, V_2)

    return jax.vmap(lambda Ua: jax.vmap(lambda Ub: _pair_m2(Ua, Ub))(U_basis))(U_basis)


def krylov_m2_matrix(U_basis: Array, eta: Array) -> np.ndarray:
    r"""Build the exact staggered-order matrix $M_{ab} = \langle U_a | (\sum_i \eta_i n_i)^2 | U_b \rangle$."""
    M_mat = _krylov_m2_matrix_jit(
        jnp.asarray(U_basis, dtype=jnp.complex128), jnp.asarray(eta, dtype=jnp.float64)
    )
    return np.asarray(M_mat, dtype=np.complex128)


def krylov_m2_expectation(U_basis: Array, coeffs: Array, eta: Array) -> float:
    r"""Exact staggered density order parameter $M_2 = \frac{1}{N^2}\langle (\sum_i \eta_i n_i)^2 \rangle$ on a `SlaterKet` superposition."""
    N = int(U_basis.shape[1])
    M_mat = krylov_m2_matrix(U_basis, eta)
    c_np = np.asarray(coeffs, dtype=np.complex128)
    val = float(np.real(np.vdot(c_np, M_mat @ c_np))) / float(N * N)
    return val


# ---------------------------------------------------------------------------
# 4. Thermal Gaussian Mean-Field & Canonical iGasampling / rGasampling (Sec. IV)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=32)
def _build_thermal_mf_jit(Lx: int, Ly: int, max_iter: int, tol: float, mixing: float):
    @jax.jit
    def _solve(P_init: Array, adj: Array, eta: Array, beta: Array, J: Array, V: Array):
        def _gibbs(P: Array) -> Array:
            _, h = tv_energy_and_mf(P, adj, J=J, V=V)
            evals, evecs = jnp.linalg.eigh(h)
            occ = jax.nn.sigmoid(-beta * evals)
            P_new = (evecs * occ[None, :]) @ evecs.T
            return 0.5 * (P_new + P_new.T)

        # `max_iter` counts evaluations of the map, the first one included.
        sol = solvers.fixed_point(
            _gibbs, P_init, mixing=mixing, tol=tol, max_steps=max_iter - 1
        )
        E_fin, _ = tv_energy_and_mf(sol.value, adj, J=J, V=V)
        M2, m4 = tv_staggered_moments(sol.value, eta)
        return sol.value, E_fin, M2, m4, sol.residual, sol.steps + 1

    return _solve


@lru_cache(maxsize=32)
def _build_thermal_bloch_jit(Lx: int, Ly: int, max_iter: int, tol: float, mixing: float):
    @jax.jit
    def _solve(seed_order: Array, beta: Array, J: Array, V: Array):
        eps = dispersion_cubic((Lx, Ly), J=-1.0).reshape(Lx, Ly)

        def _bloch(x: Array) -> tuple[Array, Array, Array]:
            delta = 4.0 * V * x[0]
            t_eff = J - V * x[1]
            Ek = jnp.sqrt(delta**2 + (t_eff * eps) ** 2)
            ok = Ek > 1e-15
            th = jnp.where(ok, jnp.tanh(0.5 * beta * Ek) / jnp.where(ok, Ek, 1.0), 0.5 * beta)
            return delta, t_eff, th

        def _update(x: Array) -> Array:
            delta, t_eff, th = _bloch(x)
            return jnp.stack([jnp.mean(0.5 * delta * th), -jnp.mean(0.125 * t_eff * (eps**2) * th)])

        x0 = jnp.stack([seed_order, jnp.zeros_like(seed_order)])
        sol = solvers.fixed_point(_update, x0, mixing=mixing, tol=tol, max_steps=max_iter - 1)
        delta, t_eff, th = _bloch(sol.value)
        return 0.5 - 0.5 * (t_eff * eps) * th, 0.5 * delta * th, sol.residual, sol.steps + 1

    return _solve


def thermal_mf_tv(
    spec: TVLatticeSpec,
    beta: float,
    *,
    max_iter: int = 2000,
    tol: float = 1e-12,
    mixing: float = 0.5,
    seed_order: float = 0.25,
) -> dict[str, Any]:
    r"""Solve thermal Gaussian mean-field self-consistency $P = (I + e^{\beta h(P)})^{-1}$ at half-filling.

    Exploits exact $2\times 2$ bipartite Bloch block-diagonalization on even
    periodic $L_x \times L_y$ lattices ($L_x, L_y \ge 4$) for $O(N \log N)$
    convergence to machine precision, reconstructing the full $N \times N$
    1-RDM via 2D IFFT to evaluate exact `E`, `M2`, 4th moment `m4`, and Binder
    cumulant `U4`. Falls back to real-space self-consistency for odd/tiny grids.
    """
    adj = spec.adjacency
    eta = jnp.asarray(spec.lattice.sublattice_signs(), dtype=jnp.float64)
    Lx, Ly = int(spec.Lx), int(spec.Ly)
    J_f, V_f, beta_f = float(spec.J), float(spec.V), float(beta)

    if Lx >= 4 and Ly >= 4 and (Lx % 2 == 0) and (Ly % 2 == 0):
        fn_k = _build_thermal_bloch_jit(Lx, Ly, int(max_iter), float(tol), float(mixing))
        n_k, d_k, diff_k, it_k = fn_k(
            jnp.asarray(seed_order, dtype=jnp.float64),
            jnp.asarray(beta_f, dtype=jnp.float64),
            jnp.asarray(J_f, dtype=jnp.float64),
            jnp.asarray(V_f, dtype=jnp.float64),
        )
        g0 = np.real(np.fft.ifft2(np.asarray(n_k)))
        gQ = np.real(np.fft.ifft2(np.asarray(d_k)))
        xs = np.repeat(np.arange(Lx), Ly)
        ys = np.tile(np.arange(Ly), Lx)
        dx = (xs[:, None] - xs[None, :]) % Lx
        dy = (ys[:, None] - ys[None, :]) % Ly
        eta_np = np.asarray(eta)
        P_fin = jnp.asarray(g0[dx, dy] + eta_np[:, None] * gQ[dx, dy], dtype=jnp.float64)
        E_fin, _ = tv_energy_and_mf(P_fin, adj, J=J_f, V=V_f)
        M2, m4 = tv_staggered_moments(P_fin, eta)
        M2_f, m4_f = float(M2), float(m4)
        U4 = 1.0 - m4_f / max(3.0 * M2_f * M2_f, 1e-30)
        return {
            "P": P_fin,
            "E": float(E_fin),
            "M2": M2_f,
            "m4": m4_f,
            "U4": float(U4),
            "residual": float(diff_k),
            "n_iter": int(it_k),
        }

    P = jnp.diag(0.5 + seed_order * eta).astype(jnp.float64)
    fn = _build_thermal_mf_jit(Lx, Ly, int(max_iter), float(tol), float(mixing))
    P_fin, E_fin, M2, m4, diff_fin, it_fin = fn(
        P,
        adj,
        eta,
        jnp.asarray(beta_f, dtype=jnp.float64),
        jnp.asarray(J_f, dtype=jnp.float64),
        jnp.asarray(V_f, dtype=jnp.float64),
    )
    M2_f, m4_f = float(M2), float(m4)
    U4 = 1.0 - m4_f / max(3.0 * M2_f * M2_f, 1e-30)
    return {
        "P": P_fin,
        "E": float(E_fin),
        "M2": M2_f,
        "m4": m4_f,
        "U4": float(U4),
        "residual": float(diff_fin),
        "n_iter": int(it_fin),
    }


# Steps per compiled Metropolis call: a long scan holds memory in proportion to its length on Linux CPU (~0.6 MB per
# step at L = 6), so `igasampling_tv` runs the chains in calls of this many steps and carries the configurations.
_IGASAMPLING_CHUNK = 200


@lru_cache(maxsize=32)
def _build_igasampling_jit(Lx: int, Ly: int, n_chains: int, n_steps: int, n_it: int):
    @jax.jit
    def _run_mcmc(occ0: Array, master_key: Array, adj: Array, eta: Array, tau: Array, J: Array, V: Array):
        def _eval_one_fock(occ: Array) -> tuple[Array, Array, Array]:
            P0 = jnp.diag(occ.astype(jnp.float64))
            P_fin, log_w = tdvp_imag_time_1rdm(P0, adj, tau_final=tau, n_steps=n_it, J=J, V=V)
            M2, m4 = tv_staggered_moments(P_fin, eta)
            return log_w, M2, m4

        _eval_batch = jax.vmap(_eval_one_fock)

        def _propose_one(occ: Array, key: Array) -> Array:
            k1, k2 = jax.random.split(key)
            occ_logits = jnp.where(occ == 1, 0.0, -1e9)
            emp_logits = jnp.where(occ == 0, 0.0, -1e9)
            i_rem = jax.random.categorical(k1, occ_logits)
            j_add = jax.random.categorical(k2, emp_logits)
            return occ.at[i_rem].set(0).at[j_add].set(1)

        log_w0, m2_0, m4_0 = _eval_batch(occ0)

        def _propose(carry, step_key):
            occ, log_w, _, _ = carry
            k_prop, k_acc = jax.random.split(step_key)
            prop_keys = jax.random.split(k_prop, n_chains)
            occ_prop = jax.vmap(_propose_one)(occ, prop_keys)
            lw_p, m2_p, m4_p = _eval_batch(occ_prop)
            u = jnp.log(jax.random.uniform(k_acc, shape=(n_chains,), minval=1e-15, maxval=1.0))
            return (occ_prop, lw_p, m2_p, m4_p), lw_p - log_w, u, None

        def _measure(state, accept, _):
            return state[2], state[3], accept.astype(jnp.float64)

        keys = jax.random.split(master_key, n_steps)
        (occ_f, *_), series = metropolis_scan(
            (occ0, log_w0, m2_0, m4_0), keys, propose=_propose, measure=_measure
        )
        return occ_f, series

    return _run_mcmc


def binder_chain_statistics(m2_chain: np.ndarray, m4_chain: np.ndarray) -> dict[str, Any]:
    r"""Pool independent Markov chains into $M_2$, the Binder cumulant $U_4 = 1 - m_4/(3M_2^2)$ and their errors.

    `m2_chain` and `m4_chain` hold the per-chain sample means of $m^2$ and $m^4$. The error of $M_2$ is the
    standard error across chains and that of $U_4$ a leave-one-chain-out jackknife. Chains from separate
    runs at the same temperature can be concatenated before the call.
    """
    m2_chain = np.asarray(m2_chain, dtype=np.float64)
    m4_chain = np.asarray(m4_chain, dtype=np.float64)
    n = m2_chain.size

    def _u4(m2, m4):
        return 1.0 - m4 / np.maximum(3.0 * m2**2, 1e-30)

    M2 = float(np.mean(m2_chain))
    m4 = float(np.mean(m4_chain))
    stats = {"M2": M2, "M2_err": 0.0, "m4": m4, "U4": float(_u4(M2, m4)), "U4_err": 0.0}
    if n > 1:
        stats["M2_err"] = float(np.std(m2_chain, ddof=1) / math.sqrt(n))
    if n > 2:
        jk = _u4((M2 * n - m2_chain) / (n - 1), (m4 * n - m4_chain) / (n - 1))
        stats["U4_err"] = float(math.sqrt((n - 1.0) / n * np.sum((jk - np.mean(jk)) ** 2)))
    return {**stats, "M2_chain": m2_chain, "m4_chain": m4_chain}


def igasampling_tv(
    spec: TVLatticeSpec,
    beta: float,
    *,
    n_chains: int = 16,
    n_burnin: int = 200,
    n_samples: int = 600,
    n_it_steps: int = 16,
    seed: int = 0,
) -> dict[str, Any]:
    r"""Canonical `iGasampling` Metropolis–Hastings algorithm (`2611.19313` Eq. 17) in pure JAX.

    Samples half-filled real-space Fock configurations $|\Psi\rangle$ with weight
    $\pi_\Psi = \|\Psi_G(\beta/2)\|^2 = \exp(-2\int_0^{\beta/2} E(\tau)\,\mathrm{d}\tau)$
    via vectorized parallel Markov chains (half initialized from checkerboard
    order, half from random half-filled Fock states) using single particle–hole
    hop proposals. Compiled MCMC kernel is cached across temperatures `beta`.
    The per-step series `m2_samples` and `m4_samples` of shape `(n_samples, n_chains)` are returned for
    autocorrelation and burn-in analysis.
    """
    N = spec.n_sites
    n_occ = spec.n_occ
    adj = spec.adjacency
    eta = jnp.asarray(spec.lattice.sublattice_signs(), dtype=jnp.float64)
    tau = 0.5 * float(beta)
    n_it = max(4, int(n_it_steps))

    rng = np.random.default_rng(seed)
    occ_init = np.zeros((n_chains, N), dtype=np.int32)
    cb_a = np.where(np.asarray(eta) > 0)[0]
    cb_b = np.where(np.asarray(eta) < 0)[0]
    for c in range(n_chains):
        if c < n_chains // 4:
            occ_init[c, cb_a] = 1
        elif c < n_chains // 2:
            occ_init[c, cb_b] = 1
        else:
            idx = rng.choice(N, size=n_occ, replace=False)
            occ_init[c, idx] = 1

    n_total = int(n_burnin) + int(n_samples)
    fn = _build_igasampling_jit(spec.Lx, spec.Ly, int(n_chains), min(n_total, _IGASAMPLING_CHUNK), n_it)
    params = tuple(jnp.asarray(x, dtype=jnp.float64) for x in (tau, spec.J, spec.V))
    occ, key, chunks = jnp.asarray(occ_init), jax.random.PRNGKey(seed + 101), []
    for _ in range(-(-n_total // _IGASAMPLING_CHUNK)):
        key, sub = jax.random.split(key)
        occ, series = fn(occ, sub, adj, eta, *params)
        chunks.append(np.asarray(series))
    m2_s, m4_s, acc_s = np.concatenate(chunks, axis=1)[:, n_burnin:n_total]
    return {
        **binder_chain_statistics(m2_s.mean(axis=0), m4_s.mean(axis=0)),
        "accept_rate": float(acc_s.mean()),
        "n_total_samples": int(n_chains * n_samples),
        "m2_samples": m2_s,
        "m4_samples": m4_s,
    }


@jax.jit
def _krylov_sh_m2_matrices_jit(
    U_basis: Array, h_kin: Array, V_int: Array, eta_arr: Array
) -> tuple[Array, Array, Array]:
    """Compute exact `(S, H, M2)` matrices on `U_basis (K, N, Ne)` without evaluating `H^2`."""
    N = U_basis.shape[1]
    h_1 = jnp.eye(N, dtype=jnp.float64)
    V_2 = 2.0 * (jnp.outer(eta_arr, eta_arr) - h_1)

    def _pair(Ua: Array, Ub: Array) -> tuple[Array, Array, Array]:
        tr = transition.slater_transition(Ua, Ub)
        h_val = transition.slater_1body(tr, h_kin) + transition.slater_2body_density(tr, V_int)
        m2_val = transition.slater_1body(tr, h_1) + transition.slater_2body_density(tr, V_2)
        return tr.overlap, h_val, m2_val

    return jax.vmap(lambda Ua: jax.vmap(lambda Ub: _pair(Ua, Ub))(U_basis))(U_basis)


def rgasampling_tv_exact_or_mcmc(
    spec: TVLatticeSpec,
    betas: np.ndarray,
    *,
    dt: float = 0.05,
    t_max_list: tuple[float, ...] = (0.1, 0.5, 2.0, 10.0),
    n_fock_samples: int = 80,
    seed: int = 0,
    s_eig_cut: float = 1e-10,
) -> dict[float, np.ndarray]:
    r"""Canonical Krylov-subspace sampling (`rGasampling`, `2611.19313` Eq. 19) on small lattices.

    Draws half-filled Fock states $|\Psi\rangle$, constructs the real-time TDVP
    Krylov subspace $V_\Psi$ up to $\max t_{\max}$ once per sample, slices prefixes
    for each $t_{\max}$, diagonalizes $\tilde{H}_\Psi = \Pi_\Psi H \Pi_\Psi$, and
    evaluates the exact importance-weighted canonical expectation $M_2(\beta)$
    across all inverse temperatures `betas` simultaneously.
    """
    N = spec.n_sites
    n_occ = spec.n_occ
    adj = spec.adjacency
    h_kin = -float(spec.J) * adj
    V_int = float(spec.V) * adj
    eta = jnp.asarray(spec.lattice.sublattice_signs(), dtype=jnp.float64)

    t_max_max = max(t_max_list)
    n_steps_max = int(round(t_max_max / dt))
    rng = np.random.default_rng(seed)

    betas_arr = np.asarray(betas, dtype=np.float64)
    n_b = len(betas_arr)

    sample_occ_list: list[np.ndarray] = []
    sample_log_mult: list[float] = []
    if N <= 18:
        from itertools import combinations

        edges = spec.lattice.edges()
        states = np.fromiter(
            (sum(1 << i for i in comb) for comb in combinations(range(N), n_occ)),
            dtype=np.int32,
        )
        e_int = np.zeros(len(states), dtype=np.int32)
        for u, v in edges:
            nu = (states >> int(u)) & 1
            nv = (states >> int(v)) & 1
            e_int += (2 * nu - 1) * (2 * nv - 1)
        uniq_e = np.unique(e_int)
        per_shell = max(4, int(math.ceil(n_fock_samples / max(len(uniq_e), 1))))
        for ev_val in uniq_e:
            shell_states = states[e_int == ev_val]
            g_k = len(shell_states)
            m_k = min(g_k, per_shell)
            chosen = shell_states if m_k == g_k else rng.choice(shell_states, size=m_k, replace=False)
            lm = math.log(float(g_k) / float(m_k))
            for st in chosen:
                occ_idx = np.array([i for i in range(N) if (int(st) >> i) & 1], dtype=np.int32)
                sample_occ_list.append(occ_idx)
                sample_log_mult.append(lm)
    else:
        for _ in range(n_fock_samples):
            sample_occ_list.append(np.sort(rng.choice(N, size=n_occ, replace=False)))
            sample_log_mult.append(0.0)

    n_tot = len(sample_occ_list)
    log_pi = {tm: np.zeros((n_tot, n_b), dtype=np.float64) for tm in t_max_list}
    a_vals = {tm: np.zeros((n_tot, n_b), dtype=np.float64) for tm in t_max_list}

    for s_idx, (occ_idx, lm) in enumerate(zip(sample_occ_list, sample_log_mult)):
        U0 = np.zeros((N, n_occ), dtype=np.complex128)
        for col, site in enumerate(occ_idx):
            U0[site, col] = 1.0
        U_traj = tdvp_real_time_orbitals(jnp.asarray(U0), spec, dt=dt, n_steps=n_steps_max, sub_steps=2)
        U_sel_full, idx_full = select_krylov_orbitals(U_traj, eta_tol=2e-2, max_dim=80)
        S_m, H_m, M_m = _krylov_sh_m2_matrices_jit(U_sel_full, h_kin, V_int, eta)
        S_full = np.asarray(0.5 * (S_m + S_m.conj().T), dtype=np.complex128)
        H_full = np.asarray(0.5 * (H_m + H_m.conj().T), dtype=np.complex128)
        M_full = np.asarray(0.5 * (M_m + M_m.conj().T), dtype=np.complex128) / float(N * N)

        for tm in t_max_list:
            n_k = max(1, int(round(tm / dt)))
            m_k = max(1, int(np.searchsorted(idx_full, n_k, side="right")))
            S_np = S_full[:m_k, :m_k]
            H_np = H_full[:m_k, :m_k]
            M_np = M_full[:m_k, :m_k]

            s_ev, s_vec = np.linalg.eigh(S_np)
            keep = s_ev > s_eig_cut * max(float(s_ev[-1]), 1.0)
            X = s_vec[:, keep] / np.sqrt(s_ev[keep])[None, :]
            H_orth = 0.5 * ((X.conj().T @ H_np @ X) + (X.conj().T @ H_np @ X).conj().T)
            M_orth = 0.5 * ((X.conj().T @ M_np @ X) + (X.conj().T @ M_np @ X).conj().T)
            evals, evecs = np.linalg.eigh(H_orth)

            v0 = X.conj().T @ S_np[:, 0]
            alpha = evecs.conj().T @ v0
            M_eig = evecs.conj().T @ M_orth @ evecs

            for bi, beta in enumerate(betas_arr):
                shift = float(evals[0])
                w_half = np.exp(-0.5 * beta * (evals - shift)) * alpha
                den = max(float(np.real(np.vdot(w_half, w_half))), 1e-300)
                num = float(np.real(np.vdot(w_half, M_eig @ w_half)))
                log_pi[tm][s_idx, bi] = lm - beta * shift + math.log(den)
                a_vals[tm][s_idx, bi] = num / den

    out: dict[float, np.ndarray] = {}
    for tm in t_max_list:
        res = np.zeros(n_b, dtype=np.float64)
        for bi in range(n_b):
            lw = log_pi[tm][:, bi]
            lw = lw - np.max(lw)
            w = np.exp(lw)
            res[bi] = float(np.sum(w * a_vals[tm][:, bi]) / np.sum(w))
        out[tm] = res
    return out


__all__ = [
    "TVLatticeSpec",
    "binder_chain_statistics",
    "build_krylov_gram_matrices",
    "igasampling_tv",
    "krylov_m2_expectation",
    "krylov_m2_matrix",
    "minimize_variance",
    "orbitals_from_1rdm",
    "random_half_filled_slater",
    "rgasampling_tv_exact_or_mcmc",
    "select_krylov_orbitals",
    "solve_krylov_from_matrices",
    "solve_krylov_min_variance",
    "tdvp_imag_time_1rdm",
    "tdvp_real_time_orbitals",
    "thermal_mf_tv",
    "tv_energy_and_mf",
    "tv_staggered_moments",
    "tv_subsystem_entropy",
    "tv_variance_pure",
]
