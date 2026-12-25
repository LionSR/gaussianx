r"""Gaussian states beyond mean field for the $t\text{--}V$ model on the square lattice (`arXiv:2611.19313`).

Cruz, Cirac and Wild ([arXiv:2611.19313](https://arxiv.org/abs/2611.19313)) study spinless fermions at half filling on a
periodic square lattice,

$$
H = J \sum_{\langle i, j \rangle} \left(a_i^\dagger a_j + a_j^\dagger a_i\right)
  + V \sum_{\langle i, j \rangle} \left(n_i - \tfrac{1}{2}\right)\left(n_j - \tfrac{1}{2}\right),
$$

at fixed energy and at fixed temperature:

- `minimize_variance` minimizes the energy variance of a Slater determinant at fixed mean energy (Sec. III A).
- `tdvp_real_time_orbitals`, `select_krylov_orbitals` and `solve_krylov_from_matrices` combine the determinants of a
  real-time trajectory into a state with a smaller variance (Sec. III B).
- `thermal_mf_tv` solves the mean-field equations at a finite temperature (Sec. IV).
- `igasampling_tv` and `rgasampling_tv_exact_or_mcmc` average over product states, which are evolved in imaginary time
  (Eq. 13) or projected onto the span of their real-time trajectories (Eq. 14).

A determinant is given by orthonormal orbitals in the columns of $U$, or by the projector $P = U U^\dagger$ with the
elements $P_{ij} = \langle a_j^\dagger a_i \rangle$.
"""

from __future__ import annotations

from copy import replace
from dataclasses import dataclass, field
from functools import lru_cache, partial
from itertools import combinations
import math

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np

from .. import dynamics, solvers
from ..gaussian import fermions
from ..gaussian.fermion_overlap import slater_gram
from ..geometry.manifolds import GrassmannManifold, polar_retract, project_grassmann
from ..lattice import Lattice, circulant_matrix
from ..minimizers import ManifoldProblem, minimize
from ..observable import sampling
from ..observable.mean_field import tanh_over_energy
from ..observable.thermal import (
    HamiltonianMoments,
    ProjectedSpectrum,
    ResidualMinimum,
    log_boltzmann,
    weighted_trace,
)
from ..operator import OperatorSum, OperatorWord, fermion_density_density_word, spinless_t_v
from ..operator.contraction import hamiltonian_matrix
from ..results import SolveResult
from ..vqs.gaussian_sum import GaussianSum, SlaterKet


@lru_cache(maxsize=32)
def _square_lattice(Lx: int, Ly: int) -> tuple[Lattice, np.ndarray]:
    lattice = Lattice.rectangular((Lx, Ly))
    adjacency = np.zeros((lattice.n_sites, lattice.n_sites))
    i, j = lattice.edges().T
    adjacency[i, j] = adjacency[j, i] = 1.0
    return lattice, adjacency


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class TVLatticeSpec:
    r"""The half-filled $t\text{--}V$ model on a periodic $L_x \times L_y$ lattice with the site index `x * Ly + y`."""

    Lx: int = field(metadata={"static": True})
    Ly: int = field(metadata={"static": True})
    J: float | Array = 1.0
    V: float | Array = 1.0

    @property
    def n_sites(self) -> int:
        return self.Lx * self.Ly

    @property
    def n_occ(self) -> int:
        return self.n_sites // 2

    @property
    def lattice(self) -> Lattice:
        return _square_lattice(self.Lx, self.Ly)[0]

    @property
    def adjacency(self) -> np.ndarray:
        """`(N, N)` matrix with ones for neighbors. On an axis of length two they have a single bond."""
        return _square_lattice(self.Lx, self.Ly)[1]

    @property
    def signs(self) -> np.ndarray:
        r"""Signs $\eta_i = \pm 1$ of the two sublattices."""
        return self.lattice.sublattice_signs()

    def as_operator_sum(self) -> OperatorSum:
        """Hamiltonian for the general contractions and for exact diagonalization."""
        return spinless_t_v(self.lattice, t=-self.J, V=self.V, offset=-0.5)

    def order_parameter(self) -> OperatorWord:
        r"""Operator $m^2$ with the staggered density $m = \frac{1}{N} \sum_i \eta_i n_i$ (Eq. 6)."""
        m = self.signs / self.n_sites
        return fermion_density_density_word(2.0 * np.outer(m, m))


# --- Energy, variance and order parameter of one Gaussian state ---


def tv_energy_and_mf(P: Array, spec: TVLatticeSpec) -> tuple[Array, Array]:
    r"""Energy $E(P)$ of a Gaussian state and its mean-field Hamiltonian $h(P)$."""
    q = jnp.diagonal(P).real - 0.5
    kinetic, repulsion = spec.J * spec.adjacency, spec.V * spec.adjacency
    potential, exchange = repulsion @ q, repulsion * P
    energy = jnp.sum(kinetic * P.real) + 0.5 * q @ potential - 0.5 * jnp.sum((exchange * P.conj()).real)
    h = kinetic - exchange + jnp.diag(potential)
    return energy, 0.5 * (h + h.conj().T)


def tv_variance_pure(P: Array, spec: TVLatticeSpec) -> Array:
    r"""Energy variance of a Slater determinant.

    Single excitations contribute $\|Q h P\|^2$ with $Q = 1 - P$. Double excitations contribute $V^2$ times a sum over
    pairs of bonds of a $2 \times 2$ minor of $P$ times one of $Q$, so the whole effort beyond matrix products is
    $O(N^2)$.
    """
    Q = jnp.eye(spec.n_sites) - P
    singles = Q @ tv_energy_and_mf(P, spec)[1] @ P
    i, j = spec.lattice.edges().T

    def minors(A):
        return A[i[:, None], i] * A[j[:, None], j] - A[i[:, None], j] * A[j[:, None], i]

    doubles = spec.V**2 * jnp.sum(minors(P).T * minors(Q)).real
    return jnp.sum(singles.real**2 + singles.imag**2) + doubles


def tv_staggered_moments(P: Array, spec: TVLatticeSpec) -> Array:
    r"""Moments $M_2 = \langle m^2 \rangle$ and $\langle m^4 \rangle$ of the staggered density in a pure or mixed state.

    With $m$ as in `TVLatticeSpec.order_parameter`, they follow from the first four cumulants of $N m$. These are the
    derivatives of $\ln \langle e^{\lambda N m} \rangle = \ln \det[1 + P (e^{\lambda \eta} - 1)]$ at $\lambda = 0$.
    """
    A = P * spec.signs
    A2 = A @ A

    def trace(X, Y):
        return jnp.sum(X * Y.T).real

    k1 = jnp.trace(A).real
    k2 = jnp.trace(P - A2).real
    k3 = k1 - 3 * trace(P, A) + 2 * trace(A2, A)
    k4 = jnp.trace(P - 4 * A2).real - 3 * trace(P, P) + 12 * trace(P, A2) - 6 * trace(A2, A2)
    second = k2 + k1**2
    fourth = k4 + 4 * k3 * k1 + 3 * k2**2 + 6 * k2 * k1**2 + k1**4
    n = float(spec.n_sites)
    return jnp.stack([second / n**2, fourth / n**4])


def binder_cumulant(moments: Array) -> Array:
    r"""$U_4 = 1 - \langle m^4 \rangle / (3 M_2^2)$ from the moments of `tv_staggered_moments` on the last axis."""
    return 1 - moments[..., 1] / (3 * moments[..., 0] ** 2)


def orbitals_from_1rdm(P: Array, n_occ: int) -> Array:
    """The `n_occ` orbitals of highest occupation."""
    return jnp.linalg.eigh(P)[1][:, -n_occ:]


def random_half_filled_slater(n_sites: int, *, seed: int = 0) -> Array:
    """Orbitals of a random Slater determinant at half filling, uniform in the Haar measure."""
    real, imag = np.random.default_rng(seed).normal(size=(2, n_sites, n_sites // 2))
    return jnp.asarray(np.linalg.qr(real + 1j * imag)[0])


# --- Smallest variance at fixed energy (Sec. III A) ---


def _fixed_energy_problem(E0: Array, spec: TVLatticeSpec) -> ManifoldProblem:
    r"""Variance over orbitals $U$ with the energy $E(U U^\dagger) = E_0$, in charts that stay on this energy shell."""
    manifold = GrassmannManifold()

    def energy_gradient(U: Array) -> Array:
        """Half of the Riemannian gradient of the energy."""
        return project_grassmann(U, tv_energy_and_mf(U @ U.conj().T, spec)[1] @ U)

    def excess(step: Array, U: Array, xi: Array) -> Array:
        X = manifold.retract_step(U, xi, step)
        return tv_energy_and_mf(X @ X.conj().T, spec)[0] - E0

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
        # The norm of the generator B in the flow dP/ds = [B, P], the form of Eq. (7) for the projector P.
        return jnp.linalg.norm(g - along * xi) / math.sqrt(2.0)

    return ManifoldProblem(lambda U: tv_variance_pure(U @ U.conj().T, spec), chart, residual)


@partial(jax.jit, static_argnames="max_steps")
def minimize_variance(
    P0: Array, spec: TVLatticeSpec, *, max_steps: int = 2000, grad_tol: float = 1e-6
) -> SolveResult:
    r"""Minimize the energy variance over Slater determinants with the mean energy of the projector $P_0$.

    Uses `minimizers.minimize` (L-BFGS) in charts of the Grassmannian that return to the energy
    shell $E(P) = E(P_0)$. The variance has many local minima: compare several `P0`.

    Returns a `SolveResult` with the projector as `value`, the variance as `objective` and
    the mean energy as `aux["energy"]`. It has converged when `residual`, the norm of the
    gradient at fixed energy, is at most `grad_tol`.
    """
    U0 = orbitals_from_1rdm(P0.astype(complex), spec.n_occ)
    E0, _ = tv_energy_and_mf(U0 @ U0.conj().T, spec)
    result = minimize(_fixed_energy_problem(E0, spec), U0, tol=grad_tol, max_steps=max_steps)
    P = result.value @ result.value.conj().T
    return replace(result, value=P, aux={**result.aux, "energy": tv_energy_and_mf(P, spec)[0]})


# --- Time evolution of determinants with the time-dependent variational principle (TDVP) ---


@partial(jax.jit, static_argnames=("n_steps", "sub_steps"))
def tdvp_real_time_orbitals(
    U0: Array, spec: TVLatticeSpec, *, dt: float | Array, n_steps: int, sub_steps: int = 4
) -> Array:
    r"""Orbitals at `n_steps + 1` times with the distance `dt` (first axis), from $\dot{U} = -i h(U U^\dagger) U$.

    Each interval consists of `sub_steps` Runge–Kutta steps of fourth order. The mean energy is conserved.
    """

    def velocity(U):
        return -1j * tv_energy_and_mf(U @ U.conj().T, spec)[1] @ U

    def step(U, h):
        return polar_retract(dynamics.rk4_step(velocity, U, h))

    steps = jnp.full((n_steps, sub_steps), dt / sub_steps)
    return dynamics.record_steps(step, U0.astype(complex), steps, lambda U: U)[1]


@partial(jax.jit, static_argnames="n_steps")
def tdvp_imag_time_1rdm(
    P0: Array, spec: TVLatticeSpec, *, tau_final: float | Array, n_steps: int
) -> tuple[Array, Array]:
    r"""Projector and log squared norm after imaginary-time evolution of a determinant.

    The projector follows $\dot{P} = -(1 - P) h P - P h (1 - P)$, and the log squared norm is
    $-2 \int_0^\tau E(P(\tau'))\,\mathrm{d}\tau'$. Both are integrated with `n_steps` Runge–Kutta steps.
    """
    steps = jnp.full((1, n_steps), tau_final / n_steps)
    return fermions.slater_norm_path(lambda P: tv_energy_and_mf(P, spec), P0, steps)[0]


# --- Superposition of the states of a trajectory (Sec. III B) ---


@partial(jax.jit, static_argnames="max_dim")
def select_krylov_orbitals(
    trajectory: Array, *, max_dim: int, eta_tol: float | Array = 2e-2
) -> tuple[Array, Array]:
    r"""Keep the states of a trajectory that add a new direction to the span of those kept before them.

    A state is new if the squared norm of its part outside this span exceeds `eta_tol`. The projections are the
    columns of a Cholesky factorization of the overlap matrix that skips the other states, so only the overlaps with the
    kept states are computed.

    Returns the orbitals of `max_dim` states and their increasing indices in the trajectory. If there are fewer new
    states, the remaining indices equal the length of the trajectory and belong to copies of its first state.
    """
    length = len(trajectory)

    def keep(carry, column):
        factor, outside = carry
        new = outside > eta_tol
        index = jnp.argmax(new)
        overlaps = slater_gram(trajectory, trajectory[index][None])[:, 0]
        part = (overlaps - factor @ factor[index].conj()) / jnp.sqrt(jnp.where(new[index], outside[index], jnp.inf))
        outside = outside - (part.real**2 + part.imag**2)
        return (factor.at[:, column].set(part), outside), jnp.where(new[index], index, length)

    start = jnp.zeros((length, max_dim), trajectory.dtype), jnp.ones(length)
    _, indices = jax.lax.scan(keep, start, jnp.arange(max_dim))
    return trajectory[indices % length], indices


def krylov_subspace_dimension(trajectory: Array, indices: np.ndarray, *, tol: float = 1e-10) -> np.ndarray:
    r"""Dimension of the span of a trajectory up to each of the `indices`.

    It is the number of eigenvalues of the overlap matrix above `tol` times the largest one.
    """
    overlaps = np.asarray(slater_gram(trajectory[: max(indices) + 1], batch_size=16))
    spectra = [np.linalg.eigvalsh(overlaps[: k + 1, : k + 1]) for k in indices]
    return np.array([np.sum(s > tol * s[-1]) for s in spectra])


def build_krylov_gram_matrices(
    orbitals: Array, spec: TVLatticeSpec, *, chunk_size: int | None = None
) -> HamiltonianMoments:
    r"""Matrices of $1$, $H$ and $H^2$ between determinants, whose orbitals are stacked on the first axis."""
    return HamiltonianMoments.from_branches(spec.as_operator_sum(), SlaterKet(orbitals), chunk_size=chunk_size)


@jax.jit
def solve_krylov_from_matrices(moments: HamiltonianMoments, sizes: Array) -> ResidualMinimum:
    r"""State of small variance in the span of the first states, for each number of states in `sizes`.

    This state $|\mu_\Psi\rangle$ minimizes $\langle (H - E)^2 \rangle$ with the energy $E$ of the first state (Eq. 10).
    Eigenvalues of the overlap matrix below $10^{-10}$ times the largest one are left out.
    """
    energy = moments.first[0, 0].real / moments.gram[0, 0].real
    return jax.vmap(lambda size: moments.leading(size).minimum_residual(energy))(sizes)


# --- Thermal averages (Secs. IV and V) ---


@partial(jax.jit, static_argnames="max_iter")
def thermal_mf_tv(
    spec: TVLatticeSpec,
    beta: float | Array,
    *,
    max_iter: int = 1_000_000,
    tol: float = 1e-12,
    mixing: float = 0.5,
    seed_order: float = 0.25,
) -> SolveResult:
    r"""Self-consistent thermal Gaussian state $P = (1 + e^{\beta h(P)})^{-1}$ on a lattice with even sides.

    The sublattices have the densities $\frac{1}{2} \pm \delta$, and neighbors in the direction $a = x, y$ the
    correlation $\langle a_i^\dagger a_j \rangle = c_a$. The mean field then couples only the momenta $k$ and
    $k + (\pi, \pi)$, with the energies $\pm\sqrt{(V \delta \sum_a z_a)^2 + \varepsilon_k^2}$ for
    $\varepsilon_k = \sum_a z_a (J - V c_a) \cos k_a$. Here $z_a = 2$ is the number of neighbors in the direction $a$,
    or $z_a = 1$ on a side of length two. The damped iteration for $(\delta, c_x, c_y)$ starts from
    $\delta$ = `seed_order` and $c_a = 0$. It becomes slow close to the critical temperature.

    Returns a `SolveResult` with the density matrix $P$ as `value`, its energy as `aux["energy"]` and the moments of
    `tv_staggered_moments` as `aux["moments"]`.
    """
    shape = (spec.Lx, spec.Ly)
    cosines = np.cos(2 * np.pi * np.indices(shape) / np.reshape(shape, (2, 1, 1)))
    neighbors = np.minimum(2, np.array(shape) - 1)

    def density_matrix(x):
        r"""Elements between $k$ and $k$ (without the constant $1/2$), and between $k$ and $k + (\pi, \pi)$."""
        gap = spec.V * neighbors.sum() * x[0]
        band = jnp.tensordot(neighbors * (spec.J - spec.V * x[1:]), cosines, axes=1)
        thermal = 0.5 * tanh_over_energy(jnp.hypot(gap, band), beta)
        return -band * thermal, gap * thermal

    def update(x):
        normal, staggered = density_matrix(x)
        return jnp.append(jnp.mean(staggered), jnp.mean(normal * cosines, axis=(1, 2)))

    start = jnp.asarray([seed_order, 0.0, 0.0])
    result = solvers.fixed_point(update, start, mixing=mixing, tol=tol, max_steps=max_iter)
    normal, staggered = (circulant_matrix(jnp.fft.ifft2(x).real) for x in density_matrix(result.value))
    P = 0.5 * jnp.eye(spec.n_sites) + normal + spec.signs[:, None] * staggered
    aux = {"energy": tv_energy_and_mf(P, spec)[0], "moments": tv_staggered_moments(P, spec)}
    return replace(result, value=P, aux=aux)


@partial(jax.jit, static_argnames=("n_chains", "n_blocks", "block", "n_it_steps"))
def igasampling_tv(
    spec: TVLatticeSpec,
    beta: float | Array,
    *,
    n_chains: int = 16,
    n_blocks: int = 40,
    block: int = 20,
    n_it_steps: int = 16,
    seed: int | Array = 0,
) -> tuple[Array, Array]:
    r"""Sample thermal averages of $m^2$ and $m^4$ with states evolved in imaginary time (`iGasampling`, Eq. 13).

    A Markov chain moves one particle at a time through the half-filled product states $|\Psi\rangle$. Each of them
    evolves into $|\Psi_G(\beta/2)\rangle$ by TDVP with `n_it_steps` steps. The squared norm of this state is the weight
    of $|\Psi\rangle$, and its moments are averaged. A quarter of the chains starts from each of the two checkerboard
    states, the others from random states.

    Returns averages over successive blocks of `block` steps with the shape `(n_chains, n_blocks, 2)`, and the fraction
    of accepted moves in each chain. The averages are NaN if the evolution of a state failed. Leave out the first
    blocks, check the others with `observable.mcmc.diagnostics` and pool the chains with
    `observable.thermal.replicate_trace`.
    """
    if n_blocks % 2:
        raise ValueError(f"The number of blocks must be even, got {n_blocks}.")

    def evaluate(occupied):
        P, log_norm = tdvp_imag_time_1rdm(jnp.diag(occupied), spec, tau_final=beta / 2, n_steps=n_it_steps)
        return log_norm, tv_staggered_moments(P, spec)

    def move(key, occupied):
        source, target = jax.random.split(key)
        i = jax.random.categorical(source, jnp.log(occupied))
        j = jax.random.categorical(target, jnp.log(1 - occupied))
        return occupied.at[i].set(0).at[j].set(1), 0.0

    def two_blocks(occupied, key):
        chains = sampling.metropolis(key, occupied, evaluate, move, burn=0, half=block)
        return chains.final_state, (jnp.where(chains.finite[:, None, None], chains.mean, jnp.nan), chains.move_rate)

    start_key, key = jax.random.split(jax.random.key(seed))
    checkerboard = 0.5 * (1 + spec.signs)
    random = jax.vmap(lambda key: jax.random.permutation(key, checkerboard))(jax.random.split(start_key, n_chains))
    quarter = 4 * jnp.arange(n_chains)[:, None] // n_chains
    start = jnp.where(quarter == 0, checkerboard, jnp.where(quarter == 1, 1 - checkerboard, random))
    _, (moments, rates) = jax.lax.scan(two_blocks, start, jax.random.split(key, n_blocks // 2))
    return moments.swapaxes(0, 1).reshape(n_chains, -1, 2), rates.mean(axis=(0, 2))


def _sample_product_states(spec: TVLatticeSpec, n_states: int, rng: np.random.Generator):
    """Occupied sites of at least four product states per interaction energy, and the logarithms of their weights."""
    states = np.array(list(combinations(range(spec.n_sites), spec.n_occ)))
    spins = -np.ones((len(states), spec.n_sites), dtype=int)
    np.put_along_axis(spins, states, 1, axis=1)
    i, j = spec.lattice.edges().T
    levels, shell = np.unique(np.sum(spins[:, i] * spins[:, j], axis=1), return_inverse=True)
    chosen, log_weights = [], []
    for level in range(len(levels)):
        members = np.flatnonzero(shell == level)
        count = min(len(members), max(4, math.ceil(n_states / len(levels))))
        chosen.append(members if count == len(members) else rng.choice(members, size=count, replace=False))
        log_weights.append(np.full(count, math.log(len(members) / count)))
    return states[np.concatenate(chosen)], np.concatenate(log_weights)


@partial(jax.jit, static_argnames=("n_steps", "max_dim"))
def _subspace_averages(orbitals, spec, betas, times, dt, n_steps, max_dim):
    """Weight and order parameter of every initial state for all `times` (in steps) and inverse temperatures."""

    def average(U0):
        trajectory = tdvp_real_time_orbitals(U0, spec, dt=dt, n_steps=n_steps, sub_steps=2)
        basis, indices = select_krylov_orbitals(trajectory, max_dim=max_dim)
        span = GaussianSum(jnp.ones(max_dim), SlaterKet(basis))
        S, H = hamiltonian_matrix(spec.as_operator_sum(), span, hermitian=True)
        _, M = hamiltonian_matrix(spec.order_parameter(), span, hermitian=True)

        def until(time):
            kept = (indices <= time) & (indices <= time)[:, None]
            spectrum = ProjectedSpectrum.from_matrices(jnp.where(kept, H, 0), jnp.where(kept, S, 0))
            return spectrum.term(M[None], log_boltzmann(spectrum.energies, betas))

        return jax.vmap(until)(times)

    # Under `jax.vmap` both branches of the `lax.cond` for nearly singular overlaps would run for every pair.
    return jax.lax.map(average, orbitals)


def rgasampling_tv_exact_or_mcmc(
    spec: TVLatticeSpec,
    betas: Array,
    *,
    dt: float = 0.05,
    t_max_list: tuple[float, ...] = (0.1, 0.5, 2.0, 10.0),
    n_fock_samples: int = 80,
    max_dim: int = 80,
    seed: int = 0,
) -> Array:
    r"""Thermal average $M_2$ from projections onto the spans of real-time trajectories (`rGasampling`, Eq. 14).

    Every half-filled product state $|\Psi\rangle$ evolves by TDVP up to the longest time of `t_max_list`, and $H$ is
    diagonalized in the span of the (at most `max_dim`) states that `select_krylov_orbitals` keeps. The trace runs over
    all product states, or over about `n_fock_samples` of them, drawn separately at each interaction energy with at
    least four per energy. All product states are listed first, which limits the size of the lattice.

    Returns $M_2$ for each time (first axis) and each inverse temperature in `betas` (second axis).
    """
    states, log_weights = _sample_product_states(spec, n_fock_samples, np.random.default_rng(seed))
    orbitals = np.eye(spec.n_sites)[states].swapaxes(1, 2)
    times = np.rint(np.asarray(t_max_list) / dt).astype(int)
    terms = _subspace_averages(orbitals, spec, jnp.asarray(betas), times, dt, int(max(times)), max_dim)
    return weighted_trace(*terms, log_measure=log_weights[:, None, None]).moments[..., 0]


__all__ = [
    "TVLatticeSpec",
    "binder_cumulant",
    "build_krylov_gram_matrices",
    "igasampling_tv",
    "krylov_subspace_dimension",
    "minimize_variance",
    "orbitals_from_1rdm",
    "random_half_filled_slater",
    "rgasampling_tv_exact_or_mcmc",
    "select_krylov_orbitals",
    "solve_krylov_from_matrices",
    "tdvp_imag_time_1rdm",
    "tdvp_real_time_orbitals",
    "thermal_mf_tv",
    "tv_energy_and_mf",
    "tv_staggered_moments",
    "tv_variance_pure",
]
