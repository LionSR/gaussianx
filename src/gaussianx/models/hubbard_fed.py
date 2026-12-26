r"""Few-determinant (FED) ground states of the Hubbard model with exact spin and space-group symmetry.

The ansatz of Rodríguez-Guzmán, Jiménez-Hoyos and Scuseria
([Phys. Rev. B **90**, 195110 (2014)](https://arxiv.org/abs/1408.2567)) is

$$
|\Psi\rangle = \hat{P} \sum_{i=1}^{n} f_i\, |\mathcal{D}^i\rangle,
$$

where $\hat{P}$ projects onto a total spin $S$ and a one-dimensional representation of the space group
(`SymmetryProjector.su2` with `lattice.space_group_irrep`). `greedy_fed_hubbard` optimizes one Slater determinant
$|\mathcal{D}^i\rangle$ after the other. `fed_projected_observables` evaluates the momentum distribution and the spin,
charge and pair correlations of the projected state, and `fed_intrinsic_densities` the spin and charge densities of
one determinant.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
from jax.tree_util import Partial
import numpy as np

from ..gaussian import transition
from ..lattice import PeriodicLattice, rectangular_hopping, space_group_irrep
from ..minimizers.lcgs import border_hermitian, negative_root_gain, solve_generalized_eigen
from ..operator import Hubbard
from ..operator.contraction import projected_expectation, projected_row_matrix_elements
from ..quadrature import exact_su2_grid
from ..vqs.gaussian_sum import GaussianSum, SlaterKet, SymmetryProjector


@dataclass(frozen=True)
class HubbardFEDSpec:
    r"""Hubbard model with $N_e$ electrons on a periodic $L_x \times L_y$ lattice, with site index $x L_y + y$."""

    Lx: int
    Ly: int
    n_electrons: int
    t: float = 1.0
    U: float = 4.0

    @property
    def n_sites(self) -> int:
        return self.Lx * self.Ly

    @property
    def lattice(self) -> PeriodicLattice:
        return PeriodicLattice.hypercube((self.Lx, self.Ly))

    def hopping_matrix(self) -> Array:
        """`(N, N)` hopping matrix of one spin, $-t$ for each bond.

        Both bonds of an axis of length two count, and an axis of length one has none.
        """
        return rectangular_hopping((self.Lx, self.Ly), self.t, pbc=True, double_bonds=True, dtype=None)

    def hamiltonian(self) -> Hubbard:
        r"""Hopping with `hopping_matrix()` and the repulsion $U \sum_i n_{i\downarrow} n_{i\uparrow}$."""
        return Hubbard(hopping=self.hopping_matrix(), U=float(self.U))


class FEDResult(NamedTuple):
    r"""Projected sum of `n` determinants from `greedy_fed_hubbard`. The last five fields have one entry for each."""

    state: GaussianSum
    r"""Determinants with `(n, 2N, N_e)` orbitals, and coefficients $f_i$ with $\langle\Psi|\Psi\rangle = 1$."""
    projector: SymmetryProjector
    overlap: Array
    """Projected `(n, n)` overlap matrix."""
    hamiltonian: Array
    """Projected `(n, n)` matrix of the Hamiltonian."""
    energies: np.ndarray
    """Total energy of the first `1, 2, ..., n` determinants."""
    iterations: np.ndarray
    """L-BFGS iterations, `-1` for a determinant from `fixed`."""
    converged: np.ndarray
    """Whether the minimization converged before the iteration cap, `False` for a determinant from `fixed`."""
    overlap_cut: np.ndarray
    """Relative cut of the overlap eigenvalues with which the energy was solved."""
    monotone: np.ndarray
    """Whether the energy stayed at or below the previous one."""


# Relative cut of the overlap eigenvalues in the projected eigenproblem, and the tighter cuts tried when a new
# determinant raises the energy.
_CUT, _TIGHTER_CUTS = 1.0e-9, (1.0e-11, 1.0e-13)


def _mean_field_orbitals(spec: HubbardFEDSpec, ansatz: str, n_dn: int, seed: int) -> tuple[np.ndarray, ...]:
    r"""Start of the first determinant: the lowest levels of the hopping with a staggered field and random noise.

    Returns the blocks of its orbitals, real `(U_dn, U_up)` for `"uhf"` and one complex `(U,)` with a random transverse
    field for `"ghf"`.
    """
    rng = np.random.default_rng(seed)
    N, n_electrons = spec.n_sites, spec.n_electrons
    h, staggered = np.asarray(spec.hopping_matrix()), np.diag(spec.lattice.sublattice_signs())
    if ansatz == "uhf":
        blocks = []
        for field, count in ((0.42 * spec.U, n_dn), (-0.42 * spec.U, n_electrons - n_dn)):
            noise = rng.normal(0.0, 0.15, size=(N, N))
            blocks.append(np.linalg.eigh(h + field * staggered + 0.5 * (noise + noise.T))[1][:, :count])
        return tuple(blocks)
    field = 0.35 * spec.U * staggered
    transverse = np.diag(rng.normal(0.0, 0.3 * max(spec.U, 1.0), size=N))
    noise = rng.normal(0.0, 0.25, size=(2 * N, 2 * N)) + 1j * rng.normal(0.0, 0.15, size=(2 * N, 2 * N))
    mean_field = np.block([[h + field, transverse], [transverse, h - field]])
    return (np.linalg.eigh(mean_field + 0.5 * (noise + noise.conj().T))[1][:, :n_electrons],)


def _rotated(orbitals: Array, ansatz: str, n_dn: int, key: Array) -> tuple[Array, ...]:
    """Start of a further determinant: the blocks of the previous one after a small random rotation."""
    N = orbitals.shape[0] // 2
    blocks = (orbitals[:N, :n_dn].real, orbitals[N:, n_dn:].real) if ansatz == "uhf" else (orbitals,)
    keys = jax.random.split(key, len(blocks))
    return tuple(SlaterKet(U).perturb(k, unitary=True).orbitals for U, k in zip(blocks, keys))


def _displaced(x: Array, start: tuple[Array, ...]) -> Array:
    """Orthonormal `(2N, N_e)` orbitals from the blocks `start` plus the real vector `x`.

    The real parts of a complex block come before its imaginary parts. Each block is orthonormalized by a QR
    factorization, because the derivative of the polar decomposition is singular at `x = 0`.
    """
    blocks = []
    for U in start:
        parts = 2 if jnp.iscomplexobj(U) else 1
        z, x = x[: parts * U.size].reshape(parts, *U.shape), x[parts * U.size :]
        blocks.append(jnp.linalg.qr(U + (z[0] + 1j * z[1] if parts == 2 else z[0]))[0])
    return jax.scipy.linalg.block_diag(*blocks).astype(jnp.complex128)


def _row(H: Hubbard, projector: SymmetryProjector, previous: Array, chunk_size: int | None, orbitals: Array):
    """Projected overlaps and Hamiltonian elements of a new determinant with the `previous` ones and with itself."""
    state = GaussianSum(coeffs=jnp.ones(previous.shape[0], dtype=previous.dtype), branches=SlaterKet(orbitals=previous))
    return projected_row_matrix_elements(H, state, SlaterKet(orbitals=orbitals), projector, chunk_size=chunk_size)


@partial(jax.jit, static_argnames="chunk_size")
def _bordered(orbitals: Array, H: Hubbard, projector: SymmetryProjector, previous: Array, S, E, chunk_size):
    """Projected overlap and Hamiltonian matrices `S`, `E` of the `previous` determinants with a new one added."""
    s_row, h_row, s_new, h_new = _row(H, projector, previous, chunk_size, orbitals)
    return border_hermitian(S, s_row, s_new), border_hermitian(E, h_row, h_new)


@partial(jax.jit, static_argnames="chunk_size")
def _objective_and_gradient(x, start, H, projector, previous, S, E, chunk_size):
    r"""Energy of the first determinant, or $-\sqrt{\Delta E}$ for the gain $\Delta E$ from another one, and gradient."""
    row = partial(_row, H, projector, previous, chunk_size)
    if previous.shape[0]:
        objective = negative_root_gain(row, S, E, rtol=_CUT)
    else:
        def objective(orbitals: Array) -> Array:
            _, _, norm, energy = row(orbitals)
            return jnp.where(norm.real > 1e-12, energy.real / norm.real, jnp.nan)  # a vanishing projection is noise

    return jax.value_and_grad(lambda x: objective(_displaced(x, start)))(x)


def greedy_fed_hubbard(
    spec: HubbardFEDSpec,
    *,
    n_det: int = 10,
    ansatz: str = "uhf",
    S: float = 0.0,
    M: float = 0.0,
    irrep: str = "A1",
    n_beta: int | None = None,
    n_alpha: int | None = None,
    n_gamma: int | None = None,
    max_opt_iter: int = 80,
    chunk_size: int | None = 64,
    seed: int = 0,
    fixed: Array | None = None,
    on_step: Callable[[FEDResult], None] | None = None,
) -> FEDResult:
    r"""Ground state with total spin $S$ from `n_det` projected determinants, added one after the other.

    Each step adds a Slater determinant, keeps the earlier ones, and minimizes the lowest energy in the span of the
    projected determinants with SciPy's L-BFGS-B. The determinants are real and collinear (`ansatz="uhf"`, with
    $S_z = M$) or complex and noncollinear (`"ghf"`). Quadrature sizes left as `None` take the exact values of
    `quadrature.exact_su2_grid`; collinear determinants need only the angle $\beta$.

    The first determinant starts from a mean-field state in a staggered field with random noise, and a further one
    from a small random rotation of the one before. The objective of a further one is
    `minimizers.lcgs.negative_root_gain`: on large lattices, where random determinants hardly overlap, the energy
    itself is so flat that the minimization would stop at once.

    `fixed` `(k, 2N, N_e)` continues an earlier call with the same arguments: its determinants take the place of the
    first `k` minimizations, and the later random rotations are the same. `on_step` receives the result after every
    step, for example to save it.
    """
    from scipy.optimize import minimize

    if ansatz not in ("uhf", "ghf"):
        raise ValueError(f"ansatz must be 'uhf' or 'ghf', got {ansatz!r}.")
    N, Ne = spec.n_sites, spec.n_electrons
    n_dn = Ne - round(0.5 * (Ne + 2 * M))
    exact_alpha, exact_beta = exact_su2_grid(N, Ne, S=S, M=M)
    if ansatz == "uhf":
        n_alpha = n_gamma = 1
    perms, characters = space_group_irrep(spec.Lx, spec.Ly, irrep=irrep)
    projector = SymmetryProjector.su2(
        N, S=S, M=M, n_beta=n_beta or exact_beta, n_alpha=n_alpha or exact_alpha, n_gamma=n_gamma or exact_alpha,
        perms=perms, perm_weights=characters,
    )
    H = spec.hamiltonian()

    def objective(x: np.ndarray, *args) -> tuple[float, np.ndarray]:
        value, gradient = _objective_and_gradient(jnp.asarray(x), *args, chunk_size)
        if not (np.isfinite(value) and np.isfinite(gradient).all()):
            raise FloatingPointError("The energy of a determinant is not finite. Its projection may vanish.")
        return float(value), np.asarray(gradient)

    fixed = () if fixed is None else np.asarray(fixed)
    orbitals = jnp.zeros((0, 2 * N, Ne), dtype=jnp.complex128)
    overlap = hamiltonian = jnp.zeros((0, 0), dtype=jnp.complex128)
    history: list[tuple] = []
    for step in range(n_det):
        if step < len(fixed):
            new, iterations, converged = jnp.asarray(fixed[step], dtype=jnp.complex128), -1, False
        else:
            if step == 0:
                start = tuple(map(jnp.asarray, _mean_field_orbitals(spec, ansatz, n_dn, seed)))
            else:
                start = _rotated(orbitals[-1], ansatz, n_dn, jax.random.fold_in(jax.random.key(seed), step))
            size = sum(U.size * (2 if jnp.iscomplexobj(U) else 1) for U in start)
            # Kept on SciPy: `minimizers.lbfgs` reaches comparable energies, neither consistently lower, in
            # 1.1-1.5x the wall time (4x4, Ne = 14 and 16, one determinant, four seeds each, CPU).
            found = minimize(
                objective, np.zeros(size), args=(start, H, projector, orbitals, overlap, hamiltonian),
                method="L-BFGS-B", jac=True, options={"maxiter": max_opt_iter, "ftol": 1e-11, "gtol": 1e-7},
            )
            new, iterations, converged = _displaced(jnp.asarray(found.x), start), found.nit, found.success
        overlap, hamiltonian = _bordered(new, H, projector, orbitals, overlap, hamiltonian, chunk_size)
        orbitals = jnp.concatenate([orbitals, new[None]])
        # Another determinant cannot raise the energy of the span. If it does, the cut dropped a direction that the
        # previous span kept.
        limit = history[-1][0] if history else np.inf
        for cut in (_CUT, *_TIGHTER_CUTS):
            energy, coeffs = solve_generalized_eigen(hamiltonian, overlap, rtol=cut)
            monotone = float(energy) <= limit + 1e-12 * abs(limit)
            if monotone:
                break
        history.append((float(energy), iterations, bool(converged), cut, monotone))
        result = FEDResult(
            GaussianSum(coeffs, SlaterKet(orbitals)), projector, overlap, hamiltonian,
            *map(np.array, zip(*history, strict=True)),
        )
        if on_step is not None:
            on_step(result)
    return result


def fed_intrinsic_densities(orbitals: Array) -> tuple[np.ndarray, np.ndarray]:
    r"""Spin density $\langle \mathbf{S}_i \rangle \cdot \langle \mathbf{S}_1 \rangle$ and charge density
    $1 - \langle n_i \rangle$ of one determinant (`1408.2567`, Eqs. (8) and (9))."""
    U = np.asarray(orbitals).reshape(2, -1, np.shape(orbitals)[-1])
    local = np.einsum("sio,tio->ist", U.conj(), U)  # <c_{is}^dag c_{it}> with the spins down, up
    pauli = np.array([[[0, 1], [1, 0]], [[0, 1j], [-1j, 0]], [[-1, 0], [0, 1]]])
    spin = 0.5 * np.einsum("ist,ast->ia", local, pauli).real
    return spin @ spin[0], 1.0 - np.einsum("iss->i", local).real


class _Correlations(NamedTuple):
    """Correlations between sites `i, j` of one state, or of one pair of determinants."""

    one_body: Array  # sum_s <c_{is}^dag c_{js}>
    density: Array  # <n_i n_j>
    pairs: tuple[Array, ...]  # <Delta_i Delta_j^dag> for each of the `pair_fields`


def _correlations(pair_fields: tuple[Array, ...], G: Array) -> _Correlations:
    r"""Wick's theorem for $G_{pq} = \langle c_q^\dagger c_p \rangle$ on $2N$ spin-orbitals.

    Each matrix $A$ in `pair_fields` stands for the pairs
    $\Delta_i = \sum_r A_{ir} (c_{i\uparrow} c_{r\downarrow} - c_{i\downarrow} c_{r\uparrow})$.
    """
    n_sites = G.shape[-1] // 2
    electron, hole = G.T, jnp.eye(2 * n_sites) - G  # <c_p^dag c_q> and <c_p c_q^dag>

    def all_spins(X: Array) -> Array:
        return X.reshape(2, n_sites, 2, n_sites).sum(axis=(0, 2))

    one_body = jnp.einsum("sisj->ij", electron.reshape(2, n_sites, 2, n_sites))
    n = jnp.diagonal(one_body)
    density = jnp.outer(n, n) + all_spins(electron * hole)

    def pair(A: Array) -> Array:
        B = jnp.kron(jnp.array([[0, -1], [1, 0]]), A)  # Delta_i = sum_{str} B[is, rt] c_{is} c_{rt}
        return all_spins(hole * (B @ hole @ B.T) - (hole @ B.T) * (B @ hole))

    return _Correlations(one_body, density, tuple(map(pair, pair_fields)))


@partial(jax.jit, static_argnames="chunk_size")
def _projected_correlations(state: GaussianSum, projector: SymmetryProjector, pair_fields, chunk_size):
    r"""`_Correlations` of the projected sum, and its matrix $\langle \mathbf{S}_i \cdot \mathbf{S}_j \rangle$."""

    def measure(bra: SlaterKet, kets: SlaterKet):
        tr = transition.slater_transition(bra.orbitals, kets.orbitals)
        correlations = transition.slater_wick(tr, Partial(_correlations, pair_fields), degree=2)
        return tr.overlap, (correlations, transition.slater_spin_exchange_matrix(tr))

    return projected_expectation(measure, state, projector, chunk_size=chunk_size)


def fed_projected_observables(
    spec: HubbardFEDSpec,
    state: GaussianSum,
    projector: SymmetryProjector,
    *,
    chunk_size: int | None = 64,
) -> dict[str, np.ndarray]:
    r"""Momentum distribution and correlations of the projected state $\hat P|\Psi\rangle$ (`1408.2567`, Sec. III B).

    They are given on the `(Lx, Ly)` grid of momenta. The transform of a matrix $C_{ij}$ is
    $N^{-1} \sum_{ij} e^{i \mathbf{q} \cdot (\mathbf{r}_i - \mathbf{r}_j)} C_{ij}$.

    - `nk`: $n(\mathbf{q}) = \sum_\sigma \langle n_{\mathbf{q}\sigma} \rangle$, Eq. (10).
    - `S_q`: transform of $\frac43 \langle \mathbf{S}_i \cdot \mathbf{S}_j \rangle$, Eq. (11).
    - `D_q`: transform of $\langle n_i n_j \rangle - N_e^2 / N^2$, Eq. (12).
    - `M2s_q`, `M2d_q`: transform of $\langle \Delta_i \Delta_j^\dagger \rangle$ for extended $s$-wave and
      $d_{x^2-y^2}$ pairs on the bonds, Eqs. (13)–(15).
    - `M2s_vc_q`, `M2d_vc_q`: the same with vertex corrections, that is without the value which Wick's theorem gives
      for the one-body density matrix of the state. This holds for $S = 0$.

    `state` and `projector` are those of a `FEDResult`. The projector acts on one side only. This gives the expectation
    value of an operator that commutes with it. All operators here commute with spin rotations, but the correlation of
    two sites does not commute with the space group. It is therefore averaged over the site permutations.
    """
    lattice = spec.lattice
    along_x, along_y = (lattice.hopping_matrix(-jnp.array(bonds)) for bonds in ([1.0, 1, 0, 0], [0.0, 0, 1, 1]))
    fields = along_x + along_y, along_x - along_y
    values, spin = jax.tree.map(np.asarray, _projected_correlations(state, projector, fields, chunk_size))
    perms = np.unique(np.asarray(projector.perms), axis=0)

    def average(C: np.ndarray) -> np.ndarray:
        return C[perms[:, :, None], perms[:, None, :]].mean(axis=0)

    def transform(C) -> np.ndarray:
        return np.asarray(lattice.real_to_momentum_corr(average(np.asarray(C)))).reshape(spec.Lx, spec.Ly)

    observables = {
        "nk": transform(values.one_body),
        "S_q": transform(4 / 3 * spin),
        "D_q": transform(values.density - (spec.n_electrons / spec.n_sites) ** 2),
    }
    # Wick's theorem for the one-body density matrix of the singlet, of which each spin has half.
    uncorrelated = _correlations(fields, np.kron(np.eye(2), average(values.one_body).T / 2)).pairs
    for name, pairs, disconnected in zip(("M2s", "M2d"), values.pairs, uncorrelated):
        observables |= {f"{name}_q": transform(pairs), f"{name}_vc_q": transform(pairs - np.asarray(disconnected))}
    return observables


__all__ = [
    "FEDResult",
    "HubbardFEDSpec",
    "fed_intrinsic_densities",
    "fed_projected_observables",
    "greedy_fed_hubbard",
]
