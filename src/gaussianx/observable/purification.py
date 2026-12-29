r"""Purifications of a state shared by $A$ and $B$: entanglement and complexity of purification.

All purifications of $\rho_{AB}$ with the same ancillas $A'B'$ differ by a unitary on $A'B'$. The functions
below start from the canonical purification $|\sqrt{\rho_{AB}}\rangle$, whose ancillas are a mirrored copy
of $AB$, and minimize over this unitary

- the entropy $S_{AA'}$. Its minimum is the entanglement of purification (`arXiv:quant-ph/0202044`),
  computed over Gaussian purifications by `gaussian_eop_boson` and `gaussian_eop_fermion`
  (Windt et al., `arXiv:2009.11884`) and over all purifications of a few modes by `exact_eop_fermion`;
- the circuit complexity relative to the vacuum, over Gaussian purifications, by `gaussian_cop_boson` and
  `gaussian_cop_fermion`.

Covariances are in blocked order (`NOTATION.md`). The ancillas follow the modes of $AB$, so the rows of a
purified covariance are ordered $(x_{AB}, x_{A'B'}, p_{AB}, p_{A'B'})$, and likewise for Majorana modes.
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import solve_triangular
import numpy as np

from .. import fock
from ..gaussian import bosons, fermions, metaplectic
from ..geometry.manifolds import SymplecticGroupManifold, UnitaryGroupManifold, random_group_elements
from ..geometry.tangent import symmetric_function
from ..minimizers import LBFGS, ManifoldProblem, minimize_multistart
from ..results import SolveResult


# ---------------------------------------------------------------------------
# Canonical purification
# ---------------------------------------------------------------------------


def _ancilla_count(n_anc: int | None, n_phys: int) -> int:
    n_anc = n_phys if n_anc is None else n_anc
    if n_anc < n_phys:
        raise ValueError(f"A general state of {n_phys} modes needs as many ancillary modes, got {n_anc}.")
    return n_anc


def _with_ancillas(blocks: Array, vacuum: Array, copies: tuple[int, ...] | None) -> Array:
    r"""Covariance with the `blocks` of the modes and their copies, and further ancillas in the `vacuum`."""
    n, total = blocks.shape[-1] // 4, vacuum.shape[-1] // 2
    ancillas = range(n) if copies is None else copies
    order = jnp.concatenate([bosons.blocked_indices(total, sites) for sites in (range(n), [n + k for k in ancillas])])
    return vacuum.at[jnp.ix_(order, order)].set(blocks)


def boson_canonical_purification(
    Gamma_b: Array, n_anc: int | None = None, copies: tuple[int, ...] | None = None
) -> Array:
    r"""Covariance of the canonical purification $|\sqrt{\rho}\rangle$ of a bosonic Gaussian state.

    With the Williamson form $\Gamma_b = S\,\mathrm{diag}(\nu, \nu)\,S^{\mathsf{T}}$ and the time reversal
    $D: p \mapsto -p$, the copy of the modes has the covariance $D \Gamma_b D$ and is coupled to them by
    $S\,\mathrm{diag}(\sqrt{\nu^2 - 1}, \sqrt{\nu^2 - 1})\,S^{\mathsf{T}} D$. Neither block depends on the
    phases of the normal modes, which $S$ leaves open.

    `Gamma_b` has shape `(2*n, 2*n)`. The ancilla `copies[j]` holds the copy of mode `j` (by default the
    first `n` ancillas in this order), and the other ones of the `n_anc >= n` ancillas are in the vacuum.
    Returns the pure covariance of shape `(2*(n + n_anc), 2*(n + n_anc))`.
    """
    n = Gamma_b.shape[-1] // 2
    Gamma = 0.5 * (Gamma_b + Gamma_b.T)
    # With Gamma = L L^T, the eigenvalues of i L^T sigma L are +-nu, and L f(i L^T sigma L) L^T = S nu f(nu) S^T
    # for an even function f. Its derivative exists also for equal nu, where S has none.
    L = jnp.linalg.cholesky(Gamma)
    _, root = symmetric_function(
        lambda nu: jnp.sqrt(jnp.maximum(1 - 1 / nu**2, 0)), 1j * L.T @ bosons.apply_sigma(L)
    )
    D = jnp.repeat(jnp.array([1, -1], Gamma.dtype), n)
    coupling = L @ root.real @ L.T * D
    vacuum = jnp.eye(2 * (n + _ancilla_count(n_anc, n)), dtype=Gamma.dtype)
    blocks = jnp.block([[Gamma, coupling], [coupling.T, D[:, None] * Gamma * D]])
    return _with_ancillas(blocks, vacuum, copies)


def fermion_canonical_purification(
    Gamma_m: Array, n_anc: int | None = None, copies: tuple[int, ...] | None = None
) -> Array:
    r"""Majorana covariance of the canonical purification $|\sqrt{\rho}\rangle$ of a fermionic Gaussian state.

    It is $\sqrt{\rho}$ applied to the product of the pairs $(1 + c_k^\dagger c_k'^\dagger)|0\rangle$ of every
    mode with its copy. With $X: a_1 \leftrightarrow a_2$, the copy has the covariance $-X \Gamma_m X$ and is
    coupled to the modes by $-\sqrt{I + \Gamma_m^2}\,X$. The state has even fermion parity.

    `Gamma_m` has shape `(2*n, 2*n)`. The ancillas are arranged as in `boson_canonical_purification`.
    """
    n = Gamma_m.shape[-1] // 2
    Gamma = 0.5 * (Gamma_m - Gamma_m.T)
    _, root = symmetric_function(lambda x: jnp.sqrt(jnp.maximum(1 - x * x, 0)), 1j * Gamma)
    coupling = -jnp.roll(root.real, n, axis=1)
    vacuum = -bosons.symplectic_matrix(n + _ancilla_count(n_anc, n), Gamma.dtype)
    blocks = jnp.block([[Gamma, coupling], [-coupling.T, -jnp.roll(Gamma, (n, n), axis=(0, 1))]])
    return _with_ancillas(blocks, vacuum, copies)


# ---------------------------------------------------------------------------
# Entropy and complexity
# ---------------------------------------------------------------------------


def boson_gaussian_entropy(Gamma_b: Array) -> Array:
    r"""Bosonic Gaussian von Neumann entropy $S(\Gamma_b)$ in nats, with zero slope at pure modes.

    Equals `gaussian.bosons.entropy`, whose derivative diverges where a symplectic eigenvalue
    $\nu_k$ of $\Gamma_b$ reaches 1. Here such modes are held at $\nu_k = 1$, so a minimization
    over purifications can pass through states with pure modes.
    """
    nu = bosons.symplectic_eigenvalues(0.5 * (Gamma_b + Gamma_b.mT))
    pure = nu <= 1.0 + (1.0e-13 if nu.dtype == jnp.float64 else 1.0e-6)
    return jnp.sum(bosons.mode_entropy_from_nu(jnp.where(pure, 1.0, nu)), axis=-1)


def _fermion_entropy(Gamma_m: Array) -> Array:
    return fermions.entropy(fermions.nambu_covariance(Gamma_m))


def boson_gaussian_complexity_sq(Gamma_b_T: Array, Gamma_b_R: Array) -> Array:
    r"""Squared circuit complexity of a pure bosonic state $T$ relative to another one $R$.

    $\mathcal{C}^2 = \frac{1}{8}\mathrm{tr}\ln^2(\Gamma_{b,T}\Gamma_{b,R}^{-1})$ (`arXiv:2009.11884`,
    Eq. (180)). The eigenvalues are those of the symmetric matrix $L^{-1}\Gamma_{b,T}L^{-\mathsf{T}}$ with
    $\Gamma_{b,R} = L L^{\mathsf{T}}$. They form pairs $\lambda, 1/\lambda$, of which only the larger one is
    accurate for strongly squeezed states.
    """
    Gamma_b_T, Gamma_b_R = jnp.broadcast_arrays(Gamma_b_T, Gamma_b_R)
    L = jnp.linalg.cholesky(0.5 * (Gamma_b_R + Gamma_b_R.mT))
    half = solve_triangular(L, 0.5 * (Gamma_b_T + Gamma_b_T.mT), lower=True)
    ratio = jnp.linalg.eigvalsh(solve_triangular(L, half.mT, lower=True))
    return jnp.sum(jnp.log(ratio[..., ratio.shape[-1] // 2 :]) ** 2, axis=-1) / 4


def fermion_gaussian_complexity_sq(Gamma_m_T: Array, Gamma_m_R: Array) -> Array:
    r"""Squared circuit complexity of a pure fermionic state $T$ relative to another one $R$.

    $\mathcal{C}^2 = -\frac{1}{8}\mathrm{tr}\ln^2\Delta$ with the rotation
    $\Delta = -\Gamma_{m,T}\Gamma_{m,R}$ (`arXiv:2009.11884`, Eq. (180)). Its eigenvalues are
    $e^{\pm i\theta_k}$. The singular values $2\sin(\theta_k/2)$ of $\Delta - I$ and $2\cos(\theta_k/2)$ of
    $\Delta + I$ together give every angle in $[0, \pi]$ with full precision and a bounded derivative.
    Occupied modes have $\theta_k = \pi$ relative to the vacuum. A single such pair belongs to states of
    opposite fermion parity, which no Gaussian circuit connects.
    """
    Delta = -(Gamma_m_T @ Gamma_m_R)
    eye = jnp.eye(Delta.shape[-1], dtype=Delta.dtype)
    sin, cos = (jnp.linalg.svd(Delta - sign * eye, compute_uv=False) for sign in (1, -1))
    half_angle = jnp.arctan2(sin, cos[..., ::-1])  # both lists of singular values are in descending order
    return 0.5 * jnp.sum(half_angle**2, axis=-1)


# ---------------------------------------------------------------------------
# Minimization over Gaussian purifications
# ---------------------------------------------------------------------------


def _minimize_over_ancillas(objective, group, Gamma_pure: Array, n_anc: int, starts, **options) -> SolveResult:
    r"""Minimize `objective` of the purified covariance over the transformations $M$ of the ancillas in `group`.

    `starts` holds the number of starts, the size of the random generators and the seed. The result has $M$
    in `value`, the covariance of the best purification in `aux["Gamma_pure"]`, and the final objective of
    every start in `aux["start_objectives"]` (NaN for a start that ended at a non-finite point).
    """
    total = Gamma_pure.shape[-1] // 2
    idx = bosons.blocked_indices(total, range(total - n_anc, total))

    def purified(M: Array) -> Array:
        full = jnp.eye(2 * total, dtype=M.dtype).at[jnp.ix_(idx, idx)].set(M)
        return full @ Gamma_pure @ full.T

    count, scale, seed = starts
    first = random_group_elements(
        group, jax.random.PRNGKey(seed), count, 2 * n_anc, scale=scale, dtype=Gamma_pure.dtype
    )
    problem = ManifoldProblem.from_manifold(group, lambda M: objective(purified(M)))
    res = minimize_multistart(problem, first, LBFGS(**options))
    return replace(res, aux={"Gamma_pure": purified(res.value), "start_objectives": res.aux})


def _minimize_boson(objective, Gamma_pure: Array, n_anc: int, starts, tol, max_steps) -> SolveResult:
    # The group is not compact: change charts at unit norm, before the cap on the Cayley step is reached.
    return _minimize_over_ancillas(
        objective, SymplecticGroupManifold(), Gamma_pure, n_anc, starts,
        gtol=tol, max_steps=max_steps, radius=1.0, memory=20,
    )


def _minimize_fermion(objective, Gamma_pure: Array, n_anc: int, starts, tol, max_steps) -> SolveResult:
    # A reflection of the ancillas changes the fermion parity. It is not needed: reflecting one mode of A'
    # or B' leaves the entropy unchanged, and the complexity is defined for even states only.
    return _minimize_over_ancillas(
        objective, UnitaryGroupManifold(), Gamma_pure, n_anc, starts, gtol=tol, max_steps=max_steps
    )


class _Cut(NamedTuple):
    n_anc: int
    modes: tuple[int, ...]  # of AA', in the order (A, B, A', B')
    copies: tuple[int, ...]  # ancillas that hold the copies of AB in the first start


def _cut(size: int, n_A: int, n_B: int, n_Ap: int | None, n_Bp: int | None) -> _Cut:
    r"""Check the mode counts, and place the copy of $A$ in $A'$ and the copy of $B$ in $B'$ if both fit."""
    n_phys = n_A + n_B
    if size != n_phys:
        raise ValueError(f"Expected a state of n_A + n_B = {n_phys} modes, got one of {size}.")
    n_Ap = n_A if n_Ap is None else n_Ap
    n_Bp = n_B if n_Bp is None else n_Bp
    copies = (*range(n_A), *range(n_Ap, n_Ap + n_B)) if n_Ap >= n_A and n_Bp >= n_B else tuple(range(n_phys))
    return _Cut(_ancilla_count(n_Ap + n_Bp, n_phys), (*range(n_A), *range(n_phys, n_phys + n_Ap)), copies)


@partial(jax.jit, static_argnames=("n_A", "n_B", "n_Ap", "n_Bp", "n_restarts"))
def gaussian_eop_boson(
    Gamma_b_AB: Array,
    n_A: int,
    n_B: int,
    n_Ap: int | None = None,
    n_Bp: int | None = None,
    *,
    n_restarts: int = 8,
    init_scale: float = 0.6,
    tol: float = 1.0e-10,
    max_steps: int = 400,
    seed: int = 0,
) -> SolveResult:
    r"""Entanglement of purification of a bosonic Gaussian state over Gaussian purifications.

    Minimizes $S_{AA'}$ over the symplectic transformations $M \in \mathrm{Sp}(2(N_{A'} + N_{B'}), \mathbb{R})$
    of the ancillas.

    Parameters
    ----------
    Gamma_b_AB : Array
        Covariance of $AB$ in blocked order $(x_A, x_B, p_A, p_B)$.
    n_A, n_B : int
        Numbers of modes in $A$ and $B$.
    n_Ap, n_Bp : int or None, optional
        Numbers of modes in $A'$ and $B'$, by default `n_A` and `n_B`, for which
        `arXiv:2009.11884` conjectures the lowest entropy. Their sum is at least `n_A + n_B`.
    n_restarts : int, default=8
        Number of starts: the canonical purification and random transformations of its ancillas. Ancillas
        beyond `n_A + n_B` are in the vacuum of the first start, which is stationary with respect to them:
        only the random starts can make use of them.
    init_scale : float, default=0.6
        Frobenius norm of the generators of the random starts.
    tol : float, default=1e-10
        Tolerance for the largest entry of the gradient.
    max_steps : int, default=400
        Largest number of steps per start.
    seed : int, default=0
        Seed of the random starts.

    Returns
    -------
    SolveResult
        The entropy in nats in `objective` and $M$ in `value`. `aux` holds the covariance of the best
        purification (`"Gamma_pure"`) and the final entropy of every start (`"start_objectives"`).
    """
    cut = _cut(Gamma_b_AB.shape[-1] // 2, n_A, n_B, n_Ap, n_Bp)

    def entropy(Gamma: Array) -> Array:
        return boson_gaussian_entropy(metaplectic.restrict_covariance(Gamma, cut.modes))

    canonical = boson_canonical_purification(Gamma_b_AB, cut.n_anc, cut.copies)
    return _minimize_boson(entropy, canonical, cut.n_anc, (n_restarts, init_scale, seed), tol, max_steps)


@partial(jax.jit, static_argnames=("n_A", "n_B", "n_Ap", "n_Bp", "n_restarts"))
def gaussian_eop_fermion(
    Gamma_m_AB: Array,
    n_A: int,
    n_B: int,
    n_Ap: int | None = None,
    n_Bp: int | None = None,
    *,
    n_restarts: int = 8,
    init_scale: float = 1.0,
    tol: float = 1.0e-10,
    max_steps: int = 400,
    seed: int = 0,
) -> SolveResult:
    r"""Entanglement of purification of a fermionic Gaussian state over Gaussian purifications.

    Minimizes $S_{AA'}$ over the rotations $M \in \mathrm{SO}(2(N_{A'} + N_{B'}))$ of the ancillary Majorana
    modes, for the Majorana covariance of $AB$ in blocked order. Parameters and result as in
    `gaussian_eop_boson`.
    """
    cut = _cut(Gamma_m_AB.shape[-1] // 2, n_A, n_B, n_Ap, n_Bp)

    def entropy(Gamma: Array) -> Array:
        return _fermion_entropy(metaplectic.restrict_covariance(Gamma, cut.modes))

    canonical = fermion_canonical_purification(Gamma_m_AB, cut.n_anc, cut.copies)
    return _minimize_fermion(entropy, canonical, cut.n_anc, (n_restarts, init_scale, seed), tol, max_steps)


def _root(res: SolveResult) -> SolveResult:
    r"""Turn a minimum of $\mathcal{C}^2$ into one of $\mathcal{C}$."""
    starts = jnp.sqrt(res.aux["start_objectives"])
    return replace(res, objective=jnp.sqrt(res.objective), aux={**res.aux, "start_objectives": starts})


@partial(jax.jit, static_argnames=("n_anc", "n_restarts"))
def gaussian_cop_boson(
    Gamma_b_A: Array,
    n_anc: int | None = None,
    *,
    n_restarts: int = 8,
    init_scale: float = 0.5,
    tol: float = 1.0e-10,
    max_steps: int = 400,
    seed: int = 0,
) -> SolveResult:
    r"""Complexity of purification of a bosonic Gaussian state over Gaussian purifications.

    Minimizes the circuit complexity $\mathcal{C}$ (`boson_gaussian_complexity_sq`) of a purification with
    `n_anc` ancillas relative to the vacuum of all modes. The tolerance applies to the gradient of
    $\mathcal{C}^2$; other parameters and the result as in `gaussian_eop_boson`.
    """
    n_anc = _ancilla_count(n_anc, Gamma_b_A.shape[-1] // 2)
    canonical = boson_canonical_purification(Gamma_b_A, n_anc)
    vacuum = jnp.eye(canonical.shape[-1], dtype=canonical.dtype)

    def objective(Gamma: Array) -> Array:
        return boson_gaussian_complexity_sq(Gamma, vacuum)

    return _root(_minimize_boson(objective, canonical, n_anc, (n_restarts, init_scale, seed), tol, max_steps))


@partial(jax.jit, static_argnames=("n_anc", "n_restarts"))
def gaussian_cop_fermion(
    Gamma_m_A: Array,
    n_anc: int | None = None,
    *,
    n_restarts: int = 8,
    init_scale: float = 1.0,
    tol: float = 1.0e-10,
    max_steps: int = 400,
    seed: int = 0,
) -> SolveResult:
    r"""Complexity of purification of a fermionic Gaussian state over Gaussian purifications.

    As `gaussian_cop_boson`, with the complexity of `fermion_gaussian_complexity_sq`. The code published with
    `arXiv:2009.11884` takes the real part of $\sqrt{\frac{i}{8}\mathrm{tr}\ln^2\Delta}$, the form of its
    Table IV, which is smaller than Eq. (180) by the factor $1/\sqrt{2}$.
    """
    n_anc = _ancilla_count(n_anc, Gamma_m_A.shape[-1] // 2)
    canonical = fermion_canonical_purification(Gamma_m_A, n_anc)
    vacuum = -bosons.symplectic_matrix(canonical.shape[-1] // 2, canonical.dtype)

    def objective(Gamma: Array) -> Array:
        return fermion_gaussian_complexity_sq(Gamma, vacuum)

    return _root(_minimize_fermion(objective, canonical, n_anc, (n_restarts, init_scale, seed), tol, max_steps))


# ---------------------------------------------------------------------------
# All purifications of a few fermionic modes
# ---------------------------------------------------------------------------


@partial(jax.jit, static_argnames=("n_A", "n_B", "n_Ap", "n_Bp", "n_restarts"))
def exact_eop_fermion(
    rho_AB: Array,
    n_A: int,
    n_B: int,
    n_Ap: int | None = None,
    n_Bp: int | None = None,
    *,
    n_restarts: int = 8,
    init_scale: float = 1.2,
    tol: float = 1.0e-10,
    max_steps: int = 400,
    seed: int = 0,
) -> SolveResult:
    r"""Entanglement of purification of a fermionic state over all purifications, in Fock space.

    `rho_AB` is a density matrix in the basis of `fock.FermionFock(n_A + n_B)` that conserves the fermion
    parity; it need not be Gaussian. Minimizes $S_{AA'}$ over the unitaries $U$ of the Fock space of $A'B'$
    that conserve the parity, starting from the canonical purification. The number of parameters grows as
    $4^{N_{A'} + N_{B'}} / 2$. Parameters as in `gaussian_eop_boson`; the result has the entropy in nats in
    `objective`, $U$ in `value` and the final entropy of every start in `aux["start_objectives"]`.
    """
    dim = rho_AB.shape[-1]
    n_anc, modes, copies = _cut(dim.bit_length() - 1, n_A, n_B, n_Ap, n_Bp)
    space = fock.FermionFock(n_A + n_B + n_anc)
    parity = np.bitwise_count(np.arange(1 << n_anc)) % 2
    group = UnitaryGroupManifold(parity_mask=jnp.asarray(parity[:, None] == parity))

    _, root = symmetric_function(lambda p: jnp.sqrt(jnp.maximum(p, 0)), rho_AB)
    occupied = (np.arange(dim)[:, None] >> np.arange(n_A + n_B)[::-1]) & 1
    # The same occupation of the copies. The sign orders the pairs of a mode and its copy, which makes the start
    # a Gaussian state if `rho_AB` is one.
    mirrored, particles = occupied @ 2 ** (n_anc - 1 - np.array(copies)), occupied.sum(1)
    signs = jnp.asarray((-1.0) ** (particles * (particles - 1) // 2), root.real.dtype)
    canonical = jnp.zeros((dim, 1 << n_anc), jnp.result_type(root, 1j)).at[:, mirrored].set(root * signs)

    def entropy(U: Array) -> Array:
        return fock.vn_entropy(fock.partial_trace((canonical @ U.T).reshape(-1), space, modes))

    starts = random_group_elements(
        group, jax.random.PRNGKey(seed), n_restarts, 1 << n_anc, scale=init_scale, dtype=canonical.dtype
    )
    problem = ManifoldProblem.from_manifold(group, entropy)
    res = minimize_multistart(problem, starts, tol=tol, max_steps=max_steps)
    return replace(res, aux={"start_objectives": res.aux})


# ---------------------------------------------------------------------------
# Bounds
# ---------------------------------------------------------------------------


def _eop_bounds(Gamma: Array, n_A: int, n_B: int, purification, entropy) -> dict[str, Array]:
    n = n_A + n_B

    def part(covariance: Array, modes) -> Array:
        return entropy(metaplectic.restrict_covariance(covariance, modes))

    S_A, S_B, S_AB = part(Gamma, range(n_A)), part(Gamma, range(n_A, n)), entropy(Gamma)
    return {
        "mutual_info_half": 0.5 * (S_A + S_B - S_AB),
        "hashing": jnp.maximum(jnp.maximum(S_A, S_B) - S_AB, 0),
        "reflected": part(purification(Gamma), (*range(n_A), *range(n, n + n_A))),
        "marginal": jnp.minimum(S_A, S_B),
    }


def eop_analytical_bounds_boson(Gamma_b_AB: Array, n_A: int, n_B: int) -> dict[str, Array]:
    r"""Lower and upper bounds on the entanglement of purification $E_P$ of a bosonic Gaussian state, in nats.

    Lower bounds are

    - `"mutual_info_half"`: $\frac{1}{2} I(A{:}B) = \frac{1}{2}(S_A + S_B - S_{AB})$, because
      $S_{AA'} = \frac{1}{2} I(AA'{:}BB')$ for a pure state;
    - `"hashing"`: $\max(S_A, S_B) - S_{AB}$, or zero if this is negative.

    Upper bounds are

    - `"reflected"`: the reflected entropy (`arXiv:1905.00577`), which is $S_{AA'}$ of the canonical
      purification;
    - `"marginal"`: $\min(S_A, S_B)$, from the purifications with all ancillas in $B'$ or in $A'$.
    """
    return _eop_bounds(Gamma_b_AB, n_A, n_B, boson_canonical_purification, boson_gaussian_entropy)


def eop_analytical_bounds_fermion(Gamma_m_AB: Array, n_A: int, n_B: int) -> dict[str, Array]:
    r"""Lower and upper bounds on the entanglement of purification of a fermionic Gaussian state, as for bosons."""
    return _eop_bounds(Gamma_m_AB, n_A, n_B, fermion_canonical_purification, _fermion_entropy)


__all__ = [
    "boson_canonical_purification",
    "boson_gaussian_complexity_sq",
    "boson_gaussian_entropy",
    "eop_analytical_bounds_boson",
    "eop_analytical_bounds_fermion",
    "exact_eop_fermion",
    "fermion_canonical_purification",
    "fermion_gaussian_complexity_sq",
    "gaussian_cop_boson",
    "gaussian_cop_fermion",
    "gaussian_eop_boson",
    "gaussian_eop_fermion",
]
