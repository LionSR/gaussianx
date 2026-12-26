r"""Ground states, collective modes and Ramsey signals of Slater determinants in the frame of the impurity.

The functions here serve every geometry. A model `H` has

- `energy(state)`, a polynomial in the orbitals of `state` that does not assume their normalization,
- `mean_field(state)`, the `MeanField` of every orbital frame of the state,
- `multiplicity`, how many equal channels every frame stands for,
- `starts()`, the states from which `ground_state` minimizes the energy,
- `sectors(state)`, the arguments of `_sector_frequencies` for every symmetry sector,
- `E_F`, the Fermi energy, and
- `g`, the coupling of the contact interaction, which is zero in the default reference energy of
  `evolve_ramsey`.

A state is a PyTree of orbital frames, and `mean_field(state)` and `multiplicity` have the same structure.
"""

from collections.abc import Callable, Iterable
from copy import replace
from dataclasses import dataclass
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
from jax.tree_util import Partial
import numpy as np

from ... import dynamics, minimizers, solvers
from ...gaussian import fermions
from ...geometry.manifolds import GrassmannManifold
from ...results import SolveResult


def abs2(z: Array) -> Array:
    r"""$|z|^2$ as a polynomial, so that every derivative also holds at $z = 0$."""
    return z.real**2 + z.imag**2


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class MeanField:
    r"""Mean-field Hamiltonian $h = \mathrm{diag}(d) + W\,\mathrm{diag}(w)\,W^\dagger$ of the orbitals $X$.

    It is the derivative $h_{ab} = \partial E / \partial P_{ba}$ of the energy in the density
    $P = X X^\dagger$, and the orbitals follow $i\,\partial_t X = h X$. Since $E$ is quadratic in the
    densities, the average of two mean fields is the mean field of the average density. Leading axes are a
    batch of frames.
    """

    diagonal: Array
    factors: Array
    weights: Array

    def dense(self) -> Array:
        """The matrix $h$."""
        W = self.factors
        return self.diagonal[..., None] * jnp.eye(W.shape[-2]) + (W * self.weights) @ W.conj().mT

    def average(self, other: "MeanField") -> "MeanField":
        """The mean of two mean fields, of twice the rank."""
        return MeanField(
            0.5 * (self.diagonal + other.diagonal),
            jnp.concatenate([self.factors, other.factors], axis=-1),
            0.5 * jnp.concatenate([self.weights, other.weights], axis=-1),
        )

    def projected(self, X: Array) -> Array:
        r"""The occupied block $X^\dagger h X$."""
        WX = self.factors.conj().mT @ X
        return X.conj().mT @ (self.diagonal[..., None] * X) + WX.conj().mT @ (self.weights[..., None] * WX)

    def cayley(self, dt: Array | float, X: Array) -> Array:
        r"""The unitary step $(1 + \tfrac{i}{2} h\,\mathrm{d}t)^{-1} (1 - \tfrac{i}{2} h\,\mathrm{d}t) X$."""
        return fermions.cayley_woodbury(self.diagonal, self.factors, self.weights, dt, X)


def residue(state, reference) -> Array:
    r"""Quasiparticle weight or molecular residue $|\langle \mathrm{reference} | \mathrm{state} \rangle|^2$."""
    return abs2(reference.overlap(state))


# ---------------------------------------------------------------------------
# Ground states
# ---------------------------------------------------------------------------


def _preconditioner(H, state) -> Callable:
    r"""Scale displacements of the orbitals by the inverse root of their approximate curvature.

    In the eigenbasis of the occupied block $X^\dagger h X$, moving orbital $j$ to mode $a$ costs about
    $2 w (d_a - \epsilon_j)$, with the diagonal $d$ of the mean field and the multiplicity $w$. This holds
    away from the Fermi surface; a lower bound of $0.7 E_F$ on the gap needs the fewest steps.
    """

    def scaling(X, field, weight):
        energies, V = jnp.linalg.eigh(field.projected(X))
        gap = jnp.maximum(field.diagonal[..., :, None] - energies[..., None, :], 0.7 * H.E_F)
        scale = jax.lax.rsqrt(2.0 * weight * gap)
        return lambda v: (v * scale) @ V.conj().mT

    scalings = jax.tree.map(scaling, state, H.mean_field(state), H.multiplicity)
    return lambda v: jax.tree.map(lambda v, scaling: scaling(v), v, scalings)


@jax.jit
def _minimize(H, start, tol, max_steps) -> SolveResult:
    problem = minimizers.ManifoldProblem.from_manifold(
        GrassmannManifold(weights=H.multiplicity), H.energy
    )
    solver = minimizers.LBFGS(
        gtol=2.0 * tol, max_steps=max_steps, preconditioner=partial(_preconditioner, H)
    )
    result = solver.minimize(problem, start)
    return replace(result, residual=0.5 * result.residual)


def ground_state(H, init=None, *, tol: float = 1e-9, max_steps: int = 1200) -> SolveResult:
    r"""Slater determinant of lowest energy, found with preconditioned L-BFGS on the Grassmann manifold.

    The minimization starts from the state `init`, which also fixes the number of fermions, or by default
    from every state of `H.starts()`, of which the lowest result is returned. The `value` of the result is
    the state, its `objective` the energy, and its `residual` the largest entry of $(1 - X X^\dagger) h X$,
    which is at most `tol` once the solve has converged.
    """
    starts = H.starts() if init is None else (init,)
    return solvers.lowest([_minimize(H, start, tol, max_steps).to_host() for start in starts])


def follow_ground_state(
    models: Iterable, state, *, tol: float = 1e-9, max_steps: int = 1200
) -> list[SolveResult]:
    r"""Ground states of a sequence of models, each found from the one before it and the first from `state`.

    If the models change in small steps, the states stay on one branch, also beyond the point where another
    branch becomes lower. Raises `NotConverged` if a solve does not converge.
    """
    results = []
    for H in models:
        results.append(ground_state(H, state, tol=tol, max_steps=max_steps).checked())
        state = results[-1].value
    return results


# ---------------------------------------------------------------------------
# Collective modes
# ---------------------------------------------------------------------------


def _sector_frequencies(frames, fields, kernels, exchange, direct, max_empty) -> np.ndarray:
    r"""Frequencies of the coupled particle–hole excitations of some channels.

    Channel $i$ has the orbitals `frames[i]` and the mean field `fields[i]`. The recoil energy

    $$
    \tfrac{D}{2} \sum_\alpha \Big(\sum_i \mathrm{tr}\, K_\alpha P_i\Big)^2
    - \tfrac{1}{2} \sum_{ij} C_{ij} \sum_\alpha \mathrm{tr}\, K_\alpha P_i K_\alpha P_j
    $$

    with the diagonal matrices $K_\alpha$ of `kernels`, $C$ = `exchange` and $D$ = `direct` couples the
    excitations. For real orbitals the second-order energy is $x^{\mathsf{T}} M_+ x + y^{\mathsf{T}} M_- y$
    in the real and imaginary parts of the amplitudes, and $\omega^2$ are the eigenvalues of $M_- M_+$.
    """
    occupied, empty, gaps = [], [], []
    for X, h in zip(frames, fields, strict=True):
        n_occ = X.shape[1]
        basis = np.linalg.qr(X, mode="complete")[0]
        (e_occ, U_occ), (e_emp, U_emp) = (
            np.linalg.eigh(B.T @ h @ B) for B in (basis[:, :n_occ], basis[:, n_occ:])
        )
        occupied.append(basis[:, :n_occ] @ U_occ)
        empty.append(basis[:, n_occ:] @ U_emp[:, :max_empty])
        gaps.append((e_emp[:max_empty, None] - e_occ).ravel())

    M_plus = np.diag(np.concatenate(gaps))
    M_minus = M_plus.copy()
    ends = np.cumsum([len(gap) for gap in gaps])
    blocks = [slice(end - len(gap), end) for end, gap in zip(ends, gaps)]
    for K in kernels:
        for i, j in np.argwhere(exchange):
            ee, eo = (empty[i].T @ (K[:, None] * U[j]) for U in (empty, occupied))
            oe, oo = (occupied[i].T @ (K[:, None] * U[j]) for U in (empty, occupied))
            ladder = np.kron(ee, oo)
            crossed = np.einsum("ad,bc->abcd", eo, oe).reshape(ladder.shape)
            M_plus[blocks[i], blocks[j]] -= exchange[i, j] * (ladder + crossed)
            M_minus[blocks[i], blocks[j]] -= exchange[i, j] * (ladder - crossed)
        if direct:
            momentum = np.concatenate([(e.T @ (K[:, None] * o)).ravel() for e, o in zip(empty, occupied)])
            M_plus += 2.0 * direct * np.outer(momentum, momentum)

    try:
        L = np.linalg.cholesky(M_minus)
        squares = np.linalg.eigvalsh(L.T @ M_plus @ L)
    except np.linalg.LinAlgError:  # a stationary state that is not a minimum
        squares = np.linalg.eigvals(M_minus @ M_plus)
    return np.sqrt(squares.astype(complex)).real


def collective_modes(H, state, max_empty: int | None = None) -> np.ndarray:
    r"""Frequencies of small oscillations about a stationary state with real orbitals, in ascending order.

    These are the time-dependent Hartree–Fock modes (random-phase approximation) of `arXiv:2008.02416`,
    Eq. (9), and `arXiv:2209.10998`, Eqs. (28)–(31). Every channel keeps the `max_empty` lowest empty
    orbitals of the mean field, by default all. Only the real part of $\omega$ is returned, which is zero
    for an unstable mode with $\omega^2 < 0$.
    """
    return np.sort(
        np.concatenate([_sector_frequencies(*sector, max_empty) for sector in H.sectors(state)])
    )


# ---------------------------------------------------------------------------
# Ramsey interferometry
# ---------------------------------------------------------------------------


class Ramsey(NamedTuple):
    """Ramsey signal `S` at the times `t`, the final `state`, and the conservation errors of the run."""

    t: np.ndarray
    S: np.ndarray
    state: Any
    energy_drift: float
    unitarity_error: float
    observed: Any = None


@partial(jax.jit, static_argnames=("n_steps", "n_fp"))
def _evolve(H, start, substeps, observer, n_steps, n_fp):
    def phase_rate(state):
        r"""$E - \mathrm{tr}\,h P$, where $2\,\mathrm{tr}\,h P$ is the derivative of $E$ along $X$."""
        energy, slope = jax.jvp(H.energy, (state,), (state,))
        return energy - 0.5 * slope

    def substep(carry, dt):
        state, phase, rate = carry
        field = H.mean_field(state)

        def update(guess):
            return jax.tree.map(
                lambda X, h, g: h.average(g).cayley(dt, X), state, field, H.mean_field(guess)
            )

        state = dynamics.fixed_point_step(update, state, fixed_iters=n_fp + 1)
        new_rate = phase_rate(state)
        return (state, phase + 0.5 * dt * (rate + new_rate), new_rate), None

    def step(carry, _):
        return jax.lax.scan(substep, carry, substeps)[0]

    def sample(carry):
        state, phase, _ = carry
        return phase, start.overlap(state), None if observer is None else observer(state)

    rate = phase_rate(start)
    (state, *_), samples = dynamics.record_steps(
        step, (start, jnp.zeros_like(rate), rate), dynamics.strided(n_steps)[0], sample
    )
    drift = jnp.abs(H.energy(state) - H.energy(start))
    defect = jax.tree.map(lambda X: X.conj().mT @ X - jnp.eye(X.shape[-1]), state)
    return state, samples, drift, dynamics.max_abs(defect)


def evolve_ramsey(
    H,
    state,
    dt: float,
    n_steps: int,
    *,
    E_ref: float | None = None,
    order: int = 4,
    n_fp: int = 6,
    observer: Callable | None = None,
) -> Ramsey:
    r"""Ramsey signal $S(t) = e^{i E_{\mathrm{ref}} t} \langle \psi(0) | \psi(t) \rangle$ of the evolution under `H`.

    The state is $e^{-i\theta}$ times the determinant of the orbitals $X$, which follow
    $i\,\partial_t X = h X$, with $\dot\theta = E - \mathrm{tr}\,h P$ (`arXiv:2008.02416`, Eqs. 5 and 11).
    A step is the implicit midpoint rule with the mean field of the averaged density, or for `order=4`
    three of them in Yoshida's composition, and conserves the norm and the energy.

    Parameters
    ----------
    state : SlaterKet or RadialSlater
        Determinant at $t = 0$.
    dt, n_steps : float, int
        Time step and number of steps. The signal is recorded after every step.
    E_ref : float, optional
        Reference energy, by default the energy of `state` without the contact interaction.
    order : {4, 2}, optional
        Order of the integrator.
    n_fp : int, optional
        Number of corrections of the averaged density after the first guess.
    observer : callable, optional
        Function of the state whose value, any PyTree of arrays, is recorded with the signal. Pass its
        array parameters through `jax.tree_util.Partial`, so that new values do not compile again.
    """
    if order not in (2, 4):
        raise ValueError(f"order must be 2 or 4, got {order!r}.")
    if observer is not None and not isinstance(observer, Partial):
        observer = Partial(observer)
    start = jax.tree.map(lambda X: X.astype(jnp.result_type(X, jnp.complex64)), state)
    substeps = jnp.asarray(dynamics.yoshida4_weights(dt) if order == 4 else (dt,))
    final, (phase, overlap, observed), drift, defect = _evolve(H, start, substeps, observer, n_steps, n_fp)
    if E_ref is None:
        E_ref = float(replace(H, g=0.0).energy(state))
    t = dt * np.arange(n_steps + 1)
    S = np.exp(-1j * (np.asarray(phase) - E_ref * t)) * np.asarray(overlap)
    return Ramsey(t, S, final, float(drift), float(defect), observed)
