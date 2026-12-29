r"""Bound states of a two-level impurity in a boson bath (Shi, Wu, González-Tudela & Cirac, PRX 6, 021027 (2016)).

The model of `arXiv:1512.07238` is

$$
H = \Delta\, |e\rangle\langle e| + \sum_{ij} h_{ij}\, a_i^\dagger a_j
  + \Omega \sum_j \eta_j \bigl(a_j^\dagger\, |g\rangle\langle e| + \mathrm{h.c.}\bigr),
$$

with a bath spectrum bounded below by zero and $\sum_j \eta_j^2 = 1$. It conserves
$\hat N = |e\rangle\langle e| + \sum_j a_j^\dagger a_j$, and every solver here works in
one sector of fixed $N$. All of them depend on the bath only through the resolvent
$G(z) = \langle \eta | (z - h)^{-1} | \eta \rangle$, which is $-1/\sqrt{z (z - 4J)}$ for
$z < 0$ on the infinite chain $\varepsilon_k = 2J(1 - \cos k)$, $\eta_j = \delta_{j0}$.

- **One excitation** (Eq. 4): `secular_f1`, `single_excitation_bound_state`.
- **Strong and weak coupling**: `jaynes_cummings_energy` and the Fröhlich-transformed
  perturbative regimes of Appendix A, `frohlich_bound_state_energy`.
- **Variational ansatz** (Eqs. 11–14, Appendix C): `variational_bound_state` minimizes the
  energy of

  $$
  |B_N\rangle = \alpha \frac{A^{\dagger\,N-1}}{\sqrt{(N-1)!}} |0\rangle |e\rangle
    + \Bigl[\beta \frac{A^{\dagger\,N}}{\sqrt{N!}}
    + \gamma \frac{A^{\dagger\,N-1} B^\dagger}{\sqrt{(N-1)!}}\Bigr] |0\rangle |g\rangle
  $$

  over two orthonormal bath modes $A$, $B$ in the span of
  $(e_\mu - h)^{-1} \eta$, $\mu = 1, 2$.
- **Exact references**: diagonalization of the $N$-excitation sector
  (`exact_fock_bound_state`), with the infinite chain replaced by the few levels that a
  bound state occupies (`effective_levels`), and on finite baths the hard-core $T$-matrix
  solutions of Appendix B for $N = 2$ (`exact_two_excitation_bound_state`) and $N = 3$
  (`exact_three_excitation_energy`).

The functions follow the input precision: call them inside `with jax.enable_x64():`. Binding
energies reach $10^{-7} J$ in the weak-coupling regimes and are not resolved in single precision.
"""

from __future__ import annotations

from copy import replace
from dataclasses import dataclass
import math
from typing import NamedTuple

import jax
from jax import Array
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular
import numpy as np

from .. import fock, lattice, minimizers, solvers
from ..geometry.krylov import eigsh
from ..geometry.projection import generalized_eigh
from ..results import SolveResult


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class BosonImpurityModel:
    r"""Two-level impurity coupled to a boson bath.

    With `hopping=None` the bath is the infinite chain with hopping `J` and the impurity
    on one site. Otherwise the bath is the finite single-particle matrix `hopping`, whose
    lowest eigenvalue should be zero, and `J` is not used.

    Parameters
    ----------
    Delta, Omega : Array
        Impurity detuning $\Delta$ from the lower band edge and coupling $\Omega > 0$.
    J : Array, optional
        Hopping of the infinite chain (bandwidth $W = 4J$).
    hopping : Array or None, optional
        Bath matrix $h_{ij}$ of shape `(L, L)`.
    coupling : Array or None, optional
        Coupling vector $\eta_j$ of shape `(L,)`. Its norm is one, or slightly less after `effective_levels`.
    r2 : Array or None, optional
        Matrix of the squared distance from the impurity, shape `(L, L)`, diagonal in the
        site basis; it defines the localization lengths $\xi_g$, $\xi_e$ of Eq. (15).
    """

    Delta: Array
    Omega: Array
    J: Array = 1.0
    hopping: Array | None = None
    coupling: Array | None = None
    r2: Array | None = None

    @classmethod
    def folded_chain(cls, Delta, Omega, half_width: int, *, J=1.0) -> BosonImpurityModel:
        r"""Open chain of $2M + 1$ sites with the impurity at the center, folded to $M + 1$ even modes.

        The odd modes $(a_r - a_{-r})/\sqrt{2}$ decouple from the impurity and are empty in
        every bound state, so the even modes $c_0 = a_0$, $c_r = (a_r + a_{-r})/\sqrt{2}$
        carry the full problem; $c_r^\dagger c_r$ then counts the bosons at distance $r$.
        """
        n = half_width + 1
        hopping = lattice.even_folded_chain_hopping(half_width, J) + 2.0 * J * jnp.eye(n)
        r = jnp.arange(n, dtype=hopping.dtype)
        return cls(Delta, Omega, J, hopping, jnp.zeros(n).at[0].set(1.0), jnp.diag(r**2))

    @classmethod
    def periodic(cls, Delta, Omega, shape: tuple[int, ...], *, J=1.0) -> BosonImpurityModel:
        r"""Periodic hypercubic bath $\varepsilon_{\mathbf{k}} = 2J \sum_a (1 - \cos k_a)$ with the impurity on site 0."""
        lat = lattice.PeriodicLattice.hypercube(shape)
        hopping = lat.hopping_matrix(t=J) + 2.0 * len(shape) * J * jnp.eye(lat.n_sites)
        extent = jnp.asarray(shape)
        offset = jnp.asarray(lat.coords) % extent
        r2 = jnp.sum(jnp.minimum(offset, extent - offset) ** 2, axis=-1)
        return cls(Delta, Omega, J, hopping, jnp.zeros(lat.n_sites).at[0].set(1.0), jnp.diag(r2))


def single_particle_hamiltonian(model: BosonImpurityModel) -> Array:
    r"""One-excitation matrix $\mathcal{H}_0$ of Eq. (B6) on a finite bath, impurity first."""
    v = model.Omega * model.coupling
    corner = jnp.reshape(jnp.asarray(model.Delta, v.dtype), (1, 1))
    return jnp.block([[corner, v[None, :]], [v[:, None], model.hopping]])


def _bath(model: BosonImpurityModel):
    """Bath eigenvalues, couplings to them, and eigenvectors; `None` for the infinite chain."""
    if model.hopping is None:
        return None
    eps, modes = jnp.linalg.eigh(model.hopping)
    return eps, modes.T @ model.coupling, modes


def _resolvent(model: BosonImpurityModel, bath, z):
    r"""$G(z) = \langle\eta|(z - h)^{-1}|\eta\rangle$ for real $z$ outside the bath spectrum."""
    if bath is None:
        return jnp.sign(z - 2.0 * model.J) / jnp.sqrt(z * (z - 4.0 * model.J))
    eps, g, _ = bath
    return jnp.sum(g**2 / (z - eps))


def secular_f1(model: BosonImpurityModel, E) -> Array:
    r"""Single-excitation secular function $F_1(E) = E - \Delta - \Omega^2 G(E)$ of Eq. (4)."""
    return E - model.Delta - model.Omega**2 * _resolvent(model, _bath(model), E)


def chain_decay_factor(e, J=1.0) -> Array:
    r"""Decay factor $x \in (0, 1)$ of $(e - h)^{-1}\eta \propto x^{|j|}$ on the infinite chain, $x + 1/x = 2 - e/J$."""
    u = -e / J
    return 1.0 / (1.0 + 0.5 * u + jnp.sqrt(u + 0.25 * u * u))


class SingleExcitationBoundState(NamedTuple):
    r"""Lower bound state $|B_1\rangle$: energy $E_1 < 0$, impurity weight $u_e^2$, and bath localization length."""

    energy: Array
    impurity_weight: Array
    xi: Array


@jax.jit
def single_excitation_bound_state(model: BosonImpurityModel) -> SingleExcitationBoundState:
    r"""Bound state below the band with one excitation (Section III.A).

    On the infinite chain this is the root of $F_1$, bracketed between the bandless
    two-level energy $\tfrac{1}{2}(\Delta - \sqrt{\Delta^2 + 4\Omega^2})$, where
    $F_1 \le 0$, and a point below the band edge where the infrared divergence of $G$
    makes $F_1 > 0$. On a finite bath it is the lowest eigenvector of $\mathcal{H}_0$.
    """
    if model.hopping is not None:
        values, vectors = jnp.linalg.eigh(single_particle_hamiltonian(model))
        impurity, boson = vectors[0, 0], vectors[1:, 0]
        xi = jnp.sqrt(boson @ model.r2 @ boson / (boson @ boson))
        return SingleExcitationBoundState(values[0], impurity**2, xi)
    Delta, Omega, J = model.Delta, model.Omega, model.J
    lower = 0.5 * (Delta - jnp.sqrt(Delta**2 + 4.0 * Omega**2))
    upper = -jnp.minimum(J, Omega**4 / (8.0 * J * (jnp.abs(Delta) + J) ** 2))
    energy, _, _ = solvers.bracketed(lambda E: secular_f1(model, E), lower, upper, xtol=0.0)
    slope = jax.grad(lambda E: _resolvent(model, None, E))(energy)
    x = chain_decay_factor(energy, J)
    return SingleExcitationBoundState(
        energy, 1.0 / (1.0 - Omega**2 * slope), math.sqrt(2.0) * x / (1.0 - x * x)
    )


def jaynes_cummings_energy(N, Delta, Omega) -> Array:
    r"""Strong-coupling limit $E_N = \tfrac{1}{2}(\Delta - \sqrt{\Delta^2 + 4N\Omega^2})$ for $\Omega \gg |\Delta|, W$.

    It is the exact energy for a bath of zero bandwidth and a lower bound on $E_N$
    for every bath with $h \ge 0$.
    """
    return 0.5 * (Delta - jnp.sqrt(Delta**2 + 4.0 * N * Omega**2))


@jax.jit
def frohlich_bound_state_energy(model: BosonImpurityModel, N) -> Array:
    r"""Perturbative $E_N$ for $\Delta < 0$ (PG) or $\Delta$ above the band (PE), Appendix A.

    The Fröhlich transformation to first order in $\Omega$ leaves bosons that move in the
    rank-two potential
    $-\tfrac{\Omega^2}{2} (|\eta\rangle\langle\chi| + |\chi\rangle\langle\eta|)$,
    $|\chi\rangle = |\Delta - h|^{-1} |\eta\rangle$. With $E_1^s < 0$ its bound-state
    energy, $E_N = E_1 + (N - 1) E_1^s$ in PG and $E_N = N E_1^s$ in PE. On the infinite
    chain $E_1^s$ is the root of $\det \mathbf{M}^s$ (Eq. A5), written with $G$ as

    $$
    \Bigl[1 + \tfrac{s \Omega^2}{2} \tfrac{G(E) - G(\Delta)}{\Delta - E}\Bigr]^2
    - \tfrac{\Omega^4}{4} \frac{G(E)}{\Delta - E}
      \Bigl[\tfrac{G(E) - G(\Delta)}{\Delta - E} + G'(\Delta)\Bigr] = 0,
    \qquad s = \mathrm{sign}\,\Delta,
    $$

    and the search returns `NaN` where the determinant does not change sign on
    $(\Delta/2, 0)$ for PG or $(-\Delta, 0)$ for PE. On a finite bath it is the lowest
    eigenvalue of the potential problem.
    """
    Delta, half = model.Delta, 0.5 * model.Omega**2
    sign = jnp.sign(Delta)
    bath = _bath(model)
    if bath is None:
        G_Delta, dG_Delta = jax.value_and_grad(lambda z: _resolvent(model, None, z))(Delta)

        def determinant(E):
            G_E = _resolvent(model, None, E)
            cross = (G_E - G_Delta) / (Delta - E)
            return (1.0 + sign * half * cross) ** 2 - half**2 * G_E * (cross + dG_Delta) / (
                Delta - E
            )

        lower = jnp.where(Delta < 0, 0.5 * Delta, -Delta)
        upper = -1e-9 * model.Omega**4 / (Delta**2 * model.J)
        dressed, _, _ = solvers.bracketed(determinant, lower, upper, xtol=0.0)
    else:
        eps, g, _ = bath
        chi = g / jnp.abs(Delta - eps)
        potential = jnp.outer(g, chi)
        dressed = jnp.linalg.eigvalsh(jnp.diag(eps) - half * (potential + potential.T))[0]
    single = single_excitation_bound_state(model).energy
    return jnp.where(Delta < 0, single + (N - 1) * dressed, N * dressed)


# ---------------------------------------------------------------------------
# Two-collective-mode variational ansatz (Eqs. 11–14, Appendix C)
# ---------------------------------------------------------------------------


def _pole_basis(model: BosonImpurityModel, bath, e):
    r"""Overlap, bath-energy and $r^2$ matrices of $\phi_\mu = (e_\mu - h)^{-1}\eta / G(e_\mu)$.

    Each $\phi_\mu$ has $\langle\eta|\phi_\mu\rangle = 1$. On the infinite chain
    $\phi_\mu(j) = x_\mu^{|j|}$ and, with $p = x_\mu x_\nu$, the three matrices are
    $(1 + p)/(1 - p)$, $2J (1 - x_\mu)(1 - x_\nu)/(1 - p)$ and $2p(1 + p)/(1 - p)^3$.
    """
    if bath is None:
        u = -e / model.J
        root = jnp.sqrt(u + 0.25 * u * u)
        x = 1.0 / (1.0 + 0.5 * u + root)
        d = u / (root + 0.5 * u)  # 1 - x without cancellation
        p = x[:, None] * x[None, :]
        q = d[:, None] + d[None, :] - d[:, None] * d[None, :]  # 1 - p
        return (1.0 + p) / q, 2.0 * model.J * d[:, None] * d[None, :] / q, 2.0 * p * (1.0 + p) / q**3
    eps, g, modes = bath
    phi = g / (e[:, None] - eps)
    phi = phi / (phi @ g)[:, None]
    site = phi @ modes.T
    return phi @ phi.T, (phi * eps) @ phi.T, site @ model.r2 @ site.T


def _ansatz(params, model: BosonImpurityModel, bath, N, scale):
    r"""Energy of the ansatz at `params` $= (\ln|e_1|, \ln|e_2|, \theta)$, with its amplitudes and modes.

    The pair $(A, B)$ is the Cholesky-orthonormalized pole basis rotated by $\theta$, which
    covers every orthonormal pair in the span up to signs. Where the two pole modes
    overlap by more than $1 - 10^{-8}$ in squared cosine the orthonormalization loses the
    variational bound to rounding, so the energy is replaced there by a constant above
    every physical value and the minimizer backs away; pole energies are confined to
    $e^{\pm 40}$ `scale` for the same reason.
    """
    log_scale = jnp.log(scale)
    S, K, X = _pole_basis(model, bath, -jnp.exp(jnp.clip(params[:2], log_scale - 40.0, log_scale + 40.0)))
    resolved = S[0, 1] ** 2 < (1.0 - 1e-8) * S[0, 0] * S[1, 1]
    cos, sin = jnp.cos(params[2]), jnp.sin(params[2])
    rotation = jnp.array([[cos, -sin], [sin, cos]])
    factor = jnp.linalg.cholesky(jnp.where(resolved, S, jnp.eye(2, dtype=S.dtype)))
    C = solve_triangular(factor.T, rotation, lower=False)
    I_A, I_B = jnp.sum(C, axis=0)
    h = C.T @ K @ C
    root_N = jnp.sqrt(N)
    row_e = jnp.stack([jnp.asarray(model.Delta, h.dtype), root_N * model.Omega * I_A, model.Omega * I_B])
    row_A = jnp.stack([row_e[1], h[0, 0], root_N * h[0, 1]])
    row_B = jnp.stack([row_e[2], row_A[2], h[1, 1]])
    values, vectors = jnp.linalg.eigh(jnp.stack([row_e, row_A, row_B]))
    v = vectors[:, 0] * jnp.where(vectors[0, 0] < 0, -1.0, 1.0)
    ceiling = jnp.abs(model.Delta) + N * (jnp.abs(model.Omega) + 1e3 * scale)
    return jnp.where(resolved, (N - 1.0) * h[0, 0] + values[0], ceiling), (v, C, C.T @ X @ C)


def _screening_grid(scale) -> Array:
    """Trial parameters for `_ansatz`: pole energies from `1e-8 scale` to `20 scale`, twelve mixing angles."""
    log_poles = jnp.log(scale) + jnp.arange(-18.0, 4.0)
    first, second = jnp.triu_indices(log_poles.shape[0], k=1)
    angles = jnp.linspace(-0.5 * jnp.pi, 0.5 * jnp.pi, 12, endpoint=False)
    poles = jnp.stack([log_poles[first], log_poles[second]], axis=-1)
    return jnp.concatenate(
        [jnp.repeat(poles, angles.shape[0], axis=0), jnp.tile(angles, poles.shape[0])[:, None]], axis=-1
    )


@jax.jit(static_argnames=("n_starts", "max_steps"))
def variational_bound_state(
    model: BosonImpurityModel,
    N,
    *,
    starts: Array | None = None,
    n_starts: int = 4,
    gtol: float = 1e-13,
    max_steps: int = 300,
) -> SolveResult:
    r"""Minimize the ansatz energy over $(e_1, e_2)$ and the mode mixing angle.

    `gaussianx.minimizers.lbfgs_screened` evaluates the energy on a fixed grid of 2772
    parameter points and runs L-BFGS from the `n_starts` lowest of them. Passing `starts`
    (shape `(n, 3)`, rows $(\ln|e_1|, \ln|e_2|, \theta)$) replaces the grid and runs from
    every row. Pure, so `jax.vmap` over the leaves of `model` gives a parameter sweep.

    Returns
    -------
    SolveResult
        The selected L-BFGS run: parameters $(\ln|e_1|, \ln|e_2|, \theta)$ in `value`,
        $E_N = (N - 1) h_{AA} + \lambda_0$ (Eq. C1), an upper bound on the exact energy, in
        `objective`, and the largest energy-gradient component in `residual`. `aux` holds,
        besides the evaluation count of `lbfgs_screened`:

        - `"amplitudes"`: $(\alpha, \beta, \gamma)$ with $\alpha \ge 0$ and unit norm.
        - `"poles"`: $(e_1, e_2)$, both negative.
        - `"mode_coefficients"`: `C[mu, M]` expands $\varphi_M = \sum_\mu C_{\mu M} \phi_\mu$,
          $M \in (A, B)$, in $\phi_\mu = (e_\mu - h)^{-1}\eta / G(e_\mu)$, which is
          $x_\mu^{|j|}$ on the chain.
        - `"xi_g"`, `"xi_e"`: localization lengths of the bath in the $|g\rangle$ and
          $|e\rangle$ components (Eq. 15); $\xi_e$ is zero for $N = 1$.
        - `"correlation_eigenvalues"`: eigenvalues, descending, of
          $\langle a_j^\dagger a_m \rangle$ over the bath and the hard-core impurity (Eq. 16).
          Their sum is $N$; the ansatz has at most three.
    """
    bath = _bath(model)
    scale = model.J if bath is None else 0.25 * bath[0][-1]

    def energy(params):
        return _ansatz(params, model, bath, N, scale)[0]

    if starts is None:
        starts = _screening_grid(scale)
    else:
        n_starts = starts.shape[0]
    run = minimizers.lbfgs_screened(energy, starts, n_starts=n_starts, gtol=gtol, max_steps=max_steps)
    params = run.value
    value, ((alpha, beta, gamma), C, X) = _ansatz(params, model, bath, N, scale)

    root_N = jnp.sqrt(N)
    # One-body density matrix of the |g> component in the (A, B) basis, and of all of
    # |B_N> in the basis (hard-core impurity, A, B).
    n_g = jnp.array(
        [
            [N * beta**2 + (N - 1.0) * gamma**2, root_N * beta * gamma],
            [root_N * beta * gamma, gamma**2],
        ]
    )
    correlation = jnp.zeros((3, 3), n_g.dtype).at[1:, 1:].set(n_g)
    correlation = correlation.at[1, 1].add((N - 1.0) * alpha**2).at[0, 0].set(alpha**2)
    cross = alpha * jnp.stack([root_N * beta, gamma])
    correlation = correlation.at[0, 1:].set(cross).at[1:, 0].set(cross)
    return replace(
        run,
        objective=value,
        aux={
            **run.aux,
            "amplitudes": jnp.stack([alpha, beta, gamma]),
            "poles": -jnp.exp(params[:2]),
            "mode_coefficients": C,
            "xi_g": jnp.sqrt(jnp.sum(n_g * X) / jnp.trace(n_g)),
            "xi_e": jnp.sqrt(jnp.where(N > 1, X[0, 0], 0.0)),
            "correlation_eigenvalues": jnp.linalg.eigvalsh(correlation)[::-1],
        },
    )


# ---------------------------------------------------------------------------
# Exact references (Appendix B and diagonalization)
# ---------------------------------------------------------------------------


class ExactBoundState(NamedTuple):
    r"""Exact $N$-excitation ground state.

    `correlation_eigenvalues` are the eigenvalues, descending, of
    $\langle a_j^\dagger a_m \rangle$ over the hard-core impurity and all bath modes (Eq. 16).
    `residual` is the norm of $(H - E)|B_N\rangle$ in the $N$-excitation sector; check it
    after `exact_fock_bound_state`, which stops after a fixed number of products.
    """

    energy: Array
    impurity_occupation: Array
    xi_g: Array
    xi_e: Array
    correlation_eigenvalues: Array
    residual: Array


def _exact_bound_state(model, energy, correlation, excited, residual) -> ExactBoundState:
    """Observables from the one-body matrix of the state and that of the bath in its excited component."""

    def length(density):
        bosons = jnp.trace(density)  # zero in the excited component for N = 1, whose length is reported as zero
        return jnp.sqrt(jnp.sum(density * model.r2) / jnp.where(bosons > 0, bosons, 1.0))

    return ExactBoundState(
        energy=energy,
        impurity_occupation=correlation[0, 0],
        xi_g=length(correlation[1:, 1:] - excited),
        xi_e=length(excited),
        correlation_eigenvalues=jnp.linalg.eigvalsh(correlation)[::-1],
        residual=residual,
    )


def _two_excitation_pole(levels, weights):
    r"""Lowest root $E_2$ of $\Pi_{bb}(\omega) = \sum_{\lambda\lambda'} u_\lambda^2 u_{\lambda'}^2 / (\omega - E_\lambda - E_{\lambda'})$ (Eq. B13).

    $\Pi_{bb}$ falls from $+\infty$ to $-\infty$ between its two lowest poles $2E_0$ and
    $E_0 + E_1$, where $E_1$ is the next level with weight on the impurity. Since
    $|\Pi_{bb} - \text{pole term}| \le 1/(E_1 - E_0)$, the endpoints below have opposite signs.
    """
    coupled = (weights > 1e-20) & (jnp.arange(levels.shape[0]) > 0)
    first = jnp.argmin(jnp.where(coupled, levels, jnp.inf))
    gap = levels[first] - levels[0]
    pair_levels = levels[:, None] + levels[None, :]
    pair_weights = weights[:, None] * weights[None, :]
    energy, _, _ = solvers.bracketed(
        lambda w: jnp.sum(pair_weights / (w - pair_levels)),
        2.0 * levels[0] + 0.5 * weights[0] ** 2 * gap,
        levels[0] + levels[first] - 0.5 * weights[0] * weights[first] * gap,
        xtol=0.0,
    )
    return energy


@jax.jit
def exact_two_excitation_bound_state(model: BosonImpurityModel) -> ExactBoundState:
    r"""Exact $N = 2$ bound state on a finite bath from the hard-core $T$-matrix (Appendix B.1).

    With $E_\lambda$, $u_\lambda$ the eigenvalues of $\mathcal{H}_0$ and the impurity
    components of its eigenvectors, $E_2$ solves $\Pi_{bb}(E_2) = 0$ and the symmetric
    two-boson amplitude is
    $C_{\lambda\lambda'} \propto u_\lambda u_{\lambda'} / (E_2 - E_\lambda - E_{\lambda'})$,
    whose double-impurity component is $\Pi_{bb}(E_2) = 0$.
    """
    H0 = single_particle_hamiltonian(model)
    levels, vectors = jnp.linalg.eigh(H0)
    u = vectors[0]
    energy = _two_excitation_pole(levels, u**2)
    amplitude = jnp.outer(u, u) / (energy - levels[:, None] - levels[None, :])
    amplitude = vectors @ (amplitude / jnp.linalg.norm(amplitude)) @ vectors.T
    # The hard core projects the doubly occupied impurity out of the Schrödinger equation.
    defect = (H0 @ amplitude + amplitude @ H0 - energy * amplitude).at[0, 0].set(0.0)
    return _exact_bound_state(
        model,
        energy,
        2.0 * amplitude @ amplitude.T,
        2.0 * jnp.outer(amplitude[0, 1:], amplitude[0, 1:]),
        jnp.linalg.norm(defect),
    )


@jax.jit
def exact_three_excitation_energy(model: BosonImpurityModel) -> Array:
    r"""Exact $N = 3$ bound-state energy from $\det M(E_3) = 0$ (Eq. B22), where $E_3 < 2E_0 + E_1$.

    In the hard-core limit $T_2 = -1/\Pi_{bb}$ and

    $$
    M_{\lambda\lambda'}(\omega) = 2 u_{\lambda'}^2\,
      G_b(\omega - E_\lambda - E_{\lambda'})\, T_2(\omega - E_{\lambda'}) - \delta_{\lambda\lambda'},
    \qquad G_b(\omega) = \sum_\lambda \frac{u_\lambda^2}{\omega - E_\lambda}.
    $$

    Besides the eigenvalues of the hard-core problem, $\det M$ vanishes at every sum
    $E_a + E_b + E_c$ of three levels of $\mathcal{H}_0$, where a pole of $G_b$ cancels
    against the same pole of $\Pi_{bb}$. These zeros are not eigenvalues, and on a large
    bath they are dense above $2E_0 + E_1$. The root is therefore searched only between
    the pole of $T_2$ at $E_2 + E_0$ and $\min(E_2, 2E_0) + E_1$, an interval free of
    them, and the result is `NaN` when the bound state lies above it. That restricts the
    solver to parameters where three bosons bind more strongly than two independent
    single-excitation bound states ($\Delta > 0$ at weak coupling); use
    `exact_fock_bound_state` elsewhere.
    """
    levels, vectors = jnp.linalg.eigh(single_particle_hamiltonian(model))
    weights = vectors[0] ** 2
    dimer = _two_excitation_pole(levels, weights)
    pair_levels = levels[:, None] + levels[None, :]

    def determinant(w):
        G_b = jnp.sum(weights / (w - pair_levels[..., None] - levels), axis=-1)
        T_2 = -1.0 / (weights @ G_b)  # Pi_bb(w - E) = sum_l u_l^2 G_b(w - E_l - E)
        sign, log_abs = jnp.linalg.slogdet(2.0 * G_b * (weights * T_2) - jnp.eye(levels.shape[0]))
        return sign * jnp.exp(log_abs)

    lower = dimer + levels[0]
    upper = jnp.minimum(dimer, 2.0 * levels[0]) + levels[1]
    margin = 1e-7 * (upper - lower)
    energy, _, _ = solvers.bracketed(determinant, lower + margin, upper - margin, xtol=0.0)
    # Without a root the determinant is tiny at the upper end, where roundoff can flip its sign.
    return jnp.where(energy < upper - 2.0 * margin, energy, jnp.nan)


def effective_levels(model: BosonImpurityModel, energies: Array) -> BosonImpurityModel:
    r"""Bath of few levels that holds the bound states of `model`.

    In the eigenbasis of $h$ the commutator
    $[a_k, H] = \varepsilon_k a_k + \Omega\, \eta_k\, |g\rangle\langle e|$ gives for an eigenstate of $N$ excitations

    $$
    a_k |B_N\rangle = \Omega\, \eta_k\, (E_N - \varepsilon_k - H)^{-1}\, |g\rangle\langle e| B_N\rangle ,
    $$

    where $H$ acts on $N - 1$ excitations, whose lowest energy is $E_{N-1}$. The bosons of a bound state
    therefore occupy only modes $(e - h)^{-1} \eta$ with $e \le E_N - E_{N-1} < 0$. This function
    restricts the bath to the span of these modes at the given energies and returns it in the basis
    that diagonalizes the restricted $h$. An energy of the restricted model is an upper bound on that of
    `model`. On a grid whose energies double from the binding energy of the last boson to
    twice the bandwidth, it exceeds the exact one by about $10^{-9}$ of the binding energy.

    Parameters
    ----------
    model : BosonImpurityModel
        Infinite chain or finite bath.
    energies : Array
        Energies $e < 0$, shape `(n,)`.

    Returns
    -------
    BosonImpurityModel
        Model with $n$ levels. For every energy that adds no new mode, one level has the highest energy and
        does not couple to the impurity.
    """
    S, K, X = _pole_basis(model, _bath(model), jnp.asarray(energies))
    scale = 1.0 / jnp.sqrt(jnp.diagonal(S))
    levels, columns, active = generalized_eigh(
        scale[:, None] * K * scale, scale[:, None] * S * scale, rtol=1e-12
    )
    levels = jnp.where(active, levels, jnp.max(levels))
    modes = scale[:, None] * columns  # coefficients in the pole basis, whose functions are one at the impurity
    return replace(
        model, hopping=jnp.diag(levels), coupling=jnp.sum(modes, axis=0), r2=modes.T @ X @ modes
    )


def exact_fock_bound_state(
    model: BosonImpurityModel, N: int, *, factor: float = 2.0, tol: float = 1e-10, max_steps: int = 2000
) -> ExactBoundState:
    r"""Exact ground state of $N$ excitations by diagonalization of their sector.

    The infinite chain is replaced by its `effective_levels` at energies whose magnitudes grow by at most
    `factor` > 1 from one to the next. They begin at the smaller pole energy of `variational_bound_state` and
    end at eight times the larger of this energy and $J$; compare two factors to see the error. A finite bath is
    taken as it is, so reduce a long one with `effective_levels` first.
    The impurity is mode 0 of $L + 1$ boson modes, and the Hamiltonian
    $\sum_{ab} (\mathcal{H}_0)_{ab} b_a^\dagger b_b$
    acts on the states of $N$ bosons with at most one on the impurity
    (`gaussianx.fock.boson_sector_matvec`). `geometry.krylov.eigsh` starts from the signs of the ground
    state and is preconditioned with $1 / (H_{ss} - E_1)$, which is positive on these states because the energy
    $E_1$ of one excitation lies below $0$ and $\Delta$. It stops at residual norm `tol` or after about `max_steps`
    products; check `residual`. The basis tables are built on the host, so `N` and the number of levels are
    static.
    """
    if model.hopping is None:
        nearest = -float(variational_bound_state(model, float(N)).aux["poles"].max())
        highest = 8.0 * max(nearest, float(model.J))
        count = 1 + math.ceil(math.log(highest / nearest, factor))
        model = effective_levels(model, -jnp.geomspace(nearest, highest, count))
    H0 = single_particle_hamiltonian(model)
    tables = fock.boson_raising_tables(H0.shape[0], N)
    cap = np.full(H0.shape[0], N)
    cap[0] = 1
    matvec = fock.boson_sector_matvec(H0, tables, max_occupation=cap)
    impurity_below = tables.lower_occupations[0]
    impurity = np.zeros(tables.dimension, dtype=np.int8)
    impurity[tables.target[0]] = impurity_below + 1

    uncoupled = fock.boson_sector_matvec(jnp.diag(jnp.diagonal(H0)), tables)(jnp.ones(tables.dimension, H0.dtype))
    gaps = uncoupled - single_excitation_bound_state(model).energy
    gaps = jnp.maximum(gaps, 1e-12 * jnp.max(gaps))  # The smallest one can vanish at Omega = 0.
    # `matvec` gives zero on states with two or more bosons on the impurity. The shift keeps them above the ground
    # state, whose energy can be positive on a finite bath.
    forbidden = jnp.where(impurity > 1, jnp.max(uncoupled), 0.0)
    # `copysign` is not zero at Omega = 0, where the ground state may lie in either sector of the impurity.
    signs = np.select([impurity == 0, impurity == 1], [1.0, -np.copysign(1.0, float(model.Omega))], 0.0)
    result = eigsh(
        lambda v: matvec(v) + forbidden * v, signs / gaps, tol=tol, max_steps=max_steps, precondition=lambda v: v / gaps
    )
    energy, psi = result.value

    lowered = jnp.sqrt(1.0 + tables.lower_occupations) * psi[tables.target]  # b_m |psi> for every mode m
    excited = lowered[1:] * (impurity_below == 1)
    return _exact_bound_state(model, energy, lowered @ lowered.T, excited @ excited.T, result.residual)


__all__ = [
    "BosonImpurityModel",
    "ExactBoundState",
    "SingleExcitationBoundState",
    "chain_decay_factor",
    "effective_levels",
    "exact_fock_bound_state",
    "exact_three_excitation_energy",
    "exact_two_excitation_bound_state",
    "frohlich_bound_state_energy",
    "jaynes_cummings_energy",
    "secular_f1",
    "single_excitation_bound_state",
    "single_particle_hamiltonian",
    "variational_bound_state",
]
