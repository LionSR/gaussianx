r"""Equilibrium Hubbard states with spin-singlet pairing.

The sign convention is $H=h+u\sum_x n_{x\downarrow}n_{x\uparrow}$.
Include any external potential in the one-particle matrix. For the
uniform solvers the scalar potential enters with a plus sign. A staggered
particle-hole transformation on one spin maps the half-filled attractive
solution to the Néel solution for repulsion on a bipartite lattice.
"""

from __future__ import annotations

from decimal import Decimal
from itertools import product
from math import prod
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from .. import solvers
from ..driver.evolution import relax_stationary
from ..gaussian import fermions
from ..observable.mean_field import bcs_at_filling, bcs_at_potential, thermal_gap
from ..vqs import FermionGaussian


class Uniform(NamedTuple):
    r"""Extensive energies and entropy, per-spin density and gap."""

    energy: Array
    free_energy: Array
    entropy: Array
    density: Array
    gap: Array
    pairing: Array


def _occupations(xi, gap, beta):
    e = jnp.hypot(xi, gap)
    nonzero = jnp.where(e > 0, e, 1.0)
    scale = jnp.where(e > 0, jnp.tanh(0.5 * beta * nonzero) / nonzero, 0.0)
    return (1.0 - xi * scale) / 2, gap * scale / 2, e


def _observables(eps, u, mu, beta, n, f, e):
    density, anomalous = n.mean(), f.mean()
    energy = 2 * jnp.sum((eps + mu) * n) + eps.size * u * (density**2 + anomalous**2)
    entropy = 2 * jnp.sum(
        fermions.mode_entropy(jnp.where(jnp.isinf(beta), 0.0, beta) * e)
    )
    entropy = jnp.where(jnp.isinf(beta), 0.0, entropy)
    return Uniform(
        energy,
        energy - entropy / beta,
        entropy,
        density,
        abs(u * anomalous),
        2 * jnp.mean(f**2),
    )


@jax.jit
def uniform_bcs(
    eps: Array, u: float | Array, mu: float | Array, beta: float | Array = jnp.inf
) -> Uniform:
    r"""Solve the gap and number equations for a uniform attraction $u\leq0$.

    The potential is $+\mu N$. The one-particle spectrum of the hopping
    is inversion symmetric. The zero-temperature limit takes equal
    occupation on an exactly zero normal level. The reported pairing is
    the sum of squared anomalous matrix elements divided by the site count.
    """
    delta, density, _ = bcs_at_potential(eps, u, -mu, beta)
    xi = eps + mu + u * density
    # Avoid a spurious polarization from roundoff on a degenerate shell.
    xi = jnp.where(
        (u == 0) & jnp.isinf(beta) & (abs(xi) < 32 * jnp.finfo(eps.dtype).eps), 0.0, xi
    )
    return _observables(eps, u, mu, beta, *_occupations(xi, delta, beta))


@jax.jit
def half_filled_bcs(
    eps: Array, g: float | Array, beta: float | Array = jnp.inf
) -> Uniform:
    r"""Solve the scalar gap equation at $u=-g$, $\mu=g/2$ by bracketing.

    The bipartite spectrum is symmetric about zero. At $g=0$ take the
    unpaired state with half occupation on zero-energy levels.
    """
    delta = jnp.where(g > 0, thermal_gap(eps, g / 2, beta), 0.0)
    xi = jnp.where(abs(eps) < 32 * jnp.finfo(eps.dtype).eps, 0.0, eps)
    return _observables(eps, -g, g / 2, beta, *_occupations(xi, delta, beta))


class FixedFilling(NamedTuple):
    r"""Uniform Gaussian observables in the absence of a chemical potential."""

    energy: Array
    density: Array
    double_occupancy: Array
    pair_correlation: Array
    gap: Array


def momentum_observables(
    eps: Array, u: float | Array, n: Array, f: Array
) -> FixedFilling:
    r"""Total energy and local averages from spin-balanced momentum data.

    Use the periodic reciprocal grid with zero momentum first on each
    axis. Take both spin populations to have momentum distribution $n_k$
    and let $f_k=\langle c_{-k\downarrow}c_{k\uparrow}\rangle$.
    For the sum of all pair correlations divided by $V^2$, Wick's rule
    gives $C_p=|\bar f|^2+V^{-2}\sum_k n_k n_{-k}$. In an open shell
    the normal distribution need not be inversion symmetric.
    """
    if n.shape != eps.shape or f.shape != eps.shape:
        raise ValueError("Expected the same momentum grid for all three arrays.")
    rho = n.mean()
    amp = f.mean()
    weight = amp.real**2 + amp.imag**2
    d = rho**2 + weight
    e = 2 * jnp.sum(eps * n) + eps.size * u * d
    axes = tuple(range(n.ndim))
    opposite = jnp.roll(jnp.flip(n, axis=axes), 1, axis=axes)
    cp = weight + jnp.mean(n * opposite) / eps.size
    return FixedFilling(e, rho, d, cp, abs(u * amp))


@jax.jit
def fixed_filling(
    eps: Array, u: float | Array, rho: float | Array
) -> tuple[FixedFilling, Array]:
    r"""Uniform paired or normal state at a prescribed mean density per spin.

    Use $u\leq 0$ and $0<\rho<1$. The second output is the potential
    $\mu$ in $H+\mu N$ for the imaginary-time equation. The first output
    excludes this term. At zero interaction occupy a set of plane waves
    when the number per spin is integral. A fractional particle count
    requires a paired state on the open shell.
    """
    u = jnp.asarray(u, dtype=eps.dtype)
    rho = jnp.asarray(rho, dtype=eps.dtype)
    gap, nu = jax.lax.cond(
        u < 0,
        lambda: bcs_at_filling(eps.reshape(-1), u, rho),
        lambda: (jnp.zeros_like(u), jnp.zeros_like(u)),
    )

    def paired():
        n, f, _ = _occupations(eps - nu, gap, jnp.inf)
        return n, f, nu

    def sea():
        e = eps.reshape(-1)
        order = jnp.argsort(e)
        count = rho * e.size
        k = jnp.rint(count).astype(jnp.int32)
        integer = abs(count - k) < 32 * jnp.finfo(e.dtype).eps * e.size
        level = e[order[jnp.floor(count).astype(jnp.int32)]]
        full = jnp.zeros_like(e).at[order].set((jnp.arange(e.size) < k).astype(e.dtype))
        shell = abs(e - level) < 64 * jnp.finfo(e.dtype).eps * jnp.maximum(
            1, abs(e).max()
        )
        below = (e < level) & ~shell
        share = (count - below.sum()) / shell.sum()
        occ = jnp.where(integer, full, below + share * shell).reshape(eps.shape)
        edge = jnp.where(integer, (e[order[k]] + e[order[k - 1]]) / 2, level)
        return (
            occ,
            jnp.sqrt(jnp.maximum(0, occ * (1 - occ))),
            jnp.where(u < 0, nu, edge),
        )

    n, f, nu = jax.lax.cond(gap > 0, paired, sea)
    return momentum_observables(eps, u, n, f), -nu - u * rho


def _angle_rhs(theta, eps, u, mu):
    sin, cos = jnp.sin(theta), jnp.cos(theta)
    delta = -0.5 * u * sin.mean()
    xi = eps + mu + u * (1 - cos.mean()) / 2
    return 2 * (delta * cos - xi * sin)


@jax.jit
def uniform_descent(
    eps: Array,
    u: float | Array,
    mu: float | Array,
    initial_gap: float | Array,
    *,
    dt: float = 0.02,
    tol: float = 1.0e-10,
    max_steps: int = 40000,
):
    r"""Relax a pure uniform singlet state by imaginary-time evolution.

    With $n_k=(1-\cos\theta_k)/2$ and $f_k=\sin\theta_k/2$, the projected
    equation is $\dot\theta_k=2(\Delta\cos\theta_k-\xi_k\sin\theta_k)$,
    where $\xi_k=\varepsilon_k+\mu+u\bar n$ and $\Delta=-u\bar f$.
    The angular parametrization preserves purity. Use a nonzero seed gap
    to test the instability of a normal state towards pairing. The
    residual is the maximum absolute angular velocity.
    """
    theta = jnp.arctan2(initial_gap, eps + mu + u / 2)
    theta, steps, residual = relax_stationary(
        _angle_rhs, theta, eps, dt, tol, max_steps, u, mu
    )
    observations = _observables(
        eps,
        u,
        mu,
        jnp.inf,
        (1 - jnp.cos(theta)) / 2,
        jnp.sin(theta) / 2,
        jnp.zeros_like(eps),
    )
    return solvers.SolveResult(
        theta, residual, steps, residual <= tol, observations.energy, aux=observations
    )


def half_filled_update(
    eps: Array, g: float | Array, beta: float | Array, gap: float | Array
) -> tuple[Array, Array]:
    r"""One Gibbs update of the gap at half filling, with momentum amplitudes.

    For a bipartite spectrum and $u=-g$ return $g\langle f_k\rangle$
    and $f_k=\Delta\tanh(\beta E_k/2)/(2E_k)$ at the *input* gap.
    A single update need not satisfy the self-consistency equation.
    """
    f = _occupations(eps, gap, beta)[1]
    return g * jnp.mean(f), f


def neel_opposite_spin(f: Array, direction: float | Array) -> Array:
    r"""Opposite-spin densities from the particle–hole dual of a BCS state.

    The real singlet amplitudes $f_k$ are given on an unshifted periodic
    momentum grid on a bipartite hypercubic lattice at half filling.
    Write $F_r$ for their inverse Fourier transform, $m=2 F_0$ and $z$
    for the projection of the Néel axis on the measurement axis.
    Taking the origin on the positive sublattice and applying Wick's rule,
    $$
    \langle n_{0\uparrow}n_{r\downarrow}\rangle
    =\frac{(1+m z)(1-(-1)^{\sum_j r_j}m z)}4
      -(1-z^2)|F_r|^2 .
    $$
    The exchange term is essential, including at the origin where the
    double occupancy is independent of the direction.
    """
    if not f.ndim or any(n % 2 for n in f.shape):
        raise ValueError("Expected a periodic momentum grid with even side lengths.")
    pair = jnp.fft.ifftn(f)
    parity = 1 - 2 * (jnp.indices(f.shape).sum(axis=0) % 2)
    mz = 2 * pair.ravel()[0].real * direction
    return (1 + mz) * (1 - parity * mz) / 4 - (1 - direction**2) * (
        pair.real**2 + pair.imag**2
    )


@jax.jit
def half_filled_gibbs(
    eps: Array,
    g: float | Array,
    beta: float | Array,
    initial_gap: float | Array,
    *,
    mixing: float = 1.0,
    tol: float = 1.0e-12,
    max_steps: int = 200000,
):
    r"""Iterate the Gibbs equation at half filling for $u=-g<0$.

    Return the gap as the solution and the unshifted thermodynamics
    at $\mu=g/2$ as auxiliary data. For an even bipartite spectrum,
    $\bar n=1/2$ at every iteration. Reflection of $\varepsilon$ therefore
    reduces the fixed point to one real scalar. The normal solution is
    stationary even below the critical temperature. Start the iteration
    with a positive gap when approaching the transition from below.
    """

    def mapping(gap):
        return half_filled_update(eps, g, beta, gap)[0]

    initial = jnp.asarray(initial_gap, dtype=eps.dtype)
    sol = solvers.fixed_point(
        mapping, initial, mixing=mixing, tol=tol, max_steps=max_steps
    )
    obs = _observables(eps, -g, g / 2, beta, *_occupations(eps, sol.value, beta))
    return solvers.SolveResult(
        sol.value, sol.residual, sol.steps, sol.converged, obs.free_energy, aux=obs
    )


def singlet_fields(block: Array) -> Array:
    r"""Local density per spin and anomalous amplitude of a real singlet."""
    V = block.shape[-1] // 2
    return jnp.stack([jnp.diag(block[V:, V:]), jnp.diag(block[:V, V:])])


def singlet_block(
    h: Array, u: float | Array, fields: Array, beta: float | Array = jnp.inf
) -> Array:
    r"""One Gibbs update for a real singlet in an inhomogeneous potential.

    Here $h$ is real symmetric and the rows of the input are
    $\langle n_{i\uparrow}\rangle=\langle n_{i\downarrow}\rangle$
    and $\langle c_{i\downarrow}c_{i\uparrow}\rangle$. In the spin block
    the diagonal and off-diagonal fields are $h+u\mathrm{diag}(n)$ and
    $-u\mathrm{diag}(f)$ respectively. At zero temperature project onto
    the positive quasiparticle levels, assuming a gap at zero.
    """
    if h.ndim != 2 or h.shape[0] != h.shape[1] or fields.shape != (2, len(h)):
        raise ValueError("Expected square hopping and two fields per site.")
    if jnp.iscomplexobj(h) or jnp.iscomplexobj(fields):
        raise ValueError("The reduced singlet equation requires real input.")
    xi = h + jnp.diag(u * fields[0])
    d = jnp.diag(-u * fields[1])
    K = jnp.block([[xi, d], [d, -xi]])
    return jax.lax.cond(
        jnp.isinf(beta),
        lambda: FermionGaussian.ground_state_bdg(K).Gamma_f,
        lambda: fermions.thermal_covariance(beta * K),
    )


@jax.jit
def singlet_gibbs(
    h: Array,
    u: float | Array,
    fields: Array,
    beta: float | Array = jnp.inf,
    *,
    mixing: float = 0.75,
    tol: float = 1.0e-10,
    max_steps: int = 4000,
    centre: Array | None = None,
    potential: float | Array = 0.0,
    gain: float = 1.0,
):
    r"""Solve the local Hartree and pairing equations by damped iteration.

    The result contains the spin block and the scalar potential added to
    $h$. By default the potential is held fixed. Otherwise use a
    normalized weight vector $w$ on the sites to solve the additional
    equation $2\sum_i w_i n_i=1$ by feedback on the common potential. Its
    sign is positive in the Hamiltonian. Check both the density error and
    the field residual, and compare competing stationary states when the
    solution depends on the initial fields.
    """
    eye = jnp.eye(len(h), dtype=h.dtype)

    def correction(state):
        f, mu = state
        G = singlet_block(h + mu * eye, u, f, beta)
        new = singlet_fields(G)
        density_error = (
            2 * jnp.dot(centre, new[0]) - 1
            if centre is not None
            else jnp.zeros_like(mu)
        )
        change = new - f
        return (
            (change, gain * density_error),
            jnp.maximum(jnp.max(abs(change)), abs(density_error)),
            G,
        )

    initial = (fields, jnp.asarray(potential, dtype=h.dtype))
    sol = solvers.damped_iteration(
        correction, initial, mixing=mixing, tol=tol, max_steps=max_steps
    )
    return solvers.SolveResult(
        sol.aux,
        sol.residual,
        sol.steps,
        sol.converged,
        aux=dict(potential=sol.value[1], fields=sol.value[0]),
    )


class GaussianBounds(NamedTuple):
    r"""Outward bounds for the total minimum and its mean double occupancy."""

    energy_lower: Decimal
    energy_upper: Decimal
    double_lower: Decimal
    double_upper: Decimal


def attractive_gaussian_bounds(
    shape: tuple[int, ...],
    pairs: int,
    attraction: str,
    *,
    potential: str,
    gap: str,
) -> GaussianBounds:
    r"""Enclose the global Gaussian minimum on a periodic attractive lattice.

    Fix $\langle N\rangle=2m$ and write $H=K-g\sum_x n_{x\downarrow}n_{x\uparrow}$
    with nearest-neighbour hopping one, counting both directions on an axis
    of length two. The bound includes mixed states, nonuniform densities,
    spin mixing and anomalous averages. It does not impose an exact number
    of particles on each component of the state.

    The occupation of each momentum pair is $p_k=(n_{k\uparrow}
    +n_{-k\downarrow})/2$. Wick's identity, Parseval and the row bounds
    of the generalized one-body density matrix give

    $$
    \langle H\rangle\ge 2\sum_k\epsilon_k p_k-gm^2/V
       -g\bigg(\sum_k\sqrt{p_k(1-p_k)}\bigg)^2/V.
    $$

    A product of aligned pairs attains the right side for every feasible
    $p$. Weighted Cauchy–Schwarz bounds the last term from below by a
    separable quadratic. The interval calculation uses the optional
    `certify` extra and rounds the endpoints outwards to 14 decimal places.

    Parameters
    ----------
    shape
        Periods of the lattice, each at least two.
    pairs
        Integer $m$, between zero and the site count $V$.
    attraction
        Positive $g$ as a decimal string.
    potential, gap
        Decimal guesses for the coefficient of $+N$ in the auxiliary
        Hamiltonian and for the gap. These choose $\nu$ and the weights. Poor
        guesses can widen the bounds without invalidating them.

    Returns
    -------
    GaussianBounds
        Bounds on the minimum total energy and on the double occupancy
        per site of any minimizer.
    """
    from flint import arb, ctx

    volume = prod(shape)
    if not shape or min(shape) < 2:
        raise ValueError("Each axis must have length at least two.")
    if not isinstance(pairs, int) or not 0 <= pairs <= volume:
        raise ValueError("The pair count must be an integer in [0, V].")
    values = tuple(Decimal(s) for s in (attraction, potential, gap))
    if not all(x.is_finite() for x in values) or values[0] <= 0 or values[2] < 0:
        raise ValueError("Require finite inputs with g > 0 and gap >= 0.")

    def endpoint(z, up):
        scaled = z * 10**14
        integer = scaled.upper().ceil() if up else scaled.lower().floor()
        return Decimal(f"{int(integer.unique_fmpz())}e-14")

    with ctx.workprec(192):
        g, mu, delta = (arb(str(v)) for v in values)
        # Exact crystal momenta. Repeated energies keep their multiplicities.
        axes = [[-2 * (arb(2 * j) / n).cos_pi() for j in range(n)] for n in shape]
        energies = [sum(t) for t in product(*axes)]
        nu = g * pairs / volume - mu
        xi = [e - nu for e in energies]
        radii = [(e * e + delta * delta).sqrt() for e in xi]
        weights = [1 / r if r > 0 else arb(1) for r in radii]
        factor = g * sum(weights) / volume
        a = [factor / w for w in weights]
        x = [(arb(1) / 2 - e / c).max(arb(0)).min(arb(1)) for e, c in zip(xi, a)]
        constant = -g * pairs**2 / volume
        lower = (
            constant
            + 2 * nu * pairs
            + sum(2 * e * t - c * t * (1 - t) for e, c, t in zip(xi, a, x))
        )

        # A feasible product state. Integer arithmetic enforces sum q = m
        # even when the guessed chemical potential misses the target.
        scale = 1 << 72
        counts = [
            max(0, min(scale, int((t.mid() * scale).floor().unique_fmpz()))) for t in x
        ]
        deficit = pairs * scale - sum(counts)
        for i in sorted(range(volume), key=counts.__getitem__, reverse=deficit < 0):
            if not deficit:
                break
            change = min(scale - counts[i], max(-counts[i], deficit))
            counts[i] += change
            deficit -= change
        if deficit:
            raise ArithmeticError("Could not impose the number constraint.")
        norm = sum(arb(n * (scale - n)).sqrt() for n in counts) / scale
        upper = (
            constant
            + 2 * sum(e * n for e, n in zip(energies, counts)) / scale
            - g * norm * norm / volume
        )

        # Completing the square gives sum a_k (p_k - x_k)^2 <= U - L.
        kinetic = 2 * nu * pairs + 2 * sum(e * t for e, t in zip(xi, x))
        radius = (
            (upper - lower).upper() * sum(4 * e * e / c for e, c in zip(xi, a)).upper()
        ).sqrt()
        d_lo = (kinetic - radius - upper) / (g * volume)
        d_hi = (kinetic + radius - lower) / (g * volume)
        return GaussianBounds(
            endpoint(lower, False),
            endpoint(upper, True),
            endpoint(d_lo, False),
            endpoint(d_hi, True),
        )
