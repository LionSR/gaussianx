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

from .. import minimizers, solvers
from .._compat import replace
from ..gaussian import fermions
from ..geometry.tangent import symmetric_function
from ..observable.mean_field import bcs_at_filling, bcs_at_potential, bcs_occupations, thermal_gap
from ..vqs import CollinearGeminals


class ExactGHFTResult(NamedTuple):
    r"""Homogeneous Hubbard solution with total energies and entropy in nats.

    The density is per spin. Pairing is twice the mean squared anomalous
    amplitude in momentum space. The Néel branch has no pairing.
    """

    energy: Array | float
    free_energy: Array | float
    n_per_spin: Array | float
    gap: Array | float
    pairing: Array | float
    entropy: Array | float

    @property
    def density(self):
        """Mean number per site and spin."""
        return self.n_per_spin


def _level_tolerance(eps):
    """Roundoff in a level scales with the band, including for a flat zero band."""
    return 32 * jnp.finfo(eps.dtype).eps * jnp.max(jnp.abs(eps))


def _free_levels(eps, xi, u, beta):
    shell = (u == 0) & jnp.isinf(beta) & (jnp.abs(xi) <= _level_tolerance(eps))
    return jnp.where(shell, 0.0, xi)


def _observables(eps, u, mu, beta, n, f, e):
    density, anomalous = n.mean(), f.mean()
    energy = 2 * jnp.sum((eps + mu) * n) + eps.size * u * (density**2 + anomalous**2)
    if e is None:
        # A pure angular state has no thermal mode occupations.
        entropy = jnp.zeros_like(energy)
    else:
        # A Gibbs state retains half occupation of a zero mode as beta grows.
        zero_temperature = jnp.isinf(beta)
        mode = fermions.mode_entropy(jnp.where(zero_temperature, 0.0, beta) * e)
        entropy = 2 * jnp.sum(jnp.where(zero_temperature & (e > 0), 0.0, mode))
    return ExactGHFTResult(
        energy=energy,
        free_energy=energy - entropy / beta,
        n_per_spin=density,
        gap=abs(u * anomalous),
        pairing=2 * jnp.mean(f**2),
        entropy=entropy,
    )


@jax.jit
def uniform_bcs(
    eps: Array, u: float | Array, mu: float | Array, beta: float | Array = jnp.inf
) -> ExactGHFTResult:
    r"""Solve the gap and number equations for a uniform attraction $u\leq0$.

    The potential is $+\mu N$. The one-particle spectrum of the hopping
    is inversion symmetric. The zero-temperature limit takes equal
    occupation on an exactly zero normal level. The reported pairing is
    the sum of squared anomalous matrix elements divided by the site count.
    """
    delta, density, _ = bcs_at_potential(eps, u, -mu, beta)
    xi = _free_levels(eps, eps + mu + u * density, u, beta)
    return _observables(eps, u, mu, beta, *bcs_occupations(xi, delta, beta))


@jax.jit
def half_filled_bcs(
    eps: Array, g: float | Array, beta: float | Array = jnp.inf
) -> ExactGHFTResult:
    r"""Solve the gap equation for $u=-g$ and potential $+\mu N$ with $\mu=g/2$.

    The bipartite spectrum is symmetric about zero. At $g=0$ take the
    unpaired state with half occupation on zero-energy levels. Each
    such level contributes $2\ln 2$ to the entropy including spin.
    """
    delta = jnp.where(g > 0, thermal_gap(eps, g / 2, beta), 0.0)
    xi = _free_levels(eps, eps, -g, beta)
    return _observables(eps, -g, g / 2, beta, *bcs_occupations(xi, delta, beta))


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


class FillingModes(NamedTuple):
    r"""Momentum occupations, pair amplitudes and the two scalar equations.

    The dispersion relative to the effective potential is $\epsilon_k-\nu$.
    The gap is nonnegative. At zero gap the stationarity condition on the
    gap is a one-sided inequality.
    """

    occupation: Array
    pair: Array
    nu: Array
    gap: Array
    residual: Array


@jax.jit
def filling_modes(eps: Array, u: float | Array, rho: float | Array) -> FillingModes:
    r"""Solve the uniform attractive problem at fixed mean density per spin.

    Use $u\le 0$ and $0<\rho<1$. When $u=0$, an integer particle count
    gives a determinant. A fractional count gives a pure paired state on
    the partially filled shell. For $u<0$ put
    $R=\frac{|u|}{2}\langle[(\epsilon_k-\nu)^2+\Delta^2]^{-1/2}\rangle_k-1$.
    The residual is the maximum of the number error per spin and site
    and either $|R|$ for $\Delta>0$ or $\max(R,0)$ for $\Delta=0$.
    A zero gap also requires the Fermi level to give the prescribed count.
    """
    u = jnp.asarray(u, dtype=eps.dtype)
    rho = jnp.asarray(rho, dtype=eps.dtype)
    # Resolve displacements much smaller than the absolute Fermi energy.
    # Subtract a level before solving and restore it only for the output.
    e = eps.reshape(-1)
    order = jnp.argsort(e)
    count = rho * e.size
    level = e[order[jnp.floor(count).astype(jnp.int32)]]
    origin = jnp.where(u < 0, level, 0)
    shifted = eps - origin
    gap, nu = jax.lax.cond(
        u < 0,
        lambda: bcs_at_filling(shifted.reshape(-1), u, rho),
        lambda: (jnp.zeros_like(u), jnp.zeros_like(u)),
    )

    def paired():
        n, f, _ = bcs_occupations(shifted - nu, gap, jnp.inf)
        return n, f, nu

    def sea():
        k = jnp.rint(count).astype(jnp.int32)
        integer = abs(count - k) < 32 * jnp.finfo(e.dtype).eps * e.size
        full = jnp.zeros_like(e).at[order].set((jnp.arange(e.size) < k).astype(e.dtype))
        shell = abs(e - level) <= 2 * _level_tolerance(e)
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
    energy = jnp.hypot(shifted - nu, gap)
    # The free determinant can occupy only part of a degenerate shell.
    # An attractive normal state at such a level is unstable.
    denom = jnp.where(u < 0, energy, 1)
    r = (-u / 2) * jnp.mean(1 / denom) - 1
    gap_error = jnp.where(gap > 0, abs(r), jnp.maximum(r, 0))
    occupied = jnp.where((gap == 0) & (u < 0), (shifted < nu).astype(eps.dtype), n)
    residual = jnp.maximum(abs(occupied.mean() - rho), gap_error)
    finite = jnp.isfinite(nu) & jnp.isfinite(gap) & (gap >= 0)
    return FillingModes(n, f, nu + origin, gap, jnp.where(finite, residual, jnp.inf))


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
    modes = filling_modes(eps, u, rho)
    obs = momentum_observables(eps, u, modes.occupation, modes.pair)
    return obs, -modes.nu - u * rho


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

    The potential is $+\mu N$. With $n_k=(1-\cos\theta_k)/2$ and $f_k=\sin\theta_k/2$, the projected
    equation is $\dot\theta_k=2(\Delta\cos\theta_k-\xi_k\sin\theta_k)$,
    where $\xi_k=\varepsilon_k+\mu+u\bar n$ and $\Delta=-u\bar f$.
    The angular parametrization preserves purity. Use a nonzero seed gap
    to test the instability of a normal state towards pairing. The
    residual is the maximum absolute angular velocity.
    """
    theta = jnp.arctan2(initial_gap, eps + mu + u / 2)

    def observables(x):
        return _observables(
            eps, u, mu, jnp.inf, (1 - jnp.cos(x)) / 2, jnp.sin(x) / 2, None
        )

    problem = replace(
        minimizers.ManifoldProblem.from_state(lambda x: observables(x).energy, theta),
        flow_fn=lambda x: _angle_rhs(x, eps, u, mu),
    )
    result = minimizers.minimize(
        problem, theta, minimizers.ImaginaryTimeFlow(dt, tol, max_steps)
    )
    return replace(result, aux=observables(result.value))


def half_filled_update(
    eps: Array, g: float | Array, beta: float | Array, gap: float | Array
) -> tuple[Array, Array]:
    r"""One Gibbs update of the gap at half filling, with momentum amplitudes.

    For a bipartite spectrum and $u=-g$ return $g\langle f_k\rangle$
    and $f_k=\Delta\tanh(\beta E_k/2)/(2E_k)$ at the *input* gap.
    A single update need not satisfy the self-consistency equation.
    """
    f = bcs_occupations(eps, gap, beta)[1]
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
    with potential $+\mu N$ at $\mu=g/2$. For an even bipartite spectrum,
    $\bar n=1/2$ at every iteration. Reflection of $\varepsilon$ therefore
    reduces the fixed point to one real scalar. The normal solution is
    stationary even below the critical temperature. Start the iteration
    with a positive gap when approaching the transition from below.

    Use this iteration to measure the dependence on the initial field or
    the number of Gibbs updates near the transition. For the equilibrium
    state alone, `half_filled_bcs` brackets the nonzero root directly.
    """

    def mapping(gap):
        return half_filled_update(eps, g, beta, gap)[0]

    initial = jnp.asarray(initial_gap, dtype=eps.dtype)
    sol = solvers.fixed_point(
        mapping, initial, mixing=mixing, tol=tol, max_steps=max_steps
    )
    xi = _free_levels(eps, eps, -g, beta)
    obs = _observables(eps, -g, g / 2, beta, *bcs_occupations(xi, sol.value, beta))
    return solvers.SolveResult(
        sol.value, sol.residual, sol.steps, sol.converged, obs.free_energy, aux=obs
    )


def singlet_fields(block: Array) -> Array:
    r"""Local density per spin and anomalous amplitude of a real singlet."""
    V = block.shape[-1] // 2
    return jnp.stack([jnp.diag(block[V:, V:]), jnp.diag(block[:V, V:])])


def _gibbs_weight(energy, beta):
    cold = jnp.isinf(beta)
    scaled = jnp.where(cold, 0.0, beta) * energy
    return jnp.where(cold, (1 + jnp.sign(energy)) / 2, jax.nn.sigmoid(scaled))


@jax.jit
def singlet_block(
    h: Array, u: float | Array, fields: Array, beta: float | Array = jnp.inf
) -> Array:
    r"""One Gibbs update for a real singlet in an inhomogeneous potential.

    Here $h$ is real symmetric and the rows of the input are
    $\langle n_{i\uparrow}\rangle=\langle n_{i\downarrow}\rangle$
    and $\langle c_{i\downarrow}c_{i\uparrow}\rangle$. In the spin block
    the diagonal and off-diagonal fields are $h+u\mathrm{diag}(n)$ and
    $-u\mathrm{diag}(f)$ respectively. At zero temperature project onto
    the positive quasiparticle levels. An exactly zero level has weight
    one half in the Gibbs limit. The derivative requires a gap about
    zero at zero temperature. Repeated levels away from this cut are
    permitted.
    """
    if h.ndim != 2 or h.shape[0] != h.shape[1] or fields.shape != (2, len(h)):
        raise ValueError("Expected square hopping and two fields per site.")
    if jnp.iscomplexobj(h) or jnp.iscomplexobj(fields):
        raise ValueError("The reduced singlet equation requires real input.")
    xi = h + jnp.diag(u * fields[0])
    d = jnp.diag(-u * fields[1])
    K = jnp.block([[xi, d], [d, -xi]])
    return symmetric_function(_gibbs_weight, K, beta)[1]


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


def _endpoint(z, up):
    """Round a real ball outwards to fourteen decimal places."""
    scaled = z * 10**14
    integer = scaled.upper().ceil() if up else scaled.lower().floor()
    return Decimal(f"{int(integer.unique_fmpz())}e-14")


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
    double_bonds: bool = False,
) -> GaussianBounds:
    r"""Enclose the global Gaussian minimum on a periodic attractive lattice.

    Fix $\langle N\rangle=2m$ and write $H=K-g\sum_x n_{x\downarrow}n_{x\uparrow}$
    with nearest-neighbour hopping one. A periodic axis of length two
    has one bond by default. The bound includes mixed states, nonuniform densities,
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
    double_bonds
        With `True` count the two coincident neighbours on a length-two
        axis separately. Use the same convention for the trial dispersion.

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

    with ctx.workprec(192):
        g, mu, delta = (arb(str(v)) for v in values)
        # Exact crystal momenta. Repeated energies keep their multiplicities.
        axes = [
            [-(2 if n > 2 or double_bonds else 1) * (arb(2 * j) / n).cos_pi() for j in range(n)]
            for n in shape
        ]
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
            _endpoint(lower, False),
            _endpoint(upper, True),
            _endpoint(d_lo, False),
            _endpoint(d_hi, True),
        )


class TrapBounds(NamedTuple):
    r"""Outward bounds for a Gaussian minimum at fixed external potential.

    The energy includes the external potential. Pairing is the squared
    Frobenius norm of the anomalous matrix divided by the mean number.
    The gap is a bound for the one-body Bogoliubov operator. The residual
    and derivative refer to the real density and pair fields in Euclidean norm.
    """

    energy_lower: Decimal
    energy_upper: Decimal
    number_lower: Decimal
    number_upper: Decimal
    pairing_lower: Decimal
    pairing_upper: Decimal
    gap_lower: Decimal
    residual_upper: Decimal
    derivative_upper: Decimal


def _frob_bound(matrix):
    """Frobenius norm bound, also for entries whose balls contain zero."""
    from flint import arb

    return sum((t.abs_upper() ** 2 for t in matrix.entries()), arb(0)).sqrt().upper()


def _real_inputs(h, attraction, data, *, pair):
    """Validate a real one-particle matrix and trial fields as decimals."""
    from decimal import InvalidOperation

    import numpy as np

    H, z = np.asarray(h, dtype=object), np.asarray(data, dtype=object)
    if H.ndim != 2 or not len(H) or H.shape[0] != H.shape[1]:
        raise ValueError("Require a nonempty square matrix.")
    if z.shape != ((2, len(H)) if pair else (len(H),)):
        raise ValueError("The size of the fields must agree with the matrix.")
    try:
        H, z = (
            np.vectorize(lambda a: Decimal(str(a)), otypes=[object])(m) for m in (H, z)
        )
        g = Decimal(str(attraction))
    except InvalidOperation as exc:
        raise ValueError("Input must consist of real numbers.") from exc
    if (
        not all(a.is_finite() for a in (*H.flat, *z.flat, g))
        or g <= 0
        or not np.array_equal(H, H.T)
    ):
        raise ValueError(
            "Require real symmetric h, finite fields and positive attraction."
        )
    return H, g, z


def _spectrum(matrix):
    """Bound the defect relative to an exactly orthogonal diagonalization."""
    import numpy as np
    from flint import arb, arb_mat

    values, columns = np.linalg.eigh(np.asarray(matrix.tolist(), dtype=float))
    if not (
        np.all(np.isfinite(values))
        and np.all(np.isfinite(columns))
        and np.all(np.diff(values) >= 0)
    ):
        raise ArithmeticError("No ordered finite trial spectrum.")
    eigen = [arb(float(v)) for v in values]
    basis = arb_mat(columns.tolist())
    eye = arb_mat(np.eye(len(values)).tolist())
    eta = _frob_bound(basis.transpose() * basis - eye)
    if not eta < 1:
        raise ArithmeticError("The approximate eigenbasis is singular.")
    change = eta * (2 + eta)
    diagonal = arb_mat(np.diag(values).tolist())
    eps = _frob_bound(matrix - basis * diagonal * basis.transpose()) + change * max(
        abs(v) for v in eigen
    )
    d = min(abs(v) for v in eigen)
    if not d > eps:
        raise ArithmeticError("No spectral separation at zero.")
    return eigen, basis, columns, d, eps, change, eta


def _gram_bound(gram):
    """Propose an upper bound and verify it after a change of basis."""
    import numpy as np
    from flint import arb, arb_mat

    mid = np.asarray(gram.tolist(), dtype=float)
    eye = np.eye(len(mid))
    s = float(np.linalg.eigvalsh(mid)[-1]) + 1e-6
    factor = np.linalg.cholesky(s * eye - mid)
    change = arb_mat(np.linalg.solve(factor, eye).tolist())
    unit = arb_mat(eye.tolist())
    defect = unit - change * (unit * arb(s) - gram) * change.transpose()
    if not _frob_bound(defect) < 1:
        raise ArithmeticError("Could not verify the Gram matrix bound.")
    return arb(s)


def _response_bound(basis, eigen, g):
    r"""Bound the Gram matrix for the derivative of the positive projector.

    The columns need not be exactly orthogonal here. The perturbation
    from their polar factor is accounted for by the caller.
    """
    from flint import arb_mat

    n = len(eigen) // 2
    gram = arb_mat(2 * n, 2 * n)
    # Each opposite-sign eigenpair contributes one rank-one matrix.
    # Group by negative level to avoid a 2n by n² allocation.
    rows = basis.tolist()
    for i, negative in enumerate(eigen[:n]):
        weight = [(g / (positive - negative)).sqrt() for positive in eigen[n:]]
        a, b = [], []
        for top, bottom in zip(rows[:n], rows[n:], strict=True):
            for j, w in enumerate(weight, n):
                a.append((bottom[i] * bottom[j] - top[i] * top[j]) * w)
                b.append((top[i] * bottom[j] + bottom[i] * top[j]) * w)
        matrix = arb_mat(2 * n, n, a + b)
        gram += matrix * matrix.transpose()

    return _gram_bound(gram)


def trapped_gaussian_bounds(
    h,
    attraction: str,
    fields,
    *,
    radius: str = "1e-8",
) -> TrapBounds:
    r"""Enclose the attractive Gaussian minimum at fixed potential.

    For a finite connected graph with real symmetric hopping, minimize
    $\sum_{ij\sigma}h_{ij}c_{i\sigma}^\dagger c_{j\sigma}
    -g\sum_i n_{i\uparrow}n_{i\downarrow}$ over Gaussian states.
    The diagonal of $h$ includes the potential. The theorem of Bach,
    Lieb and Solovej reduces the problem to a convex minimization in
    the local charge and squared length of the local charge-pair field.
    A contraction test on a ball in the real fields identifies the
    minimizing state up to a global phase. See the user guide for the
    proof and the distinction from a fixed-mean-number problem.

    This is a host calculation using the optional `certify` extra.
    Decimal strings specify the inputs. Other entries are interpreted
    by their decimal string representations.

    Parameters
    ----------
    h
        Real symmetric one-particle matrix of shape $(V,V)$.
    attraction
        Positive coupling $g$.
    fields
        Two rows of length $V$ giving approximate local densities per
        spin and nonnegative pair amplitudes as in `singlet_fields`.
    radius
        Radius of the proposed Euclidean ball around the supplied fields.

    Returns
    -------
    TrapBounds
        Bounds on the grand potential, number and normalized pairing
        of a global minimizer, with diagnostics for the proof.

    Raises
    ------
    ValueError
        If the input is outside the domain of the test.
    ArithmeticError
        If the gap, contraction or positive particle number cannot be
        proved. Failure of this test makes no statement about optimality.
    """
    import numpy as np
    from flint import arb, arb_mat, ctx
    from scipy.sparse.csgraph import connected_components

    H, g0, z = _real_inputs(h, attraction, fields, pair=True)
    n = len(H)
    r0 = Decimal(str(radius))
    if not r0.is_finite() or r0 <= 0 or any(t < 0 for t in z[1]):
        raise ValueError("Require nonnegative pairing and a positive radius.")
    if connected_components(H != 0, directed=False, return_labels=False) != 1:
        raise ValueError("The hopping graph must be connected.")

    with ctx.workprec(192):
        g, r = arb(str(g0)), arb(str(r0))
        rho, pair = [[arb(str(a)) for a in row] for row in z]
        K = arb_mat(2 * n, 2 * n)
        for i, j in np.ndindex(n, n):
            v = arb(str(H[i, j]))
            if i == j:
                v -= g * rho[i]
                K[i, n + i] = K[n + i, i] = g * pair[i]
            K[i, j], K[n + i, n + j] = v, -v
        eigen, Q, columns, d, eps, change, eta = _spectrum(K)
        if not eigen[n - 1] < 0 < eigen[n]:
            raise ArithmeticError("No spectral separation at zero.")
        Qp = arb_mat(columns[:, n:].tolist())
        gap = d - eps - g * r
        if not gap > 0:
            raise ArithmeticError(
                "Could not separate the positive and negative spectra on the ball."
            )
        P = Qp * Qp.transpose()
        mapped = [(1 - P[i, i] + P[i + n, i + n]) / 2 for i in range(n)]
        mapped += [P[i, n + i] for i in range(n)]
        center_error = change + eps / (2 * gap)
        diff = arb_mat(
            1, 2 * n, [x - y for x, y in zip(mapped, rho + pair, strict=True)]
        )
        residual = _frob_bound(diff) + center_error / arb(2).sqrt()
        derivative = _response_bound(Q, eigen, g)
        derivative += (
            g * change * (1 + (1 + eta) ** 2) / (2 * d) + g * (eps + g * r) / gap**2
        )
        if not (derivative < 1 and residual < (1 - derivative) * r):
            raise ArithmeticError(
                "The real singlet map did not contract the proposed ball into itself."
            )

        # A posteriori distance to the true fixed point and its projector.
        distance = residual / (1 - derivative)
        error = center_error + g * distance / (arb(2).sqrt() * gap)
        number = 2 * sum(mapped[:n])
        Nlo = number - arb(2 * n).sqrt() * error
        Nhi = number + arb(2 * n).sqrt() * error
        if not Nlo > 0:
            raise ArithmeticError(
                "Cannot bound the pairing per particle near the vacuum."
            )
        F = (
            (2 * sum(P[i, n + j] ** 2 for i, j in np.ndindex(n, n)))
            .nonnegative_part()
            .sqrt()
        )
        # The positive spectral sum is sqrt(n)-Lipschitz in Frobenius norm.
        center = sum(arb(str(H[i, i])) for i in range(n)) - sum(eigen[n:])
        center += g * (sum(x * x for x in rho + pair) - sum(rho))
        dE = arb(n).sqrt() * eps
        return TrapBounds(
            _endpoint(center - dE - g * residual * distance, False),
            _endpoint(center + dE, True),
            _endpoint(Nlo, False),
            _endpoint(Nhi, True),
            _endpoint((F - error).max(arb(0)) ** 2 / Nhi, False),
            _endpoint((F + error) ** 2 / Nlo, True),
            _endpoint(gap, False),
            _endpoint(residual, True),
            _endpoint(derivative, True),
        )


class NormalBounds(NamedTuple):
    r"""Global energy and pairing bounds from a normal trial state.

    The gap and particle number refer to the normal trial determinant.
    The trace constant includes the absolute coupling, and the
    residual bounds the norm of the mismatch in the local density per spin.
    """

    energy_lower: Decimal
    energy_upper: Decimal
    pairing_upper: Decimal
    excess_lower: Decimal | None
    number: int
    gap_lower: Decimal
    trace_upper: Decimal
    residual_upper: Decimal


def normal_gaussian_bounds(
    h, u: str, density, pairing_min: str | None = None
) -> NormalBounds:
    r"""Enclose a normal minimum and bound the cost of nonzero pairing.

    The interaction is $u\sum_i n_{i\uparrow}n_{i\downarrow}$ with either sign.
    Use decimal inputs as in `trapped_gaussian_bounds`. For any even quasifree state with
    $\|F\|_F^2/\langle N\rangle\ge p>0$ the excess over the unrestricted
    Gaussian minimum is at least `excess_lower`. The estimate uses the
    one-body gap and a weighted trace inequality. It allows variations of
    particle number and all spin components, including triplet pairing.
    Requires the `certify` extra.

    Parameters
    ----------
    h
        Real symmetric one-particle matrix including the potential.
    u
        Signed, nonzero Hubbard interaction.
    density
        Approximate density per spin, with one entry per site.
    pairing_min
        Optional positive threshold $p$ for the squared anomalous norm per
        particle. If omitted, `excess_lower` is `None`.

    Returns
    -------
    NormalBounds
        Bounds on the minimum total energy and the pairing per particle at
        that minimum. The excess bound, when requested, is in total energy
        units and the number is that of the trial determinant.

    Raises
    ------
    ArithmeticError
        If the determinant is empty or the test fails to establish
        a positive cost. A gap alone does not suffice.
    """
    from flint import arb, arb_mat, ctx

    interaction = Decimal(str(u))
    H, g0, x = _real_inputs(h, interaction.copy_abs(), density, pair=False)
    threshold = None if pairing_min is None else Decimal(str(pairing_min))
    if threshold is not None and (not threshold.is_finite() or threshold <= 0):
        raise ValueError("The pairing threshold must be positive.")
    n = len(H)
    with ctx.workprec(192):
        coupling, g = arb(str(interaction)), arb(str(g0))
        rho = [arb(str(a)) for a in x]
        A = arb_mat([[arb(str(a)) for a in row] for row in H])
        for i in range(n):
            A[i, i] += coupling * rho[i]
        eigen, Q, columns, d, eps, change, eta = _spectrum(A)
        gap = d - eps
        m = sum(v < 0 for v in eigen)
        if not m:
            raise ArithmeticError("The normal determinant is empty.")
        occupied = arb_mat(columns[:, :m].tolist())
        P = occupied * occupied.transpose()
        mismatch = arb_mat(1, n, [P[i, i] - rho[i] for i in range(n)])
        residual = _frob_bound(mismatch) + change + eps / (2 * gap)

        # The map M -> diag(M) in the eigenbasis of the normal field.
        gram = arb_mat(n, n)
        rows = Q.tolist()
        for i, a in enumerate(eigen):
            weights = [(g / (abs(a) + abs(b))).sqrt() for b in eigen]
            block = arb_mat(
                [
                    [row[i] * v * w for v, w in zip(row, weights, strict=True)]
                    for row in rows
                ]
            )
            gram += block * block.transpose()
        q = _gram_bound(gram) + g * change * (1 + (1 + eta) ** 2) / (2 * d)
        # |A| >= (1 - eps/d) |W Lambda W^T| for the exact polar factor W.
        q /= 1 - eps / d
        if not q < 1:
            raise ArithmeticError(
                "The weighted trace inequality does not imply stability."
            )
        center = 2 * sum(eigen[:m]) - coupling * sum(a * a for a in rho)
        error = 2 * arb(m).sqrt() * eps + g * residual**2
        loss = g * q * residual**2 / (1 - q)
        spread = 4 * loss / ((1 - q) * gap)
        if not spread < 2 * m:
            raise ArithmeticError("The residual does not exclude the vacuum.")
        excess_lower = None
        if threshold is not None:
            p = arb(str(threshold))
            excitation = gap * (2 * m) * p / (1 + p)
            excess = (1 - q) * excitation - 2 * residual * (g * q * excitation).sqrt()
            if not excess > 0:
                raise ArithmeticError(
                    "The residual is too large to prove a positive cost."
                )
            excess_lower = _endpoint(excess, False)
        return NormalBounds(
            _endpoint(center - error - loss, False),
            _endpoint(center + error, True),
            _endpoint(spread / (2 * m - spread), True),
            excess_lower,
            2 * m,
            _endpoint(gap, False),
            _endpoint(q, True),
            _endpoint(residual, True),
        )


class GeminalEnergy(NamedTuple):
    r"""Total energy interval for a particular normalized trial state."""

    lower: Decimal
    upper: Decimal
    defect_upper: Decimal


def geminal_energy_bounds(h, u: str, state: CollinearGeminals) -> GeminalEnergy:
    r"""Enclose the energy of the product with the nearest orthogonal frames.

    The inputs are real, and the spin order is down, up. Replace each
    numerical frame $Q$ by its orthogonal polar factor $W$. Every entry
    changes by at most $\|Q^TQ-I\|_F$ by comparison of singular values.
    The energy is evaluated in real ball arithmetic with this uncertainty.
    The upper endpoint is a variational bound at the specified particle
    number and exact spin balance. The lower endpoint concerns the trial
    state only. The optional `certify` extra is required.

    Parameters
    ----------
    h
        Real symmetric one-body matrix including any potential.
    u
        Signed coefficient of the unshifted Hubbard interaction.
    state
        A nonempty product of collinear geminals. Entries of the two
        frames and the angles are interpreted as their decimal strings.

    Returns
    -------
    GeminalEnergy
        Outward bounds and the larger of the two frame defects.
    """
    import numpy as np
    from flint import arb, arb_mat, ctx

    n = 2 * len(state.occupied)
    H = np.asarray(h)
    X = np.asarray(state.orbitals)
    angles = np.asarray(state.beta)
    if (
        H.shape != (n, n)
        or X.shape != (2, n, n)
        or angles.shape != (sum(state.occupied),)
        or not any(state.occupied)
        or not np.array_equal(H, H.T)
        or any(np.iscomplexobj(a) for a in (H, X, angles))
    ):
        raise ValueError(
            "Expected real hopping and two real frames on an even number of sites."
        )
    with ctx.workprec(192):

        def balls(a):
            result = np.vectorize(lambda x: arb(str(x)), otypes=[object])(a)
            if not all(v.is_finite() for v in result.flat):
                raise ValueError("Use finite inputs.")
            return result

        eye = arb_mat(np.eye(n).tolist())
        frames = balls(X)
        defect = arb(0)
        for q in frames:
            Q = arb_mat(q.tolist())
            err = _frob_bound(Q.transpose() * Q - eye)
            if not err < 1:
                raise ArithmeticError("Could not verify an invertible orbital frame.")
            defect = defect.max(err)
            q += arb(0, err)
        trial = CollinearGeminals(frames, balls(angles), state.occupied)
        energy = trial._hubbard_energy(balls(H), balls(np.asarray(u)).item(), np)
        return GeminalEnergy(
            _endpoint(energy, False), _endpoint(energy, True), _endpoint(defect, True)
        )
