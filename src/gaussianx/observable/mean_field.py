r"""Mean-field gap equations for a local pairing or staggered field.

A spin-$1/2$ band $\xi_k$ in a uniform field $\Delta$ has quasiparticle energies
$E_k = \sqrt{\xi_k^2 + \Delta^2}$ and the self-consistency condition

$$\frac{g}{N}\sum_k \frac{\tanh(\beta E_k/2)}{E_k} = 1,$$

with $g = |u|/2$ for the attractive Hubbard model. Its left side decreases
monotonically in $\Delta$, so the functions here bracket the root. A damped
fixed-point iteration of the same equation converges ever more slowly as
$T \to T_c$; a bracketed search does not.

- `thermal_gap`, `critical_beta`: the gap for a given band, and where it opens.
- `bcs_at_potential`, `bcs_at_filling`: the attractive Hubbard model with its
  Hartree shift, at fixed chemical potential or fixed filling.
- `bdg_gap_step`: one self-consistency update of a site-dependent gap.
- `tanh_over_energy`: the thermal factor of these equations, with its limit at zero energy.

Pass `beta = inf` (the default) for zero temperature.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from .. import solvers


def _fermi_tanh(E: Array, beta: Array) -> Array:
    r"""$\tanh(\beta E/2)$, equal to one at $\beta = \infty$."""
    cold = jnp.isinf(beta)
    return jnp.where(cold, 1.0, jnp.tanh(0.5 * jnp.where(cold, 1.0, beta) * E))


def tanh_over_energy(E: Array, beta: Array) -> Array:
    r"""$\tanh(\beta E/2)/E$ for $E \ge 0$, equal to $\beta/2$ at $E = 0$ (infinite at zero temperature)."""
    zero = E == 0
    return jnp.where(zero, 0.5 * beta, _fermi_tanh(E, beta) / jnp.where(zero, 1.0, E))


def bcs_occupations(
    xi: Array, gap: Array, beta: Array = jnp.inf
) -> tuple[Array, Array, Array]:
    r"""Return the per-spin occupation, singlet amplitude and quasiparticle energy.

    With $E=\sqrt{\xi^2+\Delta^2}$ put $r=\tanh(\beta E/2)/E$.
    The two expectations are $(1-\xi r)/2$ and $\Delta r/2$.
    At $E=0$ both products vanish even in the zero-temperature Gibbs
    limit. The gap equation uses $r$ directly.
    """
    # The norm has no derivative at the origin. Mask its inputs there
    # before differentiating the smooth finite-temperature expectations.
    origin = (xi == 0) & (gap == 0)
    E = jnp.where(origin, 0.0, jnp.hypot(jnp.where(origin, 1.0, xi), gap))
    ratio = tanh_over_energy(E, beta)
    scale = jnp.where((E == 0) & jnp.isinf(beta), 0.0, ratio)
    # A cold normal band has integer occupations away from the Fermi
    # surface. Multiplying xi by its reciprocal can move an empty or
    # full shell across the endpoint of the density bracket.
    n = jnp.clip((1.0 - xi * scale) / 2, 0.0, 1.0)
    n = jnp.where(jnp.isinf(beta) & (gap == 0), (1.0 - jnp.sign(xi)) / 2, n)
    return n, gap * scale / 2, E


def _gap_residual(gap_squared: Array, beta: Array, eps_k: Array, coupling: Array) -> Array:
    r"""$1 - 1/(g\langle\tanh(\beta E_k/2)/E_k\rangle_k)$ is positive below the gap."""
    E = jnp.sqrt(eps_k * eps_k + gap_squared)
    ratio = tanh_over_energy(E, beta)
    return 1.0 - 1.0 / (coupling * jnp.mean(ratio))


@jax.jit
def thermal_gap(eps_k: Array, coupling: Array, beta: Array = jnp.inf) -> Array:
    r"""Solve the uniform mean-field gap equation at inverse temperature `beta`.

    Returns the root $\Delta \ge 0$ of

    $$g\,\frac{1}{N}\sum_k \frac{\tanh(\beta E_k/2)}{E_k} = 1,\qquad E_k = \sqrt{\varepsilon_k^2 + \Delta^2},$$

    bracketed on $[0, g]$ (the left side is at most $g/\Delta$), or zero when the
    normal state $\Delta = 0$ already has left side at most one. Measure
    `eps_k` from the chemical potential. The attractive Hubbard BCS gap has
    $g = |u|/2$, the repulsive half-filled Néel gap $g = u/2$, and the adiabatic
    Holstein charge-density-wave gap $g = 2\lambda$.
    """
    eps_k = jnp.asarray(eps_k)
    beta = jnp.asarray(beta, eps_k.dtype)
    g = jnp.asarray(coupling, eps_k.dtype)
    zero = jnp.zeros((), eps_k.dtype)
    # The residual is linear in the squared gap near the transition.
    root, _, _ = solvers.bracketed(
        _gap_residual, zero, 1.01 * g * g, beta, eps_k, g, xtol=0.0, max_steps=200
    )
    return jnp.where(_gap_residual(zero, beta, eps_k, g) > 0.0, jnp.sqrt(root), zero)


@jax.jit
def critical_beta(eps_k: Array, coupling: Array) -> Array:
    r"""Inverse temperature at which the `thermal_gap` solution $\Delta$ vanishes.

    Solves $g\,\frac{1}{N}\sum_k \tanh(\beta_c|\varepsilon_k|/2)/|\varepsilon_k| = 1$ by bisection
    above the bound $\beta_c \ge 2/g$. Returns `inf` when the normal state is stable at
    every temperature, $g\,\frac{1}{N}\sum_k 1/|\varepsilon_k| \le 1$.
    """
    eps_k = jnp.asarray(eps_k)
    g = jnp.asarray(coupling, eps_k.dtype)
    zero = jnp.zeros((), eps_k.dtype)

    def residual(beta):
        return _gap_residual(zero, beta, eps_k, g)

    lower, upper, found = solvers.expand_bracket(residual, 2.0 / g, 4.0 / g, direction="right")
    beta_c, _, _ = solvers.bracketed(residual, lower, upper)
    return jnp.where(found, beta_c, jnp.inf)


def _bcs_modes(nu: Array, eps_k: Array, g: Array, beta: Array) -> tuple[Array, Array]:
    """Occupations per spin and gap at the effective chemical potential `nu`."""
    xi = eps_k - nu
    gap = thermal_gap(xi, g, beta)
    n, _, _ = bcs_occupations(xi, gap, beta)
    return n, gap


@jax.jit
def bcs_at_potential(
    eps_k: Array, u: Array, mu: Array, beta: Array = jnp.inf
) -> tuple[Array, Array, Array]:
    r"""Uniform mean-field state of $\sum_k(\varepsilon_k - \mu)n_{k\sigma} + u\sum_x n_{x\uparrow}n_{x\downarrow}$, $u \le 0$.

    Returns `(gap, density, nu)`: the $s$-wave gap $\Delta$, the density $n$ per
    spin, and the effective chemical potential $\nu = \mu - un$ that enters
    $\xi_k = \varepsilon_k - \nu$. For each $\nu$, `thermal_gap` gives
    $\Delta(\nu)$, which leaves one equation $n(\nu) = n$. Along this branch
    $0 \le dn/d\nu \le 1/|u|$ (by the Cauchy–Schwarz inequality), so the root on
    $[0, 1]$ is unique and no comparison with the normal state is needed.
    """
    eps_k = jnp.asarray(eps_k)
    u, mu, beta = (jnp.asarray(v, eps_k.dtype) for v in (u, mu, beta))

    def residual(n):
        occupations, gap = _bcs_modes(mu - u * n, eps_k, 0.5 * jnp.abs(u), beta)
        # Subtract at each momentum. This gives exact zeros at n=0,1
        # even if 1/V is not representable in floating point.
        return jnp.mean(occupations - n), gap

    lower, upper = jnp.zeros((), eps_k.dtype), jnp.ones((), eps_k.dtype)
    n, _, _, gap = solvers.bracketed(residual, lower, upper, xtol=0.0, max_steps=200, has_aux=True)
    return gap, n, mu - u * n


@jax.jit
def bcs_at_filling(
    eps_k: Array, u: Array, filling: Array, beta: Array = jnp.inf
) -> tuple[Array, Array]:
    r"""Uniform mean-field state of the attractive Hubbard model at density `filling` per spin.

    Returns `(gap, nu)`, with $\nu$ the effective chemical potential of
    `bcs_at_potential`; the chemical potential itself is $\mu = \nu + u\,n$.
    Requires $u < 0$ and $0 < n < 1$. A closed shell below its critical coupling
    has zero gap at zero temperature. In that case choose the point $\nu$ in the
    shell gap minimizing $\sum_k|\epsilon_k-\nu|^{-1}$. This is the limit of
    the fixed-density chemical potential as the pairing field tends to zero.
    The midpoint of the shell can already be unstable to pairing at fixed
    potential when the density-constrained normal state is still stable.
    """
    eps_k = jnp.asarray(eps_k)
    u, filling, beta = (jnp.asarray(v, eps_k.dtype) for v in (u, filling, beta))

    def residual(nu):
        occupations, gap = _bcs_modes(nu, eps_k, 0.5 * jnp.abs(u), beta)
        return occupations.mean() - filling, gap

    # The band is normal beyond |u|/2 from its edges, and empty or full up to exp(-beta * distance).
    margin = jnp.abs(u) + 1.0 + jnp.abs(jnp.log(filling / (1.0 - filling))) / beta
    nu, _, _, gap = solvers.bracketed(
        residual, jnp.min(eps_k) - margin, jnp.max(eps_k) + margin, xtol=0.0, max_steps=200, has_aux=True
    )

    def closed_shell():
        # The O(gap**2) terms in the number equation at fixed filling
        # cancel precisely when the derivative of the susceptibility is zero.
        lo = jnp.max(jnp.where(eps_k < nu, eps_k, -jnp.inf))
        hi = jnp.min(jnp.where(eps_k > nu, eps_k, jnp.inf))
        # Moving inwards by this amount keeps opposite signs even with
        # the entire remaining band degenerate at the opposite edge.
        d = (hi - lo) / (2 + 2 * jnp.sqrt(float(eps_k.size)))

        def derivative(x):
            z = eps_k - x
            return jnp.sum(jnp.sign(z) / z**2)

        centre, _, _ = solvers.bracketed(derivative, lo + d, hi - d, xtol=0.0, max_steps=200)
        # On the number plateau roundoff can produce a small positive
        # gap near either end. Test stability where the zero-gap
        # susceptibility is minimal, independently of that computed gap.
        stable = 0.5 * jnp.abs(u) * jnp.mean(1 / jnp.abs(eps_k - centre)) <= 1
        return jnp.where(stable, 0.0, gap), jnp.where(stable, centre, nu)

    below = jnp.sum(eps_k < nu)
    target = filling * eps_k.size
    same_count = jnp.abs(below - target) <= 4 * jnp.finfo(eps_k.dtype).eps * target
    between = (below > 0) & (below < eps_k.size) & jnp.all(eps_k != nu)
    candidate = jnp.isposinf(beta) & (u < 0) & same_count & between
    return jax.lax.cond(candidate, closed_shell, lambda: (gap, nu))


@jax.jit
def bdg_gap_step(h: Array, gap: Array, coupling: Array) -> Array:
    r"""Zero-temperature update $\Delta_j \mapsto g\sum_{E_n > 0} u_{jn}v_{jn}$ of a site-dependent $s$-wave gap.

    $(u_n, v_n)$ are the positive-energy eigenvectors of the spin-decoupled
    $2N \times 2N$ Bogoliubov–de Gennes matrix
    $\begin{pmatrix} h & \Delta \\ \Delta & -h \end{pmatrix}$ with real symmetric $h$,
    and `coupling` is $g = |u|$. Iterate with `solvers.fixed_point`.
    """
    N = h.shape[0]
    D = jnp.diag(gap)
    H = jnp.block([[h, D], [D, -h]])
    _, vectors = jnp.linalg.eigh(0.5 * (H + H.T))
    positive = vectors[:, N:]
    return coupling * jnp.sum(positive[:N] * positive[N:], axis=1)


__all__ = [
    "bcs_at_filling",
    "bcs_at_potential",
    "bcs_occupations",
    "bdg_gap_step",
    "critical_beta",
    "tanh_over_energy",
    "thermal_gap",
]
