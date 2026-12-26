r"""Gaussian states of the bosons around an impurity, at a given coupling or at a given density at the impurity.

The states are spherically symmetric with real amplitudes: a displacement $\phi_k = \langle b_k \rangle$ in the $s$
wave, and a symmetric matrix $\eta^{(\ell)}_{kq}$ in every partial wave, the same for its $2\ell + 1$ magnetic
sublevels. The connected correlations of one sublevel are

$$
G = \langle b_k^\dagger b_q \rangle_c = \sinh^2 \eta, \qquad F = \langle b_k b_q \rangle_c = \sinh\eta \cosh\eta .
$$

Energies are functions of $(\phi, G, F)$ of the form $E = T + g B$, with $g < 0$ the strength of the attraction by the
impurity and $B$ the density of the bosons at the impurity, averaged over the range of the attraction.
"""

from collections.abc import Callable
from copy import replace
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ... import minimizers, solvers
from ...gaussian import bosons
from ...geometry.tangent import symmetric_function
from ...results import SolveResult


def multiplicity(blocks: Array) -> Array:
    r"""Number of magnetic sublevels $2\ell + 1$ for each of the matrices `blocks`, one per partial wave."""
    return 2.0 * jnp.arange(len(blocks))[:, None, None] + 1.0


def recoil_matrices(k: Array, M: float, l_max: int) -> Array:
    r"""Coupling $\ell k q / M$ of the partial waves $\ell - 1$ and $\ell$ by the recoil of the impurity."""
    return jnp.arange(1.0, l_max + 1.0)[:, None, None] * jnp.outer(k, k) / M


def recoil_energy(phi: Array, G: Array, F: Array, recoil: Array) -> Array:
    r"""Mean of $\sum_{kq} \mathbf{k} \cdot \mathbf{q}\, b_k^\dagger b_q^\dagger b_q b_k / 2M$ for `recoil_matrices`."""
    condensed = jnp.outer(phi, phi)
    G_all, F_all = G.at[0].add(condensed), F.at[0].add(condensed)
    return jnp.sum(recoil * (G_all[:-1] * G[1:] - F_all[:-1] * F[1:]))


def numbers(phi: Array, eta: Array) -> tuple[Array, Array]:
    r"""Number of bosons $N$ and squared overlap $Z$ with the state without them.

    $Z = \exp[-\phi^T (1 - \tanh\eta^{(0)}) \phi] \prod_\ell \det(\cosh\eta^{(\ell)})^{-(2\ell + 1)}$.
    """
    levels, modes = jnp.linalg.eigh(eta)
    m, displacement = multiplicity(eta)[:, 0], phi @ modes[0]
    N = phi @ phi + jnp.sum(m * jnp.sinh(levels) ** 2)
    log_cosh = jnp.logaddexp(levels, -levels) - math.log(2.0)
    return N, jnp.exp(-(displacement**2 @ (1.0 - jnp.tanh(levels[0]))) - jnp.sum(m * log_cosh))


def with_number(eta: Array, N: Array) -> Array:
    r"""Rescale $\eta$ so that the state without displacement holds $N$ bosons."""
    levels, _ = symmetric_function(lambda x: x, eta)
    m = multiplicity(eta)[:, 0]
    # One mode of the largest squeezing alone holds N bosons at this scale.
    upper = 1.01 * jnp.arcsinh(jnp.sqrt(N)) / jnp.max(jnp.abs(levels))
    excess = lambda scale, levels: jnp.sum(m * jnp.sinh(scale * levels) ** 2) / N - 1.0
    return solvers.bracketed(excess, 0.0, upper, levels)[0] * eta


class Coordinates(NamedTuple):
    r"""Coordinates $z$ in which the energy of free bosons and free pairs, with the recoil, is $|z|^2$.

    The bosons have energies over many decades. In these coordinates L-BFGS only has to learn the interactions.
    """

    phi: Array  # (Nk,)
    eta: Array  # (Nk, Nk, l, l)

    @classmethod
    def of(cls, levels: Array, recoil: Array) -> "Coordinates":
        r"""Coordinates for the energies `levels` of one boson, `(l, Nk)`, and `recoil_matrices`.

        To second order, the energy of the pairs is

        $$
        \sum_{\ell k q} \left[ (2\ell + 1)\, \epsilon^{(\ell)}_k (\eta^{(\ell)}_{kq})^2
          - R^{(\ell)}_{kq}\, \eta^{(\ell - 1)}_{kq} \eta^{(\ell)}_{kq} \right],
        $$

        a tridiagonal form in $\ell$ for every pair of momenta.
        """
        pairs = 0.5 * multiplicity(levels) * (levels[:, :, None] + levels[:, None, :])
        form = jnp.moveaxis(pairs, 0, -1)[..., None] * jnp.eye(len(levels))
        i, coupling = jnp.arange(len(recoil)), -0.5 * jnp.moveaxis(recoil, 0, -1)
        form = form.at[..., i, i + 1].set(coupling).at[..., i + 1, i].set(coupling)
        return cls(1.0 / jnp.sqrt(levels[0]), jnp.linalg.inv(jnp.linalg.cholesky(form)).mT)

    def state(self, z: tuple[Array, Array]) -> tuple[Array, Array]:
        r"""The amplitudes $(\phi, \eta)$ at `z`."""
        return self.phi * z[0], jnp.einsum("kqln,nkq->lkq", self.eta, z[1])

    def __call__(self, phi: Array, eta: Array) -> tuple[Array, Array]:
        """The coordinates of a state, the inverse of `state`."""
        pairs = jnp.linalg.solve(self.eta, jnp.moveaxis(eta, 0, -1)[..., None])[..., 0]
        return phi / self.phi, jnp.moveaxis(pairs, -1, 0)

    def minimize(self, objective: Callable, z: tuple[Array, Array], tol: Array, max_steps: Array) -> SolveResult:
        r"""Local minimum of `objective(phi, eta)` by L-BFGS from `z`. `value` is again a point $z$."""
        return minimizers.lbfgs(lambda z: objective(*self.state(z)), z, gtol=tol, max_steps=max_steps, memory=15)


@jax.jit
def minimize(
    energy: Callable, coordinates: Coordinates, phi: Array, eta: Array, tol: Array, max_steps: Array
) -> SolveResult:
    r"""Local minimum of `energy(phi, G, F)` near a start. `value` is the state $(\phi, \eta)$.

    The tolerance and the residual refer to the largest component of the gradient in `coordinates`.
    """
    found = coordinates.minimize(
        lambda phi, eta: energy(phi, *bosons.pure_squeezing_gf(eta)), coordinates(phi, eta), tol, max_steps
    )
    return replace(found, value=coordinates.state(found.value))


@jax.jit
def _hold(kinetic, density, coordinates, z, older, target, coupling, tol, max_steps) -> tuple:
    """One state of `follow`, from the linear continuation of the last two."""
    stiffness = coupling / target

    def parts(phi, eta):
        correlations = bosons.pure_squeezing_gf(eta)
        return kinetic(phi, *correlations), density(phi, *correlations)

    def objective(phi, eta):
        T, B = parts(phi, eta)
        return T + 0.5 * stiffness * (B - target) ** 2

    guess = jax.tree.map(lambda new, old: 2.0 * new - old, z, older)
    found = coordinates.minimize(objective, guess, tol, max_steps)
    phi, eta = state = coordinates.state(found.value)
    (T, B), (N, Z) = parts(phi, eta), numbers(phi, eta)
    g = stiffness * (B - target)
    return found.value, replace(found, value=state, objective=T + g * B, aux={"density": B, "g": g, "N_ex": N, "Z": Z})


def follow(
    kinetic: Callable,
    density: Callable,
    coordinates: Coordinates,
    resonant: float,
    inverse_length: Callable[[float], float],
    finished: Callable[[list[float]], bool],
    *,
    growth: float,
    tol: float,
    max_steps: int,
) -> SolveResult:
    r"""Stationary states of $E = T + g B$, stable or not, for a rising density $B$ at the impurity.

    Minimized is $T + \kappa (B - B_0)^2 / 2$ for one $B_0$ after the other. Its gradient is that of $T + g B$ with
    $g = \kappa (B - B_0)$, so the minimum is a stationary state for this coupling. With a stiff constraint,
    $\kappa B_0 \gg |g|$, also the states that are unstable at a fixed $g$ are minima.

    Parameters
    ----------
    kinetic, density : Callable
        $T$ and $B$ as functions of $(\phi, G, F)$.
    coordinates : Coordinates
        Coordinates for the minimization.
    resonant : float
        Strength $|g|$ at $1/a = 0$, which sets the stiffness.
    inverse_length : Callable
        $1/a$ as a function of $g$.
    finished : Callable
        Ends the curve when it is true for the list of all $1/a$.
    growth : float
        Factor from one $B_0 - B_\mathrm{free}$ to the next, where $B_\mathrm{free}$ is the density without excited
        bosons.
    tol, max_steps
        Tolerance and largest number of steps of every minimization.
    """
    n_k, n_l = coordinates.eta.shape[1:3]
    z = older = jnp.zeros(n_k), jnp.zeros((n_l, n_k, n_k))
    free = float(density(z[0], z[1], z[1]))
    if not free > 0.0:
        raise ValueError("The curve starts from a condensate, which needs n0 > 0.")
    states, inv_a, excess = [], [], 0.02
    while excess < 1e9 and (len(states) < 2 or not finished(inv_a)):
        target = free * (1.0 + excess)
        new, found = _hold(kinetic, density, coordinates, z, older, target, 10.0 * resonant, tol, max_steps)
        z, older, excess = new, z, growth * excess
        states.append(jax.device_get(found))
        inv_a.append(inverse_length(float(found.aux["g"])))
    found = jax.tree.map(lambda *x: np.stack(x), *states)
    columns = {name: found.aux[name] for name in ("density", "N_ex", "Z")}
    return replace(found, aux=columns | {"inv_a": np.array(inv_a), "E": found.objective})


def beyond_maximum(inv_a: list[float]) -> bool:
    """Whether a curve has passed its largest $1/a$ by three points, which fix the position of the maximum."""
    return len(inv_a) > 3 and max(inv_a[:-3]) > max(inv_a[-3:])
