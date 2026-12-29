r"""Free-energy flow of two-sublattice Holstein states at a fixed mean filling (`1912.11907`, SM43–SM46).

`driver.FreeEnergy` integrates the flow at a temperature $T$ towards a stationary point of `two_sublattice`, and
`driver.ImaginaryTime` cools a mixed state by the same equations without the entropy. The chemical potential
follows the state and keeps the filling of the start. In an insulator without pairing only the thermal carriers
determine it: below about 1/70 of the gap their density is smaller than rounding errors in double precision, and the
chemical potential can lie anywhere in the gap.

The levels of the electrons are degenerate, so that automatic derivatives of the velocity are not defined.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array

from ... import solvers
from ..._state import VariationalState
from ...gaussian import bosons, fermions
from ...geometry.tangent import eigh
from ...observable.mean_field import bcs_occupations
from . import two_sublattice as two
from ._common import _displacement_step, _symmetric
from .model import Model


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class State(VariationalState):
    r"""Mean positions, dimensionless generators and $\lambda$ of a mixed state.

    `Delta_x` holds the mean positions on the sublattices $(A, B)$ before the polaron transformation. The other
    fields have the Bloch blocks of `two_sublattice.State`. The electrons have
    $\Omega_f = \begin{pmatrix} h & \Delta \\ \Delta & -h \end{pmatrix}$ in the order
    $(c_\uparrow, c_\downarrow^\dagger)$ and the phonons $\Omega_b = K_x \oplus K_p$. At a stationary point these
    generators are the mean fields divided by $T$.
    """

    Delta_x: Array
    h: Array
    Delta: Array
    K_x: Array
    K_p: Array
    lam: Array

    sector = "lang_firsov"

    def expect(self, H: Model) -> Array:
        """Total energy of the lattice without the zero-point energy of the phonons."""
        return H.hopping.size * observables(self, H, 0.0)["energy"]

    def entropy(self) -> Array:
        """Total entropy of the lattice in nats."""
        return self.h[..., 0].size * _spectrum(self)[-1].entropy

    def is_pure(self):
        return False

    def is_mixed_interior(self):
        return jnp.all(bosons.harmonic_modes(self.K_x, self.K_p, return_ok=True)[-1])

    def imaginary_time_rhs(self, H: Model, T: float | None = None) -> "State":
        return _velocity(self, H, 0.0 if T is None else T)[0]


def initial_state(model: Model, T: float, filling: float, *, pairing: float, staggered: float = 0.0) -> State:
    r"""Product state of the sites with $\lambda = g / \omega_b$ and with phonons at temperature $T$.

    The generator of the electrons has $\Delta$ = `pairing`, and $h = h_0 \mp$ `staggered` on the sublattices $(A, B)$.
    The filling determines $h_0$.
    """
    dtype = model.hopping.dtype
    T, filling, pairing, staggered = (jnp.asarray(a, dtype) for a in (T, filling, pairing, staggered))
    step = staggered * jnp.array([-1, 1], dtype)

    def excess(h_0):
        return jnp.mean(bcs_occupations(h_0 + step, pairing, 1.0)[0]) - filling

    # A site has at most (Δ / 2h)² + exp(-h) electrons at a large level h, and as many holes at -h.
    few = jnp.minimum(filling, 1 - filling)
    reach = jnp.abs(staggered) + jnp.abs(pairing) / jnp.sqrt(few) - jnp.log(few / 2)
    h_0, _, _ = solvers.bracketed(excess, -reach, reach)
    shape = (model.hopping.shape[0] // 2, *model.hopping.shape[1:], 2, 2)
    I = jnp.broadcast_to(jnp.eye(2, dtype=dtype), shape)
    K = model.omega_b / T * I
    return State(jnp.zeros_like(step), (h_0 + step) * I, pairing * I, K, K, model.g / model.omega_b * I)


def observables(state: State, model: Model, T: float) -> dict[str, Array]:
    r"""`two_sublattice.observables` with the chemical potential `mu` that keeps the filling at this moment."""
    reference = _spectrum(state)[-1]
    mu = _velocity(state, model, T)[1]
    data = two._observables(reference, state.lam, model, T, mu)
    # `data` belongs to the mean positions of lowest energy.
    excess = state.Delta_x - data["Delta_x"]
    extra = model.omega_b / 4 * jnp.mean(excess**2)
    energies = {k: data[k] + extra for k in ("energy", "free_energy", "grand_potential")}
    return data | energies | {"mu": mu, "Delta_x": state.Delta_x, "displacement": data["displacement"] + excess}


def mean_fields(state: State, model: Model, T: float) -> tuple[two.State, Array]:
    r"""Generators in energy units and $\mu$, the start of a search for the stationary point (`branch.root`)."""
    return _in_energy_units(state, T), _velocity(state, model, T)[1]


def _in_energy_units(state, T):
    return two.State(T * state.h, T * state.Delta, T * state.K_p, state.lam)


def _spectrum(state):
    """Levels and modes of the generators, and the covariances and entropy that they determine."""
    e, U = eigh(two._bdg(state))
    rho, F = two._densities(((U * jnp.tanh(e / 2)[..., None, :]) @ U.mT)[..., :2, :])
    D_b, S_x, S_p = bosons.harmonic_modes(state.K_x, state.K_p)
    nu = bosons.thermal_variance(D_b)[..., None, :]
    X, P = (S_x * nu) @ S_x.mT, (S_p * nu) @ S_p.mT
    xp = jnp.linalg.diagonal(X + P)
    entropy = 2 * jnp.mean(fermions.mode_entropy(e)) + jnp.mean(bosons.mode_entropy(D_b))
    return (e, U), (D_b, S_x, S_p), X, two._Reference(rho, F, P, xp, entropy, jnp.min(jnp.abs(e)))


def _velocity(state, model, T):
    """Velocity of the flow and the chemical potential that keeps the filling."""
    (e, U), modes, X, ref = _spectrum(state)
    I = jnp.eye(2, dtype=e.dtype)
    G = model.g * I - model.omega_b * state.lam
    G_0, X_0 = (a.reshape(-1, 2, 2)[0] for a in (G, X))
    n = 2 * two._local(ref.rho)
    excess = state.Delta_x + 2 / model.omega_b * G_0 @ n
    # `_fields` belongs to the mean positions of lowest energy. The excess adds a potential for the electrons.
    force, D, L, _ = two._fields(_in_energy_units(state, T), model, -excess @ G_0, ref.rho, ref.F, ref.P)
    F_f, charge = two._bdg(force), jnp.diag(jnp.array([1, 1, -1, -1], dtype=e.dtype))
    mu = _chemical_potential(e, U.mT @ F_f @ U, U.mT @ charge @ U)
    electrons = fermions.generator_rhs(e, U, F_f - mu * charge)
    phonons = bosons.generator_rhs(*modes, model.omega_b * I - T * state.K_x, force.K_p)
    # The second term is v D^-1 of SM46, where v = -λ L vanishes with the density fluctuations D.
    lam = jnp.linalg.solve(ref.P, G) + 2 * _displacement_step(state.lam @ L, D, 1.0)
    x = 2 * lam.reshape(-1, 2, 2)[0] @ n - model.omega_b * X_0 @ excess
    blocks = (electrons[..., :2, :2], electrons[..., :2, 2:], *phonons)
    return State(x, *map(_symmetric, blocks), lam), mu


def _chemical_potential(e, field, charge):
    r"""Return the $\mu$ for which the field $F - \mu \tau_z$ keeps the filling.

    The filling belongs to $\mathrm{tr}(\tau_z X)$ with $X = \tanh(\Omega_f / 2)$. `field` and `charge` are $F$
    and $\tau_z$ in the basis of the levels `e` of $\Omega_f$, in which
    $dX_{ij} \propto (1 - X_i X_j) F_{ij}$. The weights are evaluated without the difference, relative to the largest
    one: in a gapped state at low temperature they are all exponentially small, except those between a filled and an
    empty level. Without pairing the latter have no matrix element of $\tau_z$, and rounding errors in its place must
    not count.
    """
    a, b = e[..., :, None] / 2, e[..., None, :] / 2
    weight = jnp.logaddexp(a - b, b - a) - jnp.logaddexp(a, -a) - jnp.logaddexp(b, -b)
    weight = jnp.where(jnp.abs(charge) > 100 * jnp.finfo(e.dtype).eps, weight, -jnp.inf)
    weight = jnp.exp(weight - weight.max()) * charge
    return jnp.sum(weight * field) / jnp.sum(weight * charge)
