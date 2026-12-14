"""Half-filled spinful Holstein model, real homogeneous singlet branch.

Periodic even axes, one Einstein mode per site, inversion symmetry, no CDW.
All lattice arrays use FFT order. Energies include the polaron shift, exclude
phonon zero-point energy and do not subtract a chemical potential.
"""

from copy import replace
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from . import bosons, driver, fermions
from ._state import VariationalState
from .dynamics import singlet_covariance, singlet_rhs


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class State(VariationalState):
    """Real singlet q, log squeezing, λ and normal-mode energies D_b.

    D_b=None selects the pure manifold, where q is the unit vector r.
    At finite temperature Ω_f=2q·σ and ν=coth(D_b/2).
    """

    q: Array
    squeeze: Array
    lam: Array
    D_b: Array | None

    sector = "lang_firsov"

    def expect(self, H):
        """Total physical energy (the benchmark reports per site)."""
        _, r, _, _, X, P = _reference(self)
        return H.hopping.size * _energy_per_site(H, self.lam, r, X, P)[0]

    def entropy(self):
        if self.D_b is None:
            return jnp.zeros((), self.q.dtype)
        q_norm, _ = singlet_covariance(self.q)
        return jnp.sum(
            bosons.mode_entropy(self.D_b) + 2 * fermions.mode_entropy(2 * q_norm)
        )

    def is_mixed_interior(self):
        return self.D_b is not None and jnp.all(self.D_b > 0)

    def imaginary_time_rhs(self, H, T=None):
        if (T is None) != (self.D_b is None):
            raise ValueError(
                "Use the pure chart for imaginary time or thermal logits for free energy."
            )
        return rhs(self, H, 0.0 if T is None else T)

    def retract(self):
        return replace(self, q=_unit(self.q)) if self.D_b is None else self


def nearest_neighbor(
    shape: tuple[int, ...], omega_b: float, g: float, t: float = 1.0
) -> Model:
    """Periodic hyperrectangle, counting a two-site direction as one bond."""
    if not 1 <= len(shape) <= 3 or any(L < 2 or L % 2 for L in shape) or omega_b <= 0:
        raise ValueError(
            "Require positive ω_b and one to three even lattice lengths ≥ 2."
        )
    hopping = jnp.zeros(shape)
    for axis in range(len(shape)):
        idx = [0] * len(shape)
        for offset in (-1, 1):
            idx[axis] = offset
            hopping = hopping.at[tuple(idx)].set(-t)
    return Model(hopping, omega_b, g)


class Model(NamedTuple):
    """Real inversion-even bipartite hopping t_r, phonon frequency and coupling."""

    hopping: Array
    omega_b: float
    g: float
    sector = "lang_firsov"

    nearest_neighbor = staticmethod(nearest_neighbor)


def _check_mu(mu, sites):
    """Prevent a local source column from broadcasting into a hopping matrix."""
    if jnp.shape(mu) not in ((), (sites,)):
        raise ValueError(
            f"Expected scalar μ or a flat vector of {sites} local sources."
        )


def _unit(q):
    return q / jnp.linalg.norm(q, axis=0)


def initial_state(model: Model, T: float, pairing: float = 0.1) -> State:
    """Seed pairing in the reference, not the Hamiltonian. Start at λ_0=g/ω_b."""
    if T < 0 or (T == 0 and pairing == 0):
        raise ValueError(
            "Use T ≥ 0 and a nonzero pure-state seed to resolve zero modes."
        )
    hopping, omega_b, g = model
    xi = jnp.fft.fftn(hopping).real
    q = jnp.stack([jnp.full_like(xi, pairing), xi])
    lam = jnp.zeros_like(xi).at[(0,) * xi.ndim].set(g / omega_b)
    return State(
        _unit(q) if T == 0 else q / (2 * T),
        jnp.zeros_like(xi),
        lam,
        None if T == 0 else jnp.full_like(xi, omega_b / T),
    )


def _reference(state):
    q, squeeze, D_b = state.q, state.squeeze, state.D_b
    if D_b is None:
        q_norm, r = None, _unit(q)
        nu = 1.0
    else:
        q_norm, r = singlet_covariance(q)
        nu = bosons.thermal_variance(D_b)
    scale = jnp.exp(squeeze)
    return q_norm, r, scale, nu, nu * scale, nu / scale


def _energy(r, Gamma_b_p, lam, model):
    """Total energy except for the position block; keep D_q as auxiliary output."""
    hopping, omega_b, g = model
    N = hopping.size
    axes = tuple(range(1, r.ndim))
    x, z = jnp.fft.ifftn(r, axes=axes).real
    # Wick for total density, including both spins and the onsite contact.
    D = (1 + jnp.fft.fftn(x * x - z * z).real) / 2
    kernel = jnp.fft.ifftn(Gamma_b_p * lam**2).real
    Z = jnp.exp(kernel - kernel[(0,) * lam.ndim])
    bond = hopping * Z * z
    kinetic = -N * jnp.sum(bond)
    interaction = jnp.sum((omega_b * lam - 2 * g) * lam * D) - N * g**2 / omega_b
    E = kinetic + interaction + (omega_b / 4) * jnp.sum(Gamma_b_p - 2)
    return E, (D, bond)


_fields = jax.value_and_grad(_energy, argnums=(0, 1, 2), has_aux=True)


def _energy_per_site(model, lam, r, X, P):
    E, (D, _) = _energy(r, P, lam, model)
    E = (E + model.omega_b / 4 * jnp.sum(X)) / P.size
    n = 1 - jnp.mean(r[1])
    return E + (1 - n**2) * model.g**2 / model.omega_b, n, D


@jax.jit
def observables(state: State, model: Model, T: float) -> dict[str, Array]:
    """Physical energy, entropy and free energy per site, with local order probes."""
    q_norm, r, _, _, X, P = _reference(state)
    E, n, D = _energy_per_site(model, state.lam, r, X, P)
    if state.D_b is None:
        S = jnp.zeros_like(E)
    else:
        D_b, E_f = state.D_b, 2 * q_norm
        S_b = bosons.mode_entropy(D_b)
        S_f = 2 * fermions.mode_entropy(E_f)  # Two spin modes per momentum.
        S = jnp.mean(S_b + S_f)
    # Pair annihilation carries a sum of the two displacement columns.
    dressing = jnp.exp(-2 * jnp.mean(P * state.lam**2))
    return {
        "energy": E,
        "entropy": S,
        "free_energy": E - T * S,
        "pair": -jnp.mean(r[0]) * dressing / 2,
        "doublon": (jnp.mean(D) + n**2 - n) / 2,
        "displacement": -2 * model.g * n / model.omega_b,
    }


def _displacement_step(gradient, metric, omega):
    """Right preconditioner on the supported density directions of ωD + L.

    This is only an iteration step (frozen hopping, P≈I). Number-null
    components do not move. The unprojected gradient, not this step,
    determines stationarity. Works on dense real or batched Bloch blocks.
    """
    d, U = jnp.linalg.eigh(metric)
    support = d > jnp.finfo(d.dtype).eps ** 0.75 * omega
    inv = 0.5 / jnp.where(support, d, jnp.inf)
    return -((gradient @ U) * inv[..., None, :]) @ U.mT


def _stationary_displacement(model, D, P, L):
    """Solve (ω_b D + P L) λ = g D with the uniform mode fixed analytically."""
    # L_0 = 0 by translation symmetry. Set the q=0 equation to ω_b λ_0 = g
    # even if D_0 vanishes. No regularization on other modes.
    origin = (0,) * D.ndim
    D = D.at[origin].set(1.0)
    L = L.at[origin].set(0.0)
    return model.g * D / (model.omega_b * D + P * L)


def rhs(state: State, model: Model, T: float) -> State:
    """Projected SM43–46 with the uniform displacement solved analytically."""
    q_norm, r, scale, nu, _, P = _reference(state)
    (_, (D, _)), (grad_r, grad_p, grad_lam) = _fields(r, P, state.lam, model)
    h = -grad_r
    # SM44 in principal axes: X=ν exp(squeeze), P=ν exp(−squeeze).
    hx = model.omega_b * scale
    hp = 4 * grad_p / scale
    ds = (nu + 1 / nu) * (hp - hx) / 2
    if state.D_b is None:
        dq = 2 * (h - r * jnp.sum(h * r, axis=0))
        db = None
    else:
        dq = singlet_rhs(state.q, q_norm, h[0], h[1], T)
        db = hx + hp - 2 * T * state.D_b
    # SM46: −∂_λ E = 2 P λ̇ D. The uniform mode is already at its
    # optimum g/ω_b (or a gauge when the total density has zero variance).
    active = (D > jnp.finfo(D.dtype).eps).at[(0,) * D.ndim].set(False)
    dlam = jnp.where(active, -grad_lam / jnp.where(active, 2 * P * D, 1.0), 0.0)
    return State(dq, ds, dlam, db)


def relax(
    model: Model,
    T: float,
    *,
    pairing: float = 0.1,
    dt: float = 0.02,
    tol: float | None = None,
    max_steps: int = 50_000,
) -> tuple[State, int, float]:
    """Find a stationary point, returning state, steps and maximum speed.

    Default tolerance is 1e-9 in float64, 1e-4 in float32. Use a smaller
    step for stiff phonons or low temperatures. Repeat with a second seed
    and a finer step before interpreting competing branches.
    """
    state = initial_state(model, T, pairing)
    if tol is None:
        tol = 1e-9 if state.q.dtype == jnp.float64 else 1e-4
    flow = (
        driver.GroundState(model, state, dt)
        if T == 0
        else driver.FreeEnergy(model, state, dt, T)
    )
    point = flow.solve(tol=tol, max_steps=max_steps)
    if T > 0 and not point.state.is_mixed_interior():
        raise RuntimeError("Invalid boson spectrum; reduce the integration step.")
    return point
