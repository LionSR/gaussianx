"""Half-filled spinful Holstein model on the real homogeneous singlet branch.

Assumes periodic lattices with even axis lengths, one Einstein phonon mode
per site, inversion symmetry, and no charge-density-wave order. All lattice
arrays use FFT order. Energies include the polaron shift, exclude phonon
zero-point energy, and omit any chemical-potential term.
"""

from ..._compat import replace
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array

from ... import minimizers
from ..._state import VariationalState
from ...results import SolveResult
from ...dynamics import singlet_covariance, singlet_rhs
from ...gaussian import bosons, fermions
from .model import Model


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class State(VariationalState):
    r"""Real singlet $\mathbf{q}$, log squeezing, $\lambda$, and normal-mode energies $D_b$.

    `D_b=None` selects the pure manifold, where $\mathbf{q}$ is the unit vector $\mathbf{r}$.
    At finite temperature, $\Omega_f = 2\mathbf{q}\cdot\boldsymbol{\sigma}$ and $\nu = \coth(D_b/2)$.
    """

    q: Array
    squeeze: Array
    lam: Array
    D_b: Array | None

    sector = "lang_firsov"

    def expect(self, H):
        """Total physical energy across the lattice (divide by lattice size for energy per site)."""
        _, r, _, _, X, P = reference(self)
        return H.hopping.size * _energy_per_site(H, self.lam, r, X, P)[0]

    def entropy(self):
        if self.D_b is None:
            return jnp.zeros((), self.q.dtype)
        q_norm, _ = singlet_covariance(self.q)
        return jnp.sum(
            bosons.mode_entropy(self.D_b) + 2 * fermions.mode_entropy(2 * q_norm)
        )

    def is_pure(self):
        return self.D_b is None

    @property
    def needs_retraction(self) -> bool:
        return self.D_b is None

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


def _unit(q):
    return q / jnp.linalg.norm(q, axis=0)


def initial_state(model: Model, T: float, pairing: float = 0.1) -> State:
    r"""Initialize a trial state with pairing seeded in the Gaussian reference (leaving the Hamiltonian unmodified) and $\lambda_0 = g/\omega_b$."""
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


def reference(state: State) -> tuple[Array | None, Array, Array, Array | float, Array, Array]:
    r"""Covariances of the Gaussian reference in momentum space, as `(q_norm, r, scale, nu, X, P)`.

    `r` is the unit pairing and normal vector scaled by its thermal polarization, so its
    inverse Fourier transform gives $-2F_{ij}$ and $\delta_{ij} - 2\rho_{ij}$. `X` and `P` are
    the phonon position and momentum variances $\nu e^{\pm s}$ with `scale` $= e^s$, and
    `q_norm` is $|\mathbf{q}|$ (`None` on the pure manifold).
    """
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
    r"""Total energy except for the position block; keep $D_{\mathbf{q}}$ as auxiliary output."""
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
    q_norm, r, _, _, X, P = reference(state)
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


def rhs(state: State, model: Model, T: float) -> State:
    """Projected SM43–46 with the uniform displacement solved analytically."""
    q_norm, r, scale, nu, _, P = reference(state)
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
) -> SolveResult:
    """Relax to a stationary point, returning an unchecked `SolveResult` with the state as `value`.

    Uses a default tolerance of $10^{-9}$ in `float64` and $10^{-4}$ in
    `float32`. Reduce `dt` for stiff phonons or low temperatures, and check
    multiple seeds and step sizes when comparing competing branches.
    """
    state = initial_state(model, T, pairing)
    if tol is None:
        tol = 1e-9 if state.q.dtype == jnp.float64 else 1e-4
    # An array temperature is traced: a sweep over T compiles once.
    point = minimizers.minimize(
        model, state, "flow", T=jnp.asarray(T) if T else None, dt=dt, tol=tol, max_steps=max_steps
    ).to_host()
    if T > 0 and point.converged and not point.value.is_mixed_interior():
        raise RuntimeError("Invalid boson spectrum; reduce the integration step.")
    return point
