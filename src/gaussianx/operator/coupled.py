r"""Spin–boson, Holstein, and electron–phonon Hamiltonians and their transformed frames."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ..gaussian import bosons, overlap
from ..vqs import Coherent, TransformedState
from .terms import (
    OperatorSum,
    bose_fermi_density_word,
    boson_quadratic_word,
    factor_word,
    fermion_density_density_word,
    fermion_quadratic_word,
)


# ---------------------------------------------------------------------------
# Pure Layer-2 energy and field kernels (shared downward with Layer-4 models)
# ---------------------------------------------------------------------------


def _spin_boson_free(k: Array, g: Array) -> tuple[Array, Array]:
    return jnp.tile(k, 2), jnp.concatenate((g, jnp.zeros_like(g)))


def _spin_boson_energy_terms(
    d: Array, Gamma_b: Array | None, k: Array, g: Array, Delta: float | Array
) -> tuple[Array, Array, Array]:
    w, force = _spin_boson_free(k, g)
    if Gamma_b is None:
        s, occupation = d @ d, d**2
    else:
        u = bosons.apply_sigma(d, axis=-1)
        s, occupation = u @ Gamma_b @ u, d**2 + Gamma_b.diagonal() - 1
    mx = jnp.exp(-s / 2)
    E = w @ occupation / 4 - (force @ d + Delta * mx) / 2
    return E, mx, s


def _spin_boson_fields(
    state: tuple[Array, Array], k: Array, g: Array, Delta: float | Array
) -> tuple[Array, Array]:
    r"""$h_\Delta$ and $h_b$ from the inverse-covariance extension of Eq. (99)."""
    d, Gamma_b = state
    w, force = _spin_boson_free(k, g)
    v = jnp.linalg.solve(Gamma_b, d)
    D = Delta * jnp.exp(-(d @ v) / 2)
    return w * d - force + D * v, jnp.diag(w) - D * jnp.outer(v, v)


def _polaron_logdet(G: Array, D: Array) -> Array:
    r"""Continuous $\ln\det[I + (G - I)D]$ via `overlap.continuous_logdet`.

    Drop $q = 0$ (identity column). On the active modes $D^{-1} = I + iB$, so
    $\det[I + (G - I)D] = \det(G + iB) / \det(I + iB)$ with $\mathrm{Re}(G + iB) = G \succ 0$.
    """
    active = D != 0
    b = (1 / jnp.where(active, D, 1)).imag
    A = jnp.where(active[:, None] & active[None, :], G, jnp.eye(len(D), dtype=G.dtype))
    return overlap.continuous_logdet(A + 1j * jnp.diag(b)) - jnp.log(1 + 1j * b).sum()


def _polaron_energy(
    Delta_R: Array,
    Gamma_b: Array | None,
    k,
    g,
    ssh,
    omega,
    t0,
    *,
    real_chart: bool = False,
) -> Array:
    n = Delta_R.size // 2
    x, p = jnp.split(Delta_R, 2)
    f = jnp.exp(2j * jnp.pi * jnp.arange(n) / n)
    D = (1 - f) / 2
    number = Delta_R @ Delta_R / 4
    if Gamma_b is not None:
        number += (jnp.trace(Gamma_b) - 2 * n) / 4
    if Gamma_b is None:
        # Coherent chart: M=I, so neither the covariance nor a solve is needed.
        logdet, quad, y_p = 0.0, D @ (x**2 + p**2), p
    elif real_chart:
        # Two independent blocks, only the displaced one needs a solve.
        C, C_inv = Gamma_b[:n, :n], Gamma_b[n:, n:]
        eye = jnp.eye(n)
        M = eye + (C - eye) * D
        P = eye + (C_inv - eye) * D

        # For a pure block pair det(MP) = positive factor times
        # det(I-(Af)^2), A=(C-I)/(C+I). The log series bounds its
        # absolute phase by sum a²/(1-a²) = squeezed occupation.
        def principal():
            s, u = jnp.linalg.slogdet(M)
            r, v = jnp.linalg.slogdet(P)
            return u + v + 1j * jnp.angle(s * r)

        logdet = jax.lax.cond(
            jnp.trace(Gamma_b) - 2 * n < 4 * jnp.pi,
            principal,
            lambda: _polaron_logdet(C, D) + _polaron_logdet(C_inv, D),
        )
        y = jnp.linalg.solve(M, (x + p).astype(M.dtype))
        quad = y @ (D * (x + p))
        y_p = y
    else:
        D2 = jnp.tile(D, 2)
        eye = jnp.eye(2 * n)
        M = eye + (Gamma_b - eye) * D2
        logdet = _polaron_logdet(Gamma_b, D2)
        y = jnp.linalg.solve(M, Delta_R.astype(M.dtype))
        quad = y @ (D2 * Delta_R)
        y_p = y[n:]
    translation = jnp.exp(-1j * k - logdet / 2 - quad / 2)
    # Combine l=±1 in Eq. (56): g_+ = g(f-1)/√N, g_-* = -g_+.
    coupling = jnp.where(ssh, 2 * (translation * (1j * (f - 1) @ y_p)).real, x.sum())
    return omega * number - 2 * t0 * translation.real + g * coupling / jnp.sqrt(n)


def _polaron_energy_sym(
    Delta_R: Array, Gamma_b: Array | None, k, g, ssh=False, omega=0.5, t0=1.0
) -> Array:
    """Holstein (Eq. 56) or SSH (Eq. 51). `Gamma_b=None` denotes the coherent chart."""
    if Gamma_b is not None:
        Gamma_b = (Gamma_b + Gamma_b.T) / 2
    return _polaron_energy(Delta_R, Gamma_b, k, g, ssh, omega, t0)


def _holstein_nearest_neighbor(
    shape: tuple[int, ...], omega_b: float, g: float, t: float = 1.0
) -> Holstein:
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
    return Holstein(hopping, omega_b, g)


# ---------------------------------------------------------------------------
# Layer-2 Hamiltonian containers
# ---------------------------------------------------------------------------


class Holstein(NamedTuple):
    r"""Real inversion-even bipartite hopping $t_r$, phonon frequency $\omega_b$, and coupling $g$."""

    hopping: Array
    omega_b: float
    g: float
    sector = "lang_firsov"

    nearest_neighbor = staticmethod(_holstein_nearest_neighbor)


@dataclass(frozen=True)
class SpinBosonSystem:
    r"""Spin-1/2 sites coupled linearly to bosonic modes through $\sigma^x$.

    $$
    H = \sum_{j=1}^{N} \frac{\omega_{0,j}}{2}\sigma_j^z
      + \sum_{l,m=1}^{N_b} \Omega_{lm} a_l^\dagger a_m
      + \sum_{l=1}^{N_b}\sum_{j=1}^{N} g_{lj} \sigma_j^x (a_l + a_l^\dagger).
    $$

    `Omega` is symmetrized. `g` is a scalar or a vector of length $N_b$ when every
    spin has its own mode ($N = N_b$, $g_{lj} = g_l\delta_{lj}$), or an $(N_b, N)$
    matrix. A scalar `omega_0` is broadcast to all $N$ spins. The Dicke model is
    $N_b = 1$; the Rabi–Hubbard model has one mode per spin.
    """

    omega_0: Array
    Omega: Array
    g: Array

    def __post_init__(self) -> None:
        Om = jnp.asarray(self.Omega, dtype=jnp.float64)
        if Om.ndim != 2 or Om.shape[0] != Om.shape[1] or Om.shape[0] < 1:
            raise ValueError(f"Omega must be square (N_b, N_b), got shape {Om.shape}.")
        n_b = Om.shape[0]
        g = jnp.asarray(self.g, dtype=jnp.float64)
        if g.ndim == 0:
            g = jnp.full((n_b,), g)
        if g.shape[0] != n_b or g.ndim > 2:
            raise ValueError(f"g must be scalar, ({n_b},) or ({n_b}, N), got shape {g.shape}.")
        n = n_b if g.ndim == 1 else g.shape[1]
        w0 = jnp.asarray(self.omega_0, dtype=jnp.float64)
        if w0.ndim == 0:
            w0 = jnp.full((n,), w0)
        if w0.shape != (n,):
            raise ValueError(f"omega_0 must be scalar or shape ({n},), got {w0.shape}.")
        object.__setattr__(self, "omega_0", w0)
        object.__setattr__(self, "Omega", (Om + Om.T) / 2)
        object.__setattr__(self, "g", g)

    @property
    def coupling(self) -> Array:
        r"""Coupling matrix $g_{lj}$ of shape $(N_b, N)$."""
        return jnp.diag(self.g) if self.g.ndim == 1 else self.g

    @property
    def n_sites(self) -> int:
        """Number of spins $N$."""
        return int(self.omega_0.shape[0])

    @property
    def n_modes(self) -> int:
        """Number of bosonic modes $N_b$."""
        return int(self.Omega.shape[0])


class SpinBoson(NamedTuple):
    """Ohmic or discrete bath in the even-parity Gaussian frame (1707.05902)."""

    k: Array
    g: Array
    Delta: float

    sector = "boson"
    pure_only = True

    def energy(self, state):
        G = None if isinstance(state, Coherent) else state.Gamma_b
        return _spin_boson_energy_terms(state.Delta_R, G, *self)[0]

    def fields(self, state):
        return _spin_boson_fields((state.Delta_R, state.Gamma_b), *self)


class Polaron(NamedTuple):
    """Single-electron LLP sector. `ssh=False` gives the Holstein vertex."""

    k: float
    g: float
    ssh: bool = False
    omega: float = 0.5
    t0: float = 1.0

    sector = "boson"
    pure_only = True

    def energy(self, state):
        G = None if isinstance(state, Coherent) else state.Gamma_b
        return _polaron_energy_sym(state.Delta_R, G, *self)


class DensityPhonon(NamedTuple):
    r"""Arbitrary Hermitian hopping, real symmetric springs, and density interaction.

    $$
    H = c^\dagger t c + \tfrac{1}{4}(x^T K_x x + p^T K_p p) + x^T B_x n + \tfrac{1}{2} n^T V n + \text{const}.
    $$

    One column per spin orbital; the zero-point energy is included by default.
    """

    hopping: Array
    K_x: Array
    K_p: Array
    B_x: Array
    V: Array | None = None
    constant: float = 0.0
    sector = "bose_fermi"

    def energy(self, state):
        m = state.density_moments()
        E = jnp.sum(self.hopping * m.rho).real + self.constant
        E += (jnp.sum(self.K_x * m.xx) + jnp.sum(self.K_p * m.pp)) / 4
        E += jnp.sum(self.B_x * m.xn)
        return E if self.V is None else E + jnp.sum(self.V * m.nn) / 2

    def to_operator_sum(
        self,
        boson_factor: int = 0,
        fermion_factor: int = 1,
    ) -> OperatorSum:
        r"""Convert this electron–phonon Hamiltonian into a Layer-2 `OperatorSum`."""
        K_x = jnp.asarray(self.K_x)
        K_p = jnp.asarray(self.K_p)
        n_b = K_x.shape[0]
        z_b = jnp.zeros((n_b, n_b), dtype=jnp.result_type(K_x, K_p))
        h_b = jnp.block([[K_x, z_b], [z_b, K_p]])
        terms = [
            factor_word(
                boson_factor,
                boson_quadratic_word(h_b, kind="boson_quadrature", sector="boson"),
                sector="bose_fermi",
            ),
            factor_word(
                fermion_factor,
                fermion_quadratic_word(self.hopping, kind="fermion_hopping", sector="fermion"),
                sector="bose_fermi",
            ),
            bose_fermi_density_word(self.B_x, sector="bose_fermi"),
        ]
        if self.V is not None:
            terms.append(
                factor_word(
                    fermion_factor,
                    fermion_density_density_word(self.V, sector="fermion"),
                    sector="bose_fermi",
                )
            )
        return OperatorSum(tuple(terms), constant=self.constant, sector="bose_fermi")


class InFrame(NamedTuple):
    r"""Operator $U^\dagger H U$ evaluated in a fixed transformed frame, holding $U$ static during optimization or evolution."""

    hamiltonian: object
    transformation: object

    @property
    def sector(self):
        return (
            getattr(self.transformation, "reference_sector", None)
            or self.hamiltonian.sector
        )

    @property
    def complex_frame(self) -> bool:
        return bool(
            getattr(self.transformation, "complex_frame", False)
            or getattr(self.hamiltonian, "complex_frame", False)
        )

    @property
    def pure_only(self) -> bool:
        return bool(
            getattr(self.hamiltonian, "pure_only", False)
            or not getattr(self.transformation, "is_unitary", True)
        )

    def energy(self, state):
        return self.hamiltonian.energy(TransformedState(state, self.transformation))
