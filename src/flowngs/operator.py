"""Hamiltonians in physical units. No optimizer, initial state or timestep."""

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from . import fermions, impurity, polaron
from .holstein import Model as Holstein
from .vqs import Coherent, NonGaussian, SpinSlater

__all__ = [
    "DensityPhonon",
    "Harmonic",
    "Holstein",
    "Hubbard",
    "InFrame",
    "Polaron",
    "QuadraticFermion",
    "SlaterVariance",
    "SpinBoson",
]


class Harmonic(NamedTuple):
    """H = Rᵀ h_b R / 4 + linearᵀ R + constant, including zero point by default."""

    h_b: Array
    linear: Array | float = 0.0
    constant: float = 0.0

    sector = "boson"

    def energy(self, state):
        d = state.Delta_R
        trace = (
            jnp.trace(self.h_b)
            if isinstance(state, Coherent)
            else jnp.sum(self.h_b * state.Gamma_b)
        )
        return (d @ self.h_b @ d + trace) / 4 + jnp.sum(self.linear * d) + self.constant


class QuadraticFermion(NamedTuple):
    """H = C† H_f C / 2 + constant; H_f must have BdG particle–hole symmetry."""

    H_f: Array
    constant: float = 0.0

    sector = "fermion"

    def energy(self, state):
        # Γ_f = ⟨C C†⟩, not the one-particle density matrix.
        return (
            jnp.trace(self.H_f) - jnp.vdot(self.H_f, state.Gamma_f)
        ).real / 2 + self.constant


class SlaterVariance(NamedTuple):
    """Orthogonal excitation weights in energy squared, not per-site values."""

    singles: Array
    doubles: Array

    @property
    def total(self) -> Array:
        return self.singles + self.doubles


class Hubbard(NamedTuple):
    """Spin-independent one-body matrix (including −μ) and onsite U. Down block first."""

    hopping: Array
    U: Array | float

    sector = "fermion"

    @classmethod
    def square(
        cls,
        shape: tuple[int, int],
        *,
        U: float | Array,
        t: float = 1.0,
        t_prime: float = 0.0,
        pbc: bool = True,
    ):
        """Square Hubbard model with axial −t and both diagonal −t′ bonds.

        Use site x*Ly+y, one entry per directed pair, periodic in both
        directions if pbc, otherwise open. No −μ term or Hartree shift.
        Coincident periodic neighbors on a length-two axis count once.
        For complex hoppings supply an explicit Hermitian hopping matrix.
        """

        def adjacent(L):
            x = jnp.arange(L)
            delta = jnp.abs(x[:, None] - x)
            if pbc:
                delta = jnp.minimum(delta, L - delta)
            return (delta == 1).astype(jnp.result_type(t, t_prime, 1.0))

        Lx, Ly = shape
        A, B = adjacent(Lx), adjacent(Ly)
        H = -t * (
            jnp.kron(A, jnp.eye(Ly, dtype=B.dtype))
            + jnp.kron(jnp.eye(Lx, dtype=A.dtype), B)
        )
        return cls(H - t_prime * jnp.kron(A, B), U)

    def energy(self, state):
        if isinstance(state, SpinSlater):
            down, up = state.down, state.up

            def kinetic(X):
                return jnp.vdot(X, self.hopping @ X).real

            def density(X):
                return jnp.sum((X.conj() * X).real, axis=1)

            return (
                kinetic(down)
                + kinetic(up)
                + jnp.sum(self.U * density(down) * density(up))
            )
        G = state.Gamma_f
        N = self.hopping.shape[0]
        if G.shape != (4 * N, 4 * N):
            raise ValueError(
                "Hubbard needs two spin orbitals per site, then Nambu doubling."
            )
        rho = G[2 * N :, 2 * N :]
        n, D = fermions.density_correlations(G)
        doublons = n[:N] * n[N:] + jnp.diag(D[:N, N:])
        return jnp.sum(self.hopping * (rho[:N, :N] + rho[N:, N:])).real + jnp.sum(
            self.U * doublons
        )

    def slater_variance(self, state: SpinSlater) -> Array:
        """Return the physical Var(H) of a spin-separated Slater ket."""
        return self.variance_components(state).total

    def variance_components(self, state: SpinSlater) -> SlaterVariance:
        """Split Var(H) into single and double particle–hole weights.

        The two single excitations have squared norms equal to the two
        occupied-space descent speeds. The residual is Σᵢ Uᵢ δnᵢ↓ δnᵢ↑;
        its squared norm factorizes into connected density covariances.
        Neither imaginary-time stationarity nor a small gradient sets this
        double excitation to zero.
        """

        def correlations(X):
            P = X @ X.conj().T
            return jnp.diag(jnp.diag(P).real) - (P * P.conj()).real

        v = state.imaginary_time_rhs(self)
        singles = jnp.vdot(v.down, v.down).real + jnp.vdot(v.up, v.up).real
        D = correlations(state.down) * correlations(state.up)
        return SlaterVariance(singles, jnp.sum((D * self.U).T * self.U))


class SpinBoson(NamedTuple):
    """Ohmic or discrete bath in the even-parity Gaussian frame (1707.05902)."""

    k: Array
    g: Array
    Delta: float

    sector = "boson"
    pure_only = True

    def energy(self, state):
        G = None if isinstance(state, Coherent) else state.Gamma_b
        return impurity._energy_terms(state.Delta_R, G, *self)[0]

    def fields(self, state):
        return impurity.fields((state.Delta_R, state.Gamma_b), *self)


class Polaron(NamedTuple):
    """Single-electron LLP sector. ssh=False gives the Holstein vertex."""

    k: float
    g: float
    ssh: bool = False
    omega: float = 0.5
    t0: float = 1.0

    sector = "boson"
    pure_only = True

    def energy(self, state):
        G = None if isinstance(state, Coherent) else state.Gamma_b
        return polaron.energy(state.Delta_R, G, *self)


class DensityPhonon(NamedTuple):
    """Arbitrary Hermitian hopping, real symmetric springs and density interaction.

    H = c† t c + (xᵀ K_x x + pᵀ K_p p)/4 + xᵀ B_x n + nᵀ V n/2 + constant.
    One column per spin orbital; the zero point is included by default.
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


class InFrame(NamedTuple):
    """U† H U. The transformation belongs to the operator, not the optimizer."""

    hamiltonian: object
    transformation: object
    sector = "bose_fermi"
    complex_frame = True

    def energy(self, state):
        return self.hamiltonian.energy(NonGaussian(state, self.transformation))
