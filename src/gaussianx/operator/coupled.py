"""Spin-boson and electron-phonon Hamiltonians and their transformed frames."""

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from ..models import impurity, polaron
from ..vqs import Coherent, TransformedState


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
        return polaron.energy(state.Delta_R, G, *self)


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
