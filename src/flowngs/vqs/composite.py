"""Bose–Fermi Gaussian products and their unitary transformations."""

from copy import replace
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ..gaussian import bosons, fermions
from ..transformations import Unitary
from ._base import _boson_fields, _EnergyState, _fermion_field, _gradient
from .gaussian import BosonGaussian, FermionGaussian


class DensityMoments(NamedTuple):
    """Physical contractions for density-coupled models; no normal ordering."""

    rho: Array  # <c†_i c_j>
    nn: Array  # <n_i n_j>
    x: Array
    xx: Array
    pp: Array
    xn: Array  # <x_a n_i>


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ProductGaussian(_EnergyState):
    """Independent oscillator and Nambu Gaussian factors, jointly optimized."""

    sector = "bose_fermi"
    bosons: BosonGaussian
    fermions: FermionGaussian

    def density_moments(self) -> DensityMoments:
        G = self.fermions.Gamma_f
        n, D = fermions.density_correlations(G)
        b = self.bosons
        x, p = jnp.split(b.Delta_R, 2)
        return DensityMoments(
            G[n.size :, n.size :],
            D + jnp.outer(n, n),
            x,
            b.Gamma_b[: x.size, : x.size] + jnp.outer(x, x),
            b.Gamma_b[x.size :, x.size :] + jnp.outer(p, p),
            jnp.outer(x, n),
        )

    def entropy(self):
        return self.bosons.entropy() + self.fermions.entropy()

    def is_mixed_interior(self):
        return self.bosons.is_mixed_interior() & self.fermions.is_mixed_interior()

    def evolution_state(self, H, *, real_time):
        if jnp.iscomplexobj(self.fermions.Gamma_f):
            return self
        return replace(
            self,
            fermions=self.fermions.evolution_state(
                H, real_time=real_time or getattr(H, "complex_frame", False)
            ),
        )

    def _project(self, grad, *, real_time):
        d, h_b = _boson_fields(grad.bosons)
        h_f = _fermion_field(grad.fermions)
        b, f = self.bosons, self.fermions
        if real_time:
            d = bosons._apply_sigma(d, axis=0)
            db = bosons.real_time_rhs(b.Gamma_b, h_b)
            df = fermions.real_time_rhs(f.Gamma_f, h_f)
        else:
            d = -b.Gamma_b @ d
            db = bosons.imaginary_time_rhs(b.Gamma_b, h_b)
            df = fermions.imaginary_time_rhs(f.Gamma_f, h_f)
        return ProductGaussian(BosonGaussian(d, db), FermionGaussian(df))

    def real_time_rhs(self, H):
        state = self.evolution_state(H, real_time=True)
        return state._project(jax.grad(H.energy)(state), real_time=True)

    def imaginary_time_rhs(self, H, T=None):
        state = self.evolution_state(H, real_time=False)
        return state._project(_gradient(state, H, T), real_time=False)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class NonGaussian[U: Unitary](_EnergyState):
    """A product reference and a variational unitary, not a nonunitary filter.

    Transformations provide their own contraction and horizontal lift.
    Moving real time requires a gate with its own symplectic projection.
    For dynamics at fixed U use operator.InFrame.
    """

    sector = "bose_fermi"
    reference: ProductGaussian
    transformation: U

    def __post_init__(self):
        if not isinstance(self.transformation, Unitary):
            raise TypeError("This chart requires a unitary transformation.")

    def density_moments(self) -> DensityMoments:
        return self.transformation.density_moments(self.reference)

    def entropy(self):
        return self.reference.entropy()

    def is_mixed_interior(self):
        return self.reference.is_mixed_interior()

    def evolution_state(self, H, *, real_time):
        if jnp.iscomplexobj(self.reference.fermions.Gamma_f):
            return self
        return replace(
            self, reference=self.reference.evolution_state(H, real_time=True)
        )

    @property
    def supports_real_time(self):
        return hasattr(self.transformation, "real_time_tangent")

    def _project(self, H, T, *, real_time):
        state = self.evolution_state(H, real_time=real_time)
        grad = _gradient(state, H, T)
        ref = state.reference
        v = ref._project(grad.reference, real_time=real_time)
        U = state.transformation
        project = U.real_time_tangent if real_time else U.imaginary_time_tangent
        return NonGaussian(*project(ref, v, grad.reference, grad.transformation))

    def imaginary_time_rhs(self, H, T=None):
        """Projected descent of E or E−TS, including U†∂U."""
        return self._project(H, T, real_time=False)

    def real_time_rhs(self, H):
        """Symplectic evolution of both gate and reference; not fixed-frame dynamics."""
        return self._project(H, None, real_time=True)
