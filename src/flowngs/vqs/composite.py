"""Composite product states and transformed non-Gaussian variational states."""

from copy import replace
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ..gaussian import bosons, fermions
from ..transformations import Transformation, Unitary
from ._base import _EnergyState, _gradient, boson_fields, fermion_field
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

    def is_pure(self):
        return self.bosons.is_pure() & self.fermions.is_pure()

    def is_mixed_interior(self):
        return self.bosons.is_mixed_interior() & self.fermions.is_mixed_interior()

    @property
    def needs_retraction(self) -> bool:
        return bool(self.bosons.needs_retraction or self.fermions.needs_retraction)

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
        d, h_b = boson_fields(grad.bosons)
        h_f = fermion_field(grad.fermions)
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
class ProductState(_EnergyState):
    """Generic tensor product of arbitrary independent variational states."""

    factors: tuple

    @property
    def sector(self):
        return tuple(f.sector for f in self.factors)

    @property
    def needs_retraction(self) -> bool:
        return any(
            getattr(f, "needs_retraction", hasattr(f, "retract")) for f in self.factors
        )

    def entropy(self):
        return sum(f.entropy() for f in self.factors)

    def is_pure(self):
        res = True
        for f in self.factors:
            res = res & f.is_pure()
        return res

    def is_mixed_interior(self):
        res = True
        for f in self.factors:
            res = res & f.is_mixed_interior()
        return res

    def retract(self):
        return ProductState(
            tuple(f.retract() if hasattr(f, "retract") else f for f in self.factors)
        )

    def retract_step(self, tangent, h):
        return ProductState(
            tuple(
                f.retract_step(df, h)
                if hasattr(f, "retract_step")
                else jax.tree.map(lambda y, dy: y + h * dy, f, df)
                for f, df in zip(self.factors, tangent.factors, strict=True)
            )
        )

    def evolution_state(self, H, *, real_time):
        return ProductState(
            tuple(
                f.evolution_state(H, real_time=real_time)
                if hasattr(f, "evolution_state")
                else f
                for f in self.factors
            )
        )

    def _project(self, grad, *, real_time):
        return ProductState(
            tuple(
                f._project(g, real_time=real_time)
                for f, g in zip(self.factors, grad.factors, strict=True)
            )
        )

    def real_time_rhs(self, H):
        state = self.evolution_state(H, real_time=True)
        return state._project(jax.grad(H.energy)(state), real_time=True)

    def imaginary_time_rhs(self, H, T=None):
        state = self.evolution_state(H, real_time=False)
        return state._project(_gradient(state, H, T), real_time=False)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class TransformedState[R, U: Transformation](_EnergyState):
    """Any variational reference dressed by a unitary or nonunitary transformation."""

    reference: R
    transformation: U

    @property
    def sector(self):
        return (
            getattr(self.transformation, "physical_sector", None)
            or self.reference.sector
        )

    @property
    def needs_retraction(self) -> bool:
        ref_r = getattr(
            self.reference, "needs_retraction", hasattr(self.reference, "retract")
        )
        u_r = getattr(
            self.transformation,
            "needs_retraction",
            hasattr(self.transformation, "retract"),
        )
        return bool(ref_r or u_r)

    def density_moments(self) -> DensityMoments:
        return self.transformation.density_moments(self.reference)

    def entropy(self):
        if not getattr(self.transformation, "is_unitary", True):
            raise TypeError(
                "A nonunitary filter does not preserve the reference spectrum/entropy."
            )
        return self.reference.entropy()

    def is_pure(self):
        return self.reference.is_pure()

    def is_mixed_interior(self):
        if not getattr(self.transformation, "is_unitary", True):
            return False
        return self.reference.is_mixed_interior()

    def retract(self):
        ref = (
            self.reference.retract()
            if hasattr(self.reference, "retract")
            else self.reference
        )
        U = (
            self.transformation.retract()
            if hasattr(self.transformation, "retract")
            else self.transformation
        )
        return type(self)(ref, U)

    def retract_step(self, tangent, h):
        ref = (
            self.reference.retract_step(tangent.reference, h)
            if hasattr(self.reference, "retract_step")
            else jax.tree.map(lambda y, dy: y + h * dy, self.reference, tangent.reference)
        )
        U = (
            self.transformation.retract_step(tangent.transformation, h)
            if hasattr(self.transformation, "retract_step")
            else jax.tree.map(
                lambda y, dy: y + h * dy, self.transformation, tangent.transformation
            )
        )
        return type(self)(ref, U)

    def evolution_state(self, H, *, real_time):
        need_complex = (
            real_time
            or getattr(self.transformation, "complex_frame", False)
            or getattr(H, "complex_frame", False)
        )
        ref = self.reference
        if hasattr(ref, "evolution_state"):
            ref = ref.evolution_state(H, real_time=need_complex)
        return type(self)(ref, self.transformation)

    @property
    def supports_real_time(self):
        return hasattr(self.transformation, "real_time_tangent") or hasattr(
            self, "tangent_geometry"
        )

    def _project(self, H, T, *, real_time):
        state = self.evolution_state(H, real_time=real_time)
        U = state.transformation
        ref = state.reference
        if hasattr(U, "full_tangent"):
            return type(self)(*U.full_tangent(ref, H, T, real_time=real_time))
        grad = _gradient(state, H, T)
        v = ref._project(grad.reference, real_time=real_time)
        project = U.real_time_tangent if real_time else U.imaginary_time_tangent
        return type(self)(*project(ref, v, grad.reference, grad.transformation))

    def imaginary_time_rhs(self, H, T=None):
        """Projected descent of E or E−TS, including U†∂U."""
        return self._project(H, T, real_time=False)

    def real_time_rhs(self, H):
        """Symplectic evolution of both gate and reference; not fixed-frame dynamics."""
        return self._project(H, None, real_time=True)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class NonGaussian[U: Unitary](TransformedState):
    """A variational reference and a unitary transformation, not a nonunitary filter.

    Transformations provide their own contraction and horizontal lift.
    Moving real time requires a gate with its own symplectic projection.
    For dynamics at fixed U use operator.InFrame.
    """

    def __post_init__(self):
        if not isinstance(self.transformation, Unitary):
            raise TypeError("This chart requires a unitary transformation.")
