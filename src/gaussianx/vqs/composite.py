"""Composite product states and transformed non-Gaussian variational states."""

from copy import replace
from dataclasses import dataclass
from functools import reduce
from operator import and_
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from .._state import Composite
from .._words import as_operator_sum, contract_words, evaluate_pulled, unwrap_transformations
from ..gaussian import fermions
from ..transformations import Transformation, Unitary
from ._base import ProjectedFlow
from .gaussian import BosonGaussian, FermionGaussian


def _find_bose_fermi_indices(sub_states: tuple) -> tuple[int, int]:
    """Locate the unique boson and fermion factor indices in a product state."""
    b_idx = None
    f_idx = None
    for i, st in enumerate(sub_states):
        if st.sector == "boson" or hasattr(st, "Delta_R"):
            if b_idx is None:
                b_idx = i
        if st.sector in ("fermion", "exact_fermion") or hasattr(st, "Gamma_f"):
            if f_idx is None:
                f_idx = i
    if b_idx is None or f_idx is None:
        raise ValueError(
            "bose_fermi_density word requires both a boson factor and a fermion factor."
        )
    return b_idx, f_idx


def _fermion_factor_density(fer, n_cols: int) -> Array:
    """Extract site or spin-orbital densities from a Gaussian or exact fermion factor."""
    if hasattr(fer, "Gamma_f"):
        N_f = fer.Gamma_f.shape[-1] // 2
        return jnp.diagonal(fer.Gamma_f[N_f:, N_f:])
    if hasattr(fer, "site_densities"):
        n_dn, n_up = fer.site_densities()
        if n_cols == 2 * n_dn.shape[-1]:
            return jnp.concatenate([n_dn, n_up], axis=-1)
        return n_dn + n_up
    raise TypeError(
        f"Cannot extract densities from matter factor {type(fer).__name__} (sector={fer.sector!r})."
    )


def _contract_product_word(sub_states: tuple, word):
    """Contract a structured `OperatorWord` across independent product factors."""
    kind = word.kind
    if kind == "factor":
        idx = word.aux["factor_index"]
        inner = word.aux["word"]
        return word.coeff * contract_words(inner, sub_states[idx])

    if kind == "product":
        factor_words = word.aux
        if len(factor_words) != len(sub_states):
            raise ValueError(
                f"product_word has {len(factor_words)} factors, expected {len(sub_states)}."
            )
        val = word.coeff
        for st, fw in zip(sub_states, factor_words, strict=True):
            if fw is not None:
                val = val * contract_words(fw, st)
        return val

    if kind == "bose_fermi_density":
        b_idx, f_idx = _find_bose_fermi_indices(sub_states)
        bos, fer = sub_states[b_idx], sub_states[f_idx]
        N_b = bos.Delta_R.shape[-1] // 2
        x = bos.Delta_R[:N_b]
        n = _fermion_factor_density(fer, word.coeff.shape[-1])
        return jnp.einsum("a,ai,i->", x, word.coeff, n)

    matches = [i for i, st in enumerate(sub_states) if st.sector == word.sector]
    if len(matches) == 1:
        return sub_states[matches[0]].contract_terms(word)

    raise ValueError(
        f"Unsupported or ambiguous OperatorWord kind={kind!r}, sector={word.sector!r} "
        f"for product state with sectors {tuple(st.sector for st in sub_states)}."
    )


def _contract_word_via_density_moments(m, word):
    """Evaluate density-phonon structured words on `DensityMoments` (for `LangFirsov` / `ConditionalWeyl`)."""
    kind = word.kind
    if kind == "factor":
        inner = as_operator_sum(word.aux["word"])
        total = jnp.asarray(inner.constant)
        for t in inner.terms:
            total = total + _contract_word_via_density_moments(m, t)
        return word.coeff * total

    if word.twist is not None:
        raise TypeError("DensityMoments evaluation does not support twisted words.")

    if kind == "fermion_hopping":
        return jnp.sum(word.coeff * m.rho)

    if kind == "fermion_density_density":
        V = word.coeff
        offset = word.aux
        if offset is None:
            return 0.5 * jnp.sum(V * m.nn)
        n = jnp.diagonal(m.rho)
        QQ = (
            m.nn
            + jnp.outer(offset, n)
            + jnp.outer(n, offset)
            + jnp.outer(offset, offset)
        )
        return 0.5 * jnp.sum(V * QQ)

    if kind == "bose_fermi_density":
        return jnp.sum(word.coeff * m.xn)

    if kind == "boson_quadrature":
        N_b = m.x.shape[0]
        h = word.coeff
        K_x = h[:N_b, :N_b]
        K_p = h[N_b:, N_b:]
        return 0.25 * (jnp.sum(K_x * m.xx) + jnp.sum(K_p * m.pp))

    if kind == "boson_quadrature_linear":
        N_b = m.x.shape[0]
        return jnp.sum(word.coeff[:N_b] * m.x)

    raise TypeError(
        f"Word kind {kind!r} is not supported via DensityMoments; "
        "transformation must implement pull_terms."
    )


class DensityMoments(NamedTuple):
    """Physical expectation values for density-coupled models (without normal ordering)."""

    rho: Array  # <c†_i c_j>
    nn: Array  # <n_i n_j>
    x: Array
    xx: Array
    pp: Array
    xn: Array  # <x_a n_i>


class _Product(Composite, ProjectedFlow):
    """Tensor product of independent states."""

    __slots__ = ()

    def entropy(self):
        return sum(part.entropy() for part in self.parts)

    def is_pure(self):
        return reduce(and_, (part.is_pure() for part in self.parts), True)

    def is_mixed_interior(self):
        return reduce(and_, (part.is_mixed_interior() for part in self.parts), True)

    def evolution_state(self, H, *, real_time):
        return self._map(lambda part: part.evolution_state(H, real_time=real_time))

    def _project(self, grad, *, real_time):
        return self._map(lambda part, g: part.project_tangent(g, real_time=real_time), grad)

    def contract_terms(self, word):
        return _contract_product_word(self.parts, word)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ProductGaussian(_Product):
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


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ProductState(_Product):
    """Generic tensor product of arbitrary independent variational states."""

    factors: tuple

    @property
    def sector(self):
        return tuple(f.sector for f in self.factors)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class TransformedState[R, U: Transformation](Composite, ProjectedFlow):
    r"""Any variational reference dressed by a unitary or nonunitary transformation.

    Its imaginary-time flow descends $E$ or $E - TS$ and includes the connection $U^\dagger \partial U$. In real time
    the transformation and the reference evolve together. For a transformation that stays fixed, use `operator.InFrame`.
    """

    reference: R
    transformation: U

    @property
    def sector(self):
        return self.reference.sector

    def density_moments(self) -> DensityMoments:
        return self.transformation.density_moments(self.reference)

    def entropy(self):
        if not self.transformation.is_unitary:
            raise TypeError("A nonunitary filter does not preserve the reference spectrum/entropy.")
        return self.reference.entropy()

    def is_pure(self):
        return self.reference.is_pure()

    def is_mixed_interior(self):
        return self.transformation.is_unitary and self.reference.is_mixed_interior()

    def evolution_state(self, H, *, real_time):
        real_time = real_time or self.transformation.complex_frame
        return replace(self, reference=self.reference.evolution_state(H, real_time=real_time))

    @property
    def supports_real_time(self):
        return hasattr(self.transformation, "real_time_tangent")

    def _chart(self, chart):
        """Coordinates of the whole from a chart of the reference."""
        joint = self.transformation.joint_chart(self.reference, chart)
        return lambda v: type(self)(*joint(v.reference, v.transformation))

    def tangent_chart(self):
        return self._chart(self.reference.tangent_chart())

    def thermal_chart(self):
        return self._chart(self.reference.thermal_chart())

    def _project(self, grad, *, real_time):
        U, ref = self.transformation, self.reference
        lift = U.real_time_tangent if real_time else U.imaginary_time_tangent
        v = ref.project_tangent(grad.reference, real_time=real_time)
        return type(self)(*lift(ref, v, grad.reference, grad.transformation))

    def _can_pull_back(self) -> bool:
        _, chain = unwrap_transformations(self)
        if chain and not chain[-1].is_unitary:
            return hasattr(chain[-1], "expect_filtered")
        return all(hasattr(U, "pull_terms") for U in chain)

    def _contract(self, operator):
        """Return the operator sum that was contracted and its raw (possibly complex) value."""
        if self._can_pull_back() or not hasattr(self.transformation, "density_moments"):
            return evaluate_pulled(operator, self)
        op = as_operator_sum(operator)
        moments = self.density_moments()
        total = jnp.asarray(op.constant)
        for word in op.terms:
            total = total + _contract_word_via_density_moments(moments, word)
        return op, total

    def contract_operator(self, operator):
        op, total = self._contract(operator)
        return total if op.complex_frame else jnp.real(total)

    def contract_terms(self, word):
        return self._contract(word)[1]


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class NonGaussian[U: Unitary](TransformedState):
    """Variational reference state dressed by a unitary transformation.

    Enforces unitarity of the transformation and rejects nonunitary filters.
    Each transformation supplies its own operator contraction and horizontal
    lift; moving-frame real-time evolution requires a transformation with a
    symplectic projection. For dynamics at fixed $U$, use `operator.InFrame`.
    """

    def __post_init__(self):
        if not (isinstance(self.transformation, Transformation) and self.transformation.is_unitary):
            raise TypeError("This chart requires a unitary transformation.")
