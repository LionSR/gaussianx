"""Composite product states and transformed non-Gaussian variational states."""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from .._compat import replace
from ..gaussian import bosons, fermions
from ..transformations import Transformation, Unitary
from ._base import _EnergyState, _gradient, boson_fields, fermion_field
from .gaussian import BosonGaussian, FermionGaussian


def _contract_sub(sub_state, sub_op):
    """Contract a single `OperatorWord` or `OperatorSum` on one product factor."""
    from ..operator.terms import OperatorSum, OperatorWord

    if isinstance(sub_op, OperatorWord):
        return sub_state.contract_terms(sub_op)
    if isinstance(sub_op, OperatorSum):
        total = jnp.asarray(sub_op.constant)
        for term in sub_op.terms:
            total = total + sub_state.contract_terms(term)
        return total
    raise TypeError(f"Expected OperatorWord or OperatorSum, got {type(sub_op).__name__}.")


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
    from ..operator.terms import OperatorWord

    kind = word.kind
    if kind == "factor":
        idx = word.aux["factor_index"]
        inner = word.aux["word"]
        return word.coeff * _contract_sub(sub_states[idx], inner)

    if isinstance(word.aux, dict) and "factor_index" in word.aux:
        idx = word.aux["factor_index"]
        inner = OperatorWord(
            kind=word.kind,
            sector=sub_states[idx].sector,
            coeff=word.coeff,
            sites=word.sites,
            ops=word.ops,
            twist=word.twist,
            charge_change=word.charge_change,
            aux=word.aux.get("aux", None),
        )
        return sub_states[idx].contract_terms(inner)

    if kind == "product":
        factor_words = word.aux
        if len(factor_words) != len(sub_states):
            raise ValueError(
                f"product_word has {len(factor_words)} factors, expected {len(sub_states)}."
            )
        val = word.coeff
        for st, fw in zip(sub_states, factor_words, strict=True):
            if fw is not None:
                val = val * _contract_sub(st, fw)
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


def _partial_contract_product(
    sub_states: tuple,
    operator,
    *,
    keep_index: int,
):
    """Contract all product factors except `keep_index` into an effective `OperatorSum`."""
    from ..operator.terms import (
        OperatorSum,
        OperatorWord,
        boson_linear_word,
        fermion_quadratic_word,
    )

    constant = jnp.asarray(operator.constant)
    kept_terms = []

    for word in operator.terms:
        kind = word.kind
        if kind == "factor":
            idx = word.aux["factor_index"]
            inner = word.aux["word"]
            if idx == keep_index:
                if isinstance(inner, OperatorWord):
                    kept_terms.append(inner * word.coeff)
                elif isinstance(inner, OperatorSum):
                    scaled = inner * word.coeff
                    kept_terms.extend(scaled.terms)
                    constant = constant + scaled.constant
            else:
                constant = constant + word.coeff * _contract_sub(sub_states[idx], inner)
            continue

        if isinstance(word.aux, dict) and "factor_index" in word.aux:
            idx = word.aux["factor_index"]
            inner = OperatorWord(
                kind=word.kind,
                sector=sub_states[idx].sector,
                coeff=word.coeff,
                sites=word.sites,
                ops=word.ops,
                twist=word.twist,
                charge_change=word.charge_change,
                aux=word.aux.get("aux", None),
            )
            if idx == keep_index:
                kept_terms.append(inner)
            else:
                constant = constant + sub_states[idx].contract_terms(inner)
            continue

        if kind == "product":
            factor_words = word.aux
            if len(factor_words) != len(sub_states):
                raise ValueError(
                    f"product_word has {len(factor_words)} factors, expected {len(sub_states)}."
                )
            scale = word.coeff
            for m, (st, fw) in enumerate(zip(sub_states, factor_words, strict=True)):
                if m != keep_index and fw is not None:
                    scale = scale * _contract_sub(st, fw)
            kept = factor_words[keep_index]
            if kept is None:
                constant = constant + scale
            elif isinstance(kept, OperatorWord):
                kept_terms.append(kept * scale)
            elif isinstance(kept, OperatorSum):
                scaled = kept * scale
                kept_terms.extend(scaled.terms)
                constant = constant + scaled.constant
            continue

        if kind == "bose_fermi_density":
            b_idx, f_idx = _find_bose_fermi_indices(sub_states)
            bos, fer = sub_states[b_idx], sub_states[f_idx]
            N_b = bos.Delta_R.shape[-1] // 2
            if keep_index == f_idx:
                x = bos.Delta_R[:N_b]
                kept_terms.append(
                    fermion_quadratic_word(
                        jnp.diag(x @ word.coeff),
                        kind="fermion_hopping",
                        sector=fer.sector,
                    )
                )
            elif keep_index == b_idx:
                n = _fermion_factor_density(fer, word.coeff.shape[-1])
                f_x = word.coeff @ n
                f_vec = jnp.concatenate([f_x, jnp.zeros_like(f_x)])
                kept_terms.append(
                    boson_linear_word(f_vec, kind="boson_quadrature_linear")
                )
            else:
                x = bos.Delta_R[:N_b]
                n = _fermion_factor_density(fer, word.coeff.shape[-1])
                constant = constant + jnp.einsum("a,ai,i->", x, word.coeff, n)
            continue

        matches = [i for i, st in enumerate(sub_states) if st.sector == word.sector]
        if len(matches) == 1:
            idx = matches[0]
            if idx == keep_index:
                kept_terms.append(word)
            else:
                constant = constant + sub_states[idx].contract_terms(word)
            continue

        raise ValueError(
            f"Unsupported or ambiguous OperatorWord kind={kind!r} in partial_contract_terms."
        )

    return OperatorSum(
        tuple(kept_terms),
        constant=constant,
        sector=sub_states[keep_index].sector,
        complex_frame=operator.complex_frame,
    )


def _contract_word_via_density_moments(m, word):
    """Evaluate density-phonon structured words on `DensityMoments` (for `LangFirsov` / `ConditionalWeyl`)."""
    from ..operator.terms import OperatorSum, OperatorWord

    kind = word.kind
    if kind == "factor":
        inner = word.aux["word"]
        if isinstance(inner, OperatorWord):
            return word.coeff * _contract_word_via_density_moments(m, inner)
        if isinstance(inner, OperatorSum):
            total = jnp.asarray(inner.constant)
            for t in inner.terms:
                total = total + _contract_word_via_density_moments(m, t)
            return word.coeff * total

    if isinstance(word.aux, dict) and "factor_index" in word.aux:
        inner = OperatorWord(
            kind=word.kind,
            sector=word.sector,
            coeff=word.coeff,
            sites=word.sites,
            ops=word.ops,
            twist=word.twist,
            charge_change=word.charge_change,
            aux=word.aux.get("aux", None),
        )
        return _contract_word_via_density_moments(m, inner)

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

    def retract(self):
        return ProductGaussian(self.bosons.retract(), self.fermions.retract())

    def retract_step(self, tangent, step):
        return ProductGaussian(
            self.bosons.retract_step(tangent.bosons, step),
            self.fermions.retract_step(tangent.fermions, step),
        )

    def riemannian_grad(self, euc_grad):
        return ProductGaussian(
            self.bosons.riemannian_grad(euc_grad.bosons),
            self.fermions.riemannian_grad(euc_grad.fermions),
        )

    def tangent_inner(self, u, v) -> Array:
        return self.bosons.tangent_inner(u.bosons, v.bosons) + self.fermions.tangent_inner(
            u.fermions, v.fermions
        )

    def transport(self, tangent, to_state):
        return ProductGaussian(
            self.bosons.transport(tangent.bosons, to_state.bosons),
            self.fermions.transport(tangent.fermions, to_state.fermions),
        )

    def project_tangent(self, euc_grad, *, real_time: bool = False):
        return self._project(euc_grad, real_time=real_time)

    def perturb(self, key, scale: float = 0.25):
        kb, kf = jax.random.split(key)
        return ProductGaussian(
            self.bosons.perturb(kb, scale=scale),
            self.fermions.perturb(kf, scale=scale),
        )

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

    def contract_terms(self, word):
        return _contract_product_word((self.bosons, self.fermions), word)

    def partial_contract_terms(self, operator, *, keep_index: int):
        return _partial_contract_product(
            (self.bosons, self.fermions), operator, keep_index=keep_index
        )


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

    @property
    def _retract_ode_stages(self) -> bool:
        return any(
            getattr(f, "needs_retraction", False) and getattr(f, "_retract_ode_stages", True)
            for f in self.factors
        )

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

    def riemannian_grad(self, euc_grad):
        return ProductState(
            tuple(
                f.riemannian_grad(g)
                if hasattr(f, "riemannian_grad")
                else jax.tree.map(
                    lambda x, gx: (gx.conj() if jnp.iscomplexobj(x) else jnp.real(gx)).astype(
                        x.dtype
                    ),
                    f,
                    g,
                )
                for f, g in zip(self.factors, euc_grad.factors, strict=True)
            )
        )

    def tangent_inner(self, u, v) -> Array:
        return sum(
            f.tangent_inner(uf, vf)
            for f, uf, vf in zip(self.factors, u.factors, v.factors, strict=True)
        )

    def transport(self, tangent, to_state):
        return ProductState(
            tuple(
                f.transport(tf, to_f)
                for f, tf, to_f in zip(
                    self.factors, tangent.factors, to_state.factors, strict=True
                )
            )
        )

    def project_tangent(self, euc_grad, *, real_time: bool = False):
        return ProductState(
            tuple(
                f.project_tangent(g, real_time=real_time)
                for f, g in zip(self.factors, euc_grad.factors, strict=True)
            )
        )

    def perturb(self, key, scale: float = 0.25):
        keys = jax.random.split(key, len(self.factors))
        return ProductState(
            tuple(
                f.perturb(k, scale=scale)
                for f, k in zip(self.factors, keys, strict=True)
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

    def contract_terms(self, word):
        return _contract_product_word(self.factors, word)

    def partial_contract_terms(self, operator, *, keep_index: int):
        return _partial_contract_product(self.factors, operator, keep_index=keep_index)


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

    @property
    def _retract_ode_stages(self) -> bool:
        ref_s = getattr(self.reference, "needs_retraction", False) and getattr(
            self.reference, "_retract_ode_stages", True
        )
        u_s = getattr(self.transformation, "needs_retraction", False) and getattr(
            self.transformation, "_retract_ode_stages", True
        )
        return bool(ref_s or u_s)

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
                lambda y, dy: (y + h * dy).astype(y.dtype),
                self.transformation,
                tangent.transformation,
            )
        )
        return type(self)(ref, U)

    def riemannian_grad(self, euc_grad):
        def _euc_default(obj, g):
            return jax.tree.map(
                lambda x, gx: (gx.conj() if jnp.iscomplexobj(x) else jnp.real(gx)).astype(
                    x.dtype
                ),
                obj,
                g,
            )

        ref_g = (
            self.reference.riemannian_grad(euc_grad.reference)
            if hasattr(self.reference, "riemannian_grad")
            else _euc_default(self.reference, euc_grad.reference)
        )
        u_g = (
            self.transformation.riemannian_grad(euc_grad.transformation)
            if hasattr(self.transformation, "riemannian_grad")
            else _euc_default(self.transformation, euc_grad.transformation)
        )
        return type(self)(ref_g, u_g)

    def tangent_inner(self, u, v) -> Array:
        ref_ip = (
            self.reference.tangent_inner(u.reference, v.reference)
            if hasattr(self.reference, "tangent_inner")
            else sum(
                jnp.real(jnp.sum(a.conj() * b))
                for a, b in zip(
                    jax.tree.leaves(u.reference), jax.tree.leaves(v.reference), strict=True
                )
            )
        )
        u_leaves_u = jax.tree.leaves(u.transformation)
        u_leaves_v = jax.tree.leaves(v.transformation)
        if hasattr(self.transformation, "tangent_inner"):
            u_ip = self.transformation.tangent_inner(u.transformation, v.transformation)
        elif u_leaves_u:
            u_ip = sum(
                jnp.real(jnp.sum(a.conj() * b))
                for a, b in zip(u_leaves_u, u_leaves_v, strict=True)
            )
        else:
            u_ip = jnp.asarray(0.0, dtype=ref_ip.dtype)
        return ref_ip + u_ip

    def transport(self, tangent, to_state):
        ref_t = (
            self.reference.transport(tangent.reference, to_state.reference)
            if hasattr(self.reference, "transport")
            else tangent.reference
        )
        u_t = (
            self.transformation.transport(tangent.transformation, to_state.transformation)
            if hasattr(self.transformation, "transport")
            else tangent.transformation
        )
        return type(self)(ref_t, u_t)

    def project_tangent(self, euc_grad, *, real_time: bool = False):
        U = self.transformation
        ref = self.reference
        hook = U.real_time_tangent if real_time else getattr(U, "imaginary_time_tangent", None)
        if real_time:
            if not hasattr(U, "real_time_tangent") or not hasattr(ref, "_project"):
                raise NotImplementedError(
                    f"{type(self).__name__} does not implement real-time tangent projection."
                )
            v = ref._project(euc_grad.reference, real_time=True)
            return type(self)(*U.real_time_tangent(ref, v, euc_grad.reference, euc_grad.transformation))
        if hook is not None and hasattr(ref, "_project"):
            v = ref._project(euc_grad.reference, real_time=False)
            return type(self)(*hook(ref, v, euc_grad.reference, euc_grad.transformation))
        return jax.tree.map(lambda g: -g, self.riemannian_grad(euc_grad))

    def perturb(self, key, scale: float = 0.25):
        k_ref, k_u = jax.random.split(key)
        ref = (
            self.reference.perturb(k_ref, scale=scale)
            if hasattr(self.reference, "perturb")
            else self.reference
        )
        if hasattr(self.transformation, "perturb"):
            U = self.transformation.perturb(k_u, scale=scale)
        else:
            leaves, treedef = jax.tree.flatten(self.transformation)
            if leaves:
                keys = jax.random.split(k_u, len(leaves))
                pert = [
                    leaf + jax.random.normal(k, leaf.shape, dtype=leaf.real.dtype).astype(leaf.dtype) * scale
                    for leaf, k in zip(leaves, keys, strict=True)
                ]
                U = jax.tree.unflatten(treedef, pert)
                if hasattr(U, "retract"):
                    U = U.retract()
            else:
                U = self.transformation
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
        r"""Projected descent of $E$ or $E - TS$, including $U^\dagger \partial U$."""
        return self._project(H, T, real_time=False)

    def real_time_rhs(self, H):
        """Symplectic evolution jointly updating both the transformation and the reference state (for fixed-frame dynamics, use `operator.InFrame`)."""
        return self._project(H, None, real_time=True)

    def _can_pull_back(self) -> bool:
        from ..operator.contraction import unwrap_transformations

        _, chain = unwrap_transformations(self)
        if chain and not getattr(chain[-1], "is_unitary", True):
            return hasattr(chain[-1], "expect_filtered")
        return all(hasattr(U, "pull_terms") for U in chain)

    def _contract_operator_raw(self, operator):
        from ..operator.contraction import _evaluate_pulled
        from ..operator.terms import OperatorSum

        if self._can_pull_back():
            _, total = _evaluate_pulled(operator, self)
            return total
        if hasattr(self.transformation, "density_moments"):
            op_sum = operator if isinstance(operator, OperatorSum) else OperatorSum((operator,))
            m = self.density_moments()
            total = jnp.asarray(op_sum.constant)
            for word in op_sum.terms:
                total = total + _contract_word_via_density_moments(m, word)
            return total
        _, total = _evaluate_pulled(operator, self)
        return total

    def contract_operator(self, operator):
        from ..operator.contraction import _evaluate_pulled
        from ..operator.terms import OperatorSum

        if self._can_pull_back():
            pulled, total = _evaluate_pulled(operator, self)
            return jnp.real(total) if not pulled.complex_frame else total
        if hasattr(self.transformation, "density_moments"):
            is_complex = (
                operator.complex_frame
                if isinstance(operator, OperatorSum)
                else getattr(operator, "complex_frame", False)
            )
            total = self._contract_operator_raw(operator)
            return jnp.real(total) if not is_complex else total
        pulled, total = _evaluate_pulled(operator, self)
        return jnp.real(total) if not pulled.complex_frame else total

    def contract_terms(self, word):
        return self._contract_operator_raw(word)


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
        if not (
            isinstance(self.transformation, Unitary)
            or (
                isinstance(self.transformation, Transformation)
                and getattr(self.transformation, "is_unitary", False)
            )
        ):
            raise TypeError("This chart requires a unitary transformation.")
