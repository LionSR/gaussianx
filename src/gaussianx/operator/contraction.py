r"""Preparation, pullback composition, partial contraction, and bi-Gaussian transition evaluation.

Separates algebraic preparation (verifying transformation closure, choosing
direct fast paths vs composed pullbacks and reporting complexity diagnostics)
from compiled numerical execution on JAX arrays, and provides division-free
transition matrix elements $\langle a | \hat{O} | b \rangle$ for `GaussianSum`,
`GaussianMixture`, and `SymmetryProjectedState`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
from jax import Array, lax
import jax.numpy as jnp

from ..gaussian import pfaffian, transition
from ..vqs.gaussian import BosonGaussian, BosonKet, Coherent, FermionGaussian
from ..vqs.gaussian_sum import (
    GaussianMixture,
    GaussianSum,
    HFBKet,
    SlaterKet,
    SymmetryProjectedState,
    _apply_symmetry_perms,
    _coherent_eye_like,
    _extract_boson_moments,
    _normalize_boson_ket,
    _normalize_symmetry_weights,
    _pairwise_batched,
    _pairwise_map,
    project_symmetry,
)
from ..vqs.slater import SpinSlater
from .terms import OperatorSum, OperatorWord


@dataclass(frozen=True, slots=True)
class PreparationDiagnostics:
    """Summary of the prepared contraction plan (no array buffers captured)."""

    algorithm: str
    distinct_twists: int
    max_support: int
    largest_factorization: int
    exact: bool = True
    certified_derivative_order: int = 2


def _flatten_layers(U):
    """Yield transformation layers in outer-to-inner order (matching `ComposedTransformation`)."""
    if hasattr(U, "layers"):
        for layer in U.layers:
            yield from _flatten_layers(layer)
    else:
        yield U


def unwrap_transformations(state):
    r"""Return `(base_reference, chain)` with transformations $(U_1, \dots, U_L)$ ordered inner-to-outer."""
    chain = []
    cur = state
    while hasattr(cur, "reference") and hasattr(cur, "transformation"):
        chain.extend(_flatten_layers(cur.transformation))
        cur = cur.reference
    chain.reverse()
    return cur, tuple(chain)


def pull_back(
    operator: OperatorSum | OperatorWord,
    transformations: tuple,
    *,
    reference: Any = None,
) -> OperatorSum:
    r"""Pull an operator back through $U_L \cdots U_1$, applying $U_L$ first, then $U_{L-1}$, down to $U_1$."""
    if isinstance(operator, OperatorSum):
        cur = operator
    else:
        cur = OperatorSum((operator,), complex_frame=getattr(operator, "complex_frame", False))
    for U in reversed(transformations):
        if not hasattr(U, "pull_terms"):
            raise TypeError(
                f"Transformation {type(U).__name__} does not implement pull_terms "
                "for structured operator pullback."
            )
        if getattr(U, "_pull_terms_accepts_reference", False):
            cur = U.pull_terms(cur, reference=reference)
        else:
            cur = U.pull_terms(cur)
    return cur


# ---------------------------------------------------------------------------
# Bi-Gaussian transition matrix elements <a | O | b> (division-free)
# ---------------------------------------------------------------------------


def _boson_transition_moments_pair(branch_a: Any, branch_b: Any) -> tuple[Array, Array, Array]:
    r"""Compute `(S_ab, Delta_ab, Gamma_ab)` for a bosonic Gaussian branch pair."""
    da, Ga, pa, ca = _extract_boson_moments(branch_a)
    db, Gb, pb, cb = _extract_boson_moments(branch_b)
    if ca and cb:
        return transition.coherent_transition_moments(da, db, pa, pb)
    Ga_full = _coherent_eye_like(da) if ca else Ga
    Gb_full = _coherent_eye_like(db) if cb else Gb
    return transition.boson_transition_moments(da, Ga_full, db, Gb_full, pa, pb)


def _contract_boson_word_transition(
    S_ab: Array,
    Delta_ab: Array,
    Gamma_ab: Array,
    word: OperatorWord,
) -> Array:
    r"""Evaluate unnormalized bosonic transition matrix element $\langle a | \hat{W} | b \rangle$."""
    if word.twist is not None:
        raise NotImplementedError(
            f"Twisted bosonic OperatorWord ({word.kind!r}) is not supported in transition matrix elements."
        )
    kind = word.kind
    if kind in ("boson_quadrature_linear", "boson_linear"):
        return S_ab * jnp.sum(jnp.asarray(word.coeff) * Delta_ab)

    if kind == "boson_creation":
        g = jnp.asarray(word.coeff)
        dx, dp = jnp.split(Delta_ab, 2, axis=-1)
        return S_ab * jnp.sum(jnp.real(g) * dx + jnp.imag(g) * dp)

    if kind in ("boson_quadrature", "boson_quadratic"):
        return S_ab * transition.boson_transition_quadratic(Delta_ab, Gamma_ab, word.coeff)

    if kind == "boson_hopping":
        N_mat = transition.boson_transition_1rdm(Delta_ab, Gamma_ab)
        return S_ab * jnp.sum(jnp.asarray(word.coeff) * N_mat)

    if kind == "boson_quartic_normal":
        W = jnp.asarray(word.coeff)
        qdiag = transition.boson_transition_quartic_diag(Delta_ab, Gamma_ab)
        norm_ord = jnp.sum(W * qdiag.nn) - jnp.sum(jnp.diagonal(W, axis1=-2, axis2=-1) * qdiag.n)
        return 0.5 * S_ab * norm_ord

    if kind == "boson_density_density":
        W = jnp.asarray(word.coeff)
        qdiag = transition.boson_transition_quartic_diag(Delta_ab, Gamma_ab)
        return 0.5 * S_ab * jnp.sum(W * qdiag.nn)

    if kind == "boson_quartic_diag":
        U = jnp.asarray(word.coeff)
        qdiag = transition.boson_transition_quartic_diag(Delta_ab, Gamma_ab)
        return 0.5 * S_ab * jnp.sum(U * qdiag.n_n_minus_1)

    raise ValueError(f"Unsupported bosonic OperatorWord kind {kind!r} for transition contraction.")


def _spin_exchange_support(word: OperatorWord, n_sites: int) -> Array | None:
    """Return sparse active site indices for `fermion_spin_exchange` if support < `n_sites`, else `None`."""
    if word.sites is not None:
        return jnp.asarray(word.sites, dtype=jnp.int32)
    if not isinstance(word.coeff, jax.core.Tracer):
        J_np = jax.device_get(word.coeff)
        nz = (J_np != 0).any(axis=1) | (J_np != 0).any(axis=0)
        if not bool(nz.all()):
            return jnp.asarray(nz.nonzero()[0], dtype=jnp.int32)
    return None


def _slater_density_density_transition(
    tr: transition.SlaterTransition, V: Array, offset: Any
) -> Array:
    r"""Division-free $\langle a | \frac{1}{2} \sum_{ij} V_{ij} (n_i + o_i)(n_j + o_j) | b \rangle$ for `SlaterTransition`."""
    V_arr = jnp.asarray(V)
    val = transition.slater_2body_density(tr, V_arr)
    n_vec = jnp.diagonal(tr.rho_weighted, axis1=-2, axis2=-1)
    v_diag = jnp.diagonal(V_arr, axis1=-2, axis2=-1)
    val = val + 0.5 * jnp.sum(v_diag * n_vec, axis=-1)
    if offset is not None:
        o = jnp.asarray(offset)
        V_sym = 0.5 * (V_arr + V_arr.mT)
        val = val + jnp.sum((V_sym @ o) * n_vec, axis=-1) + 0.5 * tr.overlap * jnp.sum(o * (V_arr @ o))
    return val


def _contract_slater_word_transition(tr: transition.SlaterTransition, word: OperatorWord) -> Array:
    r"""Evaluate division-free spinless Slater transition matrix element $\langle a | \hat{W} | b \rangle$."""
    if word.twist is not None:
        raise NotImplementedError(
            f"Twisted fermionic OperatorWord ({word.kind!r}) is not supported in transition matrix elements."
        )
    kind = word.kind
    if kind in ("fermion_hopping", "fermion_quadratic"):
        return transition.slater_1body(tr, word.coeff)

    if kind == "fermion_pairing":
        return jnp.zeros(tr.overlap.shape, dtype=jnp.result_type(tr.overlap, word.coeff))

    if kind in ("fermion_nambu", "fermion_bdg"):
        h_f = jnp.asarray(word.coeff)
        n = h_f.shape[-1] // 2
        h11 = h_f[..., :n, :n]
        h22 = h_f[..., n:, n:]
        return 0.5 * tr.overlap * jnp.linalg.trace(h22) + transition.slater_1body(
            tr, 0.5 * (h11 - h22.mT)
        )

    if kind == "fermion_density_density":
        return _slater_density_density_transition(tr, word.coeff, word.aux)

    if kind == "fermion_spin_exchange":
        J = jnp.asarray(word.coeff)
        support = _spin_exchange_support(word, J.shape[-1])
        return transition.slater_spin_exchange(tr, J, active_sites=support)

    if kind == "fermion_2body_general":
        return transition.slater_2body_general(tr, word.coeff)

    raise ValueError(f"Unsupported Slater OperatorWord kind {kind!r} for transition contraction.")


def _contract_spin_slater_word_transition(
    tr_dn: transition.SlaterTransition,
    tr_up: transition.SlaterTransition,
    n_sites: int,
    word: OperatorWord,
) -> Array:
    r"""Evaluate division-free `SpinSlater` transition matrix element $\langle a | \hat{W} | b \rangle$."""
    if word.twist is not None:
        raise NotImplementedError(
            f"Twisted fermionic OperatorWord ({word.kind!r}) is not supported in transition matrix elements."
        )
    kind = word.kind
    s_dn, s_up = tr_dn.overlap, tr_up.overlap
    S_ab = s_dn * s_up

    if kind == "hubbard_onsite":
        return transition.slater_hubbard_interaction(tr_dn, tr_up, word.coeff)

    if kind in ("fermion_hopping", "fermion_quadratic"):
        M = jnp.asarray(word.coeff)
        if M.shape[-1] == 2 * n_sites:
            return (
                transition.slater_1body(tr_dn, M[:n_sites, :n_sites]) * s_up
                + s_dn * transition.slater_1body(tr_up, M[n_sites:, n_sites:])
            )
        if M.shape[-1] == n_sites:
            return (
                transition.slater_1body(tr_dn, M) * s_up
                + s_dn * transition.slater_1body(tr_up, M)
            )
        raise ValueError(
            f"Expected hopping matrix of size {n_sites} or {2 * n_sites} for SpinSlater, got {M.shape}."
        )

    if kind == "fermion_pairing":
        return jnp.zeros(S_ab.shape, dtype=jnp.result_type(S_ab, word.coeff))

    if kind in ("fermion_nambu", "fermion_bdg"):
        h_f = jnp.asarray(word.coeff)
        m = h_f.shape[-1] // 2
        if m != 2 * n_sites:
            raise ValueError(
                f"Expected Nambu matrix of size {4 * n_sites} for SpinSlater, got {h_f.shape}."
            )
        h11 = h_f[:m, :m]
        h22 = h_f[m:, m:]
        h_eff = 0.5 * (h11 - h22.mT)
        return (
            0.5 * S_ab * jnp.linalg.trace(h22)
            + transition.slater_1body(tr_dn, h_eff[:n_sites, :n_sites]) * s_up
            + s_dn * transition.slater_1body(tr_up, h_eff[n_sites:, n_sites:])
        )

    if kind == "fermion_density_density":
        V = jnp.asarray(word.coeff)
        if V.shape[-1] != 2 * n_sites:
            raise ValueError(
                f"Expected density-density matrix of size {2 * n_sites} for SpinSlater, got {V.shape}."
            )
        o = None if word.aux is None else jnp.asarray(word.aux)
        o_d = None if o is None else o[:n_sites]
        o_u = None if o is None else o[n_sites:]
        val_dd = _slater_density_density_transition(tr_dn, V[:n_sites, :n_sites], o_d) * s_up
        val_uu = s_dn * _slater_density_density_transition(tr_up, V[n_sites:, n_sites:], o_u)
        W_du = 0.5 * (V[:n_sites, n_sites:] + V[n_sites:, :n_sites].mT)
        n_d = jnp.diagonal(tr_dn.rho_weighted, axis1=-2, axis2=-1)
        n_u = jnp.diagonal(tr_up.rho_weighted, axis1=-2, axis2=-1)
        q_d = n_d if o_d is None else (n_d + o_d * s_dn[..., None])
        q_u = n_u if o_u is None else (n_u + o_u * s_up[..., None])
        val_du = jnp.einsum("...i,ij,...j->...", q_d, W_du, q_u)
        return val_dd + val_uu + val_du

    if kind == "fermion_spin_exchange":
        J = jnp.asarray(word.coeff)
        if J.shape[-1] != n_sites:
            raise ValueError(
                f"Expected spin-exchange matrix of size {n_sites} for SpinSlater, got {J.shape}."
            )
        J_sym = 0.5 * (J + J.mT)
        support = _spin_exchange_support(word, n_sites)
        if support is not None:
            if support.shape[0] == 0:
                return jnp.zeros(S_ab.shape, dtype=jnp.result_type(S_ab, J_sym))
            J_sub = J_sym[..., support, :][..., :, support]
            W_dn_sub = tr_dn.rho_weighted[..., support, :][..., :, support]
            W_up_sub = tr_up.rho_weighted[..., support, :][..., :, support]
            n_dn_sub = jnp.diagonal(W_dn_sub, axis1=-2, axis2=-1)
            n_up_sub = jnp.diagonal(W_up_sub, axis1=-2, axis2=-1)
            j_diag_sub = jnp.diagonal(J_sub, axis1=-2, axis2=-1)
            val_dd = (
                0.25
                * (
                    transition._slater_2body_density_on_support(tr_dn, J_sub, support)
                    + 0.5 * jnp.sum(j_diag_sub * n_dn_sub, axis=-1)
                )
                * s_up
            )
            val_uu = (
                0.25
                * s_dn
                * (
                    transition._slater_2body_density_on_support(tr_up, J_sub, support)
                    + 0.5 * jnp.sum(j_diag_sub * n_up_sub, axis=-1)
                )
            )
            val_du = -0.25 * jnp.einsum("...i,ij,...j->...", n_dn_sub, J_sub, n_up_sub)
            val_diag = 0.25 * jnp.sum(
                j_diag_sub * (n_up_sub * s_dn[..., None] + n_dn_sub * s_up[..., None]), axis=-1
            )
            val_ff = -0.5 * jnp.sum(J_sub * W_dn_sub * W_up_sub.mT, axis=(-2, -1))
            return val_dd + val_uu + val_du + val_diag + val_ff

        W_dn = tr_dn.rho_weighted
        W_up = tr_up.rho_weighted
        n_dn = jnp.diagonal(W_dn, axis1=-2, axis2=-1)
        n_up = jnp.diagonal(W_up, axis1=-2, axis2=-1)
        val_dd = 0.25 * _slater_density_density_transition(tr_dn, J_sym, None) * s_up
        val_uu = 0.25 * s_dn * _slater_density_density_transition(tr_up, J_sym, None)
        val_du = -0.25 * jnp.einsum("...i,ij,...j->...", n_dn, J_sym, n_up)
        j_diag = jnp.diagonal(J_sym, axis1=-2, axis2=-1)
        val_diag = 0.25 * jnp.sum(
            j_diag * (n_up * s_dn[..., None] + n_dn * s_up[..., None]), axis=-1
        )
        val_ff = -0.5 * jnp.sum(J_sym * W_dn * W_up.mT, axis=(-2, -1))
        return val_dd + val_uu + val_du + val_diag + val_ff

    raise ValueError(
        f"Unsupported SpinSlater OperatorWord kind {kind!r} for transition contraction."
    )


def _contract_hfb_word_transition(tr: transition.HFBTransition, word: OperatorWord) -> Array:
    r"""Evaluate division-free paired `HFBKet` transition matrix element $\langle a | \hat{W} | b \rangle$."""
    if word.twist is not None:
        raise NotImplementedError(
            f"Twisted fermionic OperatorWord ({word.kind!r}) is not supported in transition matrix elements."
        )
    kind = word.kind
    n = tr.U_a.shape[-1]

    if kind in ("fermion_hopping", "fermion_quadratic"):
        return jnp.sum(jnp.asarray(word.coeff) * tr.W1[..., n:, n:])

    if kind == "fermion_pairing":
        Delta = jnp.asarray(word.coeff)
        return 0.5 * (
            jnp.sum(Delta * tr.W1[..., n:, :n])
            + jnp.sum(jnp.conj(Delta) * tr.W1[..., :n, n:].mT)
        )

    if kind in ("fermion_nambu", "fermion_bdg"):
        return transition.hfb_1body(tr, word.coeff)

    if kind == "fermion_density_density":
        V = jnp.asarray(word.coeff)
        val = transition.hfb_2body_density(tr, V)
        n_vec = jnp.diagonal(tr.W1[..., n:, n:], axis1=-2, axis2=-1)
        v_diag = jnp.diagonal(V, axis1=-2, axis2=-1)
        val = val + 0.5 * jnp.sum(v_diag * n_vec)
        if word.aux is not None:
            o = jnp.asarray(word.aux)
            V_sym = 0.5 * (V + V.mT)
            val = val + jnp.sum((V_sym @ o) * n_vec) + 0.5 * tr.overlap * jnp.sum(o * (V @ o))
        return val

    if kind == "fermion_spin_exchange":
        J = jnp.asarray(word.coeff)
        n_sites = J.shape[-1]
        if n != 2 * n_sites:
            raise ValueError(
                f"Expected spin-exchange matrix of size {n // 2} for {n}-mode HFBKet, got {J.shape}."
            )
        J_sym = 0.5 * (J + J.mT)
        S = tr.overlap
        safe_S = jnp.where(jnp.abs(S) > 0, S, jnp.ones_like(S))
        support = _spin_exchange_support(word, n_sites)
        if support is not None:
            m = support.shape[0]
            if m == 0:
                return jnp.zeros(S.shape, dtype=jnp.result_type(S, J_sym))
            idx2 = jnp.concatenate([support, support + n_sites])
            J_eff = J_sym[support][:, support]
            c_cd = (tr.W1[:n, :n][idx2][:, idx2]) / safe_S
            c_c = (tr.W1[:n, n:][idx2][:, idx2]) / safe_S
            cd_cd = (tr.W1[n:, :n][idx2][:, idx2]) / safe_S
            cd_c = (tr.W1[n:, n:][idx2][:, idx2]) / safe_S
        else:
            m = n_sites
            J_eff = J_sym
            R = tr.W1 / safe_S
            c_cd = R[:n, :n]
            c_c = R[:n, n:]
            cd_cd = R[n:, :n]
            cd_c = R[n:, n:]
        n_vec = jnp.diagonal(cd_c)
        V_zz = 0.25 * jnp.block([[J_eff, -J_eff], [-J_eff, J_eff]])
        QQ = jnp.outer(n_vec, n_vec) + cd_c * c_cd - cd_cd * c_c
        val_zz = 0.5 * S * jnp.sum(V_zz * QQ)
        val_diag = 0.25 * S * jnp.sum(
            jnp.diagonal(J_eff) * (n_vec[:m] + n_vec[m:])
        )
        ff_pair = cd_cd[m:, :m] * c_c[:m, m:]
        ff_spin = -jnp.outer(
            jnp.diagonal(cd_c[m:, :m]),
            jnp.diagonal(cd_c[:m, m:]),
        )
        ff_exch = cd_c[m:, m:] * cd_c[:m, :m].T
        val_ff = -0.5 * S * jnp.sum(J_eff * (ff_pair + ff_spin + ff_exch))
        return val_zz + val_diag + val_ff

    raise ValueError(f"Unsupported HFB OperatorWord kind {kind!r} for transition contraction.")


def _overlap_and_matrix_element(operator: Any, branch_a: Any, branch_b: Any) -> tuple[Array, Array]:
    r"""Compute `(S_ab, <a | operator | b>)` in a single transition factorization pass."""
    # --- Bosonic branches ---
    if isinstance(branch_a, (BosonKet, Coherent, BosonGaussian)) and isinstance(
        branch_b, (BosonKet, Coherent, BosonGaussian)
    ):
        S_ab, Delta_ab, Gamma_ab = _boson_transition_moments_pair(branch_a, branch_b)
        if isinstance(operator, OperatorWord):
            return S_ab, _contract_boson_word_transition(S_ab, Delta_ab, Gamma_ab, operator)
        if isinstance(operator, OperatorSum):
            total = jnp.asarray(operator.constant) * S_ab
            for word in operator.terms:
                total = total + _contract_boson_word_transition(S_ab, Delta_ab, Gamma_ab, word)
            return S_ab, total

        from .bose_hubbard import BoseHubbard, BosePolaronRecoil
        from .quadratic import Harmonic

        if isinstance(operator, Harmonic):
            lin = (
                None
                if (isinstance(operator.linear, (int, float)) and operator.linear == 0.0)
                else jnp.broadcast_to(jnp.asarray(operator.linear), Delta_ab.shape)
            )
            return S_ab, S_ab * transition.boson_transition_quadratic(
                Delta_ab, Gamma_ab, operator.h_b, d_lin=lin, constant=operator.constant
            )
        if isinstance(operator, BoseHubbard):
            N_mat, qdiag = transition._boson_transition_quartic_with_1rdm(Delta_ab, Gamma_ab)
            return S_ab, S_ab * (
                jnp.sum(operator.t * N_mat) + 0.5 * jnp.sum(operator.U * qdiag.n_n_minus_1)
            )
        if isinstance(operator, BosePolaronRecoil):
            H1 = jnp.diag(operator.omega) + operator.V
            N_mat, qdiag = transition._boson_transition_quartic_with_1rdm(Delta_ab, Gamma_ab)
            E2 = 0.5 * (
                jnp.sum(operator.W * qdiag.nn)
                - jnp.sum(jnp.diagonal(operator.W, axis1=-2, axis2=-1) * qdiag.n)
            )
            return S_ab, S_ab * (jnp.sum(H1 * N_mat) + E2)
        raise TypeError(
            f"Unsupported operator {type(operator).__name__} for bosonic transition contraction."
        )

    # --- Fixed-N spinless Slater branches ---
    if isinstance(branch_a, SlaterKet) and isinstance(branch_b, SlaterKet):
        tr = transition.slater_transition(branch_a.orbitals, branch_b.orbitals)
        S_ab = tr.overlap
        if isinstance(operator, OperatorWord):
            return S_ab, _contract_slater_word_transition(tr, operator)
        if isinstance(operator, OperatorSum):
            total = jnp.asarray(operator.constant) * S_ab
            for word in operator.terms:
                total = total + _contract_slater_word_transition(tr, word)
            return S_ab, total

        from .quadratic import QuadraticFermion

        if isinstance(operator, QuadraticFermion):
            h_f = jnp.asarray(operator.H_f)
            n = h_f.shape[-1] // 2
            h11, h22 = h_f[..., :n, :n], h_f[..., n:, n:]
            val = (
                (0.5 * jnp.linalg.trace(h22) + operator.constant) * S_ab
                + transition.slater_1body(tr, 0.5 * (h11 - h22.mT))
            )
            return S_ab, val
        raise TypeError(
            f"Unsupported operator {type(operator).__name__} for SlaterKet transition contraction."
        )

    # --- Fixed-(N_dn, N_up) spinful Slater branches ---
    if isinstance(branch_a, SpinSlater) and isinstance(branch_b, SpinSlater):
        tr_dn = transition.slater_transition(branch_a.down, branch_b.down)
        tr_up = transition.slater_transition(branch_a.up, branch_b.up)
        S_ab = tr_dn.overlap * tr_up.overlap
        n_sites = branch_a.down.shape[-2]
        if isinstance(operator, OperatorWord):
            return S_ab, _contract_spin_slater_word_transition(tr_dn, tr_up, n_sites, operator)
        if isinstance(operator, OperatorSum):
            total = jnp.asarray(operator.constant) * S_ab
            for word in operator.terms:
                total = total + _contract_spin_slater_word_transition(tr_dn, tr_up, n_sites, word)
            return S_ab, total

        from .hubbard import Hubbard
        from .quadratic import QuadraticFermion

        if isinstance(operator, Hubbard):
            val = (
                transition.slater_1body(tr_dn, operator.hopping) * tr_up.overlap
                + tr_dn.overlap * transition.slater_1body(tr_up, operator.hopping)
                + transition.slater_hubbard_interaction(tr_dn, tr_up, operator.U)
            )
            return S_ab, val
        if isinstance(operator, QuadraticFermion):
            h_f = jnp.asarray(operator.H_f)
            m = h_f.shape[-1] // 2
            h11, h22 = h_f[:m, :m], h_f[m:, m:]
            h_eff = 0.5 * (h11 - h22.mT)
            val = (
                (0.5 * jnp.linalg.trace(h22) + operator.constant) * S_ab
                + transition.slater_1body(tr_dn, h_eff[:n_sites, :n_sites]) * tr_up.overlap
                + tr_dn.overlap * transition.slater_1body(tr_up, h_eff[n_sites:, n_sites:])
            )
            return S_ab, val
        raise TypeError(
            f"Unsupported operator {type(operator).__name__} for SpinSlater transition contraction."
        )

    # --- Paired HFB / Bogoliubov branches ---
    if isinstance(branch_a, HFBKet) and isinstance(branch_b, HFBKet):
        tr = transition.hfb_transition(branch_a.U, branch_a.V, branch_b.U, branch_b.V)
        S_ab = tr.overlap
        if isinstance(operator, OperatorWord):
            return S_ab, _contract_hfb_word_transition(tr, operator)
        if isinstance(operator, OperatorSum):
            total = jnp.asarray(operator.constant) * S_ab
            for word in operator.terms:
                total = total + _contract_hfb_word_transition(tr, word)
            return S_ab, total

        from .hubbard import Hubbard
        from .quadratic import QuadraticFermion

        if isinstance(operator, QuadraticFermion):
            return S_ab, transition.hfb_1body(tr, operator.H_f) + operator.constant * S_ab
        if isinstance(operator, Hubbard):
            n_sites = operator.hopping.shape[0]
            n = branch_a.n_modes
            if n != 2 * n_sites:
                raise ValueError(
                    f"Hubbard expects 2*N={2 * n_sites} spin orbitals on HFBKet, got {n}."
                )
            rho = tr.W1[..., n:, n:]
            e_kin = jnp.sum(operator.hopping * (rho[:n_sites, :n_sites] + rho[n_sites:, n_sites:]))
            u_vec = jnp.broadcast_to(jnp.asarray(operator.U), (n_sites,))
            idx = jnp.arange(n_sites)
            V = (
                jnp.zeros((n, n), dtype=u_vec.dtype)
                .at[idx, n_sites + idx]
                .set(u_vec)
                .at[n_sites + idx, idx]
                .set(u_vec)
            )
            return S_ab, e_kin + transition.hfb_2body_density(tr, V)
        raise TypeError(
            f"Unsupported operator {type(operator).__name__} for HFBKet transition contraction."
        )

    raise TypeError(
        f"Unsupported or mismatched branch types for matrix_element: "
        f"{type(branch_a).__name__} and {type(branch_b).__name__}."
    )


def matrix_element(operator: Any, branch_a: Any, branch_b: Any) -> Array:
    r"""Compute exact unnormalized bi-Gaussian transition matrix element $\langle a | \hat{O} | b \rangle$.

    Division-free and smoothly differentiable even at exact orthogonality ($S_{ab} = 0$).
    Supports `OperatorSum`, `OperatorWord`, `Harmonic`, `QuadraticFermion`, `BoseHubbard`,
    `BosePolaronRecoil`, and `Hubbard` across `BosonKet`, `SlaterKet`, `SpinSlater`, and `HFBKet`.
    """
    return _overlap_and_matrix_element(operator, branch_a, branch_b)[1]


def hamiltonian_matrix(
    operator: Any,
    state: GaussianSum,
    *,
    chunk_size: int | None = None,
) -> tuple[Array, Array]:
    r"""Compute the `(M, M)` overlap and operator matrices `(S_mat, H_mat)` for a `GaussianSum`.

    Evaluates all $M \times M$ branch pairs in a single factorization pass via batched
    dispatch (for `SlaterKet`/`SpinSlater`, avoiding `vmap` over `lax.cond`) or `jax.vmap`
    (with optional `chunk_size` chunking).
    """
    mapper = _pairwise_batched if isinstance(state.branches, (SlaterKet, SpinSlater)) else _pairwise_map
    S_mat, H_mat = mapper(
        lambda a, b: _overlap_and_matrix_element(operator, a, b),
        state.branches,
        chunk_size=chunk_size,
    )
    S_mat = 0.5 * (S_mat + S_mat.conj().mT)
    return S_mat, H_mat


def row_matrix_elements(
    operator: Any,
    state: GaussianSum,
    new_branch: Any,
) -> tuple[Array, Array]:
    r"""Compute the `(M,)` overlap and operator column `(s_vec, h_vec)` against `new_branch` in $O(M)$ evaluations.

    Returns `s_vec[a] = <a | new_branch>` and `h_vec[a] = <a | operator | new_branch>`,
    enabling $O(M N^3)$ incremental subspace updates during greedy FED growth.
    """
    nb = _normalize_boson_ket(new_branch) if isinstance(new_branch, BosonKet) else new_branch
    if isinstance(state.branches, (SlaterKet, SpinSlater)):
        nb_b = jax.tree.map(lambda x: x[None, ...], nb)
        return _overlap_and_matrix_element(operator, state.branches, nb_b)
    return jax.vmap(lambda a: _overlap_and_matrix_element(operator, a, nb))(state.branches)


def projected_hamiltonian_matrix(
    operator: Any,
    state: GaussianSum,
    perms: Array,
    *,
    weights: Array | None = None,
    spin_flip: bool = False,
    chunk_size: int | None = None,
) -> tuple[Array, Array]:
    r"""Compute $O(M^2 Q)$ symmetry-projected overlap and operator matrices `(S_proj, H_proj)` for a `GaussianSum`.

    Using $\hat{P}_G = \sum_q \tilde{w}_q \hat{U}(g_q)$ with $\hat{P}_G^2 = \hat{P}_G = \hat{P}_G^\dagger$
    and $[H, \hat{U}(g_q)] = 0$:

    $$
    S^{\mathrm{proj}}_{ab} = \sum_q \tilde{w}_q \langle a | \hat{U}(g_q) | b \rangle,
    \qquad
    H^{\mathrm{proj}}_{ab} = \sum_q \tilde{w}_q \langle a | \hat{O} \hat{U}(g_q) | b \rangle.
    $$
    """
    p_arr = jnp.asarray(perms, dtype=jnp.int32)
    branches = state.branches
    ref_dtype = jnp.result_type(*(leaf.dtype for leaf in jax.tree.leaves(branches)))
    w_q = _normalize_symmetry_weights(p_arr, weights, spin_flip=spin_flip, ref_dtype=ref_dtype)
    transformed = jax.vmap(lambda b: _apply_symmetry_perms(b, p_arr, spin_flip=spin_flip))(branches)

    if isinstance(branches, (SlaterKet, SpinSlater)):
        m = state.n_branches
        q_n = int(w_q.shape[0])
        idx_a, idx_b = jnp.meshgrid(jnp.arange(m), jnp.arange(m), indexing="ij")
        ia, ib = idx_a.ravel(), idx_b.ravel()
        total = m * m

        def _eval_chunk(ia_c, ib_c):
            c_n = ia_c.shape[0]
            a_c = jax.tree.map(
                lambda x: jnp.broadcast_to(x[ia_c][:, None, ...], (c_n, q_n, *x.shape[1:])).reshape(
                    (c_n * q_n, *x.shape[1:])
                ),
                branches,
            )
            b_c = jax.tree.map(lambda x: x[ib_c].reshape((c_n * q_n, *x.shape[2:])), transformed)
            sq, hq = _overlap_and_matrix_element(operator, a_c, b_c)
            return jnp.sum(w_q * sq.reshape((c_n, q_n)), axis=-1), jnp.sum(
                w_q * hq.reshape((c_n, q_n)), axis=-1
            )

        if chunk_size is None or int(chunk_size) >= total:
            s_flat, h_flat = _eval_chunk(ia, ib)
        else:
            cs = int(chunk_size)
            if cs < 1:
                raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
            n_chunks = (total + cs - 1) // cs
            pad = n_chunks * cs - total
            if pad:
                z = jnp.zeros((pad,), dtype=ia.dtype)
                ia, ib = jnp.concatenate((ia, z)), jnp.concatenate((ib, z))
            _, (s_ch, h_ch) = lax.scan(
                lambda _, idx: (None, _eval_chunk(idx[0], idx[1])),
                None,
                (ia.reshape((n_chunks, cs)), ib.reshape((n_chunks, cs))),
            )
            s_flat = s_ch.reshape((n_chunks * cs,))[:total]
            h_flat = h_ch.reshape((n_chunks * cs,))[:total]
        S_p, H_p = s_flat.reshape((m, m)), h_flat.reshape((m, m))
        S_p = 0.5 * (S_p + S_p.conj().mT)
        H_p = 0.5 * (H_p + H_p.conj().mT)
        return S_p, H_p

    def _pair_sh(a, b_imgs):
        sq, hq = jax.vmap(lambda img: _overlap_and_matrix_element(operator, a, img))(b_imgs)
        return jnp.sum(w_q * sq), jnp.sum(w_q * hq)

    if chunk_size is None:
        S_p, H_p = jax.vmap(lambda a: jax.vmap(lambda bt: _pair_sh(a, bt))(transformed))(branches)
    else:
        cs = int(chunk_size)
        if cs < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
        m = state.n_branches
        idx_a, idx_b = jnp.meshgrid(jnp.arange(m), jnp.arange(m), indexing="ij")

        def _eval_pair(pair):
            ia, ib = pair
            a = jax.tree.map(lambda x: x[ia], branches)
            bt = jax.tree.map(lambda x: x[ib], transformed)
            return _pair_sh(a, bt)

        s_flat, h_flat = jax.lax.map(_eval_pair, (idx_a.ravel(), idx_b.ravel()), batch_size=cs)
        S_p = s_flat.reshape((m, m))
        H_p = h_flat.reshape((m, m))

    S_p = 0.5 * (S_p + S_p.conj().mT)
    H_p = 0.5 * (H_p + H_p.conj().mT)
    return S_p, H_p


def projected_row_matrix_elements(
    operator: Any,
    state: GaussianSum,
    new_branch: Any,
    perms: Array,
    *,
    weights: Array | None = None,
    spin_flip: bool = False,
) -> tuple[Array, Array, Array, Array]:
    r"""Compute $O(M Q)$ symmetry-projected column `(s_vec, h_vec)` and diagonal `(s_diag, h_diag)` against `new_branch`."""
    p_arr = jnp.asarray(perms, dtype=jnp.int32)
    nb = _normalize_boson_ket(new_branch) if isinstance(new_branch, BosonKet) else new_branch
    ref_dtype = jnp.result_type(*(leaf.dtype for leaf in jax.tree.leaves(state.branches)))
    w_q = _normalize_symmetry_weights(p_arr, weights, spin_flip=spin_flip, ref_dtype=ref_dtype)
    nb_imgs = _apply_symmetry_perms(nb, p_arr, spin_flip=spin_flip)

    if isinstance(state.branches, (SlaterKet, SpinSlater)):
        m = state.n_branches
        q_n = int(w_q.shape[0])
        a_flat = jax.tree.map(
            lambda x: jnp.broadcast_to(x[:, None, ...], (m, q_n, *x.shape[1:])).reshape(
                (m * q_n, *x.shape[1:])
            ),
            state.branches,
        )
        b_flat = jax.tree.map(
            lambda x: jnp.broadcast_to(x[None, ...], (m, q_n, *x.shape[1:])).reshape(
                (m * q_n, *x.shape[1:])
            ),
            nb_imgs,
        )
        sq, hq = _overlap_and_matrix_element(operator, a_flat, b_flat)
        s_vec = jnp.sum(w_q * sq.reshape((m, q_n)), axis=-1)
        h_vec = jnp.sum(w_q * hq.reshape((m, q_n)), axis=-1)
        sd_q, hd_q = _overlap_and_matrix_element(
            operator, jax.tree.map(lambda x: x[None, ...], nb), nb_imgs
        )
        return s_vec, h_vec, jnp.sum(w_q * sd_q), jnp.sum(w_q * hd_q)

    def _pair_sh(a):
        sq, hq = jax.vmap(lambda img: _overlap_and_matrix_element(operator, a, img))(nb_imgs)
        return jnp.sum(w_q * sq), jnp.sum(w_q * hq)

    s_vec, h_vec = jax.vmap(_pair_sh)(state.branches)
    s_diag, h_diag = _pair_sh(nb)
    return s_vec, h_vec, s_diag, h_diag


def projected_energy_variance(
    operator: Any,
    state: Any,
    perms: Array,
    *,
    weights: Array | None = None,
    spin_flip: bool = False,
    chunk_size: int | None = None,
) -> Array:
    r"""Compute exact symmetry-projected total energy variance $\mathrm{Var}_{\hat{P}_G\Psi}(H)$ without a Fock basis."""
    if not isinstance(state, GaussianSum):
        proj = project_symmetry(state, perms, weights=weights, spin_flip=spin_flip)
        return energy_variance(operator, proj, chunk_size=chunk_size)

    p_arr = jnp.asarray(perms, dtype=jnp.int32)
    branches = state.branches
    ref_dtype = jnp.result_type(*(leaf.dtype for leaf in jax.tree.leaves(branches)))
    w_q = _normalize_symmetry_weights(p_arr, weights, spin_flip=spin_flip, ref_dtype=ref_dtype)
    transformed = jax.vmap(lambda b: _apply_symmetry_perms(b, p_arr, spin_flip=spin_flip))(branches)

    def _pair_all(a, b_imgs):
        sq, hq, h2q = jax.vmap(lambda img: _overlap_h_h2_pair(operator, a, img))(b_imgs)
        return jnp.sum(w_q * sq), jnp.sum(w_q * hq), jnp.sum(w_q * h2q)

    if chunk_size is None:
        S_p, H_p, H2_p = jax.vmap(lambda a: jax.vmap(lambda bt: _pair_all(a, bt))(transformed))(
            branches
        )
    else:
        cs = int(chunk_size)
        if cs < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
        m = state.n_branches
        idx_a, idx_b = jnp.meshgrid(jnp.arange(m), jnp.arange(m), indexing="ij")

        def _eval_pair(pair):
            ia, ib = pair
            a = jax.tree.map(lambda x: x[ia], branches)
            bt = jax.tree.map(lambda x: x[ib], transformed)
            return _pair_all(a, bt)

        sf, hf, h2f = jax.lax.map(_eval_pair, (idx_a.ravel(), idx_b.ravel()), batch_size=cs)
        S_p, H_p, H2_p = sf.reshape((m, m)), hf.reshape((m, m)), h2f.reshape((m, m))

    S_p = 0.5 * (S_p + S_p.conj().mT)
    H_p = 0.5 * (H_p + H_p.conj().mT)
    H2_p = 0.5 * (H2_p + H2_p.conj().mT)
    c = state.coeffs
    norm2 = jnp.real(jnp.vdot(c, S_p @ c))
    E = jnp.real(jnp.vdot(c, H_p @ c)) / norm2
    E2 = jnp.real(jnp.vdot(c, H2_p @ c)) / norm2
    return E2 - E * E


def _spin_slater_spin_corr_pair(
    branch_a: SpinSlater, branch_b: SpinSlater, source_site: int
) -> tuple[Array, Array]:
    r"""Return `(S_ab, <a | S_source . S_r | b>_{r=0..N-1})` division-free in one pass (supports leading batch axes)."""
    tr_dn = transition.slater_transition(branch_a.down, branch_b.down)
    tr_up = transition.slater_transition(branch_a.up, branch_b.up)
    s_dn, s_up = tr_dn.overlap, tr_up.overlap
    S_ab = s_dn * s_up
    W_dn, W_up = tr_dn.rho_weighted, tr_up.rho_weighted
    n_dn = jnp.diagonal(W_dn, axis1=-2, axis2=-1)
    n_up = jnp.diagonal(W_up, axis1=-2, axis2=-1)
    s = int(source_site)
    n_sites = branch_a.down.shape[-2]
    nn_dn = transition.slater_density_row(tr_dn, s) * s_up[..., None]
    nn_up = s_dn[..., None] * transition.slater_density_row(tr_up, s)
    zz = 0.25 * (
        nn_dn + nn_up - n_dn[..., s : s + 1] * n_up - n_up[..., s : s + 1] * n_dn
    )
    diag_term = jnp.zeros((*S_ab.shape, n_sites), dtype=zz.dtype).at[..., s].set(
        0.5 * (n_up[..., s] * s_dn + n_dn[..., s] * s_up)
    )
    ff = -0.5 * (W_up[..., :, s] * W_dn[..., s, :] + W_dn[..., :, s] * W_up[..., s, :])
    return S_ab, zz + diag_term + ff


def _slater_spin_corr_pair(
    branch_a: SlaterKet, branch_b: SlaterKet, source_site: int
) -> tuple[Array, Array]:
    r"""Return `(S_ab, <a | S_source . S_r | b>_{r=0..N-1})` on $2N$-mode `SlaterKet` in one pass."""
    tr = transition.slater_transition(branch_a.orbitals, branch_b.orbitals)
    return tr.overlap, transition.slater_spin_exchange_row(tr, source_site)


def spin_spin_correlations(
    state: Any,
    source_site: int = 0,
    *,
    chunk_size: int | None = None,
) -> Array:
    r"""Compute exact equal-time spin–spin correlations $C(r) = \langle \mathbf{S}_{\mathrm{source}} \cdot \mathbf{S}_r \rangle$ for all $r = 0, \dots, N-1$ in one vectorized pass.

    Supports:

    - `GaussianSum[SpinSlater]` and single `SpinSlater` ($N$ physical sites),
    - `GaussianSum[SlaterKet]` and single `SlaterKet` on $2N$ spin-orbitals in gaussianx
      blocked $(\downarrow_0,\dots,\downarrow_{N-1},\uparrow_0,\dots,\uparrow_{N-1})$ order,
    - `FermionGaussian` on $2N$ spin-orbitals.

    Includes $r = \mathrm{source}$ where $C(\mathrm{source}) = \langle \mathbf{S}_{\mathrm{source}}^2 \rangle$,
    and stays division-free and exact even across orthogonal branch pairs ($S_{ab} = 0$).
    """
    s = int(source_site)

    if isinstance(state, GaussianSum):
        br = state.branches
        if isinstance(br, SpinSlater):
            n_sites = br.down.shape[-2]
            if not (0 <= s < n_sites):
                raise ValueError(f"source_site={s} out of range for {n_sites} sites.")
            pair_fn = lambda a, b: _spin_slater_spin_corr_pair(a, b, s)
        elif isinstance(br, SlaterKet):
            n_modes = br.orbitals.shape[-2]
            if n_modes % 2 != 0:
                raise ValueError(
                    f"spin_spin_correlations requires even 2*N spin-orbitals on SlaterKet, got {n_modes}."
                )
            n_sites = n_modes // 2
            if not (0 <= s < n_sites):
                raise ValueError(f"source_site={s} out of range for {n_sites} sites.")
            pair_fn = lambda a, b: _slater_spin_corr_pair(a, b, s)
        else:
            raise TypeError(
                f"spin_spin_correlations supports SpinSlater or 2N-mode SlaterKet branches, "
                f"got {type(br).__name__}."
            )
        S_mat, C_mat = _pairwise_batched(pair_fn, br, chunk_size=chunk_size)
        c = state.coeffs
        den = jnp.real(jnp.vdot(c, S_mat @ c))
        num = jnp.einsum("a,abr,b->r", c.conj(), C_mat, c)
        return jnp.real(num / den)

    if isinstance(state, SpinSlater):
        n_sites = state.down.shape[-2]
        if not (0 <= s < n_sites):
            raise ValueError(f"source_site={s} out of range for {n_sites} sites.")
        s_aa, c_aa = _spin_slater_spin_corr_pair(state, state, s)
        return jnp.real(c_aa / s_aa)

    if isinstance(state, SlaterKet):
        n_modes = state.n_modes
        if n_modes % 2 != 0:
            raise ValueError(
                f"spin_spin_correlations requires even 2*N spin-orbitals on SlaterKet, got {n_modes}."
            )
        n_sites = n_modes // 2
        if not (0 <= s < n_sites):
            raise ValueError(f"source_site={s} out of range for {n_sites} sites.")
        s_aa, c_aa = _slater_spin_corr_pair(state, state, s)
        return jnp.real(c_aa / s_aa)

    if isinstance(state, FermionGaussian):
        n_modes = state.n_modes
        if n_modes % 2 != 0:
            raise ValueError(
                f"spin_spin_correlations requires even 2*N spin-orbitals on FermionGaussian, got {n_modes}."
            )
        n_sites = n_modes // 2
        if not (0 <= s < n_sites):
            raise ValueError(f"source_site={s} out of range for {n_sites} sites.")
        G = state.Gamma_f
        c_cd = G[:n_modes, :n_modes]
        c_c = G[:n_modes, n_modes:]
        cd_cd = G[n_modes:, :n_modes]
        cd_c = G[n_modes:, n_modes:]
        n_vec = jnp.diagonal(cd_c)
        nn_s_d = n_vec[s] * n_vec + cd_c[s, :] * c_cd[s, :] - cd_cd[s, :] * c_c[s, :]
        nn_s_u = (
            n_vec[n_sites + s] * n_vec
            + cd_c[n_sites + s, :] * c_cd[n_sites + s, :]
            - cd_cd[n_sites + s, :] * c_c[n_sites + s, :]
        )
        zz = 0.25 * (nn_s_d[:n_sites] + nn_s_u[n_sites:] - nn_s_d[n_sites:] - nn_s_u[:n_sites])
        diag_term = jnp.zeros((n_sites,), dtype=zz.dtype).at[s].set(
            0.5 * (n_vec[s] + n_vec[n_sites + s])
        )
        t1 = (
            cd_cd[n_sites + s, :n_sites] * c_c[s, n_sites:]
            - cd_c[n_sites + s, s] * jnp.diagonal(cd_c[:n_sites, n_sites:])
            + cd_c[n_sites + s, n_sites:] * cd_c[:n_sites, s]
        )
        t2 = (
            cd_cd[n_sites:, s] * c_c[:n_sites, n_sites + s]
            - jnp.diagonal(cd_c[n_sites:, :n_sites]) * cd_c[s, n_sites + s]
            + cd_c[n_sites:, n_sites + s] * cd_c[s, :n_sites]
        )
        return jnp.real(zz + diag_term - 0.5 * (t1 + t2))

    raise TypeError(
        f"spin_spin_correlations does not support state type {type(state).__name__}."
    )


# ---------------------------------------------------------------------------
# Exact fermionic energy variance <H^2> - <H>^2 (division-free, zero Fock basis)
# ---------------------------------------------------------------------------

def _perm_parity(perm: tuple[int, ...]) -> float:
    inv = 0
    for i in range(len(perm)):
        for j in range(i + 1, len(perm)):
            if perm[i] > perm[j]:
                inv += 1
    return -1.0 if (inv % 2) else 1.0


_SIGNED_PERMS4: tuple[tuple[float, tuple[int, int, int, int]], ...] = tuple(
    (_perm_parity(p), p) for p in pfaffian._PERMS4
)


def _extract_slater_canonical(
    operator: Any, n_modes: int, dtype: jnp.dtype
) -> tuple[Array, Array, Array]:
    r"""Reduce a spinless fermionic operator to normal-ordered $c_0 + \sum_{ij} h_{ij} c_i^\dagger c_j + \frac{1}{2}\sum_{ij} W_{ij} c_i^\dagger c_j^\dagger c_j c_i$.

    Returns `(const, h_mat, W_mat)` where $W = W^{\mathsf{T}}$ has zero diagonal.
    """
    const = jnp.zeros((), dtype=dtype)
    h_mat = jnp.zeros((n_modes, n_modes), dtype=dtype)
    W_mat = jnp.zeros((n_modes, n_modes), dtype=dtype)
    zero_diag_mask = 1.0 - jnp.eye(n_modes, dtype=dtype)

    def _add_word(word: OperatorWord, c_acc: Array, h_acc: Array, w_acc: Array):
        if word.twist is not None:
            raise NotImplementedError(
                f"Twisted fermionic OperatorWord ({word.kind!r}) is not supported in energy_variance."
            )
        kind = word.kind
        if kind in ("fermion_hopping", "fermion_quadratic"):
            return c_acc, h_acc + jnp.asarray(word.coeff, dtype=dtype), w_acc
        if kind == "fermion_pairing":
            raise NotImplementedError(
                "Pairing OperatorWord ('fermion_pairing') does not conserve particle number "
                "for SlaterKet energy_variance; use HFBKet."
            )
        if kind in ("fermion_nambu", "fermion_bdg"):
            h_f = jnp.asarray(word.coeff, dtype=dtype)
            n = h_f.shape[-1] // 2
            h11 = h_f[:n, :n]
            h22 = h_f[n:, n:]
            return (
                c_acc + 0.5 * jnp.linalg.trace(h22),
                h_acc + 0.5 * (h11 - h22.mT),
                w_acc,
            )
        if kind == "fermion_density_density":
            V = jnp.asarray(word.coeff, dtype=dtype)
            V_sym = 0.5 * (V + V.mT)
            v_diag = jnp.diagonal(V_sym)
            h_new = h_acc + jnp.diag(0.5 * v_diag)
            w_new = w_acc + V_sym * zero_diag_mask
            c_new = c_acc
            if word.aux is not None:
                o = jnp.asarray(word.aux, dtype=dtype)
                h_new = h_new + jnp.diag(V_sym @ o)
                c_new = c_new + 0.5 * jnp.sum(o * (V @ o))
            return c_new, h_new, w_new
        raise NotImplementedError(
            f"Unsupported Slater OperatorWord kind {kind!r} for energy_variance."
        )

    if isinstance(operator, OperatorWord):
        return _add_word(operator, const, h_mat, W_mat)
    if isinstance(operator, OperatorSum):
        const = const + jnp.asarray(operator.constant, dtype=dtype)
        for word in operator.terms:
            const, h_mat, W_mat = _add_word(word, const, h_mat, W_mat)
        return const, h_mat, W_mat

    from .quadratic import QuadraticFermion

    if isinstance(operator, QuadraticFermion):
        h_f = jnp.asarray(operator.H_f, dtype=dtype)
        n = h_f.shape[-1] // 2
        h11 = h_f[:n, :n]
        h22 = h_f[n:, n:]
        const = jnp.asarray(operator.constant, dtype=dtype) + 0.5 * jnp.linalg.trace(h22)
        h_mat = 0.5 * (h11 - h22.mT)
        return const, h_mat, W_mat

    raise TypeError(
        f"Unsupported operator {type(operator).__name__} for SlaterKet energy_variance."
    )


def _slater_htilde2_fast(tr: transition.SlaterTransition, h: Array, W: Array) -> Array:
    r"""Exact $O(N^3)$–$O(N^4)$ $\langle a | (H_1 + H_2)^2 | b \rangle$ via normalized transition 1-RDM $R$."""
    S = tr.overlap
    safe_S = jnp.where(jnp.abs(S) > 0, S, jnp.ones_like(S))
    R = tr.rho_weighted / safe_S  # R[j, i] = <a | c_i^\dagger c_j | b> / S
    r = jnp.diagonal(R)
    w = W @ r
    M = R * R.T
    A = W * R
    hR = h @ R
    Rh = R @ h
    e1 = jnp.trace(hR)
    s1 = jnp.dot(r, w)
    s2 = jnp.sum(W * M)

    # 1. H1^2 (1-body + 2-body)
    t_h1_sq = jnp.trace(h @ hR) + e1 * e1 - jnp.einsum("ij,ji->", hR, hR)

    # 2. H1 H2 + H2 H1 (2-body)
    t_h1h2_2b = (
        jnp.sum(jnp.diagonal(Rh) * w)
        - jnp.sum(A * Rh.T)
        + jnp.sum(jnp.diagonal(hR) * w)
        - jnp.sum(W * hR * R.T)
    )

    # 3. H1 H2 + H2 H1 (3-body)
    B = R @ hR  # B[j, i] = sum_{p, q} R[j, p] h[p, q] R[q, i]
    t_h1h2_3b = e1 * (s1 - s2) - 2.0 * jnp.sum(jnp.diagonal(B) * w) + 2.0 * jnp.sum(A * B.T)

    # 4. H2^2 (2-body)
    t_h2_2b = 0.5 * jnp.sum((W * W) * (jnp.outer(r, r) - M))

    # 5. H2^2 (3-body)
    WM = W @ M
    t_h2_3b = (
        jnp.sum(r * w * w)
        - jnp.sum(r * jnp.einsum("ij,ij->i", WM, W))
        - 2.0 * jnp.dot(w, jnp.sum(W * M, axis=1))
        + 2.0 * jnp.einsum("ij,jk,ki->", A, R, A)
    )

    # 6. H2^2 (4-body): all 24 S_4 permutations grouped into 8 cycle topologies
    c_id = s1 * s1
    c_2a = -2.0 * s1 * s2
    c_2b = -4.0 * jnp.dot(w, M @ w)
    c_22a = s2 * s2
    c_22b = 2.0 * jnp.sum(WM * WM.T)
    AR = A @ R
    c_3 = 8.0 * jnp.sum((AR * w[None, :]) * R.T)
    c_4a = -4.0 * jnp.sum(AR * AR.T)
    # Type B 4-cycle: -2 * sum_{ijkl} W_{ij} W_{kl} R_{ik} R_{kj} R_{jl} R_{li}
    X_ikl = (W[:, None, :] * R[None, :, :]) @ R
    c_4b = -2.0 * jnp.sum(X_ikl * W[None, :, :] * R[:, :, None] * R.T[:, None, :])
    t_h2_4b = 0.25 * (c_id + c_2a + c_2b + c_22a + c_22b + c_3 + c_4a + c_4b)

    return S * (t_h1_sq + t_h1h2_2b + t_h1h2_3b + t_h2_2b + t_h2_3b + t_h2_4b)


def _slater_htilde2_singular(tr: transition.SlaterTransition, h: Array, W: Array) -> Array:
    r"""Exact division-free $\langle a | (H_1 + H_2)^2 | b \rangle$ via Löwdin cofactors $c^{(1..4)}$."""
    n_sites, n_occ = tr.U_a_bio.shape
    dtype = jnp.result_type(tr.overlap, h, W)
    if n_occ == 0:
        return jnp.zeros((), dtype=dtype)

    tr = transition._ensure_slater_svd(tr)
    Ua = tr.U_a_bio.astype(dtype)
    Ub = tr.U_b_bio.astype(dtype)
    s = tr.singular_vals.astype(dtype)
    phi = tr.phase.astype(dtype)

    # 1-body part of H1^2
    total = transition.slater_1body(tr, h @ h).astype(dtype)
    if n_occ < 2:
        return total

    _, c2, c3, c4 = pfaffian.excl_prods_1_2_3_4(s)
    Ua_c = Ua.conj()
    T = Ua_c.T @ (h @ Ub)  # (K, K)
    t_diag = jnp.diagonal(T)
    X = Ua_c[:, :, None] * Ub[:, None, :]  # (N, K, K)
    X_diag = Ua_c * Ub  # (N, K)
    X_flat = X.reshape(n_sites, n_occ * n_occ)
    Y_flat = W @ X_flat
    Y = Y_flat.reshape(n_sites, n_occ, n_occ)  # (N, K, K)
    Y_diag = jnp.diagonal(Y, axis1=-2, axis2=-1)  # (N, K)

    # 2-body: H1^2
    t_h1_2b = phi * jnp.sum(c2 * (jnp.outer(t_diag, t_diag) - T * T.T))

    # 2-body: H1 H2 + H2 H1
    Ua_h = Ua_c.T @ h  # (K, N)
    h_Ub = h @ Ub  # (N, K)
    M_i = Ua_h.T[:, :, None] * Ub[:, None, :] + Ua_c[:, :, None] * h_Ub[:, None, :]
    M_diag = jnp.diagonal(M_i, axis1=-2, axis2=-1)
    t_h1h2_2b = phi * (
        jnp.sum(c2 * (M_diag.T @ Y_diag))
        - jnp.sum(c2 * jnp.sum(M_i * Y.transpose(0, 2, 1), axis=0))
    )

    # 2-body: H2^2
    Y2 = ((W * W) @ X_flat).reshape(n_sites, n_occ, n_occ)
    Y2_diag = jnp.diagonal(Y2, axis1=-2, axis2=-1)
    t_h2_2b = 0.5 * phi * (
        jnp.sum(c2 * (X_diag.T @ Y2_diag))
        - jnp.sum(c2 * jnp.sum(X * Y2.transpose(0, 2, 1), axis=0))
    )
    total = total + t_h1_2b + t_h1h2_2b + t_h2_2b

    if n_occ < 3:
        return total

    # Explicit BLAS contraction and elementwise broadcasting (avoids high-rank XLA einsum fusion bugs)
    G = (X_flat.T @ Y_flat).reshape(n_occ, n_occ, n_occ, n_occ)
    idx = jnp.arange(n_occ)
    G_qqrr = G[idx[:, None], idx[:, None], idx[None, :], idx[None, :]]  # (K, K)
    G_qrrq = G[idx[:, None], idx[None, :], idx[None, :], idx[:, None]]  # (K, K)
    G_abcc = G[:, :, idx, idx]  # (a, b, c) -> G[a, b, c, c]
    G_qprr = G_abcc.transpose(1, 0, 2)  # (p, q, r) -> G[q, p, r, r]
    G_qrrp = G[
        idx[None, :, None], idx[None, None, :], idx[None, None, :], idx[:, None, None]
    ]  # (p, q, r) -> G[q, r, r, p]

    # 3-body: H1 H2 + H2 H1
    t_h1h2_3b = phi * (
        jnp.sum(c3 * t_diag[:, None, None] * (G_qqrr - G_qrrq)[None, :, :])
        - 2.0 * jnp.sum(c3 * T[:, :, None] * G_qprr)
        + 2.0 * jnp.sum(c3 * T[:, :, None] * G_qrrp)
    )

    # 3-body: H2^2
    Y_t = Y.transpose(0, 2, 1)  # (N, r, q) -> Y[i, q, r]
    t_h2_3b = phi * jnp.sum(
        c3[None, :, :, :]
        * (
            X_diag[:, :, None, None] * Y_diag[:, None, :, None] * Y_diag[:, None, None, :]
            - X_diag[:, :, None, None] * Y[:, None, :, :] * Y_t[:, None, :, :]
            - 2.0 * X[:, :, :, None] * Y_t[:, :, :, None] * Y_diag[:, None, None, :]
            + 2.0 * X[:, :, :, None] * Y[:, None, :, :] * Y_t[:, :, None, :]
        )
    )
    total = total + t_h1h2_3b + t_h2_3b

    if n_occ < 4:
        return total

    # 4-body: H2^2 (all 24 S_4 permutations grouped into 8 cycle topologies)
    G_prqq = G_abcc.transpose(0, 2, 1)  # (p, q, r) -> G[p, r, q, q]
    G_pqqr = G[
        idx[:, None, None], idx[None, :, None], idx[None, :, None], idx[None, None, :]
    ]  # (p, q, r) -> G[p, q, q, r]
    G_prqq_rup = G_prqq.transpose(2, 0, 1)[:, None, :, :]  # (p, 1, r, u) -> G[r, p, u, u]
    G_pqqr_rup = G_pqqr.transpose(2, 0, 1)[:, None, :, :]  # (p, 1, r, u) -> G[r, u, u, p]
    G_prqu = G.transpose(0, 2, 1, 3)  # (p, q, r, u) -> G[p, r, q, u]
    G_rpuq = G.transpose(1, 3, 0, 2)  # (p, q, r, u) -> G[r, p, u, q]
    G_rqup = G.transpose(3, 1, 0, 2)  # (p, q, r, u) -> G[r, q, u, p]
    s4 = jnp.sum(
        c4
        * (
            G_qqrr[:, :, None, None] * G_qqrr[None, None, :, :]
            - 2.0 * G_qrrq[:, :, None, None] * G_qqrr[None, None, :, :]
            - 4.0 * G_prqq[:, :, :, None] * G_prqq_rup
            + G_qrrq[:, :, None, None] * G_qrrq[None, None, :, :]
            + 2.0 * G_prqu * G_rpuq
            + 8.0 * G_pqqr[:, :, :, None] * G_prqq_rup
            - 4.0 * G_pqqr[:, :, :, None] * G_pqqr_rup
            - 2.0 * G_prqu * G_rqup
        )
    )
    return total + 0.25 * phi * s4


def _slater_h_h2_pair(
    branch_a: SlaterKet, branch_b: SlaterKet, const: Array, h: Array, W: Array
) -> tuple[Array, Array, Array]:
    r"""Return exact `(S_ab, <a|H|b>, <a|H^2|b>)` for two `SlaterKet` branches."""
    rdtype_in = jnp.finfo(jnp.result_type(branch_a.orbitals, branch_b.orbitals)).dtype
    tr = transition._slater_transition_impl(
        branch_a.orbitals,
        branch_b.orbitals,
        max_cond=5.0 if rdtype_in == jnp.float64 else 3.0,
    )
    dtype = jnp.result_type(tr.overlap, const, h, W)
    S = tr.overlap.astype(dtype)
    c0 = jnp.asarray(const, dtype=dtype)
    h_arr = jnp.asarray(h, dtype=dtype)
    W_arr = jnp.asarray(W, dtype=dtype)

    H_ab = (
        c0 * S
        + transition.slater_1body(tr, h_arr).astype(dtype)
        + transition.slater_2body_density(tr, W_arr).astype(dtype)
    )
    n_occ = tr.U_a_bio.shape[-1]
    if n_occ == 0:
        return S, H_ab, (c0 * c0) * S

    rdtype = tr.singular_vals.dtype
    cond_tol = 0.1 if rdtype == jnp.float64 else 0.2
    min_S = 1.0e-100 if rdtype == jnp.float64 else 1.0e-18
    well_cond = lax.stop_gradient(
        (tr.singular_vals[-1] >= cond_tol) & (jnp.abs(S) > min_S)
    )
    htilde2 = lax.cond(
        well_cond,
        lambda args: _slater_htilde2_fast(*args).astype(dtype),
        lambda args: _slater_htilde2_singular(*args).astype(dtype),
        (tr, h_arr, W_arr),
    )
    H2_ab = htilde2 + 2.0 * c0 * H_ab - (c0 * c0) * S
    return S, H_ab, H2_ab


def _spin_sector_h2_moments(tr: transition.SlaterTransition, h: Array):
    r"""Exact division-free single-spin moments `(s, t1, t2, n1, tn, n2)` for Hubbard $H^2$."""
    dtype = jnp.result_type(tr.overlap, h)
    n_sites, n_occ = tr.U_a_bio.shape
    s = tr.overlap.astype(dtype)
    W1 = tr.rho_weighted.astype(dtype)
    h_arr = jnp.asarray(h, dtype=dtype)
    n1 = jnp.diagonal(W1)
    t1 = transition.slater_1body(tr, h_arr).astype(dtype)

    if n_occ == 0:
        zeros_n = jnp.zeros((n_sites,), dtype=dtype)
        zeros_nn = jnp.zeros((n_sites, n_sites), dtype=dtype)
        return s, t1, jnp.zeros((), dtype=dtype), n1, zeros_n, zeros_nn

    t2_1b = transition.slater_1body(tr, h_arr @ h_arr).astype(dtype)
    tn_1b = jnp.einsum("ij,ji->i", W1, h_arr) + jnp.einsum("ij,ji->i", h_arr, W1)
    n2_1b = jnp.diag(n1)

    if n_occ < 2:
        return s, t1, t2_1b, n1, tn_1b, n2_1b

    well_cond = transition._slater_transition_well_cond(tr)

    def _fast_2b(args):
        tr_, h_ = args
        S_ = tr_.overlap.astype(dtype)
        safe_S = jnp.where(well_cond, S_, jnp.ones_like(S_))
        R = tr_.rho_weighted.astype(dtype) / safe_S
        r = jnp.diagonal(R)
        hR = h_ @ R
        e1 = jnp.trace(hR)
        t2_2b = S_ * (e1 * e1 - jnp.einsum("ij,ji->", hR, hR))
        tn_2b = 2.0 * S_ * (e1 * r - jnp.diagonal(R @ hR))
        n2_2b = S_ * (jnp.outer(r, r) - R * R.T)
        return t2_2b, tn_2b, n2_2b

    def _sing_2b(args):
        tr_, h_ = args
        tr_s = transition._ensure_slater_svd(tr_)
        Ua = tr_s.U_a_bio.astype(dtype)
        Ub = tr_s.U_b_bio.astype(dtype)
        Ua_c = Ua.conj()
        phi = tr_s.phase.astype(dtype)
        _, c2, _, _, _ = pfaffian._excl_prods_1_2(tr_s.singular_vals.astype(dtype))
        w2 = phi * c2

        h_tilde = Ua_c.T @ (h_ @ Ub)
        ht_diag = jnp.diagonal(h_tilde)
        t2_2b = jnp.sum(w2 * (jnp.outer(ht_diag, ht_diag) - h_tilde * h_tilde.T))

        D = Ua_c * Ub
        tn_dir = jnp.einsum("pq,p,iq->i", w2, ht_diag, D)
        tn_exc = jnp.einsum("ip,pq,iq->i", Ub, w2 * h_tilde, Ua_c)
        tn_2b = 2.0 * (tn_dir - tn_exc)

        X = Ua_c[:, :, None] * Ub[:, None, :]
        X_w2 = (X * w2[None, :, :]).reshape(n_sites, n_occ * n_occ)
        X_t = X.transpose(0, 2, 1).reshape(n_sites, n_occ * n_occ)
        n2_2b = (D @ w2) @ D.T - X_w2 @ X_t.T
        return t2_2b, tn_2b, n2_2b

    t2_2b, tn_2b, n2_2b = lax.cond(well_cond, _fast_2b, _sing_2b, (tr, h_arr))
    return s, t1, t2_1b + t2_2b, n1, tn_1b + tn_2b, n2_1b + n2_2b


def _spin_slater_hubbard_h_h2_pair(
    branch_a: SpinSlater,
    branch_b: SpinSlater,
    const: Array,
    h_dn: Array,
    h_up: Array,
    U_vec: Array,
) -> tuple[Array, Array, Array]:
    r"""Exact division-free `(S_ab, <a|H|b>, <a|H^2|b>)` for `SpinSlater` on Hubbard."""
    tr_dn = transition.slater_transition(branch_a.down, branch_b.down)
    tr_up = transition.slater_transition(branch_a.up, branch_b.up)
    dtype = jnp.result_type(tr_dn.overlap, tr_up.overlap, const, h_dn, h_up, U_vec)
    c0 = jnp.asarray(const, dtype=dtype)
    u = jnp.asarray(U_vec, dtype=dtype)

    s_d, t1_d, t2_d, n1_d, tn_d, n2_d = _spin_sector_h2_moments(tr_dn, h_dn)
    s_u, t1_u, t2_u, n1_u, tn_u, n2_u = _spin_sector_h2_moments(tr_up, h_up)

    S_ab = (s_d * s_u).astype(dtype)
    H_ab = (c0 * S_ab + t1_d * s_u + s_d * t1_u + jnp.sum(u * n1_d * n1_u)).astype(dtype)
    htilde2 = (
        t2_d * s_u
        + s_d * t2_u
        + 2.0 * t1_d * t1_u
        + jnp.sum(u * (tn_d * n1_u + n1_d * tn_u))
        + jnp.sum((u[:, None] * u[None, :]) * n2_d * n2_u)
    ).astype(dtype)
    H2_ab = htilde2 + 2.0 * c0 * H_ab - (c0 * c0) * S_ab
    return S_ab, H_ab, H2_ab


def _spin_slater_to_slater_ket(branch: SpinSlater) -> SlaterKet:
    r"""Embed a `SpinSlater` $(U_\downarrow, U_\uparrow)$ into a block-diagonal $2N$-mode `SlaterKet`."""
    n_sites = branch.down.shape[-2]
    k_dn = branch.down.shape[-1]
    k_up = branch.up.shape[-1]
    dtype = jnp.result_type(branch.down, branch.up)
    z_du = jnp.zeros((n_sites, k_up), dtype=dtype)
    z_ud = jnp.zeros((n_sites, k_dn), dtype=dtype)
    top = jnp.concatenate((branch.down.astype(dtype), z_du), axis=-1)
    bot = jnp.concatenate((z_ud, branch.up.astype(dtype)), axis=-1)
    return SlaterKet(orbitals=jnp.concatenate((top, bot), axis=-2))


def _extract_hfb_canonical(
    operator: Any, n_modes: int, dtype: jnp.dtype
) -> tuple[Array, Array, Array, Array, bool]:
    r"""Reduce a fermionic operator on `HFBKet` to `(const, h_mat, Delta_mat, W_mat, has_W)`."""
    const = jnp.zeros((), dtype=dtype)
    h_mat = jnp.zeros((n_modes, n_modes), dtype=dtype)
    Delta = jnp.zeros((n_modes, n_modes), dtype=dtype)
    W_mat = jnp.zeros((n_modes, n_modes), dtype=dtype)
    has_W = False
    zero_diag_mask = 1.0 - jnp.eye(n_modes, dtype=dtype)

    def _add_word(word: OperatorWord, c_acc, h_acc, d_acc, w_acc, hw):
        if word.twist is not None:
            raise NotImplementedError(
                f"Twisted fermionic OperatorWord ({word.kind!r}) is not supported in energy_variance."
            )
        kind = word.kind
        if kind in ("fermion_hopping", "fermion_quadratic"):
            return c_acc, h_acc + jnp.asarray(word.coeff, dtype=dtype), d_acc, w_acc, hw
        if kind == "fermion_pairing":
            D = jnp.asarray(word.coeff, dtype=dtype)
            D_skew = 0.5 * (D - D.mT)
            return c_acc, h_acc, d_acc + D_skew, w_acc, hw
        if kind in ("fermion_nambu", "fermion_bdg"):
            h_f = jnp.asarray(word.coeff, dtype=dtype)
            n = h_f.shape[-1] // 2
            h11 = h_f[:n, :n]
            h12 = h_f[:n, n:]
            h22 = h_f[n:, n:]
            D_skew = 0.5 * (h12 - h12.mT)
            return (
                c_acc + 0.5 * jnp.linalg.trace(h22),
                h_acc + 0.5 * (h11 - h22.mT),
                d_acc + D_skew,
                w_acc,
                hw,
            )
        if kind == "fermion_density_density":
            V = jnp.asarray(word.coeff, dtype=dtype)
            V_sym = 0.5 * (V + V.mT)
            v_diag = jnp.diagonal(V_sym)
            h_new = h_acc + jnp.diag(0.5 * v_diag)
            w_new = w_acc + V_sym * zero_diag_mask
            c_new = c_acc
            if word.aux is not None:
                o = jnp.asarray(word.aux, dtype=dtype)
                h_new = h_new + jnp.diag(V_sym @ o)
                c_new = c_new + 0.5 * jnp.sum(o * (V @ o))
            return c_new, h_new, d_acc, w_new, True
        raise NotImplementedError(
            f"Unsupported HFB OperatorWord kind {kind!r} for energy_variance."
        )

    if isinstance(operator, OperatorWord):
        return _add_word(operator, const, h_mat, Delta, W_mat, has_W)
    if isinstance(operator, OperatorSum):
        const = const + jnp.asarray(operator.constant, dtype=dtype)
        for word in operator.terms:
            const, h_mat, Delta, W_mat, has_W = _add_word(
                word, const, h_mat, Delta, W_mat, has_W
            )
        return const, h_mat, Delta, W_mat, has_W

    from .hubbard import Hubbard
    from .quadratic import QuadraticFermion

    if isinstance(operator, QuadraticFermion):
        h_f = jnp.asarray(operator.H_f, dtype=dtype)
        n = h_f.shape[-1] // 2
        h11, h12, h22 = h_f[:n, :n], h_f[:n, n:], h_f[n:, n:]
        const = jnp.asarray(operator.constant, dtype=dtype) + 0.5 * jnp.linalg.trace(h22)
        h_mat = 0.5 * (h11 - h22.mT)
        Delta = 0.5 * (h12 - h12.mT)
        return const, h_mat, Delta, W_mat, False
    if isinstance(operator, Hubbard):
        n_sites = operator.hopping.shape[0]
        if n_modes != 2 * n_sites:
            raise ValueError(
                f"Hubbard expects 2*N={2 * n_sites} spin orbitals on HFBKet, got {n_modes}."
            )
        t_arr = jnp.asarray(operator.hopping, dtype=dtype)
        z = jnp.zeros((n_sites, n_sites), dtype=dtype)
        h_mat = jnp.concatenate(
            (jnp.concatenate((t_arr, z), axis=-1), jnp.concatenate((z, t_arr), axis=-1)),
            axis=-2,
        )
        u_vec = jnp.broadcast_to(jnp.asarray(operator.U, dtype=dtype), (n_sites,))
        idx = jnp.arange(n_sites)
        W_mat = (
            jnp.zeros((n_modes, n_modes), dtype=dtype)
            .at[idx, n_sites + idx]
            .set(u_vec)
            .at[n_sites + idx, idx]
            .set(u_vec)
        )
        return const, h_mat, Delta, W_mat, True

    raise TypeError(
        f"Unsupported operator {type(operator).__name__} for HFBKet energy_variance."
    )


def _hfb_single_h_h2(operator: Any, branch: HFBKet) -> tuple[Array, Array, Array]:
    r"""Exact single-branch `(1, E_0, E_0^2 + Var(H))` for `HFBKet` via Bogoliubov $H^{20}, H^{40}$."""
    n = branch.n_modes
    dtype = jnp.result_type(branch.U, branch.V, *(jax.tree.leaves(operator)))
    const, h_mat, Delta, W_mat, has_W = _extract_hfb_canonical(operator, n, dtype)

    U = jnp.asarray(branch.U, dtype=dtype)
    V = jnp.asarray(branch.V, dtype=dtype)
    rho = V @ V.conj().T  # rho[i, j] = <c_i^\dagger c_j>
    kappa = U @ V.conj().T  # kappa[i, j] = <c_i c_j> (skew)
    kappa_d = V @ U.conj().T  # kappa_d[i, j] = <c_i^\dagger c_j^\dagger>

    # Expectation value E_0
    e0 = (
        const
        + jnp.sum(h_mat * rho)
        + 0.5 * (jnp.sum(Delta * kappa_d) + jnp.sum(Delta.conj() * kappa.T))
    )
    if has_W:
        n_diag = jnp.diagonal(rho)
        pair = jnp.outer(n_diag, n_diag) - rho * rho.T - kappa_d * kappa
        e0 = e0 + 0.5 * jnp.sum(W_mat * pair)

    # Effective mean-field matrices for 2-quasiparticle excitation H^{20}
    h_eff = h_mat
    d_eff = Delta
    if has_W:
        n_diag = jnp.diagonal(rho)
        h_eff = h_mat + jnp.diag(W_mat @ n_diag) - W_mat * rho.T
        d_eff = Delta - W_mat * kappa

    M_h = U.conj().T @ h_eff @ V.conj()
    H20 = (M_h - M_h.T) + U.conj().T @ d_eff @ U.conj() + V.conj().T @ d_eff.conj().T @ V.conj()
    var_2qp = 0.5 * jnp.sum(H20.real * H20.real + H20.imag * H20.imag)

    var_4qp = jnp.zeros((), dtype=var_2qp.dtype)
    if has_W and n >= 4:
        # Raw 4-qp tensor K[a, b, c, d] = 0.5 * sum_{ij} W_{ij} U^*_{ia} U^*_{jb} V^*_{jc} V^*_{id}
        A = U.conj()[:, :, None] * V.conj()[:, None, :]  # (N, N_a, N_d)
        WA = jnp.einsum("ij,jbc->ibc", W_mat, A)  # (N, N_b, N_c)
        K = 0.5 * jnp.einsum("iad,ibc->abcd", A, WA)  # (N, N, N, N)
        H40 = jnp.zeros_like(K)
        for sgn, perm in _SIGNED_PERMS4:
            H40 = H40 + sgn * K.transpose(perm)
        var_4qp = (1.0 / 24.0) * jnp.sum(H40.real * H40.real + H40.imag * H40.imag)

    one = jnp.ones((), dtype=dtype)
    H2_val = e0 * e0 + (var_2qp + var_4qp).astype(dtype)
    return one, e0, H2_val


def _hfb_quadratic_h_h2_pair(
    branch_a: HFBKet, branch_b: HFBKet, operator: Any
) -> tuple[Array, Array, Array]:
    r"""Exact `(S_ab, <a|H|b>, <a|H^2|b>)` for `HFBKet` pair on a quadratic fermionic operator."""
    n = branch_a.n_modes
    tr = transition.hfb_transition(branch_a.U, branch_a.V, branch_b.U, branch_b.V)
    dtype = jnp.result_type(tr.overlap, *(jax.tree.leaves(operator)))
    const, h_mat, Delta, _, has_W = _extract_hfb_canonical(operator, n, dtype)
    if has_W:
        raise NotImplementedError(
            "Interacting H^2 transition elements across distinct HFBKet branches are not yet "
            "supported; use SlaterKet/SpinSlater GaussianSum or HFBKet/GaussianMixture."
        )
    S = tr.overlap.astype(dtype)
    # Build particle-hole antisymmetric BdG matrix h_bdg so H = const + 0.5*Tr(h) + 0.5 C^\dagger h_bdg C
    c_shift = const + 0.5 * jnp.linalg.trace(h_mat)
    top = jnp.concatenate((h_mat, Delta), axis=-1)
    bot = jnp.concatenate((Delta.conj().T, -h_mat.T), axis=-1)
    h_bdg = jnp.concatenate((top, bot), axis=-2)
    H1_ab = transition.hfb_1body(tr, h_bdg).astype(dtype)
    H_ab = c_shift * S + H1_ab

    # H1 = sum_{pq} A_{pq} C_p C_q with skew A = 0.5 * tau_x h_bdg; C_q = (tau_x C^\dagger)_q
    z = jnp.zeros((n, n), dtype=dtype)
    eye = jnp.eye(n, dtype=dtype)
    tau_x = jnp.concatenate(
        (jnp.concatenate((z, eye), axis=-1), jnp.concatenate((eye, z), axis=-1)),
        axis=-2,
    )
    A = 0.5 * (tau_x @ h_bdg)
    A = 0.5 * (A - A.T)
    safe_S = jnp.where(jnp.abs(S) > 0, S, jnp.ones_like(S))
    C2 = (tr.W1.astype(dtype) / safe_S) @ tau_x
    e1_norm = H1_ab / safe_S
    AC = A @ C2
    ACt = A @ C2.T
    H1_sq = S * (e1_norm * e1_norm + 2.0 * jnp.einsum("ij,ji->", AC, ACt))
    H2_ab = H1_sq + 2.0 * c_shift * H_ab - (c_shift * c_shift) * S
    return S, H_ab, H2_ab


def _overlap_h_h2_pair(operator: Any, branch_a: Any, branch_b: Any) -> tuple[Array, Array, Array]:
    r"""Compute exact `(S_ab, <a|H|b>, <a|H^2|b>)` in one transition factorization pass."""
    if isinstance(branch_a, SlaterKet) and isinstance(branch_b, SlaterKet):
        dtype = jnp.result_type(
            branch_a.orbitals, branch_b.orbitals, *(jax.tree.leaves(operator))
        )
        const, h_mat, W_mat = _extract_slater_canonical(operator, branch_a.n_modes, dtype)
        return _slater_h_h2_pair(branch_a, branch_b, const, h_mat, W_mat)

    if isinstance(branch_a, SpinSlater) and isinstance(branch_b, SpinSlater):
        n_sites = branch_a.down.shape[-2]
        dtype = jnp.result_type(
            branch_a.down, branch_a.up, branch_b.down, branch_b.up, *(jax.tree.leaves(operator))
        )

        from .hubbard import Hubbard
        from .quadratic import QuadraticFermion

        if isinstance(operator, Hubbard):
            u_vec = jnp.broadcast_to(jnp.asarray(operator.U, dtype=dtype), (n_sites,))
            t_arr = jnp.asarray(operator.hopping, dtype=dtype)
            return _spin_slater_hubbard_h_h2_pair(
                branch_a, branch_b, jnp.zeros((), dtype=dtype), t_arr, t_arr, u_vec
            )
        if isinstance(operator, QuadraticFermion):
            h_f = jnp.asarray(operator.H_f, dtype=dtype)
            m = h_f.shape[-1] // 2
            h11, h22 = h_f[:m, :m], h_f[m:, m:]
            h_eff = 0.5 * (h11 - h22.mT)
            const = jnp.asarray(operator.constant, dtype=dtype) + 0.5 * jnp.linalg.trace(h22)
            return _spin_slater_hubbard_h_h2_pair(
                branch_a,
                branch_b,
                const,
                h_eff[:n_sites, :n_sites],
                h_eff[n_sites:, n_sites:],
                jnp.zeros((n_sites,), dtype=dtype),
            )
        if isinstance(operator, (OperatorWord, OperatorSum)):
            words = (operator,) if isinstance(operator, OperatorWord) else operator.terms
            const0 = (
                jnp.zeros((), dtype=dtype)
                if isinstance(operator, OperatorWord)
                else jnp.asarray(operator.constant, dtype=dtype)
            )
            is_pure_hubbard = all(
                w.kind in ("hubbard_onsite", "fermion_hopping", "fermion_quadratic")
                and w.twist is None
                and (
                    w.kind == "hubbard_onsite"
                    or jnp.asarray(w.coeff).shape[-1] == n_sites
                )
                for w in words
            )
            if is_pure_hubbard:
                h_acc = jnp.zeros((n_sites, n_sites), dtype=dtype)
                u_acc = jnp.zeros((n_sites,), dtype=dtype)
                for w in words:
                    if w.kind == "hubbard_onsite":
                        u_acc = u_acc + jnp.broadcast_to(
                            jnp.asarray(w.coeff, dtype=dtype), (n_sites,)
                        )
                    else:
                        h_acc = h_acc + jnp.asarray(w.coeff, dtype=dtype)
                return _spin_slater_hubbard_h_h2_pair(
                    branch_a, branch_b, const0, h_acc, h_acc, u_acc
                )
            # General 2N-mode spin-conserving OperatorSum: embed into 2N-mode SlaterKet
            sa = _spin_slater_to_slater_ket(branch_a)
            sb = _spin_slater_to_slater_ket(branch_b)
            const, h_mat, W_mat = _extract_slater_canonical(operator, 2 * n_sites, dtype)
            return _slater_h_h2_pair(sa, sb, const, h_mat, W_mat)

        raise TypeError(
            f"Unsupported operator {type(operator).__name__} for SpinSlater energy_variance."
        )

    if isinstance(branch_a, HFBKet) and isinstance(branch_b, HFBKet):
        return _hfb_quadratic_h_h2_pair(branch_a, branch_b, operator)

    raise TypeError(
        f"Unsupported or mismatched branch types for energy_variance: "
        f"{type(branch_a).__name__} and {type(branch_b).__name__}."
    )


def matrix_element_squared(operator: Any, branch_a: Any, branch_b: Any) -> Array:
    r"""Compute exact unnormalized transition matrix element $\langle a | H^2 | b \rangle$."""
    return _overlap_h_h2_pair(operator, branch_a, branch_b)[2]


def hamiltonian_squared_matrix(
    operator: Any,
    state: GaussianSum,
    *,
    chunk_size: int | None = None,
) -> tuple[Array, Array, Array]:
    r"""Compute `(S_mat, H_mat, H2_mat)` for a `GaussianSum` in a single pairwise pass.

    Returns exact `(M, M)` matrices $S_{ab} = \langle a | b \rangle$,
    $H_{ab} = \langle a | H | b \rangle$, and $(H^2)_{ab} = \langle a | H^2 | b \rangle$.
    """
    S_mat, H_mat, H2_mat = _pairwise_map(
        lambda a, b: _overlap_h_h2_pair(operator, a, b),
        state.branches,
        chunk_size=chunk_size,
    )
    S_mat = 0.5 * (S_mat + S_mat.conj().mT)
    return S_mat, H_mat, H2_mat


def energy_variance(
    operator: Any,
    state: Any,
    *,
    chunk_size: int | None = None,
) -> Array:
    r"""Compute the exact total energy variance $\mathrm{Var}(H) = \langle H^2 \rangle - \langle H \rangle^2$ without any Fock basis.

    Supports:

    - `SlaterKet`, `SpinSlater`, and `HFBKet` single branches,
    - `GaussianSum` linear combinations ($M \times M$ exact transition $H^2$ matrices),
    - `GaussianMixture` convex ensembles ($\mathrm{Tr}(\rho H^2) - (\mathrm{Tr}\,\rho H)^2$),
    - `SymmetryProjectedState` ($O(Q)$ single-row exact $H^2$ contractions).

    Division-free across rank-deficient overlaps ($S_{ab} = 0$) for `SlaterKet`
    (1-body + density–density $t\text{--}V$ Hamiltonians) and `SpinSlater`
    (repulsive/attractive `Hubbard` and general `OperatorSum` Hamiltonians).
    Returns total variance in energy squared (divide by $N$ for per-site variance).
    """
    if isinstance(state, GaussianSum):
        S_mat, H_mat, H2_mat = hamiltonian_squared_matrix(
            operator, state, chunk_size=chunk_size
        )
        c = state.coeffs
        norm2 = jnp.real(jnp.vdot(c, S_mat @ c))
        E = jnp.real(jnp.vdot(c, H_mat @ c)) / norm2
        E2 = jnp.real(jnp.vdot(c, H2_mat @ c)) / norm2
        return E2 - E * E

    if isinstance(state, GaussianMixture):
        p = state.probabilities
        if isinstance(state.branches, HFBKet):
            _, h_diag, h2_diag = jax.vmap(lambda b: _hfb_single_h_h2(operator, b))(
                state.branches
            )
            E = jnp.sum(p * jnp.real(h_diag))
            E2 = jnp.sum(p * jnp.real(h2_diag))
            return E2 - E * E

        def _diag(b):
            s_aa, h_aa, h2_aa = _overlap_h_h2_pair(operator, b, b)
            return jnp.real(h_aa / s_aa), jnp.real(h2_aa / s_aa)

        h_vals, h2_vals = jax.vmap(_diag)(state.branches)
        E = jnp.sum(p * h_vals)
        E2 = jnp.sum(p * h2_vals)
        return E2 - E * E

    if isinstance(state, SymmetryProjectedState):
        s_vec, h_vec, h2_vec = jax.vmap(
            lambda img: _overlap_h_h2_pair(operator, state.reference, img)
        )(state.transformed)
        den = jnp.sum(state.weights * s_vec)
        E = jnp.real(jnp.sum(state.weights * h_vec) / den)
        E2 = jnp.real(jnp.sum(state.weights * h2_vec) / den)
        return E2 - E * E

    if isinstance(state, HFBKet):
        _, e0, e2 = _hfb_single_h_h2(operator, state)
        return jnp.real(e2) - jnp.real(e0) ** 2

    if isinstance(state, (SlaterKet, SpinSlater)):
        s_aa, h_aa, h2_aa = _overlap_h_h2_pair(operator, state, state)
        E = jnp.real(h_aa / s_aa)
        E2 = jnp.real(h2_aa / s_aa)
        return E2 - E * E

    raise TypeError(
        f"energy_variance does not support state type {type(state).__name__}."
    )


variance = energy_variance


def slater_tv_variance(
    t_mat: Array,
    V_mat: Array,
    state: GaussianSum | SlaterKet | GaussianMixture | SymmetryProjectedState,
    *,
    offset: Array | None = None,
    constant: Array | float = 0.0,
    chunk_size: int | None = None,
) -> Array:
    r"""Compute exact energy variance $\mathrm{Var}(H)$ for a spinless $t\text{--}V$ model on `SlaterKet` states.

    Evaluates the variance of

    $$
    H = c_0 + \sum_{ij} t_{ij} c_i^\dagger c_j + \frac{1}{2} \sum_{ij} V_{ij} (n_i + o_i)(n_j + o_j)
    $$

    without forming a Fock-space basis.
    """
    from .terms import fermion_density_density_word, fermion_quadratic_word

    H = (
        fermion_quadratic_word(t_mat)
        + fermion_density_density_word(V_mat, offset=offset)
        + constant
    )
    return energy_variance(H, state, chunk_size=chunk_size)


def hubbard_variance(
    t_mat: Array,
    U: Array | float,
    state: GaussianSum | SpinSlater | GaussianMixture | SymmetryProjectedState,
    *,
    chunk_size: int | None = None,
) -> Array:
    r"""Compute exact energy variance $\mathrm{Var}(H)$ for the Hubbard model on `SpinSlater` states.

    Evaluates the exact variance of
    $H = \sum_{ij,\sigma} t_{ij} c_{i\sigma}^\dagger c_{j\sigma} + \sum_i U_i n_{i\downarrow} n_{i\uparrow}$
    via spin-factorized division-free Löwdin contractions.
    """
    from .hubbard import Hubbard

    return energy_variance(Hubbard(jnp.asarray(t_mat), U), state, chunk_size=chunk_size)


# ---------------------------------------------------------------------------
# Unified pullback & state evaluation
# ---------------------------------------------------------------------------


def _evaluate_transition_state_raw(operator: Any, state: Any):
    r"""Evaluate raw (possibly complex) expectation on transition-dispatched states, or return `None`."""
    if isinstance(state, GaussianSum):
        S_mat, H_mat = hamiltonian_matrix(operator, state)
        c = state.coeffs
        return jnp.vdot(c, H_mat @ c) / jnp.vdot(c, S_mat @ c)

    if isinstance(state, GaussianMixture):
        p = state.probabilities
        if isinstance(state.branches, (SlaterKet, SpinSlater)):
            s_aa, h_aa = _overlap_and_matrix_element(operator, state.branches, state.branches)
            return jnp.sum(p * (h_aa / s_aa))

        def _diag(b):
            s_aa, h_aa = _overlap_and_matrix_element(operator, b, b)
            return h_aa / s_aa

        return jnp.sum(p * jax.vmap(_diag)(state.branches))

    if isinstance(state, SymmetryProjectedState):
        if isinstance(state.reference, (SlaterKet, SpinSlater)):
            ref_b = jax.tree.map(lambda x: x[None, ...], state.reference)
            s_vec, h_vec = _overlap_and_matrix_element(operator, ref_b, state.transformed)
        else:
            s_vec, h_vec = jax.vmap(
                lambda img: _overlap_and_matrix_element(operator, state.reference, img)
            )(state.transformed)
        return jnp.sum(state.weights * h_vec) / jnp.sum(state.weights * s_vec)

    if isinstance(state, (SlaterKet, HFBKet, BosonKet)) or (
        isinstance(state, SpinSlater) and isinstance(operator, (OperatorSum, OperatorWord))
    ):
        s_aa, h_aa = _overlap_and_matrix_element(operator, state, state)
        return h_aa / s_aa

    return None


def _evaluate_pulled(operator: OperatorSum | OperatorWord, state):
    """Pull back through unitary transformations and sum raw (possibly complex) contractions."""
    ref, chain = unwrap_transformations(state)
    # Handle nonunitary filters (F† A F / F† F) explicitly at the outermost filter.
    if chain and not getattr(chain[-1], "is_unitary", True):
        outer = chain[-1]
        inner_state = state.reference
        if hasattr(outer, "expect_filtered"):
            op_sum = (
                operator
                if isinstance(operator, OperatorSum)
                else OperatorSum((operator,), complex_frame=getattr(operator, "complex_frame", False))
            )
            return op_sum, outer.expect_filtered(operator, inner_state)
        raise TypeError(
            f"Nonunitary filter {type(outer).__name__} must implement expect_filtered."
        )

    pulled = pull_back(operator, chain, reference=ref)
    if not hasattr(ref, "contract_terms"):
        raise TypeError(
            f"Reference {type(ref).__name__} does not implement contract_terms "
            f"for pulled operator kinds {[t.kind for t in pulled.terms]}."
        )
    total = jnp.asarray(pulled.constant)
    for word in pulled.terms:
        total = total + ref.contract_terms(word)
    return pulled, total


def evaluate_raw(operator: Any, state: Any):
    """Evaluate an operator on `state` without taking `.real` (for complex sub-contractions)."""
    trans_val = _evaluate_transition_state_raw(operator, state)
    if trans_val is not None:
        return trans_val
    if hasattr(state, "_contract_operator_raw"):
        return state._contract_operator_raw(operator)
    _, total = _evaluate_pulled(operator, state)
    return total


def evaluate(operator: Any, state: Any):
    """Evaluate a structured `OperatorSum`, `OperatorWord`, or supported Hamiltonian on any compatible state."""
    trans_val = _evaluate_transition_state_raw(operator, state)
    if trans_val is not None:
        return jnp.real(trans_val) if not getattr(operator, "complex_frame", False) else trans_val

    # Direct state-level fast path if the state itself supports this operator.
    if hasattr(state, "contract_operator"):
        return state.contract_operator(operator)

    pulled, total = _evaluate_pulled(operator, state)
    return jnp.real(total) if not pulled.complex_frame else total


def partial_contract(operator: OperatorSum | OperatorWord, state, *, keep_index: int):
    """Partially contract all factors of a product reference except `keep_index`.

    Returns an effective `OperatorSum` acting strictly on the remaining subsystem
    (unifying NGSED, bond matter-representation comparisons, and future MPS).
    """
    ref, chain = unwrap_transformations(state)
    pulled = pull_back(operator, chain, reference=ref)
    if hasattr(ref, "partial_contract_terms"):
        return ref.partial_contract_terms(pulled, keep_index=keep_index)
    raise TypeError(
        f"Reference {type(ref).__name__} does not support partial_contract_terms."
    )


def prepare(operator: Any, state: Any) -> PreparationDiagnostics:
    """Inspect closure and report contraction diagnostics without tracing arrays."""
    ref, chain = unwrap_transformations(state)
    if isinstance(state, (GaussianSum, GaussianMixture, SymmetryProjectedState, SlaterKet, HFBKet, BosonKet)):
        return PreparationDiagnostics(
            algorithm=f"transition:{type(operator).__name__}@{type(state).__name__}",
            distinct_twists=0,
            max_support=0,
            largest_factorization=0,
            exact=True,
            certified_derivative_order=getattr(state, "certified_derivative_order", 2),
        )
    if not isinstance(operator, (OperatorSum, OperatorWord)):
        return PreparationDiagnostics(
            algorithm=f"direct:{type(operator).__name__}@{type(state).__name__}",
            distinct_twists=0,
            max_support=0,
            largest_factorization=0,
            exact=True,
            certified_derivative_order=getattr(state, "certified_derivative_order", 2),
        )
    for U in chain:
        if not hasattr(U, "pull_terms") and getattr(U, "is_unitary", True):
            raise TypeError(
                f"Transformation {type(U).__name__} is not closed under structured pullback."
            )
    pulled = pull_back(operator, chain, reference=ref)
    n_twists = sum(
        int(w.twist.shape[0]) if (w.twist is not None and w.twist.ndim >= 2) else (1 if w.twist is not None else 0)
        for w in pulled.terms
    )
    max_sup = max(
        (int(w.sites.shape[-1]) if w.sites is not None else 0 for w in pulled.terms),
        default=0,
    )
    return PreparationDiagnostics(
        algorithm=f"pullback({len(chain)})->{type(ref).__name__}",
        distinct_twists=n_twists,
        max_support=max_sup,
        largest_factorization=0,
        exact=True,
        certified_derivative_order=getattr(ref, "certified_derivative_order", 2),
    )
