r"""Transition contractions of operator words between two Gaussian branches.

Holds the division-free word contractions $\langle a | \hat{W} | b \rangle$ for
bosonic (`BosonKet`), Slater (`SlaterKet`), spinful Slater (`SpinSlater`) and
paired (`HFBKet`) branch pairs, the dispatch `_overlap_and_matrix_element`
returning `(S_ab, <a | O | b>)` for an `OperatorSum`, an `OperatorWord` or a
supported Hamiltonian in one transition factorization, and its public wrapper
`matrix_element`.
"""

from __future__ import annotations

from typing import Any

import jax
from jax import Array
import jax.numpy as jnp

from ...gaussian import transition
from ...vqs.gaussian import BosonGaussian, BosonKet, Coherent
from ...vqs.gaussian_sum import (
    HFBKet,
    SlaterKet,
    _coherent_eye_like,
    _extract_boson_moments,
)
from ...vqs.slater import SpinSlater
from ..terms import OperatorSum, OperatorWord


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
    n = tr.W1.shape[-1] // 2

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

        from ..bose_hubbard import BoseHubbard, BosePolaronRecoil
        from ..quadratic import Harmonic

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

        from ..quadratic import QuadraticFermion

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

        from ..hubbard import Hubbard
        from ..quadratic import QuadraticFermion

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

        from ..hubbard import Hubbard
        from ..quadratic import QuadraticFermion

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
