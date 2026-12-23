r"""Transition contractions of operator words between two Gaussian branches.

Holds the word contractions $\langle a | \hat{W} | b \rangle$ for bosonic (`BosonKet`),
Slater (`SlaterKet`), spinful Slater (`SpinSlater`) and paired (`HFBKet`) branch
pairs, the dispatch `overlap_and_matrix_element` returning `(S_ab, <a | O | b>)`
for an `OperatorSum`, an `OperatorWord` or a supported Hamiltonian in one transition
factorization, and its public wrapper `matrix_element`. Both branches may have
leading batch axes, which broadcast. Fermionic elements hold at any overlap,
including $S_{ab} = 0$.
"""

from __future__ import annotations

from typing import Any

import jax
from jax import Array
import jax.numpy as jnp
from jax.tree_util import Partial

from ...gaussian import fermions, transition
from ...vqs.gaussian import BosonGaussian, BosonKet, Coherent
from ...vqs.gaussian_sum import HFBKet, SlaterKet
from ...vqs.gaussian_sum.branches import coherent_eye_like, boson_moments
from ...vqs.slater import SpinSlater
from ..bose_hubbard import BoseHubbard, BosePolaronRecoil
from ..hubbard import Hubbard
from ..quadratic import Harmonic, QuadraticFermion
from ..terms import OperatorSum, OperatorWord


def _contract(coeff: Any, moments: Array) -> Array:
    r"""$\sum_{ij} c_{ij} m_{ij}$ over the two trailing axes."""
    return jnp.sum(jnp.asarray(coeff) * moments, axis=(-2, -1))


def _diagonal(matrix: Array) -> Array:
    return jnp.diagonal(matrix, axis1=-2, axis2=-1)


def _boson_transition_moments_pair(branch_a: Any, branch_b: Any) -> tuple[Array, Array, Array]:
    r"""Compute `(S_ab, Delta_ab, Gamma_ab)` for a bosonic Gaussian branch pair."""
    da, Ga, pa, ca = boson_moments(branch_a)
    db, Gb, pb, cb = boson_moments(branch_b)
    if ca and cb:
        return transition.coherent_transition_moments(da, db, pa, pb)
    Ga_full = coherent_eye_like(da) if ca else Ga
    Gb_full = coherent_eye_like(db) if cb else Gb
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
    if kind == "boson_quadrature_linear":
        return S_ab * jnp.sum(jnp.asarray(word.coeff) * Delta_ab, axis=-1)

    if kind == "boson_creation":
        g = jnp.asarray(word.coeff)
        dx, dp = jnp.split(Delta_ab, 2, axis=-1)
        return S_ab * jnp.sum(jnp.real(g) * dx + jnp.imag(g) * dp, axis=-1)

    if kind == "boson_quadrature":
        return S_ab * transition.boson_transition_quadratic(Delta_ab, Gamma_ab, word.coeff)

    if kind == "boson_hopping":
        return S_ab * _contract(word.coeff, transition.boson_transition_1rdm(Delta_ab, Gamma_ab))

    if kind == "boson_quartic_normal":
        qdiag = transition.boson_transition_quartic_diag(Delta_ab, Gamma_ab)
        return S_ab * _normal_ordered_pairs(word.coeff, qdiag)

    if kind == "boson_density_density":
        qdiag = transition.boson_transition_quartic_diag(Delta_ab, Gamma_ab)
        return 0.5 * S_ab * _contract(word.coeff, qdiag.nn)

    if kind == "boson_quartic_diag":
        qdiag = transition.boson_transition_quartic_diag(Delta_ab, Gamma_ab)
        return 0.5 * S_ab * jnp.sum(jnp.asarray(word.coeff) * qdiag.n_n_minus_1, axis=-1)

    raise ValueError(f"Unsupported bosonic OperatorWord kind {kind!r} for transition contraction.")


def _normal_ordered_pairs(W: Any, qdiag: transition.BosonQuarticDiag) -> Array:
    r"""$\frac{1}{2} \sum_{ij} W_{ij} b_i^\dagger b_j^\dagger b_j b_i$ from the density correlations."""
    return 0.5 * (_contract(W, qdiag.nn) - jnp.sum(_diagonal(jnp.asarray(W)) * qdiag.n, axis=-1))


def _spin_exchange_support(word: OperatorWord) -> Array | None:
    """Return the active sites of a `fermion_spin_exchange` word, or `None` when it acts on all of them."""
    if word.sites is not None:
        return jnp.asarray(word.sites, dtype=jnp.int32)
    if not isinstance(word.coeff, jax.core.Tracer):
        J_np = jax.device_get(word.coeff)
        nz = (J_np != 0).any(axis=1) | (J_np != 0).any(axis=0)
        if not bool(nz.all()):
            return jnp.asarray(nz.nonzero()[0], dtype=jnp.int32)
    return None


def _add_self_and_offset(val: Array, overlap: Array, n_vec: Array, V: Array, offset: Any) -> Array:
    r"""Complete $\frac{1}{2}\sum_{ij} V_{ij} c_i^\dagger c_j^\dagger c_j c_i$ to $\frac{1}{2} \sum_{ij} V_{ij} (n_i + o_i)(n_j + o_j)$.

    `n_vec` holds the unnormalized elements $\langle a | n_i | b \rangle$.
    """
    val = val + 0.5 * jnp.sum(_diagonal(V) * n_vec, axis=-1)
    if offset is None:
        return val
    o = jnp.asarray(offset)
    V_sym = 0.5 * (V + V.mT)
    return val + jnp.sum((V_sym @ o) * n_vec, axis=-1) + 0.5 * overlap * jnp.sum(o * (V @ o))


def _slater_density_density_transition(
    tr: transition.SlaterTransition, V: Array, offset: Any
) -> Array:
    r"""$\langle a | \frac{1}{2} \sum_{ij} V_{ij} (n_i + o_i)(n_j + o_j) | b \rangle$ for `SlaterTransition`."""
    V = jnp.asarray(V)
    val = transition.slater_2body_density(tr, V)
    return _add_self_and_offset(val, tr.overlap, _diagonal(tr.rho_weighted), V, offset)


def _contract_slater_word_transition(tr: transition.SlaterTransition, word: OperatorWord) -> Array:
    r"""Evaluate the spinless Slater matrix element $\langle a | \hat{W} | b \rangle$."""
    if word.twist is not None:
        raise NotImplementedError(
            f"Twisted fermionic OperatorWord ({word.kind!r}) is not supported in transition matrix elements."
        )
    kind = word.kind
    if kind == "fermion_hopping":
        return transition.slater_1body(tr, word.coeff)

    if kind == "fermion_pairing":
        return jnp.zeros(tr.overlap.shape, dtype=jnp.result_type(tr.overlap, word.coeff))

    if kind == "fermion_nambu":
        const, h_eff, _ = fermions.nambu_normal_form(jnp.asarray(word.coeff))
        return tr.overlap * const + transition.slater_1body(tr, h_eff)

    if kind == "fermion_density_density":
        return _slater_density_density_transition(tr, word.coeff, word.aux)

    if kind == "fermion_spin_exchange":
        return transition.slater_spin_exchange(
            tr, word.coeff, active_sites=_spin_exchange_support(word)
        )

    if kind == "fermion_2body_general":
        return transition.slater_2body_general(tr, word.coeff)

    raise ValueError(f"Unsupported Slater OperatorWord kind {kind!r} for transition contraction.")


def _contract_spin_slater_word_transition(
    tr_dn: transition.SlaterTransition,
    tr_up: transition.SlaterTransition,
    n_sites: int,
    word: OperatorWord,
) -> Array:
    r"""Evaluate the `SpinSlater` matrix element $\langle a | \hat{W} | b \rangle$."""
    if word.twist is not None:
        raise NotImplementedError(
            f"Twisted fermionic OperatorWord ({word.kind!r}) is not supported in transition matrix elements."
        )
    kind = word.kind
    s_dn, s_up = tr_dn.overlap, tr_up.overlap
    S_ab = s_dn * s_up

    if kind == "hubbard_onsite":
        return transition.slater_hubbard_interaction(tr_dn, tr_up, word.coeff)

    if kind == "fermion_hopping":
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

    if kind == "fermion_nambu":
        h_f = jnp.asarray(word.coeff)
        m = h_f.shape[-1] // 2
        if m != 2 * n_sites:
            raise ValueError(
                f"Expected Nambu matrix of size {4 * n_sites} for SpinSlater, got {h_f.shape}."
            )
        const, h_eff, _ = fermions.nambu_normal_form(h_f)
        return (
            S_ab * const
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
        n_d, n_u = _diagonal(tr_dn.rho_weighted), _diagonal(tr_up.rho_weighted)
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
        J = 0.5 * (J + J.mT)
        active = _spin_exchange_support(word)
        sites = slice(None) if active is None else active
        J_act = J[sites, :][:, sites]
        rho_dn, rho_up = (t.rho_weighted[..., sites, :][..., :, sites] for t in (tr_dn, tr_up))
        n_dn, n_up = _diagonal(rho_dn), _diagonal(rho_up)
        same_dn = transition.slater_2body_density(tr_dn, J, active_modes=active)
        same_up = transition.slater_2body_density(tr_up, J, active_modes=active)
        opposite = jnp.einsum("...i,ij,...j->...", n_dn, J_act, n_up)
        flip = _contract(J_act, rho_dn * rho_up.mT)
        # S_i . S_i = 3/4 (n_i - 2 n_dn n_up); the last term is contained in `opposite` and `flip`.
        single = jnp.sum(_diagonal(J_act) * (n_dn * s_up[..., None] + n_up * s_dn[..., None]), axis=-1)
        return 0.25 * (same_dn * s_up + s_dn * same_up - opposite) - 0.5 * flip + 0.375 * single

    raise ValueError(
        f"Unsupported SpinSlater OperatorWord kind {kind!r} for transition contraction."
    )


def _contract_hfb_word_transition(tr: transition.HFBTransition, word: OperatorWord) -> Array:
    r"""Evaluate the paired `HFBKet` matrix element $\langle a | \hat{W} | b \rangle$."""
    if word.twist is not None:
        raise NotImplementedError(
            f"Twisted fermionic OperatorWord ({word.kind!r}) is not supported in transition matrix elements."
        )
    kind = word.kind
    n = tr.W1.shape[-1] // 2

    if kind == "fermion_hopping":
        M = jnp.asarray(word.coeff)
        rho = tr.W1[..., n:, n:]
        if M.shape[-1] == n:
            return _contract(M, rho)
        if n % 2 == 0 and M.shape[-1] == n // 2:
            n_sites = n // 2
            return _contract(M, rho[..., :n_sites, :n_sites] + rho[..., n_sites:, n_sites:])
        raise ValueError(
            f"Expected hopping matrix of size {n} or {n // 2} for {n}-mode HFBKet, got {M.shape}."
        )

    if kind == "hubbard_onsite":
        if n % 2 != 0:
            raise ValueError(f"hubbard_onsite requires even mode count 2*N on HFBKet, got {n}.")
        n_sites = n // 2
        u_vec = jnp.broadcast_to(jnp.asarray(word.coeff), (n_sites,))
        idx = jnp.arange(n_sites)
        V = (
            jnp.zeros((n, n), dtype=u_vec.dtype)
            .at[idx, n_sites + idx]
            .set(u_vec)
            .at[n_sites + idx, idx]
            .set(u_vec)
        )
        return transition.hfb_2body_density(tr, V)

    if kind == "fermion_pairing":
        Delta = jnp.asarray(word.coeff)
        return 0.5 * (
            _contract(Delta, tr.W1[..., n:, :n]) + _contract(Delta.conj(), tr.W1[..., :n, n:].mT)
        )

    if kind == "fermion_nambu":
        return transition.hfb_1body(tr, word.coeff)

    if kind == "fermion_density_density":
        V = jnp.asarray(word.coeff)
        val = transition.hfb_2body_density(tr, V)
        return _add_self_and_offset(val, tr.overlap, _diagonal(tr.W1[..., n:, n:]), V, word.aux)

    if kind == "fermion_spin_exchange":
        J = jnp.asarray(word.coeff)
        if n != 2 * J.shape[-1]:
            raise ValueError(
                f"Expected spin-exchange matrix of size {n // 2} for {n}-mode HFBKet, got {J.shape}."
            )
        wick = Partial(
            fermions.spin_exchange_wick, J=J, active_sites=_spin_exchange_support(word)
        )
        return transition.hfb_wick(tr, wick, degree=2)

    raise ValueError(f"Unsupported HFB OperatorWord kind {kind!r} for transition contraction.")


def overlap_and_matrix_element(operator: Any, branch_a: Any, branch_b: Any) -> tuple[Array, Array]:
    r"""Compute `(S_ab, <a | operator | b>)` in a single transition factorization pass.

    The branches may have leading batch axes, which broadcast. Pass pairs of branches in this way
    rather than under `jax.vmap` (see `pfaffian.minor_sum`).
    """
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
            N_mat, qdiag = transition.boson_transition_quartic_with_1rdm(Delta_ab, Gamma_ab)
            return S_ab, S_ab * (
                _contract(operator.t, N_mat) + 0.5 * jnp.sum(operator.U * qdiag.n_n_minus_1, axis=-1)
            )
        if isinstance(operator, BosePolaronRecoil):
            H1 = jnp.diag(operator.omega) + operator.V
            N_mat, qdiag = transition.boson_transition_quartic_with_1rdm(Delta_ab, Gamma_ab)
            return S_ab, S_ab * (_contract(H1, N_mat) + _normal_ordered_pairs(operator.W, qdiag))
        raise TypeError(
            f"Unsupported operator {type(operator).__name__} for bosonic transition contraction."
        )

    # --- Fixed-N spinless Slater branches ---
    if isinstance(branch_a, SlaterKet) and isinstance(branch_b, SlaterKet):
        if isinstance(operator, Hubbard):
            # Spinor (2N-mode) frames: only the site-diagonal densities and the hopping trace are needed.
            return transition.slater_spinor_hubbard(
                branch_a.orbitals, branch_b.orbitals, operator.hopping, operator.U
            )
        tr = transition.slater_transition(branch_a.orbitals, branch_b.orbitals)
        S_ab = tr.overlap
        if isinstance(operator, OperatorWord):
            return S_ab, _contract_slater_word_transition(tr, operator)
        if isinstance(operator, OperatorSum):
            total = jnp.asarray(operator.constant) * S_ab
            for word in operator.terms:
                total = total + _contract_slater_word_transition(tr, word)
            return S_ab, total

        if isinstance(operator, QuadraticFermion):
            const, h_eff, _ = fermions.nambu_normal_form(jnp.asarray(operator.H_f))
            val = (const + operator.constant) * S_ab + transition.slater_1body(tr, h_eff)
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

        if isinstance(operator, Hubbard):
            val = (
                transition.slater_1body(tr_dn, operator.hopping) * tr_up.overlap
                + tr_dn.overlap * transition.slater_1body(tr_up, operator.hopping)
                + transition.slater_hubbard_interaction(tr_dn, tr_up, operator.U)
            )
            return S_ab, val
        if isinstance(operator, QuadraticFermion):
            const, h_eff, _ = fermions.nambu_normal_form(jnp.asarray(operator.H_f))
            val = (
                (const + operator.constant) * S_ab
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

        if isinstance(operator, QuadraticFermion):
            return S_ab, transition.hfb_1body(tr, operator.H_f) + operator.constant * S_ab
        if isinstance(operator, Hubbard):
            n_sites = operator.hopping.shape[0]
            n = branch_a.n_modes
            if n != 2 * n_sites:
                raise ValueError(
                    f"Hubbard expects 2*N={2 * n_sites} spin orbitals on HFBKet, got {n}."
                )
            op_sum = operator.to_operator_sum()
            total = jnp.asarray(op_sum.constant) * S_ab
            for word in op_sum.terms:
                total = total + _contract_hfb_word_transition(tr, word)
            return S_ab, total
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
    `BosePolaronRecoil`, and `Hubbard` across `BosonKet`, `SlaterKet`, `SpinSlater`, and `HFBKet`
    (`Hubbard` on a `SlaterKet` requires $2N$ spin-orbitals).
    """
    return overlap_and_matrix_element(operator, branch_a, branch_b)[1]
