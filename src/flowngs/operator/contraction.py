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
from jax import Array
import jax.numpy as jnp

from ..gaussian import transition
from ..vqs.gaussian import BosonGaussian, BosonKet, Coherent
from ..vqs.gaussian_sum import (
    GaussianMixture,
    GaussianSum,
    HFBKet,
    SlaterKet,
    SymmetryProjectedState,
    _coherent_eye_like,
    _extract_boson_moments,
    _normalize_boson_ket,
    _pairwise_map,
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


def _boson_2pt_N(Delta_ab: Array, Gamma_ab: Array) -> Array:
    r"""Complex bosonic transition 1-RDM $N_{ij} = \langle a | b_i^\dagger b_j | b \rangle / S_{ab}$."""
    dx, dp = jnp.split(Delta_ab, 2, axis=-1)
    n_modes = dx.shape[-1]
    gxx = Gamma_ab[..., :n_modes, :n_modes]
    gxp = Gamma_ab[..., :n_modes, n_modes:]
    gpx = Gamma_ab[..., n_modes:, :n_modes]
    gpp = Gamma_ab[..., n_modes:, n_modes:]
    beta = 0.5 * (dx + 1j * dp)
    beta_bar = 0.5 * (dx - 1j * dp)
    eye = jnp.eye(n_modes, dtype=Delta_ab.dtype)
    g_bdb = 0.25 * (gxx + gpp + 1j * (gxp - gpx) - 2.0 * eye)
    return beta_bar[..., :, None] * beta[..., None, :] + g_bdb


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
        N_mat = _boson_2pt_N(Delta_ab, Gamma_ab)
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


def _slater_density_density_transition(
    tr: transition.SlaterTransition, V: Array, offset: Any
) -> Array:
    r"""Division-free $\langle a | \frac{1}{2} \sum_{ij} V_{ij} (n_i + o_i)(n_j + o_j) | b \rangle$ for `SlaterTransition`."""
    V_arr = jnp.asarray(V)
    val = transition.slater_2body_density(tr, V_arr)
    n_vec = jnp.diagonal(tr.rho_weighted, axis1=-2, axis2=-1)
    v_diag = jnp.diagonal(V_arr, axis1=-2, axis2=-1)
    val = val + 0.5 * jnp.sum(v_diag * n_vec)
    if offset is not None:
        o = jnp.asarray(offset)
        V_sym = 0.5 * (V_arr + V_arr.mT)
        val = val + jnp.sum((V_sym @ o) * n_vec) + 0.5 * tr.overlap * jnp.sum(o * (V_arr @ o))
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
        return jnp.zeros((), dtype=jnp.result_type(tr.overlap, word.coeff))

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
        return jnp.zeros((), dtype=jnp.result_type(S_ab, word.coeff))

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
        q_d = n_d if o_d is None else (n_d + o_d * s_dn)
        q_u = n_u if o_u is None else (n_u + o_u * s_up)
        val_du = jnp.einsum("i,ij,j->", q_d, W_du, q_u)
        return val_dd + val_uu + val_du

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
            N_mat = _boson_2pt_N(Delta_ab, Gamma_ab)
            qdiag = transition.boson_transition_quartic_diag(Delta_ab, Gamma_ab)
            return S_ab, S_ab * (
                jnp.sum(operator.t * N_mat) + 0.5 * jnp.sum(operator.U * qdiag.n_n_minus_1)
            )
        if isinstance(operator, BosePolaronRecoil):
            H1 = jnp.diag(operator.omega) + operator.V
            N_mat = _boson_2pt_N(Delta_ab, Gamma_ab)
            qdiag = transition.boson_transition_quartic_diag(Delta_ab, Gamma_ab)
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

    Evaluates all $M \times M$ branch pairs in a single factorization pass via `jax.vmap`
    (or chunked `jax.lax.map` when `chunk_size` is provided).
    """
    S_mat, H_mat = _pairwise_map(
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
    return jax.vmap(lambda a: _overlap_and_matrix_element(operator, a, nb))(state.branches)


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

        def _diag(b):
            s_aa, h_aa = _overlap_and_matrix_element(operator, b, b)
            return h_aa / s_aa

        return jnp.sum(p * jax.vmap(_diag)(state.branches))

    if isinstance(state, SymmetryProjectedState):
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
