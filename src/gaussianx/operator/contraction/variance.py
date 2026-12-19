r"""Exact $\langle H^2 \rangle$ matrix elements and the energy variance of fermionic Gaussian states.

Holds the reduction of an operator to canonical one- and two-body arrays for
`SlaterKet` and `HFBKet`, the division-free transition elements
$\langle a | H^2 | b \rangle$ (well-conditioned and singular Slater branches,
the spin-factorized Hubbard form, quadratic and single-branch paired forms),
their dispatch `_overlap_h_h2_pair`, and the public
`hamiltonian_squared_matrix`, `energy_variance`, `projected_energy_variance`
and `slater_tv_variance`.
"""

from __future__ import annotations

from typing import Any

import jax
from jax import Array, lax
import jax.numpy as jnp

from ...gaussian import low_rank, pfaffian, transition
from ...vqs.gaussian_sum import (
    GaussianMixture,
    GaussianSum,
    HFBKet,
    SlaterKet,
    SymmetryProjectedState,
    _apply_symmetry_perms,
    _normalize_symmetry_weights,
    _pairwise_map,
    project_symmetry,
)
from ...vqs.slater import SpinSlater
from ..terms import OperatorSum, OperatorWord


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


# ---------------------------------------------------------------------------
# Exact fermionic energy variance <H^2> - <H>^2 (division-free, zero Fock basis)
# ---------------------------------------------------------------------------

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

    from ..quadratic import QuadraticFermion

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

    from ..hubbard import Hubbard
    from ..quadratic import QuadraticFermion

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
        with jax.ensure_compile_time_eval():
            signs = low_rank.permutation_parity(jnp.asarray(pfaffian._PERMS4)).tolist()
        for sgn, perm in zip(signs, pfaffian._PERMS4):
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

        from ..hubbard import Hubbard
        from ..quadratic import QuadraticFermion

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
        hermitian=True,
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
    from ..terms import fermion_density_density_word, fermion_quadratic_word

    H = (
        fermion_quadratic_word(t_mat)
        + fermion_density_density_word(V_mat, offset=offset)
        + constant
    )
    return energy_variance(H, state, chunk_size=chunk_size)
