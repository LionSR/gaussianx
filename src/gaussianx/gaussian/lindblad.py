r"""Open-system mixed-state fermionic Gaussian Lindblad TDVP (Kraus & Osborne `1206.3102`).

Implements exact and Wick-projected (Gaussified) Lindblad dissipators on the
Nambu covariance $\Gamma_f = \langle C C^\dagger \rangle$ ($C = (c, c^\dagger)^\top$).
By Theorem 1 of Kraus & Osborne (`1206.3102`, PRA 86, 062115), projecting any
differentiable Markovian master equation $\dot{\rho} = \mathcal{L}(\rho)$ onto
the mixed fermionic Gaussian manifold $\mathcal{V}_G$ under *any* monotone
Riemannian $\alpha$-metric yields the identical trajectory — namely Gaussification
$\dot{\Gamma}_f = \mathrm{tr}\bigl(C C^\dagger \mathcal{L}(\rho_G)\bigr)$
evaluated via Wick's theorem.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import Array


def linear_dissipator_rhs(
    Gamma_f: Array,
    L_c: Array,
    L_cd: Array,
    rates: Array | float = 1.0,
) -> Array:
    r"""Exact Lindblad dissipator on $\Gamma_f$ for linear jump operators $L_\alpha = \sum_k (u_{\alpha k} c_k + v_{\alpha k} c^\dagger_k)$.

    Parameters
    ----------
    Gamma_f : Array
        Hermitian Nambu covariance $\Gamma_f = \langle C C^\dagger \rangle$ of shape `(2M, 2M)`.
    L_c : Array
        Annihilation coefficients $u_{\alpha k}$ of shape `(K, M)`.
    L_cd : Array
        Creation coefficients $v_{\alpha k}$ of shape `(K, M)`.
    rates : Array | float
        Non-negative decay rates $\gamma_\alpha \ge 0$ (scalar or shape `(K,)`).

    Notes
    -----
    Linear jump operators preserve Gaussianity exactly. Writing
    $L_\alpha = \ell_\alpha^\top C$ with $\ell_\alpha = (u_\alpha, v_\alpha)^\top \in \mathbb{C}^{2M}$
    and $\Gamma_f = \langle C C^\dagger \rangle$, exact CAR algebra gives:
    $$\mathcal{D}(\Gamma_f) = -\frac{1}{2}\{M + \tau_x M^\top \tau_x, \Gamma_f\} + \tau_x M^\top \tau_x,$$
    where $M = \sum_\alpha \gamma_\alpha \ell_\alpha^* \ell_\alpha^\top$ and
    $\tau_x$ swaps the two $M$-mode Nambu blocks.
    """
    m_modes = Gamma_f.shape[-1] // 2
    ell = jnp.concatenate([jnp.asarray(L_c), jnp.asarray(L_cd)], axis=-1)  # (K, 2M)
    r = jnp.asarray(rates, dtype=Gamma_f.real.dtype)
    if r.ndim == 0:
        r = jnp.full((ell.shape[0],), r, dtype=Gamma_f.real.dtype)
    # M = sum_a r_a ell_a^* ell_a^T (Hermitian positive semidefinite)
    M = jnp.einsum("a,ai,aj->ij", r, ell.conj(), ell)
    M_ph = jnp.roll(M.T, (m_modes, m_modes), axis=(-2, -1))
    # Verify on single-mode decay L = c (ell = (1, 0)):
    # M = diag(1, 0), M_ph = diag(0, 1).
    # For Gamma_f = diag(1-n, n):
    # -0.5 {M + M_ph, Gamma_f} + M = -diag(1-n, n) + diag(1, 0) = diag(+n, -n) => dn/dt = -n!
    # So the additive pump matrix is +M (not +M_ph)!
    # Double check L = c^dag (pumping, ell = (0, 1)):
    # M = diag(0, 1), M_ph = diag(1, 0) => -diag(1-n, n) + diag(0, 1) = diag(-(1-n), +(1-n)) => dn/dt = +(1-n)!
    # EXACT!
    A = M + M_ph
    dG = -0.5 * (A @ Gamma_f + Gamma_f @ A) + M
    return 0.5 * (dG + dG.conj().mT)


def dephasing_dissipator_rhs(Gamma_f: Array, rates: Array | float) -> Array:
    r"""Exact Wick-projected (Gaussified) dissipator on $\Gamma_f$ for local dephasing $j_k = n_k = c^\dagger_k c_k$.

    For Hermitian jump operators $j_k = n_k$, $\mathcal{D}^\dagger(O) = -\frac{1}{2}\sum_k \gamma_k [n_k, [n_k, O]]$
    is already quadratic on every bilinear: diagonal densities $C_{kk}$ are conserved,
    off-diagonal coherences $C_{ij}$ ($i \ne j$) damp at rate $\frac{1}{2}(\gamma_i + \gamma_j)$,
    and anomalous pairings $F_{ij}$ ($i \ne j$) damp at rate $\frac{1}{2}(\gamma_i + \gamma_j)$.
    """
    m_modes = Gamma_f.shape[-1] // 2
    g = jnp.asarray(rates, dtype=Gamma_f.real.dtype)
    if g.ndim == 0:
        g = jnp.full((m_modes,), g, dtype=Gamma_f.real.dtype)
    damp = 0.5 * (g[:, None] + g[None, :])
    off_mask = 1.0 - jnp.eye(m_modes, dtype=Gamma_f.real.dtype)
    C = Gamma_f[m_modes:, m_modes:]
    F = Gamma_f[:m_modes, m_modes:]
    dC = -(damp * off_mask) * C
    dF = -(damp * off_mask) * F
    return jnp.block([[-dC.T, dF], [-dF.conj(), dC]])


def quadratic_jump_dissipator_rhs(
    Gamma_f: Array,
    p_idx: Array,
    q_idx: Array,
    rates: Array | float = 1.0,
) -> Array:
    r"""Exact Wick-projected (Gaussified) Lindblad dissipator on $\Gamma_f$ for quadratic jumps $j_\alpha = c^\dagger_{p_\alpha} c_{q_\alpha}$ ($p_\alpha \ne q_\alpha$).

    Covers spin-flip decoherence ($j_x = c^\dagger_{x\uparrow} c_{x\downarrow}$,
    Kraus & Osborne `1206.3102` Sec. V), directed dissipative hopping, and incoherent
    orbital pumping on arbitrary fermionic Gaussian states (including paired states).
    """
    m_modes = Gamma_f.shape[-1] // 2
    idx_p = jnp.asarray(p_idx, dtype=jnp.int32)
    idx_q = jnp.asarray(q_idx, dtype=jnp.int32)
    r = jnp.asarray(rates, dtype=Gamma_f.real.dtype)
    if r.ndim == 0:
        r = jnp.full(idx_p.shape, r, dtype=Gamma_f.real.dtype)

    C = Gamma_f[m_modes:, m_modes:]
    F = Gamma_f[:m_modes, m_modes:]
    Fd = Gamma_f[m_modes:, :m_modes]

    C_qq = C[idx_q, idx_q]
    C_pp = C[idx_p, idx_p]
    C_qp = C[idx_q, idx_p]
    C_pq = C[idx_p, idx_q]
    F_pq = F[idx_p, idx_q]
    Fd_qp = Fd[idx_q, idx_p]

    # dC contributions weighted by rates r_a
    col_p = -(
        Fd[idx_q, :].T * F_pq[None, :]
        - C[:, idx_q] * C_qp[None, :]
        + C[:, idx_p] * C_qq[None, :]
    )  # (M, K)
    col_p = col_p.at[idx_p, jnp.arange(idx_p.shape[0])].add(C_qq)
    col_p = col_p * r[None, :]

    row_q = (
        C[idx_q, :] * (C_pp[:, None] - 1.0)
        + Fd_qp[:, None] * F[idx_p, :]
        - C_qp[:, None] * C[idx_p, :]
    ) * r[:, None]  # (K, M)

    Tr = jnp.zeros_like(C)
    Tr = Tr.at[:, idx_p].add(col_p)
    Tr = Tr.at[idx_q, :].add(row_q)
    dC = 0.5 * (Tr + Tr.conj().T)

    # dF contributions weighted by rates r_a
    v1 = (
        F[:, idx_q] * C_qp[None, :]
        - C[idx_q, :].T * F_pq[None, :]
        + F[idx_p, :].T * C_qq[None, :]
    ) * r[None, :]  # (M, K)

    v2 = (
        F[:, idx_q] * (C_pp[None, :] - 1.0)
        - C[idx_p, :].T * F_pq[None, :]
        + F[idx_p, :].T * C_pq[None, :]
    )  # (M, K)
    v2 = v2.at[idx_p, jnp.arange(idx_p.shape[0])].add(F_pq)
    v2 = v2 * r[None, :]

    S1 = jnp.zeros_like(F)
    S1 = S1.at[:, idx_p].add(v1)
    S1 = S1.at[idx_p, :].add(-v1.T)
    S2 = jnp.zeros_like(F)
    S2 = S2.at[:, idx_q].add(v2)
    S2 = S2.at[idx_q, :].add(-v2.T)
    dF = 0.5 * (S1 + S2)

    return jnp.block([[-dC.T, dF], [-dF.conj(), dC]])


def _fock_fermion_ops_np(m_modes: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Build dense $2^M \\times 2^M$ annihilation/creation operators for small-$M$ Fock checks."""
    dim = 1 << m_modes
    a_ops: list[np.ndarray] = []
    for k in range(m_modes):
        mat = np.zeros((dim, dim), dtype=np.complex128)
        for s in range(dim):
            if (s >> k) & 1:
                parity = bin(s & ((1 << k) - 1)).count("1")
                mat[s ^ (1 << k), s] = -1.0 if (parity % 2) else 1.0
        a_ops.append(mat)
    return a_ops, [a.conj().T for a in a_ops]


def fock_gaussian_density_matrix(Gamma_f: Array) -> np.ndarray:
    r"""Reconstruct the exact $2^M \times 2^M$ Fock density matrix $\rho_G$ from Nambu covariance $\Gamma_f$ (small $M \le 8$).

    Uses the singularity-free product factorization
    $\rho_G = 2^{-M} \prod_{k=0}^{M-1} (I + \lambda_k\, i \tilde{c}_{2k} \tilde{c}_{2k+1})$,
    which remains exact on both mixed and pure states ($\lambda_k = 1$).
    """
    Gf = np.asarray(Gamma_f, dtype=np.complex128)
    m_modes = Gf.shape[-1] // 2
    c_cd = Gf[:m_modes, :m_modes]
    c_c = Gf[:m_modes, m_modes:]
    cd_cd = Gf[m_modes:, :m_modes]
    cd_c = Gf[m_modes:, m_modes:]

    m00 = c_cd + cd_c + c_c + cd_cd
    m01 = -1j * (cd_cd - cd_c + c_cd - c_c)
    m10 = -1j * (cd_cd + cd_c - c_cd - c_c)
    m11 = -(cd_cd - cd_c - c_cd + c_c)

    m2 = 2 * m_modes
    G = np.zeros((m2, m2), dtype=np.float64)
    G[0::2, 0::2] = -np.imag(m00)
    G[0::2, 1::2] = -np.imag(m01)
    G[1::2, 0::2] = -np.imag(m10)
    G[1::2, 1::2] = -np.imag(m11)
    G = 0.5 * (G - G.T)

    evals, vecs = np.linalg.eigh(1j * G)
    lams = np.clip(evals[m_modes:].real, 0.0, 1.0)
    v_pos = vecs[:, m_modes:]
    O_mat = np.zeros((m2, m2), dtype=np.float64)
    O_mat[:, 0::2] = np.sqrt(2.0) * v_pos.real
    O_mat[:, 1::2] = -np.sqrt(2.0) * v_pos.imag
    u_o, _, vh_o = np.linalg.svd(O_mat, full_matrices=False)
    O_mat = u_o @ vh_o

    a_ops, ad_ops = _fock_fermion_ops_np(m_modes)
    c_ops = [
        op
        for r in range(m_modes)
        for op in (ad_ops[r] + a_ops[r], -1j * (ad_ops[r] - a_ops[r]))
    ]
    dim = 1 << m_modes
    rho = np.eye(dim, dtype=np.complex128) / float(dim)
    for k in range(m_modes):
        c_even = sum(O_mat[b, 2 * k] * c_ops[b] for b in range(m2))
        c_odd = sum(O_mat[b, 2 * k + 1] * c_ops[b] for b in range(m2))
        rho = rho @ (np.eye(dim, dtype=np.complex128) + lams[k] * (1j * (c_even @ c_odd)))
    rho = 0.5 * (rho + rho.conj().T)
    return rho / np.real(np.trace(rho))


__all__ = [
    "dephasing_dissipator_rhs",
    "fock_gaussian_density_matrix",
    "linear_dissipator_rhs",
    "quadratic_jump_dissipator_rhs",
]
