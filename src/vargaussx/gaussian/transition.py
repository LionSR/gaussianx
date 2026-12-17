r"""Layer-0 bi-Gaussian transition engines for bosons, Slater determinants, and paired HFB states.

Strictly Layer-0 pure module (stdlib + JAX + sibling `vargaussx.gaussian.*` only),
supporting `jax.jit`, `jax.vmap`, and `jax.grad` / `jax.value_and_grad` in both
`float64`/`complex128` (`x64`) and `float32`/`complex64` without Python control
flow on traced values and without NaNs at exact orthogonality ($S_{ab} = 0$).

Conventions match `NOTATION.md`:

- **Bosons:** blocked $\mathbf{R} = (x, p)^{\mathsf{T}}$ with $x = b + b^\dagger$,
  $p = i(b^\dagger - b)$, $[x_j, p_k] = 2i\delta_{jk}$, pure position-wavefunction
  gauge of `overlap.py`, and quadratic Hamiltonian
  $H = \frac{1}{4}\mathbf{R}^{\mathsf{T}} h_{\mathrm{quad}} \mathbf{R} + \mathbf{d}_{\mathrm{lin}}^{\mathsf{T}} \mathbf{R} + c$.
- **Slater fermions:** orthonormal orbital matrices $U \in \mathbb{C}^{N \times N_{\mathrm{occ}}}$
  representing $|U\rangle = \prod_{k=0}^{N_{\mathrm{occ}}-1} (\sum_i U_{ik} c_i^\dagger) |0\rangle$.
- **Paired HFB / Bogoliubov fermions:** unitary $W = \begin{pmatrix} U & V^* \\ V & U^* \end{pmatrix}$
  with quasiparticle annihilators $\beta = U^\dagger c + V^\dagger c^\dagger$ and
  single-valued canonical Robledo ket on the Thouless chart ($\det U \neq 0$)

  $$
  |U, V\rangle = \frac{\det(U)^*}{|\det U|^{1/2}}
  \exp\!\left(\tfrac{1}{2} c^\dagger (V U^{-1})^* c^\dagger\right) |0\rangle,
  $$

  matching $|Z\rangle = \det(I + Z^\dagger Z)^{-1/4} \exp(\tfrac{1}{2} c^\dagger Z c^\dagger)|0\rangle$
  identically when $(U, V) = \mathrm{hfb\_from\_thouless}(Z)$ (since $U \succ 0$ has $\det U > 0$).
"""

from __future__ import annotations

from typing import NamedTuple

import jax
from jax import Array, lax
import jax.numpy as jnp

from . import overlap, pfaffian

# ---------------------------------------------------------------------------
# Internal utilities
# ---------------------------------------------------------------------------


def _complex_dtype(*arrays) -> jnp.dtype:
    r"""Return `complex64` for `float32`/`complex64` inputs and `complex128` for `float64`/`complex128`."""
    return jnp.result_type(*arrays, jnp.complex64)


def _real_dtype(*arrays) -> jnp.dtype:
    r"""Return the underlying real floating dtype matching `arrays` without unintended `x64` upcasting."""
    dt = jnp.result_type(*arrays, jnp.float32)
    return jnp.finfo(dt).dtype


def _excl_prods_1_2_3(t: Array) -> tuple[Array, Array, Array]:
    r"""Return division-free leave-1, leave-2, and leave-3-out products `(c1, c2, c3)` for 1D `t`."""
    c1, c2, before, between_u, after = pfaffian._excl_prods_1_2(t)
    c3_u = (
        before[:, None, None]
        * between_u[:, :, None]
        * between_u[None, :, :]
        * after[None, None, :]
    )
    c3 = (
        c3_u
        + c3_u.transpose(0, 2, 1)
        + c3_u.transpose(1, 0, 2)
        + c3_u.transpose(1, 2, 0)
        + c3_u.transpose(2, 0, 1)
        + c3_u.transpose(2, 1, 0)
    )
    return c1, c2, c3


# ---------------------------------------------------------------------------
# Part 1: Bosonic Bi-Gaussian Transition Engine
# ---------------------------------------------------------------------------


class BosonQuarticDiag(NamedTuple):
    r"""Complex bosonic transition density and quartic Wick contractions normalized by $S_{ab}$.

    Attributes
    ----------
    n : Array
        Shape `(..., N)` transition occupations $\langle a | \hat{n}_i | b \rangle / S_{ab}$.
    n_n_minus_1 : Array
        Shape `(..., N)` normal-ordered onsite pairs
        $\langle a | b_i^\dagger b_i^\dagger b_i b_i | b \rangle / S_{ab}
        = \langle a | \hat{n}_i(\hat{n}_i - 1) | b \rangle / S_{ab}$.
    nn : Array
        Shape `(..., N, N)` density-density contractions
        $\langle a | \hat{n}_i \hat{n}_j | b \rangle / S_{ab}$.
    """

    n: Array
    n_n_minus_1: Array
    nn: Array


def boson_transition_moments(
    Delta_R_a: Array,
    Gamma_b_a: Array,
    Delta_R_b: Array,
    Gamma_b_b: Array,
    phase_a: Array | float = 0.0,
    phase_b: Array | float = 0.0,
) -> tuple[Array, Array, Array]:
    r"""Exact globally nonsingular bosonic bi-Gaussian transition moments `(S_ab, Delta_ab, Gamma_ab)`.

    Computes for pure bosonic Gaussian states $|a\rangle, |b\rangle$ in the
    position-wavefunction gauge of `overlap.py`:

    $$
    S_{ab} = \langle a | b \rangle, \qquad
    \Delta_{ab} = \frac{\langle a | \mathbf{R} | b \rangle}{S_{ab}}, \qquad
    \Gamma_{ab} = \frac{1}{2} \frac{\langle a | \{\delta\mathbf{R}, \delta\mathbf{R}^{\mathsf{T}}\} | b \rangle}{S_{ab}},
    $$

    where $\delta\mathbf{R} = \mathbf{R} - \Delta_{ab}$. With complex width matrices
    $A = X_a^{-1} - i K_a$ and $B = X_b^{-1} - i K_b$ from `overlap._width`,
    $M = \tfrac{1}{2}(A^* + B)$ has strictly positive-definite real part
    $\operatorname{Re} M = \tfrac{1}{2}(X_a^{-1} + X_b^{-1}) \succ 0$, so $M^{-1}$
    exists globally without singularities.

    Supports broadcastable leading batch axes `(...,)` on all arguments.
    """
    rdtype = _real_dtype(Delta_R_a, Gamma_b_a, Delta_R_b, Gamma_b_b)
    Delta_R_a = jnp.asarray(Delta_R_a, dtype=rdtype)
    Gamma_b_a = jnp.asarray(Gamma_b_a, dtype=rdtype)
    Delta_R_b = jnp.asarray(Delta_R_b, dtype=rdtype)
    Gamma_b_b = jnp.asarray(Gamma_b_b, dtype=rdtype)
    phase_a = jnp.asarray(phase_a, dtype=rdtype)
    phase_b = jnp.asarray(phase_b, dtype=rdtype)

    S_ab = overlap.amplitude(Delta_R_a, Gamma_b_a, Delta_R_b, Gamma_b_b, phase_a, phase_b)

    qa, pa = jnp.split(Delta_R_a, 2, axis=-1)
    qb, pb = jnp.split(Delta_R_b, 2, axis=-1)
    A, _ = overlap._width(Gamma_b_a)
    B, _ = overlap._width(Gamma_b_b)
    Ac = A.conj()
    M = 0.5 * (Ac + B)
    M = 0.5 * (M + M.mT)
    B_minus_Ac = B - Ac

    n = qa.shape[-1]
    batch = jnp.broadcast_shapes(
        qa.shape[:-1], qb.shape[:-1], M.shape[:-2], phase_a.shape, phase_b.shape
    )
    M_b = jnp.broadcast_to(M, (*batch, n, n))
    eye = jnp.broadcast_to(jnp.eye(n, dtype=M.dtype), M_b.shape)
    M_inv = jnp.linalg.solve(M_b, eye)
    M_inv = 0.5 * (M_inv + M_inv.mT)

    d = qb - qa
    u = 0.25 * jnp.matvec(B_minus_Ac, d) + 0.5j * (pb - pa)
    shift = jnp.matvec(M_inv, u)

    Delta_x = 0.5 * (qa + qb) + shift
    Delta_p = 0.5 * (pa + pb) + 0.5j * (jnp.matvec(B_minus_Ac, shift) - jnp.matvec(M, d))
    Delta_ab = jnp.concatenate((Delta_x, Delta_p), axis=-1)

    G_xx = M_inv
    G_xp = 0.5j * (M_inv @ B_minus_Ac)
    G_px = G_xp.mT
    G_pp = Ac @ M_inv @ B
    G_pp = 0.5 * (G_pp + G_pp.mT)

    top = jnp.concatenate((G_xx, G_xp), axis=-1)
    bot = jnp.concatenate((G_px, G_pp), axis=-1)
    Gamma_ab = jnp.concatenate((top, bot), axis=-2)

    S_ab = jnp.broadcast_to(S_ab, batch)
    Delta_ab = jnp.broadcast_to(Delta_ab, (*batch, 2 * n))
    Gamma_ab = jnp.broadcast_to(Gamma_ab, (*batch, 2 * n, 2 * n))
    return S_ab, Delta_ab, Gamma_ab


def coherent_transition_moments(
    Delta_R_a: Array,
    Delta_R_b: Array,
    phase_a: Array | float = 0.0,
    phase_b: Array | float = 0.0,
) -> tuple[Array, Array, Array]:
    r"""Unsqueezed coherent-state $O(N)$ transition moments `(S_ab, Delta_ab, Gamma_ab)`.

    For coherent states ($\Gamma_{b,a} = \Gamma_{b,b} = I_{2N}$), $\Gamma_{ab} = I_{2N}$
    and

    $$
    \Delta_{x,ab} = \frac{q_a + q_b}{2} + \frac{i}{2}(p_b - p_a), \qquad
    \Delta_{p,ab} = \frac{p_a + p_b}{2} - \frac{i}{2}(q_b - q_a),
    $$

    with $S_{ab}$ computed directly via `overlap.coherent_amplitude`.
    """
    rdtype = _real_dtype(Delta_R_a, Delta_R_b)
    Delta_R_a = jnp.asarray(Delta_R_a, dtype=rdtype)
    Delta_R_b = jnp.asarray(Delta_R_b, dtype=rdtype)
    phase_a = jnp.asarray(phase_a, dtype=rdtype)
    phase_b = jnp.asarray(phase_b, dtype=rdtype)

    S_ab = overlap.coherent_amplitude(Delta_R_a, Delta_R_b, phase_a, phase_b)
    qa, pa = jnp.split(Delta_R_a, 2, axis=-1)
    qb, pb = jnp.split(Delta_R_b, 2, axis=-1)
    Delta_x = 0.5 * (qa + qb) + 0.5j * (pb - pa)
    Delta_p = 0.5 * (pa + pb) - 0.5j * (qb - qa)
    Delta_ab = jnp.concatenate((Delta_x, Delta_p), axis=-1)

    n = qa.shape[-1]
    batch = jnp.broadcast_shapes(qa.shape[:-1], qb.shape[:-1], phase_a.shape, phase_b.shape)
    S_ab = jnp.broadcast_to(S_ab, batch)
    Delta_ab = jnp.broadcast_to(Delta_ab, (*batch, 2 * n))
    Gamma_ab = jnp.broadcast_to(jnp.eye(2 * n, dtype=Delta_ab.dtype), (*batch, 2 * n, 2 * n))
    return S_ab, Delta_ab, Gamma_ab


def boson_transition_quadratic(
    Delta_ab: Array,
    Gamma_ab: Array,
    h_quad: Array,
    d_lin: Array | None = None,
    constant: Array | float = 0.0,
) -> Array:
    r"""Normalized bosonic transition matrix element $\langle a | H | b \rangle / S_{ab}$ for quadratic $H$.

    Evaluates

    $$
    \frac{\langle a | H | b \rangle}{S_{ab}}
    = \frac{1}{4}\!\left(\Delta_{ab}^{\mathsf{T}} h_{\mathrm{quad}} \Delta_{ab}
      + \operatorname{tr}(h_{\mathrm{quad}} \Gamma_{ab})\right)
      + \mathbf{d}_{\mathrm{lin}}^{\mathsf{T}} \Delta_{ab} + c
    $$

    for $H = \frac{1}{4}\mathbf{R}^{\mathsf{T}} h_{\mathrm{quad}} \mathbf{R} + \mathbf{d}_{\mathrm{lin}}^{\mathsf{T}} \mathbf{R} + c$
    using bilinear (non-conjugated) contractions on the complex transition moments.
    """
    h_q = jnp.asarray(h_quad)
    h_sym = 0.5 * (h_q + h_q.mT)
    quad = 0.25 * (
        jnp.einsum("...i,...ij,...j->...", Delta_ab, h_sym, Delta_ab)
        + jnp.einsum("...ij,...ij->...", h_sym, Gamma_ab)
    )
    if d_lin is not None:
        quad = quad + jnp.einsum("...i,...i->...", jnp.asarray(d_lin), Delta_ab)
    return quad + jnp.asarray(constant, dtype=quad.dtype)


def boson_transition_quartic_diag(
    Delta_ab: Array,
    Gamma_ab: Array,
) -> BosonQuarticDiag:
    r"""Exact complex bosonic Wick contractions for $\hat{n}_i$, $\hat{n}_i(\hat{n}_i - 1)$, and $\hat{n}_i \hat{n}_j$.

    With $b_i = (x_i + i p_i)/2$ and $b_i^\dagger = (x_i - i p_i)/2$, let
    $\beta_i = \langle b_i \rangle_{ab}$ and $\bar{\beta}_i = \langle b_i^\dagger \rangle_{ab}$
    (not complex conjugates for $a \neq b$). Using the complex ordered centered
    contraction $\langle \delta\mathbf{R}\,\delta\mathbf{R}^{\mathsf{T}} \rangle_{ab} = \Gamma_{ab} + i\sigma$,
    computes all full 2-point transition tables $N_{ij} = \langle b_i^\dagger b_j \rangle_{ab}$,
    $K_{ij} = \langle b_i b_j \rangle_{ab}$, $\bar{K}_{ij} = \langle b_i^\dagger b_j^\dagger \rangle_{ab}$,
    and applies the holomorphic quartic Wick identity:

    $$
    \langle b_i^\dagger b_j^\dagger b_j b_i \rangle_{ab}
    = N_{ii} N_{jj} + N_{ij} N_{ji} + \bar{K}_{ij} K_{ij} - 2(\bar{\beta}_i \beta_i)(\bar{\beta}_j \beta_j),
    \qquad
    \langle \hat{n}_i \hat{n}_j \rangle_{ab}
    = \langle b_i^\dagger b_j^\dagger b_j b_i \rangle_{ab} + \delta_{ij} N_{ii}.
    $$
    """
    dx, dp = jnp.split(Delta_ab, 2, axis=-1)
    n_modes = dx.shape[-1]
    gxx = Gamma_ab[..., :n_modes, :n_modes]
    gxp = Gamma_ab[..., :n_modes, n_modes:]
    gpx = Gamma_ab[..., n_modes:, :n_modes]
    gpp = Gamma_ab[..., n_modes:, n_modes:]

    beta = 0.5 * (dx + 1j * dp)
    beta_bar = 0.5 * (dx - 1j * dp)
    eye = jnp.eye(n_modes, dtype=Delta_ab.dtype)

    # Centered 2-point contractions <dO_i dO_j>_{ab}
    g_bdb = 0.25 * (gxx + gpp + 1j * (gxp - gpx) - 2.0 * eye)
    g_bb = 0.25 * (gxx - gpp + 1j * (gxp + gpx))
    g_bdbd = 0.25 * (gxx - gpp - 1j * (gxp + gpx))

    # Full transition 2-point tables (bilinear: no conjugation!)
    N_mat = beta_bar[..., :, None] * beta[..., None, :] + g_bdb
    K_mat = beta[..., :, None] * beta[..., None, :] + g_bb
    Kbar_mat = beta_bar[..., :, None] * beta_bar[..., None, :] + g_bdbd

    n_vec = jnp.diagonal(N_mat, axis1=-2, axis2=-1)
    ab_vec = beta_bar * beta

    norm_ord = (
        n_vec[..., :, None] * n_vec[..., None, :]
        + N_mat * N_mat.mT
        + Kbar_mat * K_mat
        - 2.0 * (ab_vec[..., :, None] * ab_vec[..., None, :])
    )
    n_n_minus_1 = jnp.diagonal(norm_ord, axis1=-2, axis2=-1)
    nn = norm_ord + eye * n_vec[..., :, None]
    return BosonQuarticDiag(n=n_vec, n_n_minus_1=n_n_minus_1, nn=nn)


# ---------------------------------------------------------------------------
# Part 2: Fixed-N Fermionic Slater Determinant Fast Path
# ---------------------------------------------------------------------------


class SlaterTransition(NamedTuple):
    r"""Division-free Löwdin-biorthogonal Slater transition data.

    Represents the transition between $|a\rangle$ and $|b\rangle$ encoded by
    orthonormal orbital frames $U_a, U_b \in \mathbb{C}^{N \times N_{\mathrm{occ}}}$.
    The biorthogonal frames $\tilde{U}_a = U_a L$ and $\tilde{U}_b = U_b R$ use
    stopped-gradient SVD factors $(L, R)$ so $\tilde{U}_a^\dagger \tilde{U}_b$ is
    diagonal at the primal point while preserving exact NaN-free tangents at all
    ranks (including $a = b$ degeneracies and rank-1/rank-2 zero overlaps).
    """

    overlap: Array  # (...,) exact signed S_ab = det(U_a^\dagger U_b)
    rho_weighted: Array  # (..., N, N) exact W^{(1)}_{ji} = <a | c_i^\dagger c_j | b>
    U_a_bio: Array  # (..., N, N_occ) biorthogonal bra orbitals U_a L
    U_b_bio: Array  # (..., N, N_occ) biorthogonal ket orbitals U_b R
    singular_vals: Array  # (..., N_occ) descending real singular values of U_a^\dagger U_b
    phase: Array  # (...,) unit-modulus SVD phase det(L) det(R)^*


def _det_adj_d1_eval(s: Array, F: Array) -> tuple[Array, Array]:
    r"""Exact 1st differential `(d_det, d_adj)` of `(\det M, \operatorname{adj} M)` at $M = \operatorname{diag}(s)$."""
    c1, c2, _, _, _ = pfaffian._excl_prods_1_2(s)
    f_diag = jnp.diagonal(F)
    d_det = jnp.sum(c1 * f_diag)
    d_adj = jnp.diag(c2 @ f_diag) - c2 * F
    return d_det, d_adj


def _det_adj_d2_eval(s: Array, F1: Array, F2: Array) -> tuple[Array, Array]:
    r"""Exact 2nd differential `(d2_det, d2_adj)` at $M = \operatorname{diag}(s)$ via leave-3-out products."""
    _, c2, c3 = _excl_prods_1_2_3(s)
    f1_d = jnp.diagonal(F1)
    f2_d = jnp.diagonal(F2)
    d2_det = jnp.sum(c2 * (jnp.outer(f1_d, f2_d) - F1 * F2.T))
    # Diagonal entry (p, p) of d^2 adj: sum_{q, r} c3[p, q, r] (F1_qq F2_rr - F1_qr F2_rq)
    diag_p = jnp.einsum("pqr,qr->p", c3, jnp.outer(f1_d, f2_d) - F1 * F2.T)
    # Off-diagonal entry (p, q) (p != q) of d^2 adj:
    # sum_r c3[p, q, r] (-F1_pq F2_rr - F2_pq F1_rr + F1_pr F2_rq + F2_pr F1_rq)
    c3_f2 = jnp.einsum("pqr,r->pq", c3, f2_d)
    c3_f1 = jnp.einsum("pqr,r->pq", c3, f1_d)
    off = (
        -F1 * c3_f2
        - F2 * c3_f1
        + jnp.einsum("pqr,pr,rq->pq", c3, F1, F2)
        + jnp.einsum("pqr,pr,rq->pq", c3, F2, F1)
    )
    return d2_det, off + jnp.diag(diag_p)


@jax.custom_jvp
def _det_adj_d1_diag(M_hat: Array, s_const: Array, dM: Array) -> tuple[Array, Array]:
    return _det_adj_d1_eval(s_const.astype(M_hat.dtype), dM)


@_det_adj_d1_diag.defjvp
def _det_adj_d1_diag_jvp(primals, tangents):
    M_hat, s_const, F1 = primals
    F2, _, Fd = tangents
    s = s_const.astype(M_hat.dtype)
    d_det1, d_adj1 = _det_adj_d1_eval(s, F1)
    d_det_fd, d_adj_fd = _det_adj_d1_eval(s, Fd)
    d2_det, d2_adj = _det_adj_d2_eval(s, F1, F2)
    return (d_det1, d_adj1), (d2_det + d_det_fd, d2_adj + d_adj_fd)


@jax.custom_jvp
def _det_and_adj_from_diag(M_hat: Array, s_const: Array) -> tuple[Array, Array]:
    r"""Division-free $(\det \hat{M}, \operatorname{adj} \hat{M})$ at diagonal primal $\hat{M} = \operatorname{diag}(s)$, exact to order 2."""
    s = s_const.astype(M_hat.dtype)
    c1, _, _, _, _ = pfaffian._excl_prods_1_2(s)
    return jnp.prod(s), jnp.diag(c1)


@_det_and_adj_from_diag.defjvp
def _det_and_adj_from_diag_jvp(primals, tangents):
    M_hat, s_const = primals
    dM, _ = tangents
    s = s_const.astype(M_hat.dtype)
    c1, _, _, _, _ = pfaffian._excl_prods_1_2(s)
    primal = (jnp.prod(s), jnp.diag(c1))
    tangent = _det_adj_d1_diag(M_hat, s_const, dM)
    return primal, tangent


def _slater_transition_one(U_a: Array, U_b: Array) -> SlaterTransition:
    r"""Single unbatched Slater transition."""
    n_modes, n_occ = U_a.shape
    dtype = jnp.result_type(U_a, U_b)
    U_a = jnp.asarray(U_a, dtype=dtype)
    U_b = jnp.asarray(U_b, dtype=dtype)
    rdtype = U_a.real.dtype

    if n_occ == 0:
        one = jnp.ones((), dtype=dtype)
        return SlaterTransition(
            overlap=one,
            rho_weighted=jnp.zeros((n_modes, n_modes), dtype=dtype),
            U_a_bio=U_a,
            U_b_bio=U_b,
            singular_vals=jnp.zeros((0,), dtype=rdtype),
            phase=one,
        )

    M = U_a.conj().T @ U_b
    # Hoist SVD factors out of AD: L and R are constant unitaries at the primal point,
    # while M_hat = U_a_bio^\dagger U_b_bio preserves the exact tangent L^\dagger dM R.
    L, s_const, Rh = lax.stop_gradient(jnp.linalg.svd(M, full_matrices=False))
    R = Rh.conj().T
    phase = lax.stop_gradient(jnp.linalg.det(L) * jnp.linalg.det(Rh)).astype(dtype)

    U_a_bio = U_a @ L
    U_b_bio = U_b @ R
    M_hat = U_a_bio.conj().T @ U_b_bio

    det_hat, adj_hat = _det_and_adj_from_diag(M_hat, s_const)
    S_ab = phase * det_hat
    W1 = U_b_bio @ ((phase * adj_hat) @ U_a_bio.conj().T)
    return SlaterTransition(
        overlap=S_ab,
        rho_weighted=W1,
        U_a_bio=U_a_bio,
        U_b_bio=U_b_bio,
        singular_vals=s_const,
        phase=phase,
    )


def slater_transition(U_a: Array, U_b: Array) -> SlaterTransition:
    r"""Compute division-free Slater transition data for orthonormal frames `U_a, U_b` of shape `(..., N, N_occ)`.

    Uses the Löwdin biorthogonal SVD $U_a^\dagger U_b = L \operatorname{diag}(s) R^\dagger$
    with phase $\phi = \det(L)\det(R)^*$, exact signed overlap $S_{ab} = \phi \prod_k s_k$,
    and exact leave-one-out weighted 1-RDM
    $W^{(1)}_{ji} = \langle a | c_i^\dagger c_j | b \rangle = \sum_k w^{(1)}_k (\tilde{U}_b)_{jk} (\tilde{U}_a^*)_{ik}$.

    Hoists the SVD basis out of JAX autodiff via exact diagonal-perturbation
    `custom_jvp` rules, giving NaN-free derivatives everywhere including degenerate
    singular values ($a = b$) and exact rank-1/rank-2 zero overlaps ($S_{ab} = 0$).
    """
    if U_a.ndim < 2 or U_b.ndim < 2:
        raise ValueError("Slater orbital frames must have shape (..., N, N_occ)")
    if U_a.shape[-2:] != U_b.shape[-2:]:
        raise ValueError(
            f"Slater frames must share trailing (N, N_occ) shape, got {U_a.shape[-2:]} vs {U_b.shape[-2:]}"
        )
    dtype = jnp.result_type(U_a, U_b)
    batch = jnp.broadcast_shapes(U_a.shape[:-2], U_b.shape[:-2])
    Ua_b = jnp.broadcast_to(jnp.asarray(U_a, dtype=dtype), (*batch, *U_a.shape[-2:]))
    Ub_b = jnp.broadcast_to(jnp.asarray(U_b, dtype=dtype), (*batch, *U_b.shape[-2:]))
    return pfaffian._run_batched(_slater_transition_one, Ua_b, Ub_b, ndim_base=(2, 2))


def slater_1body(tr: SlaterTransition, h: Array) -> Array:
    r"""Exact division-free 1-body Slater transition $\langle a | \sum_{ij} h_{ij} c_i^\dagger c_j | b \rangle = \operatorname{Tr}(h W^{(1)})$.

    Exact and smoothly differentiable even at rank-1 zero overlap ($S_{ab} = 0$).
    """
    return jnp.einsum("...ij,...ji->...", jnp.asarray(h), tr.rho_weighted)


def _slater_density_primal_w2(Ua: Array, Ub: Array, V_sym: Array, w2: Array) -> Array:
    r"""Evaluate $\frac{1}{2} \sum_{p \neq q} w^{(2)}_{pq} (D_p^{\mathsf{T}} V D_q - X_{pq}^{\mathsf{T}} V X_{qp})$."""
    Ua_c = Ua.conj()
    D = Ua_c * Ub  # (N, K)
    C_D = D.T @ (V_sym @ D)  # (K, K)
    X = Ua_c[:, :, None] * Ub[:, None, :]  # (N, K, K): X[i, p, q] = Ua^*[i, p] Ub[i, q]
    VX = jnp.einsum("ij,jqp->iqp", V_sym, X)
    C_X = jnp.einsum("ipq,iqp->pq", X, VX)
    return 0.5 * jnp.sum(w2 * (C_D - C_X))


@jax.custom_jvp
def _slater_2body_density_singular(
    M_hat: Array, Ua: Array, Ub: Array, V_sym: Array, s_const: Array, phase: Array
) -> Array:
    r"""Exact division-free Slater density-density 2-body contraction at diagonal primal $\hat{M} = \operatorname{diag}(s)$."""
    _, c2, _, _, _ = pfaffian._excl_prods_1_2(s_const.astype(M_hat.dtype))
    w2 = phase * c2
    return _slater_density_primal_w2(Ua, Ub, V_sym, w2)


@_slater_2body_density_singular.defjvp
def _slater_2body_density_singular_jvp(primals, tangents):
    M_hat, Ua, Ub, V_sym, s_const, phase = primals
    F, dUa, dUb, dV, _, _ = tangents
    s = s_const.astype(M_hat.dtype)
    _, c2, c3 = _excl_prods_1_2_3(s)
    w2 = phase * c2
    w3 = phase * c3

    val, d_orb_V = jax.jvp(
        lambda ua, ub, v: _slater_density_primal_w2(ua, ub, v, w2),
        (Ua, Ub, V_sym),
        (dUa, dUb, dV),
    )

    # Exact 6-permutation d/dM_hat expansion collapsed to 4 symmetric terms via V_sym = V_sym^T:
    Ua_c = Ua.conj()
    D = Ua_c * Ub
    Vs_D = V_sym @ D  # (N, K)
    C_D = D.T @ Vs_D  # (K, K)
    X = Ua_c[:, :, None] * Ub[:, None, :]  # (N, K, K)
    Vs_X = jnp.einsum("ij,jqr->iqr", V_sym, X)  # (N, K, K)
    C_X = jnp.einsum("ipq,iqp->pq", X, Vs_X)

    term12 = 0.5 * jnp.einsum("pqr,pq,r->", w3, C_D - C_X, jnp.diagonal(F))
    # G_{pr, qq} = sum_i X[i, p, r] * Vs_D[i, q]
    T34 = jnp.einsum("ipr,iq->pqr", X, Vs_D)
    term34 = -jnp.einsum("pqr,pqr,rp->", w3, T34, F)
    # G_{pq, qr} = sum_i X[i, p, q] * Vs_X[i, q, r]
    T56 = jnp.einsum("ipq,iqr->pqr", X, Vs_X)
    term56 = jnp.einsum("pqr,pqr,rp->", w3, T56, F)
    return val, d_orb_V + term12 + term34 + term56


def _slater_2body_density_one(tr: SlaterTransition, V: Array) -> Array:
    r"""Single unbatched Slater density-density 2-body transition element."""
    n_occ = tr.U_a_bio.shape[-1]
    dtype = jnp.result_type(tr.overlap, V)
    if n_occ < 2:
        return jnp.zeros((), dtype=dtype)

    V_arr = jnp.asarray(V, dtype=dtype)
    V_sym = 0.5 * (V_arr + V_arr.T)
    rdtype = tr.singular_vals.dtype
    cond_tol = 1.0e-3 if rdtype == jnp.float64 else 1.0e-2
    min_S = 1.0e-120 if rdtype == jnp.float64 else 1.0e-18
    s = tr.singular_vals
    m_scale = jnp.maximum(
        s[0],
        jnp.linalg.norm(tr.U_a_bio) * jnp.linalg.norm(tr.U_b_bio) / n_occ,
    )
    well_cond = lax.stop_gradient(
        (m_scale > 0.0) & (s[-1] > cond_tol * m_scale) & (jnp.abs(tr.overlap) > min_S)
    )

    def _fast(args):
        tr_, V_ = args
        S = tr_.overlap
        safe_S = jnp.where(well_cond, S, jnp.ones_like(S))
        R = tr_.rho_weighted / safe_S
        r_diag = jnp.diagonal(R)
        return 0.5 * S * (
            jnp.sum(V_ * jnp.outer(r_diag, r_diag)) - jnp.sum(V_ * (R * R.T))
        )

    def _singular(args):
        tr_, V_ = args
        M_hat = tr_.U_a_bio.conj().T @ tr_.U_b_bio
        return _slater_2body_density_singular(
            M_hat, tr_.U_a_bio, tr_.U_b_bio, V_, tr_.singular_vals, tr_.phase
        )

    return lax.cond(well_cond, _fast, _singular, (tr, V_sym))


def slater_2body_density(tr: SlaterTransition, V: Array) -> Array:
    r"""Exact division-free Slater density-density interaction $\langle a | \frac{1}{2}\sum_{ij} V_{ij} c_i^\dagger c_j^\dagger c_j c_i | b \rangle$.

    Uses the $O(N^2)$ transition-1RDM Wick formula when well-conditioned and switches
    via `jax.lax.cond` to exact division-free leave-two-out cofactors when near-singular,
    remaining exact and smoothly differentiable through rank-0, rank-1, and rank-2
    zero overlaps ($S_{ab} = 0$).
    """
    V_arr = jnp.asarray(V)
    batch = jnp.broadcast_shapes(tr.overlap.shape, V_arr.shape[:-2])
    if not batch:
        return _slater_2body_density_one(tr, V_arr)
    tr_b = jax.tree.map(
        lambda x, nd: jnp.broadcast_to(x, (*batch, *x.shape[x.ndim - nd :])) if nd > 0 else jnp.broadcast_to(x, batch),
        tr,
        SlaterTransition(0, 2, 2, 2, 1, 0),
    )
    V_b = jnp.broadcast_to(V_arr, (*batch, *V_arr.shape[-2:]))
    tr_flat = jax.tree.map(
        lambda x, nd: x.reshape((-1, *x.shape[len(batch) :])) if nd > 0 else x.reshape((-1,)),
        tr_b,
        SlaterTransition(0, 2, 2, 2, 1, 0),
    )
    V_flat = V_b.reshape((-1, *V_b.shape[len(batch) :]))
    out = jax.vmap(_slater_2body_density_one)(tr_flat, V_flat)
    return out.reshape(batch)


def _slater_general_mo_tensor(Ua: Array, Ub: Array, V_ijkl: Array) -> Array:
    r"""Transform $V_{ijkl}$ to $G_{\beta\alpha,\delta\gamma} = \sum_{ijkl} V_{ijkl} U_{a,i\beta}^* U_{b,k\alpha} U_{a,j\delta}^* U_{b,l\gamma}$."""
    Ua_c = Ua.conj()
    T1 = jnp.einsum("ijkl,ip->pjkl", V_ijkl, Ua_c)
    T2 = jnp.einsum("pjkl,kq->pqjl", T1, Ub)
    T3 = jnp.einsum("pqjl,jr->pqrl", T2, Ua_c)
    return jnp.einsum("pqrl,ls->pqrs", T3, Ub)


def _slater_general_primal_w2(Ua: Array, Ub: Array, V_ijkl: Array, w2: Array) -> Array:
    G = _slater_general_mo_tensor(Ua, Ub, V_ijkl)
    G_dir = jnp.einsum("ppqq->pq", G)
    G_exc = jnp.einsum("pqqp->pq", G)
    return 0.5 * jnp.sum(w2 * (G_dir - G_exc))


@jax.custom_jvp
def _slater_2body_general_singular(
    M_hat: Array, Ua: Array, Ub: Array, V_ijkl: Array, s_const: Array, phase: Array
) -> Array:
    r"""Exact division-free general two-body Slater contraction at diagonal primal $\hat{M} = \operatorname{diag}(s)$."""
    _, c2, _, _, _ = pfaffian._excl_prods_1_2(s_const.astype(M_hat.dtype))
    w2 = phase * c2
    return _slater_general_primal_w2(Ua, Ub, V_ijkl, w2)


@_slater_2body_general_singular.defjvp
def _slater_2body_general_singular_jvp(primals, tangents):
    M_hat, Ua, Ub, V_ijkl, s_const, phase = primals
    F, dUa, dUb, dV, _, _ = tangents
    s = s_const.astype(M_hat.dtype)
    _, c2, c3 = _excl_prods_1_2_3(s)
    w2 = phase * c2
    w3 = phase * c3

    val, d_orb_V = jax.jvp(
        lambda ua, ub, v: _slater_general_primal_w2(ua, ub, v, w2),
        (Ua, Ub, V_ijkl),
        (dUa, dUb, dV),
    )

    G = _slater_general_mo_tensor(Ua, Ub, V_ijkl)
    G_dir = jnp.einsum("ppqq->pq", G)
    G_exc = jnp.einsum("pqqp->pq", G)
    # 3-index diagonal slices of G[a, b, c, d]:
    G_prqq = jnp.diagonal(G, axis1=2, axis2=3)  # axes (p, r, q)
    G_ppqr = jnp.diagonal(G, axis1=0, axis2=1)  # axes (q, r, p)
    G_pqqr = jnp.diagonal(G, axis1=1, axis2=2)  # axes (p, r, q)
    G_prqp = jnp.diagonal(G, axis1=0, axis2=3)  # axes (r, q, p)

    term12 = jnp.einsum("pqr,pq,r->", w3, G_dir - G_exc, jnp.diagonal(F))
    term3 = -jnp.einsum("pqr,prq,rp->", w3, G_prqq, F)
    term4 = -jnp.einsum("pqr,qrp,rq->", w3, G_ppqr, F)
    term5 = jnp.einsum("pqr,prq,rp->", w3, G_pqqr, F)
    term6 = jnp.einsum("pqr,rqp,rq->", w3, G_prqp, F)
    return val, d_orb_V + 0.5 * (term12 + term3 + term4 + term5 + term6)


def _slater_2body_general_one(tr: SlaterTransition, V_ijkl: Array) -> Array:
    r"""Single unbatched general two-body Slater transition element."""
    n_occ = tr.U_a_bio.shape[-1]
    dtype = jnp.result_type(tr.overlap, V_ijkl)
    if n_occ < 2:
        return jnp.zeros((), dtype=dtype)

    V_arr = jnp.asarray(V_ijkl, dtype=dtype)
    rdtype = tr.singular_vals.dtype
    cond_tol = 1.0e-3 if rdtype == jnp.float64 else 1.0e-2
    min_S = 1.0e-120 if rdtype == jnp.float64 else 1.0e-18
    s = tr.singular_vals
    m_scale = jnp.maximum(
        s[0],
        jnp.linalg.norm(tr.U_a_bio) * jnp.linalg.norm(tr.U_b_bio) / n_occ,
    )
    well_cond = lax.stop_gradient(
        (m_scale > 0.0) & (s[-1] > cond_tol * m_scale) & (jnp.abs(tr.overlap) > min_S)
    )

    def _fast(args):
        tr_, V_ = args
        S = tr_.overlap
        safe_S = jnp.where(well_cond, S, jnp.ones_like(S))
        R = tr_.rho_weighted / safe_S
        tmp_dir = jnp.einsum("ijkl,ki->jl", V_, R)
        direct = jnp.einsum("jl,lj->", tmp_dir, R)
        tmp_exc = jnp.einsum("ijkl,li->jk", V_, R)
        exch = jnp.einsum("jk,kj->", tmp_exc, R)
        return 0.5 * S * (direct - exch)

    def _singular(args):
        tr_, V_ = args
        M_hat = tr_.U_a_bio.conj().T @ tr_.U_b_bio
        return _slater_2body_general_singular(
            M_hat, tr_.U_a_bio, tr_.U_b_bio, V_, tr_.singular_vals, tr_.phase
        )

    return lax.cond(well_cond, _fast, _singular, (tr, V_arr))


def slater_2body_general(tr: SlaterTransition, V_ijkl: Array) -> Array:
    r"""Exact division-free general 2-body Slater transition $\frac{1}{2}\sum_{ijkl} V_{ijkl} \langle a | c_i^\dagger c_j^\dagger c_l c_k | b \rangle$.

    Division-free and smoothly differentiable through rank-0, rank-1, and rank-2
    zero overlaps ($S_{ab} = 0$).
    """
    V_arr = jnp.asarray(V_ijkl)
    batch = jnp.broadcast_shapes(tr.overlap.shape, V_arr.shape[:-4])
    if not batch:
        return _slater_2body_general_one(tr, V_arr)
    tr_b = jax.tree.map(
        lambda x, nd: jnp.broadcast_to(x, (*batch, *x.shape[x.ndim - nd :])) if nd > 0 else jnp.broadcast_to(x, batch),
        tr,
        SlaterTransition(0, 2, 2, 2, 1, 0),
    )
    V_b = jnp.broadcast_to(V_arr, (*batch, *V_arr.shape[-4:]))
    tr_flat = jax.tree.map(
        lambda x, nd: x.reshape((-1, *x.shape[len(batch) :])) if nd > 0 else x.reshape((-1,)),
        tr_b,
        SlaterTransition(0, 2, 2, 2, 1, 0),
    )
    V_flat = V_b.reshape((-1, *V_b.shape[len(batch) :]))
    out = jax.vmap(_slater_2body_general_one)(tr_flat, V_flat)
    return out.reshape(batch)


def slater_hubbard_interaction(
    tr_dn: SlaterTransition,
    tr_up: SlaterTransition,
    U: Array | float,
) -> Array:
    r"""Exact $O(N)$ spinful Hubbard transition $U \sum_i \langle a_\downarrow | n_{i\downarrow} | b_\downarrow \rangle \langle a_\uparrow | n_{i\uparrow} | b_\uparrow \rangle$.

    Factorizes directly across spins from the division-free weighted 1-RDMs
    $W^{(1)}_\downarrow, W^{(1)}_\uparrow$, remaining exact and smooth even when
    both spin overlaps vanish simultaneously ($S_\downarrow = S_\uparrow = 0$).
    """
    n_dn = jnp.diagonal(tr_dn.rho_weighted, axis1=-2, axis2=-1)
    n_up = jnp.diagonal(tr_up.rho_weighted, axis1=-2, axis2=-1)
    return jnp.sum(jnp.asarray(U) * n_dn * n_up, axis=-1)


def _slater_spin_exchange_ff_primal_w2(
    Ua: Array, Ub: Array, J_sym: Array, w2: Array
) -> Array:
    r"""Evaluate $-\frac{1}{2} \sum_{p \neq q} w^{(2)}_{pq} (H_{ppqq} - H_{pqqp})$ for $2N$-mode spin flip-flop."""
    n_sites = J_sym.shape[-1]
    n_occ = Ua.shape[-1]
    Ad, Au = Ua[:n_sites].conj(), Ua[n_sites:].conj()
    Bd, Bu = Ub[:n_sites], Ub[n_sites:]
    X_ud = Au[:, :, None] * Bd[:, None, :]  # (N, K, K)
    X_du = Ad[:, :, None] * Bu[:, None, :]  # (N, K, K)
    Y_du = (J_sym @ X_du.reshape(n_sites, n_occ * n_occ)).reshape(n_sites, n_occ, n_occ)
    D_ud = Au * Bd  # (N, K)
    D_du = Ad * Bu  # (N, K)
    Y_du_diag = J_sym @ D_du  # (N, K)
    H_dir = jnp.einsum("ipq,iqp->pq", X_ud, Y_du)
    H_exc = D_ud.T @ Y_du_diag
    return -0.5 * jnp.sum(w2 * (H_dir - H_exc))


@jax.custom_jvp
def _slater_spin_exchange_ff_singular(
    M_hat: Array, Ua: Array, Ub: Array, J_sym: Array, s_const: Array, phase: Array
) -> Array:
    r"""Exact division-free $2N$-mode spin flip-flop contraction at diagonal primal $\hat{M} = \operatorname{diag}(s)$."""
    _, c2, _, _, _ = pfaffian._excl_prods_1_2(s_const.astype(M_hat.dtype))
    w2 = phase * c2
    return _slater_spin_exchange_ff_primal_w2(Ua, Ub, J_sym, w2)


@_slater_spin_exchange_ff_singular.defjvp
def _slater_spin_exchange_ff_singular_jvp(primals, tangents):
    M_hat, Ua, Ub, J_sym, s_const, phase = primals
    F, dUa, dUb, dJ, _, _ = tangents
    s = s_const.astype(M_hat.dtype)
    _, c2, c3 = _excl_prods_1_2_3(s)
    w2 = phase * c2
    w3 = phase * c3

    val, d_orb_J = jax.jvp(
        lambda ua, ub, jmat: _slater_spin_exchange_ff_primal_w2(ua, ub, jmat, w2),
        (Ua, Ub, J_sym),
        (dUa, dUb, dJ),
    )

    n_sites = J_sym.shape[-1]
    n_occ = Ua.shape[-1]
    Ad, Au = Ua[:n_sites].conj(), Ua[n_sites:].conj()
    Bd, Bu = Ub[:n_sites], Ub[n_sites:]
    X_ud = Au[:, :, None] * Bd[:, None, :]
    X_du = Ad[:, :, None] * Bu[:, None, :]
    Y_du = (J_sym @ X_du.reshape(n_sites, n_occ * n_occ)).reshape(n_sites, n_occ, n_occ)
    D_ud = Au * Bd
    D_du = Ad * Bu
    Y_du_diag = J_sym @ D_du

    H_dir = jnp.einsum("ipq,iqp->pq", X_ud, Y_du)
    H_exc = D_ud.T @ Y_du_diag
    H_prqq = jnp.einsum("ipq,iqr->prq", X_ud, Y_du)
    H_ppqr = jnp.einsum("ipr,iqp->qrp", X_ud, Y_du)
    H_pqqr = jnp.einsum("ipr,iq->prq", X_ud, Y_du_diag)
    H_prqp = jnp.einsum("ip,iqr->rqp", D_ud, Y_du)

    term12 = jnp.einsum("pqr,pq,r->", w3, H_dir - H_exc, jnp.diagonal(F))
    term3 = -jnp.einsum("pqr,prq,rp->", w3, H_prqq, F)
    term4 = -jnp.einsum("pqr,qrp,rq->", w3, H_ppqr, F)
    term5 = jnp.einsum("pqr,prq,rp->", w3, H_pqqr, F)
    term6 = jnp.einsum("pqr,rqp,rq->", w3, H_prqp, F)
    return val, d_orb_J - 0.5 * (term12 + term3 + term4 + term5 + term6)


def _slater_spin_exchange_one(tr: SlaterTransition, J: Array) -> Array:
    r"""Single unbatched $2N$-mode Slater spin-exchange contraction $\langle a | \frac{1}{2}\sum_{ij} J_{ij} \mathbf{S}_i \cdot \mathbf{S}_j | b \rangle$."""
    n_modes, n_occ = tr.U_a_bio.shape
    n_sites = J.shape[-1]
    if n_modes != 2 * n_sites:
        raise ValueError(
            f"fermion_spin_exchange expects 2*N={2 * n_sites} spin-orbitals, got {n_modes}."
        )
    dtype = jnp.result_type(tr.overlap, J)
    J_arr = jnp.asarray(J, dtype=dtype)
    J_sym = 0.5 * (J_arr + J_arr.T)

    # Diagonal 1-body part from [c_{i,dn}, c^\dagger_{j,dn}] = delta_{ij}
    j_diag = jnp.diagonal(J_sym)
    n_all = jnp.diagonal(tr.rho_weighted, axis1=-2, axis2=-1).astype(dtype)
    n_dn_diag = n_all[:n_sites]
    n_up_diag = n_all[n_sites:]
    val_diag = 0.25 * jnp.sum(j_diag * (n_dn_diag + n_up_diag))

    # S^z S^z part: (1/4) * (1/2) sum_{p,q} V^zz_{pq} n_p n_q
    V_zz = 0.25 * jnp.block([[J_sym, -J_sym], [-J_sym, J_sym]])
    val_zz = _slater_2body_density_one(tr, V_zz).astype(dtype) + 0.5 * jnp.sum(
        jnp.diagonal(V_zz) * n_all
    )

    if n_occ < 2:
        return val_zz + val_diag

    # Flip-flop part: -(1/2) sum_{ij} J_sym[i, j] <a | c^\dagger_{N+i} c^\dagger_j c_i c_{N+j} | b>
    rdtype = tr.singular_vals.dtype
    cond_tol = 1.0e-3 if rdtype == jnp.float64 else 1.0e-2
    min_S = 1.0e-120 if rdtype == jnp.float64 else 1.0e-18
    s = tr.singular_vals
    m_scale = jnp.maximum(
        s[0],
        jnp.linalg.norm(tr.U_a_bio) * jnp.linalg.norm(tr.U_b_bio) / n_occ,
    )
    well_cond = lax.stop_gradient(
        (m_scale > 0.0) & (s[-1] > cond_tol * m_scale) & (jnp.abs(tr.overlap) > min_S)
    )

    def _fast_ff(args):
        tr_, Js = args
        S = tr_.overlap.astype(dtype)
        safe_S = jnp.where(well_cond, S, jnp.ones_like(S))
        R = tr_.rho_weighted.astype(dtype) / safe_S
        R_dd = R[:n_sites, :n_sites]
        R_du = R[:n_sites, n_sites:]
        R_ud = R[n_sites:, :n_sites]
        R_uu = R[n_sites:, n_sites:]
        d_du = jnp.diagonal(R_du)
        d_ud = jnp.diagonal(R_ud)
        return -0.5 * S * (
            jnp.sum(Js * (R_dd * R_uu.T)) - jnp.sum(d_du * (Js @ d_ud))
        )

    def _sing_ff(args):
        tr_, Js = args
        Ua = tr_.U_a_bio.astype(dtype)
        Ub = tr_.U_b_bio.astype(dtype)
        M_hat = Ua.conj().T @ Ub
        return _slater_spin_exchange_ff_singular(
            M_hat, Ua, Ub, Js, tr_.singular_vals, tr_.phase.astype(dtype)
        )

    val_ff = lax.cond(well_cond, _fast_ff, _sing_ff, (tr, J_sym))
    return val_zz + val_diag + val_ff


def slater_spin_exchange(tr: SlaterTransition, J: Array) -> Array:
    r"""Exact $O(N^2)$-memory division-free spin-exchange $\langle a | \frac{1}{2}\sum_{ij} J_{ij} \mathbf{S}_i \cdot \mathbf{S}_j | b \rangle$ for $2N$-mode `SlaterTransition`.

    Uses blocked VarGaussX spin ordering $(\downarrow_0,\dots,\downarrow_{N-1},\uparrow_0,\dots,\uparrow_{N-1})$,
    switching cleanly via `jax.lax.cond` from the $O(N^2)$ transition-1RDM path to exact
    division-free Löwdin cofactors without ever allocating an $O(N^4)$ tensor.
    """
    J_arr = jnp.asarray(J)
    batch = jnp.broadcast_shapes(tr.overlap.shape, J_arr.shape[:-2])
    if not batch:
        return _slater_spin_exchange_one(tr, J_arr)
    tr_b = jax.tree.map(
        lambda x, nd: jnp.broadcast_to(x, (*batch, *x.shape[x.ndim - nd :])) if nd > 0 else jnp.broadcast_to(x, batch),
        tr,
        SlaterTransition(0, 2, 2, 2, 1, 0),
    )
    J_b = jnp.broadcast_to(J_arr, (*batch, *J_arr.shape[-2:]))
    tr_flat = jax.tree.map(
        lambda x, nd: x.reshape((-1, *x.shape[len(batch) :])) if nd > 0 else x.reshape((-1,)),
        tr_b,
        SlaterTransition(0, 2, 2, 2, 1, 0),
    )
    J_flat = J_b.reshape((-1, *J_b.shape[len(batch) :]))
    out = jax.vmap(_slater_spin_exchange_one)(tr_flat, J_flat)
    return out.reshape(batch)


def slater_density_row(tr: SlaterTransition, site: int) -> Array:
    r"""Exact division-free vector $\langle a | n_{\mathrm{site}} n_r | b \rangle$ for all $r = 0, \dots, N-1$ in one pass."""
    n_modes, n_occ = tr.U_a_bio.shape
    dtype = tr.overlap.dtype
    s_idx = int(site)
    W1 = tr.rho_weighted
    n_s = W1[s_idx, s_idx]
    if n_occ == 0:
        return jnp.zeros((n_modes,), dtype=dtype)
    if n_occ == 1:
        return jnp.zeros((n_modes,), dtype=dtype).at[s_idx].set(n_s)

    rdtype = tr.singular_vals.dtype
    cond_tol = 1.0e-3 if rdtype == jnp.float64 else 1.0e-2
    min_S = 1.0e-120 if rdtype == jnp.float64 else 1.0e-18
    s = tr.singular_vals
    m_scale = jnp.maximum(
        s[0],
        jnp.linalg.norm(tr.U_a_bio) * jnp.linalg.norm(tr.U_b_bio) / n_occ,
    )
    well_cond = lax.stop_gradient(
        (m_scale > 0.0) & (s[-1] > cond_tol * m_scale) & (jnp.abs(tr.overlap) > min_S)
    )

    def _fast(tr_):
        S = tr_.overlap
        safe_S = jnp.where(well_cond, S, jnp.ones_like(S))
        R = tr_.rho_weighted / safe_S
        r_diag = jnp.diagonal(R)
        v2 = S * (r_diag[s_idx] * r_diag - R[s_idx, :] * R[:, s_idx])
        return v2.at[s_idx].add(tr_.rho_weighted[s_idx, s_idx])

    def _singular(tr_):
        Ua_c = tr_.U_a_bio.conj()
        Ub = tr_.U_b_bio
        _, c2, _, _, _ = pfaffian._excl_prods_1_2(tr_.singular_vals.astype(dtype))
        w2 = tr_.phase * c2
        D = Ua_c * Ub  # (N, K)
        dir_r = D @ (w2 @ D[s_idx])
        Ws = w2 * (Ua_c[s_idx, :, None] * Ub[s_idx, None, :])  # (K, K)
        exc_r = jnp.sum(Ub * (Ua_c @ Ws.T), axis=-1)
        return (dir_r - exc_r).at[s_idx].add(tr_.rho_weighted[s_idx, s_idx])

    return lax.cond(well_cond, _fast, _singular, tr)


def slater_spin_exchange_row(tr: SlaterTransition, source_site: int) -> Array:
    r"""Exact division-free vector $\langle a | \mathbf{S}_{\mathrm{source}} \cdot \mathbf{S}_r | b \rangle$ for $r = 0, \dots, N-1$ on $2N$-mode `SlaterTransition`."""
    n_modes, n_occ = tr.U_a_bio.shape
    if n_modes % 2 != 0:
        raise ValueError(f"Expected even number of spin-orbitals 2*N, got {n_modes}.")
    n_sites = n_modes // 2
    s_idx = int(source_site)
    dtype = tr.overlap.dtype
    W1 = tr.rho_weighted

    row_dn = slater_density_row(tr, s_idx)
    row_up = slater_density_row(tr, n_sites + s_idx)
    zz = 0.25 * (row_dn[:n_sites] + row_up[n_sites:] - row_dn[n_sites:] - row_up[:n_sites])
    diag_term = jnp.zeros((n_sites,), dtype=dtype).at[s_idx].set(
        0.5 * (W1[s_idx, s_idx] + W1[n_sites + s_idx, n_sites + s_idx])
    )
    if n_occ < 2:
        return zz + diag_term

    rdtype = tr.singular_vals.dtype
    cond_tol = 1.0e-3 if rdtype == jnp.float64 else 1.0e-2
    min_S = 1.0e-120 if rdtype == jnp.float64 else 1.0e-18
    s = tr.singular_vals
    m_scale = jnp.maximum(
        s[0],
        jnp.linalg.norm(tr.U_a_bio) * jnp.linalg.norm(tr.U_b_bio) / n_occ,
    )
    well_cond = lax.stop_gradient(
        (m_scale > 0.0) & (s[-1] > cond_tol * m_scale) & (jnp.abs(tr.overlap) > min_S)
    )

    def _fast_ff(tr_):
        S = tr_.overlap
        safe_S = jnp.where(well_cond, S, jnp.ones_like(S))
        R = tr_.rho_weighted / safe_S
        R_dd = R[:n_sites, :n_sites]
        R_du = R[:n_sites, n_sites:]
        R_ud = R[n_sites:, :n_sites]
        R_uu = R[n_sites:, n_sites:]
        d_du = jnp.diagonal(R_du)
        d_ud = jnp.diagonal(R_ud)
        t1 = R_uu[:, s_idx] * R_dd[s_idx, :] - d_du[s_idx] * d_ud
        t2 = R_uu[s_idx, :] * R_dd[:, s_idx] - d_du * d_ud[s_idx]
        return -0.5 * S * (t1 + t2)

    def _sing_ff(tr_):
        Ad, Au = tr_.U_a_bio[:n_sites].conj(), tr_.U_a_bio[n_sites:].conj()
        Bd, Bu = tr_.U_b_bio[:n_sites], tr_.U_b_bio[n_sites:]
        _, c2, _, _, _ = pfaffian._excl_prods_1_2(tr_.singular_vals.astype(dtype))
        w2 = tr_.phase * c2
        D_ud = Au * Bd
        D_du = Ad * Bu
        W_ud_s = w2 * (Au[s_idx, :, None] * Bd[s_idx, None, :])
        t1_dir = jnp.sum(Bu * (Ad @ W_ud_s.T), axis=-1)
        t1_exc = D_du @ (w2 @ D_ud[s_idx])
        W_du_s = w2 * (Ad[s_idx, :, None] * Bu[s_idx, None, :])
        t2_dir = jnp.sum(Bd * (Au @ W_du_s.T), axis=-1)
        t2_exc = D_ud @ (w2 @ D_du[s_idx])
        return -0.5 * ((t1_dir - t1_exc) + (t2_dir - t2_exc))

    ff = lax.cond(well_cond, _fast_ff, _sing_ff, tr)
    return zz + diag_term + ff


# ---------------------------------------------------------------------------
# Part 3: General Paired Fermionic HFB / Bogoliubov Pfaffian Engine
# ---------------------------------------------------------------------------


@jax.custom_jvp
def _inv_sqrt_hermitian(H: Array) -> Array:
    r"""Hermitian positive-definite $H^{-1/2}$ with exact degeneracy-safe Daleckii–Krein JVP."""
    w, Q = jnp.linalg.eigh(H)
    return (Q * (w**-0.5)[..., None, :]) @ Q.conj().mT


@_inv_sqrt_hermitian.defjvp
def _inv_sqrt_hermitian_jvp(primals, tangents):
    (H,), (dH,) = primals, tangents
    w, Q = jnp.linalg.eigh(H)
    sw = jnp.sqrt(w)
    inv_sw = jnp.reciprocal(sw)
    Y = (Q * inv_sw[..., None, :]) @ Q.conj().mT
    # Divided difference D_{ij} = (w_i^{-1/2} - w_j^{-1/2}) / (w_i - w_j)
    #                           = -1 / (sqrt(w_i) * sqrt(w_j) * (sqrt(w_i) + sqrt(w_j)))
    # Globally nonsingular even for Youla/Kramers-degenerate eigenvalues (w_i == w_j)!
    D = -1.0 / (sw[..., :, None] * sw[..., None, :] * (sw[..., :, None] + sw[..., None, :]))
    dH_eig = Q.conj().mT @ dH @ Q
    dY = Q @ (D * dH_eig) @ Q.conj().mT
    return Y, dY


def hfb_from_thouless(Z: Array) -> tuple[Array, Array]:
    r"""Construct canonical Bogoliubov matrices `(U, V)` from complex skew Thouless matrix `Z`.

    Given skew-symmetric $Z$ ($Z^{\mathsf{T}} = -Z$) of shape `(..., N, N)`
    representing the normalized Thouless ket

    $$
    |Z\rangle = \det(I + Z^\dagger Z)^{-1/4} \exp\!\left(\tfrac{1}{2} c^\dagger Z c^\dagger\right) |0\rangle,
    $$

    returns $(U, V)$ satisfying $W = \begin{pmatrix} U & V^* \\ V & U^* \end{pmatrix}$
    unitary, $\beta = U^\dagger c + V^\dagger c^\dagger$ annihilating $|Z\rangle$,
    and $Z = (V U^{-1})^*$ with strictly positive-definite Hermitian

    $$
    U = (I + Z^{\mathsf{T}} Z^*)^{-1/2}, \qquad V = Z^* U.
    $$

    Because $U \succ 0$ has $\det U = \det(I + Z^\dagger Z)^{-1/2} > 0$,
    $|U, V\rangle = |Z\rangle$ with zero phase ambiguity. Uses a degeneracy-safe
    `custom_jvp` for $H^{-1/2}$ so `jax.grad` is exact and NaN-free even though
    $Z^{\mathsf{T}} Z^*$ always has Youla-degenerate eigenvalue pairs.
    """
    Z_arr = jnp.asarray(Z)
    Z_skew = 0.5 * (Z_arr - Z_arr.mT)
    n = Z_skew.shape[-1]
    eye = jnp.eye(n, dtype=Z_skew.dtype)
    H = eye + Z_skew.mT @ Z_skew.conj()
    H = 0.5 * (H + H.conj().mT)
    U = _inv_sqrt_hermitian(H)
    V = Z_skew.conj() @ U
    return U, V


class HFBTransition(NamedTuple):
    r"""Division-free paired HFB / Bogoliubov transition data from one $2N \times 2N$ Pfaffian pass.

    Computed in the single-valued canonical Robledo gauge on the Thouless chart
    ($\det U \neq 0$):

    $$
    |U, V\rangle = \frac{\det(U)^*}{|\det U|^{1/2}}
    \exp\!\left(\tfrac{1}{2} c^\dagger (V U^{-1})^* c^\dagger\right) |0\rangle,
    $$

    which transforms by $\det(C)^*$ under $(U, V) \mapsto (U C, V C)$ (matching
    $\prod_k \beta_k |0\rangle$) and reduces identically to
    $\det(I + Z^\dagger Z)^{-1/4} \exp(\tfrac{1}{2} c^\dagger Z c^\dagger) |0\rangle$
    for `hfb_from_thouless(Z)`.
    """

    overlap: Array  # (...,) exact signed complex S_ab = <a | b>
    W1: Array  # (..., 2*N, 2*N) exact division-free <a | C C^\dagger | b>
    M_ab: Array  # (..., 2*N, 2*N) Robledo skew matrix M_U(a, b)
    pf_val: Array  # (...,) Pf(M_ab)
    adj_G: Array  # (..., 2*N, 2*N) Pfaffian adjugate G(M_ab) = Pf(M_ab) M_ab^{-1}
    scale: Array  # (...,) scalar (-1)^{N(N+1)/2} |det U_a|^{-1/2} |det U_b|^{-1/2}
    U_a: Array  # (..., N, N) bra Bogoliubov U_a
    U_b: Array  # (..., N, N) ket Bogoliubov U_b

    def normalized_covariance(self, *, tol: float | None = None) -> Array:
        r"""Return normalized transition Nambu covariance $R_{ab} = W^{(1)}_{ab} / S_{ab}$ safely when $S_{ab} \neq 0$."""
        return hfb_transition_covariance(self, tol=tol)


def hfb_transition_covariance(tr: HFBTransition, *, tol: float | None = None) -> Array:
    r"""Return normalized transition Nambu covariance $R_{ab} = W^{(1)}_{ab} / S_{ab}$ (zeroed safely when $|S_{ab}| \le \mathrm{tol}$)."""
    if tol is None:
        tol = 1.0e-12 if tr.overlap.real.dtype == jnp.float64 else 1.0e-6
    ok = jnp.abs(tr.overlap) > tol
    safe_S = jnp.where(ok, tr.overlap, jnp.ones_like(tr.overlap))
    return jnp.where(ok[..., None, None], tr.W1 / safe_S[..., None, None], jnp.zeros_like(tr.W1))


def hfb_transition(U_a: Array, V_a: Array, U_b: Array, V_b: Array) -> HFBTransition:
    r"""Exact signed paired HFB transition `(S_ab, W^{(1)}_{ab}, ...)` via ONE `pfaffian.pf_and_adjugate` call.

    Forms the $2N \times 2N$ skew-symmetric Robledo matrix

    $$
    \mathbb{M}_{ab} = \begin{pmatrix} U_b^\dagger V_b^* & -U_b^\dagger U_a \\ U_a^{\mathsf{T}} U_b^* & V_a^{\mathsf{T}} U_a \end{pmatrix},
    $$

    evaluates $(\operatorname{Pf}(\mathbb{M}_{ab}), G(\mathbb{M}_{ab}))$ in a single
    call to `pfaffian.pf_and_adjugate`, and returns exact signed
    $S_{ab} = s_N |\det U_a|^{-1/2} |\det U_b|^{-1/2} \operatorname{Pf}(\mathbb{M}_{ab})$
    with $s_N = (-1)^{N(N+1)/2}$, together with the exact division-free weighted
    Nambu contraction matrix $W^{(1)}_{ab} = \langle a | C C^\dagger | b \rangle$:

    $$
    W^{(1)}_{ab} = \frac{s_N}{|\det U_a|^{1/2} |\det U_b|^{1/2}}
    \begin{pmatrix}
      -U_a G_{21} U_b^\dagger & -U_a G_{22} U_a^{\mathsf{T}} \\
      -U_b^* G_{11} U_b^\dagger & \operatorname{Pf}(\mathbb{M}_{ab}) I_N - U_b^* G_{12} U_a^{\mathsf{T}}
    \end{pmatrix}.
    $$

    Never inverts $U_a$ or $U_b$, avoids complex square-root branch cuts, and
    remains finite and $C^\infty$-smooth even at exact zero overlap ($S_{ab} = 0$).
    Supports broadcastable leading batch axes `(...,)`.
    """
    dtype = jnp.result_type(U_a, V_a, U_b, V_b)
    n = U_a.shape[-1]
    batch = jnp.broadcast_shapes(U_a.shape[:-2], V_a.shape[:-2], U_b.shape[:-2], V_b.shape[:-2])
    Ua = jnp.broadcast_to(jnp.asarray(U_a, dtype=dtype), (*batch, n, n))
    Va = jnp.broadcast_to(jnp.asarray(V_a, dtype=dtype), (*batch, n, n))
    Ub = jnp.broadcast_to(jnp.asarray(U_b, dtype=dtype), (*batch, n, n))
    Vb = jnp.broadcast_to(jnp.asarray(V_b, dtype=dtype), (*batch, n, n))

    # Build Robledo 2N x 2N matrix and explicitly skew-symmetrize so tangents off
    # the Bogoliubov manifold stay consistent between pf_and_adjugate and _pf_adj_d1.
    top = jnp.concatenate((Ub.conj().mT @ Vb.conj(), -(Ub.conj().mT @ Ua)), axis=-1)
    bot = jnp.concatenate((Ua.mT @ Ub.conj(), Va.mT @ Ua), axis=-1)
    M_raw = jnp.concatenate((top, bot), axis=-2)
    M_ab = 0.5 * (M_raw - M_raw.mT)

    pf_val, G = pfaffian.pf_and_adjugate(M_ab)

    _, logabs_a = jnp.linalg.slogdet(Ua)
    _, logabs_b = jnp.linalg.slogdet(Ub)
    sign_N = -1.0 if ((n * (n + 1) // 2) % 2 == 1) else 1.0
    scale = (sign_N * jnp.exp(-0.5 * (logabs_a + logabs_b))).astype(dtype)
    S_ab = scale * pf_val

    G11 = G[..., :n, :n]
    G12 = G[..., :n, n:]
    G21 = G[..., n:, :n]
    G22 = G[..., n:, n:]
    eye = jnp.eye(n, dtype=dtype)

    W11 = -(Ua @ G21 @ Ub.conj().mT)
    W12 = -(Ua @ G22 @ Ua.mT)
    W21 = -(Ub.conj() @ G11 @ Ub.conj().mT)
    W22 = pf_val[..., None, None] * eye - (Ub.conj() @ G12 @ Ua.mT)
    W1_top = jnp.concatenate((W11, W12), axis=-1)
    W1_bot = jnp.concatenate((W21, W22), axis=-1)
    W1 = scale[..., None, None] * jnp.concatenate((W1_top, W1_bot), axis=-2)

    return HFBTransition(
        overlap=S_ab,
        W1=W1,
        M_ab=M_ab,
        pf_val=pf_val,
        adj_G=G,
        scale=scale,
        U_a=Ua,
        U_b=Ub,
    )


def hfb_1body(tr: HFBTransition, H_bdg: Array) -> Array:
    r"""Exact division-free BdG 1-body transition $\langle a | \frac{1}{2} C^\dagger H_{\mathrm{bdg}} C | b \rangle$.

    Uses CAR $\{C_p, C_q^\dagger\} = \delta_{pq}$ to obtain

    $$
    \langle a | \tfrac{1}{2} C^\dagger H_{\mathrm{bdg}} C | b \rangle
    = \tfrac{1}{2}\!\left(S_{ab} \operatorname{Tr}(H_{\mathrm{bdg}}) - \operatorname{Tr}(H_{\mathrm{bdg}} W^{(1)}_{ab})\right),
    $$

    exact and smooth even at exact orthogonality ($S_{ab} = 0$).
    """
    H = jnp.asarray(H_bdg)
    tr_H = jnp.linalg.trace(H)
    tr_HW = jnp.einsum("...pq,...qp->...", H, tr.W1)
    return 0.5 * (tr.overlap * tr_H - tr_HW)


def _hfb_2body_density_one(tr: HFBTransition, V: Array) -> Array:
    r"""Single unbatched paired HFB 2-body density-density transition element."""
    n = V.shape[-1]
    dtype = jnp.result_type(tr.overlap, V)
    if n < 2:
        return jnp.zeros((), dtype=dtype)

    V_arr = jnp.asarray(V, dtype=dtype)
    rdtype = tr.overlap.real.dtype
    # Combine an absolute threshold (guarding corank-2 and corank-4 zeros where both S and W1
    # are roundoff-scale) with a scale-invariant ratio guard (preventing cancellation in W1^2 / S).
    ratio_tol = 1.0e-3 if rdtype == jnp.float64 else 1.0e-2
    abs_tol = 1.0e-7 if rdtype == jnp.float64 else 1.0e-4
    abs_S = jnp.abs(tr.overlap)
    w1_scale = jnp.maximum(jnp.max(jnp.abs(tr.W1)), jnp.asarray(1.0e-30, dtype=rdtype))
    use_fast = lax.stop_gradient((abs_S > ratio_tol * w1_scale) & (abs_S > abs_tol))

    def _fast(args):
        tr_, V_ = args
        S = tr_.overlap
        safe_S = jnp.where(use_fast, S, jnp.ones_like(S))
        R = tr_.W1 / safe_S
        rho = R[n:, n:]
        kappa_d = R[n:, :n]
        kappa = R[:n, n:]
        n_diag = jnp.diagonal(rho)
        # <c_i^\dagger c_j^\dagger c_j c_i> / S = n_i n_j - rho_{ij} rho_{ji} + kappa_d_{ij} kappa_{ji}
        # and kappa_{ji} = -kappa_{ij} (skew).
        pair = jnp.outer(n_diag, n_diag) - rho * rho.T - kappa_d * kappa
        return 0.5 * S * jnp.sum(V_ * pair)

    def _singular(args):
        tr_, V_ = args
        M_ab = tr_.M_ab
        G = tr_.adj_G
        pf_val = tr_.pf_val
        U_a = tr_.U_a
        U_b = tr_.U_b
        t, L, s = lax.stop_gradient(pfaffian._skew_block_diag_one(M_ab))
        idx = jnp.arange(n)
        zeros_n = jnp.zeros(n, dtype=M_ab.dtype)

        def _make_delta(j):
            u_vec = jnp.concatenate((U_b[j, :].conj(), zeros_n))
            v_vec = jnp.concatenate((zeros_n, U_a[j, :]))
            return jnp.outer(u_vec, v_vec) - jnp.outer(v_vec, u_vec)

        Deltas = jax.vmap(_make_delta)(idx)
        _, dGs = jax.vmap(lambda dA: pfaffian._pf_adj_d1(M_ab, t, L, s, G, dA))(Deltas)
        dG12 = dGs[:, :n, n:]
        Pf4 = -jnp.einsum("ia,jab,ib->ij", U_b.conj(), dG12, U_a)
        g12_diag = jnp.einsum("ia,ab,ib->i", U_b.conj(), G[:n, n:], U_a)
        pair = (pf_val - g12_diag[:, None] - g12_diag[None, :] + Pf4) * (
            1.0 - jnp.eye(n, dtype=M_ab.dtype)
        )
        return 0.5 * tr_.scale * jnp.sum(V_ * pair)

    return lax.cond(use_fast, _fast, _singular, (tr, V_arr))


def hfb_2body_density(tr: HFBTransition, V: Array) -> Array:
    r"""Exact division-free paired HFB 2-body interaction $\langle a | \frac{1}{2}\sum_{ij} V_{ij} c_i^\dagger c_j^\dagger c_j c_i | b \rangle$.

    Includes direct, exchange, and anomalous pairing Wick contractions. Uses the
    $O(N^2)$ generalized Wick formula from $R_{ab} = W^{(1)}_{ab} / S_{ab}$ when
    well-conditioned, and falls back via `jax.lax.cond` to the exact division-free
    Jacobi 4-index Pfaffian minor formula (via `pfaffian._skew_block_diag_one` and
    `pfaffian._pf_adj_d1`) when near-singular, remaining exact and smoothly
    differentiable through rank-2 and rank-4 zero overlaps ($S_{ab} = 0$).
    """
    V_arr = jnp.asarray(V)
    batch = jnp.broadcast_shapes(tr.overlap.shape, V_arr.shape[:-2])
    if not batch:
        return _hfb_2body_density_one(tr, V_arr)
    ndims = HFBTransition(0, 2, 2, 0, 2, 0, 2, 2)
    tr_b = jax.tree.map(
        lambda x, nd: jnp.broadcast_to(x, (*batch, *x.shape[x.ndim - nd :])) if nd > 0 else jnp.broadcast_to(x, batch),
        tr,
        ndims,
    )
    V_b = jnp.broadcast_to(V_arr, (*batch, *V_arr.shape[-2:]))
    tr_flat = jax.tree.map(
        lambda x, nd: x.reshape((-1, *x.shape[len(batch) :])) if nd > 0 else x.reshape((-1,)),
        tr_b,
        ndims,
    )
    V_flat = V_b.reshape((-1, *V_b.shape[len(batch) :]))
    out = jax.vmap(_hfb_2body_density_one)(tr_flat, V_flat)
    return out.reshape(batch)


__all__ = [
    "BosonQuarticDiag",
    "HFBTransition",
    "SlaterTransition",
    "boson_transition_moments",
    "boson_transition_quadratic",
    "boson_transition_quartic_diag",
    "coherent_transition_moments",
    "hfb_1body",
    "hfb_2body_density",
    "hfb_from_thouless",
    "hfb_transition",
    "hfb_transition_covariance",
    "slater_1body",
    "slater_2body_density",
    "slater_2body_general",
    "slater_density_row",
    "slater_hubbard_interaction",
    "slater_spin_exchange",
    "slater_spin_exchange_row",
    "slater_transition",
]
