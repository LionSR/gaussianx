r"""Layer-0 bi-Gaussian transition engines for bosons, Slater determinants, and paired HFB states.

Strictly Layer-0 pure module (stdlib + JAX + sibling `gaussianx.gaussian.*` only),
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
  single-valued canonical Robledo ket on the Thouless chart ($\det U \neq 0$):
  $|U, V\rangle = \frac{\det(U)^*}{|\det U|^{1/2}} \exp\!\left(\tfrac{1}{2} c^\dagger (V U^{-1})^* c^\dagger\right) |0\rangle$,
  matching $|Z\rangle = \det(I + Z^\dagger Z)^{-1/4} \exp(\tfrac{1}{2} c^\dagger Z c^\dagger)|0\rangle$
  identically when $(U, V) = \mathrm{hfb\_from\_thouless}(Z)$ (since $U \succ 0$ has $\det U > 0$).
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
from jax import Array, lax
import jax.numpy as jnp
import numpy as np

from .._jit import kernel_callback
from ..geometry.tangent import safe_svd, symmetric_function
from . import overlap, pfaffian

# ---------------------------------------------------------------------------
# Internal utilities
# ---------------------------------------------------------------------------


def _real_dtype(*arrays) -> jnp.dtype:
    r"""Return the underlying real floating dtype matching `arrays` without unintended `x64` upcasting."""
    dt = jnp.result_type(*arrays, jnp.float32)
    return jnp.finfo(dt).dtype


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
    $\mathrm{Re}\, M = \tfrac{1}{2}(X_a^{-1} + X_b^{-1}) \succ 0$, so $M^{-1}$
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

    qa, pa = jnp.split(Delta_R_a, 2, axis=-1)
    qb, pb = jnp.split(Delta_R_b, 2, axis=-1)
    A, log_Xa = overlap._width(Gamma_b_a)
    B, log_Xb = overlap._width(Gamma_b_b)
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
    S_ab = jnp.exp(
        overlap._log_amplitude_from_widths(
            qa,
            pa,
            A,
            log_Xa,
            qb,
            pb,
            B,
            log_Xb,
            phase_a,
            phase_b,
            M=M,
            d=d,
            u=u,
            shift=shift,
        )
    )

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
      + \mathrm{tr}(h_{\mathrm{quad}} \Gamma_{ab})\right)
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


def boson_transition_1rdm(Delta_ab: Array, Gamma_ab: Array) -> Array:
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


def _boson_transition_quartic_with_1rdm(
    Delta_ab: Array,
    Gamma_ab: Array,
) -> tuple[Array, BosonQuarticDiag]:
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
    return N_mat, BosonQuarticDiag(n=n_vec, n_n_minus_1=n_n_minus_1, nn=nn)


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
    return _boson_transition_quartic_with_1rdm(Delta_ab, Gamma_ab)[1]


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


_SLATER_NDIMS = SlaterTransition(0, 2, 2, 2, 1, 0)


def _run_batched_tr(fn, tr, tr_ndims, *extra, extra_ndims: tuple[int, ...] = ()):
    """Broadcast and vmap single-element `fn(tr_one, *extra_one)` across arbitrary leading batch axes."""
    batch = jnp.broadcast_shapes(
        tr.overlap.shape, *(a.shape[: a.ndim - nd] for a, nd in zip(extra, extra_ndims))
    )
    if not batch:
        return fn(tr, *extra)
    tr_flat = jax.tree.map(
        lambda x, nd: jnp.broadcast_to(x, (*batch, *x.shape[x.ndim - nd :])).reshape(
            (-1, *x.shape[x.ndim - nd :])
        )
        if nd > 0
        else jnp.broadcast_to(x, batch).reshape((-1,)),
        tr,
        tr_ndims,
    )
    extra_flat = tuple(
        jnp.broadcast_to(a, (*batch, *a.shape[a.ndim - nd :])).reshape(
            (-1, *a.shape[a.ndim - nd :])
        )
        if nd > 0
        else jnp.broadcast_to(a, batch).reshape((-1,))
        for a, nd in zip(extra, extra_ndims)
    )
    out = jax.vmap(fn)(tr_flat, *extra_flat)
    return jax.tree.map(lambda y: y.reshape((*batch, *y.shape[1:])), out)


def _slater_transition_well_cond(tr: SlaterTransition) -> Array:
    r"""Stopped-gradient well-conditioning mask for `SlaterTransition` (supports arbitrary batch axes)."""
    n_occ = tr.U_a_bio.shape[-1]
    rdtype = tr.singular_vals.dtype
    cond_tol = 1.0e-3 if rdtype == jnp.float64 else 1.0e-2
    min_S = 1.0e-120 if rdtype == jnp.float64 else 1.0e-18
    s = tr.singular_vals
    norm_a = jnp.linalg.norm(tr.U_a_bio, axis=(-2, -1))
    norm_b = jnp.linalg.norm(tr.U_b_bio, axis=(-2, -1))
    m_scale = jnp.maximum(s[..., 0], norm_a * norm_b / n_occ)
    return lax.stop_gradient(
        (m_scale > 0.0) & (s[..., -1] > cond_tol * m_scale) & (jnp.abs(tr.overlap) > min_S)
    )


def _slater_transition_svd_one(U_a: Array, U_b: Array) -> SlaterTransition:
    r"""Single unbatched SVD Löwdin-biorthogonal Slater transition."""
    M = U_a.conj().T @ U_b
    return _slater_from_svd(U_a, U_b, *safe_svd(lax.stop_gradient(M)))


def _slater_from_svd(U_a, U_b, L, s_const, Rh):
    # Hoist SVD factors out of AD: L and R are constant unitaries at the primal point,
    # while M_hat = U_a_bio^\dagger U_b_bio preserves the exact tangent L^\dagger dM R.
    R = Rh.conj().T
    phase = lax.stop_gradient(jnp.linalg.det(L) * jnp.linalg.det(Rh)).astype(U_a.dtype)

    U_a_bio = U_a @ L
    U_b_bio = U_b @ R
    M_hat = U_a_bio.conj().T @ U_b_bio

    det_hat, adj_hat = pfaffian._det_and_adj_from_diag(M_hat, s_const)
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


def _ensure_slater_svd(tr: SlaterTransition) -> SlaterTransition:
    """Return `tr` unchanged if already biorthogonal SVD, else biorthogonalize `(U_a_bio, U_b_bio)`."""
    M = tr.U_a_bio.conj().T @ tr.U_b_bio
    tol = 1.0e-11 if tr.singular_vals.dtype == jnp.float64 else 1.0e-5
    is_bio = lax.stop_gradient(
        jnp.max(jnp.abs(M - jnp.diag(tr.singular_vals.astype(M.dtype)))) <= tol
    )
    return lax.cond(
        is_bio,
        lambda t: t,
        lambda t: _slater_transition_svd_one(t.U_a_bio, t.U_b_bio),
        tr,
    )


def _slater_transition_impl(
    U_a: Array, U_b: Array, *, max_cond: float | None = None
) -> SlaterTransition:
    if U_a.ndim < 2 or U_b.ndim < 2:
        raise ValueError("Slater orbital frames must have shape (..., N, N_occ)")
    if U_a.shape[-2:] != U_b.shape[-2:]:
        raise ValueError(
            f"Slater frames must share trailing (N, N_occ) shape, got {U_a.shape[-2:]} vs {U_b.shape[-2:]}"
        )
    dtype = jnp.result_type(U_a, U_b)
    rdtype = jnp.finfo(dtype).dtype
    n_modes, n_occ = U_a.shape[-2:]
    batch = jnp.broadcast_shapes(U_a.shape[:-2], U_b.shape[:-2])
    Ua_b = jnp.broadcast_to(jnp.asarray(U_a, dtype=dtype), (*batch, n_modes, n_occ))
    Ub_b = jnp.broadcast_to(jnp.asarray(U_b, dtype=dtype), (*batch, n_modes, n_occ))

    if n_occ == 0:
        one = jnp.ones(batch, dtype=dtype)
        return SlaterTransition(
            overlap=one,
            rho_weighted=jnp.zeros((*batch, n_modes, n_modes), dtype=dtype),
            U_a_bio=Ua_b,
            U_b_bio=Ub_b,
            singular_vals=jnp.zeros((*batch, 0), dtype=rdtype),
            phase=one,
        )

    M = Ua_b.conj().mT @ Ub_b
    S0, Minv0 = lax.stop_gradient(pfaffian._fermix_det(M, return_inv=True))
    min_S = 1.0e-120 if rdtype == jnp.float64 else 1.0e-18
    cond_lim = (1.0e3 if rdtype == jnp.float64 else 1.0e2) if max_cond is None else max_cond
    frame_scale = (
        jnp.linalg.norm(Ua_b, axis=(-2, -1)) * jnp.linalg.norm(Ub_b, axis=(-2, -1)) / n_occ
    )
    well_cond = lax.stop_gradient(
        pfaffian._is_well_cond(
            M, S0, Minv0, max_cond=cond_lim, min_val=min_S, min_scale=frame_scale
        )
    )
    all_ok = jnp.all(well_cond)

    def _fast_fermix_lu(args):
        ua, ub, m, s0, mi0 = args
        s0_s = jnp.where(all_ok, s0, jnp.zeros_like(s0))
        mi0_s = jnp.where(all_ok, mi0, jnp.zeros_like(mi0))
        S_ab, M_inv = pfaffian._det_inv_from_precomp(m, s0_s, mi0_s)
        W1 = S_ab[..., None, None] * ((ub @ M_inv) @ ua.conj().mT)
        s_scale = jnp.maximum(jnp.ones(batch, dtype=rdtype), lax.stop_gradient(frame_scale))
        return SlaterTransition(
            overlap=S_ab,
            rho_weighted=W1,
            U_a_bio=ua,
            U_b_bio=ub,
            singular_vals=jnp.broadcast_to(s_scale[..., None], (*batch, n_occ)),
            phase=jnp.ones(batch, dtype=dtype),
        )

    def _singular_svd(args):
        factors = safe_svd(lax.stop_gradient(args[2]))
        return pfaffian._run_batched(
            _slater_from_svd, args[0], args[1], *factors, ndim_base=(2, 2, 2, 1, 2)
        )

    return lax.cond(all_ok, _fast_fermix_lu, _singular_svd, (Ua_b, Ub_b, M, S0, Minv0))


@jax.jit
def slater_transition(U_a: Array, U_b: Array) -> SlaterTransition:
    r"""Compute division-free Slater transition data for orthonormal frames `U_a, U_b` of shape `(..., N, N_occ)`.

    Well-conditioned batches route via chunk-hoisted `jax.lax.cond` through a
    single `fermix.det(..., return_inv=True)` pass with recursive Jacobi AD
    (avoiding SVD on GPU). Near-singular or rank-deficient batches fall
    back to the Löwdin biorthogonal SVD $U_a^\dagger U_b = L \mathrm{diag}(s) R^\dagger$
    with hoisted diagonal-perturbation `custom_jvp` rules, giving NaN-free
    derivatives everywhere including degenerate singular values ($a = b$) and
    exact rank-1/rank-2 zero overlaps ($S_{ab} = 0$).
    """
    return _slater_transition_impl(U_a, U_b)


def slater_1body(tr: SlaterTransition, h: Array) -> Array:
    r"""Exact division-free 1-body Slater transition $\langle a | \sum_{ij} h_{ij} c_i^\dagger c_j | b \rangle = \mathrm{Tr}(h W^{(1)})$.

    Exact and smoothly differentiable even at rank-1 zero overlap ($S_{ab} = 0$).
    """
    return jnp.einsum("...ij,...ji->...", jnp.asarray(h), tr.rho_weighted)


def _slater_wick_interpolated(tr: SlaterTransition, wick) -> Array:
    r"""Evaluate a linear combination of minors at a singular overlap.

    Shift the $p$ small singular values by the same real $z$. The even
    part of the unnormalized expectation is a polynomial in $z^2$ of
    degree at most $\lfloor p/2\rfloor$. Use $k=\lfloor p/2\rfloor+1$
    Chebyshev nodes on $[0.04,0.36]$. This keeps every singular value of
    the shifted matrix at least $0.1$. The physical point corresponds to
    $x=-5/4$ under $z^2=0.20+0.16x$.
    """
    t = _ensure_slater_svd(tr)
    a, b = t.U_a_bio, t.U_b_bio
    s = t.singular_vals
    small = s < .1
    k = jnp.count_nonzero(small) // 2 + 1
    # T_k(-5/4) = (-1)^k (2^k + 2^{-k})/2. Absorb 2^k into the
    # determinant. Each shifted small singular value has modulus <= .7.
    scale = jnp.where(jnp.arange(s.size) < k, 2, 1).astype(s.dtype)
    m = a.conj().T @ b

    def at(z):
        delta = z * small
        d = (s + delta).astype(m.dtype)
        # The shifted matrix is diagonal at the primal point. Its
        # variations need not be diagonal, even at exact orthogonality.
        det, inv = pfaffian._det_inv_from_precomp(
            m + jnp.diag(delta), jnp.prod(d * scale), jnp.diag(1 / d))
        return det * wick((b @ inv) @ a.conj().T)

    def term(j):
        theta = jnp.pi * (j + .5) / k
        x = jnp.cos(theta)
        z = jnp.sqrt(.20 + .16 * x).astype(s.dtype)
        sign = jnp.where((k + j) % 2, 1., -1.)
        w = sign * (1 + .25**k) * jnp.sin(theta) / (2 * k * (1.25 + x))
        return w.astype(s.dtype) * (at(z) + at(-z)) * .5

    def add(j, value):
        return lax.cond(j < k, lambda: value + term(j), lambda: value)

    return t.phase * lax.fori_loop(1, s.size//2 + 1, add, term(0))


def slater_wick(tr: SlaterTransition, wick) -> Array:
    r"""Unnormalized Slater matrix elements of a general Wick polynomial.

    `wick(rho)` acts on a **single** transition density with entries
    $\rho_{ji}=\langle a|c_i^\dagger c_j|b\rangle/\langle a|b\rangle$.
    It must return an array of linear combinations of minors of $\rho$,
    including constants. For example, on distinct modes $i,j$, use
    $\rho_{ii}\rho_{jj}-\rho_{ij}\rho_{ji}$ for $n_i n_j$.
    Neither Hermiticity nor idempotence can be assumed in this function.
    Sum and normalize transition elements before forming nonlinear
    quantities such as connected correlations.

    For regular overlaps this gives $\langle a|b\rangle$ times the Wick
    polynomial. For small or zero overlaps use the polynomial extension.
    Indeed, for $G=a^\dagger b$ and index sets $I,J$ of equal length,

    $$
    \det G \det (bG^{-1}a^\dagger)_{I,J}
    = \det\begin{pmatrix}G & a^\dagger_{:,J}\\-b_{I,:} & 0\end{pmatrix}.
    $$

    Shifting $G$ along a matrix of rank $p$ gives a polynomial of degree
    at most $p$, irrespective of the degree of the Wick polynomial.
    Interpolation requires at most $p+2$ nonsingular evaluations. The
    returned array has the batch axes of `tr` followed by those of `wick`.

    Reuse the same function for repeated evaluations. To vary numerical
    coefficients without recompiling, pass a callable PyTree such as
    `jax.tree_util.Partial` with the coefficients as array leaves.
    """
    compile_call, wick = kernel_callback(wick)
    return (_compiled_slater_wick if compile_call else _slater_wick)(tr, wick)


def _slater_wick(tr: SlaterTransition, wick) -> Array:
    n = tr.U_a_bio.shape[-1]
    batch = tr.overlap.shape

    def one(t):
        if not n:
            return t.overlap * wick(t.rho_weighted)
        threshold = 1.e-100 if t.singular_vals.dtype == jnp.float64 else 1.e-14
        weight = jnp.abs(t.overlap)
        regular = lax.stop_gradient((weight > threshold) &
                                    (jnp.max(jnp.abs(t.rho_weighted)) < 4 * weight))

        def direct(t):
            divisor = jnp.where(regular, t.overlap, 1)
            return t.overlap * wick(t.rho_weighted / divisor)

        return lax.cond(regular, direct, lambda t: _slater_wick_interpolated(t, wick), t)

    if not batch:
        return one(tr)
    count = int(np.prod(batch))
    flat = jax.tree.map(lambda a: a.reshape((count, *a.shape[len(batch):])), tr)
    result = lax.map(one, flat)
    return result.reshape((*batch, *result.shape[1:]))


_compiled_slater_wick = jax.jit(_slater_wick)


def _apply_V(V: Array, Y: Array) -> Array:
    r"""$V Y$ over the leading mode axis of `Y`.

    `V` is a symmetric `(N, N)` matrix, or a vector `u` of length $N / 2$ standing for the on-site
    coupling of the two spin halves, $V_{i, i + N/2} = V_{i + N/2, i} = u_i$ (Hubbard), applied in $O(N)$.
    """
    if V.ndim == 2:
        return jnp.tensordot(V, Y, axes=1)
    n = V.shape[0]
    u = jnp.concatenate([V, V]).reshape((2 * n,) + (1,) * (Y.ndim - 1))
    return u * jnp.concatenate([Y[n:], Y[:n]])


def _slater_density_primal_w2(Ua: Array, Ub: Array, V_sym: Array, w2: Array) -> Array:
    r"""Evaluate $\frac{1}{2} \sum_{p \neq q} w^{(2)}_{pq} (D_p^{\mathsf{T}} V D_q - X_{pq}^{\mathsf{T}} V X_{qp})$."""
    Ua_c = Ua.conj()
    D = Ua_c * Ub  # (N, K)
    C_D = D.T @ _apply_V(V_sym, D)  # (K, K)
    X = Ua_c[:, :, None] * Ub[:, None, :]  # (N, K, K): X[i, p, q] = Ua^*[i, p] Ub[i, q]
    VX = _apply_V(V_sym, X)
    C_X = jnp.einsum("ipq,iqp->pq", X, VX)
    return 0.5 * jnp.sum(w2 * (C_D - C_X))


@jax.custom_jvp
def _slater_2body_density_singular(
    M_hat: Array, Ua: Array, Ub: Array, V_sym: Array, s_const: Array, phase: Array
) -> Array:
    r"""Exact division-free Slater density-density 2-body contraction at diagonal primal $\hat{M} = \mathrm{diag}(s)$.

    `V_sym` is either form of `V` in `_apply_V`.
    """
    _, c2, _, _, _ = pfaffian._excl_prods_1_2(s_const.astype(M_hat.dtype))
    w2 = phase * c2
    return _slater_density_primal_w2(Ua, Ub, V_sym, w2)


@_slater_2body_density_singular.defjvp
def _slater_2body_density_singular_jvp(primals, tangents):
    M_hat, Ua, Ub, V_sym, s_const, phase = primals
    F, dUa, dUb, dV, _, _ = tangents
    s = s_const.astype(M_hat.dtype)
    _, c2, c3 = pfaffian.excl_prods_1_2_3(s)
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
    Vs_D = _apply_V(V_sym, D)  # (N, K)
    C_D = D.T @ Vs_D  # (K, K)
    X = Ua_c[:, :, None] * Ub[:, None, :]  # (N, K, K)
    Vs_X = _apply_V(V_sym, X)  # (N, K, K)
    C_X = jnp.einsum("ipq,iqp->pq", X, Vs_X)

    term12 = 0.5 * jnp.einsum("pqr,pq,r->", w3, C_D - C_X, jnp.diagonal(F))
    # G_{pr, qq} = sum_i X[i, p, r] * Vs_D[i, q]
    T34 = jnp.einsum("ipr,iq->pqr", X, Vs_D)
    term34 = -jnp.einsum("pqr,pqr,rp->", w3, T34, F)
    # G_{pq, qr} = sum_i X[i, p, q] * Vs_X[i, q, r]
    T56 = jnp.einsum("ipq,iqr->pqr", X, Vs_X)
    term56 = jnp.einsum("pqr,pqr,rp->", w3, T56, F)
    return val, d_orb_V + term12 + term34 + term56


def _slater_2body_density_fast(tr: SlaterTransition, V_sym: Array, mask: Array) -> Array:
    dtype = jnp.result_type(tr.overlap, V_sym)
    S = tr.overlap.astype(dtype)
    safe_S = jnp.where(mask, S, jnp.ones_like(S))
    R = tr.rho_weighted.astype(dtype) / safe_S[..., None, None]
    r_diag = jnp.diagonal(R, axis1=-2, axis2=-1)
    dir_term = jnp.einsum("...i,...ij,...j->...", r_diag, V_sym, r_diag)
    exc_term = jnp.einsum("...ij,...ij,...ji->...", V_sym, R, R)
    return 0.5 * S * (dir_term - exc_term)


def _slater_2body_density_one(tr: SlaterTransition, V_sym: Array) -> Array:
    r"""Single unbatched Slater density-density 2-body transition element."""
    well_cond = _slater_transition_well_cond(tr)

    def _singular(args):
        tr_, V_ = args
        M_hat = tr_.U_a_bio.conj().T @ tr_.U_b_bio
        return _slater_2body_density_singular(
            M_hat, tr_.U_a_bio, tr_.U_b_bio, V_, tr_.singular_vals, tr_.phase
        )

    return lax.cond(
        well_cond,
        lambda args: _slater_2body_density_fast(args[0], args[1], well_cond),
        _singular,
        (tr, V_sym),
    )


def _slater_2body_density_fast_sub(
    tr: SlaterTransition, V_sub: Array, mask: Array, idx: Array
) -> Array:
    dtype = jnp.result_type(tr.overlap, V_sub)
    S = tr.overlap.astype(dtype)
    safe_S = jnp.where(mask, S, jnp.ones_like(S))
    R_sub = tr.rho_weighted.astype(dtype)[..., idx, :][..., :, idx] / safe_S[..., None, None]
    r_diag = jnp.diagonal(R_sub, axis1=-2, axis2=-1)
    dir_term = jnp.einsum("...i,...ij,...j->...", r_diag, V_sub, r_diag)
    exc_term = jnp.einsum("...ij,...ij,...ji->...", V_sub, R_sub, R_sub)
    return 0.5 * S * (dir_term - exc_term)


def _slater_2body_density_one_sub(
    tr: SlaterTransition, V_sub: Array, idx: Array
) -> Array:
    well_cond = _slater_transition_well_cond(tr)

    def _singular(args):
        tr_, V_ = args
        M_hat = tr_.U_a_bio.conj().T @ tr_.U_b_bio
        return _slater_2body_density_singular(
            M_hat,
            tr_.U_a_bio[idx, :],
            tr_.U_b_bio[idx, :],
            V_,
            tr_.singular_vals,
            tr_.phase,
        )

    return lax.cond(
        well_cond,
        lambda args: _slater_2body_density_fast_sub(args[0], args[1], well_cond, idx),
        _singular,
        (tr, V_sub),
    )


def _slater_2body_density_on_support(
    tr: SlaterTransition, V_sub: Array, active_modes: Array
) -> Array:
    r"""Exact division-free Slater 2-body density contraction restricted to `active_modes` with pre-sliced `V_sub`."""
    n_occ = tr.U_a_bio.shape[-1]
    V_arr = jnp.asarray(V_sub)
    idx = jnp.asarray(active_modes, dtype=jnp.int32)
    dtype = jnp.result_type(tr.overlap, V_arr)
    batch = jnp.broadcast_shapes(tr.overlap.shape, V_arr.shape[:-2])
    if n_occ < 2 or idx.shape[0] == 0:
        return jnp.zeros(batch, dtype=dtype)
    V_c = V_arr.astype(dtype)
    V_sym = 0.5 * (V_c + V_c.mT)
    all_wc = jnp.all(_slater_transition_well_cond(tr))
    return lax.cond(
        all_wc,
        lambda args: _slater_2body_density_fast_sub(args[0], args[1], all_wc, idx),
        lambda args: _run_batched_tr(
            lambda t, v: _slater_2body_density_one_sub(t, v, idx),
            args[0],
            _SLATER_NDIMS,
            args[1],
            extra_ndims=(2,),
        ),
        (tr, V_sym),
    )


@jax.jit
def slater_2body_density(
    tr: SlaterTransition, V: Array, *, active_modes: Array | None = None
) -> Array:
    r"""Exact division-free Slater density-density interaction $\langle a | \frac{1}{2}\sum_{ij} V_{ij} c_i^\dagger c_j^\dagger c_j c_i | b \rangle$.

    Uses the batched $O(N^2)$ transition-1RDM Wick formula via batch-hoisted
    `jax.lax.cond` when well-conditioned and switches to exact division-free
    leave-two-out cofactors when near-singular, remaining exact and smoothly
    differentiable through rank-0, rank-1, and rank-2 zero overlaps ($S_{ab} = 0$).
    When `active_modes` is provided, slices the spatial sums to those modes while
    preserving the exact full-space overlap matrix $\hat{M} = U_a^\dagger U_b$.
    """
    if active_modes is not None:
        idx = jnp.asarray(active_modes, dtype=jnp.int32)
        V_arr = jnp.asarray(V)
        V_sub = V_arr[..., idx, :][..., :, idx]
        return _slater_2body_density_on_support(tr, V_sub, idx)
    n_occ = tr.U_a_bio.shape[-1]
    V_arr = jnp.asarray(V)
    dtype = jnp.result_type(tr.overlap, V_arr)
    batch = jnp.broadcast_shapes(tr.overlap.shape, V_arr.shape[:-2])
    if n_occ < 2:
        return jnp.zeros(batch, dtype=dtype)
    V_c = V_arr.astype(dtype)
    V_sym = 0.5 * (V_c + V_c.mT)
    all_wc = jnp.all(_slater_transition_well_cond(tr))
    return lax.cond(
        all_wc,
        lambda args: _slater_2body_density_fast(args[0], args[1], all_wc),
        lambda args: _run_batched_tr(_slater_2body_density_one, args[0], _SLATER_NDIMS, args[1], extra_ndims=(2,)),
        (tr, V_sym),
    )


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
    r"""Exact division-free general two-body Slater contraction at diagonal primal $\hat{M} = \mathrm{diag}(s)$."""
    _, c2, _, _, _ = pfaffian._excl_prods_1_2(s_const.astype(M_hat.dtype))
    w2 = phase * c2
    return _slater_general_primal_w2(Ua, Ub, V_ijkl, w2)


@_slater_2body_general_singular.defjvp
def _slater_2body_general_singular_jvp(primals, tangents):
    M_hat, Ua, Ub, V_ijkl, s_const, phase = primals
    F, dUa, dUb, dV, _, _ = tangents
    s = s_const.astype(M_hat.dtype)
    _, c2, c3 = pfaffian.excl_prods_1_2_3(s)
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


def _slater_2body_general_fast(tr: SlaterTransition, V_arr: Array, mask: Array) -> Array:
    dtype = jnp.result_type(tr.overlap, V_arr)
    S = tr.overlap.astype(dtype)
    safe_S = jnp.where(mask, S, jnp.ones_like(S))
    R = tr.rho_weighted.astype(dtype) / safe_S[..., None, None]
    tmp_dir = jnp.einsum("...ijkl,...ki->...jl", V_arr, R)
    direct = jnp.einsum("...jl,...lj->...", tmp_dir, R)
    tmp_exc = jnp.einsum("...ijkl,...li->...jk", V_arr, R)
    exch = jnp.einsum("...jk,...kj->...", tmp_exc, R)
    return 0.5 * S * (direct - exch)


def _slater_2body_general_one(tr: SlaterTransition, V_arr: Array) -> Array:
    r"""Single unbatched general two-body Slater transition element."""
    well_cond = _slater_transition_well_cond(tr)

    def _singular(args):
        tr_, V_ = args
        M_hat = tr_.U_a_bio.conj().T @ tr_.U_b_bio
        return _slater_2body_general_singular(
            M_hat, tr_.U_a_bio, tr_.U_b_bio, V_, tr_.singular_vals, tr_.phase
        )

    return lax.cond(
        well_cond,
        lambda args: _slater_2body_general_fast(args[0], args[1], well_cond),
        _singular,
        (tr, V_arr),
    )


@jax.jit
def slater_2body_general(tr: SlaterTransition, V_ijkl: Array) -> Array:
    r"""Exact division-free general 2-body Slater transition $\frac{1}{2}\sum_{ijkl} V_{ijkl} \langle a | c_i^\dagger c_j^\dagger c_l c_k | b \rangle$.

    Division-free and smoothly differentiable through rank-0, rank-1, and rank-2
    zero overlaps ($S_{ab} = 0$).
    """
    n_occ = tr.U_a_bio.shape[-1]
    V_arr = jnp.asarray(V_ijkl)
    dtype = jnp.result_type(tr.overlap, V_arr)
    batch = jnp.broadcast_shapes(tr.overlap.shape, V_arr.shape[:-4])
    if n_occ < 2:
        return jnp.zeros(batch, dtype=dtype)
    V_c = V_arr.astype(dtype)
    all_wc = jnp.all(_slater_transition_well_cond(tr))
    return lax.cond(
        all_wc,
        lambda args: _slater_2body_general_fast(args[0], args[1], all_wc),
        lambda args: _run_batched_tr(_slater_2body_general_one, args[0], _SLATER_NDIMS, args[1], extra_ndims=(4,)),
        (tr, V_c),
    )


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


def _frame_well_cond(M: Array, S0: Array, Minv0: Array, Ua: Array, Ub: Array) -> Array:
    r"""Stopped-gradient guard: $\det$ above underflow and condition number of $U_a^\dagger U_b$ below $10^5$."""
    min_S = 1.0e-120 if M.real.dtype == jnp.float64 else 1.0e-18
    scale = jnp.linalg.norm(Ua, axis=(-2, -1)) * jnp.linalg.norm(Ub, axis=(-2, -1)) / max(Ua.shape[-1], 1)
    return lax.stop_gradient(pfaffian._is_well_cond(M, S0, Minv0, min_val=min_S, min_scale=scale))


def _wick_quadratic_one(U_a: Array, U_b: Array, f):
    r"""Division-free $S_{ab} f(G)$ of one pair in its biorthogonal SVD frame (no derivative rule)."""
    tr = _slater_transition_svd_one(U_a, U_b)
    A, B, ph = tr.U_a_bio, tr.U_b_bio, tr.phase
    W1 = tr.rho_weighted
    f0 = f(jnp.zeros_like(W1))
    lin = jax.tree.map(lambda p, m: 0.5 * (p - m), f(W1), f(-W1))
    # S q(G) = phase sum_{k != l} c2_kl B(g_k, g_l) with g_k = B_k A_k^dag; c2 = sum_r lam_r v_r v_r^T.
    _, c2, _, _, _ = pfaffian._excl_prods_1_2(tr.singular_vals)
    lam, V = jnp.linalg.eigh(c2)

    def _quad(v):
        G_r = (B * v.astype(B.dtype)) @ A.conj().T
        return jax.tree.map(lambda p, m, c: 0.5 * (p + m) - c, f(G_r), f(-G_r), f0)

    quad = jax.tree.map(lambda q: ph * jnp.tensordot(lam.astype(q.dtype), q, axes=1), jax.vmap(_quad, in_axes=1)(V))
    return tr.overlap, jax.tree.map(lambda c, l, q: tr.overlap * c + l + q, f0, lin, quad)


def slater_quadratic_transition(U_a: Array, U_b: Array, f) -> tuple[Array, object]:
    r"""Overlap and division-free $S_{ab} f(G_{ab})$ for a Wick polynomial `f` of the transition density.

    $G_{ab} = U_b (U_a^\dagger U_b)^{-1} U_a^\dagger$ ($G_{pq} = \langle c_q^\dagger c_p \rangle$ normalized) and
    `f(G)` maps one `(N, N)` density to a PyTree of arrays; it must be a polynomial of degree at most two
    whose quadratic part is a Wick contraction of a normal-ordered two-body operator, so that
    $S_{ab} f(G_{ab}) = \langle a | \hat{O} | b \rangle$ stays finite as $S_{ab} \to 0$. A batch whose overlap
    matrices all have condition number below $10^5$ evaluates `f` once per pair; otherwise each pair is
    expanded in its biorthogonal frame with leave-two-out products, at $N_{\mathrm{occ}} + 3$ evaluations
    of `f`. The singular branch has no derivative rule. As in `slater_wick`,
    pass numerical coefficients as leaves of a callable PyTree to vary them
    without recompiling the contraction.
    """
    compile_call, f = kernel_callback(f)
    apply = _compiled_quadratic_transition if compile_call else _quadratic_transition
    return apply(U_a, U_b, f)


def _quadratic_transition(U_a: Array, U_b: Array, f) -> tuple[Array, object]:
    dtype = jnp.result_type(U_a, U_b)
    n, n_occ = U_a.shape[-2:]
    batch = jnp.broadcast_shapes(U_a.shape[:-2], U_b.shape[:-2])
    if n_occ == 0:
        f0 = f(jnp.zeros((n, n), dtype=dtype))
        return jnp.ones(batch, dtype=dtype), jax.tree.map(
            lambda v: jnp.broadcast_to(jnp.asarray(v), (*batch, *jnp.asarray(v).shape)), f0
        )
    Ua = jnp.broadcast_to(jnp.asarray(U_a, dtype=dtype), (*batch, n, n_occ)).reshape((-1, n, n_occ))
    Ub = jnp.broadcast_to(jnp.asarray(U_b, dtype=dtype), (*batch, n, n_occ)).reshape((-1, n, n_occ))
    M = Ua.conj().mT @ Ub
    S0, Minv0 = pfaffian._fermix_det(M, return_inv=True)
    all_ok = jnp.all(_frame_well_cond(M, S0, Minv0, Ua, Ub))

    def _fast(args):
        ua, ub, s0, mi0 = args
        s0 = jnp.where(all_ok, s0, jnp.zeros_like(s0))
        G = (ub @ jnp.where(all_ok, mi0, jnp.zeros_like(mi0))) @ ua.conj().mT
        vals = jax.vmap(f)(G)
        return s0, jax.tree.map(lambda v: s0.reshape((-1,) + (1,) * (v.ndim - 1)) * v, vals)

    def _singular(args):
        return jax.vmap(lambda a, b: _wick_quadratic_one(a, b, f))(args[0], args[1])

    S, out = lax.cond(all_ok, _fast, _singular, (Ua, Ub, S0, Minv0))
    return S.reshape(batch), jax.tree.map(lambda v: v.reshape((*batch, *v.shape[1:])), out)


_compiled_quadratic_transition = jax.jit(_quadratic_transition)


def _spinor_hubbard_fast(Ua: Array, Ub: Array, M: Array, S0: Array, Minv0: Array, h: Array, U: Array):
    r"""Batched $(S_{ab}, \langle a | H | b \rangle)$ from a precomputed inverse, without forming $2N \times 2N$ densities."""
    S, Minv = pfaffian._det_inv_from_precomp(M, S0, Minv0)
    n = h.shape[-1]
    # Tr(h G_ss) = tr(M^{-1} U_a,s^dag h U_b,s), with h applied to the side with fewer frames.
    if math.prod(Ua.shape[:-2]) <= math.prod(Ub.shape[:-2]):
        hd = h.conj().mT
        hUa = jnp.concatenate((hd @ Ua[..., :n, :], hd @ Ua[..., n:, :]), axis=-2)
        T = hUa.conj().mT @ Ub
    else:
        T = Ua.conj().mT @ jnp.concatenate((h @ Ub[..., :n, :], h @ Ub[..., n:, :]), axis=-2)
    e_t = jnp.sum(Minv.mT * T, axis=(-2, -1))
    Y = Ub @ Minv  # G = Y U_a^dag, with G[p, q] = <c_q^dag c_p> / S
    Ua_c = Ua.conj()
    Yd, Yu, Ad, Au = Y[..., :n, :], Y[..., n:, :], Ua_c[..., :n, :], Ua_c[..., n:, :]
    n_d, n_u = jnp.sum(Yd * Ad, axis=-1), jnp.sum(Yu * Au, axis=-1)
    g_du, g_ud = jnp.sum(Yd * Au, axis=-1), jnp.sum(Yu * Ad, axis=-1)
    e_u = jnp.sum(U * (n_d * n_u - g_du * g_ud), axis=-1)
    return S, S * (e_t + e_u)


def _spinor_hubbard_one(Ua: Array, Ub: Array, h2: Array, U: Array) -> tuple[Array, Array]:
    r"""Single division-free $(S_{ab}, \langle a | H | b \rangle)$ through the Löwdin-biorthogonal SVD."""
    tr = _slater_transition_svd_one(Ua, Ub)
    A, B = tr.U_a_bio, tr.U_b_bio
    e_u = _slater_2body_density_singular(A.conj().T @ B, A, B, U, tr.singular_vals, tr.phase)
    return tr.overlap, slater_1body(tr, h2) + e_u


@jax.jit
def slater_spinor_hubbard(U_a: Array, U_b: Array, h: Array, U: Array | float) -> tuple[Array, Array]:
    r"""Overlap and Hubbard matrix element $(S_{ab}, \langle a | H | b \rangle)$ of spinor Slater frames `(..., 2N, N_occ)`.

    $H = \sum_{\sigma} \sum_{ij} h_{ij} c_{i\sigma}^\dagger c_{j\sigma} + \sum_i U_i n_{i\downarrow} n_{i\uparrow}$
    with `h` of shape `(N, N)` and the spin-orbitals ordered $(\downarrow, \uparrow)$. The frames may mix the
    two spins (generalized Hartree–Fock). Pairs whose overlap matrix $U_a^\dagger U_b$ has condition number
    below $10^5$ use one inverse and only the site-diagonal transition densities, in
    $O(N^2 N_{\mathrm{occ}} + N N_{\mathrm{occ}}^2 + N_{\mathrm{occ}}^3)$. The other pairs, in up to 64 groups,
    go through the division-free biorthogonal SVD, exact and differentiable at $S_{ab} = 0$, at
    $O(N N_{\mathrm{occ}}^3)$ each.
    """
    dtype = jnp.result_type(U_a, U_b, h, U)
    n2, n_occ = U_a.shape[-2:]
    n = n2 // 2
    if n2 != 2 * h.shape[-1]:
        raise ValueError(f"Spinor frames have {n2} modes, expected 2 * {h.shape[-1]}.")
    batch = jnp.broadcast_shapes(U_a.shape[:-2], U_b.shape[:-2])
    size = math.prod(batch)
    if size == 0:
        return jnp.zeros(batch, dtype=dtype), jnp.zeros(batch, dtype=dtype)
    if n_occ == 0:
        return jnp.ones(batch, dtype=dtype), jnp.zeros(batch, dtype=dtype)
    Ua = jnp.asarray(U_a, dtype=dtype)
    Ub = jnp.asarray(U_b, dtype=dtype)
    h = jnp.asarray(h, dtype=dtype)
    U_vec = jnp.broadcast_to(jnp.asarray(U, dtype=dtype), (n,))

    # Frames stay unbroadcast so that per-frame work is done once per frame.
    M = Ua.conj().mT @ Ub
    S0, Minv0 = lax.stop_gradient(pfaffian._fermix_det(M, return_inv=True))
    ok = jnp.broadcast_to(_frame_well_cond(M, S0, Minv0, Ua, Ub), batch)
    # Singular pairs enter the fast contraction with a zero inverse, hence exactly zero, and are then added.
    S0 = jnp.where(ok, S0, 0.0)
    Minv0 = jnp.where(ok[..., None, None], Minv0, 0.0)
    S, E = _spinor_hubbard_fast(Ua, Ub, M, S0, Minv0, h, U_vec)

    def _add_singular(SE):
        # Singular pairs first, in at most 64 groups; `size` marks an empty slot. Each group is a batch
        # of its own, gathered beforehand so that reverse mode accumulates no full-batch cotangent per group.
        group = -(-size // min(64, size))
        n_groups = -(-size // group)
        idx = jnp.nonzero(~ok.reshape(-1), size=n_groups * group, fill_value=size)[0]
        pair = jnp.unravel_index(jnp.minimum(idx, size - 1), batch)
        h2 = jnp.zeros((n2, n2), dtype=dtype).at[:n, :n].set(h).at[n:, n:].set(h)

        def _take(x):  # frames of the listed pairs, gathered without broadcasting `x` to the batch
            x = x.reshape((1,) * (len(batch) + 2 - x.ndim) + x.shape)
            sel = tuple(i if d > 1 else jnp.zeros_like(i) for d, i in zip(x.shape[:-2], pair))
            return x[sel].reshape((n_groups, group, n2, n_occ))

        def _group(args):
            g_idx, a, b = args
            return lax.cond(
                g_idx[0] < size,
                lambda ab: jax.vmap(lambda x, y: _spinor_hubbard_one(x, y, h2, U_vec))(*ab),
                lambda ab: (jnp.zeros(group, dtype), jnp.zeros(group, dtype)),
                (a, b),
            )

        s_g, e_g = lax.map(jax.checkpoint(_group), (idx.reshape((n_groups, group)), _take(Ua), _take(Ub)))
        return tuple(
            x.reshape(-1).at[idx].add(y.reshape(-1), mode="drop").reshape(batch) for x, y in zip(SE, (s_g, e_g))
        )

    return lax.cond(jnp.all(ok), lambda SE: SE, _add_singular, (S, E))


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
    r"""Exact division-free $2N$-mode spin flip-flop contraction at diagonal primal $\hat{M} = \mathrm{diag}(s)$."""
    _, c2, _, _, _ = pfaffian._excl_prods_1_2(s_const.astype(M_hat.dtype))
    w2 = phase * c2
    return _slater_spin_exchange_ff_primal_w2(Ua, Ub, J_sym, w2)


@_slater_spin_exchange_ff_singular.defjvp
def _slater_spin_exchange_ff_singular_jvp(primals, tangents):
    M_hat, Ua, Ub, J_sym, s_const, phase = primals
    F, dUa, dUb, dJ, _, _ = tangents
    s = s_const.astype(M_hat.dtype)
    _, c2, c3 = pfaffian.excl_prods_1_2_3(s)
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


def _slater_spin_exchange_ff_fast(tr: SlaterTransition, J_sym: Array, mask: Array) -> Array:
    n_sites = J_sym.shape[-1]
    dtype = jnp.result_type(tr.overlap, J_sym)
    S = tr.overlap.astype(dtype)
    safe_S = jnp.where(mask, S, jnp.ones_like(S))
    R = tr.rho_weighted.astype(dtype) / safe_S[..., None, None]
    R_dd = R[..., :n_sites, :n_sites]
    R_du = R[..., :n_sites, n_sites:]
    R_ud = R[..., n_sites:, :n_sites]
    R_uu = R[..., n_sites:, n_sites:]
    d_du = jnp.diagonal(R_du, axis1=-2, axis2=-1)
    d_ud = jnp.diagonal(R_ud, axis1=-2, axis2=-1)
    return -0.5 * S * (
        jnp.sum(J_sym * (R_dd * R_uu.mT), axis=(-2, -1))
        - jnp.einsum("...i,...ij,...j->...", d_du, J_sym, d_ud)
    )


def _slater_spin_exchange_ff_one(tr: SlaterTransition, J_sym: Array) -> Array:
    dtype = jnp.result_type(tr.overlap, J_sym)
    well_cond = _slater_transition_well_cond(tr)

    def _sing_ff(args):
        tr_, Js = args
        Ua = tr_.U_a_bio.astype(dtype)
        Ub = tr_.U_b_bio.astype(dtype)
        M_hat = Ua.conj().T @ Ub
        return _slater_spin_exchange_ff_singular(
            M_hat, Ua, Ub, Js, tr_.singular_vals, tr_.phase.astype(dtype)
        )

    return lax.cond(
        well_cond,
        lambda args: _slater_spin_exchange_ff_fast(args[0], args[1], well_cond),
        _sing_ff,
        (tr, J_sym),
    )


def _slater_spin_exchange_ff_fast_sub(
    tr: SlaterTransition, J_sub: Array, mask: Array, idx2: Array
) -> Array:
    m = J_sub.shape[-1]
    dtype = jnp.result_type(tr.overlap, J_sub)
    S = tr.overlap.astype(dtype)
    safe_S = jnp.where(mask, S, jnp.ones_like(S))
    R = tr.rho_weighted.astype(dtype)[..., idx2, :][..., :, idx2] / safe_S[..., None, None]
    R_dd = R[..., :m, :m]
    R_du = R[..., :m, m:]
    R_ud = R[..., m:, :m]
    R_uu = R[..., m:, m:]
    d_du = jnp.diagonal(R_du, axis1=-2, axis2=-1)
    d_ud = jnp.diagonal(R_ud, axis1=-2, axis2=-1)
    return -0.5 * S * (
        jnp.sum(J_sub * (R_dd * R_uu.mT), axis=(-2, -1))
        - jnp.einsum("...i,...ij,...j->...", d_du, J_sub, d_ud)
    )


def _slater_spin_exchange_ff_one_sub(
    tr: SlaterTransition, J_sub: Array, idx2: Array
) -> Array:
    dtype = jnp.result_type(tr.overlap, J_sub)
    well_cond = _slater_transition_well_cond(tr)

    def _sing_ff(args):
        tr_, Js = args
        Ua_full = tr_.U_a_bio.astype(dtype)
        Ub_full = tr_.U_b_bio.astype(dtype)
        M_hat = Ua_full.conj().T @ Ub_full
        return _slater_spin_exchange_ff_singular(
            M_hat,
            Ua_full[idx2, :],
            Ub_full[idx2, :],
            Js,
            tr_.singular_vals,
            tr_.phase.astype(dtype),
        )

    return lax.cond(
        well_cond,
        lambda args: _slater_spin_exchange_ff_fast_sub(args[0], args[1], well_cond, idx2),
        _sing_ff,
        (tr, J_sub),
    )


@jax.jit
def slater_spin_exchange(
    tr: SlaterTransition, J: Array, *, active_sites: Array | None = None
) -> Array:
    r"""Exact $O(N^2)$-memory division-free spin-exchange $\langle a | \frac{1}{2}\sum_{ij} J_{ij} \mathbf{S}_i \cdot \mathbf{S}_j | b \rangle$ for $2N$-mode `SlaterTransition`.

    Uses blocked gaussianx spin ordering $(\downarrow_0,\dots,\downarrow_{N-1},\uparrow_0,\dots,\uparrow_{N-1})$,
    switching via batch-hoisted `jax.lax.cond` from the $O(N^2)$ transition-1RDM path
    to exact division-free Löwdin cofactors without allocating an $O(N^4)$ tensor.
    When `active_sites` is provided (sparse impurity/bond support of size $m \ll N$),
    restricts all spatial contractions to those $m$ sites in $O(m^2)$ / $O(m K^2)$.
    """
    n_modes, n_occ = tr.U_a_bio.shape[-2:]
    J_arr = jnp.asarray(J)
    n_sites = J_arr.shape[-1]
    if n_modes != 2 * n_sites:
        raise ValueError(
            f"fermion_spin_exchange expects 2*N={2 * n_sites} spin-orbitals, got {n_modes}."
        )
    dtype = jnp.result_type(tr.overlap, J_arr)
    J_c = J_arr.astype(dtype)
    J_sym = 0.5 * (J_c + J_c.mT)

    if active_sites is not None:
        idx = jnp.asarray(active_sites, dtype=jnp.int32)
        m = idx.shape[0]
        if m == 0:
            return jnp.zeros(tr.overlap.shape, dtype=dtype)
        idx2 = jnp.concatenate([idx, idx + n_sites])
        J_sub = J_sym[..., idx, :][..., :, idx]
        j_diag = jnp.diagonal(J_sub, axis1=-2, axis2=-1)
        n_sub = jnp.diagonal(tr.rho_weighted, axis1=-2, axis2=-1).astype(dtype)[..., idx2]
        val_diag = 0.25 * jnp.sum(j_diag * (n_sub[..., :m] + n_sub[..., m:]), axis=-1)
        V_zz_sub = 0.25 * jnp.concatenate(
            (
                jnp.concatenate((J_sub, -J_sub), axis=-1),
                jnp.concatenate((-J_sub, J_sub), axis=-1),
            ),
            axis=-2,
        )
        val_zz = _slater_2body_density_on_support(tr, V_zz_sub, idx2).astype(dtype) + 0.5 * jnp.sum(
            jnp.diagonal(V_zz_sub, axis1=-2, axis2=-1) * n_sub, axis=-1
        )
        if n_occ < 2:
            return val_zz + val_diag
        all_wc = jnp.all(_slater_transition_well_cond(tr))
        val_ff = lax.cond(
            all_wc,
            lambda args: _slater_spin_exchange_ff_fast_sub(args[0], args[1], all_wc, idx2),
            lambda args: _run_batched_tr(
                lambda t, js: _slater_spin_exchange_ff_one_sub(t, js, idx2),
                args[0],
                _SLATER_NDIMS,
                args[1],
                extra_ndims=(2,),
            ),
            (tr, J_sub),
        )
        return val_zz + val_diag + val_ff

    j_diag = jnp.diagonal(J_sym, axis1=-2, axis2=-1)
    n_all = jnp.diagonal(tr.rho_weighted, axis1=-2, axis2=-1).astype(dtype)
    val_diag = 0.25 * jnp.sum(j_diag * (n_all[..., :n_sites] + n_all[..., n_sites:]), axis=-1)

    V_zz = 0.25 * jnp.concatenate(
        (
            jnp.concatenate((J_sym, -J_sym), axis=-1),
            jnp.concatenate((-J_sym, J_sym), axis=-1),
        ),
        axis=-2,
    )
    val_zz = slater_2body_density(tr, V_zz).astype(dtype) + 0.5 * jnp.sum(
        jnp.diagonal(V_zz, axis1=-2, axis2=-1) * n_all, axis=-1
    )
    if n_occ < 2:
        return val_zz + val_diag

    all_wc = jnp.all(_slater_transition_well_cond(tr))
    val_ff = lax.cond(
        all_wc,
        lambda args: _slater_spin_exchange_ff_fast(args[0], args[1], all_wc),
        lambda args: _run_batched_tr(_slater_spin_exchange_ff_one, args[0], _SLATER_NDIMS, args[1], extra_ndims=(2,)),
        (tr, J_sym),
    )
    return val_zz + val_diag + val_ff


def _slater_density_row_fast(tr: SlaterTransition, s_idx: int, mask: Array) -> Array:
    S = tr.overlap
    safe_S = jnp.where(mask, S, jnp.ones_like(S))
    R = tr.rho_weighted / safe_S[..., None, None]
    r_diag = jnp.diagonal(R, axis1=-2, axis2=-1)
    v2 = S[..., None] * (
        r_diag[..., s_idx, None] * r_diag - R[..., s_idx, :] * R[..., :, s_idx]
    )
    return v2.at[..., s_idx].add(tr.rho_weighted[..., s_idx, s_idx])


def _slater_density_row_one(tr: SlaterTransition, s_idx: int) -> Array:
    dtype = tr.overlap.dtype
    well_cond = _slater_transition_well_cond(tr)

    def _singular(tr_):
        Ua_c = tr_.U_a_bio.conj()
        Ub = tr_.U_b_bio
        _, c2, _, _, _ = pfaffian._excl_prods_1_2(tr_.singular_vals.astype(dtype))
        w2 = tr_.phase * c2
        D = Ua_c * Ub
        dir_r = D @ (w2 @ D[s_idx])
        Ws = w2 * (Ua_c[s_idx, :, None] * Ub[s_idx, None, :])
        exc_r = jnp.sum(Ub * (Ua_c @ Ws.T), axis=-1)
        return (dir_r - exc_r).at[s_idx].add(tr_.rho_weighted[s_idx, s_idx])

    return lax.cond(
        well_cond,
        lambda tr_: _slater_density_row_fast(tr_, s_idx, well_cond),
        _singular,
        tr,
    )


@jax.jit
def slater_density_row(tr: SlaterTransition, site: int | Array) -> Array:
    r"""Exact division-free vector $\langle a | n_{\mathrm{site}} n_r | b \rangle$ for all $r = 0, \dots, N-1$ in one pass."""
    n_modes, n_occ = tr.U_a_bio.shape[-2:]
    batch = tr.overlap.shape
    dtype = tr.overlap.dtype
    s_idx = site
    if n_occ == 0:
        return jnp.zeros((*batch, n_modes), dtype=dtype)
    if n_occ == 1:
        return jnp.zeros((*batch, n_modes), dtype=dtype).at[..., s_idx].set(
            tr.rho_weighted[..., s_idx, s_idx]
        )

    all_wc = jnp.all(_slater_transition_well_cond(tr))
    return lax.cond(
        all_wc,
        lambda tr_: _slater_density_row_fast(tr_, s_idx, all_wc),
        lambda tr_: _run_batched_tr(lambda t: _slater_density_row_one(t, s_idx), tr_, _SLATER_NDIMS),
        tr,
    )


def _slater_spin_exchange_row_ff_fast(tr: SlaterTransition, s_idx: int, mask: Array) -> Array:
    n_sites = tr.U_a_bio.shape[-2] // 2
    S = tr.overlap
    safe_S = jnp.where(mask, S, jnp.ones_like(S))
    R = tr.rho_weighted / safe_S[..., None, None]
    R_dd = R[..., :n_sites, :n_sites]
    R_du = R[..., :n_sites, n_sites:]
    R_ud = R[..., n_sites:, :n_sites]
    R_uu = R[..., n_sites:, n_sites:]
    d_du = jnp.diagonal(R_du, axis1=-2, axis2=-1)
    d_ud = jnp.diagonal(R_ud, axis1=-2, axis2=-1)
    t1 = R_uu[..., :, s_idx] * R_dd[..., s_idx, :] - d_du[..., s_idx, None] * d_ud
    t2 = R_uu[..., s_idx, :] * R_dd[..., :, s_idx] - d_du * d_ud[..., s_idx, None]
    return -0.5 * S[..., None] * (t1 + t2)


def _slater_spin_exchange_row_ff_one(tr: SlaterTransition, s_idx: int) -> Array:
    n_sites = tr.U_a_bio.shape[-2] // 2
    dtype = tr.overlap.dtype
    well_cond = _slater_transition_well_cond(tr)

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

    return lax.cond(
        well_cond,
        lambda tr_: _slater_spin_exchange_row_ff_fast(tr_, s_idx, well_cond),
        _sing_ff,
        tr,
    )


@jax.jit
def slater_spin_exchange_row(tr: SlaterTransition, source_site: int | Array) -> Array:
    r"""Exact division-free vector $\langle a | \mathbf{S}_{\mathrm{source}} \cdot \mathbf{S}_r | b \rangle$ for $r = 0, \dots, N-1$ on $2N$-mode `SlaterTransition`."""
    n_modes, n_occ = tr.U_a_bio.shape[-2:]
    if n_modes % 2 != 0:
        raise ValueError(f"Expected even number of spin-orbitals 2*N, got {n_modes}.")
    n_sites = n_modes // 2
    batch = tr.overlap.shape
    s_idx = source_site
    dtype = tr.overlap.dtype
    W1 = tr.rho_weighted

    row_dn = slater_density_row(tr, s_idx)
    row_up = slater_density_row(tr, n_sites + s_idx)
    zz = 0.25 * (
        row_dn[..., :n_sites]
        + row_up[..., n_sites:]
        - row_dn[..., n_sites:]
        - row_up[..., :n_sites]
    )
    diag_term = jnp.zeros((*batch, n_sites), dtype=dtype).at[..., s_idx].set(
        0.5 * (W1[..., s_idx, s_idx] + W1[..., n_sites + s_idx, n_sites + s_idx])
    )
    if n_occ < 2:
        return zz + diag_term

    all_wc = jnp.all(_slater_transition_well_cond(tr))
    ff = lax.cond(
        all_wc,
        lambda tr_: _slater_spin_exchange_row_ff_fast(tr_, s_idx, all_wc),
        lambda tr_: _run_batched_tr(
            lambda t: _slater_spin_exchange_row_ff_one(t, s_idx), tr_, _SLATER_NDIMS
        ),
        tr,
    )
    return zz + diag_term + ff


def _slater_wick_quadratic(tr: SlaterTransition, quadratic) -> Array:
    r"""Contract a normal-ordered two-body observable in a single SVD transition.

    Write $W_i=b_i a_i^\dagger$ in the biorthogonal basis, with singular
    values $s_i$ in descending order. For invertible overlap the result
    divided by the orientation phase is
    $\prod_i s_i\, Q(\sum_i W_i/s_i)$, where $Q$ is homogeneous quadratic
    and vanishes on matrices of rank one. Separate the last two summands
    $X,Y$ and scale the rest by the third smallest singular value $\sigma$.
    By polarization only four evaluations of $Q$ are needed. All ratios
    lie in $[0,1]$. At nullity greater than two every cofactor vanishes.
    """
    s = tr.singular_vals
    a, b = tr.U_a_bio.conj(), tr.U_b_bio
    x = b[:, -2, None] * a[None, :, -2]
    y = b[:, -1, None] * a[None, :, -1]
    xy = quadratic(x+y)
    if s.size == 2:
        return tr.phase * xy
    scale = s[-3]
    safe = jnp.where(scale > 0, scale, 1)
    ratios = scale / jnp.where(s[:-2] > 0, s[:-2], 1)
    rest = (b[:, :-2] * ratios) @ a[:, :-2].T
    q = quadratic(rest)
    # P = product(s[:-3]). The (X,Y) term carries P times scale,
    # (rest,X) carries P times the last singular value, and so on.
    value = (scale * xy + s[-1] * (quadratic(rest+x) - q)
             + s[-2] * (quadratic(rest+y) - q) + s[-1] * (s[-2]/safe) * q)
    return tr.phase * jnp.prod(s[:-3]) * value


def _spin_exchange_singular_matrix(tr: SlaterTransition) -> Array:
    n = tr.U_a_bio.shape[-2] // 2

    def quadratic(rho):
        # Use the same Wick contractions as in the one-row formula,
        # separating off the one-body contact term.
        t = tr._replace(overlap=jnp.ones_like(tr.overlap), rho_weighted=rho)

        def row(i):
            down = _slater_density_row_fast(t, i, True).at[i].add(-rho[i, i])
            up = _slater_density_row_fast(t, n+i, True).at[n+i].add(-rho[n+i, n+i])
            zz = .25 * (down[:n] + up[n:] - up[:n] - down[n:])
            return zz + _slater_spin_exchange_row_ff_fast(t, i, True)
        return jax.vmap(row)(jnp.arange(n))

    diag = jnp.diagonal(tr.rho_weighted)
    return _slater_wick_quadratic(tr, quadratic) + .75 * jnp.diag(diag[:n] + diag[n:])


@jax.jit
def slater_spin_exchange_matrix(tr: SlaterTransition) -> Array:
    r"""All $\langle a|\mathbf S_i\cdot\mathbf S_j|b\rangle$ on the spinful site basis.

    The trailing axes index physical sites. This computes *unnormalized*
    transitions, including the on-site spin squared. Well-conditioned
    overlaps allow the whole batch at once. For singular overlaps a
    quadratic Wick polynomial after separating the last two singular
    vectors takes cubic work and quadratic memory per transition.
    """
    return _slater_spin_exchange_matrix(tr)


@jax.custom_jvp
def _slater_spin_exchange_matrix(tr: SlaterTransition) -> Array:
    modes, particles = tr.U_a_bio.shape[-2:]
    sites = jnp.arange(modes // 2)

    def rows(t):
        return jax.vmap(lambda i: slater_spin_exchange_row(t, i), out_axes=-2)(sites)

    def one(t):
        return lax.cond(_slater_transition_well_cond(t), rows, _spin_exchange_singular_matrix, t)

    def single_transitions(t):
        shape = t.overlap.shape
        flat = jax.tree.map(lambda x: x.reshape((-1, *x.shape[len(shape):])), t)
        return lax.map(one, flat).reshape((*shape, modes // 2, modes // 2))

    if particles < 2:
        return rows(tr)
    if not tr.overlap.ndim:
        return one(tr)
    return lax.cond(
        jnp.all(_slater_transition_well_cond(tr)), rows, single_transitions, tr,
    )


@_slater_spin_exchange_matrix.defjvp
def _spin_exchange_matrix_jvp(primals, tangents):
    r"""Differentiate the scalar contraction first, then extract its coefficients in $J$."""
    (tr,) = primals
    n = tr.U_a_bio.shape[-2] // 2
    J = jnp.zeros((*tr.overlap.shape, n, n), dtype=tr.overlap.dtype)

    def variation(couplings):
        # Map individual scalar contractions even for a single matrix.
        # This lets the tangent and its transpose use the same branch
        # of the singular cofactor rule at every batch index.
        def batch(t):
            size, axes = t.overlap.size, t.overlap.ndim
            flat = jax.tree.map(lambda x: x.reshape((size, *x.shape[axes:])), t)
            return jax.vmap(slater_spin_exchange)(flat, couplings.reshape((size, n, n)))

        _, derivative = jax.jvp(batch, primals, tangents)
        return 2 * derivative.sum().real

    return _slater_spin_exchange_matrix(tr), jax.grad(variation)(J)


# ---------------------------------------------------------------------------
# Part 3: General Paired Fermionic HFB / Bogoliubov Pfaffian Engine
# ---------------------------------------------------------------------------


def _inv_sqrt_hermitian(H: Array) -> Array:
    r"""Hermitian positive-definite $H^{-1/2}$ via degeneracy-safe Daleckii–Krein `symmetric_function`."""
    return symmetric_function(jax.lax.rsqrt, H)[1]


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
    $|U, V\rangle = |Z\rangle$ with no phase ambiguity. Uses a degeneracy-safe
    `custom_jvp` for $H^{-1/2}$ so `jax.grad` is exact and NaN-free even though
    $Z^{\mathsf{T}} Z^*$ always has Youla-degenerate eigenvalue pairs. Squaring $Z$ costs a
    relative accuracy $\epsilon \max|Z|^2$: for nearly filled orbitals ($|Z| \gtrsim 10^5$) pass
    $(U, V)$ directly instead.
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

    The kets are in the canonical Robledo gauge on the Thouless chart ($\det U \neq 0$):

    $$
    |U, V\rangle = \frac{\det(U)^*}{|\det U|^{1/2}}
    \exp\!\left(\tfrac{1}{2} c^\dagger (V U^{-1})^* c^\dagger\right) |0\rangle,
    $$

    which transforms by $\det(C)^*$ under $(U, V) \mapsto (U C, V C)$ (matching
    $\prod_k \beta_k |0\rangle$) and reduces identically to
    $\det(I + Z^\dagger Z)^{-1/4} \exp(\tfrac{1}{2} c^\dagger Z c^\dagger) |0\rangle$
    for `hfb_from_thouless(Z)`.

    With $C = (c, c^\dagger)$, every transition element follows from the skew matrix
    $M$, its adjugate $G = \mathrm{Pf}(M) M^{-1}$, the couplings $K$ and the ordered
    contraction $E$: $\langle a | b \rangle = s\,\mathrm{Pf}(M)$ and
    $\langle a | C_p C_q | b \rangle = s\,(\mathrm{Pf}(M) E - K^{\mathsf{T}} G K)_{pq}$.
    All entries are bounded by one.
    """

    overlap: Array  # (...,) exact signed complex S_ab = <a | b>
    W1: Array  # (..., 2*N, 2*N) exact division-free <a | C C^\dagger | b>
    M_ab: Array  # (..., 2*N, 2*N) skew Pfaffian matrix M, rows ordered (b, a)
    pf_val: Array  # (...,) Pf(M_ab)
    adj_G: Array  # (..., 2*N, 2*N) Pfaffian adjugate G(M_ab) = Pf(M_ab) M_ab^{-1}
    scale: Array  # (...,) phase s = (-1)^{N(N+1)/2} det(Q_a) det(Q_b)^*
    K_ab: Array  # (..., 2*N, 2*N) couplings of the rows of M_ab to (c, c^\dagger)
    E_ab: Array  # (..., 2*N, 2*N) ordered contraction of C_p C_q, with <c^\dagger_i c_i> = 1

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


def _hfb_polar_gauge(U: Array, V: Array) -> tuple[Array, Array, Array]:
    r"""Return `(det Q, P^{1/2}, V Q^\dagger)` for the polar decomposition $U = P Q$.

    $V Q^\dagger$ is skew. Where $U$ has singular values $u \ll 1$ the rotation $Q$ is known only
    to $\epsilon / u$, so the skew part is taken and its norm restored from
    $\hat V \hat V^\dagger = 1 - u^2$; what remains uncertain is the phase of the ket, which is
    the same in every overlap that contains it. Pairs with $u \lesssim \epsilon$ have no defined
    phase and get a fixed one. Odd-parity kets lie outside the Thouless chart and give NaN.
    """
    n = U.shape[-1]
    D, u, Ch = jnp.linalg.svd(U)
    X = D.mT @ V @ Ch.conj().mT
    X = 0.5 * (X - X.mT)
    # Singular values below one come in equal pairs, counted from the smallest: `partner` maps each
    # to the other one of its pair, and J is +1 or -1 on the pairs (the standard skew matrix).
    order = np.arange(n)
    partner = np.maximum(n - 1 - ((n - 1 - order) ^ 1), 0)
    empty = jnp.minimum(u, u[..., partner]) < 32.0 * jnp.finfo(u.dtype).eps
    J = (partner[:, None] == order) * np.sign(order - order[:, None])
    X = jnp.where(empty[..., :, None] | empty[..., None, :], empty[..., :, None] * J, X)
    target = jnp.eye(n, dtype=X.dtype) * (1.0 - u * u)[..., None, :]
    for _ in range(3):  # Newton-Schulz steps toward X X^dagger = 1 - u^2; the error squares each time
        defect = target - X @ X.conj().mT
        X = X + 0.25 * (defect @ X + X @ defect.mT)
    # An unpaired singular value (odd parity) leaves a defect of order one.
    defect = jnp.max(jnp.abs(target - X @ X.conj().mT), axis=(-2, -1))
    det_q = jnp.linalg.det(D) * jnp.linalg.det(Ch)
    det_q = jnp.where(defect < 0.1, det_q / jnp.abs(det_q), jnp.nan)
    root_p = (D * jnp.sqrt(u)[..., None, :]) @ D.conj().mT
    return det_q, root_p, D.conj() @ X @ D.conj().mT


@jax.custom_jvp
def _hfb_contractions(
    U_a: Array, V_a: Array, U_b: Array, V_b: Array
) -> tuple[Array, Array, Array, Array]:
    r"""Return `(scale, M, K, E)` of `HFBTransition` for Bogoliubov-unitary inputs.

    Derivatives use that a tangent vector of the manifold inserts a quasiparticle pair operator
    $\tfrac12 C^{\mathsf{T}} A C$ next to the ket or bra. Normal ordering it changes `(M, K, E)` by
    terms of order $A$. Differentiating $P^{1/2}$ and $V Q^\dagger$ instead would cancel terms of
    order $1/u$. Only the phase of a complex ket, fixed relative to the vacuum, varies that fast.
    """
    n = U_a.shape[-1]
    q_a, root_a, Vh_a = _hfb_polar_gauge(U_a, V_a)
    q_b, root_b, Vh_b = _hfb_polar_gauge(U_b, V_b)
    sign_N = -1.0 if ((n * (n + 1) // 2) % 2 == 1) else 1.0
    off = root_b @ root_a
    zero = jnp.zeros_like(off)
    eye = jnp.broadcast_to(jnp.eye(n, dtype=off.dtype), off.shape)
    M = jnp.block([[Vh_b.conj(), -off], [off.mT, -Vh_a]])
    K = jnp.block([[zero, root_b], [root_a.mT, zero]])
    E = jnp.block([[zero, zero], [eye, zero]])
    return sign_N * q_a * q_b.conj(), M, K, E


def _hfb_pair_insertion(U: Array, V: Array, dU: Array, dV: Array) -> tuple[Array, Array]:
    r"""Write the tangent of a ket as $(\tfrac12 C^{\mathsf{T}} A C + i\omega) |U, V\rangle$ and return `(A, omega)`."""
    X = U.conj().mT @ dU + V.conj().mT @ dV
    Y = V.mT @ dU + U.mT @ dV  # dU = U X + V^* Y, dV = V X + U^* Y
    perp = jnp.concatenate((V.conj(), U.conj()), axis=-2)
    A = (perp @ Y @ perp.mT).conj()
    A = 0.5 * (A - A.mT)
    if not jnp.iscomplexobj(U):
        return A, jnp.zeros(U.shape[:-2], dtype=U.dtype)
    inv = lax.stop_gradient(jnp.linalg.inv(U))
    inv = jnp.where(jnp.all(jnp.isfinite(inv), axis=(-2, -1), keepdims=True), inv, 0.0)
    # Same value, but with the derivative of U^{-1}, so that second derivatives are right.
    _, inv = pfaffian._det_inv_from_precomp(U, jnp.ones(U.shape[:-2], dtype=U.dtype), inv)
    g = jnp.einsum("...ij,...jk,...ki->...", inv, V.conj(), Y)
    return A, -jnp.linalg.trace(X).imag - 0.5 * g.imag


@_hfb_contractions.defjvp
def _hfb_contractions_jvp(primals, tangents):
    U_a, V_a, U_b, V_b = primals
    dU_a, dV_a, dU_b, dV_b = tangents
    scale, M, K, E = _hfb_contractions(U_a, V_a, U_b, V_b)
    A_a, w_a = _hfb_pair_insertion(U_a, V_a, dU_a, dV_a)
    A_b, w_b = _hfb_pair_insertion(U_b, V_b, dU_b, dV_b)
    n = U_a.shape[-1]
    A_a = -jnp.roll(A_a.conj(), (n, n), axis=(-2, -1))  # (C^T A C)^dagger = -C^T tau A^* tau C
    dlog = 0.5 * jnp.sum((A_a + A_b) * E, axis=(-2, -1))
    if jnp.iscomplexobj(U_a):
        dlog = dlog + 1j * (w_b - w_a)
    dM = K @ (A_a + A_b) @ K.mT
    dK = K @ (A_a @ E - A_b @ E.mT)
    dE = -(E @ A_b @ E.mT) - E.mT @ A_a @ E
    return (scale, M, K, E), (scale * dlog, dM, dK, dE)


def _hfb_orthonormalize(U: Array, V: Array) -> tuple[Array, Array]:
    r"""One Newton–Schulz step $W \mapsto W (3 - W^\dagger W) / 2$ toward the Bogoliubov manifold.

    It leaves Bogoliubov-unitary inputs unchanged and projects derivatives onto the tangent space.
    """
    G = U.conj().mT @ U + V.conj().mT @ V
    H = V.mT @ U + U.mT @ V
    return (
        1.5 * U - 0.5 * (U @ G + V.conj() @ H),
        1.5 * V - 0.5 * (V @ G + U.conj() @ H),
    )


def hfb_transition(U_a: Array, V_a: Array, U_b: Array, V_b: Array) -> HFBTransition:
    r"""Exact signed paired HFB transition `(S_ab, W^{(1)}_{ab}, ...)` via a single `pfaffian.pf_and_adjugate` call.

    Robledo's Pfaffian carries the prefactor $|\det U_a|^{-1/2} |\det U_b|^{-1/2}$, which amplifies
    roundoff when a ket is nearly orthogonal to the vacuum (some singular value $u \to 0$, an almost
    filled orbital). As in Carlsson and Rotureau
    ([Phys. Rev. Lett. **126**, 172501 (2021)](https://arxiv.org/abs/2010.08459)), the prefactor is
    absorbed into the matrix. With the polar decomposition $U = P Q$ and the skew matrix
    $\hat V = V Q^\dagger$,

    $$
    S_{ab} = (-1)^{N(N+1)/2} \det(Q_a) \det(Q_b)^*\, \mathrm{Pf}
    \begin{pmatrix} \hat V_b^* & -P_b^{1/2} P_a^{1/2} \\ (P_b^{1/2} P_a^{1/2})^{\mathsf{T}} & -\hat V_a \end{pmatrix},
    $$

    and $W^{(1)}_{ab} = \langle a | C C^\dagger | b \rangle$ follows from the adjugate of the same
    matrix (see `HFBTransition`). Values and derivatives are accurate at any $u$ and smooth through
    $S_{ab} = 0$. Only the phase of a ket is uncertain, by $\epsilon / u$, because it is defined
    relative to the vacuum; it cancels in expectation values.

    Inputs are Bogoliubov-unitary, with derivatives projected onto the tangent space. Supports
    broadcastable leading batch axes `(...,)`.
    """
    dtype = jnp.result_type(U_a, V_a, U_b, V_b)
    n = U_a.shape[-1]
    batch = jnp.broadcast_shapes(U_a.shape[:-2], V_a.shape[:-2], U_b.shape[:-2], V_b.shape[:-2])
    Ua, Va, Ub, Vb = (
        jnp.broadcast_to(jnp.asarray(x, dtype=dtype), (*batch, n, n)) for x in (U_a, V_a, U_b, V_b)
    )
    scale, M_ab, K, E = _hfb_contractions(
        *_hfb_orthonormalize(Ua, Va), *_hfb_orthonormalize(Ub, Vb)
    )
    pf_val, G = pfaffian.pf_and_adjugate(M_ab)
    CC = pf_val[..., None, None] * E - K.mT @ G @ K
    return HFBTransition(
        overlap=scale * pf_val,
        W1=scale[..., None, None] * jnp.roll(CC, n, axis=-1),
        M_ab=M_ab,
        pf_val=pf_val,
        adj_G=G,
        scale=scale,
        K_ab=K,
        E_ab=E,
    )


def hfb_1body(tr: HFBTransition, H_bdg: Array) -> Array:
    r"""Exact division-free BdG 1-body transition $\langle a | \frac{1}{2} C^\dagger H_{\mathrm{bdg}} C | b \rangle$.

    Uses CAR $\{C_p, C_q^\dagger\} = \delta_{pq}$ to obtain

    $$
    \langle a | \tfrac{1}{2} C^\dagger H_{\mathrm{bdg}} C | b \rangle
    = \tfrac{1}{2}\!\left(S_{ab} \mathrm{Tr}(H_{\mathrm{bdg}}) - \mathrm{Tr}(H_{\mathrm{bdg}} W^{(1)}_{ab})\right),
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
        M_ab, G, pf_val, K, E = tr_.M_ab, tr_.adj_G, tr_.pf_val, tr_.K_ab, tr_.E_ab
        t, L, s = lax.stop_gradient(pfaffian._skew_block_diag_one(M_ab))
        K_c, K_d = K[:, :n], K[:, n:]

        def _pair_direction(k_d, k_c):
            dA = jnp.outer(k_d, k_c) - jnp.outer(k_c, k_d)
            dG = pfaffian._pf_adj_d1(M_ab, t, L, s, G, dA)[1]
            return -jnp.sum(K_d * (dG @ K_c), axis=0)

        # <n_i n_j> for i != j: Wick sums over the contractions E and F = -K^T G K.
        F4 = jax.vmap(_pair_direction, in_axes=1, out_axes=1)(K_d, K_c)
        F = -(K.mT @ G @ K)
        E_dc, F_dc = jnp.diagonal(E[n:, :n]), jnp.diagonal(F[n:, :n])
        EE = jnp.outer(E_dc, E_dc) - E[n:, n:] * E[:n, :n] + E[n:, :n] * E[:n, n:]
        EF = jnp.outer(E_dc, F_dc) + jnp.outer(F_dc, E_dc)
        EF = EF - E[n:, n:] * F[:n, :n] - F[n:, n:] * E[:n, :n]
        EF = EF + E[n:, :n] * F[:n, n:] + F[n:, :n] * E[:n, n:]
        pair = (pf_val * EE + EF + F4) * (1.0 - jnp.eye(n, dtype=M_ab.dtype))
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
    return _run_batched_tr(
        _hfb_2body_density_one,
        tr,
        HFBTransition(0, 2, 2, 0, 2, 0, 2, 2),
        jnp.asarray(V),
        extra_ndims=(2,),
    )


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
    "slater_spin_exchange_matrix",
    "slater_wick",
    "slater_transition",
]
