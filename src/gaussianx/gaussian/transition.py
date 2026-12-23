r"""Layer-0 bi-Gaussian transition engines for bosons, Slater determinants, and paired HFB states.

All functions take leading batch axes and work in `float64`/`complex128` (`x64`) and
`float32`/`complex64`. Fermionic matrix elements and their derivatives of every order hold
at any overlap, including exact orthogonality ($S_{ab} = 0$).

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
from typing import Any, NamedTuple

import jax
from jax import Array, lax
import jax.numpy as jnp
import numpy as np

from .._jit import kernel_callback
from ..geometry.tangent import symmetric_function
from . import overlap, pfaffian
from ._batch import run_batched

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
    $A = X_a^{-1} - i K_a$ and $B = X_b^{-1} - i K_b$ from `overlap.complex_width`,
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
    A, log_Xa = overlap.complex_width(Gamma_b_a)
    B, log_Xb = overlap.complex_width(Gamma_b_b)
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
        overlap.log_amplitude_from_widths(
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


def _boson_ladder_moments(Delta_ab: Array, Gamma_ab: Array) -> tuple[Array, Array, Array, tuple[Array, ...]]:
    r"""Return $\beta$, $\bar\beta$, the 1-RDM $\langle b_i^\dagger b_j \rangle_{ab}$ and the $xx, xp, px, pp$ blocks of $\Gamma_{ab}$."""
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
    return beta, beta_bar, beta_bar[..., :, None] * beta[..., None, :] + g_bdb, (gxx, gxp, gpx, gpp)


def boson_transition_1rdm(Delta_ab: Array, Gamma_ab: Array) -> Array:
    r"""Complex bosonic transition 1-RDM $N_{ij} = \langle a | b_i^\dagger b_j | b \rangle / S_{ab}$."""
    return _boson_ladder_moments(Delta_ab, Gamma_ab)[2]


def boson_transition_quartic_with_1rdm(
    Delta_ab: Array,
    Gamma_ab: Array,
) -> tuple[Array, BosonQuarticDiag]:
    beta, beta_bar, N_mat, (gxx, gxp, gpx, gpp) = _boson_ladder_moments(Delta_ab, Gamma_ab)
    eye = jnp.eye(beta.shape[-1], dtype=Delta_ab.dtype)

    # Centered 2-point contractions <dO_i dO_j>_{ab}
    g_bb = 0.25 * (gxx - gpp + 1j * (gxp + gpx))
    g_bdbd = 0.25 * (gxx - gpp - 1j * (gxp + gpx))

    # Full transition 2-point tables (bilinear: no conjugation)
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
    return boson_transition_quartic_with_1rdm(Delta_ab, Gamma_ab)[1]


# ---------------------------------------------------------------------------
# Part 2: Slater determinants
# ---------------------------------------------------------------------------


class SlaterTransition(NamedTuple):
    r"""Transition between the Slater determinants of two orbital frames $U_a$ and $U_b$.

    A matrix element $\langle a | \hat O | b \rangle$ is the overlap $S_{ab}$ times a Wick polynomial in
    the density

    $$
    \rho = U_b (U_a^\dagger U_b)^{-1} U_a^\dagger, \qquad
    \rho_{ji} = \frac{\langle a | c_i^\dagger c_j | b \rangle}{\langle a | b \rangle}.
    $$

    The product is a sum of minors, finite and smooth also where $S_{ab} = 0$ and $\rho$ does not
    exist. `slater_wick` and the contractions below evaluate it at every overlap, with derivatives of
    every order (see `pfaffian.minor_sum`).
    """

    overlap: Array  # (...,) S_ab = det(U_a^\dagger U_b)
    rho_weighted: Array  # (..., N, N) S_ab rho
    bra: Array  # (..., N, N_occ) U_a
    ket: Array  # (..., N, N_occ) U_b
    factors: pfaffian.Factors  # of U_a^\dagger U_b, shape (..., N_occ, N_occ)


def _overlap_factors(bra: Array, ket: Array) -> pfaffian.Factors:
    r"""Factorize $U_a^\dagger U_b$, whose singular values are at most one for orthonormal frames."""
    n_occ = max(bra.shape[-1], 1)
    scale = jnp.linalg.norm(bra, axis=(-2, -1)) * jnp.linalg.norm(ket, axis=(-2, -1)) / n_occ
    return pfaffian.factorize(bra.conj().mT @ ket, scale=scale)


@jax.jit
def slater_transition(U_a: Array, U_b: Array) -> SlaterTransition:
    r"""Overlap and weighted density of frames `(..., N, N_occ)`, for the contractions of this module.

    The leading axes broadcast, so `U_a[:, None]` and `U_b[None]` give all pairs. Pass pairs as such
    batch axes rather than under `jax.vmap`, which evaluates the extrapolation for small overlaps for
    every pair (see `pfaffian.minor_sum`).
    """
    if U_a.ndim < 2 or U_b.ndim < 2:
        raise ValueError("Slater orbital frames must have shape (..., N, N_occ)")
    if U_a.shape[-2:] != U_b.shape[-2:]:
        raise ValueError(
            f"Slater frames must share trailing (N, N_occ) shape, got {U_a.shape[-2:]} vs {U_b.shape[-2:]}"
        )
    dtype = jnp.result_type(U_a, U_b)
    bra, ket = jnp.asarray(U_a, dtype=dtype), jnp.asarray(U_b, dtype=dtype)
    factors = _overlap_factors(bra, ket)
    overlap, adjugate = pfaffian.adjugate(factors)
    return SlaterTransition(overlap, (ket @ adjugate) @ bra.conj().mT, bra, ket, factors)


def _weighted(weight: Array, values: Any) -> Any:
    """Multiply arrays, or a PyTree of them, by a weight for each batch entry."""
    return jax.tree.map(lambda x: weight.reshape(weight.shape + (1,) * (x.ndim - weight.ndim)) * x, values)


def _for_each(fn, x: Array, batch_size: int | None) -> Any:
    """Apply `fn` to the matrices `(..., n, n)`, to all at once or to `batch_size` at a time."""

    def one(matrix):
        return jax.tree.map(jnp.asarray, fn(matrix))

    batch = x.shape[:-2]
    if batch_size is None or not batch:
        return run_batched(one, x, ndims=2)
    out = lax.map(one, x.reshape((-1, *x.shape[-2:])), batch_size=batch_size)
    return jax.tree.map(lambda y: y.reshape((*batch, *y.shape[1:])), out)


def slater_wick(
    tr: SlaterTransition, wick, *, degree: int = 4, batch_size: int | None = None
) -> Any:
    r"""Matrix elements $\langle a | \hat O | b \rangle$ of any operator from its Wick polynomial.

    `wick(rho)` acts on a **single** transition density with entries
    $\rho_{ji}=\langle a|c_i^\dagger c_j|b\rangle/\langle a|b\rangle$. It returns an array, or a
    PyTree of arrays, of linear combinations of minors of $\rho$, including constants. For example, on
    distinct modes $i,j$, use $\rho_{ii}\rho_{jj}-\rho_{ij}\rho_{ji}$ for $n_i n_j$. For a larger minor
    use `pfaffian.det_smooth`, whose derivatives also hold where the minor vanishes. Neither Hermiticity
    nor idempotence can be assumed in this function. Sum and normalize transition elements before
    forming nonlinear quantities such as connected correlations.

    The returned arrays have the batch axes of `tr` followed by those of `wick`. `degree` is the
    largest number of densities in a product, which decides how small an overlap can be before
    `pfaffian.minor_sum` extrapolates. A `batch_size` limits how many densities are contracted at a
    time, for polynomials that need much memory.

    Reuse the same function for repeated evaluations. To vary numerical
    coefficients without recompiling, pass a callable PyTree such as
    `jax.tree_util.Partial` with the coefficients as array leaves.
    """
    compile_call, wick = kernel_callback(wick)
    return (_compiled_slater_wick if compile_call else _slater_wick)(tr, wick, degree, batch_size)


def _slater_wick(tr: SlaterTransition, wick, degree: int, batch_size: int | None) -> Any:
    def contract(value, inverse, bra, ket):
        return _weighted(value, _for_each(wick, (ket @ inverse) @ bra.conj().mT, batch_size))

    return pfaffian.minor_sum(tr.factors, contract, tr.bra, tr.ket, ndims=(2, 2), degree=degree)


_compiled_slater_wick = jax.jit(_slater_wick, static_argnums=(2, 3))


def slater_1body(tr: SlaterTransition, h: Array) -> Array:
    r"""One-body element $\langle a | \sum_{ij} h_{ij} c_i^\dagger c_j | b \rangle$."""
    return jnp.einsum("...ij,...ji->...", jnp.asarray(h), tr.rho_weighted)


@jax.jit
def slater_2body_density(
    tr: SlaterTransition, V: Array, *, active_modes: Array | None = None
) -> Array:
    r"""Density interaction $\langle a | \frac{1}{2}\sum_{ij} V_{ij} c_i^\dagger c_j^\dagger c_j c_i | b \rangle$.

    With `active_modes`, only the entries of `V` between these modes are used.
    """
    bra, ket, V = tr.bra, tr.ket, jnp.asarray(V)
    if active_modes is not None:
        idx = jnp.asarray(active_modes, dtype=jnp.int32)
        bra, ket, V = bra[..., idx, :], ket[..., idx, :], V[..., idx, :][..., :, idx]

    def contract(value, inverse, bra, ket, V):
        rho = (ket @ inverse) @ bra.conj().mT
        n = jnp.diagonal(rho, axis1=-2, axis2=-1)
        pairs = n[..., :, None] * n[..., None, :] - rho * rho.mT
        return 0.5 * value * jnp.sum(V * pairs, axis=(-2, -1))

    return pfaffian.minor_sum(tr.factors, contract, bra, ket, V, ndims=(2, 2, 2), degree=2)


@jax.jit
def slater_2body_general(tr: SlaterTransition, V_ijkl: Array) -> Array:
    r"""General interaction $\frac{1}{2}\sum_{ijkl} V_{ijkl} \langle a | c_i^\dagger c_j^\dagger c_l c_k | b \rangle$."""

    def contract(value, inverse, bra, ket, V):
        rho = (ket @ inverse) @ bra.conj().mT
        hartree = jnp.einsum("...ijkl,...ki->...jl", V, rho)
        fock = jnp.einsum("...ijkl,...li->...jk", V, rho)
        return 0.5 * value * (
            jnp.einsum("...jl,...lj->...", hartree, rho) - jnp.einsum("...jk,...kj->...", fock, rho)
        )

    return pfaffian.minor_sum(
        tr.factors, contract, tr.bra, tr.ket, jnp.asarray(V_ijkl), ndims=(2, 2, 4), degree=2
    )


def slater_hubbard_interaction(
    tr_dn: SlaterTransition,
    tr_up: SlaterTransition,
    U: Array | float,
) -> Array:
    r"""Spinful Hubbard transition $U \sum_i \langle a_\downarrow | n_{i\downarrow} | b_\downarrow \rangle \langle a_\uparrow | n_{i\uparrow} | b_\uparrow \rangle$."""
    n_dn = jnp.diagonal(tr_dn.rho_weighted, axis1=-2, axis2=-1)
    n_up = jnp.diagonal(tr_up.rho_weighted, axis1=-2, axis2=-1)
    return jnp.sum(jnp.asarray(U) * n_dn * n_up, axis=-1)


@jax.jit
def slater_spinor_hubbard(U_a: Array, U_b: Array, h: Array, U: Array | float) -> tuple[Array, Array]:
    r"""Overlap and Hubbard matrix element $(S_{ab}, \langle a | H | b \rangle)$ of spinor Slater frames `(..., 2N, N_occ)`.

    $H = \sum_{\sigma} \sum_{ij} h_{ij} c_{i\sigma}^\dagger c_{j\sigma} + \sum_i U_i n_{i\downarrow} n_{i\uparrow}$
    with `h` of shape `(N, N)` and the spin-orbitals ordered $(\downarrow, \uparrow)$. The frames may mix the
    two spins (generalized Hartree–Fock). Only the site-diagonal transition densities are formed, in
    $O(N^2 N_{\mathrm{occ}} + N N_{\mathrm{occ}}^2 + N_{\mathrm{occ}}^3)$ per pair.
    """
    dtype = jnp.result_type(U_a, U_b, h, U)
    n = h.shape[-1]
    if U_a.shape[-2] != 2 * n:
        raise ValueError(f"Spinor frames have {U_a.shape[-2]} modes, expected 2 * {n}.")
    bra, ket, h = (jnp.asarray(x, dtype=dtype) for x in (U_a, U_b, h))
    U_vec = jnp.broadcast_to(jnp.asarray(U, dtype=dtype), (n,))
    # The frames stay as they are, and h acts on the side that has fewer of them.
    if math.prod(bra.shape[:-2]) <= math.prod(ket.shape[:-2]):
        kinetic = _on_both_spins(h.conj().mT, bra).conj().mT @ ket
    else:
        kinetic = bra.conj().mT @ _on_both_spins(h, ket)

    def contract(value, inverse, bra, ket, kinetic):
        n_dn, x_du, x_ud, n_up = _site_densities(ket @ inverse, bra)
        energy = jnp.sum(inverse.mT * kinetic, axis=(-2, -1))
        energy = energy + jnp.sum(U_vec * (n_dn * n_up - x_du * x_ud), axis=-1)
        return value, value * energy

    factors = _overlap_factors(bra, ket)
    overlap, energy = pfaffian.minor_sum(
        factors, contract, bra, ket, kinetic, ndims=(2, 2, 2), degree=2
    )
    return factors.refine(overlap), energy


def _on_both_spins(h: Array, frames: Array) -> Array:
    n = h.shape[-1]
    return jnp.concatenate((h @ frames[..., :n, :], h @ frames[..., n:, :]), axis=-2)


def _site_densities(left: Array, bra: Array) -> tuple[Array, Array, Array, Array]:
    r"""Site-diagonal elements $\rho_{i\sigma, i\sigma'}$ of $\rho$ = `left` $U_a^\dagger$, for $\sigma\sigma'$ = dd, du, ud, uu."""
    n = left.shape[-2] // 2
    left, right = (left[..., :n, :], left[..., n:, :]), (bra[..., :n, :].conj(), bra[..., n:, :].conj())
    return tuple(jnp.sum(x * y, axis=-1) for x in left for y in right)


def _spin_pairs(left: Array, bra: Array, sites: Array | None = None) -> Array:
    r"""Wick polynomials of $\mathbf S_i \cdot \mathbf S_j$ for the listed sites $i$, or for all, and all $j$.

    The density is $\rho$ = `left` $U_a^\dagger$ on spin orbitals ordered $(\downarrow, \uparrow)$.
    """
    n = left.shape[-2] // 2
    n_dn, x_du, x_ud, n_up = _site_densities(left, bra)
    if sites is None:
        sites = jnp.arange(n)
        rho = left @ bra.conj().mT
        swapped = rho.mT
    else:
        rows = jnp.concatenate((sites, n + sites))
        rho = left[..., rows, :] @ bra.conj().mT  # rho[i s, j t]
        swapped = bra[..., rows, :].conj() @ left.mT  # rho[j t, i s] at the same position

    def blocks(x):
        return tuple(b for half in jnp.split(x, 2, axis=-2) for b in jnp.split(half, 2, axis=-1))

    def outer(x, y):
        return x[..., sites, None] * y[..., None, :]

    dd, du, ud, uu = blocks(rho)
    dd_t, du_t, ud_t, uu_t = blocks(swapped)
    m, n_tot = n_up - n_dn, n_up + n_dn
    zz = outer(m, m) - uu * uu_t - dd * dd_t + ud * ud_t + du * du_t
    flip = outer(x_du, x_ud) + outer(x_ud, x_du) - uu_t * dd - dd_t * uu
    contact = jnp.where(sites[:, None] == jnp.arange(n), n_tot[..., sites, None], 0)
    return 0.25 * zz + 0.5 * flip + 0.75 * contact


def _check_spinors(tr: SlaterTransition) -> None:
    modes = tr.bra.shape[-2]
    if modes % 2:
        raise ValueError(f"Expected an even number of spin-orbitals 2*N, got {modes}.")


@jax.jit
def slater_spin_exchange(
    tr: SlaterTransition, J: Array, *, active_sites: Array | None = None
) -> Array:
    r"""Spin exchange $\langle a | \frac{1}{2}\sum_{ij} J_{ij} \mathbf{S}_i \cdot \mathbf{S}_j | b \rangle$ on $2N$ spin-orbitals.

    The spin-orbitals are ordered $(\downarrow_0,\dots,\downarrow_{N-1},\uparrow_0,\dots,\uparrow_{N-1})$. With
    `active_sites`, only the entries of `J` between these sites are used, at a cost that depends on
    their number instead of $N$.
    """
    bra, ket, J = tr.bra, tr.ket, jnp.asarray(J)
    n = J.shape[-1]
    if bra.shape[-2] != 2 * n:
        raise ValueError(f"Expected 2*N={2 * n} spin-orbitals, got {bra.shape[-2]}.")
    if active_sites is not None:
        idx = jnp.asarray(active_sites, dtype=jnp.int32)
        modes = jnp.concatenate((idx, n + idx))
        bra, ket, J = bra[..., modes, :], ket[..., modes, :], J[..., idx, :][..., :, idx]

    def contract(value, inverse, bra, ket, J):
        return 0.5 * value * jnp.sum(J * _spin_pairs(ket @ inverse, bra), axis=(-2, -1))

    return pfaffian.minor_sum(tr.factors, contract, bra, ket, J, ndims=(2, 2, 2), degree=2)


@jax.jit
def slater_density_row(tr: SlaterTransition, site: int | Array) -> Array:
    r"""Vector $\langle a | n_{\mathrm{site}} n_r | b \rangle$ for all modes $r$."""

    def contract(value, inverse, bra, ket):
        left, right = ket @ inverse, bra.conj()
        n = jnp.sum(left * right, axis=-1)
        row = right @ left[..., site, :, None]  # rho[site, r]
        column = left @ right[..., site, :, None]  # rho[r, site]
        n_site = n[..., site]
        pairs = n_site[..., None] * n - (row * column)[..., 0]
        return value[..., None] * pairs.at[..., site].add(n_site)

    return pfaffian.minor_sum(tr.factors, contract, tr.bra, tr.ket, ndims=(2, 2), degree=2)


@jax.jit
def slater_spin_exchange_row(tr: SlaterTransition, source_site: int | Array) -> Array:
    r"""Vector $\langle a | \mathbf{S}_{\mathrm{source}} \cdot \mathbf{S}_r | b \rangle$ for all sites $r$, on $2N$ spin-orbitals."""
    _check_spinors(tr)

    def contract(value, inverse, bra, ket):
        return value[..., None] * _spin_pairs(ket @ inverse, bra, jnp.asarray(source_site)[None])[..., 0, :]

    return pfaffian.minor_sum(tr.factors, contract, tr.bra, tr.ket, ndims=(2, 2), degree=2)


@jax.jit
def slater_spin_exchange_matrix(tr: SlaterTransition) -> Array:
    r"""All $\langle a|\mathbf S_i\cdot\mathbf S_j|b\rangle$ on $2N$ spin-orbitals, including $i=j$.

    The trailing axes index sites. These are *unnormalized* transition elements.
    """
    _check_spinors(tr)

    def contract(value, inverse, bra, ket):
        return value[..., None, None] * _spin_pairs(ket @ inverse, bra)

    return pfaffian.minor_sum(tr.factors, contract, tr.bra, tr.ket, ndims=(2, 2), degree=2)


# ---------------------------------------------------------------------------
# Part 3: Paired (HFB, Bogoliubov) fermions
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
    r"""Transition between two paired HFB / Bogoliubov kets.

    The kets are in the canonical Robledo gauge on the Thouless chart ($\det U \neq 0$):

    $$
    |U, V\rangle = \frac{\det(U)^*}{|\det U|^{1/2}}
    \exp\!\left(\tfrac{1}{2} c^\dagger (V U^{-1})^* c^\dagger\right) |0\rangle,
    $$

    which transforms by $\det(C)^*$ under $(U, V) \mapsto (U C, V C)$ (matching
    $\prod_k \beta_k |0\rangle$) and reduces identically to
    $\det(I + Z^\dagger Z)^{-1/4} \exp(\tfrac{1}{2} c^\dagger Z c^\dagger) |0\rangle$
    for `hfb_from_thouless(Z)`.

    With $C = (c, c^\dagger)$, every transition element follows from a skew matrix $M$, the
    couplings $K$ and the ordered contraction $E$: $S_{ab} = s\,\mathrm{Pf}(M)$ and
    $\langle a | C_p C_q | b \rangle = S_{ab} (E - K^{\mathsf{T}} M^{-1} K)_{pq}$, where all entries are
    bounded by one. As for `SlaterTransition`, products of these contractions times $S_{ab}$ stay
    finite and smooth where $S_{ab} = 0$.
    """

    overlap: Array  # (...,) S_ab = <a | b>
    W1: Array  # (..., 2*N, 2*N) <a | C C^\dagger | b>
    scale: Array  # (...,) phase s = (-1)^{N(N+1)/2} det(Q_a) det(Q_b)^*
    K_ab: Array  # (..., 2*N, 2*N) couplings of the rows of M, ordered (b, a), to (c, c^\dagger)
    E_ab: Array  # (..., 2*N, 2*N) ordered contraction of C_p C_q, with <c^\dagger_i c_i> = 1
    factors: pfaffian.Factors  # of the skew matrix M, shape (..., 2*N, 2*N)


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
    # Not a constant: JAX 0.12 cannot differentiate a compiled `vmap` of a `custom_jvp` function
    # that has an output, here E, without the batch axis.
    zero = 0.0 * off
    eye = zero + jnp.eye(n, dtype=off.dtype)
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


@jax.jit
def hfb_transition(U_a: Array, V_a: Array, U_b: Array, V_b: Array) -> HFBTransition:
    r"""Signed overlap and one-body transition matrix of two paired kets, for `hfb_wick` and the other contractions.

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
    matrix (see `HFBTransition`). Values and derivatives are accurate at any $u$ and any $S_{ab}$.
    Only the phase of a ket is uncertain, by $\epsilon / u$, because it is defined relative to the
    vacuum; it cancels in expectation values.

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
    upper = jnp.triu(M_ab, 1)
    factors = pfaffian.factorize(upper - upper.mT, skew=True, scale=jnp.ones(batch))
    pf_val, G = pfaffian.adjugate(factors, skew=True)
    CC = pf_val[..., None, None] * E - K.mT @ G @ K
    return HFBTransition(
        overlap=scale * pf_val,
        W1=scale[..., None, None] * jnp.roll(CC, n, axis=-1),
        scale=scale,
        K_ab=K,
        E_ab=E,
        factors=factors,
    )


def hfb_wick(tr: HFBTransition, wick, *, degree: int = 2, batch_size: int | None = None) -> Any:
    r"""Matrix elements $\langle a | \hat O | b \rangle$ of any operator between paired kets, from its Wick polynomial.

    `wick(R)` acts on a **single** normalized transition matrix
    $R = \langle a | C C^\dagger | b \rangle / \langle a | b \rangle$ with $C = (c, c^\dagger)$, and returns
    an array or a PyTree of arrays. The other arguments and the result are as in `slater_wick`.
    """
    compile_call, wick = kernel_callback(wick)
    return (_compiled_hfb_wick if compile_call else _hfb_wick)(tr, wick, degree, batch_size)


def _hfb_wick(tr: HFBTransition, wick, degree: int, batch_size: int | None) -> Any:
    def contract(value, inverse, scale, K, E):
        CC = E - K.mT @ inverse @ K
        R = jnp.roll(CC, CC.shape[-1] // 2, axis=-1)
        return _weighted(scale * value, _for_each(wick, R, batch_size))

    args = (tr.scale, tr.K_ab, tr.E_ab)
    return pfaffian.minor_sum(tr.factors, contract, *args, ndims=(0, 2, 2), degree=degree, skew=True)


_compiled_hfb_wick = jax.jit(_hfb_wick, static_argnums=(2, 3))


def hfb_1body(tr: HFBTransition, H_bdg: Array) -> Array:
    r"""One-body element $\langle a | \frac{1}{2} C^\dagger H_{\mathrm{bdg}} C | b \rangle$ in Bogoliubov–de Gennes form.

    Uses CAR $\{C_p, C_q^\dagger\} = \delta_{pq}$ to obtain

    $$
    \langle a | \tfrac{1}{2} C^\dagger H_{\mathrm{bdg}} C | b \rangle
    = \tfrac{1}{2}\!\left(S_{ab} \mathrm{Tr}(H_{\mathrm{bdg}}) - \mathrm{Tr}(H_{\mathrm{bdg}} W^{(1)}_{ab})\right).
    $$
    """
    H = jnp.asarray(H_bdg)
    tr_H = jnp.linalg.trace(H)
    tr_HW = jnp.einsum("...pq,...qp->...", H, tr.W1)
    return 0.5 * (tr.overlap * tr_H - tr_HW)


@jax.jit
def hfb_2body_density(tr: HFBTransition, V: Array) -> Array:
    r"""Density interaction $\langle a | \frac{1}{2}\sum_{ij} V_{ij} c_i^\dagger c_j^\dagger c_j c_i | b \rangle$ between paired kets.

    Includes the direct, exchange and anomalous contractions.
    """
    def contract(value, inverse, scale, K, E, V):
        n = V.shape[-1]
        CC = E - K.mT @ inverse @ K
        rho, kappa_d, kappa = CC[..., n:, :n], CC[..., n:, n:], CC[..., :n, :n]
        n_diag = jnp.diagonal(rho, axis1=-2, axis2=-1)
        # <c_i^dagger c_j^dagger c_j c_i> / S = n_i n_j - rho_ij rho_ji + kappa_d_ij kappa_ji, kappa skew.
        pairs = n_diag[..., :, None] * n_diag[..., None, :] - rho * rho.mT - kappa_d * kappa
        return 0.5 * scale * value * jnp.sum(V * pairs, axis=(-2, -1))

    args = (tr.scale, tr.K_ab, tr.E_ab, jnp.asarray(V))
    return pfaffian.minor_sum(tr.factors, contract, *args, ndims=(0, 2, 2, 2), degree=2, skew=True)


__all__ = [
    "BosonQuarticDiag",
    "HFBTransition",
    "SlaterTransition",
    "boson_transition_1rdm",
    "boson_transition_moments",
    "boson_transition_quadratic",
    "boson_transition_quartic_diag",
    "boson_transition_quartic_with_1rdm",
    "coherent_transition_moments",
    "hfb_1body",
    "hfb_2body_density",
    "hfb_from_thouless",
    "hfb_transition",
    "hfb_wick",
    "slater_1body",
    "slater_2body_density",
    "slater_2body_general",
    "slater_density_row",
    "slater_hubbard_interaction",
    "slater_spin_exchange",
    "slater_spin_exchange_matrix",
    "slater_spin_exchange_row",
    "slater_spinor_hubbard",
    "slater_transition",
    "slater_wick",
]
