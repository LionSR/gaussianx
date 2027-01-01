r"""Wigner phase-space Gaussian overlaps, generalized moments, Lindblad kernels, and CPTP maps.

Provides Layer-0 mathematical primitives for variational multi-Gaussian (VMG)
open-system bosonic dynamics ([`arXiv:2507.14076`](https://arxiv.org/abs/2507.14076))
and Gaussian completely positive trace-preserving (CPTP) channels.

**Quadrature convention (standard Wigner phase space, $\hbar = 1$):**

$$
\hat{q}_j = \frac{1}{\sqrt{2}}(\hat{a}_j + \hat{a}_j^\dagger),
\qquad
\hat{p}_j = \frac{1}{i\sqrt{2}}(\hat{a}_j - \hat{a}_j^\dagger),
\qquad
[\hat{q}_j, \hat{p}_k] = i\delta_{jk},
$$

with interleaved phase-space vector $\boldsymbol{\xi} = (q_1, p_1, \dots, q_M, p_M)^{\mathsf{T}} \in \mathbb{R}^{2M}$.
Relative to gaussianx's doubled quadrature convention $R = (x, p)^{\mathsf{T}}$ with
$[x_j, p_k] = 2i\delta_{jk}$, $\hat{q}_j = \hat{x}_j / \sqrt{2}$, $\hat{p}_j = \hat{p}_{\mathrm{gx},j} / \sqrt{2}$,
and the vacuum Wigner covariance is $\Sigma_{\mathrm{vac}} = \tfrac{1}{2} I_{2M}$.

Each complex-centered Gaussian component is normalized to $\int \mathrm{d}^{2M}\boldsymbol{\xi}\, G(\boldsymbol{\xi}; c, \boldsymbol{\mu}, \Sigma) = c$:

$$
G(\boldsymbol{\xi}; c, \boldsymbol{\mu}, \Sigma)
= \frac{c}{(2\pi)^M \sqrt{\det \Sigma}}
  \exp\!\left[-\frac{1}{2}(\boldsymbol{\xi} - \boldsymbol{\mu})^{\mathsf{T}} \Sigma^{-1} (\boldsymbol{\xi} - \boldsymbol{\mu})\right],
\qquad
\boldsymbol{\mu} = \boldsymbol{\alpha} + i\boldsymbol{\beta} \in \mathbb{C}^{2M},
$$

with real symmetric positive-definite covariance $\Sigma \in \mathbb{R}^{2M \times 2M}$.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from itertools import combinations_with_replacement, product
import math

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np


def _double(x: Array) -> Array:
    """Array in double precision, real or complex."""
    x = jnp.asarray(x)
    return x.astype(jnp.result_type(x, jnp.float64))


def _matrix(rows: Sequence[Sequence[Array | float]]) -> Array:
    """Matrices `(..., n, m)` with the entries `rows[i][j]`, which are numbers or arrays of one batch shape."""
    entries = jnp.broadcast_arrays(*(jnp.asarray(x, jnp.float64) for row in rows for x in row))
    return jnp.stack(entries, axis=-1).reshape((*entries[0].shape, len(rows), len(rows[0])))


# ---------------------------------------------------------------------------
# Covariance parametrizations
# ---------------------------------------------------------------------------


def squeezed_covariance_blocks(r: Array | float, phi: Array | float = 0.0) -> Array:
    r"""Build per-mode $2\times 2$ pure squeezed vacuum covariances from `(r, phi)`.

    Computes $\Sigma_j(r_j, \phi_j) = \tfrac{1}{2}\cosh(2 r_j) I_2 - \tfrac{1}{2}\sinh(2 r_j) S_{\phi_j}$
    with $S_\phi = \begin{pmatrix}\cos\phi & \sin\phi \\ \sin\phi & -\cos\phi\end{pmatrix}$,
    which satisfies $\det \Sigma_j = \tfrac{1}{4}$ and $\Sigma_j + \tfrac{i}{2}\Omega \succeq 0$
    for all real $(r_j, \phi_j)$. At $\phi = 0$ it is $\mathrm{diag}(e^{-2r}, e^{2r})/2$
    ($q$-squeezed), and at $\phi = \pi$ it is $\mathrm{diag}(e^{2r}, e^{-2r})/2$ ($p$-squeezed).

    Parameters
    ----------
    r : Array or float
        Squeezing amplitudes of shape `(..., M)`, or one number for one mode.
    phi : Array or float, optional
        Squeezing angles of the same shape.

    Returns
    -------
    Array
        Covariance blocks of shape `(..., M, 2, 2)`, or one matrix `(2, 2)` for numbers.
    """
    r, phi = jnp.asarray(r, jnp.float64), jnp.asarray(phi, jnp.float64)
    c, s = 0.5 * jnp.cosh(2.0 * r), 0.5 * jnp.sinh(2.0 * r)
    x, y = s * jnp.cos(phi), s * jnp.sin(phi)
    return _matrix([[c - x, -y], [-y, c + x]])


def squeezed_covariance_cartesian(zx: Array, zy: Array) -> Array:
    r"""Build per-mode $2\times 2$ pure squeezed vacuum covariances from singularity-free Cartesian squeezing $(\zeta_x, \zeta_y)$.

    With $\zeta = \zeta_x + i\zeta_y = r e^{i\phi}$ and $u = \zeta_x^2 + \zeta_y^2 = r^2$:

    $$
    \Sigma_j(\zeta_x, \zeta_y) = \frac{1}{2}\cosh(2r) I_2
      - \frac{1}{2}\frac{\sinh(2r)}{r}
        \begin{pmatrix}\zeta_x & \zeta_y \\ \zeta_y & -\zeta_x\end{pmatrix}.
    $$

    Eliminates the polar coordinate singularity ($\partial_\phi \Sigma = O(r) \to 0$)
    at the vacuum $r = 0$, keeping the quantum geometric tensor well-conditioned
    across zero-squeezing crossings and all derivatives smooth via an analytic
    Taylor branch for $u < 10^{-4}$.
    """
    zx, zy = jnp.asarray(zx, jnp.float64), jnp.asarray(zy, jnp.float64)
    u = zx * zx + zy * zy
    small = u < 1e-4
    r = jnp.sqrt(jnp.where(small, 1.0, u))
    c = jnp.where(small, 0.5 + u * (1.0 + u * (1.0 / 3.0 + u * (2.0 / 45.0))), 0.5 * jnp.cosh(2.0 * r))
    s = jnp.where(
        small, 1.0 + u * (2.0 / 3.0 + u * (2.0 / 15.0 + u * (4.0 / 315.0))), 0.5 * jnp.sinh(2.0 * r) / r
    )
    return _matrix([[c - s * zx, -s * zy], [-s * zy, c + s * zx]])


def cholesky_covariance(L: Array, *, min_eig: float = 1e-6) -> Array:
    r"""Build symmetric positive-definite covariance $\Sigma = L^{\mathsf{T}} L + \epsilon I$.

    Parameters
    ----------
    L : Array
        Real factor matrix of shape `(..., 2M, 2M)`.
    min_eig : float, optional
        Diagonal jitter $\epsilon > 0$ ensuring strict positive definiteness.

    Returns
    -------
    Array
        Symmetric positive-definite covariance of shape `(..., 2M, 2M)`.
    """
    L = jnp.asarray(L, jnp.float64)
    return L.mT @ L + min_eig * jnp.eye(L.shape[-1])


def blocks_to_dense(Sigma_blocks: Array) -> Array:
    r"""Convert block-diagonal covariances `(..., M, 2, 2)` to dense `(..., 2M, 2M)`."""
    *batch, M, _, _ = Sigma_blocks.shape
    dense = jnp.einsum("...mij,mn->...minj", Sigma_blocks, jnp.eye(M, dtype=Sigma_blocks.dtype))
    return dense.reshape((*batch, 2 * M, 2 * M))


def _apply(A: Array, x: Array) -> Array:
    """Product of `A`, dense `(k, k)` or blocks `(M, 2, 2)`, with the vectors `x` `(..., k)`."""
    return jnp.einsum("...ij,...j->...i", A, x.reshape((*x.shape[:-1], *A.shape[:-1]))).reshape(x.shape)


def _block_entries(S: Array) -> tuple[Array, Array, Array, Array]:
    """Entries `a`, `b`, `d` and the determinants of the blocks `[[a, b], [b, d]]` in `S` `(M, 2, 2)`."""
    a, b, d = S[:, 0, 0], S[:, 0, 1], S[:, 1, 1]
    return a, b, d, jnp.maximum(a * d - b * b, 1e-30)


def _whiten(S: Array, *vectors: Array) -> tuple[Array, ...]:
    r"""Return $\ln\det\Sigma$, and $L^{-1}\mathbf{x}$ with $LL^{\mathsf{T}} = \Sigma$ for each array of `vectors` `(..., k)`.

    One covariance is a dense matrix `(k, k)` or a stack of blocks `(M, 2, 2)`.
    """
    if S.ndim == 2:
        L = jnp.linalg.cholesky(S)

        def solve(x: Array) -> Array:
            if jnp.iscomplexobj(x):  # JAX would otherwise convert L to a complex matrix
                return solve(x.real) + 1j * solve(x.imag)
            return jax.scipy.linalg.solve_triangular(L, x.T, lower=True).T

        return 2.0 * jnp.sum(jnp.log(jnp.diag(L))), *map(solve, vectors)
    a, b, _, det = _block_entries(S)
    w = jnp.sqrt(a / det)
    W = _matrix([[1.0 / jnp.sqrt(a), 0.0], [-b / a * w, w]])
    return jnp.sum(jnp.log(det)), *(_apply(W, x) for x in vectors)


def _quadratic_form(S: Array, x: Array) -> tuple[Array, Array]:
    r"""Return $\ln\det\Sigma$ and $\mathbf{x}^{\mathsf{T}}\Sigma^{-1}\mathbf{x}$ of one covariance.

    It is dense `(k, k)` or has the blocks `(M, 2, 2)` of the modes.
    """
    if S.ndim == 2:
        logdet, y = _whiten(S, x)
        return logdet, y @ y
    a, b, d, det = _block_entries(S)
    q, p = x[::2], x[1::2]
    return jnp.sum(jnp.log(det)), jnp.sum((d * q * q - 2.0 * b * q * p + a * p * p) / det)


def _inverse(S: Array) -> Array:
    """Inverse of one covariance, dense `(k, k)` or in blocks `(M, 2, 2)`."""
    if S.ndim == 2:
        return jax.scipy.linalg.cho_solve((jnp.linalg.cholesky(S), True), jnp.eye(len(S), dtype=S.dtype))
    a, b, d, det = _block_entries(S)
    return _matrix([[d / det, -b / det], [-b / det, a / det]])


# ---------------------------------------------------------------------------
# Phase-space evaluation and Gaussian observables
# ---------------------------------------------------------------------------


def _density(
    x: Array, c: Array, mu: Array, S: Array, *, block_diag: bool = False, even_parity: bool = False
) -> Array:
    r"""$\mathrm{Re}\sum_i G(\mathbf{x}; c_i, \boldsymbol{\mu}_i, \Sigma_i)$ at the points `x` `(P, k)`; a shared covariance is factored once."""
    if S.ndim > (3 if block_diag else 2):
        one = partial(_density, x, block_diag=block_diag, even_parity=even_parity)
        return jnp.sum(jax.vmap(lambda c_i, mu_i, S_i: one(c_i[None], mu_i[None], S_i))(c, mu, S), axis=0)
    logdet, x, mu = _whiten(S, x, mu)
    log_norm = -0.5 * (x.shape[1] * math.log(2.0 * math.pi) + logdet)

    def terms(mu: Array) -> Array:
        return jnp.exp(log_norm - 0.5 * jnp.sum((x[:, None] - mu) ** 2, axis=-1)) @ c

    return (terms(mu) + terms(-mu) if even_parity else terms(mu)).real


def wigner_eval(
    xi: Array,
    c: Array,
    alpha: Array,
    beta: Array,
    Sigma: Array,
    *,
    block_diag: bool = False,
    even_parity: bool = False,
) -> Array:
    r"""Evaluate the real LCG / VMG Wigner function $W(\boldsymbol{\xi})$ at phase-space points `xi`.

    Parameters
    ----------
    xi : Array
        Phase-space points of shape `(..., 2M)` ordered as `(q_1, p_1, ..., q_M, p_M)`.
    c : Array
        Real or complex weights of shape `(N_G,)`.
    alpha : Array
        Real parts of Gaussian centers, shape `(N_G, 2M)`.
    beta : Array
        Imaginary parts of Gaussian centers, shape `(N_G, 2M)`.
    Sigma : Array
        Covariances of shape `(N_G, 2M, 2M)`, or `(N_G, M, 2, 2)` if `block_diag=True`. Without
        the first axis, all components share one covariance, which is factored only once.
    block_diag : bool, optional
        Whether `Sigma` is given in per-mode $2\times 2$ block form.
    even_parity : bool, optional
        If `True`, sum $\mathrm{Re}[G(\boldsymbol{\xi}; c_i, \boldsymbol{\mu}_i, \Sigma_i) +
        G(\boldsymbol{\xi}; c_i, -\boldsymbol{\mu}_i, \Sigma_i)]$.

    Returns
    -------
    Array
        Real Wigner values of shape `xi.shape[:-1]`.
    """
    xi, alpha, beta, S = (jnp.asarray(x, jnp.float64) for x in (xi, alpha, beta, Sigma))
    points = xi.reshape((-1, xi.shape[-1]))
    values = _density(points, _double(c), alpha + 1j * beta, S, block_diag=block_diag, even_parity=even_parity)
    return values.reshape(xi.shape[:-1])


def wigner_observables(
    c: Array,
    alpha: Array,
    beta: Array,
    Sigma: Array,
    *,
    block_diag: bool = False,
    even_parity: bool = False,
) -> dict[str, Array]:
    r"""Compute exact trace, mode occupations, 1-RDM, and global parity from an LCG / VMG Wigner state.

    Uses exact complex Gaussian moments $\int \xi_k \xi_l \mathrm{Re}[G]\,\mathrm{d}\boldsymbol{\xi}
    = \mathrm{Re}\big[c (\mu_k \mu_l + \Sigma_{kl})\big]$ and the Weyl parity identity
    $\langle \hat{\Pi} \rangle = \pi^M W(\mathbf{0})$. The arguments are those of `wigner_eval`.

    Returns
    -------
    dict[str, Array]
        Dictionary with keys ``trace``, ``n_mode``, ``n_mean``, ``g1``, and ``parity``.
    """
    c = _double(c)
    alpha, beta, S = (jnp.asarray(x, jnp.float64) for x in (alpha, beta, Sigma))
    mu, images = alpha + 1j * beta, 2.0 if even_parity else 1.0
    trace = images * jnp.sum(c.real)
    shared = S.ndim == (3 if block_diag else 2)
    covariance = trace * S if shared else images * jnp.tensordot(c.real, S, axes=1)
    if block_diag:
        covariance = blocks_to_dense(covariance)
    moments = images * jnp.real((c[:, None] * mu).T @ mu) + covariance
    qq, pp, qp = moments[0::2, 0::2], moments[1::2, 1::2], moments[0::2, 1::2]
    M = len(qq)
    g1 = 0.5 * (qq + pp + 1j * (qp - qp.T) - trace * jnp.eye(M))
    n_mode = jnp.diag(g1).real
    origin = wigner_eval(jnp.zeros(2 * M), c, alpha, beta, S, block_diag=block_diag, even_parity=even_parity)
    return {
        "trace": trace,
        "n_mode": n_mode,
        "n_mean": jnp.mean(n_mode),
        "g1": g1,
        "parity": math.pi**M * origin,
    }


# ---------------------------------------------------------------------------
# Holomorphic pair integrals; each covariance is dense `(2M, 2M)` or a stack of blocks `(M, 2, 2)`
# ---------------------------------------------------------------------------


def peak_beta_shift(beta: Array, S: Array) -> Array:
    r"""Return $-\tfrac{1}{2}\boldsymbol{\beta}^{\mathsf{T}}\Sigma^{-1}\boldsymbol{\beta} \le 0$, the logarithm that relates trace weights to peak-normalized weights."""
    return -0.5 * _quadratic_form(S, beta)[1]


def log_overlap(mu_a: Array, S_a: Array, mu_b: Array, S_b: Array, *, peak_normalized: bool = False) -> Array:
    r"""Logarithm of the Hilbert–Schmidt product of two components, a complex number.

    The arguments are those of `pair_overlap`. For covariances with one block per mode it is the sum of the logarithms
    for the single modes.
    """
    exponent = -0.5 * sum(_quadratic_form(S_a + S_b, mu_b - mu_a))
    if peak_normalized:
        exponent = exponent + peak_beta_shift(mu_a.imag, S_a) + peak_beta_shift(mu_b.imag, S_b)
    return exponent


def pair_overlap(
    mu_a: Array,
    S_a: Array,
    mu_b: Array,
    S_b: Array,
    *,
    hilbert_schmidt: bool = False,
    peak_normalized: bool = False,
) -> Array:
    r"""Exact holomorphic overlap $\int \mathcal{N}_a \mathcal{N}_b\,\mathrm{d}^{2M}\boldsymbol{\xi}$ of two components.

    Both covariances are dense `(2M, 2M)`, or both are stacks of per-mode blocks `(M, 2, 2)`,
    which take $O(M)$ operations.

    When `hilbert_schmidt=True`, omits the $(2\pi)^{-M}$ factor to return the exact
    Hilbert–Schmidt inner product $(2\pi)^M \int \mathcal{N}_a \mathcal{N}_b\,\mathrm{d}^{2M}\boldsymbol{\xi}
    = \mathrm{Tr}(\hat{\rho}_a \hat{\rho}_b)$, which stays $O(1)$ at arbitrary mode count $M$.
    When `peak_normalized=True`, includes $\exp(-\tfrac{1}{2}\boldsymbol{\beta}_a^{\mathsf{T}}\Sigma_a^{-1}\boldsymbol{\beta}_a -
    \tfrac{1}{2}\boldsymbol{\beta}_b^{\mathsf{T}}\Sigma_b^{-1}\boldsymbol{\beta}_b)$ inside the log-exponent
    so the real part of the exponent is globally $\le 0$ for all complex centers $\boldsymbol{\mu}$.
    """
    exponent = log_overlap(mu_a, S_a, mu_b, S_b, peak_normalized=peak_normalized)
    if not hilbert_schmidt:
        exponent = exponent - 0.5 * len(mu_a) * math.log(2.0 * math.pi)
    return jnp.exp(exponent)


# Quadratic forms of (q, p, d_q, d_p) as sums of `coefficient * s_i s_j`, listed as `(coefficient, i, j)`.
_N = ((1, 0, 0), (1, 1, 1))  # q^2 + p^2
_D = ((1, 2, 2), (1, 3, 3))  # d_q^2 + d_p^2
_E = ((1, 0, 2), (1, 1, 3))  # q d_q + p d_p
_K = ((1, 1, 2), (-1, 0, 3))  # p d_q - q d_p
_DRIVE_RE = ((1, 1, 2), (1, 0, 3))  # p d_q + q d_p
_DRIVE_IM = ((1, 0, 2), (-1, 1, 3))  # q d_q - p d_p


def _local_generator(
    m: Array,
    C: Array,
    *,
    U: float | Array,
    Delta: float | Array,
    G_re: float | Array,
    G_im: float | Array,
    gamma: float | Array,
    eta: float | Array,
) -> Array:
    r"""Moment of the one-mode part of the Lindblad generator, summed over the modes.

    `m` `(M, 4)` and `C` `(M, 4, 4)` are the mean and the covariance of $(q, p, \partial_q, \partial_p)$ in each mode.
    With $N = q^2 + p^2$, $D = \partial_q^2 + \partial_p^2$, $E = q\partial_q + p\partial_p$ and
    $K = p\partial_q - q\partial_p$, the Bopp representation of the generator is

    $$
    \Delta K + \mathrm{Re}\,G\,(p\partial_q + q\partial_p) - \mathrm{Im}\,G\,(q\partial_q - p\partial_p)
    + \gamma\left(1 + \frac{E}{2} + \frac{D}{4}\right)
    + U\left(K - \frac{N K}{2} + \frac{K D}{8}\right)
    + \eta\left(2N + E + \frac{N E + N D}{2} + \frac{E D}{8}\right).
    $$
    """
    # Every moment is an array of its own: reverse differentiation of repeated slices of one array takes several times longer.
    x, w = [m[:, i] for i in range(4)], {}
    for i, j in combinations_with_replacement(range(4), 2):
        w[i, j] = w[j, i] = x[i] * x[j] + C[:, i, j]

    def quadratic(A) -> Array:
        return sum(a * w[i, j] for a, i, j in A)

    def quartic(A, B) -> Array:
        return sum(
            a * b * (w[i, j] * w[k, l] + w[i, k] * w[j, l] + w[i, l] * w[j, k] - 2.0 * x[i] * x[j] * x[k] * x[l])
            for (a, i, j), (b, k, l) in product(A, B)
        )

    N, D, E, K = map(quadratic, (_N, _D, _E, _K))
    value = Delta * K + G_re * quadratic(_DRIVE_RE) - G_im * quadratic(_DRIVE_IM) + gamma * (1.0 + 0.5 * E + 0.25 * D)
    # The Python number zero marks an absent nonlinearity, whose moments are not compiled.
    if not (isinstance(U, (int, float)) and U == 0):
        value = value + U * (K - 0.5 * quartic(_N, _K) + 0.125 * quartic(_K, _D))
    if not (isinstance(eta, (int, float)) and eta == 0):
        value = value + eta * (2.0 * N + E + 0.5 * (quartic(_N, _E) + quartic(_N, _D)) + 0.125 * quartic(_E, _D))
    return jnp.sum(value)


def liouvillian_pair(
    mu_a: Array,
    S_a: Array,
    mu_b: Array,
    S_b: Array,
    *,
    U: float | Array = 0.0,
    Delta: float | Array = 0.0,
    G_re: float | Array = 0.0,
    G_im: float | Array = 0.0,
    gamma: float | Array = 0.0,
    eta: float | Array = 0.0,
    hop_edges: Array | None = None,
    J_hop: float | Array = 0.0,
    nonlocal_edges: Array | None = None,
    kappa: float | Array = 0.0,
    hilbert_schmidt: bool = False,
    peak_normalized: bool = False,
) -> Array:
    r"""Exact holomorphic Lindblad matrix element $\int \mathcal{N}_a \mathcal{L}_W[\mathcal{N}_b]\,\mathrm{d}^{2M}\boldsymbol{\xi}$ of two components.

    The covariances and the options `hilbert_schmidt` and `peak_normalized` are those of `pair_overlap`.
    Blocks take $O(M + |E|)$ operations. The generator has the terms of `models.wigner_vmg.KerrLatticeSpec`:
    detuning `Delta`, two-boson drive `G_re + 1j * G_im`, Kerr term `U`, losses `gamma` (one number or one
    per mode) and `eta`, hopping `J_hop` on `hop_edges`, and the jumps $\sqrt{\kappa}(\hat{a}_i + \hat{a}_j)$
    on `nonlocal_edges`. Edges have the shape `(E, 2)`.
    """
    # Under the product of both Gaussians, xi and the derivative of the second one have these moments.
    inverse = _inverse(S_a + S_b)
    gain = S_a @ inverse
    derivative = _apply(inverse, mu_b - mu_a)
    position = mu_a + _apply(S_a, derivative)
    m = jnp.concatenate([position.reshape((-1, 2)), derivative.reshape((-1, 2))], axis=1)
    C = jnp.block([[S_a - gain @ S_a, -gain], [-gain.mT, -inverse]])
    M, dense = len(m), S_a.ndim == 2
    if dense:
        C = C.reshape((2, M, 2, 2, M, 2)).transpose((1, 0, 2, 4, 3, 5)).reshape((M, 4, M, 4))

    def between(edges: Array) -> Array:
        """Second moments `(E, 4, 4)` of the two modes of each bond; the modes of blocks are independent."""
        i, j = edges[:, 0], edges[:, 1]
        second = m[i][:, :, None] * m[j][:, None, :]
        return second + C[i, :, j, :] if dense else second

    gamma = jnp.broadcast_to(jnp.asarray(gamma, jnp.float64), (M,))
    if nonlocal_edges is not None:
        gamma = gamma.at[nonlocal_edges.ravel()].add(kappa)
    local = C[jnp.arange(M), :, jnp.arange(M), :] if dense else C
    value = _local_generator(m, local, U=U, Delta=Delta, G_re=G_re, G_im=G_im, gamma=gamma, eta=eta)
    if hop_edges is not None:
        w = between(hop_edges)
        value = value - J_hop * jnp.sum(w[:, 0, 3] + w[:, 3, 0] - w[:, 1, 2] - w[:, 2, 1])
    if nonlocal_edges is not None:
        w = between(nonlocal_edges)
        cross = w[:, 0, 2] + w[:, 2, 0] + w[:, 1, 3] + w[:, 3, 1] + w[:, 2, 2] + w[:, 3, 3]
        value = value + 0.5 * kappa * jnp.sum(cross)
    options = {"hilbert_schmidt": hilbert_schmidt, "peak_normalized": peak_normalized}
    return pair_overlap(mu_a, S_a, mu_b, S_b, **options) * value


pair_overlap_block = pair_overlap_dense = pair_overlap
"""`pair_overlap` under the names that the benchmark records use for the two forms of the covariance."""

liouvillian_pair_holomorphic_block = liouvillian_pair_holomorphic_dense = liouvillian_pair
"""`liouvillian_pair` under the names that the benchmark records use for the two forms of the covariance."""


# ---------------------------------------------------------------------------
# Gaussian CPTP channels (shared primitive for open Gaussian circuits)
# ---------------------------------------------------------------------------


def gaussian_cptp_channel(mu: Array, Sigma: Array, X: Array, Y: Array) -> tuple[Array, Array]:
    r"""Apply a Gaussian completely positive trace-preserving (CPTP) channel.

    Maps Gaussian moments $(\boldsymbol{\mu}, \Sigma) \mapsto (X \boldsymbol{\mu}, X \Sigma X^{\mathsf{T}} + Y)$
    where $Y + \tfrac{i}{2}(\Omega - X\Omega X^{\mathsf{T}}) \succeq 0$ ensures complete positivity.

    Parameters
    ----------
    mu : Array
        Mean vector of shape `(..., 2M)`.
    Sigma : Array
        Covariance matrix of shape `(..., 2M, 2M)`.
    X : Array
        Linear scaling/symplectic contraction matrix of shape `(2M, 2M)`.
    Y : Array
        Symmetric additive noise covariance of shape `(2M, 2M)`.

    Returns
    -------
    tuple[Array, Array]
        Updated `(mu_out, Sigma_out)`. Handles real and complex `mu` directly.
    """
    X, Y, S = (jnp.asarray(a, jnp.float64) for a in (X, Y, Sigma))
    S = X @ S @ X.T + Y
    return jnp.einsum("ij,...j->...i", X, _double(mu)), 0.5 * (S + S.mT)


def rotation_symplectic(theta: float | Array) -> Array:
    r"""Single-mode phase-space rotation symplectic $R(\theta) = \begin{pmatrix}\cos\theta & -\sin\theta \\ \sin\theta & \cos\theta\end{pmatrix}$."""
    theta = jnp.asarray(theta, jnp.float64)
    c, s = jnp.cos(theta), jnp.sin(theta)
    return _matrix([[c, -s], [s, c]])


def beamsplitter_symplectic(theta: float | Array, phi: float | Array = 0.0) -> Array:
    r"""Two-mode beam-splitter symplectic $\mathrm{BS}(\theta, \phi)$ in interleaved $(q_1, p_1, q_2, p_2)$ order."""
    theta = jnp.asarray(theta, jnp.float64)
    transmitted, reflected = jnp.cos(theta) * jnp.eye(2), jnp.sin(theta) * rotation_symplectic(phi)
    return jnp.block([[transmitted, -reflected.T], [reflected, transmitted]])


def cz_symplectic(g: float | Array = 1.0) -> Array:
    r"""Two-mode CV $\mathrm{CZ}(g) = \exp(i g \hat{q}_1 \hat{q}_2)$ symplectic in interleaved $(q_1, p_1, q_2, p_2)$ order."""
    return _matrix([[1, 0, 0, 0], [0, 1, g, 0], [0, 0, 1, 0], [g, 0, 0, 1]])


def phase_gate_symplectic(s: float | Array = 1.0) -> Array:
    r"""Single-mode CV quadratic phase gate $P(s) = \exp(\frac{i}{2} s \hat{q}^2)$ symplectic $\begin{pmatrix}1 & 0 \\ s & 1\end{pmatrix}$."""
    return _matrix([[1, 0], [s, 1]])


def loss_channel(
    eta: float | Sequence[float] | Array,
    n_modes: int | None = None,
    *,
    hbar: float = 1.0,
) -> tuple[Array, Array]:
    r"""Pure-loss Gaussian CPTP matrices `(X, Y)` for `gaussian_cptp_channel` (`2103.05530` Eq. 65).

    `eta` is one transmissivity for all `n_modes` modes (by default one mode), or a sequence with one
    transmissivity per mode.
    """
    eta = jnp.asarray(eta, jnp.float64)
    if eta.ndim == 0:
        eta = jnp.full(1 if n_modes is None else n_modes, eta)
    elif eta.shape != (eta.size if n_modes is None else n_modes,):
        raise ValueError(f"Expected one transmissivity per mode, got shape {eta.shape} for n_modes={n_modes}.")
    eta = jnp.repeat(eta, 2)
    return jnp.diag(jnp.sqrt(eta)), jnp.diag(0.5 * hbar * (1.0 - eta))


# ---------------------------------------------------------------------------
# LCG bosonic-qubit primitives: tensor product, pruning, homodyne, GKP/cat/Fock
# (Bourassa et al., PRX Quantum 2, 040315 (2021), arXiv:2103.05530)
# ---------------------------------------------------------------------------


def lcg_kron(
    c1: Array,
    mu1: Array,
    S1: Array,
    c2: Array,
    mu2: Array,
    S2: Array,
) -> tuple[Array, Array, Array]:
    r"""Tensor product of two multi-mode LCG Wigner states (`2103.05530` Sec. VI.A).

    Forms outer-product weights $c_{ij} = c^{(1)}_i c^{(2)}_j$, concatenated complex
    means $(\boldsymbol{\mu}^{(1)}_i, \boldsymbol{\mu}^{(2)}_j)$, and block-diagonal
    covariances $\Sigma^{(1)} \oplus \Sigma^{(2)}$. Two shared covariances give the shared
    covariance `(2(M1 + M2), 2(M1 + M2))`; otherwise each of the `N1 * N2` components has its own.
    """
    c1, c2, mu1, mu2 = _double(c1), _double(c2), jnp.asarray(mu1), jnp.asarray(mu2)
    S1, S2 = jnp.asarray(S1, jnp.float64), jnp.asarray(S2, jnp.float64)
    n1, n2 = len(c1), len(c2)
    c = (c1[:, None] * c2).ravel()
    mu = jnp.concatenate([jnp.repeat(mu1, n2, axis=0), jnp.tile(mu2, (n1, 1))], axis=1)
    if S1.ndim == S2.ndim == 2:
        return c, mu, jax.scipy.linalg.block_diag(S1, S2)
    S1 = jnp.broadcast_to(S1, (n1, *S1.shape[-2:]))
    S2 = jnp.broadcast_to(S2, (n2, *S2.shape[-2:]))
    S = jax.vmap(jax.scipy.linalg.block_diag)(jnp.repeat(S1, n2, axis=0), jnp.tile(S2, (n1, 1, 1)))
    return c, mu, S


def lcg_prune(
    c: Array,
    mu: Array,
    Sigma: Array,
    *,
    tol: float = 1e-10,
    relative: bool = True,
) -> tuple[Array, Array, Array]:
    r"""Drop LCG components with negligible weight $|c_i| \le \mathrm{tol}$.

    When `relative=True` (default), compares $|c_i| > \mathrm{tol} \cdot \max_j |c_j|$.
    Always retains at least the maximum-weight component so the returned state is non-empty.
    """
    c, mu, S = np.asarray(c), np.asarray(mu), np.asarray(Sigma, dtype=np.float64)
    size = np.abs(c)
    keep = size > tol * (size.max() if relative else 1.0)
    if not keep.any():
        keep[np.argmax(size)] = True
    return _double(c[keep]), jnp.asarray(mu[keep]), jnp.asarray(S if S.ndim == 2 else S[keep])


def lcg_compress(
    c: Array,
    mu: Array,
    Sigma: Array,
    *,
    tol: float = 1e-10,
    merge_tol: float = 1e-8,
    relative: bool = True,
) -> tuple[Array, Array, Array]:
    r"""Merge identical-center/covariance LCG duplicates and prune negligible weights.

    Groups components whose complex centers $\boldsymbol{\mu}_i$ (and covariances
    $\Sigma_i$ when per-component) agree within `merge_tol`, sums their real or complex
    weights, and drops merged terms with negligible magnitude via `lcg_prune`.
    """
    c, mu, S = np.asarray(c), np.asarray(mu), np.asarray(Sigma, dtype=np.float64)
    shared = S.ndim == 2
    features = np.concatenate([mu.real, mu.imag, *([] if shared else [S.reshape((len(c), -1))])], axis=1)
    keys = np.round(features / merge_tol).astype(np.int64)
    _, group, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    order, first = np.argsort(group, kind="stable"), np.cumsum(counts) - counts

    def total(x: np.ndarray) -> np.ndarray:
        return np.add.reduceat(x[order], first, axis=0)

    if not shared:
        S = total(S) / counts[:, None, None]
    return lcg_prune(total(c), total(mu) / counts[:, None], S, tol=tol, relative=relative)


def _quadratures(indices: int | Sequence[int], dim: int) -> np.ndarray:
    """Measured quadratures as an index array, which must hold distinct numbers below `dim`."""
    b = np.atleast_1d(np.asarray(indices))
    if not b.size or b.min() < 0 or b.max() >= dim or len(np.unique(b)) < len(b):
        raise ValueError(f"meas_indices must be distinct numbers from 0 to {dim - 1}, got {indices}.")
    return b


def _measured_covariance(S: Array, b: np.ndarray, meas_cov: Array | None) -> Array:
    """Covariance `(..., |B|, |B|)` of the outcomes: that of the quadratures `b` plus the detector noise."""
    S_B = S[..., b[:, None], b]
    return S_B if meas_cov is None else S_B + jnp.asarray(meas_cov, jnp.float64)


def homodyne_marginal(
    x: Array,
    c: Array,
    mu: Array,
    Sigma: Array,
    meas_indices: int | Sequence[int],
    *,
    meas_cov: Array | None = None,
) -> Array:
    r"""Evaluate exact homodyne quadrature marginal probability density $p(\mathbf{x}_B)$ (`2103.05530` Eq. 10).

    For quadrature subset $B =$ `meas_indices` with optional additive detector noise
    covariance $\Sigma_{\mathrm{meas}}$, evaluates

    $$
    p(\mathbf{x}_B) = \mathrm{Re}\!\left[\sum_{m=1}^{N_{\mathrm{G}}}
      \frac{c_m}{(2\pi)^{|B|/2} \sqrt{\det S_m}}
      \exp\!\left(-\frac{1}{2}(\mathbf{x}_B - \boldsymbol{\mu}_{m,B})^{\mathsf{T}}
      S_m^{-1} (\mathbf{x}_B - \boldsymbol{\mu}_{m,B})\right)\right],
    $$

    where $S_m = \Sigma_{m,BB} + \Sigma_{\mathrm{meas}}$.

    Parameters
    ----------
    x : Array
        Query outcomes of shape `(..., |B|)` (or `(...)` when `|B| == 1`).
    c, mu, Sigma : Array
        LCG weights `(N_G,)`, complex means `(N_G, 2M)`, and dense shared `(2M, 2M)`
        or per-component `(N_G, 2M, 2M)` covariances.
    meas_indices : int or Sequence[int]
        Quadrature indices $B \subset \{0, \dots, 2M - 1\}$ in interleaved `(q_1, p_1, ...)` order.
    meas_cov : Array or None, optional
        Additive symmetric positive-semidefinite measurement covariance `(len(B), len(B))`.

    Returns
    -------
    Array
        Real marginal probability density at `x`.
    """
    x, mu, S = jnp.asarray(x, jnp.float64), jnp.asarray(mu), jnp.asarray(Sigma, jnp.float64)
    b = _quadratures(meas_indices, mu.shape[-1])
    if len(b) == 1 and (x.ndim == 0 or x.shape[-1] != 1):
        x = x[..., None]
    values = _density(x.reshape((-1, len(b))), _double(c), mu[:, b], _measured_covariance(S, b, meas_cov))
    return values.reshape(x.shape[:-1])


def _posterior_weights(c: Array, log_g: Array) -> tuple[Array, Array]:
    r"""Normalized weights $\propto c_m g_m$ and their sum before the normalization, without underflow of the $g_m$."""
    shift = jnp.max(log_g.real)
    weights = c * jnp.exp(log_g - shift)
    total = jnp.sum(weights).real
    return weights / jnp.where(jnp.abs(total) > 1e-300, total, 1.0), total * jnp.exp(shift)


def homodyne_conditional(
    outcomes: Array | float,
    c: Array,
    mu: Array,
    Sigma: Array,
    meas_indices: int | Sequence[int],
    *,
    keep_indices: Sequence[int] | None = None,
    meas_cov: Array | None = None,
) -> tuple[Array, Array, Array, Array]:
    r"""Exact Gaussian homodyne conditional state update (`2103.05530` Eqs. 11–14).

    Conditions an LCG state $(c, \boldsymbol{\mu}, \Sigma)$ on observing quadrature
    outcomes $\mathbf{r}_B$ on indices $B =$ `meas_indices` (with optional detector
    noise covariance $\Sigma_{\mathrm{meas}}$) and retains quadratures $A =$ `keep_indices`
    (by default, all quadratures belonging to the unmeasured modes):

    $$
    \tilde{\Sigma}_{m,AA} = \Sigma_{m,AA} - \Sigma_{m,AB} S_m^{-1} \Sigma_{m,BA},
    \qquad
    \tilde{\boldsymbol{\mu}}_{m,A} = \boldsymbol{\mu}_{m,A}
      + \Sigma_{m,AB} S_m^{-1} (\mathbf{r}_B - \boldsymbol{\mu}_{m,B}),
    $$

    with log-stabilized renormalized weights $\tilde{c}_m = c_m \mathcal{N}(\mathbf{r}_B; \boldsymbol{\mu}_{m,B}, S_m) / p(\mathbf{r}_B)$,
    where $S_m = \Sigma_{m,BB} + \Sigma_{\mathrm{meas}}$.

    Returns
    -------
    tuple[Array, Array, Array, Array]
        `(c_cond, mu_cond, Sigma_cond, prob)` where `prob` is the outcome probability
        density $p(\mathbf{r}_B)$. A covariance shared by all components stays shared.
    """
    mu, S = jnp.asarray(mu), jnp.asarray(Sigma, jnp.float64)
    dim = mu.shape[-1]
    b = _quadratures(meas_indices, dim)
    if keep_indices is None:
        keep_indices = [k for k in range(dim) if k // 2 not in b // 2]
    a = np.asarray(keep_indices, dtype=int)
    r = jnp.atleast_1d(jnp.asarray(outcomes, jnp.float64))
    if r.shape != b.shape:
        raise ValueError(f"Expected outcomes of shape {b.shape}, got {r.shape}.")

    def condition(mu: Array, S: Array) -> tuple[Array, Array, Array]:
        logdet, y, T = _whiten(_measured_covariance(S, b, meas_cov), r - mu[b], S[a[:, None], b])
        log_g = -0.5 * (len(b) * math.log(2.0 * math.pi) + logdet + y @ y)
        return mu[a] + T @ y, S[a[:, None], a] - T @ T.T, log_g

    each = None if S.ndim == 2 else 0
    mu_cond, S_cond, log_g = jax.vmap(condition, in_axes=(0, each), out_axes=(0, each, 0))(mu, S)
    c_cond, prob = _posterior_weights(_double(c), log_g)
    return c_cond, mu_cond, S_cond, prob


@partial(jax.jit, static_argnames=("chunk_size", "even_parity"))
def wigner_grid_eval(
    xs: Array,
    ps: Array,
    c: Array,
    mu: Array,
    cov: Array,
    *,
    chunk_size: int = 256,
    even_parity: bool = False,
) -> Array:
    r"""Evaluate a 1-mode LCG Wigner function on the `(len(ps), len(xs))` mesh `(xs, ps)`.

    `cov` is one shared `(2, 2)` covariance or `(N_G, 2, 2)`. At most `chunk_size` points are
    evaluated at once, which bounds the memory on fine grids. Real `c` and `mu`, as for GKP states,
    take real arithmetic, which is several times faster.
    """
    points = _double(jnp.stack(jnp.meshgrid(jnp.asarray(xs), jnp.asarray(ps)), axis=-1))
    c, mu, S = _double(c), _double(mu), jnp.asarray(cov, jnp.float64)

    def value(xi: Array) -> Array:
        return _density(xi[None], c, mu, S, even_parity=even_parity)[0]

    flat = points.reshape((-1, 2))
    return jax.lax.map(value, flat, batch_size=min(chunk_size, len(flat))).reshape(points.shape[:-1])


@partial(jax.jit, static_argnames=("n_samples", "batch_size", "max_rounds", "return_count"))
def sample_homodyne_1d(
    key: Array,
    c: Array,
    mu_1d: Array,
    var_1d: Array | float,
    *,
    n_samples: int = 1,
    meas_var: float = 0.0,
    batch_size: int | None = None,
    max_rounds: int = 1000,
    return_count: bool = False,
) -> Array | tuple[Array, Array]:
    r"""Algorithm 1 rejection sampler for 1D homodyne measurement outcomes of an LCG state (`2103.05530`).

    Draws `n_samples` exact samples from the real marginal density
    $p(x) = \mathrm{Re}\sum_m c_m \mathcal{N}(x; \mu_m, \sigma_m^2)$ using the
    exact Gaussian mixture envelope $g(x) = \sum_{m \in \mathcal{E}} \tilde{c}_m \mathcal{N}(x; \mathrm{Re}\,\mu_m, \sigma_m^2)$
    with $\tilde{c}_m = |c_m|\exp\bigl(\tfrac{1}{2}(\mathrm{Im}\,\mu_m)^2 / \sigma_m^2\bigr)$
    (omitting strictly non-positive real-centered negative-weight components).
    The means `mu_1d` `(N_G,)` and variances `var_1d`, one number or `(N_G,)`, are those of the measured
    quadrature $k$, `mu[:, k]` and `Sigma[..., k, k]`, and `meas_var` is the variance of the detector noise.

    If `max_rounds` is reached before `n_samples` proposals are accepted, any
    unfilled tail slots remain `NaN` rather than zero. Pass `return_count=True`
    to receive `(samples, accepted_count)` and detect exhaustion explicitly.
    """
    if n_samples < 0:
        raise ValueError(f"n_samples must be >= 0, got {n_samples}.")
    c, mu = _double(c), _double(mu_1d)
    var = jnp.broadcast_to(jnp.asarray(var_1d, jnp.float64) + meas_var, mu.shape)
    std = jnp.sqrt(var)
    in_envelope = (jnp.abs(mu.imag) >= 1e-13) | (c.real >= 0.0)
    envelope = jnp.where(in_envelope, jnp.abs(c) * jnp.exp(0.5 * mu.imag**2 / var), 0.0)
    batch = max(256, 4 * n_samples) if batch_size is None else max(1, batch_size)

    def density(weights: Array, centers: Array, x: Array) -> Array:
        distance = x - centers[:, None]
        return jnp.sum((weights / std)[:, None] * jnp.exp(-0.5 * distance * distance / var[:, None]), axis=0).real

    def unfinished(carry):
        _, _, count, rounds = carry
        return (count < n_samples) & (rounds < max_rounds)

    def draw(carry):
        key, samples, count, rounds = carry
        key, k_component, k_normal, k_uniform = jax.random.split(key, 4)
        component = jax.random.categorical(k_component, jnp.log(envelope), shape=(batch,))
        x = mu.real[component] + std[component] * jax.random.normal(k_normal, (batch,), jnp.float64)
        height = jax.random.uniform(k_uniform, (batch,), jnp.float64) * density(envelope, mu.real, x)
        accept = height <= density(c, mu, x)
        slot = jnp.where(accept, count + jnp.cumsum(accept) - 1, n_samples)
        samples = samples.at[slot].set(x, mode="drop")
        return key, samples, jnp.minimum(count + jnp.sum(accept), n_samples), rounds + 1

    start = key, jnp.full(n_samples, jnp.nan, jnp.float64), jnp.asarray(0), 0
    _, samples, count, _ = jax.lax.while_loop(unfinished, draw, start)
    return (samples, count) if return_count else samples


def _square_wave(var: Array, spacing: float, n_terms: int | None) -> tuple[Array, Array]:
    r"""Frequencies `(K,)` of the even bins as a function of the position, and their amplitudes for variances `var`."""
    var = jnp.asarray(var, jnp.float64)
    if n_terms is None:
        narrowest = max(float(np.min(np.asarray(var))), 1e-6)
        n_terms = max(14, math.ceil(math.sqrt(74.0 / narrowest) * spacing / (2.0 * math.pi)))
    odd = 2.0 * jnp.arange(n_terms) + 1.0
    omega = odd * math.pi / spacing
    signs = (-1.0) ** jnp.arange(n_terms)
    return omega, (2.0 / math.pi) * signs / odd * jnp.exp(-0.5 * var[..., None] * omega * omega)


def gkp_bin_probability(
    c: Array,
    mu_1d: Array,
    var_1d: Array | float,
    *,
    spacing: float = math.sqrt(math.pi),
    n_terms: int | None = None,
) -> Array:
    r"""Exact periodic GKP even-bin probability via analytic Fourier–Gaussian convolution (`2103.05530`).

    Integrates the 1D quadrature marginal $p(x) = \mathrm{Re}\sum_m c_m \mathcal{N}(x; \mu_m, \sigma_m^2)$
    over the even GKP bins $\bigcup_{n \in \mathbb{Z}} [(2n - \tfrac{1}{2}) s,\, (2n + \tfrac{1}{2}) s]$
    with grid spacing $s =$ `spacing` ($\sqrt{\pi}$ for square-lattice GKP at $\hbar = 1$):

    $$
    P_{\mathrm{even}} = \mathrm{Re}\!\left[
      \frac{1}{2} \sum_m c_m
      + \frac{2}{\pi} \sum_{k=0}^{K-1} \frac{(-1)^k}{2k + 1}
        \sum_m c_m \exp\!\left(-\frac{1}{2} \omega_k^2 \sigma_m^2\right) \cos(\omega_k \mu_m)
    \right],
    \qquad \omega_k = \frac{(2k + 1)\pi}{s}.
    $$

    The corresponding logical Pauli expectation is $\langle \bar{Z} \rangle = 2 P_{\mathrm{even}} - 1$.
    """
    c = _double(c)
    omega, amplitudes = _square_wave(var_1d, spacing, n_terms)
    waves = amplitudes * jnp.cos(_double(mu_1d)[:, None] * omega)
    return (0.5 * jnp.sum(c) + jnp.sum(c @ waves)).real


def gkp_bin_probability_given(
    outcomes: Array,
    c: Array,
    mu: Array,
    Sigma: Array,
    *,
    spacing: float = math.sqrt(math.pi),
    n_terms: int | None = None,
) -> np.ndarray:
    r"""`gkp_bin_probability` of one quadrature for each of the `outcomes` `(S,)` of another one that commutes with it.

    `mu` `(N_G, 2)` holds the centers along the first and the measured quadrature, and all components share the
    covariance `Sigma` `(2, 2)`. After the outcome $r$, component $i$ has the weight
    $\propto c_i \mathcal{N}(r; \mu_{i2}, \Sigma_{22})$, the mean $\mu_{i1} + \gamma (r - \mu_{i2})$ with
    $\gamma = \Sigma_{12} / \Sigma_{22}$ and the variance $\Sigma_{11} - \gamma \Sigma_{12}$. The components are first
    summed over equal $\mu_{i2}$, of which there are often few, so that no array has the shape `(S, N_G)`. This runs in
    NumPy, because the number of different $\mu_{i2}$ sets the shapes.
    """
    r, c, mu, S = np.asarray(outcomes, np.float64)[:, None], np.asarray(c), np.asarray(mu), np.asarray(Sigma)
    _, group, counts = np.unique(np.round(mu[:, 1], 8), return_inverse=True, return_counts=True)
    order, first = np.argsort(group, kind="stable"), np.cumsum(counts) - counts
    c, mu = c[order], mu[order]
    gain = S[0, 1] / S[1, 1]
    omega, amplitudes = map(np.asarray, _square_wave(S[0, 0] - gain * S[0, 1], spacing, n_terms))
    angles = (mu[:, 0] - gain * mu[:, 1])[:, None] * omega
    cosines, sines = (np.add.reduceat(c[:, None] * wave(angles), first) for wave in (np.cos, np.sin))
    log_g = -0.5 * (r - mu[first, 1]) ** 2 / S[1, 1]
    g = np.exp(log_g - log_g.real.max(axis=1, keepdims=True))
    waves = (g @ cosines) * np.cos(gain * r * omega) - (g @ sines) * np.sin(gain * r * omega)
    return 0.5 + (waves @ amplitudes).real / (g @ np.add.reduceat(c, first)).real


def cat_lcg_params(
    alpha: complex | float,
    parity: int = 1,
) -> tuple[Array, Array, Array]:
    r"""Exact 4-component complex-center LCG for cat state $|\mathrm{cat}_\pm(\alpha)\rangle$ (`2103.05530` Eq. 27).

    Returns `(c, mu, Sigma)` with shared vacuum covariance $\Sigma = \tfrac{1}{2} I_2$
    for $|\psi\rangle \propto |\alpha\rangle + \mathrm{parity}\, |-\alpha\rangle$ (`parity` $\in \{+1, -1\}$).
    """
    if parity not in (1, -1):
        raise ValueError(f"parity must be +1 or -1, got {parity!r}.")
    alpha = complex(alpha)
    overlap = parity * math.exp(-2.0 * abs(alpha) ** 2)
    c = 0.5 / (1.0 + overlap) * jnp.array([1.0, 1.0, overlap, overlap])
    center = math.sqrt(2.0) * np.array([alpha.real, alpha.imag])
    fringe = 1j * math.sqrt(2.0) * np.array([alpha.imag, -alpha.real])
    return c, jnp.array([center, -center, fringe, -fringe]), 0.5 * jnp.eye(2)


def fock_lcg_params(
    n: int,
    *,
    r: float | None = None,
) -> tuple[Array, Array, Array]:
    r"""$(n + 1)$-component thermal-Gaussian LCG for Fock state $|n\rangle\langle n|$ (`2103.05530` Eq. 64).

    Represents $|n\rangle\langle n|$ as a signed linear combination of $n + 1$ zero-mean
    isotropic thermal Gaussians with variances $\sigma_m^2 = \tfrac{1}{2}\frac{1 + x_m}{1 - x_m}$,
    $x_m = (n - m) r^2$, which becomes exact as $r \to 0^+$ (with $n r^2 < 1$).
    Returns `(c, mu, Sigmas)` with per-component `Sigmas` of shape `(n + 1, 2, 2)`.

    The sum is an $n$-th forward difference in $r^2$. Its truncation error in the Wigner
    function is about $0.32\, n (n + 1)\, r^2$, while the weights grow as $r^{-2n}$ and
    lose about $0.3\, \epsilon \sum_m |c_m|$ to cancellation in double precision
    ($\epsilon = 2.2 \times 10^{-16}$). The default $r = \epsilon^{1/(2n+2)}$ balances the
    two, so the accuracy is limited to about $\epsilon^{1/(n+1)}$. Measured maximum error
    of $W(q, p)$ on $|q|, |p| \le 4$ at the default `r`:

    | $n$ | 1 | 2 | 3 | 4 | 5 | 6 |
    |---|---|---|---|---|---|---|
    | default `r` | 1.2e-4 | 2.5e-3 | 1.1e-2 | 2.7e-2 | 5.0e-2 | 7.6e-2 |
    | error | 2e-8 | 1e-5 | 5e-4 | 5e-3 | 2e-2 | 7e-2 |

    A smaller `r` does not improve these by more than a factor of two; for $n \ge 5$ no `r`
    reaches $10^{-2}$ in double precision.
    """
    if n < 0:
        raise ValueError(f"Fock number n must be >= 0, got {n!r}.")
    if r is None:
        r = float(np.finfo(np.float64).eps) ** (1.0 / (2 * n + 2))
    if n > 0 and not (r > 0.0 and n * r**2 < 1.0):
        raise ValueError(f"Require 0 < r < 1/sqrt(n) for Fock LCG; got n={n}, r={r}.")
    m = np.arange(n + 1)
    x = (n - m) * r**2
    c = (-1.0) ** (n - m) * np.array([math.comb(n, k) for k in range(n + 1)]) * (1.0 - n * r**2) / (1.0 - x)
    variances = 0.5 * (1.0 + x) / (1.0 - x)
    return jnp.asarray(c / c.sum()), jnp.zeros((n + 1, 2)), jnp.asarray(variances[:, None, None] * np.eye(2))


def gkp_lcg_params(
    delta: float,
    *,
    n_peaks: int | None = None,
    theta: float = 0.0,
    phi: float = 0.0,
    weight_tol: float = 1e-10,
) -> tuple[Array, Array, Array]:
    r"""Finite-energy square-lattice GKP state in real-weight LCG form (`2103.05530` Eq. 17 & App. B).

    Constructs $|\psi_\Delta\rangle \propto e^{-\Delta^2 \hat{n}}
    \big(\cos(\theta/2)|0_{\mathrm{GKP}}\rangle + e^{-i\phi}\sin(\theta/2)|1_{\mathrm{GKP}}\rangle\big)$
    with envelope parameter $\varepsilon = \Delta^2$ (`delta` $= \Delta > 0$, squeezing
    $-10\log_{10}(\Delta^2)\,\mathrm{dB}$) and shared isotropic covariance
    $\Sigma = \tfrac{1}{2}\tanh(\Delta^2) I_2$.

    Parameters
    ----------
    delta : float
        Finite-energy envelope parameter $\Delta > 0$ ($\varepsilon = \Delta^2$).
    n_peaks : int or None, optional
        Half-width of the integer lattice $(k, l) \in [-n_{\mathrm{peaks}}, n_{\mathrm{peaks}}]^2$.
        When `None`, automatically chosen from `delta` and `weight_tol`.
    theta, phi : float, optional
        Logical Bloch angles (`theta=0` is $|0_{\mathrm{GKP}}\rangle$, `theta=pi` is
        $|1_{\mathrm{GKP}}\rangle$, `theta=pi/2, phi=0` is $|+_{\mathrm{GKP}}\rangle$).
    weight_tol : float, optional
        Relative pruning threshold for exponentially suppressed outer peaks.

    Returns
    -------
    tuple[Array, Array, Array]
        `(c, mu, Sigma)` with shared `(2, 2)` covariance `Sigma`.
    """
    if delta <= 0.0:
        raise ValueError(f"GKP envelope parameter delta must be > 0, got {delta!r}.")
    eps = delta * delta
    t, step = math.tanh(eps), 0.5 * math.sqrt(math.pi)
    if n_peaks is None:
        reach = math.sqrt(-math.log(max(weight_tol, 1e-14)) / t) / step
        n_peaks = max(10, min(40, math.ceil(reach)))
    k, l = (x.ravel() for x in np.mgrid[-n_peaks : n_peaks + 1, -n_peaks : n_peaks + 1])
    # Weights of the ideal state at the points (k, l) sqrt(pi) / 2: one where k and l are even, a Bloch component elsewhere.
    x, y, z = math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta)
    odd_k, odd_l = k % 2 == 1, l % 2 == 1
    c = np.select(
        [~odd_k & ~odd_l, ~odd_k, ~odd_l],
        [1.0, np.where(k % 4 == 0, z, -z), np.where(l % 4 == 0, x, -x)],
        np.where(k % 4 == l % 4, -y, y),
    )
    mu = step * np.stack([k, l], axis=-1)
    present = np.abs(c) > 1e-14
    c, mu = c[present] * np.exp(-t * np.sum(mu[present] ** 2, axis=-1)), mu[present]
    if weight_tol > 0.0:
        large = np.abs(c) > weight_tol * np.abs(c).max()
        c, mu = c[large], mu[large]
    return jnp.asarray(c / c.sum()), jnp.asarray(mu / math.cosh(eps)), 0.5 * t * jnp.eye(2)


__all__ = [
    "beamsplitter_symplectic",
    "blocks_to_dense",
    "cat_lcg_params",
    "cholesky_covariance",
    "cz_symplectic",
    "fock_lcg_params",
    "gaussian_cptp_channel",
    "gkp_bin_probability",
    "gkp_bin_probability_given",
    "gkp_lcg_params",
    "homodyne_conditional",
    "homodyne_marginal",
    "lcg_compress",
    "lcg_kron",
    "lcg_prune",
    "liouvillian_pair",
    "liouvillian_pair_holomorphic_block",
    "liouvillian_pair_holomorphic_dense",
    "log_overlap",
    "loss_channel",
    "pair_overlap",
    "pair_overlap_block",
    "pair_overlap_dense",
    "peak_beta_shift",
    "phase_gate_symplectic",
    "rotation_symplectic",
    "sample_homodyne_1d",
    "squeezed_covariance_blocks",
    "squeezed_covariance_cartesian",
    "wigner_eval",
    "wigner_grid_eval",
    "wigner_observables",
]
