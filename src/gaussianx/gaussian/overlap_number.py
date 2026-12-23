r"""Total-number projections of pure Gaussian overlaps in Bargmann coordinates."""

import numbers
from functools import partial

import jax
import jax.numpy as jnp
from jax import Array, lax

from . import overlap


def bargmann_parameters(
    Delta_R: Array, Gamma_b: Array | None, phase: Array | float = 0.0
) -> tuple[Array, Array, Array]:
    r"""Convert normalized position-gauge moments to $(Z,u,c)$ for number overlaps.

    Parameters
    ----------
    Delta_R : Array
        Real blocked means $(q,p)$, shape `(..., 2*n)`, with $[x,p]=2i$.
    Gamma_b : Array or None
        Real pure covariance of shape `(..., 2*n, 2*n)`, or None for coherent.
        As in the overlap module, purity is assumed.
    phase : Array or float
        Explicit real ket angle in radians, with broadcastable batch axes.

    Returns
    -------
    tuple
        Symmetric pairing, linear source and continuous complex log vacuum
        amplitude. Leading axes broadcast; shared parameters need not be tiled.
    """
    dtype = jnp.result_type(Delta_R, phase, 0.0 if Gamma_b is None else Gamma_b, 1.0)
    if jnp.issubdtype(dtype, jnp.complexfloating):
        raise TypeError("Expected real moments and ket phase.")
    dr = jnp.asarray(Delta_R, dtype)
    if dr.ndim < 1 or dr.shape[-1] % 2:
        raise ValueError("Expected blocked Delta_R with trailing size 2*n.")
    q, p = jnp.split(dr, 2, axis=-1)
    n = q.shape[-1]
    alpha = (q + 1j * p) / 2
    if Gamma_b is None:
        c = 1j * phase - overlap._dot(alpha.conj(), alpha) / 2
        return jnp.zeros((n, n), alpha.dtype), alpha, c

    gb = jnp.asarray(Gamma_b, dtype)
    if gb.shape[-2:] != (2 * n, 2 * n):
        raise ValueError("Gamma_b must match Delta_R on both trailing axes.")
    width, log_x = overlap.complex_width(gb)
    eye = jnp.eye(n, dtype=width.dtype)
    M = (eye + width) / 2
    inv = jnp.linalg.solve(M, jnp.broadcast_to(eye, M.shape))
    Z = (inv + inv.mT) / 2 - eye
    u = alpha - jnp.matvec(Z, alpha.conj())
    # Vacuum bra: the transition x mean is u. Reuse the solve and the
    # continuous determinant gauge, never log an exponentiated overlap.
    zero = jnp.zeros_like(q)
    c = overlap.log_amplitude_from_widths(
        zero,
        zero,
        eye,
        0.0,
        q,
        p,
        width,
        log_x,
        phase_b=phase,
        M=M,
        shift=u - q / 2,
    )
    return Z, u, c


def _trace_powers(M, count):
    r"""Traces of M through M**count with only ceil(count/2)-1 products."""

    def contract(X, Y):
        return (X * Y.mT).sum(axis=(-2, -1))

    def step(W, _):
        V = W @ M
        # Consecutive powers give both tr(M^(2k-1)) and tr(M^(2k)).
        return V, jnp.stack((contract(W, V), contract(V, V)), axis=-1)

    first = jnp.linalg.trace(M)[..., None]
    if count == 1:
        return first
    head = jnp.concatenate((first, contract(M, M)[..., None]), axis=-1)
    if count == 2:
        return head
    _, tail = lax.scan(step, M, None, length=(count - 1) // 2)
    tail = jnp.moveaxis(tail, 0, -2).reshape((*M.shape[:-2], 2 * ((count - 1) // 2)))
    return jnp.concatenate((head, tail[..., : count - 2]), axis=-1)


def _log_weights(A, u, B, v, dmax):
    r"""Return $k[t^k]\log F(t)$ in increasing order starting at one."""
    dot = overlap._dot
    if dmax == 1:
        return dot(u, v)[..., None]
    M = A @ B
    h, g = jnp.matvec(B, u), jnp.matvec(A, v)
    pairs = dmax // 2

    def step(carry, _):
        # p = M^(k-1) u, q = (M.T)^(k-1) v.
        p, q = carry
        nxt = jnp.matvec(M, p), jnp.matvec(M.mT, q)
        return nxt, (dot(v, p), dot(h, p) + dot(g, q))

    (p, _), (odd, even) = lax.scan(step, (u, v), None, length=pairs)
    k = jnp.arange(1, pairs + 1)
    odd = (2 * k - 1) * jnp.moveaxis(odd, 0, -1)
    even = _trace_powers(M, pairs) + k * jnp.moveaxis(even, 0, -1)
    weights = jnp.stack((odd, even), axis=-1).reshape((*u.shape[:-1], 2 * pairs))
    if dmax % 2:
        last = dmax * dot(v, p)
        weights = jnp.concatenate((weights, last[..., None]), axis=-1)
    return weights


@jax.custom_jvp
def _exp_series(c, weights):
    r"""Triangular convolution from $F'=F(\log F)'$, in floating scale."""
    D = weights.shape[-1]
    # Newest first; unfilled entries are zero. Do not seed with exp(c):
    # even a normalized state can have an unrepresentably small vacuum.
    history = jnp.zeros_like(weights).at[..., 0].set(1)

    def step(carry, d):
        history, offset = carry
        x = overlap._dot(weights, history) / d
        # A common change of units cancels analytically, including in AD.
        # Keep small problems unscaled and avoid differentiating a norm at 0.
        peak = lax.stop_gradient(jnp.maximum(jnp.abs(x.real), jnp.abs(x.imag)))
        scale = jnp.where(peak > 256, peak, 1)
        offset = offset + jnp.log(scale)
        history = jnp.concatenate((x[..., None], history[..., :-1]), axis=-1)
        history = history / scale[..., None]
        return (history, offset), (history[..., 0], offset)

    _, (values, offsets) = lax.scan(step, (history, c.real), jnp.arange(1, D + 1))
    tail = jnp.moveaxis(values * jnp.exp(offsets + 1j * c.imag), 0, -1)
    return jnp.concatenate((jnp.exp(c)[..., None], tail), axis=-1)


@_exp_series.defjvp
def _exp_series_jvp(primals, tangents):
    # dF = F d(log F) as formal series. No derivatives of scale choices or
    # quadratic tape of history buffers in reverse mode.
    c, weights = primals
    dc, dw = tangents
    F = _exp_series(c, weights)
    D = weights.shape[-1]
    dlog = jnp.concatenate((dc[..., None], dw / jnp.arange(1, D + 1)), axis=-1)

    # Coefficient n of the product is F, reversed and shifted by n, times dlog. Blocks of 64
    # coefficients keep the memory linear in D. `jnp.convolve` is not an option: it needs cuDNN on a
    # CUDA GPU, which dropped Volta and older in 9.11, and is slow for a batch on a CPU.
    reverse = jnp.concatenate((F[..., ::-1], jnp.zeros_like(dw)), axis=-1)

    @jax.checkpoint
    def coefficient(n):
        return overlap._dot(lax.dynamic_slice_in_dim(reverse, D - n, D + 1, axis=-1), dlog)

    dF = lax.map(coefficient, jnp.arange(D + 1), batch_size=64)
    return F, jnp.moveaxis(dF, 0, -1)


@partial(jax.jit, static_argnames=("dmax",))
def number_overlaps(left: tuple, right: tuple, dmax: int) -> Array:
    r"""Return $\langle g_L|\Pi_d|g_R\rangle$ for all total numbers $0\le d\le d_{\max}$.

    Parameters
    ----------
    left, right : tuple
        Ket triples $(Z,u,c)$ of shapes `(..., n, n)`, `(..., n)`, `(...)` with
        broadcastable leading axes. Each represents
        $e^c\exp(\tfrac{1}{2} a^{\dagger T} Z a^\dagger + u^T a^\dagger)|0\rangle$.
        Supply symmetric (not Hermitian) $Z$ and the full complex log vacuum
        amplitude $c$. Only the left triple is conjugated, internally.
    dmax : int
        Nonnegative static cutoff, inclusive. Mark static in enclosing JITs.

    Returns
    -------
    Array
        Complex coefficients with final axis of length dmax + 1. No clipping,
        normalization or tail folding. For normalized identical inputs these
        are probabilities up to roundoff. Prefer x64 for oscillatory sums.

    Notes
    -----
    Expands $F(t)=\langle g_L|t^{\hat N}|g_R\rangle$ about zero; the finite
    coefficients are algebraic even without normalizability. With $D=d_{\max}$,
    work is $O(D n^3+D^2)$ and forward workspace $O(n^2+D)$ per batch item.
    """
    if isinstance(dmax, bool) or not isinstance(dmax, numbers.Integral):
        raise TypeError("dmax must be a non-boolean integer.")
    dmax = int(dmax)
    if dmax < 0:
        raise ValueError("dmax must be nonnegative.")
    dtype = jnp.result_type(*left, *right, 1j)
    A, u, a = (jnp.asarray(x, dtype).conj() for x in left)
    B, v, b = (jnp.asarray(x, dtype) for x in right)
    if u.ndim < 1 or u.shape[-1:] != v.shape[-1:]:
        raise ValueError("Sources must have the same trailing mode axis.")
    n = u.shape[-1]
    if A.shape[-2:] != (n, n) or B.shape[-2:] != (n, n):
        raise ValueError("Pairings must have trailing shape (n, n) matching sources.")
    batch = jnp.broadcast_shapes(
        A.shape[:-2], B.shape[:-2], u.shape[:-1], v.shape[:-1], a.shape, b.shape
    )
    c = jnp.broadcast_to(a + b, batch)
    if not dmax:
        return jnp.exp(c)[..., None]
    u, v = (jnp.broadcast_to(x, (*batch, n)) for x in (u, v))
    weights = _log_weights(A, u, B, v, dmax)
    return _exp_series(c, weights)
