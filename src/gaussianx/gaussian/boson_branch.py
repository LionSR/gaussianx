r"""Vacuum propagation by a constant real quadratic Hamiltonian in Bargmann coordinates."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array, lax
from jax.scipy.linalg import expm

from .. import dynamics
from . import metaplectic, overlap


class BargmannBranch(NamedTuple):
    r"""Coefficients of $\exp(c+u^T a^\dagger+a^{\dagger T}Za^\dagger/2)|0\rangle$."""

    Z: Array
    u: Array
    c: Array


def _generator(H, t):
    # Batched specialization of metaplectic_from_generator, in (action,x,p,1).
    dtype = jnp.result_type(*H, t, 1.0)
    if not jnp.issubdtype(dtype, jnp.floating):
        raise TypeError("Real Hamiltonian and times required")
    e, A, B, f = jax.tree.map(lambda x: jnp.asarray(x, dtype), tuple(H))
    if A.ndim < 2:
        raise ValueError("A must have two trailing mode axes")
    n = A.shape[-1]
    if (
        A.shape[-2:] != (n, n)
        or B.shape[-2:] != (n, n)
        or f.shape[-1:] != (n,)
        or not n
    ):
        raise ValueError("Expected A,B (...,n,n), f (...,n) with n > 0")
    batch = jnp.broadcast_shapes(e.shape, A.shape[:-2], B.shape[:-2], f.shape[:-1])
    G = jnp.zeros(batch + (2 * n + 2, 2 * n + 2), dtype)
    x, p = slice(1, n + 1), slice(n + 1, 2 * n + 1)
    G = G.at[..., x, p].set(A - B).at[..., p, x].set(-A - B)
    G = G.at[..., 0, x].set(f).at[..., p, -1].set(-2 * f)
    return G, e, A, B


def _affine_expm(X):
    # JAX 0.12.1 floors the log2 scale; Padé errors near twice the
    # threshold can swamp a small vacuum phase after many rotations.
    # Use a common ceil scale so the batch can share the squaring loop.
    bound = 4.0 if X.dtype == jnp.float64 else 2.0
    norm = jnp.max(jnp.linalg.norm(X, ord=1, axis=(-2, -1)))
    k = lax.stop_gradient(jnp.ceil(jnp.log2(jnp.maximum(1.0, norm / bound))))
    E = expm(X / jnp.exp2(k), max_squarings=0)

    def square(i, M):
        return lax.cond(i < k, lambda Y: Y @ Y, lambda Y: Y, M)

    # Static bound for reverse AD. Fail closed beyond the scale budget.
    result = lax.fori_loop(0, 16, square, E)
    return jnp.where(k <= 16, result, jnp.nan)


def _squeeze(C, D):
    # Time reversal (real coefficients): C^T=C, D^dagger=-D.
    Z = -jnp.linalg.solve(C, D)
    return (Z + Z.mT) / 2


def _lift(G, times):
    r"""Continuous argument of det C for sparse samples, by metaplectic doubling."""
    # ||exp(sK)-I||_2 <= exp(1/2)-1 < 1 on the initial segment.
    # K has equal induced 1- and infinity-norms for this real block form.
    K = G[..., 1:-1, 1:-1]
    norm = jnp.max(jnp.linalg.norm(K, ord=1, axis=(-2, -1)))
    k = jnp.ceil(jnp.log2(jnp.maximum(1.0, 2 * norm * jnp.max(jnp.abs(times)))))
    M = expm((times / jnp.exp2(k))[..., None, None] * K, max_squarings=0)
    C, _ = metaplectic._cd_complex_blocks(M)
    angle = overlap.continuous_logdet((C + C.mT) / 2).imag
    eye = jnp.eye(C.shape[-1], dtype=C.dtype)

    def double(carry):
        i, M, phase = carry
        Z = _squeeze(*metaplectic._cd_complex_blocks(M))
        # C(2s)=C(s)(I-Z(s)^2)C(s); both Cayley factors are accretive.
        correction = overlap.continuous_logdet(eye + Z) + overlap.continuous_logdet(
            eye - Z
        )
        return i - 1, M @ M, 2 * phase + correction.imag

    # A finite iteration budget also guards nonfinite inputs.
    steps = jnp.minimum(k, 64).astype(jnp.int32)
    phase = lax.while_loop(lambda carry: carry[0] > 0, double, (steps, M, angle))[2]
    return jnp.where(k <= 64, phase, jnp.nan)


def _sheet(principal, A, B, Z, G, times):
    r"""Integer winding of the trace-subtracted determinant, based at zero."""
    delta = jnp.diff(times, axis=0, prepend=0.0)
    gap = jnp.max(jnp.abs(delta))
    b = jnp.linalg.norm(B, axis=(-2, -1))
    a = jnp.linalg.norm(A, axis=(-2, -1))
    margin = 0.95 * jnp.pi
    small = gap * jnp.sqrt(B.shape[-1]) * b < margin
    # g=Re tr(B Z); ||Z||_2<1 and Riccati give |g'| <= 2 b(a+b).
    # The trapezoid error of a Lipschitz integrand is <= L*gap^2/4.
    # Use this only to select an integer, never to approximate the phase.
    smooth = gap**2 * b * (a + b) / 2 < margin

    def nearby(_):
        g = jnp.sum(B * Z.real, axis=(-2, -1))
        prev = jnp.concatenate((jnp.zeros_like(g[:1]), g[:-1]), axis=0)
        predict = jnp.where(small, 0.0, delta * (g + prev) / 2)
        jumps = jnp.diff(principal, axis=0, prepend=0.0)
        return jnp.cumsum(jnp.rint((predict - jumps) / (2 * jnp.pi)), axis=0)

    def sparse(_):
        target = _lift(G, times) - times * jnp.linalg.trace(A)
        return jnp.rint((target - principal) / (2 * jnp.pi))

    # Only the sheet index is discrete. Differentiate the final determinant,
    # not the classification or the doubling loop.
    return lax.stop_gradient(lax.cond(jnp.all(small | smooth), nearby, sparse, None))


def _extract(data, t, E):
    G, e, A, B = data
    tr = jnp.linalg.trace(A)
    C, D = metaplectic._cd_complex_blocks(E[..., 1:-1, 1:-1])
    Z = _squeeze(C, D)
    q, p = jnp.split(E[..., 1:-1, -1], 2, axis=-1)
    alpha = (q + 1j * p) / 2
    u = alpha - jnp.matvec(Z, alpha.conj())
    sign, log_abs = jnp.linalg.slogdet(C)
    # Remove the passive rotation before lifting. The remaining rate is
    # Re tr(B Z), bounded by sqrt(n) ||B||_F, independent of e and f.
    times = t.reshape((-1,) + (1,) * (G.ndim - 2))
    principal = jnp.angle(sign * jnp.exp(-1j * times * tr))
    turns = _sheet(principal, A, B, Z, G, times)
    angle = principal + 2 * jnp.pi * turns
    c = (
        -1j * (e * times + E[..., 0, -1] / 2)
        - (log_abs + 1j * angle + jnp.sum(alpha.conj() * u, axis=-1)) / 2
    )
    return BargmannBranch(Z, u, c)


@jax.jit
def vacuum_branch(H, times: Array) -> BargmannBranch:
    r"""Evolve the vacuum at arbitrary times, including negative or repeated times.

    Parameters
    ----------
    H : tuple
        Real $(e,A,B,f)$ for $H=e+f^T(a^\dagger+a)+a^{\dagger T}Aa+
        (a^{\dagger T}Ba^\dagger+\mathrm{h.c.})/2$. Symmetric $A,B$ of
        shape (..., n, n), vector $f$ (..., n), scalar $e$ (...,); leading
        axes broadcast. Symmetry is assumed, not checked.
    times : Array
        Nonempty shared 1D time array. Use x64 for dynamics.

    Returns
    -------
    BargmannBranch
        $(Z,u,c)$ with time first, then batch and trailing mode axes.
        $c$ is the continuous log vacuum amplitude, not a principal log.
    """
    data = _generator(H, times)
    G = data[0]
    t = jnp.asarray(times, G.dtype)
    if t.ndim != 1 or not t.size:
        raise ValueError("Expected a nonempty 1D time array")
    E = _affine_expm(t.reshape((-1,) + (1,) * G.ndim) * G)
    return _extract(data, t, E)


@partial(jax.jit, static_argnames=("count",))
def vacuum_grid(H, dt: Array, count: int) -> BargmannBranch:
    r"""Like vacuum_branch at $0,dt,\ldots,(\mathrm{count}-1)dt$; reuse one affine step.

    A scalar spacing and positive static count are required. If
    $|dt|\sqrt n\|B\|_F<0.95\pi$ for every branch, phase tracking needs
    no extra exponentials. A second bound based on the Riccati rate can
    also certify wider gaps. Otherwise a continuous doubling lift is used.
    """
    data = _generator(H, dt)
    G = data[0]
    dt = jnp.asarray(dt, G.dtype)
    if dt.ndim != 0 or count < 1:
        raise ValueError("Expected scalar dt and positive count")
    S = _affine_expm(dt * G)
    I = jnp.broadcast_to(jnp.eye(G.shape[-1], dtype=G.dtype), G.shape)
    _, E = dynamics.record_steps(
        lambda M, _: S @ M, I, jnp.zeros((count - 1, 1)), lambda M: M
    )
    return _extract(data, dt * jnp.arange(count, dtype=G.dtype), E)
