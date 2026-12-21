r"""Conditional spin Gaussian for $H=-\sum_{i\ne j}K_{ij}S_i^+ S_j^-$.

At fixed up count $k$, replace the multiplicity spaces of $J=N/2-d$ by
number $d$ of $N-1$ oscillators. Dimensions agree only at $d=0,1$:
$\binom{N+d-2}{d}$ vs $\binom{N}{d}-\binom{N}{d-1}$. Matching the pair
source into the physical subspace does not keep higher evolution there.
"""

import math
import operator
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array, lax

from ..gaussian.boson_branch import vacuum_branch, vacuum_grid
from ..gaussian.overlap_number import number_overlaps


class Trajectory(NamedTuple):
    r"""Time-first moments for initial $|+x\rangle^{\otimes N}$, with $4V_z/N=1$."""

    polarization: Array
    var_y: Array
    cov_yz: Array
    wineland: Array
    populations: Array
    missing: Array


def _basis(K):
    K = jnp.asarray(K, jnp.result_type(K, 1.0))
    if K.ndim != 2 or K.shape[0] != K.shape[1] or len(K) < 3:
        raise ValueError("Expected square K with N >= 3")
    if not jnp.issubdtype(K.dtype, jnp.floating):
        raise TypeError("Expected real K")
    n = len(K)
    K = (K + K.T) / 2 - jnp.diag(jnp.diag(K))
    # Helmert column j-1 contrasts the first j sites with site j (zero based).
    i, j = jnp.arange(n)[:, None], jnp.arange(1, n)
    Q = ((i < j) - j * (i == j)).astype(K.dtype) / jnp.sqrt(
        (j * (j + 1)).astype(K.dtype)
    )
    r = K.sum(1)
    c = r.sum()
    X = Q.T @ K @ Q
    R = Q.T @ (r[:, None] * Q)
    # Remove h_i+h_j off diagonal to make pair row sums vanish. Q kills
    # the rank-one corrections, leaving only the diagonal repair.
    pair = X + (2 * R - c / (n - 1) * jnp.eye(n - 1, dtype=K.dtype)) / (n - 2)
    return c, X, R, Q.T @ r, pair


def _params(basis, k, variant):
    c, X, R, source, pair = basis
    n = len(source) + 1
    k = jnp.asarray(k, c.dtype)
    if k.ndim:
        raise ValueError("Expected scalar up count; vmap over k for batches")
    w = k * (n - k) / (n * (n - 1))
    e = -c * w
    if variant == "frozen":
        k = jnp.asarray(n // 2, c.dtype)
        w = k * (n - k) / (n * (n - 1))
    # Rank-two magnetic factors, reduced at the first allowed k.
    # For N=3 the d=1 doublet has no rank-two diagonal or pair channel.
    p = jnp.maximum((k - 1) * (n - k - 1), 0)
    a = 2 * p / ((n - 2) * (n - 3)) if n > 3 else 1 / 3
    identity = jnp.eye(n - 1, dtype=c.dtype)
    A = -X + a * (2 * R + X) + c * (w - a / 2) * identity
    A = jnp.where(w > 0, A, 0)
    B = jnp.sqrt(2 * w * a) * pair if n > 3 else jnp.zeros_like(X)
    f = (2 * k - n) / (n - 2) * jnp.sqrt(w) * source
    if variant in ("no_f", "frozen", "rotor"):
        f = jnp.zeros_like(f)
    if variant in ("no_B", "rotor"):
        B = jnp.zeros_like(B)
    return e, A, B, f


def params(K: Array, k: Array) -> tuple[Array, Array, Array, Array]:
    r"""Return $(e,A,B,f)$ for vacuum_branch, in inverse time units.

    Parameters
    ----------
    K : Array
        Real symmetric $(N,N)$ exchange, $N\ge3$. Diagonal ignored.
    k : int or Array
        Scalar up count from zero to $N$. Use vmap for multiple counts.

    Notes
    -----
    In the Helmert basis, $e,f,B$ match the exact action on the Dicke
    state into deficits 0, 1 and 2; $eI+A$ matches the one-deficit block.
    The quadratic Hamiltonian is an extension, not a spin-space projection.
    """
    return _params(_basis(K), k, "full")


def _group(basis, evolve, prob, d, variant, k):
    # k contains lower endpoints, plus two right neighbors. Reflection
    # leaves e,A,B unchanged and flips f, hence u. Count each link orbit once.
    n = prob.size - 1
    H = jax.vmap(lambda i: _params(basis, i, variant))(k)
    Z, u, c = evolve(H)
    # Cancel the vacuum modulus analytically before conditional normalization.
    state = (Z, u, 1j * c.imag)
    D = d.size - 1
    weights = number_overlaps(state, state, D).real
    weights = jnp.where(d <= jnp.minimum(k, n - k)[:, None], weights, 0)
    norm = weights.sum(-1)
    lost = -jnp.expm1(2 * c.real + jnp.log(norm))
    q = prob[k]
    root = jnp.sqrt(q)
    amp = root / jnp.sqrt(norm)
    left = tuple(x[:, :-2] for x in state)
    k = k[:-2].astype(q.dtype)

    def multiplicity(step):
        # [k,k+step] reflects to [N-k-step,N-k].
        return 1 + jnp.sign(n - 2 * k - step)

    def raised(step, ladder):
        # Bra is the higher k. Reflection conjugates g and reverses m+1/2.
        right = tuple(x[:, step : step + k.size] for x in state)
        g = number_overlaps(right, left, D)
        coef = amp[:, :-2] * amp[:, step : step + k.size] * multiplicity(step)
        return coef * (g * ladder).sum(-1)

    mass = q[:-2] * multiplicity(0)
    missing = (lost[:, :-2] * mass).sum(1)
    pop = weights[:, :-2] * (mass / norm[:, :-2])[..., None]
    # Subtract coherent-state values before accumulating to reduce cancellation.
    delta_jj = (pop * d * (d - n - 1)).sum((1, 2))
    # Ladder zeros enforce the smaller of the two allowed deficit ranges.
    a = jnp.maximum(k[:, None] + 1 - d, 0)
    b = jnp.maximum(n - k[:, None] - d, 0)
    one = raised(1, jnp.sqrt(a * b))
    ladder = jnp.sqrt(a * (a + 1) * b * (b - 1))
    two = raised(2, ladder).real
    vacuum = multiplicity(2) * root[:-2] * root[2:] * ladder[:, 0]
    yz = (one.imag * (k + (1 - n) / 2)).sum(1)
    return one.real.sum(1), delta_jj - (two - vacuum).sum(1), yz, pop.sum(1), missing


@partial(jax.jit, static_argnames=("dmax", "variant"))
def trajectory(
    K: Array, times: Array, dmax: int | None = None, variant: str = "full"
) -> Trajectory:
    r"""Evolve conditional vacua and assemble collective spin moments.

    Parameters
    ----------
    K : Array
        Exchange as for params. Use x64. No implicit $\pi/2$.
    times : Array
        Nonempty real 1D sample times.
    dmax : int or None
        Static inclusive readout cutoff $D$, default $\lfloor N/2\rfloor$.
        After unrestricted evolution, retain $d\le\min(D,k,N-k)$ and
        renormalize each branch separately, preserving binomial sector weights.
    variant : str
        Static full, no_f, no_B, frozen (central A,B and zero f), or rotor
        (zero B,f). All preserve the branch energy e.

    Returns
    -------
    Trajectory
        $2\langle J_x\rangle/N$, $4V_y/N$, $4\mathrm{Cov}(J_y,J_z)/N$,
        linear $\xi_R^2$ (singular at zero polarization), normalized
        $(T,D+1)$ deficit distribution, and binomially weighted discarded
        probability before renormalization. Missing does not measure leakage
        into excess oscillator multiplicities within retained numbers.
    """
    times = jnp.asarray(times)
    if times.ndim != 1 or not times.size:
        raise ValueError("Expected nonempty 1D times")
    return _trajectory(
        K, times, times.size, dmax, variant, lambda H: vacuum_branch(H, times)
    )


@partial(jax.jit, static_argnames=("count", "dmax", "variant"))
def trajectory_grid(
    K: Array, dt: Array, count: int, dmax: int | None = None, variant: str = "full"
) -> Trajectory:
    r"""Like trajectory on $0,dt,\ldots,(\mathrm{count}-1)dt$, reusing one affine step.

    Pass a scalar dt and positive static count. Derivatives are with respect
    to the common spacing, not independent samples.
    """
    return _trajectory(K, dt, count, dmax, variant, lambda H: vacuum_grid(H, dt, count))


def _trajectory(K, t, size, dmax, variant, evolve):
    basis = _basis(K)
    n = len(K)
    D = n // 2 if dmax is None else operator.index(dmax)
    if isinstance(dmax, bool) or not 0 <= D <= n // 2:
        raise ValueError("Require 0 <= dmax <= N//2")
    if variant not in ("full", "no_f", "no_B", "frozen", "rotor"):
        raise ValueError("Unknown variant")
    prob = jnp.asarray([math.comb(n, k) / 2**n for k in range(n + 1)], basis[0].dtype)
    count = n // 2 + 1
    # Two neighbors are recomputed per group so reverse mode can remat
    # from K and times without a tape of all the (time, mode, mode) states.
    width = min(4, count)
    starts = jnp.arange(0, count, width)

    @jax.checkpoint
    def body(total, start):
        k = jnp.minimum(start + jnp.arange(width + 2), n)
        values = _group(
            basis, evolve, prob, jnp.arange(D + 1, dtype=prob.dtype), variant, k
        )
        return jax.tree.map(jnp.add, total, values), None

    zero = jnp.zeros(size, jnp.result_type(t, prob))
    init = (zero, zero, zero, jnp.zeros((*zero.shape, D + 1), zero.dtype), zero)
    (x, diff, yz, pop, lost), _ = lax.scan(body, init, starts)
    pol, y, cov = 2 * x / n, 1 + 2 * diff / n, 4 * yz / n
    square = (y - 1) ** 2 + 4 * cov**2
    # At isotropy choose zero subgradient for the spectral splitting.
    gap = jnp.where(square == 0, 0, jnp.sqrt(jnp.where(square == 0, 1, square)))
    xi = (1 + y - gap) / (2 * pol**2)
    return Trajectory(pol, y, cov, xi, pop, lost)
