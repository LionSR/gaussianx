r"""Normalized pure bosonic Gaussians in a fixed position-wavefunction gauge.

Uses blocked quadratures $\Delta_R = (q, p)^{\mathsf{T}}$ with $[x, p] = 2i$,
writing $X = \Gamma_{xx}$, $Y = \Gamma_{xp}$, and $K = X^{-1} Y$. For
$z = x - q$, the wavefunction is

$$
\psi(x) = \det(2\pi X)^{-1/4} \exp\!\left[-\frac{1}{4} z^{\mathsf{T}}(X^{-1} - i K) z + \frac{i}{2} p^{\mathsf{T}}\!\left(x - \frac{q}{2}\right) + i\theta\right].
$$

An unsqueezed zero-phase ket is the standard coherent state. The global phase
$\theta \in \mathbb{R}$ (in radians) is tracked independently of the moments.
Inputs must be real, with $X \succ 0$ and $\Gamma_b$ pure ($K$ symmetric,
$\Gamma_{pp} = X^{-1} + K X K$). Purity is assumed without runtime
verification, and $\Gamma_{pp}$ is unused here. Use `x64` for dynamics. See
`benchmarks/overlap` for the derivation and relation to `1707.05902`, Sec. III B.
"""

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import solve_triangular


def _blocks(Gamma_b):
    n = Gamma_b.shape[-1] // 2
    return Gamma_b[..., :n, :n], Gamma_b[..., :n, n:]


def _logdet_cholesky(L):
    return 2 * jnp.log(jnp.linalg.diagonal(L)).sum(axis=-1)


def _width(Gamma_b):
    X, Y = _blocks(Gamma_b)
    L = jnp.linalg.cholesky(X)
    eye = jnp.broadcast_to(jnp.eye(X.shape[-1], dtype=L.dtype), L.shape)
    inv = solve_triangular(L, eye, lower=True)
    P = inv.mT @ inv
    K = P @ Y
    return P - 0.5j * (K + K.mT), _logdet_cholesky(L)


@jax.custom_jvp
def _continuous_logdet(M):
    # Re M = LLᵀ > 0. Continue from Im M = 0 *before* summing phases.
    L = jnp.linalg.cholesky(0.5 * (M.real + M.real.mT))
    W = solve_triangular(L, M.imag, lower=True)
    C = solve_triangular(L, W.mT, lower=True)
    C = 0.5 * (C + C.mT)
    # Real M gives C = 0 exactly, and the batched GPU eigensolver can return NaN for an all-zero matrix
    # beyond 32 rows. The eigenvalues of I + C are those of C shifted by one; the shift costs an absolute
    # error of about 1e-16 per eigenvalue, which is also the error it leaves in each logarithm.
    shifted = jnp.linalg.eigvalsh(jnp.eye(C.shape[-1], dtype=C.dtype) + C)
    return _logdet_cholesky(L) + jnp.log(1 + 1j * (shifted - 1)).sum(axis=-1)


@_continuous_logdet.defjvp
def _continuous_logdet_jvp(primals, tangents):
    # The differential is regular even at repeated eigenvalues (e.g. vacuum).
    (M,), (dM,) = primals, tangents
    val = _continuous_logdet(M)
    return val, jnp.linalg.trace(jnp.linalg.solve(M, dM)).astype(val.dtype)


def continuous_logdet(M: Array) -> Array:
    r"""Continuous complex $\ln\det(M)$ for complex symmetric $M$ with $\mathrm{Re}\, M \succ 0$.

    Branches are continued continuously from $\mathrm{Im}\, M = 0$ before summing phases,
    avoiding branch cuts across $\mathrm{Re}(\det M) < 0$. Smooth to all orders at $\mathrm{Im}\, M = 0$.
    """
    return _continuous_logdet(jnp.asarray(M, jnp.result_type(M, 1j)))


_logdet = continuous_logdet


def _dot(a, b):
    return (a * b).sum(axis=-1)  # Bilinear, no conjugation.


def _log_amplitude_from_widths(
    qa: Array,
    pa: Array,
    A: Array,
    log_Xa: Array,
    qb: Array,
    pb: Array,
    B: Array,
    log_Xb: Array,
    phase_a=0.0,
    phase_b=0.0,
    *,
    M: Array | None = None,
    d: Array | None = None,
    u: Array | None = None,
    shift: Array | None = None,
) -> Array:
    r"""Shared position-gauge $\ln\langle a | b \rangle$ from complex widths $(A, \ln|X_a|)$ and $(B, \ln|X_b|)$."""
    Ac = A.conj()
    if M is None:
        M = (Ac + B) / 2
    if d is None:
        d = qb - qa
    if u is None:
        u = jnp.matvec(B - Ac, d) / 4 + 0.5j * (pb - pa)
    if shift is None:
        shift = jnp.linalg.solve(M, u[..., None])[..., 0]
    angle = phase_b - phase_a + (_dot(qa, pb - pa) - _dot(pa, d)) / 4
    return (
        1j * angle
        - (log_Xa + log_Xb) / 4
        - _logdet(M) / 2
        - _dot(d, jnp.matvec(M, d)) / 8
        + _dot(u, shift) / 2
    )


def log_amplitude(
    Delta_R_a: Array,
    Gamma_b_a: Array,
    Delta_R_b: Array,
    Gamma_b_b: Array,
    phase_a=0.0,
    phase_b=0.0,
) -> Array:
    r"""Continuous complex log-overlap $\ln\langle a | b \rangle$ (unwrapped, without principal-branch reduction).

    Means `(..., 2*N)`, covariances `(..., 2*N, 2*N)`, and scalar phases `(...,)`
    may have broadcastable batch axes. The first state is the bra.
    """
    qa, pa = jnp.split(Delta_R_a, 2, axis=-1)
    qb, pb = jnp.split(Delta_R_b, 2, axis=-1)
    A, log_Xa = _width(Gamma_b_a)
    B, log_Xb = _width(Gamma_b_b)
    return _log_amplitude_from_widths(qa, pa, A, log_Xa, qb, pb, B, log_Xb, phase_a, phase_b)


def coherent_amplitude(
    Delta_R_a: Array, Delta_R_b: Array, phase_a=0.0, phase_b=0.0
) -> Array:
    r"""Return $\langle a | b \rangle$ in $O(N)$ from the two displacements and ket phases.

    For $\alpha = (q + i p) / 2$, the phase includes $\mathrm{Im}(\alpha_a^\dagger \alpha_b)$.
    The modulus is expressed through displacement differences to avoid cancellation.
    """
    qa, pa = jnp.split(Delta_R_a, 2, axis=-1)
    qb, pb = jnp.split(Delta_R_b, 2, axis=-1)
    dq, dp = qb - qa, pb - pa
    angle = phase_b - phase_a + (_dot(qa, dp) - _dot(pa, dq)) / 4
    return jnp.exp(1j * angle - (_dot(dq, dq) + _dot(dp, dp)) / 8)


def amplitude(
    Delta_R_a: Array,
    Gamma_b_a: Array,
    Delta_R_b: Array,
    Gamma_b_b: Array,
    phase_a=0.0,
    phase_b=0.0,
) -> Array:
    r"""Normalized complex $\langle a | b \rangle$ including $\exp\!\big(i(\theta_b - \theta_a)\big)$."""
    return jnp.exp(
        log_amplitude(Delta_R_a, Gamma_b_a, Delta_R_b, Gamma_b_b, phase_a, phase_b)
    )


def phase_rhs(
    Delta_R: Array, Gamma_b: Array, dDelta_R: Array, dGamma_b: Array, energy: Array
) -> Array:
    r"""Real-time $\dot{\theta}$ for $e^{+i\theta}|G\rangle$ in a fixed frame, given $E$ and moment rates.

    Evaluate at each TDVP stage with the total energy (including constants)
    and the velocities of Eq. (31) / (E29). From Eq. (69), $\dot{\theta} = i\langle G | \dot{G} \rangle - E$.
    Use $d\Gamma_b = 0$ for coherent states. No moving-frame connection is included.
    """
    q, p = jnp.split(Delta_R, 2, axis=-1)
    dq, dp = jnp.split(dDelta_R, 2, axis=-1)
    X, Y = _blocks(Gamma_b)
    dX, dY = _blocks(dGamma_b)
    K = jnp.linalg.solve(X, Y)
    # X dK = dY − dX K. Contract directly for the trace.
    chirp = jnp.linalg.trace(dY) - (dX * K.mT).sum(axis=(-2, -1))
    return (_dot(p, dq) - _dot(q, dp) - chirp) / 4 - energy
