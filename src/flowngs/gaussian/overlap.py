"""Normalized pure bosonic Gaussians in a fixed position-wavefunction gauge.

Blocked Delta_R = (q,p), [x,p] = 2i. Write X = Γ_xx, Y = Γ_xp, K = X⁻¹Y.
For z = x − q the ket is

    ψ(x) = det(2πX)^(-1/4) exp[−zᵀ(X⁻¹−iK)z/4 + ipᵀ(x−q/2)/2 + i phase].

Thus an unsqueezed zero-phase ket is the usual coherent state. The independent
phase is a real angle in radians, not determined by the moments. Inputs must be
real, with X positive definite and Γ_b pure (K symmetric, Γ_pp = X⁻¹ + KXK).
Purity is assumed, not tested; Γ_pp is redundant here. Use x64 for dynamics.
See benchmarks/overlap for the derivation and relation to 1707.05902, Sec. III B.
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
    return _logdet_cholesky(L) + jnp.log(1 + 1j * jnp.linalg.eigvalsh(C)).sum(axis=-1)


@_continuous_logdet.defjvp
def _continuous_logdet_jvp(primals, tangents):
    # The differential is regular even at repeated eigenvalues (e.g. vacuum).
    (M,), (dM,) = primals, tangents
    val = _continuous_logdet(M)
    return val, jnp.linalg.trace(jnp.linalg.solve(M, dM)).astype(val.dtype)


def continuous_logdet(M: Array) -> Array:
    """Continuous complex log det(M) for complex symmetric M with Re M ≻ 0.

    Branches are continued continuously from Im M = 0 before summing phases,
    avoiding branch cuts across Re(det) < 0. Smooth to all orders at Im M = 0.
    """
    return _continuous_logdet(jnp.asarray(M, jnp.result_type(M, 1j)))


_logdet = continuous_logdet


def _dot(a, b):
    return (a * b).sum(axis=-1)  # Bilinear, no conjugation.


def log_amplitude(
    Delta_R_a: Array,
    Gamma_b_a: Array,
    Delta_R_b: Array,
    Gamma_b_b: Array,
    phase_a=0.0,
    phase_b=0.0,
) -> Array:
    """Continuous complex log ⟨a|b⟩, not reduced to a principal argument.

    Means (..., 2N), covariances (..., 2N, 2N), and scalar phases (...,)
    may have broadcastable batch axes. The first state is the bra.
    """
    qa, pa = jnp.split(Delta_R_a, 2, axis=-1)
    qb, pb = jnp.split(Delta_R_b, 2, axis=-1)
    A, log_Xa = _width(Gamma_b_a)
    B, log_Xb = _width(Gamma_b_b)
    M = (A.conj() + B) / 2
    # Integrate about the midpoint of the two means, not the origin.
    d = qb - qa
    u = jnp.matvec(B - A.conj(), d) / 4 + 0.5j * (pb - pa)
    shift = jnp.linalg.solve(M, u[..., None])[..., 0]
    angle = phase_b - phase_a + (_dot(qa, pb - pa) - _dot(pa, d)) / 4
    return (
        1j * angle
        - (log_Xa + log_Xb) / 4
        - _logdet(M) / 2
        - _dot(d, jnp.matvec(M, d)) / 8
        + _dot(u, shift) / 2
    )


def coherent_amplitude(
    Delta_R_a: Array, Delta_R_b: Array, phase_a=0.0, phase_b=0.0
) -> Array:
    """Return ⟨a|b⟩ in O(modes) from the two displacements and ket phases.

    For α=(q+ip)/2, the phase includes Im(α_a† α_b). The modulus is
    expressed through displacement differences to avoid cancellation.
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
    """Normalized complex ⟨a|b⟩ including exp[i(phase_b − phase_a)]."""
    return jnp.exp(
        log_amplitude(Delta_R_a, Gamma_b_a, Delta_R_b, Gamma_b_b, phase_a, phase_b)
    )


def phase_rhs(
    Delta_R: Array, Gamma_b: Array, dDelta_R: Array, dGamma_b: Array, energy: Array
) -> Array:
    """Real-time θ̇ for exp(+iθ)|G⟩ in a fixed frame, given E and moment rates.

    Evaluate at each TDVP stage with the total energy (including constants)
    and the velocities of Eq. (31) / (E29). From Eq. (69), θ̇ = i⟨G|Ġ⟩ − E.
    Use dΓ_b = 0 for coherent states. No moving-frame connection is included.
    """
    q, p = jnp.split(Delta_R, 2, axis=-1)
    dq, dp = jnp.split(dDelta_R, 2, axis=-1)
    X, Y = _blocks(Gamma_b)
    dX, dY = _blocks(dGamma_b)
    K = jnp.linalg.solve(X, Y)
    # X dK = dY − dX K. Contract directly for the trace.
    chirp = jnp.linalg.trace(dY) - (dX * K.mT).sum(axis=(-2, -1))
    return (_dot(p, dq) - _dot(q, dp) - chirp) / 4 - energy
