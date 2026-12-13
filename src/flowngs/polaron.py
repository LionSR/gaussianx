"""One electron in the LLP frame (1707.05902v1, Sec. III).

Single sector; vmap over sectors if needed. Blocked x,p of *momentum*
oscillators, q=2π arange(N)/N. Positive t0 means hopping -t0. Energies
exclude phonon zero point. Use x64 for variational work.
"""

import jax
import jax.numpy as jnp
from jax import Array


def _logdet(M: Array) -> Array:
    # M=I+(Γ-I)D, D=(1-f)/2. On nonzero q, eigenvalues are
    # (a+i c)/(1+i c) with a>0, c real: take the Rayleigh quotient
    # of (Γ+i cot(q/2))v=λ(I+i cot(q/2))v. Hence no eigenvalue
    # crosses the cut from vacuum. Sum *individual* arguments (App. C).
    # Differentiate via slogdet, not through degenerate eigenvalues.
    sign, logabs = jnp.linalg.slogdet(M)
    angle = jnp.angle(sign)
    phase = jnp.angle(jnp.linalg.eigvals(jax.lax.stop_gradient(M))).sum()
    return logabs + 1j * (angle + jax.lax.stop_gradient(phase - angle))


def _energy(Delta_R, Gamma_b, k, g, ssh, omega, t0, *, real_chart=False):
    n = Delta_R.size // 2
    x, p = jnp.split(Delta_R, 2)
    f = jnp.exp(2j * jnp.pi * jnp.arange(n) / n)
    D = (1 - f) / 2
    number = (Delta_R @ Delta_R + jnp.trace(Gamma_b) - 2 * n) / 4
    if real_chart:
        # Two independent blocks, only the displaced one needs a solve.
        C, C_inv = Gamma_b[:n, :n], Gamma_b[n:, n:]
        eye = jnp.eye(n)
        M = eye + (C - eye) * D
        P = eye + (C_inv - eye) * D

        # For a pure block pair det(MP) = positive factor times
        # det(I-(Af)^2), A=(C-I)/(C+I). The log series bounds its
        # absolute phase by sum a²/(1-a²) = squeezed occupation.
        def principal():
            s, u = jnp.linalg.slogdet(M)
            r, v = jnp.linalg.slogdet(P)
            return u + v + 1j * jnp.angle(s * r)

        logdet = jax.lax.cond(
            jnp.trace(Gamma_b) - 2 * n < 4 * jnp.pi,
            principal,
            lambda: _logdet(M) + _logdet(P),
        )
        y = jnp.linalg.solve(M, (x + p).astype(M.dtype))
        quad = y @ (D * (x + p))
        y_p = y
    else:
        D2 = jnp.tile(D, 2)
        eye = jnp.eye(2 * n)
        M = eye + (Gamma_b - eye) * D2
        logdet = _logdet(M)
        y = jnp.linalg.solve(M, Delta_R.astype(M.dtype))
        quad = y @ (D2 * Delta_R)
        y_p = y[n:]
    translation = jnp.exp(-1j * k - logdet / 2 - quad / 2)
    # Combine l=±1 in Eq. (56): g_+ = g(f-1)/√N, g_-* = -g_+.
    coupling = jnp.where(ssh, 2 * (translation * (1j * (f - 1) @ y_p)).real, x.sum())
    return omega * number - 2 * t0 * translation.real + g * coupling / jnp.sqrt(n)


def energy(Delta_R: Array, Gamma_b: Array, k, g, ssh=False, omega=0.5, t0=1.0) -> Array:
    """Eq. (56) for Holstein or, with ssh=True, the signed SSH vertex (51)."""
    return _energy(Delta_R, (Gamma_b + Gamma_b.T) / 2, k, g, ssh, omega, t0)


def fields(Delta_R: Array, Gamma_b: Array, *args, **kwargs):
    """Return E, h_Delta=2∂E/∂Delta_R, h_b=4∂E/∂Gamma_b for E28/E29."""
    E, (d, H) = jax.value_and_grad(energy, (0, 1))(Delta_R, Gamma_b, *args, **kwargs)
    return E, 2 * d, 4 * H


def residue(Delta_R: Array, Gamma_b: Array) -> Array:
    """Bare electron probability Z_k (61), not the amplitude."""
    M = (Gamma_b + jnp.eye(Delta_R.size)) / 2
    return jnp.exp(
        -Delta_R @ jnp.linalg.solve(M, Delta_R) / 4 - jnp.linalg.slogdet(M)[1] / 2
    )


def cloud(Delta_R: Array, Gamma_b: Array) -> tuple[Array, Array]:
    """Conditional real-space moments (63–65) at d=0,...,N-1 modulo N."""
    n = Delta_R.size // 2
    j = jnp.arange(n)
    v = jnp.exp(2j * jnp.pi * j[:, None] * j / n) / jnp.sqrt(n)
    V = jnp.block([[v.real, -v.imag], [v.imag, v.real]])
    return V @ Delta_R, V @ Gamma_b @ V.T


def stationary_state(params: Array, ssh=False) -> tuple[Array, Array]:
    """Pure real wavefunction chart (SSH after a π/2 oscillator rotation).

    Pack N means then row-major lower triangle of L (log diagonal).
    The active covariance C=L Lᵀ is dense, its conjugate C⁻¹. Active
    quadrature is x for Holstein and p for SSH. No mixed xp block here.
    """
    n = (int((9 + 8 * params.size) ** 0.5) - 3) // 2
    i, j = jnp.tril_indices(n)
    z = params[n:]
    L = jnp.zeros((n, n)).at[i, j].set(jnp.where(i == j, jnp.exp(z), z))
    eye = jnp.eye(n)
    inv = jax.scipy.linalg.solve_triangular(L, eye, lower=True)
    C, P = L @ L.T, inv.T @ inv
    zero = jnp.zeros_like(C)
    d = params[:n]
    return (
        jnp.concatenate([jnp.where(ssh, 0, d), jnp.where(ssh, d, 0)]),
        jnp.block([[jnp.where(ssh, P, C), zero], [zero, jnp.where(ssh, C, P)]]),
    )


def stationary_energy(params: Array, k, g, ssh=False, omega=0.5, t0=1.0) -> Array:
    """Efficient pure-state objective for stationary_state parameters."""
    # Always put the active coordinates first inside the fast path.
    d, G = stationary_state(params)
    return _energy(d, G, k, g, ssh, omega, t0, real_chart=True)
