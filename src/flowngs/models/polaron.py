r"""One electron in the Lee–Low–Pines (LLP) frame (`1707.05902v1`, Sec. III).

Single sector; `vmap` over sectors if needed. Blocked $(x, p)$ of *momentum*
oscillators, $q_m = 2\pi m / N$ ($m = 0, \dots, N-1$). Positive $t_0$ means hopping $-t_0$.
Energies exclude phonon zero point. Use `x64` for variational work.
"""

from math import isqrt
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from .. import dynamics
from ..gaussian import bosons
from ..vqs import BosonGaussian


def _winding(G: Array, D: Array) -> Array:
    r"""Continuous phase of $\det[I + (G - I)D]$ via a real symmetric problem.

    Drop $q = 0$ (identity column). On the active modes $D^{-1} = I + iB$, so the
    determinant is $\det(G + iB)/\det(I + iB)$. With $G = L L^{\mathsf{T}}$, sum $\arctan$ of the
    eigenvalues of $L^{-1} B L^{-\mathsf{T}}$. This avoids a nonsymmetric eigensolve which
    can fall back to host LAPACK on GPU. Only the winding is needed for AD.
    """
    active = D != 0
    b = (1 / jnp.where(active, D, 1)).imag
    # Pad the inactive block by the identity to keep static shapes.
    A = jnp.where(active[:, None] & active[None, :], G, jnp.eye(len(D), dtype=G.dtype))
    L = jnp.linalg.cholesky(A)
    W = jax.scipy.linalg.solve_triangular(L, jnp.diag(b), lower=True)
    C = jax.scipy.linalg.solve_triangular(L, W.T, lower=True)
    return jnp.arctan(jnp.linalg.eigvalsh(C)).sum() - jnp.arctan(b).sum()


def _logdet(M: Array, G: Array, D: Array) -> Array:
    sign, logabs = jnp.linalg.slogdet(M)
    angle = jnp.angle(sign)
    phase = _winding(jax.lax.stop_gradient(G), D)
    turns = jnp.rint((phase - angle) / (2 * jnp.pi))
    return logabs + 1j * (angle + 2 * jnp.pi * turns)


def _energy(Delta_R, Gamma_b, k, g, ssh, omega, t0, *, real_chart=False):
    n = Delta_R.size // 2
    x, p = jnp.split(Delta_R, 2)
    f = jnp.exp(2j * jnp.pi * jnp.arange(n) / n)
    D = (1 - f) / 2
    number = Delta_R @ Delta_R / 4
    if Gamma_b is not None:
        number += (jnp.trace(Gamma_b) - 2 * n) / 4
    if Gamma_b is None:
        # Coherent chart: M=I, so neither the covariance nor a solve is needed.
        logdet, quad, y_p = 0.0, D @ (x**2 + p**2), p
    elif real_chart:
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
            lambda: _logdet(M, C, D) + _logdet(P, C_inv, D),
        )
        y = jnp.linalg.solve(M, (x + p).astype(M.dtype))
        quad = y @ (D * (x + p))
        y_p = y
    else:
        D2 = jnp.tile(D, 2)
        eye = jnp.eye(2 * n)
        M = eye + (Gamma_b - eye) * D2
        logdet = _logdet(M, Gamma_b, D2)
        y = jnp.linalg.solve(M, Delta_R.astype(M.dtype))
        quad = y @ (D2 * Delta_R)
        y_p = y[n:]
    translation = jnp.exp(-1j * k - logdet / 2 - quad / 2)
    # Combine l=±1 in Eq. (56): g_+ = g(f-1)/√N, g_-* = -g_+.
    coupling = jnp.where(ssh, 2 * (translation * (1j * (f - 1) @ y_p)).real, x.sum())
    return omega * number - 2 * t0 * translation.real + g * coupling / jnp.sqrt(n)


def energy(
    Delta_R: Array, Gamma_b: Array | None, k, g, ssh=False, omega=0.5, t0=1.0
) -> Array:
    """Holstein (Eq. 56) or SSH (Eq. 51). `Gamma_b=None` denotes the coherent chart."""
    if Gamma_b is not None:
        Gamma_b = (Gamma_b + Gamma_b.T) / 2
    return _energy(Delta_R, Gamma_b, k, g, ssh, omega, t0)


def fields(Delta_R: Array, Gamma_b: Array, *args, **kwargs):
    r"""Return $E$, $h_\Delta = 2\,\partial E/\partial\Delta_R$, $h_b = 4\,\partial E/\partial\Gamma_b$ for Eqs. (E28)–(E29)."""
    E, (d, H) = jax.value_and_grad(energy, (0, 1))(Delta_R, Gamma_b, *args, **kwargs)
    return E, 2 * d, 4 * H


def residue(Delta_R: Array, Gamma_b: Array) -> Array:
    """Bare electron probability $Z_k$ (Eq. 61), not the amplitude."""
    M = (Gamma_b + jnp.eye(Delta_R.size)) / 2
    return jnp.exp(
        -Delta_R @ jnp.linalg.solve(M, Delta_R) / 4 - jnp.linalg.slogdet(M)[1] / 2
    )


def cloud(Delta_R: Array, Gamma_b: Array) -> tuple[Array, Array]:
    r"""Conditional real-space moments (Eqs. 63–65) at $d = 0, \dots, N-1 \pmod N$."""

    def rotate(a):
        x, p = jnp.split(a, 2, axis=0)
        z = jnp.fft.ifft(x + 1j * p, axis=0, norm="ortho")
        return jnp.concatenate((z.real, z.imag))

    # VΓVᵀ as two axis transforms, without constructing the dense Fourier map V.
    return rotate(Delta_R), rotate(rotate(Gamma_b).T).T


def stationary_seed(n: int, *, atomic_g=0.0, omega=0.5) -> Array:
    """Vacuum chart coordinates, or the $t_0 = 0$ Holstein minimum at `atomic_g`."""
    if n < 1:
        raise ValueError("Expected at least one phonon mode.")
    d = -2 * atomic_g / (omega * jnp.sqrt(n))
    return jnp.zeros(n * (n + 3) // 2).at[:n].set(d)


def stationary_state(params: Array, ssh=False) -> tuple[Array, Array]:
    r"""Pure real wavefunction chart (SSH after a $\pi/2$ oscillator rotation).

    Pack $N$ means then the row-major lower triangle of $L$ (log diagonal).
    The active covariance $C = L L^{\mathsf{T}}$ is dense, with conjugate $C^{-1}$. Active
    quadrature is $x$ for Holstein and $p$ for SSH. No mixed $x\text{--}p$ block here.
    """
    n = (isqrt(9 + 8 * params.size) - 3) // 2
    if params.ndim != 1 or n < 1 or n * (n + 3) // 2 != params.size:
        raise ValueError("Expected a vector of N(N+3)/2 real chart coordinates.")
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
    """Efficient pure-state objective for `stationary_state` parameters."""
    # Always put the active coordinates first inside the fast path.
    d, G = stationary_state(params)
    return _energy(d, G, k, g, ssh, omega, t0, real_chart=True)


# Joint evaluation for optimizers taking a (value, gradient) callable.
stationary_value_and_grad = jax.jit(jax.value_and_grad(stationary_energy))
# Dense chart Hessian: a Cholesky factor certifies a local minimum of the
# chart and gives the Newton step that removes a quasi-Newton plateau error.
stationary_hessian = jax.jit(jax.hessian(stationary_energy))


def weak_coupling(k, g, n: int, ssh=False, omega=0.5, t0=1.0) -> tuple[Array, Array]:
    r"""Second-order Rayleigh–Schrödinger energy and residue on an $n$-site ring.

    One-phonon states only:
    $E = \varepsilon_k - \sum_q |M_q|^2/\Delta_q$, $Z = 1 - \sum_q |M_q|^2/\Delta_q^2$,
    with $\varepsilon_k = -2t_0 \cos k$, $\Delta_q = \omega + \varepsilon_{k-q} - \varepsilon_k$,
    and $|M_q|^2 = g^2/n$ (Holstein) or $4g^2[\sin(k - q) - \sin k]^2/n$ (SSH).
    Meaningful only below the one-phonon threshold, where every $\Delta_q > 0$.
    A coherent LLP state has the same $O(g^2)$ terms; squeezing enters at $O(g^4)$.
    """
    q = 2 * jnp.pi * jnp.arange(n) / n
    gap = omega + 2 * t0 * (jnp.cos(k) - jnp.cos(k - q))
    vertex = jnp.where(ssh, 4 * (jnp.sin(k - q) - jnp.sin(k)) ** 2, 1.0) * g**2 / n
    return -2 * t0 * jnp.cos(k) - (vertex / gap).sum(), 1 - (vertex / gap**2).sum()


def strong_coupling(k, g, omega=0.5, t0=1.0) -> tuple[Array, Array, Array]:
    r"""Holstein expansion about $t_0 = 0$: `(first_order_E, second_order_E, Z)`.

    With $S = (g/\omega)^2$ and $F(x) = \sum_{m \ge 1} x^m/(m \cdot m!) = \operatorname{Ei}(x) - \gamma - \ln x$,
    $E_1 = -S\omega - 2t_0 e^{-S} \cos k$ is the Lang–Firsov band (also the energy of the
    displaced on-site cloud inside the Gaussian LLP manifold), and
    $E_2 = E_1 - (2t_0^2/\omega) e^{-2S}[F(2S) + F(S)\cos 2k]$ adds the virtual hops that
    leave the cloud behind ($\to -t_0^2\omega/g^2$ at large $S$). $Z = e^{-S}$ at zeroth order.
    """
    S = (g / omega) ** 2

    def F(x):
        return jax.scipy.special.expi(x) - jnp.euler_gamma - jnp.log(x)

    first = -S * omega - 2 * t0 * jnp.exp(-S) * jnp.cos(k)
    virtual = F(2 * S) + F(S) * jnp.cos(2 * k)
    return first, first - 2 * t0**2 / omega * jnp.exp(-2 * S) * virtual, jnp.exp(-S)


class Diagnostics(NamedTuple):
    """Unrestricted energy, observables and maximum absolute defects."""

    energy: Array
    Z: Array
    n_squeezed: Array
    rhs_max: Array
    purity_error: Array
    rhs_x: Array
    rhs_p: Array
    rhs_xp: Array


@jax.jit
def diagnostics(state: BosonGaussian, H) -> Diagnostics:
    """Test a pure Gaussian in the full LLP sector `H` (`operator.Polaron`).

    Project *before* reducing either equation to a norm. In particular,
    neither the conjugate mean nor the mixed covariance is fixed here.
    Compile energy and velocity together to share the determinant phase.
    """
    if not isinstance(state, BosonGaussian):
        raise TypeError("Unrestricted stationarity requires a BosonGaussian.")
    d, G = state.Delta_R, state.Gamma_b
    n = d.size // 2
    E = state.expect(H)
    rhs = state.imaginary_time_rhs(H)
    sigma = bosons._apply_sigma(jnp.eye(d.size, dtype=G.dtype))
    return Diagnostics(
        E,
        residue(d, G),
        (G.trace() - d.size) / 4,
        dynamics.max_abs(rhs),
        dynamics.max_abs(G @ bosons._apply_sigma(G) - sigma),
        dynamics.max_abs(rhs.Delta_R[:n]),
        dynamics.max_abs(rhs.Delta_R[n:]),
        dynamics.max_abs((rhs.Gamma_b[:n, n:], rhs.Gamma_b[n:, :n])),
    )


@jax.jit
def stationary_diagnostics(params: Array, H) -> Diagnostics:
    """Independently check the fast chart objective at a candidate minimum."""
    return diagnostics(BosonGaussian(*stationary_state(params, H.ssh)), H)
