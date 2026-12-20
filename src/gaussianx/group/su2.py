r"""$\mathrm{SU}(2)$ spin-$S$ representations, quaternion charts, and pure/thermal twisted characters.

Supports arbitrary spin $S \in \{\tfrac{1}{2}, 1, \tfrac{3}{2}, \dots\}$ using only $2\times 2$
$\mathrm{SU}(2)$ matrices:

- **Pure states** $|S, -S\rangle$ use the division-free homogeneous Gauss–BCH polynomial
  $\big((g\, e^{\varepsilon_1 P_1/2} e^{\varepsilon_2 P_2/2})_{11}\big)^{2S}$.
- **Cartan–Gibbs thermal states** $\rho_0(\lambda) \propto \exp(\lambda S_z)$ use the
  branch-cut-free Chebyshev recurrence $U_{2S}(x), U'_{2S}(x), U''_{2S}(x)$ at
  $x = \frac{1}{2}\mathrm{Tr}(e^{\lambda \sigma_z/2} g)$, exact even at $x = \pm 1$
  and $O(S)$ per evaluation.
"""

import math

import jax
import jax.numpy as jnp
from jax import Array
import numpy as np


def _pow_int(x: Array, n: int) -> Array:
    """AD-smooth integer power using pure multiplication (no $0^0$ or `pow` singularity)."""
    if n == 0:
        return jnp.ones_like(x)
    out = x
    for _ in range(n - 1):
        out = out * x
    return out


def paulis(dtype=jnp.complex128) -> tuple[Array, Array, Array]:
    r"""Return the $2 \times 2$ Pauli matrices $(\sigma_x, \sigma_y, \sigma_z)$ with the requested `dtype`."""
    sx = jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=dtype)
    sy = jnp.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=dtype)
    sz = jnp.array([[1.0, 0.0], [0.0, -1.0]], dtype=dtype)
    return sx, sy, sz


def quat_to_su2(q: Array) -> Array:
    r"""Convert a unit quaternion $q = (w, x, y, z)$ to the $\mathrm{SU}(2)$ matrix $w I + i (x \sigma_x + y \sigma_y + z \sigma_z)$.

    Supports arbitrary leading batch axes: `(..., 4)` to `(..., 2, 2)`.
    """
    q = jnp.asarray(q)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    u00 = w + 1j * z
    u01 = y + 1j * x
    u10 = -y + 1j * x
    u11 = w - 1j * z
    return jnp.stack(
        [jnp.stack([u00, u01], axis=-1), jnp.stack([u10, u11], axis=-1)], axis=-2
    )


def su2_to_quat(u: Array) -> Array:
    r"""Inverse of `quat_to_su2`: maps `(..., 2, 2)` $\mathrm{SU}(2)$ matrices to `(..., 4)` real quaternions."""
    w = 0.5 * (u[..., 0, 0] + u[..., 1, 1]).real
    z = 0.5 * (u[..., 0, 0] - u[..., 1, 1]).imag
    x = 0.5 * (u[..., 0, 1] + u[..., 1, 0]).imag
    y = 0.5 * (u[..., 0, 1] - u[..., 1, 0]).real
    return jnp.stack([w, x, y, z], axis=-1)


def su2_to_so3(u: Array) -> Array:
    r"""Return $R \in \mathrm{SO}(3)$ such that $u^{\dagger} S_a u = \sum_b R_{ab} S_b$ (supports batch axes)."""
    sx, sy, sz = paulis(jnp.result_type(u, 1j))
    mats = jnp.stack([sx, sy, sz], axis=0)  # (3, 2, 2)
    uh = jnp.swapaxes(u.conj(), -1, -2)
    # rot[..., a, i, j] = (u† σ_a u)_{ij}
    rot = jnp.einsum("...ij,ajk,...kl->...ail", uh, mats, u)
    return 0.5 * jnp.einsum("...aij,bji->...ab", rot, mats).real


def quat_to_so3(q: Array) -> Array:
    r"""Return $R \in \mathrm{SO}(3)$ such that $u(q)^{\dagger} S_a u(q) = \sum_b R_{ab} S_b$."""
    return su2_to_so3(quat_to_su2(q))


def retract_su2(u: Array) -> Array:
    r"""QR retraction projecting `(..., 2, 2)` complex matrices onto $\mathrm{SU}(2)$ ($u^\dagger u = I$, $\det u = 1$)."""
    from ..geometry.tangent import qr_orthonormalize

    u_unit = qr_orthonormalize(u)
    det = u_unit[..., 0, 0] * u_unit[..., 1, 1] - u_unit[..., 0, 1] * u_unit[..., 1, 0]
    return u_unit / jnp.sqrt(det)[..., None, None]


def euler_to_su2(theta: Array, phi: Array, psi: Array | None = None) -> Array:
    r"""Standard ZYZ $\mathrm{SU}(2)$ rotation $\exp(-i \phi S_z) \exp(-i \theta S_y) \exp(-i \psi S_z)$.

    With $\psi = 0$, $u(\theta, \phi) |S, -S\rangle$ has Bloch vector
    $-(\sin\theta \cos\phi, \sin\theta \sin\phi, \cos\theta)$ and
    $u(\theta, \phi) |S, +S\rangle$ has Bloch vector
    $+(\sin\theta \cos\phi, \sin\theta \sin\phi, \cos\theta)$.
    """
    c = jnp.cos(0.5 * theta)
    s = jnp.sin(0.5 * theta)
    ep = jnp.exp(-0.5j * phi)
    em = jnp.exp(0.5j * phi)
    u = jnp.stack(
        [jnp.stack([ep * c, -ep * s], axis=-1), jnp.stack([em * s, em * c], axis=-1)],
        axis=-2,
    )
    if psi is not None:
        ez = jnp.stack([jnp.exp(-0.5j * psi), jnp.exp(0.5j * psi)], axis=-1)
        u = u * ez[..., None, :]
    return u


def quat_right_tangents(q: Array) -> tuple[Array, Array, Array]:
    r"""Right-invariant $\mathrm{SU}(2)$ tangent vectors $(R_x(q), R_y(q), R_z(q))$ in quaternion coordinates.

    Matches $\left.\partial_{\varepsilon_a}[u(q)\exp(-i\varepsilon_a\sigma_a/2)]\right|_{\varepsilon=0}$
    for $q = (w, x, y, z)$ with arbitrary leading batch axes `(..., 4)`.
    """
    q_a = jnp.asarray(q)
    w, x, y, z = q_a[..., 0], q_a[..., 1], q_a[..., 2], q_a[..., 3]
    rx = 0.5 * jnp.stack([x, -w, z, -y], axis=-1)
    ry = 0.5 * jnp.stack([y, -z, -w, x], axis=-1)
    rz = 0.5 * jnp.stack([z, y, -x, -w], axis=-1)
    return rx, ry, rz


def su2_tangent(w: Array, omega: Array) -> Array:
    r"""Map `(..., k)` ($k \in \{1, 2, 3\}$) Lie-algebra vector $\omega$ to tangent $w (-i/2\,\omega\cdot\sigma)$."""
    p = jnp.stack(paulis(w.dtype), axis=0)[: omega.shape[-1]]
    gen = -0.5j * jnp.einsum("...a,aij->...ij", omega, p)
    return w @ gen


def su2_omega(w: Array, dw: Array, *, components: int = 3) -> Array:
    r"""Extract `(..., components)` Lie-algebra vector $\omega$ from $w^\dagger \mathrm{d}w = -i/2\,\omega\cdot\sigma$."""
    p = jnp.stack(paulis(w.dtype), axis=0)[:components]
    gen = jnp.swapaxes(w.conj(), -1, -2) @ dw
    return (1j * jnp.einsum("...ij,aji->...a", gen, p)).real


def su2_coherent_ket(u2: Array, S: float) -> Array:
    r"""Polynomial spin-$S$ lowest-weight coherent ket $U_S(u_2)|S, -S\rangle$ with shape `(..., 2S + 1)`."""
    n2s = int(round(2 * S))
    u2_c = jnp.asarray(u2, dtype=jnp.result_type(u2, 1j))
    if n2s == 1:
        return u2_c[..., :, 1]
    u01, u11 = u2_c[..., 0, 1], u2_c[..., 1, 1]
    comps = [
        math.sqrt(math.comb(n2s, p)) * _pow_int(u01, n2s - p) * _pow_int(u11, p)
        for p in range(n2s + 1)
    ]
    return jnp.stack(comps, axis=-1)


def spin_matrices_np(
    S: float, *, pauli: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""Exact float64/complex128 NumPy $(2S + 1) \times (2S + 1)$ spin-$S$ matrices $(S_x, S_y, S_z, S_{+}, S_{-})$.

    Ordered $|S, +S\rangle, \dots, |S, -S\rangle$; stays 64-bit even when `jax_enable_x64` is off.
    When `pauli=True`, multiplies all matrices by $2$ (giving Pauli matrices at $S = 1/2$).
    """
    d = round(2.0 * float(S) + 1.0)
    if d < 1 or abs(2.0 * float(S) - (d - 1)) > 1e-9:
        raise ValueError(f"spin S must be a non-negative half-integer, got {S}.")
    s = 0.5 * (d - 1)
    ms = np.array([s - k for k in range(d)], dtype=np.float64)
    Sz = np.diag(ms).astype(np.complex128)
    m_low = ms[1:]
    off = np.sqrt(s * (s + 1.0) - m_low * (m_low + 1.0))
    Sp = np.diag(off, k=1).astype(np.complex128)
    Sm = Sp.conj().T
    Sx = 0.5 * (Sp + Sm)
    Sy = -0.5j * (Sp - Sm)
    scale = 2.0 if pauli else 1.0
    return scale * Sx, scale * Sy, scale * Sz, scale * Sp, scale * Sm


def spin_matrices(
    S: float, *, pauli: bool = False, dtype=None
) -> tuple[Array, Array, Array, Array, Array]:
    r"""Exact $(2S + 1) \times (2S + 1)$ spin-$S$ matrices $(S_x, S_y, S_z, S_{+}, S_{-})$ in $|S, +S\rangle, \dots, |S, -S\rangle$ order.

    When a real `dtype` is requested, $S_x, S_z, S_{+}, S_{-}$ use `dtype` while
    $S_y$ uses the matching complex dtype so its imaginary entries are preserved.
    """
    out_dtype = jnp.complex128 if dtype is None else dtype
    sx, sy, sz, sp, sm = spin_matrices_np(S, pauli=pauli)
    if jnp.issubdtype(jnp.dtype(out_dtype), jnp.complexfloating):
        return (
            jnp.asarray(sx, dtype=out_dtype),
            jnp.asarray(sy, dtype=out_dtype),
            jnp.asarray(sz, dtype=out_dtype),
            jnp.asarray(sp, dtype=out_dtype),
            jnp.asarray(sm, dtype=out_dtype),
        )
    sy_dtype = jnp.result_type(out_dtype, 1j)
    return (
        jnp.asarray(sx.real, dtype=out_dtype),
        jnp.asarray(sy, dtype=sy_dtype),
        jnp.asarray(sz.real, dtype=out_dtype),
        jnp.asarray(sp.real, dtype=out_dtype),
        jnp.asarray(sm.real, dtype=out_dtype),
    )


def su2_to_spin_S_element(u2: Array, S: float, row: int, col: int) -> Array:
    r"""Entry `(row, col)` of the spin-$S$ lift of `(..., 2, 2)` matrices, a polynomial of degree $2S$ in their entries.

    Rows and columns run over $|S, +S\rangle, \dots, |S, -S\rangle$, so with
    `u2 = euler_to_su2(beta, 0)` the real part of entry $(S - M, S - K)$ is
    the Wigner small-$d$ element $d^S_{MK}(\beta)$.
    """
    n2s = int(round(2 * S))
    p, q = int(row), int(col)
    if not (0 <= p <= n2s and 0 <= q <= n2s):
        raise ValueError(f"Entry ({row}, {col}) is outside the spin-{S} representation.")
    u2_c = jnp.asarray(u2, dtype=jnp.result_type(u2, 1j))
    u00, u01, u10, u11 = u2_c[..., 0, 0], u2_c[..., 0, 1], u2_c[..., 1, 0], u2_c[..., 1, 1]
    # After removing the unmatched factors, the remaining polynomial is
    # (x-y)^k P_k^(a,b)((x+y)/(x-y)), with x=u00 u11 and y=u01 u10.
    # Its homogeneous recurrence also works at det(u)=0, without cancellation
    # between the exponentially large terms of the binomial expansion.
    a, b = abs(p - q), abs(n2s - p - q)
    k = min(p, q, n2s - p, n2s - q)
    scale = math.sqrt(math.comb(k + a + b, a) / math.comb(k + a, a))
    front = _pow_int(u01 if p < q else u10, a) * _pow_int(u00 if p + q < n2s else u11, b)
    if k == 0:
        return scale * front
    x, y = u00 * u11, u01 * u10
    previous = jnp.ones_like(x)
    current = (a + 1) * x + (b + 1) * y
    for degree in range(2, k + 1):
        h = 2 * degree + a + b
        norm = 2 * degree * (degree + a + b) * (h - 2)
        linear = h * (h - 2) * (x + y) + (a**2 - b**2) * (x - y)
        lower = 2 * h * (degree + a - 1) * (degree + b - 1)
        previous, current = current, ((h - 1) * linear * current - lower * (x - y)**2 * previous) / norm
    return scale * front * current



def su2_to_spin_S(u2: Array, S: float) -> Array:
    r"""$C^\infty$ polynomial Wigner $D$-matrix lifting `(..., 2, 2)` $\mathrm{SU}(2)$ matrices to the $(2S + 1)$-dimensional spin-$S$ unitary representation."""
    n2s = int(round(2 * S))
    if n2s == 1:
        return jnp.asarray(u2, dtype=jnp.result_type(u2, 1j))
    return jnp.stack(
        [
            jnp.stack([su2_to_spin_S_element(u2, S, p, q) for q in range(n2s + 1)], axis=-1)
            for p in range(n2s + 1)
        ],
        axis=-2,
    )


def chebyshev_U_and_derivs(n: int, x: Array) -> tuple[Array, Array, Array]:
    r"""Branch-cut-free Chebyshev polynomial $U_n(x)$ and derivatives $U'_n(x), U''_n(x)$ for static $n = 2S$."""
    if n == 0:
        z = jnp.zeros_like(x)
        return jnp.ones_like(x), z, z
    u_prev = jnp.ones_like(x)
    u_curr = 2.0 * x
    du_prev = jnp.zeros_like(x)
    du_curr = jnp.full_like(x, 2.0)
    d2u_prev = jnp.zeros_like(x)
    d2u_curr = jnp.zeros_like(x)
    for _ in range(2, n + 1):
        u_next = 2.0 * x * u_curr - u_prev
        du_next = 2.0 * u_curr + 2.0 * x * du_curr - du_prev
        d2u_next = 4.0 * du_curr + 2.0 * x * d2u_curr - d2u_prev
        u_prev, u_curr = u_curr, u_next
        du_prev, du_curr = du_curr, du_next
        d2u_prev, d2u_curr = d2u_curr, d2u_next
    return u_curr, du_curr, d2u_curr


def _op_pauli_2x2(op: str | Array, dtype) -> Array:
    if not isinstance(op, str):
        return jnp.asarray(op, dtype=dtype)
    sx, sy, sz = paulis(dtype)
    if op == "x":
        return sx
    if op == "y":
        return sy
    if op == "z":
        return sz
    if op == "+":
        return sx + 1j * sy
    if op == "-":
        return sx - 1j * sy
    raise ValueError(f"Unknown SU(2) operator symbol: {op!r}")


def su2_single_site_twisted(
    u2: Array,
    theta: Array,
    S: float = 0.5,
    lam: Array | None = None,
    ops: tuple[str | Array, ...] = (),
) -> Array:
    r"""Exact single-site expectation $\mathrm{Tr}(\rho_{\mathrm{ref}} e^{i \theta S_z} O_1 \cdots O_k)$ using $2 \times 2$ matrices.

    Here $\rho_{\mathrm{ref}} = u_2 \rho_0(\lambda) u_2^{\dagger}$, where
    $\rho_0 = |S, -S\rangle\langle S, -S|$ when `lam is None` (pure lowest-weight
    coherent reference) and $\rho_0(\lambda) = \exp(\lambda S_z) / Z_S(\lambda)$
    otherwise (Cartan–Gibbs thermal reference). Supports batch axes on
    `(u2, theta, lam)` and $k \in \{0, 1, 2\}$ operator insertions from
    `{'x', 'y', 'z', '+', '-'}`.
    """
    n2s = int(round(2 * S))
    cdtype = jnp.result_type(u2, theta, 1j)
    u2 = jnp.asarray(u2, dtype=cdtype)
    theta = jnp.asarray(theta, dtype=cdtype)
    uh = jnp.swapaxes(u2.conj(), -1, -2)

    # g = u2† diag(e^{i θ/2}, e^{-i θ/2}) u2
    tw_diag = jnp.stack([jnp.exp(0.5j * theta), jnp.exp(-0.5j * theta)], axis=-1)
    g = uh @ (tw_diag[..., :, None] * u2)

    P_rot = [uh @ _op_pauli_2x2(o, cdtype) @ u2 for o in ops]

    if lam is None:
        d0 = g[..., 1, 1]
        if len(ops) == 0:
            return d0**n2s
        if len(ops) == 1:
            d1 = 0.5 * (g @ P_rot[0])[..., 1, 1]
            return n2s * (d0 ** (n2s - 1)) * d1
        if len(ops) == 2:
            d1 = 0.5 * (g @ P_rot[0])[..., 1, 1]
            d2 = 0.5 * (g @ P_rot[1])[..., 1, 1]
            d12 = 0.25 * (g @ P_rot[0] @ P_rot[1])[..., 1, 1]
            term1 = (
                n2s * (n2s - 1) * (d0 ** (n2s - 2)) * d1 * d2
                if n2s >= 2
                else jnp.zeros_like(d0)
            )
            term2 = n2s * (d0 ** (n2s - 1)) * d12
            return term1 + term2
        raise ValueError("su2_single_site_twisted supports up to 2 same-site operators.")

    lam_r = jnp.asarray(lam)
    d_lam = jnp.stack([jnp.exp(0.5 * lam_r), jnp.exp(-0.5 * lam_r)], axis=-1).astype(cdtype)
    h = d_lam[..., :, None] * g
    Z = chebyshev_U_and_derivs(n2s, jnp.cosh(0.5 * lam_r))[0].astype(cdtype)
    x = 0.5 * (h[..., 0, 0] + h[..., 1, 1])
    U0, U1, U2 = chebyshev_U_and_derivs(n2s, x)
    if len(ops) == 0:
        return U0 / Z
    if len(ops) == 1:
        hp = h @ P_rot[0]
        t1 = 0.25 * (hp[..., 0, 0] + hp[..., 1, 1])
        return (U1 * t1) / Z
    if len(ops) == 2:
        hp0 = h @ P_rot[0]
        hp1 = h @ P_rot[1]
        hp01 = hp0 @ P_rot[1]
        t1 = 0.25 * (hp0[..., 0, 0] + hp0[..., 1, 1])
        t2 = 0.25 * (hp1[..., 0, 0] + hp1[..., 1, 1])
        t12 = 0.125 * (hp01[..., 0, 0] + hp01[..., 1, 1])
        return (U2 * t1 * t2 + U1 * t12) / Z
    raise ValueError("su2_single_site_twisted supports up to 2 same-site operators.")


def su2_entropy_and_moments(S: float, lam: Array) -> tuple[Array, Array, Array]:
    r"""Return `(entropy_total, mean_Sz, var_Sz)` for Cartan–Gibbs $\rho_0(\lambda) \propto \exp(\lambda S_z)$.

    All three quantities are exact, overflow-free, and smooth at $\lambda = 0$.
    """
    d = int(round(2 * S + 1))
    ms = jnp.array([S - k for k in range(d)], dtype=lam.dtype)
    x = lam[..., None] * ms
    lse = jax.scipy.special.logsumexp(x, axis=-1)
    w = jnp.exp(x - lse[..., None])
    mu = jnp.sum(w * ms, axis=-1)
    var = jnp.sum(w * (ms - mu[..., None]) ** 2, axis=-1)
    entropy = jnp.sum(lse - lam * mu)
    return entropy, mu, var


def su2_entropy(S: float, lam: Array) -> Array:
    r"""Exact von Neumann entropy (in nats) of a Cartan–Gibbs $\mathrm{SU}(2)^N$ reference."""
    return su2_entropy_and_moments(S, lam)[0]
