r"""Canonical point transformations in the coordinate basis.

The inverse map returns `(z, logdet)` — the preimage $z = f^{-1}(x)$ and
$\ln\left|\det(\partial z / \partial x)\right|$ — for one configuration. It must be a
differentiable bijection with a consistent reference measure. Use `vmap` for
batches, and sum elementwise log derivatives only when the Jacobian is diagonal
or triangular.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array


def pullback_log_amplitude(log_psi, inverse, x):
    r"""Transform a ket by the square root of the inverse Jacobian: $\ln\psi(x) = \ln\psi_0(z) + \frac{1}{2}\ln\left|\det(\partial z / \partial x)\right|$."""
    z, logdet = inverse(x)
    return log_psi(z) + logdet / 2


def pullback_log_kernel(log_kernel, inverse, x, y):
    r"""Transform both legs of a kernel $\rho(x, y)$; on the diagonal $x = y$ this yields one Jacobian factor."""
    z, logdet_x = inverse(x)
    w, logdet_y = inverse(y)
    return log_kernel(z, w) + (logdet_x + logdet_y) / 2


def local_kinetic(log_kernel, x):
    r"""Evaluate $\sum_i \partial_{x_i} \partial_{y_i} \rho(x, y) / \rho(x, x)$ at $y = x$ from `log_kernel`.

    Each leg is differentiated before the two are identified. Averaged over
    the diagonal density, this equals $\langle P^2 \rangle / 4$ for $[X, P] = 2i$.
    It is real for a Hermitian kernel; the caller takes the real part.
    """
    first, second = jax.jacfwd(log_kernel, (0, 1))(x, x)
    mixed = jax.jacfwd(jax.jacfwd(log_kernel, 0), 1)(x, x)
    return first @ second + jnp.trace(mixed)


def _over(fun, c2, c4, t):
    r"""Compute $f(t)/t$ for an odd function $f(t) = t + c_2 t^3 + c_4 t^5 + \dots$, smooth through $t = 0$."""
    small = abs(t) < 1e-3
    safe = jnp.where(small, 1.0, t)
    return jnp.where(small, 1 + t * t * (c2 + c4 * t * t), fun(safe) / safe)


class Asinh(NamedTuple):
    r"""Odd elementwise bijection $x = \operatorname{asinh}(a z) / a$ of every coordinate.

    The scale `a` is a scalar real leaf or one value per coordinate. It compresses
    the tails; $a$ and $-a$ give the same map, and $a = 0$ is the identity with
    finite derivatives in $a$ there.
    """

    a: Array

    def forward(self, z: Array) -> Array:
        return z * _over(jnp.arcsinh, -1 / 6, 3 / 40, self.a * z)

    def inverse(self, x: Array) -> tuple[Array, Array]:
        r"""Return preimage $z = \sinh(a x)/a$ and $\ln\left|\det(\partial z / \partial x)\right| = \sum_i \ln\cosh(a_i x_i)$."""
        t = self.a * x
        logdet = jnp.sum(jnp.logaddexp(t, -t) - jnp.log(2.0))
        return x * _over(jnp.sinh, 1 / 6, 1 / 120, t), logdet
