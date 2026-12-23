r"""Canonical point transformations in the coordinate basis.

A bijection $x=f(z)$ acts on states as the unitary
$(U_f\psi_0)(x)=\psi_0(f^{-1}(x))\,|\det(\partial z/\partial x)|^{1/2}$. A normalizing flow is such a
map with learned parameters: `Coupling` layers joined by `Chain`. If $z$ is drawn from
the reference state, $f(z)$ is an independent sample of the transformed one.

Every map has `forward(z)`, which returns $x$, and `inverse(x)`. The inverse map returns `(z, logdet)` — the preimage $z = f^{-1}(x)$ and
$\ln\left|\det(\partial z / \partial x)\right|$ — for one configuration. It must be a
differentiable bijection with a consistent reference measure. Use `vmap` for
batches, and sum elementwise log derivatives only when the Jacobian is diagonal
or triangular.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, NamedTuple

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
    r"""Odd elementwise bijection $x = \mathrm{asinh}(a z) / a$ of every coordinate.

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


def affine(z: Array, scale: Array, shift: Array) -> tuple[Array, Array]:
    r"""The map $x=e^sz+t$ of the real line and $\ln(dx/dz)$."""
    return jnp.exp(scale) * z + shift, scale


def affine_inverse(x: Array, scale: Array, shift: Array) -> tuple[Array, Array]:
    r"""Inverse of `affine` and $\ln(dz/dx)$."""
    return jnp.exp(-scale) * (x - shift), -scale


def moebius(z: Array, scale: Array, shift: Array) -> tuple[Array, Array]:
    r"""The map $\tan\frac{x-t}{2}=e^s\tan\frac z2$ of the circle and $\ln(dx/dz)$.

    It is smooth and one-to-one on the whole circle, including $z=\pi$.
    """
    c, s = jnp.cos(z / 2), jnp.sin(z / 2)
    a, b = jnp.exp(-scale / 2) * c, jnp.exp(scale / 2) * s
    # The branch of the angle does not matter for periodic functions.
    return 2 * jnp.arctan2(b, a) + shift, -jnp.log(a**2 + b**2)


def moebius_inverse(x: Array, scale: Array, shift: Array) -> tuple[Array, Array]:
    r"""Inverse of `moebius` and $\ln(dz/dx)$."""
    return moebius(x - shift, -scale, 0.0)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class Coupling:
    r"""Change some coordinates by a map whose scale and shift depend on the others.

    `network(params, y)` receives the coordinates with the `active` ones set to zero and
    returns `(scale, shift)`, each with one entry per coordinate. It is arbitrary, since
    the inverse never inverts it. For angles it must be periodic, for instance a function of
    $\cos y$ and $\sin y$; take `moebius` and `moebius_inverse` as the elementwise map.
    """

    params: Any
    network: Callable[[Any, Array], tuple[Array, Array]] = field(metadata={"static": True})
    active: tuple[bool, ...] = field(metadata={"static": True})
    map: Callable = field(default=affine, metadata={"static": True})
    map_inverse: Callable = field(default=affine_inverse, metadata={"static": True})

    def _apply(self, elementwise: Callable, y: Array) -> tuple[Array, Array]:
        active = jnp.asarray(self.active)
        new, log_slope = elementwise(y, *self.network(self.params, jnp.where(active, 0, y)))
        return jnp.where(active, new, y), jnp.sum(jnp.where(active, log_slope, 0))

    def forward(self, z: Array) -> Array:
        """Image of one configuration."""
        return self._apply(self.map, z)[0]

    def inverse(self, x: Array) -> tuple[Array, Array]:
        r"""Preimage $z$ and $\ln|\det(\partial z/\partial x)|$."""
        return self._apply(self.map_inverse, x)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class Chain:
    """Maps applied one after the other, the first one to the reference coordinates."""

    maps: tuple

    def forward(self, z: Array) -> Array:
        """Image of one configuration."""
        for f in self.maps:
            z = f.forward(z)
        return z

    def inverse(self, x: Array) -> tuple[Array, Array]:
        r"""Preimage $z$ and $\ln|\det(\partial z/\partial x)|$."""
        total = jnp.zeros((), x.dtype)
        for f in reversed(self.maps):
            x, logdet = f.inverse(x)
            total = total + logdet
        return x, total
