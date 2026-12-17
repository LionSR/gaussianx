r"""Normalized Gaussian kernels in the common $[X, P] = 2i$ position basis."""

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import solve_triangular


class PositionKernel(NamedTuple):
    """One fixed Gaussian factored once for many position pairs.

    Use `from_moments` for a physical pure or mixed covariance. This is a
    derived quantity, not another variational parameterization. Recompute
    it inside the differentiated function if the moments change.
    """

    mean: Array
    factor: Array

    @classmethod
    def from_moments(cls, Delta_R: Array, Gamma_b: Array):
        r"""Factor a single state in blocked $(X, P)$ order. Use `vmap` over states."""
        return cls(Delta_R, jnp.linalg.cholesky(Gamma_b))

    def log_element(self, x: Array, y: Array) -> Array:
        r"""Complex $\ln\langle x | \rho | y \rangle$ for two vectors, with a continuous phase.

        The conditional momentum mean and covariance follow from the three
        blocks of the Cholesky factor, without forming a matrix inverse.
        """
        q, p = jnp.split(self.mean, 2)
        n = q.size
        L = self.factor[:n, :n]
        B = self.factor[n:, :n]
        D = self.factor[n:, n:]
        z = solve_triangular(L, (x + y) / 2 - q, lower=True)
        delta = (x - y) / 2
        width = D.T @ delta
        log_norm = -n * jnp.log(2 * jnp.pi) / 2 - jnp.log(jnp.diag(L)).sum()
        return log_norm - (z @ z + width @ width) / 2 + 1j * (delta @ (p + B @ z))
