import jax
import jax.numpy as jnp
from flax import linen as nn


class AffineTransform(nn.Module):
    input_dim: int

    def setup(self):
        self.a = self.param("a", nn.initializers.ones, (self.input_dim,))
        self.b = self.param("b", nn.initializers.zeros, (self.input_dim,))

    def __call__(self, x, reverse=False):
        a = self.a
        b = self.b
        if reverse:
            y = self.reverse(x, a, b)
            log_det_jacobian = self.inverse_log_det_jacobian(x, a, b)
        else:
            y = self.forward(x, a, b)
            log_det_jacobian = self.forward_log_det_jacobian(x, a, b)
        return y, log_det_jacobian

    def forward(self, x, a, b):
        return a * x + b

    def reverse(self, y, a, b):
        return (y - b) / a

    def log_det_jacobian(self, x, a):
        return jnp.sum(jnp.log(jnp.abs(a)), axis=-1)

    def inverse_log_det_jacobian(self, y, a, b):
        return -self.log_det_jacobian(self.reverse(y, a, b), a)

    def forward_log_det_jacobian(self, x, a, b):
        return self.log_det_jacobian(x, a)


class NormalizingFlow(nn.Module):
    bijection: nn.Module
    input_dim: int
    diag: bool = True

    def setup(self):
        self.mean = self.param("mean", nn.initializers.zeros, (self.input_dim,))

        if self.diag:
            self.scale_diag = self.param("scale_diag", nn.initializers.ones, (self.input_dim,))
        else:
            self.cov = self.param("cov", nn.initializers.normal(stddev=0.01), (self.input_dim, self.input_dim))

    def __call__(self, x):
        base_samples, log_det_jacobian = self.bijection(x, reverse=True)

        if self.diag:
            log_prob = jax.scipy.stats.multivariate_normal.logpdf(
                base_samples, mean=self.mean, cov=jnp.diag(self.scale_diag)
            ) + log_det_jacobian
        else:
            log_prob = jax.scipy.stats.multivariate_normal.logpdf(
                base_samples, mean=self.mean, cov=self.cov + jnp.eye(self.input_dim)
            ) + log_det_jacobian

        return log_prob
