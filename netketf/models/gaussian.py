import jax
import jax.numpy as jnp
from flax import linen as nn


class Gaussian(nn.Module):
    input_dim: int
    diag: bool = True

    def setup(self):
        self.mean = self.param("mean", nn.initializers.zeros, (self.input_dim,))

        if self.diag:
            self.scale_diag = self.param("scale_diag", nn.initializers.ones, (self.input_dim,))
        else:
            self.cov = self.param("cov", nn.initializers.normal(stddev=0.01), (self.input_dim, self.input_dim))

    def __call__(self, x):
        if self.diag:
            log_prob = jax.scipy.stats.multivariate_normal.logpdf(x, mean=self.mean, cov=jnp.diag(self.scale_diag))
        else:
            log_prob = jax.scipy.stats.multivariate_normal.logpdf(x, mean=self.mean, cov=self.cov + jnp.eye(self.input_dim))

        return 0.5 * log_prob
