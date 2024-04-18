import jax
import jax.numpy as jnp
from flax import linen as nn


class Gaussian(nn.Module):
    input_dim: int

    def setup(self):
        self.mean = self.param("mean", nn.initializers.zeros, (self.input_dim,))
        self.scale_diag = self.param("scale_diag", nn.initializers.ones, (self.input_dim,))

    def __call__(self, x):
        log_prob = jax.scipy.stats.multivariate_normal.logpdf(x, mean=self.mean, cov=jnp.diag(self.scale_diag))
        return 0.5 * log_prob
