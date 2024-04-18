import jax
import jax.numpy as jnp
from flax import linen as nn


class Gaussian(nn.Module):
    @nn.compact
    def __call__(self, x):
        # Define the base distribution as a multivariate Gaussian
        loc = self.param("loc", nn.initializers.zeros, x.shape[-1])
        scale_diag = self.param("scale_diag", nn.initializers.ones, x.shape[-1])

        # Compute base samples from the input using the reverse transformation
        # Compute the log-probability of the input samples
        log_prob = jax.scipy.stats.multivariate_normal.logpdf(x, mean=loc, cov=jnp.diag(scale_diag))
        return 0.5 * log_prob

    def sample(self, rng, sample_shape=()):
        base_samples = jax.random.multivariate_normal(rng, mean=self.param("loc"), cov=jnp.diag(self.param("scale_diag")), shape=sample_shape)
        return base_samples
