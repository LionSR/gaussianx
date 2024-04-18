import jax
import jax.numpy as jnp
from flax import linen as nn


class SimpleAffineFlow(nn.Module):
    input_dim: int

    def setup(self):
        self.a = self.param("a", nn.initializers.ones, (self.input_dim,))
        self.b = self.param("b", nn.initializers.zeros, (self.input_dim,))

    def __call__(self, x):
        return self.forward(x)

    def forward(self, x):
        return self.a * x + self.b

    def reverse(self, y):
        return (y - self.b) / self.a

    def log_det_jacobian(self, x):
        return jnp.sum(jnp.log(jnp.abs(self.a)))


class NormalizingFlow(nn.Module):
    bijection: nn.Module

    @nn.compact
    def __call__(self, x):
        # Define the base distribution as a multivariate Gaussian
        mean = self.param("mean", nn.initializers.zeros, x.shape)
        scale_diag = self.param("scale_diag", nn.initializers.ones, x.shape)

        # Compute base samples from the input using the reverse transformation
        base_samples = self.bijection.reverse(x)

        # Compute the log-probability of the input samples
        log_prob = jax.scipy.stats.multivariate_normal.logpdf(base_samples, mean=mean, cov=jnp.diag(scale_diag)) + self.bijection.log_det_jacobian(x)

        return log_prob

    def sample(self, seed, sample_shape=()):
        mean = self.param("mean")
        scale_diag = self.param("scale_diag")

        rng = self.make_rng("sample")
        base_samples = jax.random.multivariate_normal(rng, mean=mean, cov=jnp.diag(scale_diag), shape=sample_shape)
        transformed_samples = self.bijection(base_samples)
        return transformed_samples
