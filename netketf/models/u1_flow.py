import jax.numpy as jnp
from distrax import Bijector, Transformed, Uniform
from flax import linen as nn


class DirectNonCompactProjection(Bijector):
    event_ndims = 0

    def __init__(self, scale):
        super().__init__(event_ndims_in=self.event_ndims)
        self.scale = scale

    def forward_and_log_det(self, z):
        tan_half_z = jnp.tan(z / 2)
        x = 2 * jnp.arctan(jnp.exp(self.scale) * tan_half_z)
        log_det = -jnp.log(jnp.exp(-self.scale) * (jnp.cos(z / 2)) ** 2 + jnp.exp(self.scale) * (jnp.sin(z / 2)) ** 2)
        return x, log_det

    def inverse_and_log_det(self, x):
        tan_half_x = jnp.tan(x / 2)
        z = 2 * jnp.arctan(tan_half_x / jnp.exp(self.scale))
        _, forward_log_det = self.forward_and_log_det(z)
        log_det = -forward_log_det
        return z, log_det


class DirectU1Flow(nn.Module):
    def setup(self):
        self.scale = self.param("scale", nn.initializers.ones, ())
        self.bijector = DirectNonCompactProjection(scale=self.scale)
        self.base_dist = Uniform(low=-jnp.pi, high=jnp.pi)

    def log_prob(self, x):
        transformed_dist = Transformed(self.base_dist, self.bijector)
        return transformed_dist.log_prob(x)

    def __call__(self, x, reverse=False):
        if reverse:
            return 0.5 * jnp.sum(self.log_prob(x), axis=-1)
        else:
            return 0.5 * jnp.sum(self.inverse_log_prob(x), axis=-1)

    def sample(self, key, sample_shape):
        samples = self.base_dist.sample(seed=key, sample_shape=sample_shape)
        transformed_samples, _ = self.bijector.forward_and_log_det(samples)
        return transformed_samples

    def inverse_log_prob(self, y):
        x_values, log_det_values = self.bijector.inverse_and_log_det(y)
        return log_det_values
