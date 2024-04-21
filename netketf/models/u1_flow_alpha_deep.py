import jax.numpy as jnp
from distrax import Bijector, Transformed, Uniform
from flax import linen as nn


class DirectNonCompactProjection(Bijector):
    event_ndims = 0

    def __init__(self, alpha):
        super().__init__(event_ndims_in=self.event_ndims)
        self.alpha = alpha

    def forward_and_log_det(self, z):
        tan_half_z = jnp.tan(z / 2)
        x = 2 * jnp.arctan(self.alpha * tan_half_z)
        log_det = -jnp.log(1 / self.alpha * (jnp.cos(z / 2)) ** 2 + self.alpha * (jnp.sin(z / 2)) ** 2)
        return x, log_det

    def inverse_and_log_det(self, x):
        tan_half_x = jnp.tan(x / 2)
        z = 2 * jnp.arctan(tan_half_x / self.alpha)
        _, forward_log_det = self.forward_and_log_det(z)
        log_det = -forward_log_det
        return z, log_det


class DirectU1FlowAlphaDeep(nn.Module):
    num_layers: int = 3

    def setup(self):
        self.alphas = [self.param(f"alpha_{i}", nn.initializers.ones, ()) for i in range(self.num_layers)]
        self.bijectors = [DirectNonCompactProjection(alpha=alpha) for alpha in self.alphas]
        self.base_dist = Uniform(low=-jnp.pi, high=jnp.pi)

    def log_prob(self, x):
        transformed_dist = self.base_dist
        for bijector in reversed(self.bijectors):
            transformed_dist = Transformed(transformed_dist, bijector)
        return transformed_dist.log_prob(x)

    def __call__(self, x, reverse=False):
        if reverse:
            return 0.5 * jnp.sum(self.log_prob(x), axis=-1)
        else:
            return 0.5 * jnp.sum(self.inverse_log_prob(x), axis=-1)

    def sample(self, key, sample_shape):
        samples = self.base_dist.sample(seed=key, sample_shape=sample_shape)
        for bijector in self.bijectors:
            samples, _ = bijector.forward_and_log_det(samples)
        return samples

    def inverse_log_prob(self, y):
        x_values = y
        log_det_values = 0.0
        for bijector in reversed(self.bijectors):
            x_values, log_det = bijector.inverse_and_log_det(x_values)
            log_det_values += log_det
        return log_det_values
