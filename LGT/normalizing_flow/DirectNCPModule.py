import jax.numpy as jnp
from flax import linen as nn
from distrax import Bijector


class DirectNCPModule(nn.Module):
    def setup(self):
        self.scale = self.param("scale", nn.initializers.ones, ())

    def forward_and_log_det(self, x):
        tan_half_x = jnp.tan(x / 2)
        y = 2 * jnp.arctan(jnp.exp(self.scale) * tan_half_x)
        log_det = -jnp.log(jnp.exp(-self.scale) * (jnp.cos(x / 2)) ** 2 + jnp.exp(self.scale) * (jnp.sin(x / 2)) ** 2)
        return y, log_det

    def inverse_and_log_det(self, y):
        tan_half_y = jnp.tan(y / 2)
        x = 2 * jnp.arctan(tan_half_y / jnp.exp(self.scale))
        _, forward_log_det = self.forward_and_log_det(x)
        log_det = -forward_log_det
        return x, log_det

    def __call__(self, x):
        return self.forward_and_log_det(x)
