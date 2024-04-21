import jax.numpy as jnp
from jax import random
from distrax import Bijector, Transformed, Uniform
from flax import linen as nn
import matplotlib.pyplot as plt
import numpy as np


class DirectNonCompactProjection(Bijector):
    event_ndims = 0

    def __init__(self, scale):
        super().__init__(event_ndims_in=self.event_ndims)
        self.scale = scale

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


class DirectU1FlowModel(nn.Module):
    def setup(self):
        self.scale = self.param("scale", nn.initializers.ones, ())
        self.bijector = DirectNonCompactProjection(scale=self.scale)
        self.base_dist = Uniform(low=-jnp.pi, high=jnp.pi)

    def log_prob(self, x):
        transformed_dist = Transformed(self.base_dist, self.bijector)
        return transformed_dist.log_prob(x)

    def __call__(self, x, reverse=False):
        if reverse:
            return self.log_prob(x)
        else:
            return self.inverse_log_prob(x)

    def sample(self, key, sample_shape):
        samples = self.base_dist.sample(seed=key, sample_shape=sample_shape)
        transformed_samples, _ = self.bijector.forward_and_log_det(samples)
        return transformed_samples

    def inverse_log_prob(self, y):
        x_values, log_det_values = self.bijector.inverse_and_log_det(y)
        return log_det_values


# Initialize the model with dummy data to ensure attributes are accessible
dummy_key = random.PRNGKey(1)  # Dummy key for initialization
model = DirectU1FlowModel()
params = model.init(dummy_key, jnp.ones((1,)))  # Initialize with dummy data

# Generate samples
sample_shape = (5000,)
key = random.PRNGKey(42)
samples = model.apply(params, key, sample_shape, method=model.sample)

# Compute PDF values using the new method
# y_values = jnp.linspace(0, 2 * jnp.pi, 100)
y_values = jnp.linspace(-jnp.pi, jnp.pi, 100)
log_det_values = model.apply(params, y_values, method=model.inverse_log_prob)
pdf_values = jnp.exp(log_det_values)
# Normalize pdf_values
pdf_values /= jnp.trapezoid(pdf_values, y_values)
print(f"Normalized pdf_values: {pdf_values}")

# Plotting
plt.figure(figsize=(10, 5))
plt.hist(samples, bins=100, density=True, alpha=0.75, label="Histogram of Transformed Samples")
plt.plot(y_values, pdf_values, label="Normalized PDF from Inverse Function", color="red")
plt.title("Comparison of Transformed Distribution and Normalized Theoretical PDF")
plt.xlabel("y")
plt.ylabel("Probability Density")
plt.legend()
plt.grid(True)
plt.show()
