import jax.numpy as jnp
from jax import random
from jax import lax
import distrax
import matplotlib.pyplot as plt
import numpy as np


# Define the NonCompactProjection bijector
class NonCompactProjection(distrax.Bijector):
    event_ndims = 0

    def __init__(self, scale):
        super().__init__(event_ndims_in=self.event_ndims)
        self.scale = scale

    def forward_and_log_det(self, x):
        # Ensure x is within the domain
        x = jnp.mod(x, 2 * jnp.pi)
        tan_half_x = jnp.tan(x / 2)
        y = 2 * jnp.arctan(jnp.exp(self.scale) * tan_half_x)
        # Avoid division by zero or very small numbers
        cos_half_x = jnp.maximum(jnp.cos(x / 2), 1e-10)
        log_det = -self.scale + 2 * jnp.log(cos_half_x / (1 + jnp.exp(2 * self.scale) * tan_half_x**2))
        return y, log_det

    def inverse_and_log_det(self, y):
        f = lambda x: 2 * jnp.arctan(jnp.exp(self.scale) * jnp.tan(x / 2))
        x = self.invert_transform_bisect(y, f)
        _, forward_log_det = self.forward_and_log_det(x)
        log_det = -forward_log_det
        return x, log_det

    # Bisection method for inverse transformation
    def invert_transform_bisect(self, y, f, tol=1e-5, max_iter=1000, a=0, b=2 * jnp.pi):
        def cond_fun(state):
            min_x, max_x, _, i = state
            mid_x = (min_x + max_x) / 2
            err = jnp.max(jnp.abs(y - f(mid_x)))
            return (err > tol) & (i < max_iter)

        def body_fun(state):
            min_x, max_x, _, i = state
            mid_x = (min_x + max_x) / 2
            mid_val = f(mid_x)
            greater_mask = (y > mid_val).astype(jnp.float32)
            new_min_x = greater_mask * mid_x + (1 - greater_mask) * min_x
            new_max_x = (1 - greater_mask) * mid_x + greater_mask * max_x
            return new_min_x, new_max_x, mid_x, i + 1

        min_x = a * jnp.ones_like(y)
        max_x = b * jnp.ones_like(y)
        initial_state = (min_x, max_x, min_x, 0)
        _, _, mid_x, _ = lax.while_loop(cond_fun, body_fun, initial_state)
        return mid_x


# Initialize parameters
key = random.PRNGKey(0)
scale = 0.2
bijector = NonCompactProjection(scale=scale)
base_dist = distrax.Uniform(low=0.0, high=2 * jnp.pi)

# Sample from the base distribution and apply the forward transformation
samples = base_dist.sample(seed=key, sample_shape=(10000,))
transformed_samples, _ = bijector.forward_and_log_det(samples)

# Evaluate the PDF on a grid
y_values = jnp.linspace(0, 2 * jnp.pi, 10)
for y in y_values:
    x_values, log_det_jacobian = bijector.inverse_and_log_det(y)
    pdf_values = (1 / (2 * jnp.pi)) * jnp.exp(-log_det_jacobian)
    print(f"y: {y}, x: {x_values}, pdf: {pdf_values}")

# print(f"y_values: {y_values}")
# print(f"x_values: {x_values}")
# print(f"transformed_samples: {transformed_samples}")
# print(f"log_det_jacobian: {log_det_jacobian}")


# Plotting
plt.figure(figsize=(10, 5))
plt.hist(transformed_samples, bins=100, density=True, alpha=0.75, label="Histogram of Transformed Samples")
plt.plot(y_values, pdf_values, label="PDF from Change of Variables", color="red")
plt.title("Comparison of Transformed Distribution and Theoretical PDF")
plt.xlabel("y")
plt.ylabel("Probability Density")
plt.legend()
plt.grid(True)
plt.show()
