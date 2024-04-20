import jax.numpy as jnp
from jax import random
from jax import lax
import distrax
import matplotlib.pyplot as plt


# Define the NonCompactProjection bijector
class NonCompactProjection(distrax.Bijector):
    event_ndims = 0

    def __init__(self, scale):
        super().__init__(event_ndims_in=self.event_ndims)
        self.scale = scale

    def forward_and_log_det(self, x):
        tan_half_x = jnp.tan(x / 2)
        y = 2 * jnp.arctan(jnp.exp(self.scale) * tan_half_x)
        log_det = -self.scale + 2 * jnp.log(jnp.cos(x / 2) / (1 + jnp.exp(2 * self.scale) * tan_half_x**2))
        return y, log_det

    def inverse_and_log_det(self, y):
        f = lambda x: 2 * jnp.arctan(jnp.exp(self.scale) * jnp.tan(x / 2))
        x = self.invert_transform_bisect(y, f)
        log_det = -self.forward_and_log_det(x)[1]  # Use the negative of the forward log_det
        return x, log_det

    # Bisection method for inverse transformation
    def invert_transform_bisect(y, f, tol=1e-5, max_iter=1000, a=0, b=2 * jnp.pi):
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


# Sample from the transformed distribution and plot
key = random.PRNGKey(42)
scale = 0.2
bijector = NonCompactProjection(scale=scale)
base_dist = distrax.Uniform(low=0.0, high=2 * jnp.pi)
samples = base_dist.sample(seed=key, sample_shape=(10000,))
transformed_samples, log_det_jacobian = bijector.forward_and_log_det(samples)

# Plotting
plt.figure(figsize=(8, 4))
plt.hist(transformed_samples, bins=100, density=True, alpha=0.75, label="Transformed Distribution")
plt.title("Probability Density of the Flow Transformed U1 Distribution")
plt.xlabel("x")
plt.ylabel("Density")
plt.legend()
plt.savefig("figs/flow_transform_U1.pdf")
plt.show()
