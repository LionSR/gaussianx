import jax.numpy as jnp
from jax import random
import matplotlib.pyplot as plt


# Re-defining the DirectNonCompactProjection Bijector functions for completeness
def forward_and_log_det(scale, x):
    tan_half_x = jnp.tan(x / 2)
    y = 2 * jnp.arctan(jnp.exp(scale) * tan_half_x)
    log_det = jnp.log(jnp.exp(-scale) * (jnp.cos(x / 2)) ** 2 + jnp.exp(scale) * (jnp.sin(x / 2)) ** 2)
    return y, log_det


def inverse_and_log_det(scale, y):
    tan_half_y = jnp.tan(y / 2)
    x = 2 * jnp.arctan(tan_half_y / jnp.exp(scale))
    _, forward_log_det = forward_and_log_det(scale, x)
    log_det = -forward_log_det
    return x, log_det


# Function to generate samples
def generate_samples(scale, key, sample_shape):
    # Sample from uniform distribution
    # samples = random.uniform(key, sample_shape, minval=-jnp.pi, maxval=jnp.pi)
    samples = random.uniform(key, sample_shape, minval=-jnp.pi, maxval=jnp.pi)
    # Apply forward transformation
    transformed_samples, _ = forward_and_log_det(scale, samples)
    return transformed_samples


# Function to compute PDF
def compute_pdf(scale, y_values):
    _, log_det_values = inverse_and_log_det(scale, y_values)
    pdf_values = jnp.exp(-log_det_values)
    # Normalize pdf_values
    pdf_values /= jnp.trapezoid(pdf_values, y_values)
    return pdf_values


# Parameters
scale = 1.0
sample_shape = (10000,)
key = random.PRNGKey(42)

# Generate samples
samples = generate_samples(scale, key, sample_shape)

# Compute PDF values
y_values = jnp.linspace(-jnp.pi, jnp.pi, 100)
pdf_values = compute_pdf(scale, y_values)

# Plotting
plt.figure(figsize=(10, 5))
plt.hist(samples, bins=50, density=True, alpha=0.75, label="Histogram of Transformed Samples")
plt.plot(y_values, pdf_values, label="Computed PDF", color="red")
plt.title("Histogram of Transformed Samples vs. Computed PDF")
plt.xlabel("y")
plt.ylabel("Density")
plt.legend()
plt.show()
