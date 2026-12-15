import jax.numpy as jnp
from jax import random
import matplotlib.pyplot as plt


# Re-defining the DirectNonCompactProjection Bijector functions for completeness
def forward_and_log_det(alpha, beta, z):
    tan_half_z = jnp.tan(z / 2)
    x = 2 * jnp.arctan(alpha * tan_half_z + beta)
    log_det = -jnp.log((1 + beta**2) / alpha * (jnp.cos(z / 2)) ** 2 + alpha * (jnp.sin(z / 2)) ** 2 + beta * jnp.sin(z))
    return x, log_det


def inverse_and_log_det(alpha, beta, x):
    tan_half_x = jnp.tan(x / 2)
    z = 2 * jnp.arctan((tan_half_x - beta) / alpha)
    _, forward_log_det = forward_and_log_det(alpha, beta, z)
    log_det = -forward_log_det
    return z, log_det


# Function to generate samples
def generate_samples(alpha, beta, key, sample_shape):
    samples = random.uniform(key, sample_shape, minval=-jnp.pi, maxval=jnp.pi)
    transformed_samples, _ = forward_and_log_det(alpha, beta, samples)
    return transformed_samples


# Function to compute PDF
def compute_pdf(alpha, beta, y_values):
    _, log_det_values = inverse_and_log_det(alpha, beta, y_values)
    pdf_values = jnp.exp(log_det_values)
    pdf_values /= jnp.trapezoid(pdf_values, y_values)
    return pdf_values


# Parameters
alpha = 0.51
beta = 0.1
sample_shape = (10000,)
key = random.PRNGKey(42)

# Generate samples
samples = generate_samples(alpha, beta, key, sample_shape)

# Compute PDF values
y_values = jnp.linspace(-jnp.pi, jnp.pi, 100)
pdf_values = compute_pdf(alpha, beta, y_values)

# Plotting
plt.figure(figsize=(10, 5))
plt.hist(samples, bins=50, density=True, alpha=0.75, label="Histogram of Transformed Samples")
plt.plot(y_values, pdf_values, label="Computed PDF", color="red")
plt.title(f"Histogram of Transformed Samples vs. Computed PDF, alpha={alpha}, beta={beta}")
plt.xlabel("y")
plt.ylabel("Density")
plt.savefig(f"pdf_alpha_{alpha}_beta_{beta}.png")
plt.legend()
plt.show()
