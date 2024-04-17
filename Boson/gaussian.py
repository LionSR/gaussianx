import netket as nk
import jax
import jax.numpy as jnp
from flax import linen as nn


class Gaussian(nn.Module):
    """Complex Gaussian wavefunction ansatz for a single bosonic variable."""

    @nn.compact
    def __call__(self, x):
        # Automatically determine the dimension d from the input x
        d = x.shape[-1]

        # mu as a vector of length d
        mu = self.param("mu", nn.initializers.zeros, (d,))

        # sigma as a vector of length d, representing the diagonal of the covariance matrix
        sigma = self.param("sigma", nn.initializers.constant(value=0.5), (d,))

        # Compute the squared normalized differences
        normalized_diff = (x - mu) / sigma

        # Return the exponent part of the multivariate Gaussian
        return -0.5 * jnp.sum(normalized_diff**2, axis=-1)


# Define the Hamiltonian for a harmonic oscillator
mass = 1.0
omega = 1.0
hi = nk.hilbert.Particle(N=1, L=(jnp.inf,), pbc=False)
kinetic_energy = nk.operator.KineticEnergy(mass=mass, hilbert=hi)
potential_energy = nk.operator.PotentialEnergy(
    hi, lambda x: 0.5 * mass * omega**2 * jnp.sum(x**2, axis=-1)
)
ha = kinetic_energy + potential_energy


# Setup the variational Monte Carlo method with Metropolis-Hastings local sampling
sa = nk.sampler.MetropolisGaussian(hilbert=hi, sigma=0.01)


# Initialize the model
ma = Gaussian()

# Variational Quantum State
vs = nk.vqs.MCState(sa, ma, n_samples=4096)

op = nk.optimizer.Sgd(learning_rate=0.01)
vmc = nk.VMC(hamiltonian=ha, optimizer=op, variational_state=vs)

# Run the optimization
vmc.run(n_iter=1000, out="vmc_output")
