import netket as nk
import jax
import jax.numpy as jnp
from flax import linen as nn
from matplotlib import pyplot as plt


class Gaussian(nn.Module):
    """Complex Gaussian wavefunction ansatz for a single bosonic variable."""

    @nn.compact
    def __call__(self, x):
        # Automatically determine the dimension d from the input x
        d = x.shape[-1]

        # mu as a vector of length d
        mu = self.param("mu", nn.initializers.zeros, (d,))

        # sigma as a vector of length d, representing the diagonal of the covariance matrix
        sigma = self.param("sigma", nn.initializers.constant(value=0.6), (d,))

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

sa = nk.sampler.MetropolisGaussian(hilbert=hi, sigma=0.02, sweep_size=10)
ma = Gaussian()

# Variational Quantum State
vs = nk.vqs.MCState(sa, ma, n_samples=4096)

op = nk.optimizer.Sgd(learning_rate=0.01)
log = nk.logging.RuntimeLog()
vmc = nk.VMC(hamiltonian=ha, optimizer=op, variational_state=vs)

# Run the optimization
vmc.run(n_iter=100, out=log)

print(log["Energy"])
# Plot the training curve
plt.figure()
plt.plot(log["Energy"]["iters"], log["Energy"]["Mean"], label="Energy")
plt.xlabel("Iteration")
plt.ylabel("Energy")
plt.legend()
plt.savefig("figs/training_curve.pdf")

# Print the optimized parameters of the variational state
print(vs.parameters)
