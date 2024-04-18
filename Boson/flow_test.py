import netket as nk
import jax.numpy as jnp
from matplotlib import pyplot as plt

from netketf.sampler.flow_sampler import FlowSampler
from netketf.models.normalizing_flow import NormalizingFlow, AffineTransform

# Define the Hamiltonian for a harmonic oscillator with an optional quartic term
N = 10
mass = 1.0
omega = 1.0
quartic_coefficient = 0.1  # Coefficient for the x^4 term, set to 0 to disable

hi = nk.hilbert.Particle(N=N, L=(jnp.inf,), pbc=False)

kinetic_energy = nk.operator.KineticEnergy(mass=mass, hilbert=hi)


def potential_function(x):
    harmonic_potential = 0.5 * mass * omega**2 * jnp.sum(x**2, axis=-1)
    quartic_potential = quartic_coefficient * jnp.sum(x**4, axis=-1)
    return harmonic_potential + quartic_potential


potential_energy = nk.operator.PotentialEnergy(hi, potential_function)
ha = kinetic_energy + potential_energy


# Define the normalizing flow model
diag = False
bijection = AffineTransform(input_dim=N)
ma = NormalizingFlow(bijection=bijection, input_dim=N, diag=diag)

# Define the sampler
sa = FlowSampler(hilbert=hi, diag=diag)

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
plt.savefig("figs/loss_flow.pdf")

# Print the optimized parameters of the variational state
# print(vs.parameters)