import netket as nk
import netketf as nkf
import jax.numpy as jnp

# Define the Hamiltonian for the lattice gauge theory

# $ H_{1 \text { plaq }}=-2 g^2 \frac{\partial^2}{\partial \theta^2}+\frac{1}{g^2}(1-\cos \theta)$/

N = 1
hi = nk.hilbert.Particle(N=1, L=(jnp.inf,), pbc=False)

g = 0.5
mass = 2 * g**2

kinetic_energy = nk.operator.KineticEnergy(mass=mass, hilbert=hi)


def potential_function(theta):
    cosine_potential = 1 - jnp.sum(jnp.cos(theta), axis=-1)
    return cosine_potential


potential_energy = nk.operator.PotentialEnergy(hi, potential_function, coefficient=1 / (g**2))
ha = kinetic_energy + potential_energy

ma = nkf.models.DirectU1Flow()

sa = nkf.sampler.U1FlowSampler(hilbert=hi)

# Variational Quantum State
vs = nk.vqs.MCState(sa, ma, n_samples=4096)

op = nk.optimizer.Sgd(learning_rate=0.01)
log = nk.logging.RuntimeLog()
vmc = nk.VMC(hamiltonian=ha, optimizer=op, variational_state=vs)

# Run the optimization
vmc.run(n_iter=100, out=log)

nkf.utils.plot_logger_energy(logs=log, labels="Flow Ansatz", title="Energy", filename="loss_flow", dir_name="figs")
