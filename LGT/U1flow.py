import netket as nk
import netketf as nkf
import jax.numpy as jnp
import jax
import argparse

# Define the Hamiltonian for the lattice gauge theory

# $ H_{1 \text { plaq }}=-2 g^2 \frac{\partial^2}{\partial \theta^2}+\frac{1}{g^2}(1-\cos \theta)$/

# Parse command line arguments for g2
parser = argparse.ArgumentParser(description="Lattice Gauge Theory Simulation")
parser.add_argument("--g2", type=float, required=True, help="Coupling constant squared")
args = parser.parse_args()

N = 1
hi = nk.hilbert.Particle(N=1, L=(jnp.inf,), pbc=False)

g2 = args.g2
mass = 4 * g2

kinetic_energy = nk.operator.KineticEnergy(mass=mass, hilbert=hi)


def potential_function(theta):
    cosine_potential = 1 - jnp.sum(jnp.cos(theta), axis=-1)
    return cosine_potential


potential_energy = nk.operator.PotentialEnergy(hi, potential_function, coefficient=1 / g2)
ha = kinetic_energy + potential_energy

ma = nkf.models.DirectU1Flow()
dummy_key = jax.random.PRNGKey(1)  # Dummy key for initialization
params = ma.init(dummy_key, jnp.ones((1,)))  # Initialize with dummy data

sa = nkf.sampler.U1FlowSampler(hilbert=hi)

# Variational Quantum State
vs = nk.vqs.MCState(sa, ma, n_samples=4096)
# print(f"vs.parameters={vs.parameters}")

# σ = vs.sample(n_samples=16)
# print(f"σ.shape={σ.shape}")
# print(f"σ={σ}")

# log_psi = vs.log_value(σ)
# print(f"log_psi.shape={log_psi.shape}")

op = nk.optimizer.Sgd(learning_rate=0.03)
sr = nk.optimizer.SR(diag_scale=0.01)
# log = nk.logging.RuntimeLog()
log_filename = f"data/u1flow_g2value{g2}"
vmc = nk.VMC(hamiltonian=ha, optimizer=op, variational_state=vs, preconditioner=sr)

# Run the optimization
vmc.run(n_iter=1000, out=log_filename)
# nkf.utils.plot_logger_energy(logs=log_filename, labels="Flow Ansatz", title="Energy", filename=f"energy_u1flow_g2value{g2}", dir_name="figs")
