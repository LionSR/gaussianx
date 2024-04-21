import netket as nk
import netketf as nkf
import jax.numpy as jnp
import jax
import matplotlib.pyplot as plt
import numpy as np


# Import the benchmark functions
from scipy import special


def E_mat(g_square):  # ground state
    q_mat = -1 / g_square**2
    a_mat = special.mathieu_a(0, q_mat)
    E_mat = 1 / g_square + g_square * a_mat / 2
    return E_mat


def run_simulation(g_square):
    N = 1
    hi = nk.hilbert.Particle(N=N, L=(jnp.inf,), pbc=False)

    mass = 1 / (4 * g_square)

    kinetic_energy = nk.operator.KineticEnergy(mass=mass, hilbert=hi)

    def potential_function(theta):
        cosine_potential = 1 - jnp.sum(jnp.cos(theta), axis=-1)
        return cosine_potential

    potential_energy = nk.operator.PotentialEnergy(hi, potential_function, coefficient=1 / g_square)
    ha = kinetic_energy + potential_energy

    # ma = nkf.models.DirectU1Flow()
    # sa = nkf.sampler.U1FlowSampler(hilbert=hi)
    # ma = nkf.models.DirectU1FlowAlpha()
    # sa = nkf.sampler.U1FlowSamplerAlpha(hilbert=hi)
    ma = nkf.models.DirectU1FlowAlphaBeta()
    sa = nkf.sampler.U1FlowSamplerAlphaBeta(hilbert=hi)

    # Variational Quantum State
    vs = nk.vqs.MCState(sa, ma, n_samples=4096)

    op = nk.optimizer.Sgd(learning_rate=0.01)
    sr = nk.optimizer.SR(diag_scale=0.01)
    log = nk.logging.RuntimeLog()
    vmc = nk.VMC(hamiltonian=ha, optimizer=op, variational_state=vs, preconditioner=sr)

    # Run the optimization
    vmc.run(n_iter=2000, out=log)

    # Get the last recorded energy value
    last_energy = log.data["Energy"].values[-1]
    # last_scale = vs.parameters["scale"]
    last_alpha = vs.parameters["alpha"]
    return last_energy, last_alpha


energy_values = []
exact_gs_energies = []

gvec_square = np.arange(0.1, 4.1, 0.1)
# gvec_square = np.arange(0.5, 4.1, 0.5)

energy_values = []
for g_square in gvec_square:
    exact_gs_energies.append(E_mat(g_square))
    print(f"g^2={g_square}, E_exact={E_mat(g_square)}")
    energy, alpha = run_simulation(g_square)
    print(f"alpha={alpha}")
    energy_values.append(energy)


# Plot the last recorded energy value as a function of gvec_square
plt.plot(gvec_square, energy_values, "o-", label="U1Flow")
plt.plot(gvec_square, exact_gs_energies, "x-", label="Exact GS Energy")
plt.xlabel("g²")
plt.ylabel("E")
plt.title("Energy vs g_square")
plt.legend()
plt.savefig("figs/one_plaquette_u1flow.pdf", bbox_inches="tight")
plt.show()
