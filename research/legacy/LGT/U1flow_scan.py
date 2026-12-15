import netket as nk
import netketf as nkf
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

# Import the benchmark functions
from scipy import special

# Define the model dictionary
models = {
    "DirectU1Flow": (nkf.models.DirectU1Flow, nkf.sampler.U1FlowSampler),
    "DirectU1FlowAlpha": (nkf.models.DirectU1FlowAlpha, nkf.sampler.U1FlowSamplerAlpha),
    "DirectU1FlowAlphaBeta": (nkf.models.DirectU1FlowAlphaBeta, nkf.sampler.U1FlowSamplerAlphaBeta),
    "DirectU1FlowAlphaDeep": (nkf.models.DirectU1FlowAlphaDeep, nkf.sampler.U1FlowSamplerAlphaDeep),
}


def E_mat(g_square):  # ground state
    q_mat = -1 / g_square**2
    a_mat = special.mathieu_a(0, q_mat)
    E_mat = 1 / g_square + g_square * a_mat / 2
    return E_mat


def run_simulation(g_square, model_name):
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
    # ma = nkf.models.DirectU1FlowAlphaBeta()
    # sa = nkf.sampler.U1FlowSamplerAlphaBeta(hilbert=hi)
    model_class, sampler_class = models[model_name]
    ma = model_class()
    sa = sampler_class(hilbert=hi)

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
    params = vs.parameters
    return last_energy, params


energy_values = []
exact_gs_energies = []

gvec_square = np.arange(0.1, 4.1, 0.1)
# gvec_square = np.arange(0.5, 4.1, 0.5)
# gvec_square = np.arange(1.0, 4.1, 0.1)

# Specify the model name you want to use
# model_name = "DirectU1FlowAlphaDeep"
# model_name = "DirectU1FlowAlpha"
model_name = "DirectU1FlowAlphaBeta"

energy_values = []
for g_square in gvec_square:
    exact_gs_energies.append(E_mat(g_square))
    print(f"g^2={g_square}, E_exact={E_mat(g_square)}")
    energy, params = run_simulation(g_square, model_name)
    print(f"vs.parameters={params}")
    energy_values.append(energy)


# Plot the last recorded energy value as a function of gvec_square
plt.plot(gvec_square, energy_values, "o-", label="U(1) Flow")
plt.plot(gvec_square, exact_gs_energies, "x-", label="Exact GS Energy")
plt.xlabel("g²")
plt.ylabel("E")
plt.title("Energy vs g_square")
plt.legend()
plt.savefig(f"figs/one_plaquette_{model_name}.pdf", bbox_inches="tight")
plt.show()
