"""Run separately with the spin package installed; no VarGaussX dependency."""

import netket as nk
import numpy as np
from netketx.models import BackflowSBS, GraphFeatures

L = 8
graph = nk.graph.Chain(L, pbc=False)
hi = nk.hilbert.Spin(0.5, N=L)
H = nk.operator.Ising(hi, graph, J=-1, h=1)
encoder = GraphFeatures(tuple(map(tuple, graph.edges())))
model = BackflowSBS(hi, (tuple(range(L)),), bond_dim=2, encoder=encoder)
sampler = nk.sampler.MetropolisLocal(hi, n_chains=32, sweep_size=L)


def run(seed):
    state = nk.vqs.MCState(
        sampler, model, n_samples=256, n_discard_per_chain=5, seed=seed
    )
    driver = nk.driver.VMC_SR(
        H,
        nk.optimizer.Sgd(learning_rate=0.02),
        variational_state=state,
        diag_shift=0.05,
        mode="real",
    )
    driver.run(n_iter=120, show_progress=False)
    # Fresh chains, no further parameter updates.
    probe = nk.vqs.MCState(
        sampler,
        model,
        variables=state.variables,
        n_samples=8192,
        n_discard_per_chain=64,
        seed=seed + 100000,
        chunk_size=256,
    )
    energy = np.asarray(probe.local_estimators(H)).real
    spins = np.asarray(probe.samples)
    zz = (spins[..., :-1] * spins[..., 1:]).mean(axis=-1)
    mx = -(energy + (L - 1) * zz) / L
    print(
        "seed",
        seed,
        "parameters",
        state.n_parameters,
        "Rhat",
        float(nk.stats.statistics(energy).R_hat),
    )
    for key, x in [("energy/site", energy / L), ("mx", mx), ("zz", zz)]:
        means = x.mean(axis=1)
        print(key, means.mean(), "SE", means.std(ddof=1) / np.sqrt(len(means)))


if __name__ == "__main__":
    for seed in (42, 43, 44):
        run(seed)
