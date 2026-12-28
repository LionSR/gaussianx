"""Ground, Gibbs and Rényi-2 states of the open Ising chain by variational Monte Carlo; writes `vmc.csv`.

It runs in the environment of netketx and does not import gaussianx.
"""

import csv
from pathlib import Path

import numpy as np
from flax import serialization
from netketx.experiment import (
    MPDO,
    MPS,
    SR,
    DoubledSR,
    Experiment,
    FromRun,
    Identity,
    ImaginaryTime,
    Ising,
    Renyi,
    Sampling,
    evaluate,
    replace,
    train,
)
from netketx.experiment.vmc import variational_state

HERE = Path(__file__).resolve().parent
L = 8
CHAIN = Ising(L=L, J=-1.0, h=1.0)  # In netketx the coupling is +J sum ZZ.
SAMPLING = Sampling(rule="direct", samples=2048, diagonal_samples=2048)
GROUND = Experiment(problem=CHAIN, ansatz=MPS(bond_dim=6), sampling=SAMPLING, optimizer=SR(lr=0.05), steps=300)
GIBBS = Experiment(
    problem=CHAIN,
    ansatz=MPDO(bond_dim=6, kraus_dim=2),
    objective=ImaginaryTime(),
    start=Identity(),
    sampling=SAMPLING,
    optimizer=SR(lr=0.01, diag_shift=0.001),  # lr is the step in beta
)
RENYI = Experiment(
    problem=CHAIN,
    ansatz=MPDO(bond_dim=6, kraus_dim=4),
    objective=Renyi(beta=1.0),
    sampling=SAMPLING,
    optimizer=DoubledSR(lr=0.2, decay=500, diag_shift=0.001),
    steps=500,
)


def states(seed):
    """Train the states of one seed: name of the ensemble, inverse temperature and finished run."""
    root = HERE / "runs"
    yield "ground", np.inf, train(replace(GROUND, seed=seed), root=root)
    gibbs, reached = replace(GIBBS, seed=seed), 0.0
    for beta in (0.5, 1.0, 2.0, 4.0):
        run = train(replace(gibbs, steps=round((beta - reached) / gibbs.optimizer.lr)), root=root)
        yield "gibbs", beta, run
        gibbs, reached = replace(gibbs, start=FromRun(run=run.id)), beta
    for beta in (0.5, 1.0, 2.0, 4.0):
        yield "renyi2", beta, train(replace(RENYI, seed=seed, objective=Renyi(beta=beta)), root=root)


def averages(run):
    """Exact averages of a trained state, and the sampled ones with their standard errors."""
    hamiltonian, hi, lattice = CHAIN.build()
    state = variational_state(run.experiment, hi, lattice, hamiltonian)
    state.variables = serialization.from_state_dict(state.variables, run.variables())
    if run.experiment.ansatz.mixed:
        rho = np.asarray(state.to_matrix())
    else:
        psi = np.asarray(state.to_array())
        rho = np.outer(psi, psi.conj())
    rho = rho / np.trace(rho)
    p = np.linalg.eigvalsh(rho)
    p = p[p > 0]
    row = {"renyi2": -np.log((p**2).sum()) / L, "entropy": -(p * np.log(p)).sum() / L}

    operators = CHAIN.observables(hi, lattice, complete=True) | {"Energy": hamiltonian}
    sampled = evaluate(run, samples=65536, diagonal_samples=65536)["values"]
    for name, key, terms in (("energy", "Energy", L), ("mx", "mx", L), ("zz", "czz", L - 1)):
        row[name] = np.trace(rho @ operators[key].to_dense()).real / terms
        row[f"{name}_sampled"] = sampled[key]["Mean"] / terms
        row[f"{name}_error"] = sampled[key]["Sigma"] / terms
    return row


if __name__ == "__main__":
    rows = [
        {"ensemble": ensemble, "beta": beta, "seed": seed}
        | {name: round(float(value), 10) + 0.0 for name, value in averages(run).items()}  # + 0.0 turns -0.0 into 0.0
        for seed in range(3)
        for ensemble, beta, run in states(seed)
    ]
    with open(HERE / "vmc.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
