# Bosonic states as sums of Gaussians

Cat states, number states and the grid states of quantum error correction are not Gaussian, but sums of Gaussians describe them. The scripts in this folder use sums of Gaussian Wigner functions (`gaussianx.vqs.WignerGaussianSum`), also for mixed states, and superpositions of pure Gaussian states (`gaussianx.vqs.GaussianSum`).

| Script | Content | Data |
|---|---|---|
| [reproduce_2103_05530.py](reproduce_2103_05530.py), [figures_2103.py](figures_2103.py) | Bosonic qubits in optical circuits, [`arXiv:2103.05530`](https://arxiv.org/abs/2103.05530): Figs. 5 and 7–17, Table I | [data_2103/](data_2103/), `fig*_2103_*.pdf` |
| [reproduce_2507_14076.py](reproduce_2507_14076.py) | Light in driven, lossy cavities, [`arXiv:2507.14076`](https://arxiv.org/abs/2507.14076): Figs. 2–4 and 6–8 | [data_2507/](data_2507/), `fig_2507_*.pdf` |
| [run_boson_tdvp.py](run_boson_tdvp.py) | Time evolution of superpositions, compared with exact results | [summary.csv](summary.csv), [kerr_trajectories.csv](kerr_trajectories.csv), [bose_hubbard_trajectories.csv](bose_hubbard_trajectories.csv), [fig1_boson_multi_gaussian_tdvp.pdf](fig1_boson_multi_gaussian_tdvp.pdf) |

The benchmark pages [Bosonic qubits in phase space](../../docs/benchmarks/lcgs/bourassa_2021_bosonic.yml) and [Light in driven, lossy cavities](../../docs/benchmarks/lcgs/tosca_2025_vmg.yml) compare the results with the papers.

## Bosonic qubits in optical circuits

J. E. Bourassa et al., *Fast Simulation of Bosonic Qubits via Gaussian Functions in Phase Space*, PRX Quantum 2, 040315 (2021). The script needs `gaussianx[benchmarks]` and QuTiP.

```sh
.venv/bin/python benchmarks/lcgs_boson/reproduce_2103_05530.py                   # less than a minute
.venv/bin/python benchmarks/lcgs_boson/reproduce_2103_05530.py --stage collect   # writes data_2103/ and the figures
```

`--cluster` takes 1,500 instead of 500 samples for Figs. 14, 16 and 17 and a finer grid for Fig. 14; `--stage collect` needs the same option to find these runs. `--stage plot` only draws the figures from the stored data.

The files in `data_2103/` come from an earlier version of the script. The present one gives the same results: whatever is not sampled agrees within $5\times 10^{-5}$. The samples in Figs. 10, 14, 16 and 17 are drawn in another way and agree within their statistical errors.

## Light in driven, lossy cavities

J. Tosca, F. Carnazza, L. Giacomelli and C. Ciuti, *Variational Multi-Gaussian Phase-Space Dynamics via Automatic Differentiation* (2025). The figures are drawn from the stored data with

```sh
.venv/bin/python benchmarks/lcgs_boson/reproduce_2507_14076.py --stage plot
```

The stages `ring-exact`, `ring-vmg` and `lattice` compute the ring of three cavities and the square lattices. `--shard 0 --shards 40` takes part 0 of 40 of a stage, for a job array.

## Time evolution of superpositions

`run_boson_tdvp.py` evolves superpositions of $M$ coherent or squeezed states with `driver.RealTime` and compares them with the exact evolution in Fock space. The integrator is the Gauss–Legendre method of fourth order. The regularization of the equations of motion ($10^{-6}$) keeps the energy conserved.

```sh
.venv/bin/python benchmarks/lcgs_boson/run_boson_tdvp.py --workers 4      # about two minutes
.venv/bin/python benchmarks/lcgs_boson/run_boson_tdvp.py --stage collect  # writes the tables and the figure
```

The exact evolution starts from a coherent state. The $M$ states of the superposition start on a circle around it (one circle per site), with the amplitudes that give the largest overlap. The radii were set by hand for every $M$ and not scanned. The fidelity is $|\langle\Psi_\mathrm{exact}|\Psi\rangle|^2$.

### Collapse and revival of a Kerr oscillator

$$
H = \omega\thinspace n + \frac{U}{2}\thinspace n (n - 1), \qquad \omega = 1, \quad U = 0.5, \quad \alpha = 1.2.
$$

The interaction spreads the phase of the coherent state, so $\langle x \rangle$ collapses. At half the revival time $T_\mathrm{rev} = 2\pi/U$ the state is a cat state, and at $T_\mathrm{rev}$ the coherent state returns. A single Gaussian state misses all of this and keeps oscillating. The evolution takes steps of $0.0008$ up to $0.9986\thinspace T_\mathrm{rev}$, and the exact reference has at most 29 photons.

| $M$ | Fidelity at the start | Lowest fidelity | Fidelity at the end | Largest change of the energy |
|---:|---:|---:|---:|---:|
| 1 | 1 | 0.0040 | 0.0040 | $3\times 10^{-14}$ |
| 4 | 0.99984 | 0.9766 | 0.9766 | $2\times 10^{-9}$ |
| 6 | 0.9999997 | 0.9995 | 0.9998 | $7\times 10^{-10}$ |
| 8 | 0.9999999 | 0.9992 | 0.9993 | $2\times 10^{-10}$ |

### Tunneling between two sites

$$
H = -J\thinspace (b_0^\dagger b_1 + b_1^\dagger b_0) + \frac{U}{2} \sum_i n_i (n_i - 1), \qquad J = 1, \quad U = 0.8.
$$

At the start site 0 is in the coherent state with $\alpha = 1.2$ and site 1 is empty. The bosons tunnel back and forth, and the interaction damps the oscillation. The evolution takes steps of $0.005$, and the exact reference has at most 11 bosons per site.

| $M$ | States | Fidelity at the start | Lowest fidelity up to $Jt = 10$ | Largest error of $\langle n_0 - n_1 \rangle$ | Largest change of the energy |
|---:|---|---:|---:|---:|---:|
| 1 | coherent | 1 | 0.064 | 1.48 | $5\times 10^{-12}$ |
| 4 | coherent | 0.9915 | 0.584 | 0.66 | $2\times 10^{-8}$ |
| 4 | squeezed | 0.9915 | 0.907 | 0.14 | $7\times 10^{-8}$ |
| 8 | coherent | 0.9999 | 0.937 | 0.12 | $4\times 10^{-7}$ |

With $M = 4$, squeezed states come close to twice as many coherent states, although they start with the lower fidelity.
