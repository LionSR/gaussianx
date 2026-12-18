# Variational Multi-Gaussian Quantum Trajectories (`arXiv:2609.30225`)

Reproduction of the three numerical figures (Figs. 2, 3 and A1; Fig. 1 is a schematic) in:

> Z. Li and J. Tosca, *Variational Multi-Gaussian Quantum Trajectories*, [arXiv:2609.30225](https://arxiv.org/abs/2609.30225) (2026).

The paper gives no trajectory counts, averaging windows or lattice time steps, so those are choices of this reproduction. The [docs page](https://sirui-lu.com/gaussianx/benchmarks/lcgs/li_2026_vmg_trajectories/) lists them next to the published and reproduced figures. Every trajectory-averaged number carries a standard error over trajectories.

## Running the reproduction

Re-render the PDFs and WebP docs assets from the cached data and rewrite `data_2609/summary.csv` (a few seconds):

```sh
python benchmarks/vmg_trajectories/reproduce_2609_30225.py --plot-only
```

Compute everything with the reduced workstation settings (coarser time steps, 2–8 trajectories per lattice point):

```sh
OMP_NUM_THREADS=2 python benchmarks/vmg_trajectories/reproduce_2609_30225.py --force
```

The committed data use `--cluster`. Each cached stage is an independent batch job, and the trajectory keys do not depend on `--workers`:

```sh
python benchmarks/vmg_trajectories/reproduce_2609_30225.py --list-stages
python benchmarks/vmg_trajectories/reproduce_2609_30225.py --cluster --force --stage fig3cd_2d_4x4 --workers 24
```

On CPU a vmapped batch of trajectories runs on one core, so `--workers` shares the batch among single-threaded processes. With `--workers 1` the whole batch is one vmapped program.

## Reusable library module

`gaussianx.models.vmg_trajectories` (pure JAX):

- `MultiGaussianWavefunction`: superposition of $N_c$ Gaussian wave packets with full or rank-$K$ width matrices.
- `DrivenBoseHubbardSpec`: dimer, periodic chain and periodic square lattice with one-body loss.
- `evolve_trajectory`, `evolve_ensemble`, `evolve_parameter_batch`: Stratonovich Euler–Heun integration of the projected stochastic Schrödinger equation under heterodyne detection, vmapped over noise keys, drive and interaction.
- `exact_fock_dimer_sse`, `exact_fock_dimer_lindblad_steady`, `twa_dimer_steady`, `mean_field_dimer_curve`: exact, truncated-Wigner and mean-field references for the dimer. The exact trajectory and truncated-Wigner references accept a traced drive, so a drive sweep is one vmapped call.

## Results

| Figure | Settings here | Result |
|---|---|---|
| 2(a)–(b) | One trajectory, $\gamma\,\delta t = 10^{-4}$, noise shared with the exact Fock-space reference | Median relative error of $\langle \hat{n}_\pi \rangle$ for $\gamma t \ge 0.5$: $0.44$, $2.2 \times 10^{-2}$, $6.5 \times 10^{-3}$, $4.7 \times 10^{-4}$ for $N_c = 1, 2, 4, 6$ |
| 2(c)–(d) | $N_c = 6$, 24 trajectories per drive; exact: 1024 trajectories, 16 Fock levels per site | Largest difference from exact $0.014$ in $\overline{\langle \hat{n}_\pi \rangle}$ and $0.0026$ in $\overline{S_2}$ over 16 drives, within sampling error. Exact trajectories match the Lindblad steady state to $2 \times 10^{-3}$ |
| 2(e)–(f) | 16 trajectories per point; $N_c = 4$ up to $\mathcal{N} = 64$, $N_c = 2$ above (paper: $N_c = 4$) | $\mathcal{N} = 1024$ peaks at $0.229$ against the mean-field $0.234$; entropy within $0.003$ of the Bogoliubov curve |
| 3(a)–(b) | $N_c = 2$, $K = 2$, one trajectory each | Checkerboard order on $6 \times 6$ (sublattice means $1.22$ and $0.58$ for $\gamma t \ge 30$), none on the ring of 36 sites ($0.82$ and $0.98$) |
| 3(c)–(d) | $N_c = 2$, $K = 2$ (paper: up to $N_c = 4$), 16–24 trajectories per drive, $\gamma t \in [20, 60]$ | Peak $\overline{\langle \hat{n}_\pi \rangle}/N$: $0.284 \pm 0.009$ (4 sites), $0.212 \pm 0.010$ (8), $0.141 \pm 0.013$ (16), $0.075 \pm 0.015$ (32), $0.268 \pm 0.011$ ($2 \times 2$), $0.195 \pm 0.012$ ($4 \times 4$), $0.216 \pm 0.008$ ($6 \times 6$). Published, read from the plot: $0.28$, $0.20$, $0.11$, $0.08$, $0.28$, $0.19$, $0.19$ |
| A1 | $N_c = 1$–$4$, $K = 2$, 32 trajectories, $F = 3.8\gamma$ | $6 \times 6$: $0.219 \pm 0.006$, $0.212 \pm 0.009$, $0.200 \pm 0.008$, $0.155 \pm 0.014$ (published $0.21$, $0.185$, $0.184$, $0.185$). $32 \times 1$: $0.105 \pm 0.013$, $0.072 \pm 0.012$, $0.050 \pm 0.007$, $0.053 \pm 0.010$ (published $0.094$, $0.079$, $0.077$, $0.079$) |

`data_2609/summary.csv` holds these numbers with their standard errors, and `data_2609/timings.json` the wall time of each stage.

## Differences from the paper

- **Fig. A1 is not reproduced beyond $N_c = 2$.** The published values are flat from $N_c = 2$ to $4$. Here the $6 \times 6$ value falls to $0.155 \pm 0.014$ at $N_c = 4$ and the ring falls to about $0.05$ at $N_c = 3, 4$, two to four standard errors below the paper. The ensemble mean is still rising at $\gamma t = 20$ where the averaging window starts, single trajectories on the ring spread from $0.003$ to $0.24$, and the update limits and the metric shift of the integrator were not varied at these sizes. The cause is open.
- **Fig. 3(c)–(d) uses $N_c = 2$.** The paper uses up to $N_c = 4$ without saying which curve uses which. Given the item above, the agreement of the peak heights is not evidence of convergence in $N_c$.
- **Sampling.** 16–32 trajectories per lattice point leave standard errors of 3–20% at the peaks.
- **Fig. 2(e)–(f)** uses $N_c = 2$ for $\mathcal{N} \ge 128$.
- **Single trajectories** (Figs. 2(a) and 3(a)–(b)) use other noise realizations than the paper.
- **Time step.** On the ring of 16 sites at $F = 3.8\gamma$ the result is $0.121 \pm 0.009$, $0.126 \pm 0.010$ and $0.106 \pm 0.010$ for $\gamma\,\delta t = 10^{-2}$, $5 \times 10^{-3}$ and $2.5 \times 10^{-3}$: no trend within the sampling error.

## Compute

CPU cluster, float64, one batch job per stage (`--cluster --stage NAME --workers CORES`). The committed data took about 440 core-hours. The $6 \times 6$ sweep of Fig. 3(d) alone took 203 (48 cores for 4.2 h): one Euler–Heun step of one $6 \times 6$ trajectory with $N_c = 2$ costs about 60 ms on an otherwise idle core and about 210 ms when all 48 cores of a node run it at once. `data_2609/timings.json` lists the wall time of each stage.
