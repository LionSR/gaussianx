# Variational Multi-Gaussian Quantum Trajectories (`arXiv:2609.30225`)

Reproduction of the three numerical figures (Figs. 2, 3 and A1; Fig. 1 is a schematic) in:

> Z. Li and J. Tosca, *Variational Multi-Gaussian Quantum Trajectories*, [arXiv:2609.30225](https://arxiv.org/abs/2609.30225) (2026).

Settings, results and differences from the paper are on the [docs page](https://sirui-lu.com/gaussianx/benchmarks/lcgs/li_2026_vmg_trajectories/), generated from `docs/benchmarks/lcgs/li_2026_vmg_trajectories.yml` and the data in `data_2609/`.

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
python benchmarks/vmg_trajectories/reproduce_2609_30225.py --cluster --force --stage figA1_2d_6x6_nc1 fig3cd_2d_6x6
```

The lattice stages run best on a GPU, where `--workers 1` (the default) makes each stage one vmapped program over all its trajectories. On CPUs `--workers` shares a stage among single-threaded processes.

## Reusable library module

`gaussianx.models.vmg_trajectories` (pure JAX):

- `MultiGaussianWavefunction`: superposition of $N_c$ Gaussian wave packets with width matrices of full rank or of rank $K$.
- `DrivenBoseHubbardSpec`: dimer, periodic chain and periodic square lattice with one-body loss.
- `evolve_trajectory`, `evolve_parameter_batch`: Stratonovich Euler–Heun integration of the projected stochastic Schrödinger equation under heterodyne detection, vmapped over noise keys, drive and interaction.
- `twa_dimer_steady`, `mean_field_dimer_curve`: truncated-Wigner and mean-field references for the dimer. The truncated-Wigner reference accepts a traced drive, so a drive sweep is one vmapped call.
- `exact_fock_dimer_sse`: the stochastic equation of the dimer in Fock space, integrated with the noise of a variational trajectory.

The script takes the steady state of the Lindblad equation from `qutip.steadystate`.
