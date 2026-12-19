# Thermal Fermi-Hubbard correlations from sampled Gaussian states

- **Target:** Spin correlations of the square-lattice Hubbard model at $U/t = 6.5$, temperatures $T/t \approx 0.27$–$0.55$ and hole dopings up to 15%, measured in a ${}^6$Li quantum gas microscope by Chalopin et al. (`arXiv:2412.17801`, Fig. 2a).
- **Method:** The thermal sampling of Cruz, Cirac & Wild (`arXiv:2611.19313`, Secs. IV and V), which that paper applies to spinless fermions, extended here to spinful fermions in `gaussianx.models.hubbard_beyond_mf`.
- **Status:** Work in progress. The library kernels are tested against dense Fock space, and the tables and figures of both suites are committed (`exact_tilted8.csv`, `hubbard_thermal.csv`, `fig_exact_tilted8.pdf`, `fig_chalopin_2024_fig2a.pdf`). The record under `docs/benchmarks/` and its independent audit are still to be written.

## Method

The canonical thermal state at fixed particle number is a mixture over product states $|\Psi\rangle$ with weights $p_\Psi \propto \langle\Psi|e^{-\beta H}|\Psi\rangle$. A site is empty, doubly occupied, or holds one fermion with spin along a unit vector $\mathbf{n}$, so that the sampled ensemble is SU(2) symmetric. Two approximations of $e^{-\beta H/2}|\Psi\rangle$ are implemented:

- **`tdvp`** (`igasampling_hubbard`): imaginary-time TDVP within generalized Hartree-Fock Slater determinants; one Gaussian state per sample.
- **`subspace`** (`subspace_sampling_hubbard`): $H$ projected on the span of $\Psi$, four points of its trajectory, and the evolved product states obtained by exchanging two neighboring sites of $\Psi$ ($K = 5 + n_\mathrm{bonds}$ determinants per sample).

Doping is set by the particle number, and the experimental dopings 7.5% and 15% are reached by linear interpolation between neighboring particle numbers. The plotted correlation is $C(\mathbf{d}) = 4\langle S^z_i S^z_{i+\mathbf{d}}\rangle = \tfrac{4}{3}\langle \mathbf{S}_i\cdot\mathbf{S}_{i+\mathbf{d}}\rangle$.

## Run

```sh
# Check against exact diagonalization on the 8-site tilted cluster
.venv/bin/python benchmarks/hubbard_thermal/run_hubbard_thermal.py --suite exact
# 4 x 4 (both methods) and 6 x 6 (tdvp) at the experimental temperatures
.venv/bin/python benchmarks/hubbard_thermal/run_hubbard_thermal.py --suite experiment
# Redraw the figures from the exported tables
.venv/bin/python benchmarks/hubbard_thermal/run_hubbard_thermal.py --suite plot
```

`--shard I N` runs the points of residue class `I` modulo `N` into the shared `runs/` directory; a final call without `--shard` exports the tables.

## Data

- [chalopin_2024_fig2a.csv](chalopin_2024_fig2a.csv): the experimental points and the determinant quantum Monte Carlo curves of `arXiv:2412.17801v2` Fig. 2a, read from the vector graphics of the arXiv source. Column `C` is the staggered correlation $(-1)^{|\mathbf{d}|^2} C(\mathbf{d})$ at squared distance `d2`. The experimental temperatures are those assigned in the paper by comparison with quantum Monte Carlo.

## Known limits

- The neighbor-exchange subspace is not size extensive, and its cost per sample grows as $n_\mathrm{bonds}^2$ transition elements. It has been run on 8 and 16 sites only.
- With one Gaussian per sample the nearest-neighbor correlation on 8 sites is 65–80% of the exact value at half filling.
