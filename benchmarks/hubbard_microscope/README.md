# Spin correlations in four Fermi–Hubbard experiments

[Cruz, Cirac and Wild](https://arxiv.org/abs/2611.19313v1) tested a thermal sum of Slater determinants on the spinless $t$–$V$ model. We use GaussianX to apply this construction to the spinful Hubbard model and compare short-range spin correlations with two experiments. A third comparison tests the effect of virtual hopping on the spin observable in an equilibrium spin model. The fourth computes the spins around dopants on a lattice with diagonal hopping, from a signed sum of Gaussian operators.

| Result | Experiment | Finding |
|---|---|---|
| [Gaussian correlation inequalities](bounds.md) | Bloch and Greiner | With spin isotropy and the specified spatial weights, 21 of 119 Bloch profiles, the half-filled Greiner measurement and five settings of the Bloch experiment with diagonal hopping remain below the Gaussian lower bounds at the upper error bars. |
| [Total spin projection with exchange](short_range/README.md) | [Bloch, square lattice](square/README.md) | On twelve sites, the mean absolute deviation from 238 measurements falls from 0.08138 for the real-time basis to 0.01658. Exact diagonalization gives 0.01806. |
| [Slater determinants on a frustrated lattice](frustration/README.md) | Greiner, half filling | Both estimators reproduce the change of sign on the hopping diagonal between $t'/t=0.57$ and $0.75$. Only one of the four estimates at these two couplings lies inside its measured interval. |
| [Virtual charge fluctuations](cooling/README.md) | Greiner, cooling | On the same thermal spin samples the second-order correction to the spin product raises the interval count from 2 to 26 of 36 distances. |
| [Signed sum of Gaussian operators](kinetic_magnetism/README.md) | Bloch, diagonal hopping | At the temperature of the experiment the signed sum reproduces the main trends of eight correlation functions. Spins across a hole and between two diagonal holes are more antiparallel in the experiment, and the diagonal correlation at large doping is lower. An approximation with positive weights gives half of the nearest-neighbour correlation at half filling. |

The first result concerns convex mixtures of Gaussian states. The spin projection in the second row combines amplitudes coherently and can evade these inequalities. In the fourth row a separate equilibrium spin calculation supplies the state. GaussianX transforms the observable. This calculation omits the cooling ramp. The signed sum in the last row is determinant quantum Monte Carlo. Its Gaussian operators are not density matrices, so the inequalities do not apply to it.

In the first three experiments the measurements come from the authors’ tables. For the fourth, whose data are not yet released, they were read from the vector graphics of the paper. The figures retain the published signs and axes. The tables identify which quantities entered thermometry. An interval count describes the individual measurements, which can share samples and calibration errors.

## Reproduction

The checkout contains the extracted measurements, numerical summaries and published panels. After installation, the comparisons and all theory panels can be rebuilt offline. The original source tables and papers are needed only to repeat the extraction or check the published illustrations.

From the repository root, create a Python 3.14 environment. QuSpin is needed to recompute the finite-cell reference, and `openpyxl` is needed only to import the cooling workbook.

```sh
uv venv --python 3.14
source .venv/bin/activate
uv pip install -e '.[benchmarks,quspin]' openpyxl
cd benchmarks/hubbard_microscope
python short_range/compare.py
python square/figure.py --check
python frustration/compare.py
python cooling/compare.py --check
python kinetic_magnetism/compare.py
python bounds.py --check
```

These commands verify the density fits, all pointwise comparisons and the two inequalities. To render all theory panels as PDF and WebP files, install Poppler and run the following in the same directory.

```sh
python square/figure.py --pdf figures --assets figures
python frustration/plot.py --output figures --assets figures
python cooling/figure.py --pdf figures --assets figures
python kinetic_magnetism/figure.py --pdf figures --assets figures
```

The theory panels were rendered with Matplotlib 3.11.2, Poppler 26.12.0 and Pillow 13.0.0. The installed fonts and rendering libraries can affect the output pixels. Numerical checks use the tables.

To check all four solvers directly from the Hamiltonian, run

```sh
OMP_NUM_THREADS=1 python short_range/sectors.py
```

This repeats all four calculations for two particles at each of the 119 temperatures. The [full twelve-site calculation](short_range/README.md#check-the-solvers), [Slater sampling](frustration/README.md#reproduction) and [equilibrium spin calculation](cooling/README.md) take substantially longer. The corresponding scripts specify the configurations and convergence checks. The experiment directories give the original URLs, checksums, conventions, and figure commands. Rebuilding the WebP panels from PDF requires Poppler. The original paper illustrations belong to their respective authors.

## Computation

These are the measured allocations for the selected calculations from 19 to 23 December 2026. Each row gives the sum of elapsed seconds across allocations and the sum weighted by the number of allocated CPU cores. Some allocations ran concurrently or also evaluated other temperatures and observables. The sums include compilation and input where these took place inside the allocation. All rows used double precision on CPUs.

| Calculation | Allocations | Cores each | Elapsed seconds | Core hours |
|---|---:|---:|---:|---:|
| Bloch, one determinant | 25 | 1 | 2,476 | 0.69 |
| Bloch, real-time basis | 108 | 1 | 35,225 | 9.78 |
| Bloch, total spin and exchange | 74 | 1 | 36,733 | 10.20 |
| Bloch, exact reference | 133 | 4–24 | 115,578 | 549.55 |
| Frustration, both estimators | 15 | 4 | 30,332 | 33.70 |
| Cooling, both spin products and volume checks | 71 | 1 | 15,574 | 4.33 |
| Diagonal hopping, signed sum | 315 | 24–72 | 473,322 | 5,111.4 |
| Diagonal hopping, unsigned mixture | 212 | 24–48 | 95,669 | 638.3 |
| Diagonal hopping, exact check | 10 | 72 | 1,582 | 31.6 |

The cooling row includes pilots, collection and 1,036 core seconds in nine unsuccessful allocations. The unsigned row for diagonal hopping includes 36.9 core hours in 85 unsuccessful allocations and two earlier sets of runs, one at preliminary temperatures and one with the spin axis fixed along $z$. The runs used here took 199 core hours. Another 97 core hours of pilots, timings and tests for this experiment are left out. The remaining allocations completed. The retained accounting gives elapsed times and allocated cores, without individual start times, CPU utilization or peak memory. Rebuilding the figures and the short checks above is excluded.
