# Hubbard–Holstein NGSED & Kählerized TD-NGSED Benchmarks

Equilibrium non-Gaussian exact diagonalization (NGSED) and real-time Kählerized time-dependent NGSED (TD-NGSED) for the 2D Hubbard–Holstein model, compared with:

- **Y. Wang, I. Esterlis, T. Shi, J. I. Cirac & E. Demler**, *Zero-temperature phases of the two-dimensional Hubbard–Holstein model: A non-Gaussian exact diagonalization study*, [arXiv:1910.01792](https://arxiv.org/abs/1910.01792) (*Phys. Rev. Research* **2**, 043258, 2020).
- **Y. Wang, T. Shi & C.-C. Chen**, *Fluctuating nature of light-enhanced $d$-wave superconductivity: A time-dependent variational non-Gaussian exact diagonalization study*, [arXiv:2101.03495](https://arxiv.org/abs/2101.03495) (*Phys. Rev. X* **11**, 041028, 2021).

The results, the comparison with each published figure and the limits are in the [benchmark record](../../docs/benchmarks/electron_phonon/wang_2020_ngsed.yml), which is the single source for them.

## Commands

From the `gaussianx` root, with `gaussianx[quspin]` installed (CPU, x64):

~~~sh
PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python -B -m pytest test/variational/test_ngsed.py -v
PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/ngsed/reproduce_1910_01792_full.py            # all 16 figures of 1910.01792; --plot-only redraws from data_1910/
PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/ngsed/reproduce_2101_03495.py                 # Figs. 2-8 of 2101.03495; --only-plot redraws from data_2101/
PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/ngsed/reproduce_2101_03495.py --fig2-eq-line 3 # one line of fixed lambda of the Fig. 2 equilibrium data (0-10 map rows, 11 the cut)
PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/ngsed/reproduce_2101_03495.py --figs 2 --pump-lowest  # also pump both sets (and the Fig. 4 sweep) from the lowest state of Fig. 2(b)
PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/ngsed/fig1_validation_holstein.py
PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/ngsed/fig2_hh_phase_diagram.py
PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/ngsed/fig3_td_ngsed_pump.py
PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/ngsed/gap_steps.py tilted_8 4 --omega 5 --lam 4 --u 10  # energy and gap of one point at 40, 120 and 400 alternating steps
~~~

The `fig*` scripts accept `--lattice tilted_8|tilted_10|square_2x2|square_4x4` and `--only-plot`. [`clusters.py`](clusters.py) selects the clusters by name and passes the QuSpin matter backend (`gaussianx.ed.QuSpinEDBackend` in the sectors of momentum and spin flip) to the `gaussianx.models.ngsed` functions.

## Outputs

- `data_1910/` and the `fig*_1910_*.pdf` files: 1910.01792.
- `data_2101/` and the `fig*_2101_*.pdf` files: 2101.03495. `data_2101/fig2_eq_tilted_8.nc` holds the equilibrium map and the $\lambda = 4$ cut of Fig. 2, built from the per-line files in `data_2101/fig2_eq_rows/`. At each point it keeps the number of alternating matter/phonon steps and the convergence flag of every start (weak and strong polaron, CDW seed, warm starts from both neighbors in $u$) and the start with the lowest energy; the energies of every start are in the per-line files, and for the cut also in the merged file. The script now uses the default starts of the solver in place of the weak and the strong polaron, so its per-line files have one start less, and the merged file needs all lines computed anew.
- `data_2101/pump_lowest_tilted_8.nc`, `data_2101/fig4_freq_lowest_tilted_8.nc` and `pump_start_2101.pdf`: the pump runs from the lowest state of Fig. 2(b), drawn against those from the CDW-seeded branch.
- `fig1_holstein.csv`, `fig2_hh_phase_diagram.csv`, `fig3_td_ngsed_pump.csv` and their PDFs: the gallery scripts.

## Clusters

The published runs use the $4\times 4$ cluster, whose electronic dimension is $\binom{16}{8}^2 = 165{,}636{,}900$ at half filling and $\binom{16}{7}^2 = 130{,}873{,}600$ at 12.5 % doping. The scripts here use smaller clusters:

| Cluster | Supercell $(\mathbf{T}_1, \mathbf{T}_2)$ | Filling $(N_\uparrow, N_\downarrow)$ | Electronic dimension |
|:--|:--|:--|--:|
| 2-site dimer | 1D single bond | $(1, 1)$ | `4` |
| $2\times 2$ square | $(2,0), (0,2)$ | $(2, 2)$ | `36` |
| 8-site tilted ($2\sqrt{2}\times 2\sqrt{2}$) | $(2,2), (2,-2)$ | $(4, 4)$ half-filled; $(3, 3)$ doped | `4,900` / `3,136` |
| 10-site tilted ($\sqrt{10}\times\sqrt{10}$) | $(3,1), (-1,3)$ | $(5, 5)$ half-filled | `63,504` |

The 8-site cluster contains $\Gamma$, $(\pi,\pi)$, $(\pi,0)$, $(0,\pi)$ and the four nodal points. Under periodic boundary conditions its half-filled non-interacting shell at $\varepsilon = 0$ is six-fold degenerate. The anti-periodic twist $\mathbf{A} = (\frac{\pi}{2}, 0)$ lifts this degeneracy, and `fig2_hh_phase_diagram.py --bc pbc` shows the untwisted cut.
