# Bound States in Boson Impurity Models (`arXiv:1512.07238`)

Reproduction of the three numerical figures (Figs. 2, 3 and 4a; Figs. 1 and 4b are schematics) in:

> T. Shi, Y.-H. Wu, A. González-Tudela, and J. I. Cirac, *Bound states in boson impurity models*, Phys. Rev. X **6**, 021027 (2016), [arXiv:1512.07238](https://arxiv.org/abs/1512.07238).

A two-level impurity with detuning $\Delta$ exchanges excitations at rate $\Omega$ with site 0 of a tight-binding chain, $\varepsilon_k = 2J(1-\cos k)$. The number of excitations $N$ is conserved, and for every $N$ there is a bound state below the band. The paper describes it by two bath modes $A$, $B$ and three amplitudes,

$$|B_N\rangle = \alpha A^{\dagger N-1}|e\rangle + \left[\beta A^{\dagger N} + \gamma A^{\dagger N-1} B^\dagger\right]|g\rangle ,$$

and compares it with DMRG on 1000 bath sites.

## What is compared

- **Lines:** the ansatz on the infinite chain (`variational_bound_state`), as in the paper.
- **Markers:** exact results on finite open chains, in place of the paper's DMRG. For $N=2$, the T-matrix equation on 1001 sites. For $N=3$ at $\Delta = 0.2J$ and $\Omega \le 0.25J$, the three-excitation T-matrix determinant on 1001 to 2269 sites (energy only). Everywhere else, matrix-free Lanczos diagonalization of the $N$-excitation sector on a chain of half-width $10\,\xi_{\mathrm{g}}$ (`exact_fock_bound_state`), up to $1.06\times10^8$ states.

The markers are therefore not the paper's data, and they do not cover its full range. See [Limits](#limits).

## Running the reproduction

```sh
python benchmarks/boson_impurity_bound/reproduce_1512_07238.py variational
python benchmarks/boson_impurity_bound/reproduce_1512_07238.py exact --list
python benchmarks/boson_impurity_bound/reproduce_1512_07238.py exact --point all
python benchmarks/boson_impurity_bound/reproduce_1512_07238.py collect
python benchmarks/boson_impurity_bound/reproduce_1512_07238.py plot
```

`variational` writes `data/variational.csv` (8 parameter paths, 87 couplings each). `exact --list` numbers the marker points within `--max-dimension`, cheapest first. `exact --point k` computes one of them and stores it in its own file under `data/exact_points/`, so the points can run independently (one job-array task each); points already stored are skipped. `collect` merges the point files into `data/exact.csv`. `plot` reads only the two CSV files and writes the three PDFs here and the WebP copies under `docs/assets/benchmarks/shi_2016_boson_impurity/`.

## Results

The table lists the coupling range $\Omega/J$ covered by the markers. The paper's ranges are read off its figures.

| $N$ | $\Delta/J$ | Paper's markers | Exact markers here | Method | Largest chain / sector |
|---|---|---|---|---|---|
| 2 | 0 | $0.02$–$0.5$ | $0.02$–$1$ (27 of 27) | T-matrix | 1001 sites |
| 3 | 0 | $0.02$–$0.5$ | $0.02$–$1$ (27 of 27) | Lanczos | 611 sites, $4.9\times10^6$ states |
| 3 | 0.2 | $0.05$–$1$ | $0.05$–$1$ (24 of 27) | T-matrix for $\Omega \le 0.25$, Lanczos above | 2269 sites |
| 3 | −0.2 | $0.02$–$1$ | $0.06$–$1$ (23 of 27) | Lanczos | 1321 sites, $4.9\times10^7$ states |
| 4 | 0 | $0.02$–$0.5$ | $0.04$–$1$ (25 of 27) | Lanczos | 443 sites, $1.06\times10^8$ states |
| 4 | 0.2 | $0.05$–$1$ | $0.15$–$1$ (18 of 27) | Lanczos | 291 sites, $2.0\times10^7$ states |
| 4 | −0.2 | $0.02$–$1$ | $0.15$–$1$ (18 of 27) | Lanczos | 289 sites, $2.0\times10^7$ states |
| 5 | 0 | $0.02$–$0.5$ | $0.15$–$1$ (18 of 27) | Lanczos | 203 sites, $1.06\times10^8$ states |

Where both exist, the ansatz and the exact results compare as follows (all 180 marker points):

- **Energy:** the ansatz lies above the exact energy by 0.006% to 0.18% of the binding energy $\widetilde{E}_N$, except at $N=3$, $\Delta=0.2J$, $\Omega\le0.06J$, where the two agree to $2.4\times10^{-10}J$, which is of the order of the finite-chain correction to the exact value.
- **Localization lengths:** $\xi_{\mathrm{g}}$ of the ansatz is 2.1–2.2% shorter than exact for $N=2$, 1.4–1.6% for $N=3$, 1.1–1.2% for $N=4$ and 0.9–1.0% for $N=5$ at resonance. Off resonance the difference lies between −0.2% ($N=3$, $\Delta=-0.2J$, $\Omega=0.06J$, ansatz longer) and 2.2%. $\xi_{\mathrm{e}}$ agrees within 1.1%.
- **Fig. 4(a)** ($\Delta=0$, $\Omega=0.5J$): exact $(p_+, p_-, N-p_+-p_-)$ = (1.7360, 0.2634, 6.1e-4), (2.6878, 0.3111, 1.11e-3), (3.6767, 0.3218, 1.50e-3), (4.6745, 0.3237, 1.80e-3) for $N=2,3,4,5$. The ansatz has $p_++p_-=N$ by construction and gives $p_-$ = 0.2615, 0.3084, 0.3189, 0.3207.
- **Power laws** (ansatz, fitted between $\Omega=0.015J$ and $0.02J$): $\widetilde{E}_N\propto\Omega^{1.333}$ at $\Delta=0$, $\Omega^{4.000}$ at $\Delta=0.2J$, $\Omega^{2.005}$ ($N=3$) and $\Omega^{2.008}$ ($N=4$) at $\Delta=-0.2J$; $\xi_{\mathrm{g}},\xi_{\mathrm{e}}\propto\Omega^{-0.667}$ at $\Delta=0$ for $N=2$–$5$.

Lanczos residual norms $\|H\psi-E\psi\|$ are below $10^{-10}J$ at every marker. Chains have half-width $10\,\xi_{\mathrm{g}}$, at least 30 sites. Comparing $N=3$, $\Delta=0.2J$ energies on such chains with the T-matrix on 1001 sites gives finite-chain shifts of $2\times10^{-8}J$ to $8\times10^{-8}J$.

| Figure | Files |
|---|---|
| Fig. 2 | [repro_1512_fig2.pdf](repro_1512_fig2.pdf) |
| Fig. 3 | [repro_1512_fig3.pdf](repro_1512_fig3.pdf) |
| Fig. 4(a) | [repro_1512_fig4.pdf](repro_1512_fig4.pdf) |

## Compute

| Stage | Where | Cores requested / used | Wall time |
|---|---|---|---|
| `variational` (8 paths × 87 couplings) | laptop CPU | 1 process | 29 s |
| `exact`, $N=2$ and $N=3$ at $\Delta=0.2J$ | laptop CPU | 1 process | 3 s and 31 s |
| `exact`, sectors up to $5\times10^6$ states (6 cases) | cluster CPU node, one job per case | 4 / about 1.4 | 11 to 52 min per case, 2.4 h in total |
| `exact`, 18 sectors of $5\times10^6$ to $1.06\times10^8$ states | one V100 GPU (32 GB) per point, job array | 1 GPU | 31 s to 36 min per point, 2.1 GPU-hours in total |
| `plot` | laptop CPU | 1 process | 3 s |

The first version of the variational stage ran L-BFGS from 90 starting points per coupling and took 89 s ($N=2$) to 460 s ($N=3$) per resonant path on the same laptop, and 122 minutes for all eight paths on 4 cluster cores each. Screening a grid first (`minimizers.lbfgs_screened`) gives the same energies to $10^{-12}J$ in 0.5 s to 14 s per path.

The Lanczos product is bound by memory bandwidth. For $N=4$ on 185 sites ($3.5\times10^6$ states), one product with stored matrix elements took 280 ms on 8 CPU cores (about 1.6 busy) and 7.3 ms on a V100; the ground state took 310 s and 10.5 s. The matrix-free product (`fock.boson_sector_matvec`) takes 5.0 ms and 7.6 s on the V100 and holds about $5N$ bytes per state in place of about $70N$, which is what lets $10^8$ states fit in 32 GB. Sectors of $2.3\times10^8$ and $2.5\times10^8$ states ran out of GPU memory. `jax.experimental.sparse.linalg.lobpcg_standard` returned NaN on the $3.5\times10^6$-state sector, on CPU and GPU, and is not used.

## Limits

- **The markers are not DMRG.** They are exact results on shorter chains and are missing where the table shows a shorter range: 26 of the paper's marker couplings at $N=4$ and $N=5$ and 4 at $N=3$, $\Delta=-0.2J$. The missing markers all lie at weak coupling, where the bound state is wide and the chain needed to hold it makes the $N$-excitation sector larger than the $1.5\times10^8$ states allowed here (`--max-dimension`; the largest sector that fitted on a 32 GB GPU has $1.06\times10^8$). The time per point grows faster than the sector, because the gap to the next state closes as $\Omega \to 0$ and Lanczos needs more iterations: at $N=3$, $\Delta=-0.2J$ the time rose from 2.6 min at $9.5\times10^6$ states to 36 min at $4.9\times10^7$. The paper reaches these points with DMRG, which this benchmark does not use. For $N=3$ at $\Delta=0.2J$ and $\Omega < 0.05J$, the binding energy is below the plotted range ($10^{-4}J$) and $10\,\xi_{\mathrm{g}}$ exceeds 1200 sites.
- **Fig. 3 markers stop at $\Omega = 0.5J$,** the range of the paper's figure; the stored data continue to $\Omega = J$.
- **Table I, PG column.** The printed energy is $\Delta-\Omega^2/\sqrt{4|\Delta|(|\Delta|+4J)}$. The single-excitation shift from the chain resolvent is $\Omega^2/\sqrt{|\Delta|(|\Delta|+4J)}$, twice as large. At $\Delta=-0.2J$, $\Omega=0.02J$ this is $4.364\times10^{-4}J$; the ansatz gives $\widetilde{E}_3=4.379\times10^{-4}J$ and second-order perturbation theory $4.379\times10^{-4}J$; the printed expression gives $2.182\times10^{-4}J$.
- **Three-excitation T-matrix.** The determinant condition of Appendix B also vanishes at sums of three single-particle levels that are not eigenvalues. `exact_three_excitation_energy` therefore searches only below the lowest such level and returns NaN otherwise. It applies at $\Delta=0.2J$ for $\Omega\le0.25J$ on these chains and not at $\Delta\le0$, where the script does not call it.
- **Not covered:** the existence threshold in three dimensions and the preparation and detection proposals.

## Library modules

- `gaussianx.models.boson_impurity_bound`: the model, the single-excitation bound state from the bath resolvent, the ansatz and its minimization, the $N=2$ and $N=3$ T-matrix equations, Fock-space diagonalization, and the perturbative (Fröhlich) and Jaynes–Cummings limits. Finite baths of any geometry enter through their hopping matrix.
- `gaussianx.fock.boson_sector_matvec`: matrix-free number-conserving boson bilinears in one sector of fixed boson number, with an occupation cap per mode.
- `gaussianx.minimizers.lbfgs_screened`: grid screening followed by L-BFGS from the lowest few grid points.

Tests: `test/variational/test_boson_impurity_bound.py`.
