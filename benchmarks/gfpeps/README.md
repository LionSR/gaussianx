# Gaussian fermionic PEPS and chiral states

These benchmarks compare 13 numerical figures from three papers. Each comparison uses the figure number in the paper. The [guide](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/) links the original figures to their calculations. The three overview PDFs are optional downloads.

1. C. V. Kraus, N. Schuch, F. Verstraete, and J. I. Cirac, _Fermionic Projected Entangled Pair States_, Phys. Rev. A **81**, 052338 (2010), [arXiv:0904.4667](https://arxiv.org/abs/0904.4667).
2. T. B. Wahl, H.-H. Tu, N. Schuch, and J. I. Cirac, _Projected Entangled-Pair States Can Describe Chiral Topological States_, Phys. Rev. Lett. **111**, 236805 (2013), [arXiv:1308.0316](https://arxiv.org/abs/1308.0316).
3. T. B. Wahl, S. T. Haßler, H.-H. Tu, J. I. Cirac, and N. Schuch, _Symmetries and boundary theories for chiral Projected Entangled Pair States_, Phys. Rev. B **90**, 115133 (2014), [arXiv:1405.0447](https://arxiv.org/abs/1405.0447).

The seven schematic figures are outside the numerical comparisons. In [Wahl et al. (2013), Fig. 2](https://arxiv.org/pdf/1308.0316v3#page=3), the correlation curves remain open. In Wahl et al. (2014), Figs. 2, 5, 9 and 10 use smaller systems. See the [reproduction protocol](../../docs/benchmarks/protocol.md) and [queue](../TODO.md).

## Running the comparisons

Run from the repository root with the `benchmarks` extra installed. The CLI caches runs in `benchmarks/gfpeps/runs/`. Use `--force` to recompute the selected suite.

```sh
python benchmarks/gfpeps/reproduce_gfpeps.py --suite all       # compute all suites + render figures
python benchmarks/gfpeps/reproduce_gfpeps.py --suite kraus     # arXiv:0904.4667 suite only
python benchmarks/gfpeps/reproduce_gfpeps.py --suite wahl1308  # arXiv:1308.0316 suite only
python benchmarks/gfpeps/reproduce_gfpeps.py --suite wahl1405  # arXiv:1405.0447 suite only
python benchmarks/gfpeps/reproduce_gfpeps.py --suite guide     # redraw 18 guide plots from saved data
python benchmarks/gfpeps/reproduce_gfpeps.py --suite plot      # redraw the guide and overview PDFs
```

With PyMuPDF installed, the following check uses a local copy of the [v3 PDF](https://arxiv.org/pdf/1308.0316v3). It compares both the correlation markers and the inset against the published formulas. The guide builds offline without this PDF.

```sh
python benchmarks/gfpeps/check_wahl_fig2.py /path/to/1308.0316v3.pdf
```

## Computational resources

The [recorded run](timings.json) used JAX on an Apple Silicon CPU with 10 logical cores in double precision. The times include the calculations with `--force` and a warm compilation cache.

| Suite                    |    Time | Calculation                                                                                                                                                                                         |
| ------------------------ | ------: | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `kraus` (`0904.4667`)    | 13.81 s | $2\times 2$ Fock check (`12` modes, $2^{12}$ dim); $4097\times 4097$ critical FFT; $10\times 10$ variational $p+ip$ ($\chi = 1, 2, 3$)                                                              |
| `wahl1308` (`1308.0316`) | 91.31 s | $500\times 500$ analytical $C_4$ correlations; $10\times 10$ QWZ two-stage L-BFGS fits ($\chi = 2, 4, 6, 8$); 18 thermal & 13 $e_S$ variational solves ($\chi = 2$)                                 |
| `wahl1405` (`1405.0447`) | 36.41 s | $21\times 21$ $(\mu_0,\nu_0)$ phase grid; $N_v \le 500$ entropy & $N_v = 4096$ boundary hopping; $40$ disorder realizations per $N_v \in \{10, 20, 30, 40, 50, 60\}$ via matrix-free 2D-FFT Lanczos |
| `plot`                   |  6.04 s | 18 WebP plots and 3 vector PDFs                                                                                                                                                                     |

## Kraus, Schuch, Verstraete & Cirac (2010)

[Overview PDF](fig1_kraus_0904_gfpeps.pdf) · [Fig. 3 in the paper](https://arxiv.org/html/0904.4667v2#S5.F3)

- **Critical algebraic correlations (`kraus_0904_correlations.csv`, Fig. 3):** On a $4097\times 4097$ periodic grid, the $\chi = 1$ critical GfPEPS reproduces exact $p_{n_1,n_2} \sim 1/r^2$ and $q_{n_1,n_2} \sim 1/r^2$ ($1/r^3$ along $n_2 = 1$) decay against the closed-form asymptotic formulas of Sec. V / Appendix B (`exact / asymptotic = 1.0002` at $n_1 = 64, n_2 = 1$). Note that for the cubic tail $q_{n_1, 1} \sim n_1^{-3}$ at $n_1 \ge 255$, periodic wrap-around on $4097^2$ contributes at the $10^{-8}$ level.
- **Appendix B sign check (S5 · C5).** With the printed $B_{2,8}=-1/2$ in [arXiv:0904.4667v2](https://arxiv.org/pdf/0904.4667v2#page=5), the largest entrywise purity defect is $0.5$. Setting $B_{2,8}=+1/2$ restores purity exactly. At $(k_x,k_y)=(0.37,0.81)$, the maximum absolute difference from Eq. (9) falls from $0.632$ to $7.8\times10^{-16}$ in double precision. On a half-step shifted $64\times64$ grid, the maximum falls from $104$ to $1.8\times10^{-10}$. The [comparison script](../methods/check_reproduction.py) also checks $|q_{255,1}|$ on grids of side 4097, 8193 and 16385, reaching 15%, 79% and 95% of the cubic asymptote.

### Additional checks

- **Exact finite-lattice Fock cross-check (`kraus_0904_fock_check.csv`):** Explicit Hilbert-space bond projection in `gaussianx.fock.FermionFock(12)` on $2\times 2$ periodic and anti-periodic lattices matches both momentum-space FFT and dense real-space Schur-complement covariances to **`4.97e-16`** across four distinct pure GfPEPS models (`kraus_critical_chi1`, `kraus_gapped_m0.5`, `wahl_chiral_sc`, `wahl_trivial_c0`).
- **Gapped crossover and variational optimization (`kraus_0904_{gapped_decay,var_chi}.csv`):** Smooth symmetry-vector deformation $m \in \{0.2, 0.5, 1.0\}$ opens an exact bulk gap $\min q(\mathbf{k}) = m^2/(1+m^2)$ and converts $1/r^2$ correlations to exponential decay ($1.13\times 10^{-17}$ at $r = 39$ for $m = 1$). Minimizing the $10\times 10$ chiral $p+ip$ superconductor energy with L-BFGS reduces relative energy error monotonically from `1.53e-1` ($\chi = 1, C = 0$) to `5.58e-3` ($\chi = 2, C = -1$) and `1.20e-3` ($\chi = 3, C = -1$) while maintaining purity error `< 6.7e-16`.

## Wahl, Tu, Schuch & Cirac (2013)

[Overview PDF](fig2_wahl_1308_chiral.pdf) · [Fig. 2](https://arxiv.org/html/1308.0316v3#S0.F2) · [Fig. 3](https://arxiv.org/html/1308.0316v3#S0.F3)

### Fig. 2 · Correlations and the parent dispersion

At $\lambda=1/\sqrt{2}$ the [calculated state](wahl_1308_analytical_decay.csv) has $C=-1$ and the two axial trace norms on the $500\times500$ lattice agree to $2.22\times10^{-16}$.

- **Main panel · Open.** The log-log slopes over steps 5 to 60 are $-2.985$ along an axis and $-3.012$ along the diagonal. The printed markers give about $-1.60$ and $-2.65$. The [image check](check_wahl_fig2.py) excludes diagonal steps 12 through 16 where the inset overlaps the plot. A factor of $500^2$ leaves axial discrepancies of $15\times$ at step 10 and $402\times$ at step 100.
- **Inset · Inferred.** The [v1 formula](https://arxiv.org/pdf/1308.0316v1#page=3) follows the upper edge of the inset more closely than the [v3 determinant](https://arxiv.org/pdf/1308.0316v3#page=2). The median vertical discrepancies over 2,140 columns of the embedded raster are 5 and 116 pixels with the projection fixed by the axes. Both gaps vanish at $(\pi,\pi)$. The guide shows both versions. The overview PDF uses the v3 band separation $2q=8\tilde q^2$.

### Fig. 3 · Variational fits

- **Fig. 3(a) · Bond dimension.** On a $10\times10$ QWZ lattice with $e_S=1$ and $T=0$, the [two-stage L-BFGS fits](wahl_1308_chi_convergence.csv) give complex trace errors $0.8214, 0.08031, 0.01303, 0.002521$ for $\chi=2,4,6,8$. The complex norm is half the Majorana norm. The entropy per site falls from $0.597$ to $0.00469$. The column `hall_cond` stores $-\sigma_{xy}/(2\pi)$. Its distance from $C=-1$ is $|1-\sigma_{xy}/(2\pi)|$, which falls from $0.1659$ to $0.000677$.
- **Fig. 3(b–c) · Temperature.** The [thermal scan](wahl_1308_thermal.csv) at $\chi=2$ follows the exact Hall response over $S_{\mathrm{ex}}/N^2 \in [0,2\ln 2]$. The relative free-energy error peaks at $0.0439$ near $S_{\mathrm{ex}}/N^2=0.30$ and falls to $1.12\times10^{-10}$ at high temperature.
- **Fig. 3(d) · Topological transition.** The [zero-temperature scan](wahl_1308_es_scan.csv) brackets the expected transition at $e_S=0$ between $-0.04$ ($C=0$) and $+0.04$ ($C=-1$). The relative energy errors range from $0.0272$ to $0.0567$ for $C=0$ and $0.0218$ to $0.0417$ for $C=-1$.

## Wahl, Haßler, Tu, Cirac & Schuch (2014)

[Overview PDF](fig3_wahl_1405_boundary.pdf) · [All comparisons](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#wahl-2014)

### [Fig. 2](https://arxiv.org/html/1405.0447v2#S2.F2) · Bulk correlations

The [bulk data](wahl_1405_boundary_hopping.csv) use 512 sites per side. The paper uses 2,000. Fitting the trace norm over lattice steps 10 through 80 gives slopes $-3.06$ along the axis and $-3.00$ along the diagonal.

### [Fig. 3](https://arxiv.org/html/1405.0447v2#S2.F3) · Parent Hamiltonian

At $\lambda=1/2$ the two energies are $\pm q$ with $q=(3-2\cos k_x-2\cos k_y+\cos k_x\cos k_y)/2$. The bands touch at zero momentum and reach $\pm4$ at $(\pi,\pi)$. The [scale regression test](../../test/variational/test_gaussian_peps.py) distinguishes the two energies from their separation $2q$.

### [Fig. 4](https://arxiv.org/html/1405.0447v2#S2.F4) · Phase diagram

The [phase scan](wahl_1405_phases.csv) covers $21\times21$ pairs of $(\mu_0,\nu_0)$. All 410 gapped samples have the reported phase, with $C=-1$ on the left, $-2$ at the upper right and $0$ at the lower right. The remaining 31 points lie on the two gapless lines. Their Chern numbers are left undefined where $\mu_0=0$ or where $\mu_0>0$ and $\nu_0=0$. These 31 points are selected by the analytic condition, not by the computed gap, which stays between $0.0097$ and $0.085$ on the shifted grid. The two gapless lines in the figure are drawn from that condition and are not a numerical result. The gap column records the minimum on the shifted momentum grid.

### [Fig. 5](https://arxiv.org/html/1405.0447v2#S2.F5) · Gap under disorder

The [matrix-free calculation](wahl_1405_disorder_gap.csv) uses 2D-FFT Lanczos across 40 realizations per $N_v \in \{10, 20, 30, 40, 50, 60\}$ (verified against dense diagonalization to `< 6.7e-16`) and fits $\Delta(N_v) = a e^{-b N_v} + c$ with $c = 1.216$ ($\sim 61\%$ of the unperturbed gap $2$, published $c = 1.204 \pm 0.003$ up to $N_v = 100$ with 225 realizations).

### [Fig. 7](https://arxiv.org/html/1405.0447v2#S2.F7) · Chiral edge spectrum

Chiral superconductor ($C = -1$, $\lambda \in \{1/4, 1/2, 3/4\}$): $-i\hat{H}^R_\infty(k_y)$ crosses zero once from above at $k_y = \pi$ and diverges at $k_y = 0$.

### [Fig. 8](https://arxiv.org/html/1405.0447v2#S2.F8) · Nonchiral edge spectrum

Trivial non-chiral state ($C = 0$, $\mu \in \{1/4, 1/2, 3/4\}$): $-i\hat{H}^R_\infty(k_y)$ crosses zero twice with opposite slopes. The [boundary data](wahl_1405_boundary_spectra.csv) contain all six curves in Figs. 7 and 8.

### [Fig. 9](https://arxiv.org/html/1405.0447v2#S2.F9) · Entanglement entropy

Area-law entropy at $\lambda = 1/2$: $S_{\mathrm{vN}}/N_v = 0.4940125$ at $N_v = 500$ (published `0.49401`) and exact $S_0 = \ln(2)\,N_v - \ln(2)$, cross-checked against real-space Peschel correlation-matrix diagonalization for $N_v \in \{2, 4, 6, 8, 10, 12\}$ to `< 6.1e-9`. The [calculation](wahl_1405_entropy.csv) reaches 500 of the paper’s 4,600 sites.

### [Fig. 10](https://arxiv.org/html/1405.0447v2#S2.F10) · Long-range boundary hopping

The [hopping data](wahl_1405_boundary_hopping.csv) for 4,096 sites give a log-log slope of $-0.820$ over $100\le y\le1024$, consistent with $\ln(y)/y$. The paper uses 20,000 sites.

### [Fig. 12](https://arxiv.org/html/1405.0447v2#S4.F12) · Edges of a Chern insulator

- **Top.** The [boundary spectrum](wahl_1405_chern1_boundary.csv) contains 479 momenta for each of $\eta=1/4,1/2,3/4$. The two bands coincide for each value. At $k_y=-\pi/2$ their energies are $0.332$, $0.962$ and $2.390$.
- **Middle.** The [right edge spectrum](wahl_1405_cylinder_convergence.csv) at $\eta=1/2$ converges with increasing $N$. The values nearest $k_y=\pi/2$ change by less than $2\times10^{-7}$ between $N=8$ and $100$.
- **Bottom.** Cylinder convergence ($\eta = 1/2$, $N = 1, 3, 8, 100$): inter-edge coupling $|[\hat{D}_N(k_y)]_{LR}|$ near $k_y = \pi/2$ decays exponentially from `3.99e-1` ($N=1$) to `5.85e-2` ($N=3$), `4.72e-4` ($N=8$), and `1.45e-42` ($N=100$). It stays close to one near $k_y = \pm\pi$.

### [Fig. 13](https://arxiv.org/html/1405.0447v2#S4.F13) · Two chiral modes

Higher Chern number ($C = +2$, $\chi = 2$): projecting the printed 3-decimal $D$ matrix to $\|D\|_2 \le 1$ with exact virtual symmetry eigenvalues restores purity (`1.1e-15`), preserves $C = +2$, and yields two bands crossing zero from below and diverging at $k_y = \pm 1$. The [two bands](wahl_1405_chern2_spectrum.csv) cross zero near $k_y=\pm0.645$.
