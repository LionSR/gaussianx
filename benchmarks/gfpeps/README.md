# Gaussian fermionic PEPS and chiral states

These benchmarks compare 13 numerical figures from three papers. Each comparison uses the figure number in the paper. The [guide](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/) links the original figures to their calculations. The three overview PDFs are optional downloads.

1. C. V. Kraus, N. Schuch, F. Verstraete, and J. I. Cirac, _Fermionic Projected Entangled Pair States_, Phys. Rev. A **81**, 052338 (2010), [arXiv:0904.4667](https://arxiv.org/abs/0904.4667).
2. T. B. Wahl, H.-H. Tu, N. Schuch, and J. I. Cirac, _Projected Entangled-Pair States Can Describe Chiral Topological States_, Phys. Rev. Lett. **111**, 236805 (2013), [arXiv:1308.0316](https://arxiv.org/abs/1308.0316).
3. T. B. Wahl, S. T. Haßler, H.-H. Tu, J. I. Cirac, and N. Schuch, _Symmetries and boundary theories for chiral Projected Entangled Pair States_, Phys. Rev. B **90**, 115133 (2014), [arXiv:1405.0447](https://arxiv.org/abs/1405.0447).

The seven schematic figures are outside the numerical comparisons. In [Wahl et al. (2013), Fig. 2](https://arxiv.org/pdf/1308.0316v3#page=3), the correlation curves remain open. See the [reproduction protocol](https://sirui-lu.com/gaussianx/benchmarks/protocol/) and [queue](https://sirui-lu.com/gaussianx/benchmarks/queue/).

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
| `wahl1405` (`1405.0447`) | ≈13 min (4 cores) | $21\times 21$ $(\mu_0,\nu_0)$ phase grid; bulk grids up to $4000^2$; $N_v \le 4600$ entropy; $N_v = 20{,}000$ boundary hopping; $225$ disorder realizations per $N_v \in \lbrace10, \ldots, 100\rbrace$ via matrix-free 2D-FFT products and SciPy `eigsh` with checked convergence |
| `plot`                   |  6.04 s | 18 WebP plots and 3 vector PDFs                                                                                                                                                                     |

## Kraus, Schuch, Verstraete & Cirac (2010)

[Overview PDF](fig1_kraus_0904_gfpeps.pdf) · [Fig. 3 in the paper](https://arxiv.org/html/0904.4667v2#S5.F3)

- **Critical algebraic correlations (`kraus_0904_correlations.csv`, Fig. 3):** On a $4097\times 4097$ periodic grid, the $\chi = 1$ critical GfPEPS reproduces exact $p_{n_1,n_2} \sim 1/r^2$ and $q_{n_1,n_2} \sim 1/r^2$ ($1/r^3$ along $n_2 = 1$) decay against the closed-form asymptotic formulas of Sec. V / Appendix B (`exact / asymptotic = 1.0002` at $n_1 = 64, n_2 = 1$). Note that for the cubic tail $q_{n_1, 1} \sim n_1^{-3}$ at $n_1 \ge 255$, periodic wrap-around on $4097^2$ contributes at the $10^{-8}$ level.
- **Appendix B sign check (S5 · C5).** With the printed $B_{2,8}=-1/2$ in [arXiv:0904.4667v2](https://arxiv.org/pdf/0904.4667v2#page=5), the largest entrywise purity defect is $0.5$. Setting $B_{2,8}=+1/2$ restores purity exactly. At $(k_x,k_y)=(0.37,0.81)$, the maximum absolute difference from Eq. (9) falls from $0.632$ to $7.8\times10^{-16}$ in double precision. On a half-step shifted $64\times64$ grid, the maximum falls from $104$ to $1.8\times10^{-10}$. The [comparison script](../methods/check_reproduction.py) also checks $|q_{255,1}|$ on grids of side 4097, 8193 and 16385, reaching 15%, 79% and 95% of the cubic asymptote.

### Additional checks

- **Exact finite-lattice Fock cross-check (`kraus_0904_fock_check.csv`):** Explicit Hilbert-space bond projection in `gaussianx.fock.FermionFock(12)` on $2\times 2$ periodic and anti-periodic lattices matches both momentum-space FFT and dense real-space Schur-complement covariances to **`4.97e-16`** across four distinct pure GfPEPS models (`kraus_critical_chi1`, `kraus_gapped_m0.5`, `wahl_chiral_sc`, `wahl_trivial_c0`).
- **Gapped crossover and variational optimization (`kraus_0904_{gapped_decay,var_chi}.csv`):** Smooth symmetry-vector deformation $m \in \lbrace0.2, 0.5, 1.0\rbrace$ opens an exact bulk gap $\min q(\mathbf{k}) = m^2/(1+m^2)$ and converts $1/r^2$ correlations to exponential decay ($1.13\times 10^{-17}$ at $r = 39$ for $m = 1$). Minimizing the $10\times 10$ chiral $p+ip$ superconductor energy with L-BFGS gives the stored relative energy errors `1.53e-1` ($\chi = 1, C = 0$), `5.58e-3` ($\chi = 2, C = -1$) and `1.20e-3` ($\chi = 3, C = -1$) with purity error `< 6.7e-16`. That run started from tensors of even fermion parity, which the optimization conserves. The script now starts from tensors of both parities and reaches `3.66e-2` ($\chi = 1, C = -1$), `5.58e-3` and `8.48e-5` ($\chi = 3, C = -1$); the table and its figure still show the earlier run.

## Wahl, Tu, Schuch & Cirac (2013)

[Overview PDF](fig2_wahl_1308_chiral.pdf) · [Fig. 2](https://arxiv.org/html/1308.0316v3#S0.F2) · [Fig. 3](https://arxiv.org/html/1308.0316v3#S0.F3)

### Fig. 2 · Correlations and the parent dispersion

At $\lambda=1/\sqrt{2}$ the [calculated state](wahl_1308_analytical_decay.csv) has $C=-1$ and the two axial trace norms on the $500\times500$ lattice agree to $2.22\times10^{-16}$.

- **Main panel · Open.** The log-log slopes over steps 5 to 60 are $-2.985$ along an axis and $-3.012$ along the diagonal. The printed markers give about $-1.60$ and $-2.65$. The [image check](check_wahl_fig2.py) excludes diagonal steps 12 through 16 where the inset overlaps the plot. A factor of $500^2$ leaves axial discrepancies of $15\times$ at step 10 and $402\times$ at step 100.
- **Inset · Inferred.** The [v1 formula](https://arxiv.org/pdf/1308.0316v1#page=3) follows the upper edge of the inset more closely than the [v3 determinant](https://arxiv.org/pdf/1308.0316v3#page=2). The median vertical discrepancies over 2,140 columns of the embedded raster are 5 and 116 pixels with the projection fixed by the axes. Both gaps vanish at $(\pi,\pi)$. The guide shows both versions. The overview PDF uses the v3 band separation $2q=8\tilde q^2$.

### Fig. 3 · Variational fits

- **Fig. 3(a) · Bond dimension.** On a $10\times10$ QWZ lattice with $e_S=1$ and $T=0$, the stored [two-stage L-BFGS fits](wahl_1308_chi_convergence.csv) give complex trace errors $0.8214, 0.08031, 0.01303, 0.002521$ for $\chi=2,4,6,8$. The complex norm is half the Majorana norm. The entropy per site falls from $0.597$ to $0.00469$. The column `hall_cond` stores $-\sigma_{xy}/(2\pi)$. Its distance from $C=-1$ is $|1-\sigma_{xy}/(2\pi)|$, which falls from $0.1659$ to $0.000677$. The script now minimizes the $L_{12}$ distance directly, from six random states for each $\chi$. It reaches the errors $0.8214, 0.08024, 0.01188, 0.000848$, and the Hall error then falls at every step as in the paper, $0.1659, 0.0039, 0.0017, 0.00005$.
- **Fig. 3(b–c) · Temperature.** The [thermal scan](wahl_1308_thermal.csv) at $\chi=2$ follows the exact Hall response over $S_{\mathrm{ex}}/N^2 \in [0,2\ln 2]$. The relative free-energy error peaks at $0.0439$ near $S_{\mathrm{ex}}/N^2=0.30$ and falls to $1.12\times10^{-10}$ at high temperature.
- **Fig. 3(d) · Topological transition.** The [zero-temperature scan](wahl_1308_es_scan.csv) brackets the expected transition at $e_S=0$ between $-0.04$ ($C=0$) and $+0.04$ ($C=-1$). The relative energy errors range from $0.0272$ to $0.0567$ for $C=0$ and $0.0218$ to $0.0417$ for $C=-1$. These are the states of the published figure, but not always the lowest ones. The script now keeps the lowest state of each Chern number, and at $\chi=2$ the one with $C=-1$ is lower for all $-1\le e_S\le1$: at $e_S=-1$ its error is $0.0236$, against $0.0272$ for $C=0$. In a separate scan on $10\times10$ and $20\times20$ sites the two energies cross near $e_S=-1.4$ at $\chi=2$ and between $e_S=0.5$ and $0.6$ at $\chi=4$, so at neither bond dimension does the lowest state change where the exact ground state does.

## Wahl, Haßler, Tu, Cirac & Schuch (2014)

[Overview PDF](fig3_wahl_1405_boundary.pdf) · [Comparisons and results](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#wahl-2014)

The `wahl1405` suite writes one CSV per figure and the fitted exponents, entropy slopes and disorder fit in [wahl_1405_fits.json](wahl_1405_fits.json). It runs at the paper's sizes and takes about 15 minutes on four CPU cores; the disorder samples are cached per torus size under `runs/`.
