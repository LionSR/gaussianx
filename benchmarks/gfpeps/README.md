# Gaussian Fermionic PEPS and Chiral Topological States (`0904.4667`, `1308.0316`, `1405.0447`)

Deterministic Gaussian fermionic projected entangled-pair state (GfPEPS) reproductions of three foundational Cirac-group papers using `gaussianx.vqs.GaussianFPEPS` (Layer 1) and `gaussianx.models.gfpeps` (Layer 4):

1. C. V. Kraus, N. Schuch, F. Verstraete, and J. I. Cirac, *Fermionic Projected Entangled Pair States*, Phys. Rev. A **81**, 052338 (2010), [arXiv:0904.4667](https://arxiv.org/abs/0904.4667).
2. T. B. Wahl, H.-H. Tu, N. Schuch, and J. I. Cirac, *Projected Entangled-Pair States Can Describe Chiral Topological States*, Phys. Rev. Lett. **111**, 236805 (2013), [arXiv:1308.0316](https://arxiv.org/abs/1308.0316).
3. T. B. Wahl, S. T. Haßler, H.-H. Tu, J. I. Cirac, and N. Schuch, *Symmetries and boundary theories for chiral Projected Entangled Pair States*, Phys. Rev. B **90**, 115133 (2014), [arXiv:1405.0447](https://arxiv.org/abs/1405.0447).

- **Coverage:** 20 total figures across 3 papers · **13 / 13** numerical figures compared, using 3 composite publication figures (`fig1_kraus_0904_gfpeps.pdf`, `fig2_wahl_1308_chiral.pdf`, `fig3_wahl_1405_boundary.pdf`) · **7** schematic diagrams excluded (`0904.4667` Figs. 1–2; `1308.0316` Fig. 1; `1405.0447` Figs. 1, 6, 11, 14).
- **Scope of `1405.0447`.** The bulk lattice has 512 vs 2,000 sites per side (Fig. 2). The gap uses 40 vs 225 disorder samples per size through 60 vs 100 sites per side (Fig. 5). Entropy calculations reach 500 vs 4,600 sites (Fig. 9) and the edge hopping uses 4,096 vs 20,000 (Fig. 10). For Fig. 12 we compare the middle and bottom panels.
- **Run or re-plot** from the repository root (`reproduce_gfpeps.py` uses `gaussianx.experiment` with content-addressed caching under `benchmarks/gfpeps/runs/` and a typed `tyro` CLI):

```sh
python benchmarks/gfpeps/reproduce_gfpeps.py --suite all       # compute all suites + render figures
python benchmarks/gfpeps/reproduce_gfpeps.py --suite kraus     # arXiv:0904.4667 suite only
python benchmarks/gfpeps/reproduce_gfpeps.py --suite wahl1308  # arXiv:1308.0316 suite only
python benchmarks/gfpeps/reproduce_gfpeps.py --suite wahl1405  # arXiv:1405.0447 suite only
python benchmarks/gfpeps/reproduce_gfpeps.py --suite plot      # re-render PDFs & 220-DPI WebPs from CSVs
```

## Computational resources

All benchmark suites ran on a single CPU workstation in double precision (`float64`) using pure JAX (`cpu` backend) with zero GPU acceleration, no SciPy optimization calls, and deterministic seeds recorded in `benchmarks/gfpeps/runs/` and `timings.json`:

| Suite | Hardware class | Precision | Wall-clock time | Main lattice / bond scale |
|---|---|---|---:|---|
| `kraus` (`0904.4667`) | Apple Silicon CPU (`arm64`, 20 logical cores) | `float64` | `21.40 s` | $2\times 2$ Fock check (`12` modes, $2^{12}$ dim); $4097\times 4097$ critical FFT; $10\times 10$ variational $p+ip$ ($\chi = 1, 2, 3$) |
| `wahl1308` (`1308.0316`) | Apple Silicon CPU (`arm64`, 20 logical cores) | `float64` | `174.29 s` | $500\times 500$ analytical $C_4$ correlations; $10\times 10$ QWZ two-stage L-BFGS fits ($\chi = 2, 4, 6, 8$); 18 thermal & 13 $e_S$ variational solves ($\chi = 2$) |
| `wahl1405` (`1405.0447`) | Apple Silicon CPU (`arm64`, 20 logical cores) | `float64` | `63.93 s` | $21\times 21$ $(\mu_0,\nu_0)$ phase grid; $N_v \le 500$ entropy & $N_v = 4096$ boundary hopping; $40$ disorder realizations per $N_v \in \{10, 20, 30, 40, 50, 60\}$ via matrix-free 2D-FFT Lanczos |
| `plot` | Apple Silicon CPU (`arm64`, 20 logical cores) | `float64` | `6.93 s` | 3 vector PDFs + 3 220-DPI WebP gallery figures |
| **Total (`all`)** | **Apple Silicon CPU (`arm64`, 20 logical cores)** | **`float64`** | **`266.55 s` (`4m 27s`)** | Full 3-paper reproduction from scratch |

## 1. Kraus, Schuch, Verstraete & Cirac (`0904.4667`, PRA 81, 052338)

- **Outputs:** `fig1_kraus_0904_gfpeps.pdf`, `kraus_0904_{fock_check,correlations,gapped_decay,var_chi}.csv`.
- **Exact finite-lattice Fock cross-check (`kraus_0904_fock_check.csv`):** Explicit Hilbert-space bond projection in `gaussianx.fock.FermionFock(12)` on $2\times 2$ periodic and anti-periodic lattices matches both momentum-space FFT and dense real-space Schur-complement covariances to **`4.97e-16`** across four distinct pure GfPEPS models (`kraus_critical_chi1`, `kraus_gapped_m0.5`, `wahl_chiral_sc`, `wahl_trivial_c0`).
- **Critical algebraic correlations (`kraus_0904_correlations.csv`, Fig. 3):** On a $4097\times 4097$ periodic grid, the $\chi = 1$ critical GfPEPS reproduces exact $p_{n_1,n_2} \sim 1/r^2$ and $q_{n_1,n_2} \sim 1/r^2$ ($1/r^3$ along $n_2 = 1$) decay against the closed-form asymptotic formulas of Sec. V / Appendix B (`exact / asymptotic = 1.0002` at $n_1 = 64, n_2 = 1$). Note that for the cubic tail $q_{n_1, 1} \sim n_1^{-3}$ at $n_1 \ge 255$, periodic wrap-around on $4097^2$ contributes at the $10^{-8}$ level.
- **Appendix B sign check (S5 · C5).** With the printed $B_{2,8}=-1/2$ in [arXiv:0904.4667v2](https://arxiv.org/pdf/0904.4667v2#page=5), the largest entrywise purity defect is $0.5$. Setting $B_{2,8}=+1/2$ restores purity exactly. At $(k_x,k_y)=(0.37,0.81)$, the maximum absolute difference from Eq. (9) falls from $0.632$ to $7.8\times10^{-16}$ in double precision. On a half-step shifted $64\times64$ grid, the maximum falls from $104$ to $1.8\times10^{-10}$. The [comparison script](../methods/check_reproduction.py) also checks $|q_{255,1}|$ on grids of side 4097, 8193 and 16385, reaching 15%, 79% and 95% of the cubic asymptote.
- **Gapped crossover and variational optimization (`kraus_0904_{gapped_decay,var_chi}.csv`):** Smooth symmetry-vector deformation $m \in \{0.2, 0.5, 1.0\}$ opens an exact bulk gap $\min q(\mathbf{k}) = m^2/(1+m^2)$ and converts $1/r^2$ correlations to exponential decay ($1.13\times 10^{-17}$ at $r = 39$ for $m = 1$). Minimizing the $10\times 10$ chiral $p+ip$ superconductor energy with `RiemannianBB` reduces relative energy error monotonically from `1.53e-1` ($\chi = 1, C = 0$) to `5.58e-3` ($\chi = 2, C = -1$) and `1.20e-3` ($\chi = 3, C = -1$) while maintaining purity error `< 6.7e-16`.

## 2. Wahl, Tu, Schuch & Cirac (`1308.0316`, PRL 111, 236805)

- **Outputs:** `fig2_wahl_1308_chiral.pdf`, `wahl_1308_{analytical_decay,chi_convergence,thermal,es_scan}.csv`.
- **Analytical chiral Chern-insulator GfPEPS (`wahl_1308_analytical_decay.csv`, Fig. 2):** At $\lambda = 1/\sqrt{2}$ on a $500\times 500$ periodic lattice, $C = -1$ (exact quantized Fukui–Hatsugai–Suzuki plaquette sum), $C_4$ symmetry holds to `2.22e-16` ($\max|\|\Gamma(r\hat{x})\|_{\mathrm{tr}} - \|\Gamma(r\hat{y})\|_{\mathrm{tr}}|$), and correlations follow the algebraic $1/r^3$ law (`slope = -2.985` along axes and `-3.012` along the diagonal for $5 \le r \le 60$) while the local parent dispersion vanishes quadratically at $\mathbf{k} = (\pi, \pi)$.
- **Bond-dimension convergence on QWZ ($e_S = 1, T = 0$, $10\times 10$, `wahl_1308_chi_convergence.csv`, Fig. 3a):** Two-stage $L_2 \to L_{12}$ L-BFGS covariance fitting over quaternionic $\chi = 2, 4, 6, 8$ GfPEPS yields exponential error reduction in the $2\times 2$ complex trace norm $\delta_{\mathbb{C}} = \frac{1}{2}\delta_{\mathrm{Maj}}$: `0.8214` ($\chi=2$) $\to$ `0.08031` ($\chi=4$) $\to$ `0.01303` ($\chi=6$) $\to$ `0.002521` ($\chi=8$), with entropy dropping from `0.597` to `0.00469` and Hall-conductivity error $|\sigma_{xy}/(2\pi) + 1|$ dropping from `0.1659` to `6.77e-4`.
- **Finite-temperature free energy and topological transition (`wahl_1308_{thermal,es_scan}.csv`, Fig. 3b–d):** Free-energy minimization at $\chi = 2$ tracks the exact thermal Hall conductivity across $S_{\mathrm{ex}}/N^2 \in [0, 2\ln 2]$, reproducing the relative free-energy peak (`4.39e-2` near $S_{\mathrm{ex}}/N^2 \approx 0.30$; `4.17e-2` at $T = 0$) and decay to `1.12e-10` at high temperature. Scanning $e_S \in [-1, 1]$ at $T = 0$ captures the topological transition at $e_S = 0$ from $C = 0$ (`2.72e-2` to `5.67e-2`) to $C = -1$ (`2.18e-2` to `4.17e-2`).

## 3. Wahl, Haßler, Tu, Cirac & Schuch (`1405.0447`, PRB 90, 115133)

- **Outputs:** `fig3_wahl_1405_boundary.pdf`, `wahl_1405_{phases,boundary_spectra,chern2_spectrum,cylinder_convergence,entropy,boundary_hopping,disorder_gap}.csv`.
- **Perturbed frustration-free phase diagram and bulk spectra (`wahl_1405_phases.csv`, Figs. 2–4):** Maps all three gapped phases ($C = -1$ for $\mu_0 < 0$, $C = -2$ for $\mu_0 > 0, \nu_0 > 0$, $C = 0$ for $\mu_0 > 0, \nu_0 < 0$) across a $21\times 21$ grid around $(\mu_0, \nu_0) = (0, 0)$, together with the gapless $\mathbf{k} = (0,0)$ band touching of $\mathcal{H}_{\mathrm{ff}}$ at $\lambda = 1/2$.
- **Boundary Hamiltonians and cylinder decoupling (`wahl_1405_{boundary_spectra,chern2_spectrum,cylinder_convergence}.csv`, Figs. 7, 8, 12, 13):**
  - Chiral superconductor ($C = -1$, $\lambda \in \{1/4, 1/2, 3/4\}$): $-i\hat{H}^R_\infty(k_y)$ crosses zero once from above at $k_y = \pi$ and diverges at $k_y = 0$.
  - Trivial non-chiral state ($C = 0$, $\mu \in \{1/4, 1/2, 3/4\}$): $-i\hat{H}^R_\infty(k_y)$ crosses zero twice with opposite slopes.
  - Higher Chern number ($C = +2$, $\chi = 2$): projecting the printed 3-decimal $D$ matrix to $\|D\|_2 \le 1$ with exact virtual symmetry eigenvalues restores purity (`1.1e-15`), preserves $C = +2$, and yields two bands crossing zero from below and diverging at $k_y = \pm 1$.
  - Cylinder convergence ($\eta = 1/2$, $N = 1, 3, 8, 100$): inter-edge coupling $|[\hat{D}_N(k_y)]_{LR}|$ near $k_y = \pi/2$ decays exponentially from `3.99e-1` ($N=1$) to `5.85e-2` ($N=3$), `4.72e-4` ($N=8$), and `1.45e-42` ($N=100$). It stays close to one near $k_y = \pm\pi$.
- **Entanglement entropy, boundary hopping, and disorder stability (`wahl_1405_{entropy,boundary_hopping,disorder_gap}.csv`, Figs. 5, 9, 10):**
  - Area-law entropy at $\lambda = 1/2$: $S_{\mathrm{vN}}/N_v = 0.4940125$ at $N_v = 500$ (published `0.49401`) and exact $S_0 = \ln(2)\,N_v - \ln(2)$, cross-checked against real-space Peschel correlation-matrix diagonalization for $N_v \in \{2, 4, 6, 8, 10, 12\}$ to `< 6.1e-9`.
  - Long-range boundary hopping ($N_v = 4096$): decays as $\ln(y)/y$ (effective log-log slope `-0.820` on $y \in [100, 1024]$, approaching `-1` logarithmically), alongside the $1/r^3$ bulk correlation decay (`slope = -2.988`).
  - Disordered flat-band gap: matrix-free 2D-FFT Lanczos across 40 realizations per $N_v \in \{10, 20, 30, 40, 50, 60\}$ (verified against dense diagonalization to `< 6.7e-16`) fits $\Delta(N_v) = a e^{-b N_v} + c$ with $c = 1.216$ ($\sim 61\%$ of the unperturbed gap $2$, published $c = 1.204 \pm 0.003$ up to $N_v = 100$ with 225 realizations).
