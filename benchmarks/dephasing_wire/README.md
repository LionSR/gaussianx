# Non-Gaussian Correlations Imprinted by Local Dephasing in Fermionic Wires (`arXiv:2004.07797`)

Reproducible benchmark suite for P. E. Dolgirev, J. Marino, D. Sels, and E. Demler, *Non-Gaussian correlations imprinted by local dephasing in fermionic wires*, Phys. Rev. B **102**, 100301(R) (2020), [arXiv:2004.07797](https://arxiv.org/abs/2004.07797).

## Library modules exercised

- **Layer 3 (`gaussianx.observable.non_gaussianity`):** `wick_four_point_cumulant` (connected 4-point Wick violation $\mathcal{G}_{ijkl}$) and `fock_non_gaussianity_diagnostics` (exact quantum relative entropy to the closest Gaussian state $S(\rho \| \rho_G) = S(\rho_G) - S(\rho)$).
- **Layer 4 (`gaussianx.models.dephasing_wire`):**
  - Closed linear 2-point and connected 4-point cumulant hierarchy (`DephasingWireParams`, `evolve_two_point_hierarchy`, `solve_two_point_ness`, `evolve_four_point_cumulant`, `solve_four_point_cumulant_ness`) reusing `gaussianx.dynamics` and `lineax.GMRES`;
  - Periodic-ring $O(L^2)$ / $O(L^4)$ propagators (`evolve_local_dephasing_chain_two_point`, `evolve_local_dephasing_chain_four_point`, `evolve_local_dephasing_momentum_strang`);
  - Exact analytical retarded/Keldysh Green's functions and NESS profiles (`local_dephasing_retarded_greens`, `local_dephasing_keldysh_greens`, `local_dephasing_local_dos`, `local_dephasing_ness_density_origin`, `local_dephasing_ness_density_profile`);
  - Vectorized momentum-space stochastic Schrödinger equation (`evolve_local_dephasing_sse`);
  - Exact dense Fock Lindblad cross-checker (`exact_dephasing_wire_fock_lindblad`) via `gaussianx.fock.FermionFock`.

## Running the suite

```sh
python benchmarks/dephasing_wire/reproduce_2004_07797.py            # full run (cached via gaussianx.experiment)
python benchmarks/dephasing_wire/reproduce_2004_07797.py --plot-only # re-render PDFs & WebPs from data_2004/
python benchmarks/dephasing_wire/reproduce_2004_07797.py --fast      # lighter quick-check run
```

## Computational resources

All calculations were executed on a 20-core Apple Silicon (ARM64) CPU workstation in JAX `float64` (peak RSS `1,397.6 MB`, total wall-clock runtime `1,109.5 s` / `18.5 min`):

| Figure / Dataset | Method & system scale | Wall-clock time | Key verified metric |
|---|---|---:|---|
| Fig. 2 (`fig2_lindblad.pdf`) | Periodic chain $N = 250, 400$ RK4 2-pt QME ($t \le 160$), $N = 160$ Zeno inset ($\gamma = 15, 30, 45$), analytical NESS | `58.4 s` | Regime I slope $-1.862$ ($\to -2$); $n_0^\infty(\gamma=1) = 0.17429$, $n_0^\infty(\gamma=15) = 0.10412$; Zeno rates $0.315 \to 0.210 \to 0.154$ |
| Fig. 3 (`fig3_ness.pdf`) | Momentum-space Strang 2-pt QME ($N = 250, 500$ over 23 $\gamma \in [0, 42]$; $N = 1000$ over 9 $\gamma$), analytical Eq. (S18) & local DOS | `604.4 s` | Zeno crossover peak $f_{\max} = 0.1555$ at $\gamma = 2J$ ($N=500$); $\max\lvert n_0^{\mathrm{QME}} - n_0^\infty\rvert = 4.35 \times 10^{-4}$; $\nu_0(0) = 0.12732$ at $\gamma = J$ |
| Fig. 5 (`fig5_sse.pdf`) | Momentum-space SSE: $N = 200, N_\xi = 2{,}000$ (panels a–b); $N = 160, N_\xi = 800$ over 11 $\gamma$ (panels c–d) | `358.8 s` | Relative NG peak `0.539` (pub `0.54`), late `0.258` (pub `0.26`); $\Delta_{\mathrm{LR}}^{\min} = -0.1433$ at $\gamma = J$ (pub `-0.146`); $\Delta_{\max} = 1.251$ at $\gamma = 0.75J$ (pub `1.27`); $\Delta_{\mathrm{eq}}(0) = 0.843$ (pub `0.85`) |
| Fig. S3 (`figS3_ngmap.pdf`) | Exact $N = 20$ deterministic 4-pt cumulant hierarchy + SSE convergence ($N_\xi \in \{2\text{k}, 10\text{k}, 40\text{k}\}$) | `14.9 s` | Exact spectral norm peak `5.772e-2` (pub `5.77e-2`), $t=8$: `4.154e-2` (pub `4.15e-2`); exact spatial map min `-15.05e-3` (pub `-15e-3`); SSE max $\Delta n_0 = 1.77 \times 10^{-3}$ at $N_\xi = 40\text{k}$ |
| Extension (`fig_exact_fock_and_diffusive.pdf`) | Exact $L = 4$ Fock Lindblad ($2^4$-dim), boundary-driven diffusive wire ($L = 8 \dots 48$), GMRES 4-pt NESS ($L = 4, 6, 8$), analytical $G_\omega^K(0,0)$ | `73.0 s` | Exact Fock match: $\max\lvert\Delta C\rvert = 1.39 \times 10^{-15}$, $\max\lvert\Delta \mathcal{G}\rvert = 4.15 \times 10^{-12}$, $S(\rho\|\rho_G) \to 0.9989$ nats; diffusive scaling $I(48)/I_{\mathrm{asympt}} = 1.015$ at $\gamma = 2J$ |
| **Total suite** | **Apple Silicon ARM64 CPU (20 cores, `float64`)** | **`1,109.5 s`** | **Peak RSS: `1,397.6 MB`** |

## Key files

- [reproduce_2004_07797.py](reproduce_2004_07797.py) — typed `gaussianx.experiment` CLI suite.
- `data_2004/` — cached `.npz` archives and `summary_metrics.json`.
- `ness_crossover_2004_07797.csv`, `sse_zeno_2004_07797.csv`, `diffusive_wire_ness.csv` — tabular outputs.
- `fig2_lindblad.pdf`, `fig3_ness.pdf`, `fig5_sse.pdf`, `figS3_ngmap.pdf`, `fig_exact_fock_and_diffusive.pdf` — vector figures.
