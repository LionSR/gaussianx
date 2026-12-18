# Complexity of Quantum Impurity Problems (`arXiv:1609.00735`)

Reproducible benchmark suite for S. Bravyi and D. Gosset, *Complexity of quantum impurity problems*, Commun. Math. Phys. **356**, 451–500 (2017), [arXiv:1609.00735](https://arxiv.org/abs/1609.00735).

## Library modules exercised

- **Layer 3 (`gaussianx.observable.non_gaussianity`):**
  - `bath_natural_orbitals` — exact Bravyi–Gosset active-orbital separation (splitting bath modes into frozen filled, frozen empty, and active entangled orbitals with the exact Corollary 1 truncation bound $\sum_{j > k}\sqrt{\sigma_j}$);
  - `majorana_bath_excitation_spectrum` — exact Theorem 2 covariance excitation eigenvalues $\sigma_k = \tfrac{1}{2}(1 - s_k)$;
  - `fock_non_gaussianity_diagnostics` — exact quantum relative entropy $S(\rho \| \rho_G)$ and normalized 4-point Wick cumulant $\lVert\mathcal{G}\rVert_F / \lVert Q\rVert_F$.
- **Layer 4 (`gaussianx.models.impurity_rank`):**
  - Pure-JAX descending Landen / AGM Zolotarev rational $\sqrt{x}$ approximation (`ZolotarevSqrtParams`, `jacobi_sc_agm`, `zolotarev_sqrt_params`, `zolotarev_sqrt_eval`, `zolotarev_theoretical_bound`, `zolotarev_sqrt_error`, `newman_sqrt_eval`, `bravyi_gosset_theorem2_bound`), with `modulus_as_parameter` option to audit the published MATLAB `m = mu` convention;
  - Critical Majorana-chain impurity model (`critical_majorana_impurity_hamiltonian`, `critical_majorana_free_hfb_ket`), particle–hole symmetric 1D spinful SIAM (`siam_chain_hamiltonian`), compressed active-space Fock diagonalization (`compressed_impurity_fock_energy`), and `bravyi_gosset_impurity_benchmark`.
- **Variational & exact solvers reused:** `gaussianx.vqs.GaussianSum`, `gaussianx.vqs.HFBKet`, `gaussianx.vqs.SpinSlater`, `gaussianx.minimizers.minimize_gaussian_sum` (`boutin_bauer` + `varpro`), `gaussianx.operator.contraction.hamiltonian_matrix`, and `gaussianx.fock.FermionFock`.

## Running the suite

```sh
python benchmarks/bravyi_gosset/reproduce_1609_00735.py            # full run (cached via gaussianx.experiment)
python benchmarks/bravyi_gosset/reproduce_1609_00735.py --plot-only # re-render PDFs & WebPs from data_1609/
```

## Computational resources

All calculations were executed on a 20-core Apple Silicon (ARM64) CPU workstation in JAX `float64` (initial full suite `1,530.3 s`, targeted `varpro` Fig. 2 polish `1,205.3 s` + 4-point weak-coupling pass `283.8 s`; peak RSS `12.25 GB` during exact $2^{12}$-dim SIAM Fock diagonalization and $n = 40$ `HFBKet` optimization):

| Figure / Dataset | Method & system scale | Wall-clock time | Key verified metric |
|---|---|---:|---|
| Fig. 1 (`fig1_zolotarev.pdf`) | Pure-JAX AGM Zolotarev $d \in \{4, 6, 8, 10, 12\}$ over 45 $\omega \in [10^{-6}, 10^{-2}]$ (both exact $m = \mu^2$ and MATLAB $m = \mu$) + Newman $d = 12$ | `2.25 s` | Exact $d=12, \omega=10^{-2}$: `1.33e-14` vs. MATLAB $m = \mu$: `3.25e-13` (matches published Fig. 1 pixel-for-pixel); $d=4, \omega=10^{-6}$: `1.89e-2` vs. `4.76e-2` |
| Fig. 2 & Table Eq. (72) (`fig2_variational.pdf`) | Critical Majorana chain $n = 8, 12, \dots, 40$ ($2n \le 80$ Majorana modes), $U \in \{1, 8, 64\}$, `GaussianSum[HFBKet]` ($\chi = 1, 2, 3$ via `boutin_bauer` + `varpro`) + exact $n = 8$ Fock ED | `1,070.0 s` initial (`+1,489.1 s` polish) | All 14 non-erratum Table Eq. (72) entries match to $\le 6.22 \times 10^{-6}$ ($\chi = 2$) and $\le 2.00 \times 10^{-6}$ ($\chi = 3$); verifies published `(n = 40, U = 1)` erratum: valid $\chi = 2$ Rayleigh–Ritz energy `-50.8488012` lies `2.56e-4` below published `-50.84854(5)` ($\kappa(S) = 85.7$, $\min\sigma(U) = 0.730$) |
| Fig. 3 (`fig3_bath_compression_and_rank.pdf`) | Exact Fock Theorem 2 spectra (Majorana $n = 10$, SIAM $L = 6$), `bath_natural_orbitals` active-space compression ($k = 0 \dots 10$), `GaussianSum` rank convergence ($M = 1 \dots 16$), and $S(\rho\|\rho_G)$ vs. $U$ | `458.0 s` | SIAM $L = 6, U = 4$: active-space error drops from `3.57e-1` ($k=0$) to `1.11e-5` ($k=6$) and `4.44e-15` ($k=10$); `GaussianSum[SpinSlater]` drops monotonically to `1.33e-5` ($U=4$) and `4.59e-5` ($U=8$) at $M = 16$; $S(\rho\|\rho_G) < 10^{-13}$ at $U = 0$ |
| **Total suite** | **Apple Silicon ARM64 CPU (20 cores, `float64`)** | **`1,530.3 s` (+ `1,489.1 s` polish)** | **Peak RSS: `12,547.6 MB`** |

## Key files

- [reproduce_1609_00735.py](reproduce_1609_00735.py) — typed `gaussianx.experiment` CLI suite.
- `data_1609/` — cached `.npz` archives and `summary_metrics.json`.
- `table_eq72_1609_00735.csv`, `bath_compression_siam.csv` — tabular outputs.
- `fig1_zolotarev.pdf`, `fig2_variational.pdf`, `fig3_bath_compression_and_rank.pdf` — vector figures.
