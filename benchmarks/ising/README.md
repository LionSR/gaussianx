# Cross-benchmark: the same open Ising chain

- **Target:** Open 8-site critical transverse-field Ising chain ($L = 8$, $J = h = 1$), cross-checking deterministic `gaussianx` Majorana ground states against an independent Backflow SBS VMC implementation, plus exact finite-temperature Gibbs and Rényi-2 tables.
- **Key result:** At $T = 0$, the exact Gaussian energy ($E/L = -1.22974393$) agrees with the three-seed VMC mean ($-1.229660 \pm 0.000129$) within $8.36\times 10^{-5}$ per site.
- **Generate deterministic finite-temperature tables** ([gibbs.csv](gibbs.csv), [renyi.csv](renyi.csv)) and run all internal checks (~5 s on CPU):

```sh
python -B -m benchmarks.ising.gaussian --write
```

## Model and observables

Both programs evaluate the open-boundary Hamiltonian with Pauli matrices $X, Z$ and zero longitudinal field:

$$
H = -J\sum_{j=1}^{L-1} Z_j Z_{j+1} - h\sum_{j=1}^L X_j,\qquad L = 8,\quad J = h = 1.
$$

Here $m_x$ is the per-site transverse magnetization, $C_{zz}$ is the average over the seven open bonds, and both codes satisfy $E/L = -h m_x - J(L - 1) C_{zz}/L$. Ground-state results from both implementations appear below; finite-temperature data currently cover the [deterministic reference tables](#finite-temperature-deterministic-tables).

## Ground state on CPU

| Method | $E/L$ | $m_x$ | $C_{zz}$ |
|---|---:|---:|---:|
| gaussianx, deterministic | −1.22974393 | 0.747924 | 0.550652 |
| Backflow SBS, seed 42 | −1.229525 ± 0.000119 | 0.7483 ± 0.0044 | 0.5500 ± 0.0050 |
| Backflow SBS, seed 43 | −1.229673 ± 0.000183 | 0.7504 ± 0.0054 | 0.5477 ± 0.0062 |
| Backflow SBS, seed 44 | −1.229783 ± 0.000117 | 0.7453 ± 0.0042 | 0.5536 ± 0.0049 |
| VMC mean ± sample SD across three seeds | −1.229660 ± 0.000129 | 0.7480 ± 0.0025 | 0.5505 ± 0.0030 |

Per-seed uncertainties are standard errors across independent validation-chain means, while the final row gives the sample standard deviation across the three seeds. The VMC mean lies $+8.36\times 10^{-5}$ per site above the deterministic Gaussian value, and seed 44's lower point estimate falls within finite sampling noise under this fixed training budget. Because $m_x$ is derived from the energy identity on the same samples, the three columns are correlated.

## Reproduction

- **Deterministic (`gaussianx`):** Run [gaussian.py](gaussian.py) in the `gaussianx` environment (the ground state is the final row of each table). With Majorana operators $a_{1,j} = (\prod_{l\lt j} X_l) Z_j$ and $a_{2,j} = -(\prod_{l\lt j} X_l) Y_j$, the Hamiltonian takes the form $H = i a_1^T M a_2$ where $M$ has diagonal $h$ and subdiagonal $-J$. The upper-right block of $\Gamma_m$ equals the negative orthogonal polar factor of $M$, matching the exact critical-chain ground energy $E_0 = 1 - \csc[\pi/(4L + 2)]$.
- **VMC (`netketx`):** Run [spin.py](spin.py) separately with [the spin model at revision `8a837320`](https://github.com/LionSR/FeedforwardTNS/tree/8a837320b1796069699335023ab1edc1dffe8462) installed (it imports `netketx` independently of `gaussianx`, and is unneeded for deterministic runs). Recorded runs used Python 3.14, JAX 0.12.1, [NetKet development (`d9ade7da`)](https://github.com/netket/netket/tree/d9ade7da1a38e628ecd6ad3f8f0d40683030cf3e), and one CPU device.
- **VMC architecture and budget:** One open string of bond dimension 2 with graph features (144 real parameters), trained using NetKet's parameter-space SR for 120 steps (256 draws/step, 32 chains, learning rate `0.02`, diagonal shift `0.05`). Evaluation freezes parameters on fresh chains (seed offset `100000`), discards 64 sweeps per chain, and retains 8192 total draws; energy $\hat R$ stayed in `1.002–1.004` across all three seeds.

## Finite temperature: deterministic tables

Running `python -B -m benchmarks.ising.gaussian --write` writes [gibbs.csv](gibbs.csv) and [renyi.csv](renyi.csv) and executes the verification table below (~5 s total on a laptop CPU; evaluating the 88-point compiled table takes 0.6 ms for Gibbs and 1.8 ms for Rényi). Flags `--L`, `--J`, and `--h` override chain parameters (stored as columns in every record).

- **Units and grid:** All quantities are per site in nats with $k_B = 1$ (multiply energies and entropies by $L = 8$ for totals); $C_{zz}$ remains the seven-bond average. Both tables use the same grid in $\beta$ or $\beta_R$: `0` to `8` in steps of `0.1`, then $8\sqrt{2}, 16, \ldots, 64$, and $\infty$ (`inf`). Divergent endpoint entries are recorded as `-inf`.
- **Full trace sector:** In Majorana eigenmodes, $H = -\sum_k s_k \sigma_k$ with singular values $s_k$ of $M$ and $\sigma_k = \pm 1$. Because the open chain lacks a boundary bond, no parity-dependent boundary sign arises and the $2^L$ sign patterns span the full spin spectrum ($Z = \prod_k 2\cosh(\beta s_k)$, preserving $\prod_j X_j$ symmetry and $\langle Z_j\rangle = 0$).
- **Parity-projected warning:** Fixed-parity ensembles have $Z_\pm = \tfrac12[\prod_k 2\cosh(\beta s_k) \pm \prod_k 2\sinh(\beta s_k)]$, whose even-sector energy per site drops up to `0.0253` below the full trace (at $\beta = 1.5$); compare parity-projected runs only against $Z_\pm$.

### Gibbs state

For $\rho = e^{-\beta H}/Z$, [gibbs.csv](gibbs.csv) stores `beta`, `energy`, `mx`, `zz`, `entropy` (von Neumann $S/L$), `free_energy` ($e - s/\beta$), and `renyi2` ($-\ln\mathrm{tr}\thinspace\rho^2 / L$, matching a sampled purity estimator on the Gibbs state):

| $\beta$ | $E/L$ | $m_x$ | $C_{zz}$ | $S/L$ | $F/L$ | $S_2/L$ |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0.693147 | $-\infty$ | 0.693147 |
| 0.5 | −0.767206 | 0.412667 | 0.405188 | 0.520711 | −1.808628 | 0.431104 |
| 1 | −1.067310 | 0.583902 | 0.552466 | 0.310214 | −1.377524 | 0.228369 |
| 2 | −1.190580 | 0.671346 | 0.593410 | 0.145519 | −1.263339 | 0.106991 |
| 4 | −1.219268 | 0.712657 | 0.578984 | 0.069295 | −1.236591 | 0.048399 |
| 8 | −1.227433 | 0.738920 | 0.558301 | 0.024865 | −1.230542 | 0.012421 |
| $\infty$ | −1.229744 | 0.747924 | 0.550652 | 0 | −1.229744 | 0 |

### Rényi-2 ensemble

In the spin package ([46a208a4](https://github.com/LionSR/FeedforwardTNS/tree/46a208a4), `netketx.experiment.Renyi(beta)` and `examples/spin_sbs --beta-r`), the objective minimizes $\beta_R\thinspace\mathrm{tr}(\rho H) - S_2(\rho)$ over normalized density matrices, where $S_2 = -\ln\mathrm{tr}\thinspace\rho^2$. Stationarity yields the truncated linear spectrum

$$
\rho = \frac{(E_c - H)_+}{\mathrm{tr}(E_c - H)_+},\qquad E_c - \mathrm{tr}(\rho H) = \frac{2}{\beta_R},
$$

distinct from both the Gibbs state at $\beta_R$ and the state $\rho^2 \propto e^{-\beta_R H}$ (which equals the Gibbs state at $\beta = \beta_R/2$ in `gibbs.csv`). On each prefix of the lowest $m$ eigenstates, $E_c$ satisfies a quadratic equation, yielding $2\cdot 2^L$ closed-form candidates from which the global minimum is chosen directly without root finding.

[renyi.csv](renyi.csv) records `beta_r`, `energy`, `mx`, `zz`, `renyi2`, `free_energy` ($\beta_R e - s_2$, equal to the spin package's `FreeEnergy` divided by $L$), `support` (number of eigenstates with nonzero weight), and the equal-energy-density Gibbs columns `beta_gibbs`, `mx_gibbs`, `zz_gibbs`, and `renyi2_gibbs`:

| $\beta_R$ | $E/L$ | $m_x$ | $C_{zz}$ | $S_2/L$ | support | Gibbs $\beta$ | Gibbs $m_x$ | Gibbs $C_{zz}$ | Gibbs $S_2/L$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0.693147 | 256 | 0 | 0 | 0 | 0.693147 |
| 0.5 | −0.711766 | 0.380129 | 0.379014 | 0.501500 | 87 | 0.448226 | 0.382273 | 0.376564 | 0.463195 |
| 1 | −1.113449 | 0.601264 | 0.585354 | 0.218029 | 9 | 1.184859 | 0.613024 | 0.571914 | 0.189669 |
| 2 | −1.205266 | 0.671799 | 0.609676 | 0.094148 | 3 | 2.533038 | 0.687882 | 0.591297 | 0.083019 |
| 4 | −1.216844 | 0.697288 | 0.593778 | 0.064450 | 2 | 3.568431 | 0.707052 | 0.582620 | 0.056095 |
| 5.4 | −1.227889 | 0.740644 | 0.556852 | 0.010038 | 2 | 8.613919 | 0.740678 | 0.556813 | 0.009998 |
| ≥ 5.5 | −1.229744 | 0.747924 | 0.550652 | 0 | 1 | $\infty$ | 0.747924 | 0.550652 | 0 |

Three features govern comparisons with sampled VMC data:

- **Collapse to the ground state at finite $\beta_R$:** Once $2/\beta_R$ drops below the spectral gap $2s_{\min} = 0.369073$ ($\beta_R \ge 5.418976$), the Rényi-2 minimizer becomes the pure ground state, so larger $\beta_R$ values probe only $T = 0$.
- **Size of ensemble differences:** At matched energy density, the Rényi-2 ensemble differs from the Gibbs state by at most $-0.0206$ in $m_x$ and $+0.0235$ in $C_{zz}$ (both at $\beta_R = 2.2$, $E/L = -1.211570$), with $S_2/L$ higher by up to `0.0440`. Sampled estimators must resolve these margins to separate the two ensembles.
- **Piecewise smoothness:** At $L = 8$, the support contracts quickly (9 levels at $\beta_R = 1$), introducing kinks wherever an eigenstate leaves the support; on this grid, both energy and support decrease monotonically with $\beta_R$.

### Internal checks

Largest absolute deviations over the grid, printed by `--write`:

| Check | Deviation |
|---|---:|
| Both ensembles at $\beta=0$ against the identity: $E=m_x=C_{zz}=0$, $S/L=S_2/L=\ln2$ | 0 |
| Both ensembles at $\beta=\infty$ against the polar factor of $M$ (`gaussianx.gaussian.fermions.bipartite_ground_state`) | $6.7\times 10^{-16}$ |
| $E_0$ against $1-\csc[\pi/(4L+2)]$ | $2.2\times 10^{-16}$ |
| Gibbs: modes against the $2^8$ spin-matrix Gibbs state, 86 finite $\beta>0$, five observables | $2.1\times 10^{-15}$ |
| Rényi: modes against $(E_c-H)_+$ built from the spin matrices | $1.7\times 10^{-15}$ |
| Rényi: free energy per site against an L-BFGS minimization over all 256 spectral weights, $\beta_R=0.5,1,2,4$ (largest gradient $3.3\times 10^{-10}$) | $8.9\times 10^{-16}$ |
| Energy of the matched Gibbs state against the Rényi energy | $5.6\times 10^{-16}$ |
| Even-parity energy: modes against the projected spin trace | $1.3\times 10^{-15}$ |

The first three checks use only mode matrices, while the remaining checks build $256\times 256$ spin matrices as an independent reference (and also pass at $L = 2, 5, 10$ with $h = 0.7$). The L-BFGS check assumes a minimizer commuting with $H$ (dephasing in the eigenbasis preserves energy without lowering $S_2$) and initializes from the identity.

### Limitations and open work

- **Degeneracy and conditioning:** The $\beta_R = \infty$ row assumes a unique ground state (a degenerate ground level would set `support` to its multiplicity). Near the ground state, `beta_gibbs` becomes ill-conditioned where the Gibbs energy flattens exponentially in $\beta$, while the matched observables remain well-conditioned.
- **Sign and objective mapping in `netketx` (commit `46a208a4`):** The spin package's `Ising` operator defines $+J\sum ZZ - h\sum X$, so pass $J = -1$ (as in [spin.py](spin.py)) or negate $C_{zz}$ (open-chain energies and $m_x$ are invariant under that sign flip). Its `ImaginaryTime` objective targets `gibbs.csv`, and its `Entropy` reports $S_2$ (`renyi2`).
- **Blocked on [FeedforwardTNS#13](https://github.com/LionSR/FeedforwardTNS/issues/13):** The spin package currently records thermal VMC runs only for $3\times 3$ and $4\times 4$ lattices, and [spin.py](spin.py) remains pinned to the ground-state revision predating `netketx.experiment`. Matched-energy VMC comparisons with sampling errors, interpolation uncertainty, variational-versus-estimator error separation, and a joint figure await those runs (for sampled energies between grid points, interpolate the stored columns in `energy` at grid spacing `0.1`, and re-pin `spin.py`).
