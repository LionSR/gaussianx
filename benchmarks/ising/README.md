# Cross-benchmark: the same open Ising chain

Two independent programs calculate observables of

$$
H=-J\sum_{j=1}^{L-1} Z_j Z_{j+1}-h\sum_{j=1}^L X_j,\qquad L=8,\quad J=h=1.
$$

Here $X,Z$ are Pauli matrices. The field average $m_x$ is per site; $C_{zz}$ is the average over **seven** bonds. No periodic term or longitudinal field is present. Both programs report $E/L=-h m_x-J(L-1)C_{zz}/L$. The ground state is compared between the two programs below. At finite temperature only the [deterministic half](#finite-temperature-deterministic-half) exists.

## Ground state on CPU

| Method | $E/L$ | $m_x$ | $C_{zz}$ |
|---|---:|---:|---:|
| gaussianx, deterministic | −1.22974393 | 0.747924 | 0.550652 |
| Backflow SBS, seed 42 | −1.229525 ± 0.000119 | 0.7483 ± 0.0044 | 0.5500 ± 0.0050 |
| Backflow SBS, seed 43 | −1.229673 ± 0.000183 | 0.7504 ± 0.0054 | 0.5477 ± 0.0062 |
| Backflow SBS, seed 44 | −1.229783 ± 0.000117 | 0.7453 ± 0.0042 | 0.5536 ± 0.0049 |
| VMC mean ± sample SD across three seeds | −1.229660 ± 0.000129 | 0.7480 ± 0.0025 | 0.5505 ± 0.0030 |

Individual uncertainties are standard errors from independent validation-chain means, not errors on the optimal variational energy. The last row shows run-to-run spread, not the uncertainty of the mean. The signed difference of the mean from the Gaussian result is $+8.36\times10^{-5}$ per site. The slightly lower point estimate for seed 44 is consistent with finite sampling error. This is a fixed-budget comparison, not a variational bound from sampled data. The magnetization uses the energy identity on the same draws; the three columns are not independent.

## Reproduction

Run [gaussian.py](gaussian.py) in the gaussianx environment; the ground state is the last row of each table. Choose $a_{1,j}=(\prod_{l<j}X_l) Z_j$ and $a_{2,j}=-(\prod_{l<j} X_l) Y_j$. Then $H=i a_1^T M a_2$ with diagonal $h$ and subdiagonal $-J$. The upper-right block of $\Gamma_m$ is the negative orthogonal polar factor of $M$. The critical-chain formula $E_0=1-\csc[\pi/(4L+2)]$ in these units gives the same answer.

Run [spin.py](spin.py) separately with [the spin model at this revision](https://github.com/LionSR/FeedforwardTNS/tree/8a837320b1796069699335023ab1edc1dffe8462) installed. It imports `netketx`, not gaussianx. The private spin checkout is unnecessary for any deterministic calculation. The recorded runs used Python 3.14, JAX 0.12.1, [NetKet development](https://github.com/netket/netket/tree/d9ade7da1a38e628ecd6ad3f8f0d40683030cf3e) and one CPU device.

The model is one open string of bond dimension two with graph features (144 real parameters). NetKet chose parameter-space SR. Train for 120 steps with 256 draws per step, 32 chains, learning rate 0.02 and diagonal shift 0.05. Freeze parameters and start fresh chains with seed offset 100000. Discard 64 sweeps per chain and retain 8192 draws in total. Energy R-hat was 1.002–1.004 across the three runs.

## Finite temperature, deterministic half

~~~sh
python -B -m benchmarks.ising.gaussian --write
~~~

This writes [gibbs.csv](gibbs.csv) and [renyi.csv](renyi.csv) and prints the checks below; 5 s in total on a laptop CPU, of which a compiled table of 88 temperatures takes 0.6 ms (Gibbs) or 1.8 ms (Rényi). `--L`, `--J` and `--h` change the chain; the three parameters are columns of each record. Nothing is imported from the spin package.

**Conventions.** Every quantity is per site, in nats, with $k_B=1$: multiply energies and entropies by $L=8$ to compare with totals. $C_{zz}$ remains the average over the seven bonds. Both tables use the same grid for $\beta$ and $\beta_R$: 0 to 8 in steps of 0.1, then $8\sqrt2,16,\dots,64$, then $\infty$ (written `inf`). The two columns that diverge at an end of the grid are written as `-inf`.

**Trace sector.** With the Majorana operators above, $H=-\sum_k s_k\sigma_k$, where $s_k$ are the singular values of $M$ and $\sigma_k=\pm1$. The open chain has no boundary bond, so no string closes and no parity-dependent boundary condition appears: the $2^L$ sign patterns are the complete spin spectrum. All numbers are therefore the **full spin trace**, which is the fermion trace over both parities, $Z=\prod_k 2\cosh\beta s_k$. The states are symmetric under $\prod_j X_j$, so $\langle Z_j\rangle=0$. A fixed parity is a different ensemble, $Z_\pm=\tfrac12[\prod_k2\cosh\beta s_k\pm\prod_k2\sinh\beta s_k]$: its even-sector energy per site lies up to 0.0253 below the full trace (at $\beta=1.5$). Do not compare a parity-projected calculation with these tables.

**Gibbs state**, $\rho=e^{-\beta H}/Z$. Columns: `beta`, `energy`, `mx`, `zz`, `entropy` (von Neumann), `free_energy` $=e-s/\beta$, and `renyi2` $=-\ln\operatorname{tr}\rho^2/L$ of the same state, which is the entropy a sampled purity estimator returns.

| $\beta$ | $E/L$ | $m_x$ | $C_{zz}$ | $S/L$ | $F/L$ | $S_2/L$ |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0.693147 | $-\infty$ | 0.693147 |
| 0.5 | −0.767206 | 0.412667 | 0.405188 | 0.520711 | −1.808628 | 0.431104 |
| 1 | −1.067310 | 0.583902 | 0.552466 | 0.310214 | −1.377524 | 0.228369 |
| 2 | −1.190580 | 0.671346 | 0.593410 | 0.145519 | −1.263339 | 0.106991 |
| 4 | −1.219268 | 0.712657 | 0.578984 | 0.069295 | −1.236591 | 0.048399 |
| 8 | −1.227433 | 0.738920 | 0.558301 | 0.024865 | −1.230542 | 0.012421 |
| $\infty$ | −1.229744 | 0.747924 | 0.550652 | 0 | −1.229744 | 0 |

**Rényi-2 ensemble.** The spin package (read at [46a208a4](https://github.com/LionSR/FeedforwardTNS/tree/46a208a4), `netketx.experiment.Renyi(beta)` and `examples/spin_sbs --beta-r`) minimizes $\beta_R\operatorname{tr}(\rho H)-S_2(\rho)$ over normalized $\rho$, with $S_2=-\ln\operatorname{tr}\rho^2$ and total energy and entropy. The exact minimizer is not a Gibbs state: stationarity gives

$$
\rho=\frac{(E_c-H)_+}{\operatorname{tr}(E_c-H)_+},\qquad E_c-\operatorname{tr}(\rho H)=\frac{2}{\beta_R}.
$$

It is **not** $\rho^2\propto e^{-\beta_R H}$; that state is the Gibbs state at $\beta=\beta_R/2$ and can be read from the Gibbs table. On the lowest $m$ levels the cutoff $E_c$ solves a quadratic, so every stationary point is one of $2\cdot2^L$ candidates and the one of lowest free energy is taken; no root search and no iteration is involved. Columns: `beta_r`, `energy`, `mx`, `zz`, `renyi2`, `free_energy` $=\beta_R e-s_2$ (the spin package's `FreeEnergy` divided by $L$), `support` (number of eigenstates of nonzero weight), then the Gibbs state **of the same energy density**: its `beta_gibbs`, `mx_gibbs`, `zz_gibbs` and `renyi2_gibbs`.

| $\beta_R$ | $E/L$ | $m_x$ | $C_{zz}$ | $S_2/L$ | support | Gibbs $\beta$ | Gibbs $m_x$ | Gibbs $C_{zz}$ | Gibbs $S_2/L$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0.693147 | 256 | 0 | 0 | 0 | 0.693147 |
| 0.5 | −0.711766 | 0.380129 | 0.379014 | 0.501500 | 87 | 0.448226 | 0.382273 | 0.376564 | 0.463195 |
| 1 | −1.113449 | 0.601264 | 0.585354 | 0.218029 | 9 | 1.184859 | 0.613024 | 0.571914 | 0.189669 |
| 2 | −1.205266 | 0.671799 | 0.609676 | 0.094148 | 3 | 2.533038 | 0.687882 | 0.591297 | 0.083019 |
| 4 | −1.216844 | 0.697288 | 0.593778 | 0.064450 | 2 | 3.568431 | 0.707052 | 0.582620 | 0.056095 |
| 5.4 | −1.227889 | 0.740644 | 0.556852 | 0.010038 | 2 | 8.613919 | 0.740678 | 0.556813 | 0.009998 |
| ≥ 5.5 | −1.229744 | 0.747924 | 0.550652 | 0 | 1 | $\infty$ | 0.747924 | 0.550652 | 0 |

Three properties of this ensemble matter for the comparison. First, it is exactly the ground state once $2/\beta_R$ is below the gap $2s_{\min}=0.369073$, that is for $\beta_R\ge5.418976$: a scan beyond that value tests only the ground state. Second, at equal energy density it differs from the Gibbs state by at most $-0.0206$ in $m_x$ and $+0.0235$ in $C_{zz}$ (both at $\beta_R=2.2$, $E/L=-1.211570$), and its $S_2/L$ is larger by up to 0.0440, as it must be. A sampled result has to resolve these differences before it can distinguish the ensembles. Third, with eight sites the support shrinks to a few levels quickly (nine at $\beta_R=1$), so the curve is only piecewise smooth: its functional form changes wherever a level leaves the support. On this grid the energy and the support decrease monotonically with $\beta_R$.

**Checks**, largest absolute deviation over the grid, printed by the command:

| Check | Deviation |
|---|---:|
| Both ensembles at $\beta=0$ against the identity: $E=m_x=C_{zz}=0$, $S/L=S_2/L=\ln2$ | 0 |
| Both ensembles at $\beta=\infty$ against the polar factor of $M$ (`gaussianx.gaussian.fermions.bipartite_ground_state`) | $6.7\times10^{-16}$ |
| $E_0$ against $1-\csc[\pi/(4L+2)]$ | $2.2\times10^{-16}$ |
| Gibbs: modes against the $2^8$ spin-matrix Gibbs state, 86 finite $\beta>0$, five observables | $2.1\times10^{-15}$ |
| Rényi: modes against $(E_c-H)_+$ built from the spin matrices | $1.7\times10^{-15}$ |
| Rényi: free energy per site against an L-BFGS minimization over all 256 spectral weights, $\beta_R=0.5,1,2,4$ (largest gradient $3.3\times10^{-10}$) | $8.9\times10^{-16}$ |
| Energy of the matched Gibbs state against the Rényi energy | $5.6\times10^{-16}$ |
| Even-parity energy: modes against the projected spin trace | $1.3\times10^{-15}$ |

The first three use no many-body matrix. The spin matrices are $256\times256$ and serve only as a check; the same checks pass at $L=2$, 5 and 10 with $h=0.7$. The L-BFGS check assumes that the minimizer commutes with $H$ (dephasing in the eigenbasis keeps the energy and cannot lower $S_2$) and starts from the identity only.

**Limitations.**

- At $\beta_R=\infty$ a unique ground state is assumed. A degenerate ground level would need its multiplicity as the support.
- `beta_gibbs` is poorly conditioned near the ground state, where the Gibbs energy is exponentially flat in $\beta$; the matched observables are not.
- The spin package's `Ising` problem at 46a208a4 is $+J\sum ZZ-h\sum X$. Use $J=-1$ there, as [spin.py](spin.py) does, or flip the sign of $C_{zz}$; energies and $m_x$ of the open chain do not depend on that sign.
- Its `ImaginaryTime` objective targets the Gibbs state, to be compared with `gibbs.csv`; its `Entropy` is $S_2$, the `renyi2` column.

## Open, blocked on [FeedforwardTNS#13](https://github.com/LionSR/FeedforwardTNS/issues/13)

- No finite-temperature record exists from the spin package for this chain; its recorded thermal runs are $3\times3$ and $4\times4$ squares. No VMC was run here.
- Hence no matched-energy comparison with sampling errors, no interpolation uncertainty, no separation of variational and estimator errors, and no common figure. The exact ensemble difference above is the deterministic part of that separation. For a sampled energy between grid points, interpolate the stored columns in `energy`; the grid spacing of 0.1 is the only interpolation involved on this side.
- [spin.py](spin.py) is still the ground-state script pinned to the revision above, which predates `netketx.experiment`. Re-pin it when the thermal half is added.
