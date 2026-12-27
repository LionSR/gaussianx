# Quantum impurities with sums of Slater determinants

- **Paper:** S. Boutin and B. Bauer, `arXiv:2105.01088`, Phys. Rev. Research **3**, 033188 (2021). The ground states of the single-impurity Anderson model (SIAM) and of the symmetric two-channel Kondo model (2CK) are approximated by sums of $M$ Slater determinants (`GaussianSum[SpinSlater]`).
- **Key result:** On 6 sites the energies agree with exact diagonalization within $2.98\times 10^{-7}$ (SIAM, $M = 12$) and $5.49\times 10^{-6}$ (2CK, $M = 16$). On 16 sites of the SIAM with $U/\Gamma = 5$, eight determinants reach the variance $\delta_H^2 = 5.89\times 10^{-6}$ and $\Sigma(L-1) = 3.67\times 10^{-7}$. In the 2CK, $K_U(r=3)$ changes sign between $g = 0.50$ and $0.70$ for $2L = 16, 60, 100$. The finer grid for $2L = 32$ places the change between $0.60$ and $0.75$ at $r = 3$ and at all $r \geq 6$.

## Files

- [reproduce_2105_01088.py](reproduce_2105_01088.py): Figs. 1–7 of the paper. The results are in `data_2105/`, and [figures_2105.py](figures_2105.py) draws them.
- [run_boutin_bauer.py](run_boutin_bauer.py): the small systems of sections 1 to 3, their tables and [fig1_boutin_bauer_impurity.pdf](fig1_boutin_bauer_impurity.pdf). With `--cluster` it computes the larger systems of section 4 instead.
- [impurity.py](impurity.py): what both scripts share, namely chains of minimizations, each of which starts from the state of the one before, and the correlations of the impurity spin.

```sh
# Calculations for this page (about 5 minutes), then its tables and figure
.venv/bin/python benchmarks/lcgs_impurity/run_boutin_bauer.py --workers 4
.venv/bin/python benchmarks/lcgs_impurity/run_boutin_bauer.py --stage collect

# Figs. 1-7 of the paper on 32 to 80 sites (about 9 minutes); `--cluster` selects the larger sizes
.venv/bin/python benchmarks/lcgs_impurity/reproduce_2105_01088.py --workers 4
.venv/bin/python benchmarks/lcgs_impurity/reproduce_2105_01088.py --stage collect
```

Finished calculations are kept in `runs/`, so a repeated command only computes what is missing. `--stage plot` draws the figures from the stored tables and data files.

## Method

- **Minimization**, `minimize_gaussian_sum(..., strategy="boutin_bauer")`: the coefficients solve $H c = E S c$ at every step, and the orbitals of all determinants move together. The step of determinant $\mu$ is scaled by $1/\sqrt{|c_\mu|^2 + \epsilon^2}$, because its gradient is proportional to its coefficient.
- **Growth:** the second determinant is the first one with exchanged spins. Every further one is a copy of the determinant with the largest coefficient, rotated at random on the first 16 sites, followed by its own copy with exchanged spins. In Figs. 1–3 only rotated copies are added, as in the paper.
- **Rényi-2 entropy**, `observable.entanglement.gaussian_sum_renyi2_profile`: determinants for two copies of the state give the exact value without a Fock basis, also for orthogonal determinants.
- **Correlations**, `operator.contraction.spin_spin_correlations`: exact contractions in $O(N^2)$ memory.

## Stored results and present code

The tables on this page and the data of Figs. 4–7 were computed before the minimization used L-BFGS steps, and the rows `greedy_fed` + `varpro` also before the growth with `strategy="greedy_fed"` was repaired, which used to stop at rank 2. They are kept because the benchmark pages quote them. The present code gives:

| Quantity | Stored | Present code |
|---|---:|---:|
| SIAM, $L = 16$, $U/\Gamma = 5$, `boutin_bauer`: $\delta_H^2$ at $M = 4$ and $8$ | $8.6\times 10^{-5}$, $5.9\times 10^{-6}$ | $3.7\times 10^{-6}$, $6.8\times 10^{-7}$ |
| The same with `greedy_fed` + `varpro` | $5.6\times 10^{-4}$, $5.6\times 10^{-4}$ | $7.2\times 10^{-6}$, $1.4\times 10^{-6}$ |
| SIAM, $L = 6$: energy error at $M = 12$ | $2.98\times 10^{-7}$ | $5.9\times 10^{-10}$ |
| 2CK, $2L = 6$: energy error at $M = 16$ | $5.49\times 10^{-6}$ | $3.6\times 10^{-7}$ |

The entropies and correlations in the tables change by at most $2.5\times 10^{-3}$. In Figs. 4–7 the energies change by at most $2.4\times 10^{-3}$ and the lengths of the scaling collapses by at most 8%. In Figs. 1–3 on 40 sites the extrapolated energy changes by $2.4\times 10^{-7}$.

## 1. Single-impurity Anderson model

An open chain of $L$ sites at half filling, $N_\downarrow = N_\uparrow = L/2$, with the impurity on site 0 (Eqs. 19 and 20 of the paper, at the particle–hole symmetric point):

$$
H_{\mathrm{SIAM}} = -t' \sum_\sigma \left(c_{0\sigma}^\dagger c_{1\sigma} + \mathrm{H.c.}\right) -
t \sum_{x=1}^{L-2} \sum_\sigma \left(c_{x\sigma}^\dagger c_{x+1,\sigma} + \mathrm{H.c.}\right) -
\frac{U}{2}\thinspace n_0 + U n_{0\uparrow} n_{0\downarrow},
\qquad \Gamma = \frac{t'^2}{t}.
$$

The tables contain total energies, the variance $\delta_H^2 = \langle H^2\rangle - \langle H\rangle^2$ and the screening cloud $\Sigma(x) = 1 + \sum_{r=1}^{x} \langle \mathbf{S}_0 \cdot \mathbf{S}_r\rangle / \langle \mathbf{S}_0^2\rangle$ (Eq. 24). In a spin singlet $\Sigma(L-1) = 0$.

### Convergence with the rank for $L = 16$, $U = t = 1$, $U/\Gamma = 5$ ([siam_convergence.csv](siam_convergence.csv))

The complete screening clouds of `boutin_bauer` are in [siam_screening.csv](siam_screening.csv).

| Method | $M$ | $E_{\mathrm{total}}$ | $\delta_H^2$ | $\Sigma(L-1)$ |
|---|---:|---:|---:|---:|
| `boutin_bauer` | 1 | $-19.0590535$ | $3.35\times 10^{-2}$ | $3.14\times 10^{-1}$ |
| `boutin_bauer` | 2 | $-19.1127986$ | $5.30\times 10^{-4}$ | $1.20\times 10^{-4}$ |
| `boutin_bauer` | 4 | $-19.1130592$ | $8.59\times 10^{-5}$ | $1.82\times 10^{-5}$ |
| `boutin_bauer` | 8 | $-19.1131028$ | $5.89\times 10^{-6}$ | $3.67\times 10^{-7}$ |
| `greedy_fed` + `varpro` | 1 | $-19.0590535$ | $3.35\times 10^{-2}$ | $3.14\times 10^{-1}$ |
| `greedy_fed` + `varpro` | 2 | $-19.1127820$ | $5.65\times 10^{-4}$ | $8.19\times 10^{-5}$ |
| `greedy_fed` + `varpro` | 4 | $-19.1127840$ | $5.61\times 10^{-4}$ | $8.61\times 10^{-5}$ |
| `greedy_fed` + `varpro` | 8 | $-19.1127859$ | $5.57\times 10^{-4}$ | $9.02\times 10^{-5}$ |

### Rényi-2 entropy due to the impurity for $L = 16$, $U = t = 1$, $M = 8$ ([siam_entropy.csv](siam_entropy.csv))

The subsystem contains the impurity and the next $l$ sites. $S_{\mathrm{imp}}(l)$ is the uniform part of its entropy minus that of $l$ sites of an open chain (Eq. 29), in nats. The impurity spin contributes at most $\ln 2 \approx 0.6931$. Close to the impurity, $S_{\mathrm{imp}}$ approaches this value as $U/\Gamma$ grows, and it decays over the Kondo length:

| $U/\Gamma$ | $S_{\mathrm{imp}}(1)$ | $S_{\mathrm{imp}}(4)$ | $S_{\mathrm{imp}}(8)$ |
|---:|---:|---:|---:|
| 5 | $0.3935$ | $0.2244$ | $0.0669$ |
| 10 | $0.5352$ | $0.3273$ | $0.1156$ |
| 20 | $0.6151$ | $0.4044$ | $0.1591$ |

## 2. Symmetric two-channel Kondo model

A ring of $2L$ sites (Eqs. 31–33 of the paper): the impurity spin on site 0 couples to the first site of two channels with $L - 1$ sites each, and both channels end at the same additional site. The hopping is $t = 0.5$ and the exchange is $J = 4 t g$ (`operator.fermion_spin_exchange_word`):

$$
H_{\mathrm{2CK}} = -t \sum_{\alpha=1,2}\sum_{x=1}^{L-1}\sum_\sigma \left(c_{\alpha,x,\sigma}^\dagger c_{\alpha,x+1,\sigma} + \mathrm{H.c.}\right) +
J\thinspace\mathbf{S}_0 \cdot \left(\mathbf{S}_{1,1} + \mathbf{S}_{2,1}\right).
$$

The occupation $n_0 = 1$ of the impurity is conserved. Every determinant starts with it, and the stored states have $\langle (n_0 - 1)^2 \rangle < 10^{-15}$.

The impurity spin has the correlations $K(r) = \langle \mathbf S_0 \cdot (\mathbf S_{1,r} + \mathbf S_{2,r})\rangle$ with both channels (Eq. 34). They consist of the uniform part $-K_U(r)$ and a part that alternates in sign. $K_U$ changes sign between $g = 0.50$ and $0.70$. The grid has no point in between, so it does not locate the change more precisely ($2L = 16$, $M = 12$, [two_channel_kondo.csv](two_channel_kondo.csv)):

| $g = J/(4t)$ | $J$ | $E_{\mathrm{total}}$ | $K_U(r=3)$ | $K_U(r=5)$ | $K_U(r=7)$ |
|---:|---:|---:|---:|---:|---:|
| 0.25 | 0.50 | $-9.348389$ | $+0.04598$ | $+0.03425$ | $+0.02921$ |
| 0.50 | 1.00 | $-9.685844$ | $+0.01151$ | $+0.00721$ | $+0.00495$ |
| 0.70 | 1.40 | $-10.000382$ | $-0.00347$ | $-0.00107$ | $-0.00163$ |
| 1.00 | 2.00 | $-10.506112$ | $-0.01600$ | $-0.00701$ | $-0.00622$ |
| 1.50 | 3.00 | $-11.394797$ | $-0.02658$ | $-0.01167$ | $-0.00980$ |

## 3. Exact diagonalization on 6 sites ([ed_verification.csv](ed_verification.csv))

Both models are compared with exact diagonalization for three electrons of each spin ($\binom{6}{3}^2 = 400$ states): the SIAM with $U = 2$, $t' = 0.6$ ($E_{\mathrm{ED}} = -6.95071934$) and the 2CK with $t = 0.5$, $J = 1.0$ ($E_{\mathrm{ED}} = -3.40273842$).

| Model | $M$ | $E_M$ | $E_M - E_{\mathrm{ED}}$ | $\max_r \vert C_M(r) - C_{\mathrm{ED}}(r)\vert$ |
|---|---:|---:|---:|---:|
| SIAM ($L=6$) | 1 | $-6.83571487$ | $1.15\times 10^{-1}$ | $1.23\times 10^{-1}$ |
| SIAM ($L=6$) | 2 | $-6.95055668$ | $1.63\times 10^{-4}$ | $2.41\times 10^{-3}$ |
| SIAM ($L=6$) | 4 | $-6.95067993$ | $3.94\times 10^{-5}$ | $1.97\times 10^{-4}$ |
| SIAM ($L=6$) | 8 | $-6.95071843$ | $9.05\times 10^{-7}$ | $3.22\times 10^{-5}$ |
| SIAM ($L=6$) | 12 | $-6.95071904$ | $2.98\times 10^{-7}$ | $1.43\times 10^{-5}$ |
| 2CK ($2L=6$) | 2 | $-3.35000020$ | $5.27\times 10^{-2}$ | $4.50\times 10^{-2}$ |
| 2CK ($2L=6$) | 4 | $-3.40034013$ | $2.40\times 10^{-3}$ | $5.47\times 10^{-3}$ |
| 2CK ($2L=6$) | 8 | $-3.40267793$ | $6.05\times 10^{-5}$ | $4.35\times 10^{-4}$ |
| 2CK ($2L=6$) | 12 | $-3.40271201$ | $2.64\times 10^{-5}$ | $6.92\times 10^{-5}$ |
| 2CK ($2L=6$) | 16 | $-3.40273293$ | $5.49\times 10^{-6}$ | $3.54\times 10^{-5}$ |

## 4. Larger systems ([hpc_summary.csv](hpc_summary.csv))

`run_boutin_bauer.py --cluster` computes 30 points on 60 and 100 sites, and with `--stage collect` it writes [hpc_summary.csv](hpc_summary.csv): the SIAM with $U/\Gamma = 5$ and $10$ and up to 16 determinants, and the 2CK with 24 determinants at five couplings. The stored file comes from earlier runs on GPUs whose records are not in the repository. It has 21 rows. Of the SIAM it lacks the points with $M = 2$ and, for $L = 100$, all except $U/\Gamma = 5$ with $M = 1, 4, 8$. With the present code the energies of the SIAM with $M \geq 4$ are lower than the stored ones by $2.3\times 10^{-5}$ to $9.1\times 10^{-4}$, and 16 determinants reach variances between $0.6\times 10^{-6}$ and $1.5\times 10^{-6}$. The energies of the 2CK are lower by $1.6\times 10^{-4}$ to $3.9\times 10^{-3}$. The exception is $2L = 100$ with $g = 1$, which has not converged after 350 steps and ends $8.6\times 10^{-4}$ above the stored energy. $K_U(r=3)$ changes by at most $5\times 10^{-4}$.

### Anderson model ($U = t = 1$)

| $L$ | $U/\Gamma$ | $M$ | $E_{\mathrm{total}}$ | $\delta_H^2$ | $\Sigma(L-1)$ | $S_{\mathrm{imp}}(1)$ |
|---:|---:|---:|---:|---:|---:|---:|
| 60 | 5 | 1 | $-75.0864649$ | $1.76\times 10^{-2}$ | $5.04\times 10^{-1}$ | — |
| 60 | 5 | 4 | $-75.1279789$ | $1.09\times 10^{-3}$ | $4.86\times 10^{-4}$ | — |
| 60 | 5 | 8 | $-75.1287593$ | $1.52\times 10^{-4}$ | $2.25\times 10^{-5}$ | — |
| 60 | 5 | 16 | $-75.1288824$ | $4.81\times 10^{-5}$ | $7.90\times 10^{-6}$ | $0.4611$ |
| 60 | 10 | 1 | $-74.9769254$ | $3.61\times 10^{-3}$ | $6.26\times 10^{-1}$ | — |
| 60 | 10 | 4 | $-74.9975142$ | $7.89\times 10^{-4}$ | $7.81\times 10^{-4}$ | — |
| 60 | 10 | 8 | $-74.9982543$ | $1.42\times 10^{-4}$ | $2.52\times 10^{-5}$ | — |
| 60 | 10 | 16 | $-74.9983519$ | $3.70\times 10^{-5}$ | $9.10\times 10^{-6}$ | $0.6301$ |
| 100 | 5 | 1 | $-126.0171712$ | $1.59\times 10^{-2}$ | $5.31\times 10^{-1}$ | — |
| 100 | 5 | 4 | $-126.0561529$ | $2.52\times 10^{-4}$ | $8.01\times 10^{-5}$ | — |
| 100 | 5 | 8 | $-126.0563692$ | $1.00\times 10^{-4}$ | $2.23\times 10^{-5}$ | — |

### Two-channel Kondo model ($t = 0.5$, $M = 24$)

$K_U(r = 3)$ changes sign between $g = 0.50$ and $0.70$ for both sizes, and linear interpolation gives $0.66$. On the finer grid of `reproduce_2105_01088.py` for $2L = 32$ the change lies between $0.70$ and $0.75$ at $r = 3$, between $0.65$ and $0.70$ at $r = 6$, and between $0.60$ and $0.65$ at $r = 10$. At $r = 4$ and $5$ the interpolation that separates $K_U$ from the alternating part includes the sites $r = 1$ and $2$ next to the impurity, so the sign there says little.

| $g = J/(4t)$ | $E_{\mathrm{total}}$ ($2L = 60$) | $K_U(r=3)$ ($2L = 60$) | $E_{\mathrm{total}}$ ($2L = 100$) | $K_U(r=3)$ ($2L = 100$) |
|---:|---:|---:|---:|---:|
| 0.25 | $-37.335247$ | $+0.0305$ | $-62.795832$ | $+0.0288$ |
| 0.50 | $-37.665494$ | $+0.0097$ | $-63.124477$ | $+0.0096$ |
| 0.70 | $-37.978437$ | $-0.0024$ | $-63.437098$ | $-0.0023$ |
| 1.00 | $-38.485008$ | $-0.0131$ | $-63.943371$ | $-0.0128$ |
| 1.50 | $-39.373986$ | $-0.0217$ | $-64.832351$ | $-0.0212$ |
