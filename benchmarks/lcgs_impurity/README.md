# Quantum Impurity LCGS: Boutin–Bauer Optimization, Rényi-2 Entropy, and Two-Channel Kondo

- **Target:** Boutin & Bauer (`arXiv:2105.01088`, PRR 3, 033188 (2021)) `GaussianSum[SpinSlater]` benchmarks for the Single-Impurity Anderson Model (SIAM) and symmetric Two-Channel Kondo (2CK) model.
- **Key result:** Matches 6-site Fock ED to $2.98\times 10^{-7}$ (SIAM, $M = 12$) and $5.49\times 10^{-6}$ (2CK, $M = 16$), achieves $\delta_H^2 = 5.89\times 10^{-6}$ and $\Sigma(L-1) = 3.67\times 10^{-7}$ on $L = 16$ SIAM ($U/\Gamma = 5, M = 8$), and brackets the 2CK sign reversal of $K_U(r=3)$ between $g = 0.50$ and $0.70$ on the five-point grid at $2L = 16, 60, 100$ (the finer $2L = 32$ scan places it between $0.60$ and $0.75$ depending on $r$).
- **Run the 26-point CPU suite, export CSVs, and plot** (~60 s from the repository root):

```sh
.venv/bin/python benchmarks/lcgs_impurity/run_boutin_bauer.py --suite quick
```

## Reproduction

- **Amplitude-preconditioned Riemannian minimization (`minimize_gaussian_sum(..., strategy="boutin_bauer")`):** Alternates exact generalized eigenproblems $H c = E S c$ with parallel decoupled orthogonal updates preconditioned by $w_\mu = 1/\sqrt{|c_\mu|^2 + \epsilon^2}$, using monotone backtracking and staged rank growth.
- **Subsystem Rényi-2 entanglement entropy (`observable.entanglement.gaussian_sum_renyi2_entropy`):** Evaluates the division-free two-copy fermionic SWAP determinant in nats directly on Gaussian branches without a $2^N$ Fock basis, staying exact across orthogonal branch pairs ($S_{\alpha\beta} = 0$).
- **Spin-exchange operator and correlations (`operator.fermion_spin_exchange_word`, `observable.spin_spin_correlations`):** Performs one-pass $O(N^2)$-memory contractions verified against dense Fock ED to $< 10^{-13}$.
- **Files:** [run_boutin_bauer.py](run_boutin_bauer.py) (`gaussianx.experiment` typed driver with `Config`/`Choice`/`Resources`/`cache_or_run`/`records`/`run_cli`, zero `argparse`), [fig1_boutin_bauer_impurity.pdf](fig1_boutin_bauer_impurity.pdf) (2×2 figure via `gaussianx.plotting.style()` and `savefig()`), and tables [siam_convergence.csv](siam_convergence.csv), [siam_entropy.csv](siam_entropy.csv), [two_channel_kondo.csv](two_channel_kondo.csv), [ed_verification.csv](ed_verification.csv), and [hpc_summary.csv](hpc_summary.csv) covering the CPU suite and GPU large-bath runs ($L = 60, 100$ SIAM and $2L = 60, 100$ 2CK).

```sh
# Re-export CSVs and re-render fig1_boutin_bauer_impurity.pdf from cached runs (~1.5 s)
.venv/bin/python benchmarks/lcgs_impurity/run_boutin_bauer.py --suite plot

# Large-bath HPC sweep (SIAM L=60, 100 up to M=16; 2CK 2L=60, 100 at M=24)
.venv/bin/python benchmarks/lcgs_impurity/run_boutin_bauer.py --suite hpc

# Inspect cached content-addressed runs from the terminal
.venv/bin/python -m gaussianx.experiment list --root benchmarks/lcgs_impurity/runs
```

## 1. Single-Impurity Anderson Model (SIAM)

On an open chain of $L$ sites at half filling ($N_\downarrow = N_\uparrow = L/2$, `arXiv:2105.01088` Sec. IV.A), the particle-hole symmetric SIAM Hamiltonian is

$$
H_{\mathrm{SIAM}} = -t' \sum_\sigma \left(c_{0\sigma}^\dagger c_{1\sigma} + \mathrm{H.c.}\right)
- t \sum_{x=1}^{L-2} \sum_\sigma \left(c_{x\sigma}^\dagger c_{x+1,\sigma} + \mathrm{H.c.}\right)
+ U \left(n_{0\uparrow} - \tfrac{1}{2}\right)\left(n_{0\downarrow} - \tfrac{1}{2}\right),
$$

with hybridization width $\Gamma = (t')^2 / t$, exact total Hamiltonian variance $\delta_H^2 = \langle H^2\rangle - \langle H\rangle^2$ (`operator.contraction.energy_variance`), and integrated Kondo screening cloud $\Sigma(x) = 1 + \sum_{r=1}^{x} \langle \mathbf{S}_0 \cdot \mathbf{S}_r\rangle / \langle \mathbf{S}_0^2\rangle$ ($\Sigma(L-1) \to 0$ for an exact spin singlet).

### Rank convergence at $L = 16$, $U = t = 1$, $U/\Gamma = 5$ ([siam_convergence.csv](siam_convergence.csv))

| Method | $M$ | $E_{\mathrm{total}}$ | $\delta_H^2$ | $\Sigma(L-1)$ | Eff. rank |
|---|---:|---:|---:|---:|---:|
| `boutin_bauer` | 1 | $-19.0590535$ | $3.35\times 10^{-2}$ | $3.14\times 10^{-1}$ | 1 |
| `boutin_bauer` | 2 | $-19.1127986$ | $5.30\times 10^{-4}$ | $1.20\times 10^{-4}$ | 2 |
| `boutin_bauer` | 4 | $-19.1130592$ | $8.59\times 10^{-5}$ | $1.82\times 10^{-5}$ | 4 |
| `boutin_bauer` | 8 | $-19.1131028$ | $5.89\times 10^{-6}$ | $3.67\times 10^{-7}$ | 8 |
| `greedy_fed` + `varpro` | 1 | $-19.0590535$ | $3.35\times 10^{-2}$ | $3.14\times 10^{-1}$ | 1 |
| `greedy_fed` + `varpro` | 2 | $-19.1127820$ | $5.65\times 10^{-4}$ | $8.19\times 10^{-5}$ | 2 |
| `greedy_fed` + `varpro` | 4 | $-19.1127840$ | $5.61\times 10^{-4}$ | $8.61\times 10^{-5}$ | 4 |
| `greedy_fed` + `varpro` | 8 | $-19.1127859$ | $5.57\times 10^{-4}$ | $9.02\times 10^{-5}$ | 8 |

### Impurity Rényi-2 entanglement entropy ($L = 16, U = t = 1, M = 8$, [siam_entropy.csv](siam_entropy.csv))

For subsystem $A(l) = \{0, 1, \dots, l\}$, the uniform-filtered impurity contribution $S_{\mathrm{imp}}(l) = S_{2,U}^{\mathrm{SIAM}}(l) - S_{2,U}^{(0)}(l)$ (in nats, bounded by $\ln 2 \approx 0.6931$ nats for a Kondo singlet) approaches $\ln 2$ at small $l$ as $U/\Gamma$ moves into the local-moment regime and decays over the Kondo screening length $\xi_K$:

| $U/\Gamma$ | $S_{\mathrm{imp}}(l=1)$ (nats) | $S_{\mathrm{imp}}(l=4)$ (nats) | $S_{\mathrm{imp}}(l=8)$ (nats) | $\Sigma(L-1)$ |
|---:|---:|---:|---:|---:|
| 5 | $0.3935$ | $0.2244$ | $0.0669$ | $5.37\times 10^{-7}$ |
| 10 | $0.5352$ | $0.3273$ | $0.1156$ | $6.25\times 10^{-6}$ |
| 20 | $0.6151$ | $0.4044$ | $0.1591$ | $8.25\times 10^{-6}$ |

## 2. Symmetric Two-Channel Kondo (2CK) model

Following `arXiv:2105.01088` Sec. IV.B (Eqs. (20)–(22)), the closed-ring $2L$-site symmetric 2CK model couples impurity site $0$ to two symmetric channels of length $L - 1$ sharing a far boundary site $L$, with hopping $t = 0.5$ and antiferromagnetic exchange $J = 4 t g$ (`operator.fermion_spin_exchange_word`):

$$
H_{\mathrm{2CK}} = -t \sum_{\alpha=1,2}\sum_{x=1}^{L-1}\sum_\sigma \left(c_{\alpha,x,\sigma}^\dagger c_{\alpha,x+1,\sigma} + \mathrm{H.c.}\right)
+ J\,\mathbf{S}_0 \cdot \left(\mathbf{S}_{1,1} + \mathbf{S}_{2,1}\right).
$$

Because impurity charge $n_0 = 1$ commutes with $H_{\mathrm{2CK}}$, every `SpinSlater` branch is initialized in the $n_0 = 1$ sector, maintaining $\langle n_0\rangle = 1$ and $\mathrm{Var}(n_0) < 10^{-15}$ throughout optimization. The uniform component $K_U(r)$ of the channel-summed spin–spin correlator $K(r) = \langle \mathbf{S}_0 \cdot (\mathbf{S}_{1,r} + \mathbf{S}_{2,r})\rangle = -K_U(r) - (-1)^r K_{2k_F}(r)$ reverses sign between $g = 0.50$ and $g = 0.70$ on this grid ($2L = 16$, $M = 12$, [two_channel_kondo.csv](two_channel_kondo.csv)); the grid has no point between those two, so it does not locate the crossing more precisely:

| $g = J/(4t)$ | $J$ | $E_{\mathrm{total}}$ | $K_U(r=3)$ | $K_U(r=5)$ | $K_U(r=7)$ | $\mathrm{Var}(n_0)$ |
|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 0.50 | $-9.348389$ | $+0.04598$ | $+0.03425$ | $+0.02921$ | $0.0$ |
| 0.50 | 1.00 | $-9.685844$ | $+0.01151$ | $+0.00721$ | $+0.00495$ | $0.0$ |
| 0.70 | 1.40 | $-10.000382$ | $-0.00347$ | $-0.00107$ | $-0.00163$ | $0.0$ |
| 1.00 | 2.00 | $-10.506112$ | $-0.01600$ | $-0.00701$ | $-0.00622$ | $2.2\times 10^{-16}$ |
| 1.50 | 3.00 | $-11.394797$ | $-0.02658$ | $-0.01167$ | $-0.00980$ | $0.0$ |

## 3. Exact 6-site Fock-ED verification ($\dim = 400$, [ed_verification.csv](ed_verification.csv))

Both models are checked against exact diagonalization in the $(3_\downarrow, 3_\uparrow)$ sector ($\binom{6}{3}^2 = 400$): SIAM ($L = 6, U = 2, t' = 0.6$, $E_{\mathrm{ED}} = -6.95071934$) and symmetric 2CK ($2L = 6, t = 0.5, J = 1.0$, $E_{\mathrm{ED}} = -3.40273842$).

| Model | $M$ | $E_M$ | $E_M - E_{\mathrm{ED}}$ | $\max_r \vert C_M(r) - C_{\mathrm{ED}}(r)\vert $ |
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

## 4. Large-bath GPU scaling ($L = 60, 100$ SIAM and $2L = 60, 100$ 2CK, [hpc_summary.csv](hpc_summary.csv))

GPU runs extend the Boutin–Bauer `GaussianSum[SpinSlater]` solver to $L = 60$ and $L = 100$ sites in SIAM and to $2L = 60$ and $2L = 100$ sites in symmetric 2CK. Provenance: the suite is defined in `run_boutin_bauer.py --suite hpc` (26 points), but [hpc_summary.csv](hpc_summary.csv) was copied in from cluster runs whose run directories and logs are not in the repository, and no committed code writes this file, so its rows cannot be checked against run records here. It holds 21 of the 26 points: all ten 2CK points, all eight $L = 60$ SIAM points, and three of the eight $L = 100$ SIAM points ($U/\Gamma = 5$, $M = 1, 4, 8$). The $L = 100$, $U/\Gamma = 5$, $M = 16$ point and all four $L = 100$, $U/\Gamma = 10$ points are absent. During staged SIAM rank expansion ($M = 1 \to 4 \to 8 \to 16$), restricting orthogonal branch perturbations to an impurity-localized window of $\min(L, 16)$ sites leaves far-boundary bath orbitals untouched; this was introduced to avoid branch-overlap collapse at $L = 100$, but no $L = 100$, $M = 16$ row is saved to show the outcome.

### SIAM GPU convergence ($U = t = 1$)

| $L$ | $U/\Gamma$ | $M$ | $E_{\mathrm{total}}$ | $\delta_H^2$ | $\Sigma(L-1)$ | $S_{\mathrm{imp}}(l=1)$ (nats) |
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

### Symmetric 2CK GPU scaling ($t = 0.5$, $M = 24$)

Across $2L = 60$ and $2L = 100$ sites, the uniform spin–spin correlator $K_U(r = 3)$ changes sign between $g = 0.50$ and $g = 0.70$ at both bath sizes. The grid has no point between these, so the crossing is bracketed to $(0.50, 0.70)$ and not located at a specific $g^*$ (linear interpolation gives $0.66$ at both sizes). On the finer $2L = 32$ scan of `reproduce_2105_01088.py` the sign change lies between $0.70$ and $0.75$ at $r = 3$, between $0.65$ and $0.70$ at $r = 6$, and between $0.60$ and $0.65$ at $r = 10$:

| $g = J/(4t)$ | $E_{\mathrm{total}}$ ($2L = 60$) | $K_U(r=3)$ ($2L = 60$) | $E_{\mathrm{total}}$ ($2L = 100$) | $K_U(r=3)$ ($2L = 100$) |
|---:|---:|---:|---:|---:|
| 0.25 | $-37.335247$ | $+0.0305$ | $-62.795832$ | $+0.0288$ |
| 0.50 | $-37.665494$ | $+0.0097$ | $-63.124477$ | $+0.0096$ |
| 0.70 | $-37.978437$ | $-0.0024$ | $-63.437098$ | $-0.0023$ |
| 1.00 | $-38.485008$ | $-0.0131$ | $-63.943371$ | $-0.0128$ |
| 1.50 | $-39.373986$ | $-0.0217$ | $-64.832351$ | $-0.0212$ |
