# Quantum Impurity LCGS: Boutin–Bauer Optimization, Rényi-2 Entropy, and Two-Channel Kondo

Reproducible benchmarks of Boutin & Bauer's (`arXiv:2105.01088`, PRR 3, 033188 (2021)) linear combination of Gaussian states (`GaussianSum[SpinSlater]`) for quantum impurity models, exercising:

1. **Amplitude-preconditioned Riemannian LCGS minimization (`minimize_gaussian_sum(..., strategy="boutin_bauer")`)** — alternating exact generalized eigenproblems $H c = E S c$ and parallel decoupled orthogonal updates preconditioned by $w_\mu = 1 / \sqrt{|c_\mu|^2 + \epsilon^2}$ with monotone backtracking and gradual rank growth.
2. **Exact subsystem Rényi-2 entanglement entropy (`observable.gaussian_sum_renyi2_entropy`)** — division-free two-copy fermionic SWAP determinant formula in nats, exact through orthogonal branch pairs ($S_{\alpha\beta} = 0$) with no $2^N$ Fock basis.
3. **Reusable spin-exchange operator and one-pass spin-spin correlations (`operator.fermion_spin_exchange_word`, `observable.spin_spin_correlations`)** — $O(N^2)$-memory contractions verified against dense Fock ED to $< 10^{-13}$.

Files in this directory:

- [run_boutin_bauer.py](run_boutin_bauer.py): typed `vargaussx.experiment` driver (`Config`/`Choice`/`Resources`/`cache_or_run`/`records`/`run_cli`, zero `argparse`).
- [fig1_boutin_bauer_impurity.pdf](fig1_boutin_bauer_impurity.pdf): 2×2 summary figure generated with `vargaussx.plotting.style()` and `savepdf()`.
- [siam_convergence.csv](siam_convergence.csv), [siam_entropy.csv](siam_entropy.csv), [two_channel_kondo.csv](two_channel_kondo.csv), [ed_verification.csv](ed_verification.csv), [hpc_summary.csv](hpc_summary.csv): summary tables exported from the quick CPU suite and large-bath GPU (`L = 60, 100` SIAM, `2L = 60, 100` 2CK) runs.

## Reproduction

Run from the VarGaussX repository root:

```sh
# Execute all 26 quick CPU benchmark points (skips already-cached runs), export CSVs, and plot (~60 s)
.venv/bin/python benchmarks/lcgs_impurity/run_boutin_bauer.py --suite quick

# Re-export CSVs and re-render fig1_boutin_bauer_impurity.pdf from cached runs (~1.5 s)
.venv/bin/python benchmarks/lcgs_impurity/run_boutin_bauer.py --suite plot

# Large-bath HPC sweep (SIAM L=60, 100 up to M=16; 2CK 2L=60, 100 at M=24)
.venv/bin/python benchmarks/lcgs_impurity/run_boutin_bauer.py --suite hpc

# Inspect cached content-addressed runs from the terminal
.venv/bin/python -m vargaussx.experiment list --root benchmarks/lcgs_impurity/runs
```

## 1. Single-Impurity Anderson Model (SIAM)

Particle-hole symmetric open-chain SIAM of $L$ sites at half filling ($N_\downarrow = N_\uparrow = L/2$, `arXiv:2105.01088` Sec. IV.A):

$$
H_{\mathrm{SIAM}} = -t' \sum_\sigma \left(c_{0\sigma}^\dagger c_{1\sigma} + \mathrm{H.c.}\right)
- t \sum_{x=1}^{L-2} \sum_\sigma \left(c_{x\sigma}^\dagger c_{x+1,\sigma} + \mathrm{H.c.}\right)
+ U \left(n_{0\uparrow} - \tfrac{1}{2}\right)\left(n_{0\downarrow} - \tfrac{1}{2}\right),
$$

with hybridization width $\Gamma = (t')^2 / t$, exact total Hamiltonian variance $\delta_H^2 = \langle H^2\rangle - \langle H\rangle^2$ (`operator.contraction.energy_variance`), and integrated Kondo screening cloud $\Sigma(x) = 1 + \sum_{r=1}^{x} \langle \mathbf{S}_0 \cdot \mathbf{S}_r\rangle / \langle \mathbf{S}_0^2\rangle$ ($\Sigma(L-1) \to 0$ for an exact spin singlet).

### Rank Convergence at $L = 16$, $U = t = 1$, $U/\Gamma = 5$ ([siam_convergence.csv](siam_convergence.csv))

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

### Impurity Rényi-2 Entanglement Entropy ($L = 16, U = t = 1, M = 8$, [siam_entropy.csv](siam_entropy.csv))

For subsystem $A(l) = \{0, 1, \dots, l\}$, the uniform-filtered impurity contribution $S_{\mathrm{imp}}(l) = S_{2,U}^{\mathrm{SIAM}}(l) - S_{2,U}^{(0)}(l)$ (in nats, where $\ln 2 \approx 0.6931$ nats is the maximal Kondo singlet bound) rises toward $\ln 2$ at small $l$ as $U/\Gamma$ deepens into the local-moment regime and decays over the Kondo screening length $\xi_K$:

| $U/\Gamma$ | $S_{\mathrm{imp}}(l=1)$ (nats) | $S_{\mathrm{imp}}(l=4)$ (nats) | $S_{\mathrm{imp}}(l=8)$ (nats) | $\Sigma(L-1)$ |
|---:|---:|---:|---:|---:|
| 5 | $0.3935$ | $0.2244$ | $0.0669$ | $5.37\times 10^{-7}$ |
| 10 | $0.5352$ | $0.3273$ | $0.1156$ | $6.25\times 10^{-6}$ |
| 20 | $0.6151$ | $0.4044$ | $0.1591$ | $8.25\times 10^{-6}$ |

## 2. Symmetric Two-Channel Kondo (2CK) Model

Closed-ring symmetric 2CK geometry of $2L$ sites (`arXiv:2105.01088` Sec. IV.B, Eqs. (20)–(22)): impurity site $0$ coupled to two symmetric channels of length $L - 1$ sharing a far boundary site $L$ with hopping $t = 0.5$ and antiferromagnetic exchange $J = 4 t g$ (`operator.fermion_spin_exchange_word`):

$$
H_{\mathrm{2CK}} = -t \sum_{\alpha=1,2}\sum_{x=1}^{L-1}\sum_\sigma \left(c_{\alpha,x,\sigma}^\dagger c_{\alpha,x+1,\sigma} + \mathrm{H.c.}\right)
+ J\,\mathbf{S}_0 \cdot \left(\mathbf{S}_{1,1} + \mathbf{S}_{2,1}\right).
$$

Because impurity charge $n_0 = 1$ commutes with $H_{\mathrm{2CK}}$, every `SpinSlater` branch is initialized in the exact $n_0 = 1$ sector (preserving $\langle n_0\rangle = 1$ and $\operatorname{Var}(n_0) < 10^{-15}$ throughout optimization). The uniform component $K_U(r)$ of the channel-summed spin-spin correlation $K(r) = \langle \mathbf{S}_0 \cdot (\mathbf{S}_{1,r} + \mathbf{S}_{2,r})\rangle = -K_U(r) - (-1)^r K_{2k_F}(r)$ reverses sign across the intermediate-coupling non-Fermi-liquid fixed point $g^* \approx 0.7$ ($2L = 16$, $M = 12$, [two_channel_kondo.csv](two_channel_kondo.csv)):

| $g = J/(4t)$ | $J$ | $E_{\mathrm{total}}$ | $K_U(r=3)$ | $K_U(r=5)$ | $K_U(r=7)$ | $\operatorname{Var}(n_0)$ |
|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 0.50 | $-9.348389$ | $+0.04598$ | $+0.03425$ | $+0.02921$ | $0.0$ |
| 0.50 | 1.00 | $-9.685844$ | $+0.01151$ | $+0.00721$ | $+0.00495$ | $0.0$ |
| 0.70 | 1.40 | $-10.000382$ | $-0.00347$ | $-0.00107$ | $-0.00163$ | $0.0$ |
| 1.00 | 2.00 | $-10.506112$ | $-0.01600$ | $-0.00701$ | $-0.00622$ | $2.2\times 10^{-16}$ |
| 1.50 | 3.00 | $-11.394797$ | $-0.02658$ | $-0.01167$ | $-0.00980$ | $0.0$ |

## 3. Exact 6-Site Fock-ED Verification ($\dim = 400$, [ed_verification.csv](ed_verification.csv))

Direct validation against exact diagonalization in the $(3_\downarrow, 3_\uparrow)$ sector ($\binom{6}{3}^2 = 400$) for SIAM ($L = 6, U = 2, t' = 0.6$, $E_{\mathrm{ED}} = -6.95071934$) and symmetric 2CK ($2L = 6, t = 0.5, J = 1.0$, $E_{\mathrm{ED}} = -3.40273842$):

| Model | $M$ | $E_M$ | $E_M - E_{\mathrm{ED}}$ | $\max_r |C_M(r) - C_{\mathrm{ED}}(r)|$ |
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

## 4. Large-Bath GPU Scaling ($L = 60, 100$ SIAM and $2L = 60, 100$ 2CK, [hpc_summary.csv](hpc_summary.csv))

GPU runs extend the Boutin–Bauer `GaussianSum[SpinSlater]` solver to $L = 60$ and $L = 100$ sites in the SIAM and to $2L = 60$ and $2L = 100$ sites in the symmetric 2CK model (21 points in [hpc_summary.csv](hpc_summary.csv)). During staged SIAM rank expansion ($M = 1 \to 4 \to 8 \to 16$), restricting orthogonal branch perturbations to an impurity-localized window of $\min(L, 16)$ sites keeps bath orbitals near the far boundary unchanged, which prevents branch-overlap collapse at $L = 100$.

### SIAM GPU Convergence ($U = t = 1$)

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

### Symmetric 2CK GPU Scaling ($t = 0.5$, $M = 24$)

Across $2L = 60$ and $2L = 100$ sites, the uniform spin–spin correlator $K_U(r = 3)$ changes sign between $g = 0.50$ and $g = 0.70$, locating the intermediate-coupling non-Fermi-liquid fixed point near $g^* \approx 0.70$ independent of bath size:

| $g = J/(4t)$ | $E_{\mathrm{total}}$ ($2L = 60$) | $K_U(r=3)$ ($2L = 60$) | $E_{\mathrm{total}}$ ($2L = 100$) | $K_U(r=3)$ ($2L = 100$) |
|---:|---:|---:|---:|---:|
| 0.25 | $-37.335247$ | $+0.0305$ | $-62.795832$ | $+0.0288$ |
| 0.50 | $-37.665494$ | $+0.0097$ | $-63.124477$ | $+0.0096$ |
| 0.70 | $-37.978437$ | $-0.0024$ | $-63.437098$ | $-0.0023$ |
| 1.00 | $-38.485008$ | $-0.0131$ | $-63.943371$ | $-0.0128$ |
| 1.50 | $-39.373986$ | $-0.0217$ | $-64.832351$ | $-0.0212$ |
