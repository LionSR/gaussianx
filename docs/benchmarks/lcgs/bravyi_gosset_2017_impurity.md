# Complexity of Quantum Impurity Problems: Gaussian Rank and Bath Compression (arXiv:1609.00735)

<div class="bench-meta" markdown="1">
**Paper:** S. Bravyi and D. Gosset, *Complexity of quantum impurity problems*, Commun. Math. Phys. **356**, 451–500 (2017), [arXiv:1609.00735](https://arxiv.org/abs/1609.00735).

**gaussianx modules:** `gaussianx.observable.non_gaussianity` (`bath_natural_orbitals`, `majorana_bath_excitation_spectrum`, `fock_non_gaussianity_diagnostics`), `gaussianx.models.impurity_rank` (`zolotarev_sqrt_params`, `zolotarev_sqrt_eval`, `zolotarev_sqrt_error`, `newman_sqrt_eval`, `critical_majorana_impurity_hamiltonian`, `critical_majorana_free_hfb_ket`, `siam_chain_hamiltonian`, `compressed_impurity_fock_energy`, `bravyi_gosset_impurity_benchmark`), `gaussianx.vqs.GaussianSum` (`HFBKet`, `SpinSlater`), `gaussianx.minimizers.minimize_gaussian_sum` (`boutin_bauer`, `varpro`), `gaussianx.fock.FermionFock` · **Benchmark script:** [benchmarks/bravyi_gosset/reproduce_1609_00735.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/bravyi_gosset/reproduce_1609_00735.py)

**Coverage (`arXiv:1609.00735`):** **3** total published items · **2 / 2** numerical figures (`Fig. 1`, `Fig. 2`) + **1 / 1** numerical table (`Table Eq. (72)`) reproduced 1-to-1 at full published scale ($n = 8 \dots 40$) · **0** schematics excluded · plus **1** constructive bath-compression & rank-convergence benchmark figure.

**Compute:** 20-core Apple Silicon (ARM64) CPU workstation in JAX `float64` · Initial suite `1,530.3 s` (Fig. 1 `2.25 s`, Fig. 2 & Table Eq. (72) `1,070.0 s`, Fig. 3 bath compression & rank convergence `458.0 s`) plus `1,489.1 s` targeted `varpro` polish on large-$n$ Fig. 2 points · Peak RSS `12,547.6 MB`.
</div>

## Coverage Ledger

**Totals for `arXiv:1609.00735`:** 2 numerical figures and 1 numerical table reproduced 1-to-1 at full published scale (out of 3 published items), 0 schematics excluded, plus 1 constructive Theorem 2 / Corollary 1 bath-compression and `GaussianSum` rank-convergence figure.

| Published item | Type | Reproduction scale & scope | Status | Benchmark section |
|---|---|---|---|---|
| Fig. 1 (`square_root_plot.pdf`) | Numerical (Zolotarev rational $\sqrt{x}$ relative error $r(\omega, d)$ on $[\omega, 1]$) | Full scale ($d \in \{4, 6, 8, 10, 12\}$, $\omega \in [10^{-6}, 10^{-2}]$; exact $m = \mu^2$, MATLAB $m = \mu$, and Newman $d = 12$) | Reproduced (1-to-1) | [Figure 1](#figure-1-zolotarev-rational-square-root-approximation) |
| Fig. 2 (`variational_data.pdf`) | Numerical (critical Majorana-chain impurity $\chi = 1, 2$ variational gaps across $n = 8 \dots 40$) | Full published scale ($n = 8, 12, \dots, 40$, $U \in \{1, 8, 64\}$, `GaussianSum[HFBKet]` $\chi = 1, 2, 3$ + exact $n = 8$ ED) | Reproduced (1-to-1) | [Figure 2](#figure-2-critical-majorana-chain-impurity-gaussian-rank-benchmark) |
| Table Eq. (72) | Numerical table (15 ground-state energies across $n \in \{8, 16, 24, 32, 40\}$, $U \in \{1, 8, 64\}$) | Full published scale (all 15 entries reproduced; 14 / 14 valid entries match to $\le 2.00 \times 10^{-6}$) | Reproduced (1-to-1) | [Table Eq. (72)](#table-eq-72-ground-state-energies-of-the-critical-majorana-chain-impurity) |
| Extension | Theorem 2 covariance decay, Corollary 1 `bath_natural_orbitals` compression, `GaussianSum` rank scaling & $S(\rho\|\rho_G)$ | Exact Fock ED on $n = 10$ Majorana & $L = 6$ SIAM ($2^{12}$ dim), `GaussianSum` ranks $M = 1 \dots 16$ | Extension | [Constructive Bath Compression & Rank](#constructive-bath-compression-and-gaussian-rank-convergence) |

Bravyi and Gosset establish that ground states of $m$-mode interacting quantum impurities coupled to arbitrary non-interacting fermionic baths admit quasi-polynomial Gaussian rank $\chi_G(\varepsilon)$ and exponentially decaying bath covariance excitation spectra $\sigma_k$ (Theorem 2), allowing exact active-space bath compression (Corollary 1) and low-rank variational approximations by superpositions of fermionic Gaussian states. Here `gaussianx` implements their pure-JAX AGM Zolotarev rational $\sqrt{x}$ construction, their exact natural-orbital bath compressor (`bath_natural_orbitals`), and their full-scale critical Majorana-chain benchmark ($n = 8 \dots 40$, up to 80 Majorana modes) via `GaussianSum[HFBKet]`, directly bridging their theoretical rank bounds with practical variational optimization (`minimize_gaussian_sum`) on both Majorana-chain and spinful Single-Impurity Anderson (SIAM) models.

!!! danger "Published Errata — Fig. 1 MATLAB Parameter Bug, Eq. (45) Typo, and Table Eq. (72) / Fig. 2 Outlier at $(n = 40, U = 1)$"
    - **Fig. 1 (`square_root_plot.pdf`) modulus-vs-parameter bug:** MATLAB's `ellipke(m)` and `ellipj(u, m)` take the **parameter** $m = \mu^2 = 1 - \omega$, whereas Eq. (43) defines the elliptic **modulus** $\mu = \sqrt{1 - \omega}$. Passing $m = \mu$ shifts the effective lower endpoint from $\omega$ to $1 - \sqrt{1 - \omega} \approx \omega/2$, degrading the relative approximation error across all five degrees: at $(d = 12, \omega = 10^{-2})$, exact minimax Zolotarev reaches $1.33 \times 10^{-14}$ while the MATLAB $m = \mu$ convention yields $3.25 \times 10^{-13}$; at $(d = 4, \omega = 10^{-6})$, exact minimax gives $1.89 \times 10^{-2}$ vs. $4.76 \times 10^{-2}$. All five curves in published Fig. 1 match `modulus_as_parameter=True` pixel-for-pixel at both endpoints.
    - **Eq. (45) upper product limit:** The printed normalization factor $M$ in Eq. (45) writes $\prod_{j=1}^{2d}$ instead of $\prod_{j=1}^{d}$ (using $2d$ terms makes $M$ incorrect and breaks the equioscillation property on $[\omega, 1]$).
    - **Table Eq. (72) and Fig. 2 outlier at $(n = 40, U = 1)$:** All 14 other entries of Table Eq. (72) agree with our variational `GaussianSum[HFBKet]` energies to $\le 6.22 \times 10^{-6}$ at $\chi = 2$ and $\le 2.00 \times 10^{-6}$ at $\chi = 3$. At $(n = 40, U = 1)$, however, published Table Eq. (72) reports `-50.84854(5)`, which lies $+2.56 \times 10^{-4}$ **above** our rigorously verified rank-2 (`chi = 2`) Rayleigh–Ritz upper bound `E = -50.8488011646` (canonical Bogoliubov error $2.44 \times 10^{-15}$, unit overlap diagonal error $1.15 \times 10^{-14}$, strictly even-parity $\min\sigma(U) = 0.730$, and well-conditioned Gram matrix $\lambda_{\min}(S) = 2.31 \times 10^{-2}, \kappa(S) = 85.7$). Our true energy restores the smooth $1/n$ interaction shift $E(U=1) - E_0(U=0) = 0.045354 \to 0.051466 \to 0.053256 \to 0.054105 \to 0.054601$ for $n = 8, 16, 24, 32, 40$ (whereas `-50.848545` jumps anomalously to `0.054854`), and explains the sudden $10\times$ plunge of the $\chi = 1, U = 1$ black diamond at $n = 40$ in published Fig. 2 ($E_{\chi=1} - (-50.848545) = 2.48 \times 10^{-5}$, vs. the true flat plateau $E_{\chi=1} - E_{\chi=2} = 2.81 \times 10^{-4}$).

---

## Figure 1 — Zolotarev Rational Square-Root Approximation

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1609.00735 Fig. 1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1609.00735 Fig. 1](../../assets/benchmarks/bravyi_gosset_2017_impurity/orig_1609_sqrt.webp)](../../assets/benchmarks/bravyi_gosset_2017_impurity/orig_1609_sqrt.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1609.00735 Fig. 1](../../assets/benchmarks/bravyi_gosset_2017_impurity/repro_1609_fig1_zolotarev.webp)](../../assets/benchmarks/bravyi_gosset_2017_impurity/repro_1609_fig1_zolotarev.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1609.00735 Fig. 1):** Approximating $\sqrt{x}$ on the interval $\omega \le x \le 1$ by Zolotarev's rational function $x P_d(x) Q_d^{-1}(x)$ with degree-$d$ polynomials $P_d(x), Q_d(x)$. The plot shows the worst-case relative approximation error defined in Eq. (40).

**gaussianx reproduction & compute:** Computed in `2.25 s` on CPU (`float64`) via pure-JAX descending Landen / arithmetic–geometric mean evaluation of Jacobi elliptic functions (`zolotarev_sqrt_params`, `zolotarev_sqrt_error`) across $d \in \{4, 6, 8, 10, 12\}$ and 45 log-spaced lower bounds $\omega \in [10^{-6}, 10^{-2}]$. Solid lines show the true minimax Zolotarev rational approximant ($m = \mu^2 = 1 - \omega$, reaching $1.33 \times 10^{-14}$ at $d = 12, \omega = 10^{-2}$ and $1.89 \times 10^{-2}$ at $d = 4, \omega = 10^{-6}$). Dashed lines show `modulus_as_parameter=True` ($m = \mu = \sqrt{1 - \omega}$, reaching $3.25 \times 10^{-13}$ at $d = 12, \omega = 10^{-2}$ and $4.76 \times 10^{-2}$ at $d = 4, \omega = 10^{-6}$), matching published Fig. 1 curve-for-curve across all five degrees. The dotted black curve overlays Newman's degree-$12$ rational approximant (`newman_sqrt_eval`), confirming Zolotarev's exponential advantage once a finite spectral gap $\omega > 0$ is present.

</div>
</div>

## Figure 2 — Critical Majorana-Chain Impurity Gaussian-Rank Benchmark

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1609.00735 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1609.00735 Fig. 2](../../assets/benchmarks/bravyi_gosset_2017_impurity/orig_1609_variational.webp)](../../assets/benchmarks/bravyi_gosset_2017_impurity/orig_1609_variational.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1609.00735 Fig. 2](../../assets/benchmarks/bravyi_gosset_2017_impurity/repro_1609_fig2_variational.webp)](../../assets/benchmarks/bravyi_gosset_2017_impurity/repro_1609_fig2_variational.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1609.00735 Fig. 2):** Separation between the upper and lower bounds $e_g^{\pm}$ on the ground energy of the single impurity Anderson model.

**gaussianx reproduction & compute:** Full published scale $n \in \{8, 12, 16, 20, 24, 28, 32, 36, 40\}$ ($2n$ Majorana modes, up to $80$ Majoranas) and $U \in \{1, 8, 64\}$ on the periodic critical Majorana-chain impurity $H = i\sum_{j=1}^{2n} c_j c_{j+1} + U a_1^\dagger a_1 a_2^\dagger a_2$, computed with `GaussianSum[HFBKet]` via `minimize_gaussian_sum` (`boutin_bauer` + `varpro`) in `1,070.0 s` initial + `1,489.1 s` polish on CPU (`float64`). Single-Gaussian HFB ($\chi = 1$, open diamonds) exhibits size-independent gaps of $7.7\text{–}8.9 \times 10^{-2}$ ($U = 64$), $1.14\text{–}1.21 \times 10^{-2}$ ($U = 8$), and $2.8\text{–}3.1 \times 10^{-4}$ ($U = 1$) across all $n = 8 \dots 40$. Moving to rank $\chi = 2$ (stars) collapses the error by 4–5 orders of magnitude to $10^{-7}\text{–}6 \times 10^{-6}$ across all 14 valid Table Eq. (72) benchmarks (measured against exact Fock ED at $n = 8$, the published SDP lower bound on the 14 valid Table Eq. (72) entries, and our $\chi = 3$ reference elsewhere; points where $E_{\chi=2}$ and $E_{\chi=3}$ coincide within $10^{-7}$ are placed on the dotted match floor). At $n = 40, U = 1$, our true $\chi = 1$ gap remains on the flat $2.81 \times 10^{-4}$ plateau, while the open gray circle marks the $2.48 \times 10^{-5}$ dip produced by the published `-50.84854(5)` erratum.

</div>
</div>

## Table Eq. (72) — Ground-State Energies of the Critical Majorana-Chain Impurity

Comparison of all 15 published ground-state energies in `arXiv:1609.00735` Eq. (72) against `gaussianx` `GaussianSum[HFBKet]` ($\chi = 1, 2, 3$) and exact `gaussianx.fock` diagonalization at $n = 8$ (full 27-point dataset in [table_eq72_1609_00735.csv](https://github.com/LionSR/gaussianx/blob/main/benchmarks/bravyi_gosset/table_eq72_1609_00735.csv)):

| $n$ | $U$ | Published Eq. (72) | `gaussianx` $\chi = 1$ | `gaussianx` $\chi = 2$ | `gaussianx` $\chi = 3$ | Exact Fock ED | $\chi = 3 - \text{Pub.}$ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1 | `-10.00932(5)` | `-10.0090275` | `-10.0093248` | `-10.0093249` | `-10.0093249` | `+1.16e-7` |
| 8 | 8 | `-9.89010(8)` | `-9.8786756` | `-9.8901043` | `-9.8901082` | `-9.8901084` | `-2.21e-7` |
| 8 | 64 | `-9.81220(9)` | `-9.7233094` | `-9.8122085` | `-9.8122085` | `-9.8122088` | `+5.24e-7` |
| 16 | 1 | `-20.25487(5)` | `-20.2545710` | `-20.2548749` | `-20.2548749` | — | `+1.21e-7` |
| 16 | 8 | `-20.11633(4)` | `-20.1042062` | `-20.1163344` | `-20.1163344` | — | `-3.63e-7` |
| 16 | 64 | `-20.02426(8)` | `-19.9387251` | `-20.0242668` | `-20.0242668` | — | `+1.16e-6` |
| 24 | 1 | `-30.46084(8)` | `-30.4605542` | `-30.4608468` | `-30.4608473` | — | `+6.70e-7` |
| 24 | 8 | `-30.31627(5)` | `-30.3043534` | `-30.3162740` | `-30.3162740` | — | `+1.03e-6` |
| 24 | 64 | `-30.21953(6)` | `-30.1382571` | `-30.2195355` | `-30.2195359` | — | `+7.41e-8` |
| 32 | 1 | `-40.65683(1)` | `-40.6565452` | `-40.6568248` | `-40.6568303` | — | `+6.52e-7` |
| 32 | 8 | `-40.50931(8)` | `-40.4975798` | `-40.5093172` | `-40.5093172` | — | `+7.83e-7` |
| 32 | 64 | `-40.41024(6)` | `-40.3314910` | `-40.4102440` | `-40.4102440` | — | `+2.00e-6` |
| **40** | **1** | **`-50.84854(5)`** *(erratum)* | `-50.8485202` | **`-50.8488012`** | **`-50.8488012`** | — | **`-2.56e-4`** |
| 40 | 8 | `-50.69954(7)` | `-50.6879443` | `-50.6995460` | `-50.6995460` | — | `+9.95e-7` |
| 40 | 64 | `-50.59907(2)` | `-50.5219413` | `-50.5990715` | `-50.5990715` | — | `+5.01e-7` |

---

## Constructive Bath Compression and Gaussian-Rank Convergence

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Theorem 2 Decay, Corollary 1 Bath Compression, Rank Scaling & Non-Gaussianity</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1609.00735 Bath Compression and Rank Convergence](../../assets/benchmarks/bravyi_gosset_2017_impurity/repro_1609_bath_compression_and_rank.webp)](../../assets/benchmarks/bravyi_gosset_2017_impurity/repro_1609_bath_compression_and_rank.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Constructive Theorem 2 / Corollary 1 validation (`458.0 s` on CPU, `float64`):** **(a)** Exact Fock ground-state bath covariance excitation spectra $\sigma_k$ (`majorana_bath_excitation_spectrum` on $n = 10$ critical Majorana chains and `bath_natural_orbitals` on the $L = 6$ particle–hole symmetric spinful SIAM, $2^{12} = 4{,}096$-dim Fock space) decay exponentially over 5–11 decades, directly realizing Bravyi–Gosset Theorem 2. **(b)** Exact compressed active-space ground-state energy error $E(k) - E_{\mathrm{exact}}$ (`compressed_impurity_fock_energy`) for the $L = 6$ SIAM as a function of retained active bath orbitals $k \in \{0, 2, 4, 6, 8, 10\}$ (freezing the remaining $10 - k$ orbitals into filled/empty shells): at $U = 4$, the error drops from `3.57e-1` ($k = 0$) to `1.11e-5` ($k = 6$) and machine precision `4.44e-15` ($k = 10$), everywhere bounded above by the dotted Corollary 1 envelope $\sum_{j > k}\sqrt{\sigma_j}$. **(c)** Monotonic `GaussianSum` variational energy error $E_M - E_{\mathrm{exact}}$ vs. superposition rank $M$: on $L = 6$ SIAM (`SpinSlater`, $M = 1 \dots 16$), the error falls monotonically from `4.61e-1` to `1.33e-5` ($U = 4$) and `1.32` to `4.59e-5` ($U = 8$); on $n = 8$ critical Majorana chains (`HFBKet`, $M = 1 \dots 8$), rank $M = 2$ already suppresses the error from `8.89e-2` down to `3.56e-7` ($U = 64$) and `2.95e-7` at $M = 8$. **(d)** Exact ground-state non-Gaussianity diagnostics (`fock_non_gaussianity_diagnostics`) confirm vanishing relative entropy $S(\rho\|\rho_G) < 10^{-13}$ at $U = 0$ and quantify why the spinful SIAM ($S(\rho\|\rho_G) \to 2.767$ nats at $U = 64$, requiring $M \sim 16$) is substantially more non-Gaussian than the 4-Majorana critical-chain impurity ($S(\rho\|\rho_G) \to 0.0636$ nats at $U = 64$, saturated already at $\chi = 2$).

</div>
</div>
