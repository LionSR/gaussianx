# Kraus–Cirac–Osborne Fermi–Hubbard benchmarks (`1005.5284`, `1305.4577`, `1206.3102`)

Reproduces the three Kraus–Cirac–Osborne fermionic Gaussian, beyond-Gaussian quartet ($\mathrm{FSBS}_4$), and open-system dissipative Lindblad TDVP benchmarks on the 1D and 2D spin-$1/2$ Fermi–Hubbard model using reusable `gaussianx` Layers 0–4 primitives.

- **Library contributions:**
  - `gaussianx.gaussian.lindblad` (Layer 0): linear, dephasing, and quadratic-jump Lindblad dissipators on Nambu covariances $\Gamma_f$, plus singularity-free small-$M$ Fock density reconstruction `fock_gaussian_density_matrix`.
  - `gaussianx.vqs.QuartetGaussian` (Layer 1): deterministic beyond-Gaussian $\mathrm{FSBS}_4$ variational state (`VariationalState` on $\mathrm{O}(2M) \times \mathbb{R}^m$ with Cayley retractions, Plücker $4\times 4$ cumulant evaluation, `dimer_tiling`, and $O(m \cdot 8^4)$ passive pair condensate).
  - `gaussianx.operator.Hubbard` (Layer 2): native `Hubbard.energy(QuartetGaussian)` dispatch.
  - `gaussianx.observable.pairing` & `gaussianx.minimizers.fermion_gibbs_fixed_point` (Layer 3): Kraus–Wolf–Cirac–Giedke (`0810.4772`) basis-independent pairing $P$ and optimized witness $\mathcal{M}(\rho)$, plus general finite-temperature gHFT Gibbs fixed-point solver.
  - `gaussianx.models.kraus_hubbard` (Layer 4): 2D Hubbard Hamiltonian builders, exact Bach–Lieb–Solovej gHFT baseline, observables, real-time ramps, and `1206.3102` Theorem 1 $\alpha$-metric verification.

- **Run the benchmarks** from the repository root:

```sh
python -B benchmarks/kraus_hubbard/reproduce_1005_5284.py
python -B benchmarks/kraus_hubbard/reproduce_1305_4577.py
python -B benchmarks/kraus_hubbard/reproduce_1206_3102.py
```

## 1. Kraus & Cirac (`1005.5284`, NJP 12, 113004, 2010) — 2D Hubbard gHFT

Figures: [`fig1_homogeneous_1005_5284.pdf`](fig1_homogeneous_1005_5284.pdf), [`fig2_repulsive_trap_ramps_1005_5284.pdf`](fig2_repulsive_trap_ramps_1005_5284.pdf). Datasets: `1005_5284_*.csv`.

| Benchmark ($10\times 10$) | Result | Comparison against `1005.5284` |
|---|---|---|
| Half-filled GS $u \in [-10, +10]$ (Figs. 2, 7) | Max rel. error **`3.95e-16`** vs. exact Bach–Lieb–Solovej gHFT | Improves on printed `< 2e-8` tolerance via Cayley-BB |
| Doped attractive $E(\mu)$ ($u = -2, -6, -10$, Fig. 3) | Max rel. error **`3.09e-10`** vs. exact gHFT | Exact agreement across $\mu \in [0, 4]$ |
| Thermal free energy $F(\beta)$ ($\beta \in [0.4, 1.6]$, Fig. 4) | Max rel. error **`1.92e-15`** vs. exact gHFT | Published Fig. 4 omits the $+uN/4$ shift (`F - uN/4` matches `[-400, 0]`) |
| Pairing transition $P(\beta)$ & exponent $\gamma$ (Fig. 5, Table I) | $u=-6$: $\beta_c = 0.769$, $\gamma = 0.901$; $u=-10$: $\beta_c = 0.422$, $\gamma = 0.913$ | Matches Fig. 5 $\beta_c$ markers and Table I ($\gamma = 0.90$ at $u = -6$) |
| Repulsive $n(\mathbf{k})$, $A(1)$, $O_M$ (Figs. 8–9, 13–14) | $C(0,0): 0.53 \to 0.93$ ($u = 1 \to 10$); $O_M$ tracks $A(1)$ onset | Reproduces Fermi-surface broadening and absence of a separate Mott gap in gHFT |
| Trapped attractive OBC ($u = -5$, $V_t \in [0.01, 0.25]$, Fig. 16) | Smooth dome compaction with $V_t$ | Matches published density profiles |
| BEC–BCS linear ramp $u = -7 \to +7$ & $u = -2 \to +2$ (Figs. 21–22) | Adiabatic for $u < 0$ ($T_f = 100$), flattens near $E \approx -158$ for $u > 0$; $P/N \approx 0.18\text{–}0.24$ survives into $u > 0$; trap roundtrip $V_t = 0.1 \leftrightarrow 0.25$ returns with `|E(2T) - E(0)| = 2.90e-3` | Exact match to published curves |

## 2. Kraus, Lewenstein & Cirac (`1305.4577`, PRA 88, 022335, 2013) — Beyond-Gaussian $\mathrm{FSBS}_4$

Figure: [`fig3_fsbs4_repulsive_1305_4577.pdf`](fig3_fsbs4_repulsive_1305_4577.pdf). Dataset: [`1305_4577_table1.csv`](1305_4577_table1.csv).

- **Controls:** Exact $H_4$ control limits (`t=0` err `0.00e+00`, `U=0` err `3.55e-15`); $2\times 2$ PBC repulsive Hubbard at $(U, \mu) = (6, -1.5)$ satisfies $E_{\mathrm{ED}} = -7.6346 \le E_{\mathrm{FSBS}_4} = -7.4154 < E_{\mathrm{gHFT}} = -7.2601$ with $\mathcal{M}(\rho_{\mathrm{gHFT}}) = 1.0000$ and $\mathcal{M}(\rho_{\mathrm{FSBS}_4}) = 1.4854$.
- **Hamiltonian convention finding:** Although `1305.4577` Eq. (16) prints $U\sum_x(n_{x\uparrow}-\tfrac12)(n_{x\downarrow}-\tfrac12)$, Table I is evaluated on the **unshifted** interaction $U\sum_x n_{x\uparrow} n_{x\downarrow} + \mu\sum_{x,\sigma} n_{x\sigma}$ (at $(3, -0.5)$, unshifted $N = 74$ reproduces $E_{\mathrm{gHFT}} = -152.4284$ to all 7 printed digits). At $(5, -1)$ and $(6, -1.5)$, the global grand-canonical gHFT minimum is half-filled AFM ($N = 100$, $E = -168.1973$ and $-209.2695$), while Table I reports the doped-$N$ gHFT branch.

| $(U, \mu)$ on $10\times 10$ PBC | $N$ | Paper $E_{\mathrm{gHFT}}$ | Paper $E_{\mathrm{FSBS}_4}$ | `gaussianx` $E_{\mathrm{FSBS}_4}$ (matched $N$ / best GC) | Paper $\mathcal{M}$ | `gaussianx` $\mathcal{M}$ | $S(\pi,\pi)$ |
|:--|--:|--:|--:|--:|--:|--:|--:|
| $(3, -0.5)$ | $74$ | $-152.4284$ | $-155.0148$ | **`-154.9428`** / **`-155.0204`** | $1.2$ | **`1.197`** | $0.83$ |
| $(5, -1.0)$ | $80$ | $-166.9931$ | $-172.1345$ | **`-171.5219`** / **`-171.5219`** | $1.3$ | **`1.253`** | $-0.80$ |
| $(6, -1.5)$ | $98$ | $-206.8040$ | $-209.3691$ | **`-209.6849`** / **`-210.7706`** ($N=100$) | $1.1$ | **`1.206`** | **`60.01`** |

## 3. Kraus & Osborne (`1206.3102`, PRA 86, 062115, 2012) — Dissipative FGS Lindblad TDVP

Figure: [`fig4_dissipative_tdvp_1206_3102.pdf`](fig4_dissipative_tdvp_1206_3102.pdf). Dataset: [`1206_3102_dissipative_tdvp.csv`](1206_3102_dissipative_tdvp.csv).

- **Theorem 1 ($\alpha$-metric independence, $L=2$):** Explicit projection of the interacting Hubbard + spin-flip Lindblad generator onto $T_\rho\mathcal{V}_G$ under $\alpha \in \{0.0, 0.25, 0.5\}$ agrees with Gaussification to **`2.11e-15`**, **`5.55e-16`**, and **`4.44e-16`**.
- **Fig. 2 ($L=4$ PBC, $J=1, u=4, \mu=-2, \kappa=1, t \in [0, 400]$):** Exact $2^8$-dim Lindblad evolution matches published AF ground-state correlations $\langle n_{1\uparrow} n_{x\downarrow}\rangle = [0.0718, 0.3705, 0.1871, 0.3705]$ relaxing to the pure spin-polarized FM steady state $\langle n_{1\uparrow} n_{x\uparrow}\rangle = 1$. Gaussified FGS TDVP tracks the same steady state ($d\Gamma: 3.35 \to 0.031$, $d\rho: 1.07 \to 0.022$, purity $1.00 \to 0.067 \to 0.963$, $N_\uparrow \to 3.991$ at $t=400$) with the analytic $1/(2+\kappa t)$ Wick-factorized relaxation tail.
