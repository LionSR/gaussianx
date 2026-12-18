# Quantum Sherrington–Kirkpatrick model (QSK) — Chart B GCS & Thermal Chart B

[Schindler, Guaita, Shi, Demler & Cirac, *Variational Ansatz for the Ground State of the Quantum Sherrington–Kirkpatrick Model* (`arXiv:2204.02923`)](https://arxiv.org/abs/2204.02923v2) · [Guaita, Hackl, Shi, Hubig, Demler & Cirac, *Generalization of group-theoretic coherent states for variational calculations* (`arXiv:2012.12162`)](https://arxiv.org/abs/2012.12162)

[Reproduction script](reproduce_qsk.py) · [Spin-1 MC Rényi-2 estimator](entanglement_mc.py) · [GPU Slurm template](submit_slurm.sh) · [Library model](../../src/gaussianx/models/qsk.py) · [Chart B geometry](../../src/gaussianx/geometry/spin_cartan.py)

- **Target:** Ground-state energy error $\epsilon$, spin-glass susceptibility $\chi_{\mathrm{sg}}$, subsystem Rényi-2 entropy $S_2(L; N)$, longitudinal-field crossover and transverse magnetization in Figs. 1–6 of `arXiv:2204.02923v2`. The thermal Chart B free energy is an independent check.
- **Main results:** At full scale ($N \le 200$, `1000` disorder realizations), Chart B generalized coherent states (GCS) reduce peak energy error by $6.3\times$–$6.6\times$ relative to product coherent states (CS), shift the spin-glass transition from $g_c^{\mathrm{CS}} = 2.0J$ down to $g_c^{\mathrm{GCS}} \approx 1.5J$, match the exact large-$g$ PT2 energy gain $(E_{\mathrm{CS}} - E_{\mathrm{GCS}})/N \to J^2/(8g)$ within $0.7\%$, and halve the thermal CS free-energy error at $N = 8$.
- **Discrepancies documented:** Random weighted graph state (WGS) peaks in Fig. 3 bottom follow GOE off-diagonal variance $\sigma^2 = 1/(2N)$ ($C = 0.0874$ bits/spin) while [Eq. (21)](https://arxiv.org/html/2204.02923v2#S0.E21) quotes $\sigma^2 = 1/N$ ($C = 0.1691$ bits/spin); Supplemental Material pair sums differ by a factor of $2$ between unrestricted and ordered pair indexing.

From the repository root with `.[benchmarks]` installed:

~~~sh
# 1. Validate spin-1 Monte Carlo purity against exact partial trace (N = 10, 12; |Δq|, |ΔS2| < 1e-3)
JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/qsk/entanglement_mc.py

# 2. Regenerate all 6 CSV datasets and 4 PDF figures (~5.8 min on 8-way Apple Silicon CPU)
JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/qsk/reproduce_qsk.py

# 3. Re-render figures only from saved CSVs (~2 s)
JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/qsk/reproduce_qsk.py --plot-only
~~~

This benchmark was verified with JAX 0.12.1 (CPU, 8 host devices, scoped `jax.enable_x64()`), NumPy, SciPy, pandas, and Matplotlib. For full-scale $N = 200$, $n_{\mathrm{samples}} = 1000$ GPU production sweeps on Slurm GPU nodes, adapt and submit [submit_slurm.sh](submit_slurm.sh).

## Outputs

| Figure | Data CSV(s) | Paper target & scope |
|---|---|---|
| [fig1_energy.pdf](fig1_energy.pdf) | [fig1_energy.csv](fig1_energy.csv) | Fig. 1 main ($\epsilon$ vs $g/J$ for CS, GCS, ED at $N=8,12$) + inset ($(E_{\mathrm{CS}}-E_{\mathrm{GCS}})/N$ vs $N \in \{8,12,16,32,64,100\}$ + PT2 asymptote) |
| [fig2_chi_sg.pdf](fig2_chi_sg.pdf) | [fig2_chi_sg.csv](fig2_chi_sg.csv) | Fig. 2 left ($\chi_{\mathrm{sg}}$ ED vs GCS, CS at $N=8,12$, `200` samples) + right zoom ($\chi_{\mathrm{sg}}/N$ on $g/J \in [1.0,2.3]$ for $N=20,50,100,200$, `1000` samples each: GCS kink near $1.5J$ vs CS kink at $2.0J$) |
| [fig3_4_entropy.pdf](fig3_4_entropy.pdf) | [fig3_entropy.csv](fig3_entropy.csv), [fig4_C_vs_g.csv](fig4_C_vs_g.csv) | Fig. 3 top (QSK GCS $S_2(L;N)$ at $g=J, h=0$ for $N=30,50,100,200$, `1000` samples + Eq. (6) fit), Fig. 3 bottom (Random WGS at $N=50,100,150,200$ for both $\mathrm{Var}=1/(2N)$ and $1/N$), Fig. 4 ($C(N)$ vs $g/J$ sharpening at $g_c^{\mathrm{GCS}}\approx 1.5J$ up to $N=200$) |
| [fig5_finite_h_and_thermal.pdf](fig5_finite_h_and_thermal.pdf) | [fig5_finite_h.csv](fig5_finite_h.csv), [thermal_qsk.csv](thermal_qsk.csv) | (a) [Fig. 5](https://arxiv.org/html/2204.02923v2#S0.F5) dual-axis $\chi_{\mathrm{sg}}/N$ & $C(N)$ for $h/J \in \{0, 0.2, 0.5, 1\}$ at $N=50$; (b) [Fig. 6](https://arxiv.org/html/2204.02923v2#S0.F6) total $M_x$ (ED vs GCS, CS at $N=8,12$); (c–d) Independent check of fixed-ancilla thermal Chart B vs Thermal CS vs exact thermal ED at $N=8$ |

## Conventions, observables, and literature discrepancies

### 1. Hamiltonian and variational manifold

Following Eq. (1) of `2204.02923` with full Pauli operators (`pauli=True` in `SpinHamiltonian.transverse_ising`):

$$
H = -\frac{1}{2} \sum_{n \neq m} J_{nm} \sigma_n^z \sigma_m^z - g \sum_{n=1}^N \sigma_n^x - \sum_{n=1}^N h_n \sigma_n^z,
$$

with symmetric zero-diagonal couplings $J_{nm} \sim \mathcal{N}(0, J^2/N)$ for $n < m$ ($J = 1$) and longitudinal disorder $h_n \sim \mathcal{N}(0, h^2)$.

- **Product Coherent States (CS):** $|\Phi\rangle = \bigotimes_n |\phi_n\rangle$, optimized via $O(N^2)$-per-step Riemannian geodesic descent on $(S^2)^N$ (`qsk.optimize_product_spin`). Its paramagnetic instability occurs at the Wigner semicircle edge $g_c^{\mathrm{CS}} = \lim_{N\to\infty}\lambda_{\max}(J) = 2J$.
- **Generalized Coherent States (GCS, pole-free Chart B):**
  $$|\Psi\rangle = U(w) V(M) \bigotimes_{n=1}^N |\phi_n\rangle, \qquad V(M) = \exp\!\left(-\frac{i}{4}\sum_{p<q} M_{pq} \sigma_p^z \sigma_q^z\right) = \exp\!\left(-\frac{i}{8}\sum_{p,q} M_{pq} \sigma_p^z \sigma_q^z\right),$$
  optimized via the $O(N^3)$-time, $O(N^2)$-memory division-free Schur natural-gradient solver (`qsk.optimize_chart_b` calling `spin_cartan.solve_metric_schur` and `ChartBState.retract_step`).
- **Saddle-point initialization:** At $w = I$ and $M = 0$, $V(M)$ commutes with $\sigma_n^z$, creating a stationary saddle in $M$. Initializing the outer frame at $w_n = \exp(-i\frac{\pi}{8}\sigma_n^x)$ rotates body $(y, z)$ by $\pi/4$ so $\langle \sigma_n^z \sigma_m^z \rangle$ couples linearly to $M_{nm}$ through $C^{yz} + C^{zy}$, recovering the exact large-$g$ second-order perturbation theory energy gain
  $$\frac{\overline{E_{\mathrm{CS}} - E_{\mathrm{GCS}}}}{N} = \frac{N-1}{N}\frac{J^2}{8g} \xrightarrow{N\to\infty} \frac{J^2}{8g}$$
  at $M_{nm}^* = J_{nm}/g$ in $\sim 12$ steps.
- **Observables:**
  - **Normalized energy error:** $\epsilon(g) = \overline{E_{\mathrm{var}} - E_{\min,\mathrm{ED}}} / \overline{E_{\max,\mathrm{ED}} - E_{\min,\mathrm{ED}}}$.
  - **Spin-glass susceptibility** (Eq. (5), including the diagonal $n = m$ term where $\langle (\sigma_n^z)^2 \rangle = 1$):
    $$\chi_{\mathrm{sg}} = \frac{1}{N} \sum_{n,m=1}^N \overline{\langle \sigma_n^z \sigma_m^z \rangle^2}, \qquad \chi_{\mathrm{sg}}(0) = N,\quad \chi_{\mathrm{sg}}(\infty) = 1,\quad \frac{\chi_{\mathrm{sg}}}{N} \in \left[\frac{1}{N}, 1\right].$$
  - **Total transverse magnetization (Fig. 6):** $M_x = \sum_{n=1}^N \overline{\langle \sigma_n^x \rangle} \in [0, N]$.
  - **Subsystem Rényi-2 entropy** in **bits** (base-2) for $A = \{0, \dots, L-1\}$: $S_2(L; N) = -\log_2 \mathrm{Tr}(\rho_A^2)$, fitted by Eq. (6) using the natural logarithm:
    $$S_2(L; N) = A(N) \ln\!\left[1 + \frac{B(N)}{\pi} \sin\!\left(\frac{\pi L}{N}\right)\right] = \frac{C(N) N}{B(N)} \ln\!\left[1 + \frac{B(N)}{\pi} \sin\!\left(\frac{\pi L}{N}\right)\right], \qquad C(N) = \frac{A(N) B(N)}{N}.$$
    Reparameterizing in $(C, B)$ removes the $B \to 0^+$ collinearity; when $B \le 10^{-10}$ (pure sine arch at $g = 0.1$), `A_fit` is left blank (`NaN`) while $C(N)$ remains finite and well-conditioned.
  - **Thermal Chart B entropy:** $S(\rho) = -\mathrm{Tr}(\rho \ln \rho)$ is reported in **nats** per [`NOTATION.md`](../../NOTATION.md) ($\max S/N = \ln 2 \approx 0.6931$ nats).

### 2. Documented discrepancies in `2204.02923`

1. **Random Weighted Graph State (WGS) off-diagonal variance: $1/N$ (text) vs. $1/(2N)$ (GOE / Fig. 3 bottom plot).**
   For a random WGS $|\Psi\rangle = V(M)|+\cdots+\rangle$ with symmetric zero-diagonal Gaussian phases $M_{pq} \sim \mathcal{N}(0, \sigma^2)$ ($p < q$), the exact single-spin purity is
   $$q_1 = \frac{1}{2} + \frac{1}{2}\prod_{k=2}^N \cos^2\!\left(\frac{M_{1k}}{2}\right), \qquad \mathbb{E}\!\left[\cos^2\!\left(\frac{M_{1k}}{2}\right)\right] = \frac{1 + e^{-\sigma^2/2}}{2}.$$
   - With the **[Eq. (21)](https://arxiv.org/html/2204.02923v2#S0.E21) off-diagonal variance** $\sigma^2 = 1/N$, the $N \to \infty$ volume-law slope is $C = -\log_2\big((1 + e^{-1/4})/2\big) = 0.1691\text{ bits/spin}$ and half-system peaks reach $2.12, 4.25, 6.37, 8.50$ bits at $N = 50, 100, 150, 200$ ([fig3_entropy.csv](fig3_entropy.csv)).
   - With the **standard GOE off-diagonal variance** $\sigma^2 = 1/(2N)$ (for example, from symmetrizing $M = (G + G^T)/2$ with $G_{pq} \sim \mathcal{N}(0, 1/N)$), the $N \to \infty$ slope is $C = -\log_2\big((1 + e^{-1/8})/2\big) = 0.0874\text{ bits/spin}$ and half-system peaks reach $1.10, 2.19, 3.28, 4.37$ bits ([fig3_entropy.csv](fig3_entropy.csv)). These lie $2.5\%, 1.7\%, 1.6\%, 1.7\%$ above the peaks read off the plotted Fig. 3 bottom panel ($1.07, 2.15, 3.23, 4.30$ bits). The Monte Carlo standard error of each computed peak is $0.002$ bits, so the offset of $0.03\text{–}0.07$ bits is systematic (plot read-off or a remaining ensemble difference), not sampling spread; the $1/(2N)$ assignment is inferred, since the $1/N$ peaks are about twice the plotted ones. Both ensembles are retained in [fig3_entropy.csv](fig3_entropy.csv) and plotted side by side in [fig3_4_entropy.pdf](fig3_4_entropy.pdf)(b).
2. **Supplemental Material factor-of-2 notation in $V(M)$ pair sums.**
   Because $\sum_{p,q} M_{pq} \sigma_p^z \sigma_q^z = 2 \sum_{p<q} M_{pq} \sigma_p^z \sigma_q^z$, switching between an unrestricted pair sum $\sum_{p,q}$ and an ordered pair sum $\sum_{p<q}$ introduces a factor of $2$ in $V(M) = \exp(-i\frac{1}{4}\sum_{p<q} M_{pq}\sigma_p^z \sigma_q^z) = \exp(-i\frac{1}{8}\sum_{p,q} M_{pq}\sigma_p^z \sigma_q^z)$. Both `spin_cartan.body_moments` and `entanglement_mc.py` use the exact ordered-pair convention, validated to $10^{-13}$ against dense $2^N$ ED in [`test_group_qsk.py`](../../test/variational/test_group_qsk.py) and to $< 6.3 \times 10^{-4}$ against `renyi2_purity_exact` in [entanglement_mc.py](entanglement_mc.py).

## Quantitative results vs. `2204.02923` (full-scale MI300A `QSK-1000` run)

| Quantity | Published / Analytic target | gaussianx reproduction | Notes |
|---|---|---|---|
| Fig. 1 peak $\epsilon_{\mathrm{CS}}$ ($N=8,12$) | $\approx 0.025\text{--}0.030$ near $g \approx 1.2J$ | $0.02802\pm0.00053$ ($N=8, g=1.00$), $0.02724\pm0.00035$ ($N=12, g=1.15$) | `200` disorder realizations |
| Fig. 1 peak $\epsilon_{\mathrm{GCS}}$ ($N=8,12$) | $\approx 0.004\text{--}0.006$ near $g \approx 0.8J$ | $0.00445\pm0.00016$ ($N=8$), $0.00414\pm0.00013$ ($N=12$) at $g=0.75J$ | $6.3\times\text{--}6.6\times$ error reduction vs CS |
| Fig. 1 large-$g$ $\epsilon$ at $g=3J$ ($N=12$) | CS $\approx 0.0064$, GCS $\ll 10^{-3}$ | CS $0.006384$, GCS $0.000030$ | $213\times$ reduction; GCS captures exact PT2 |
| Fig. 1 inset $(E_{\mathrm{CS}}-E_{\mathrm{GCS}})/N$ at $g=3J$ | PT2 $\frac{N-1}{N}\frac{1}{24} \to 0.04167$ | $0.03682$ ($N=8$) $\to 0.04126$ ($N=64$) $\to 0.04155$ ($N=100$) | `1000` samples ($N\ge 16$); matches PT2 ($0.04125$) within $0.7\%$ |
| Fig. 1 inset $(E_{\mathrm{CS}}-E_{\mathrm{GCS}})/N$ at $g=1.5J$ | Extensive $O(1)$ gain $\approx 0.06\text{--}0.07$ | $0.06900$ ($N=8$), $0.06884$ ($N=32$), $0.06328$ ($N=100$) | Non-vanishing extensive gain as $N\to\infty$ |
| Fig. 2 left $\chi_{\mathrm{sg}}$ ($N=12, g=1J$) | ED $\approx 1.6$, GCS tracks ED closely | ED $1.612\pm0.029$, GCS $1.562\pm0.042$, CS $2.619\pm0.055$ | `200` samples; GCS eliminates CS over-ordering |
| Fig. 2 right transition kink ($N=20,50,100,200$) | $g_c^{\mathrm{GCS}} \approx 1.5J$ vs $g_c^{\mathrm{CS}} = 2.0J$ | At $N=200$ (`1000` samples): GCS $0.00567$ ($1.6$) $\to 0.00612$ ($1.5$) $\to 0.00739$ ($1.45$) $\to 0.01631$ ($1.35$); CS $0.00501$ ($2.0$) $\to 0.02915$ ($1.6$) | Clear shift from $2.0J$ down to $\approx 1.5J$ at full $N=200$ |
| Fig. 3 top QSK $S_2(N/2;N)$ at $g=J$ ($N=30..200$) | Volume-law Eq. (6) arches | $0.5364, 0.7295, 1.3095, 2.4886$ bits ($C = 0.0723, 0.0591, 0.0533, 0.0503$) | `1000` realizations, `16,384` spin-1 MC samples |
| Fig. 3 bottom WGS peaks ($\mathrm{Var}=1/(2N)$) | $1.07, 2.15, 3.23, 4.30$ bits ($N=50..200$) | $1.097, 2.187, 3.280, 4.373$ bits; $C = 0.0869\text{--}0.0875$ | Matches analytic $C = 0.0874$ bits/spin |
| Fig. 3 bottom WGS ($\mathrm{Var}=1/N$, text) | Analytic $C = 0.1691$ bits/spin | Peaks $2.121, 4.250, 6.365, 8.496$ bits; $C = 0.1679\text{--}0.1686$ | Matches [Eq. (21)](https://arxiv.org/html/2204.02923v2#S0.E21) analytic slope |
| Fig. 4 $C(N)$ peak sharpening ($N=30,50,100,200$) | Sharpens toward $g_c^{\mathrm{GCS}} \approx 1.5J$ | Peak shifts $g = 1.20 \to 1.35 \to 1.45 \to 1.45J$ ($C = 0.1022, 0.0949, 0.0862, 0.0829$) | Collapses onto large-$g$ PT ($C(3J) = 0.0203$) |
| Fig. 5 finite-$h$ crossover ($N=50$, `1000` samples) | $h > 0$ smears $\chi_{\mathrm{sg}}/N$ & suppresses $C$ | Peak $C$: $0.0949$ ($h=0$) $\to 0.0698$ ($0.2$) $\to 0.0515$ ($0.5$) $\to 0.0325$ ($1.0$) | $\chi_{\mathrm{sg}}/N$ near $1.5J$ rises $0.0233 \to 0.1149$ |
| Fig. 6 $M_x$ ($N=12, g=1.0, 2.0, 3.0J$) | GCS closely matches ED | $g=1$: ED $10.260$, GCS $10.400$, CS $9.269$; $g=2$: ED $11.634$, GCS $11.648$, CS $11.996$ | Exact $M_x(0)=0, M_x(\infty)=N$ limits |
| Bonus Thermal Chart B ($N=8$, `64` samples) | Variational bound $F_{\mathrm{ED}} \le F_{\mathrm{TB}} \le F_{\mathrm{CS}}$ | Satisfied for all $64 \times 2 \times 9 = 1152$ solves; at $g=0.5, T=0.8$: $F/N = -0.9032$ (ED), $-0.8489$ (TB), $-0.7867$ (CS) | Halves thermal CS free-energy error; tracks $S/N$ and melting of $\chi_{\mathrm{sg}}(T)$ |

At $g = 0, N = 12$ in [fig1_energy.csv](fig1_energy.csv), 8 continuous random starts of `optimize_product_spin` leave a small fraction of spin-glass realizations in excited classical Ising local minima, giving $\epsilon(0) = 0.00081$ for both CS and GCS. All variational energies satisfy $E_{\mathrm{var}} \ge E_{\min,\mathrm{ED}}$ and $F_{\mathrm{var}} \ge F_{\mathrm{ED}}$ within $10^{-8}$.

## Scaling notes

- **Algorithmic complexity:** Product CS optimization costs $O(N^2)$ per step. Pure and thermal Chart B natural-gradient steps cost $O(N^3)$ time and $O(N^2)$ RAM via the spatially tiled `_q_products` `custom_vjp`, zero-scatter `_interleave_2x2` Gram assembly, and division-free Schur complement in [`spin_cartan.py`](../../src/gaussianx/geometry/spin_cartan.py). Spin-1 Monte Carlo purity estimation costs one batched GEMM `(batch_size, nA) @ (nA, nB)` per chunk.
- **Full-scale GPU/APU production timing:** On a single AMD Instinct MI300A APU (`GAUSSIANX_GPU_BATCH=256`, `1000` realizations up to `N = 200`, `16,384` MC samples), the entire 6-stage paper reproduction completed in **`6,426.9 s` (`1 h 47 m`)**:
  - `N=8,12` ED+CS+GCS (`200` samples): `155.4 s`; `N=16,32,64` inset (`1000` samples): `168.6 s`.
  - Large-$N$ sweeps `N=20..200 × 1000` samples: `40.9 s / 79.5 s / 231.0 s / 724.8 s / 4637.0 s`.
  - Random WGS `N=50..200`: `7.9 s`; finite-$h$ `N=50 × 1000`: `351.1 s`; Thermal Chart B `N=8 × 64`: `29.2 s`.
  - Replacing strided 2D scatter operations in `build_local_gram_blocks` with contiguous `stack + reshape` produced a `69.4×` kernel speedup and an `18.0×` end-to-end MI300A speedup.
