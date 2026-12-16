# Quantum Sherrington–Kirkpatrick model (QSK) — Chart B GCS & Thermal Chart B

[Schindler, Guaita, Shi, Demler & Cirac, *Variational Ansatz for the Ground State of the Quantum Sherrington–Kirkpatrick Model* (`arXiv:2204.02923`)](https://arxiv.org/abs/2204.02923) · [Guaita, Hackl, Shi, Hubig, Demler & Cirac, *Generalization of group-theoretic coherent states for variational calculations* (`arXiv:2012.12162`)](https://arxiv.org/abs/2012.12162)

[Reproduction script](reproduce_qsk.py) · [Spin-1 MC Rényi-2 estimator](entanglement_mc.py) · [TQO Slurm job](submit_tqo.slurm) · [Library model](../../src/flowngs/models/qsk.py) · [Chart B geometry](../../src/flowngs/geometry/spin_cartan.py)

From the repository root with `.[benchmarks]` installed:

~~~sh
# 1. Validate spin-1 Monte Carlo purity against exact partial trace (N = 10, 12; |Δq|, |ΔS2| < 1e-3)
JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/qsk/entanglement_mc.py

# 2. Regenerate all 6 CSV datasets and 4 PDF figures (~5.8 min on 8-way Apple Silicon CPU)
JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/qsk/reproduce_qsk.py

# 3. Re-render figures only from saved CSVs (~2 s)
JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/qsk/reproduce_qsk.py --plot-only
~~~

Tested with JAX 0.12.1 (CPU, 8 host devices, scoped `jax.enable_x64()`), NumPy, SciPy, pandas, and Matplotlib. For full-scale $N = 200$, $n_{\mathrm{samples}} = 1000$ GPU production sweeps on MPCDF TQO, submit [submit_tqo.slurm](submit_tqo.slurm).

## Outputs

| Figure | Data CSV(s) | Paper target & scope |
|---|---|---|
| [fig1_energy.pdf](fig1_energy.pdf) | [fig1_energy.csv](fig1_energy.csv) | Fig. 1 main ($\epsilon$ vs $g/J$ for CS, GCS, ED at $N=8,12$) + inset ($(E_{\mathrm{CS}}-E_{\mathrm{GCS}})/N$ vs $N \in \{8,12,16,32,64,100\}$ + PT2 asymptote) |
| [fig2_chi_sg.pdf](fig2_chi_sg.pdf) | [fig2_chi_sg.csv](fig2_chi_sg.csv) | Fig. 2 left ($\chi_{\mathrm{sg}}$ ED vs GCS, CS at $N=8,12$) + right zoom ($\chi_{\mathrm{sg}}/N$ on $g/J \in [1.0,2.3]$ for $N=20,50,100$: GCS kink near $1.5J$ vs CS kink at $2.0J$) |
| [fig3_4_entropy.pdf](fig3_4_entropy.pdf) | [fig3_entropy.csv](fig3_entropy.csv), [fig4_C_vs_g.csv](fig4_C_vs_g.csv) | Fig. 3 top (QSK GCS $S_2(L;N)$ at $g=J, h=0$ for $N=30,50,100$ + Eq. (6) fit), Fig. 3 bottom (Random WGS at $N=50,100,150,200$ for both $\mathrm{Var}=1/(2N)$ and $1/N$), Fig. 4 ($C(N)$ vs $g/J$ sharpening at $g_c^{\mathrm{GCS}}\approx 1.5J$) |
| [fig5_finite_h_and_thermal.pdf](fig5_finite_h_and_thermal.pdf) | [fig5_finite_h.csv](fig5_finite_h.csv), [thermal_qsk.csv](thermal_qsk.csv) | (a) Fig. 5 dual-axis $\chi_{\mathrm{sg}}/N$ & $C(N)$ for $h/J \in \{0, 0.2, 0.5, 1\}$ at $N=50$; (b) Fig. S1 total $M_x$ (ED vs GCS, CS at $N=8,12$); (c–d) Bonus Fixed-Ancilla Thermal Chart B vs Thermal CS vs exact thermal ED at $N=8$ |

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
  optimized via our $O(N^3)$-time, $O(N^2)$-memory division-free Schur natural-gradient solver (`qsk.optimize_chart_b` calling `spin_cartan.solve_metric_schur` + `ChartBState.retract_step`).
  - **Saddle-point note:** At $w = I$ and $M = 0$, $V(M)$ commutes with $\sigma_n^z$, giving a stationary saddle in $M$. Initializing the outer frame at $w_n = \exp(-i\frac{\pi}{8}\sigma_n^x)$ rotates body $(y, z)$ by $\pi/4$ so $\langle \sigma_n^z \sigma_m^z \rangle$ couples linearly to $M_{nm}$ through $C^{yz} + C^{zy}$, recovering the exact large-$g$ second-order perturbation theory energy gain
    $$\frac{\overline{E_{\mathrm{CS}} - E_{\mathrm{GCS}}}}{N} = \frac{N-1}{N}\frac{J^2}{8g} \xrightarrow{N\to\infty} \frac{J^2}{8g}$$
    at $M_{nm}^* = J_{nm}/g$ in $\sim 12$ steps.
- **Observables:**
  - Normalized energy error: $\epsilon(g) = \overline{E_{\mathrm{var}} - E_{\min,\mathrm{ED}}} / \overline{E_{\max,\mathrm{ED}} - E_{\min,\mathrm{ED}}}$.
  - Spin-glass susceptibility (Eq. (5), **including** the diagonal $n = m$ term where $\langle (\sigma_n^z)^2 \rangle = 1$):
    $$\chi_{\mathrm{sg}} = \frac{1}{N} \sum_{n,m=1}^N \overline{\langle \sigma_n^z \sigma_m^z \rangle^2}, \qquad \chi_{\mathrm{sg}}(0) = N,\quad \chi_{\mathrm{sg}}(\infty) = 1,\quad \frac{\chi_{\mathrm{sg}}}{N} \in \left[\frac{1}{N}, 1\right].$$
  - Total transverse magnetization (Fig. S1): $M_x = \sum_{n=1}^N \overline{\langle \sigma_n^x \rangle} \in [0, N]$.
  - Subsystem Rényi-2 entropy in **bits** (base-2) for $A = \{0, \dots, L-1\}$: $S_2(L; N) = -\log_2 \operatorname{Tr}(\rho_A^2)$, fitted by Eq. (6) using natural log:
    $$S_2(L; N) = A(N) \ln\!\left[1 + \frac{B(N)}{\pi} \sin\!\left(\frac{\pi L}{N}\right)\right] = \frac{C(N) N}{B(N)} \ln\!\left[1 + \frac{B(N)}{\pi} \sin\!\left(\frac{\pi L}{N}\right)\right], \qquad C(N) = \frac{A(N) B(N)}{N}.$$
    Reparameterizing in $(C, B)$ removes the $B \to 0^+$ collinearity; when $B \le 10^{-10}$ (pure sine arch at $g = 0.1$), `A_fit` is left blank (`NaN`) while $C(N)$ remains finite and well-conditioned.
  - Thermal Chart B entropy $S(\rho) = -\operatorname{Tr}(\rho \ln \rho)$ is reported in **nats** per [`NOTATION.md`](../../NOTATION.md) ($\max S/N = \ln 2 \approx 0.6931$ nats).

### 2. Documented discrepancies in `2204.02923`

1. **Random Weighted Graph State (WGS) off-diagonal variance: $1/N$ (text) vs $1/(2N)$ (GOE / Fig. 3 bottom plot).**
   For a random WGS $|\Psi\rangle = V(M)|+\cdots+\rangle$ with symmetric zero-diagonal Gaussian phases $M_{pq} \sim \mathcal{N}(0, \sigma^2)$ ($p < q$), the exact single-spin purity is
   $$q_1 = \frac{1}{2} + \frac{1}{2}\prod_{k=2}^N \cos^2\!\left(\frac{M_{1k}}{2}\right), \qquad \mathbb{E}\!\left[\cos^2\!\left(\frac{M_{1k}}{2}\right)\right] = \frac{1 + e^{-\sigma^2/2}}{2}.$$
   - With the **text Eq. (534) off-diagonal variance** $\sigma^2 = 1/N$, the $N \to \infty$ volume-law slope is $C = -\log_2\big((1 + e^{-1/4})/2\big) = 0.1691\text{ bits/spin}$ and half-system peaks reach $2.13, 4.28, 6.38, 8.50$ bits at $N = 50, 100, 150, 200$.
   - With the **standard GOE off-diagonal variance** $\sigma^2 = 1/(2N)$ (e.g. from symmetrizing $M = (G + G^T)/2$ with $G_{pq} \sim \mathcal{N}(0, 1/N)$), the $N \to \infty$ slope is $C = -\log_2\big((1 + e^{-1/8})/2\big) = 0.0874\text{ bits/spin}$ and half-system peaks reach $1.11, 2.19, 3.28, 4.37$ bits — matching the plotted Fig. 3 bottom panel peaks ($1.07, 2.15, 3.23, 4.30$ bits) within $\sim 1.5\%$ sampling spread. Both ensembles are retained in [fig3_entropy.csv](fig3_entropy.csv) and plotted side-by-side in [fig3_4_entropy.pdf](fig3_4_entropy.pdf)(b).
2. **Supplemental Material factor-of-2 notation in $V(M)$ pair sums.**
   Because $\sum_{p,q} M_{pq} \sigma_p^z \sigma_q^z = 2 \sum_{p<q} M_{pq} \sigma_p^z \sigma_q^z$, writing the entangler with an unrestricted pair sum $\sum_{p,q}$ vs ordered pair sum $\sum_{p<q}$ introduces a factor of $2$ in the phase convention $V(M) = \exp(-i\frac{1}{4}\sum_{p<q} M_{pq}\sigma_p^z \sigma_q^z) = \exp(-i\frac{1}{8}\sum_{p,q} M_{pq}\sigma_p^z \sigma_q^z)$. In our implementation both `spin_cartan.body_moments` and `entanglement_mc.py` use the exact ordered-pair convention validated to $10^{-13}$ against dense $2^N$ ED in [`test_group_qsk.py`](../../test/variational/test_group_qsk.py) and to $< 6.3 \times 10^{-4}$ against `renyi2_purity_exact` in [entanglement_mc.py](entanglement_mc.py).

## Quantitative results vs `2204.02923`

| Quantity | Published / Analytic target | FlowNGS reproduction | Notes |
|---|---|---|---|
| Fig. 1 peak $\epsilon_{\mathrm{CS}}$ ($N=8,12$) | $\approx 0.025\text{--}0.030$ near $g \approx 1.2J$ | $0.0269\pm0.0008$ ($N=8$), $0.0268\pm0.0007$ ($N=12$) at $g=1.15J$ | $64, 48$ disorder realizations |
| Fig. 1 peak $\epsilon_{\mathrm{GCS}}$ ($N=8,12$) | $\approx 0.004\text{--}0.006$ near $g \approx 0.8J$ | $0.00466\pm0.00028$ ($N=8$), $0.00393\pm0.00026$ ($N=12$) at $g=0.75J$ | $5.8\times\text{--}6.8\times$ error reduction vs CS |
| Fig. 1 large-$g$ $\epsilon$ at $g=3J$ ($N=12$) | CS $\approx 0.0064$, GCS $\ll 10^{-3}$ | CS $0.00615$, GCS $0.000028$ | $220\times$ reduction; GCS captures exact PT2 |
| Fig. 1 inset $(E_{\mathrm{CS}}-E_{\mathrm{GCS}})/N$ at $g=3J$ | PT2 $\frac{N-1}{N}\frac{1}{24} \to 0.04167$ | $0.0394$ ($N=8$) $\to 0.0409$ ($N=64$) $\to 0.0417$ ($N=100$) | Matches PT2 ($0.0413$ at $N=100$) within $1\%$ |
| Fig. 1 inset $(E_{\mathrm{CS}}-E_{\mathrm{GCS}})/N$ at $g=1.5J$ | Extensive $O(1)$ gain $\approx 0.06\text{--}0.07$ | $0.0706$ ($N=8$), $0.0691$ ($N=32$), $0.0628$ ($N=100$) | Non-vanishing extensive gain as $N\to\infty$ |
| Fig. 2 left $\chi_{\mathrm{sg}}$ ($N=12, g=1J$) | ED $\approx 1.6$, GCS tracks ED closely | ED $1.590$, GCS $1.561$, CS $2.515$ | GCS eliminates CS over-ordering |
| Fig. 2 right transition kink ($N=20,50,100$) | $g_c^{\mathrm{GCS}} \approx 1.5J$ vs $g_c^{\mathrm{CS}} = 2.0J$ | At $N=100$: GCS $0.0114$ ($1.6$) $\to 0.0127$ ($1.5$) $\to 0.0206$ ($1.35$); CS $0.0101$ ($2.0$) $\to 0.0320$ ($1.6$) | Clear shift from $2.0J$ down to $\approx 1.5J$ |
| Fig. 3 bottom WGS peaks ($\mathrm{Var}=1/(2N)$) | $1.07, 2.15, 3.23, 4.30$ bits ($N=50..200$) | $1.112, 2.186, 3.280, 4.373$ bits; $C = 0.0864\text{--}0.0885$ | Matches analytic $C = 0.0874$ bits/spin |
| Fig. 3 bottom WGS ($\mathrm{Var}=1/N$, text) | Analytic $C = 0.1691$ bits/spin | Peaks $2.127, 4.281, 6.382, 8.498$ bits; $C = 0.1656\text{--}0.1704$ | Matches text Eq. (534) analytic slope |
| Fig. 4 $C(N)$ peak sharpening ($N=30,50,100$) | Sharpens toward $g_c^{\mathrm{GCS}} \approx 1.5J$ | Peak shifts $g = 1.20 \to 1.35 \to 1.45J$ ($C = 0.103, 0.089, 0.087$) | Matches large-$g$ PT $C(3J) = 0.0199$ ($0.020\text{--}0.021$) |
| Fig. 5a finite-$h$ crossover ($N=50$) | $h > 0$ smears $\chi_{\mathrm{sg}}/N$ & suppresses $C$ | Peak $C$: $0.089$ ($h=0$) $\to 0.073$ ($0.2$) $\to 0.052$ ($0.5$) $\to 0.039$ ($1.0$) | $\chi_{\mathrm{sg}}/N(1.5J)$ rises $0.023 \to 0.114$ |
| Fig. S1 $M_x$ ($N=12, g=1.0, 2.0, 3.0J$) | GCS closely matches ED | $g=1$: ED $10.32$, GCS $10.42$, CS $9.38$; $g=2$: ED $11.65$, GCS $11.66$, CS $12.00$ | Exact $M_x(0)=0, M_x(\infty)=N$ limits |
| Bonus Thermal Chart B ($N=8$, $24$ samples) | Variational bound $F_{\mathrm{ED}} \le F_{\mathrm{TB}} \le F_{\mathrm{CS}}$ | Satisfied for all $24 \times 2 \times 9 = 432$ solves; at $g=0.5, T=0.8$: $F/N = -0.920$ (ED), $-0.865$ (TB), $-0.808$ (CS) | Halves thermal CS free-energy error; tracks $S/N$ and melting of $\chi_{\mathrm{sg}}(T)$ |

Note on $g = 0, N = 12$ in [fig1_energy.csv](fig1_energy.csv): with 8 continuous random starts of `optimize_product_spin`, 2 of 48 spin-glass realizations settled in excited classical Ising local minima, producing $\epsilon(0) = 0.00171$ (both CS and GCS). All variational energies satisfy $E_{\mathrm{var}} \ge E_{\min,\mathrm{ED}}$ and $F_{\mathrm{var}} \ge F_{\mathrm{ED}}$ within $10^{-8}$.

## Scaling notes

- **Algorithmic complexity:** Product CS optimization costs $O(N^2)$ per step; pure and thermal Chart B natural-gradient steps cost $O(N^3)$ time and $O(N^2)$ RAM via the spatial-tiled `_q_products` `custom_vjp` and division-free Schur complement in [`spin_cartan.py`](../../src/flowngs/geometry/spin_cartan.py). Spin-1 Monte Carlo purity estimation costs one batched GEMM `(batch_size, nA) @ (nA, nB)` per chunk.
- **Local CPU timing (20-core Apple Silicon, 8-way `pmap(lax.map)`):** full run completed in **344.6 s** (`N=8,12` ED+CS+GCS: 45.7 s; `N=16,32,64` inset: 39.6 s; `N=20,30,50,100` sweeps: 203.1 s; Random WGS `N=50..200`: 10.1 s; finite-$h$ `N=50`: 38.4 s; Thermal Chart B `N=8`: 7.7 s).
- **GPU production scaling:** On a single MPCDF TQO A100 GPU (`JAX_PLATFORMS=cuda`), `_make_sharded_executor` automatically switches to `jax.jit(jax.vmap(...))` for full SIMD batching across realizations, scaling to $N = 200$ and `1000` disorder realizations via [submit_tqo.slurm](submit_tqo.slurm).
