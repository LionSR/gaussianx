# Quantum Sherrington–Kirkpatrick model (QSK) — Chart B GCS & Thermal Chart B

[Schindler, Guaita, Shi, Demler & Cirac, *Variational Ansatz for the Ground State of the Quantum Sherrington–Kirkpatrick Model* (`arXiv:2204.02923`)](https://arxiv.org/abs/2204.02923v2) · [Guaita, Hackl, Shi, Hubig, Demler & Cirac, *Generalization of group-theoretic coherent states for variational calculations* (`arXiv:2012.12162`)](https://arxiv.org/abs/2012.12162)

[Reproduction script](reproduce_qsk.py) · [Spin-1 MC Rényi-2 estimator](entanglement_mc.py) · [GPU Slurm template](submit_slurm.sh) · [Library model](../../src/gaussianx/models/qsk.py) · [Chart B geometry](../../src/gaussianx/geometry/spin_cartan.py)

- **Target:** Ground-state energy error $\epsilon$, spin-glass susceptibility $\chi_{\mathrm{sg}}$, subsystem Rényi-2 entropy $S_2(L; N)$, longitudinal-field crossover and transverse magnetization in Figs. 1–6 of `arXiv:2204.02923v2`. The thermal Chart B free energy is an independent check.
- **Results:** see the [benchmark record](../../docs/benchmarks/spin_glasses/schindler_2022_qsk.yml), which quotes every number from the CSVs here.
- **Discrepancies documented:** Random weighted graph state (WGS) peaks in Fig. 3 bottom follow GOE off-diagonal variance $\sigma^2 = 1/(2N)$ ($C = 0.0874$ bits/spin) while [Eq. (21)](https://arxiv.org/html/2204.02923v2#S0.E21) quotes $\sigma^2 = 1/N$ ($C = 0.1691$ bits/spin); Supplemental Material pair sums differ by a factor of $2$ between unrestricted and ordered pair indexing.

From the repository root with `.[benchmarks]` installed (the exact comparisons of Figs. 1, 2 and 6 also need the `quspin` extra):

~~~sh
# 1. Validate spin-1 Monte Carlo purity against exact partial trace (N = 10, 12; |Δq|, |ΔS2| < 1e-3)
JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/qsk/entanglement_mc.py

# 2. Regenerate all 6 CSV datasets and 4 PDF figures (~5.8 min on 8-way Apple Silicon CPU)
JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/qsk/reproduce_qsk.py

# 3. Run one sharded N = 150 Fig. 5 finite-h job (100 realizations, 11 h values, 31 g values) and merge all 100 shards
JAX_PLATFORMS=cuda .venv/bin/python -B benchmarks/qsk/reproduce_qsk.py --finite-h-size 150 --samples 100 --finite-h-shards 100 --finite-h-shard 0 --mc-samples 16384
JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/qsk/reproduce_qsk.py --finite-h-size 150 --finite-h-shards 100

# 4. Re-render figures only from saved CSVs (~2 s)
JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/qsk/reproduce_qsk.py --plot-only
~~~

This benchmark was verified with JAX 0.12.1 (CPU, 8 host devices, scoped `jax.enable_x64()`), NumPy, SciPy, pandas, and Matplotlib. For full-scale $N = 200$, $n_{\mathrm{samples}} = 1000$ GPU production sweeps on Slurm GPU nodes, adapt and submit [submit_slurm.sh](submit_slurm.sh).

## Outputs

| Figure | Data CSV(s) | Paper target & scope |
|---|---|---|
| [fig1_energy.pdf](fig1_energy.pdf) | [fig1_energy.csv](fig1_energy.csv) | Fig. 1 main ($\epsilon$ vs $g/J$ for CS, GCS, ED at $N=8,12,16,22$, `1000` samples) + inset ($(E_{\mathrm{CS}}-E_{\mathrm{GCS}})/N$ vs $N \in \{8,12,16,22,32,64,100\}$ + PT2 asymptote) |
| [fig2_chi_sg.pdf](fig2_chi_sg.pdf) | [fig2_chi_sg.csv](fig2_chi_sg.csv) | Fig. 2 left ($\chi_{\mathrm{sg}}$ ED vs GCS, CS at $N=8,12,16,22$, `1000` samples) + right zoom ($\chi_{\mathrm{sg}}/N$ on $g/J \in [1.0,2.3]$ for $N=20,50,100,200$, `1000` samples each: GCS kink near $1.5J$ vs CS kink at $2.0J$) |
| [fig3_4_entropy.pdf](fig3_4_entropy.pdf) | [fig3_entropy.csv](fig3_entropy.csv), [fig4_C_vs_g.csv](fig4_C_vs_g.csv) | Fig. 3 top (QSK GCS $S_2(L;N)$ at $g=J, h=0$ for $N=30,50,100,200$, `1000` samples + Eq. (6) fit), Fig. 3 bottom (Random WGS at $N=50,100,150,200$ for both $\mathrm{Var}=1/(2N)$ and $1/N$), Fig. 4 ($C(N)$ vs $g/J$ sharpening at $g_c^{\mathrm{GCS}}\approx 1.5J$ up to $N=200$) |
| [fig5_finite_h_and_thermal.pdf](fig5_finite_h_and_thermal.pdf), [fig5_finite_h.pdf](fig5_finite_h.pdf) | [fig5_finite_h.csv](fig5_finite_h.csv), [thermal_qsk.csv](thermal_qsk.csv) | (a) [Fig. 5](https://arxiv.org/html/2204.02923v2#S0.F5) dual-axis $\chi_{\mathrm{sg}}/N$ & $C(N)$ for $h/J = 0, 0.1, \dots, 1$ at $N=150$ (`100` realizations, `16,384` MC samples); (b) [Fig. 6](https://arxiv.org/html/2204.02923v2#S0.F6) total $M_x$ (ED vs GCS, CS at $N=8,12,16,22$); (c–d) Independent check of fixed-ancilla thermal Chart B vs Thermal CS vs exact thermal ED at $N=8$ |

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

## Scaling notes

- **Algorithmic complexity:** Product CS optimization costs $O(N^2)$ per step. Pure and thermal Chart B natural-gradient steps cost $O(N^3)$ time and $O(N^2)$ RAM via the spatially tiled `_q_products` `custom_vjp`, zero-scatter `_interleave_2x2` Gram assembly, and division-free Schur complement in [`spin_cartan.py`](../../src/gaussianx/geometry/spin_cartan.py). Spin-1 Monte Carlo purity estimation costs one batched GEMM `(batch_size, nA) @ (nA, nB)` per chunk.
- **Full-scale GPU/APU production timing:** On a single AMD Instinct MI300A APU (`GAUSSIANX_GPU_BATCH=256`, `1000` realizations up to `N = 200`, `16,384` MC samples), the entire 6-stage paper reproduction completed in **`6,426.9 s` (`1 h 47 m`)**:
  - Large-$N$ sweeps `N=20..200 × 1000` samples: `40.9 s / 79.5 s / 231.0 s / 724.8 s / 4637.0 s`.
  - Random WGS `N=50..200`: `7.9 s`; Thermal Chart B `N=8 × 64`: `29.2 s`.
  - Sharded Fig. 5 production `N=150 × 100` realizations × `11` fields $h/J = 0, 0.1, \dots, 1$ × `31` fields $g/J = 0, 0.1, \dots, 3$ (`16,384` MC samples): `1,058` of `1,100` `(shard, h)` files in `3,759.2` Intel Xeon CPU core-hours (1 core per shard) plus the remaining `42` files in `0.45` NVIDIA V100 GPU-hours (`3:26–4:12` per 6-field shard on 1× V100).
  - Replacing strided 2D scatter operations in `build_local_gram_blocks` with contiguous `stack + reshape` produced a `69.4×` kernel speedup and an `18.0×` end-to-end MI300A speedup.
