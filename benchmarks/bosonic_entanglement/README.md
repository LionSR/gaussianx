# Bosonic Entanglement Production and Lyapunov Rates (`arXiv:1710.04279`)

Strict 1-to-1 reproduction of all seven numerical figures (`figure1.pdf` through `figure7.pdf`) from:

> L. Hackl, E. Bianchi, R. Modak, and M. Rigol, *Entanglement production in bosonic systems: Linear and logarithmic growth*, Phys. Rev. A **97**, 032321 (2018), [arXiv:1710.04279](https://arxiv.org/abs/1710.04279).

Analytical Gaussian trajectories and exact asymptotic production rates $(\Lambda_A, C_A)$ are computed in Layer 3 (`gaussianx.observable.entanglement`: `symplectic_lyapunov_spectrum`, `subsystem_lyapunov_rate`, `boson_gaussian_entanglement_trajectory`). Pair-sector evolutions up to Hilbert-space truncation $T = 100{,}000$ and short-time full `BosonFock` cross-checks live in Layer 4 (`gaussianx.models.bosonic_instability`). Runs are cached in content-addressed directories via `gaussianx.experiment` (`Config`, `Choice`, `Resources`, `Run`, `cache_or_run`, `run_cli`).

## Quick run

```sh
# Full reproduction at published truncations (T = 50,000 and T = 100,000; caches under runs/)
.venv/bin/python benchmarks/bosonic_entanglement/reproduce_1710_04279.py

# Re-render all 7 PDFs and 220-DPI WebPs from cached runs (~15 s)
.venv/bin/python benchmarks/bosonic_entanglement/reproduce_1710_04279.py --plot-only

# Inspect cached runs from the terminal
.venv/bin/python -m gaussianx.experiment table --root benchmarks/bosonic_entanglement/runs
```

## Computational resources

Measured on a single **ARM64 CPU workstation** (JAX CPU backend, IEEE `float64`, zero GPU required; 92 content-addressed trajectories cached via `gaussianx.experiment.cache_or_run`, maximum unitarity defect $\max_t \lvert \|\psi(t)\|_2 - 1 \rvert \le 3.59 \times 10^{-14}$ across all runs):

| Figure | Physical setup & Hilbert-space scale | Compute wall time |
|---|---|---:|
| Fig. 1 | Quadratic $\hat{H}(\Delta, 0)$, $\Delta \in \{1.5, 1.0, 0.5\}$, $|0,0\rangle$ & $|1,1\rangle$ vs. Gaussian bounds, $T = 50{,}000$, $t \in [0, 8]$ | `16.79 s` |
| Fig. 2 | Non-Gaussian $|1,1\rangle, |10,10\rangle, |50,50\rangle$, $U = 0$: $\Delta = 1.5$ ($T = 50{,}000$, $t \in [0, 2.5]$) and $\Delta = 1.0$ ($T = 100{,}000$, $t \in [1, 20]$) | `64.87 s` |
| Fig. 3 | Random state $|\mathrm{ran}\rangle$ ($n_{\max} = 100$, deterministic seed `1710`), $U = 0$, $T \in \{5{,}000, 10{,}000, 25{,}000\}$ | `20.06 s` |
| Fig. 4 | Non-quadratic $|0,0\rangle$ convergence: $\Delta = 1.5, U = 10^{-4}$ ($T \in \{1{,}000, 10{,}000, 20{,}000\}$) and $\Delta = 1.0, U = 10^{-6}$ ($T \in \{500, 3{,}000, 10{,}000\}$) | `4.65 s` |
| Fig. 5 | $|0,0\rangle$ saturation sweep ($T = 50{,}000$ main curves up to $t = 140$) + two 25-point $S_A^{\max}(U)$ insets ($U \in [10^{-4}, 10^{-1}]$ and $[10^{-6}, 10^{-3}]$) | `86.57 s` |
| Fig. 6 | Non-Gaussian $|1,1\rangle, |10,10\rangle, |50,50\rangle$ under $U = 10^{-4}$ ($\Delta = 1.5$) and $U = 10^{-6}$ ($\Delta = 1.0$), $T = 50{,}000$ | `92.99 s` |
| Fig. 7 | Random state $|\mathrm{ran}\rangle$ under $U = 10^{-4}$ ($T \in \{3{,}000, 10{,}000, 20{,}000\}$) and $U = 10^{-6}$ ($T \in \{5{,}000, 20{,}000, 30{,}000\}$) | `61.06 s` |
| **Compute total** | All 92 trajectories across Figs. 1–7 | **`346.99 s`** |
| **Plot-only re-render** | All 7 vector PDFs + 220-DPI WebPs from cache (`--plot-only`) | **`14.93 s`** |

## Key verification numbers

- **Exact symplectic spectrum & `BosonFock` cross-check (`cutoff = 24`, $t \in [0, 0.4]$):**
  - $\Delta = 1.5$ (hyperbolic): $h_{\mathrm{KS}} = \Lambda_A = 2\sqrt{\Delta^2 - 1} = 2.236068$, $C_A = 0$; Gaussian vs. full `BosonFock` max difference `1.24e-13`.
  - $\Delta = 1.0$ (metastable Jordan): two $2 \times 2$ nilpotent Jordan blocks ($\dim_{\mathrm{meta}} = 4$), $\Lambda_A = 0$, $C_A = 2$; Gaussian vs. full `BosonFock` max difference `1.12e-14`.
  - $\Delta = 0.5$ (stable elliptic): $\Lambda_A = 0$, $C_A = 0$, bounded oscillations with exact period $\pi / \sqrt{1 - \Delta^2} = 3.627599$; Gaussian vs. full `BosonFock` max difference `6.36e-15`.
- **Fig. 1 ($|0,0\rangle$ & $|1,1\rangle$, $T = 50{,}000$):** Numerical $|0,0\rangle$ matches analytical Gaussian $S_A(t)$ to `1.19e-13` ($\Delta = 0.5$), `9.45e-13` ($\Delta = 1.0$), and `3.61e-4` ($\Delta = 1.5$, truncation tail onset at $t = 4.2$); $|1,1\rangle$ strictly obeys $S_A(|1,1\rangle, t) < S_A(\varrho_{|1,1\rangle}, t)$ everywhere (margin $\ge 0.170$ nats).
- **Fig. 2 (Non-Gaussian asymptotic rates):** Late-time linear slopes for $|50,50\rangle, |10,10\rangle, |1,1\rangle$ at $\Delta = 1.5$ ($t \in [1.5, 2.5]$) are `2.250, 2.255, 2.260` (approaching $\Lambda_A = 2.2361$ from above due to finite-$t$ curvature); late-time logarithmic slopes at $\Delta = 1.0$ ($t \in [10, 20]$, $T = 100{,}000$) are `1.9940, 1.9947, 1.9948`, confirming $C_A = 2$ for non-Gaussian Fock states.
- **Fig. 5 (Interaction saturation scaling):** First entropy maxima scale logarithmically with $U$: $S_A^{\max}$ drops from `9.186` ($U = 10^{-4}$) to `2.694` ($U = 10^{-1}$) with slope $\mathrm{d}S_A^{\max}/\mathrm{d}\ln U = -0.950$ at $\Delta = 1.5$, and from `7.496` ($U = 10^{-6}$) to `4.058` ($U = 10^{-3}$) with slope $-0.498 \approx -1/2$ at $\Delta = 1.0$.

## Generated files

- `reproduce_1710_04279.py` — typed `gaussianx.experiment` driver reproducing Figs. 1–7.
- `repro_1710_fig1.pdf` through `repro_1710_fig7.pdf` — timestamp-free vector PDF figures (220-DPI WebP copies live under `docs/assets/benchmarks/hackl_2018_entanglement_production/`).
- `data/summary_1710_04279.json` — full Lyapunov audit, per-figure timings, norm defects, and verification numbers.
- `data/fig5_smax_vs_U.csv` — all 50 inset $(U, t_{\max}, S_A^{\max})$ data points for Fig. 5(a–b).
