# Bosonic Multi-Gaussian AD-TDVP Benchmarks (LCGS Phase 4)

Reproducible verification of exact automatic-differentiation time-dependent variational principle (AD-TDVP) for bosonic linear combinations of Gaussian states (`GaussianSum` of `Coherent` or pure squeezed `BosonGaussian` branches), following Bourassa *et al.* (`arXiv:2103.05530`) and Tosca–Ciuti (`arXiv:2507.14076`).

All trajectories run directly through `gaussianx.driver.RealTime(H, state, dt=..., integrator="gl4")` using gaussianx's 4th-order symplectic Gauss–Legendre integrator (`gl4`), exact blockwise projective quantum geometric tensor $(g, \omega)$, strictly skew-symmetric smooth Tikhonov Kähler regularization $\Omega_{\mathrm{reg}} = -F_2(g)\,\omega\,F_2(g)$ (guaranteeing $\mathrm{d}E/\mathrm{d}t \equiv 0$), and exact Schrödinger ray-gauge fixing $\langle\Psi|\dot\Psi\rangle = -i E \langle\Psi|\Psi\rangle$.

## Benchmarks & Exact Results

Results are cached in content-addressed run directories under `runs/` via `gaussianx.experiment` (`Config`, `Choice`, `Resources`, `Run`, `cache_or_run`, `records`, `run_cli`) and exported to [`summary.csv`](summary.csv), [`kerr_trajectories.csv`](kerr_trajectories.csv), [`bose_hubbard_trajectories.csv`](bose_hubbard_trajectories.csv), and [`fig1_boson_multi_gaussian_tdvp.pdf`](fig1_boson_multi_gaussian_tdvp.pdf).

### 1. Kerr Oscillator Cat-State Collapse & Full Revival

$$H = \omega \hat{n} + \frac{K}{2} \hat{n}(\hat{n} - 1), \qquad \omega = 1.0,\; K = 0.5,\; \alpha_0 = 1.2,\; t \in [0, 4\pi]$$

Reference: exact 1-mode Fock ED (`n_max = 30`), GL4 timestep `dt = 0.0008`, `reg = 1e-6`.

| Run ID | $M$ | Ansatz | $\max|\Delta E|$ | $\max|\Delta \|\Psi\|^2|$ | $\max|\Delta\langle \hat{x}\rangle|$ | $\min F(t)$ | $F(T_{\mathrm{rev}})$ |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `ed626f13c8` | 1 | Coherent | `2.64e-14` | `1.79e-14` | `4.603` | `0.00396` | `0.00396` |
| `df8c1fa315` | 4 | Coherent | `1.62e-09` | `1.93e-10` | `0.1553` | `0.97661` | `0.97661` |
| `5f402a720c` | 6 | Coherent | `7.38e-10` | `1.46e-10` | `0.0181` | `0.99949` | `0.99982` |
| `d418cb4ae6` | 8 | Coherent | `2.12e-10` | `1.20e-10` | `0.0141` | `0.99919` | `0.99927` |

A single Gaussian ($M = 1$) oscillates at constant amplitude and fails to capture quantum collapse, the $t = 2\pi$ two-component cat state, or the $t = 4\pi$ revival ($F = 0.004$). With $M = 6$–$8$ coherent branches, AD-TDVP tracks exact Fock ED across the entire revival cycle with $F(t) > 0.999$ and sub-$10^{-9}$ GL4 energy drift.

### 2. Bose–Hubbard Dimer Double-Well Tunneling

$$H = -J (b_0^\dagger b_1 + b_1^\dagger b_0) + \frac{U}{2} \sum_{i=0}^{1} \hat{n}_i(\hat{n}_i - 1), \qquad J = 1.0,\; U = 0.8,\; |\Psi(0)\rangle = |1.2, 0\rangle,\; Jt \in [0, 10]$$

Reference: exact 2-mode Fock ED (`n_max = 12` per site, Hilbert dimension 144), GL4 timestep `dt = 0.005`, `reg = 1e-6`.

| Run ID | $M$ | Ansatz | $\max|\Delta E|$ | $\max|\Delta \|\Psi\|^2|$ | $\max\|\Gamma_b \sigma \Gamma_b - \sigma\|_\infty$ | $\max|\Delta\langle \hat{n}_0 - \hat{n}_1\rangle|$ | $\min F(t)$ | $F(10)$ |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `10ee7c861f` | 1 | Coherent | `5.00e-12` | `2.44e-15` | `0` | `1.477` | `0.06397` | `0.06397` |
| `6120562e9b` | 4 | Coherent | `1.59e-08` | `2.25e-08` | `0` | `0.664` | `0.58442` | `0.58442` |
| `8f96349cf1` | 4 | Squeezed | `6.52e-08` | `9.16e-08` | `5.55e-16` | `0.144` | `0.90694` | `0.90911` |
| `a60b9c8a30` | 8 | Coherent | `3.71e-07` | `9.43e-08` | `0` | `0.123` | `0.93701` | `0.94057` |

Single-Gaussian mean-field ($M = 1$) exhibits undamped Josephson oscillations ($F(10) = 0.064$). Multi-Gaussian AD-TDVP captures interaction-induced tunneling collapse and revivals, with $M = 4$ squeezed branches preserving symplectic purity to $5.6 \times 10^{-16}$ and matching the accuracy of $M = 8$ coherent branches ($F(10) > 0.90$).

## Reproducing

```bash
# Run full sweep (reuses hash-addressed cached runs automatically) and render figure
.venv/bin/python benchmarks/lcgs_boson/run_boson_tdvp.py

# Force recomputation or inspect CLI flags (tyro, zero argparse)
.venv/bin/python benchmarks/lcgs_boson/run_boson_tdvp.py --help
.venv/bin/python benchmarks/lcgs_boson/run_boson_tdvp.py --force

# Inspect cached runs from the terminal
.venv/bin/python -m gaussianx.experiment list --root benchmarks/lcgs_boson/runs
.venv/bin/python -m gaussianx.experiment table --root benchmarks/lcgs_boson/runs
```
