# Bosonic Multi-Gaussian AD-TDVP Benchmarks (LCGS Phase 4)

- **Target:** Automatic-differentiation time-dependent variational principle (AD-TDVP) for bosonic linear combinations of Gaussian states (`GaussianSum` of `Coherent` or pure squeezed `BosonGaussian` branches), following Bourassa et al. (`arXiv:2103.05530`) and Tosca–Ciuti (`arXiv:2507.14076`).
- **Key result:** On the Kerr cat-state revival, $M = 6$–$8$ coherent branches maintain exact Fock-ED fidelity $F(t) > 0.999$ with $< 10^{-9}$ energy drift; on the Bose–Hubbard dimer, $M = 4$ squeezed branches keep symplectic purity to $5.6\times 10^{-16}$ and reach $F(10) = 0.909$.
- **Run the full cached sweep and render the figure** from the repository root:

```bash
.venv/bin/python benchmarks/lcgs_boson/run_boson_tdvp.py
```

## Method and artifacts

All trajectories run through `gaussianx.driver.RealTime(H, state, dt=..., integrator="gl4")` using the 4th-order symplectic Gauss–Legendre integrator (`gl4`), blockwise projective quantum geometric tensor $(g, \omega)$, skew-symmetric smooth Tikhonov Kähler regularization $\Omega_{\mathrm{reg}} = -F_2(g)\,\omega\,F_2(g)$ (preserving $\mathrm{d}E/\mathrm{d}t \equiv 0$), and Schrödinger ray-gauge fixing $\langle\Psi|\dot\Psi\rangle = -i E \langle\Psi|\Psi\rangle$.

Runs are cached in content-addressed directories under `runs/` via `gaussianx.experiment` (`Config`, `Choice`, `Resources`, `Run`, `cache_or_run`, `records`, `run_cli`) and exported to [summary.csv](summary.csv), [kerr_trajectories.csv](kerr_trajectories.csv), [bose_hubbard_trajectories.csv](bose_hubbard_trajectories.csv), and [fig1_boson_multi_gaussian_tdvp.pdf](fig1_boson_multi_gaussian_tdvp.pdf).

## 1. Kerr oscillator cat-state collapse and revival

$$H = \omega \hat{n} + \frac{K}{2} \hat{n}(\hat{n} - 1), \qquad \omega = 1.0,\; K = 0.5,\; \alpha_0 = 1.2,\; t \in [0, 4\pi]$$

Exact 1-mode Fock ED (`n_max = 30`) provides the reference, using GL4 step `dt = 0.0008` and regularization `reg = 1e-6`:

| Run ID | $M$ | Ansatz | $\max\vert \Delta E\vert $ | $\max\vert \Delta \Vert \Psi\Vert^2\vert $ | $\max\vert \Delta\langle \hat{x}\rangle\vert $ | $\min F(t)$ | $F(T_{\mathrm{rev}})$ |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `ed626f13c8` | 1 | Coherent | `2.64e-14` | `1.79e-14` | `4.603` | `0.00396` | `0.00396` |
| `df8c1fa315` | 4 | Coherent | `1.62e-09` | `1.93e-10` | `0.1553` | `0.97661` | `0.97661` |
| `5f402a720c` | 6 | Coherent | `7.38e-10` | `1.46e-10` | `0.0181` | `0.99949` | `0.99982` |
| `d418cb4ae6` | 8 | Coherent | `2.12e-10` | `1.20e-10` | `0.0141` | `0.99919` | `0.99927` |

The initial branch ring is not the same for every $M$: `run_boson_tdvp.py` uses `ring_radius = 0.72` for $M \ge 8$ and the default `0.50` otherwise. These radii were set by hand per $M$; the sensitivity of the fidelities to them was not scanned. The multi-branch initial state is a fit to the coherent state, with initial fidelity `0.99984` ($M = 4$), `0.9999997` ($M = 6$) and `0.9999999` ($M = 8$) (`init_fidelity` in [summary.csv](summary.csv)), so part of the $M = 4$ error is present at $t = 0$.

A single coherent state ($M = 1$) oscillates at constant amplitude and misses quantum collapse, the $t = 2\pi$ two-component cat state, and the $t = 4\pi$ revival ($F = 0.004$). With $M = 6$–$8$ coherent branches, AD-TDVP tracks exact Fock ED across the full revival cycle with $F(t) > 0.999$ and sub-$10^{-9}$ GL4 energy drift.

## 2. Bose–Hubbard dimer double-well tunneling

$$H = -J (b_0^\dagger b_1 + b_1^\dagger b_0) + \frac{U}{2} \sum_{i=0}^{1} \hat{n}_i(\hat{n}_i - 1), \qquad J = 1.0,\; U = 0.8,\; |\Psi(0)\rangle = |1.2, 0\rangle,\; Jt \in [0, 10]$$

Exact 2-mode Fock ED (`n_max = 12` per site, Hilbert dimension 144) provides the reference, using GL4 step `dt = 0.005` and regularization `reg = 1e-6`:

| Run ID | $M$ | Ansatz | $\max\vert \Delta E\vert $ | $\max\vert \Delta \Vert \Psi\Vert^2\vert $ | $\max\Vert \Gamma_b \sigma \Gamma_b - \sigma\Vert_\infty$ | $\max\vert \Delta\langle \hat{n}_0 - \hat{n}_1\rangle\vert $ | $\min F(t)$ | $F(10)$ |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `10ee7c861f` | 1 | Coherent | `5.00e-12` | `2.44e-15` | `0` | `1.477` | `0.06397` | `0.06397` |
| `6120562e9b` | 4 | Coherent | `1.59e-08` | `2.25e-08` | `0` | `0.664` | `0.58442` | `0.58442` |
| `8f96349cf1` | 4 | Squeezed | `6.52e-08` | `9.16e-08` | `5.55e-16` | `0.144` | `0.90694` | `0.90911` |
| `a60b9c8a30` | 8 | Coherent | `3.71e-07` | `9.43e-08` | `0` | `0.123` | `0.93701` | `0.94057` |

The initial branch seeds are again set by hand per run: the $M = 8$ coherent run uses `BoseHubbardDimer(r0=0.50, r1=0.45, phase_offset=0.70)`, while the $M = 1$ and both $M = 4$ runs use the defaults `r0=0.42, r1=0.34, phase_offset=0.35`. The sensitivity to these seeds was not scanned. Initial fidelities are `0.99154` for both $M = 4$ runs and `0.99988` for $M = 8$ (`init_fidelity` in [summary.csv](summary.csv)); the $M = 4$ states therefore start `0.8%` away from the exact initial state.

Single-Gaussian mean-field ($M = 1$) exhibits undamped Josephson oscillations ($F(10) = 0.064$). Multi-Gaussian AD-TDVP reproduces interaction-induced tunneling collapse and revivals: $M = 4$ squeezed branches preserve symplectic purity to $5.6 \times 10^{-16}$ and reach $F(10) > 0.90$, matching the accuracy of $M = 8$ coherent branches.

## Additional commands

```bash
# Force recomputation or inspect CLI flags (tyro, zero argparse)
.venv/bin/python benchmarks/lcgs_boson/run_boson_tdvp.py --help
.venv/bin/python benchmarks/lcgs_boson/run_boson_tdvp.py --force

# Inspect cached runs from the terminal
.venv/bin/python -m gaussianx.experiment list --root benchmarks/lcgs_boson/runs
.venv/bin/python -m gaussianx.experiment table --root benchmarks/lcgs_boson/runs
```
