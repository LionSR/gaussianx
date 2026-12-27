# Ohmic impurity in the parity frame: Figs. 8–11

- **Target:** Figs. 8–11 of [Sec. IV of Shi, Demler & Cirac](https://arxiv.org/abs/1707.05902v1) (Eqs. (77)–(117)) for the Ohmic spin–boson model ($\omega_c = 1$, $k = n/N_b$, $g_k = \sqrt{2\alpha k/N_b}$) and mapped anisotropic Kondo model ($\alpha = (1 - J_\parallel/4\pi)^2$), using one Gaussian reference $(\Delta_R, \Gamma_b)$ in the even parity sector ($\sigma_x = -1$).
- **Key result:** Fixed-point and imaginary-time flows agree to $10^{-12}$ in $m_x$; bitmap checks identify a finite stopping time ($\tau \approx 450$ to $500$) in Fig. 8(c), a caption typo and $100\times$ rescaling in Fig. 11(a)–(c), and linear scaling of the Fig. 11(f) crossover time with $N_b$.
- **Quick equilibrium reproduction** (35 s on CPU with x64):

```sh
JAX_PLATFORMS=cpu MPLBACKEND=Agg python -B -m benchmarks.impurity.run
```

[Comparison figure](published.pdf) · [all deviations](comparison.csv) · [equilibrium grid](equilibrium.csv) · [imaginary-time histories](flow_points_summary.csv) · [quench traces](quench/traces.csv) · [step](quench/steps.csv), [bath-size](quench/sizes.csv), [crossover](quench/crossover.csv) and [recurrence](quench/recurrence.csv) tables · [digitized panels](published/) · [library module](../../src/gaussianx/models/impurity.py) · [tests](../../test/variational/test_impurity.py)

All published reference numbers below are digitized from the arXiv source bitmaps and never enter any calculation.

## Key findings against the published figures

1. **Fig. 8(d) $\mathcal N_\perp$ is an ansatz-projection error, separate from solver convergence.** Eq. (115) evaluates $\mathcal N_\perp = (\Delta^2/4)\thinspace P(n\ge 3)$ for a Poisson variable of mean $s = 4y = \Delta_R^T\Gamma_b^{-1}\Delta_R$, measuring the squared norm of $H|\Psi\rangle$ outside the Gaussian tangent space (verified independently in Fock space). It is bounded by $\Delta^2/4$ and stays insensitive to numerical convergence of the stationary state.
2. **Fig. 8(c) matches vacuum imaginary-time evolution stopped near $\tau \approx 450$ to $500$.** Converged flow and fixed-point results agree to $10^{-12}$ in $m_x$, whereas drawn $m_x$ curves at $\Delta = 0.01, 0.1$ lie up to 19% higher (rms 0.028 decades across the three cuts, three pixels); sampling at $\tau = 500$ matches all three cuts to 0.008 decades (under one pixel), implying an unstated stopping time. At $\alpha = 1, \Delta = 0.35$, both the fixed point and $\tau = 500$ give $\mathcal N_\perp = 0.01526$, exceeding $1.5\times 10^{-2}$ by 1.8% (below the $0.002$ color-band width).
3. **Fig. 11(c) plots $\alpha = 1$ (text) at $\Delta = 0.01$, while the caption lists $\alpha = 1.2$.** Across panels (a)–(c), the plotted $\mathcal N_\perp$ equals $100\times$ Eq. (115), matching Eq. (115) divided by $\Delta$.
4. **Fig. 11(d)–(f) match at $N_b = 200$, with effects of finite $N_b$ and of $J_\perp = 0$.** Panels (d) and (e) agree with the exactly solvable $J_\perp = 0$ response within 1.9%. In panel (f), the sign-change time grows roughly linearly with bath size, from $t = 13.5$ at $N_b = 50$ to $t = 1090$ at $N_b = 1600$.

## Reproduction

From the repository root with `uv pip install -e '.[benchmarks]'` and x64 on CPU:

```sh
export JAX_PLATFORMS=cpu MPLBACKEND=Agg
python -B -m benchmarks.impurity.run                      # equilibrium.csv, kondo.csv, equilibrium.pdf   (35 s)
python -B -m benchmarks.impurity.flow points --jobs 16    # flow_points*.csv                               (4.6 core-hours)
python -B -m benchmarks.impurity.flow cuts --jobs 16      # flow_cuts*.csv                                 (16.1 core-hours)
python -B -m benchmarks.impurity.quench benchmarks/impurity/quench                # reference: N_b=200, dt=0.125 (15 s)
python -B -m benchmarks.impurity.quench R/steps --steps 0.25 0.125 0.0625
python -B -m benchmarks.impurity.quench R/sizes --modes 50 100 200 400 800
python -B -m benchmarks.impurity.quench R/crossover --modes 50 100 200 400 800 1600 --periods 0.15 --no-density --cases kondo_Jperp1_Jpar-0.2
python -B -m benchmarks.impurity.quench R/recurrence --modes 25 50 100 200 --periods 1.5 --no-density \
    --cases sb_alpha0.5_Delta0.01 sb_alpha1_Delta0.01 kondo_Jperp0.1_Jpar0.2 kondo_Jperp1_Jpar-0.2
python -B -m benchmarks.impurity.convergence R            # quench/{steps,sizes,crossover,recurrence}.csv
python -B -m benchmarks.impurity.digitize SOURCE          # published/*.csv; needs the digitize extra
python -B -m benchmarks.impurity.compare                  # comparison.csv, flow_times.csv, published.pdf
```

Here `R` is any scratch directory and `SOURCE` is the extracted [arXiv e-print](https://arxiv.org/e-print/1707.05902v1). Quench and flow commands checkpoint tables after each finished run; the four `R/` scratch batches are omitted from the repository while their four summary tables are tracked. Assign one CPU thread per flow worker (`OMP_NUM_THREADS=1`, `XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"`).

Cross-machine regeneration of `equilibrium.csv` matches to the last printed digit: maximum differences were $10^{-11}$ in $m_x$ and `max_SX`, $10^{-12}$ in $\mathcal N_\perp$, and zero in $E$, with the flow field below $2.5\times 10^{-13}$ on both machines. Because the $10^{-12}$ step-size stopping criterion sits near floating-point rounding noise on slowly contracting rows, `iterations` differed by up to 71 in 213 of 550 rows while physical observables stayed unchanged.

## Digitization

[digitize.py](digitize.py) extracts the ~220 dpi (mostly JPEG) bitmaps from `EGSB.pdf`, `Kondo.pdf`, and `EGSBRT.pdf`. Axes are calibrated from the drawn frames and checked against tick-label spacing for logarithmic decades and Fig. 10 limits. Line plots record one vertex per pixel column. Filled maps decode the accompanying color bar by hue—avoiding bias from the white facet grid in Fig. 11(d)–(f)—and take cell medians ($0.05\times 0.05$ in Fig. 8, $2\times 1$ in Fig. 11(d)–(e), and $2\times 10$ in Fig. 11(f)).

[calibration.csv](published/calibration.csv) lists one-pixel reading uncertainties for every digitized panel:

| Panel | Horizontal | Vertical | Value |
|---|---:|---:|---:|
| 8(c) | 0.0025 | 0.0095 decades | |
| 8(a), (b), (d) | 0.0027 | 0.003 | 0.0018, 0.0025, $4.2\times 10^{-5}$ |
| 10(b), (c), (d) | 0.23 | $3.6\times 10^{-5}$, $3.0\times 10^{-5}$, $1.7\times 10^{-4}$ | |
| 11(a), (b), (c) | 0.105 | 0.039, 0.031, 0.027 decades | |
| 11(d), (e), (f) | 0.40, 0.41, 0.44 | 0.14, 0.13, 1.3 | $5.6\times 10^{-5}$, $5.3\times 10^{-5}$, $1.3\times 10^{-4}$ |

Additional digitization constraints apply:

- **Color-bar endpoints:** Both ends vary brightness at fixed hue, making values within $1/16$ of either end uncertain by that amount ($\pm 8\times 10^{-4}$ in Fig. 11(d)–(e), $\pm 1.8\times 10^{-3}$ in Fig. 11(f)).
- **Facet shading:** Surface plots color each facet by one corner value, shifting outgoing wavepackets outward by roughly one radius unit.
- **Fig. 8(d) and Fig. 9:** Fig. 8(d) carries a single tick at `0` with hand-typeset labels `0.7` and `1.4` ($\times 10^{-2}$); setting the bar top to $1.4\times 10^{-2}$ aligns the drawn bands with $0, 0.002, \ldots, 0.014$ within $10^{-4}$. Fig. 9 is a perspective surface and remains undigitized.

## Fig. 8: tangent-space residual and imaginary-time convergence

**Tangent-space residual.** In the parity frame, $H = \tfrac14 R^T\varepsilon R - \tfrac12 g^T x - \tfrac{\Delta}{2} P$ with $P = e^{i\pi\sum b^\dagger b}$. Quadratic operators keep a Gaussian state within its tangent space (zero, one, and two excitations), whereas $P$ reflects the displacement into a state whose excitation number is Poisson-distributed with mean $s$. The weight outside the tangent space is $P(n \ge 3)$, yielding Eq. (115):

$$\mathcal N_\perp = \frac{\Delta^2}{4}\Bigl[1 - e^{-s}\bigl(1 + s + \tfrac{s^2}{2}\bigr)\Bigr],\qquad s = 4y.$$

In `test_fock_space_energy_and_tangent_residual`, projecting $H|\Psi\rangle$ off the four-parameter tangent span of a displaced squeezed state in a 90-level Fock space recovers this formula to $10^{-11}$, while the full energy variance is more than twice as large. Although the paper refers to $\mathcal N_\perp$ as both "energy variance" and the norm of $|\Psi_\perp\rangle$, Eq. (115) evaluates only the tangent-space projection norm. Numerical stationarity is measured separately by the maximum entry of the Eq. (30) flow field (`rhs_inf`).

**Fixed-point solver and imaginary-time flow.** [run.py](run.py) solves the stationarity equations directly: for $d = (x, 0)$, $\Gamma_b = \mathrm{diag}(X, X^{-1})$, $W = \mathrm{diag}(k)$, and $D = \Delta m_x$, Eqs. (30) and (100) give $Wx + DX^{-1}x = g$ and $XWX = W + Dxx^T$, iterated via a rank-one resolvent integral and reconstructed densely for checks. [flow.py](flow.py) integrates the dense Eq. (30) with fixed-step RK4 ($d\tau = 0.5$) from both the vacuum and the displaced-oscillator seed $x = g/k$.

Integrating ten $(\alpha, \Delta)$ points to $\tau = 8000$ at $N_b = 200$ ([flow_points_summary.csv](flow_points_summary.csv), histories in [flow_points.csv](flow_points.csv)) drives both seeds to the same fixed point as `run.py`. Maximum differences are $1.3\times 10^{-14}$ in $E$, $8.7\times 10^{-13}$ in $m_x$, and $4.1\times 10^{-14}$ in $\mathcal N_\perp$, with final flow field $2\times 10^{-16}$, symplectic eigenvalues within $1.1\times 10^{-14}$ of 1, and energy rises bounded by $1.7\times 10^{-11}$ between samples. Both seeds find the same stationary state at all ten points.

| $\alpha$ | $\Delta$ | $m_x$ | $\mathcal N_\perp$ | $\tau$ for flow field $<10^{-6}$ (vacuum / displaced) | $<10^{-10}$ | $\tau$ for $E-E_\infty<10^{-6}$ |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 0.01 | 0.07159 | $2.2\times 10^{-5}$ | 1600 / 1200 | 3300 / 2950 | 650 / 300 |
| 1 | 0.01 | 0.002931 | $2.5\times 10^{-5}$ | 1800 / 750 | 3650 / 2600 | 800 / 0 |
| 0.5 | 0.1 | 0.3162 | 0.001012 | 950 / 1000 | 2000 / 2100 | 300 / 350 |
| 1 | 0.1 | 0.005133 | 0.002496 | 1800 / 1300 | 3650 / 3200 | 800 / 300 |
| 1 | 0.2 | 0.02797 | 0.009736 | 1550 / 1550 | 3200 / 3200 | 650 / 650 |
| 1 | 0.25 | 0.1001 | 0.01309 | 1250 / 1300 | 2550 / 2600 | 500 / 550 |
| 1 | 0.35 | 0.2635 | 0.01526 | 1100 / 1150 | 2250 / 2350 | 350 / 450 |
| 0.75 | 0.5 | 0.6023 | 0.005180 | 700 / 900 | 1650 / 1900 | 150 / 300 |
| 0.5 | 1 | 0.8867 | 0.000484 | 450 / 800 | 1350 / 1750 | 50 / 250 |
| 1 | 1 | 0.7320 | 0.006390 | 650 / 900 | 1600 / 1850 | 150 / 300 |

Times are sampled every $\Delta\tau = 50$. The slowest decay rate is $k_1 = 1/N_b$: the flow field decays as $e^{-k_1\tau}$ (a factor of $10^4$ per $\Delta\tau \approx 1840$ at $N_b = 200$), so converged imaginary-time cost scales linearly in $\tau$ with $N_b$ on top of per-step cost.

Both $E$ and $\mathcal N_\perp$ plateau early: at $\alpha = 1, \Delta = 0.01$, vacuum flow reaches $E - E_\infty = 1.6\times 10^{-5}$ at $\tau = 500$ while $m_x$ stays 18% high; at $\alpha = 1, \Delta = 0.35$, $\mathcal N_\perp$ is within 5% of its limit at $\tau = 50$ when the flow field is still $2\times 10^{-3}$.

Integrating the three Fig. 8(c) cuts and the $\alpha = 1$ line from both seeds to $\tau = 1500$ ([flow_cuts.csv](flow_cuts.csv), 156 histories) brings the vacuum flows within $1.8\times 10^{-5}$ of the fixed-point $m_x$ (flow field $\le 4\times 10^{-6}$).

**Comparison with drawn panels** ([comparison.csv](comparison.csv)):

| Panel | Computed | Result |
|---|---|---|
| 8(c), $\log_{10}$ published/computed, rms (max) in decades; one pixel is 0.0095 | fixed point | $\Delta=0.01$: 0.040 (0.083); $\Delta=0.1$: 0.020 (0.076); $\Delta=1$: 0.0036 (0.0092) |
| | vacuum flow at $\tau=500$ | 0.0105 (0.067); 0.0068 (0.022); 0.0036 (0.0092) |
| | displaced flow, best time ($\tau=1500$, converged) | 0.041; 0.021; 0.0036 |
| 8(a) $E$, 441 cells | fixed point | 426 in the drawn band, 15 on a contour, 0 off |
| 8(b) $m_x$ | fixed point | 406 in band, 31 on a contour, 4 off by at most 0.03 |
| 8(d) $\mathcal N_\perp$ | fixed point | 436 in band, 5 on a contour, 0 off; top band starts at 0.014 |

- **Stopping-time fit:** Across the three cuts, the vacuum-flow rms distance to the drawn curves is 0.044 decades at $\tau = 300$, 0.016 at 400, 0.0090 at 450, 0.0081 at 500, 0.011 at 550, 0.015 at 600, and 0.028 at convergence ([flow_times.csv](flow_times.csv)). The displaced seed approaches the fixed point from below and stays farther from the drawn curves at all times. Color bands in panels (a), (b), and (d) are too coarse to separate $\tau = 500$ from convergence.
- **Peak $\mathcal N_\perp$:** On $0 \le \alpha, \Delta \le 1$, the maximum is $0.015264$ at $(1, 0.35)$ ($0.015044$, $0.015210$, $0.015264$, $0.015275$, $0.015273$ for $N_b = 50, 100, 200, 400, 800$), and $0.015261$ in the vacuum flow at $\tau = 500$; the text's quoted $1.5\times 10^{-2}$ rounds this value to two significant digits.
- **Fig. 9 visual check:** Visual inspection places the drawn peaks near $0.053$ ($\Delta = 0.01$) and $0.16$ ($\Delta = 0.1$) with $\sim 0.01$ reading uncertainty, below the fixed-point values $0.0674$ and $0.2168$. On the vacuum flow, the peaks are $0.050$ and $0.177$ at $\tau = 400$, and $0.057$ and $0.195$ at $\tau = 500$. Finite stopping time shifts both peaks toward the drawn heights, though the reading precision leaves the stopping time open and the second peak stays above the drawn value.
- **Scope note:** The fixed-point solver retains the lower-energy branch of two roots without proving global optimality, and no NRG data were compared.

## Fig. 11(a)–(c): coupling and gap identification

The caption lists $\alpha = 0.1, 0.5, 1.2$, whereas the text lists $\alpha = 0.1, 0.5, 1$, both with $\Delta = 0.01$ and the vacuum initial state. Although Eq. (115) is bounded by $\Delta^2/4 = 2.5\times 10^{-5}$ at $\Delta = 0.01$, the drawn $\mathcal N_\perp$ saturates near $2.5\times 10^{-3}$ (the bound for $\Delta = 0.1$). Running all eight $(\alpha, \Delta)$ combinations ([traces.csv](quench/traces.csv)) gives the mean and maximum $\log_{10}(\text{published}/\text{computed})$ in decades across stroke vertices ($t \ge 3$, omitting near-vertical strokes at $t < 3$):

| Panel | Candidate | $m_x$: mean (max) | $\mathcal N_\perp$ as Eq. (115): mean | Eq. (115) $/\Delta$: mean (max) |
|---|---|---:|---:|---:|
| (a) | $\alpha=0.1$, $\Delta=0.01$ | $+0.022$ (0.045) | $+2.020$ | $+0.020$ (0.050) |
| | $\alpha=0.1$, $\Delta=0.1$ | $-0.110$ (0.190) | $+0.713$ | $-0.287$ (0.713) |
| (b) | $\alpha=0.5$, $\Delta=0.01$ | $+0.005$ (0.034) | $+2.001$ | $+0.001$ (0.016) |
| | $\alpha=0.5$, $\Delta=0.1$ | $-0.432$ (0.699) | $+0.072$ | $-0.928$ (0.950) |
| (c) | $\alpha=1$, $\Delta=0.01$ (text) | $+0.016$ (0.046) | $+2.014$ | $+0.014$ (0.026) |
| | $\alpha=1.2$, $\Delta=0.01$ (caption) | $+0.583$ (0.722) | $+2.013$ | $+0.013$ (0.024) |
| | $\alpha=1$, $\Delta=0.1$ | $-0.242$ (0.292) | $+0.015$ | $-0.985$ (1.002) |
| | $\alpha=1.2$, $\Delta=0.1$ | $+0.359$ (0.501) | $+0.014$ | $-0.986$ (1.003) |

At $t = 30$ and $\Delta = 0.01$, the computed $m_x$ values are $0.4882$, $0.02049$, $3.48\times 10^{-4}$, and $6.9\times 10^{-5}$ for $\alpha = 0.1, 0.5, 1$, and $1.2$.

With one pixel spanning 0.027–0.039 decades, only $\alpha = 0.1, 0.5, 1$ at $\Delta = 0.01$ matches $m_x$, and in all three panels the drawn $\mathcal N_\perp$ equals $100\times$ Eq. (115). Setting $\Delta = 0.1$ matches $\mathcal N_\perp$ in panel (c) alone while missing $m_x$ everywhere.

The source leaves open whether the $100\times$ factor comes from dividing by $\Delta$ or evaluating the prefactor at another gap. The drawn plateau ($2.6\times 10^{-3}$) also exceeds the text's quoted $2\times 10^{-3}$; under either reading, once $m_x \lesssim 0.05$ the reflected state lies outside the tangent space and $\mathcal N_\perp$ saturates at $\Delta^2/4$, making its magnitude set solely by the small gap.

## Fig. 10 and Fig. 11(d)–(f): Kondo clouds

Both caption and text specify $(J_\perp, J_\parallel) = (0.1, 0.2)$, $(0.1, -0.2)$, and $(1, -0.2)$. Using the sharp-cutoff calibration of Eqs. (83)–(84) and (113), the model sets $l_c = -N_b\log(1 - e^{-H_{N_b}})$, $\Delta = J_\perp/(2\pi l_c)$, and couplings $(1 - J_\parallel/4\pi)\thinspace g_k^{\alpha=1}$. The initial state $U_1^\dagger|-\rangle|\mathrm{FS}\rangle$ has displacement $x_n = \sqrt{2/n}$ and vacuum covariance; $\rho_{\mathrm{spin}}^+ = -\rho_{\mathrm{spin}}^-$ of Eq. (117) is the spin density conditioned on the impurity spin (with zero net polarization).

| Panel | Published minus computed: mean | rms | rms about the mean | One pixel | Correlation |
|---|---:|---:|---:|---:|---:|
| 10(b) $(0.1,0.2)$, $\rho^+_{\mathrm{spin}}(0)=-0.005268$ | $-1.26\times 10^{-4}$ | $1.30\times 10^{-4}$ | $3.0\times 10^{-5}$ | $3.6\times 10^{-5}$ | |
| 10(c) $(0.1,-0.2)$, $+0.004928$ | $-1.30\times 10^{-4}$ | $1.32\times 10^{-4}$ | $2.2\times 10^{-5}$ | $3.0\times 10^{-5}$ | |
| 10(d) $(1,-0.2)$, $-0.02290$ | $+1.7\times 10^{-5}$ | $4.9\times 10^{-5}$ | $4.6\times 10^{-5}$ | $1.7\times 10^{-4}$ | |
| 11(d), 1579 cells | $-1.5\times 10^{-5}$ | $6.0\times 10^{-4}$ | | $5.6\times 10^{-5}$ | 0.871 |
| 11(e), 1576 cells | $+1.1\times 10^{-4}$ | $5.5\times 10^{-4}$ | | $5.3\times 10^{-5}$ | 0.879 |
| 11(f), 1581 cells | $-4.7\times 10^{-5}$ | $1.0\times 10^{-3}$ | | $1.3\times 10^{-4}$ | 0.967 |

- **Fig. 10 agreement and offset:** Panel 10(d) agrees within one pixel. Panels 10(b) and 10(c) agree in shape within one pixel while lying below our curves by an unexplained constant offset of $1.3\times 10^{-4}$ (four pixels) for both signs of $J_\parallel$. At $N_b = 200$, $1/(4\pi^2 N_b) = 1.27\times 10^{-4}$, and an unrelaxed long-wavelength imaginary-time tail would also produce a nearly uniform shift; neither explanation was tested.
- **Fig. 11 map residuals:** All three maps match the published structure with drawn zero levels within $10^{-4}$ of zero. The rms difference of 10% of the color range arises from the one-unit outward shift of facet-shaded packet edges and color-bar saturation at the impurity cell (recorded in [comparison.csv](comparison.csv) under `"at the impurity cell"`).
- **Panels (d) and (e) match the $J_\perp = 0$ response:** At $J_\perp = 0$, the Hamiltonian reduces to displaced oscillators with $c = J_\parallel/4\pi$ and exact conditional spin density

$$\rho^+_{\mathrm{spin}}(r,t) = -\frac{c}{\pi N_b}\sum_{n=1}^{N_b}\bigl[\cos kr - \cos k(r - t)\bigr],$$

producing a static cloud $-(c/\pi)\sin(r)/r$ and an opposite-sign wavepacket moving at unit velocity (verified by a unit test). Setting $J_\perp = 0$ changes panels (d) and (e) by at most $1.2\times 10^{-4}$ out of $6.2\times 10^{-3}$. Thus the cloud sign for $t \le 30$ is set by the sign of $J_\parallel$ alone, and the same term produces the ripples of period $2\pi/\omega_c$ in Fig. 10(b)–(c).

- **Bath-size scaling of the Fig. 11(f) crossover:** At $N_b = 200$, $\rho^+_{\mathrm{spin}}(0)$ stays positive until $t = 96$ and then settles near $-0.024$, matching the published sign change between $t = 70$ and $150$ at resolution 10. Running [crossover.csv](quench/crossover.csv) over $0.15\cdot 2\pi N_b$ (sampled every 1.5) gives:

| $N_b$ | 50 | 100 | 200 | 400 | 800 | 1600 |
|---|---:|---:|---:|---:|---:|---:|
| $t$ of sign change | 13.5 | 37.5 | 96 | 228 | 507 | 1090.5 |
| largest $\rho^+_{\mathrm{spin}}(0)$ before | 0.00368 | 0.00499 | 0.00560 | 0.00589 | 0.00603 | 0.00610 |
| $\rho^+_{\mathrm{spin}}(0)$ at $t=0.15\cdot 2\pi N_b$ | $-0.0258$ | $-0.0250$ | $-0.0234$ | $-0.0231$ | $-0.0230$ | $-0.0229$ |

Each doubling of $N_b$ multiplies the crossover time by 2.2–2.8 (2.15 on the last step), so the pre- and post-crossover plateaus converge while the transition time diverges. Because the initial overlap $m_x(0) = e^{-H_{N_b}} \approx 0.56/N_b$ multiplies the tunneling term in Eq. (100), finer baths delay the onset of spin-flip dynamics within this ansatz; whether the two-stage picture survives in the continuum limit remains undetermined here. During this quench, $\mathcal N_\perp$ reaches its upper bound $\Delta^2/4 = 0.0201$.

## Step size, bath size, recurrence, and cost

**Time-step convergence.** Real-time propagation uses a fourth-order symmetric splitting in the freely rotating frame with an exact tunneling substep. Measured against $dt = 0.0625$ at $N_b = 200$ ([steps.csv](quench/steps.csv)), errors drop by factors of 16–17 per halving, and symplectic eigenvalues of the final covariance stay within $3\times 10^{-14}$ of 1 in every run:

| Case | $dt$ | max $\lvert\delta m_x\rvert/m_x$ | max $\lvert\delta\rho\rvert$ | energy drift |
|---|---:|---:|---:|---:|
| $\alpha=1$, $\Delta=0.01$ | 0.25 | $1.4\times 10^{-6}$ | | $4.8\times 10^{-7}$ |
| | 0.125 | $8.0\times 10^{-8}$ | | $3.0\times 10^{-8}$ |
| $\alpha=1.2$, $\Delta=0.1$ (largest) | 0.25 | $2.0\times 10^{-5}$ | | $6.9\times 10^{-6}$ |
| | 0.125 | $1.2\times 10^{-6}$ | | $4.3\times 10^{-7}$ |
| Kondo $(0.1,\pm 0.2)$ | 0.125 | $2\times 10^{-9}$ | $\le 10^{-8}$ (print precision) | $7\times 10^{-13}$ |
| Kondo $(1,-0.2)$, $t\le 300$ | 0.25 | $2.6\times 10^{-4}$ | $6\times 10^{-6}$ | $6.2\times 10^{-7}$ |
| | 0.125 | $1.6\times 10^{-5}$ | $4\times 10^{-7}$ | $3.9\times 10^{-8}$ |

**Bath-size convergence.** Measured against $N_b = 800$ at $dt = 0.125$ ([sizes.csv](quench/sizes.csv)):

| Case | $N_b=50$ | 100 | 200 | 400 |
|---|---:|---:|---:|---:|
| max $\lvert\delta m_x\rvert/m_x$, $\alpha=0.1$, $\Delta=0.01$ | 0.0036 | 0.0017 | 0.0007 | 0.0002 |
| $\alpha=0.5$, $\Delta=0.01$ | 0.018 | 0.0084 | 0.0036 | 0.0012 |
| $\alpha=1$, $\Delta=0.01$ | 0.036 | 0.017 | 0.0073 | 0.0024 |
| $\alpha=1.2$, $\Delta=0.01$ | 0.043 | 0.020 | 0.0088 | 0.0029 |
| max $\lvert\delta\rho\rvert$, Kondo $(0.1,0.2)$, of $6.2\times 10^{-3}$ | $5.4\times 10^{-4}$ | $2.5\times 10^{-4}$ | $1.1\times 10^{-4}$ | $3.5\times 10^{-5}$ |
| Kondo $(0.1,-0.2)$, of $6.2\times 10^{-3}$ | $3.6\times 10^{-4}$ | $1.7\times 10^{-4}$ | $7.1\times 10^{-5}$ | $2.4\times 10^{-5}$ |
| Kondo $(1,-0.2)$, $t\le 300$ | 0.032 | 0.030 | 0.028 | 0.027 |

The spin–boson traces and maps (d)–(e) converge as $1/N_b$. In the last row, the $N_b = 800$ run has yet to flip sign by $t = 300$ (staying $\le 6.0\times 10^{-3}$), so every smaller bath differs from it by the full cloud amplitude. In the Kondo runs, $m_x$ is the spin–boson frame overlap, which vanishes as $1/N_b$ and carries no direct Kondo interpretation.

**Recurrence.** With $k = n/N_b$, all free phases revive at $T = 2\pi N_b$ ($1257$ at $N_b = 200$), and the image of an outgoing packet reaches radius $r$ at $T - r$. The published windows ($r \le 100$, $t \le 300$) stay free of finite-bath images for $N_b \ge 64$. Runs of duration $1.5\thinspace T$ sampled every 0.5 (1.5 for the last case; [recurrence.csv](quench/recurrence.csv)) give:

| Case | $N_b$ | $2\pi N_b$ | Revival at | Value there | Before |
|---|---:|---:|---:|---:|---:|
| $\alpha=0.5$, $\Delta=0.01$: $m_x$ | 25, 50, 100, 200 | 157.1, 314.2, 628.3, 1256.6 | 157.0, 314.0, 628.0, 1256.5 | 0.999, 0.998, 0.990, 0.995 | 0.013, 0.007, 0.004, 0.002 at $T/2$ |
| $\alpha=1$, $\Delta=0.01$: $m_x$ | same | same | 157.0, 314.0, 628.5, 1256.5 | 0.998, 0.989, 0.981, 0.992 | $1.2\times 10^{-4}$ to $2\times 10^{-6}$ |
| Kondo $(0.1,0.2)$: $\rho^+_{\mathrm{spin}}(0)$ | same | same | 157.0, 314.0, 628.0, 1256.5 | $-1\times 10^{-5}$ to $-2\times 10^{-5}$ | $-6.3$, $-5.8$, $-5.5$, $-5.3\times 10^{-3}$ |
| Kondo $(1,-0.2)$: $\rho^+_{\mathrm{spin}}(0)$ | same | same | 157.5, 315.0, 628.5, 1257.0 | $-5.1$, $-9.5$, $-14.1$, $-17.3\times 10^{-3}$ | $-30$, $-27$, $-25$, $-24\times 10^{-3}$ |

Weakly tunneling cases return to the initial state within the sampling interval of $2\pi N_b$, while at $J_\perp = 1$ the cloud dissolves only partially.

**Computational cost.** Each real-time step performs a fixed number of dense $2N_b \times 2N_b$ matrix products. On a 16-core CPU node (JAX on CPU):

- **Per-step and panel times:** 0.3 ms ($N_b = 50$), 3.1 ms ($N_b = 200$), 15 ms ($N_b = 400$), and 53 ms ($N_b = 800$), with 1–2 s compilation overhead. A 240-step panel of (a)–(e) takes 0.8 s at $N_b = 200$ and 13 s at $N_b = 800$; the 2400-step panel (f) takes 7.6 s and 126 s.
- **Full sweeps:** The 33 step-study runs took 54 s, the 55 bath-size runs took 6 minutes ([sizes.csv](quench/sizes.csv)), and the $N_b = 1600$ crossover run (12060 steps) took 42 minutes (0.21 s/step).
- **Imaginary-time flow vs. fixed point:** One dense RK4 step of Eq. (30) takes 0.06 s on one core at $N_b = 200$, requiring $\tau = 1350$ to $3650$ for a flow field below $10^{-10}$; the 20 histories to $\tau = 8000$ took 4.6 core-hours and the 156 histories to $\tau = 1500$ took 16.1 core-hours. The direct fixed-point solver computes the 550-point equilibrium grid in 35 s.

## Out of scope

This benchmark omits Fig. 10(a) (RG flow diagram), the odd parity sector, direct fermionic dynamics, NRG or exact Kondo references, the additive bosonization constant of absolute Kondo energies, and digitization of Fig. 9.
