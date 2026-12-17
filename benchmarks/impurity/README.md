# Ohmic impurity in the parity frame: Figs. 8–11

[Comparison figure](published.pdf) · [all deviations](comparison.csv) · [equilibrium grid](equilibrium.csv) · [imaginary-time histories](flow_points_summary.csv) · [quench traces](quench/traces.csv) · [step](quench/steps.csv), [bath-size](quench/sizes.csv), [crossover](quench/crossover.csv) and [recurrence](quench/recurrence.csv) tables · [digitized panels](published/)

[Sec. IV of Shi, Demler & Cirac](https://arxiv.org/abs/1707.05902v1), Eqs. (77)–(117): spin–boson model with $\omega_c=1$, $k=n/N_b$, $g_k=\sqrt{2\alpha k/N_b}$, and the anisotropic Kondo model mapped onto it with $\alpha=(1-J_\parallel/4\pi)^2$. One Gaussian reference state $(\Delta_R,\Gamma_b)$ in the parity frame with transformed $\sigma_x=-1$ (even sector). [Library module](../../src/vargaussx/models/impurity.py), [tests](../../test/variational/test_impurity.py). All published numbers below are read from the bitmaps in the arXiv source; none enters a calculation.

**What agrees with the paper, what does not, and what the source settles:**

1. **$\mathcal N_\perp$ of Fig. 8(d) is Eq. (115), a property of the ansatz and not a convergence residual.** It is the squared norm of the part of $H|\Psi\rangle$ outside the Gaussian tangent space, $\mathcal N_\perp=(\Delta^2/4)\,P(n\ge3)$ for a Poisson variable of mean $s=4y=\Delta_R^T\Gamma_b^{-1}\Delta_R$. A Fock-space test confirms this without any Gaussian formula. It is bounded by $\Delta^2/4$ and says nothing about whether the numerical solution has converged.
2. **The drawn Fig. 8(c) matches an imaginary-time evolution from the vacuum stopped near $\tau\approx450$–$500$, not the converged state.** The converged flow and our fixed-point solver agree to $10^{-12}$ in $m_x$. The drawn $m_x$ on the cuts $\Delta=0.01$ and $0.1$ lies up to 19% above the fixed point (rms 0.028 decades over the three cuts, three pixels); the vacuum flow sampled at the single time $\tau=500$ reproduces all three cuts to 0.008 decades, less than one pixel. The source does not state a stopping time, so this is an inference from the figure. The stated bound $\mathcal N_\perp<1.5\times10^{-2}$ is exceeded by 1.8% either way ($0.01526$ at $\alpha=1$, $\Delta=0.35$ at the fixed point and at $\tau=500$); the drawn colour bands, $0.002$ wide, cannot resolve that.
3. **Fig. 11(c) is $\alpha=1$ (text), not $1.2$ (caption), at $\Delta=0.01$.** The drawn $\mathcal N_\perp$ in (a)–(c) is one hundred times Eq. (115), that is Eq. (115) divided by $\Delta$.
4. **Fig. 11(d)–(f) are reproduced at $N_b=200$, but two of their statements are not properties of the Kondo model.** Panels (d) and (e) equal the exactly solvable $J_\perp=0$ response to within 1.9%. The time of the sign change in (f) grows with the bath size, from $t=13.5$ at $N_b=50$ to $t=1090$ at $N_b=1600$, roughly in proportion to $N_b$.

## Reproduction

From the repository root, with `uv pip install -e '.[benchmarks]'` and x64 on CPU:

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
    python -B -m benchmarks.impurity.digitize SOURCE          # published/*.csv; needs poppler's pdfimages
    python -B -m benchmarks.impurity.compare                  # comparison.csv, flow_times.csv, published.pdf

`R` is any scratch directory and `SOURCE` the extracted [e-print](https://arxiv.org/e-print/1707.05902v1). Every quench and flow command rewrites its tables after each finished run, so an interrupted batch keeps what it has computed. The four `R/` batches are not stored; the four tables derived from them are. Give each flow worker one thread (`OMP_NUM_THREADS=1`, `XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"`).

`equilibrium.csv` regenerates on another machine to the last printed digit only: the largest differences were $10^{-11}$ in $m_x$ and `max_SX`, $10^{-12}$ in $\mathcal N_\perp$ and zero in $E$, while `iterations` differed in 213 of 550 rows by up to 71. The stopping test compares a step of $10^{-12}$ with rounding noise of that size, so the count is not reproducible where the iteration contracts slowly. The physical columns are unaffected; the flow field stays below $2.5\times10^{-13}$ on both machines.

## Digitization

[digitize.py](digitize.py) extracts the bitmaps embedded in `EGSB.pdf`, `Kondo.pdf` and `EGSBRT.pdf` (about 220 dpi, mostly JPEG). Axes are calibrated on the drawn frame with the limits listed in the script; the decades of the logarithmic axes and the limits of Fig. 10 were checked against the spacing of the tick labels. Line plots give one vertex per pixel column. Filled maps are converted with the colour bar of the same bitmap, matched by hue so that the white facet grid of Fig. 11(d)–(f) does not bias the value, and reduced to the median over cells ($0.05\times0.05$ in Fig. 8, $2\times1$ in Fig. 11(d), (e), $2\times10$ in (f)).

[calibration.csv](published/calibration.csv) lists the value of one pixel for every panel; take it as the reading uncertainty of a vertex:

| Panel | Horizontal | Vertical | Value |
|---|---:|---:|---:|
| 8(c) | 0.0025 | 0.0095 decades | |
| 8(a), (b), (d) | 0.0027 | 0.003 | 0.0018, 0.0025, $4.2\times10^{-5}$ |
| 10(b), (c), (d) | 0.23 | $3.6\times10^{-5}$, $3.0\times10^{-5}$, $1.7\times10^{-4}$ | |
| 11(a), (b), (c) | 0.105 | 0.039, 0.031, 0.027 decades | |
| 11(d), (e), (f) | 0.40, 0.41, 0.44 | 0.14, 0.13, 1.3 | $5.6\times10^{-5}$, $5.3\times10^{-5}$, $1.3\times10^{-4}$ |

Two further limits. At both ends of a colour bar the map changes brightness at fixed hue, so values within a sixteenth of the range of either end are uncertain by that amount ($\pm8\times10^{-4}$ in Fig. 11(d), (e), $\pm1.8\times10^{-3}$ in (f)). The surface plots shade each facet with the value of one of its corners, which displaces features by up to one facet of unknown size; the outgoing packets appear about one unit of radius further out than computed. Fig. 8(d) carries a single tick, 0; the labels 0.7 and 1.4 ($\times10^{-2}$) were typeset by hand. Placing $1.4\times10^{-2}$ at the top of the bar puts the drawn bands at $0, 0.002, \ldots, 0.014$ to within $10^{-4}$, which confirms the reading. Fig. 9 is a perspective surface and was not digitized.

## Fig. 8: the residual and its convergence

**Definition.** In the parity frame $H=\tfrac14R^T\varepsilon R-\tfrac12g^Tx-\tfrac\Delta2 P$ with $P=e^{i\pi\sum b^\dagger b}$. The quadratic part maps a Gaussian state into its tangent space (zero, one and two excitations above the reference). $P$ reflects the displacement, and the reflected state has Poisson-distributed excitation number of mean $s$, so the weight outside the tangent space is $P(n\ge3)$ and

$$\mathcal N_\perp=\frac{\Delta^2}{4}\Bigl[1-e^{-s}\bigl(1+s+\tfrac{s^2}{2}\bigr)\Bigr],\qquad s=4y,$$

which is Eq. (115) rearranged. `test_fock_space_energy_and_tangent_residual` builds a displaced squeezed state in a 90-level Fock space, differentiates it with respect to its four parameters, projects $H|\Psi\rangle$ off the span and recovers this number to $10^{-11}$; the full energy variance is more than twice as large. The paper calls $\mathcal N_\perp$ both "energy variance" and the norm of $|\Psi_\perp\rangle$; only the second is what Eq. (115) evaluates. The numerical convergence test of a stationary state is a different quantity, the largest entry of the flow field of Eq. (30) (`rhs_inf`).

**Fixed point against imaginary time.** [run.py](run.py) solves the stationarity conditions directly: for $d=(x,0)$, $\Gamma_b=\mathrm{diag}(X,X^{-1})$, $W=\mathrm{diag}(k)$ and $D=\Delta m_x$, Eqs. (30), (100) give $Wx+DX^{-1}x=g$ and $XWX=W+Dxx^T$, iterated through a rank-one resolvent integral and rebuilt densely for the checks. [flow.py](flow.py) integrates the dense Eq. (30) with fixed-step RK4 ($d\tau=0.5$) as the paper does, from the vacuum and from the displaced oscillators $x=g/k$.

Ten points of the $(\alpha,\Delta)$ plane were integrated to $\tau=8000$ at $N_b=200$ ([flow_points_summary.csv](flow_points_summary.csv), histories in [flow_points.csv](flow_points.csv)). Both seeds reach the fixed point of `run.py` at every point: the largest differences are $1.3\times10^{-14}$ in $E$, $8.7\times10^{-13}$ in $m_x$ and $4.1\times10^{-14}$ in $\mathcal N_\perp$, with a final flow field of $2\times10^{-16}$ and symplectic eigenvalues within $1.1\times10^{-14}$ of one. The energy never rises by more than $1.7\times10^{-11}$ between samples. No second stationary state was found from these two seeds.

| $\alpha$ | $\Delta$ | $m_x$ | $\mathcal N_\perp$ | $\tau$ for flow field $<10^{-6}$ (vacuum / displaced) | $<10^{-10}$ | $\tau$ for $E-E_\infty<10^{-6}$ |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 0.01 | 0.07159 | $2.2\times10^{-5}$ | 1600 / 1200 | 3300 / 2950 | 650 / 300 |
| 1 | 0.01 | 0.002931 | $2.5\times10^{-5}$ | 1800 / 750 | 3650 / 2600 | 800 / 0 |
| 0.5 | 0.1 | 0.3162 | 0.001012 | 950 / 1000 | 2000 / 2100 | 300 / 350 |
| 1 | 0.1 | 0.005133 | 0.002496 | 1800 / 1300 | 3650 / 3200 | 800 / 300 |
| 1 | 0.2 | 0.02797 | 0.009736 | 1550 / 1550 | 3200 / 3200 | 650 / 650 |
| 1 | 0.25 | 0.1001 | 0.01309 | 1250 / 1300 | 2550 / 2600 | 500 / 550 |
| 1 | 0.35 | 0.2635 | 0.01526 | 1100 / 1150 | 2250 / 2350 | 350 / 450 |
| 0.75 | 0.5 | 0.6023 | 0.005180 | 700 / 900 | 1650 / 1900 | 150 / 300 |
| 0.5 | 1 | 0.8867 | 0.000484 | 450 / 800 | 1350 / 1750 | 50 / 250 |
| 1 | 1 | 0.7320 | 0.006390 | 650 / 900 | 1600 / 1850 | 150 / 300 |

Times are resolved to the sampling interval of 50. The slowest rate is the lowest mode, $k_1=1/N_b$: the flow field decays as $e^{-k_1\tau}$, a factor $10^4$ per $\Delta\tau\approx1840$ at $N_b=200$ as observed, so the cost of a converged imaginary-time evolution grows linearly with the bath size on top of the cost per step. The energy is converged long before the state is: at $\alpha=1$, $\Delta=0.01$ the vacuum flow has $E-E_\infty=1.6\times10^{-5}$ at $\tau=500$ while $m_x$ is still 18% too large. $\mathcal N_\perp$ is no better as a stopping test: at $\alpha=1$, $\Delta=0.35$ it is within 5% of its final value at $\tau=50$, when the flow field is still $2\times10^{-3}$.

The three cuts of Fig. 8(c) and the line $\alpha=1$ were integrated from both seeds to $\tau=1500$ ([flow_cuts.csv](flow_cuts.csv), 156 histories). There the vacuum flows are within $1.8\times10^{-5}$ of the fixed-point $m_x$ (flow field up to $4\times10^{-6}$).

**Comparison with the drawn panels** ([comparison.csv](comparison.csv)).

| Panel | Computed | Result |
|---|---|---|
| 8(c), $\log_{10}$ published/computed, rms (max) in decades; one pixel is 0.0095 | fixed point | $\Delta=0.01$: 0.040 (0.083); $\Delta=0.1$: 0.020 (0.076); $\Delta=1$: 0.0036 (0.0092) |
| | vacuum flow at $\tau=500$ | 0.0105 (0.067); 0.0068 (0.022); 0.0036 (0.0092) |
| | displaced flow, best time ($\tau=1500$, converged) | 0.041; 0.021; 0.0036 |
| 8(a) $E$, 441 cells | fixed point | 426 in the drawn band, 15 on a contour, 0 off |
| 8(b) $m_x$ | fixed point | 406 in band, 31 on a contour, 4 off by at most 0.03 |
| 8(d) $\mathcal N_\perp$ | fixed point | 436 in band, 5 on a contour, 0 off; top band starts at 0.014 |

Over the three cuts together the rms distance of the vacuum flow from the drawn curves is 0.044 decades at $\tau=300$, 0.016 at 400, 0.0090 at 450, 0.0081 at 500, 0.011 at 550, 0.015 at 600 and 0.028 at convergence ([flow_times.csv](flow_times.csv)). The displaced seed approaches the fixed point from below, away from the drawn curves, and never does better than the fixed point. The maps (a), (b), (d) have bands too coarse to tell $\tau=500$ from the fixed point. The largest computed $\mathcal N_\perp$ on $0\le\alpha,\Delta\le1$ is $0.015264$ at $(1,0.35)$ ($0.015044$, $0.015210$, $0.015264$, $0.015275$, $0.015273$ at $N_b=50,100,200,400,800$), and $0.015261$ in the vacuum flow at $\tau=500$; the text's bound $1.5\times10^{-2}$ is a rounding of this, not a strict inequality.

Fig. 9 was compared by eye only. The drawn peaks, about $0.053$ at $\Delta=0.01$ and $0.16$ at $\Delta=0.1$ with a reading uncertainty near $0.01$, lie below the fixed-point values $0.0674$ and $0.2168$. On the vacuum flow the peaks are $0.050$ and $0.177$ at $\tau=400$ and $0.057$ and $0.195$ at $\tau=500$. An unconverged evolution moves both in the drawn direction, but the reading is too coarse to confirm the stopping time, and the second peak stays above the drawn one.

No NRG data were compared. The solver keeps the lower of two roots; that is not a proof of a global minimum.

## Fig. 11(a)–(c): which coupling, which gap

The caption gives $\alpha=0.1,0.5,1.2$, the text $0.1,0.5,1$, both with $\Delta=0.01$ and the vacuum initial state. Eq. (115) is bounded by $\Delta^2/4=2.5\times10^{-5}$, yet the drawn $\mathcal N_\perp$ saturates near $2.5\times10^{-3}$, which would fit $\Delta=0.1$. All eight combinations were run ([traces.csv](quench/traces.csv)); the table gives $\log_{10}$(published/computed) over the vertices of each stroke, in decades.

| Panel | Candidate | $m_x$: mean (max) | $\mathcal N_\perp$ as Eq. (115): mean | Eq. (115)$/\Delta$: mean (max) |
|---|---|---:|---:|---:|
| (a) | $\alpha=0.1$, $\Delta=0.01$ | $+0.022$ (0.045) | $+2.020$ | $+0.020$ (0.050) |
| | $\alpha=0.1$, $\Delta=0.1$ | $-0.110$ (0.190) | $+0.713$ | $-0.287$ (0.713) |
| (b) | $\alpha=0.5$, $\Delta=0.01$ | $+0.005$ (0.034) | $+2.001$ | $+0.001$ (0.016) |
| | $\alpha=0.5$, $\Delta=0.1$ | $-0.432$ (0.699) | $+0.072$ | $-0.928$ (0.950) |
| (c) | $\alpha=1$, $\Delta=0.01$ (text) | $+0.016$ (0.046) | $+2.014$ | $+0.014$ (0.026) |
| | $\alpha=1.2$, $\Delta=0.01$ (caption) | $+0.583$ (0.722) | $+2.013$ | $+0.013$ (0.024) |
| | $\alpha=1$, $\Delta=0.1$ | $-0.242$ (0.292) | $+0.015$ | $-0.985$ (1.002) |
| | $\alpha=1.2$, $\Delta=0.1$ | $+0.359$ (0.501) | $+0.014$ | $-0.986$ (1.003) |

Vertices at $t<3$, where the strokes are nearly vertical, are left out. At $t=30$ and $\Delta=0.01$ the computed $m_x$ is $0.4882$, $0.02049$, $3.48\times10^{-4}$ and $6.9\times10^{-5}$ for $\alpha=0.1$, $0.5$, $1$ and $1.2$.

One pixel is 0.027–0.039 decades. Only $\alpha=0.1,0.5,1$ at $\Delta=0.01$ reproduces $m_x$, and then the drawn $\mathcal N_\perp$ is $100$ times Eq. (115) in all three panels. $\Delta=0.1$ matches the drawn $\mathcal N_\perp$ in (c) alone and misses $m_x$ everywhere. The source does not say whether the factor is a normalization by $\Delta$ or a prefactor evaluated with another gap. The text's bound $\mathcal N_\perp<2\times10^{-3}$ is exceeded by the drawn plateau itself ($2.6\times10^{-3}$). With either reading the plateau is the upper bound $\Delta^2/4$: once $m_x\lesssim0.05$ the reflected state lies entirely outside the tangent space, so its smallness reflects the small gap and not the quality of the ansatz.

## Fig. 10 and Fig. 11(d)–(f): Kondo clouds

The caption and the text agree on $(J_\perp,J_\parallel)=(0.1,0.2)$, $(0.1,-0.2)$, $(1,-0.2)$; no label is disputed. Sharp-cutoff calibration of Eqs. (83)–(84), (113): $l_c=-N_b\log(1-e^{-H_{N_b}})$, $\Delta=J_\perp/(2\pi l_c)$, coupling $(1-J_\parallel/4\pi)\,g_k^{\alpha=1}$. The initial state $U_1^\dagger|-\rangle|\mathrm{FS}\rangle$ is $x_n=\sqrt{2/n}$ with vacuum covariance. $\rho^+_{\rm spin}=-\rho^-_{\rm spin}$ of Eq. (117) is a conditional density, not a net polarization.

| Panel | Published minus computed: mean | rms | rms about the mean | One pixel | Correlation |
|---|---:|---:|---:|---:|---:|
| 10(b) $(0.1,0.2)$, $\rho^+_{\rm spin}(0)=-0.005268$ | $-1.26\times10^{-4}$ | $1.30\times10^{-4}$ | $3.0\times10^{-5}$ | $3.6\times10^{-5}$ | |
| 10(c) $(0.1,-0.2)$, $+0.004928$ | $-1.30\times10^{-4}$ | $1.32\times10^{-4}$ | $2.2\times10^{-5}$ | $3.0\times10^{-5}$ | |
| 10(d) $(1,-0.2)$, $-0.02290$ | $+1.7\times10^{-5}$ | $4.9\times10^{-5}$ | $4.6\times10^{-5}$ | $1.7\times10^{-4}$ | |
| 11(d), 1579 cells | $-1.5\times10^{-5}$ | $6.0\times10^{-4}$ | | $5.6\times10^{-5}$ | 0.871 |
| 11(e), 1576 cells | $+1.1\times10^{-4}$ | $5.5\times10^{-4}$ | | $5.3\times10^{-5}$ | 0.879 |
| 11(f), 1581 cells | $-4.7\times10^{-5}$ | $1.0\times10^{-3}$ | | $1.3\times10^{-4}$ | 0.967 |

Fig. 10(d) agrees within a pixel. Fig. 10(b) and (c) agree in shape within a pixel but the drawn curves lie lower by a constant $1.3\times10^{-4}$, four pixels, for both signs of $J_\parallel$. The offset is unexplained. It equals $1/(4\pi^2N_b)=1.27\times10^{-4}$ at $N_b=200$, and an unrelaxed long-wavelength tail of an imaginary-time evolution would also give a nearly uniform shift; neither was tested. The maps of Fig. 11 agree in structure; their rms difference of 10% of the colour range comes from the packet edges, which the facet shading draws about one unit of radius further out, and from the impurity cell, which saturates the colour bar (rows "at the impurity cell" of [comparison.csv](comparison.csv)). The drawn zero levels are within $10^{-4}$ of zero.

**Panels (d) and (e) are the $J_\perp=0$ response.** Without spin flips the model is a set of displaced oscillators and, with $c=J_\parallel/4\pi$,

$$\rho^+_{\rm spin}(r,t)=-\frac{c}{\pi N_b}\sum_{n=1}^{N_b}\bigl[\cos kr-\cos k(r-t)\bigr],$$

a static cloud $-(c/\pi)\sin(r)/r$ and one packet of opposite sign moving at unit velocity (a library test). Setting $J_\perp=0$ changes the maps of (d) and (e) by at most $1.2\times10^{-4}$ of $6.2\times10^{-3}$. The sign of the cloud at $t\le30$ therefore follows the sign of $J_\parallel$ alone; it is not evidence of Kondo screening by spin flips. The same term gives the ripples of period $2\pi/\omega_c$ in Fig. 10(b), (c).

**The crossover of (f) depends on the bath size.** At $N_b=200$ the conditional density at the impurity is positive until $t=96$ and then settles near $-0.024$, as drawn. The time of the sign change is

| $N_b$ | 50 | 100 | 200 | 400 | 800 | 1600 |
|---|---:|---:|---:|---:|---:|---:|
| $t$ of sign change | 13.5 | 37.5 | 96 | 228 | 507 | 1090.5 |
| largest $\rho^+_{\rm spin}(0)$ before | 0.00368 | 0.00499 | 0.00560 | 0.00589 | 0.00603 | 0.00610 |
| $\rho^+_{\rm spin}(0)$ at $t=0.15\cdot2\pi N_b$ | $-0.0258$ | $-0.0250$ | $-0.0234$ | $-0.0231$ | $-0.0230$ | $-0.0229$ |

([crossover.csv](quench/crossover.csv); runs of $0.15\cdot2\pi N_b$, sampled every 1.5.) Each doubling multiplies the time by 2.2–2.8, the last by 2.15. The plateau before and the value after converge; the time between them does not. The drawn panel changes sign between $t=70$ and $150$ at its resolution of 10, consistent with $N_b=200$.

The initial overlap $m_x(0)=e^{-H_{N_b}}\approx0.56/N_b$ multiplies the tunnelling in Eq. (100), so in this ansatz the spin-flip dynamics starts later the finer the bath. The two-stage picture of Fig. 11(f) is reproduced at the published size and is not converged in $N_b$; whether it survives in the continuum cannot be decided within this calculation. $\mathcal N_\perp$ reaches its bound $\Delta^2/4=0.0201$ during this quench.

## Step, bath size, recurrence and cost

Fourth-order symmetric composition in the freely rotating frame; the tunnelling substep is exact. Against $dt=0.0625$ at $N_b=200$ ([steps.csv](quench/steps.csv)) the errors fall by 16–17 per halving:

| Case | $dt$ | max $\lvert\delta m_x\rvert/m_x$ | max $\lvert\delta\rho\rvert$ | energy drift |
|---|---:|---:|---:|---:|
| $\alpha=1$, $\Delta=0.01$ | 0.25 | $1.4\times10^{-6}$ | | $4.8\times10^{-7}$ |
| | 0.125 | $8.0\times10^{-8}$ | | $3.0\times10^{-8}$ |
| $\alpha=1.2$, $\Delta=0.1$ (largest) | 0.25 | $2.0\times10^{-5}$ | | $6.9\times10^{-6}$ |
| | 0.125 | $1.2\times10^{-6}$ | | $4.3\times10^{-7}$ |
| Kondo $(0.1,\pm0.2)$ | 0.125 | $2\times10^{-9}$ | $\le10^{-8}$ (print precision) | $7\times10^{-13}$ |
| Kondo $(1,-0.2)$, $t\le300$ | 0.25 | $2.6\times10^{-4}$ | $6\times10^{-6}$ | $6.2\times10^{-7}$ |
| | 0.125 | $1.6\times10^{-5}$ | $4\times10^{-7}$ | $3.9\times10^{-8}$ |

The symplectic eigenvalues of the final covariance stay within $3\times10^{-14}$ of one in every run.

Against $N_b=800$ at $dt=0.125$ ([sizes.csv](quench/sizes.csv)):

| Case | $N_b=50$ | 100 | 200 | 400 |
|---|---:|---:|---:|---:|
| max $\lvert\delta m_x\rvert/m_x$, $\alpha=0.1$, $\Delta=0.01$ | 0.0036 | 0.0017 | 0.0007 | 0.0002 |
| $\alpha=0.5$, $\Delta=0.01$ | 0.018 | 0.0084 | 0.0036 | 0.0012 |
| $\alpha=1$, $\Delta=0.01$ | 0.036 | 0.017 | 0.0073 | 0.0024 |
| $\alpha=1.2$, $\Delta=0.01$ | 0.043 | 0.020 | 0.0088 | 0.0029 |
| max $\lvert\delta\rho\rvert$, Kondo $(0.1,0.2)$, of $6.2\times10^{-3}$ | $5.4\times10^{-4}$ | $2.5\times10^{-4}$ | $1.1\times10^{-4}$ | $3.5\times10^{-5}$ |
| Kondo $(0.1,-0.2)$, of $6.2\times10^{-3}$ | $3.6\times10^{-4}$ | $1.7\times10^{-4}$ | $7.1\times10^{-5}$ | $2.4\times10^{-5}$ |
| Kondo $(1,-0.2)$, $t\le300$ | 0.032 | 0.030 | 0.028 | 0.027 |

The last row does not converge: at $N_b=800$ the density has not yet changed sign at $t=300$ and nowhere exceeds $6.0\times10^{-3}$, so every smaller bath differs from it by the full cloud.

The spin–boson traces and the maps of (d), (e) converge as $1/N_b$. $m_x$ of the Kondo runs is the overlap in the spin–boson frame and vanishes as $1/N_b$; it is not a Kondo observable.

**Recurrence.** With $k=n/N_b$ every free phase returns at $T=2\pi N_b$ ($1257$ at $N_b=200$), and the image of an outgoing packet reaches radius $r$ at $T-r$. The published windows ($r\le100$, $t\le300$) are free of images for $N_b\ge64$. Measured on runs of $1.5\,T$ sampled every 0.5 (1.5 for the last case) ([recurrence.csv](quench/recurrence.csv)):

| Case | $N_b$ | $2\pi N_b$ | Revival at | Value there | Before |
|---|---:|---:|---:|---:|---:|
| $\alpha=0.5$, $\Delta=0.01$: $m_x$ | 25, 50, 100, 200 | 157.1, 314.2, 628.3, 1256.6 | 157.0, 314.0, 628.0, 1256.5 | 0.999, 0.998, 0.990, 0.995 | 0.013, 0.007, 0.004, 0.002 at $T/2$ |
| $\alpha=1$, $\Delta=0.01$: $m_x$ | same | same | 157.0, 314.0, 628.5, 1256.5 | 0.998, 0.989, 0.981, 0.992 | $1.2\times10^{-4}$ to $2\times10^{-6}$ |
| Kondo $(0.1,0.2)$: $\rho^+_{\rm spin}(0)$ | same | same | 157.0, 314.0, 628.0, 1256.5 | $-1\times10^{-5}$ to $-2\times10^{-5}$ | $-6.3$, $-5.8$, $-5.5$, $-5.3\times10^{-3}$ |
| Kondo $(1,-0.2)$: $\rho^+_{\rm spin}(0)$ | same | same | 157.5, 315.0, 628.5, 1257.0 | $-5.1$, $-9.5$, $-14.1$, $-17.3\times10^{-3}$ | $-30$, $-27$, $-25$, $-24\times10^{-3}$ |

The weakly tunnelling cases return to the initial state within the sampling interval of $2\pi N_b$; at $J_\perp=1$ the cloud only partly dissolves.

**Cost.** One step is a fixed number of dense $2N_b\times2N_b$ products. On 16 cores of one TQO node (JAX on CPU): 3.1 ms per step at $N_b=200$, 15 ms at 400, 53 ms at 800 and about 0.3 ms at 50. A panel of (a)–(e) (240 steps) takes 0.8 s at $N_b=200$ and 13 s at 800; panel (f) (2400 steps) takes 7.6 s and 126 s; compilation adds 1–2 s. All 33 step-study runs took 54 s and all 55 bath-size runs 6 minutes of run time ([sizes.csv](quench/sizes.csv) lists every run). The imaginary-time flow is the expensive part: one RK4 step of the dense Eq. (30) costs 0.06 s on one core at $N_b=200$, and $\tau=1350$–$3650$ is needed for a flow field below $10^{-10}$, so the 20 histories to $\tau=8000$ took 4.6 core-hours and the 156 to $\tau=1500$ took 16.1. The fixed-point solver gives the same 550-point grid in 35 s. The crossover run at $N_b=1600$ (12060 steps) took 42 minutes, 0.21 s per step.

## Not done

Fig. 10(a) (RG flow diagram), the odd sector, direct fermionic dynamics, NRG or exact Kondo references, the additive bosonization constant of absolute Kondo energies, and a digitization of Fig. 9.
