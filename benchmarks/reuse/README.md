# First demonstrations of reuse

[Study A: Holstein](study_a_holstein.py) ([figure](study_a_holstein.pdf), [data](study_a_holstein.csv)) · [Study B: Spins](study_b_spins.py) ([figure](study_b_spins.pdf), [data](study_b_spins.csv)) · [Three comparisons](comparisons.py) ([figure](comparisons.pdf), [data](comparisons.csv))

- **Scope:** Cross-model benchmark suite exercising unified `gaussianx` interfaces—implicit linear response (`branch_derivative`, `flow_susceptibility`), tangent linearization (`tangent.linearize`), spin and cluster transformations (`SpinHamiltonian`, `CartanPhase`, `LocalRotation`), coupled electron–phonon frames (`LangFirsov`, `WeylLangFirsov`, `InFrame`), and mapped bosonic coordinates (`pullback_log_kernel`)—without model-specific re-derivations or duplicated library math.
- **Main results:**
  - **Study A (Holstein):** Single-tangent implicit differentiation matches Richardson finite differences to $1.12\times 10^{-10}$ on $50\times 50$ ($7\times$–$13\times$ faster); embedding across four model representations agrees to machine precision; fixed-frame quench work matches $(g_+ - g_-)\sum_i \langle X_i n_i\rangle_-$ to $10^{-13}$.
  - **Study B (Spins & cross-statistics):** One `CartanPhase` code path recovers $56.6\%$ (TFIM) and $92.0\%$ (QSK) of correlation energy, matches exact analytic cluster observables and derivatives to $< 10^{-13}$, and evaluates one conjugation rule across spin, fermion, and boson baths through $\varphi = \pi$ to $< 10^{-15}$.
  - **Cross-system comparisons:** Verifies thermal $(M_i, w_j)$ cross-tables, diamagnetic cancellation ($d\langle I\rangle/d\phi = 0$), moving-phonon closed-orbit phases ($\max_t \|C_{\mathrm{Weyl}} - C_{\mathrm{ED}}\|_\infty = 6.88\times 10^{-11}$), forced-oscillator integrators, and 4-mode Bose-polaron vacuum spectra (all 14 modes to $3.55\times 10^{-15}$).
- **Run** in double precision (`jax.enable_x64()`) on CPU from the `gaussianx` repository root:

~~~sh
JAX_PLATFORMS=cpu python -B benchmarks/reuse/study_a_holstein.py
JAX_PLATFORMS=cpu python -B benchmarks/reuse/study_b_spins.py
JAX_PLATFORMS=cpu python -B benchmarks/reuse/comparisons.py
~~~

---

## Study A. Carry a Holstein preparation across experiments

### 1. Saved-root single-tangent reuse ($50\times50$, $t=1$, $g=5$, $\omega_b=10$, $T=0.2$, $\nu=0.60$)

Both roots come from [`benchmarks.temperature.cuts.anchors()`](../temperature/cuts.py), restoring $A/B$ exchange symmetry on the uniform SC root and rechecking raw stationarity. One call to [`gaussianx.observable.linear_response.branch_derivative`](../../src/gaussianx/observable/linear_response.py) (`method="gmres"`, restart 24, up to 4 cycles, 20,001 unknowns) solves for the tangent $\delta x$ once and differentiates $\mu$, signed staggered density $\rho_s = (n_A - n_B)/4$, and free energy $f$ ($df/d\nu = 2\mu$) in the same joint direction.

Both slopes are verified against refined independent finite-difference solves at $h = 2\times 10^{-5}$ and $h/2 = 10^{-5}$ (Richardson extrapolation) and against the constrained stiffness matrix $K = \partial(\mu,b)/\partial(\nu,\rho_s)$ via `two_sublattice.density_stiffness`.

| Branch | $\mu$ | $f$ | $\rho_s$ | $\Delta_0$ | $\Delta_\pi$ | Raw residual | $\min(\omega_b D+L)$ | $\min K_p$ |
|:--|:--:|--:|--:|--:|--:|--:|--:|--:|
| Mixed | −4.7925520262 | −6.44661252 | +0.213664 | 1.656871 | −0.325555 | 2.11e−15 | 4.28931 | 10.0 |
| Uniform SC | −4.8450252879 | −6.44634834 | 0 | 2.002033 | 0 | 2.22e−15 | 6.79381 | 10.0 |

| Branch | $d\mu/d\nu$ (single-tangent AD) | $d\mu/d\nu$ (FD extrap.) | $d\rho_s/d\nu$ (same tangent) | $d\rho_s/d\nu$ (FD extrap.) | $K_{11}$ (fixed $\rho_s$) | $K_{22}$ | GMRES rel. res. | Full-tangent rel. err. | Implicit / FD (ms) |
|:--|:--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Mixed | −6.9322260170 | −6.9322260162 | −13.5089246318 | −13.5089246301 | +2.348155 | +0.050854 | 5.33e−12 | 1.12e−10 | 52.8 / 679.5 |
| Uniform SC | +1.5930549288 | +1.5930549287 | −6.66e−16 | −5.60e−09 | +1.593055 | −0.008044 | 9.87e−12 | 4.32e−09 | 50.6 / 362.7 |

- **Thermodynamic and reciprocity checks:** On both branches $df/d\nu = 2\mu$ holds to $< 10^{-10}$, $K_{12} = K_{21} = +0.68698148$ (mixed), $-K_{21}/K_{22} = -13.50892463 = d\rho_s/d\nu$, and $K_{11} + K_{12}(d\rho_s/d\nu) = -6.93222602 = d\mu/d\nu$. Allowing $\rho_s$ to relax flips the sign of $\partial\mu/\partial\nu$ from $+2.348$ (fixed $\rho_s$) to $-6.932$ (fixed staggered field $b = 0$).
- **Stationarity, local stability, and free energy:** At $\nu = 0.60$, both roots are stationary to $\sim 2\times 10^{-15}$. The mixed branch has lower Helmholtz free energy ($-6.446613$ vs. $-6.446348$) and positive checkerboard stiffness $K_{22} = +0.050854$, whereas uniform SC has $K_{22} = -0.008044 < 0$ (unstable to checkerboard perturbations). Selecting the global equilibrium phase also requires checking two-phase coexistence.
- **Branch-loss detection at $\nu = 0.605$:** Continuing the mixed root through $\nu = 0.60002, 0.601, 0.605$ via `solvers.newton` on `constrained_residual` converges at $\nu = 0.605$ with raw residual $5.01\times 10^{-13}$, while the staggered order collapses ($\rho_s = 9.42\times 10^{-12}$, $\Delta_\pi = -1.25\times 10^{-11}$) and all fields match the independently continued uniform SC root to $4.60\times 10^{-11}$. The uniform solution is retained and `branch_lost=True` is flagged.

### 2. Family inclusion & fixed-frame quench ($4\times4$, $t=1$, $\omega_b=10$, $g_-=4 \to g_+=3$, $T=0.5$, $\nu=1/2$)

Starting from the uniform paired equilibrium (`uniform.relax`), stationarity enforces the exact common-domain relation $k = \omega_b e^{2s}$, $D_b = \omega_b e^s / T$. Embedding into `two_sublattice`, site-resolved `sublattice`, and full `ProductGaussian` + `LangFirsov` preserves all observables to machine precision.

| Description | Energy / site | Entropy / site | Free energy / site | Filling $\nu$ | $\bar X$ | Dressed pair $\langle c_{i\downarrow}c_{i\uparrow}\rangle$ | $\rho_s$ |
|:--|--:|--:|--:|--:|--:|--:|--:|
| `uniform` (common domain) | −3.7124219825 | 0.5759759942 | −4.0004099796 | 0.500000 | −0.800000 | −0.1080320488 | 0 |
| `two_sublattice` (embedded) | −3.7124219825 | 0.5759759942 | −4.0004099796 | 0.500000 | −0.800000 | −0.1080320488 | 0 |
| `sublattice` (embedded) | −3.7124219825 | 0.5759759942 | −4.0004099796 | 0.500000 | −0.800000 | −0.1080320488 | 0 |
| `ProductGaussian` + `LangFirsov` | −3.7124219825 | 0.5759759942 | −4.0004099796 | 0.500000 | −0.800000 | −0.1080320488 | 0 |
| `sublattice` (released, CDW / perturbed seed) | −3.7830922908 | 0.4511471090 | −4.0086658453 | 0.500000 | −0.800000 | 0 | +0.224144 |

- **Shared nonstationary variation and domain boundary:** Shifting $(q, s)$ along the common domain gives exact agreement in free energy ($f = -3.9973611051$) and directional derivative ($+0.01549834190$ in both `uniform` and `ProductGaussian` + `LangFirsov`). Scaling $D_b \to 0.1 D_b$ at fixed $s$ lies outside the `sublattice` thermal-generator domain (discrepancy $\Delta f = 1.2920$), while `ProductGaussian` + `LangFirsov` still matches `uniform` to $< 10^{-12}$ ($f = -2.7083784440$).
- **Fixed-frame quench ($g_-=4 \to g_+=3$ via `operator.InFrame` + `driver.RealTime`):**
  - Instantaneous total quench work: $E(0^+) - E(0^-) = -41.01989125 - (-59.39875172) = +18.3788604696$, matching $(g_+ - g_-)\sum_i \langle X_i n_i\rangle_- = +18.3788604696$ to $10^{-13}$ (disconnected mean-field part $+12.800000$, connected electron–phonon correlation $+5.578860$).
  - Real-time trajectory ($t \in [0, 1.5]$, $\Delta t = 0.0025$): $\max_t |\bar P(t) - 0.2\sin(10t)| = 8.22\times 10^{-9}$, $\max_t |\bar X(t) - (-0.6 - 0.2\cos(10t))| = 9.24\times 10^{-9}$, total energy drift $3.30\times 10^{-9}$.
  - Undriven control ($g_+ = g_- = 4$): $\max_t |\bar P(t)| = 1.60\times 10^{-17}$, $\max_t |\bar X(t) + 0.8| = 1.11\times 10^{-16}$.

---

## Study B. Combine independently developed spin ingredients

### 1. $2\times 2$ spin composition matrix ($N = 8$, zero bespoke energy formulas)

All four combinations evaluate through the same `SpinHamiltonian.energy` + `SpinCoherent` / `CartanPhase` + `LocalRotation` code path, verified against dense $2^8$-dimensional statevectors to $< 10^{-11}$.

| System ($N=8$) | Product `SpinCoherent` | Embedded ($M=0, U_{\mathrm{out}}=I$) | `CartanPhase` dressed | Exact ED | Cartan gain | Correlation recovered |
|:--|--:|--:|--:|--:|--:|--:|
| Local TFIM chain ($J=g=1$) | −10.00000000 | −10.00000000 | −10.14247519 | −10.25166179 | 0.142475 | 56.6% |
| Disordered QSK ($J_{ij}\sim\mathcal N(0,1/N), g=0.8$) | −6.63104672 | −6.63104672 | −7.00158181 | −7.03401673 | 0.370535 | 92.0% |

### 2. External pair-product `ClusterState` + cross-pair exchange

On the 4-site ring $H_0 = -\sum_{\langle ij\rangle} Z_i Z_j - \frac{1}{4}\sum_i X_i$ with cross-pair exchange $B = \frac{1}{2}(X_2 X_3 + Y_2 Y_3)$ and curve $\psi(u) = W_1 W_2 W_4 e^{-i\pi Z_2 Z_3/6}[d(u)_{12} \otimes W_3 d(\pi/6)_{34}]$:

| Quantity | Computed (`ClusterState` + `CartanPhase` + `branch_derivative`) | Exact analytic value | Absolute error |
|:--|--:|--:|--:|
| $\max_u \vert \langle H_0 - hB\rangle - \text{exact}\vert $ | — | — | $< 10^{-13}$ |
| $\max_u \vert \langle B\rangle - \frac{1}{8}\cos 2u\vert $ | — | — | $< 10^{-13}$ |
| $\max_u \vert \langle Y_3\rangle - \frac{\sqrt3}{4}\cos 2u\vert $ (flips under $-\pi/6$) | — | — | $< 10^{-13}$ |
| Curvature $\partial_u^2\langle H_0\rangle\vert_{u_*=\pi/8}$ | 2.828427124746 | $2\sqrt{2} = 2.828427124746$ | $1.8\times 10^{-15}$ |
| $du_*/dh$ (field coupling $\Phi = \langle H_0\rangle - h\langle B\rangle$) | −0.062500000000 | $-1/16 = -0.0625$ | $1.4\times 10^{-17}$ |
| $d\langle B\rangle_*/dh$ (field coupling) | +0.011048543456 | $\sqrt{2}/128 = 0.011048543456$ | $1.7\times 10^{-18}$ |
| $dh/d\langle B\rangle$ (constrained $\langle B\rangle = b_0$) | +90.509667991878 | $64\sqrt{2} = 90.509667991878$ | $2.8\times 10^{-14}$ |

- **Generic complex pairs and spectator $Z_1 Z_3$ phase vs. 16-dimensional statevector:** $\langle H_0\rangle = 0.38198523$, $\langle B\rangle = 0.35337092$, complex raising amplitude $\langle \sigma_2^+ \sigma_3^-\rangle = 0.17668546 - 0.14436262i$, and directional derivative $d\langle B\rangle/d\varepsilon = 2.35017307$ all agree with explicit 16-dimensional ED to $< 10^{-13}$ (and finite differences to $10^{-10}$). Omitting the spectator $Z_1 Z_3$ phase introduces an error of $0.2042$ in $\langle B\rangle$ and $0.1038$ in $|\langle \sigma_2^+ \sigma_3^-\rangle|$.

### 3. Cross-statistics single conjugation rule ($U = e^{-i\varphi |0\rangle\langle 0|\otimes N}$)

All three baths share one `CartanPhase.expect_product` conjugation rule across $\varphi \in [0, 2\pi]$ (129 points including $\varphi = \pi$). At $\varphi = \pi$, the spin and fermion references have zero bare expectation yet produce exact inserted values $-1/4$ without dividing by zero (verified by direct `jax.jvp` of $\langle\sigma_+\rangle$).

| Bath statistics | Reference kernel | $\langle\sigma_+\rangle(\pi)$ | $\langle\sigma_+ N\rangle(\pi)$ | $\max_\varphi$ error ($\langle\sigma_+\rangle$, $\langle\sigma_+ N\rangle$, JVP) |
|:--|:--|--:|--:|--:|
| Second spin ($\lvert+\rangle$, $N=\lvert 0\rangle\langle 0\rvert$) | `su2.su2_single_site_twisted` | $1.1\times 10^{-17}$ ($0$) | −0.2500000000 ($-1/4$) | $4.0\times 10^{-16},\ 2.8\times 10^{-16},\ 9.0\times 10^{-17}$ |
| 2-site shared fermion ($N=n_0$) | `fermion_twist.fermion_twisted_expect` | $0$ ($0$) | −0.2500000000 ($-1/4$) | $2.4\times 10^{-16},\ 1.9\times 10^{-16},\ 8.3\times 10^{-17}$ |
| Coherent boson ($\bar n=1.5$, $N=b^\dagger b$) | `boson_twist.boson_twisted_expect` | $+0.0248935342$ ($\frac{1}{2}e^{-3}$) | −0.0373403013 ($-\frac{3}{4}e^{-3}$) | $3.0\times 10^{-16},\ 6.6\times 10^{-16},\ 4.3\times 10^{-16}$ |

---

## Three independent comparisons & cross-system checks

### 1. Thermal $(M_i, w_j)$ cross-table, zero-bias responses & diamagnetic cancellation

**(a) Fixed-count 2-site bond ($U = T\log 2$, $T=1$, $\delta=0$, $p=1/3$):**

| Combination | Energy $E$ | Entropy $S$ | Free energy $F$ | $F_{ij} - F_{00}$ | $\langle D^2\rangle$ |
|:--|--:|--:|--:|--:|--:|
| $(M_0, w_0)$ site-product, uniform | 0.34657359 | 1.38629436 | −1.03972077 | 0 | 0.500000 |
| $(M_0, w_1)$ site-product, $p=1/3$ | 0.34657359 | 1.32966135 | −0.98308776 | $+0.05663301 = T[\ln 2 - s(1/3)] > 0$ | 0.500000 |
| $(M_1, w_0)$ doublon CNOT, uniform | 0.34657359 | 1.38629436 | −1.03972077 | $0$ (exact equality) | 0.500000 |
| $(M_1, w_1)$ doublon CNOT, $p=1/3$ | 0.23104906 | 1.32966135 | −1.09861229 | $-0.05889152 = -T\ln\cosh(U/2T) < 0$ | 0.333333 |

- **Four-term interaction:** $F_{11} - F_{10} - F_{01} + F_{00} = E_{11} - E_{10} - E_{01} + E_{00} = -0.11552453 = U(p - 1/2)$, where entropy cancels identically. At $w_0$, $\partial E/\partial q = 0$ in $M_0$ and $U = \ln 2$ in $M_1$.
- **Three zero-bias responses $-\partial_\delta\langle D\rangle$ from the same exact zero-bias Gibbs state:** full Gibbs $p/T = 1/3$ (via `branch_derivative`), restricted 2-bit $(r, u)$ family $p^2/T = 1/9$ (via `branch_derivative`), and isolated unitary evolution $0$ ($[H(\delta), D] = 0$).
- **Phase-twisted hopping bond ($U=\delta=0$, $j=1$):** `branch_derivative` on the current readout $I(\phi) = -\partial_\phi H(\phi)$ resolves the explicit diamagnetic term $-2j = -2.0$ and the state-variation paramagnetic term $+2j = +2.0$, giving exact cancellation $d\langle I\rangle/d\phi = 0$.

**(b) Mapped quartic oscillator ($H = (P^2 + X^2)/2 + 0.1 X^4$, $[X,P]=i$, $T=1$):**

Evaluated via `transformations.pullback_log_kernel` on `BosonGaussian.position_kernel()` (256-node Gauss–Legendre on $[-11, 11]$) and cross-checked against 96-node Gauss–Hermite ($< 10^{-11}$) and 60-level Fock ED ($F_{\mathrm{ED}} = 0.22607519$, $\langle X^6\rangle_{\mathrm{ED}} = 3.20683486$).

| Combination | $\nu$ | $\sigma$ | $a$ | $E_{\mathrm{kin}}$ | $E_{\mathrm{pot}}$ | $E$ | $S$ | $F$ | $\langle X^6\rangle$ |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| $(M_0, w_0)$ Gaussian opt. | 1.717390 | 0.866521 | 0 | 0.571808 | 0.447094 | 1.018902 | 0.784237 | 0.234665 | 4.020535 |
| $(M_0, w_1)$ Gaussian + $w_1$ | 1.728369 | 0.866521 | 0 | 0.575464 | 0.450755 | 1.026218 | 0.791518 | 0.234700 | 4.098140 |
| $(M_1, w_0)$ `asinh` + $w_0$ | 1.717390 | 0.898861 | 0.219077 | 0.567469 | 0.446766 | 1.014234 | 0.784237 | 0.229997 | 3.440883 |
| $(M_1, w_1)$ `asinh` opt. | 1.728369 | 0.898861 | 0.219077 | 0.571324 | 0.450156 | 1.021480 | 0.791518 | 0.229962 | 3.500326 |
| Exact 60-level Fock ED | — | — | — | — | — | — | — | 0.226075 | 3.206835 |

- **Four-term interaction:** $F_{11} - F_{10} - F_{01} + F_{00} = -7.0638\times 10^{-5}$.
- **Quadrature refinement at nonstationary point ($\nu=1.5, \sigma=1, a=0.3$):** Both $E_{\mathrm{kin}} = 0.427885862179$ and its AD derivative $\partial E_{\mathrm{kin}}/\partial a = 0.364212449760$ converge spectrally from error $1.0\times 10^{-6}$ / $7.2\times 10^{-5}$ at order 24 to $1.0\times 10^{-15}$ / $1.2\times 10^{-15}$ at order 256.

### 2. Matter representation & moving-phonon closed-orbit bond phase

- **Dressed bond ($j=1, U=2, \omega=2, g=1$, $\alpha=1/2$, $U_* = 1.5$, $j_* = e^{-1/8}$, $a = e^{-1/2}$):**
  - On the common bonding determinant, `SpinSlater` (`DensityPhonon` + `LangFirsov`) and `ExactKet` (`ngsed_effective_matvec`) agree to $10^{-13}$ on energy $E = U_*/2 - 2j_* = -1.01499381$, which tests the dressed hopping and interaction. Both also give the dressed pair transfer $a/2 = 0.30326533$, but the factor $a = e^{-2\alpha^2}$ is inserted analytically on both sides, so that agreement checks only the electronic factor $1/2$ and is not a test of the phonon dressing.
  - Symmetric doublon, antisymmetric doublon, and equal mixture share identical one-body density matrices ($\rho_\downarrow = \rho_\uparrow = \frac{1}{2}I_2$) while giving pair transfers $+a = +0.606531$, $-a = -0.606531$, and $0$ (again with $a$ inserted analytically).
  - On the antisymmetric doublon, reduced variance in $H_{\mathrm{eff}}$ vanishes ($4.4\times 10^{-16}$), whereas full coupled electron–phonon variance is $2j^2(1-a) = 0.78693868$ (verified by $4\times 24$ Fock ED), detecting omitted phonon excitations directly from the effective variance formula.
- **Moving-phonon closed orbit ($j=U=\delta=0, \omega=2, g=1, \alpha=1/2$, $t \in [0, 2\pi/\omega]$):**
  - Evolving `ExactKet` with moving `WeylLangFirsov` (`ngsed_effective_matvec` gauge connection + 2-stage Gauss–Legendre Krylov steps) matches exact coupled electron–phonon Fock ED across the entire orbit ($\max_t \|C_{\mathrm{Weyl}}(t) - C_{\mathrm{ED}}(t)\|_\infty = 6.88\times 10^{-11}$). Before this comparison the Weyl amplitude matrix is multiplied by a unit-modulus factor that aligns the undetermined global phase with the ED reference on one off-diagonal element; an earlier version multiplied by the full complex ratio, whose modulus differs from 1 by less than $10^{-14}$ along the orbit, so the quoted error is unchanged.
  - At $t = 2\pi/\omega$, the phonon returns to vacuum ($|z| = 1.68\times 10^{-16}$, vacuum fidelity $1.0000000000$), while the electronic state acquires $e^{2\pi i\alpha^2 D^2}$: $C = \frac{1}{2}\begin{pmatrix}i & 1\\ 1 & i\end{pmatrix}$, $CC^\dagger = I/2$, and one-spin purity $\mathrm{Tr}((CC^\dagger)^2)$ drops from $1$ (rank-1 `SpinSlater`) to $1/2$ (rank-2 entangled electronic sector).

### 3. Forced harmonic oscillator integrators & linear response

For $H(t) = (X^2 + P^2)/4 - f(t) X$ on `vqs.Coherent` with step force $f_0 = 0.5$ and smooth pulse $f_0\sin^2(1.3 t)$ over $t \in [0, 4]$:

- At $\Delta t = 0.0125$, RK4 achieves max error $6.10\times 10^{-10}$ (step) / $5.97\times 10^{-10}$ (pulse) with exact $O(\Delta t^4)$ scaling, versus Heun's $7.82\times 10^{-5}$ / $4.74\times 10^{-5}$ with exact $O(\Delta t^2)$ scaling.
- `observable.linear_response.flow_susceptibility` matches analytic $\chi(z) = 2/(1-z^2)$ across $z = \omega + 0.15i$ to $3.22\times 10^{-15}$ and agrees with the time-domain Laplace transform of the RK4 impulse response to $6.67\times 10^{-5}$.

### 4. Bose-polaron vacuum agreement (4-mode recoil Hamiltonian)

At zero condensate density ($M=4$ modes, quartic LLP recoil $W_{kq} = k q / m_{\mathrm{imp}}$), the projective tangent space $T_0\mathcal M_G = \mathcal H_1 \oplus \mathcal H_2$ has dimension $4 + 10 = 14$:

- `tangent.linearize(H_bp, BosonGaussian.vacuum(4))` matches `truncated_boson_012_hamiltonian` across all 14 excitation frequencies to $3.55\times 10^{-15}$.
- 1-boson probe $A_1 = b_0 + b_0^\dagger$ spectral weights match to $1.11\times 10^{-15}$ ($\sum W_1 = 1$); 2-boson probe $A_2 = b_0 b_1 + b_0^\dagger b_1^\dagger$ spectral weights match to $8.99\times 10^{-15}$ ($\sum W_2 = 1$).
- Displacement-only `Coherent` recovers the 4 one-boson modes and omits all 10 two-boson recoil modes.

---

## Reusable gaussianx abstractions exercised

| Abstraction | Module | Reused across |
|:--|:--|:--|
| `branch_derivative` (GMRES & dense) | `gaussianx.observable.linear_response` | 50×50 Holstein ($\mu, \rho_s, f$), 4-spin cluster (field & constrained), 2-site thermal bond (full & 2-bit), phase-twisted hopping bond |
| `flow_susceptibility` | `gaussianx.observable.linear_response` | Forced harmonic oscillator linear response $\chi(z)$ |
| `tangent.linearize` & `response_weights` | `gaussianx.observable.tangent` | 4-mode Bose-polaron vacuum 1-boson & 2-boson spectra |
| `SpinHamiltonian` + `CartanPhase` + `LocalRotation` | `gaussianx.operator.spin`, `gaussianx.transformations.cartan` | Local TFIM, disordered QSK, `SpinCoherent`, `ClusterState`, and cross-statistics `expect_product` |
| `su2_single_site_twisted`, `fermion_twisted_expect`, `boson_twisted_expect` | `gaussianx.group.su2`, `gaussianx.gaussian.{fermion,boson}_twist` | Single conjugation rule across spin, fermion, and boson statistics through $\varphi=\pi$ |
| `DensityPhonon`, `InFrame`, `LangFirsov`, `WeylLangFirsov` | `gaussianx.operator.coupled`, `gaussianx.transformations.displacement` | 4×4 Holstein inclusion & quench, dressed bond (`SpinSlater` vs. `ExactKet`), moving-phonon closed orbit |
| `ExactKet`, `SpinSectorSpace`, `ngsed_effective_matvec`, `truncated_boson_012_hamiltonian` | `gaussianx.vqs.exact_sector` | Dressed bond, moving-phonon closed orbit, phase-twisted hopping, Bose-polaron vacuum |
| `pullback_log_kernel`, `BosonGaussian.position_kernel` | `gaussianx.transformations.coordinates`, `gaussianx.vqs.gaussian` | Mapped quartic oscillator 4-combo cross-table & quadrature refinement |
| `driver.RealTime`, `solvers.newton`, `minimizers.lbfgs` | `gaussianx.driver`, `gaussianx.solvers`, `gaussianx.minimizers` | 4×4 Holstein quench, 50×50 branch-loss continuation, 2×2 spin optimization, quartic oscillator optimization |
