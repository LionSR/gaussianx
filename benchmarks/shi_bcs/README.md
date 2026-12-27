# Pairing in the half-filled attractive Hubbard model

[Shi, Demler and Cirac, Fig. 2](https://arxiv.org/abs/1912.11907v1) · [Calculation](fig2.pdf) · [Numerical values](fig2.csv) · [Published coordinates](published_fig2.csv) · [Comparison](comparison.csv)

The pairing gap in Fig. 2(a) decreases smoothly through the mean-field transition. Can the variational flow have this shape before it reaches equilibrium? On the periodic $50\times50$ lattice at $U/t=-2$, the answer is yes. We set $t=k_B=1$ throughout.

## Equilibrium and finite flow time

At each temperature $T=0,0.005,\ldots,0.300$ we first minimize the free energy until the largest covariance speed is at most $10^{-12}$. The stationary solution agrees with the independent gap equation to $1.82\times10^{-10}$ in the gap and $2.63\times10^{-14}$ in the free energy per site. The pairing scale $T_c$ is the instability of the normal Gaussian state. It does not establish long-range order in the two-dimensional system.

| Momentum average | $T_c$ | $\lvert\Delta_s(0)\rvert$ | $f(0)$ | $f(0)-U/4$ |
|---|---:|---:|---:|---:|
| $50\times50$ | 0.205587588 | 0.376088604 | −2.138860058 | −1.638860058 |
| Bulk | 0.205587576 | 0.376084100 | −2.138860140 | −1.638860140 |

At $T=0.205$ the stationary calculation takes a flow time of $7910.2$. Already at $\tau=200$ the free energy is hard to distinguish from its final value on the scale of Fig. 2(b). The gap still changes appreciably.

| $T$ | Printed circle | Stationary gap | Gap at $\tau=200$ | Maximum speed at $\tau=200$ |
|---:|---:|---:|---:|---:|
| 0.200 | 0.106834 | 0.106734 | 0.106832 | $5.08\times10^{-6}$ |
| 0.205 | 0.053950 | 0.034964 | 0.053950 | $2.04\times10^{-4}$ |
| 0.210 | 0.013821 | 0 | 0.013820 | $2.91\times10^{-4}$ |
| 0.215 | 0.002434 | 0 | 0.002434 | $1.07\times10^{-4}$ |
| 0.220 | 0.000388 | 0 | 0.000387 | $2.60\times10^{-5}$ |

**Inference from the figure.** The paper does not specify the initial pairing or a stopping time. After inspecting the eight circles from $T=0.195$ through $0.230$, we varied both parameters. The [saved scan](finite_time.csv) compares 21 uniform seeds and 30 flow times between 10 and 300. It includes a finer spacing near the minimum. The pair $q(0)=(0.2125,0)$ and $\tau=200$ minimizes the largest absolute gap discrepancy over these circles, giving $4.2\times10^{-6}$ to two significant digits. We use the same pair at every temperature and in the bulk. It describes the plotted tail, but does not determine the authors' procedure uniquely. The bulk curve and the circles agree with one another to within $5.2\times10^{-6}$ wherever both have vertices, so they give little independent information about this inference.

The finite-time and stationary calculations serve different purposes. For the finite-time calculation we integrate for 1,000 RK4 steps of length $0.2$. Halving the step changes the gap by less than $4.85\times10^{-7}$ and the free energy by less than $5.14\times10^{-11}$. At 28 of the 61 temperatures on the finite lattice the flow has yet to meet the stationarity criterion.

## Comparison with the figure

We retain all 1,972 symbol centres and line vertices within the stated temperature grids, including overlapping paths. These counts describe the drawing. In particular a triangle and a line vertex can represent the same calculation.

| Source in Fig. 2 | Within reading tolerance at equilibrium | Within tolerance at $\tau=200$ |
|---|---:|---:|
| Gap, finite-lattice circles | 53 / 61 | 61 / 61 |
| Gap, bulk line | 35 / 42 | 42 / 42 |
| Shifted free energy, finite-lattice circles | 60 / 60 | 60 / 60 |
| Shifted free energy, bulk line | 54 / 54 | 54 / 54 |

Both imaginary-time insets use the specified source strengths. The largest discrepancies among their 1,755 readings are $1.84\times10^{-5}$ for the gap and $7.57\times10^{-7}$ for the shifted free energy, within the reading tolerance at every point. Halving the time step changes the gap by at most $1.91\times10^{-9}$ and the free energy by at most $9.07\times10^{-11}$.

The [digitizer](digitize_1912_11907.py) reads `fig1.pdf` from the [arXiv source](https://arxiv.org/src/1912.11907v1). Each axis is calibrated on its own ticks. We average the distinct vertices of each circle or triangle and retain the interior vertices of the lines. We omit the clipped extensions beyond $T=0.30$ and $0.05$. We round abscissae to the inferred temperature grids with spacing $0.005$ and $0.0001$, respectively, after checking their distance from those grids. The reading tolerance is the maximum tick residual plus $0.005$ PDF point for rounding, converted to data units. The table gives the raw positions, tolerances, radii and stroke widths separately. Neither stroke widths nor radii enter the comparison.

## Conventions and evolution

Following the [package notation](../../NOTATION.md), we suppress the momentum index on each reduced block and write a bar for the full momentum average with degenerate energies grouped. Here $\boldsymbol{\sigma} = (\sigma^x, \sigma^z)$ denotes the pair of Pauli matrices (distinct from the bosonic symplectic form).

For $C = (c_{k\uparrow}, c^\dagger_{-k\downarrow})^t$ and real singlet pairing, $\Gamma_f = \langle CC^\dagger\rangle = (I + r\cdot\boldsymbol{\sigma})/2$ with $r = (x, z)$, giving $P = \langle c_\downarrow c_\uparrow\rangle = -\bar x/2$ and $n = 1 - \bar z$. The Hartree field cancels $\mu = U/2$, and $\xi = -2(\cos k_x + \cos k_y)$; opposite energies carry opposite $z$ and equal $x$, preserving $n = 1$. With $h = (UP, \xi)$ and $\mathcal{H}_f = h\cdot\boldsymbol{\sigma}$, the benchmark reports the gap magnitude $|UP|$. Wick contraction yields

$$
f=-\overline{\xi z}+U(1/4+P^2)-TS,\qquad
S=2\overline{H_2((1-|r|)/2)},
$$

where $H_2$ is the binary entropy in nats. Replacing $U n_\uparrow n_\downarrow$ by $U(n_\uparrow - 1/2)(n_\downarrow - 1/2)$ shifts the energy by $-Un/2 + U/4$, so the paper's vertical scale equals $f - U/4 = f + 0.5$ (whereas the grand potential is $f - \mu n = f + 1$).

- **FEFVM logit flow:** SM9 gives $\Omega_f = \log[\Gamma_f(I - \Gamma_f)^{-1}] = 2q\cdot\boldsymbol{\sigma}$ with $q = su$, $r = bu$, $b = \tanh s$, and $|u| = 1$. Setting $a = h - 2Tq$ and $\mathcal{F}_f = \mathcal{H}_f - T\Omega_f = a\cdot\boldsymbol{\sigma}$, SM45 without polarons reduces by Pauli multiplication to

$$
\dot\Gamma_f=\lbrace\Gamma_f,\mathcal F_f\rbrace-2\Gamma_f\mathcal F_f\Gamma_f,\qquad
\dot r=(1+b^2)a-2(r\cdot a)r .
$$

Hence $\dot f = -\overline{a\cdot\dot r} \le 0$, with radial mobility $1 - b^2$ and transverse mobility $1 + b^2$. Dividing by the corresponding Jacobians $1 - b^2$ and $b/s$ produces the implemented ODE $\dot q = a_\parallel + 2s\coth(2s)a_\perp$ (identity mobility at $q = 0$), avoiding logarithms of saturated covariances.

Each temperature starts independently at $q = (0.1, 0)$ with zero source and evolves via RK4 with step $0.2$ until $\max_k |\dot r_k| \le 10^{-12}$ (including $T = 0$). The host verifies the final residual and raises an error if the step limit is reached before convergence. Because an exact zero seed remains at the unstable normal stationary point, the nonzero seed selects the paired minimum below $T_c$. Zero-logit unit tests check $dr/dq = I$ and the derivatives of the flow and free energy, staying away from the non-differentiable cusp of $|UP|$ at zero.

### Independent BCS

For $E = \sqrt{\xi^2 + d^2}$, the compiled bracketed solver [`solvers.bracketed`](../../src/gaussianx/solvers.py) solves $|U|\overline{\tanh(E/2T)/(2E)} = 1$ across all temperatures simultaneously, setting $d = 0$ when the left-hand side at $d = 0$ is at most $1$ (equality defines $T_c$), and evaluates $f = U/4 - d^2/U - \bar E - 2T\overline{\log(1 + e^{-E/T})}$.

Bulk averages use the square-lattice density of states $K(1 - (\xi/4)^2)/(2\pi^2)$ (elliptic parameter), folded about zero via $\xi = 4v^4$ on $128$ Gauss–Legendre nodes computed from Jacobi-matrix eigenvalues with $K$ evaluated by arithmetic–geometric mean in JAX (matching SciPy weights to $8\times 10^{-15}$).

### ITVM

The imaginary-time flow starts from infinite temperature ($q = 0$), shifts $UP \to UP + \epsilon$ with $\epsilon = 10^{-8}$ or $10^{-12}$ (including the Hermitian conjugate omitted from the printed source, while excluding $\epsilon$ from observables), and drops the entropy force.

RK4 integrates the full SM45 right-hand side with step size at most $0.05$ to $\tau = \beta/2$, where free modes reach $q_z = \xi\tau$ and occupation $1/(1 + e^{\beta\xi})$. Integrating the half-strength generator of SM21 requires duration $\tau = \beta$ to reach inverse temperature $\beta$ (integrating SM21 only to $\beta/2$, as stated in the accompanying text, produces temperature $2T$).

## Reproduction

From the repository root, install the `benchmarks` and `digitize` extras. The first command is needed to extract the source again. The checked-in coordinates suffice for the other two commands.

~~~sh
.venv/bin/python benchmarks/shi_bcs/digitize_1912_11907.py /path/to/fig1.pdf
.venv/bin/python benchmarks/shi_bcs/bcs.py --force
.venv/bin/python benchmarks/shi_bcs/bcs.py --report-only
~~~

The second command recomputes all series in double precision. The last rebuilds the comparison and figure from the saved coordinates and numerical tables. The calculation records physical and shifted free energy per site, gap, entropy, filling, stopping time, maximum covariance speed and the largest single-step rise in free energy where applicable. The two finite-time series use the inferred settings above. The stationary solver and the imaginary-time calculations are independent of the digitized values.
