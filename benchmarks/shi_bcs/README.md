# Shi, Demler & Cirac, Fig. 2 — Gaussian BCS

[arXiv:1912.11907v1](https://arxiv.org/abs/1912.11907v1), source figure `fig1.pdf` · [Figure](fig2.pdf) · [Data](fig2.csv)

- **Target:** Half-filled attractive Hubbard model ($U = -2$, $t = k_B = 1$) on a periodic $50\times 50$ square lattice and in the bulk limit, reproducing Fig. 2 of `arXiv:1912.11907v1` with fixed-$T$ FEFVM, independent BCS, and ITVM.
- **Main results:** Across $T = 0, 0.005, \ldots, 0.300$, fixed-$T$ FEFVM and finite-lattice BCS agree within $1.9\times 10^{-10}$ in gap $|\Delta_s|$ and $3\times 10^{-14}$ in free energy $f$ ($T_c = 0.205587588$ on $50\times 50$, $0.205587576$ in bulk). Extracted PDF markers agree to $1.7\times 10^{-5}$ in gap through $T = 0.195$ and to $1.6\times 10^{-6}$ in shifted $f$ across all 60 markers; near $T_c$ ($T = 0.205, 0.210, 0.215$), the paper shows a residual tail ($0.05395, 0.01382, 0.00243$ vs. converged $0.034964, 0, 0$).
- **Run** from the project root (regenerates [fig2.pdf](fig2.pdf) and [fig2.csv](fig2.csv)):

~~~sh
JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/shi_bcs/bcs.py
~~~

## Results

$$
\begin{array}{lrrrr}
\text{BCS} & T_c & |\Delta_s(0)| & f(0) & f(0)-U/4 \\ \hline
50\times50 & 0.205587588 & 0.376088604 & -2.138860058 & -1.638860058 \\
\text{Bulk} & 0.205587576 & 0.376084100 & -2.138860140 & -1.638860140
\end{array}
$$

Across $T = 0, 0.005, \ldots, 0.300$, fixed-$T$ FEFVM and finite-lattice BCS agree within $1.9\times 10^{-10}$ in gap and $3\times 10^{-14}$ in $f$, while finite-size differences between $50\times 50$ and bulk reach $4.51\times 10^{-6}$ in gap and $8.20\times 10^{-8}$ in $f$. The largest single-step increase in $f$ during FEFVM flow is at most $1.34\times 10^{-15}$. Here $T_c$ is the Gaussian mean-field pairing scale of the variational ansatz.

- **Paper comparison (main panel):** Original PDF marker centers match our results to $1.7\times 10^{-5}$ in gap through $T = 0.195$ and to $1.6\times 10^{-6}$ in shifted $f$ over all 60 markers. In the zoom near $T_c$ ($T = 0.205, 0.210, 0.215$), the paper plots about $0.05395, 0.01382, 0.00243$ against our converged values $0.034964, 0, 0$. At $T = 0.205$, relaxation requires $\tau = 7910.2$ (compared to $\tau = 151.4$ at $T = 0.100$), so slow critical relaxation is a plausible cause for the published tail, although the authors' seed and stopping rule are unspecified. All benchmark curves are computed from first principles without fitting.
- **ITVM insets:** For the two source strengths ($\epsilon = 10^{-8}, 10^{-12}$), the ITVM gap drops to half its ground-state value near $T = 0.01121$ and $T = 0.00726$, far below $T_c$. Both inset pairs match the extracted vector vertices within $1.9\times 10^{-5}$ in gap and $9\times 10^{-7}$ in shifted $f$, reflecting vector-graphics extraction resolution. The extracted vertices are not stored, so this comparison cannot be rechecked from the repository either.
- **PDF extraction:** The native PDF and [arXiv source](https://arxiv.org/src/1912.11907v1) share the same figure stream; extraction calibrates each panel from its axis ticks, locates markers by bounding-box centers (avoiding bias from repeated path vertices), and rounds inset temperatures to $0.0001$. An SVG conversion adds up to $6.1\times 10^{-6}$ to extracted gaps. Only the five zoom markers are transcribed in the plotting routine; the full marker extraction is not stored, so the marker comparison above cannot be rechecked from the repository.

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
\dot\Gamma_f=\{\Gamma_f,\mathcal F_f\}-2\Gamma_f\mathcal F_f\Gamma_f,\qquad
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

## Reproduction and outputs

Verified with JAX 0.12.1 (CPU, float64), NumPy, Matplotlib, and pandas using the `benchmarks` extra from the [package instructions](../../README.md). The script uses scoped double precision and leaves backend selection to the caller; for interactive use, wrap both grid creation and integration in `with jax.enable_x64():`.

The dispersion evaluates JAX `cospi` on the first quadrant with exact particle–hole partners, classifying zero modes analytically without rounding energies. Rows in [fig2.csv](fig2.csv) record method, $T$, gap, physical and shifted free energy per site, and (for the flows) entropy and density; FEFVM rows additionally store stopping time, final maximum covariance-vector speed, and largest positive single-step free-energy change. No paper data enter the dynamics.
