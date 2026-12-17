# Shi, Demler & Cirac, Fig. 2 — Gaussian BCS

[arXiv:1912.11907v1](https://arxiv.org/abs/1912.11907v1), source figure `fig1.pdf`.
Half filling, periodic square lattice, $U=-2$, $t=k_B=1$. From the project root:

~~~sh
JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/shi_bcs/bcs.py
~~~

Tested with JAX 0.12.1, CPU, float64; NumPy, Matplotlib, pandas. Install the `benchmarks` extra from the [package instructions](../../README.md). The script
uses scoped double precision and leaves backend selection to the caller. For
interactive use wrap both grid creation and integration in `with jax.enable_x64():`.
The dispersion uses JAX cospi on the first quadrant with exact particle–hole
partners, without rounding energies to classify zero modes. The first command regenerates
[fig2.pdf](fig2.pdf) and [fig2.csv](fig2.csv). CSV rows give method, $T$, gap,
physical and shifted free energy per site, plus entropy and density for the
flows. Only FEFVM has stopping time, final maximum covariance-vector speed
and largest positive single-step free-energy change. No paper data enter the dynamics.

## Results

$$
\begin{array}{lrrrr}
\text{BCS} & T_c & |\Delta_s(0)| & f(0) & f(0)-U/4 \\ \hline
50\times50 & 0.205587588 & 0.376088604 & -2.138860058 & -1.638860058 \\
\text{Bulk} & 0.205587576 & 0.376084100 & -2.138860140 & -1.638860140
\end{array}
$$

Across $T=0,0.005,\ldots,0.300$, fixed-$T$ FEFVM and finite BCS agree
within $1.9\times10^{-10}$ in gap and $3\times10^{-14}$ in $f$. Finite-size
differences reach $4.51\times10^{-6}$ and $8.20\times10^{-8}$ respectively.
The largest step increase in $f$ was $1.34\times10^{-15}$ or less. This is a
Gaussian pairing scale, not a 2D ordering temperature or an exact Hubbard result.

**Paper comparison.** The original PDF marker centers agree to $1.7\times10^{-5}$
in gap through $T=0.195$, and $1.6\times10^{-6}$ in shifted $f$ over all 60 markers.
The zoom shows the discrepancy: at $T=0.205,0.210,0.215$ the paper gives
about $0.05395,0.01382,0.00243$, versus $0.034964,0,0$ converged. At 0.205
relaxation took $\tau=7910.2$ (151.4 at 0.100). Incomplete relaxation is plausible;
the authors' seed, stopping rule and cause of the tail are unknown. No fit was made.

The ITVM gap reaches half the ground-state value near 0.01121 and 0.00726
for the two sources, not near $T_c$. Both inset pairs agree with the vector
vertices within $1.9\times10^{-5}$ in gap and $9\times10^{-7}$ in shifted $f$.
These are graphical comparisons, not solver tolerances. The native PDF and
[arXiv source](https://arxiv.org/src/1912.11907v1) contain the same figure stream.
Calibrate each panel with its ticks, take the centers of marker bounding boxes,
not the mean of repeated path vertices, and round inset temperatures to 0.0001.
An SVG conversion adds up to $6.1\times10^{-6}$ to extracted gaps. Only the
five zoom markers are transcribed in the plotting routine.

## Conventions and evolution

Following the [package notation](../../NOTATION.md), suppress the momentum index on each reduced block and write a bar for the full momentum average (equal energies grouped). Here $\boldsymbol{\sigma}=(\sigma^x,\sigma^z)$ denotes the two Pauli matrices, not the bosonic symplectic matrix. For
$C=(c_{k\uparrow},c^\dagger_{-k\downarrow})^t$ and real singlet pairing,
$\Gamma_f=\langle CC^\dagger\rangle=(I+r\cdot\boldsymbol{\sigma})/2$ with $r=(x,z)$.
Then $P=\langle c_\downarrow c_\uparrow\rangle=-\bar x/2$ and $n=1-\bar z$.
The Hartree field cancels $\mu=U/2$; $\xi=-2(\cos k_x+\cos k_y)$.
Opposite energies have opposite $z$ and equal $x$, preserving $n=1$.
With $h=(UP,\xi)$ and $\mathcal H_f=h\cdot\boldsymbol{\sigma}$ we report $|UP|$, not the signed field. Wick contraction gives

$$
f=-\overline{\xi z}+U(1/4+P^2)-TS,\qquad
S=2\overline{H_2((1-|r|)/2)},
$$

where $H_2$ is binary entropy in nats. The paper's scale matches $f-U/4=f+0.5$:
replacing $Un_\uparrow n_\downarrow$ by $U(n_\uparrow-1/2)(n_\downarrow-1/2)$
shifts the expectation by $-Un/2+U/4$. This is **not** $f-\mu n=f+1$.

SM9 gives $\Omega_f=\log[\Gamma_f(I-\Gamma_f)^{-1}]=2q\cdot\boldsymbol{\sigma}$ with
$q=su$, $r=bu$, $b=\tanh s$, $|u|=1$. Set $a=h-2Tq$, $\mathcal F_f=\mathcal H_f-T\Omega_f=a\cdot\boldsymbol{\sigma}$.
With no polaron, SM45 reduces by Pauli multiplication to

$$
\dot\Gamma_f=\{\Gamma_f,\mathcal F_f\}-2\Gamma_f\mathcal F_f\Gamma_f,\qquad
\dot r=(1+b^2)a-2(r\cdot a)r .
$$

Thus $\dot f=-\overline{a\cdot\dot r}\le0$: radial and transverse mobilities
are $1-b^2$ and $1+b^2$. Dividing by the respective Jacobians $1-b^2,b/s$
gives the implemented ODE $\dot q=a_\parallel+2s\coth(2s)a_\perp$
(identity mobility at zero). This avoids logarithms of saturated covariances.
Start each temperature independently at $q=(0.1,0)$ without a source;
RK4 step 0.2 until $\max_k|\dot r_k|\le10^{-12}$, including $T=0$. The host checks the residual and raises if the step limit
is reached without stationarity. Stationarity alone does not identify a
minimum: an exactly zero seed also permits the unstable normal solution.
The zero-logit tests check $dr/dq=I$ and derivatives of the flow and free
energy, not a derivative of the absolute gap at its cusp.

**Independent BCS.** For $E=\sqrt{\xi^2+d^2}$ solve
$|U|\overline{\tanh(E/2T)/(2E)}=1$ by the bracketed search
[`solvers.bracketed`](../../src/vargaussx/solvers.py), compiled for all
temperatures at once, using $d=0$ if the left side
at zero gap is at most one; equality there defines $T_c$. Compute
$f=U/4-d^2/U-\bar E-2T\overline{\log(1+e^{-E/T})}$. Bulk averages use the
square-lattice DOS $K(1-(\xi/4)^2)/(2\pi^2)$ (elliptic parameter), folding
about zero with $\xi=4v^4$ and 128 Gauss–Legendre nodes. The nodes are the
eigenvalues of the Jacobi matrix and $K$ is an arithmetic–geometric mean,
both in JAX; they agree with SciPy to $8\times10^{-15}$ in the weights.

**ITVM.** Start at $q=0$ (infinite temperature), replace $UP$ by $UP+\epsilon$
with $\epsilon=10^{-8},10^{-12}$ and omit the entropy force. Assume the Hermitian
conjugate missing from the printed source; exclude the source from observables.
Run RK4 with step at most 0.05 to $\tau=\beta/2$ for the **full** SM45 RHS.
Free modes give $q_z=\xi\tau$, hence occupation $1/(1+e^{\beta\xi})$.
SM21's half generator instead needs duration $\beta$, not the accompanying
text's $\beta/2$; using both halves would give temperature $2T$.
