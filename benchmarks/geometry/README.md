# Variational geometry of closed quantum systems (`2004.01015`)

Reproduces and audits [Hackl, Guaita, Shi, Haegeman & Demler, *Geometry of variational methods: dynamics of closed quantum systems*, SciPost Phys. **9**, 048 (2020), `2004.01015`](https://arxiv.org/abs/2004.01015) across Fig. 4 / Example 20 and Sec. IV.B–C:

- **Fig. 4 & Example 20 (`fig4_principles.py`):** `gaussianx.geometry.project_flow` reproduces exact closed-form non-Kähler flows to $1.47\times 10^{-13}$ and independent 256-dim Fock space to $10^{-10}\text{–}10^{-16}$, verifies Berry/total phase evolution via `PhasedState`, and documents six verified errata in Examples 7, 9, 20 and `figure4.pdf`.
- **4D partially Kähler manifold & Sec. IV.B–C (`kahlerized_and_modes.py`):** Exhibits three-way divergence (`lagrangian` vs. `mclachlan` vs. `kahlerized`) with $\mathrm{GL}(4)$ coordinate invariance verified to $\le 2.22\times 10^{-15}$, compares Holstein-dimer TDVP, Ritz, quasiparticle, and exact Fock excitation spectra (satisfying the Ritz bound and $f$-sum rule $\omega_b = 1.00000000000000$), and cross-checks $\chi_{xx}(\omega+i\eta)$ against real-time weak-kick evolution to $3.87\times 10^{-6}$ relative error.

[Fig. 4 script](fig4_principles.py) · [Fig. 4 phase portraits](fig4_principles.pdf) · [Panel (a) diagnostics](fig4_diagnostics.pdf) · [Fig. 4 trajectories](fig4_trajectories.csv)

[4D Kählerized & spectra script](kahlerized_and_modes.py) · [4D & Sec. IV.B–C figure](kahlerized_and_modes.pdf) · [Spectra table](modes_comparison.csv)

[Geometry engine](../../src/gaussianx/geometry/__init__.py) · [Projection principles](../../src/gaussianx/geometry/projection.py) · [Global phase](../../src/gaussianx/geometry/phase.py) · [Driver](../../src/gaussianx/driver/evolution.py) · [Tangent spectra](../../src/gaussianx/observable/tangent.py) · [Linear response](../../src/gaussianx/observable/response.py)

## Reproduce

From the `gaussianx` root, after `uv venv --python 3.14` and `uv pip install -e '.[benchmarks]'` (both scripts enable x64). `--output` keeps the saved tables, so that you can compare with them:

~~~sh
JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/geometry/fig4_principles.py --output /tmp/geometry
JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/geometry/kahlerized_and_modes.py --output /tmp/geometry
~~~

Redraw figures from stored CSV tables without rerunning scans:

~~~sh
JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/geometry/fig4_principles.py --plot-only
JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/geometry/kahlerized_and_modes.py --plot-only
~~~

---

## 1. Fig. 4: Non-Kähler variational principles (`fig4_principles.py`)

### System and conventions bridge

Example 20 of `2004.01015` considers two bosonic modes in blocked quadrature order $\hat\xi = (\hat q_1, \hat q_2, \hat p_1, \hat p_2)^T$ with $[\hat q_j, \hat p_k] = i\delta_{jk}$ and symplectic form $\Omega = \bigl(\begin{smallmatrix}0 & I_2 \\ -I_2 & 0\end{smallmatrix}\bigr)$. `gaussianx` `BosonGaussian` uses $R = (x_1, x_2, p_1, p_2)^T = \sqrt{2}\,\hat\xi$ with $[R_a, R_b] = 2i\sigma_{ab}$ (`NOTATION.md`), so displacements scale as $\Delta_R = \sqrt{2}\,z$ while the vacuum covariance is $\Gamma_b = \Gamma = I_4$ in both conventions.

The normal-ordered quadratic Hamiltonian of Eq. (272) with $\epsilon_1 = 1, \epsilon_2 = 2$ is
$$\hat H = \tfrac{1}{2} h_{ab} \hat\xi^a \hat\xi^b - \tfrac{\epsilon_1 + \epsilon_2}{2} = \tfrac{1}{4} R^T h R - \tfrac{\epsilon_1 + \epsilon_2}{2}, \qquad h = \mathrm{blockdiag}(h_0, h_0),$$
$$h_0 = \begin{pmatrix} c_1 & c_3 \\ c_3 & c_2 \end{pmatrix}, \quad c_1 = \epsilon_1\cos^2\phi + \epsilon_2\sin^2\phi, \quad c_2 = \epsilon_1\sin^2\phi + \epsilon_2\cos^2\phi, \quad c_3 = \tfrac{\epsilon_1-\epsilon_2}{2}\sin(2\phi).$$

The 2-parameter non-Kähler coherent submanifold of Eq. (268) sets $z = T(r)\tilde z$ with $\tilde z = (\tilde q, \tilde p)^T$, fixed $r$, and canonical observable readout $P_{\mathrm{obs}}(r)$ ($P_{\mathrm{obs}} T = I_2$):
$$T(r) = \begin{pmatrix} \cosh r & 0 \\ \sinh r & 0 \\ 0 & \cosh r \\ 0 & -\sinh r \end{pmatrix}, \qquad P_{\mathrm{obs}}(r) = \begin{pmatrix} \cosh r & -\sinh r & 0 & 0 \\ 0 & 0 & \cosh r & \sinh r \end{pmatrix}.$$

For centered coherent tangent vectors $2\langle V_\mu | V_\nu \rangle = g_{\mu\nu} + i\omega_{\mu\nu}$, the induced projective geometry is
$$g = T^T T = \cosh(2r)\,I_2, \qquad \omega = T^T \Omega T = \begin{pmatrix} 0 & 1 \\ -1 & 0 \end{pmatrix},$$
with Kähler singular values $c_1 = c_2 = \mathrm{sech}(2r)$ and coordinate-invariant Kähler defect
$$\mathrm{kahler\_defect}(g, \omega) = 1 - \mathrm{sech}^2(2r) = \tanh^2(2r).$$

Starting from $\tilde z(0) = (1, 0)$ over $t \in [0, 4.5]$ with RK4 step $dt = 10^{-3}$ inside `driver.RealTime`, `project_flow` produces:

- **Lagrangian TDVP** ($\omega \dot{\tilde z} = -\partial E$): $\dot{\tilde z} = K_2 \tilde z$ with $K_2 = \bigl(\begin{smallmatrix} 0 & a_2^+ \\ a_2^- & 0 \end{smallmatrix}\bigr)$,
  $$a_2^\pm = \pm\tfrac{1}{2}\Big[(\epsilon_1 + \epsilon_2)\cosh(2r) + (\epsilon_1 - \epsilon_2)\big(\cos 2\phi \mp \sin 2\phi\,\sinh 2r\big)\Big], \qquad \omega_2 = \sqrt{-a_2^+ a_2^-}.$$
  Conserves $E(\tilde z) = \frac{1}{2}(-a_2^-\tilde q^2 + a_2^+\tilde p^2) \equiv E_0$ on an ellipse of semi-axis ratio $b/a = \sqrt{-a_2^-/a_2^+}$.
- **McLachlan TDVP** ($g \dot{\tilde z} = f_{\mathrm{Im}} = 2\mathrm{Im}\,\langle V_\mu | \hat H | \psi\rangle = T^T \Omega h T \tilde z$): $\dot{\tilde z} = K_1 \tilde z$ with $K_1 = \bigl(\begin{smallmatrix} 0 & a_1^+ \\ -a_1^+ & 0 \end{smallmatrix}\bigr)$,
  $$a_1^+ = \omega_1 = \tfrac{1}{2}\Big[(\epsilon_1 - \epsilon_2)\cos 2\phi + (\epsilon_1 + \epsilon_2)\mathrm{sech}(2r)\Big].$$
  Minimizes $\|(\partial_t + i\hat H)|\psi\rangle\|$ at every state. Because $[\hat H, \hat N] = 0$ and $\mathbb{Q}_\psi \hat N |\psi\rangle = \tilde z^\mu |V_\mu\rangle \in \mathcal{T}_\psi \mathcal{M}$, Proposition 7 of `2004.01015` guarantees that McLachlan conserves $\langle\hat N\rangle = \frac{1}{2}\cosh(2r)(\tilde q^2 + \tilde p^2) \equiv \frac{1}{2}\cosh(2r)$ on the unit circle while $E(t)$ oscillates over $[E(1,0), E(0,1)]$.

### Independent 256-dim two-mode Fock-space verification

At $(r, \phi) = (0.3, 0.3)$ and test point $\tilde z = (0.8, -0.5)$, `fig4_principles.py` builds the displaced ket $D(T\tilde z)|0,0\rangle$ directly in a truncated two-mode Fock space ($16 \times 16 = 256$ basis states, central-difference tangent step $10^{-6}$, zero shared formulas with `gaussianx.geometry`):

| Check against independent Fock space | Max error |
|---|---:|
| Tangent Gram matrix $2\langle V_\mu\vert V_\nu\rangle - (g + i\omega)_{\mu\nu}$ | $2.13\times 10^{-10}$ |
| Weyl-gauge Berry connection $A_\mu - \mathrm{Im}\,\langle\psi\vert \partial_\mu\psi\rangle$ | $8.84\times 10^{-12}$ |
| Energy $E(\tilde z)$ (vs Fock / vs `BosonGaussian` + `Harmonic`) | $3.33\times 10^{-16}$ / $3.33\times 10^{-16}$ |
| Particle number $\langle \hat N \rangle = \langle \hat n_1 + \hat n_2 \rangle$ | $1.11\times 10^{-16}$ |
| Energy gradient $\partial_\mu E$ / imaginary force $f_{\mathrm{Im},\mu}$ | $8.31\times 10^{-11}$ / $8.04\times 10^{-11}$ |
| Instantaneous residual $\Vert (\partial_t + i\hat H)\vert \psi\rangle\Vert $ (Lag, McL, McL conserve $E$) | $5.82\times 10^{-11}$ |
| Unitary evolution $\langle \hat{\tilde q}, \hat{\tilde p}\rangle$ at $t=1.5$ vs $P_{\mathrm{obs}} e^{tK} z_0$ | $1.78\times 10^{-15}$ |

### Verified 12-digit numerical table for all four panels ($\epsilon_1 = 1, \epsilon_2 = 2, \tilde z(0) = (1, 0), t \in [0, 4.5]$)

| Panel | $(r, \phi)$ | Kähler defect $\tanh^2 2r$ | $\omega_1$ (McL) | $a_2^+$ (Lag) | $a_2^-$ (Lag) | $\omega_2$ (Lag) | $b/a$ (Lag) | $E(1,0)$ | $E(0,1)$ | $N_0$ |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| **(a)** Non-Kähler, coupled | $(0.3, 0.3)$ | $0.288422237413$ | $0.852658223978$ | $1.545270846569$ | $-1.185789193249$ | $1.353648946553$ | $0.875994619039$ | $0.592894596624$ | $0.772635423284$ | $0.592732609121$ |
| **(b)** Non-Kähler, uncoupled | $(0.3, 0.0)$ | $0.288422237413$ | $0.765326031433$ | $1.278197827363$ | $-1.278197827363$ | $1.278197827363$ | $1.000000000000$ | $0.639098913682$ | $0.639098913682$ | $0.592732609121$ |
| **(c)** Kähler, coupled | $(0.0, 0.3)$ | $0.000000000000$ | $1.087332192545$ | $1.087332192545$ | $-1.087332192545$ | $1.087332192545$ | $1.000000000000$ | $0.543666096273$ | $0.543666096273$ | $0.500000000000$ |
| **(d)** Kähler, uncoupled | $(0.0, 0.0)$ | $0.000000000000$ | $1.000000000000$ | $1.000000000000$ | $-1.000000000000$ | $1.000000000000$ | $1.000000000000$ | $0.500000000000$ | $0.500000000000$ | $0.500000000000$ |

Endpoints at $t = 4.5$ and maximum `driver.RealTime` ($dt = 10^{-3}$) errors against exact closed-form $e^{t K_2}$, $e^{t K_1}$, and `gaussianx` `BosonGaussian` + `Harmonic`:

| Panel | $\tilde z_{\mathrm{exact}}(4.5)$ | $\tilde z_{\mathrm{Lag}}(4.5)$ | $\tilde z_{\mathrm{McL}}(4.5)$ | Max err (Lag / McL / `BosonGaussian`) |
|:--|:--|:--|:--|--:|
| **(a)** | $(-0.218357077813,\ +1.158377742861)$ | $(+0.981669360669,\ +0.166957464993)$ | $(-0.767817120285,\ +0.640669079789)$ | $1.47\times 10^{-13}$ / $1.79\times 10^{-14}$ / $3.37\times 10^{-14}$ |
| **(b)** | $(-0.145851957470,\ +1.029962213567)$ | $(+0.862151638965,\ +0.506650324612)$ | $(-0.954632087458,\ +0.297787806323)$ | $1.09\times 10^{-13}$ / $1.12\times 10^{-14}$ / $1.26\times 10^{-13}$ |
| **(c)** | $(-0.271957543552,\ +0.856169058306)$ | $(+0.179625637716,\ +0.983735040687)$ | $(+0.179625637716,\ +0.983735040687)$ | $5.96\times 10^{-14}$ / $5.96\times 10^{-14}$ / $1.04\times 10^{-13}$ |
| **(d)** | $(-0.210795799431,\ +0.977530117665)$ | $(-0.210795799431,\ +0.977530117665)$ | $(-0.210795799431,\ +0.977530117665)$ | $3.94\times 10^{-14}$ / $3.94\times 10^{-14}$ / $3.72\times 10^{-14}$ |

### Panel (a) quantitative diagnostics (`fig4_diagnostics.pdf`)

- **Energy:** Exact and Lagrangian stay constant at $E_0 = 0.592894596624$; unconstrained McLachlan oscillates in $[0.592894596624, 0.772635423284]$. Applying `conserve_projector` via `driver.RealTime(..., principle="mclachlan", conserve=(H,))` restores energy conservation to $1.89\times 10^{-15}$ by restricting McLachlan to the same energy ellipse at minimum-error speed.
- **Particle number:** Exact and McLachlan stay constant at $N_0 = \frac{1}{2}\cosh(0.6) = 0.592732609121$; Lagrangian and energy-constrained McLachlan oscillate over $[0.454843234513, 0.592732609121]$.
- **Instantaneous Schrödinger residual $\|(\partial_t + i\hat H)|\psi\rangle\|$:** Evaluated at the same instantaneous state $\tilde z_{\mathrm{Lag}}(t)$ at every $t \in [0, 4.5]$, the variational hierarchy holds pointwise: $\mathrm{McLachlan} \le \mathrm{McLachlan\ (conserve\ }E\mathrm{)} < \mathrm{Lagrangian}$ (time means $0.585402 \le 0.588375 < 0.693974$, gap $\ge 0.0747$ at every instant). Along own trajectories, mean errors are $0.611453$ (McL), $0.572848$ (McL conserve $E$), and $0.693974$ (Lag).
- **Global & geometric Berry phase (`PhasedState`, `berry_phase_rhs`):** Under quadratic Lagrangian evolution, $\dot\varphi_{\mathrm{geom}} = -A\cdot\dot{\tilde z} = E(\tilde z)$ cancels the dynamic phase $-E$ identically ($\varphi_{\mathrm{geom, Lag}}(4.5) = 2.668025684809\,\mathrm{rad}$, $\varphi_{\mathrm{tot, Lag}}(4.5) = 2.13\times 10^{-18}\,\mathrm{rad}$, matching the Weyl-gauge exact phase $\varphi_{\mathrm{exact}} \equiv 0$). Under McLachlan evolution, $\dot\varphi_{\mathrm{geom}} = \frac{1}{2}\omega_1$ leaves an uncanceled dynamic contribution against $-E_{\mathrm{McL}}(t)$, producing a net phase drift $\varphi_{\mathrm{geom, McL}}(4.5) = 1.918481003950\,\mathrm{rad}$ and $\varphi_{\mathrm{tot, McL}}(4.5) = -1.102113385484\,\mathrm{rad}$.

---

## 2. Verified errata in `2004.01015` (Examples 7, 9, 20 & `figure4.pdf`)

Direct comparison of the published LaTeX source (`Variational-geometry-closed.tex`), `figure4.pdf`, and first-principles Fock-space / `gaussianx.geometry` calculations identifies six discrepancies:

| # | Location in `2004.01015` | Printed in paper | Verified first-principles reality | Direct evidence |
|:--|:--|:--|:--|:--|
| **1** | Ex. 20 Eqs. (274)–(275) & `figure4.pdf` | Assigns $K_1 = P\mathcal X$ (blue dashed circle) to **Lagrangian** and $K_2 = \tilde J^{-1} P J \mathcal X$ (red solid ellipse) to **McLachlan** | **Swapped labels.** Compare Eqs. (99)–(100) and Props. 4, 5, 7: true **Lagrangian** is $\tilde J^{-1} P_{\mathrm{orth}} J \mathcal X = K_2$ (ellipse, conserves $E$, violates $\langle\hat N\rangle$); true **McLachlan** is $P_{\mathrm{orth}}\mathcal X = K_1$ (unit circle, minimizes $\Vert (\partial_t + i\hat H)\vert \psi\rangle\Vert $, conserves $\langle\hat N\rangle$, violates $E$) | Exact match to Fock space & `gaussianx.geometry.project_flow` to $10^{-14}$; red ellipse in `figure4.pdf` (a) has $b/a = 0.876$ (constant $E$), blue circle has radius $1$ (constant $\langle\hat N\rangle$) |
| **2** | Ex. 9 Eq. (101) vs Ex. 20 Eq. (272) | Eq. (101) writes $\cos\phi, \sin\phi$; Eq. (272) writes $c_1 = \epsilon_1\cos^2\phi + \epsilon_2\sin^2\phi$, $c_3 = \frac{\epsilon_1-\epsilon_2}{2}\sin(2\phi)$ (angle $2\phi$) | Factor-of-2 convention mismatch ($\phi \leftrightarrow 2\phi$); `figure4.pdf` was plotted using **Eq. (272)** ($2\phi$ convention at $\phi = 0.3$) | Endpoints in `figure4.pdf` (a), (c) are visually consistent with the Eq. (272) values (`(-0.218, 1.158)` and `(-0.272, 0.856)`; no digitized coordinates are stored), which supports the $2\phi$ convention |
| **3** | Ex. 7 Eq. (60) vs Ex. 20 Eq. (268) | Ex. 7 defines $\hat b = \cosh r\,\hat a_1 + \sinh r\,\hat a_2^\dagger$ (giving $q_2 = -\tilde q\sinh r,\ p_2 = +\tilde p\sinh r$); Ex. 20 Eq. (268) uses $T_{21} = +\sinh r,\ T_{42} = -\sinh r$ | Sign flip $r \to -r$ between Ex. 7 and Ex. 20 (Ex. 20 corresponds to $\hat b = \cosh r\,\hat a_1 - \sinh r\,\hat a_2^\dagger$); `figure4.pdf` uses Eq. (268) | Under Ex. 7's sign, the ellipse in panel (a) would be vertically elongated ($b/a = 1.142 > 1$), whereas `figure4.pdf` plots the horizontally elongated ellipse $b/a = 0.876 < 1$ from Eq. (268) |
| **4** | Ex. 20 Eqs. (270)–(271) | Eq. (270) prints $\hat{\tilde p} = \hat p_1\cosh r - \hat p_2\sinh r$; Eq. (271) prints $P_{\mathrm{obs}} = \bigl(\begin{smallmatrix}\cosh r & -\sinh r & 0 & 0 \\ 0 & 0 & \cosh r & \sinh r\end{smallmatrix}\bigr)$ and calls it the orthogonal projector $\mathbb{P}_{(\Gamma, z)}^\alpha \vert V_b\rangle$ | Eq. (270) needs $+\hat p_2\sinh r$ for $[\hat{\tilde q}, \hat{\tilde p}] = i$ and $\langle\hat{\tilde p}\rangle = \tilde p$. Eq. (271) is the canonical readout / symplectic (Lagrangian) projector $P_{\mathrm{obs}} = \omega_{\mathrm{ind}}^{-1} T^T \Omega$ ($P_{\mathrm{obs}} K T = K_2$), whereas the $g$-orthogonal (McLachlan) projector is $P_{\mathrm{orth}} = (T^T T)^{-1} T^T = \mathrm{sech}(2r) T^T$ ($P_{\mathrm{orth}} K T = K_1$) | Direct matrix products: $P_{\mathrm{orth}} J T = \tilde J$ (Eq. 276) and $P_{\mathrm{orth}} K T = K_1$, whereas $P_{\mathrm{obs}} K T = K_2$ and $P_{\mathrm{obs}} J T = \bigl(\begin{smallmatrix}0 & -1 \\ 1 & 0\end{smallmatrix}\bigr) \neq \tilde J$ |
| **5** | Ex. 20 Eq. (277) | Prints $a_2^\pm = \pm\frac{1}{2}[(\epsilon_1+\epsilon_2)\cosh 2r + (\epsilon_1-\epsilon_2)(\cos 2\phi \mp \sin 2\phi\,\sinh 2\phi)]$ | Last factor must be $\sinh(2r)$ (printed as $\sinh(2\phi)$) | At $r = 0, \phi = 0.3$ (panel c), true $a_2^+ = -a_2^- = 1.087332$ (circle, as plotted in `figure4.pdf`), whereas $\sinh(2\phi)$ would falsely give an ellipse at $r = 0$ |
| **6** | Ex. 20 prose & indices (pp. 35) | Writes $z^a \equiv (q_1, p_1, q_2, p_2)$ (interleaved), repeats $c_1$ where $c_2$ is intended, prints $(K_2)^\alpha{}_\gamma \tilde z^\beta$ and $(\hat{\tilde q}, \hat{\tilde q})$ | Blocked order $(q_1, q_2, p_1, p_2)$ is used in Eqs. (267)–(272); second coefficient is $c_2$; contracted index is $\gamma$; pair is $(\hat{\tilde q}, \hat{\tilde p})$ | Verified directly against `Variational-geometry-closed.tex` lines 2558–2631 |

---

## 3. 4D partially Kähler 3-way divergence & Sec. IV.B–C (`kahlerized_and_modes.py`)

### Part A: 4D partially Kähler 3-mode manifold (`lagrangian` vs `mclachlan` vs `kahlerized`)

In 2D (Fig. 4), $\mathrm{sech}(2r) < 1$ leaves no $c = 1$ subspace, so Kählerized evolution freezes completely. To exhibit all three variational principles diverging nontrivially, `kahlerized_and_modes.py` embeds 4 real parameters $\tilde z = (\tilde q_K, \tilde p_K, \tilde q_{NK}, \tilde p_{NK})$ into 3 bosonic modes.

Mode 1 spans a Kähler plane ($c = 1$), while modes 2–3 span the Example 20 non-Kähler plane with $r = 0.45$ ($c = \mathrm{sech}(0.9) = 0.69779464$, Kähler defect $\tanh^2(0.9) = 0.513082638852$), coupled by $h_0 = \bigl(\begin{smallmatrix} 1.0 & 0.45 & 0.15 \\ 0.45 & 1.5 & -0.40 \\ 0.15 & -0.40 & 2.2 \end{smallmatrix}\bigr)$ from $\tilde z(0) = (0.7, 0, 0.9, 0)$ over $t \in [0, 6.0]$:

- **Intrinsic $\mathrm{GL}(4)$ coordinate invariance:** Under a dense invertible coordinate mixing $A \in \mathrm{GL}(4)$ entangling the Kähler and non-Kähler coordinates, `project_flow` reproduces $A^{-1} v$ to $2.22\times 10^{-16}$ (`lagrangian`), $1.78\times 10^{-15}$ (`mclachlan`), and $2.22\times 10^{-15}$ (`kahlerized`), confirming that `gaussianx.geometry` detects the $c = 1$ subplane purely from $(g, \omega)$.
- **Three-way divergence:** Pairwise maximum Euclidean trajectory separations over $t \in [0, 6.0]$ are $2.235$ (Lag–McL), $2.244$ (Lag–Kah), and $2.208$ (McL–Kah).
- **Conservation & freezing:** $E_0 = 1.367361128119$ is conserved to $7.23\times 10^{-13}$ (Lagrangian) and $1.78\times 10^{-15}$ (Kählerized), while McLachlan drifts over $[1.245597, 1.503056]$. Particle number $N_0 = 0.825399986107$ is conserved to $1.69\times 10^{-14}$ by McLachlan while Lagrangian oscillates over $[0.720338, 1.003561]$. Kählerized holds the $c < 1$ coordinates frozen (drift $0.00$) while executing a displaced oscillation in the $c = 1$ Kähler plane.

### Part B: Excitation spectra & linear response (`2004.01015` Sec. IV.B–C)

We benchmark the $\mathbb{Z}_2$-symmetric Holstein dimer $\hat H = -t(c_0^\dagger c_1 + c_1^\dagger c_0) + \omega_b b^\dagger b + g x (n_0 - n_1)$ ($t = 0.6$, $\omega_b = 1.0$, exact mean-field self-trapping critical point $g_c = \sqrt{\omega_b t / 2} = \sqrt{0.3} = 0.547722557505$) on pure `ProductGaussian`. Across 26 couplings in $g \in [0, 1.3]$ (`modes_comparison.csv`), Kähler defect stays $\le 6.7\times 10^{-16}$, stationarity $\le 7.8\times 10^{-16}$, leakage $\le 1.8\times 10^{-15}$, Fock cutoff $40$ vs. $60$ error $\le 8.0\times 10^{-15}$, and every point satisfies the Courant–Fischer–Weyl Ritz bound $E_{\mathrm{var}} + \omega_k^{\mathrm{proj}} \ge E_k^{\mathrm{exact}}$:

| $g/\omega_b$ | $\langle x \rangle$ | TDVP $\omega_1$ (`modes`) | Ritz $\mu_1$ (`projected_modes`) | QP $\omega_{\mathrm{qp},1}$ | Exact gap 1 | TDVP $\omega_2$ | Ritz $\mu_2$ | QP $\omega_{\mathrm{qp},2}$ |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| $0.00$ | $0.0000$ | $1.0000$ | $1.0000$ | $1.0000$ | $1.0000$ | $1.2000$ | $1.2000$ | $1.2000$ |
| $0.30$ | $0.0000$ | $0.7259$ | $0.7838$ | $1.0000$ | $0.7731$ | $1.3832$ | $1.4162$ | $1.2000$ |
| $0.45$ | $0.0000$ | $0.4581$ | $0.6390$ | $1.0000$ | $0.6265$ | $1.4934$ | $1.5610$ | $1.2000$ |
| $0.54$ | $0.0000$ | $0.1290$ | $0.5508$ | $1.0000$ | $0.5398$ | $1.5567$ | $1.6492$ | $1.2000$ |
| $0.60$ | $-0.6633$ | $0.4714$ | $0.6737$ | $1.0000$ | $0.4833$ | $1.6886$ | $1.7663$ | $1.4400$ |
| $1.00$ | $-1.9079$ | $0.9511$ | $0.9703$ | $1.0000$ | $0.1662$ | $2.0000$ | $2.0000$ | $2.0000$ |

As $g \to g_c$, the linearized TDVP collective mode softens continuously ($\omega_1 \to 0$) due to the double-tangent RPA second fundamental form $\mathbf{F} = \partial\mathbb{P}\cdot\hat H|\psi_0\rangle$, whereas the projected Ritz eigenvalue remains gapped ($\mu_1 = 0.5459$ at $g = 0.545$) and frozen quasiparticles stay pinned at $\omega_b = 1.0$.

At $g = 0.45$ ($\eta = 0.08$), retarded linear response $\chi_{xx}(\omega + i\eta)$ peaks at the TDVP collective poles ($\omega_1^{\mathrm{TDVP}} = 0.458096$ with weight $W_1 = 1.329188$, $\omega_2^{\mathrm{TDVP}} = 1.493368$ with weight $W_2 = 0.261895$, $W_3 = 0$) and satisfies the exact quantum $f$-sum rule $\sum_n \omega_n W_n = \omega_b = 1.00000000000000$:

| Linear-response cross-check at $g = 0.45, \eta = 0.08$ | Max error on $\omega \in [0, 2.2]$ |
|---|---:|
| `lin.susceptibility` vs Prop. 11 spectral sum (`lin.modes` + `lin.response_weights`) | $3.90\times 10^{-14}$ |
| `lin.susceptibility` vs general `response.flow_susceptibility` | $3.03\times 10^{-14}$ |
| `lin.susceptibility` vs real-time weak kick (`driver.RealTime`, $\epsilon = 10^{-6}, T = 160$) | $6.46\times 10^{-5}$ abs ($3.87\times 10^{-6}$ rel) |

---

## 4. How `gaussianx.geometry` resolves all principles uniformly

Given only the real-coordinate tangent geometry $(g, \omega)$ with $2\langle V_\mu|V_\nu\rangle = g_{\mu\nu} + i\omega_{\mu\nu}$ (`TangentGeometry`), `project_flow` unifies all four principles of `2004.01015` with degeneracy-safe AD (`safe_svd`, Golub–Pereyra `masked_symplectic_solve`, `masked_symmetric_solve`) and optional constraints:

| Principle (`principle=...`) | Governing equation | Tier required | Key invariants |
|:--|:--|:--|:--|
| `"lagrangian"` | $\omega \dot x = -\partial E$ (whitened $\Omega = W \tilde\omega^+ W^T$, $g$-orthogonal to $\ker\omega$) | Tier 1 ($g, \omega, \partial E$) | Conserves $E$; energy minima are fixed points; constraints restrict $(g, \omega, \partial E)$ to $\mathrm{im}\,\tilde P$ preserving both $E$ and $A_I$ |
| `"mclachlan"` | $g \dot x = f_{\mathrm{Im}} = 2\mathrm{Im}\,\langle V_\mu \vert \hat H \vert \psi\rangle$ | Tier 2 (raises `TypeError` if `f_im` omitted) | Globally minimizes instantaneous $\Vert (\partial_t + i\hat H)\vert \psi\rangle\Vert $; conserves $A$ whenever $[\hat H, \hat A]=0$ and $\mathbb{Q}_\psi \hat A\vert \psi\rangle \in \mathcal{T}_\psi\mathcal{M}$; `conserve_projector` enforces extra invariants $A_I$ at minimum $g$-metric deviation |
| `"kahlerized"` | $\overline{\overline\omega} \dot x = -\partial E$ restricted to singular values $c_k = 1$ of $g^{-1/2}\omega g^{-1/2}$ | Tier 1 ($g, \omega, \partial E$) | Intrinsic $\mathrm{GL}(n)$-invariant restriction to $\overline{\overline{\mathcal{T}_\psi\mathcal{M}}}$ where Lagrangian & McLachlan coincide; conserves $E$ |
| `"imaginary_time"` | $g \dot x = -\partial E$ | Tier 1 ($g, \partial E$) | Monotone natural-gradient energy descent; `conserve_projector` enforces constraints $A_I$ |
| Global phase (`track_phase=True`) | $\dot\varphi = -A(x)\cdot\dot x - \langle -i U^\dagger\dot U\rangle - E$ (`PhasedState`, `berry_phase_rhs`) | Berry connection $A_\mu = \mathrm{Im}\,\langle\psi\vert \partial_\mu\psi\rangle$ | Gauge-covariant global phase separated from projective variational parameters |
