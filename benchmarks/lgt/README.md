# 1+1D U(1) Schwinger & SU(2) Lattice Gauge Theories

[Sala, Shi, Kühn, Bañuls, Demler & Cirac, *Variational study of U(1) and SU(2) lattice gauge theories with Gaussian states in 1+1 dimensions* (`arXiv:1805.05190`)](https://arxiv.org/abs/1805.05190) · [Sala, Shi, Kühn, Bañuls, Demler & Cirac, *Gaussian states for the variational study of (1+1)-dimensional lattice gauge models* (`arXiv:1811.04899`)](https://arxiv.org/abs/1811.04899)

[U(1) script](reproduce_u1.py) · [SU(2) static script](reproduce_su2_static.py) · [SU(2) dynamics script](reproduce_su2_dynamics.py) · [Hamiltonians (`Schwinger1D`, `SU2Gauge1D`)](../../src/gaussianx/operator/schwinger.py) · [Gauss-law kernels](../../src/gaussianx/transformations/gauge_1d.py) · [LGT solvers & seeds](../../src/gaussianx/models/lgt.py) · [ED unit tests](../../test/variational/test_lgt.py)

From the repository root with `.[benchmarks]` installed:

~~~sh
# 1. Verify exact ED benchmarks (SU(2) vacuum + all 4 H_2 sectors, i^N signs, singular seeds, U(1) string seed)
.venv/bin/pytest test/variational/test_lgt.py test/variational/test_extensions.py -v

# 2. Reproduce U(1) Schwinger Fig. 1 (a–c) and Figs. 2–3 (~14 min total; --figs23-only ~6 min)
JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/lgt/reproduce_u1.py

# 3. Reproduce SU(2) Table I (3.5 s) and Figs. 4–5 (~8.3 min total)
JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/lgt/reproduce_su2_static.py

# 4. Reproduce SU(2) Fig. 6 real-time dynamics at full N = 100 (~11.5 min total)
JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/lgt/reproduce_su2_dynamics.py

# 5. Re-render any PDF from saved CSVs (~1–2 s each)
JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/lgt/reproduce_u1.py --plot-only
JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/lgt/reproduce_su2_static.py --plot-only
JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/lgt/reproduce_su2_dynamics.py --plot-only
MPLBACKEND=Agg .venv/bin/python -B benchmarks/lgt/reproduce_1811.py
~~~

Tested with JAX (CPU, scoped `with jax.enable_x64():`), NumPy, and Matplotlib using `gaussianx.plotting.style()` and `gaussianx.plotting.savepdf()`.

## Outputs

| Artifact | CSV Data | Paper target & scope |
|---|---|---|
| [table1_su2_vacuum.csv](table1_su2_vacuum.csv) | [table1_su2_vacuum.csv](table1_su2_vacuum.csv) | Table I: SU(2) interacting vacuum energies $E_{\mathrm{vac}}/\varepsilon$ at $N=40, \varepsilon=1$ across all 6 $(m, g)$ pairs vs published Gaussian & MPS ($\chi=200$) |
| [fig1_u1_potential.pdf](fig1_u1_potential.pdf) | [fig1_u1_potential.csv](fig1_u1_potential.csv) | Fig. 1: (a) Massless Schwinger $m/g=0, Q/g=1$ at $x=100$ ($N=320$) and $x=400$ ($N=640$) vs continuum $\Delta = \frac{\sqrt{\pi}}{2} e^{-Lg/\sqrt{\pi}}$; (b) Massive $Q/g=1, x=100$ for $m/g \in \{0.125, 0.25, 0.5, 0.75, 1, 2\}$; (c) Partial string breaking $m/g=1, x=100$ for $Q/g \in \{1.75, 2.5, 3.25\}$ |
| [fig2_3_u1_dynamics.pdf](fig2_3_u1_dynamics.pdf) | [fig2_3_u1_dynamics.csv](fig2_3_u1_dynamics.csv) | Figs. 2 & 3: $N=100, \varepsilon=1, L/a=19, Q/g=1, t\in[0,30]$ across $(m,g)=(0,0), (0.1,1), (3,3.5)$ for static string on interacting vacuum (Row 1), free string on interacting vacuum (Row 2), and free string global quench on bare vacuum (Row 3) |
| [fig4_su2_static.pdf](fig4_su2_static.pdf) | [fig4_su2_static.csv](fig4_su2_static.csv), [fig4_su2_flux.csv](fig4_su2_flux.csv) | Fig. 4 (all 12 panels): $N=40, \varepsilon=1, n_1=8$ for $(m,g)=(1,1), (0.5,1), (0.75,1.5)$ — $V_Q(L)/\varepsilon$ (with both $(s_1, s_2)=(-1,-1)$ and $(+1,-1)$ parity sectors in col 1), string & broken-string $\langle \mathbf{L}_n^2\rangle$, and $C_2(L)$ |
| [fig5_su2_correlations.pdf](fig5_su2_correlations.pdf) | [fig5_su2_correlations.csv](fig5_su2_correlations.csv) | Fig. 5: $N=40, m=1, g=1, n_1=8$ static-dynamical correlations $C_{\mathrm{dyn}}^\alpha(n_1, n)$ ($\alpha\in\{x,y,z\}$) at $L/a=5$ (string) and $L/a=23$ (broken string) |
| [fig6_su2_dynamics.pdf](fig6_su2_dynamics.pdf) | [fig6_su2_dynamics.csv](fig6_su2_dynamics.csv), [fig6_su2_flux.csv](fig6_su2_flux.csv) | Fig. 6: Full $N=100, \varepsilon=1, t\in[0,30]$ real-time SU(2) static string breaking $\langle \mathbf{L}_n^2\rangle(t)$ and $C_2(t)$ for $(m,g,L/a)=(0.5,1,25), (0.75,1.5,25), (0.75,1.5,15)$ |
| [fig1_1811_u1.pdf](fig1_1811_u1.pdf), [fig2_1811_su2.pdf](fig2_1811_su2.pdf) | Existing U(1) & SU(2) CSVs | Companion proceedings `arXiv:1811.04899` Figs. 1(a–d) and 2(a, c, d) in strict 1-to-1 panel layouts |

## Table I — Exact SU(2) Interacting Vacuum Comparison ($N=40, \varepsilon=1$)

| $m$ | $g$ | gaussianx Gaussian | Paper Table I Gaussian | Diff vs Paper Gauss | Paper MPS ($\chi=200$) | $\Delta$ vs MPS (%) | Paper $\Delta$ (%) | Steps |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.00 | 1.0 | `-64.255949` | `-64.2559` | `-0.000049` | `-64.2760` | `0.031` | `0.03` | 37 |
| 0.50 | 1.0 | `-51.957836` | `-51.9578` | `-0.000036` | `-52.0270` | `0.133` | `0.13` | 34 |
| 0.75 | 1.5 | `-54.664210` | `-54.6641` | `-0.000110` | `-54.7920` | `0.233` | `0.23` | 43 |
| 0.50 | 1.5 | `-48.245766` | `-48.2457` | `-0.000066` | `-48.4827` | `0.489` | `0.49` | 71 |
| 0.50 | 2.0 | `-43.993050` | `-43.9929` | `-0.000150` | `-44.4673` | `1.067` | `1.07` | 62 |
| 0.50 | 3.0 | `-36.113956` | `-36.1139` | `-0.000056` | `-36.8746` | `2.063` | `2.06` | 89 |

The six [saved total energies](table1_su2_vacuum.csv) are 0.000036 to 0.000150 below the published Gaussian values. Two agree when rounded to four decimal places. Five residuals exceed the [requested tolerance](reproduce_su2_static.py#L76) of $10^{-10}$. The largest residual is $1.81\times10^{-6}$. A residual measures stationarity and does not bound the energy difference. Testing general paired initial states gives $|F| < 10^{-9}$ in every row.

## Quantitative Verification Across Figs. 1–6

| Figure & quantity | Published target (`1805.05190`) | gaussianx reproduction | Notes |
|---|---|---|---|
| Fig. 1(a) massless dip & plateau ($x=100$) | Dip near $Lg \approx 5.1$; plateau $\Delta \approx 0.044$ | $N=320$: dip at $Lg=5.10$ ($\Delta=3.14\times 10^{-5}$); plateau $\Delta=0.0442$ ($Lg\ge 10$) | Generous OBC margin ($\ge 4.8\xi$) eliminates edge bending |
| Fig. 1(a) massless dip & plateau ($x=400$) | Dip near $Lg \approx 6.5$; plateau $\Delta \approx 0.022$ | $N=640$: dip at $Lg=6.35$ ($\Delta=5.78\times 10^{-5}$); plateau $\Delta=0.0196$ ($Lg\ge 10$) | Converged toward continuum $V_Q(\infty)/g = \sqrt{\pi}/2$ |
| Fig. 1(b) massive plateaus ($Q/g=1, x=100$) | Plateaus $\approx 1.16, 1.40, 1.85, 2.32, 2.79, 4.70$ | $1.1649, 1.3968, 1.8450, 2.3181, 2.7902, 4.7014$ | Multi-seed screened-meson search removes transition hysteresis |
| Fig. 1(c) partial breaking ($m/g=1, x=100$) | $V(10.3)/g \approx 5.9, 8.8, 13.4$ with $1, 2, 3$ kinks | $5.9039, 8.8365, 13.3970$ with exact $1, 2, 3$ screening kinks | Residual slopes match $\frac{1}{2}(Q_{\mathrm{rem}}/g)^2$ |
| Fig. 2 & 3 U(1) dynamics ($N=100, L/a=19$) | Fig. 3(d): $\max_{n,t}|\langle L_n\rangle| = 1.35$ at $t\approx 1$ | $\max|\langle L_n\rangle| = 1.34929$ at $t=1.00$; $\max|\Delta E| \le 3.3\times 10^{-4}$ across all 9 runs | Exact Gaussian rank-1 update for $\phi_{n_1}^\dagger \phi_{n_2}|\text{GS}\rangle$ |
| Fig. 4(a,d,g,j) SU(2) $m=1, g=1$ ($N=40$) | Plateau $V_Q \approx 2.76$, sharp break at $L_c/a=8$, parity flip $s_1=-1\to+1$ on even $L\ge 8$ | $V_{\mathrm{plat}}=2.76085$, sharp break at $L/a=8$, $C_2(1)=-0.7466 \to C_2(8)=-0.00022$, exact even/odd parity alternation | Flux peaks match Fig. 4(d,g) (`0.80` string, `0.202` broken) |
| Fig. 4(b,e,h,k) SU(2) $m=0.5, g=1$ ($N=40$) | Plateau $V_Q \approx 1.86$, smooth crossover $L/a=4\text{--}7$ | $V_{\mathrm{plat}}=1.86299$, smooth $C_2$: $-0.4446$ ($L=5$), $-0.3422$ ($L=6$), $-0.0228$ ($L=7$) | Double-horn flux `0.625/0.555` in (e) & `0.290` in (h) |
| Fig. 4(c,f,i,l) SU(2) $m=0.75, g=1.5$ ($N=40$) | Plateau $V_Q \approx 2.46$, break at $L_c/a=4$ | $V_{\mathrm{plat}}=2.45937$, break at $L/a=4$, $C_2(3)=-0.4407 \to C_2(4)=-0.0091$ | Flux peak `0.585` in (f) & `0.164/0.080` in (i) |
| Fig. 5(a,b) $C_{\mathrm{dyn}}^\alpha(n_1,n)$ ($m=1,g=1$) | Isotropy across $x,y,z$; $L=5$ peak $\approx -8.3\times 10^{-3}$; $L=23$ peak $\approx -0.172$, $\sum_{n,\alpha} C_{\mathrm{dyn}}^\alpha \approx -3/4$ | $L=5$: peak $-0.008257$ at $n=8$, $+0.005205$ at $n=13$; $L=23$: peak $-0.172108$, $\sum_{n,\alpha} C_{\mathrm{dyn}}^\alpha = -0.750000$, isotropy $\max|\Delta| \le 9.1\times 10^{-5}$ | Exact screening singlet sum to 6 decimal places |
| Fig. 6(a–f) SU(2) real-time ($N=100, t\in[0,30]$) | Breaking times $t_{\mathrm{SB}} \approx 5, 9, 3$; revival dip in (d) at $t\approx 11$ to $C_2\approx -0.14$ | $t_{\mathrm{SB}}(C_2>-0.1) = 5.30, 9.30, 2.90$; revival dip in (d) at $t=11.0$ to $C_2=-0.130$; exact top-bottom flux symmetry | Full $N=100$ via `neutral_sym` PSD kernel & LU+SVD fast path |

## Conventions, Algorithm Details, and Documented Paper Discrepancies

### 1. Hamiltonians, kernels, and exact parity decoupling

- **Staggered mass and bare vacuum:** Using 0-based site index $j = 0, \dots, N-1$ corresponding to 1-based $n = j + 1$, the mass term is $+m \sum_{j=0}^{N-1} (-1)^{j+1} \bm{\phi}_j^\dagger \bm{\phi}_j$. Odd 1-based sites ($j = 0, 2, 4, \dots$) are occupied in the bare strong-coupling vacuum: $|1; 0; 1; 0; \dots\rangle$ for U(1) (`lgt.u1_bare_vacuum`) and $|1,1; 0,0; 1,1; \dots\rangle$ for SU(2) (`lgt.su2_bare_vacuum`).
- **PSD electric kernels (never bare indefinite $-|i-j|/2$ on unrestricted Gaussians):**
  - `kernel="obc"`: exact left-anchored OBC Gauss-law kernel $K_{\mathrm{OBC}}[i, j] = N - 1 - \max(i, j) \succeq 0$.
  - `kernel="neutral_sym"`: reflection-symmetric PSD kernel $K_{\mathrm{sym}}[i, j] = \frac{N-1}{2} - \frac{|i-j|}{2} = \frac{1}{2}(K_{\mathrm{OBC,L}} + K_{\mathrm{OBC,R}}) \succeq 0$ (`1805.05190` Eq. (669)–(670)), equivalent to $K_{\mathrm{OBC}}$ on exact global color singlets and preserving exact spatial reflection symmetry for variational states with small total-charge fluctuations (critical for symmetric real-time flux profiles in Fig. 6).
- **Exact static self-energies and $i^{\mathcal{N}} P_y$ operator:**
  - `SU2Gauge1D` retains the exact diagonal static self-energy $\frac{3 g^2}{8}(K_{n_1,n_1} + K_{n_2,n_2})$ (`su2_static_self_energy`), which vanishes only if one improperly substitutes $V_{nm} = -|n-m|/2$ ($V_{nn}=0$).
  - In $H_2(s_1, s_2)$, $P_x P_z = i^{\mathcal{N}} P_y$ involves the **operator** $i^{\mathcal{N}} = \exp(i\frac{\pi}{2}\mathcal{N})$. `SU2Gauge1D` evaluates $\langle i^{\mathcal{N}} P_y\rangle$ exactly as an operator for **both** general paired/thermal states (via $\mathrm{Pf}((J_{\mathrm{pair}} + i\Gamma_m)/\sqrt{2})$, overflow-free for any $N$) and number-conserving states (via $\det(I - C^T + C^T W_{iy})$ with $W_{iy} = \begin{pmatrix} 0 & -I \\ I & 0 \end{pmatrix}$). Verified to $< 10^{-12}$ against dense $2^{2N}$ ED (`su2_two_charge_dense_check`) at $N=2, 3$ across all 4 $(s_1, s_2)$ sectors and for the exact sign flip between $N=2$ ($i^2=-1$) and $N=4$ ($i^4=+1$).
- **Fast division-free LU+SVD hybrid & Cayley-geodesic solvers:**
  - `SU2Gauge1D(..., normal_only=True)` reduces $P_z$ and $P_x$ (and all $2N$ site-diagonal 2-point insertions $\langle P_c Q_m^a\rangle$) to exact $N \times N$ determinants/adjugates (`_normal_parity_block_diag`), using pure-JAX `lax.linalg.lu` when $\min |U_{ii}| > 10^{-7}$ and smoothly falling back to division-free SVD (`_svd_det_adj_primal`, exact through corank 2) at singular broken-string states $\langle P_c\rangle = 0$. This achieves **~2.9 ms** per full $N=100$ gradient (~150× faster than $4N\times 4N$ Pfaffians).
  - `solve_u1_ground` and `solve_su2_ground` use pure-manifold Riemannian Barzilai–Borwein descent with exact unitary Cayley retraction $U = (I - \frac{\alpha}{2} K)^{-1}(I + \frac{\alpha}{2} K)$, eliminating the normal-direction purity instability that explicit Euler/RK4 imaginary-time flows suffer near singular $\langle P_c\rangle = 0$ surfaces.
- **Exact free-string Gaussian update (`u1_string_seed`):** For any pure normal Gaussian state with occupied projector $P = C^T$, the normalized free-string state $\phi_{n_1}^\dagger \phi_{n_2}|\text{GS}\rangle / \|\cdot\|$ is **still an exact Slater determinant**, computed without approximation via two rank-1 projector updates $P \to P_1 \to P_2$.

### 2. Documented conventions & typos in `1805.05190` and `1811.04899`

1. **Fig. 1(c) lattice spacing $x$: caption (`x=400`) vs text & proceedings (`x=100`).** The caption of Fig. 1(c) in `1805.05190` states `x=400`, whereas the body text (§III.A) and the companion Lattice 2018 proceedings `1811.04899` Fig. 1(b) state `x=100` (`1/(a g_0)^2 = 100`). Our `x=100` curves match the plotted kink positions and endpoints (`5.90, 8.84, 13.40` at $Lg=10.3$) of Fig. 1(c).
2. **Staggered static-charge placement in Fig. 1:** Matching Buyens et al. (`1509.00246`) and `1805.05190` Fig. 1(a) (dip at $Lg=5.1$ and positive plateau $\Delta \approx 0.044$ at $x=100$) requires odd lattice separations $L/a$ with $+Q$ on an even 1-based site and $-Q$ on an odd 1-based site (symmetric anti-screening sublattice placement, identical to the free string $\phi_{40}^\dagger \phi_{59}$ in Figs. 2–3).
3. **Proceedings typos in `1811.04899`:** Line 69 prints $g = g_0^2 a$ instead of $g^2 = g_0^2 a$ (correctly given in `1805.05190` §II), and the caption of Fig. 1(c) prints $g = 0.1$ instead of $g = 1$ (correctly $m=0.1, g=1$ in `1805.05190` Fig. 3(b)).
4. **Static self-energies in `1805.05190` Eq. (24) / Eq. (17):** Writing $H_e = \sum_{a,n,m} \mathcal{Q}_n^a V_{n,m} \mathcal{Q}_m^a$ with $V_{n,m} = -|n-m|/2$ sets $V_{nn}=0$ and drops the PSD shift $\frac{N-1}{2}\bm{\mathcal{Q}}_{\mathrm{tot}}^2$, which is exact only in the exact global color-singlet subspace; on unrestricted variational Gaussian states one must retain a PSD kernel ($K_{\mathrm{OBC}}$ or $K_{\mathrm{sym}}$) together with the diagonal static self-energy $\frac{3g^2}{8}(K_{n_1 n_1}+K_{n_2 n_2})$.

## Local CPU Timings (Apple Silicon, `JAX_PLATFORMS=cpu`)

- **Unit tests (`test_lgt.py` + `test_extensions.py`):** 7 passed in **81.9 s**.
- **U(1) Schwinger (`reproduce_u1.py`):** Fig. 1(a) $x=100, N=320$ (**45.6 s**), $x=400, N=640$ (**116.1 s**); Fig. 1(b) 6 masses $N=220\text{--}300$ (**~305 s**); Fig. 1(c) 3 charges $N=200$ (**113.5 s**); Figs. 2–3 all 9 trajectories $N=100, t\in[0,30]$ (**356.1 s**, dominated by $30{,}000$ RK4 steps at $g=3.5, \Delta t=0.001$).
- **SU(2) Static (`reproduce_su2_static.py`):** Table I all 6 rows $N=40$ (**3.5 s**); Fig. 4 & Fig. 5 all 3 columns × 24 distances × parity sectors (**494.2 s**, total **497.7 s**).
- **SU(2) Dynamics (`reproduce_su2_dynamics.py`):** Full $N=100, t\in[0,30]$ across all 3 columns (`m=0.5, g=1, L=25`: **190.2 s** at $\Delta t=0.005$; `m=0.75, g=1.5, L=25`: **245.8 s** at $\Delta t=0.003125$; `L=15`: **252.4 s**; total **691.0 s**).
