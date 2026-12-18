# Parity-Decoupled Quantum Impurity Models — Kondo, SC-Kondo & Anderson

Parity-decoupled non-Gaussian variational benchmarks reproducing four quantum impurity papers using gaussianx's reusable [`kondo_parity`](../../src/gaussianx/models/kondo_parity.py) library and root-free [`SpinParityDecoupling` / `AndersonParity`](../../src/gaussianx/transformations/parity.py) kernels:

- **Ashida, Shi, Bañuls, Cirac & Demler**, *Solving quantum impurity problems in and out of equilibrium with variational approach* ([`arXiv:1801.05825`](https://arxiv.org/abs/1801.05825), PRL 121, 026805)
- **Ashida, Shi, Bañuls, Cirac & Demler**, *Variational principle for quantum impurity systems in and out of equilibrium: application to Kondo problems* ([`arXiv:1802.03861`](https://arxiv.org/abs/1802.03861), PRB 98, 024103)
- **Wei, Shi, Cirac & Demler**, *Kondo impurity in an attractive Fermi–Hubbard bath: Equilibrium and dynamics* ([`arXiv:2501.05562`](https://arxiv.org/abs/2501.05562))
- **Shi, Cirac & Demler**, *Ultrafast molecular dynamics in terahertz-STM experiments: Theoretical analysis using Anderson–Holstein model* ([`arXiv:1904.00932`](https://arxiv.org/abs/1904.00932), pure Anderson limit $g = 0$ and moving-polaron junction)

**Main results:**
- **Exact ED verification:** All Hamiltonians, observables, and gradients match dense Fock-space ED at $L = 2, 3$ to `< 1e-12`.
- **Kondo & Bethe Ansatz (`1801`/`1802`):** Kondo sum rule holds within $0.08\%$–$0.23\%$ of $-3/4$ ($\Sigma_\chi \in [-0.7494, -0.7483]$), quench energy drifts by at most $5.2\times 10^{-7}$, and zero-$T$ magnetization matches exact Bethe Ansatz Eq. (48) to three figures after restoring its missing exponent.
- **SC-Kondo, transport & Anderson–Holstein (`2501`/`1904`):** Full $41\times 41$ 2D SC-Kondo ($N=1681$) yields $J_c = 1.9314$ with sum-rule error $2.5\times 10^{-4}$; two-lead transport recovers the unitary Kondo plateau ($G = 1.998\,e^2/h$) and Andreev peak ($G_{\mathrm{diff}} = 2.586\,e^2/h$); Anderson spectral weight integrates to `0.9972`.

## Running the benchmarks

From the repository root with `.[test,benchmarks]` installed:

~~~sh
# 0. Exact dense Fock-space ED verification (< 1e-12) and gaussianx extension tests
.venv/bin/pytest -v test/variational/test_kondo_parity.py test/variational/test_extensions.py

# 1. Fig. 1 — Anisotropic Kondo QPT, Kondo cloud collapse, and Bethe Ansatz (~183 s)
JAX_PLATFORMS=cpu .venv/bin/python -u benchmarks/parity_impurity/bench_fig1_kondo_qpt.py

# 2. Fig. 2 — Real-time Kondo quench dynamics and FM->AFM crossover (~253 s)
JAX_PLATFORMS=cpu .venv/bin/python -u benchmarks/parity_impurity/bench_fig2_kondo_quench.py

# 3. Fig. 3 — Attractive-Hubbard SC-Kondo YSR transition, pi-shift & two-lead dual junction (~86 s)
JAX_PLATFORMS=cpu .venv/bin/python -u benchmarks/parity_impurity/bench_fig3_sc_kondo_ysr.py

# 4. Fig. 4 — Pure Anderson parity spin correlations and 3-peak Kondo spectral function (~19 s)
JAX_PLATFORMS=cpu .venv/bin/python -u benchmarks/parity_impurity/bench_fig4_anderson_parity.py

# arXiv:1801.05825 Figs. 1-4 at the published sizes (L = 400 chains, L = 200 leads): one cached
# run per parameter point, about 650 core-hours in single-thread processes on a cluster
python benchmarks/parity_impurity/reproduce_1801_05825.py --stage list
python benchmarks/parity_impurity/reproduce_1801_05825.py --stage run --points 0 1 2 3
python benchmarks/parity_impurity/reproduce_1801_05825.py --stage assemble   # runs -> data_1801/
python benchmarks/parity_impurity/reproduce_1801_05825.py --stage plot       # data_1801/ -> figures

# Re-render any figure from saved CSVs (~1 s each)
JAX_PLATFORMS=cpu .venv/bin/python benchmarks/parity_impurity/bench_fig1_kondo_qpt.py --plot-only
JAX_PLATFORMS=cpu .venv/bin/python benchmarks/parity_impurity/bench_fig2_kondo_quench.py --plot-only
JAX_PLATFORMS=cpu .venv/bin/python benchmarks/parity_impurity/bench_fig3_sc_kondo_ysr.py --plot-only
JAX_PLATFORMS=cpu .venv/bin/python benchmarks/parity_impurity/bench_fig4_anderson_parity.py --plot-only
~~~

Tested on an Apple Silicon CPU with JAX 0.12.1 (`jax.enable_x64()`), NumPy 2, and Matplotlib 3.11. All reusable physics, operators, seeds, and solvers reside in [`src/gaussianx/models/kondo_parity.py`](../../src/gaussianx/models/kondo_parity.py), [`src/gaussianx/transformations/parity.py`](../../src/gaussianx/transformations/parity.py), and [`src/gaussianx/gaussian/fermion_twist.py`](../../src/gaussianx/gaussian/fermion_twist.py) with no SciPy, Diffrax, or Fermix dependencies.

## Outputs

| Figure | Data CSV | Target paper figures & scope | Wall time |
|---|---|---|---|
| [fig1_kondo_qpt_and_bethe.pdf](fig1_kondo_qpt_and_bethe.pdf) | [fig1_kondo_qpt.csv](fig1_kondo_qpt.csv) | (a) `1802` Fig. 3 QPT scan ($L=200$, 401 unfolded sites, $j_\perp=0.5$, $j_\parallel\in[-1,1]$: $E_{\mathrm{var}}-E_f$ and $m=\langle s^z_{\mathrm{imp}}\rangle$ vs. Yosida); (b) `1801` Fig. 2 / `1802` Fig. 2 Kondo cloud collapse ($L=200$, $j\in[0.30,0.50]$, $\Sigma_\chi=-3/4$, $\xi_K\propto e^{1.07/j}$, $l^{-1}\to l^{-2}$); (c) `1802` Fig. 5 zero-$T$ $m(h_z/T_K)$ vs. exact Bethe Ansatz Eq. (48) ($j=0.35,0.45$) | 2290.5 s (CPU node) |
| [fig2_kondo_quench.pdf](fig2_kondo_quench.pdf) | [fig2_kondo_quench.csv](fig2_kondo_quench.csv) | Real-time quench from $\vert \uparrow\rangle\vert \mathrm{FS}\rangle$ ($L=151$, 152 folded sites): (a) `1802` Fig. 4 SU(2) $j=\pm 0.35$ and anisotropic $(0.1,0.4),(-0.4,0.1)$ ($t\in[0,20]$); (b) `1801` Fig. 1(b) regimes I $(-0.5,0.2)$, II $(0.5,0.2)$, III $(-1.85,2.0)$ ($t\in[0,30]$); (c) `1801` Fig. 1(c) spatiotemporal $\chi^z_l(t)$ showing FM$\to$AFM crossover | 1996.5 s (CPU node) |
| [fig3_sc_kondo_ysr.pdf](fig3_sc_kondo_ysr.pdf) | [fig3_sc_kondo_ysr.csv](fig3_sc_kondo_ysr.csv) | `2501` `SpinParityDecoupling(mode="global_sc")`: (a) Fig. 1(d) 1D YSR subgap energy $(E_s-E_d)/\Delta$ vs. $J$ ($N=151$, $U\in\{1.6,2.0,2.4,3.2\}$) & $J_c(U)$ inset; (b) Fig. 2(a) 1D pairing $\Delta_j$ & $\chi_j$ at $U=2.0$ ($N=151$, doublet $J=1.6$ vs. singlet $J=3.2$ global $\pi$-shift); (c) Fig. 5(b) two-lead dual $\pi$-junction (doublet $J=0.6$) vs. $0$-junction (singlet $J=1.2$) ($L_{\mathrm{lead}}=60$, $U=2.0$) | 458.6 s (CPU node) |
| [fig4_anderson_parity.pdf](fig4_anderson_parity.pdf) | [fig4_anderson_parity.csv](fig4_anderson_parity.csv) | `1904` `AndersonParity` ($g=0$, $\varepsilon_d=-0.5$, $N_{\mathrm{bath}}=61$ two-lead folded): (a–d) Fig. 3 SU(2)-symmetric $C_{x,y,z}(j)$ in Kondo $(U,\Gamma)=(1,0.16),(1,0.04)$ vs. double-occ $(0.25,0.04),(0.05,0.04)$; (e–f) Fig. 4 spectral function $\mathcal{A}(\omega)$ showing 3-peak Kondo resonance vs. single peak | 19.3 s |
| [fig5_2d_sc_kondo.pdf](fig5_2d_sc_kondo.pdf) | [fig5_2d_sc_kondo.csv](fig5_2d_sc_kondo.csv) | `2501` full $41\times 41$ 2D square attractive Hubbard SC-Kondo ($N=1681, 4N=6724$, $U=2.0$, $\Delta_{\mathrm{bulk}}=0.37615$): YSR doublet–singlet transition $J_c=1.9314$, local $\pi$-shift $\Delta_{(0,0)}: +0.3279 \to -0.0588$, exact sum rule $\max\vert \Sigma_\chi+3/4\vert=2.5\times 10^{-4}$, and 2D spatial pairing/spin maps | 6782.3 s (NVIDIA V100 GPU) |
| [fig6_two_lead_transport.pdf](fig6_two_lead_transport.pdf) | [fig6_two_lead_transport.csv](fig6_two_lead_transport.csv) | `1802` Figs. 7–10 + `2501` Figs. 4c/6a/9 + 2×2 Joint Experiment at full $L_{\mathrm{lead}}=100$ ($N=200$, $t_{\mathrm{win}}=[34, 84]$): normal Kondo unitary plateau ($G=1.998\,e^2/h$) + reflection at $t_{\mathrm{ref}}\approx 100$, SC Andreev subgap peak ($G_{\mathrm{diff}}=2.586\,e^2/h$), and AC/DC Josephson ($\omega_I=1.179\approx 2V=1.20$) | ~1.5 h wall (3 GPUs) |
| [fig7_anderson_holstein.pdf](fig7_anderson_holstein.pdf) | [fig7_anderson_holstein.csv](fig7_anderson_holstein.csv) | `1904` moving-polaron Anderson–Holstein molecular junction (`models.anderson_holstein`): full $L_{\mathrm{lead}}=80$ equilibrium polaron transition ($n_d: 1.91\to 0.01$), exact Fock ED validation (strict variational bound, $10^3\times$ smaller error than pure Gaussian), THz voltage-cycle Franck–Condon suppression, and moving vs. static ($+47.7\%$) vs. pure Gaussian ($16\times$ phonon underestimate) | 822.7 s (CPU node) |

## Conventions, algorithmic design, and literature audit notes

1. **Mode ordering & Nambu conventions:**
   - `SpinParityDecoupling` orders modes as `(dn_0..dn_{L-1}, up_0..up_{L-1})` (whereas `1801`/`1802`/`2501` write `(up, down)`), with Nambu spinor $C = (c, c^\dagger)^T$ and covariance $\Gamma_f = \langle C C^\dagger \rangle$ ($\rho_{ab} = \langle c_a^\dagger c_b\rangle = \Gamma_f[n+a, n+b]$, $\Delta_j = U\langle c_{j\downarrow} c_{j\uparrow}\rangle = U\Gamma_f[j, n+L+j]$).
   - `AndersonParityHamiltonian` orders modes as `(f, dn_0..dn_{L-1}, up_0..up_{L-1})`.
   - Every Hamiltonian, observable, and gradient is checked against dense Fock-space ED at $L = 2, 3$ to `< 1e-12` in [`test_kondo_parity.py`](../../test/variational/test_kondo_parity.py).
2. **Magnetization conventions across papers:**
   - `1801` Fig. 1(b) and `1802` Fig. 4 plot $\langle\sigma_{\mathrm{imp}}^z(t)\rangle \in [-1, 1]$ (`ParityKondoHamiltonian.impurity_mz`), matched in [fig2_kondo_quench.pdf](fig2_kondo_quench.pdf).
   - `1802` Fig. 3(b) and Fig. 5 plot $m = \langle s_{\mathrm{imp}}^z\rangle = \langle\sigma_{\mathrm{imp}}^z\rangle/2 \in [0, 0.5]$ (`ParityKondoHamiltonian.impurity_sz`), matched in [fig1_kondo_qpt_and_bethe.pdf](fig1_kondo_qpt_and_bethe.pdf).
3. **Exact algebraic & Riemannian speedups:**
   - `fermion_parity_2pt` reduces `mode="spin_up"` and `AndersonParity` 2-point parity tables from $4L\times 4L$ complex skew Pfaffians to $2L\times 2L$ real skew matrices.
   - `fermion_twisted_2pt_pair` uses $B(-\alpha) = -D B(\alpha)^* D$ ($D=\mathrm{diag}(-I_n, I_n)$) to compute both $\pm\frac{\pi}{2}(N_\uparrow-N_\downarrow)$ twists of `mode="global_sc"` in one pass.
   - When the skew matrix is block-off-diagonal (all real ground states $\Gamma_f \in \mathbb{R}^{2n\times 2n}$), `_fast_pf_and_adjugate` uses a division-free $O(m^3)$ SVD congruence (smooth through corank 2 and exact at singular $\langle P\rangle = 0$), giving a $50\times$–$500\times$ speedup over $4L\times 4L$ pivoted elimination.
   - `solve_parity_ground(..., method="cayley_bb")` runs non-monotone Barzilai–Borwein imaginary-time descent along connected Bogoliubov Cayley geodesics with PH-symmetrized Newton–Schulz purification, preserving $\Gamma_f^2 = \Gamma_f$ and fermion parity $(-1)^{\hat N}$ to float64 precision while converging $20\times$–$50\times$ faster than fixed-step RK4.
4. **Verified literature discrepancies & nuances:**
   - **`1802.03861` Eq. (48) Bethe Ansatz missing exponent:** The TeX of `1802` Eq. (48) omits the exponent $t$ on $\big[\frac{8}{\pi e}(T_K/h_z)^2\big]^t$ in the high-field integral branch. Restoring the exact Andrei–Lowenstein (1981) exponent `^t` with $t=u^4$ desingularization on $[0,1]$ and Euler acceleration on alternating unit panels gives 14-digit continuity across $x_c = \sqrt{8/(\pi e)}$ and reproduces `1802` Fig. 5 to three figures.
   - **`2501.05562` Fig. 1(d) strong-$U$ ($U = 3.2$) soliton vs. reflection-even singlet branch:**
     - At half filling $\mu = -U/2$ ($h_{jj} = +U/2$), even bath fermion parity maps to the doublet ($\langle S^2\rangle = 3/4$) and odd parity maps to the singlet ($\langle S^2\rangle = 0$).
     - At $U = 3.2$ ($\Delta \approx 1.054$, $\xi_{\mathrm{SC}} \sim 1.5$), starting the odd-parity sector in the reflection-even $0$-phase state ($\Delta_{j\ne 0} > 0, \Delta_0 < 0$) reproduces published `2501` Fig. 1(d) to three figures: $(E_s - E_d)/\Delta = +0.834$ at $J = 0.4$ and $J_c = 2.726$ (published $2.73$).
     - However, the global $\pi$-kink soliton singlet ($\Delta_{j<0} > 0, \Delta_0 = 0, \Delta_{j>0} < 0$, approaching the TLLM energy $\frac{2}{\pi}\Delta \approx 0.637\Delta$ at small $J$) has **lower variational energy** by $0.07$–$0.16\,\Delta$ across all $J$, shifting the true variational transition to $J_c(3.2) = 2.551$. For $U \in \{1.6, 2.0, 2.4\}$, both branches coincide with the $\pi$-kink ground state ($J_c = 1.701, 1.911, 2.129$ at $N = 61$).
   - **`1904.00932` Anderson finite-size singlet sector & branch continuation:**
     - On an odd-length bath $N_{\mathrm{bath}}$ (even total particle number $N_{\mathrm{bath}} + 1$), the spin-singlet parity sector is $\gamma = (-1)^{(N_{\mathrm{bath}}-1)/2}$ ($+1$ for $N_{\mathrm{bath}}=61$).
     - Because the finite-size level spacing at $N_{\mathrm{bath}}=61$ exceeds $T_K$ at $(U, \Gamma) = (1, 0.04)$, a cold start can relax into a magnetic minimum ($m_z \approx 0.78$); adiabatic continuation from $\Gamma = 0.16 \to 0.08 \to 0.04$ stays on the $m_z = 0$ Kondo singlet branch, recovering `1904` Fig. 3(b) and the symmetric 3-peak Kondo spectral function of Fig. 4(a). Using $P_z(1 - f^\dagger f) = \frac{1}{2}(P_z + P_{zf})$ evaluates $C_y, C_z$ division-free in two real parity calls.

## Quantitative verification against published anchors

| Benchmark / Observable | Published anchor | gaussianx result | Notes |
|---|---|---|---|
| `1802` Fig. 3(a) $E_{\mathrm{var}}-E_f$ at $j_\parallel = -1, -0.4, 0, +1$ ($j_\perp=0.5$) | $\approx -0.55,\,-0.22,\,-0.42,\,-1.66$ | $-0.5443,\,-0.2168,\,-0.4511,\,-1.6693$ | $L=80$ (161 unfolded sites), beats Yosida across full scan |
| `1802` Fig. 3(b) $m=\langle s^z_{\mathrm{imp}}\rangle$ at $j_\parallel=-1, -0.25, +1$ | $\approx 0.495,\,0.25,\,0$ | $0.4950,\,0.2498,\,0.0000$ | Captures NGS residual magnetization drop near $j_\parallel \approx -0.2$ |
| `1802` Fig. 5 $m(h_z/T_K=3.0)$: BA / $j=0.35$ / $j=0.45$ | $\approx 0.318$ / $0.353$ / $0.384$ | $0.3173$ / $0.3583$ / $0.3862$ | $T_K = 0.2132\,(j=0.35)$, $0.5144\,(j=0.45)$ from $\chi_0 = 1/(4T_K)$ |
| `1802` Fig. 4(a) AFM $j=+0.35$ $\langle\sigma^z_{\mathrm{imp}}(t)\rangle$ at $t=2,5,10,20$ | $\approx 0.34,\,0.16,\,0.05,\,\to 0$ | $0.3376,\,0.1482,\,0.0461,\,0.0009$ | $\max\vert \Delta E\vert = 5.2\times 10^{-7}$ ($L=63$, $dt=0.05$) |
| `1802` Fig. 4(a) FM $j=-0.35$ plateau | $\approx 0.88$ | $0.870$–$0.880$ | Bandwidth oscillation period $2\pi/(4t_h)=\pi/2$ |
| `2501` Fig. 1(d) $J_c(U)$ for $U = 1.6, 2.0, 2.4, 3.2$ | $\approx 1.80,\,1.90,\,2.15,\,2.73$ | $1.701,\,1.911,\,2.129,\,2.551^*$ | $N=61$; $^*$reflection-even branch gives $J_c(3.2)=2.726$, $\pi$-kink lowers energy |
| `2501` Fig. 2(a) $U=2.0$ 1D doublet ($J=1.6$) vs. singlet ($J=3.2$) | $\Sigma_\chi\approx -0.045$ vs. $-3/4$; $\pi$-shift $\Delta_0=0$ | $\Sigma_\chi = -0.0475$ vs. $-0.7499$; $\Delta_{\mp 5}=\pm 0.350$, $\Delta_0 = 0.0000$ | $N=71$, parity $P=\pm 1.000$ and half-filling $\langle N\rangle = 71.000$ |
| `2501` Fig. 5(b) two-lead $U=2.0$ doublet ($J=0.6$) vs. singlet ($J=1.2$) | Dual $\pi$-junc ($\Delta_{\pm 1}\approx\mp 0.48$) vs. $0$-junc ($\Delta_{\pm 1}\approx +0.15$) | $\pi$-junc wins ($\Delta E=-0.029$, $\Delta_{\pm 1}=\mp 0.481$) vs. $0$-junc ($\Delta_{\pm 1}=+0.147$) | $L_{\mathrm{lead}}=30$ ($N=60$) |
| `1904` Fig. 3 $C_\alpha(j=1)$ for (a, b, c, d) | $\approx -0.042, -0.025, -7.6\times 10^{-3}, -4.6\times 10^{-3}$ | $-0.0412, -0.0226, -8.88\times 10^{-3}, -5.25\times 10^{-3}$ | $N_{\mathrm{bath}}=61$, exact $C_y=C_z$, $\max\vert C_x-C_y\vert \le 1.4\times 10^{-3}$ |
| `1904` Fig. 4 $\mathcal{A}(\omega)$ Kondo ($U=1$) vs. double-occ ($U=0.05$) | 3-peak Kondo + Hubbard vs. single peak at $\varepsilon_d=-0.5$ | 3 peaks ($\omega=0, \pm 0.65$; $A_{\max}=3.19$) vs. 1 peak ($\omega=-0.46$; $A_{\max}=6.20$) | Spectral sum rule $\int\mathcal{A}(\omega)\,d\omega = 0.9972$ on both |
