# Non-Gaussian Correlations Under Local Dephasing in Fermionic Wires (arXiv:2004.07797)

<div class="bench-meta" markdown="1">
**Paper:** P. E. Dolgirev, J. Marino, D. Sels, and E. Demler, *Non-Gaussian correlations imprinted by local dephasing in fermionic wires*, Phys. Rev. B **102**, 100301(R) (2020), [arXiv:2004.07797](https://arxiv.org/abs/2004.07797).

**gaussianx modules:** `gaussianx.observable.non_gaussianity` (`wick_four_point_cumulant`, `fock_non_gaussianity_diagnostics`), `gaussianx.models.dephasing_wire` (`DephasingWireParams`, `evolve_two_point_hierarchy`, `solve_two_point_ness`, `evolve_four_point_cumulant`, `solve_four_point_cumulant_ness`, `evolve_local_dephasing_chain_two_point`, `evolve_local_dephasing_chain_four_point`, `evolve_local_dephasing_momentum_strang`, `evolve_local_dephasing_sse`, `local_dephasing_retarded_greens`, `local_dephasing_keldysh_greens`, `exact_dephasing_wire_fock_lindblad`), `gaussianx.fock.FermionFock` · **Benchmark script:** [benchmarks/dephasing_wire/reproduce_2004_07797.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/dephasing_wire/reproduce_2004_07797.py)

**Coverage (`arXiv:2004.07797`):** **8** total published items · **4 / 4** numerical figures reproduced 1-to-1 (`Fig. 2`, `Fig. 3`, `Fig. 5`, `Fig. S3`) · **0** numerical tables · **4** schematic / Feynman-diagram figures excluded (`Fig. 1`, `Fig. 4`, `Fig. S1`, `Fig. S2`) · plus **1** exact Fock Lindblad & boundary-driven diffusive extension figure.

**Compute:** 20-core Apple Silicon (ARM64) CPU workstation in JAX `float64` · Total wall-clock time `1,109.5 s` (`18.5 min`: Fig. 2 `58.4 s`, Fig. 3 `604.4 s`, Fig. 5 `358.8 s`, Fig. S3 `14.9 s`, exact Fock & diffusive extension `73.0 s`) · Peak RSS `1,397.6 MB`.
</div>

## Coverage Ledger

**Totals for `arXiv:2004.07797`:** 4 numerical figures reproduced 1-to-1 (out of 4 published numerical figures), 0 numerical tables, 4 schematic / diagrammatic figures excluded, plus 1 exact Fock & diffusive-transport extension figure.

| Published item | Type | Reproduction scale & scope | Status | Benchmark section |
|---|---|---|---|---|
| Fig. 1 (`Setup.pdf`) | Schematic (dephasing wire & quantum-dot bath sketch) | — | Excluded (schematic) | — |
| Fig. 2 (`Lindblad.pdf`) | Numerical (ballistic density front, NESS $x^{-1}$ decay, $t^{-2}$ & Zeno relaxation) | Full scale ($N = 250, 400$ exact RK4 QME; $N = 160$ Zeno inset; exact analytical NESS) | Reproduced (1-to-1) | [Figure 2](#figure-2-ballistic-front-power-law-relaxation-and-zeno-trapping) |
| Fig. 3 (`NESS_v2.pdf`) | Numerical (Zeno crossover $f(\gamma)$, $n_k$, analytical $n_0^\infty(\gamma)$, local DOS) | Full scale ($N = 250, 500$ over 23 $\gamma$; $N = 1000$ over 9 $\gamma$; exact Eq. (S18) & $\nu_0(\omega)$) | Reproduced (1-to-1) | [Figure 3](#figure-3-anti-zeno-to-zeno-crossover-ness-density-and-local-dos) |
| Fig. 4 (`Diagrams.pdf`) | Schematic (Dyson & self-energy diagrams) | — | Excluded (schematic) | — |
| Fig. 5 (`SSE_new.pdf`) | Numerical (SSE trajectories, non-Gaussian deviation in $\Delta_{\mathrm{LR}}$, Zeno dips/peaks) | <span class="scope">Partial · $N_\xi = 2{,}000 / 800$ vs. $10^4 / 10^3$</span> ($N = 200$ for a–b, $N = 160$ for c–d) | Reproduced (1-to-1) | [Figure 5](#figure-5-stochastic-unraveling-and-non-gaussian-fluctuation-correlators) |
| Fig. S1 (`G_R.pdf`) | Schematic (retarded Green's function SCBA diagrams) | — | Excluded (schematic) | — |
| Fig. S2 (`G_K.pdf`) | Schematic (Keldysh Green's function Dyson series) | — | Excluded (schematic) | — |
| Fig. S3 (`NGmap.pdf`) | Numerical (SSE vs. QME error, non-Gaussianity norm buildup, spatial map at $t = 10 J^{-1}$) | <span class="scope">Partial · panel (a) $N_\xi \le 4\times 10^4$ vs. $10^6$</span>; panels (b–c) **exact zero-noise 4-pt cumulant** ($N = 20$) | Reproduced (1-to-1) | [Figure S3](#figure-s3-deterministic-4-point-cumulant-buildup-and-spatial-non-gaussianity-map) |
| Extension | Exact $L = 4$ Fock Lindblad audit ($S(\rho\|\rho_G)$), diffusive wire $I \propto (\gamma L)^{-1}$, GMRES 4-pt NESS, $G_\omega^K(0,0)$ | Exact $2^4$-dim Fock vs. closed hierarchy; $L = 8 \dots 48$ NESS; $L = 4, 6, 8$ 4-pt GMRES | Extension | [Verification & Extensions](#verification-and-extensions-exact-fock-lindblad-diffusive-scaling-and-keldysh-spectrum) |

A 1D tight-binding chain of spinless fermions subject to local dephasing $L_0 = \sqrt{\gamma}\,n_0$ generates genuinely non-Gaussian mixed states even though the Hamiltonian is quadratic and the 2-point correlation matrix $C_{ij}(t) = \langle c_i^\dagger c_j \rangle$ obeys a strictly closed linear Lindblad equation. In `gaussianx`, we implement both the closed 2-point / connected 4-point cumulant hierarchy ($\mathcal{G}_{ijkl} = \langle c_i^\dagger c_j^\dagger c_k c_l \rangle - C_{il} C_{jk} + C_{ik} C_{jl}$) and the exact analytical Keldysh/retarded self-consistent Born approximation (SCBA) together with a vectorized momentum-space stochastic Schrödinger equation (SSE) and a full Fock-space Lindblad cross-checker (`gaussianx.fock.FermionFock`). Solving the closed 4-point cumulant equation deterministically eliminates the $10^6$-trajectory Monte Carlo floor required in Fig. S3(b–c), matching exact Fock-space density-matrix evolution to $4.15 \times 10^{-12}$ on $L = 4$ chains.

!!! warning "Reproducibility Protocol — Norm Convention, Revival Window, and Sample Budget"
    - **Fig. S3(b) matrix norm:** The paper writes $\lVert \Pi - \Pi^{\mathrm{GS}} \rVert$ without specifying the matrix norm. Evaluating the exact deterministic $11 \times 11$ polarization cumulant $\Delta\Pi_{ij} = \mathcal{G}_{ijji}$ on $N = 20, \gamma = J$ gives a **spectral 2-norm** (MATLAB `norm(M)`) peaking at $5.772 \times 10^{-2}$ ($t = 2.30$) and decaying to $4.154 \times 10^{-2}$ at $t = 8$, matching the published curve (`5.77e-2` / `4.15e-2`) to four significant digits; the Frobenius norm peaks at $7.052 \times 10^{-2}$. Both exact norms and the SSE Frobenius estimate are overlaid in Fig. S3(b).
    - **Fig. 3(a–b) periodic-ring traversal time:** On a periodic chain of $N$ sites, ballistic fronts emitted at $x = 0$ with maximal group velocity $v_m = 2J$ pass through each other at $x = N/2$ ($t = N / (2 v_m)$) and return to the impurity at $t = N / v_m = N / 2$. Evaluating the Fermi-pocket depletion $f(\gamma)$ at $t = N / v_m$ reproduces Fig. 3(a) ($f_{\max} = 0.1555$ at $\gamma = 2J$ for $N = 500$). Sampling $n_0^\infty(\gamma)$ on the pre-revival NESS plateau ($t = 0.8\,N/v_m$) eliminates the $t = N/v_m$ revival impulse at $x = 0$ and agrees with analytical Eq. (S18) to $4.35 \times 10^{-4}$ across $\gamma \in [0, 42]J$.
    - **Fig. 5 & Fig. S3(a) SSE trajectory counts:** To keep single-workstation CPU runtime under 20 minutes, Fig. 5 uses $N_\xi = 2{,}000$ ($N = 200$, panels a–b) and $N_\xi = 800$ ($N = 160$, panels c–d), while Fig. S3(a) uses $N_\xi \in \{2\text{k}, 10\text{k}, 40\text{k}\}$ (vs. $10^6$ in the paper). All non-Gaussian peaks, dips, and equilibrium benchmarks agree within Monte Carlo standard error, while Fig. S3(b–c) are computed **exactly without sampling noise** via the closed 4-point cumulant ODE.

---

## Figure 2 — Ballistic Front, Power-Law Relaxation, and Zeno Trapping

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2004.07797 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2004.07797 Fig. 2](../../assets/benchmarks/dolgirev_2020_dephasing/orig_2004_lindblad.webp)](../../assets/benchmarks/dolgirev_2020_dephasing/orig_2004_lindblad.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2004.07797 Fig. 2](../../assets/benchmarks/dolgirev_2020_dephasing/repro_2004_fig2_lindblad.webp)](../../assets/benchmarks/dolgirev_2020_dephasing/repro_2004_fig2_lindblad.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2004.07797 Fig. 2):** Numerical simulation of Eq. (3). (a) Density profile $n(x,t) \equiv \Gamma_{xx}(t)$ at different times as a function of $x$. Note a ballistic density front emitted due to the dissipative impurity located at the origin. Here we fix $\gamma = J$. The inset shows the analytical prediction for the algebraic decay of spatial correlations when the system reaches the steady-state. (b) and (c): Fermionic density at the origin relaxes as $t^{-2}$ towards the NESS. In the regime of strong dissipation (II), dynamics is exponentially damped at short times (inset of panel (c)), and has a superimposed oscillatory behaviour at late times.

**gaussianx reproduction & compute:** Computed in `58.4 s` on CPU (`float64`) via exact RK4 propagation of the periodic-chain 2-point Lindblad equation (`evolve_local_dephasing_chain_two_point`) on $N = 250$ (panel a, $t \in \{2, 10, 25, 50\}$), $N = 400$ (panels b–c, $t \le 160$), and $N = 160$ (inset of c, $\gamma \in \{15, 30, 45\}$), paired with the analytical Keldysh NESS profile (`local_dephasing_ness_density_profile`). Panel (a) reproduces the ballistic front at $x \approx v_m t = 2Jt$ and the $2k_F = \pi/2$ Friedel-oscillating $x^{-1}$ NESS tail around $n_\infty \approx 0.2301$. In Regime I ($\gamma = J$), $n_0(t) - n_0^\infty$ ($n_0^\infty = 0.17429$) fits a power-law exponent $-1.862$ over $t \in [20, 140]$ approaching the asymptotic $t^{-2}$ decay. In Regime II ($\gamma = 15J$, $n_0^\infty = 0.10412$), late-time band-edge oscillations decay with a $t^{-2}$ envelope (with a $+1.25 \times 10^{-5}$ finite-$N$ Fermi-edge discretization offset on $N = 400$, analogous to the $-3 \times 10^{-6}$ offset in the published panel), while the short-time Zeno decay rate decreases inversely with $\gamma$: $\lambda_2 = 0.315, 0.210, 0.154$ for $\gamma = 15, 30, 45$.

</div>
</div>

## Figure 3 — Anti-Zeno to Zeno Crossover, NESS Density, and Local DOS

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2004.07797 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2004.07797 Fig. 3](../../assets/benchmarks/dolgirev_2020_dephasing/orig_2004_ness.webp)](../../assets/benchmarks/dolgirev_2020_dephasing/orig_2004_ness.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2004.07797 Fig. 3](../../assets/benchmarks/dolgirev_2020_dephasing/repro_2004_fig3_ness.webp)](../../assets/benchmarks/dolgirev_2020_dephasing/repro_2004_fig3_ness.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2004.07797 Fig. 3):** (a) Fraction of fermions left inside the Fermi pocket, $f$, evaluated at longest simulation times, as a function of the dissipation strength $\gamma$, demonstrating the Zeno crossover. Inset: momentum distribution of fermions $n_k \equiv \Gamma_{kk}$ at $t = 0$ and at $t = N/2v_m$, showing that the heater results in the redistribution of fermions towards high-momenta states; note that the Fermi edge (we fix $k_F = \pi/4$) is preserved. (b) A finite density of fermions at $x=0$ remains in the NESS even at strong dissipative rates; the numerical solution (diamonds) is on top of the analytical prediction (solid line). (c) Local DOS at site $x=0$ in the NESS as a function of frequency.

**gaussianx reproduction & compute:** Computed in `604.4 s` on CPU (`float64`) using the unconditionally stable momentum-space Strang propagator (`evolve_local_dephasing_momentum_strang`, $\Delta t = 0.05$ for $N = 250, 500$ across 23 couplings $\gamma/J \in [0, 42]$; $\Delta t = 0.1$ for $N = 1000$ at 9 representative $\gamma$). Panel (a) reproduces the non-monotonic anti-Zeno (I) to quantum Zeno (II) crossover peaking at $\gamma_c = 2J$ ($f_{\max} = 0.1555$ at $N = 500$), and the inset confirms that local dephasing redistributes spectral weight to high momenta while keeping the sharp Fermi edge at $|k| = \pi/4$ intact. In panel (b), the pre-revival QME NESS density $n_0(0.8\,N/v_m)$ sits on top of the exact analytical Eq. (S18) integral (`local_dephasing_ness_density_origin`) across the entire range $\gamma/J \in [0, 42]$ with maximum absolute deviation $4.35 \times 10^{-4}$. Panel (c) matches the exact analytical local density of states $\nu_0(\omega)$ (`local_dephasing_local_dos`), showing the rounding of the $\omega = \pm 2J$ van Hove singularities and finite outside-band spectral tails at $\gamma = J$ ($\nu_0(0) = 0.12732$ vs. free $1/(2\pi) = 0.15915$).

</div>
</div>

## Figure 5 — Stochastic Unraveling and Non-Gaussian Fluctuation Correlators

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2004.07797 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2004.07797 Fig. 5](../../assets/benchmarks/dolgirev_2020_dephasing/orig_2004_sse.webp)](../../assets/benchmarks/dolgirev_2020_dephasing/orig_2004_sse.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced <span class="scope">Partial · $N_\xi = 2{,}000 / 800$ vs. $10^4 / 10^3$</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2004.07797 Fig. 5](../../assets/benchmarks/dolgirev_2020_dephasing/repro_2004_fig5_sse.webp)](../../assets/benchmarks/dolgirev_2020_dephasing/repro_2004_fig5_sse.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2004.07797 Fig. 5):** Numerical simulations of the SSE. (a) Evolution of the density at the origin $n_{0,\xi}(t)$ for three different noise realizations ($N = 200$, $\gamma = J$, and $k_F = \pi/4$). We find that the typical instance of dynamics is far from the average, $n_{0}(t)$. (b) Deviation of the noise averaged correlator $\langle\Delta^\xi_{\mathrm{LR}}\rangle_\xi$, cf. Eq. (7), from its expectation value assuming a Gaussian state, demonstrating the development of non-Gaussian corrections. (c) and (d): Two fluctuation correlation functions, $\Delta_{\mathrm{LR}}$ and $\Delta$, exhibit the Zeno crossover in the NESS. Standard deviation in both observables is less than the `symbol' size. Inset of (c): the dependence of $\Delta$ on temperature is monotonous in equilibrium, further indicating that the heating effect is suppressed at strong dissipation.

**gaussianx reproduction & compute:** Computed in `358.8 s` on CPU (`float64`) via the vectorized $O(N \cdot N_{\mathrm{occ}})$ momentum-space rank-1 SSE solver (`evolve_local_dephasing_sse`, $\Delta t = 0.05$). Panels (a–b) evolve $N = 200$ sites to $t = 60$ over $N_\xi = 2{,}000$ independent Wiener realizations: single trajectories fluctuate by $\pm 0.25\text{–}0.40$ around the ensemble average, and the relative Wick violation $(\Delta_{\mathrm{LR}} - \Delta_{\mathrm{LR}}^{\mathrm{GS}}) / \Delta_{\mathrm{LR}}$ peaks at `0.539` (published: `0.54`) before relaxing to a stationary non-Gaussian plateau `0.258` (published: `0.26`). Panels (c–d) sweep 11 couplings $\gamma/J \in [0.25, 5.0]$ on $N = 160$ ($N_\xi = 800$, NESS averaged over $t \in [25, 45]$): $\Delta_{\mathrm{LR}}$ reaches a Zeno minimum of `-0.1433` at $\gamma = J$ (published: `-0.146` at $\gamma = J$), while the left–right difference variance $\Delta = \langle (\hat{N}_L - \hat{N}_R)^2 \rangle$ peaks at `1.251` at $\gamma = 0.75J$ (published: `1.27` at $\gamma = 0.75J$) and drops back toward the exact $T = 0$ equilibrium baseline $\Delta_{\mathrm{eq}}(0) = 0.843$ (published: `0.85`). The inset confirms monotonic thermal growth of $\Delta_{\mathrm{eq}}(T)$ with temperature (note: the printed caption refers to the inset of panel d as "Inset of (c)").

</div>
</div>

## Figure S3 — Deterministic 4-Point Cumulant Buildup and Spatial Non-Gaussianity Map

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2004.07797 Fig. S3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2004.07797 Fig. S3](../../assets/benchmarks/dolgirev_2020_dephasing/orig_2004_ngmap.webp)](../../assets/benchmarks/dolgirev_2020_dephasing/orig_2004_ngmap.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced <span class="scope">Partial · panel (a) $N_\xi \le 4\times 10^4$ vs. $10^6$; panels (b–c) exact</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2004.07797 Fig. S3](../../assets/benchmarks/dolgirev_2020_dephasing/repro_2004_figS3_ngmap.webp)](../../assets/benchmarks/dolgirev_2020_dephasing/repro_2004_figS3_ngmap.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2004.07797 Fig. S3):** (a) Evolution of the noise-averaged density at the origin, $\langle n_{0}(t) \rangle_\xi$, relative to the one obtained from the QME, cf. Eq. (3). This plot shows that the two approaches, the SSE simulation and the Lindblad QME, start to match for sufficiently large noise statistics: for $N_\xi = 10^6$, the maximum error is about $2\times 10^{-4}$. (b) Evolution of $\lVert\langle\Pi_{ij}\rangle_\xi - \langle\Pi^{\mathrm{GS}}_{ij}\rangle_\xi\rVert$, where $\Pi_{ij}$ is the polarization operator (see the text) in the vicinity of the dissipative impurity, and $\Pi^{\mathrm{GS}}_{ij}$ represents the same observable obtained assuming the density matrix is Gaussian. The plot illustrates dynamical development of non-Gaussian correlations. (c) Spatial distribution of the non-Gaussian correlations, $\langle\Pi_{ij}\rangle_\xi - \langle\Pi^{\mathrm{GS}}_{ij}\rangle_\xi$, in the vicinity of the origin at $t = 10 J^{-1}$ (we fix $N_\xi = 10^6$). Parameters used: $N = 20$, $k_F = \pi/4$, $\gamma = 1$.

**gaussianx reproduction & compute:** Computed in `14.9 s` on CPU (`float64`). Panel (a) verifies $O(N_\xi^{-1/2})$ convergence of the SSE ensemble average $\langle n_0(t)\rangle_\xi$ to the exact 2-point QME across $N_\xi \in \{2\text{k}, 10\text{k}, 40\text{k}\}$ (maximum error $1.77 \times 10^{-3}$ at $N_\xi = 40\text{k}$). Panels (b–c) integrate the **exact deterministic 4-point connected cumulant ODE** (`evolve_local_dephasing_chain_four_point`) on the full $N = 20$ ring, yielding $\Delta\Pi_{ij}(t) = \mathcal{G}_{ijji}(t)$ on the central $11 \times 11$ window ($i, j \in [-5, 5]$) with zero sampling noise. The exact spectral 2-norm $\lVert \Delta\Pi(t) \rVert_2$ peaks at `5.772e-2` ($t = 2.30$) and settles to `4.154e-2` at $t = 8$ (published: `5.77e-2` and `4.15e-2`), while the SSE Frobenius estimate ($N_\xi = 40\text{k}$) tracks the exact Frobenius curve (`7.052e-2` peak). At $t = 10 J^{-1}$, the exact spatial map in panel (c) reaches its minimum `-15.05e-3` at nearest-neighbor impurity bonds $(0, \pm 1)$ and $(\pm 1, 0)$ (published: `-15e-3`) with crisp anti-correlated cross-shaped structure and zero diagonal entries ($\Delta\Pi_{ii} \equiv 0$).

</div>
</div>

## Verification and Extensions — Exact Fock Lindblad, Diffusive Scaling, and Keldysh Spectrum

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Exact Fock Verification, Diffusive Transport & Keldysh Spectrum</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2004.07797 Verification and Extensions](../../assets/benchmarks/dolgirev_2020_dephasing/repro_2004_exact_fock_and_diffusive.webp)](../../assets/benchmarks/dolgirev_2020_dephasing/repro_2004_exact_fock_and_diffusive.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Exact Fock-space cross-check & library extensions (`73.0 s` on CPU, `float64`):** **(a)** Full $2^4$-dimensional density-matrix Lindblad evolution (`exact_dephasing_wire_fock_lindblad`, GL4 integrator) on a boundary-driven $L = 4$ wire with uniform bulk dephasing $\gamma = 1.5J$ directly validates the closed 2-point and 4-point cumulant hierarchy: $\max_{t,i,j}\lvert C_{\mathrm{hier}} - C_{\mathrm{Fock}}\rvert = 1.39 \times 10^{-15}$ and $\max_{t,i,j,k,l}\lvert \mathcal{G}_{\mathrm{hier}} - \mathcal{G}_{\mathrm{Fock}}\rvert = 4.15 \times 10^{-12}$ (inset), while the exact Gaussian relative entropy $S(\rho(t) \| \rho_G(t))$ (`fock_non_gaussianity_diagnostics`) rises from $0$ to `0.9989` nats alongside $\lVert \mathcal{G}(t) \rVert_F \to 0.4614$. **(b)** Exact `solve_two_point_ness` on boundary-driven wires up to $L = 48$ resolves the ballistic ($\gamma = 0$, $L$-independent current) to diffusive ($I(\gamma, L) \propto (\gamma L)^{-1}$, with $I(48) / I_{\mathrm{asympt}} = 1.015$ at $\gamma = 2J$) transport crossover. **(c)** Matrix-free `lineax.GMRES` solution of the steady-state 4-point cumulant (`solve_four_point_cumulant_ness`) on $L = 4, 6, 8$ boundary-driven wires shows a non-monotonic bulk-dephasing peak in $\lVert \mathcal{G}_{\mathrm{NESS}} \rVert_F$ (`0.1421` at $L = 8$) separating the Gaussian free-fermion ($\gamma \to 0$) and strong-dephasing regimes. **(d)** Exact analytical Keldysh Green's function $\mathrm{Im}\,G_\omega^K(0, 0)$ (`local_dephasing_keldysh_greens`, $k_F = \pi/4$) displays the preserved Fermi discontinuity at $\omega = 0$ and dephasing-broadened band edges at $\omega = \pm 2J - \mu$.

</div>
</div>
