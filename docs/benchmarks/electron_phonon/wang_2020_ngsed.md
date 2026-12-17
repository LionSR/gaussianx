# 2D Hubbard–Holstein NGSED, TD-NGSED, and NGS-MPS (arXiv:1910.01792, 2101.03495 & 2607.08176)

<div class="bench-meta" markdown="1">
**Papers:** Y. Wang, I. Esterlis, T. Shi, J. I. Cirac, and E. Demler, *Zero-temperature phases of the two-dimensional Hubbard–Holstein model: A non-Gaussian exact diagonalization study*, Phys. Rev. Research **2**, 043258 (2020), [arXiv:1910.01792](https://arxiv.org/abs/1910.01792); Y. Wang, T. Shi, and C.-C. Chen, *Fluctuating nature of light-enhanced $d$-wave superconductivity: A time-dependent variational non-Gaussian exact diagonalization study*, Phys. Rev. X **11**, 041028 (2021), [arXiv:2101.03495](https://arxiv.org/abs/2101.03495); S. Jiang and T. Shi, *Scalable Simulation of Strongly Correlated Electron-Phonon Systems via Non-Gaussian Matrix Product States*, [arXiv:2607.08176](https://arxiv.org/abs/2607.08176).

**gaussianx modules:** `gaussianx.models.ngsed`, `gaussianx.vqs.ExactKet`, `gaussianx.vqs.MatterBackend`, `gaussianx.tn.QuimbMPSBackend` (optional `[tn]`), `gaussianx.transformations.WeylLangFirsov`, `gaussianx.geometry.krylov` · **Benchmark scripts:** [benchmarks/ngsed](https://github.com/LionSR/gaussianx/tree/main/benchmarks/ngsed), [benchmarks/ngsmps](https://github.com/LionSR/gaussianx/tree/main/benchmarks/ngsmps)
</div>

This benchmark implements alternating Lanczos–phonon non-Gaussian exact diagonalization (NGSED) and pole-free Cartesian Kählerized real-time TD-NGSED for the two-dimensional Hubbard–Holstein model. Exact electronic states in a fixed-spin sector couple to Gaussian phonon modes through a momentum-resolved conditional Weyl–Lang–Firsov transformation. Whereas the original papers used multi-node parallel Arnoldi runs on $4 \times 4$ clusters (electronic dimension $D_e = 1.66 \times 10^8$), gaussianx benchmarks exact Fock ED on 2-site and $2 \times 2$ clusters and runs full equilibrium and light-driven dynamics on 8-site ($D_e = 4{,}900$) and closed-shell 10-site tilted periodic clusters ($D_e = 63{,}504$).

## arXiv:1910.01792 Fig. 2 — NGSED convergence and exact Fock ED validation

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1910.01792 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1910.01792 Fig. 2](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig2_convergence.webp)](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig2_convergence.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (8-site convergence &amp; 2 × 2 Fock ED)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1910.01792 Fig. 2](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig2_convergence.webp)](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig2_convergence.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1910.01792 Fig. 2):** (a) The evolution of site-averaged ground-state energy during the NGSED iterations, for $u = 10$, $5$, and $0$, respectively. (b, c) The evolution of charge (blue) and spin (red) structure factor at the nesting momentum $(\pi, \pi)$ for (b) $u = 10$ and (c) $u = 0$. All calculations in this figure are obtained for $\lambda = 2$ and $\omega = 5$.

**gaussianx reproduction & limits:**

- **Setup:** Panels (a, b) track alternating Lanczos–phonon energy evolution $E/(Nt)$ and monotone convergence residuals $(E^{(k)} - E^*)/(Nt)$ on an 8-site tilted cluster ($\lambda = 2$, $\omega = 5t$, $u = 0, 5, 10$). Panels (c, d) validate NGSED energies and dressed pairing correlations ($P_s, P_d$) against exact coupled electron–phonon Fock ED on $2 \times 2$ ($u = 2$, $\lambda \in [0, 3]$, $\omega = 0.5t, t, 5t$; with dimer checks as well).
- **Agreement:** Exact 4-mode operator contractions on $2 \times 2$ agree with coupled Fock space to $< 10^{-13}$. Across $\lambda \in [0, 3]$ at $\omega = 5t$, NGSED satisfies the variational upper bound everywhere with mean relative energy error $0.143\%$ on the dimer and $1.43\%$ on $2 \times 2$ (up to $6.26\%$ at the frustrated $\omega = 0.5t, t$ crossover). Outer iterations converge monotonically below $(E^{(k)} - E^*)/(Nt) < 10^{-12}$ within 7–13 steps.
- **Limits & errata:** Convergence runs on an 8-site tilted cluster and exact Fock ED validation runs on 2-site and $2 \times 2$ clusters, whereas the published figure uses a $4 \times 4$ cluster ($D_e = 1.66 \times 10^8$), accounting for small finite-size energy offsets.

</div>
</div>

## arXiv:1910.01792 Fig. 3 — Pure Holstein adiabatic-to-anti-adiabatic crossover

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1910.01792 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1910.01792 Fig. 3](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig3_holstein.webp)](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig3_holstein.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (8- &amp; 10-site pure Holstein)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1910.01792 Fig. 3](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig3_holstein.webp)](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig3_holstein.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1910.01792 Fig. 3):** The ground-state (a) charge structure factor $N(\pi, \pi)$ and (b) average energy per site $E/N$ as function of $\lambda$ in the Holstein model ($u = 0$). The open dots are obtained by NGSED iterations, while the stars are obtained by DQMC with temperature extrapolated to $T = 0$. The gray dashed lines indicate the adiabatic limit $\omega = 0$ results obtained by MFT, while the gray dotted line represents the charge structure factor $N(\pi, \pi)$ for the anti-adiabatic limit $\omega = \infty$ obtained by the attractive Hubbard model.

**gaussianx reproduction & limits:**

- **Setup:** gaussianx sweeps the pure Holstein model ($u = 0$) charge structure factor $N(\pi,\pi)/N$ (panel a) and average ground-state energy $E/(Nt)$ (panel b) vs dimensionless coupling $\lambda = g^2/(t\omega)$ across phonon frequencies $\omega = 0.2t, 0.5t, t, 5t$, and the exact anti-adiabatic attractive-Hubbard limit $\omega = \infty$, on an 8-site tilted cluster with 10-site finite-size controls ($\omega = t, 5t$).
- **Agreement:** At $\omega = \infty$, exact $\mathrm{SO}(4)$ symmetry holds $N(\pi,\pi)/N \le 0.45$, whereas any finite $\omega$ breaks $\mathrm{SO}(4)$ via retarded screening and drives $N(\pi,\pi)/N \to 1$ as $\lambda$ increases; strong-coupling 8-site and 10-site clusters agree within $0.5\%$.
- **Limits & errata:** Calculations run on 8-site and 10-site clusters rather than the published $4 \times 4$ cluster ($D_e = 1.66 \times 10^8$), accounting for small finite-size offsets at weak and intermediate coupling; DQMC and MFT reference series are not recomputed.

</div>
</div>

## arXiv:1910.01792 Fig. 8 — Equilibrium phase diagram, crossings, and pairing peak

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1910.01792 Fig. 8</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1910.01792 Fig. 8](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig8_phase.webp)](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig8_phase.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (10-site tilted PBC, 63,504 states)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx HH Phase Diagram](../../assets/benchmarks/wang_2020_ngsed/repro_fig2_hh_phase_diagram.webp)](../../assets/benchmarks/wang_2020_ngsed/repro_fig2_hh_phase_diagram.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1910.01792 Fig. 8):** The pairing correlation calculated for half-filled Hubbard–Holstein model with (a) $\lambda = 1$, (b) $\lambda = 2$, (c) $\lambda = 3$, and (d) $\lambda = 4$ for various $u$s and $\omega = 5t$. (e) The phase diagram of the 2D Hubbard–Holstein model. The red and blue regimes denote the AFM and CDW phases, respectively; the green regime (intermediate regime A) represents the non-degenerate regime with strong CDW fluctuations, while the gray regime (intermediate regime B) is superconducting or metallic. The darkness of colors guides the eye for the strength of the corresponding orders. The gray dashed line denotes the anti-adiabatic phase boundary $u = 2\lambda$.

**gaussianx reproduction & limits:**

- **Setup:** On the closed-shell 10-site tilted periodic cluster ($D_e = 63{,}504$), gaussianx maps the half-filled 2D Hubbard–Holstein phase diagram $[N(\pi,\pi) - S(\pi,\pi)]/N$ in the $(u, \lambda)$ plane at $\omega = 5t$ (panel a), AFM–CDW crossings along four $(\omega, \lambda)$ cuts vs $u - 2\lambda$ (panel b), and non-local dressed $s$-wave pairing $P_s - \langle n_d \rangle$ alongside the deflated-Lanczos excitation gap $\Delta E/(Nt)$ (panel c).
- **Agreement:** Retarded finite-momentum screening shifts the AFM–CDW boundary $u_c$ strictly below $2\lambda$: $u_c = 1.749$ ($-0.251$ shift at $\omega = 5t, \lambda = 1$), $3.592$ ($-0.408$ at $\omega = 5t, \lambda = 2$), $7.472$ ($-0.528$ at $\omega = 5t, \lambda = 4$), and $3.000$ ($-1.000$ at $\omega = t, \lambda = 2$). Non-local pairing and the metallic excitation gap peak inside the intermediate crossover window.
- **Limits & errata:** Quantitative finite-size offsets relative to the published $4 \times 4$ cluster are expected because $D_e > 10^8$ lies outside exact-sector Lanczos scope.

</div>
</div>

## arXiv:1910.01792 Fig. 6 — Momentum-resolved polaron screening and effective interaction

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1910.01792 Fig. 6</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1910.01792 Fig. 6](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig6_vq.webp)](../../assets/benchmarks/wang_2020_ngsed/orig_1910_fig6_vq.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (10-site tilted PBC)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1910.01792 Fig. 6](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig6_vq.webp)](../../assets/benchmarks/wang_2020_ngsed/repro_1910_fig6_vq.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1910.01792 Fig. 6):** (a, b) Distribution of the ground-state $\lambda_{\mathbf{q}}$ and $U^{(\mathrm{eff})}_{\mathbf{q}}$ in the first Brillouin zone, for $\lambda = 4$, $\omega = 5$, and $u = 6, 7, 7.5, 8$, and $9$. (c) Distribution of $U^{(\mathrm{eff})}_{\mathbf{q}}$ for various $u$ values and $\lambda = 4$, $\omega = 5t$. The red bars represent $U^{(\mathrm{eff})}_{\mathbf{q}} > 0$, blue bars represent $U^{(\mathrm{eff})}_{\mathbf{q}} < 0$, and black bars represent $U^{(\mathrm{eff})}_{\mathbf{q}} = 0$. The lowest bar for each parameter set is always the $\mathbf{q} = 0$ case. The dashed line indicates the anti-adiabatic limit $u = 2\lambda$.

**gaussianx reproduction & limits:**

- **Setup:** On the closed-shell 10-site tilted periodic cluster ($D_e = 63{,}504$), panels (a, b) show the momentum-resolved variational polaron screening ratio $\lambda_{\mathbf{q}}/(g/\omega)$ and finite-momentum retardation shift $\delta U_{\mathrm{eff}}(\mathbf{q}) = U_{\mathrm{eff}}(\mathbf{q}) - (U - 2\lambda t)$ across Brillouin-zone momenta at $\lambda = 2$, while panel (c) plots the $U_{\mathrm{eff}}(\mathbf{q})$ bar spectrum vs $u$ at $\lambda = 4, \omega = 5t$ directly analogous to published Fig. 6(c).
- **Agreement:** Retarded finite-momentum screening suppresses $\lambda_{\mathbf{q}}$ well below its anti-adiabatic value $g/\omega$ (down to $\lambda_{(\pi,0)}/(g/\omega) \approx 0.24$ on the 10-site cluster [$0.27$ on 8-site] at $\omega = t, \lambda = 2$, raising $U_{\mathrm{eff}}(\mathbf{q})$ by $+2.33\,t$ [$+2.14\,t$ on 8-site]). Along the $\lambda = 4, \omega = 5t$ scan, $\mathbf{q} = (0,0)$ remains the lowest bar $u - 2\lambda$ throughout and finite-$\mathbf{q}$ modes cross $U_{\mathrm{eff}}(\mathbf{q}) = 0$ strictly below the anti-adiabatic line $u = 2\lambda = 8$, opening the intermediate mixed-sign window.
- **Limits & errata:** Because the 10-site tilted Brillouin zone contains fewer distinct momentum shells than the published $4 \times 4$ grid, panel (c) displays three symmetry-inequivalent $\mathbf{q}$ shells rather than the six shells of $4 \times 4$.

</div>
</div>

## arXiv:2101.03495 Fig. 5 — TD-NGSED pump benchmark vs. exact Fock ED

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2101.03495 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2101.03495 Fig. 5](../../assets/benchmarks/wang_2020_ngsed/orig_2101_fig5_edbenchmark.webp)](../../assets/benchmarks/wang_2020_ngsed/orig_2101_fig5_edbenchmark.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (10-site &amp; 2 × 2 Fock ED)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2101.03495 Fig. 5](../../assets/benchmarks/wang_2020_ngsed/repro_2101_fig5_edbenchmark.webp)](../../assets/benchmarks/wang_2020_ngsed/repro_2101_fig5_edbenchmark.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2101.03495 Fig. 5):** Time evolution of the charge structure factor (blue curve), spin structure factor (red curve), $d$-wave pairing susceptibility (green curve), and $s$-wave pairing susceptibility (orange curve), for a pump pulse with $A_0 = 0.4$ and frequency $\Omega = 5 t_h$. The solid and dotted lines denote the results obtained by NGSED and the standard ED (with maximal phonon number $M = 10$), respectively. The inset guides the eye for the pump pulse.

**gaussianx reproduction & limits:**

- **Setup:** Panel (a) runs the Fig. 5 pump benchmark ($U = 8t$, $\omega_0 = 5t$, $g = t$, pump $A_0 = 0.4$, $\Omega = 5t$, $\sigma = 2.5$) on a half-filled 10-site tilted periodic cluster under Kählerized TD-NGSED, tracking $\Delta S(\pi,\pi)$, $\Delta P^{(d)}$, and $\Delta P^{(s)}$. Panel (b) benchmarks Kählerized TD-NGSED directly against coupled electron–phonon Fock ED on $2 \times 2$ at the same Fig. 5 parameters and reports undriven quench energy conservation.
- **Agreement:** On $2 \times 2$ at the exact Fig. 5 parameters, Kählerized TD-NGSED agrees with full Fock ED across the pulse to $\max|\Delta S(\pi,\pi)| = 1.74 \times 10^{-4}$, and an undriven quench conserves energy to $\max|\Delta E|/N = 5.4 \times 10^{-10}$. On the 10-site benchmark, $S(\pi,\pi)$ starts at $3.86$ and drops by $-1.582$ during the pulse while $P^{(d)}$ oscillates from $1.193$.
- **Limits & errata:** Panel (a) runs on a 10-site tilted periodic cluster and panel (b) validates against coupled Fock ED on $2 \times 2$, whereas the published Fig. 5 uses an 8-site cluster with phonon cutoff $M = 10$, giving expected cluster-size amplitude offsets.

</div>
</div>

## arXiv:2101.03495 Fig. 2 — Light-induced CDW melting and fluctuating d-wave pairing

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2101.03495 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2101.03495 Fig. 2](../../assets/benchmarks/wang_2020_ngsed/orig_2101_fig2_dynamics.webp)](../../assets/benchmarks/wang_2020_ngsed/orig_2101_fig2_dynamics.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (doped 10-site tilted PBC)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2101.03495 Fig. 2](../../assets/benchmarks/wang_2020_ngsed/repro_2101_fig2_dynamics.webp)](../../assets/benchmarks/wang_2020_ngsed/repro_2101_fig2_dynamics.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2101.03495 Fig. 2):** Light-driven dynamics of charge, spin, and pairing correlations. (a) The square of local moment $\langle m_z^2 \rangle$ for different model parameters, subtracting off that for noninteracting electrons $\langle m_z^2 \rangle_0$. (b) The square of local moment $\langle m_z^2 \rangle$ (red) and the double occupation $\langle n_d \rangle$ as a function of $u$ for a fixed $\lambda = 4$, where $\langle m_z^2 \rangle_0$ is indicated by a horizontal dotted line. (c1–c2) The evolution of charge correlation $N(\pi, \pi)$ after a linear pump of various strengths $A_0$ ranging from $0.1$ to $1$ with $\lambda = 4$ and (c1) $u = 6.6$ and (c2) $u = 7$, respectively. (d1–e2) The same as (c1–c2) but for (d1–d2) the spin correlation $S(\pi, \pi)$ and (e1–e2) the $d$-wave pairing susceptibility $P^{(d)}$.

**gaussianx reproduction & limits:**

- **Setup:** Panels (a–d) evolve a doped 10-site tilted periodic cluster ($N_\uparrow = N_\downarrow = 4$, $U = 2t$, $\omega_0 = t$, $\lambda = 2.60$, $\sigma = 2.5$) across five pump strengths and frequencies, tracking CDW order $N(\pi,\pi)(t)$ (panel a), dressed and bare $d$-wave pairing $P^{(d)}(t)$ (panel b), pairing correlation length $\xi_d(t)$ (panel c), and zero-momentum vs finite-momentum pair growth $P^{(d)}(\mathbf{0})/P_0$ and $P^{(d)}(\delta\mathbf{k})/P_{\delta\mathbf{k},0}$ at $A_0 = 0.5, \Omega = 4t$ (panel d).
- **Agreement:** In the doped cluster, resonant pumping ($A_0 = 0.5, \Omega = 4t$) reduces $N(\pi,\pi)$ from $4.134$ to $1.530$ ($-63.0\%$) and enhances dressed $P^{(d)}$ from $0.112$ to $0.253$ ($+126\%$), while finite-momentum pair fluctuations grow equally fast and reduce $\xi_d$ from $0.370$ to $0.339$ ($0.319$ at $\Omega = 2t$).
- **Limits & errata:** These runs reproduce the fluctuating-pairing mechanism of arXiv:2101.03495 on a 10-site tilted periodic cluster (the published paper uses $4 \times 4$), so correlation amplitudes carry expected finite-size offsets.

</div>
</div>

## arXiv:2607.08176 Fig. 9 — Non-Gaussian MPS exact cross-check and bond convergence

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2607.08176 Fig. 9</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2607.08176 Fig. 9](../../assets/benchmarks/wang_2020_ngsed/orig_2607_fig9_benchmark.webp)](../../assets/benchmarks/wang_2020_ngsed/orig_2607_fig9_benchmark.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx[tn] — Exact 2 × 4 cross-check &amp; 2 × 6 convergence</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2607.08176 Fig. 9](../../assets/benchmarks/wang_2020_ngsed/repro_2607_fig9_benchmark.webp)](../../assets/benchmarks/wang_2020_ngsed/repro_2607_fig9_benchmark.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2607.08176 Fig. 9):** Benchmarks of the NGS-MPS method against NGS-ED on a $4 \times 4$ torus. (a, b) Half-filled system at $\omega = 5t$ and $\lambda = 2, 4$, showing charge structure factor $S_\rho(\pi,\pi)$ (blue), spin structure factor $S_\sigma(\pi,\pi)$ (orange), and onsite singlet-pairing correlation $P_0$ (gold, right axis). (c) Squared local magnetic moment $\langle m_z^2 \rangle$ at $1/8$ doping for $\omega = t, \lambda = 4$. Solid lines with filled markers: NGS-MPS; dashed lines with open markers: NGS-ED.

**gaussianx reproduction & limits:**

- **Setup:** This benchmark replaces the exact electronic Lanczos solver in `gaussianx.models.ngsed` with the optional `gaussianx[tn]` × `quimb` backend (`QuimbMPSBackend`, implementing the pure-JAX `MatterBackend` protocol via SVD-compressed effective Hubbard–Holstein MPOs, DMRG2, and symmetric 2-site TDVP). Panels (a, b) validate open-boundary real-space `WeylLangFirsov` NGSMPS ($\chi = 192$) against `ExactMatterBackend` on a half-filled $2 \times 4$ ladder ($N = 8$, $D_e = 4{,}900$, $U = 3t$, $\omega_0 = 2t$), comparing $N(\pi,\pi)$, $S(\pi,\pi)$, $n_d$, and $E/N$. Panel (c) tracks bond-dimension convergence across $\chi \in \{16, 24, 32, 48, 64, 96\}$ on a half-filled $2 \times 6$ cylinder against static full Lang–Firsov MPS.
- **Agreement:** Across all seven couplings on $2 \times 4$, NGSMPS matches exact Lanczos NGSED to $|\Delta E|/N \in [5.87 \times 10^{-12}, 3.24 \times 10^{-8}]\,t$ with total particle-number variance $\mathrm{Var}(N_\downarrow) + \mathrm{Var}(N_\uparrow) \le 8.37 \times 10^{-10}$. On $2 \times 6$ at $\chi = 96$, variational polaron dressing lowers the energy by $0.246\,t$/site (AFM, $\lambda = 0.8$) and $0.313\,t$/site (CDW, $\lambda = 2.4$) relative to static full Lang–Firsov MPS; $\chi = 64 \to 96$ convergence reaches $1.32 \times 10^{-3}\,t$/site (AFM) and $1.16 \times 10^{-6}\,t$/site (CDW).
- **Limits & errata:** Published Fig. 9 benchmarks a $4 \times 4$ torus at $\omega = 5t$, whereas gaussianx validates on open $2 \times 4$ and $2 \times 6$ geometries ($U = 3t, \omega_0 = 2t$) for exact Lanczos cross-validation and single-node runtimes.

</div>
</div>

## arXiv:2607.08176 Fig. 3 — Beyond-ED 2 × 6 Hubbard–Holstein cylinder crossover

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2607.08176 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2607.08176 Fig. 3](../../assets/benchmarks/wang_2020_ngsed/orig_2607_fig3_phase.webp)](../../assets/benchmarks/wang_2020_ngsed/orig_2607_fig3_phase.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx[tn] — 2 × 6 cylinder crossover &amp; dressing</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2607.08176 Fig. 3](../../assets/benchmarks/wang_2020_ngsed/repro_2607_fig3_cylinder.webp)](../../assets/benchmarks/wang_2020_ngsed/repro_2607_fig3_cylinder.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2607.08176 Fig. 3):** Phase diagram of the half-filled Hubbard–Holstein model at $\omega = 5t$ on a $48 \times 4$ cylinder in the $(u, \lambda)$ plane: $(\pi,\pi)$-CDW (blue), intermediate metallic 2D Luttinger-liquid regime (gray), and $(\pi,\pi)$-AFM (orange), with approximate boundaries (dashed) and anti-adiabatic line $u = 2\lambda$ (dotted).

**gaussianx reproduction & limits:**

- **Setup:** Extending `QuimbMPSBackend` with inhomogeneous real-space `WeylLangFirsov` dressing to a beyond-ED half-filled $2 \times 6$ open cylinder ($N = 12$, $D_e = 853{,}776$, $U = 3t$, $\omega_0 = 2t$, $\chi = 64$), panel (a) sweeps staggered structure factors $N(\pi,\pi)$, $S(\pi,\pi)$, and double occupancy $n_d$ across $\lambda = g^2/(t\omega_0) \in [0, 2.8]$, while panel (b) tracks bulk vs edge polaron dressing $\langle W_{ii}\rangle/(g/\omega_0)$, hopping renormalization $\langle t_{\mathrm{eff}}\rangle/t$, and physical phonon density $n_{\mathrm{ph}}$.
- **Agreement:** Finite phonon retardation shifts the AFM–CDW transition to $\lambda_c \approx 2.0$ above the anti-adiabatic line $\lambda = U/(2t) = 1.5$ ($N(\pi,\pi)$ rises from $0.898$ at $\lambda = 1.9$ to $4.905$ at $\lambda = 2.1$ and $9.528$ at $\lambda = 2.8$, while $S(\pi,\pi)$ drops from $2.385$ to $0.213$). Inhomogeneous `WeylLangFirsov` resolves stronger edge vs bulk polaron dressing ($\langle W_{ii}\rangle_{\mathrm{edge}}/(g/\omega_0) = 0.664$ vs $0.565$ at $\lambda = 1.9$).
- **Limits & errata:** Published Fig. 3 maps a $48 \times 4$ cylinder at $\omega = 5t$, whereas gaussianx sweeps an open $2 \times 6$ cylinder at $U = 3t, \omega_0 = 2t$ for single-node runtimes; quantitative transition boundaries shift accordingly with geometry and $\omega_0$.

</div>
</div>
