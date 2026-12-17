# Trapped-Ion Long-Range Rabi–Hubbard Model (arXiv:2110.03227)

<div class="bench-meta" markdown="1">
**Paper:** Q.-X. Mei, B.-W. Li, Y.-K. Wu, M.-L. Cai, Y. Wang, L. Yao, Z.-C. Zhou, and L.-M. Duan, *Experimental Realization of the Rabi–Hubbard Model with Trapped Ions*, Phys. Rev. Lett. **128**, 160504 (2022), [arXiv:2110.03227](https://arxiv.org/abs/2110.03227).

**gaussianx modules:** `gaussianx.models.rabi_hubbard`, `gaussianx.tn.spin_boson` (optional `[tn]`), `gaussianx.tn.quimb_backend`, `gaussianx.tn.tdvp`, `gaussianx.fock`, `gaussianx.gaussian.bosons` · **Benchmark scripts:** [benchmarks/rabi_hubbard](https://github.com/LionSR/gaussianx/tree/main/benchmarks/rabi_hubbard)

**Compute:** Single CPU workstation (float64, `gaussianx[tn]`) · equilibrium QPT up to $N = 20$ ($\chi = 24$) · $400\,\mu\text{s}$ real-time dynamics: 5.3–11.8 s ($N = 2, 4$ TD-NGSMPS; 1.5–14.3 s exact Fock up to $\dim 78{,}400$), 66.8 s ($N = 16, \chi = 16, 1\,\text{kHz}$), and 174.5 s ($N = 16, \chi = 24, 6\,\text{kHz}$).
</div>

This benchmark reproduces the equilibrium quantum phase transition, small-$N$ exact spin–phonon dynamics, and Holstein–Primakoff instability analysis of the long-range $^{171}\mathrm{Yb}^+$ trapped-ion Rabi–Hubbard Hamiltonian
$$H_{\mathrm{RH}} = \sum_{i=1}^N \frac{\omega_0}{2}\sigma_i^z + \sum_{i,j=1}^N \Omega_{ij}\, a_i^\dagger a_j + \sum_{i=1}^N g\,\sigma_i^x (a_i + a_i^\dagger),$$
and supplies theoretical real-time spin and collective-phonon trajectories for the $N = 16$ ion chain (16 spins coupled to 16 unbounded transverse phonon modes) where exact Fock truncation exceeds $2^{57}$ states. Using the optional `gaussianx[tn]` bridge (`gaussianx.tn.spin_boson`), a nonlocal conditional-Weyl transformation $U_S(\lambda_x, \lambda_p)$ disentangles the continuous bosonic Gaussian phonon manifold from a $d_{\mathrm{loc}} = 2$ `quimb` spin MPS without any phonon Fock cutoff, handling both negative collective mode detunings ($\delta_k < 0$) and large phonon populations ($\bar{n}_k > 10$).

## arXiv:2110.03227 Fig. 2 & SM Fig. S6 — Equilibrium quantum phase transition and finite-size scaling

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2110.03227 SM Fig. S6 &amp; Main Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2110.03227 SM Fig. S6](../../assets/benchmarks/mei_2022_rabi_hubbard/orig_2110_figs_dmrg.webp)](../../assets/benchmarks/mei_2022_rabi_hubbard/orig_2110_figs_dmrg.webp)

[![Published 2110.03227 Fig. 2](../../assets/benchmarks/mei_2022_rabi_hubbard/orig_2110_fig2_qpt.webp)](../../assets/benchmarks/mei_2022_rabi_hubbard/orig_2110_fig2_qpt.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx[tn] — Reproduced (NGSMPS + Z₂ projection)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2110.03227 QPT Scaling and Calibrated Chains](../../assets/benchmarks/mei_2022_rabi_hubbard/repro_fig1_qpt_scaling.webp)](../../assets/benchmarks/mei_2022_rabi_hubbard/repro_fig1_qpt_scaling.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2110.03227 SM Fig. S6):** Numerical results from DMRG for the quantum phase transition. (a) Spin–spin correlation over half a chain $C_{N/4,3N/4} \equiv \langle\sigma_x^{N/4}\sigma_x^{3N/4}\rangle - \langle\sigma_x^{N/4}\rangle\langle\sigma_x^{3N/4}\rangle$ vs. spin–phonon coupling $g$ for 2–30 ions with uniform spacing. We normalize $g$ by the mean-field critical point $g_c^{\mathrm{mf}}$ and scale the correlation by $N^{2\beta/\nu}$. (b) Semi-log plot for (a). We can extract a critical point $g_c \approx 1.03\,g_c^{\mathrm{mf}}$. (c) We further present the horizontal axis as $N^{1/\nu}(g - g_c)/g_c^{\mathrm{mf}}$. Curves for different system sizes overlap near the transition point. (d, e) Similar plot as (a, b) using the nearest-neighbor correlation. We extract the same transition point as before.

**Original caption (arXiv:2110.03227 Fig. 2):** Quantum phase transition under slow quench. We start from the ground state $|\Psi_0\rangle \equiv |\downarrow, 0\rangle^{\otimes N}$ with the on-site spin–phonon coupling $g = 0$, and then slowly tune up the coupling across the predicted critical point. (a)–(e) Spin–spin correlations $C_{ij} \equiv \langle\sigma_x^i \sigma_x^j\rangle - \langle\sigma_x^i\rangle\langle\sigma_x^j\rangle$ for various ion pairs in an $N = 10$ chain versus the coupling $g$ after slow quench. For small $g$, the correlation remains close to zero apart from small detection errors; once $g$ is tuned across a critical point (indicated by the vertical dashed line as the numerically computed value $g_c \approx 1.03\,g_c^{\mathrm{mf}}$), the spin–spin correlation increases rapidly, which indicates a quantum phase transition. The solid line is the theoretical ground-state value from the DMRG calculation, and the shaded region between the dashed lines represents the theoretical results under a shift of $\pm 300\,\mathrm{Hz}$ in the trap frequency. (f) The nearest-neighbor spin–spin correlation for two central ions in a chain of $2\text{–}16$ ions (dots with error bars representing one standard deviation) and the corresponding theoretical ground-state values from the DMRG calculation (solid lines). Here we normalize the horizontal axis by the mean-field transition point $g_c^{\mathrm{mf}}$, and scale the vertical axis by $N^{2\beta/\nu}$ where $\beta = 1/8$ and $\nu = 1$ are two critical exponents.

**gaussianx reproduction & limits:**

- **Setup:** Panels (a, b) evaluate the uniform inverse-cube chain ($t_{ij}/2\pi = 26/|i-j|^3\,\mathrm{kHz}$, $\delta_0/2\pi = 2\,\mathrm{kHz}$) for $N \in \{4, 8, 12, 16, 20\}$ using `solve_spin_boson_ngsmps_ground(..., z2_symmetric=True, max_bond=24)`, enforcing unbroken $\mathbb{Z}_2$ parity ($\Delta_R = 0$) for smooth finite-size crossings. Panels (c, d) solve the calibrated $^{171}\mathrm{Yb}^+$ Coulomb chains (`rabi_hubbard_qpt_experiment`, SM Sec. V.C) for $N = 10$ (pairs $d = 1\text{–}5$ with $\pm 300\,\mathrm{Hz}$ trap-frequency drift bands) and $N \in \{2, 6, 10, 14, 16\}$ using unrestricted NGSMPS (`z2_symmetric=False, multi_start=True`) followed by exact $\mathbb{Z}_2$-even parity projection (`z2_projected_observables`), capturing macroscopically displaced coherent ground states ($\bar{n}_0 \gg 1$) without any phonon truncation.
- **Exact `gaussianx.fock` verification:** On $N = 2$, analytic conditional-Weyl pullbacks match exact coupled Fock contractions to $< 10^{-12}$. Across $g/g_c^{\mathrm{mf}} \in [0.4, 2.0]$ ($N = 2$, collective cutoffs $(56, 8)$), $\mathbb{Z}_2$-projected NGSMPS satisfies the variational bound with relative energy error $1.46 \times 10^{-8}$ ($g/g_c^{\mathrm{mf}} = 0.4$), $1.22 \times 10^{-4}$ ($1.0$), $4.83 \times 10^{-4}$ ($1.2$), and $4.50 \times 10^{-6}$ ($2.0$, where $\bar{n}_0 = 25.06$ and $|C_{01}| = 0.9346$ vs. exact $0.9346$). On uniform $N = 4$ at $g/g_c^{\mathrm{mf}} = 1.4$ ($\bar{n}_0 = 18.86$), zero-cutoff NGSMPS achieves $-541.84\,\mathrm{rad/ms}$, strictly below 24-phonon truncated Fock ED ($-538.15\,\mathrm{rad/ms}$).
- **Agreement:** On the uniform chain, scaled central correlations $|C_{\mathrm{center}}|\,N^{1/4}$ cross cleanly at $g_c / g_c^{\mathrm{mf}} \approx 1.038$ (`0.1084–0.1117` across $N = 8\text{–}20$ at $1.04$, vs. published `1.03`), and half-chain correlations $|C_{N/4, 3N/4}|\,N^{1/4}$ collapse onto a common master curve over $N(g - g_c)/g_c^{\mathrm{mf}} \in [-4, 1]$. On calibrated $N = 10$ ($g_c^{\mathrm{mf}}/2\pi = 4.754\,\mathrm{kHz}$), all five pair correlations rise past $1.03\,g_c^{\mathrm{mf}}$ ($C_{d=1} = 0.654$, $C_{d=5} = 0.089$ at $g/2\pi = 6.0\,\mathrm{kHz}$), and the $N = 2\text{–}16$ curves steepen monotonically alongside the equilibrium magnetization lift-off in the inset (SM Fig. S4).
- **Regime notes:** Published experimental markers in Fig. 2 additionally reflect slow-quench nonadiabaticity, motional decoherence, and non-negative amplitude-fit offsets at low $g$; gaussianx plots pure equilibrium ground-state curves together with the $\pm 300\,\mathrm{Hz}$ trap-drift sensitivity band.

</div>
</div>

## arXiv:2110.03227 Fig. 3 — Real-time spin–phonon dynamics ($N = 2, 4$) and $N = 16$ unbounded-phonon predictions

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2110.03227 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2110.03227 Fig. 3](../../assets/benchmarks/mei_2022_rabi_hubbard/orig_2110_fig3_dynamics.webp)](../../assets/benchmarks/mei_2022_rabi_hubbard/orig_2110_fig3_dynamics.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (Exact Fock &amp; zero-cutoff TD-NGSMPS)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2110.03227 Spin-Phonon Dynamics N=2, 4, 16](../../assets/benchmarks/mei_2022_rabi_hubbard/repro_fig2_dynamics_n2_n4_n16.webp)](../../assets/benchmarks/mei_2022_rabi_hubbard/repro_fig2_dynamics_n2_n4_n16.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2110.03227 Fig. 3):** Generic spin dynamics. We initialize the system in $|\uparrow, 0\rangle^{\otimes N}$, immediately turn on the RH Hamiltonian to evolve the system and measure $\langle\sigma_z^i(t)\rangle$ of individual spins. (a) Measured data (dots with error bars representing one standard deviation) and theoretical results from numerically integrating the Schrödinger equation (solid lines) for $N = 2$ at $g = 2\pi \times 2\,\mathrm{kHz}$ (red) and $2\pi \times 7\,\mathrm{kHz}$ (blue). The two ions are symmetric and hence only one is plotted. (d), (e) Similar results for $N = 4$ at $g = 2\pi \times 1\,\mathrm{kHz}$ (red) and $2\pi \times 6\,\mathrm{kHz}$ (blue) for an ion on the edge and in the center, respectively. (b), (f) The corresponding evolution of entanglement entropy $S(t)$ for $N = 2$ and $N = 4$ between the left and the right halves of the chain (with both spin and phonon states included) under the two coupling strengths. (c), (g) Corresponding theoretical results for local phonon numbers $\langle a_i^\dagger(t) a_i(t)\rangle$. For $N = 4$ the solid and the dashed lines are for the central and the edge sites, respectively. (h), (i) The measured dynamics for the edge and the central spins of an $N = 16$ chain at $g = 2\pi \times 1\,\mathrm{kHz}$ (red) and $2\pi \times 6\,\mathrm{kHz}$ (blue).

**gaussianx reproduction & limits:**

- **Setup:** Calibrated $^{171}\mathrm{Yb}^+$ dynamics chains (`rabi_hubbard_dynamics_experiment`, SM Sec. VI.A; $\omega_0/2\pi = 2.000\,\mathrm{kHz}$, mixed-sign collective detunings $\delta_k$ verified to $\le 0.144\,\mathrm{kHz}$) are evolved from $|\uparrow, 0\rangle^{\otimes N}$ over $t \in [0, 400]\,\mu\mathrm{s}$ ($200$ steps). Panels (a–f) compare exact `gaussianx.fock` Schrödinger integration (`mode_basis="local"` cutoffs $(8, 8)$ and $(12, 12)$ for $N = 2$; `mode_basis="collective"` cutoffs $(4, 8, 5, 4)$ and $(5, 28, 7, 5)$ for $N = 4$, Hilbert dimension $78{,}400$) against zero-cutoff moving-frame TD-NGSMPS (`evolve_spin_boson_td_ngsmps`, midpoint integrator, $\chi = 8$ for $N = 2$, $\chi = 16$ for $N = 4$). Panels (g–i) evolve the full $N = 16$ chain (16 spins + 16 unbounded phonon modes) via Strang-split TD-NGSMPS ($\chi = 16$ at $g/2\pi = 1\,\mathrm{kHz}$ in $66.8\,\mathrm{s}$; $\chi = 24$ at $g/2\pi = 6\,\mathrm{kHz}$ in $174.5\,\mathrm{s}$).
- **Agreement on $N = 2$ and $N = 4$:** Exact `fock` curves reproduce published Fig. 3(a–e) quantitatively, including the $N = 2$ bipartite spin–phonon entropy exceeding the pure-spin bound ($\max S = 1.46\,\mathrm{bits} > N/2 = 1$). Against exact Fock over the full $400\,\mu\mathrm{s}$, zero-cutoff TD-NGSMPS achieves $\mathrm{RMS}|\Delta\langle\sigma_z^1\rangle| = 1.0 \times 10^{-4}$ ($N = 2, 2\,\mathrm{kHz}$), $0.0437$ ($N = 2, 7\,\mathrm{kHz}$), $2.0 \times 10^{-4}$ ($N = 4, 1\,\mathrm{kHz}$), and $0.068$ (edge) / $0.106$ (center) at strong coupling ($N = 4, 6\,\mathrm{kHz}$), with bosonic symplectic purity defect $\le 2.9 \times 10^{-15}$.
- **Missing $N = 16$ theoretical predictions (panels g–i):** Published Fig. 3(h, i) contains experimental ion-trap data without theoretical curves because Fock truncation exceeds $2^{57}$ states. Zero-cutoff TD-NGSMPS supplies theoretical predictions that track the experimental trends closely without fitted parameters: at $g/2\pi = 1\,\mathrm{kHz}$, both $\langle\sigma_z^1\rangle \in [0.997, 1.000]$ and $\langle\sigma_z^8\rangle \in [0.951, 1.000]$ remain polarized ($\max|\Delta E| = 9.80 \times 10^{-3}\,\mathrm{rad/ms}$); at $g/2\pi = 6\,\mathrm{kHz}$, the central spin $\langle\sigma_z^8\rangle$ depolarizes rapidly to $+0.018$ by $t = 60\,\mu\mathrm{s}$ and stays within $[0.00, 0.07]$ through $400\,\mu\mathrm{s}$, whereas the edge spin $\langle\sigma_z^1\rangle$ (weakly coupled to the near-resonant bulk modes $k = 5, 6$) decays slowly to a plateau near $0.62\text{–}0.67$, while total phonon population $\sum_i \langle a_i^\dagger a_i\rangle$ breathes up to $15.64$.
- **Limits & truncation note:** Published Fig. 3(g) ($N = 4, 6\,\mathrm{kHz}$) used a small local phonon cutoff $n_{\mathrm{cut}} = 6$, capping the $t \approx 300\,\mu\mathrm{s}$ peak near $1.6\text{–}1.7$; both our converged collective-mode Fock run (`tail = 1.2e-3`) and zero-cutoff TD-NGSMPS resolve the true cutoff-free second peak at $2.30\text{–}2.40$. For $N = 16, g/2\pi = 6\,\mathrm{kHz}$, the dressed spin-MPS entanglement entropy $S_{\mathrm{spin}}(t)$ saturates near $4.32\,\mathrm{bits}$ ($\log_2 24 = 4.585\,\mathrm{bits}$) after $t \gtrsim 100\,\mu\mathrm{s}$ with relative energy drift $3.25\%$ ($\max|\Delta E| = 3.26\,\mathrm{rad/ms}$ out of $E_0 = 100.53$); comparing $\chi = 16$ against $\chi = 24$ yields RMS differences of $0.0032$ (edge) and $0.0049$ (center) over $0\text{–}100\,\mu\mathrm{s}$, and $0.0251$ (edge) and $0.0125$ (center) across the full $400\,\mu\mathrm{s}$.

</div>
</div>

## arXiv:2110.03227 SM Figs. S8 & S7 — Holstein–Primakoff instability and collective phonon spectra

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2110.03227 SM Figs. S8 &amp; S7</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2110.03227 SM Fig. S8](../../assets/benchmarks/mei_2022_rabi_hubbard/orig_2110_figs_hp.webp)](../../assets/benchmarks/mei_2022_rabi_hubbard/orig_2110_figs_hp.webp)

[![Published 2110.03227 SM Fig. S7](../../assets/benchmarks/mei_2022_rabi_hubbard/orig_2110_figs_collective.webp)](../../assets/benchmarks/mei_2022_rabi_hubbard/orig_2110_figs_collective.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (HP, Exact Fock &amp; N = 16 TD-NGSMPS)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2110.03227 Holstein-Primakoff and Collective Modes](../../assets/benchmarks/mei_2022_rabi_hubbard/repro_fig3_hp_and_collective.webp)](../../assets/benchmarks/mei_2022_rabi_hubbard/repro_fig3_hp_and_collective.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2110.03227 SM Fig. S8):** Spin dynamics for the edge (blue) and the central (red) ions at $N = 4$. Solid curves are exact solutions by integrating the Schrödinger equation, while the dashed curves are from the HP approximation. (a) Weak spin–phonon coupling $g = 2\pi \times 1\,\mathrm{kHz}$ (red curves in Fig. 3(d) and 3(e) of the main text). (b) Strong spin–phonon coupling $g = 2\pi \times 6\,\mathrm{kHz}$ (blue curves in Fig. 3(d) and 3(e) of the main text).

**Original caption (arXiv:2110.03227 SM Fig. S7):** Evolution of phonon numbers in each collective phonon mode by integrating the Schrödinger equation for $N = 4$ ions with a local phonon cutoff of $n_{\mathrm{cut}} = 14$. The blue, orange, green and red curves are for the collective modes in ascending order in their frequencies.

**gaussianx reproduction & limits:**

- **Setup:** Panels (a, b) compare exact `gaussianx.fock`, zero-cutoff TD-NGSMPS, and the exact $4N \times 4N$ linearized Holstein–Primakoff generator (`holstein_primakoff_dynamics`, SM Eqs. S15–S19) on calibrated $N = 4$ at $g/2\pi = 1\,\mathrm{kHz}$ and $6\,\mathrm{kHz}$. Panels (c, d) plot collective phonon mode occupations $\langle b_k^\dagger b_k\rangle$ for $N = 4$ (Fock solid vs. TD-NGSMPS dashed, matching SM Fig. S7) and extend the collective-mode spectrum to the full $N = 16$ chain at $g/2\pi = 6\,\mathrm{kHz}$ via TD-NGSMPS.
- **Agreement:** At weak coupling ($g/2\pi = 1\,\mathrm{kHz}$), the HP dynamical matrix $A$ has purely imaginary eigenvalues ($\max\mathrm{Re}\,\lambda = 0$) and tracks the oscillation envelope, while TD-NGSMPS sits directly atop exact Fock ($\mathrm{RMS} \le 2 \times 10^{-4}$). At strong coupling ($g/2\pi = 6\,\mathrm{kHz}$), negative-detuning counter-rotating terms drive a parametric instability in the HP generator ($\max\mathrm{Re}\,\lambda = 31.34\,\mathrm{ms}^{-1}$ for $N = 4$ and $31.04\,\mathrm{ms}^{-1}$ for $N = 16$), sending HP spin expectations unphysically below $-1$ within $30\,\mu\mathrm{s}$, whereas exact spin saturation inside TD-NGSMPS keeps all spins physical and bounded.
- **Collective-mode mechanism:** On $N = 4$, the single near-resonant mode $k = 1$ ($\delta_1/2\pi = -5.06\,\mathrm{kHz}$, period $T \approx 1/|\delta_1| \approx 198\,\mu\mathrm{s}$) dominates the phonon budget, peaking at $\bar{n}_1 = 5.83$ ($100\,\mu\mathrm{s}$) and $8.03$ ($300\,\mu\mathrm{s}$) in converged Fock vs. $5.94$ and $8.27$ in TD-NGSMPS. On $N = 16$ at $g/2\pi = 6\,\mathrm{kHz}$, TD-NGSMPS reveals the same near-resonant collective channel: mode $k = 5$ ($\delta_5/2\pi = -3.93\,\mathrm{kHz}$) dominates with peaks up to $\bar{n}_5 = 11.18$ (period $\approx 255\,\mu\mathrm{s}$) alongside mode $k = 6$ ($\delta_6/2\pi = +6.25\,\mathrm{kHz}$, peak $\bar{n}_6 = 3.94$, period $\approx 160\,\mu\mathrm{s}$), while all 14 off-resonant modes stay below $0.76$ phonons.
- **Convention note:** Published SM Fig. S8's caption misprints "Fig. 2(d) and 2(e)" when referring to the dynamics curves in Main Fig. 3(d) and 3(e).

</div>
</div>
