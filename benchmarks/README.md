# Reproducing the papers

Use Python 3.14 and `uv pip install -e '.[benchmarks]'` at the repository root. Start with [one state, several methods](methods/compare.py). The core library needs JAX with Equinox, Optimistix, Lineax and Optax; the scripts that read published figures (`digitize.py`) also need `.[digitize]`, which adds SciPy. The table distinguishes a direct comparison with published data from a calculation at the paper's parameters. A small residual establishes stationarity, not a global optimum.

**Independent external benchmark:** [fixed-sector Hubbard trial states and a reconstruction of six NeuralHubbard measurements](hubbard/README.md).

**Cross-system reuse demonstrations:** [Study A (Holstein), Study B (spins & cross-statistics), and three independent comparisons](reuse/README.md) ([Study A](reuse/study_a_holstein.pdf), [Study B](reuse/study_b_spins.pdf), [Comparisons](reuse/comparisons.pdf)).

Other numerical checks: [moving conditional displacement](moving_frame/README.md), [Fermix versus PFAPACK](pfaffian/README.md), and [lrux local determinant and Pfaffian updates](pfaffian/UPDATES.md). These test components, not complete paper reproductions.

## Shi, Demler & Cirac, [non-Gaussian states](https://arxiv.org/abs/1707.05902v1)

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| 1–4 | [Holstein and SSH](polaron/README.md): Newton-certified stationary sectors at 50 sites, [point-by-point comparison with the digitized panels](polaron/published/README.md) and [figure](polaron/published/comparison.pdf), [perturbative limits](polaron/limits.py) | 445 of 485 digitized points within the reading allowance, no fit; size control at 25 and 100 sites. Disagreements: for SSH $g=2$ the printed curve follows a stationary but non-minimal branch for $1.45<k<1.95$; Fig. 1(d) at $g=1.375$; the steepest profile vertices. SSH $g=1$: continuous minimum at $k^*=0.8219$, lowest ring momentum $2\pi\cdot7/50=0.88$. At $g\ge1.5$ both calculation and print lie 0.13–0.24 above second-order strong coupling. Global optimality is not proven. |
| 5 | [Return amplitudes](overlap/README.md), [two-time Gram matrices and controls](overlap/GRAM.md) and [all four published parameters at $N=50$](overlap/fig5/README.md) with an undamped window to $Tt_0=100$ | All 14 printed features lie within their frequency allowances. Heights and widths are not reproduced; the window and normalization of the print are unidentified. The matrix of returns has negative eigenvalues in all four cases (strong SSH: $-0.20$ per sample) and nothing is clipped. The non-negative Gram spectrum is kept as a separate observable. |
| 6–7 | [Real-space quench maps](polaron/quench/README.md) at 50 sites to $t=100$ for the four published momenta, [figure](polaron/quench/maps.pdf) | Variance maxima match the printed colour-bar limits within reading. The printed mean panels show half of $\langle x\rangle$ and $\langle p\rangle$. Printed 7(a), labelled $k=0$, shows the $k=0.88$ data. Printed variance minima lie 0.03–0.10 above the computed ones, unexplained. |
| 8–10 | [200-mode impurity](impurity/README.md): 550 fixed points, imaginary-time histories, [comparison with the digitized panels](impurity/published.pdf), conditional Kondo density | $N_\perp$ is Eq. (115), an ansatz property, not a convergence residual. Flow and fixed point agree to $10^{-12}$. The drawn Fig. 8(c) matches a vacuum flow stopped near $\tau\approx500$ (inferred), up to 19% above the converged $m_x$. The bound $1.5\times10^{-2}$ is exceeded by 1.8%. Fig. 10(b), (c) carry an unexplained constant offset of $1.3\times10^{-4}$. Fig. 9 by eye only. |
| 11 | [Quenches](impurity/quench.py) with every candidate label, [step, bath-size, crossover and recurrence tables](impurity/quench/) | Panel (c) is $\alpha=1$ (text), not 1.2 (caption), at $\Delta=0.01$. The drawn $N_\perp$ is 100 times Eq. (115). Panels (d), (e) equal the $J_\perp=0$ response. The crossover time of (f) grows in proportion to the bath size (96 at $N_b=200$, 1090 at 1600) and is not converged. |
| 12–13 | [Zero-temperature $\mu$ scans](sublattice/scans/README.md) of the SC and checkerboard branches for $g/\omega_0=0.4$–$0.7$ on $10\times10$, with the Fig. 13 maps and a size control; [selected stationary points](sublattice/README.md) | Fig. 12 reproduced within the stroke width of the raster panels as the lowest-$\Omega$ branch on the published sampling grid; the transition is first order. Fig. 13 colour-bar bottoms agree; the tops lie below the computed maxima. One two-sublattice family; raster digitization only. |
| 14 | [Tangent-space excitations](tangent/README.md): linearized flow, projected Hamiltonian and quasiparticle energies from the existing equations of motion; [dressed bond against exact levels](tangent/hop0.6/bond.pdf) | Fig. 14 is a schematic, not data. One electron, one oscillator: lowest gap within 0.4% ($t=0.6$) and 1.8% ($t=0.2$) for $g\le2$; the third and fourth modes are not the third and fourth exact levels beyond $g\approx0.5$. Eq. (14) of the paper is the projected Hamiltonian, not the linearized flow. Pure states only. |

## Shi, Demler & Cirac, [finite temperature](https://arxiv.org/abs/1912.11907)

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| 1 | [Six reoptimized CDW–SC intervals](response/CHARGE.md) and [local checkerboard stiffness](response/charge.pdf) on $50\times50$ | [Three boundary criteria on 68 temperature cuts](coexistence/boundaries/README.md) with [overlay](coexistence/boundaries/fig1.pdf): the blue stroke is the sign change of $\mu(0.60)-\mu(0.59)$ within $0.005$ in $g/t$, not the end of the common tangent, which lies up to $0.53$ lower. The red stroke lies $0.008$–$0.023$ above the uniform pairing temperature. [Unrestricted real-space states at fixed filling](domains/README.md) on $8\times8$ to $32\times32$ with [maps](domains/domains.pdf): CDW and SC domains as in Fig. 1(b), $0.022$ and $0.008$ below the uniform state on $20\times20$; domain shape not determined, and the pair amplitude reaches $0.28$ against a published colour bar near $0.35$. |
| 2 | [BCS, projected free-energy flow and ITVM](shi_bcs/README.md), [figure](shi_bcs/fig2.pdf) and [data](shi_bcs/fig2.csv) | Compared to published points. Gap tail near the transition differs from the converged branch even when free energies agree. |
| 3 | [56 uniform points](filling/grid.csv), [34 mixed-order solutions and digitized comparison](coexistence/profile.pdf) and [independent flow](holstein/README.md) | [363 temperature roots and control paths](temperature/README.md) with [778 published points](temperature/comparison.pdf) and [implicit response](response/README.md). The small staggered gap at $g/t=4.3$ is not recovered; the plotted response fits a finite increment better than a derivative. |

## Knörzer et al., [trapped-ion spin–Holstein systems](https://arxiv.org/abs/2108.13730v2)

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| 1, S1–S2 | [48-site modes, exchange and couplings](ions/README.md), [panels](ions/free.pdf) | Diagnostic conventions shown separately; the plotted frequency scale is not explained by the literal S13 frequencies. |
| 2, S3 | [Paired Jordan–Wigner strings by one Pfaffian](ions/README.md#jordanwigner-strings-in-paired-states); [optimized Slater and paired states on 48 sites](ions/README.md#ground-states) against [digitized S3 energies](ions/s3.csv) | Stiff chain at strong coupling agrees within one pixel. At $F_z\le2.8$ our energy lies below both published curves. The soft chain is $0.03$ above the published NGS, unexplained. Phase boundaries only as one crossing at $N=24$, $48$ and $96$ (4.62 and 2.68 against the quoted 4.5 and 2.6); no scan to 400 sites. |
| 3, S4–S5 | [Textures, phonon numbers and structure factors of the optimized states](ions/ground.pdf) | Three of four printed DMRG phonon numbers are reproduced; $(F_z,\xi)=(1.2,-2.1)$ and S5(a) are not. DMRG values are quoted from the paper; none were computed. |
| S6 | — | Domain-wall widths and their size scaling are not computed. |

## Guaita et al., [Gaussian TDVP for the Bose–Hubbard model](https://arxiv.org/abs/1907.04837)

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| 1, 4 | [Ground-state energies and fixed-$n=1$ Higgs gap](bose_hubbard/README.md) ([Fig. 1](bose_hubbard/fig1_ground_energy.pdf), [Fig. 4](bose_hubbard/fig4_higgs_gap.pdf)) via canonical fixed-density $O(N)$ Bloch solver across 1D ($N=101$–$1001$) and 2D ($11^2$–$101^2$) | Fig. 1 variational ordering ($E_{\mathrm{coh}} > E_g > E_{\mathrm{Bog}}$) and inset anchor ($U=1, \mu=4$: $-18, -19.2629, -19.5640$) match. In Fig. 4, the exact normalized $k=0$ TDVP eigenvalue at 1D $N=101, 1/U=5000$ is $0.6693$ (continuum edge $2E_0/U = 0.5406$, Eq. (15) asymptote $0.5411$), whereas the paper's Appendix E drops the $1/\sqrt{2}$ self-paired $q=0$ normalization factor and plateaus near $0.7807$; both exact curves are plotted. |
| 2–3, 5–8 | [$O(N)$ $5\times 5$ secular dispersion, 3-moment Woodbury spectral functions, and $h$-skew Krylov Beliaev survival](bose_hubbard/dispersion_and_spectra.py) ([Figs. 2–3](bose_hubbard/fig2_3_dispersion.pdf), [Figs. 5–6](bose_hubbard/fig5_6_spectra.pdf), [Figs. 7–8](bose_hubbard/fig7_8_merge_beliaev.pdf)) up to 3D $41^3 = 68{,}921$ sites, plus [finite-$T$ thermal Landau scattering](bose_hubbard/fig_thermal_extension.pdf) | All 1D/2D/3D dispersions, Goldstone–continuum merging at $U=0.01$ ($2\pi k/N \in [0.271\pi, 0.711\pi]$), and real-time Beliaev damping ($t\in[0,500]$, verified to $2\times 10^{-13}$ against exact $504\times 504$ BdG diagonalization) are reproduced. In Fig. 6, $\chi_{nn}(k=0,z) \equiv 0$ identically by global $\mathrm{U}(1)$ Ward identity ($<4.3\times 10^{-13}$ at $41^3$); we plot $Z_0^{\mathrm{kinetic}}(\omega)$ alongside $Z_{k_1}^{\mathrm{density}}(\omega)$ and annotate the exact $k=0$ Ward bound. |

## Hackl et al., [variational geometry of closed quantum systems](https://arxiv.org/abs/2004.01015)

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| 4 (Ex. 20) | [Non-Kähler Lagrangian, McLachlan, and energy-constrained McLachlan dynamics](geometry/README.md) ([phase portraits](geometry/fig4_principles.pdf), [diagnostics & Berry phase](geometry/fig4_diagnostics.pdf)) with independent 256-dim Fock-space audit | `flowngs.geometry.project_flow` matches exact closed-form $e^{t K_1}, e^{t K_2}$ to $1.5\times 10^{-13}$ and Fock space to $10^{-10}$–$10^{-16}$. Documents six verified errata in `2004.01015` (including swapped Lagrangian/McLachlan labels in Eqs. (274)–(275) and `figure4.pdf`, $\phi\leftrightarrow 2\phi$, $r\to -r$, $P_{\mathrm{obs}}$ vs $P_{\mathrm{orth}}$, and $\sinh(2\phi)\to\sinh(2r)$ in Eq. (277)). |
| Sec. IV.B–C | [4D partially Kähler 3-way divergence (`lagrangian` vs `mclachlan` vs `kahlerized`) and tangent/projected/quasiparticle spectra + $\chi_{xx}(z)$](geometry/kahlerized_and_modes.pdf) | Independent extension illustrating nontrivial `kahlerized` dynamics (which freezes on 2D Fig. 4), $\mathrm{GL}(4)$ coordinate invariance, and weak-kick real-time verification of `flow_susceptibility`. |

## Schindler et al., [Quantum Sherrington–Kirkpatrick model](https://arxiv.org/abs/2204.02923) & Guaita et al., [generalized coherent states](https://arxiv.org/abs/2012.12162)

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| 1–5, S1 | [Pole-free Chart B Schur natural-gradient solver and spin-1 Monte Carlo Rényi-2 estimator](qsk/README.md) ([Fig. 1](qsk/fig1_energy.pdf), [Fig. 2](qsk/fig2_chi_sg.pdf), [Figs. 3–4](qsk/fig3_4_entropy.pdf), [Fig. 5, S1 & thermal Chart B](qsk/fig5_finite_h_and_thermal.pdf)) across $N=8$–$200$, plus [GPU Slurm script](qsk/submit_tqo.slurm) | Reproduces $5.8\times$–$6.8\times$ energy-error reduction at $N=8,12$, PT2 energy gain $(E_{\mathrm{CS}}-E_{\mathrm{GCS}})/N \to J^2/(8g)$ to $N=100$, shift of $\chi_{\mathrm{sg}}/N$ kink from $g_c^{\mathrm{CS}}=2J$ to $g_c^{\mathrm{GCS}}\approx 1.5J$, $C(N)$ peak sharpening, finite-$h$ crossover, $M_x$, and bonus Fixed-Ancilla Thermal Chart B ($F_{\mathrm{ED}}\le F_{\mathrm{TB}}\le F_{\mathrm{CS}}$ on all 432 solves). Local CPU run uses $N\le 100$ for QSK (64–8 realizations) and $N\le 200$ for random WGS; full $N=200$, 1000-sample sweeps require GPU (`submit_tqo.slurm`). Documents the random WGS variance discrepancy: plotted Fig. 3 bottom matches GOE $\mathrm{Var}=1/(2N)$ ($C=0.0874$ bits/spin) rather than text Eq. (534) $\mathrm{Var}=1/N$ ($C=0.1691$); both ensembles are reported. (`2012.12162` is purely analytical with no numerical data figures.) |

## Sala et al., [1+1D U(1) and SU(2) lattice gauge theories](https://arxiv.org/abs/1805.05190) ([Lattice 2018](https://arxiv.org/abs/1811.04899))

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| Table I, 1–6 | [U(1) Schwinger & two-charge parity-decoupled SU(2) LGT](lgt/README.md) ([Fig. 1](lgt/fig1_u1_potential.pdf), [Figs. 2–3](lgt/fig2_3_u1_dynamics.pdf), [Fig. 4](lgt/fig4_su2_static.pdf), [Fig. 5](lgt/fig5_su2_correlations.pdf), [Fig. 6](lgt/fig6_su2_dynamics.pdf)) via `Schwinger1D`, `SU2Gauge1D`, and `models.lgt` | All 6 rows of Table I ($N=40$ SU(2) vacuum) match published Gaussian energies to 4–5 digits (`-64.25595` vs `-64.2559` through `-36.11396` vs `-36.1139`). U(1) static potential runs up to $N=640$ ($x=400$), Figs. 2–3 & Fig. 6 run at full $N=100, t\in[0,30]$ (Fig. 3d $\max|\langle L_n\rangle|=1.3493$ vs `1.35`; Fig. 5 $\sum C_{\mathrm{dyn}}^\alpha=-0.750000$). MPS comparison curves are quoted anchors from `1805.05190`, not recomputed. |

## Ashida / Wei / Shi et al., parity-decoupled quantum impurities ([1801.05825](https://arxiv.org/abs/1801.05825), [1802.03861](https://arxiv.org/abs/1802.03861), [2501.05562](https://arxiv.org/abs/2501.05562), [1904.00932](https://arxiv.org/abs/1904.00932))

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| Kondo QPT, quench, SC-YSR & Anderson | [Normal Kondo, superconducting-bath YSR, and pure Anderson](parity_impurity/README.md) ([QPT & Bethe Ansatz](parity_impurity/fig1_kondo_qpt_and_bethe.pdf), [quench & crossover](parity_impurity/fig2_kondo_quench.pdf), [1D/2-lead SC YSR & $\pi$-shift](parity_impurity/fig3_sc_kondo_ysr.pdf), [Anderson correlations & spectrum](parity_impurity/fig4_anderson_parity.pdf)) via `SpinParityDecoupling`, `AndersonParity`, and `models.kondo_parity` | 1D chains use $L=61\text{--}100$ (vs $L=200\text{--}400$ in papers) and 1D SC $N=61\text{--}71$ (2D $41\times 41$ and moving-polaron $g>0$ THz-STM are not run). Reproduces anisotropic QPT anchors, $\Sigma_\chi = -0.749$, Bethe Ansatz $m(h_z/T_K)$, easy-plane dip `-0.2054` at $t=1.50$, SC global $\pi$-shift & dual $\pi/0$ junction, and Anderson 3-peak Kondo spectrum; documents lower-energy $\pi$-kink soliton singlet at $U=3.2$ vs `2501`'s reflection-even branch. |

## Christianen, Cirac & Schmidt, continuum Bose polarons & Efimov physics ([2108.03175](https://arxiv.org/abs/2108.03175), [2306.09075](https://arxiv.org/abs/2306.09075))

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| Table I, 2–4, 6–9 (`2108`); 9–12 (`2306`) | [Spherical-wave LLP Bose polaron, Efimov clusters & Landau phase diagram](bose_polaron/README.md) ([Table I & clusters](bose_polaron/fig1_efimov_and_clusters.pdf), [Li–Cs phase maps](bose_polaron/fig2_polaron_phase_map.pdf), [cuts & Li–Na](bose_polaron/fig3_polaron_cuts_and_lina.pdf), [beyond-Bogoliubov Landau model](bose_polaron/fig4_beyond_bogoliubov_phase.pdf)) via `models.bose_polaron` | All 6 atomic species of `2108.03175` Table I match to `0.07%–0.70%` (`Er -5.197`, `Cs -5.685`, `Rb -6.904`, `K -11.115`, `Na -18.948`, `7Li -134.06`). `2306.09075` reproduces the Sec. 6 analytical Landau phase diagram (critical endpoint `(0.837, -0.102)` vs `~(0.85, -0.100)`, documenting 3 TeX typos); full multi-Gaussian-basis beyond-Bogoliubov 4-center $V_{BB}$ runs (`2306` Figs. 1–8) are not included. |

## Ashida et al., bosonic Kondo / Rydberg central spin ([1905.08523](https://arxiv.org/abs/1905.08523), [1905.09615](https://arxiv.org/abs/1905.09615))

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| App. Fig. 1, Figs. 1–5 | [Rydberg $^{87}\mathrm{Rb}(87s)$ bath, Ramsey spectra, $\sqrt{\rho}$ scaling & $m\to\infty$ MC](boson_kondo/README.md) ([bath & Ramsey](boson_kondo/fig1_rydberg_bath_and_ramsey.pdf), [mobile vs static MC](boson_kondo/fig2_mobile_vs_static.pdf), [autocorrelation & scaling](boson_kondo/fig3_autocorr_and_scaling.pdf), [Fock ED & App. A ground state](boson_kondo/fig4_validation_and_ground.pdf)) via `BosonParityDecoupling`, `BosonKet`, and `models.boson_kondo` | Bound states `(-21.41, -13.70, -3.77)` kHz match `(-21.5, -13.1, -3.8)` kHz; static $m\to\infty$ plateaus `0.128, 0.254, 0.524` match `0.11, 0.25, 0.52`; XXZ/SU(2) precession slope ratio `1.441` matches $\sqrt{2}$. Uses $N_b=28$ modes (vs 80) and analytical O'Malley $a_{T,S}(k)$ rather than external $e$-Rb phase-shift tables; documents `1905.09615` Eq. (7) factor-of-2 typo and App. C penalty scaling. |

## Dolgirev / Qu et al., 1D & 2D LLP Fermi polarons ([2008.02416](https://arxiv.org/abs/2008.02416), [2209.10998](https://arxiv.org/abs/2209.10998))

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| 1, 3–6, 8 (`2008`); 1–3, 5–6 (`2209`) | [1D McGuire BA, RPA collective mode, Ramsey & 2D polaron–molecule transition](fermi_polaron/README.md) ([1D dispersion & RPA](fermi_polaron/fig1_1d_dispersion_and_rpa.pdf), [1D correlations & Ramsey](fermi_polaron/fig2_1d_correlations_and_ramsey.pdf), [2D crossing & residues](fermi_polaron/fig3_2d_polaron_molecule.pdf), [2D Ramsey & molecular RF](fermi_polaron/fig4_2d_ramsey_rf.pdf)) via `models.fermi_polaron` | 1D dispersion matches exact McGuire Bethe Ansatz to `0.6%–1.0%`; RPA collective peak at `0.720` matches `0.71`; 2D radial equal-mass crossing at `x_c = 2.232` (`E = -0.352 E_F`, $\delta_p = k_F/40$) matches `2.2` (`-0.35 E_F`), catching printed Eq. (13) exchange sign typo; 2D heavy-impurity Cartesian grid uses `k_lam=4 k_F, dp=k_F/6` (`x_c = 1.59` vs `1.37` at finer grid). |

## Wang et al., Hubbard–Holstein NGSED & TD-NGSED ([1910.01792](https://arxiv.org/abs/1910.01792), [2101.03495](https://arxiv.org/abs/2101.03495))

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| 2–3, 5–6, 8–9 (`1910`); 2–5 (`2101`) | [Alternating Lanczos–phonon NGSED & Kählerized TD-NGSED](ngsed/README.md) ([Fock ED & Holstein](ngsed/fig1_validation_and_holstein.pdf), [HH phase diagram](ngsed/fig2_hh_phase_diagram.pdf), [Fig. 5 benchmark & pump dynamics](ngsed/fig3_td_ngsed_pump.pdf)) via `ExactKet`, `WeylLangFirsov`, `geometry.krylov`, and `models.ngsed` | Reproduces `2101.03495` Fig. 5's exact 8-site tilted benchmark ($S(\pi,\pi): 3.558 \to 2.936$), exact 4-mode Fock ED to `< 1e-13`, AFM boundary shift below $u=2\lambda$, and doped light-driven CDW melting (`-41.7%`) + $d$-wave pairing enhancement (`+113%`) with suppressed coherence length. Equilibrium/doped phase maps run on 8-site tilted (plus 10-site check) rather than supercomputer $4\times 4$ ($D > 10^8$). |

## From the original FlowNGS research

[Nonlinear mixed oscillator](coordinates/README.md) · [U(1) plaquette](rotor/README.md) · [Helium-4 pair](helium/README.md). These are independent deterministic checks of specific physical ingredients in the [archive](../research/legacy/README.md), not reruns of legacy neural training.

## Scaling and open work

For $N$ lattice sites the periodic single-cell and folded updates use $O(N\log N)$ work and $O(N)$ storage. The dense real-space calculation uses $O(N^3)$ work per iteration. The current all-interval ion string calculation takes $O(N^5)$ work. These are algorithmic estimates, not GPU benchmarks. The 400-site ion scan needs nested Pfaffian updates, a method gap and not a matter of allocating more compute. The [open Ising cross-check](ising/README.md) is independent of these three papers.
