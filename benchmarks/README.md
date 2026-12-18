<!-- Generated from docs/benchmarks/comparisons.yml by docs/scripts/benchmark_pages.py -->

# Reproducing the papers

The [paper index](https://sirui-lu.com/gaussianx/benchmarks/#paper-coverage) covers 44 papers, including two theory references. Figure and table numbers follow the cited arXiv version. Some linked plots combine several published panels or include independent checks.

## Reproduction criteria

The [reproduction protocol](../docs/benchmarks/protocol.md) explains how to compare one result, test a plausible alternative and report what remains **Open**. The two optional scores describe **severity** (how much changes) and **confidence** (how clear the difference is). Both run from 1 to 5.

**◐ Partial comparison** means that some part of the calculation differs from the paper. Check the system size, basis and sampling before comparing curves. A small residual tells you the solver found a nearly stationary state. It may still miss the ground state.

[Browse the notes](https://sirui-lu.com/gaussianx/benchmarks/#reproduction-notes), see the [Reproduction queue](TODO.md) or run `python benchmarks/methods/check_reproduction.py` to try the examples.

## Run a benchmark

For a first check, follow [one state in imaginary and real time](methods/compare.py). The energy should fall in imaginary time and stay constant in real time. Run from the repository root with Python 3.14.

```sh
uv pip install -e '.[benchmarks]'
.venv/bin/python benchmarks/methods/compare.py
```

<details markdown="1">
<summary>How can I check a result independently?</summary>

To extract points from a published plot, install `.[digitize]`. If the source already provides numbers, compare directly. The [repulsive Hubbard example](hubbard/README.md) distinguishes replaying six published NeuralHubbard measurements from optimizing a new trial state.

You can also [carry one calculation across models](reuse/README.md). Follow a [Holstein state](reuse/study_a_holstein.pdf) into a response calculation, or apply the same transformation to [different spin systems](reuse/study_b_spins.pdf). The [comparison plots](reuse/comparisons.pdf) show where independent calculations agree.

To isolate a discrepancy in a transformed state, check the [conditional displacement](moving_frame/README.md) on its own. For a fermionic overlap, [compare Fermix with PFAPACK](pfaffian/README.md) before testing [local determinant and Pfaffian updates](pfaffian/UPDATES.md).

</details>

## Shi, Demler & Cirac, [non-Gaussian states](https://arxiv.org/abs/1707.05902v1)

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| 1–4 | [Holstein and SSH](polaron/README.md): Newton-certified stationary sectors at 50 sites, [point-by-point comparison with the digitized panels](polaron/published/README.md) and [figure](polaron/published/comparison.pdf), [perturbative limits](polaron/limits.py) | 445 of 485 digitized points lie within the reading allowance with zero fitted parameters; finite-size control runs at 25 and 100 sites. Disagreements: for SSH $g=2$ the printed curve follows a higher-energy stationary branch for $1.45<k<1.95$; Fig. 1(d) at $g=1.375$; and the steepest profile vertices. For SSH $g=1$, the continuous minimum lies at $k^*=0.8219$ and the lowest ring momentum is $2\pi\cdot7/50=0.88$. At $g\ge1.5$, both calculation and print lie 0.13–0.24 above second-order strong coupling. |
| 5 | [Return amplitudes](overlap/README.md), [two-time Gram matrices and controls](overlap/GRAM.md) and [all four published parameters at $N=50$](overlap/fig5/README.md) with an undamped window to $Tt_0=100$ | All 14 printed features lie within their frequency allowances. Peak heights and widths differ because the published window function and normalization remain unidentified. The matrix of returns has negative eigenvalues in all four cases (strong SSH: $-0.20$ per sample), which are retained unclipped. The non-negative Gram spectrum is kept as a separate observable. |
| 6–7 | [Real-space quench maps](polaron/quench/README.md) at 50 sites to $t=100$ for the four published momenta, [figure](polaron/quench/maps.pdf) | Variance maxima match the printed color-bar limits within reading tolerance. The printed mean panels show half of $\langle x\rangle$ and $\langle p\rangle$. Printed 7(a), labeled $k=0$, shows the $k=0.88$ data. Printed variance minima lie 0.03–0.10 above the computed values (cause unidentified). |
| 8–10 | [200-mode impurity](impurity/README.md): 550 fixed points, imaginary-time histories, [comparison with the digitized panels](impurity/published.pdf), conditional Kondo density | $N_\perp$ is defined by [Eq. (115)][phonon.eq115] as an ansatz property. Flow and fixed point agree to $10^{-12}$. The drawn Fig. 8(c) matches a vacuum flow stopped near $\tau\approx500$ (inferred), up to 19% above the converged $m_x$. The bound $1.5\times10^{-2}$ is exceeded by 1.8%. Fig. 10(b), (c) carry an unidentified constant offset of $1.3\times10^{-4}$. Fig. 9 is compared visually. |
| 11 | [Quenches](impurity/quench.py) with every candidate label, [step, bath-size, crossover and recurrence tables](impurity/quench/) | Panel (c) matches the text value $\alpha=1$ at $\Delta=0.01$ (the caption prints 1.2). The drawn $N_\perp$ is 100 times [Eq. (115)][phonon.eq115]. Panels (d), (e) equal the $J_\perp=0$ response. The crossover time of (f) grows proportionally to bath size (96 at $N_b=200$, 1090 at 1600) and remains unconverged in bath size. |
| 12–13 | [Zero-temperature $\mu$ scans](sublattice/scans/README.md) of the SC and checkerboard branches for $g/\omega_0=0.4$–$0.7$ on $10\times10$, with the Fig. 13 maps and a size control; [selected stationary points](sublattice/README.md) | Fig. 12 is reproduced within the stroke width of the raster panels as the lowest-$\Omega$ branch on the published sampling grid; the transition is first order. Fig. 13 color-bar bottoms agree, while the published tops lie below the computed maxima. Restricted to one two-sublattice family and compared against raster digitization. |
| [14][phonon.fig14] (schematic) | [Independent tangent-space check](tangent/README.md) using the linearized flow, projected Hamiltonian and quasiparticle energies. [Dressed bond against exact levels](tangent/hop0.6/bond.pdf) | The paper illustrates the tangent plane. In the [one-electron, one-oscillator check](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/shi_2018_ngs/#tangent-space-excitations), the lowest gap agrees with exact diagonalization within 0.42% ($t=0.6$) and 1.8% ($t=0.2$) for $g\le2$. The third and fourth variational modes depart from the third and fourth exact levels beyond $g\approx0.5$. [Eq. (14)][phonon.eq14] of the paper gives the projected Hamiltonian, whereas tangent dynamics follow the linearized flow. Restricted to pure states. |

## Shi, Demler & Cirac, [finite temperature](https://arxiv.org/abs/1912.11907)

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| 1 | [Six reoptimized CDW–SC intervals](response/CHARGE.md) and [local checkerboard stiffness](response/charge.pdf) on $50\times50$ | [Three boundary criteria on 68 temperature cuts](coexistence/boundaries/README.md) with [overlay](coexistence/boundaries/fig1.pdf): the blue stroke tracks the sign change of $\mu(0.60)-\mu(0.59)$ within $0.005$ in $g/t$, whereas the common-tangent endpoint lies up to $0.53$ lower. The red stroke lies $0.008$–$0.023$ above the uniform pairing temperature. [Unrestricted real-space states at fixed filling](domains/README.md) on $8\times8$ to $32\times32$ with [maps](domains/domains.pdf): CDW and SC domains match Fig. 1(b), lying $0.022$ and $0.008$ below the uniform state on $20\times20$; candidate domain shapes are near-degenerate, and the dressed pair amplitude reaches $0.28$ against a published color bar near $0.35$. |
| 2 | [BCS, projected free-energy flow and ITVM](shi_bcs/README.md), [figure](shi_bcs/fig2.pdf) and [data](shi_bcs/fig2.csv) | Compared to published points. The gap tail near the transition differs from the converged branch even when free energies agree. |
| 3 | [56 uniform points](filling/grid.csv), [34 mixed-order solutions and digitized comparison](coexistence/profile.pdf) and [independent flow](holstein/README.md) | [363 temperature roots and control paths](temperature/README.md) with [778 published points](temperature/comparison.pdf) and [implicit response](response/README.md). The small staggered gap at $g/t=4.3$ is absent from our converged branch, and the plotted response fits a finite increment more closely than a derivative. |

## Knörzer et al., [trapped-ion spin–Holstein systems](https://arxiv.org/abs/2108.13730v2)

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| 1, S1–S2 | [48-site modes, exchange and couplings](ions/README.md), [panels](ions/free.pdf) | [Eq. (S13)][trapped-ions.eqs13] gives 91.67 at $\xi=3$. The plotted endpoint is about 4,200. Squaring the frequencies with the transverse coefficient from [Eq. (S4)][trapped-ions.eqs4] gives 4,202 and matches the other three endpoints. This interpretation of Fig. 1(b) is inferred. |
| 2, S3 | [Paired Jordan–Wigner strings by one Pfaffian](ions/README.md#jordanwigner-strings-in-paired-states); [optimized Slater and paired states on 48 sites](ions/README.md#ground-states) against [digitized S3 energies](ions/s3.csv) | **◐ Fig. 2 uses 32 ions with checks at 48.** The stiff chain at strong coupling agrees within one pixel. At $F_z\le2.8$, our energy lies below both published curves. The soft chain lies $0.03$ above the published NGS energy (cause unidentified). Phase boundaries are located via single crossings at $N=24$, $48$, and $96$ (4.62 and 2.68 versus the quoted 4.5 and 2.6), stopping at $N=96$ (a 400-site scan remains open). |
| 3, S4–S5 | [Textures, phonon numbers and structure factors of the optimized states](ions/ground.pdf) | Three of four printed DMRG phonon numbers match; $(F_z,\xi)=(1.2,-2.1)$ and S5(a) differ. DMRG reference values are quoted directly from the paper. |
| S6 | [Domain-wall widths and scaling ($N = 32, 48, 64, 96$, $\xi = 3, \nu = 1/2$)](ions/compute_figS6_and_fig2.py) ([CSV](ions/s6_domain_wall.csv), [Fig. S6](ions/figS6_2108_domain_wall.pdf)) | **◐ The domain-wall scan stops at 96 ions.** Reports both literal $W_{z,\mathrm{S46}}$ and $\sqrt{W_{z,\mathrm{S46}}}$ up to $N = 96$ ($\sqrt{W_z} = 2.99 \to 0.72$ at $F_z = 8$). Reaching $N = 400$ needs nested Pfaffian updates below $O(N^5)$. |

## Guaita et al., [Gaussian TDVP for the Bose–Hubbard model](https://arxiv.org/abs/1907.04837)

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| 1, 4 | [Ground-state energies and fixed-$n=1$ Higgs gap](bose_hubbard/README.md) ([Fig. 1](bose_hubbard/fig1_ground_energy.pdf), [Fig. 4](bose_hubbard/fig4_higgs_gap.pdf)) via canonical fixed-density $O(N)$ Bloch solver across 1D ($N=101$–$1001$) and 2D ($11^2$–$101^2$) | Fig. 1 variational ordering ($E_{\mathrm{coh}} > E_g > E_{\mathrm{Bog}}$) and inset anchor ($U=1, \mu=4$: $-18, -19.2629, -19.5640$) match. In Fig. 4, the exact normalized $k=0$ TDVP eigenvalue at 1D $N=101, 1/U=5000$ is $0.6693$ (continuum edge $2E_0/U = 0.5406$, [Eq. (15)][bose-hubbard.eq15] asymptote $0.5411$), whereas the paper's Appendix E drops the $1/\sqrt{2}$ self-paired $q=0$ normalization factor and plateaus near $0.7807$; both exact curves are plotted. |
| 2–3, 5–8 | [$O(N)$ $5\times 5$ secular dispersion, 3-moment Woodbury spectral functions, and $h$-skew Krylov Beliaev survival](bose_hubbard/dispersion_and_spectra.py) ([Figs. 2–3](bose_hubbard/fig2_3_dispersion.pdf), [Figs. 5–6](bose_hubbard/fig5_6_spectra.pdf), [Figs. 7–8](bose_hubbard/fig7_8_merge_beliaev.pdf)) up to 3D $41^3 = 68{,}921$ sites, plus [finite-$T$ thermal Landau scattering](bose_hubbard/fig_thermal_extension.pdf) | All 1D/2D/3D dispersions, Goldstone–continuum merging at $U=0.01$ ($2\pi k/N \in [0.271\pi, 0.711\pi]$), and real-time Beliaev damping ($t\in[0,500]$, verified to $2\times 10^{-13}$ against exact $504\times 504$ BdG diagonalization) are reproduced. In Fig. 6, $\chi_{nn}(k=0,z) \equiv 0$ identically by global $\mathrm{U}(1)$ Ward identity ($<4.3\times 10^{-13}$ at $41^3$); we plot $Z_0^{\mathrm{kinetic}}(\omega)$ alongside $Z_{k_1}^{\mathrm{density}}(\omega)$ and annotate the exact $k=0$ Ward bound. |

## Wang, Guo, Yi & Shi, [self-bound dipolar BEC droplets](https://arxiv.org/abs/2002.11298)

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| 1–6 | [Cylindrical QDHT + DVR dipolar BEC Gaussian-state theory (`models.dipolar_bec`): exact FFT PND, 315-point $(\varepsilon_{\mathrm{dd}}, N)$ EG/SBG/SBL phase diagram, $^{162}\mathrm{Dy}$ $N_c(a_s)$ vs 2D eGPE, NPSM contours, and hollow gas-shell profiles](dipolar_bec/README.md) ([reproduce_2002_11298.py](dipolar_bec/reproduce_2002_11298.py)) via `models.dipolar_bec`, `quadrature.QuadratureGrid`, and `minimizers.lbfgs` | Full 6-figure run on Apple M1 Ultra CPU (`OMP_NUM_THREADS=2`, `1196.2 s`, `--plot-only` `6.9 s`). Matches $^{162}\mathrm{Dy}$ $N_c(a_s)$ to `0.1%–3.6%`, $(2.40, 1000)$ energies per atom (`0.427, 1.766, 0.732` vs `0.42, 1.73, 0.72` $\mu\mathrm{K}$), and Schmitt $^{164}\mathrm{Dy}$ triangles. The squeezing sign in [Eq. (7)][droplet.eq7] gives $\sigma_N=431.2$. To recover the [Fig. 1][droplet.fig1] peak, reverse the sign and use $\sqrt{N_c}\,\alpha_j$ for the coherent amplitude in [Eq. (9)][droplet.eq9]. The plotted relative counts are fractions. |

## Hackl et al., [variational geometry of closed quantum systems](https://arxiv.org/abs/2004.01015)

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| 4 (Ex. 20) | [Non-Kähler Lagrangian, McLachlan, and energy-constrained McLachlan dynamics](geometry/README.md) ([phase portraits](geometry/fig4_principles.pdf), [diagnostics & Berry phase](geometry/fig4_diagnostics.pdf)) with independent 256-dim Fock-space audit | `gaussianx.geometry.project_flow` matches exact closed-form $e^{t K_1}, e^{t K_2}$ to $1.5\times 10^{-13}$ and Fock space to $10^{-10}$–$10^{-16}$. Compares six differences in `2004.01015` (including swapped Lagrangian/McLachlan labels in Eqs. [(274)][geometry.eq274]–[(275)][geometry.eq275] and `figure4.pdf`, $\phi\leftrightarrow 2\phi$, $r\to -r$, $P_{\mathrm{obs}}$ vs $P_{\mathrm{orth}}$, and $\sinh(2\phi)\to\sinh(2r)$ in [Eq. (277)][geometry.eq277]). |
| Sec. IV.B–C | [4D partially Kähler 3-way divergence (`lagrangian` vs `mclachlan` vs `kahlerized`) and tangent/projected/quasiparticle spectra + $\chi_{xx}(z)$](geometry/kahlerized_and_modes.pdf) | Independent extension illustrating nontrivial `kahlerized` dynamics (which freezes on 2D Fig. 4), $\mathrm{GL}(4)$ coordinate invariance, and weak-kick real-time verification of `flow_susceptibility`. |

## Windt, Jahn, Eisert & Hackl, [local optimization on pure Gaussian state manifolds](https://arxiv.org/abs/2009.11884)

| Tables / Benchmarks | Reproducible calculations | Limit of the comparison |
|---|---|---|
| Tables V–VI & `GaussianOptimizationExamples.nb` | [Conjecture 1 exact Fock vs. Gaussian EoP, all 90 Table VI Klein–Gordon & critical Ising entries, CoP, and Cayley GD vs. `RiemannianCG` traces](gaussian_purification/README.md) ([Table V](gaussian_purification/repro_2009_table5_conjecture1.pdf), [Table VI](gaussian_purification/repro_2009_table6_conjecture2.pdf), [CoP & convergence](gaussian_purification/repro_2009_cop_and_convergence.pdf)) via `observable.purification` and `models.gaussian_purification` | Runs on Apple M1 Ultra CPU (`OMP_NUM_THREADS=2`) in `94.3 s` total (`86.1 s` compute). Matches all 5 Table V Gaussian entries to `4.93e-9` and exact Fock non-Gaussian EoP to `5.95e-15` (flagging the `XYoddcmRes` phase-factor difference in Table V and verifying Conjecture 1 on the true even-parity critical Ising ground state to `7.60e-15`). Matches all 90 Table VI entries to `4.76e-8` (Klein–Gordon) and `8.68e-7` (Ising, strictly equal or lower on all 45 cells). Matches all 4 ancillary notebook EoP/CoP benchmarks. [Table IV][purification.tableiv] and `GOCoPFerm` differ by a factor of $1/\sqrt{2}$ from [Eq. (180)][purification.eq180]. |

## Schindler et al., [Quantum Sherrington–Kirkpatrick model](https://arxiv.org/abs/2204.02923) & Guaita et al., [generalized coherent states](https://arxiv.org/abs/2012.12162)

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| Schindler et al. · [1][spins.2204-fig1]–[6][spins.2204-fig6] | [Pole-free Chart B Schur natural-gradient solver and spin-1 Monte Carlo Rényi-2 estimator](qsk/README.md) ([Fig. 1](qsk/fig1_energy.pdf), [Fig. 2](qsk/fig2_chi_sg.pdf), [Figs. 3–4](qsk/fig3_4_entropy.pdf), [field, magnetization and thermal checks](qsk/fig5_finite_h_and_thermal.pdf)) across $N=8$–$200$. The last plot compares (a) with [Fig. 5][spins.2204-fig5] and (b) with [Fig. 6][spins.2204-fig6]. Panels (c–d) test the thermal extension. [GPU Slurm script](qsk/submit_slurm.sh) | **◐ Fig. 5 uses 50 of 150 spins. Exact comparisons in Figs. 1 and 6 stop at 12 spins.** Larger runs use `N=20, 30, 50, 100, 200`, `1000` disorder realizations and `16,384` spin-1 MC samples on an AMD Instinct MI300A APU in `6,426.9 s`. The calculation reproduces $6.3\times$–$6.6\times$ energy-error reduction at $N=8,12$ (`200` samples), PT2 energy gain $(E_{\mathrm{CS}}-E_{\mathrm{GCS}})/N \to 0.04155$ at $N=100$ (within $0.7\%$ of PT2), shift of the $N=200$ $\chi_{\mathrm{sg}}/N$ kink from $g_c^{\mathrm{CS}}=2J$ to $g_c^{\mathrm{GCS}}\approx 1.5J$, $C(N)$ peak sharpening up to $N=200$ ($g=1.20\to 1.45J$), finite-$h$ crossover ($N=50$, `1000` samples), $M_x$, and bonus Fixed-Ancilla Thermal Chart B ($F_{\mathrm{ED}}\le F_{\mathrm{TB}}\le F_{\mathrm{CS}}$ on all `1,152` solves). [Eq. (21)][spins.2204-eq21] gives $\mathrm{Var}=1/N$ ($C=0.1691$). The lower panel of [Fig. 3][spins.2204-fig3] is consistent across four sizes with an inferred variance $1/(2N)$ ($C=0.0874$ bits/spin). Both ensembles are shown. (`2012.12162` is purely analytical and contains closed-form results only.) |

## Sala et al., [1+1D U(1) and SU(2) lattice gauge theories](https://arxiv.org/abs/1805.05190) ([Lattice 2018](https://arxiv.org/abs/1811.04899))

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| Table I and Figs. 1–6 (`1805.05190`) | [U(1) Schwinger & two-charge parity-decoupled SU(2) LGT](lgt/README.md) ([Fig. 1](lgt/fig1_u1_potential.pdf), [Figs. 2–3](lgt/fig2_3_u1_dynamics.pdf), [Fig. 4](lgt/fig4_su2_static.pdf), [Fig. 5](lgt/fig5_su2_correlations.pdf), [Fig. 6](lgt/fig6_su2_dynamics.pdf)) via `Schwinger1D`, `SU2Gauge1D`, and `models.lgt` | All 6 rows of Table I ($N=40$ SU(2) vacuum) match published Gaussian energies to 4–5 digits (`-64.25595` vs `-64.2559` through `-36.11396` vs `-36.1139`). U(1) static potential runs up to $N=640$ ($x=400$), Figs. 2–3 & Fig. 6 run at full $N=100, t\in[0,30]$ (Fig. 3d $\max\lvert\langle L_n\rangle\rvert=1.3493$ vs `1.35`; Fig. 5 $\sum C_{\mathrm{dyn}}^\alpha=-0.750000$). MPS comparison curves are quoted directly from `1805.05190`. |

<a id="ashida-wei-shi-et-al-parity-decoupled-quantum-impurities-180105825-180203861-250105562-190400932"></a>

## Ashida / Wei / Shi / Mochida et al., parity-decoupled quantum impurities ([1801.05825](https://arxiv.org/abs/1801.05825), [1802.03861](https://arxiv.org/abs/1802.03861), [2501.05562](https://arxiv.org/abs/2501.05562), [1904.00932](https://arxiv.org/abs/1904.00932), [2404.14148](https://arxiv.org/abs/2404.14148))

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| Kondo transition and quench (`1801`, `1802`), Anderson correlations (`1904`) | [Kondo QPT & Bethe Ansatz](parity_impurity/fig1_kondo_qpt_and_bethe.pdf), [quench & crossover](parity_impurity/fig2_kondo_quench.pdf), and [pure Anderson correlations & spectrum](parity_impurity/fig4_anderson_parity.pdf) via `SpinParityDecoupling`, `AndersonParity`, and `models.kondo_parity` ([notes](parity_impurity/README.md)) | **◐ Ashida et al. used $L=400$ in the PRL.** The equilibrium checks use $L=200$ (401 unfolded sites on a CPU node: $\Sigma_\chi=-0.749$, $\xi_K\propto e^{1.07/j}$, exact Bethe Ansatz $m(h_z/T_K)$). The quench uses $L=151$ (`1996.5s`, `SU(2) AFM` $m_z(20)=0.0006$, Regime III $\min m_z=-0.2054$, $\max\lvert\Delta E\rvert\le 5.74\times 10^{-5}$). The Anderson checks for Figs. [3][junction.fig3]–[4][junction.fig4] use $N_{\mathrm{bath}}=61$ on the SU(2)-symmetric $m_z=0$ Kondo singlet branch (3-peak spectrum, sum rule `0.9972`). |
| 1D/2D SC-Kondo YSR & two-lead transport (`2501`, `1802`) | [1D/2-lead SC YSR & $\pi$-shift](parity_impurity/fig3_sc_kondo_ysr.pdf), [2D SC-Kondo](parity_impurity/fig5_2d_sc_kondo.pdf), and [two-lead Kondo/SC transport](parity_impurity/fig6_two_lead_transport.pdf) via `SpinParityDecoupling` and `models.kondo_parity` ([notes](parity_impurity/README.md)) | **◐ The PRB transport panels use 32–48 sites per lead.** The 1D superconducting bath uses $N=151$ for [Fig. 1(d)][josephson.fig1] and [Fig. 2(a)][josephson.fig2] of `2501`. The [junction check][josephson.fig5] uses $L_{\mathrm{lead}}=60$ (`458.6s`, $J_c=1.704, 1.911, 2.129, 2.551$, exact $\pi$-shift and $0\text{–}\pi$ junction reversal; documents a lower-energy $\pi$-kink soliton singlet at $U=3.2$ vs `2501`'s reflection-even branch). The 2D equilibrium calculation uses the published $41\times 41$ lattice ($N=1681, 4N=6724$ on an NVIDIA V100 GPU, `6782.3s`: $J_c=1.9314$, $\Delta_{(0,0)}: +0.3279\to -0.0588$, $\max\lvert\Sigma_\chi+3/4\rvert=2.51\times 10^{-4}$). The separate two-lead run uses $L_{\mathrm{lead}}=100$ ($N=200$, 3 GPUs: unitary plateau $G=1.998\,e^2/h$ + reflection at $t_{\mathrm{ref}}\approx 100$, SC Andreev peak $G_{\mathrm{diff}}=2.586\,e^2/h$, AC Josephson $\omega_I=1.179\approx 2V=1.200$). |
| THz Anderson–Holstein (`1904.00932`) | [Vibrating Anderson–Holstein THz-STM](parity_impurity/fig7_anderson_holstein.pdf) via `AndersonParity` and `models.anderson_holstein` ([notes](parity_impurity/README.md)) | **◐ The gallery uses 48–60 vs 100 sites per lead in Figs. 7–11.** A separate run uses $L_{\mathrm{lead}}=80$ on a CPU node (`822.7s`): sharp polaron transition, $10^3\times$ lower energy error than pure Gaussian vs Fock ED, moving vs static $+47.7\%$ error, and pure Gaussian $16\times$ phonon underestimate. |
| Cavity-enhanced Kondo (`2404.14148`) | [Cavity-enhanced Kondo Figs. 2–4](cavity_kondo/README.md) via `models.cavity_kondo` and `SpinParityDecoupling` | Compares Figs. 2–4 and checks the singlet sum rule and 128-dimensional Fock ED (`< 1e-12`). The [Fig. 4 check](methods/check_reproduction.py) supports 122 electrons for the analytical curves after calibrating one point. The caption and variational run use 70. |

## Christianen, Cirac & Schmidt, continuum Bose polarons & Efimov physics ([2108.03175](https://arxiv.org/abs/2108.03175), [2306.09075](https://arxiv.org/abs/2306.09075))

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| Table I, Figs. 2–4, 6–9 (`2108`) and Figs. 1–13 (`2306`) | [Spherical-wave LLP Bose polaron, Efimov clusters, Landau phase diagram & beyond-Bogoliubov CS/GS/DE](bose_polaron/README.md) ([Table I & clusters](bose_polaron/fig1_efimov_and_clusters.pdf), [Li–Cs phase maps](bose_polaron/fig2_polaron_phase_map.pdf), [cuts & Li–Na](bose_polaron/fig3_polaron_cuts_and_lina.pdf), [beyond-Bogoliubov Landau model](bose_polaron/fig4_beyond_bogoliubov_phase.pdf), [full beyond-Bogoliubov CS/GS/DE & zero-density tangent proof](bose_polaron/fig5_beyond_bogoliubov_full.pdf)) via `models.bose_polaron` | All 6 atomic species of `2108.03175` Table I match to `0.07%–0.70%` (`Er -5.197`, `Cs -5.685`, `Rb -6.904`, `K -11.115`, `Na -18.948`, `7Li -134.06`). `2306.09075` reproduces both the Sec. 6 Landau model (`(0.837, -0.102)`, with three factor changes including $S_0$ in [Eq. (44)][bose-polaron.2306-eq44]) and the full finite-range $V_{IB}+V_{BB}$ CS/GS/DE comparison (`n_grid=64, l_max=3` on a CPU node: instability jump, smooth crossover, radial density profiles, and zero-density $T_0\mathcal{M}=\mathcal{H}_1\oplus\mathcal{H}_2$ equivalence verified to `3.8e-14`). |

## Ashida et al., bosonic Kondo / Rydberg central spin ([1905.08523](https://arxiv.org/abs/1905.08523), [1905.09615](https://arxiv.org/abs/1905.09615))

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| PRL Figs. 1–5 (Fig. 1 is schematic)<br>PRA Figs. [1][rydberg.1905b-fig1]–[6][rydberg.1905b-fig6] | [Rydberg $^{87}\mathrm{Rb}(87s)$ bath, Ramsey spectra, $\sqrt{\rho}$ scaling & $m\to\infty$ MC](boson_kondo/README.md) ([bath & Ramsey](boson_kondo/fig1_rydberg_bath_and_ramsey.pdf), [mobile vs static MC](boson_kondo/fig2_mobile_vs_static.pdf), [autocorrelation & scaling](boson_kondo/fig3_autocorr_and_scaling.pdf), [Fock ED & App. A ground state](boson_kondo/fig4_validation_and_ground.pdf)) via `BosonParityDecoupling`, `BosonKet`, and `models.boson_kondo` | **◐ PRL [Fig. 4][rydberg.1905a-fig4] and PRA Figs. [1][rydberg.1905b-fig1] and [3][rydberg.1905b-fig3] use 32 bath modes in the gallery.** The higher-resolution run uses `N_b = 80, N_grid = 1600` (CPU node, 70m24s): bound states `(-21.41, -13.70, -3.76)` kHz match `(-21.5, -13.1, -3.8)` kHz; static $m\to\infty$ plateaus `0.130, 0.252, 0.521` match `0.11, 0.25, 0.52`; XXZ/SU(2) precession slope ratio `1.414` matches $\sqrt{2} = 1.414$ to 4 significant digits; $N_b=2$ RT energy drift is `1.81e-9`. Constructs $a_{T,S}(k)$ analytically via the O'Malley expansion (independent of external $e$-Rb phase-shift tables). For `1905.09615` the transverse exchange in [Eq. (25)][rydberg.1905b-eq25] is twice the value implied by [Eq. (6)][rydberg.1905b-eq6]. The comparison also checks the spin penalty in [Appendix C][rydberg.1905b-appc]. |

<a id="dolgirev-qu-et-al-1d-2d-llp-fermi-polarons-200802416-220910998"></a>

## Dolgirev / Qu / Schmidt et al., 1D, 2D & heavy 3D Fermi polarons ([2008.02416](https://arxiv.org/abs/2008.02416), [2209.10998](https://arxiv.org/abs/2209.10998), [1702.08587](https://arxiv.org/abs/1702.08587))

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| Figs. 1–10 (`2008`) and 1, 2(a), 3, 5–7 (`2209`) | [1D McGuire BA, RPA collective mode, Ramsey & 2D polaron–molecule transition](fermi_polaron/README.md) ([1D dispersion & RPA](fermi_polaron/fig1_1d_dispersion_and_rpa.pdf), [1D correlations & Ramsey](fermi_polaron/fig2_1d_correlations_and_ramsey.pdf), [2D crossing & residues](fermi_polaron/fig3_2d_polaron_molecule.pdf), [2D Ramsey & molecular RF](fermi_polaron/fig4_2d_ramsey_rf.pdf)) via `models.fermi_polaron` | **◐ The 1D gallery uses 151 vs 251 fermions in Fig. 3.** 1D dispersion matches exact McGuire Bethe Ansatz to `0.6%–1.0%`; RPA collective peak at `0.720` matches `0.71`; 2D radial equal-mass crossing at `x_c = 2.232` (`E = -0.352 E_F`, $\delta_p = k_F/40$ on an NVIDIA V100 GPU) matches `2.2` (`-0.35 E_F`). The recoil exchange in [Eq. (21)][fermi-polaron.2209-eq21] agrees with the derivative of [Eq. (24)][fermi-polaron.2209-eq24]. The 2D heavy-impurity Cartesian grid runs at full `k_lam = 8 k_F, dp = k_F/10` (`x_c = 1.551`, finite-momentum $K_0=k_F$ minimum, unitarity $\sim 2.3\times 10^{-13}$). |
| 3–5, 7–20 (`1702`) | [Heavy 3D Fermi polaron FDA, bosonization & Toeplitz asymptotics](fermi_polaron/README.md) ([reproduce_1702_08587.py](fermi_polaron/reproduce_1702_08587.py)) via `observable.fermion_fda` and `models.fermi_polaron.heavy_fda` | **◐ Theory only in Figs. 4 and 17.** We compare 17 numerical figures. The functional determinant agrees with a Fock-space trace to `< 1e-13`. The calculation resolves Ramsey contrast down to `5.5e-18` and the crossover in the high-frequency tail over five decades. [Checks of the plotted curves and paper conventions](https://github.com/LionSR/gaussianx/issues/147). |

## Wang et al., Hubbard–Holstein NGSED & TD-NGSED ([1910.01792](https://arxiv.org/abs/1910.01792), [2101.03495](https://arxiv.org/abs/2101.03495))

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| 2020 · Figs. 2–10, [A1][charge-order.1910-figa1], [B1][charge-order.1910-figb1], [C1][charge-order.1910-figc1]–[C2][charge-order.1910-figc2], [D1][charge-order.1910-figd1], [E1][charge-order.1910-fige1]–[E2][charge-order.1910-fige2] | [Alternating Lanczos–phonon NGSED](ngsed/README.md) with `ExactKet`, `WeylLangFirsov` and `models.ngsed`. [Fock ED and Holstein checks](ngsed/fig1_validation_and_holstein.pdf), [phase diagram](ngsed/fig2_hh_phase_diagram.pdf) and [appendix comparisons](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/wang_2020_ngsed/#arxiv191001792-fig-11-appendix-a1-finite-temperature-convergence-vs-beta-1t). | **◐ NGSED uses 8 or 10 sites, compared with 16 in the paper.** The four-mode Fock ED check agrees to `< 1e-13`. On the 10-site tilted periodic cluster ($D=63{,}504$, NVIDIA V100 GPU), the AFM–CDW boundary falls below $u=2\lambda$. For $\lambda=2$, `u_cross = 3.592` at $\omega=5t$ and `3.000` at $\omega=t$. The $4\times 4$ cluster ($D>10^8$) exceeds the available memory for exact-sector Lanczos. |
| 2021 · Figs. 2–8 | [Kählerized TD-NGSED](ngsed/README.md) with `geometry.krylov` and `models.ngsed`. [Pump dynamics and the Fig. 5 check](ngsed/fig3_td_ngsed_pump.pdf). | **◐ Doped pump runs use 8–10 sites vs 16.** For [Fig. 5][charge-order.2101-fig5], an [eight-site check](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/wang_2020_ngsed/#note-test-the-missing-pulse-width-against-all-four-curves-in-fig-5) tests three pulse widths. Late-time pairing remains open. The ten-site control gives $S_0=3.86$. The doped run shows light-driven CDW melting ($N(\pi,\pi): 4.134 \to 1.530$) and resonant enhancement of dressed $d$-wave pairing ($P^{(d)}: 0.112 \to 0.253$) with reduced coherence length ($\xi_d: 0.370 \to 0.319$). |

## Jiang & Shi, real-space NGSMPS on Hubbard–Holstein cylinders ([2607.08176](https://arxiv.org/abs/2607.08176))

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| Cylinder benchmark | [Real-space `WeylLangFirsov` + `BosonGaussian` NGSMPS on open 2-leg Hubbard–Holstein cylinders](ngsmps/README.md) ([2×4 exact cross-check, 2×6 AFM–CDW crossover & bond convergence](ngsmps/fig1_ngsmps_cylinder.pdf)) via `MatterBackend`, `models.ngsed.solve_ngsmps_realspace_ground`, and optional `gaussianx.tn.QuimbMPSBackend` | **◐ Gallery clusters have up to 12 sites.** On $2\times 4$ ($N=8, D=4{,}900$), NGSMPS ($\chi=192$) reproduces exact NGSED to $\lvert\Delta E\rvert/N \in [5.9\times 10^{-12}, 3.2\times 10^{-8}]$ ($\mathrm{Var}(N)\le 8.4\times 10^{-10}$). On beyond-ED $2\times 6$ ($N=12, D=853{,}776$, $U=3t, \omega_0=2t$), resolves the retarded AFM–CDW transition at $\lambda_c\approx 2.0$ ($N(\pi,\pi): 0.898\to 4.905\to 9.528$), edge-vs-bulk polaron dressing, and $0.246\text{–}0.313\,t$/site variational gain over static full Lang–Firsov (CDW convergence `1.16e-6` at $\chi=64$). Wider 4-leg/6-leg doped cylinders at $\chi\gtrsim 1000$ require block-sparse $U(1)_\uparrow\times U(1)_\downarrow$ DMRG with dedicated large-scale compute. |

## Mei et al., trapped-ion long-range Rabi–Hubbard model ([2110.03227](https://arxiv.org/abs/2110.03227))

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| 2, S2, S5–S7 | [Calibrate the modes](rabi_hubbard/fig_s2_mode_calibration.pdf) and follow [spin correlations](rabi_hubbard/fig_main2_qpt.pdf) across the transition. [Individual chains](rabi_hubbard/fig_s6_individual_sizes.pdf) and [uniform chains](rabi_hubbard/fig_s5_dmrg_scaling.pdf) use different geometries. | **◐ Fig. S5 reaches 24 of 30 ions.** The scaled correlations cross near 1.038 times the mean-field coupling, compared with about 1.03 in the paper. [Fig. S7](rabi_hubbard/fig_s7_adiabatic_quench.pdf) compares instantaneous ground states with measured quenches. |
| 3, S8–S10 | [Spin dynamics](rabi_hubbard/fig_main3_dynamics.pdf) on 2, 4 and 16 ions. Check the [phonon cutoff](rabi_hubbard/fig_s8_cutoff_convergence.pdf), [mode populations](rabi_hubbard/fig_s9_collective_modes.pdf) and [Holstein–Primakoff approximation](rabi_hubbard/fig_s10_holstein_primakoff.pdf). | The 16-ion curves are predictions for experimental panels 3(h–i). At strong coupling, the energy drifts by 3.25% over 400 μs. The [calculation notes](rabi_hubbard/README.md) compare bond dimensions 16 and 24. |

## Mendonça, Wang & Jachymski, [interacting spin-boson Dicke–Ising NGS](https://arxiv.org/abs/2607.17934)

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| 2–8 | [Dicke ($N=10\text{–}100$) & Dicke–Ising phase diagram, tricritical point, AFM-SP coexistence, finite-$N$ energy errors, bond dimensions, outer convergence, truncation convergence ($n_{\max}=40\text{–}160$), and runtime](dicke_ising/README.md) ([reproduce_2607_17934.py](dicke_ising/reproduce_2607_17934.py)) via `models.dicke_ising` and `tn.dicke_ising` | Full published sizes $N = 10\text{–}100$ on Apple M1 Ultra CPU (`OMP_NUM_THREADS=2`, `3229.9 s` total; `--plot-only` `7.5 s`). Pure Dicke $N=100$ matches exact to `8.98e-5`; Dicke–Ising errors fall `O(10^-3) -> O(10^-4)` from $N=10 \to 100$ with `max_tail <= 7.53e-9`; peak $\chi_{\mathrm{NGS}}=(18,19,69,25)$ vs $\chi_{\mathrm{ref}}=(38,43,192,104)$. At $g=0.8$, [Eq. (A2)][dicke.eqa2] gives a photon density of 0.271. Doubling it recovers the 0.542 in [Fig. 2(b)][dicke.fig2]. Compare energies with the same $+\omega/2$ convention. |

## Hackl / Bianchi / Guaita / Shi et al., Gaussian foundations & two-impurity joint benchmark ([2010.15518](https://arxiv.org/abs/2010.15518), [2409.11628](https://arxiv.org/abs/2409.11628), [1707.05902](https://arxiv.org/abs/1707.05902) U₃)

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| Gaussian identities and a joint two-impurity check | [Kähler Schmidt bipartitions, exact `Mp(2N)`/`Spin(2N)` lifts, $U_3$ parity filter & $L=60$ two-impurity Kondo (normal vs SC)](foundations/README.md) ([Kähler, metaplectic & $U_3$](foundations/fig1_kahler_metaplectic_u3.pdf), [two-impurity Kondo $L=60$](foundations/fig2_two_impurity_kondo_joint.pdf)) via `gaussian.metaplectic`, `ParityFilter`, and `TwoSpinParityDecoupling` | Verifies bosonic & fermionic Kähler Schmidt duality $\max\lvert A-B\rvert = 9.2\times 10^{-13}$, exact $2\pi$ sign `-1.000000000000` and Robledo cocycle vs Fock ED (`< 1e-12`), $U_3$ even/odd cat filter vs ED, and $L=60, R=1..16$ two-impurity Kondo on a CPU node (exact $-3/4$ sum rule within `1.88e-3` SC / `8.02e-3` normal, RKKY even/odd oscillations vs SC dimer-to-screened crossover and $\pi$-domain inversion). |

## Linear combinations and mixtures of Gaussian states ([2611.19313](https://arxiv.org/abs/2611.19313), [1408.2567](https://arxiv.org/abs/1408.2567), [2105.01088](https://arxiv.org/abs/2105.01088), [2103.05530](https://arxiv.org/abs/2103.05530), [2507.14076](https://arxiv.org/abs/2507.14076))

| Target | Reproducible calculations | Limit of the comparison |
|---|---|---|
| Fermionic `GaussianSum`, `GaussianMixture` & VAP | [1D spinless $t\text{--}V$ variance & canonical mixture, 2D repulsive Hubbard ($2\times 4, 4\times 4$)](lcgs_fermion/README.md) ([Fermionic checks](lcgs_fermion/fig1_fermion_lcgs.pdf)) via `gaussian.transition`, `vqs.gaussian_sum`, `operator.contraction.energy_variance`, `minimizers.minimize_gaussian_sum`, and `gaussianx.experiment` | Zero-Fock-basis `energy_variance` matches dense Fock ED to $10^{-15}$ through rank-1..4 orthogonal pairs. On $L=8, V/t=2.5$ $t\text{--}V$, $M=8$ reaches $\Delta E/L = 1.40\times 10^{-6}\,t$, $\mathrm{Var}(H)/L = 1.27\times 10^{-5}\,t^2$; canonical `GaussianMixture` obeys $F_{\mathrm{ED}} \le F_{\mathrm{vN}} \le F_2$. On repulsive 2D Hubbard ($U/t=4$), $\hat{P}_{\mathbf{k}=0}$ VAP at $M=8$ recovers $94.8\%$ ($2\times 4$) and $67.3\%$ ($4\times 4$); full space-group + spin-flip projection ($\lvert G\rvert = 256$, GPU) at $M=16$ reaches $92.65\%$ ($U/t=4$) and $77.27\%$ ($U/t=8$) on $4\times 4$ with zero sign problem. |
| Quantum impurities: SIAM & symmetric 2CK (`2105.01088`) | [Boutin–Bauer LCGS optimization, exact two-copy Rényi-2 entropy, and symmetric 2CK fixed point](lcgs_impurity/README.md) ([Impurity checks](lcgs_impurity/fig1_boutin_bauer_impurity.pdf)) via `minimizers.minimize_gaussian_sum(..., strategy="boutin_bauer")`, `operator.fermion_spin_exchange_word`, and `observable.gaussian_sum_renyi2_entropy` | **◐ The impurity gallery uses 40 vs 500 sites in Figs. 1–3.** On $L=16$ SIAM ($U/\Gamma=5, M=8$), reaches exact variance $\delta_H^2 = 5.89\times 10^{-6}$ ($95\times$ lower than `greedy_fed` + `varpro`) and screening residual $\Sigma(L-1) = 3.67\times 10^{-7}$. On 6-site ED, errors drop to $2.98\times 10^{-7}$ (SIAM, $M=12$) and $5.49\times 10^{-6}$ (2CK, $M=16$). Symmetric 2CK uniform spin–spin correlator $K_U(r)$ reverses sign across $g^*\approx 0.70$ at $2L=16, 60, 100$ (GPU); large-bath SIAM runs up to $L=100$ ($\delta_H^2=1.00\times 10^{-4}$). |
| Bosonic multi-Gaussian AD-TDVP | [Kerr oscillator cat collapse/revival & Bose–Hubbard dimer tunneling](lcgs_boson/README.md) ([Bosonic checks](lcgs_boson/fig1_boson_multi_gaussian_tdvp.pdf)) via `GaussianSum` (`BosonKet`), `driver.RealTime(..., integrator="gl4")`, and `gaussianx.experiment` | Kerr ($K=0.5, \alpha_0=1.2, t\in[0,4\pi]$): $M=6$ coherent branches achieve $\min F = 0.99949$, $F(4\pi)=0.99982$, GL4 drift $7.38\times 10^{-10}$ (vs $M=1$ $\min F = 0.00396$). Bose–Hubbard dimer ($J=1, U=0.8, Jt\in[0,10]$): $M=4$ squeezed branches reach $\min F = 0.90694$ (symplectic purity defect $5.55\times 10^{-16}$) and $M=8$ coherent branches reach $\min F = 0.93701$ (vs $M=1$ $0.06397$). |

## Kraus, Cirac, Lewenstein & Osborne — Fermi–Hubbard ([1005.5284](https://arxiv.org/abs/1005.5284), [1205.5113](https://arxiv.org/abs/1205.5113), [1305.4577](https://arxiv.org/abs/1305.4577), [1206.3102](https://arxiv.org/abs/1206.3102))

| Target | Reproducible calculations | Limit of the comparison |
|---|---|---|
| 2D Hubbard gHFT (`1005.5284`, Figs. 2–24 and Table I) | [Ground states and thermal pairing](kraus_hubbard/README.md) from generalized Hartree–Fock theory. [Reproduction script](kraus_hubbard/reproduce_1005_5284.py) | **◐ [Fig. 10](kraus_hubbard/figs_1005/repro_1005_fig10.pdf) uses 10 × 10 sites for spin correlations. The paper uses 24 × 24.** The half-filled energies in Fig. 2 agree with the exact gHFT solution to `2.35e-15`. |
| 2D Hubbard dispersion (`1205.5113`, Figs. 2–3 and Tables I–IV) | [$31\times 31$ gHFT per-$\mathbf{k}$ $\mathfrak{so}(8)$ dispersion and exact $\mathcal{O}(N)$ Woodbury generalized RPA](kraus_dispersion/README.md) via `observable.fermion_rpa`, `observable.tangent` and `models.kraus_dispersion`. [Fig. 1][dispersion.fig1] is a schematic. [Fig. 2](kraus_dispersion/fig2_uneg_31x31.pdf) and [Fig. 3](kraus_dispersion/fig3_upos_31x31.pdf) compare dispersions. The [TDVP check](kraus_dispersion/fig1_tdvp_rpa_validation.pdf) and [momentum-coupled RPA extension](kraus_dispersion/fig4_full_rpa_collective.pdf) are independent calculations. | Matches dense `tangent.linearize` to `1.5e-14` ($2\times 2$), `1.9e-6` ($2\times 3$ superfluid Goldstone $\lvert\det K_4\rvert=7.0\times 10^{-15}$), and `3.5e-14` ($2\times 4$ AFM spin-wave); reproduces Table I fillings (`0.828, 0.241, 0.172`), Table II `(1, 2, 3)` channels, and Fig. 2 slices. Restoring cross-momentum RPA coupling and the $4\times$ TDVP factor recovers the gapless Anderson–Bogoliubov sound mode ($c_s = 1.007\,t$ at $u=-4$) and Néel AFM magnons converging to $2J = 8t^2/u$. For `1205.5113v1`, compare the frequency scale in Eqs. [(2)][dispersion.eq2]–[(3)][dispersion.eq3] and the bare-$T$ sea fillings in [Table III][dispersion.tableiii]. The [Table I][dispersion.tablei] pairing average remains open. |
| Beyond-Gaussian $\mathrm{FSBS}_4$ (`1305.4577`, Fig. 2 & Table I) | [$10\times 10$ doped repulsive Hubbard Table I & Fig. 2, $2\times 2$ Fock ED check, and exact $H_4$ control limits](kraus_hubbard/README.md) ([Fig. 2](kraus_hubbard/repro_1305_fig2.pdf), [Table I CSV](kraus_hubbard/1305_4577_table1.csv)) via `vqs.QuartetGaussian`, `minimizers.minimize`, and `observable.pairing_witness` | Exact $H_4$ limits (`< 3.6e-15`). On $10\times 10$, improves on or matches published Table I with $\mathcal{M}(\rho) > 1$: $(3,-0.5)$ reaches $-155.0204$ (ref $-155.0148$, $\mathcal{M}=1.197$), $(5,-1.0)$ reaches $-171.5219$ ($\mathcal{M}=1.253$), $(6,-1.5)$ reaches $-209.6849$ at $N=98$ (ref $-209.3691$) and $-210.7706$ at $N=100$ with $\mathcal{M}=1.206$ and $S(\pi,\pi)=60.01$. [Table I][hubbard.1305-tablei] agrees with the unshifted $U\sum n_\uparrow n_\downarrow + \mu\sum n$. [Eq. (84)][hubbard.1305-eq84] uses a shifted interaction. |
| Dissipative FGS TDVP (`1206.3102`, Fig. 2) | [Theorem 1 $\alpha$-metric independence ($L=2$) and $L=4$ PBC Hubbard spin-flip relaxation over $0 \le t \le 400$ vs exact $2^8$-dim Lindblad](kraus_hubbard/README.md) ([Fig. 2](kraus_hubbard/repro_1206_fig2.pdf)) via `gaussian.lindblad` and `models.kraus_hubbard` | Theorem 1 verified across $\alpha \in \{0.0, 0.25, 0.5\}$ to `2.11e-15`. Reproduces AF ground state $[0.0718, 0.3705, 0.1871, 0.3705]$ relaxing to pure FM steady state $[1,1,1,1]$ from $\Gamma_G(0) = 0$ ($d\Gamma: 2.300 \to 0.020$, $d\rho: 0.998 \to 0.021$, $p_G: 0.004 \to 0.961$, $N_\uparrow \to 3.990$). |

## Shi, He, Liu & Zhang — 1D & 2D Fermi–Hubbard FGS ([2308.06700](https://arxiv.org/abs/2308.06700))

| Figures | Reproducible calculations | Limit of the comparison |
|---|---|---|
| 1–6 | [Two-body binding energy, 1D ($L=20, 40, 60$) & 2D ($L=4, 6, 8, 10$) balanced and spin-imbalanced FGS, exact finite-$L$ 1D Lieb–Wu Bethe Ansatz, folded-ring `quimb` DMRG2 ($\chi=48$) checkpoints, and particle–hole dual repulsive Hubbard](hubbard_fgs/README.md) ([reproduce_2308_06700.py](hubbard_fgs/reproduce_2308_06700.py)) via `models.hubbard_fgs` and `minimizers.fermion_cayley_bb_jit` | Runs at full published sizes on Apple M1 Ultra CPU (`OMP_NUM_THREADS=2`, `330.4 s`, including `186.4 s` for 5 DMRG2 checkpoints). Matches the [Eq. (23)][binding.eq23] two-body $E_b/t$ (`6.77033` 1D, `3.65323` 2D at $U=-10$; Riemannian diff `1.52e-7`), 1D error peaks (`3.83%` $\rho=1/4$, `4.34%` $\rho=1/2$ at $U=-3$; DMRG2 agrees with BA to `0.06%–0.26%` balanced), 2D error peaks (`3.82%` $L=6$, `3.26%` $L=10$ $\rho=1/4$; `2.31%` $\rho=1/2$), Hartke (2022) & Boll/Cocchi–Köhl (2016) optical-lattice data, and 2D $10\times 10$ imbalanced energies to 4–5 digits (`-0.9417, -2.2327, -3.8290, -6.3225`). Unrestricted FFLO FGS cuts 1D imbalanced errors at $U=-12$ from `1.47% / 3.16% / 4.01%` down to `0.30% / 1.43% / 2.88%`. 2D QMC and experimental overlays use the paper's reference anchors; flags published Fig. 2(b)'s under-converged $L=60$ MPS curve for $U \le -9$. |

## Gaussian fermionic PEPS

| Published figure | Reproducible calculations | Limit of the comparison |
|---|---|---|
| Kraus et al. (2010) · [Fig. 3(b)][chiral.0904-fig3] | [Critical correlations](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#kraus-2010-fig-3) | On a $4097^2$ grid $p_{64,1}$ reaches 1.0002 times its asymptote. Periodic wraparound affects $q_{255,1}$. The [Appendix B][chiral.0904-appb] sign check recovers [Eq. (9)][chiral.0904-eq9]. |
| Wahl et al. (2013) · [Fig. 2][chiral.1308-fig2] | [Correlation decay and parent bands](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#wahl-2013-fig-2) | **Open.** Fourier normalization alone cannot reconcile the two correlation curves. The earlier parent dispersion fits the inset more closely. |
| Wahl et al. (2013) · [Fig. 3][chiral.1308-fig3] | [Variational fits on 10 × 10 sites](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#wahl-2013-fig-3) | Increasing $\chi$ from 2 to 8 reduces the complex trace error from $0.8214$ to $0.002521$. The Chern number changes between $e_S=-0.04$ and $+0.04$. |
| Wahl et al. (2014) · [Fig. 2][chiral.1405-fig2] | [Bulk correlations](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#wahl-2014-fig-2) | **Reduced grid.** The log-log slopes are $-3.06$ and $-3.00$ on a 512 × 512 lattice. The paper uses 2,000 × 2,000. |
| Wahl et al. (2014) · [Fig. 3][chiral.1405-fig3] | [Parent Hamiltonian](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#wahl-2014-fig-3) | The two bands touch at zero momentum and reach $\pm4$ at $(\pi,\pi)$. |
| Wahl et al. (2014) · [Fig. 4][chiral.1405-fig4] | [Phase diagram](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#wahl-2014-fig-4) | All 410 gapped samples have the expected Chern number. We leave the other 31 points on gapless lines unclassified. |
| Wahl et al. (2014) · [Fig. 5][chiral.1405-fig5] | [Gap under disorder](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#wahl-2014-fig-5) | **Reduced sampling.** We find $c=1.216$ with 40 samples per size through 60 × 60. The paper reports $1.204\pm0.003$ with 225 through 100 × 100. |
| Wahl et al. (2014) · [Fig. 7][chiral.1405-fig7] | [Chiral edge spectrum](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#wahl-2014-fig-7) | The three branches each cross zero once from above. |
| Wahl et al. (2014) · [Fig. 8][chiral.1405-fig8] | [Nonchiral edge spectrum](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#wahl-2014-fig-8) | For all three $\mu$ values, opposite crossings cancel. |
| Wahl et al. (2014) · [Fig. 9][chiral.1405-fig9] | [Entanglement entropy](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#wahl-2014-fig-9) | **Reduced grid.** The slope at 500 sites is $0.4940125$. The paper finds $0.49401$ with up to 4,600 sites. |
| Wahl et al. (2014) · [Fig. 10][chiral.1405-fig10] | [Boundary hopping](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#wahl-2014-fig-10) | **Reduced grid.** With 4,096 of the paper’s 20,000 sites, the effective slope is $-0.820$ over $100\le y\le1024$. |
| Wahl et al. (2014) · [Fig. 12][chiral.1405-fig12] | [Boundary spectrum and edge coupling](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#wahl-2014-fig-12) | All three panels. The two bands coincide for each $\eta$. The edge coupling near $k_y=\pi/2$ falls to $1.45\times10^{-42}$ at $N=100$. |
| Wahl et al. (2014) · [Fig. 13][chiral.1405-fig13] | [Two chiral modes](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#wahl-2014-fig-13) | Projecting the rounded covariance back to a physical state gives a purity defect of $1.1\times10^{-15}$ and preserves $C=+2$. |

## Gauged fermionic PEPS

| Published figure | Reproducible calculations | Limit of the comparison |
|---|---|---|
| Zohar et al. (2015) · [Fig. 4][confinement.fig4] | [Bloch components](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/zohar_2015_gauged_gfpeps/#zohar-2015-fig-4) | A rotation by $\pi/2$ maps $R\to R$, $I\to P$ and $P\to-I$ to $5.6\times10^{-16}$. The paper gives no colour scale. |
| Zohar et al. (2015) · [Fig. 5][confinement.fig5] | [Gapless lines](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/zohar_2015_gauged_gfpeps/#zohar-2015-fig-5) | Chern numbers $0$, $-2$, $+2$, $-2$ and $0$ on the sets A to E, as printed. |
| Zohar et al. (2015) · [Fig. 6][confinement.fig6] | [Magic-point correlations](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/zohar_2015_gauged_gfpeps/#zohar-2015-fig-6) | Exponential decay on $50\times50$ sites. Entries forbidden by the sublattice rule stay below $1.1\times10^{-17}$. |
| Zohar et al. (2015) · [Fig. 8][confinement.fig8] | [Gap maps](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/zohar_2015_gauged_gfpeps/#zohar-2015-fig-8) | **Open.** Three panels on the published $101\times71$ grid. At $t=0$ and $(0,1)$ the gap falls from $0.648$ at circumference 6 to $0.455$ at circumference 8. The panel for $t=1$ at circumference 8 is [not computed yet](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-zohar-gap-map-l8). |
| Zohar et al. (2015) · [Fig. 10][confinement.fig10] | [Loop correlator](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/zohar_2015_gauged_gfpeps/#zohar-2015-fig-10) | **Inferred.** The published points match at circumference 4 with the loops one row further apart. At the caption's circumference 6 phase A gives $3.4\times10^{-27}$ at $l_2=2$ where the plot shows about $3\times10^{-21}$. |
| Zohar et al. (2015) · [Fig. 12][confinement.fig12] | [Wilson loops without matter](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/zohar_2015_gauged_gfpeps/#zohar-2015-fig-12) | Creutz ratio $0.6702$ in the confining phase, against $0.67$ in the paper. Below $5\times10^{-7}$ in the two perimeter-law phases. |
| Zohar et al. (2015) · [Fig. 13][confinement.fig13] | [Gap against matter coupling](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/zohar_2015_gauged_gfpeps/#zohar-2015-fig-13) | **Inferred.** Three curves agree to $0.005$. The curve labelled $(0,5)$ gives $0.852$ at $t=6.4$ against $0.72$ in the plot. The point $(0,3.5)$ gives $0.721$. |
| Zohar et al. (2015) · [Fig. 14][confinement.fig14] | [Meson string](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/zohar_2015_gauged_gfpeps/#zohar-2015-fig-14) | $\ln\lvert\langle M^\dagger(21)\rangle\rvert=-67.7$, $-31.6$, $-17.8$ and $-34.1$ in A to D. |
| Zohar et al. (2015) · [Fig. 16][confinement.fig16] | [Wilson loops with matter](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/zohar_2015_gauged_gfpeps/#zohar-2015-fig-16) | The largest loop gives $-\ln W=165.3$, $36.8$, $39.9$ and $90.9$ in A to D. |
| Zohar et al. (2015) · [Fig. 17][confinement.fig17] | [Horseshoe order parameter](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/zohar_2015_gauged_gfpeps/#zohar-2015-fig-17) | $\ln\rho$ saturates at $-0.008$, $-1.08$ and $-4.40$ in A, C and D and falls to $-8.06$ in B. |
| Zohar et al. (2015) · [Fig. 18][confinement.fig18] | [Cut along $z=1.5$](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/zohar_2015_gauged_gfpeps/#zohar-2015-fig-18) | Gaps within $0.012$ of six values read from the plot. Wilson loop, 't Hooft loop and meson follow the published curves. |
| Zohar et al. (2015) · [Fig. 19][confinement.fig19] | [Wilson loop along a cut](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/zohar_2015_gauged_gfpeps/#zohar-2015-fig-19) | **Inferred.** Peak of $1.66\times10^{-3}$ at circumference 8, against $1.65\times10^{-3}$ in the plot. The paper does not state the circumference. |

[GfPEPS data and instructions](gfpeps/README.md) · Overview PDFs for [Kraus (2010)](gfpeps/fig1_kraus_0904_gfpeps.pdf), [Wahl (2013)](gfpeps/fig2_wahl_1308_chiral.pdf) and [Wahl (2014)](gfpeps/fig3_wahl_1405_boundary.pdf). [Gauged GfPEPS data and instructions](gauged_gfpeps/README.md).

## Coordinate transformations

[Nonlinear mixed oscillator](coordinates/README.md) · [U(1) plaquette](rotor/README.md) · [Helium-4 pair](helium/README.md). These benchmarks evaluate the observables by deterministic calculations at specified input parameters.

## Scaling and open work

For $N$ sites, periodic single-cell and folded updates take $O(N\log N)$ time and $O(N)$ memory. Dense real-space steps take $O(N^3)$ time per iteration. All-interval ion string sweeps take $O(N^5)$ time; reaching $N = 400$ needs nested Pfaffian updates. The [open Ising check](ising/README.md) is a standalone benchmark outside the papers above.

[phonon.eq115]: https://arxiv.org/html/1707.05902v1#S4.E123
[phonon.fig14]: https://arxiv.org/html/1707.05902v1#A1.F14
[phonon.eq14]: https://arxiv.org/html/1707.05902v1#S2.E14
[trapped-ions.eqs13]: https://arxiv.org/html/2108.13730v2#S4.E13
[trapped-ions.eqs4]: https://arxiv.org/html/2108.13730v2#S1.E4
[bose-hubbard.eq15]: https://arxiv.org/html/1907.04837v2#S3.E15
[droplet.eq7]: https://arxiv.org/html/2002.11298v1#S0.E7
[droplet.fig1]: https://arxiv.org/html/2002.11298v1#S0.F1
[droplet.eq9]: https://arxiv.org/html/2002.11298v1#S0.E9
[geometry.eq274]: https://arxiv.org/html/2004.01015v4#S5.E318
[geometry.eq275]: https://arxiv.org/html/2004.01015v4#S5.E319
[geometry.eq277]: https://arxiv.org/html/2004.01015v4#S5.E321
[purification.tableiv]: https://arxiv.org/html/2009.11884v3#S5.T4
[purification.eq180]: https://arxiv.org/html/2009.11884v3#S5.E240
[spins.2204-fig1]: https://arxiv.org/html/2204.02923v2#S0.F1
[spins.2204-fig6]: https://arxiv.org/html/2204.02923v2#S0.F6
[spins.2204-fig5]: https://arxiv.org/html/2204.02923v2#S0.F5
[spins.2204-eq21]: https://arxiv.org/html/2204.02923v2#S0.E21
[spins.2204-fig3]: https://arxiv.org/html/2204.02923v2#S0.F3
[junction.fig3]: https://arxiv.org/html/1904.00932v1#S3.F3
[junction.fig4]: https://arxiv.org/html/1904.00932v1#S3.F4
[josephson.fig1]: https://arxiv.org/html/2501.05562v1#S1.F1
[josephson.fig2]: https://arxiv.org/html/2501.05562v1#S4.F2
[josephson.fig5]: https://arxiv.org/html/2501.05562v1#S6.F5
[bose-polaron.2306-eq44]: https://arxiv.org/html/2306.09075v2#S6.E44
[rydberg.1905b-fig1]: https://arxiv.org/html/1905.09615v5#S3.F1
[rydberg.1905b-fig6]: https://arxiv.org/html/1905.09615v5#A2.F6
[rydberg.1905a-fig4]: https://arxiv.org/html/1905.08523v5#S0.F4
[rydberg.1905b-fig3]: https://arxiv.org/html/1905.09615v5#S3.F3
[rydberg.1905b-eq25]: https://arxiv.org/html/1905.09615v5#S2.E25
[rydberg.1905b-eq6]: https://arxiv.org/html/1905.09615v5#S2.E6
[rydberg.1905b-appc]: https://arxiv.org/html/1905.09615v5#A3
[fermi-polaron.2209-eq21]: https://arxiv.org/html/2209.10998v1#S2.E21
[fermi-polaron.2209-eq24]: https://arxiv.org/html/2209.10998v1#S2.E24
[charge-order.1910-figa1]: https://arxiv.org/html/1910.01792v3#A1.F1
[charge-order.1910-figb1]: https://arxiv.org/html/1910.01792v3#A2.F1
[charge-order.1910-figc1]: https://arxiv.org/html/1910.01792v3#A3.F1
[charge-order.1910-figc2]: https://arxiv.org/html/1910.01792v3#A3.F2
[charge-order.1910-figd1]: https://arxiv.org/html/1910.01792v3#A4.F1
[charge-order.1910-fige1]: https://arxiv.org/html/1910.01792v3#A5.F1
[charge-order.1910-fige2]: https://arxiv.org/html/1910.01792v3#A5.F2
[charge-order.2101-fig5]: https://arxiv.org/html/2101.03495v3#A1.F5
[dicke.eqa2]: https://arxiv.org/html/2607.17934v1#A1.E31
[dicke.fig2]: https://arxiv.org/html/2607.17934v1#S4.F2
[dispersion.fig1]: https://arxiv.org/html/1205.5113v1#S0.F1
[dispersion.eq2]: https://arxiv.org/html/1205.5113v1#S0.E2
[dispersion.eq3]: https://arxiv.org/html/1205.5113v1#S0.E3
[dispersion.tableiii]: https://arxiv.org/html/1205.5113v1#S0.T3
[dispersion.tablei]: https://arxiv.org/html/1205.5113v1#S0.T1
[hubbard.1305-tablei]: https://arxiv.org/html/1305.4577v2#S4.T1
[hubbard.1305-eq84]: https://arxiv.org/html/1305.4577v2#S4.E84
[binding.eq23]: https://arxiv.org/html/2308.06700v1#S3.E25
[chiral.0904-fig3]: https://arxiv.org/html/0904.4667v2#S5.F3
[chiral.0904-appb]: https://arxiv.org/html/0904.4667v2#A2
[chiral.0904-eq9]: https://arxiv.org/html/0904.4667v2#S5.E9
[chiral.1308-fig2]: https://arxiv.org/html/1308.0316v3#S0.F2
[chiral.1308-fig3]: https://arxiv.org/html/1308.0316v3#S0.F3
[chiral.1405-fig2]: https://arxiv.org/html/1405.0447v2#S2.F2
[chiral.1405-fig3]: https://arxiv.org/html/1405.0447v2#S2.F3
[chiral.1405-fig4]: https://arxiv.org/html/1405.0447v2#S2.F4
[chiral.1405-fig5]: https://arxiv.org/html/1405.0447v2#S2.F5
[chiral.1405-fig7]: https://arxiv.org/html/1405.0447v2#S2.F7
[chiral.1405-fig8]: https://arxiv.org/html/1405.0447v2#S2.F8
[chiral.1405-fig9]: https://arxiv.org/html/1405.0447v2#S2.F9
[chiral.1405-fig10]: https://arxiv.org/html/1405.0447v2#S2.F10
[chiral.1405-fig12]: https://arxiv.org/html/1405.0447v2#S4.F12
[chiral.1405-fig13]: https://arxiv.org/html/1405.0447v2#S4.F13
[confinement.fig4]: https://arxiv.org/pdf/1507.08837v2#page=16
[confinement.fig5]: https://arxiv.org/pdf/1507.08837v2#page=19
[confinement.fig6]: https://arxiv.org/pdf/1507.08837v2#page=20
[confinement.fig8]: https://arxiv.org/pdf/1507.08837v2#page=28
[confinement.fig10]: https://arxiv.org/pdf/1507.08837v2#page=31
[confinement.fig12]: https://arxiv.org/pdf/1507.08837v2#page=32
[confinement.fig13]: https://arxiv.org/pdf/1507.08837v2#page=34
[confinement.fig14]: https://arxiv.org/pdf/1507.08837v2#page=35
[confinement.fig16]: https://arxiv.org/pdf/1507.08837v2#page=37
[confinement.fig17]: https://arxiv.org/pdf/1507.08837v2#page=37
[confinement.fig18]: https://arxiv.org/pdf/1507.08837v2#page=38
[confinement.fig19]: https://arxiv.org/pdf/1507.08837v2#page=38
