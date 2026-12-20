<!-- Generated from docs/benchmarks/*.yml and subject data by docs/scripts/benchmark_pages.py -->

# Reproduction queue

Choose a task to see what the paper reports and what still needs checking. You can share a finding on GitHub with a citation or a single row of data.

[Browse tasks](https://sirui-lu.com/gaussianx/benchmarks/queue/) · [Contribute evidence](contributions/README.md) · [Propose a task](../docs/benchmarks/protocol.md#propose-a-task)

## To check

- [ ] **[Ashida, Yokota, İmamoğlu & Demler (2022) · Fig. 3](https://sirui-lu.com/gaussianx/benchmarks/cavity_qed/ashida_2022_waveguide_qed/#fig-3-excitation-spectrum)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-ashida-spectrum-levels)<br>
    **Partial** **Basis cutoff** Digitize the published closeups and compare the level positions with the saved spectrum.

- [ ] **[Schindler et al. (2022) · Fig. 2](https://sirui-lu.com/gaussianx/benchmarks/spin_glasses/schindler_2022_qsk/#figure-2-spin-glass-susceptibility-and-transition-shift)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-schindler-exact-chi)<br>
    **Sampling** **Convention** Find why the published susceptibility differs from ours for both ED and GCS at N ≥ 12 and g ≈ 0.25–1J, with the order of the two methods reversed at g = 0.5J. Our ED is exact for our Hamiltonian, so first match conventions with the paper's text and, where possible, its data or code: the χ_sg definition (diagonal terms, 1/N or 1/(N−1)), the J_ij variance convention and the transverse-field convention (σ or S). Commit the digitized published panel together with its digitizer once the digitize-lib PR is merged.

- [ ] **[Mochida & Ashida (2024) · Fig. 4](https://sirui-lu.com/gaussianx/benchmarks/impurities/mochida_2024_cavity_kondo/#note-check-the-electron-count-in-fig-4)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-mochida-cutoff)<br>
    **Inferred** **Settings** Check the original plotting inputs for the electron count and the cutoff setting the horizontal scale.

- [ ] **[Shi, He, Liu & Zhang (2023) · Fig. 4](https://sirui-lu.com/gaussianx/benchmarks/fermi_hubbard/shi_2023_hubbard_fgs/#fig-4-2d-ground-state-energy-per-site)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-shi-2d-qmc-energies)<br>
    **Partial** **Missing input** Compute the FGS error against the digitized AFQMC energies and compare with panels (c, d).

- [ ] **[Hackl, Bianchi, Modak & Rigol (2018) · Figs. 1–2, 4–6](https://sirui-lu.com/gaussianx/benchmarks/bosonic_geometry/hackl_2018_entanglement_production/#hackl-2018-fig-2)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-hackl-digitized-curves)<br>
     Report the largest difference from the saved trajectories. The present comparison is by eye.

- [ ] **[Schmidt et al. (2018) · Figs. 3, 7–10, 12–16, 18–20](https://sirui-lu.com/gaussianx/benchmarks/polarons/schmidt_2018_fermi_fda/#figure-3-scattering-phase-shift-in-the-three-interaction-regimes)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-schmidt-fda-digitized-curves)<br>
     Report the largest difference from the computed curves. The present comparison is by eye.

- [ ] **[Knörzer et al. (2021) · Fig. 1(b)](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/knoerzer_2021_ions/#note-compare-squared-frequencies-and-check-the-stiffness-in-fig-1b)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-knoerzer-stiffness)<br>
    **Inferred** **Settings** **Convention** Identify the quantity and coefficient used by the original plotting code.

- [ ] **[Wei, Shi et al. (2025) · Fig. 2](https://sirui-lu.com/gaussianx/benchmarks/impurities/wei_2025_sc_kondo/#fig-2-ground-state-superconducting-and-kondo-order-parameters-in-1d-and-2d)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-wei-run-sizes)<br>
    **Partial** **System size** Tag each point as cached or new. Record both lead lengths for each transport run.

- [ ] **[Bello, Platero, Cirac & González-Tudela (2019) · Fig. 5(B)](https://sirui-lu.com/gaussianx/benchmarks/waveguide_qed/bello_2019_topological_wqed/#bello-2019-fig-5)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-bello-subradiant-detuning)<br>
     Check whether the plotted detuning is the subradiant root 1.6514 J or the rounded 1.65 J.

- [ ] **[Bello, Platero, Cirac & González-Tudela (2019) · Fig. S5(a-c)](https://sirui-lu.com/gaussianx/benchmarks/waveguide_qed/bello_2019_topological_wqed/#bello-2019-fig-s5)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-bello-emitter-position)<br>
     Identify the site meant by the middle of the bath and compare the oscillation period.

- [ ] **[Guo et al. (2026) · Figs. 1(c), 1(d), 1(e), 1(f)](https://sirui-lu.com/gaussianx/benchmarks/experiments/guo_2026_dicke/#guo-fig1cf)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-guo-fig1cf)<br>
    **Partial** **Method** Compare all three Pauli components and the prefix means for both preparations.

- [ ] **[Guo et al. (2026) · Fig. 1(g)](https://sirui-lu.com/gaussianx/benchmarks/experiments/guo_2026_dicke/#guo-fig1)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-guo-fig1g)<br>
     Compare the normalized total spin from both preparations at all 17 times.

- [ ] **[Guo et al. (2026) · Fig. 8](https://sirui-lu.com/gaussianx/benchmarks/experiments/guo_2026_dicke/#guo-fig8)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-guo-fig8)<br>
    **Partial** **Method** Compare the three magnetization components for each initial state without fitting the input phases.

- [ ] **[Mei et al. (2022) · Fig. 2](https://sirui-lu.com/gaussianx/benchmarks/experiments/mei_2022_rabi_hubbard/#rabi-transition)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-mei-fig2)<br>
    **Inferred** Compare the five pair correlations for ten ions and the scaled central correlation for each chain, keeping the trap calibration fixed.

- [ ] **[Mei et al. (2022) · Fig. 3](https://sirui-lu.com/gaussianx/benchmarks/experiments/mei_2022_rabi_hubbard/#rabi-dynamics)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-mei-fig3)<br>
    **Inferred** Compare the site magnetizations at both couplings. Check the entropy and phonon number separately against the published calculations, recording the basis and cutoff.

- [ ] **[Mei et al. (2022) · Fig. S2](https://sirui-lu.com/gaussianx/benchmarks/experiments/mei_2022_rabi_hubbard/#rabi-modes)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-mei-figs2)<br>
     Keep the fitted spacings of Fig. S2 separate from those of the phase-transition experiment. Check the peak positions separately from the schematic line shapes.

- [ ] **[Mei et al. (2022) · Fig. S5](https://sirui-lu.com/gaussianx/benchmarks/experiments/mei_2022_rabi_hubbard/#rabi-scaling)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-mei-figs5)<br>
     Refine the coupling grid between 1.03 and 1.04 times the mean-field value. Compare crossings from each variational branch and check the large-coupling correlations at the published phonon cutoff.

- [ ] **[Mei et al. (2022) · Fig. S6](https://sirui-lu.com/gaussianx/benchmarks/experiments/mei_2022_rabi_hubbard/#rabi-sizes)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-mei-figs6)<br>
    **Inferred** Compare the nominal and shifted curves at fixed physical coupling for each chain. Recover the measured points and uncertainties before testing the bands against experiment.

- [ ] **[Mei et al. (2022) · Fig. S7](https://sirui-lu.com/gaussianx/benchmarks/experiments/mei_2022_rabi_hubbard/#rabi-ramp)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-mei-figs7)<br>
    **Theory only** **Inferred** Compare the forward and reverse magnetizations at the same coupling and the final return to the polarized state, retaining the measured uncertainties.

- [ ] **[Mei et al. (2022) · Fig. S8](https://sirui-lu.com/gaussianx/benchmarks/experiments/mei_2022_rabi_hubbard/#rabi-cutoff)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-mei-figs8)<br>
    **Inferred** Check the published four-ion detunings and the edge magnetization at 220 μs for all three cutoffs. Test convergence separately in each basis.

- [ ] **[Mei et al. (2022) · Fig. S9](https://sirui-lu.com/gaussianx/benchmarks/experiments/mei_2022_rabi_hubbard/#rabi-occupations)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-mei-figs9)<br>
    **Inferred** Check both peaks and the three weaker modes against the published evolution with local cutoff 14. Vary the local and collective truncations independently.

- [ ] **[Mei et al. (2022) · Fig. S10](https://sirui-lu.com/gaussianx/benchmarks/experiments/mei_2022_rabi_hubbard/#rabi-hp)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-mei-figs10)<br>
     Check the edge and central traces against the published curves. Compare the first violation of the spin bound with the stability of the linear evolution.


## To reproduce

### Electron–phonon models

- [ ] **[Knörzer et al. (2021) · Figs. 2, S6(b)](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/knoerzer_2021_ions/#figure-2-spinholstein-phase-diagram)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-knoerzer-ions)<br>
    **Partial** **System size** Compare both phase diagrams and extend the wall fit using the square root of the second moment.

- [ ] **[Guo et al. (2026) · Fig. 1(g)](https://sirui-lu.com/gaussianx/benchmarks/experiments/guo_2026_dicke/#guo-fig1)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-guo-dicke-echo)<br>
     Extend the explicit oscillator check from the negative y endpoint (0.280481 vs 0.596 measured at 4 ms) to both preparations and all 17 times. Where does the variational trace depart from the two-cluster reference?

- [ ] **[Mei et al. (2022) · Fig. S5](https://sirui-lu.com/gaussianx/benchmarks/experiments/mei_2022_rabi_hubbard/#arxiv211003227-sm-fig-s5-uniform-chain-dmrgngsmps-finite-size-scaling)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-mei-uniform-chain)<br>
     Check whether the longer chains follow the same scaling curve near the transition.

- [ ] **[Wang et al. (2020) · Figs. 2–10](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/wang_2020_ngsed/#arxiv191001792-fig-5-structure-factors-phase-maps-and-excitation-gap-omega-5t)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-wang-equilibrium)<br>
    **Partial** **System size** Finish the missing scans and check the phase maps and gap per site against the paper. NGSED on the half-filled 4 x 4 cluster is the paper's own method, so this stays open, but it does not fit the library yet: the first step of a single Fig. 2 point (D = 1.66e8) used more than 200 GB and about one core before it was killed. The sector matvec builds full-size temporaries (peak memory near 40 vectors, independent of the Krylov depth) and runs on one thread, so it needs a memory-lean, multithreaded sector matvec first. A symmetry-resolved matter solve (QuSpin with translations, inversion and spin flip; refactor/quspin-backend) fits the half-filled 4 x 4 problem in about 6 GB, so the run waits for that backend, a scan of every momentum sector and both spin-flip parities, and a memory estimate of the observable stage (moments and pair correlations).

- [ ] **[Wang et al. (2021) · Figs. 2–4, 6–8](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/wang_2020_ngsed/#companion-benchmark-td-ngsed-pump-dynamics-arxiv210103495)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-wang-pump)<br>
    **Partial** **System size** Repeat the pump scans and compare both time traces relative to their initial values. The doped 4 x 4 sector (D = 1.31e8) has the same memory and single-thread limits as the equilibrium run (wang-equilibrium), and our 20-trajectory sweep takes 48,000 time steps of roughly 15 sector matvecs each, so this waits for the same library work. On 8 sites the lowest states at u = 6.6 (immobile bipolaron) and u = 7.0 (no (pi, pi) charge order, opposite pump response) do not have the character of the paper's sets, so the 8-site pump starts from CDW-seeded stationary states above them. On 4 x 4, start from the lowest state, as the paper does, and check its charge and spin order first.

- [ ] **[Jiang & Shi (2026) · Figs. 2–6](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/jiang_2026_ngsmps/#arxiv260708176-fig-2-1d-macroscopic-phase-separation-and-luttinger-liquid-correlations)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-jiang-stripes)<br>
    **Partial** **System size** **Method** Compare the density along the chain and the charge and spin patterns on the cylinder. The 120-site chains and 48 x 4 cylinders are the paper's own method (non-Gaussian phonon frame with MPS electrons), not reference data, so they stay open. They need a block-sparse DMRG with particle-number or SU(2) symmetry first: the dense quimb backend of gaussianx.tn takes minutes per solve already for a 16-site chain at bond dimension 32.

- [ ] **[Jiang & Shi (2026) · Figs. 1, 3, 9, 11](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/jiang_2026_ngsmps/#arxiv260708176-fig-9-appendix-b2-torus-benchmark-ngs-mps-vs-ngs-ed)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-jiang-gallery-converged)<br>
    **Partial** **System size** **Method** Rerun the local gallery for Figs. 1, 3, 9(c) and 11 with the converged flag the alternating NGSMPS solver returns. Solves stopped at their iteration caps in the stored files: Fig. 1, rings at 12 and 18 of 60 open chains at 8 iterations with the energy still moving; Fig. 3, 17 of 152 points at 20; Fig. 9(c), 3 of 7 points at 35; Fig. 11, 16 of 27 solves at 18. Since 775d9e67 the multi-start also reaches lower minima than the stored ones in Figs. 3, 9(c) and 11. In Fig. 9(c) compare like with like: the main panel shows the translation-invariant branch of both the real-space and the momentum-space solver, and the lower energy of the translation-breaking state (1.2-2.6 t below NGSED on the doped tilted_8 torus) is reported beside it, not hidden. [**Partial**](https://github.com/LionSR/gaussianx/pull/246)


### Impurity screening and transport

- [ ] **[Ashida et al. (2018 PRL) · Figs. 1–4](https://sirui-lu.com/gaussianx/benchmarks/impurities/ashida_2018_kondo/#arxiv180105825-fig-2-kondo-screening-length-scaling-and-universal-cloud-collapse)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-ashida-screening)<br>
    **Partial** Check the quench and cloud curves first, then repeat the conductance scan. `reproduce_1801_05825.py` lists, runs and assembles the 124 points at the published sizes, including half-length, half-step and second-seed checks. [**Partial**](https://github.com/LionSR/gaussianx/pull/351)

- [ ] **[Ashida et al. (2018 PRB) · Figs. 7–10](https://sirui-lu.com/gaussianx/benchmarks/impurities/ashida_2018_kondo/#arxiv180203861-fig-8-steady-state-current-plateaus-across-bias-potentials)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-ashida-transport)<br>
    **Partial** **System size** Recover the reported GPU traces, fill missing biases and compare both curves with the paper.

- [ ] **[Shi, Cirac & Demler (2019) · Figs. 7–11](https://sirui-lu.com/gaussianx/benchmarks/impurities/shi_2019_anderson_holstein/#figure-7-pure-anderson-nonlinear-dc-differential-conductance-g-0)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-shi-pulses)<br>
    **Partial** Repeat the bias and pulse scans. Compare the traces at the published phonon couplings. [**Partial**](https://github.com/LionSR/gaussianx/pull/360)

- [ ] **[Shi, Cirac & Demler (2019) · Figs. 8–9](https://sirui-lu.com/gaussianx/benchmarks/impurities/shi_2019_anderson_holstein/#figure-8-pure-anderson-thz-pulse-transient-current-and-occupation-g-0)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-shi-pulses-g0-rerun)<br>
    **Inferred** **Convergence** Rerun Figs. 8-9 the way Figs. 10-11 are run, storing dt, Lambda and the quality numbers with each amplitude, and integrate all nine amplitudes to t = 100. About 40 core-hours on CPU nodes.

- [ ] **[Shi, Cirac & Demler (2019) · Fig. 12](https://sirui-lu.com/gaussianx/benchmarks/impurities/shi_2019_anderson_holstein/#figure-12-appendix-e-tight-binding-resonant-level-model-under-a-thz-pulse)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-shi-rlm-zero-mode)<br>
    **Partial** **Convention** Find the lead length and the initial occupation of the zero-energy level at eps_d = 0 behind Appendix E. Filling the level, chosen to match, gives N_tran(2) = 3.41e-3 (published 3.46e-3) but negative values for V_0 between 0.1 and 0.5, where the published curve is non-negative; leaving it empty gives 2.24e-3. Panel (c) is also 2-11% below the published curve.

- [ ] **[Wei, Shi et al. (2025) · Figs. 1–10](https://sirui-lu.com/gaussianx/benchmarks/impurities/wei_2025_sc_kondo/#fig-1d-e-1d-and-2d-ysr-singletdoublet-transitions-and-phase-boundaries)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-wei-transitions)<br>
    **Partial** **System size** Run the chain scan and compare the reported GPU traces before filling any gaps.

- [ ] **[Boutin & Bauer (2021) · Figs. 4–7](https://sirui-lu.com/gaussianx/benchmarks/lcgs/boutin_bauer_2021_impurity/#figure-4-siam-screening-cloud-collapse-and-exponential-kondo-length-scaling)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-boutin-screening)<br>
    **Partial** **System size** Figs. 1–3 already run at the published L = 500 (see the record). Use `--cluster` to check the collapse of the screening curves. Compare the exponents and screening lengths of Figs. 4 and 7 with the captions. The `--cluster` 2CK runs use 2L = 200. The published 2L = 400 at R = 25 takes 101 s per optimizer step on 2 CPU cores with the upper-triangle pair evaluation of PR #213, about 3,430 steps in all; it is running, and will continue from its checkpoint after the cluster maintenance of 22–24 December 2026. All SGS points are fixed-budget runs: quote the paper-size values with the drift band the record's note measures at local size (energies below 1e-4 relative; xi_K and the 2CK sign-change coupling g* fall with budget, so the fixed-budget values are upper estimates), and the exponents with their spread over fit windows.

- [ ] **[Bravyi & Gosset (2017) · Fig. 2](https://sirui-lu.com/gaussianx/benchmarks/lcgs/bravyi_gosset_2017_impurity/#bravyi-2017-fig-2)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-bravyi-lower-bound)<br>
    **Partial** **Method** Compute the semidefinite lower bound and plot the separation for one and two Gaussian states. Check that the rank-2 separation stays below $2\times10^{-6}$.

- [ ] **[Bello, Platero, Cirac & González-Tudela (2019) · Table S1](https://sirui-lu.com/gaussianx/benchmarks/waveguide_qed/bello_2019_topological_wqed/#bello-2019-table-s1)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-bello-bath-table)<br>
    **Partial** Add the three other baths and check each Yes or No entry of the table for an emitter in the middle of the gap.


### Bath resolution and lattice size

- [ ] **[Kraus & Cirac (2010) · Figs. 15, 17, 21](https://sirui-lu.com/gaussianx/benchmarks/fermi_hubbard/kraus_hubbard/#fig-15-10055284-trap-center-density-phase-maps-n_mathrmcenteru-mu)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-kraus-trap-maps)<br>
     The Fig. 15 and Fig. 17 maps are converged (1,763 of 1,764 points). Rerun the slow Fig. 21 ramps, record where they stop being reproducible, and compare the late ramp with the paper.

- [ ] **[Kraus, Lewenstein & Cirac (2013) · Table I, Fig. 2](https://sirui-lu.com/gaussianx/benchmarks/fermi_hubbard/kraus_hubbard/#table-i-13054577-10times-10-repulsive-hubbard-energies-and-pairing-witness-mathcalmrho)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-kraus-table1-rerun)<br>
    **Partial** The converged FSBS₄ lies below the published energy at (3, −0.5) and (6, −1.5) and 0.42 above it at (5, −1). Try more fixed-N starts at (5, −1), and compare S(π,π) at (6, −1.5), 48.1 here against the published 8.0.

- [ ] **[Ashida et al. (2019 PRL) · Fig. 4](https://sirui-lu.com/gaussianx/benchmarks/polarons/ashida_2019_boson_kondo/#1905-fig4)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-ashida-magnetization)<br>
    **Partial** **Inferred** **Basis cutoff** **Settings** The page shows the converged basis (160 modes, 4,800 grid points; 192 and 256 modes agree to within 2 kHz). The paper used 80 modes, which put the peaks off by up to 21% against the converged result. The peaks depend on the unreported penalty strength (the density law follows its schedule), and in the field scan the peak rises slowly with the field instead of following the paper's shift. Compare again once the penalty strength and the tabulated scattering potentials are known (question rydberg-spin-traces).

- [ ] **[Ashida et al. (2019 PRA) · Figs. 1, 3](https://sirui-lu.com/gaussianx/benchmarks/polarons/ashida_2019_boson_kondo/#1905b-fig1)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-ashida-revivals)<br>
    **Basis cutoff** **Settings** The page shows the converged basis (160 modes, 4,800 grid points); the paper used 80 modes, which put the precession peaks off by up to 21% against it. The revivals decay far more slowly than in the paper, also in the exact mean-field overlap. Compare again with the tabulated scattering potentials (question rydberg-spin-traces).

- [ ] **[Dolgirev et al. (2021) · Fig. 3(c–f)](https://sirui-lu.com/gaussianx/benchmarks/polarons/dolgirev_qu_fermi_polaron/#2008-fig3)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-dolgirev-ramsey)<br>
    **Inferred** Compare the time traces and peak positions at both momenta.

- [ ] **[Dolgirev et al. (2021) · Figs. 1(b–e), 10](https://sirui-lu.com/gaussianx/benchmarks/polarons/dolgirev_qu_fermi_polaron/#2008-fig1)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-dolgirev-collective-mode)<br>
    **Inferred** Rerun the Q* bisection and the DOS ground states to convergence, refuse capped solves, and check whether the equal-mass collective peak settles at 0.690 or 0.720 against the paper's 0.71.

- [ ] **[Kraus & Cirac (2010) · Figs. 10–11](https://sirui-lu.com/gaussianx/benchmarks/fermi_hubbard/kraus_hubbard/#fig-10-10055284-equal-time-spinspin-correlation-function-cmathbfy)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-kraus-spin-profile)<br>
    **Convention** Compare the profile along the published path, returning along the diagonal. The per-u Néel axis fit to the digitized Figs. 10 and 11 is stored in 1005_5284_fig10_axis_fit.csv; the paper's own axis choice remains unknown.

- [ ] **[Wahl, Haßler, Tu, Cirac & Schuch (2014) · Fig. 2](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#wahl-2014-fig-2)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-wahl-bulk)<br>
     Compare the axial and diagonal slopes with the paper's exponent and check them against the other grid sizes.

- [ ] **[Wahl, Haßler, Tu, Cirac & Schuch (2014) · Fig. 5](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#wahl-2014-fig-5)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-wahl-disorder)<br>
     Fit an exponential plus a constant and compare the extrapolated value with the paper.

- [ ] **[Wahl, Haßler, Tu, Cirac & Schuch (2014) · Fig. 9](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#wahl-2014-fig-9)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-wahl-entropy)<br>
     Fit the area-law coefficient at evenly spaced circumferences.

- [ ] **[Wahl, Haßler, Tu, Cirac & Schuch (2014) · Fig. 10](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#wahl-2014-fig-10)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-wahl-edge)<br>
     Compare the long-distance slopes after normalizing each inverse Fourier transform.

- [ ] **[González-Tudela & Cirac (2017), long paper · Figs. 13(a,c), 14(b)](https://sirui-lu.com/gaussianx/benchmarks/cavity_qed/gonzalez_tudela_2017_structured_bath/#pra-fig-13)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-gonzalez-tudela-lattice)<br>
    **Partial** Repeat the lattice runs on a larger lattice. Compare the ripples of Fig. 13(a) and the rate ratio of Fig. 14(b) at the weakest coupling. [**Partial**](https://github.com/LionSR/gaussianx/pull/168)

- [ ] **[Shi, Wu, González-Tudela & Cirac (2016) · Fig. 2](https://sirui-lu.com/gaussianx/benchmarks/waveguide_qed/shi_2016_boson_impurity/#shi-2016-fig-2)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-shi-2016-weak-coupling-energies)<br>
    **Partial** **System size** **Method** Add reference energies at the missing weak couplings, whose sectors are too large for exact diagonalization, and compare them with the ansatz lines.

- [ ] **[Shi, Wu, González-Tudela & Cirac (2016) · Fig. 3](https://sirui-lu.com/gaussianx/benchmarks/waveguide_qed/shi_2016_boson_impurity/#shi-2016-fig-3)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-shi-2016-weak-coupling-lengths)<br>
    **Partial** **System size** **Method** Add reference lengths down to the weakest published coupling and check whether the ansatz stays about 1% short.


### Basis size, sampling and timing

- [ ] **[Rodríguez-Guzmán et al. (2014) · Table I, Table II](https://sirui-lu.com/gaussianx/benchmarks/lcgs/rodriguez_guzman_2014_fed/#arxiv14082567-table-i-4times-4-ground-state-energies-per-site-en-in-t-units)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-rodriguez-projection)<br>
    **Basis cutoff** **Convergence** Match each published basis. Compare energy per site in Table I and total energy in Table II after symmetry projection.

- [ ] **[Rodríguez-Guzmán et al. (2014) · Figs. 2, 6–7](https://sirui-lu.com/gaussianx/benchmarks/lcgs/rodriguez_guzman_2014_fed/#arxiv14082567-table-i-4times-4-ground-state-energies-per-site-en-in-t-units)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-rodriguez-uncapped)<br>
    **Partial** **Basis cutoff** Rerun the 4 × 4 figures (Figs. 2, 6, 7) without the iteration cap, keep the lowest of the starts and store its convergence flag. Tables I–II are grown separately from the published bases.

- [ ] **[Cruz, Cirac & Wild (2026) · Figs. 5(b), 6, 12(b), 14](https://sirui-lu.com/gaussianx/benchmarks/lcgs/cruz_2026_beyond_mf/#figure-6-finite-size-scaling-crossings-2d-ising-collapse-igasampling-vj-1)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-cruz-sampling)<br>
    **Partial** **System size** **Convergence** Blocked on method. Single-fermion Metropolis chains do not equilibrate near T_c at L ≥ 8 (split R-hat 1.06–1.38 after up to 312 sweeps; 3 GPU-hours leave L = 18 far from equilibrium), so the published grid would need of order 10^3 GPU-hours. Add parallel tempering or cluster moves, then extend the sampling runs and compare both interactions with the published Ising scaling.

- [ ] **[Cruz, Cirac & Wild (2026) · Figs. 1–2](https://sirui-lu.com/gaussianx/benchmarks/lcgs/cruz_2026_beyond_mf/#figure-1-constrained-variance-minimization-flow-vj-1)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-cruz-minvar)<br>
    **Partial** Recompute the minimum-variance states with minimize_variance, which converges on the constrained manifold, store the convergence flag, and compare the variance density and the M2, entropy and IPR panels with the paper.

- [ ] **[Cruz, Cirac & Wild (2026) · Figs. 4, 8–10](https://sirui-lu.com/gaussianx/benchmarks/lcgs/cruz_2026_beyond_mf/#figure-9-long-time-krylov-variance-and-subspace-dimension-l-4-vj-1)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-cruz-krylov)<br>
    **Partial** **Basis cutoff** Compare both curves at L = 4, 6 and 8. Extend the L = 4 trace to the published final time Jt.

- [ ] **[Tosca et al. (2025) · Fig. 4](https://sirui-lu.com/gaussianx/benchmarks/lcgs/tosca_2025_vmg/#figure-4-three-mode-nonlocal-dissipative-kerr-ring-n-and-g1_12)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-tosca-ring)<br>
    **Partial** **Basis cutoff** Compare the Gaussian and Fock predictions across drive strengths and dissipation rates.

- [ ] **[Tosca et al. (2025) · Figs. 6–8](https://sirui-lu.com/gaussianx/benchmarks/lcgs/tosca_2025_vmg/#figure-6-2d-driven-dissipative-bosehubbard-steady-state-parity-and-finite-size-scaling)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-tosca-lattice)<br>
    **Partial** **System size** Check the finite-size scaling of both quantities and the relaxation trace at the largest size.

- [ ] **[Li & Tosca (2026) · Fig. 3(c,d)](https://sirui-lu.com/gaussianx/benchmarks/lcgs/li_2026_vmg_trajectories/#fig-3)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-li-lattice-gaussians)<br>
    **Partial** **Basis cutoff** **Sampling** Repeat the drive sweeps with four Gaussians once the convergence question for Fig. A1 is settled, and compare the peak heights.

- [ ] **[Schindler et al. (2022) · Figs. 1–2, 6](https://sirui-lu.com/gaussianx/benchmarks/spin_glasses/schindler_2022_qsk/#figure-1-ground-state-energy-accuracy-and-extensive-gcs-energy-gain)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-schindler-exact)<br>
    **Sampling** Check energy and magnetization against exact diagonalization. Average susceptibility over disorder.

- [ ] **[Schindler et al. (2022) · Fig. 5](https://sirui-lu.com/gaussianx/benchmarks/spin_glasses/schindler_2022_qsk/#figure-5-finite-longitudinal-disorder-crossover)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-schindler-disorder)<br>
    **Partial** **System size** Compare the crossover with the shorter scan at matching longitudinal fields.

- [ ] **[Mendonça, Wang & Jachymski (2026) · Fig. 5(c)](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/mendonca_2026_dicke_ising/#fig-5-computational-cost-bond-dimension-convergence-and-runtime-j-08)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-mendonca-timing)<br>
    **Partial** **Sampling** Compare the timing bars and record differences in hardware and software.

- [ ] **[Shchadilova et al. (2016) · Fig. 4(b)](https://sirui-lu.com/gaussianx/benchmarks/polarons/christianen_bose_polaron/#shchadilova-2016-fig-4)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-shchadilova-sct)<br>
    **Method** Check that the first iteration gives the single-excitation spectrum of panel (a), then compare the converged map with panel (b).


### Cavity and waveguide QED

- [ ] **[Ashida, Yokota, İmamoğlu & Demler (2022) · Fig. 9](https://sirui-lu.com/gaussianx/benchmarks/cavity_qed/ashida_2022_waveguide_qed/#fig-9-circuit-phase-boundary)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-ashida-frg-boundary)<br>
    **Partial** **Method** Implement the flow of the effective potential and compare the boundary with the digitized curve on both sides of the peak.

- [ ] **[Ashida, Yokota, İmamoğlu & Demler (2022) · Figs. 3, 5, 6(d–f)](https://sirui-lu.com/gaussianx/benchmarks/cavity_qed/ashida_2022_waveguide_qed/#fig-6-quench-dynamics)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-ashida-photon-cutoff)<br>
    **Partial** Repeat the spectrum and the three quenches with a larger photon cutoff and report the change in each curve. [**Partial**](https://github.com/LionSR/gaussianx/pull/149)


### Cavity modes and light–matter coupling

- [ ] **[Ashida et al. (2020) · Figs. 3(c), 8, 14](https://sirui-lu.com/gaussianx/benchmarks/cavity_qed/ashida_2020_cavity_ferroelectric/#ashida-2020-fig-8)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-ashida-eigenmode-sum)<br>
    **Method** Sum the fluctuation over all cavity branches up to the cutoff and compare the boundaries for all three interaction strengths.

- [ ] **[Mochida & Ashida (2024) · Figs. 2–4](https://sirui-lu.com/gaussianx/benchmarks/impurities/mochida_2024_cavity_kondo/#note-specify-the-cutoff-filling-and-momentum-dependence-of-the-exchange)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-mochida-one-length)<br>
    **Inferred** Fix one ring length per electron count and predict the other L-dependent features without retuning. Report the Eq. (A18) dip ratio over a range of L.



## Open questions

Each open question links to the comparison and the evidence needed to resolve it.

- [ ] **[Bose polarons · Shift the scattering length to match the peaks in Figs. 2 and 3](https://sirui-lu.com/gaussianx/benchmarks/polarons/christianen_bose_polaron/#note-shift-the-scattering-length-to-match-the-peaks-in-figs-2-and-3)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-shchadilova-coupling-shift)<br>
    **S2** **C4** **Inferred** **Settings** Find the momentum grid and the evaluation of the sum in Eq. (2) used for Figs. 2 and 3.

- [ ] **[Boson impurity bound states · Perturbative energy shift in Table I](https://sirui-lu.com/gaussianx/benchmarks/waveguide_qed/shi_2016_boson_impurity/#note-perturbative-energy-shift-in-table-i)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-shi-2016-table1-pg-shift)<br>
    **S2** **C4** **Formula** Check the derivation of the PG entry of Table I or the published version of the table for the factor under the root.

- [ ] **[Bosonic qubits · The central Wigner peak in Fig. 7 at amplitude four](https://sirui-lu.com/gaussianx/benchmarks/lcgs/bourassa_2021_bosonic/#note-the-central-wigner-peak-in-fig-7-at-amplitude-four)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-cat-state-cutoff)<br>
    **S2** **C3** **Basis cutoff** Compare the cutoff rule and retained trace after each optical operation at amplitude four.

- [ ] **[Cavity ferroelectric · Check the inputs and the mode sum behind Figs. 3(c), 8 and 14](https://sirui-lu.com/gaussianx/benchmarks/cavity_qed/ashida_2020_cavity_ferroelectric/#note-check-the-inputs-and-the-mode-sum-behind-figs-3c-8-and-14)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-ashida-variational-inputs)<br>
    **S4** **C4** **Missing input** **Method** Find the unit-cell volume, the weight and the criterion for the boundary in the original code, then repeat the calculation with the cavity eigenmode sum.

- [ ] **[Chiral GfPEPS · Check the correlation slopes in Fig. 2](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#note-check-the-correlation-slopes-in-fig-2)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-chiral-correlation-decay)<br>
    **S3** **C4** **Missing input** **Convention** Compare the original correlation data or plotting convention with the normalized trace norm at several distances along each direction.

- [ ] **[Dephasing wires · Check the evaluation time in Fig. 3(a)](https://sirui-lu.com/gaussianx/benchmarks/open_systems/dolgirev_2020_dephasing/#note-check-the-evaluation-time-in-fig-3a)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-dephasing-evaluation-time)<br>
    **S4** **C4** **Inferred** **Settings** Ask which time, in units of $1/J$, the plotted points use, and compare the momentum distribution of the inset at that time.

- [ ] **[Dephasing wires · Check the ring size behind Fig. 2(c)](https://sirui-lu.com/gaussianx/benchmarks/open_systems/dolgirev_2020_dephasing/#note-check-the-ring-size-behind-fig-2c)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-dephasing-relaxation-ring)<br>
    **S2** **C3** **Inferred** **System size** Compare the ring size and Fermi-sea filling used for Fig. 2(c) with the calculation at $t$ between 150 and 190.

- [ ] **[Dephasing wires · Check the matrix norm in Fig. S3(b)](https://sirui-lu.com/gaussianx/benchmarks/open_systems/dolgirev_2020_dephasing/#note-check-the-matrix-norm-in-fig-s3b)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-dephasing-polarization-norm)<br>
    **S2** **C4** **Inferred** **Convention** Confirm the norm and the window of sites used for the published curve.

- [ ] **[Electron–phonon · Peak heights and widths in Fig. 5](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/shi_2018_ngs/#note-peak-heights-and-widths-in-fig-5)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-polaron-linewidths)<br>
    **S3** **C4** **Inferred** **Sampling** **Settings** Recalculate all peaks with the original window, damping and normalization, keeping one setting across the spectrum.

- [ ] **[Electron–phonon · Variance minima in Figs. 6 and 7](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/shi_2018_ngs/#note-variance-minima-in-figs-6-and-7)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-phonon-variance-minima)<br>
    **S2** **C3** Compare the variance arrays before applying a color scale to separate plotting effects from dynamics.

- [ ] **[Electron–phonon · The zero-momentum profile in Fig. 7(a)](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/shi_2018_ngs/#note-the-zero-momentum-profile-in-fig-7a)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-ssh-momentum-labels)<br>
    **Plot labels** Check the source arrays and momentum labels for panels (a) and (d) to see if the same data appear twice.

- [ ] **[Electron–phonon · The absolute spin density in Fig. 10(b–c)](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/shi_2018_ngs/#note-the-absolute-spin-density-in-fig-10bc)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-spin-density-offset)<br>
    **S2** **C4** **Convention** Compare the original site densities and the subtracted reference density before correcting the offset.

- [ ] **[Electron–polariton bands · Lattice depth in Figs. 1 and 2](https://sirui-lu.com/gaussianx/benchmarks/cavity_qed/ashida_2021_cavity_qed/#note-lattice-depth-in-figs-1-and-2)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-ashida-lattice-depth)<br>
    **S4** **C4** **Inferred** **Settings** Ask the authors for the depth and units used in Figs. 1 and 2, or find them in the published code.

- [ ] **[Emitter in a waveguide · Photon number at the emitter after the quench](https://sirui-lu.com/gaussianx/benchmarks/cavity_qed/ashida_2022_waveguide_qed/#note-photon-number-at-the-emitter-after-the-quench)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-waveguide-emitter-occupancy)<br>
    **S4** **C4** **Convention** Ask for the operator and normalization used for the photon number at the emitter, or for the plotted data of one panel.

- [ ] **[Emitter in a waveguide · Rotating-wave dots in Fig. 5(a) above unit coupling](https://sirui-lu.com/gaussianx/benchmarks/cavity_qed/ashida_2022_waveguide_qed/#note-rotating-wave-dots-in-fig-5a-above-unit-coupling)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-waveguide-rwa-dots)<br>
    **S3** **C3** **Settings** Compare the couplings $\tilde g_n$ and the level splitting used for the published dots at one value of $g$ above 1.

- [ ] **[Emitter in a waveguide · Excitation energies without photons in Fig. 10](https://sirui-lu.com/gaussianx/benchmarks/cavity_qed/ashida_2022_waveguide_qed/#note-excitation-energies-without-photons-in-fig-10)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-waveguide-zero-photon-levels)<br>
    **S2** **C3** **Formula** Check which terms the published zero-photon points keep.

- [ ] **[Emitter in a waveguide · Array length in Fig. 2(a, b)](https://sirui-lu.com/gaussianx/benchmarks/cavity_qed/ashida_2022_waveguide_qed/#note-array-length-in-fig-2a-b)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-waveguide-displacement-size)<br>
    **S2** **C4** **Inferred** **Missing input** Confirm the array length and the plotted subset of modes. [**Inferred**](https://github.com/LionSR/gaussianx/blob/main/benchmarks/waveguide_qed/fig_xi_size_scan.csv)

- [ ] **[Entanglement growth · Draw the random state of Figs. 3 and 7 from the original coefficients](https://sirui-lu.com/gaussianx/benchmarks/bosonic_geometry/hackl_2018_entanglement_production/#note-draw-the-random-state-of-figs-3-and-7-from-the-original-coefficients)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-hackl-random-coefficients)<br>
    **S2** **C5** **Missing input** Obtain the coefficients or the plotted data from the authors and rerun both figures.

- [ ] **[Entanglement growth · Check why the two largest truncations overlap in Fig. 7(a)](https://sirui-lu.com/gaussianx/benchmarks/bosonic_geometry/hackl_2018_entanglement_production/#note-check-why-the-two-largest-truncations-overlap-in-fig-7a)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-hackl-fig7-truncation)<br>
    **S2** **C4** **Basis cutoff** Ask for the truncation convention and the coefficients, or digitize both marker sets in the published panel.

- [ ] **[Gauged GfPEPS · Use the gap of two rows](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/zohar_2015_gauged_gfpeps/#note-use-the-gap-of-two-rows)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-zohar-gap-convention)<br>
    **S3** **C4** **Missing input** **Convention** Confirm the definition of the transfer matrix in the authors' code or text.

- [ ] **[Gauged GfPEPS · Find the settings behind Fig. 10](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/zohar_2015_gauged_gfpeps/#note-find-the-settings-behind-fig-10)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-zohar-loop-correlator)<br>
    **S4** **C4** **Inferred** **Settings** Ask the authors which circumference and row offset produced the plotted points.

- [ ] **[Gauged GfPEPS · Find the point behind the (0, 5) curve of Fig. 13](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/zohar_2015_gauged_gfpeps/#note-find-the-point-behind-the-0-5-curve-of-fig-13)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-zohar-gap-curve-point)<br>
    **S3** **C3** **Inferred** **Plot labels** Ask the authors which point produced the curve labelled (0, 5).

- [ ] **[Gauged GfPEPS · Use circumference 8 for Fig. 19](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/zohar_2015_gauged_gfpeps/#note-use-circumference-8-for-fig-19)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-zohar-wilson-cut-circumference)<br>
    **S2** **C4** **Inferred** **Missing input** Confirm the circumference used for this figure.

- [ ] **[Gaussian geometry · Individual phase trajectories in Fig. 4](https://sirui-lu.com/gaussianx/benchmarks/bosonic_geometry/foundations_u3/#note-individual-phase-trajectories-in-fig-4)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-hamiltonian-phase-traces)<br>
    **Sampling** **Missing input** Replay the original Hamiltonians, or regenerate them from the seed and sampling rule, to compare the phases point by point.

- [ ] **[Heavy impurities · Fixed scale of the bottom-of-band weights in Fig. 11(e, f)](https://sirui-lu.com/gaussianx/benchmarks/polarons/schmidt_2018_fermi_fda/#note-fixed-scale-of-the-bottom-of-band-weights-in-fig-11e-f)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-schmidt-fda-bottom-band-scale)<br>
    **S3** **C4** **Inferred** **Missing input** **Convention** Compare only ratios or slopes of the weights in Fig. 11(e, f), or obtain the authors' rescaling of $\tilde C_\alpha$.

- [ ] **[Hubbard spectra · The pairing entry in Table I](https://sirui-lu.com/gaussianx/benchmarks/fermi_hubbard/kraus_osborne_2012_dispersion/#note-the-pairing-entry-in-table-i)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-hubbard-pairing-average)<br>
    **S3** **C4** **Convention** Evaluate all three columns from the original pairing matrix and averaging code.

- [ ] **[Hubbard–Holstein · Test the missing pulse width against all four curves in Fig. 5](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/wang_2020_ngsed/#note-test-the-missing-pulse-width-against-all-four-curves-in-fig-5)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-pump-pulse-width)<br>
    **S3** **C4** **Missing input** **Settings** Use the original pulse or numerical traces to test the late-time pairing oscillations as well as the four extrema.

- [ ] **[Hubbard–Holstein · Fourier settings in Fig. 8](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/wang_2020_ngsed/#note-fourier-settings-in-fig-8)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-post-pump-spectra)<br>
    **Sampling** **Settings** Recompute the doped spectra with the original sampling interval, window and transform range.

- [ ] **[Impurity Gaussian rank · Check the energy listed for n = 40 and U = 1](https://sirui-lu.com/gaussianx/benchmarks/lcgs/bravyi_gosset_2017_impurity/#note-check-the-energy-listed-for-n-40-and-u-1)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-majorana-chain-energy)<br>
    **S3** **C5** **Precision** Compare the eighth digit of the listed energy and the lower bound at this size with the original output.

- [ ] **[Impurity Gaussian rank · Check the elliptic parameter behind Fig. 1](https://sirui-lu.com/gaussianx/benchmarks/lcgs/bravyi_gosset_2017_impurity/#note-check-the-elliptic-parameter-behind-fig-1)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-zolotarev-elliptic-parameter)<br>
    **S2** **C3** **Inferred** **Convention** Compare the plotted values with both conventions at one degree and one value of $\omega$.

- [ ] **[Lossy cavities · Initial displacement in Fig. 7](https://sirui-lu.com/gaussianx/benchmarks/lcgs/tosca_2025_vmg/#note-initial-displacement-in-fig-7)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-initial-boson-occupation)<br>
    **S3** **C4** **Sampling** **Settings** Use the original displacement samples to predict the initial occupation without fitting its plotted value.

- [ ] **[Monitored cavities · Slower convergence in the number of Gaussians than in Fig. A1](https://sirui-lu.com/gaussianx/benchmarks/lcgs/li_2026_vmg_trajectories/#note-slower-convergence-in-the-number-of-gaussians-than-in-fig-a1)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-li-gaussian-convergence)<br>
    **S3** **C3** **Sampling** **Convergence** Run the ring with $N_c = 5$ and $6$ to see where the values stop falling, repeat the metric-shift check on the $6 \times 6$ lattice, count the step-guard actions per trajectory, and extend the ring runs to $\gamma t = 240$ with 512 trajectories. Compare with the paper once its averaging window and trajectory count are known ([li-sampling-settings](https://sirui-lu.com/gaussianx/benchmarks/lcgs/li_2026_vmg_trajectories/#note-sampling-settings-the-paper-does-not-give)).

- [ ] **[Monitored cavities · Sampling settings the paper does not give](https://sirui-lu.com/gaussianx/benchmarks/lcgs/li_2026_vmg_trajectories/#note-sampling-settings-the-paper-does-not-give)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-li-sampling-settings)<br>
    **Sampling** **Missing input** Ask the authors for the trajectory counts, windows, time steps and the $N_c$ of each curve in Fig. 3(c)–(d).

- [ ] **[Photonic lattice bath · Compare the cut contributions at separation two in Fig. 4](https://sirui-lu.com/gaussianx/benchmarks/cavity_qed/gonzalez_tudela_2017_structured_bath/#note-compare-the-cut-contributions-at-separation-two-in-fig-4)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-structured-bath-cut-contributions)<br>
    **S3** **C4** **Inferred** **Settings** Find the upper limit or the time used for the cut integrals in Fig. 4(d,e).

- [ ] **[Photonic lattice bath · Check the weakest-coupling series in Fig. 14(b)](https://sirui-lu.com/gaussianx/benchmarks/cavity_qed/gonzalez_tudela_2017_structured_bath/#note-check-the-weakest-coupling-series-in-fig-14b)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-structured-bath-superradiant-rate)<br>
    **S3** **C4** **Settings** Find the coupling, the method and the two crossing times used for the $g = 0.05J$ series.

- [ ] **[Photonic lattice bath · Check the asymptotic lines in Fig. 12](https://sirui-lu.com/gaussianx/benchmarks/cavity_qed/gonzalez_tudela_2017_structured_bath/#note-check-the-asymptotic-lines-in-fig-12)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-structured-bath-asymptote)<br>
    **S2** **C4** **Formula** Find the expression or the reference rate used for the solid lines.

- [ ] **[Photonic lattice bath · Check the vertical scale of Fig. 1(b)](https://sirui-lu.com/gaussianx/benchmarks/cavity_qed/gonzalez_tudela_2017_structured_bath/#note-check-the-vertical-scale-of-fig-1b)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-structured-bath-self-energy-scale)<br>
    **S2** **C4** **Convention** Find the coupling and normalization used for this panel.

- [ ] **[Rydberg impurities · The original scattering potential and spin penalty](https://sirui-lu.com/gaussianx/benchmarks/polarons/ashida_2019_boson_kondo/#note-the-original-scattering-potential-and-spin-penalty)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-rydberg-spin-traces)<br>
    **Missing input** **Settings** Recompute the time traces with the tabulated scattering phase shifts and the density-dependent spin penalty.

- [ ] **[Screening clouds · Iteration counts in the rank-growth curves](https://sirui-lu.com/gaussianx/benchmarks/lcgs/boutin_bauer_2021_impurity/#note-iteration-counts-in-the-rank-growth-curves)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-rank-growth-steps)<br>
    **Settings** **Method** Match the fixed step size and random rotation amplitude when adding a state, then compare the iteration counts.

- [ ] **[Superconductivity · The staggered gap in Fig. 3(a)](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/shi_2020_thermal/#note-the-staggered-gap-in-fig-3a)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-staggered-pairing-gap)<br>
    **S4** **C3** **Convergence** Repeat both cuts with the same initial states, continuation steps and stopping tolerances to identify the solution branch.

- [ ] **[Topological waveguide · Amplitude scale of the bound states in Fig. 3A](https://sirui-lu.com/gaussianx/benchmarks/waveguide_qed/bello_2019_topological_wqed/#note-amplitude-scale-of-the-bound-states-in-fig-3a)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-bello-bound-state-scale)<br>
    **S2** **C3** **Inferred** **Convention** Find the quantity and normalization used for the bars.

- [ ] **[Topological waveguide · Definition of the localization length in Fig. 3B](https://sirui-lu.com/gaussianx/benchmarks/waveguide_qed/bello_2019_topological_wqed/#note-definition-of-the-localization-length-in-fig-3b)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-bello-localization-fit)<br>
    **Inferred** **Missing input** Find the fit used for a disordered bound state, then recompute the means and deviations.

- [ ] **[Topological waveguide · Chemical potentials in the right column of Fig. 4B](https://sirui-lu.com/gaussianx/benchmarks/waveguide_qed/bello_2019_topological_wqed/#note-chemical-potentials-in-the-right-column-of-fig-4b)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-bello-chemical-potentials)<br>
    **Missing input** Find the chemical potentials of the plotted curves and the definition used at zero distance.

- [ ] **[Topological waveguide · Prefactor of the long-time expansion in Sec. S2](https://sirui-lu.com/gaussianx/benchmarks/waveguide_qed/bello_2019_topological_wqed/#note-prefactor-of-the-long-time-expansion-in-sec-s2)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-bello-edge-decay-prefactor)<br>
    **S1** **C5** **Formula** Compare with the supplement published in Science Advances.

- [ ] **[Topological waveguide · Sign in the three-level frequency of Sec. S5](https://sirui-lu.com/gaussianx/benchmarks/waveguide_qed/bello_2019_topological_wqed/#note-sign-in-the-three-level-frequency-of-sec-s5)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-bello-three-level-frequency)<br>
    **S1** **C5** **Formula** Compare with the supplement published in Science Advances.

- [ ] **[Trapped ions · Energy offsets in Fig. S3](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/knoerzer_2021_ions/#note-energy-offsets-in-fig-s3)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-ion-energy-offsets)<br>
    **S2** **C3** **Settings** **Convergence** Check the exchange calibration, particle-number constraint and convergence logs before comparing absolute energies.

- [ ] **[Trapped ions · Bragg peaks in Fig. S5(a,c)](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/knoerzer_2021_ions/#note-bragg-peaks-in-fig-s5ac)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-ion-bragg-peaks)<br>
    **S4** **C3** **Convergence** Compare the initial density profiles and final energies in both panels to identify competing states.
