<!-- Generated from docs/benchmarks/*.yml and subject data by docs/scripts/benchmark_pages.py -->

# Reproduction queue

Open a task and copy its prompt into a coding assistant, or contribute a result yourself. A source line or a saved measurement can settle a question.

[Browse tasks and copy prompts](https://sirui-lu.com/gaussianx/benchmarks/queue/) · [Submit a result](contributions/README.md) · [Propose a task](../docs/benchmarks/protocol.md#propose-a-task)

## To check

- [ ] **[Ashida, Yokota, İmamoğlu & Demler (2022) · Fig. 3](https://sirui-lu.com/gaussianx/benchmarks/cavity_qed/ashida_2022_waveguide_qed/#fig-3-excitation-spectrum)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-ashida-spectrum-levels)<br>
    **Partial** **Basis cutoff** Digitize the published closeups and compare the level positions with the saved spectrum.

- [ ] **[Mochida & Ashida (2024) · Fig. 4](https://sirui-lu.com/gaussianx/benchmarks/impurities/mochida_2024_cavity_kondo/#note-check-the-electron-count-in-fig-4)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-mochida-cutoff)<br>
    **Inferred** **Settings** Check the original plotting inputs for the electron count and the cutoff setting the horizontal scale.

- [ ] **[Hackl, Bianchi, Modak & Rigol (2018) · Figs. 1–2, 4–6](https://sirui-lu.com/gaussianx/benchmarks/bosonic_geometry/hackl_2018_entanglement_production/#hackl-2018-fig-2)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-hackl-digitized-curves)<br>
     Report the largest difference from the saved trajectories. The present comparison is by eye.

- [ ] **[Knörzer et al. (2021) · Fig. 1(b)](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/knoerzer_2021_ions/#note-compare-squared-frequencies-and-check-the-stiffness-in-fig-1b)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-knoerzer-stiffness)<br>
    **Inferred** **Settings** **Convention** Identify the quantity and coefficient used by the original plotting code.

- [ ] **[Wei, Shi et al. (2025) · Figs. 1–2](https://sirui-lu.com/gaussianx/benchmarks/impurities/wei_2025_sc_kondo/#fig-1d-e-1d-and-2d-ysr-singletdoublet-transitions-and-phase-boundaries)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-wei-run-sizes)<br>
    **Partial** **System size** Tag each point as cached or new. Record both lead lengths for each transport run.


## To reproduce

### Electron–phonon models

- [ ] **[Knörzer et al. (2021) · Figs. 2, S6(b)](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/knoerzer_2021_ions/#figure-2-spinholstein-phase-diagram)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-knoerzer-ions)<br>
    **Partial** **System size** Compare both phase diagrams and extend the wall fit using the square root of the second moment.

- [ ] **[Mei et al. (2022) · Fig. S5](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/mei_2022_rabi_hubbard/#arxiv211003227-sm-fig-s5-uniform-chain-dmrgngsmps-finite-size-scaling)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-mei-uniform-chain)<br>
    **Partial** **System size** Check whether the longer chains follow the same scaling curve near the transition.

- [ ] **[Wang et al. (2020) · Figs. 2–10](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/wang_2020_ngsed/#arxiv191001792-fig-5-structure-factors-phase-maps-and-excitation-gap-omega-5t)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-wang-equilibrium)<br>
    **Partial** **System size** Finish the missing scans and check the phase maps and gap per site against the paper.

- [ ] **[Wang et al. (2021) · Figs. 2–4, 6–8](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/wang_2020_ngsed/#companion-benchmark-td-ngsed-pump-dynamics-arxiv210103495)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-wang-pump)<br>
    **Partial** **System size** Repeat the pump scans and compare both time traces relative to their initial values.

- [ ] **[Jiang & Shi (2026) · Figs. 2–6](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/jiang_2026_ngsmps/#arxiv260708176-fig-2-1d-macroscopic-phase-separation-and-luttinger-liquid-correlations)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-jiang-stripes)<br>
    **Partial** **System size** Compare the density along the chain and the charge and spin patterns on the cylinder.


### Impurity screening and transport

- [ ] **[Ashida et al. (2018 PRL) · Figs. 1–4](https://sirui-lu.com/gaussianx/benchmarks/impurities/ashida_2018_kondo/#arxiv180105825-fig-2-kondo-screening-length-scaling-and-universal-cloud-collapse)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-ashida-screening)<br>
    **Partial** **System size** Check the quench and cloud curves first, then repeat the conductance scan.

- [ ] **[Ashida et al. (2018 PRB) · Figs. 7–10](https://sirui-lu.com/gaussianx/benchmarks/impurities/ashida_2018_kondo/#arxiv180203861-fig-8-steady-state-current-plateaus-across-bias-potentials)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-ashida-transport)<br>
    **Partial** **System size** Recover the reported GPU traces, fill missing biases and compare both curves with the paper.

- [ ] **[Shi, Cirac & Demler (2019) · Figs. 7–11](https://sirui-lu.com/gaussianx/benchmarks/impurities/shi_2019_anderson_holstein/#figure-7-pure-anderson-nonlinear-dc-differential-conductance-g-0)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-shi-pulses)<br>
    **Partial** **System size** Repeat the bias and pulse scans. Compare the traces at the published phonon couplings.

- [ ] **[Wei, Shi et al. (2025) · Figs. 1–10](https://sirui-lu.com/gaussianx/benchmarks/impurities/wei_2025_sc_kondo/#fig-1d-e-1d-and-2d-ysr-singletdoublet-transitions-and-phase-boundaries)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-wei-transitions)<br>
    **Partial** **System size** Run the chain scan and compare the reported GPU traces before filling any gaps.

- [ ] **[Boutin & Bauer (2021) · Figs. 1–7](https://sirui-lu.com/gaussianx/benchmarks/lcgs/boutin_bauer_2021_impurity/#figure-3-siam-spin-spin-correlations-and-integrated-screening-cloud)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-boutin-screening)<br>
    **Partial** **System size** Use `--cluster` to check the large-bath extrapolation and the collapse of the screening curves.


### Bath resolution and lattice size

- [ ] **[Ashida et al. (2019 PRL) · Fig. 4](https://sirui-lu.com/gaussianx/benchmarks/polarons/ashida_2019_boson_kondo/#1905-fig4)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-ashida-magnetization)<br>
    **Partial** **Basis cutoff** Compare peak frequencies across the density and magnetic-field scans.

- [ ] **[Ashida et al. (2019 PRA) · Figs. 1, 3](https://sirui-lu.com/gaussianx/benchmarks/polarons/ashida_2019_boson_kondo/#1905b-fig1)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-ashida-revivals)<br>
    **Partial** **Basis cutoff** Repeat the scans and compare the late-time signal and peak positions at each density.

- [ ] **[Dolgirev et al. (2021) · Fig. 3(c–f)](https://sirui-lu.com/gaussianx/benchmarks/polarons/dolgirev_qu_fermi_polaron/#2008-fig3)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-dolgirev-ramsey)<br>
    **Partial** **System size** Compare the time traces and peak positions at both momenta.

- [ ] **[Kraus & Cirac (2010) · Fig. 10](https://sirui-lu.com/gaussianx/benchmarks/fermi_hubbard/kraus_hubbard/#fig-10-10055284-equal-time-spinspin-correlation-function-cmathbfy)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-kraus-spin-profile)<br>
    **Partial** **System size** Compare the profile along the published path, returning along the diagonal.

- [ ] **[Wahl, Haßler, Tu, Cirac & Schuch (2014) · Fig. 2](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#wahl-2014-fig-2)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-wahl-bulk)<br>
    **Partial** **System size** Compare the axial and diagonal slopes with the smaller grid at matching separations.

- [ ] **[Wahl, Haßler, Tu, Cirac & Schuch (2014) · Fig. 5](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#wahl-2014-fig-5)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-wahl-disorder)<br>
    **Partial** **Sampling** Fit an exponential plus a constant and compare the extrapolated value with the paper.

- [ ] **[Wahl, Haßler, Tu, Cirac & Schuch (2014) · Fig. 9](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#wahl-2014-fig-9)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-wahl-entropy)<br>
    **Partial** **System size** Fit the area-law coefficient at evenly spaced circumferences.

- [ ] **[Wahl, Haßler, Tu, Cirac & Schuch (2014) · Fig. 10](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#wahl-2014-fig-10)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-wahl-edge)<br>
    **Partial** **System size** Compare the long-distance slopes after normalizing each inverse Fourier transform.


### Basis size, sampling and timing

- [ ] **[Rodríguez-Guzmán et al. (2014) · Table I, Table II](https://sirui-lu.com/gaussianx/benchmarks/lcgs/rodriguez_guzman_2014_fed/#arxiv14082567-table-i-4times-4-ground-state-energies-per-site-en-in-t-units)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-rodriguez-projection)<br>
    **Partial** **Basis cutoff** Match each published basis. Compare energy per site in Table I and total energy in Table II after symmetry projection.

- [ ] **[Cruz, Cirac & Wild (2026) · Figs. 5(b), 6, 12(b), 14](https://sirui-lu.com/gaussianx/benchmarks/lcgs/cruz_2026_beyond_mf/#figure-6-finite-size-scaling-crossings-2d-ising-collapse-igasampling-vj-1)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-cruz-sampling)<br>
    **Partial** **System size** Extend the sampling runs and compare both interactions with the published Ising scaling.

- [ ] **[Cruz, Cirac & Wild (2026) · Figs. 4, 8–10](https://sirui-lu.com/gaussianx/benchmarks/lcgs/cruz_2026_beyond_mf/#figure-9-long-time-krylov-variance-and-subspace-dimension-l-4-vj-1)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-cruz-krylov)<br>
    **Partial** **Basis cutoff** Compare both curves at L = 4, 6 and 8. Extend the L = 4 trace to the published final time Jt.

- [ ] **[Tosca et al. (2025) · Fig. 4](https://sirui-lu.com/gaussianx/benchmarks/lcgs/tosca_2025_vmg/#figure-4-three-mode-nonlocal-dissipative-kerr-ring-n-and-g1_12)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-tosca-ring)<br>
    **Partial** **Basis cutoff** Compare the Gaussian and Fock predictions across drive strengths and dissipation rates.

- [ ] **[Tosca et al. (2025) · Figs. 6–8](https://sirui-lu.com/gaussianx/benchmarks/lcgs/tosca_2025_vmg/#figure-6-2d-driven-dissipative-bosehubbard-steady-state-parity-and-finite-size-scaling)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-tosca-lattice)<br>
    **Partial** **System size** Check the finite-size scaling of both quantities and the relaxation trace at the largest size.

- [ ] **[Schindler et al. (2022) · Figs. 1–2, 6](https://sirui-lu.com/gaussianx/benchmarks/spin_glasses/schindler_2022_qsk/#figure-1-ground-state-energy-accuracy-and-extensive-gcs-energy-gain)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-schindler-exact)<br>
    **Partial** Check energy and magnetization against exact diagonalization. Average susceptibility over disorder.

- [ ] **[Schindler et al. (2022) · Fig. 5](https://sirui-lu.com/gaussianx/benchmarks/spin_glasses/schindler_2022_qsk/#figure-5-finite-longitudinal-disorder-crossover)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-schindler-disorder)<br>
    **Partial** **System size** Compare the crossover with the shorter scan at matching longitudinal fields.

- [ ] **[Mendonça, Wang & Jachymski (2026) · Fig. 5(c)](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/mendonca_2026_dicke_ising/#fig-5-computational-cost-bond-dimension-convergence-and-runtime-j-08)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-mendonca-timing)<br>
    **Partial** **Sampling** Compare the timing bars and record differences in hardware and software.

- [ ] **[Shchadilova et al. (2016) · Fig. 4(b)](https://sirui-lu.com/gaussianx/benchmarks/polarons/christianen_bose_polaron/#shchadilova-2016-fig-4)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-shchadilova-sct)<br>
    **Partial** **Method** Check that the first iteration gives the single-excitation spectrum of panel (a), then compare the converged map with panel (b).


### Cavity and waveguide QED

- [ ] **[Ashida, Yokota, İmamoğlu & Demler (2022) · Fig. 9](https://sirui-lu.com/gaussianx/benchmarks/cavity_qed/ashida_2022_waveguide_qed/#fig-9-circuit-phase-boundary)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-ashida-frg-boundary)<br>
    **Partial** **Method** Implement the flow of the effective potential and compare the boundary with the digitized curve on both sides of the peak.

- [ ] **[Ashida, Yokota, İmamoğlu & Demler (2022) · Figs. 3, 5, 6(d–f)](https://sirui-lu.com/gaussianx/benchmarks/cavity_qed/ashida_2022_waveguide_qed/#fig-6-quench-dynamics)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-ashida-photon-cutoff)<br>
    **Partial** Repeat the spectrum and the three quenches with a larger photon cutoff and report the change in each curve. [**Partial**](https://github.com/LionSR/gaussianx/pull/149)



## Open questions

Each open question links to the comparison and the evidence needed to resolve it.

- [ ] **[Bose polarons · Shift the scattering length to match the peaks in Figs. 2 and 3](https://sirui-lu.com/gaussianx/benchmarks/polarons/christianen_bose_polaron/#note-shift-the-scattering-length-to-match-the-peaks-in-figs-2-and-3)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-shchadilova-coupling-shift)<br>
    **S2** **C4** **Inferred** **Settings** Find the momentum grid and the evaluation of the sum in Eq. (2) used for Figs. 2 and 3.

- [ ] **[Bosonic qubits · The central Wigner peak in Fig. 7 at amplitude four](https://sirui-lu.com/gaussianx/benchmarks/lcgs/bourassa_2021_bosonic/#note-the-central-wigner-peak-in-fig-7-at-amplitude-four)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-cat-state-cutoff)<br>
    **S2** **C3** **Basis cutoff** Compare the cutoff rule and retained trace after each optical operation at amplitude four.

- [ ] **[Chiral GfPEPS · Check the correlation slopes in Fig. 2](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#note-check-the-correlation-slopes-in-fig-2)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-chiral-correlation-decay)<br>
    **S3** **C4** **Missing input** **Convention** Compare the original correlation data or plotting convention with the normalized trace norm at several distances along each direction.

- [ ] **[Electron–phonon · Peak heights and widths in Fig. 5](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/shi_2018_ngs/#note-peak-heights-and-widths-in-fig-5)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-polaron-linewidths)<br>
    **S3** **C4** **Sampling** **Settings** Recalculate all peaks with the original window, damping and normalization, keeping one setting across the spectrum.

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

- [ ] **[Gaussian geometry · Individual phase trajectories in Fig. 4](https://sirui-lu.com/gaussianx/benchmarks/bosonic_geometry/foundations_u3/#note-individual-phase-trajectories-in-fig-4)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-hamiltonian-phase-traces)<br>
    **Sampling** **Missing input** Replay the original Hamiltonians, or regenerate them from the seed and sampling rule, to compare the phases point by point.

- [ ] **[Hubbard spectra · The pairing entry in Table I](https://sirui-lu.com/gaussianx/benchmarks/fermi_hubbard/kraus_osborne_2012_dispersion/#note-the-pairing-entry-in-table-i)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-hubbard-pairing-average)<br>
    **S3** **C4** **Convention** Evaluate all three columns from the original pairing matrix and averaging code.

- [ ] **[Hubbard–Holstein · Test the missing pulse width against all four curves in Fig. 5](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/wang_2020_ngsed/#note-test-the-missing-pulse-width-against-all-four-curves-in-fig-5)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-pump-pulse-width)<br>
    **S3** **C4** **Missing input** **Settings** Use the original pulse or numerical traces to test the late-time pairing oscillations as well as the four extrema.

- [ ] **[Hubbard–Holstein · Fourier settings in Fig. 8](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/wang_2020_ngsed/#note-fourier-settings-in-fig-8)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-post-pump-spectra)<br>
    **Sampling** **Settings** Recompute the doped spectra with the original sampling interval, window and transform range.

- [ ] **[Lossy cavities · Initial displacement in Fig. 7](https://sirui-lu.com/gaussianx/benchmarks/lcgs/tosca_2025_vmg/#note-initial-displacement-in-fig-7)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-initial-boson-occupation)<br>
    **S3** **C4** **Sampling** **Settings** Use the original displacement samples to predict the initial occupation without fitting its plotted value.

- [ ] **[Rydberg impurities · The original scattering potential and spin penalty](https://sirui-lu.com/gaussianx/benchmarks/polarons/ashida_2019_boson_kondo/#note-the-original-scattering-potential-and-spin-penalty)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-rydberg-spin-traces)<br>
    **Missing input** **Settings** Recompute the time traces with the tabulated scattering phase shifts and the density-dependent spin penalty.

- [ ] **[Screening clouds · Iteration counts in the rank-growth curves](https://sirui-lu.com/gaussianx/benchmarks/lcgs/boutin_bauer_2021_impurity/#note-iteration-counts-in-the-rank-growth-curves)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-rank-growth-steps)<br>
    **Settings** **Method** Match the fixed step size and random rotation amplitude when adding a state, then compare the iteration counts.

- [ ] **[Superconductivity · The staggered gap in Fig. 3(a)](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/shi_2020_thermal/#note-the-staggered-gap-in-fig-3a)** · [Run a calculation](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-staggered-pairing-gap)<br>
    **S4** **C3** **Convergence** Repeat both cuts with the same initial states, continuation steps and stopping tolerances to identify the solution branch.

- [ ] **[Trapped ions · Energy offsets in Fig. S3](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/knoerzer_2021_ions/#note-energy-offsets-in-fig-s3)** · [Check a source](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-ion-energy-offsets)<br>
    **S2** **C3** **Settings** **Convergence** Check the exchange calibration, particle-number constraint and convergence logs before comparing absolute energies.

- [ ] **[Trapped ions · Bragg peaks in Fig. S5(a,c)](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/knoerzer_2021_ions/#note-bragg-peaks-in-fig-s5ac)** · [Share data](https://sirui-lu.com/gaussianx/benchmarks/queue/#task-ion-bragg-peaks)<br>
    **S4** **C3** **Convergence** Compare the initial density profiles and final energies in both panels to identify competing states.
