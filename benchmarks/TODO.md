<!-- Generated from docs/benchmarks/queue.yml by docs/scripts/benchmark_pages.py -->

# Reproduction queue

[To reproduce](#to-reproduce) · [To check](#to-check) · [Open questions](#open-questions) · [Reproduction protocol](../docs/benchmarks/protocol.md)

Pick a result and check for saved data first. When a comparison is complete, link the run and its limits here. If an input is missing, leave the question open and say what would help.

## To reproduce

### Electron–phonon models

- [ ] [Knörzer et al. · Figs. 2, S6(b)](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/knoerzer_2021_ions/#figure-2-spinholstein-phase-diagram)<br>
    Compare phase boundaries at both fillings on 48 ions and extend the domain-wall width extrapolation to 400 ions.
- [ ] [Mei et al. · Fig. S5](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/mei_2022_rabi_hubbard/#arxiv211003227-sm-fig-s5-uniform-chain-dmrgngsmps-finite-size-scaling)<br>
    Extend the uniform chain to 30 ions and compare the finite-size collapse with the 24-ion cutoff.
- [ ] [Wang et al. (2020) · Figs. 2–10](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/wang_2020_ngsed/#arxiv191001792-fig-5-structure-factors-phase-maps-and-excitation-gap-omega-5t)<br>
    Run the remaining equilibrium NGSED scans on a 4 × 4 cluster and compare the phase boundaries and excitation gap.
- [ ] [Wang et al. (2021) · Figs. 2–4, 6–8](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/wang_2020_ngsed/#companion-benchmark-td-ngsed-pump-dynamics-arxiv210103495)<br>
    Run the 4 × 4 pump scans at 12.5% doping and compare the pairing and charge correlation lengths.
- [ ] [Jiang & Shi · Figs. 2–6](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/jiang_2026_ngsmps/#arxiv260708176-fig-2-1d-macroscopic-phase-separation-and-luttinger-liquid-correlations)<br>
    Run MPS on a 120-site chain and a 48 × 4 cylinder to compare phase separation and stripe profiles.

### Impurity screening and transport

- [ ] [Ashida et al. (2018 PRL) · Figs. 1–4](https://sirui-lu.com/gaussianx/benchmarks/impurities/ashida_2018_kondo/#arxiv180105825-fig-2-kondo-screening-length-scaling-and-universal-cloud-collapse)<br>
    Compare screening and relaxation at L = 400, then repeat the conductance scan with 200 sites per lead.
- [ ] [Ashida et al. (2018 PRB) · Figs. 7–10](https://sirui-lu.com/gaussianx/benchmarks/impurities/ashida_2018_kondo/#arxiv180203861-fig-8-steady-state-current-plateaus-across-bias-potentials)<br>
    Recover the reported runs with 100 sites per lead, fill any missing biases and compare current plateaus and differential conductance.
- [ ] [Shi, Cirac & Demler · Figs. 7–11](https://sirui-lu.com/gaussianx/benchmarks/impurities/shi_2019_anderson_holstein/#figure-7-pure-anderson-nonlinear-dc-differential-conductance-g-0)<br>
    Repeat the bias and pulse scans with 100 sites per lead and compare the conductance, transient current and transferred charge.
- [ ] [Wei et al. · Figs. 1–10](https://sirui-lu.com/gaussianx/benchmarks/impurities/wei_2025_sc_kondo/#fig-1d-e-1d-and-2d-ysr-singletdoublet-transitions-and-phase-boundaries)<br>
    Run the 401-site transition scan and compare quench and current traces using the reported GPU runs before filling gaps.
- [ ] [Boutin & Bauer · Figs. 1–7](https://sirui-lu.com/gaussianx/benchmarks/lcgs/boutin_bauer_2021_impurity/#figure-3-siam-spin-spin-correlations-and-integrated-screening-cloud)<br>
    Run the published bath sizes with `--cluster` and compare the energy extrapolation and screening curves.

### Bath resolution and lattice size

- [ ] [Ashida et al. (2019 PRL) · Fig. 4](https://sirui-lu.com/gaussianx/benchmarks/polarons/ashida_2019_boson_kondo/#1905-fig4)<br>
    Increase the bath from 32 to 80 modes and compare magnetization peaks across densities and magnetic fields.
- [ ] [Ashida et al. (2019 PRA) · Figs. 1, 3](https://sirui-lu.com/gaussianx/benchmarks/polarons/ashida_2019_boson_kondo/#1905b-fig1)<br>
    Repeat the 32-mode scans with 80 bath modes and compare late Ramsey revivals and magnetization spectra.
- [ ] [Dolgirev et al. · Fig. 3(c–f)](https://sirui-lu.com/gaussianx/benchmarks/polarons/dolgirev_qu_fermi_polaron/#2008-fig3)<br>
    Increase the bath from 151 to 251 fermions and compare Ramsey contrast and radio-frequency peaks at both momenta.
- [ ] [Kraus & Cirac · Fig. 10](https://sirui-lu.com/gaussianx/benchmarks/fermi_hubbard/kraus_hubbard/#fig-10-10055284-equal-time-spinspin-correlation-function-cmathbfy)<br>
    Compute spin correlations on the 24 × 24 lattice and compare the profile along the published path.
- [ ] [Wahl et al. (2014) · Fig. 2](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#wahl-2014-fig-2)<br>
    Compare bulk decay on the 2,000 × 2,000 lattice with the smaller grid along both directions.
- [ ] [Wahl et al. (2014) · Fig. 5](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#wahl-2014-fig-5)<br>
    Sample 225 disorder realizations per size through 100 × 100 and compare the extrapolated flat-band gap.
- [ ] [Wahl et al. (2014) · Fig. 9](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#wahl-2014-fig-9)<br>
    Extend the entropy calculation through 4,600 sites and check the fitted area-law coefficient.
- [ ] [Wahl et al. (2014) · Fig. 10](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#wahl-2014-fig-10)<br>
    Calculate hopping on a 20,000-site boundary and compare its long-distance slope with the 4,096-site result.

### Basis size, sampling and timing

- [ ] [Rodríguez-Guzmán et al. · Tables I–II](https://sirui-lu.com/gaussianx/benchmarks/lcgs/rodriguez_guzman_2014_fed/#arxiv14082567-table-i-4times-4-ground-state-energies-per-site-en-in-t-units)<br>
    Repeat the 4 × 4 calculations with the published determinant counts and compare ground-state energies after symmetry projection.
- [ ] [Cruz et al. · Figs. 5–6, 12, 14](https://sirui-lu.com/gaussianx/benchmarks/lcgs/cruz_2026_beyond_mf/#figure-6-finite-size-scaling-crossings-2d-ising-collapse-igasampling-vj-1)<br>
    Extend `iGasampling` to L = 18 at both interactions and compare the Binder crossings and scaling collapse.
- [ ] [Cruz et al. · Figs. 4, 8–10](https://sirui-lu.com/gaussianx/benchmarks/lcgs/cruz_2026_beyond_mf/#figure-9-long-time-krylov-variance-and-subspace-dimension-l-4-vj-1)<br>
    Increase the Krylov basis and extend the long-time run to Jt = 320 to compare energy variance and subspace dimension.
- [ ] [Tosca et al. · Fig. 4](https://sirui-lu.com/gaussianx/benchmarks/lcgs/tosca_2025_vmg/#figure-4-three-mode-nonlocal-dissipative-kerr-ring-n-and-g1_12)<br>
    Run the ring with 128 Gaussians and 1,000 Fock states and compare steady-state occupation and coherence.
- [ ] [Tosca et al. · Figs. 6–8](https://sirui-lu.com/gaussianx/benchmarks/lcgs/tosca_2025_vmg/#figure-6-2d-driven-dissipative-bosehubbard-steady-state-parity-and-finite-size-scaling)<br>
    Run lattices with sides 5, 6, 8, 10 and 12 and compare steady-state parity and relaxation-gap scaling.
- [ ] [Schindler et al. · Figs. 1, 2, 6](https://sirui-lu.com/gaussianx/benchmarks/spin_glasses/schindler_2022_qsk/#figure-1-ground-state-energy-accuracy-and-extensive-gcs-energy-gain)<br>
    Compare energies and magnetization at 16 and 22 spins with exact results and average susceptibility over 1,000 samples.
- [ ] [Schindler et al. · Fig. 5](https://sirui-lu.com/gaussianx/benchmarks/spin_glasses/schindler_2022_qsk/#figure-5-finite-longitudinal-disorder-crossover)<br>
    Repeat the longitudinal-field scan at 150 spins and compare the susceptibility and entropy crossover with the 50-spin run.
- [ ] [Mendonça et al. · Fig. 5(c)](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/mendonca_2026_dicke_ising/#fig-5-computational-cost-bond-dimension-convergence-and-runtime-j-08)<br>
    Average 500 runs per bar at 100 spins and compare timings, recording hardware and software differences.

## To check

- [ ] [Cavity Kondo · Fig. 4](https://sirui-lu.com/gaussianx/benchmarks/impurities/mochida_2024_cavity_kondo/#note-check-the-electron-count-in-fig-4)<br>
    Check whether the dashed curves use 70 or 122 electrons and which cutoff sets the horizontal scale.
- [ ] [Trapped ions · Fig. 1(b)](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/knoerzer_2021_ions/#note-compare-squared-frequencies-and-check-the-stiffness-in-fig-1b)<br>
    Check the plotted quantity and stiffness coefficient against the original plotting code.
- [ ] [Wei et al. · Figs. 1–2](https://sirui-lu.com/gaussianx/benchmarks/impurities/wei_2025_sc_kondo/#fig-1d-e-1d-and-2d-ysr-singletdoublet-transitions-and-phase-boundaries)<br>
    Separate cached 151-site points from new 401-site runs in Figs. 1–2. Record the length of each lead separately for the transport figures.

### Open questions

Each open question links to the comparison and its next check.

- [ ] **Bosonic qubits** · [The central Wigner peak in Fig. 7 at amplitude four](https://sirui-lu.com/gaussianx/benchmarks/lcgs/bourassa_2021_bosonic/#note-the-central-wigner-peak-in-fig-7-at-amplitude-four)<br>
    Compare the cutoff rule and retained trace after each optical operation at amplitude four.
- [ ] **Chiral GfPEPS** · [Check the correlation slopes in Fig. 2](https://sirui-lu.com/gaussianx/benchmarks/gaussian_tn/kraus_wahl_gfpeps/#note-check-the-correlation-slopes-in-fig-2)<br>
    Compare the original correlation data or plotting convention with the normalized trace norm at several distances along each direction.
- [ ] **Electron–phonon** · [Peak heights and widths in Fig. 5](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/shi_2018_ngs/#note-peak-heights-and-widths-in-fig-5)<br>
    Recalculate all peaks with the original window, damping and normalization, keeping one setting across the spectrum.
- [ ] **Electron–phonon** · [Variance minima in Figs. 6 and 7](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/shi_2018_ngs/#note-variance-minima-in-figs-6-and-7)<br>
    Compare the variance arrays before applying a color scale to separate plotting effects from dynamics.
- [ ] **Electron–phonon** · [The zero-momentum profile in Fig. 7(a)](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/shi_2018_ngs/#note-the-zero-momentum-profile-in-fig-7a)<br>
    Check the source arrays and momentum labels for panels (a) and (d) to see if the same data appear twice.
- [ ] **Electron–phonon** · [The absolute spin density in Fig. 10(b–c)](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/shi_2018_ngs/#note-the-absolute-spin-density-in-fig-10bc)<br>
    Compare the original site densities and the subtracted reference density before correcting the offset.
- [ ] **Gaussian geometry** · [Individual phase trajectories in Fig. 4](https://sirui-lu.com/gaussianx/benchmarks/bosonic_geometry/foundations_u3/#note-individual-phase-trajectories-in-fig-4)<br>
    Replay the original Hamiltonians, or regenerate them from the seed and sampling rule, to compare the phases point by point.
- [ ] **Hubbard spectra** · [The pairing entry in Table I](https://sirui-lu.com/gaussianx/benchmarks/fermi_hubbard/kraus_osborne_2012_dispersion/#note-the-pairing-entry-in-table-i)<br>
    Evaluate all three columns from the original pairing matrix and averaging code. See [issue #124](https://github.com/LionSR/gaussianx/issues/124).
- [ ] **Hubbard–Holstein** · [Test the missing pulse width against all four curves in Fig. 5](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/wang_2020_ngsed/#note-test-the-missing-pulse-width-against-all-four-curves-in-fig-5)<br>
    Use the original pulse or numerical traces to test the late-time pairing oscillations as well as the four extrema.
- [ ] **Hubbard–Holstein** · [Fourier settings in Fig. 8](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/wang_2020_ngsed/#note-fourier-settings-in-fig-8)<br>
    Recompute the doped spectra with the original sampling interval, window and transform range.
- [ ] **Lossy cavities** · [Initial displacement in Fig. 7](https://sirui-lu.com/gaussianx/benchmarks/lcgs/tosca_2025_vmg/#note-initial-displacement-in-fig-7)<br>
    Use the original displacement samples to predict the initial occupation without fitting its plotted value.
- [ ] **Rydberg impurities** · [The original scattering potential and spin penalty](https://sirui-lu.com/gaussianx/benchmarks/polarons/ashida_2019_boson_kondo/#note-the-original-scattering-potential-and-spin-penalty)<br>
    Recompute the time traces with the tabulated scattering phase shifts and the density-dependent spin penalty.
- [ ] **Screening clouds** · [Iteration counts in the rank-growth curves](https://sirui-lu.com/gaussianx/benchmarks/lcgs/boutin_bauer_2021_impurity/#note-iteration-counts-in-the-rank-growth-curves)<br>
    Match the fixed step size and random rotation amplitude when adding a state, then compare the iteration counts.
- [ ] **Superconductivity** · [The staggered gap in Fig. 3(a)](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/shi_2020_thermal/#note-the-staggered-gap-in-fig-3a)<br>
    Repeat both cuts with the same initial states, continuation steps and stopping tolerances to identify the solution branch.
- [ ] **Trapped ions** · [Energy offsets in Fig. S3](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/knoerzer_2021_ions/#note-energy-offsets-in-fig-s3)<br>
    Check the exchange calibration, particle-number constraint and convergence logs before comparing absolute energies.
- [ ] **Trapped ions** · [Bragg peaks in Fig. S5(a,c)](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/knoerzer_2021_ions/#note-bragg-peaks-in-fig-s5ac)<br>
    Compare the initial density profiles and final energies in both panels to identify competing states.
