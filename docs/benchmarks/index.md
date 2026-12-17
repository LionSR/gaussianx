# Benchmarks

Every paper-backed benchmark below compares the published figure and the gaussianx reproduction side by side. Each figure card includes a toolbar to switch between side-by-side and stacked full-width views, and clicking any panel opens a full-resolution zoom lightbox. Each page documents the arXiv source, the gaussianx modules used, quantitative comparison metrics, and known regime limits or errata.

<div class="doc-gallery" markdown="1">
<div class="doc-card" markdown="1">
<div class="doc-card-img" markdown="1">

[![2D Hubbard-Holstein NGSED phase diagram](../assets/benchmarks/wang_2020_ngsed/repro_fig2_hh_phase_diagram.webp)](electron_phonon/wang_2020_ngsed.md)

</div>
<div class="doc-card-body" markdown="1">

**Electron–phonon (NGSED & NGSMPS):** 2D Hubbard–Holstein CDW–AFM phase diagram, pairing peak, and excitation gap on a 10-site cluster ($D_e = 63{,}504$). [View comparisons](electron_phonon/wang_2020_ngsed.md)

</div>
</div>
<div class="doc-card" markdown="1">
<div class="doc-card-img" markdown="1">

[![Multi-Gaussian bosonic AD-TDVP Kerr cat revival](../assets/benchmarks/lcgs/repro_2103_kerr_cat_revival.webp)](lcgs/gaussian_superpositions.md)

</div>
<div class="doc-card-body" markdown="1">

**Gaussian superpositions (LCGS):** Multi-Gaussian bosonic AD-TDVP Kerr cat-state revival, Fock-ED infidelity, and Yurke–Stoler Wigner interference. [View comparisons](lcgs/gaussian_superpositions.md)

</div>
</div>
<div class="doc-card" markdown="1">
<div class="doc-card-img" markdown="1">

[![1+1D U(1) lattice gauge theory string breaking](../assets/benchmarks/sala_2018_lgt/repro_fig3_u1_free_string.webp)](lgt/sala_2018_lgt.md)

</div>
<div class="doc-card-body" markdown="1">

**Lattice gauge theories:** 1+1D $\mathrm{U}(1)$ Schwinger string-breaking electric-flux dynamics after Gauss-law elimination. [View comparisons](lgt/sala_2018_lgt.md)

</div>
</div>
<div class="doc-card" markdown="1">
<div class="doc-card-img" markdown="1">

[![3D Bose polaron phase map and quasiparticle weight](../assets/benchmarks/christianen_bose_polaron/repro_fig2_polaron_phase_map.webp)](polarons/christianen_bose_polaron.md)

</div>
<div class="doc-card-body" markdown="1">

**Continuum polarons:** 3D Bose polaron Li–Cs quasiparticle weight $Z$ phase maps and critical coupling contour $a^*(n_0)$. [View comparisons](polarons/christianen_bose_polaron.md)

</div>
</div>
</div>

## Running benchmarks locally

Install the benchmark dependencies from the repository root before running scripts under `benchmarks/`:

```sh
uv pip install -e '.[benchmarks]'
```

Component-level cross-checks (verifying individual Hubbard dimers, buffer reuse, moving frames, Pfaffians, and Ising chains) live under `benchmarks/hubbard/`, `benchmarks/reuse/`, `benchmarks/moving_frame/`, `benchmarks/pfaffian/`, and `benchmarks/ising/`. For a single-page summary of all datasets and quantitative metrics, see [Full comparison table](table.md).

## Electron–phonon and superconductivity

| Paper | System and variational method | Page |
|---|---|---|
| Shi, Demler & Cirac ([1707.05902](https://arxiv.org/abs/1707.05902)) | Holstein and SSH polarons, return spectra, spin-boson impurity, two-sublattice Holstein, tangent excitations | [View comparisons](electron_phonon/shi_2018_ngs.md) |
| Shi, Demler & Cirac ([1912.11907](https://arxiv.org/abs/1912.11907)) | Finite-temperature Holstein coexistence, $50\times 50$ attractive Hubbard BCS, temperature response | [View comparisons](electron_phonon/shi_2020_thermal.md) |
| Knörzer et al. ([2108.13730](https://arxiv.org/abs/2108.13730)) | Trapped-ion spin–Holstein modes, paired Jordan–Wigner Pfaffian strings, 48-site ground states | [View comparisons](electron_phonon/knoerzer_2021_ions.md) |
| Wang et al. ([1910.01792](https://arxiv.org/abs/1910.01792), [2101.03495](https://arxiv.org/abs/2101.03495)) & NGSMPS | 2D Hubbard–Holstein NGSED ($D = 63{,}504$), Kählerized TD-NGSED pump dynamics, and `gaussianx[tn]` with `quimb` NGSMPS on $2 \times 6$ cylinders ($D = 8.5 \times 10^5$) | [View comparisons](electron_phonon/wang_2020_ngsed.md) |

## Bosonic TDVP and variational geometry

| Paper | System and variational method | Page |
|---|---|---|
| Guaita et al. ([1907.04837](https://arxiv.org/abs/1907.04837)) | 1D–3D Bose–Hubbard Bloch Gaussian TDVP, Higgs and Goldstone spectra, Beliaev damping | [View comparisons](bosonic_geometry/guaita_2019_bose_hubbard.md) |
| Hackl et al. ([2004.01015](https://arxiv.org/abs/2004.01015)) | Non-Kähler Lagrangian, McLachlan, energy-constrained, and Kählerized TDVP | [View comparisons](bosonic_geometry/hackl_2020_geometry.md) |
| Hackl–Bianchi ([2010.15518](https://arxiv.org/abs/2010.15518)), Guaita–Hackl–Quella ([2409.11628](https://arxiv.org/abs/2409.11628)) | Kähler Schmidt bipartitions, exact $\mathrm{Mp}(2N)/\mathrm{Spin}(2N)$ lifts, $U_3$ filter, two-impurity Kondo | [View comparisons](bosonic_geometry/foundations_u3.md) |

## Spin glasses and generalized coherent states

| Paper | System and variational method | Page |
|---|---|---|
| Schindler et al. ([2204.02923](https://arxiv.org/abs/2204.02923)), Guaita et al. ([2012.12162](https://arxiv.org/abs/2012.12162)) | Quantum Sherrington–Kirkpatrick Chart B GCS, $\chi_{\mathrm{sg}}$, spin-1 MC Rényi-2 entropy up to $N = 200$, thermal Chart B | [View comparisons](spin_glasses/schindler_2022_qsk.md) |

## Lattice gauge theories

| Paper | System and variational method | Page |
|---|---|---|
| Sala et al. ([1805.05190](https://arxiv.org/abs/1805.05190), [1811.04899](https://arxiv.org/abs/1811.04899)) | 1+1D Gauss-law-eliminated $\mathrm{U}(1)$ Schwinger and parity-decoupled $\mathrm{SU}(2)$ LGT statics and string breaking | [View comparisons](lgt/sala_2018_lgt.md) |

## Parity-decoupled quantum impurities

| Paper | System and variational method | Page |
|---|---|---|
| Ashida et al. ([1801.05825](https://arxiv.org/abs/1801.05825), [1802.03861](https://arxiv.org/abs/1802.03861)) | 1D anisotropic Kondo QPT ($L = 200$), real-time quench ($L = 151$), Anderson impurity correlations and spectra | [View comparisons](impurities/ashida_2018_kondo.md) |
| Shi, Cirac & Demler ([1904.00932](https://arxiv.org/abs/1904.00932)) | Vibrating Anderson–Holstein THz-STM junction ($L_{\mathrm{lead}} = 80$) with moving Lang–Firsov polaron | [View comparisons](impurities/shi_2019_anderson_holstein.md) |
| Wei, Shi et al. ([2501.05562](https://arxiv.org/abs/2501.05562)) | 1D ($N = 151$) and 2D ($41\times 41$) SC-Kondo YSR and $\pi$-shift, two-lead DC/AC Josephson transport ($L_{\mathrm{lead}} = 100$) | [View comparisons](impurities/wei_2025_sc_kondo.md) |

## Continuum polarons and bosonic Kondo

| Paper | System and variational method | Page |
|---|---|---|
| Christianen, Cirac & Schmidt ([2108.03175](https://arxiv.org/abs/2108.03175), [2306.09075](https://arxiv.org/abs/2306.09075)) | 3D LLP Bose polaron, Efimov clusters, Landau model, and finite-range beyond-Bogoliubov CS/GS/DE | [View comparisons](polarons/christianen_bose_polaron.md) |
| Ashida et al. ([1905.08523](https://arxiv.org/abs/1905.08523), [1905.09615](https://arxiv.org/abs/1905.09615)) | Bosonic Kondo / Rydberg $^{87}\mathrm{Rb}(87s)$ impurity ($N_b = 80$, $N_{\mathrm{grid}} = 1600$), Ramsey spectra, $m\to\infty$ MC | [View comparisons](polarons/ashida_2019_boson_kondo.md) |
| Dolgirev et al. ([2008.02416](https://arxiv.org/abs/2008.02416)), Qu et al. ([2209.10998](https://arxiv.org/abs/2209.10998)) | 1D McGuire and RPA Fermi polaron, 2D equal-mass and heavy-impurity polaron–molecule crossing and RF spectra | [View comparisons](polarons/dolgirev_qu_fermi_polaron.md) |

## Linear combinations and mixtures of Gaussian states

| Paper | System and variational method | Page |
|---|---|---|
| Cruz, Cirac & Wild ([2611.19313](https://arxiv.org/abs/2611.19313)), Boutin & Bauer ([2105.01088](https://arxiv.org/abs/2105.01088)), Jiménez-Hoyos & Scuseria ([1408.2567](https://arxiv.org/abs/1408.2567)), Bourassa et al. ([2103.05530](https://arxiv.org/abs/2103.05530)), Tosca–Ciuti ([2507.14076](https://arxiv.org/abs/2507.14076)) | Fermionic `GaussianSum` and `GaussianMixture` (1D $t\text{--}V$ variance, $4\times 4$ Hubbard $T_{\mathbf{r}}\times D_4\times\mathbb{Z}_2$ VAP to $92.65\%$), Boutin–Bauer SIAM and 2CK impurity Rényi-2/sign reversal, bosonic multi-Gaussian AD-TDVP | [View comparisons](lcgs/gaussian_superpositions.md) |

## Fermi–Hubbard (Gaussian, quartet non-Gaussian, and dissipative TDVP)

| Paper | System and variational method | Page |
|---|---|---|
| Kraus & Cirac ([1005.5284](https://arxiv.org/abs/1005.5284)), Kraus, Lewenstein & Cirac ([1305.4577](https://arxiv.org/abs/1305.4577)), Kraus & Osborne ([1206.3102](https://arxiv.org/abs/1206.3102)) | $10\times 10$ 2D Hubbard gHFT (homogeneous, thermal, harmonic trap, BEC–BCS ramps), beyond-Gaussian `QuartetGaussian` ($\mathrm{FSBS}_4$) breaking the repulsive gHFT no-pairing barrier ($\mathcal{M} > 1$), and mixed-state Lindblad TDVP under spin-flip decoherence | [View comparisons](fermi_hubbard/kraus_hubbard.md) |
