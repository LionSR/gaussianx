# Benchmarks

Side-by-side comparisons of published figures from the Gaussian and non-Gaussian variational literature against VarGaussX reproductions. Entries are grouped by physical system and variational method. Each page lists the arXiv source, the VarGaussX modules used, quantitative comparison metrics, and documented limits or errata.

To run any benchmark script locally, install the benchmark dependencies from the repository root:

```sh
uv pip install -e '.[benchmarks]'
```

Independent cross-checks that test individual components rather than complete paper reproductions live in the repository under `benchmarks/hubbard/`, `benchmarks/reuse/`, `benchmarks/moving_frame/`, `benchmarks/pfaffian/`, and `benchmarks/ising/`. The compact text table is also available in [Full comparison table](table.md).

## Electron–phonon and superconductivity

| Paper | System and variational method | Page |
|---|---|---|
| Shi, Demler & Cirac ([1707.05902](https://arxiv.org/abs/1707.05902)) | Holstein and SSH polarons, return spectra, spin-boson impurity, two-sublattice Holstein, tangent excitations | [View comparisons](electron_phonon/shi_2018_ngs.md) |
| Shi, Demler & Cirac ([1912.11907](https://arxiv.org/abs/1912.11907)) | Finite-temperature Holstein coexistence, $50\times 50$ attractive Hubbard BCS, temperature response | [View comparisons](electron_phonon/shi_2020_thermal.md) |
| Knörzer et al. ([2108.13730](https://arxiv.org/abs/2108.13730)) | Trapped-ion spin–Holstein modes, paired Jordan–Wigner Pfaffian strings, 48-site ground states | [View comparisons](electron_phonon/knoerzer_2021_ions.md) |
| Wang et al. ([1910.01792](https://arxiv.org/abs/1910.01792), [2101.03495](https://arxiv.org/abs/2101.03495)) & NGSMPS | 2D Hubbard–Holstein NGSED ($D = 63{,}504$), Kählerized TD-NGSED pump dynamics, and `VarGaussX[tn]` × `quimb` NGSMPS on $2 \times 6$ cylinders ($D = 8.5 \times 10^5$) | [View comparisons](electron_phonon/wang_2020_ngsed.md) |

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
| Cruz, Cirac & Wild ([2611.19313](https://arxiv.org/abs/2611.19313)), Boutin & Bauer ([2105.01088](https://arxiv.org/abs/2105.01088)), Jiménez-Hoyos & Scuseria ([1408.2567](https://arxiv.org/abs/1408.2567)), Bourassa et al. ([2103.05530](https://arxiv.org/abs/2103.05530)), Tosca–Ciuti ([2507.14076](https://arxiv.org/abs/2507.14076)) | Fermionic `GaussianSum` & `GaussianMixture` (1D $t\text{--}V$ variance, $4\times 4$ Hubbard $T_{\mathbf{r}}\times D_4\times\mathbb{Z}_2$ VAP to $92.65\%$), Boutin–Bauer SIAM & 2CK impurity Rényi-2/sign reversal, bosonic multi-Gaussian AD-TDVP | [View comparisons](lcgs/gaussian_superpositions.md) |
