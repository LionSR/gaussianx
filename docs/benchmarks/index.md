# Benchmarks

Strict 1-to-1 side-by-side comparisons of **all numerical figures and tables across all 29 cited papers** in the Gaussian and non-Gaussian variational literature against `gaussianx` reproductions. Pure schematics, conceptual/formula tables, and HPC core-scaling plots are explicitly cataloged and excluded; every genuine published erratum, unstated protocol, model discrepancy, or compute-scale limit is highlighted via structured **Reproducibility Protocol** admonitions.

To run any benchmark script locally, install the benchmark dependencies from the repository root:

```sh
uv pip install -e '.[benchmarks]'
```

Independent cross-checks that test individual components rather than complete paper reproductions live in the repository under `benchmarks/hubbard/`, `benchmarks/reuse/`, `benchmarks/moving_frame/`, `benchmarks/pfaffian/`, and `benchmarks/ising/`. The compact summary table is also available in [Full comparison table](table.md).

---

## Master 29-Paper Coverage Rollup

**Grand total across all 29 papers:** **270** published items · **215 / 215** numerical figures + **7 / 7** numerical tables (**222 / 222 = 100%** reproduced 1-to-1) · **48** non-numerical items (schematics, conceptual/formula tables, and 1 HPC core-scaling plot) explicitly excluded.

| arXiv ID | Paper | Total | Numerical Figs | Numerical Tables | Excluded (Non-Num.) | Reproduced 1-to-1 | Page |
|---|---|---:|---:|---:|---:|---|---|
| [1707.05902](https://arxiv.org/abs/1707.05902) | Shi, Demler & Cirac (2018) | 14 | 13 | 0 | 1 | **13 / 13 figs** | [View](electron_phonon/shi_2018_ngs.md) |
| [1912.11907](https://arxiv.org/abs/1912.11907) | Shi, Demler & Cirac (2020) | 3 | 3 | 0 | 0 | **3 / 3 figs** | [View](electron_phonon/shi_2020_thermal.md) |
| [2108.13730v2](https://arxiv.org/abs/2108.13730v2) | Knörzer et al. (2021) | 9 | 9 | 0 | 0 | **9 / 9 figs** | [View](electron_phonon/knoerzer_2021_ions.md) |
| [1910.01792](https://arxiv.org/abs/1910.01792) | Wang et al. (2020) | 17 | 16 | 0 | 1 | **16 / 16 figs** | [View](electron_phonon/wang_2020_ngsed.md) |
| [2101.03495](https://arxiv.org/abs/2101.03495) | Wang et al. (2021) | 8 | 7 | 0 | 1 | **7 / 7 figs** | [View](electron_phonon/wang_2020_ngsed.md) |
| [2607.08176](https://arxiv.org/abs/2607.08176) | Jiang & Shi (2026) | 13 | 11 | 2 | 0 | **11 / 11 figs · 2 / 2 tabs** | [View](electron_phonon/jiang_2026_ngsmps.md) |
| [1907.04837](https://arxiv.org/abs/1907.04837) | Guaita et al. (2019) | 13 | 10 | 0 | 3 | **10 / 10 figs** | [View](bosonic_geometry/guaita_2019_bose_hubbard.md) |
| [2004.01015](https://arxiv.org/abs/2004.01015) | Hackl et al. (2020) | 11 | 1 | 0 | 10 | **1 / 1 fig** | [View](bosonic_geometry/hackl_2020_geometry.md) |
| [2010.15518](https://arxiv.org/abs/2010.15518) | Hackl & Bianchi (2021) | 2 | 0 | 0 | 2 | **Pure theory (0 / 0)** | [View](bosonic_geometry/foundations_u3.md) |
| [2409.11628](https://arxiv.org/abs/2409.11628) | Guaita, Hackl & Quella (2024) | 10 | 3 | 0 | 7 | **3 / 3 figs** | [View](bosonic_geometry/foundations_u3.md) |
| [2204.02923](https://arxiv.org/abs/2204.02923) | Schindler et al. (2022) | 6 | 6 | 0 | 0 | **6 / 6 figs** | [View](spin_glasses/schindler_2022_qsk.md) |
| [2012.12162](https://arxiv.org/abs/2012.12162) | Guaita et al. (2021) | 0 | 0 | 0 | 0 | **Pure theory (0 / 0)** | [View](spin_glasses/schindler_2022_qsk.md) |
| [1805.05190](https://arxiv.org/abs/1805.05190) | Sala et al. (2018 PRD) | 7 | 6 | 1 | 0 | **6 / 6 figs · 1 / 1 tab** | [View](lgt/sala_2018_lgt.md) |
| [1811.04899](https://arxiv.org/abs/1811.04899) | Sala et al. (2018 PoS) | 2 | 2 | 0 | 0 | **2 / 2 figs** | [View](lgt/sala_2018_lgt.md) |
| [1801.05825](https://arxiv.org/abs/1801.05825) | Ashida et al. (2018 PRL) | 4 | 4 | 0 | 0 | **4 / 4 figs** | [View](impurities/ashida_2018_kondo.md) |
| [1802.03861](https://arxiv.org/abs/1802.03861) | Ashida et al. (2018 PRB) | 10 | 8 | 0 | 2 | **8 / 8 figs** | [View](impurities/ashida_2018_kondo.md) |
| [1904.00932](https://arxiv.org/abs/1904.00932) | Shi, Cirac & Demler (2019) | 12 | 10 | 0 | 2 | **10 / 10 figs** | [View](impurities/shi_2019_anderson_holstein.md) |
| [2501.05562](https://arxiv.org/abs/2501.05562) | Wei, Shi et al. (2025) | 13 | 13 | 0 | 0 | **13 / 13 figs** | [View](impurities/wei_2025_sc_kondo.md) |
| [2108.03175](https://arxiv.org/abs/2108.03175) | Christianen, Cirac & Schmidt (2022) | 10 | 7 | 1 | 2 | **7 / 7 figs · 1 / 1 tab** | [View](polarons/christianen_bose_polaron.md) |
| [2306.09075](https://arxiv.org/abs/2306.09075) | Christianen, Cirac & Schmidt (2023) | 14 | 13 | 0 | 1 | **13 / 13 figs** | [View](polarons/christianen_bose_polaron.md) |
| [1905.08523](https://arxiv.org/abs/1905.08523) | Ashida et al. (2019 PRL) | 5 | 4 | 0 | 1 | **4 / 4 figs** | [View](polarons/ashida_2019_boson_kondo.md) |
| [1905.09615](https://arxiv.org/abs/1905.09615) | Ashida et al. (2019 PRA) | 6 | 6 | 0 | 0 | **6 / 6 figs** | [View](polarons/ashida_2019_boson_kondo.md) |
| [2008.02416](https://arxiv.org/abs/2008.02416) | Dolgirev et al. (2021) | 10 | 10 | 0 | 0 | **10 / 10 figs** | [View](polarons/dolgirev_qu_fermi_polaron.md) |
| [2209.10998](https://arxiv.org/abs/2209.10998) | Qu et al. (2022) | 7 | 6 | 0 | 1 | **6 / 6 figs** | [View](polarons/dolgirev_qu_fermi_polaron.md) |
| [1408.2567](https://arxiv.org/abs/1408.2567) | Rodríguez-Guzmán et al. (2014) | 11 | 8 | 2 | 1 | **8 / 8 figs · 2 / 2 tabs** | [View](lcgs/rodriguez_guzman_2014_fed.md) |
| [2105.01088](https://arxiv.org/abs/2105.01088) | Boutin & Bauer (2021) | 7 | 7 | 0 | 0 | **7 / 7 figs** | [View](lcgs/boutin_bauer_2021_impurity.md) |
| [2103.05530](https://arxiv.org/abs/2103.05530) | Bourassa et al. (2021) | 21 | 12 | 1 | 8 | **12 / 12 figs · 1 / 1 tab** | [View](lcgs/bourassa_2021_bosonic.md) |
| [2611.19313](https://arxiv.org/abs/2611.19313) | Cruz, Cirac & Wild (2026) | 17 | 14 | 0 | 3 | **14 / 14 figs** | [View](lcgs/cruz_2026_beyond_mf.md) |
| [2507.14076](https://arxiv.org/abs/2507.14076) | Tosca, Carnazza, Giacomelli & Ciuti (2025) | 8 | 6 | 0 | 2 | **6 / 6 figs** | [View](lcgs/tosca_2025_vmg.md) |
| **Total** | **29 papers** | **270** | **215** | **7** | **48** | **222 / 222 (100%)** | — |

---

## Electron–phonon and superconductivity

| Paper | System and variational method | Page |
|---|---|---|
| Shi, Demler & Cirac ([1707.05902](https://arxiv.org/abs/1707.05902)) | Holstein and SSH polarons, return spectra, spin-boson impurity, two-sublattice Holstein, tangent excitations | [View comparisons](electron_phonon/shi_2018_ngs.md) |
| Shi, Demler & Cirac ([1912.11907](https://arxiv.org/abs/1912.11907)) | Finite-temperature Holstein coexistence, $50\times 50$ attractive Hubbard BCS, temperature response | [View comparisons](electron_phonon/shi_2020_thermal.md) |
| Knörzer et al. ([2108.13730](https://arxiv.org/abs/2108.13730)) | Trapped-ion spin–Holstein modes, paired Jordan–Wigner Pfaffian strings, 48-site ground states & domain walls | [View comparisons](electron_phonon/knoerzer_2021_ions.md) |
| Wang et al. ([1910.01792](https://arxiv.org/abs/1910.01792), [2101.03495](https://arxiv.org/abs/2101.03495)) | 2D Hubbard–Holstein NGSED ($D = 63{,}504$) and Kählerized TD-NGSED pump dynamics | [View comparisons](electron_phonon/wang_2020_ngsed.md) |
| Jiang & Shi ([2607.08176](https://arxiv.org/abs/2607.08176)) | Real-space Hubbard–Holstein NGSMPS on 1D chains, 2D cylinders, ladders, and tori (Figs. 1–11, Tables I–II) | [View comparisons](electron_phonon/jiang_2026_ngsmps.md) |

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
| Ashida et al. ([1801.05825](https://arxiv.org/abs/1801.05825), [1802.03861](https://arxiv.org/abs/1802.03861)) | 1D anisotropic Kondo QPT, real-time quench, Bethe ansatz magnetization, and two-lead transport | [View comparisons](impurities/ashida_2018_kondo.md) |
| Shi, Cirac & Demler ([1904.00932](https://arxiv.org/abs/1904.00932)) | Pure Anderson correlations/spectrum & vibrating Anderson–Holstein THz-STM junction with moving Lang–Firsov polaron | [View comparisons](impurities/shi_2019_anderson_holstein.md) |
| Wei, Shi et al. ([2501.05562](https://arxiv.org/abs/2501.05562)) | 1D and 2D SC-Kondo YSR transitions, $\pi$-shift, PSP emission, and two-lead DC/AC Josephson transport | [View comparisons](impurities/wei_2025_sc_kondo.md) |

## Continuum polarons and bosonic Kondo

| Paper | System and variational method | Page |
|---|---|---|
| Christianen, Cirac & Schmidt ([2108.03175](https://arxiv.org/abs/2108.03175), [2306.09075](https://arxiv.org/abs/2306.09075)) | 3D LLP Bose polaron, Efimov clusters (Table I), Landau model, and finite-range beyond-Bogoliubov CS/GS/DE | [View comparisons](polarons/christianen_bose_polaron.md) |
| Ashida et al. ([1905.08523](https://arxiv.org/abs/1905.08523), [1905.09615](https://arxiv.org/abs/1905.09615)) | Bosonic Kondo / Rydberg $^{87}\mathrm{Rb}(87s)$ impurity ($N_b = 80$, $N_{\mathrm{grid}} = 1600$), Ramsey spectra, $m\to\infty$ MC | [View comparisons](polarons/ashida_2019_boson_kondo.md) |
| Dolgirev et al. ([2008.02416](https://arxiv.org/abs/2008.02416)), Qu et al. ([2209.10998](https://arxiv.org/abs/2209.10998)) | 1D McGuire and RPA Fermi polaron, 2D equal-mass and heavy-impurity polaron–molecule crossing and RF spectra | [View comparisons](polarons/dolgirev_qu_fermi_polaron.md) |

## Linear combinations and mixtures of Gaussian states

| Paper | System and variational method | Page |
|---|---|---|
| Overview (Cross-Paper Diagnostics) | Summary of fermionic `GaussianSum` / `GaussianMixture`, Boutin–Bauer SIAM/2CK, and bosonic multi-Gaussian AD-TDVP | [View overview](lcgs/gaussian_superpositions.md) |
| Cruz, Cirac & Wild ([2611.19313](https://arxiv.org/abs/2611.19313)) | 2D $t\text{--}V$ variance-minimization flow, real-time TDVP Krylov subspaces, thermal MF, `iGasampling` & `rGasampling` | [View comparisons](lcgs/cruz_2026_beyond_mf.md) |
| Rodríguez-Guzmán, Jiménez-Hoyos & Scuseria ([1408.2567](https://arxiv.org/abs/1408.2567)) | 2D Hubbard $\mathrm{SU}(2) \times T_{\mathbf{r}} \times D_4$ symmetry-projected UHF/GHF-FED (Tables I–II, Figs. 2–9) | [View comparisons](lcgs/rodriguez_guzman_2014_fed.md) |
| Boutin & Bauer ([2105.01088](https://arxiv.org/abs/2105.01088)) | SIAM & symmetric 2CK impurity LCGS variance extrapolation, Kondo cloud collapse, and Rényi-2 entropy | [View comparisons](lcgs/boutin_bauer_2021_impurity.md) |
| Bourassa et al. ([2103.05530](https://arxiv.org/abs/2103.05530)) | Bosonic GKP, cat & Fock qubits in phase space, CPTP channels, Algorithm 1 homodyne sampling, $T$-gate teleportation | [View comparisons](lcgs/bourassa_2021_bosonic.md) |
| Tosca, Carnazza, Giacomelli & Ciuti ([2507.14076](https://arxiv.org/abs/2507.14076)) | Wigner phase-space Variational Multi-Gaussian (VMG) Lindblad AD-TDVP for Kerr cats, nonlocal rings & 2D Bose–Hubbard | [View comparisons](lcgs/tosca_2025_vmg.md) |
