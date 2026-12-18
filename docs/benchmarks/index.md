# Benchmarks

**43 papers** · 1 full match · 30 partial · 10 unconfirmed · 2 theory

Choose a system, browse the [figure gallery](../illustrations.md) or [check the evidence by paper](#paper-coverage).

<div class="problem-grid" markdown="1">

- [:physics-phonon: **Electron–phonon** Lattice distortions](electron_phonon/shi_2018_ngs.md)
- [:physics-thermal-pairing: **Superconductivity** Thermal phases](electron_phonon/shi_2020_thermal.md)
- [:physics-trapped-ions: **Trapped ions** <span class="scope">Smaller chains</span>](electron_phonon/knoerzer_2021_ions.md)
- [:physics-rabi: **Rabi–Hubbard** <span class="scope">Shorter chains</span>](electron_phonon/mei_2022_rabi_hubbard.md)
- [:physics-dicke: **Dicke–Ising** Spins in a cavity](electron_phonon/mendonca_2026_dicke_ising.md)
- [:physics-charge-order: **Hubbard–Holstein** <span class="scope">Smaller clusters</span>](electron_phonon/wang_2020_ngsed.md)
- [:physics-cylinder: **Cylinders and ladders** <span class="scope">Smaller systems</span>](electron_phonon/jiang_2026_ngsmps.md)
- [:physics-bose-hubbard: **Bose–Hubbard** Collective excitations](bosonic_geometry/guaita_2019_bose_hubbard.md)
- [:physics-droplet: **Dipolar droplets** From gas to liquid](bosonic_geometry/wang_2020_dipolar_bec.md)
- [:physics-hubbard: **Fermi–Hubbard** <span class="scope">Smaller lattice</span>](fermi_hubbard/kraus_hubbard.md)
- [:physics-dispersion: **Hubbard spectra** Collective modes](fermi_hubbard/kraus_osborne_2012_dispersion.md)
- [:physics-binding: **Hubbard pairs** Chains and squares](fermi_hubbard/shi_2023_hubbard_fgs.md)
- [:physics-bose-polaron: **Bose polarons** <span class="scope">Partial comparisons</span>](polarons/christianen_bose_polaron.md)
- [:physics-fermi-polaron: **Fermi polarons** <span class="scope">Smaller system</span>](polarons/dolgirev_qu_fermi_polaron.md)
- [:physics-ramsey: **Heavy impurities** <span class="scope">Theory only · Figs. 4 and 17</span>](polarons/schmidt_2018_fermi_fda.md)
- [:physics-rydberg: **Rydberg impurities** <span class="scope">Mixed resolution</span>](polarons/ashida_2019_boson_kondo.md)
- [:physics-kondo: **Kondo impurities** <span class="scope">Smaller chains</span>](impurities/ashida_2018_kondo.md)
- [:physics-cavity-kondo: **Cavity Kondo effect** A spin in a light field](impurities/mochida_2024_cavity_kondo.md)
- [:physics-screening: **Screening clouds** <span class="scope">Smaller systems</span>](lcgs/boutin_bauer_2021_impurity.md)
- [:physics-junction: **Molecular junctions** <span class="scope">Mixed sizes</span>](impurities/shi_2019_anderson_holstein.md)
- [:physics-josephson: **Josephson junctions** <span class="scope">Mixed sizes</span>](impurities/wei_2025_sc_kondo.md)
- [:physics-gauge: **Lattice gauge fields** String breaking](lgt/sala_2018_lgt.md)
- [:physics-spins: **Spin glasses** <span class="scope">Mixed sizes</span>](spin_glasses/schindler_2022_qsk.md)
- [:physics-fermions: **Interacting fermions** <span class="scope">Reduced sampling</span>](lcgs/cruz_2026_beyond_mf.md)
- [:physics-symmetry: **Symmetry restoration** <span class="scope">Reduced basis</span>](lcgs/rodriguez_guzman_2014_fed.md)
- [:physics-superposition: **Superpositions** Wave packet revivals](lcgs/gaussian_superpositions.md)
- [:physics-bosonic-code: **Bosonic qubits** Phase-space codes](lcgs/bourassa_2021_bosonic.md)
- [:physics-cavity: **Lossy cavities** <span class="scope">Smaller lattices</span>](lcgs/tosca_2025_vmg.md)
- [:physics-geometry: **Variational geometry** Tangent projections](bosonic_geometry/hackl_2020_geometry.md)
- [:physics-purification: **Purification** Hidden modes](bosonic_geometry/windt_2021_gaussian_opt.md)
- [:physics-phase-space: **Gaussian geometry** Modes and symmetries](bosonic_geometry/foundations_u3.md)
- [:physics-chiral: **Chiral GfPEPS** <span class="scope">Reduced grids</span>](gaussian_tn/kraus_wahl_gfpeps.md)

</div>

## Running benchmarks locally

Run the benchmark scripts from the repository root. See the [full comparison table](table.md) for commands, data and numerical limits.

```sh
uv pip install -e '.[benchmarks]'
```

---

<a id="master-32-paper-coverage-rollup"></a>
<a id="master-33-paper-coverage-rollup"></a>
<a id="master-34-paper-coverage-rollup"></a>
<a id="master-35-paper-coverage-rollup"></a>
<a id="master-36-paper-coverage-rollup"></a>

## Paper coverage { #paper-coverage }

We count each paper once. A <span class="scope">Partial</span> comparison uses a different size, basis, sample or input, omits a result or reuses published reference data.

A **full match** requires agreement across every numerical figure and table at the reported settings. We note any label corrections. **Unconfirmed** means a result differs or a setting had to be inferred. **Theory** papers have no numerical figures or tables.

<!-- paper filter -->

### Electron–phonon and superconductivity

| Paper | Scope |
|---|---|
| [Shi, Demler & Cirac (2018)](https://arxiv.org/abs/1707.05902)<br>**Unconfirmed** · [Figs. 1–13](electron_phonon/shi_2018_ngs.md) | 50-site polarons, spin impurities and 2D Holstein lattices. Peak widths differ in Fig. 5. |
| [Shi, Demler & Cirac (2020)](https://arxiv.org/abs/1912.11907)<br>**Unconfirmed** · [Figs. 1–3](electron_phonon/shi_2020_thermal.md) | Thermal phases and real-space domains. The converged solution lacks the small staggered gap in Fig. 3. |
| [Knörzer et al. (2021)](https://arxiv.org/abs/2108.13730v2)<br>**Partial** · [Figs. 1–3, S1–S6](electron_phonon/knoerzer_2021_ions.md) | <span class="scope">Smaller chains</span> 32 ions in Fig. 2 with checks at 48. Up to 96 in S6 |
| [Mei et al. (2022)](https://arxiv.org/abs/2110.03227)<br>**Partial** · [Figs. 2–3, S2, S5–S10](electron_phonon/mei_2022_rabi_hubbard.md) | <span class="scope">Shorter chains</span> Up to 24 vs 30 ions in S5. S7 compares theory with measurements |
| [Mendonça, Wang & Jachymski (2026)](https://arxiv.org/abs/2607.17934)<br>**Partial** · [Figs. 2–8](electron_phonon/mendonca_2026_dicke_ising.md) | Dicke and Dicke–Ising models up to 100 spins. <span class="scope">Partial timing</span> 3 runs vs 500 in Fig. 5(c). |
| [Wang et al. (2020)](https://arxiv.org/abs/1910.01792)<br>**Partial** · [Figs. 2–17](electron_phonon/wang_2020_ngsed.md) | <span class="scope">Smaller clusters</span> 8 or 10 sites for NGSED. Selected checks use all 16 |
| [Wang et al. (2021)](https://arxiv.org/abs/2101.03495)<br>**Partial** · [Figs. 2–8](electron_phonon/wang_2020_ngsed.md) | <span class="scope">Smaller clusters</span> 8-site pump dynamics, compared with 16 sites |
| [Jiang & Shi (2026)](https://arxiv.org/abs/2607.08176)<br>**Partial** · [Figs. 1–11, Tables I–II](electron_phonon/jiang_2026_ngsmps.md) | <span class="scope">Smaller systems</span> Up to 12 sites with exact electrons. The paper uses MPS |

### Bosonic TDVP and variational geometry

| Paper | Scope |
|---|---|
| [Guaita et al. (2019)](https://arxiv.org/abs/1907.04837)<br>**Partial** · [Figs. 1–9, 11](bosonic_geometry/guaita_2019_bose_hubbard.md) | Bose–Hubbard excitations in 1D–3D. DMRG points from the paper |
| [Wang, Guo, Yi & Shi (2020)](https://arxiv.org/abs/2002.11298)<br>**Partial** · [Figs. 1–6](bosonic_geometry/wang_2020_dipolar_bec.md) | Self-bound dysprosium droplets. Fig. 4 compares calculated and published critical atom counts. Figs. 1, 2 and 4 reuse experimental points. |
| [Hackl et al. (2020)](https://arxiv.org/abs/2004.01015)<br>**Full match** · [Fig. 4](bosonic_geometry/hackl_2020_geometry.md) | All four panels agree using the angle convention of Eq. (272) and correcting the swapped legend labels. |
| [Windt et al. (2021)](https://arxiv.org/abs/2009.11884)<br>**Unconfirmed** · [Tables V–VI](bosonic_geometry/windt_2021_gaussian_opt.md) | Gaussian purification with 100 table entries. The small gap between the two methods in Table V vanishes in our calculation. |
| [Hackl & Bianchi (2021)](https://arxiv.org/abs/2010.15518)<br>**Theory** · [Identities](bosonic_geometry/foundations_u3.md) | Analytical Gaussian identities checked in Fock space |
| [Guaita, Hackl & Quella (2024)](https://arxiv.org/abs/2409.11628)<br>**Partial** · [Figs. 4, 6, 8](bosonic_geometry/foundations_u3.md) | Phases of Gaussian transformations. Fig. 4 uses new random Hamiltonians because the paper omits the original draws. |

### Spin glasses and generalized coherent states

| Paper | Scope |
|---|---|
| [Schindler et al. (2022)](https://arxiv.org/abs/2204.02923)<br>**Partial** · [Figs. 1–5, S1](spin_glasses/schindler_2022_qsk.md) | <span class="scope">Mixed sizes</span> Up to 200 spins, 50 vs 150 in Fig. 5 |
| [Guaita et al. (2021)](https://arxiv.org/abs/2012.12162)<br>**Theory** · [Method](spin_glasses/schindler_2022_qsk.md) | Generalized coherent states |

### Lattice gauge theories

| Paper | Scope |
|---|---|
| [Sala et al. (2018 PRD)](https://arxiv.org/abs/1805.05190)<br>**Partial** · [Figs. 1–6, Table I](lgt/sala_2018_lgt.md) | Static potentials and string breaking. MPS reference from the paper |
| [Sala et al. (2018 PoS)](https://arxiv.org/abs/1811.04899)<br>**Partial** · [Figs. 1–2](lgt/sala_2018_lgt.md) | Gauge fields in 1D. MPS reference from the paper |

### Parity-decoupled quantum impurities

| Paper | Scope |
|---|---|
| [Ashida et al. (2018 PRL)](https://arxiv.org/abs/1801.05825)<br>**Partial** · [Figs. 1–4](impurities/ashida_2018_kondo.md) | <span class="scope">Smaller systems</span> L = 63–200 vs 400, shorter leads for transport |
| [Ashida et al. (2018 PRB)](https://arxiv.org/abs/1802.03861)<br>**Partial** · [Figs. 2–5, 7–10](impurities/ashida_2018_kondo.md) | <span class="scope">Shorter leads</span> 32–48 vs 100 sites in transport. Published MPS references |
| [Shi, Cirac & Demler (2019)](https://arxiv.org/abs/1904.00932)<br>**Partial** · [Figs. 3–12](impurities/shi_2019_anderson_holstein.md) | <span class="scope">Mixed sizes</span> 101 vs 100 bath sites in Figs. 3, 4, 5a–b and 6. 48 or 60 vs 100 sites per lead in Figs. 7–11. |
| [Wei, Shi et al. (2025)](https://arxiv.org/abs/2501.05562)<br>**Partial** · [Figs. 1–10, A1–A3](impurities/wei_2025_sc_kondo.md) | <span class="scope">Mixed sizes</span> 41 × 41 in selected panels, smaller baths and leads elsewhere |
| [Mochida & Ashida (2024)](https://arxiv.org/abs/2404.14148)<br>**Unconfirmed** · [Figs. 2–4](impurities/mochida_2024_cavity_kondo.md) | Kondo temperature, screening length, virtual photons and entanglement in a cavity. All 3 figures compared, 3 errata flagged. Fig. 4 fits a different electron count. |

### Continuum polarons and bosonic Kondo

| Paper | Scope |
|---|---|
| [Christianen et al. (2022)](https://arxiv.org/abs/2108.03175)<br>**Partial** · [Figs. 2–4, 6–9, Table I](polarons/christianen_bose_polaron.md) | Bose polarons and three-body thresholds for six atomic species. Fig. 7 omits unstable branches. |
| [Christianen et al. (2023)](https://arxiv.org/abs/2306.09075)<br>**Partial** · [Figs. 1–13](polarons/christianen_bose_polaron.md) | <span class="scope">Different basis</span> Fig. 4 uses a momentum grid in place of Gaussian orbitals. The peaks are taller. |
| [Ashida et al. (2019 PRL)](https://arxiv.org/abs/1905.08523)<br>**Partial** · [Figs. 2–5](polarons/ashida_2019_boson_kondo.md) | <span class="scope">Mixed resolution</span> 32 bath modes in Fig. 4, 80 in the high-resolution runs |
| [Ashida et al. (2019 PRA)](https://arxiv.org/abs/1905.09615)<br>**Partial** · [Figs. 1–5, App. Fig. 1](polarons/ashida_2019_boson_kondo.md) | <span class="scope">Mixed resolution</span> 32 bath modes in Figs. 1 and 3 |
| [Dolgirev et al. (2021)](https://arxiv.org/abs/2008.02416)<br>**Partial** · [Figs. 1–10](polarons/dolgirev_qu_fermi_polaron.md) | <span class="scope">Smaller system</span> 151 vs 251 fermions in the 1D Ramsey calculation |
| [Qu et al. (2022)](https://arxiv.org/abs/2209.10998)<br>**Partial** · [Figs. 1–3, 5–7](polarons/dolgirev_qu_fermi_polaron.md) | 2D polaron and molecule energies on radial and Cartesian grids. Fig. 2a omits the Monte Carlo and Chevy reference curves. |
| [Schmidt et al. (2018)](https://arxiv.org/abs/1702.08587)<br>**Partial** · [Figs. 3–5, 7–20](polarons/schmidt_2018_fermi_fda.md) | Impurity response and decay. <span class="scope">Theory only · Figs. 4 and 17</span> [Notes on five discrepancies](https://github.com/LionSR/gaussianx/issues/147) |

### Linear combinations and mixtures of Gaussian states

[Compare superpositions with exact diagonalization](lcgs/gaussian_superpositions.md).

| Paper | Scope |
|---|---|
| [Cruz, Cirac & Wild (2026)](https://arxiv.org/abs/2611.19313)<br>**Partial** · [Figs. 1–14](lcgs/cruz_2026_beyond_mf.md) | <span class="scope">Reduced sampling</span> L ≤ 10 for sampling and L ≤ 18 for mean field. Smaller Krylov bases |
| [Rodríguez-Guzmán et al. (2014)](https://arxiv.org/abs/1408.2567)<br>**Partial** · [Figs. 2–9, Tables I–II](lcgs/rodriguez_guzman_2014_fed.md) | <span class="scope">Reduced basis</span> 1–6 determinants vs 10–160 on the same lattices |
| [Boutin & Bauer (2021)](https://arxiv.org/abs/2105.01088)<br>**Partial** · [Figs. 1–7](lcgs/boutin_bauer_2021_impurity.md) | <span class="scope">Smaller systems</span> 40 vs 500 sites in Figs. 1–3 |
| [Bourassa et al. (2021)](https://arxiv.org/abs/2103.05530)<br>**Unconfirmed** · [12 figures, 1 table](lcgs/bourassa_2021_bosonic.md) | Bosonic codes, finite-resolution Wigner functions and homodyne samples. The central peak differs in Fig. 7. |
| [Tosca et al. (2025)](https://arxiv.org/abs/2507.14076)<br>**Partial** · [Figs. 2–4, 6–8](lcgs/tosca_2025_vmg.md) | <span class="scope">Smaller lattices</span> L = 2–4 vs 5–12 in 2D. Fewer Gaussians in the ring |

### Fermi–Hubbard { #fermihubbard-gaussian-quartet-non-gaussian-and-dissipative-tdvp }

| Paper | Scope |
|---|---|
| [Kraus & Cirac (2010)](https://arxiv.org/abs/1005.5284)<br>**Partial** · [Figs. 2–24, Table I](fermi_hubbard/kraus_hubbard.md) | <span class="scope">Smaller lattice</span> 10 × 10 vs 24 × 24 for the correlations in Fig. 10 |
| [Kraus, Lewenstein & Cirac (2013)](https://arxiv.org/abs/1305.4577)<br>**Unconfirmed** · [Fig. 2, Table I](fermi_hubbard/kraus_hubbard.md) | Beyond-Gaussian states on a 10 × 10 lattice. The Néel peak in Fig. 2 reaches 60 here and 8 in the paper. |
| [Kraus & Osborne (2012)](https://arxiv.org/abs/1206.3102)<br>**Unconfirmed** · [Fig. 2](fermi_hubbard/kraus_hubbard.md) | Dissipation on a four-site ring. We infer the initial Gaussian state from the curves in Fig. 2. |
| [Kraus & Osborne (2012)](https://arxiv.org/abs/1205.5113)<br>**Unconfirmed** · [Figs. 2–3, Tables I–IV](fermi_hubbard/kraus_osborne_2012_dispersion.md) | 31 × 31 spectra with discrepancies in the tables. The Table I pairing value of 0.045 remains unexplained. |
| [Shi, He, Liu & Zhang (2023)](https://arxiv.org/abs/2308.06700)<br>**Partial** · [Figs. 1–6](fermi_hubbard/shi_2023_hubbard_fgs.md) | 20–60 sites in 1D and 4 × 4 to 10 × 10 in 2D. Monte Carlo and experimental points are from published data |

### Gaussian tensor networks { #gaussian-tensor-networks-gfpeps-and-chiral-topological-states }

| Paper | Scope |
|---|---|
| [Kraus, Schuch, Verstraete & Cirac (2010)](https://arxiv.org/abs/0904.4667)<br>**Unconfirmed** · [Fig. 3](gaussian_tn/kraus_wahl_gfpeps.md) | Critical $4097^2$ correlations, $2\times 2$ Fock projection, gapped decay and variational $p+ip$. Appendix B sign erratum noted. Finite size distorts the long-distance tail in Fig. 3. |
| [Wahl, Tu, Schuch & Cirac (2013)](https://arxiv.org/abs/1308.0316)<br>**Unconfirmed** · [Figs. 2–3](gaussian_tn/kraus_wahl_gfpeps.md) | Analytical $C=-1$ chiral GfPEPS ($500^2$) and $10\times 10$ QWZ $\chi = 2\text{–}8$, thermal and $e_S$ scans. From $\chi=4$ to $6$, the Hall error rises here and falls in Fig. 3a. |
| [Wahl, Haßler, Tu, Cirac & Schuch (2014)](https://arxiv.org/abs/1405.0447)<br>**Partial** · [Figs. 2–5, 7–10, 12–13](gaussian_tn/kraus_wahl_gfpeps.md) | <span class="scope">Reduced grids</span> Smaller bulk, edge and entropy grids. Up to 60 vs 100 sites per side and 40 vs 225 disorder samples. Two panels of Fig. 12. |
