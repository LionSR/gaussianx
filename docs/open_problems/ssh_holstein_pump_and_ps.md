# Superconductivity and phase separation in electron–phonon models

Phonons bind electrons into pairs, but the pairs need not superconduct. In Holstein models strong coupling leads to charge order and phase separation [[1](https://arxiv.org/abs/1912.11907), [2](https://arxiv.org/abs/2607.08176), [3](https://arxiv.org/abs/1703.08899)]. Phonons that modulate the hopping can instead give light bipolarons [[4](https://arxiv.org/abs/1805.06109)] and a higher transition temperature [[5](https://arxiv.org/abs/2203.07380), [6](https://arxiv.org/abs/2308.06222)]. Out of equilibrium, it is disputed whether superconducting-like optical spectra of driven K₃C₆₀ [[7](https://arxiv.org/abs/1505.04529), [8](https://arxiv.org/abs/2301.08633)] show superconductivity [[9](https://arxiv.org/abs/2210.01114), [10](https://arxiv.org/abs/2303.10169)].

## Models

Both models have hopping $t$, repulsion $U$ and phonons of frequency $\omega_0$. They differ in the coupling to the displacement $X$. Sums over bonds run over both directions:

$$
H_{\mathrm{Holstein}} = -t\sum_{\langle ij\rangle\sigma} c_{i\sigma}^\dagger c_{j\sigma} + g\sum_{i\sigma} X_i n_{i\sigma} + H_U + H_{\mathrm{ph}},
$$

$$
H_{\mathrm{bond}} = -t\sum_{\langle ij\rangle\sigma} \left(1 - \alpha X_{ij}\right) c_{i\sigma}^\dagger c_{j\sigma} + H_U + H_{\mathrm{ph}} .
$$

In the second, Su–Schrieffer–Heeger form [[11](https://doi.org/10.1103/PhysRevLett.42.1698)], the linear coupling can reverse the sign of the hopping at large displacement [[12](https://arxiv.org/abs/2008.03304), [13](https://arxiv.org/abs/2303.10193)], and this has to be monitored. A pump pulse enters through the Peierls phase of the hopping [[14](https://arxiv.org/abs/2101.03495)].

## Open questions

1. **When do pairs superconduct rather than separate?** Bond coupling gives light bipolarons in a dilute system [[5](https://arxiv.org/abs/2203.07380)], and in one dimension these are stable against phase separation up to quarter filling, except at couplings so large that the linear model fails [[12](https://arxiv.org/abs/2008.03304)]. At half filling and $U = 0$ the ground state is a valence-bond solid or, for faster phonons, an antiferromagnet [[15](https://arxiv.org/abs/2102.08899)]. At 15% doping and $U = 0$, quantum Monte Carlo gives a higher $T_c$ than in the Holstein model [[6](https://arxiv.org/abs/2308.06222)], but a weak repulsion suppresses the pairing correlations at intermediate density [[16](https://arxiv.org/abs/2307.10809)].
2. **Is light-enhanced pairing coherent?** In a doped Hubbard–Holstein cluster a pulse enhances $d$-wave pairing and shortens its correlation length [[14](https://arxiv.org/abs/2101.03495)], which suggests fluctuating pairs.
3. **Is the optical signature conclusive?** Saturation of the optical response can mimic superconducting spectra [[9](https://arxiv.org/abs/2210.01114)]. This conclusion is contested [[10](https://arxiv.org/abs/2303.10169)]. A clean metal also gives a $1/\omega$ response, so the uniform conductivity alone cannot decide [[17](https://doi.org/10.1103/PhysRevB.47.7995)]. Magnetic field expulsion was reported in driven YBa₂Cu₃O<sub>6.48</sub> [[18](https://arxiv.org/abs/2405.00848)]; a search in K₃C₆₀ gave only an upper limit [[19](https://arxiv.org/abs/2502.20276)].

<figure class="doc-figure narrow">

![Transition temperature of bond-Peierls and Holstein bipolarons against coupling](../assets/open_problems/bipolaron_tc.webp)

<figcaption>

**Coupling to bonds and to sites.** Estimated maximum $T_c$ of bipolarons, reached at the largest density at which they do not overlap, at $U=8t$ and $t/\Omega=2$, with $\Omega$ the phonon frequency. The two models define $\lambda$ differently. Redrawn from Fig. 1 of [Zhang _et al._](https://arxiv.org/abs/2203.07380)

</figcaption>
</figure>

<figure class="doc-figure">

![Real and imaginary conductivity of photoexcited K3C60 under two assumed depth profiles](../assets/open_problems/photoexcited_conductivity.webp)

<figcaption>

**One reflection coefficient, two conductivities.** Surface conductivity of photoexcited K₃C₆₀ at a fluence of 3.0 mJ/cm². An exponential and a saturating excitation profile with depth give the same complex reflection coefficient. The first is the published interpretation of Budden _et al._ [[20](https://arxiv.org/abs/2002.12835)]. Redrawn from Fig. 4 of [Dodge _et al._](https://arxiv.org/abs/2210.01114)

</figcaption>
</figure>

## Requirements for a resolution

- In equilibrium, the energy is tested against separation into two phases [[1](https://arxiv.org/abs/1912.11907)], and pair, charge, spin and bond correlations are compared.
- Out of equilibrium, the superfluid stiffness is obtained from a transverse field at long wavelength, separately from the Drude weight [[17](https://doi.org/10.1103/PhysRevB.47.7995)]. It vanishes for a driven normal metal.
- All competing initial states are recorded, because the response to the pulse can depend on which order dominates [[14](https://arxiv.org/abs/2101.03495)].

## Methods

| Method                                                                                                   | Provides                                   | Status                                                                             |
| -------------------------------------------------------------------------------------------------------- | ------------------------------------------ | ---------------------------------------------------------------------------------- |
| Finite-temperature Gaussian states with a polaron transformation [[1](https://arxiv.org/abs/1912.11907)] | Holstein phase separation                  | ● [Calculated](../benchmarks/electron_phonon/shi_2020_thermal.md)                  |
| Non-Gaussian exact diagonalization [[14](https://arxiv.org/abs/2101.03495)]                              | Ground states and pulses on small clusters | ◐ [Eight-site trends reproduced](../benchmarks/electron_phonon/wang_2020_ngsed.md) |
| Non-Gaussian matrix product states [[2](https://arxiv.org/abs/2607.08176)]                               | Holstein chains and ladders                | ◐ [Small systems](../benchmarks/electron_phonon/jiang_2026_ngsmps.md)              |
| Matrix product states with bond phonons                                                                  | Bond-coupled chains and ladders            | ○ To be developed                                                                  |
| Transverse response after a pulse                                                                        | Superfluid stiffness in time               | ○ To be developed                                                                  |

## References

1. T. Shi _et al._, [Phys. Rev. Lett. **125**, 180602 (2020)](https://doi.org/10.1103/PhysRevLett.125.180602), arXiv:1912.11907.
2. S. Jiang _et al._, [arXiv:2607.08176](https://arxiv.org/abs/2607.08176) (2026).
3. T. Ohgoe and M. Imada, [Phys. Rev. Lett. **119**, 197001 (2017)](https://doi.org/10.1103/PhysRevLett.119.197001), arXiv:1703.08899.
4. J. Sous _et al._, [Phys. Rev. Lett. **121**, 247001 (2018)](https://doi.org/10.1103/PhysRevLett.121.247001), arXiv:1805.06109.
5. C. Zhang _et al._, [Phys. Rev. X **13**, 011010 (2023)](https://doi.org/10.1103/PhysRevX.13.011010), arXiv:2203.07380.
6. X. Cai _et al._, [Phys. Rev. B **112**, 144517 (2025)](https://doi.org/10.1103/rhss-d52m), arXiv:2308.06222.
7. M. Mitrano _et al._, [Nature **530**, 461 (2016)](https://doi.org/10.1038/nature16522), arXiv:1505.04529.
8. E. Rowe _et al._, [Nat. Phys. **19**, 1821 (2023)](https://doi.org/10.1038/s41567-023-02235-9), arXiv:2301.08633.
9. J. S. Dodge _et al._, [Phys. Rev. Lett. **130**, 146002 (2023)](https://doi.org/10.1103/PhysRevLett.130.146002), arXiv:2210.01114.
10. M. Buzzi _et al._, [arXiv:2303.10169](https://arxiv.org/abs/2303.10169) (2023).
11. W. P. Su _et al._, [Phys. Rev. Lett. **42**, 1698 (1979)](https://doi.org/10.1103/PhysRevLett.42.1698).
12. A. Nocera _et al._, [Phys. Rev. B **104**, L201109 (2021)](https://doi.org/10.1103/PhysRevB.104.L201109), arXiv:2008.03304.
13. D. Banerjee _et al._, [Phys. Rev. B **107**, 235113 (2023)](https://doi.org/10.1103/PhysRevB.107.235113), arXiv:2303.10193.
14. Y. Wang _et al._, [Phys. Rev. X **11**, 041028 (2021)](https://doi.org/10.1103/PhysRevX.11.041028), arXiv:2101.03495.
15. A. Götz _et al._, [Phys. Rev. B **105**, 085151 (2022)](https://doi.org/10.1103/PhysRevB.105.085151), arXiv:2102.08899.
16. A. Tanjaroon Ly _et al._, [Phys. Rev. B **108**, 184501 (2023)](https://doi.org/10.1103/PhysRevB.108.184501), arXiv:2307.10809.
17. D. J. Scalapino _et al._, [Phys. Rev. B **47**, 7995 (1993)](https://doi.org/10.1103/PhysRevB.47.7995).
18. S. Fava _et al._, [Nature **632**, 75 (2024)](https://doi.org/10.1038/s41586-024-07635-2), arXiv:2405.00848.
19. G. De Vecchi _et al._, [Phys. Rev. Research **7**, 043270 (2025)](https://doi.org/10.1103/21g5-x5bj), arXiv:2502.20276.
20. M. Budden _et al._, [Nat. Phys. **17**, 611 (2021)](https://doi.org/10.1038/s41567-020-01148-1), arXiv:2002.12835.
