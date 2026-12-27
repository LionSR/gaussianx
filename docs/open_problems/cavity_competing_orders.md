# Superconductivity and charge order in a dark cavity

It is disputed whether the vacuum field of a cavity can induce [[1](https://arxiv.org/abs/1804.07142), [2](https://arxiv.org/abs/2210.10371)] or strengthen [[3](https://arxiv.org/abs/2608.14784), [4](https://arxiv.org/abs/2610.40222)] superconductivity in equilibrium. At leading order in minimal coupling to a passive mode, Ginzburg–Landau theory forbids an enhancement [[3](https://arxiv.org/abs/2608.14784)], whereas a circuit model of a small film with phase fluctuations finds an increase of $T_c$ of about 1% [[4](https://arxiv.org/abs/2610.40222)]. The former work also identifies a way around the restriction: the cavity may weaken an order that competes with superconductivity [[3](https://arxiv.org/abs/2608.14784)]. Quantized light has been treated without perturbation theory in the ground state of a superconducting chain [[5](https://arxiv.org/abs/2612.09299)] and, at finite temperature, in a repulsive Hubbard model [[6](https://arxiv.org/abs/2606.03733)]. We know of no such finite-temperature calculation for superconductivity competing with charge order. Density-functional theory has addressed this competition in equilibrium [[7](https://arxiv.org/abs/2607.27769)], and mean-field theory has compared the two orders in a cavity held out of equilibrium [[8](https://arxiv.org/abs/2509.07865)].

## Model

We propose the two-dimensional Holstein model, in which superconductivity competes with charge order [[9](https://arxiv.org/abs/1912.11907), [10](https://arxiv.org/abs/2011.11703)], coupled to cavity modes through the Peierls phase [[11](https://arxiv.org/abs/2405.08642)]:

$$
H = -t\sum_{\langle ij\rangle\sigma} e^{i\hat{\theta}_{ij}} c_{i\sigma}^\dagger c_{j\sigma} + \omega_b\sum_i b_i^\dagger b_i + g\sum_{i\sigma} (b_i + b_i^\dagger)\thinspace n_{i\sigma} + \sum_{\mathbf{q}} \omega_{\mathbf{q}}\thinspace a_{\mathbf{q}}^\dagger a_{\mathbf{q}} .
$$

Here $\hat\theta_{ij}$ is the line integral of the quantized vector potential along the bond. The sum over bonds runs over both directions, with $\hat\theta_{ji} = -\hat\theta_{ij}$. A uniform mode whose volume grows with the sample changes the free energy per site only as $1/N$ [[6](https://arxiv.org/abs/2606.03733)], so a bulk effect requires a continuum of modes, which reverses the single-mode prediction for a quantum paraelectric [[12](https://arxiv.org/abs/2301.01884)].

## Open questions

1. **Can the cavity favour pairing by weakening charge order?** The no-go result covers a single order parameter [[3](https://arxiv.org/abs/2608.14784)]. For intertwined orders, one calculation finds that vacuum fluctuations enhance the charge-density wave instead [[13](https://arxiv.org/abs/2005.07643)]; first-principles theory for CsV₃Sb₅ finds a wider charge-density-wave region and, outside it, a higher estimated $T_c$ [[7](https://arxiv.org/abs/2607.27769)].
2. **Does a larger gap imply a higher transition temperature?** Mean-field theory with the full Peierls phase gives a larger gap [[11](https://arxiv.org/abs/2405.08642)]. In two dimensions the transition also depends on the superfluid stiffness [[14](https://doi.org/10.1103/PhysRevLett.39.1201)], which band narrowing can reduce [[15](https://arxiv.org/abs/1811.12428)].
3. **What determines the sign in experiment?** Coupling to a cavity suppresses the superfluid density of an organic superconductor [[16](https://arxiv.org/abs/2505.17378)], but raises the inferred superfluid weight of an underdoped cuprate [[17](https://arxiv.org/abs/2606.18084)] and, near resonance, $T_c$ of bilayer NbSe₂ [[18](https://arxiv.org/abs/2606.19171)]. Coupling to surface plasmons lowers $T_c$ in YBCO and raises it in Rb₃C₆₀ [[19](https://arxiv.org/abs/1911.01459)].

<figure class="doc-figure narrow">

![Predicted change of the transition temperature against the suppression of a competing order](../assets/open_problems/jiang_2026_fig3.webp)

<figcaption>

**Theory.** Predicted change of $T_c$, in arbitrary units, against the suppression of a competing order (CO) in a phenomenological model. $T_c$ rises only beyond a threshold. Lower panel of Fig. 3 of Q.-D. Jiang, [arXiv:2608.14784](https://arxiv.org/abs/2608.14784), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

</figcaption>
</figure>

<figure class="doc-figure narrow">

![Measured superfluid density under hBN and under RuCl3 against thickness](../assets/open_problems/keren_2025_fig3.webp)

<figcaption>

**Experiment.** Superfluid density of κ-ET relative to its value without a cover, under hBN (blue) and RuCl₃ (magenta). In the regions of strongest effect it falls to 20–50% under hBN, whose modes couple to a molecular vibration. Fig. 3 of I. Keren _et al._, [arXiv:2505.17378](https://arxiv.org/abs/2505.17378), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), cropped.

</figcaption>
</figure>

## Requirements for a resolution

- Both the transition temperature and the superfluid stiffness increase. The transition is taken from the coexistence construction [[9](https://arxiv.org/abs/1912.11907)], not from the onset of pairing on a uniform branch.
- The stiffness is evaluated at fixed total vector potential, which separates it from screening by the cavity.
- The result converges with lattice size and with the photon cutoff.
- The stiffness vanishes in the normal state [[20](https://doi.org/10.1103/PhysRevB.47.7995)], and the results do not depend on the choice of gauge, which truncating the matter states can violate [[21](https://arxiv.org/abs/1809.08749)].

## Methods

| Method                                                                                                   | Provides                       | Status                                                            |
| -------------------------------------------------------------------------------------------------------- | ------------------------------ | ----------------------------------------------------------------- |
| Finite-temperature Gaussian states with a polaron transformation [[9](https://arxiv.org/abs/1912.11907)] | Phase diagram without a cavity | ● [Calculated](../benchmarks/electron_phonon/shi_2020_thermal.md) |
| Coulomb, dipole and decoupled frames                                                                     | Gauge check for one electron   | ● Tested                                                          |
| Response to a complex twist                                                                              | Superfluid stiffness           | ○ To be developed                                                 |
| Joint phonon and photon transformation                                                                   | Phase diagram with a cavity    | ○ To be developed                                                 |

## References

1. F. Schlawin _et al._, [Phys. Rev. Lett. **122**, 133602 (2019)](https://doi.org/10.1103/PhysRevLett.122.133602), arXiv:1804.07142.
2. G. M. Andolina _et al._, [Phys. Rev. B **109**, 104513 (2024)](https://doi.org/10.1103/PhysRevB.109.104513), arXiv:2210.10371.
3. Q.-D. Jiang, [arXiv:2608.14784](https://arxiv.org/abs/2608.14784) (2026).
4. F. Lindel _et al._, [arXiv:2610.40222](https://arxiv.org/abs/2610.40222) (2026).
5. H. Shi _et al._, [arXiv:2612.09299](https://arxiv.org/abs/2612.09299) (2026).
6. J. C. Inácio _et al._, [arXiv:2606.03733](https://arxiv.org/abs/2606.03733) (2026).
7. L.-T. Shi _et al._, [arXiv:2607.27769](https://arxiv.org/abs/2607.27769) (2026).
8. M. M. Islam _et al._, [arXiv:2509.07865](https://arxiv.org/abs/2509.07865) (2025).
9. T. Shi _et al._, [Phys. Rev. Lett. **125**, 180602 (2020)](https://doi.org/10.1103/PhysRevLett.125.180602), arXiv:1912.11907.
10. O. Bradley _et al._, [Phys. Rev. B **103**, 235104 (2021)](https://doi.org/10.1103/PhysRevB.103.235104), arXiv:2011.11703.
11. V. K. Kozin _et al._, [Phys. Rev. B **111**, 035410 (2025)](https://doi.org/10.1103/PhysRevB.111.035410), arXiv:2405.08642.
12. J. B. Curtis _et al._, [Phys. Rev. Research **5**, 043118 (2023)](https://doi.org/10.1103/PhysRevResearch.5.043118), arXiv:2301.01884.
13. J. Li and M. Eckstein, [Phys. Rev. Lett. **125**, 217402 (2020)](https://doi.org/10.1103/PhysRevLett.125.217402), arXiv:2005.07643.
14. D. R. Nelson and J. M. Kosterlitz, [Phys. Rev. Lett. **39**, 1201 (1977)](https://doi.org/10.1103/PhysRevLett.39.1201).
15. T. Hazra _et al._, [Phys. Rev. X **9**, 031049 (2019)](https://doi.org/10.1103/PhysRevX.9.031049), arXiv:1811.12428.
16. I. Keren _et al._, [Nature **650**, 864 (2026)](https://doi.org/10.1038/s41586-025-10062-6), arXiv:2505.17378.
17. A. Montanaro _et al._, [arXiv:2606.18084](https://arxiv.org/abs/2606.18084) (2026).
18. H. Zhang _et al._, [arXiv:2606.19171](https://arxiv.org/abs/2606.19171) (2026).
19. A. Thomas _et al._, [J. Chem. Phys. **162**, 134701 (2025)](https://doi.org/10.1063/5.0231202), arXiv:1911.01459.
20. D. J. Scalapino _et al._, [Phys. Rev. B **47**, 7995 (1993)](https://doi.org/10.1103/PhysRevB.47.7995).
21. O. Di Stefano _et al._, [Nat. Phys. **15**, 803 (2019)](https://doi.org/10.1038/s41567-019-0534-4), arXiv:1809.08749.
