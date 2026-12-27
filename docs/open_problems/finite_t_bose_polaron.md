# Bose polarons at strong coupling and finite temperature

An impurity in a Bose–Einstein condensate forms a quasiparticle, the Bose polaron [[1](https://arxiv.org/abs/1605.00729), [2](https://arxiv.org/abs/1604.07883), [3](https://arxiv.org/abs/2501.09618)]. Near a Feshbach resonance the spectrum broadens strongly [[2](https://arxiv.org/abs/1604.07883), [4](https://arxiv.org/abs/2402.14816)], and this description is incomplete in two respects. Theory predicts bound states of the impurity with many bosons [[5](https://arxiv.org/abs/2108.03175), [6](https://arxiv.org/abs/2306.09075), [7](https://arxiv.org/abs/2305.00835)]. Experiments also report different trends with temperature. Injection spectra narrow on warming near unitarity but broaden at weak coupling [[8](https://arxiv.org/abs/2508.06493)]. Ejection spectra of a trapped gas broaden relative to $E_n$ as the local $T/T_c$ rises towards one [[9](https://arxiv.org/abs/1904.02685)], where $E_n = k_n^2/4m_r$ is set by the density, $k_n = (6\pi^2 n)^{1/3}$, and $m_r$ is the reduced mass.

## Model

A mobile impurity of mass $M$ interacts with bosons of mass $m$ and density $n$ in three dimensions through finite-range potentials:

$$
\begin{aligned}
H ={}& \sum_{\mathbf{k}} \frac{k^2}{2m}\thinspace a_{\mathbf{k}}^\dagger a_{\mathbf{k}} + \frac{\hat{\mathbf{P}}^2}{2M} + \int d\mathbf{r}\thinspace V_{IB}(\mathbf{r}-\hat{\mathbf{R}})\thinspace a_{\mathbf{r}}^\dagger a_{\mathbf{r}} \\
&+ \frac{1}{2}\iint d\mathbf{r}\thinspace d\mathbf{r}'\thinspace V_{BB}(\mathbf{r}-\mathbf{r}')\thinspace a_{\mathbf{r}}^\dagger a_{\mathbf{r}'}^\dagger a_{\mathbf{r}'} a_{\mathbf{r}} .
\end{aligned}
$$

The observables are the injection and ejection spectra $A_{\mathrm{inj}}(\omega)$ and $A_{\mathrm{ej}}(\omega)$ for $0 \le T/T_c \le 1.2$ on both sides of the resonance.

## Open questions

1. **Is the polaron the lowest state?** For a light impurity and sufficiently strong attraction, a variational calculation finds that the polaron is metastable and can decay into larger clusters [[5](https://arxiv.org/abs/2108.03175)]. Pump–probe ejection finds spectral weight well below the polaron energy, tentatively compared with an impurity dressed by many bosons and with a bipolaron [[10](https://arxiv.org/abs/2604.18033)]. Potassium impurities in sodium show hybridization with dimers and trimers [[11](https://arxiv.org/abs/2606.20440)].
2. **Does the spectrum narrow or broaden on warming?** Ideal-gas theory gives the narrowing only qualitatively [[8](https://arxiv.org/abs/2508.06493), [12](https://arxiv.org/abs/2403.13582)]. The broadening was measured in a different mixture [[9](https://arxiv.org/abs/1904.02685)], where density and coupling vary together with $T/T_c$; theories of a mobile impurity also predict broadening [[13](https://arxiv.org/abs/1909.12856), [14](https://arxiv.org/abs/1910.02620)]. It is disputed whether the quasiparticle survives at $T_c$ [[15](https://arxiv.org/abs/1708.08861)] or disappears [[16](https://arxiv.org/abs/2105.07738)]. For a single impurity in equilibrium the two spectra are related exactly [[17](https://arxiv.org/abs/2002.01224)], so one method can address both.
3. **What is the role of interactions between the bosons?** Together with the mass ratio, they determine whether large bound clusters form at zero temperature [[6](https://arxiv.org/abs/2306.09075)]. Near $T_c$ their effect on the spectra has been calculated for a repulsive impurity [[18](https://arxiv.org/abs/2412.08546)], but an accurate theory of the critical region is lacking [[3](https://arxiv.org/abs/2501.09618)].

<figure class="doc-figure narrow">

![Energies of the polaron and of a lower impurity state against interaction strength](../assets/open_problems/morgen_2026_fig3.webp)

<figcaption>

**A state below the polaron.** Measured energies of the polaron (green) and of the lower state (blue). Lines: Chevy ansatz (green), coherent ansatz (orange) and bipolaron (black). Fig. 3 of A. M. Morgen _et al._, [arXiv:2604.18033](https://arxiv.org/abs/2604.18033), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), cropped.

</figcaption>
</figure>

<figure class="doc-figure">

![Spectral half width against temperature in one experiment and against interaction strength at three temperatures in another](../assets/open_problems/polaron_width.webp)

<figcaption>

**Two experiments on the width.** Left: ejection from a trapped gas. The local $T/T_c$ rises where the density falls, which also lowers $E_n$ and weakens the coupling from its peak value. The width relative to $E_n$ grows below $T_c$; above about $1.3\thinspace T_c$ it is close to the resolution. Right: injection into a uniform gas. Near unitarity the spectra are narrowest at $4\thinspace T_c$; at weak coupling they are narrowest in the condensate. The vertical scales differ, and the dotted line on the right marks the peak coupling of the left panel. Redrawn from Fig. 3B of [Yan _et al._](https://arxiv.org/abs/1904.02685) and Fig. 2 of [Etrych _et al._](https://arxiv.org/abs/2508.06493)

</figcaption>
</figure>

## Requirements for a resolution

- One method describes both spectra at all temperatures, without a fitted linewidth.
- In equilibrium the spectra satisfy the exact relation for a single impurity, with $\Delta F$ the free-energy shift [[17](https://arxiv.org/abs/2002.01224)]:

$$
A_{\mathrm{ej}}(\omega) = e^{\beta(\Delta F + \omega)} A_{\mathrm{inj}}(-\omega).
$$

- The two- and three-body bound states are recovered at zero density, since three-body correlations affect the polaron energy [[19](https://arxiv.org/abs/1505.04530), [20](https://arxiv.org/abs/1710.02968)].
- The initial momentum distribution of the impurity matches each experiment.
- Gaussian theory of the condensate is not used in the critical region around $T_c$, where mean-field theory fails [[21](https://arxiv.org/abs/0704.1439)].

## Methods

| Method                                                                                                                 | Provides                                 | Status                                                                                                      |
| ---------------------------------------------------------------------------------------------------------------------- | ---------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| Gaussian states with boson correlations [[5](https://arxiv.org/abs/2108.03175), [6](https://arxiv.org/abs/2306.09075)] | Energies and stability at $T = 0$        | ◐ [Partly reproduced](../benchmarks/polarons/christianen_bose_polaron.md)                                   |
| Coherent-state dynamics [[22](https://arxiv.org/abs/1604.06469)]                                                       | Injection spectra at $T = 0$             | ◐ [Partly reproduced](../benchmarks/polarons/christianen_bose_polaron.md)                                   |
| Bosonic functional determinants [[12](https://arxiv.org/abs/2403.13582)]                                               | Exact spectra of an ideal gas at $T > 0$ | ◐ [Implemented](https://sirui-lu.com/gaussianx/reference/gaussianx/observable/boson_fda/), not yet compared |
| Thermal Gaussian states at nonzero momentum                                                                            | Interacting gas away from $T_c$          | ○ To be developed                                                                                           |

## References

1. M.-G. Hu _et al._, [Phys. Rev. Lett. **117**, 055301 (2016)](https://doi.org/10.1103/PhysRevLett.117.055301), arXiv:1605.00729.
2. N. B. Jørgensen _et al._, [Phys. Rev. Lett. **117**, 055302 (2016)](https://doi.org/10.1103/PhysRevLett.117.055302), arXiv:1604.07883.
3. P. Massignan _et al._, [Rev. Mod. Phys. **98**, 035002 (2026)](https://doi.org/10.1103/4nng-bb9z), arXiv:2501.09618.
4. J. Etrych _et al._, [Phys. Rev. X **15**, 021070 (2025)](https://doi.org/10.1103/PhysRevX.15.021070), arXiv:2402.14816.
5. A. Christianen _et al._, [Phys. Rev. A **105**, 053302 (2022)](https://doi.org/10.1103/PhysRevA.105.053302), arXiv:2108.03175.
6. A. Christianen _et al._, [SciPost Phys. **16**, 067 (2024)](https://doi.org/10.21468/SciPostPhys.16.3.067), arXiv:2306.09075.
7. N. Mostaan _et al._, [Phys. Rev. Research **7**, 043349 (2025)](https://doi.org/10.1103/7vdd-8vb4), arXiv:2305.00835.
8. J. Etrych _et al._, [Phys. Rev. Lett. **137**, 193405 (2026)](https://doi.org/10.1103/g8gh-vsyq), arXiv:2508.06493.
9. Z. Z. Yan _et al._, [Science **368**, 190 (2020)](https://doi.org/10.1126/science.aax5850), arXiv:1904.02685.
10. A. M. Morgen _et al._, [arXiv:2604.18033](https://arxiv.org/abs/2604.18033) (2026).
11. C. Robens _et al._, [arXiv:2606.20440](https://arxiv.org/abs/2606.20440) (2026).
12. M. Drescher _et al._, [Phys. Rev. A **110**, 063303 (2024)](https://doi.org/10.1103/PhysRevA.110.063303), arXiv:2403.13582.
13. D. Dzsotjan _et al._, [Phys. Rev. Lett. **124**, 223401 (2020)](https://doi.org/10.1103/PhysRevLett.124.223401), arXiv:1909.12856.
14. B. Field _et al._, [Phys. Rev. A **101**, 013623 (2020)](https://doi.org/10.1103/PhysRevA.101.013623), arXiv:1910.02620.
15. N.-E. Guenther _et al._, [Phys. Rev. Lett. **120**, 050405 (2018)](https://doi.org/10.1103/PhysRevLett.120.050405), arXiv:1708.08861.
16. G. Pascual and J. Boronat, [Phys. Rev. Lett. **127**, 205301 (2021)](https://doi.org/10.1103/PhysRevLett.127.205301), arXiv:2105.07738.
17. W. E. Liu _et al._, [Phys. Rev. Lett. **125**, 065301 (2020)](https://doi.org/10.1103/PhysRevLett.125.065301), arXiv:2002.01224.
18. P. Comaron _et al._, [arXiv:2412.08546](https://arxiv.org/abs/2412.08546) (2024).
19. J. Levinsen _et al._, [Phys. Rev. Lett. **115**, 125302 (2015)](https://doi.org/10.1103/PhysRevLett.115.125302), arXiv:1505.04530.
20. S. M. Yoshida _et al._, [Phys. Rev. X **8**, 011024 (2018)](https://doi.org/10.1103/PhysRevX.8.011024), arXiv:1710.02968.
21. T. Donner _et al._, [Science **315**, 1556 (2007)](https://doi.org/10.1126/science.1138807), arXiv:0704.1439.
22. Y. E. Shchadilova _et al._, [Phys. Rev. Lett. **117**, 113002 (2016)](https://doi.org/10.1103/PhysRevLett.117.113002), arXiv:1604.06469.
