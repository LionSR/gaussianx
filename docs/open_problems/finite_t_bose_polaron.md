# Bose polarons at strong coupling and finite temperature

An impurity in a Bose–Einstein condensate forms a quasiparticle, the Bose polaron. Near a Feshbach resonance this description is incomplete in two respects. Theory predicts bound clusters of the impurity with many bosons [[1](https://arxiv.org/abs/2306.09075)]. Experiments also report opposite trends with temperature: injection spectra narrow on warming [[2](https://arxiv.org/abs/2508.06493)], and ejection spectra broaden [[3](https://arxiv.org/abs/1904.02685)].

## Model

A mobile impurity of mass $M$ interacts with bosons of mass $m$ and density $n$ in three dimensions through finite-range potentials:

$$
H = \sum_{\mathbf{k}} \frac{k^2}{2m}\, a_{\mathbf{k}}^\dagger a_{\mathbf{k}} + \frac{\hat{\mathbf{P}}^2}{2M} + \int d\mathbf{r}\, V_{IB}(\mathbf{r}-\hat{\mathbf{R}})\, a_{\mathbf{r}}^\dagger a_{\mathbf{r}} + \frac{1}{2}\int\!\!\int d\mathbf{r}\, d\mathbf{r}'\, V_{BB}(\mathbf{r}-\mathbf{r}')\, a_{\mathbf{r}}^\dagger a_{\mathbf{r}'}^\dagger a_{\mathbf{r}'} a_{\mathbf{r}} .
$$

The observables are the injection and ejection spectra $A_{\mathrm{inj}}(\omega)$ and $A_{\mathrm{ej}}(\omega)$ for $0 \le T/T_c \le 1.2$ on both sides of the resonance.

## Open questions

1. **Is the polaron the lowest state?** Pump–probe ejection finds spectral weight well below the polaron energy, tentatively compared with an impurity dressed by many bosons and with a bipolaron [[4](https://arxiv.org/abs/2604.18033)]. Potassium impurities in sodium show hybridization with dimers and trimers [[5](https://arxiv.org/abs/2606.20440)].
2. **Does the spectrum narrow or broaden on warming?** Ideal-gas theory gives the narrowing only qualitatively [[2](https://arxiv.org/abs/2508.06493), [6](https://arxiv.org/abs/2403.13582)]. The broadening was measured in a different mixture. For a single impurity in equilibrium the two spectra are related exactly [[7](https://arxiv.org/abs/2002.01224)], so one method can address both.
3. **What is the role of interactions between the bosons?** They determine whether large bound clusters form at zero temperature [[1](https://arxiv.org/abs/2306.09075)]. Their effect on the spectra near $T_c$ is open.

## Requirements for a resolution

- One method describes both spectra at all temperatures, without a fitted linewidth.
- In equilibrium the spectra satisfy the exact relation for a single impurity, with $\Delta F$ the free-energy shift [[7](https://arxiv.org/abs/2002.01224)]:

$$
A_{\mathrm{ej}}(\omega) = e^{\beta(\Delta F + \omega)} A_{\mathrm{inj}}(-\omega).
$$

- The two- and three-body bound states are recovered at zero density.
- The initial momentum distribution of the impurity matches each experiment.
- Gaussian theory of the condensate is not used in the critical region around $T_c$.

## Methods

| Method | Provides | Status |
|---|---|---|
| Gaussian states with boson correlations | Energies and stability at $T = 0$ | ◐ [Partly reproduced](../benchmarks/polarons/christianen_bose_polaron.md) |
| Coherent-state dynamics | Injection spectra at $T = 0$ | ◐ [Partly reproduced](../benchmarks/polarons/christianen_bose_polaron.md) |
| Bosonic functional determinants | Exact spectra of an ideal gas at $T > 0$ | ○ To be developed |
| Thermal Gaussian states at nonzero momentum | Interacting gas away from $T_c$ | ○ To be developed |

## References

1. A. Christianen *et al.*, [SciPost Phys. **16**, 067 (2024)](https://doi.org/10.21468/SciPostPhys.16.3.067), arXiv:2306.09075.
2. J. Etrych *et al.*, [Phys. Rev. Lett. **137**, 193405 (2026)](https://doi.org/10.1103/g8gh-vsyq), arXiv:2508.06493.
3. Z. Z. Yan *et al.*, [Science **368**, 190 (2020)](https://doi.org/10.1126/science.aax5850), arXiv:1904.02685.
4. A. M. Morgen *et al.*, [arXiv:2604.18033](https://arxiv.org/abs/2604.18033) (2026).
5. C. Robens *et al.*, [arXiv:2606.20440](https://arxiv.org/abs/2606.20440) (2026).
6. M. Drescher *et al.*, [Phys. Rev. A **110**, 063303 (2024)](https://doi.org/10.1103/PhysRevA.110.063303), arXiv:2403.13582.
7. W. E. Liu *et al.*, [Phys. Rev. Lett. **125**, 065301 (2020)](https://doi.org/10.1103/PhysRevLett.125.065301), arXiv:2002.01224.

Related work: path-integral Monte Carlo at finite temperature, [Phys. Rev. Lett. **127**, 205301 (2021)](https://doi.org/10.1103/PhysRevLett.127.205301); Efimov physics in the polaron, [Phys. Rev. Lett. **115**, 125302 (2015)](https://doi.org/10.1103/PhysRevLett.115.125302).
