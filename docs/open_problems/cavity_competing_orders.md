# Superconductivity and charge order in a dark cavity

It is disputed whether the vacuum field of a cavity can strengthen superconductivity in equilibrium. At leading order in minimal coupling to a passive mode, Ginzburg–Landau theory forbids it [[1](https://arxiv.org/abs/2608.14784)]. The same work identifies a way around this result: the cavity may weaken an order that competes with superconductivity. We know of no finite-temperature lattice calculation that tests this route without treating the cavity perturbatively or in mean-field theory.

## Model

We propose the two-dimensional Holstein model, in which superconductivity competes with charge order [[2](https://arxiv.org/abs/1912.11907)], coupled to cavity modes through the Peierls phase:

$$
H = -t\sum_{\langle ij\rangle\sigma} e^{i\hat{\theta}_{ij}} c_{i\sigma}^\dagger c_{j\sigma} + \omega_b\sum_i b_i^\dagger b_i + g\sum_{i\sigma} (b_i + b_i^\dagger)\, n_{i\sigma} + \sum_{\mathbf{q}} \omega_{\mathbf{q}}\, a_{\mathbf{q}}^\dagger a_{\mathbf{q}} .
$$

Here $\hat{\theta}_{ij}$ is the line integral of the quantized vector potential along the bond. The sum over bonds runs over both directions, with $\hat{\theta}_{ji} = -\hat{\theta}_{ij}$. A uniform mode whose volume grows with the sample changes the free energy per site only as $1/N$, so a bulk effect requires a continuum of modes.

## Open questions

1. **Can the cavity favour pairing by weakening charge order?** The no-go result covers a single order parameter [[1](https://arxiv.org/abs/2608.14784)]. For intertwined orders, one calculation finds that vacuum fluctuations enhance the charge-density wave instead [[3](https://arxiv.org/abs/2005.07643)].
2. **Does a larger gap imply a higher transition temperature?** Mean-field theory with the full Peierls phase gives a larger gap [[4](https://arxiv.org/abs/2405.08642)]. In two dimensions the transition also depends on the superfluid stiffness, which band narrowing can reduce.
3. **What determines the sign in experiment?** Coupling to a cavity suppresses the superfluid density of an organic superconductor [[5](https://arxiv.org/abs/2505.17378)]. Coupling to surface plasmons lowers $T_c$ in YBCO and raises it in Rb$_3$C$_{60}$ [[6](https://arxiv.org/abs/1911.01459)].

## Requirements for a resolution

- Both the transition temperature and the superfluid stiffness increase. The transition is taken from the coexistence construction, not from the onset of pairing on a uniform branch.
- The stiffness is evaluated at fixed total vector potential, which separates it from screening by the cavity.
- The result converges with lattice size and with the photon cutoff.
- The stiffness vanishes in the normal state, and the results do not depend on the choice of gauge.

## Methods

| Method | Provides | Status |
|---|---|---|
| Finite-temperature Gaussian states with a polaron transformation | Phase diagram without a cavity | ● [Calculated](../benchmarks/electron_phonon/shi_2020_thermal.md) |
| Coulomb, dipole and decoupled frames | Gauge check for one electron | ● Tested |
| Response to a complex twist | Superfluid stiffness | ○ To be developed |
| Joint phonon and photon transformation | Phase diagram with a cavity | ○ To be developed |

## References

1. Q.-D. Jiang, [arXiv:2608.14784](https://arxiv.org/abs/2608.14784) (2026).
2. T. Shi *et al.*, [Phys. Rev. Lett. **125**, 180602 (2020)](https://doi.org/10.1103/PhysRevLett.125.180602), arXiv:1912.11907.
3. J. Li and M. Eckstein, [Phys. Rev. Lett. **125**, 217402 (2020)](https://doi.org/10.1103/PhysRevLett.125.217402), arXiv:2005.07643.
4. V. K. Kozin *et al.*, [Phys. Rev. B **111**, 035410 (2025)](https://doi.org/10.1103/PhysRevB.111.035410), arXiv:2405.08642.
5. I. Keren *et al.*, [Nature **650**, 864 (2026)](https://doi.org/10.1038/s41586-025-10062-6), arXiv:2505.17378.
6. A. Thomas *et al.*, [J. Chem. Phys. **162**, 134701 (2025)](https://doi.org/10.1063/5.0231202), arXiv:1911.01459.

Related work: cavity tuning of CsV$_3$Sb$_5$ from first principles, [arXiv:2607.27769](https://arxiv.org/abs/2607.27769); a cavity at a different temperature from the electrons, [arXiv:2509.07865](https://arxiv.org/abs/2509.07865).
