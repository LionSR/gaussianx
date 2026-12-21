# Superconductivity and phase separation in electron–phonon models

Phonons bind electrons into pairs, but the pairs need not superconduct. In Holstein models strong coupling leads to charge order and phase separation [[1](https://arxiv.org/abs/1912.11907), [2](https://arxiv.org/abs/2607.08176)]. Phonons that modulate the hopping can instead give light bipolarons and a higher transition temperature [[3](https://arxiv.org/abs/2203.07380)]. Out of equilibrium, it is disputed whether superconducting-like optical spectra of driven K$_3$C$_{60}$ show superconductivity [[4](https://arxiv.org/abs/2301.08633), [5](https://arxiv.org/abs/2210.01114)].

## Models

Both models have hopping $t$, repulsion $U$ and phonons of frequency $\omega_0$. They differ in the coupling to the displacement $X$. Sums over bonds run over both directions:

$$
H_{\mathrm{Holstein}} = -t\sum_{\langle ij\rangle\sigma} c_{i\sigma}^\dagger c_{j\sigma} + g\sum_{i\sigma} X_i n_{i\sigma} + H_U + H_{\mathrm{ph}},
$$

$$
H_{\mathrm{bond}} = -t\sum_{\langle ij\rangle\sigma} \left(1 - \alpha X_{ij}\right) c_{i\sigma}^\dagger c_{j\sigma} + H_U + H_{\mathrm{ph}} .
$$

In the second, Su–Schrieffer–Heeger form, the linear coupling can reverse the sign of the hopping at large displacement, and this has to be monitored. A pump pulse enters through the Peierls phase of the hopping.

## Open questions

1. **When do pairs superconduct rather than separate?** Bond coupling gives light bipolarons in a dilute system [[3](https://arxiv.org/abs/2203.07380)]. At half filling and $U = 0$ the ground state is a valence-bond solid or, for faster phonons, an antiferromagnet [[6](https://arxiv.org/abs/2102.08899)]. The behaviour between these limits is open.
2. **Is light-enhanced pairing coherent?** In a doped Hubbard–Holstein cluster a pulse enhances $d$-wave pairing and shortens its correlation length [[7](https://arxiv.org/abs/2101.03495)], which suggests fluctuating pairs.
3. **Is the optical signature conclusive?** Saturation of the optical response can mimic superconducting spectra [[5](https://arxiv.org/abs/2210.01114)]. This conclusion is contested [[8](https://arxiv.org/abs/2303.10169)]. A clean metal also gives a $1/\omega$ response, so the uniform conductivity alone cannot decide.

## Requirements for a resolution

- In equilibrium, the energy is tested against separation into two phases, and pair, charge, spin and bond correlations are compared.
- Out of equilibrium, the superfluid stiffness is obtained from a transverse field at long wavelength, separately from the Drude weight. It vanishes for a driven normal metal.
- All competing initial states are recorded, because the response to the pulse can change sign between them.

## Methods

| Method | Provides | Status |
|---|---|---|
| Finite-temperature Gaussian states with a polaron transformation | Holstein phase separation | ● [Calculated](../benchmarks/electron_phonon/shi_2020_thermal.md) |
| Non-Gaussian exact diagonalization | Ground states and pulses on small clusters | ◐ [Eight-site trends reproduced](../benchmarks/electron_phonon/wang_2020_ngsed.md) |
| Non-Gaussian matrix product states | Holstein chains and ladders | ◐ [Small systems](../benchmarks/electron_phonon/jiang_2026_ngsmps.md) |
| Matrix product states with bond phonons | Bond-coupled chains and ladders | ○ To be developed |
| Transverse response after a pulse | Superfluid stiffness in time | ○ To be developed |

## References

1. T. Shi *et al.*, [Phys. Rev. Lett. **125**, 180602 (2020)](https://doi.org/10.1103/PhysRevLett.125.180602), arXiv:1912.11907.
2. S. Jiang *et al.*, [arXiv:2607.08176](https://arxiv.org/abs/2607.08176) (2026).
3. C. Zhang *et al.*, [Phys. Rev. X **13**, 011010 (2023)](https://doi.org/10.1103/PhysRevX.13.011010), arXiv:2203.07380.
4. E. Rowe *et al.*, [Nat. Phys. **19**, 1821 (2023)](https://doi.org/10.1038/s41567-023-02235-9), arXiv:2301.08633.
5. J. S. Dodge *et al.*, [Phys. Rev. Lett. **130**, 146002 (2023)](https://doi.org/10.1103/PhysRevLett.130.146002), arXiv:2210.01114.
6. A. Götz *et al.*, [Phys. Rev. B **105**, 085151 (2022)](https://doi.org/10.1103/PhysRevB.105.085151), arXiv:2102.08899.
7. Y. Wang *et al.*, [Phys. Rev. X **11**, 041028 (2021)](https://doi.org/10.1103/PhysRevX.11.041028), arXiv:2101.03495.
8. M. Buzzi *et al.*, [arXiv:2303.10169](https://arxiv.org/abs/2303.10169) (2023).

Related work: magnetic field expulsion in driven YBa$_2$Cu$_3$O$_{6.48}$, [Nature **632**, 75 (2024)](https://doi.org/10.1038/s41586-024-07635-2), and a search for it in K$_3$C$_{60}$, [Phys. Rev. Research **7**, 043270 (2025)](https://doi.org/10.1103/21g5-x5bj).
