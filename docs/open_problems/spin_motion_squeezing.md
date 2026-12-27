# Spin squeezing and collective spin in large quantum simulators

Quantum simulators with 60 to 100 spins are beyond exact diagonalization [[1](https://arxiv.org/abs/2303.08053), [2](https://arxiv.org/abs/2603.27627)], and their dynamics deviate from the available theory. The unitary dynamics of a two-dimensional dipolar array resembles one-axis twisting [[3](https://arxiv.org/abs/2205.03910), [4](https://arxiv.org/abs/2303.00380)], and its squeezing is predicted to improve with system size [[3](https://arxiv.org/abs/2205.03910), [5](https://arxiv.org/abs/2301.09636), [6](https://arxiv.org/abs/2006.00723)]. In Rydberg arrays the squeezing does improve with size but is weaker than this prediction [[1](https://arxiv.org/abs/2303.08053)]. In a 60-ion crystal prepared along $-y$, the late collective spin [[2](https://arxiv.org/abs/2603.27627)] exceeds our two-group Dicke prediction. In both cases experimental imperfections, omitted couplings and variational error are not fully separated.

## Models

**Rydberg array.** Spins on an open square lattice evolve from a state polarized in the plane under the dipolar XY Hamiltonian [[1](https://arxiv.org/abs/2303.08053), [7](https://arxiv.org/abs/2207.12930)]

$$
H = -\frac{1}{2}\sum_{i\lt j} K_{ij}\left(\sigma_i^x\sigma_j^x + \sigma_i^y\sigma_j^y\right), \qquad K_{ij} \propto r_{ij}^{-3}.
$$

The observable is the squeezing parameter $\xi_R^2 = V/M^2$ [[8](https://doi.org/10.1103/PhysRevA.50.67)], where $V$ is the smallest transverse variance relative to that of uncorrelated spins and $M$ is the contrast.

**Ion crystal.** Spins couple with unequal strengths $g_i$ and phases $\varphi_i$ to one vibrational mode in a transverse field [[2](https://arxiv.org/abs/2603.27627)], whereas earlier ion crystals realized the uniform Dicke model [[9](https://arxiv.org/abs/1711.07392), [10](https://arxiv.org/abs/2602.06114)]. The [comparison with the experiment](https://sirui-lu.com/physics/reproductions/guo-2026-dicke/) gives the Hamiltonian. The observable is $\langle \mathbf{S}^2\rangle/[S(S+1)]$ with $S = 30$, which unequal couplings can reduce below one [[2](https://arxiv.org/abs/2603.27627)].

## Open questions

1. **What limits the squeezing?** At $N = 64$ a variational calculation of the unitary dynamics gives $-8.4$ dB. Including the known imperfections except detection errors gives $-5.9$ dB, and data corrected for them give $-4.5$ dB [[1](https://arxiv.org/abs/2303.08053)]. The authors attribute the remaining discrepancy to unmodelled imperfections [[1](https://arxiv.org/abs/2303.08053)].
2. **Why does the collective spin survive?** At 4 ms from $-y$ two groups give 0.28 with a converged phonon basis and 0.26 with Gaussian phonons. The measured value is 0.60 [[2](https://arxiv.org/abs/2603.27627)], so the Gaussian approximation accounts for little of the difference. From $-x$ the Gaussian calculation gives 0.67, close to the measured 0.63.
3. **Do the two theories agree?** From $-y$, the converged two-group calculation gives $\langle\sigma_z\rangle = +0.02$ at 4 ms and the authors' archived theory gives $-0.05$ [[2](https://arxiv.org/abs/2603.27627)]. This has to be resolved before the difference from experiment is interpreted.

## Requirements for a resolution

- One set of imperfection parameters describes all system sizes, and both initial states of the ion crystal.
- Contrast and variance are compared separately, since errors in them can cancel in $\xi_R^2$.
- The method reproduces exact diagonalization for $N \le 16$, one-axis twisting for uniform couplings [[11](https://doi.org/10.1103/PhysRevA.47.5138), [12](https://arxiv.org/abs/1512.03756)], and the exact solution for driven phonons at zero transverse field [[13](https://arxiv.org/abs/1510.05003)].

## Methods

| Method                                                                                                                 | Applies to    | Status                         |
| ---------------------------------------------------------------------------------------------------------------------- | ------------- | ------------------------------ |
| Truncated phonon basis, two groups [[2](https://arxiv.org/abs/2603.27627)]                                             | Ion crystal   | ◐ 4 ms only                    |
| Gaussian phonons, two and three groups                                                                                 | Ion crystal   | ● Compared with experiment     |
| Matrix product state, 60 separate ions                                                                                 | Ion crystal   | ◐ Bond dimension not converged |
| Exact diagonalization, up to 16 spins [[1](https://arxiv.org/abs/2303.08053)]                                          | Rydberg array | ◐ Available, not yet applied   |
| Variational spin state, 36 to 100 spins [[1](https://arxiv.org/abs/2303.08053), [3](https://arxiv.org/abs/2205.03910)] | Rydberg array | ○ To be developed              |

## References

1. G. Bornet _et al._, [Nature **621**, 728 (2023)](https://doi.org/10.1038/s41586-023-06414-9), arXiv:2303.08053.
2. S.-A. Guo _et al._, [arXiv:2603.27627](https://arxiv.org/abs/2603.27627) (2026).
3. T. Comparin _et al._, [Phys. Rev. Lett. **129**, 150503 (2022)](https://doi.org/10.1103/PhysRevLett.129.150503), arXiv:2205.03910.
4. T. Roscilde _et al._, [Phys. Rev. B **108**, 155130 (2023)](https://doi.org/10.1103/PhysRevB.108.155130), arXiv:2303.00380.
5. M. Block _et al._, [Nat. Phys. **20**, 1575 (2024)](https://doi.org/10.1038/s41567-024-02562-5), arXiv:2301.09636.
6. M. A. Perlin _et al._, [Phys. Rev. Lett. **125**, 223401 (2020)](https://doi.org/10.1103/PhysRevLett.125.223401), arXiv:2006.00723.
7. C. Chen _et al._, [Nature **616**, 691 (2023)](https://doi.org/10.1038/s41586-023-05859-2), arXiv:2207.12930.
8. D. J. Wineland _et al._, [Phys. Rev. A **50**, 67 (1994)](https://doi.org/10.1103/PhysRevA.50.67).
9. A. Safavi-Naini _et al._, [Phys. Rev. Lett. **121**, 040503 (2018)](https://doi.org/10.1103/PhysRevLett.121.040503), arXiv:1711.07392.
10. B. Bullock _et al._, [Nature **660**, 380 (2026)](https://doi.org/10.1038/s41586-026-11346-1), arXiv:2602.06114.
11. M. Kitagawa and M. Ueda, [Phys. Rev. A **47**, 5138 (1993)](https://doi.org/10.1103/PhysRevA.47.5138).
12. J. G. Bohnet _et al._, [Science **352**, 1297 (2016)](https://doi.org/10.1126/science.aad9958), arXiv:1512.03756.
13. D. Dylewsky _et al._, [Phys. Rev. A **93**, 013415 (2016)](https://doi.org/10.1103/PhysRevA.93.013415), arXiv:1510.05003.
