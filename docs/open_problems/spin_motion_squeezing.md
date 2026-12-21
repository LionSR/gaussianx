# Spin squeezing and collective spin in large quantum simulators

Quantum simulators with 60 to 100 spins are beyond exact diagonalization, and their dynamics deviate from the available theory. In dipolar Rydberg arrays the squeezing is weaker than unitary dynamics predicts [[1](https://arxiv.org/abs/2303.08053)]. In a 60-ion crystal prepared along $-y$, the late collective spin [[2](https://arxiv.org/abs/2603.27627)] exceeds our two-group Dicke prediction. In both cases experimental imperfections, omitted couplings and variational error are not fully separated.

## Models

**Rydberg array.** Spins on an open square lattice evolve from a state polarized in the plane under the dipolar XY Hamiltonian [[1](https://arxiv.org/abs/2303.08053)]

$$
H = -\frac{1}{2}\sum_{i<j} K_{ij}\left(\sigma_i^x\sigma_j^x + \sigma_i^y\sigma_j^y\right), \qquad K_{ij} \propto r_{ij}^{-3}.
$$

The observable is the squeezing parameter $\xi_R^2 = V/M^2$, where $V$ is the smallest transverse variance relative to that of uncorrelated spins and $M$ is the contrast.

**Ion crystal.** Spins couple with unequal strengths $g_i$ and phases $\varphi_i$ to one vibrational mode in a transverse field [[2](https://arxiv.org/abs/2603.27627)]. The [reproduction](../benchmarks/experiments/guo_2026_dicke.md) gives the Hamiltonian. The observable is $\langle \mathbf{S}^2\rangle/[S(S+1)]$ with $S = 30$.

## Open questions

1. **What limits the squeezing?** At $N = 64$ a variational calculation of the unitary dynamics gives $-8.4$ dB. Including the known imperfections except detection errors gives $-5.9$ dB, and data corrected for them give $-4.5$ dB [[1](https://arxiv.org/abs/2303.08053)]. The authors suspect unmodelled imperfections.
2. **Why does the collective spin survive?** At 4 ms from $-y$ two groups give 0.28 with a converged phonon basis and 0.26 with Gaussian phonons. The measured value is 0.60, so the Gaussian approximation accounts for little of the difference. From $-x$ the Gaussian calculation gives 0.67, close to the measured 0.63.
3. **Do the two theories agree?** From $-y$, the converged two-group calculation gives $\langle\sigma_z\rangle = +0.02$ at 4 ms and the authors' archived theory gives $-0.05$. This has to be resolved before the difference from experiment is interpreted.

## Requirements for a resolution

- One set of imperfection parameters describes all system sizes, and both initial states of the ion crystal.
- Contrast and variance are compared separately, since errors in them can cancel in $\xi_R^2$.
- The method reproduces exact diagonalization for $N \le 16$, one-axis twisting for uniform couplings, and the forced oscillator at zero transverse field.

## Methods

| Method | Applies to | Status |
|---|---|---|
| Truncated phonon basis, two groups | Ion crystal | ◐ 4 ms only |
| Gaussian phonons, two and three groups | Ion crystal | ● Compared with experiment |
| Matrix product state, 60 separate ions | Ion crystal | ◐ Bond dimension not converged |
| Exact diagonalization, up to 16 spins | Rydberg array | ◐ Available, not yet applied |
| Variational spin state, 36 to 100 spins | Rydberg array | ○ To be developed |

## References

1. G. Bornet *et al.*, [Nature **621**, 728 (2023)](https://doi.org/10.1038/s41586-023-06414-9), arXiv:2303.08053.
2. S.-A. Guo *et al.*, [arXiv:2603.27627](https://arxiv.org/abs/2603.27627) (2026).

Related work: finite-temperature order and scalable squeezing, [Nat. Phys. **20**, 1575 (2024)](https://doi.org/10.1038/s41567-024-02562-5); rotor and spin-wave theory, [Phys. Rev. B **108**, 155130 (2023)](https://doi.org/10.1103/PhysRevB.108.155130); optimal control of dipolar arrays, [Phys. Rev. Lett. **137**, 130801 (2026)](https://doi.org/10.1103/htbh-w6rx); two-mode spin–motion squeezing in an ion crystal, [Nature **660**, 380 (2026)](https://doi.org/10.1038/s41586-026-11346-1).
