# Variational principles on manifolds that are not Kähler

Example 20 and Fig. 4 of [arXiv:2004.01015](https://arxiv.org/abs/2004.01015) follow coherent states of two modes with

$$H = \sum_{ij} h_{ij} a_i^\dagger a_j ~, \qquad (q_1, q_2, p_1, p_2) = (\tilde q \cosh r, ~ \tilde q \sinh r, ~ \tilde p \cosh r, ~ - \tilde p \sinh r) ~,$$

where $h$ has the eigenvalues 1 and 2 and its eigenvectors are rotated by the angle $\phi$. For $r \neq 0$ the two directions $\tilde q$ and $\tilde p$ form no complex plane, so the manifold is not Kähler, and the variational principles differ:

- The Lagrangian flow solves $\omega \dot z = - \nabla E$ with the symplectic form $\omega$. It conserves the energy.
- The McLachlan flow is the tangent vector nearest to $- i H | \psi \rangle$. Here it conserves the particle number.

~~~sh
python benchmarks/geometry/fig4_principles.py               # the tables and the figures, 20 seconds
python benchmarks/geometry/fig4_principles.py --stage plot  # only the figures
~~~

## Fig. 4

[`fig4_principles.pdf`](fig4_principles.pdf) shows the four panels, with $r = 0.3$ in (a) and (b), $\phi = 0.3$ in (a) and (c), and zero otherwise. The published curves come from the vector figure in the source of the paper ([`digitize_2004_01015.py`](digitize_2004_01015.py)). Their largest distances from the calculated ones, in units of the axes ([`agreement.csv`](agreement.csv)):

| Panel | Name in the published legend | exact evolution | Lagrangian flow | McLachlan flow |
|---|---|---:|---:|---:|
| (a) | exact | **0.0001** | 1.56 | 0.75 |
| (a) | Lagrangian | 0.75 | 1.81 | **0.0001** |
| (a) | McLachlan | 1.56 | **0.0001** | 1.81 |
| (b) | exact | **0.0001** | 1.14 | 1.09 |
| (b) | Lagrangian | 1.09 | 1.83 | **0.0001** |
| (b) | McLachlan | 1.14 | **0.0001** | 1.83 |

In (c) and (d), where $r = 0$, both flows are the same, and every published curve lies within 0.0001 of the calculated one. The published curves follow from the equations of the paper with these changes:

- The legend and Eqs. (274) and (275) exchange the names of the two flows. The matrix $K_1$ of Eq. (274) belongs to the orthogonal projection, which Eq. (100) calls McLachlan, and $K_2$ to the Lagrangian flow.
- The eigenvectors of $h$ are rotated by $\phi$, as in Eq. (272), and not by $\phi / 2$, as in Eq. (101).
- The displacements are those of Eq. (268). The operator $\hat b$ in Eq. (60) gives them with $- r$ in place of $r$.
- Eq. (270) needs the sign $+ \hat p_2 \sinh r$, as in Eq. (271), and Eq. (277) $\sinh 2 r$ in place of $\sinh 2 \phi$. The matrix $P$ in Eq. (271) reads off $\tilde q$ and $\tilde p$, but it is not the orthogonal projection, which is $(T^{\mathsf T} T)^{-1} T^{\mathsf T}$ with the matrix $T$ of Eq. (268). Eq. (274) gives $K_1$ only with the latter.
- The first two arrows on every curve stand at one and two thirds of its length. This is at the times 1.5 and 3 of the caption only for circles.

## Energy, particle number and phase

[`fig4_diagnostics.pdf`](fig4_diagnostics.pdf) follows the flows of panel (a), with the McLachlan flow under the constraint of a conserved energy as a fourth curve.

| Flow | energy | particle number | time average of the residual | phase at $t = 4.5$ |
|---|---:|---:|---:|---:|
| exact | 0.5929 | 0.5927 | 0 | 0 |
| Lagrangian | 0.5929 | 0.4548 to 0.5927 | 0.694 | 0 |
| McLachlan | 0.5929 to 0.7726 | 0.5927 | 0.586 | −1.102 |
| McLachlan, energy conserved | 0.5929 | 0.4548 to 0.5927 | 0.589 | −0.973 |

The residual is $\Vert (\partial_t + i H) | \psi \rangle \Vert$ for the velocities of the three principles in the states of the Lagrangian flow.

## Two further examples

[`kahlerized_and_modes.pdf`](kahlerized_and_modes.pdf) has no counterpart in the paper.

- **A manifold that is Kähler in one of two planes (a, b).** The displacements of three coupled modes have four parameters. The Kählerized flow of the paper follows only the directions in the Kähler plane: it conserves the energy, but the other plane stands still, and the flow in the first plane is farther from the exact one than that of the two other principles.
- **Holstein dimer (c, d).** For an electron on two sites with the hopping 0.6 and one oscillator, the frequencies of the linearized flow, the eigenvalues of $H$ in the tangent space and the sums of quasiparticle energies are compared with the exact levels. The lowest frequency of the flow vanishes at the coupling $\sqrt{0.3} = 0.548$, where the electron localizes in the variational state, while the exact level decreases smoothly. The response to a weak kick agrees with that of the linearized flow within $3 \cdot 10^{-6}$ of its maximum.

The tests of the library compare the velocities of all principles, the metric, the Berry connection and the tracked phase with a calculation in Fock space ([`test_geometry.py`](../../test/variational/test_geometry.py)).
