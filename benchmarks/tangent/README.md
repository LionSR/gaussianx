# Excitations in the tangent space of a variational state

T. Shi, E. Demler and J. I. Cirac, [arXiv:1707.05902v1](https://arxiv.org/abs/1707.05902v1), Sec. II A 3 and Appendix A, describe excitations by the tangent vectors of a stationary variational state. Their Fig. 14 is a sketch without data. This benchmark compares the energies from [`observable.tangent`](../../src/gaussianx/observable/tangent.py) with exact diagonalization for one electron on two sites, where the first site is coupled to an oscillator:

$$
H=-t\thinspace(c_0^\dagger c_1+\text{h.c.})+\omega_b\thinspace b^\dagger b+g\thinspace x\thinspace n_0,\qquad x=b+b^\dagger,\quad \omega_b=1 .
$$

The variational state is a product of Gaussian states, followed by a displacement of the oscillator if the electron is on the first site (`ConditionalWeyl`). The size of this displacement is varied, too. Its tangent space has four complex dimensions: one or two additional quanta of the oscillator, the transfer of the electron, and this transfer together with one quantum. From the repository root:

~~~sh
python benchmarks/tangent/bond.py --workers 2      # both runs, about half a minute
python benchmarks/tangent/bond.py --stage collect  # the tables and the figures
python -m pytest test/variational/test_tangent.py
~~~

The tables [hop0.6/bond.csv](hop0.6/bond.csv) and [hop0.2/bond.csv](hop0.2/bond.csv) hold all energies and checks for $t = 0.6$ and $0.2$ at 21 couplings up to $g = 2$, and [hop0.6/bond.pdf](hop0.6/bond.pdf) and [hop0.2/bond.pdf](hop0.2/bond.pdf) show them.

## Four kinds of excitation energies

| Column | Definition | Property |
|---|---|---|
| `tdvp` (time-dependent variational principle), from `modes()` | small oscillations of the projected equations of motion, $\partial_t \delta x = K\thinspace\delta x$ | A broken continuous symmetry gives the frequency zero. There is no bound with respect to the exact energies. |
| `projected`, from `projected_modes()` | eigenvalues $\mu_k$ of $H - E$ in the tangent space, Eqs. (15)–(17) of the paper, with the energy $E$ of the variational state | At a minimum of the energy, $E + \mu_k$ is not below the exact level $k$. A broken symmetry leaves a gap. |
| `quasiparticle`, from `quasiparticle_energies` | sums $\tilde\omega_b$, $2 \tilde\omega_b$ and $\epsilon_1 + \epsilon_2$ of the energies in the quadratic mean-field Hamiltonian, one for the oscillator and two for the electron | The interaction between the excitations is missing. |
| `frozen` | as `tdvp`, but the displacement keeps its value in the ground state | One mode less. |

For a quadratic Hamiltonian in its ground state, the first three agree. The columns `exact` hold the exact energies, and `captured` the weight of each exact state in the space of the variational state and its tangent vectors.

## Results

The two lowest excitations for $t = 0.6$:

| $g$ | exact 1 | `tdvp` | `projected` | `frozen` | `quasiparticle` | weight 1 | exact 2 | `tdvp` | `projected` | weight 2 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.286 | 0.9214 | 0.9214 | 0.9214 | 0.9215 | 1.0101 | 1.0000 | 1.2812 | 1.2813 | 1.2813 | 1.0000 |
| 0.571 | 0.8109 | 0.8110 | 0.8111 | 0.8129 | 1.0378 | 0.9999 | 1.4231 | 1.4237 | 1.4237 | 0.9996 |
| 0.857 | 0.7886 | 0.7881 | 0.7888 | 0.8038 | 1.0571 | 0.9998 | 1.4624 | 1.4766 | 1.4769 | 0.9879 |
| 1.143 | 0.8805 | 0.8839 | 0.8859 | 0.9014 | 1.0409 | 0.9965 | 1.5401 | 1.6280 | 1.6301 | 0.9211 |
| 1.524 | 0.9677 | 0.9693 | 0.9701 | 0.9727 | 1.0166 | 0.9987 | 1.8629 | 1.9151 | 1.9162 | 0.9437 |
| 2.000 | 0.9916 | 0.9919 | 0.9920 | 0.9924 | 1.0058 | 0.9999 | 1.9769 | 1.9812 | 1.9813 | 0.9981 |

- **First excitation.** The equations of motion give it within 0.0038 (0.42%) for $t = 0.6$ and 0.016 (1.85%) for $t = 0.2$. The error is up to 0.023 and 0.090 if the displacement is fixed, and up to 0.27 and 0.23 for the quasiparticles.
- **Second excitation.** The error is below 0.001 for $g \le 0.57$. It is largest, 0.11 and 0.21, at $g = 1.24$, where 10% and 16% of the exact state lie outside of the tangent space.
- **Third and fourth excitation.** They describe the exact levels 3 and 4 only at weak coupling. The error of the fourth reaches 10% between $g = 0.67$ and 0.76 for $t = 0.6$, and between 0.86 and 0.95 for $t = 0.2$. For the third this happens between 1.24 and 1.33, and between 1.33 and 1.43. Beyond, their energies grow roughly as $g^2$, up to 5.8 and 9.4 at $g = 2$, while the exact levels, which contain several quanta, stay below 4.
- **Projected Hamiltonian.** Its energies are higher than those of the equations of motion by at most 0.009 and 0.011.

## Equations

For real parameters $x^\mu$, let $\vert V_\mu\rangle = (1 - \vert\Psi\rangle\langle\Psi\vert)\thinspace\partial_\mu\vert\Psi\rangle$ be the tangent vectors without their part along the state, and

$$
\langle V_\mu\vert V_\nu\rangle=\tfrac12\left(g_{\mu\nu}+i\thinspace\omega_{\mu\nu}\right)
$$

with the metric $g$ and the symplectic form $\omega$. In this section these letters do not mean the coupling and a frequency. The projected equations of motion in imaginary and real time are

$$
g\thinspace\partial_\tau x=-\partial E,\qquad \omega\thinspace\partial_t x=-\partial E .
$$

The states of the library implement both velocities, which are linear in the gradient of the energy. Their values for energies $c \cdot x$ with constant $c$ therefore give $g^{-1}$ and $\omega^{-1}$ for every kind of state. Multiplication by $i$ acts on the tangent vectors as $J = \omega^{-1} g$. If the tangent space contains $i \vert V_\mu\rangle$ for every tangent vector, then $J^2 = -1$ (a Kähler manifold), and `kahler_defect` is zero.

At a stationary point, $K = -\omega^{-1} h$ with the matrix $h$ of the second derivatives of the energy. For a change $\delta$ of the parameters with the tangent vector $\vert\delta\rangle = \sum_\mu \delta^\mu \vert V_\mu\rangle$ and the second derivative $\vert\partial^2\Psi(\delta,\delta)\rangle$ of the state in this direction,

$$
\tfrac12\thinspace h(\delta,\delta)=\langle\delta\vert(H-E)\vert\delta\rangle+\mathrm{Re}\thinspace\langle\Psi\vert(H-E)\thinspace\vert\partial^2\Psi(\delta,\delta)\rangle .
$$

The last term changes its sign if $\delta$ is replaced by $J \delta$. The projected Hamiltonian is therefore the part $h_+ = \tfrac12 (h + J^T h J)$ with $h_+(\delta,\delta) = 2\thinspace\langle\delta\vert(H-E)\vert\delta\rangle$. The rest $h - h_+$ couples the state to two excitations at once, as in the random-phase approximation. Eq. (14) of the paper contains only $h_+$, because its derivation keeps the projector onto the tangent space fixed. [Hackl et al., `arXiv:2004.01015`](https://arxiv.org/abs/2004.01015), Sec. 4, compare both spectra.

**Redundant parameters.** A covariance matrix has more entries than the state has directions. The module works in the range of $\omega^{-1}$, which contains only the directions that change the state. `leakage` measures how far $K$ leads out of this space.

**Moving transformation.** For $\vert\Psi\rangle = U \vert G\rangle$ with $U = \exp(i R^T w\thinspace n_0)$, a change of $w$ together with the suitable change of the Gaussian state gives the tangent vector $i\thinspace U \delta R^T dw\thinspace \delta n_0 \vert G\rangle$. Here $R = (x, p)$, $\delta R$ and $\delta n_0$ are the deviations from the mean values in the Gaussian state $\vert G\rangle$, and $\nu = \langle n_0 \rangle$. The new vector is orthogonal to all tangent vectors of the Gaussian state. It adds the block $\nu (1 - \nu) (\Gamma_b + i \sigma)$ to the matrix of overlaps, with the covariance matrix $\Gamma_b$ of the oscillator and $[R_i, R_j] = 2 i \sigma_{ij}$.

## Checks

- **Independent calculation in Fock space.** The script builds the state and its tangent vectors as vectors with 80 levels of the oscillator, from differences of states with slightly different parameters. Overlaps agree with $(g + i \omega)/2$ within $2 \times 10^{-8}$, projected energies within $2.4 \times 10^{-9}$ and the energy within $4 \times 10^{-15}$. The exact levels do not change with 160 levels.
- **Bound.** $E + \mu_k$ lies above the exact level $k$ in all cases.
- **Accuracy.** The Kähler defect stays below $10^{-12}$, and the residuals of all modes below $10^{-10}$.
- **Tests.** `test/variational/test_tangent.py` contains cases with known answers, among them coupled oscillators, free fermions, a broken symmetry and the limit $t = 0$. It also compares the modes with the nonlinear equations of motion.

## Limits

- The number of excitations is the dimension of the tangent space. A decay or a continuum appears only if the number of parameters grows with the system.
- A pair of quasiparticles is a tangent vector of a fermionic Gaussian state, a single one is not.
- For a mixed state, `modes()` describes the motion among the states with the same spectrum. A projected Hamiltonian does not exist then, and `projected_modes()` raises an error.
- The matrices are dense, which allows up to a few thousand parameters. If the stationary state is no minimum, the modes come from a general eigenvalue problem, which JAX solves on the CPU even when it runs on a GPU.
- States without equations of motion in real time, such as those with a Lang–Firsov transformation, are not supported.
