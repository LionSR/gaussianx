# Stationary equations of the Holstein model on a lattice

The library solves the equations of [Shi, Demler and Cirac, `arXiv:1707.05902v1`](https://arxiv.org/abs/1707.05902v1), Sec. V, and [`arXiv:1912.11907`](https://arxiv.org/abs/1912.11907), Eqs. (SM35)–(SM47), in four forms with different symmetries:

| Module | Symmetry | Cost of a step for $N$ sites |
|---|---|---|
| [`sublattice`](../../src/gaussianx/models/holstein/sublattice.py) | none | $O(N^3)$ |
| [`two_sublattice`](../../src/gaussianx/models/holstein/two_sublattice.py) | two sites in the unit cell | $O(N \log N)$ |
| [`cdw`](../../src/gaussianx/models/holstein/cdw.py) | charge-density wave at half filling, without pairing | $O(N \log N)$ |
| [`uniform`](../../src/gaussianx/models/holstein/uniform.py), [`filling`](../../src/gaussianx/models/holstein/filling.py) | equal sites, at half filling or at a given filling | $O(N \log N)$ |

`test/variational/test_two_sublattice.py` and `test_filling.py` compare them with each other, and the energy in real space with that of the general non-Gaussian state. The results are in [scans](scans/README.md) for zero temperature (Figs. 12 and 13 of the first paper), and in [coexistence](../coexistence/README.md), [filling](../filling/README.md) and [domains](../domains/README.md) for finite temperature.

~~~python
import jax
from gaussianx import cdw, holstein, sublattice

with jax.enable_x64():
    m = holstein.nearest_neighbor((4, 4), omega_b=10.0, g=5.0)
    s = sublattice.solve(m, T=0.2, mu=-5.0, pairing=1.0, staggered=0.1).checked().value
    print(sublattice.observables(s, m, T=0.2, mu=-5.0))
    m = holstein.nearest_neighbor((50, 50), omega_b=10.0, g=5.0)
    s = cdw.solve(m, T=0.2).checked().value
    print(cdw.observables(s, m, T=0.2))
~~~

Energies and entropies are per site and do not contain the zero-point energy of the oscillators. Two phases at the same $\mu$ are compared by the grand potential $f - 2 \mu \nu$ with the free energy $f = E - T S$ and the filling $\nu$ per spin. The arguments `pairing` and `staggered` shape only the start of the iteration and do not enter the Hamiltonian. A start without pairing stays without pairing, so each phase needs its own start.

## Stationary equations

The Hamiltonian is

$$
H=\sum_{ij\sigma}t_{ij}~c^\dagger_{i\sigma}c_{j\sigma}+\omega\sum_i b^\dagger_i b_i+g\sum_i x_i\hat n_i ~,\qquad x_i=b_i+b^\dagger_i ~,
$$

where $t_{ij}$ contains the sign of the hopping, $\hat n_i$ is the number of electrons on site $i$, and $\omega$ is `omega_b`. The variational state is $U_S = \exp(i \sum_{ij} p_i \lambda_{ij} \hat n_j)$ applied to a Gaussian state, with the momenta $p_i = i (b^\dagger_i - b_i)$ of the oscillators. The real matrix $\lambda$ and the Gaussian state are varied. The states are real spin singlets, and the [conventions](../../NOTATION.md) are those of the library.

The correlations of the electrons in the Gaussian state are $\rho_{ij} = \langle c^\dagger_{i\sigma} c_{j\sigma}\rangle_G$ and $F_{ij} = \langle c_{j\downarrow} c_{i\uparrow}\rangle_G$. They give the mean number $n_i = 2\rho_{ii}$ and the covariance of these numbers, $D = \mathrm{diag}(n) + 2(F^2 - \rho^2)$ with squares of the entries. The covariances of the positions and momenta of the oscillators in the Gaussian state are $X$ and $P$. Set $A = g^2/\omega$, $G = gI - \omega\lambda$, and $V = 2[\omega\lambda^T\lambda - g(\lambda + \lambda^T)]$. The mean positions of the Gaussian state are $\Delta_x = -2Gn/\omega$, and the physical displacements are $d = -2gn/\omega$. With the differences of columns $w_{ij} = \lambda_i - \lambda_j$ and the dressed hopping $u_{ij} = t_{ij}\exp(-w_{ij}^T P w_{ij}/2)$, the total energy is

$$
E_{\mathrm{tot}}=2u:\rho+V:D/2-A n^T n+\omega\thinspace\mathrm{tr}(X+P-2I)/4.
$$

With $W = -2u\circ\rho$ and $L = \mathrm{diag}(W\mathbf{1}) - W$, the derivatives of $E_{\mathrm{tot}} - \mu\sum_i n_i$ with respect to $\rho$, $F$, and $P$ are $2h$, $2\Delta$, and $K_p/4$:

$$
h_{ij}=u_{ij}-V_{ij}\rho_{ij}+\delta_{ij}(V_{ii}/2-2An_i-\mu),\qquad \Delta=V\circ F,
$$
$$
K_p=\omega I+4\lambda L\lambda^T,\qquad \partial_\lambda E_{\mathrm{tot}}=2(P\lambda L-GD).
$$

In the order $(c_\uparrow, c_\downarrow^\dagger)$, the electrons have the covariance $(I - \rho, -F; -F, \rho) = (1 + e^{-M/T})^{-1}$ with the matrix $M = (h, \Delta; \Delta, -h^T)$, Eq. (SM39). At $T = 0$ this is the projector on the positive energies. Each eigenvalue contributes the entropy of one mode. For each eigenvalue $k$ of $K_p$, $s = \sqrt{k/\omega}$ gives $(X, P) = (s, 1/s)\coth(\omega s / 2T)$ in the basis of the eigenvectors.

The gaps `Delta_0` and `Delta_pi` are the uniform and the staggered mean of the pair field $V_{ii} F_{ii}$. The physical pair amplitude on a site is $F_{ii}\exp[-2(\lambda^T P \lambda)_ {ii}]$.

## Solvers

In `sublattice` and `two_sublattice`, every step mixes the new fields $h$, $\Delta$ and $K_p$ with those of the present state, and moves $\lambda$ against its gradient, multiplied by the inverse of $2(\omega D + L)$ on the range of this matrix. The iteration ends when the changes of the fields and the gradient itself fall below the tolerance. At zero temperature a solution is accepted only if the electrons have a gap. The iterations of `cdw` and `filling` solve the equation for $\lambda$ in every step, and `holstein.relax` in `uniform` follows the gradient in imaginary time.

The solver `cdw` uses the symmetry of the half-filled lattice at $\mu = -2A$. There $2\rho_{ij} = \delta_{ij} - z_{i-j} - (-1)^i y_{i-j}$, where $z$ connects sites of different sublattices and $y$ sites of the same one. For the momenta $k$ and $k + Q$ with $Q = (\pi, \pi)$, the field is $\xi_k \sigma_z + b_k \sigma_x$ with Pauli matrices, and $z$ and $y$ are the Fourier transforms of $\xi_k$ and $b_k$ times $\tanh(E_k/2T)/E_k$ with $E_k = \sqrt{\xi_k^2 + b_k^2}$. This gives

$$
D_q = [1 - \mathrm{FFT}(z^2 + y^2)_ q]/2,\qquad \rho_s = -y_0/2,\qquad \lambda_q = \frac{g D_q}{\omega D_q + P_q L_q} ~.
$$
