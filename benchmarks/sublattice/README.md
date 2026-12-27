# Competing spinful Holstein fixed points

[Real space](../../src/gaussianx/models/holstein/sublattice.py) · [Folded CDW](../../src/gaussianx/models/holstein/cdw.py) · [Stationary data](stationary.csv) · [10×10 scans](scans/README.md)

- **Target:** Competing checkerboard charge-density-wave (CDW) and uniform superconducting (SC) fixed points of the 2D spinful Holstein model ($t = 1$, $g = 5$, $\omega_b = 10$), reproducing [Shi, Demler & Cirac (`arXiv:1707.05902v1`)](https://arxiv.org/abs/1707.05902v1), Sec. V, and [Shi, Demler & Cirac (`arXiv:1912.11907`)](https://arxiv.org/abs/1912.11907), Figs. 1, 3 and SM35–47.
- **Main results:** On $10\times 10$ at $T = 0$, the CDW lowers the grand potential below uniform SC by $0.05705122$ at $\mu = -5$ ($\rho_s = 0.420042$, staggered displacement $-0.840083$), whereas uniform SC wins by $0.000376$ at $\mu = -5.3$ ($\nu = 0.313088$, onsite gap $1.87152$). On $4\times 4$ at $T = 0.2$, CDW and SC cross at $\mu = -4.70518289$, with an unstable mixed root $0.014941$ higher in grand potential. On $50\times 50$ at $T = 0.2, \mu = -5$, the $O(N\log N)$ folded CDW solver gives unshifted $f = -5.51878511466$.
- **Run** from the repository root with editable `gaussianx` and JAX float64:

~~~sh
.venv/bin/python -B benchmarks/sublattice/checks.py
.venv/bin/python -B benchmarks/sublattice/competition.py
~~~

~~~python
import jax
from gaussianx import cdw, holstein, sublattice

with jax.enable_x64():
    m = holstein.nearest_neighbor((4, 4), omega_b=10.0, g=5.0)
    s = sublattice.solve(m, T=0.2, mu=-5.0, pairing=1.0, staggered=0.1).checked().value
    obs = sublattice.observables(s, m, T=0.2, mu=-5.0)
    Gamma_f = sublattice.nambu_covariance(sublattice.reference(s, m, T=0.2))
    m = holstein.nearest_neighbor((50, 50), omega_b=10.0, g=5.0)
    s = cdw.solve(m, T=0.2).checked().value
    print(cdw.observables(s, m, T=0.2))
~~~

## Results

All results in [stationary.csv](stationary.csv) use a periodic square lattice at $t = 1$, $g = 5$, $\omega_b = 10$, reporting energies and entropies per site without oscillator zero-point energy. Phases at fixed $\mu$ are compared by grand potential $f - 2\mu\nu$, where $f = E - TS$ and $\nu$ is the filling per spin; symmetry-breaking seeds construct only the initial guess and are absent from the converged Hamiltonian.

- **2017 Fig. 13 ($10\times 10$, $T = 0$):** At $\mu = -5$, the checkerboard beats the uniform paired branch by $0.05705122$, with per-spin modulation $0.420042$ and physical staggered displacement $-0.840083$. At $\mu = -5.3$, the paired solution is lower by $0.000376$, with $\nu = 0.313088$ and onsite gap $1.87152$. These branch assignments come directly from the variational equations and agree with the paper; [scans/README.md](scans/README.md) covers all four couplings of Fig. 12 and the maps of Fig. 13.
- **Thermal competition ($4\times 4$, $T = 0.2$):** The compiled bracketed search [`solvers.zero`](../../src/gaussianx/solvers.py) locates the CDW–SC crossing at $\mu = -4.70518289$, with $\nu = 0.500006$ (CDW) and $\nu = 0.687514$ (SC).
  - A Krylov root initialized from $40$% SC and $60$% CDW generators converges to a mixed state ($\nu = 0.561423$, $\rho_s = 0.342035$, $\Delta_0 = 1.012640$, $\Delta_\pi = -0.511064$) whose grand potential lies **higher** by $0.014941$. Continuing to $\mu \pm 0.001$ yields a negative density slope and lower grand potentials at the central $\mu$, confirming local thermodynamic instability of this homogeneous mixed state.
- **Thermal half-filled reference ($50\times 50$, $T = 0.2$, $\mu = -5$):** The folded CDW solver yields unshifted free energy $f = -5.51878511466$ (compared to the shifted convention $f_s = f + 4g^2\nu/\omega_b$). This half-filled value serves as a reference point for tangent estimates at $\mu = -5$, while coexistence endpoints at other chemical potentials require solving at the corresponding $\mu$. Fixed-filling real-space states for Fig. 1(b) appear in [domains](../domains/README.md), and Fig. 1(a) boundaries appear in [coexistence/boundaries](../coexistence/boundaries/README.md).

## Stationary equations

The implementation follows the [blocked conventions](../../NOTATION.md) for real singlet states: $\rho_{ij} = \langle c^\dagger_{i\sigma} c_{j\sigma}\rangle_G$, $F_{ij} = \langle c_{j\downarrow} c_{i\uparrow}\rangle_G$, site totals $n_i = 2\rho_{ii}$, and $D = \mathrm{diag}(n) + 2(F^2 - \rho^2)$ (entrywise squares). Reference phonon variances are written $X, P$, while mean momentum and position–momentum covariance vanish.

For $U_S = \exp(i p^T \lambda n)$, set $\omega = \omega_b$, $A = g^2/\omega$, $G = gI - \omega\lambda$, and $V = 2[\omega\lambda^T\lambda - g(\lambda + \lambda^T)]$. Eliminating the Gaussian mean gives $\Delta_x = -2Gn/\omega$ and physical displacement $d = -2gn/\omega$. With column differences $w_{ij} = \lambda_i - \lambda_j$ and signed hopping $u_{ij} = t_{ij}\exp(-w_{ij}^T P w_{ij}/2)$, the total energy is

$$
E_{\mathrm{tot}}=2u:\rho+V:D/2-A n^T n+\omega\thinspace\mathrm{tr}(X+P-2I)/4.
$$

Setting $W = -2u\circ\rho$ and $L = \mathrm{diag}(W\mathbf{1}) - W$, the derivatives of $E_{\mathrm{tot}} - \mu\sum_i n_i$ with respect to $\rho$, $F$, and $P$ are $2h$, $2\Delta$, and $K_p/4$:

$$
h_{ij}=u_{ij}-V_{ij}\rho_{ij}+\delta_{ij}(V_{ii}/2-2An_i-\mu),\qquad \Delta=V\circ F,
$$
$$
K_p=\omega I+4\lambda L\lambda^T,\qquad \partial_\lambda E_{\mathrm{tot}}=2(P\lambda L-GD).
$$

Both hopping directions enter the derivative. The reduced Gibbs covariance in $(c_\uparrow, c_\downarrow^\dagger)$ order has blocks $(I - \rho, -F; -F, \rho)$, equal to the spectral sigmoid of $(h, \Delta; \Delta, -h^T)/T$ (SM39) or the positive-energy projector at $T = 0$, with each eigenvalue contributing one binary mode entropy. The physical onsite pair amplitude is $F_{ii}\exp[-2(\lambda^T P \lambda)_ {ii}]$, whereas the uniform and staggered Fourier gap averages use the mean-field pairing field $V_{ii} F_{ii}$. For each eigenvalue $k$ of $K_p$, $s = \sqrt{k/\omega}$ gives $(X, P) = (s, 1/s)\coth(\omega s / 2T)$ in that eigenbasis.

- **Real-space fixed-point iteration ($O(N^3)$ per step):** Each iteration mixes the three mean-field generators and takes a negative gradient step in $\lambda$ right-preconditioned by the supported inverse of $2(\omega D + L)$, checking convergence on raw field discrepancies and the unpreconditioned gradient. The solver permits arbitrary real-space site profiles without translation projection, restricted to spin-balanced real singlets under $U_S$. Because this is direct fixed-point root finding and a zero pairing seed stays normal, zero-temperature paired branches require gapped pure solutions as seeds.
- **Folded CDW solver ($O(N\log N)$ per step):** At $\mu = -2A$ without pairing, the folded solver sets $2\rho_{ij} = \delta_{ij} - z_{i-j} - (-1)^i y_{i-j}$ (with coordinate parity sum), where $z$ and $y$ have disjoint opposite- and same-sublattice supports. In $(k, k+Q)$ space the field is $\xi_k \sigma_z + b_k \sigma_x$; $z$ and $y$ inverse-transform these components multiplied by $\tanh(E_k/2T)/E_k$ for $E_k = \sqrt{\xi_k^2 + b_k^2}$.
  - This yields $D_q = [1 - \mathrm{FFT}(z^2 + y^2)_q]/2$, $\rho_s = -y_0/2$, and $\lambda_q = g D_q / (\omega D_q + P_q L_q)$, fixing $\lambda_0 = g/\omega$ even on a null total-number mode. The full FFT zone counts both spins with two binary entropies per momentum.
- **Verification checks:** [competition.py](competition.py) matches symmetric SC against the homogeneous RK4 flow and CDW against the folded solution (energy, entropy, doublon, order, and all displacement modes within $2\times 10^{-9}$), and confirms that a sign-reversed checkerboard perturbation of a paired seed recovers the translated CDW. [checks.py](checks.py) verifies full Nambu and oscillator Gibbs matrices, entropy, and purity constraints on four sites, and differentiates an independent spin-summed energy at fixed Gaussian displacement with all four central-difference errors below $10^{-9}$.
