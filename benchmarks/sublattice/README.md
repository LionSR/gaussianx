# Competing spinful Holstein fixed points

[Real space](../../src/vargaussx/models/holstein/sublattice.py) at fixed chemical potential and [folded CDW](../../src/vargaussx/models/holstein/cdw.py) at the symmetric point. See [1707.05902v1](https://arxiv.org/abs/1707.05902v1), Sec. V, and [1912.11907](https://arxiv.org/abs/1912.11907), Figs. 1, 3 and SM35–47. From the repository root with VarGaussX editable, JAX x64:

~~~sh
.venv/bin/python -B benchmarks/sublattice/checks.py
.venv/bin/python -B benchmarks/sublattice/competition.py
~~~

~~~python
import jax
from vargaussx import cdw, holstein, sublattice

with jax.enable_x64():
    m = holstein.nearest_neighbor((4, 4), omega_b=10.0, g=5.0)
    s, steps, residual = sublattice.solve(m, T=0.2, mu=-5.0, pairing=1.0, staggered=0.1)
    obs = sublattice.observables(s, m, T=0.2, mu=-5.0)
    Gamma_f = sublattice.nambu_covariance(sublattice.reference(s, m, T=0.2))
    m = holstein.nearest_neighbor((50, 50), omega_b=10.0, g=5.0)
    s, steps, residual = cdw.solve(m, T=0.2)
    print(cdw.observables(s, m, T=0.2))
~~~

## Results

[Stationary data](stationary.csv), periodic square lattice, $t=1$, $g=5$, $\omega_b=10$. Energies and entropies are per site, without oscillator zero point. Compare **grand potentials** $f-2\mu\nu$ at fixed $\mu$, with $f=E-TS$ and $\nu$ the filling per spin. Seeds are removed from the Hamiltonian, not persistent fields.

- **2017 Fig. 13:** on $10\times10$ at zero temperature, the checkerboard beats the uniform paired branch at $\mu=-5$ by 0.05705122. The per-spin modulation is 0.420042 and the physical staggered displacement is −0.840083. At $\mu=-5.3$ the paired solution instead wins by only 0.000376, with $\nu=0.313088$ and onsite gap 1.87152. These branch assignments agree with the paper; not a fit to digitized curves. The [scans](scans/README.md) cover the four couplings of Fig. 12 and the maps of Fig. 13.
- **Thermal competition:** on $4\times4$ at $T=0.2$, the compiled bracketed search [`solvers.zero`](../../src/vargaussx/solvers.py) gives a crossing at $\mu=-4.70518289$, $\nu=0.500006$ (CDW) and 0.687514 (SC). A Krylov root starting at 40% SC and 60% CDW generators has $\nu=0.561423$, $\rho_s=0.342035$, $\Delta_0=1.012640$, $\Delta_\pi=-0.511064$. Its grand potential is **higher** by 0.014941. Continuing this root to $\mu\pm0.001$ gives negative density slope and lower grand potentials evaluated back at the central $\mu$. This tests instability, not a stable supersolid or a real-space domain calculation.
- **Thermal half-filled reference:** the folded CDW gives $f=-5.51878511466$ at $50\times50$, $T=0.2$, $\mu=-5$. This is an unshifted free energy, not $f_s=f+4g^2\nu/\omega_b$. It is a point for a tangent estimate, not the finite-temperature endpoint at another chemical potential. The fixed-filling real-space states of Fig. 1(b) are in [domains](../domains/README.md) and the Fig. 1(a) boundaries in [coexistence/boundaries](../coexistence/boundaries/README.md).

## Stationary equations

Use [blocked conventions](../../NOTATION.md). Keep real singlets, $\rho_{ij}=\langle c^\dagger_{i\sigma}c_{j\sigma}\rangle_G$, $F_{ij}=\langle c_{j\downarrow}c_{i\uparrow}\rangle_G$, site totals $n_i=2\rho_{ii}$ and $D=\mathrm{diag}(n)+2(F^2-\rho^2)$ (entrywise squares). Write $X,P$ for reference phonon variances; mean momentum and position–momentum covariance vanish. For $U_S=\exp(i p^T\lambda n)$ set $\omega=\omega_b$, $A=g^2/\omega$, $G=gI-\omega\lambda$, $V=2[\omega\lambda^T\lambda-g(\lambda+\lambda^T)]$. Eliminating the Gaussian mean gives $\Delta_x=-2Gn/\omega$, hence physical $d=-2gn/\omega$. With $w_{ij}=\lambda_i-\lambda_j$ the column difference, $u_{ij}=t_{ij}\exp(-w_{ij}^TPw_{ij}/2)$ uses signed hopping. The total energy is

$$
E_{\mathrm{tot}}=2u:\rho+V:D/2-A n^T n+\omega\,\mathrm{tr}(X+P-2I)/4.
$$

Set $W=-2u\circ\rho$, $L=\mathrm{diag}(W\mathbf1)-W$. Derivatives of $E_{\mathrm{tot}}-\mu\sum_i n_i$ in $\rho,F,P$ are $2h,2\Delta,K_p/4$:

$$
h_{ij}=u_{ij}-V_{ij}\rho_{ij}+\delta_{ij}(V_{ii}/2-2An_i-\mu),\qquad \Delta=V\circ F,
$$
$$
K_p=\omega I+4\lambda L\lambda^T,\qquad \partial_\lambda E_{\mathrm{tot}}=2(P\lambda L-GD).
$$

Both hopping directions enter the derivative. The reduced Gibbs covariance in $(c_\uparrow,c_\downarrow^\dagger)$ order has blocks $(I-\rho,-F;-F,\rho)$, the spectral sigmoid of $(h,\Delta;\Delta,-h^T)/T$ (SM39), or the positive-energy projector at zero temperature. Each eigenvalue contributes one binary mode entropy here. The physical onsite pair is $F_{ii}\exp[-2(\lambda^TP\lambda)_{ii}]$, **not** the gap $V_{ii}F_{ii}$ used for the uniform and staggered Fourier averages. For each eigenvalue $k$ of $K_p$, $s=\sqrt{k/\omega}$ gives $(X,P)=(s,1/s)\coth(\omega s/2T)$ in that basis.

Real-space mixing updates the three generators and takes a negative gradient step in $\lambda$ right-preconditioned by the supported inverse of $2(\omega D+L)$. Test raw field discrepancies and the unpreconditioned gradient. No translation projection, but no spin polarization, complex pairing or more general transformation either. The loop costs $O(N^3)$ per step for $N$ sites. It is not a time evolution or guaranteed minimization. A zero pairing seed can stay normal; use gapped pure solutions.

At $\mu=-2A$ without pairing the folded solver takes $2\rho_{ij}=\delta_{ij}-z_{i-j}-(-1)^i y_{i-j}$, parity summed over coordinates. The opposite- and same-sublattice supports of $z,y$ are disjoint. In $(k,k+Q)$ space the field is $\xi_k\sigma_z+b_k\sigma_x$; $z,y$ inverse-transform these components multiplied by $\tanh(E_k/2T)/E_k$ for $E_k=\sqrt{\xi_k^2+b_k^2}$. Thus $D_q=[1-\mathrm{FFT}(z^2+y^2)_q]/2$, $\rho_s=-y_0/2$ and $\lambda_q=gD_q/(\omega D_q+P_qL_q)$, fixing $\lambda_0=g/\omega$ even for a null total-number mode. The full FFT zone counts both spins with two binary entropies per momentum. Cost is $O(N\log N)$.

**Checks:** the comparison script matches symmetric SC against the homogeneous RK4 flow and CDW against the folded solution (energy, entropy, doublon, order and all displacement modes within $2\times10^{-9}$). A sign-reversed checkerboard perturbation of a paired seed recovers the translated CDW. The separate four-site check compares full Nambu and oscillator Gibbs matrices, entropy and pure constraints, and differentiates an independent spin-summed energy at fixed Gaussian displacement. All four central difference errors were below $10^{-9}$.
