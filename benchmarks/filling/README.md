# Filling and temperature cuts on the periodic 50 × 50 lattice

[Shi, Demler & Cirac](https://arxiv.org/abs/1912.11907), Figs. 1 and 3. Run from the repository root with the `benchmarks` extra installed:

~~~sh
.venv/bin/python benchmarks/filling/cuts.py         # Three points + common tangent
.venv/bin/python benchmarks/filling/cuts.py --grid  # All 56 points
~~~

[Solver](../../src/vargaussx/models/holstein/filling.py) · [Script](cuts.py) · [Three points](cuts.csv) · [Grid](grid.csv) · [Independent dense and CDW calculations](../sublattice/README.md)

## What the numbers mean

The nearest-neighbour hopping is $-t$, with $t=1$ and $\omega_b=10$. The spin-balanced density per site is $n=2\nu=1-\overline{r_z}$. **This is a fixed mean density, not a canonical projection.** Model energies are per site, exclude the oscillator vacuum and include the disconnected term $-g^2n^2/\omega_b$. After solving the frozen-field number equation by bisection we restore the physical Hartree shift $-2g^2n/\omega_b$ to the chemical potential. Fixed-point mixing updates the pairing field, dispersion, phonon squeezing and displacement kernel together. This is not a time trajectory. No translation breaking is allowed on the SC branch.

As in [the dense calculation](../sublattice/README.md), `Delta_0` is $V_{ii}F_{ii}$ with the reference pair $F_{ii}$; `pair` is the physical pair after dressing. `Delta_dressed` multiplies this last value by $V_{ii}$. The shifted free energy is $f_s=f+4g^2\nu/\omega_b$. `kappa` follows the paper's $\partial_\nu\mu$, **not** its reciprocal. The central derivative `mu_fd` is $\tfrac12\partial_\nu f$ with spacing 0.001. The 56 output points include 21 densities and three 12-temperature cuts with one shared point. Maximum density error is below $3\times10^{-15}$ and the largest $|\mu-\mu_{\mathrm{fd}}|$ is below $8.1\times10^{-7}$. On three doped $4\times4$ and $6\times6$ cases, independently solving the dense equations at the fitted chemical potential reproduced the energy per site to $6.6\times10^{-10}$ and the filling, pair, gap, doublon and entropy to $10^{-10}$. These are internal checks, not discrepancies from digitized data.

## Restricted common tangent

At $g=5$, $T=0.2$ use the separately converged, half-filled folded checkerboard as a fixed endpoint. Solve

$$
f_{\mathrm{SC}}(\nu_*) - f_{\mathrm{CDW}}(1/2) = (2\nu_*-1)\mu_{\mathrm{SC}}(\nu_*).
$$

The CDW value is −5.51878511466. The SC endpoint is **0.6863342** with $\mu=-4.7010238$. Particle–hole symmetry gives the reflected endpoint 0.3136658. For $\nu=0.60$ the resulting line gives $f=-6.45898988$, below the uniform $-6.44634834$; the corresponding SC fraction is 0.53667. The tangent equation closes to $4\times10^{-15}$.

This restricted estimate differs from the approximate interval in the text. [Reoptimizing both endpoints and digitizing Fig. 3(d)](../coexistence/README.md) gives agreement with the plotted tangent. The CDW is pinned at half filling, not reoptimized at the tangent chemical potential. A one-cell SC solution cannot display the mixed-order instability in Fig. 3. The [small two-sublattice calculation](../sublattice/README.md) probes that instability separately. Neither result reproduces the unrestricted spatial domain images or the complete phase diagram.
