# Filling and temperature cuts on the periodic 50 × 50 lattice

Computes 56 uniform superconducting (SC) filling and temperature points plus a pinned-CDW common tangent on the periodic $50\times50$ Holstein lattice ($t=1$, $\omega_b=10$) for [Shi, Demler & Cirac](https://arxiv.org/abs/1912.11907), Figs. 1 and 3.

- **Numerical accuracy:** Across all 56 grid points, density errors stay below $3\times10^{-15}$ and $|\mu-\mu_{\mathrm{fd}}|$ stays below $8.1\times10^{-7}$; dense real-space checks on $4\times4$ and $6\times6$ match energy per site to $6.6\times10^{-10}$ and all other observables to $10^{-10}$.
- **Pinned-CDW tangent ($g=5$, $T=0.2$):** Closes to $4\times10^{-15}$ with SC endpoints $\nu_*=0.6863342$ ($\mu=-4.7010238$) and $0.3136658$, lowering the $\nu=0.60$ free energy to $-6.45898988$ versus $-6.44634834$ uniform (SC fraction `0.53667`).

Run from the repository root with the `benchmarks` extra installed:

~~~sh
.venv/bin/python benchmarks/filling/cuts.py         # Three points + common tangent
.venv/bin/python benchmarks/filling/cuts.py --grid  # All 56 points
~~~

[Solver](../../src/gaussianx/models/holstein/filling.py) · [Script](cuts.py) · [Three points](cuts.csv) · [Grid](grid.csv) · [Independent dense and CDW calculations](../sublattice/README.md)

## What the numbers mean

The nearest-neighbor hopping is $-t$ with $t=1$ and $\omega_b=10$, and the spin-balanced density per site is $n=2\nu=1-\overline{r_z}$. **The solver fixes the mean density $\langle\hat n\rangle=2\nu$ via a chemical potential (grand-canonical ensemble).**

Model energies are per site, exclude the oscillator zero point, and include the disconnected term $-g^2n^2/\omega_b$. After solving the frozen-field number equation by bisection, we restore the physical Hartree shift $-2g^2n/\omega_b$ to $\mu$. Fixed-point mixing updates the pairing field, dispersion, phonon squeezing, and displacement kernel jointly to locate translationally invariant stationary SC states directly.

- **Column conventions:** As in the [dense calculation](../sublattice/README.md), `Delta_0` is $V_{ii}F_{ii}$ using the bare reference pair $F_{ii}$, `pair` is the dressed physical pair amplitude, and `Delta_dressed` multiplies `pair` by $V_{ii}$. The shifted free energy is $f_s=f+4g^2\nu/\omega_b$, `kappa` reports the paper's convention $\partial_\nu\mu$ (inverse compressibility), and `mu_fd` is the central difference $\tfrac12\partial_\nu f$ with spacing `0.001`.
- **Grid coverage & consistency checks:** The 56 points comprise 21 densities and three 12-temperature cuts sharing one overlap point. Maximum density error is below $3\times10^{-15}$ and largest $|\mu-\mu_{\mathrm{fd}}|$ is below $8.1\times10^{-7}$. On three doped $4\times4$ and $6\times6$ test points, independently solving the dense real-space equations at the fitted $\mu$ reproduced energy per site to $6.6\times10^{-10}$ and filling, pair, gap, doublon, and entropy to $10^{-10}$, confirming internal consistency between the periodic Bloch and dense solvers.

## Restricted common tangent

At $g=5$, $T=0.2$, holding the separately converged half-filled folded checkerboard fixed at $f_{\mathrm{CDW}}(1/2)=-5.51878511466$, we solve

$$
f_{\mathrm{SC}}(\nu_\ast) - f_{\mathrm{CDW}}(1/2) = (2\nu_\ast-1)\mu_{\mathrm{SC}}(\nu_\ast).
$$

The tangent equation closes to $4\times10^{-15}$, giving SC endpoint **0.6863342** ($\mu=-4.7010238$) and particle–hole reflected endpoint `0.3136658`. At $\nu=0.60$, the tangent free energy is `-6.45898988` (below the uniform `-6.44634834`) with SC fraction `0.53667`.

**Scope:** Because the CDW endpoint is pinned at half filling ($\nu=1/2$) here, full reoptimization of both endpoints at the tangent chemical potential—along with comparison to the digitized Fig. 3(d) tangent and the approximate textual interval—is performed in [coexistence](../coexistence/README.md). Because the one-cell SC ansatz enforces translational invariance, the mixed-order instability of Fig. 3 is probed in the [two-sublattice calculation](../coexistence/README.md), and unrestricted spatial domains are computed in [domains](../domains/README.md).
