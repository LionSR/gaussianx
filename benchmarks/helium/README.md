# Helium-4: one frozen pair

This benchmark verifies JAX first and second spatial derivatives for a two-atom three-dimensional McMillan–Jastrow helium-4 pair against the closed-form local energy ($E_{\mathrm{loc}} = -0.37574033\text{ meV}$). Run from the package root with `gaussianx` on the Python path:

```sh
python benchmarks/helium/pair.py
```

## Setup and analytic target

Two helium-4 atoms sit in a $10\text{ \AA}$ periodic cube, straddling a face at the Lennard-Jones 12–6 minimum $r = 2^{1/6}\sigma$. The illustrative model uses $b = 2.5\text{ \AA}$, $\sigma = 2.556\text{ \AA}$, $\epsilon = 0.85\text{ meV}$, $q = (b/r)^5$, and kinetic constant $K = \hbar^2/(2m_4) = 0.52218007\text{ meV \AA}^2$.

The script compares JAX automatic differentiation against the closed-form total local energy in three dimensions:

$$
E_{\mathrm{loc}} = V - K\left(\nabla^2\log\psi + |\nabla\log\psi|^2\right)
= -\epsilon - 2K(25q^2 - 20q)/r^2.
$$

The analytic value is $-0.37574033\text{ meV}$, where the factor of 2 sums the equal kinetic contributions of both atoms. This script performs a deterministic derivative check on one frozen configuration.

## Conventions and archive review

- **Minimum-image geometry:** Like the two archived McMillan notebooks, the potential uses one nearest image per unordered pair $i < j$ with zero radial cutoff, smoothing, or tail correction. The pair axis stays last and only that axis is summed, keeping leading batch axes intact (whereas the notebook potential summed across batches). Avoid particle coincidences and half-box image ties when differentiating.
- **Wavefunction and potential conventions:** The Jastrow exponent is fixed at five for the amplitude logarithm, $\log\psi = -\sum_{i\lt j}(b/r_{ij})^5$ (for $\log|\psi|^2$ the prefactor doubles, and for conventions carrying an explicit $1/2$ prefactor in $\log\psi$, use $b_{1/2} = 2^{1/5}b$). The pair potential is $4\epsilon\sum_{i\lt j}(s^{12} - s^6)$ with $s = \sigma/r_{ij}$. In these units, the archived notebook mass parameter `1.66039` with $\hbar = 1$ yields a different kinetic prefactor than $K = 0.52218007\text{ meV \AA}^2$.
- **Archived notebook discrepancies:** The N108 notebook sets $N = 64$, and its 3D pair-distribution histogram omits the unordered-pair factor $1/2$; dividing counts per sample by $N\rho\thinspace\Delta V/2$ with $\rho = N/V$ recovers the uniform finite-system baseline $1 - 1/N$. The N32 notebook includes that factor of $1/2$, while its 3D radial kinetic estimate uses the 2D form $u'' + u'/r$ where 3D requires $u'' + 2u'/r$. Because of these bugs, both archived notebook plots are excluded as regression references.
- **Archived scripts:** Despite the original directory name, these helium scripts model short-range Lennard-Jones interactions with zero dipolar coupling. `Helium.py` separately sketches 1D Aziz helium in reduced lengths $r/r_m$ with its own parameter set, and `HO.py` implements an unrelated harmonic oscillator.
