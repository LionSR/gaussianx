# Helium-4: one frozen pair

From the package root with VarGaussX on the Python path:

~~~sh
python benchmarks/helium/pair.py
~~~

Two atoms in a 10 Å periodic cube straddle a face at the 12–6 minimum
$r=2^{1/6}\sigma$. Take $b=2.5$ Å, $\sigma=2.556$ Å and, explicitly for
this illustrative model, $\epsilon=0.85$ meV. With $q=(b/r)^5$ and
$K=\hbar^2/(2m_4)=0.52218007$ meV Å², the script checks JAX derivatives
against the **total** local energy in three dimensions:

$$
E_{\mathrm{loc}}=V-K\left(\nabla^2\log\psi+|\nabla\log\psi|^2\right)
=-\epsilon-2K(25q^2-20q)/r^2.
$$

Expect $-0.37574033$ meV. The factor two counts both kinetic terms, not
both pair orders. This is neither a ground-state estimate nor a fit.

## Conventions and archive review

- The two McMillan notebooks use one nearest image per $i<j$. We keep
  the pair axis last, summing only that axis, not batches as the notebook
  potential would. No radial cutoff, smoothing or tail correction. Avoid
  coincidences and half-box image ties when differentiating.
- We freeze their variable exponent at five: $\log\psi=-\sum_{i<j}(b/r_{ij})^5$,
  not $\log|\psi|^2$. For the convention with a prefactor $1/2$, use
  $b_{1/2}=2^{1/5}b$. The potential is $4\epsilon\sum_{i<j}(s^{12}-s^6)$,
  $s=\sigma/r_{ij}$. The notebook mass parameter 1.66039 with $\hbar=1$
  does not give the above $K$ in these units.
- The N108 notebook actually sets $N=64$. Its 3D histogram omits the
  unordered-pair factor: divide counts per sample by $N\rho\,\Delta V/2$
  for $\rho=N/V$ (uniform finite-system baseline $1-1/N$). The N32 notebook
  includes that half but uses $u''+u'/r$ instead of $u''+2u'/r$ in its
  3D radial kinetic estimate. Neither plot is a regression reference.
- Despite the directory name, these are not dipolar interactions. Helium.py
  instead sketches 1D Aziz helium in reduced lengths $r/r_m$; its parameters
  are not interchangeable with these. HO.py is an unrelated oscillator.
