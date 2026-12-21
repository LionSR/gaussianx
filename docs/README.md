# Quantum many-body physics in JAX

Compute ground states, thermal equilibrium properties, and real-time dynamics with Gaussian and non-Gaussian variational states in JAX.

[**Quickstart**](user_guide/quickstart.ipynb) · [Methods](user_guide/introduction.md) · [Benchmarks](https://sirui-lu.com/gaussianx/benchmarks/) · [Experiments](https://sirui-lu.com/gaussianx/benchmarks/experiments/)

<figure class="doc-figure">

[![The mean position of a Kerr oscillator collapses and revives. A superposition of six coherent states follows the Fock-space reference while one coherent state keeps oscillating.](assets/overview/kerr_revival.svg)](assets/overview/kerr_revival.svg)

<figcaption>

A `GaussianSum` of six coherent states evolved under `RealTime` reproduces the collapse and revival of a Kerr oscillator missed by a single coherent state ([Kerr oscillator notebook](user_guide/lcgs.ipynb#collapse-and-revival-in-a-kerr-oscillator)).

</figcaption>

</figure>

<figure class="doc-figure">

[![Four fermions on a ring. As more Slater determinants are superposed, the mean energy barely moves and the spread of measured energies narrows.](assets/user_guide/slater_convergence.svg)](assets/user_guide/slater_convergence.svg)

<figcaption>

Superposing additional Slater determinants narrows the energy spread while barely shifting the mean energy ([LCGS notebook](user_guide/lcgs.ipynb#adding-determinants-on-the-ring)).

</figcaption>

</figure>
