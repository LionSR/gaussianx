# Quantum many-body physics in JAX

Compute ground states, thermal equilibrium properties, and real-time dynamics with Gaussian and non-Gaussian variational states in JAX.

[**Quickstart**](user_guide/quickstart.ipynb) · [Methods](user_guide/introduction.md) · [Benchmarks](https://sirui-lu.com/gaussianx/benchmarks/) · [Architecture](user_guide/architecture.md)

<figure class="doc-figure">

[![The mean position of a Kerr oscillator collapses and revives. A superposition of six coherent states follows the Fock-space reference while one coherent state keeps oscillating.](assets/overview/kerr_revival.svg)](assets/overview/kerr_revival.svg)

<figcaption>

A `GaussianSum` of six coherent states evolved under `RealTime` reproduces the collapse and revival of a Kerr oscillator missed by a single coherent state ([Kerr oscillator notebook](user_guide/lcgs.ipynb#collapse-and-revival-in-a-kerr-oscillator)).

</figcaption>

</figure>

## Selected benchmarks

- [Hubbard–Holstein model](benchmarks/electron_phonon/wang_2020_ngsed.md) (Wang et al., 2020)
- [String breaking in lattice gauge theory](benchmarks/lgt/sala_2018_lgt.md) (Sala et al., 2018)
- [Bose polarons](benchmarks/polarons/christianen_bose_polaron.md) (Christianen et al., 2022)
