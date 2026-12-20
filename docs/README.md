# Quantum many-body physics in JAX

Compute ground states, thermal equilibrium properties, and real-time dynamics with Gaussian and non-Gaussian variational states in JAX.

<figure class="doc-figure">

[![The mean position of a Kerr oscillator collapses and revives. A superposition of six coherent states follows the Fock-space reference while one coherent state keeps oscillating.](assets/overview/kerr_revival.svg)](assets/overview/kerr_revival.svg)

<figcaption>

A `GaussianSum` of six coherent states evolved under `RealTime` reproduces the collapse and revival of a Kerr oscillator missed by a single coherent state ([Kerr oscillator notebook](user_guide/lcgs.ipynb#collapse-and-revival-in-a-kerr-oscillator)).

</figcaption>

</figure>

Representative benchmarks:

- [**Hubbard–Holstein**](benchmarks/electron_phonon/wang_2020_ngsed.md) (Wang et al., 2020)
- [**Lattice gauge fields**](benchmarks/lgt/sala_2018_lgt.md): string breaking
- [**Bose polarons**](benchmarks/polarons/christianen_bose_polaron.md) (Christianen et al., 2022)

## Energy variance in Slater determinant expansions

An exact eigenstate has zero energy variance. The tutorials illustrate this on a two-site Hubbard dimer and an eight-site fermion ring with hopping $t$ and nearest-neighbor repulsion $V$.

<figure class="doc-figure">

[![Four fermions on a ring. As more Slater determinants are superposed, the mean energy barely moves and the spread of measured energies narrows.](assets/user_guide/slater_convergence.svg)](assets/user_guide/slater_convergence.svg)

<figcaption>

Superposing additional Slater determinants narrows the energy spread while barely shifting the mean energy ([LCGS notebook](user_guide/lcgs.ipynb#adding-determinants-on-the-ring)).

</figcaption>

</figure>

For electron–phonon systems, a conditional displacement couples each electron to its local oscillator ([non-Gaussian states](user_guide/non_gaussian.ipynb)); on an open two-leg ladder, hybrid MPS–Gaussian phonons capture the edge lattice distortion ([non-Gaussian MPS](user_guide/ngsmps.ipynb)).

## Package architecture

<figure class="doc-figure">

[![Imports run from models and experiments down through solvers, operators and states to mathematical kernels. Tensor networks and external exact diagonalization are optional.](assets/architecture/layers_dag.svg)](assets/architecture/layers_dag.svg)

<figcaption>

Custom Hamiltonians reuse the same solvers; see the [architecture guide](user_guide/architecture.md) for the optimization dataflow.

</figcaption>

</figure>

<details id="building-the-documentation-locally">
<summary>Build the documentation locally</summary>

From the repository root, install the site dependencies and start the preview with Node.js 26 LTS and uv.

```sh
cd docs
npm ci
npm run dev
```

[Writing a benchmark record](https://github.com/LionSR/gaussianx/blob/main/docs/CONTRIBUTING.md)

</details>

[Citing](https://sirui-lu.com/gaussianx/citing/) · [Contributor guide](https://github.com/LionSR/gaussianx/blob/main/AGENTS.md)
