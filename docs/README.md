# Quantum many-body physics in JAX { #gaussianx-documentation }

Compute ground states, thermal equilibrium properties, and real-time dynamics with Gaussian and non-Gaussian variational states in JAX.

[Quickstart](user_guide/quickstart.ipynb) · [Methods](user_guide/introduction.md) · [API reference](https://sirui-lu.com/gaussianx/reference/gaussianx/)

<figure class="doc-figure">

[![The mean position of a Kerr oscillator collapses and revives. A superposition of six coherent states follows the Fock-space reference while one coherent state keeps oscillating.](assets/overview/kerr_revival.svg)](assets/overview/kerr_revival.svg)

<figcaption>

In the [Kerr oscillator notebook](user_guide/lcgs.ipynb#kerr), [`RealTime`](reference/gaussianx/driver/index.md#gaussianx.driver.RealTime) evolves a [`GaussianSum`](reference/gaussianx/vqs/index.md#gaussianx.vqs.GaussianSum) of six coherent states whose interference reproduces the [collapse and revival](benchmarks/lcgs/gaussian_superpositions.md#3-bosonic-multi-gaussian-ad-tdvp-cat-revivals-and-bosehubbard-tunneling) missed by a single Gaussian.

</figcaption>

</figure>

- [**Hubbard–Holstein**](benchmarks/electron_phonon/wang_2020_ngsed.md) (Wang et al., 2020)
- [**Lattice gauge fields**](benchmarks/lgt/sala_2018_lgt.md): string breaking
- [**Bose polarons**](benchmarks/polarons/christianen_bose_polaron.md) (Christianen et al., 2022)

[Benchmark sizes and limits](benchmarks/index.md) · [Help reproduce a figure](benchmarks/queue.md) · [Notation and units](notation.md) · [Figure gallery](illustrations.md)

## Energy variance in Slater determinant expansions { #navigation }

An exact eigenstate has zero energy variance. The examples illustrate this on a [two-site Hubbard dimer](user_guide/examples.md) and an [eight-site fermion ring](user_guide/quickstart.ipynb) with hopping $t$ and nearest-neighbor repulsion $V$.

<figure class="doc-figure">

[![Four fermions on a ring. As more Slater determinants are superposed, the mean energy barely moves and the spread of measured energies narrows.](assets/user_guide/slater_convergence.svg)](assets/user_guide/slater_convergence.svg)

<figcaption>

[Superposing additional Slater determinants](user_guide/lcgs.ipynb#slater-branches) narrows the energy spread while barely shifting the mean energy; see the [experiments guide](user_guide/experiments.ipynb) for parameter sweeps over the repulsion $V$.

</figcaption>

</figure>

For electron–phonon systems, a [conditional displacement](user_guide/non_gaussian.ipynb) couples each electron to its local oscillator; on an open [two-leg ladder](user_guide/ngsmps.ipynb), the resulting lattice distortion is largest at the edge.

## Package architecture

<figure class="doc-figure">

[![Imports run from models and experiments down through solvers, operators and states to mathematical kernels. Tensor networks and external exact diagonalization are optional.](assets/architecture/layers_dag.svg)](assets/architecture/layers_dag.svg)

<figcaption>

[Custom Hamiltonians](user_guide/new_model.ipynb) reuse the same solvers; see the [architecture guide](user_guide/architecture.md#variational-execution-and-automatic-differentiation-dataflow) for the full optimization dataflow.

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

[Contributor guide](https://github.com/LionSR/gaussianx/blob/main/AGENTS.md)
