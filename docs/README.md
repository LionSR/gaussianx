# Quantum many-body physics in JAX { #gaussianx-documentation }

Use Gaussian and non-Gaussian variational states to compute ground states, thermal properties and real-time dynamics.

[Quickstart](user_guide/quickstart.ipynb) · [Methods](user_guide/introduction.md) · [API reference](https://sirui-lu.com/gaussianx/reference/gaussianx/)

<figure class="doc-figure" markdown="1">

[![The mean position of a Kerr oscillator collapses and revives. A superposition of six coherent states follows the Fock-space reference while one coherent state keeps oscillating.](assets/overview/kerr_revival.svg)](assets/overview/kerr_revival.svg)

<figcaption markdown="1">

In the [Kerr oscillator notebook](user_guide/lcgs.ipynb#kerr), [`RealTime`](reference/gaussianx/driver/index.md#gaussianx.driver.RealTime) evolves a [`GaussianSum`](reference/gaussianx/vqs/index.md#gaussianx.vqs.GaussianSum) of six wave packets. Their interference captures the [collapse and revival](benchmarks/lcgs/gaussian_superpositions.md#3-bosonic-multi-gaussian-ad-tdvp-cat-revivals-and-bosehubbard-tunneling) one packet misses.

</figcaption>

</figure>

<!-- featured -->

[Benchmark sizes and limits](benchmarks/index.md) · [Help reproduce a figure](benchmarks/queue.md) · [Notation and units](notation.md) · [Figure gallery](illustrations.md)

## Energy variance in Slater determinant expansions { #navigation }

An eigenstate has zero energy variance. The examples compare a [two-site system](user_guide/examples.md) and an [eight-site ring](user_guide/quickstart.ipynb) with hopping $t$ and nearest-neighbor repulsion $V$.

<figure class="doc-figure" markdown="1">

[![Four fermions on a ring. As more Slater determinants are superposed, the mean energy barely moves and the spread of measured energies narrows.](assets/user_guide/slater_convergence.svg)](assets/user_guide/slater_convergence.svg)

<figcaption markdown="1">

[Adding determinants](user_guide/lcgs.ipynb#slater-branches) narrows the energy spread while the mean barely changes. [Vary the repulsion](user_guide/experiments.ipynb).

</figcaption>

</figure>

For electrons coupled to phonons, let each electron [shift its local oscillator](user_guide/non_gaussian.ipynb). On a [two-leg ladder](user_guide/ngsmps.ipynb), the distortion is strongest at the edge.

## Package architecture

<figure class="doc-figure" markdown="1">

[![Imports run from models and experiments down through solvers, operators and states to mathematical kernels. Tensor networks and external exact diagonalization are optional.](assets/architecture/layers_dag.svg)](assets/architecture/layers_dag.svg)

<figcaption markdown="1">

[Change the Hamiltonian](user_guide/new_model.ipynb) and keep the solver. [Follow one optimization step](user_guide/architecture.md#variational-execution-and-automatic-differentiation-dataflow).

</figcaption>

</figure>

<details id="building-the-documentation-locally" markdown="1">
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
