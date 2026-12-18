# gaussianx documentation

Compute ground states, thermal properties and real-time dynamics of quantum many-body systems in JAX.

[Quickstart](user_guide/quickstart.ipynb) · [Methods](user_guide/introduction.md) · [API reference](reference/gaussianx/index.md)

<figure class="doc-figure" markdown="1">

[![The mean position of a Kerr oscillator collapses and revives. A superposition of six coherent states follows the Fock-space reference while one coherent state keeps oscillating.](assets/overview/kerr_revival.svg)](assets/overview/kerr_revival.svg)

<figcaption markdown="1">

In the [Kerr oscillator notebook](user_guide/lcgs.ipynb#kerr), [`RealTime`](reference/gaussianx/driver/index.md#gaussianx.driver.RealTime) evolves a [`GaussianSum`](reference/gaussianx/vqs/index.md#gaussianx.vqs.GaussianSum) of six wave packets. Their interference captures the [collapse and revival](benchmarks/lcgs/gaussian_superpositions.md#3-bosonic-multi-gaussian-ad-tdvp-cat-revivals-and-bosehubbard-tunneling) one packet misses.

</figcaption>

</figure>

<div class="problem-grid questions" markdown="1">

- [:physics-charge-order: **Hubbard–Holstein** Spin or charge order?](benchmarks/electron_phonon/wang_2020_ngsed.md)
- [:physics-gauge: **Lattice gauge fields** When does a string break?](benchmarks/lgt/sala_2018_lgt.md)
- [:physics-bose-polaron: **Bose polarons** How dense is the cloud?](benchmarks/polarons/christianen_bose_polaron.md)

</div>

[Benchmark sizes and limits](benchmarks/index.md) · [Notation and units](notation.md) · [Figure gallery](illustrations.md)

## How much does a single determinant miss? { #navigation }

An eigenstate has zero energy variance. [Check two sites](user_guide/examples.md), then try an [eight-site ring](user_guide/quickstart.ipynb) with hopping $t$ and nearest-neighbor repulsion $V$.

<figure class="doc-figure" markdown="1">

[![At fixed repulsion, going from one to four determinants lowers the energy per site from −0.4107 to −0.4164 in hopping units. The energy variance per site falls from 0.0339 to 0.0080 in squared hopping units.](assets/user_guide/slater_convergence.svg)](assets/user_guide/slater_convergence.svg)

<figcaption markdown="1">

[Four determinants](user_guide/lcgs.ipynb#slater-branches) cut the variance more than fourfold for just a 1.4% drop in energy. [Vary the repulsion](user_guide/experiments.ipynb).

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

Start the preview server from the repository root.

```sh
uv pip install -e '.[docs]'
.venv/bin/mkdocs serve --watch src
```

To update diagrams and badges, run `.venv/bin/python docs/scripts/render_diagrams.py`. See the [illustration guide](https://github.com/LionSR/gaussianx/blob/main/docs/scripts/README.md) for checks and exports.

</details>

[Contributor guide](https://github.com/LionSR/gaussianx/blob/main/AGENTS.md)
