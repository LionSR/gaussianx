# gaussianx documentation

Use gaussianx to study quantum many-body systems with Gaussian states and their non-Gaussian extensions. [Choose a method](user_guide/introduction.md) or [run your first calculation](user_guide/quickstart.ipynb) in JAX.

<figure class="doc-figure" markdown="1">

[![The mean position of a Kerr oscillator collapses and revives. A superposition of six coherent states follows the Fock-space reference while one coherent state keeps oscillating.](assets/overview/kerr_revival.svg)](assets/overview/kerr_revival.svg)

<figcaption markdown="1">

Six coherent states capture the [Kerr revival](benchmarks/lcgs/gaussian_superpositions.md#3-bosonic-multi-gaussian-ad-tdvp-cat-revivals-and-bosehubbard-tunneling) that a single state misses.

</figcaption>

</figure>

<div class="problem-grid questions" markdown="1">

- [:physics-charge-order: **Hubbard–Holstein** Which order wins?](benchmarks/electron_phonon/wang_2020_ngsed.md)
- [:physics-gauge: **Lattice gauge fields** When does a string break?](benchmarks/lgt/sala_2018_lgt.md)
- [:physics-bose-polaron: **Bose polarons** What surrounds an impurity?](benchmarks/polarons/christianen_bose_polaron.md)

</div>

[Physics in pictures](illustrations.md) pairs each sketch with a plot. Browse by system or method and download the figures and data.

## Using gaussianx { #navigation }

- [Quench a chain](user_guide/quickstart.ipynb), [build a model](user_guide/new_model.ipynb) or [resume a sweep](user_guide/experiments.ipynb).
- Try [non-Gaussian transformations](user_guide/non_gaussian.ipynb), [superpositions](user_guide/lcgs.ipynb) or [matrix product states](user_guide/ngsmps.ipynb).
- Explore the [benchmarks](benchmarks/index.md), [notation](notation.md) and [API](reference/gaussianx/index.md).

## Package architecture

<figure class="doc-figure" markdown="1">

[![Imports run from models and experiments down through solvers, operators and states to mathematical kernels. Tensor networks and external exact diagonalization are optional.](assets/architecture/layers_dag.svg)](assets/architecture/layers_dag.svg)

<figcaption markdown="1">

Imports run down the stack. [Follow one optimization step](user_guide/architecture.md).

</figcaption>

</figure>

## Building the documentation locally

From the repository root, install the docs dependencies and start the preview server.

```sh
uv pip install -e '.[docs]'
.venv/bin/mkdocs serve --watch src
```

Run `.venv/bin/python docs/scripts/render_diagrams.py` to refresh the guide diagrams and badges. The [illustration guide](https://github.com/LionSR/gaussianx/blob/main/docs/scripts/README.md) covers adding an example, checking the diagrams and exporting the collection.

See the [contributor guide](https://github.com/LionSR/gaussianx/blob/main/AGENTS.md) for package boundaries, scientific conventions and test commands.
