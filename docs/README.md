# gaussianx documentation

Use Gaussian states as building blocks for quantum many-body simulations in JAX. Choose a Hamiltonian and a trial state, then minimize the energy or follow the state in time.

[Quickstart](user_guide/quickstart.ipynb) · [Methods](user_guide/introduction.md) · [API reference](reference/gaussianx/index.md)

<figure class="doc-figure" markdown="1">

[![The mean position of a Kerr oscillator collapses and revives. A superposition of six coherent states follows the Fock-space reference while one coherent state keeps oscillating.](assets/overview/kerr_revival.svg)](assets/overview/kerr_revival.svg)

<figcaption markdown="1">

In the [Kerr notebook](user_guide/lcgs.ipynb#kerr), [`GaussianSum`](reference/gaussianx/vqs/index.md#gaussianx.vqs.GaussianSum) combines six coherent states and [`RealTime`](reference/gaussianx/driver/index.md#gaussianx.driver.RealTime) evolves them together. Their interference captures the [collapse and revival](benchmarks/lcgs/gaussian_superpositions.md#3-bosonic-multi-gaussian-ad-tdvp-cat-revivals-and-bosehubbard-tunneling) that one packet misses.

</figcaption>

</figure>

<div class="problem-grid questions" markdown="1">

- [:physics-charge-order: **Hubbard–Holstein** Which order wins?](benchmarks/electron_phonon/wang_2020_ngsed.md)
- [:physics-gauge: **Lattice gauge fields** When does a string break?](benchmarks/lgt/sala_2018_lgt.md)
- [:physics-bose-polaron: **Bose polarons** What surrounds an impurity?](benchmarks/polarons/christianen_bose_polaron.md)

</div>

[Physics in pictures](illustrations.md) pairs each sketch with a plot. Check the [benchmarks](benchmarks/index.md) for system sizes and the [notation guide](notation.md) for units.

## How much does a single determinant miss? { #navigation }

An eigenstate has zero energy variance. You can [try this on two sites](user_guide/examples.md), then put four fermions on the [eight-site ring](user_guide/quickstart.ipynb). The hopping amplitude is $t$ and nearest neighbors repel with strength $V=1.5t$.

<figure class="doc-figure" markdown="1">

[![At fixed repulsion, going from one to four determinants lowers the energy per site from −0.4107 to −0.4164 in hopping units. The energy variance per site falls from 0.0339 to 0.0080 in squared hopping units.](assets/user_guide/slater_convergence.svg)](assets/user_guide/slater_convergence.svg)

<figcaption markdown="1">

[Going from one determinant to four](user_guide/lcgs.ipynb#slater-branches) lowers the energy by 1.4%. The variance drops by more than a factor of four. [Vary the repulsion](user_guide/experiments.ipynb) to see how the single determinant responds.

</figcaption>

</figure>

What if the lattice can move too? See how an electron [displaces one oscillator](user_guide/non_gaussian.ipynb). On [a two-leg ladder](user_guide/ngsmps.ipynb), that distortion changes how easily electrons hop.

## Package architecture

<figure class="doc-figure" markdown="1">

[![Imports run from models and experiments down through solvers, operators and states to mathematical kernels. Tensor networks and external exact diagonalization are optional.](assets/architecture/layers_dag.svg)](assets/architecture/layers_dag.svg)

<figcaption markdown="1">

When you [build a model](user_guide/new_model.ipynb), the solver only needs to know how the state and Hamiltonian fit together. [Follow one optimization step](user_guide/architecture.md#variational-execution-and-automatic-differentiation-dataflow).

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
