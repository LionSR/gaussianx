# Package architecture { #architecture-and-dependency-layering }

To [add a model](new_model.ipynb), change the terms in [`operator`](../reference/gaussianx/operator/index.md) or the trial state in [`vqs`](../reference/gaussianx/vqs/index.md). [`minimizers.minimize`](../reference/gaussianx/minimizers/index.md#gaussianx.minimizers.minimize) handles both Slater determinants and phonon-dressed electrons.

## Package layers { #five-layer-dependency-dag }

<figure class="doc-figure" markdown="1">

[![Five layers, from models and experiments at the top to solvers, operators, states and mathematical kernels below. The tn and ed adapters sit outside the core.](../assets/architecture/layers_dag.svg)](../assets/architecture/layers_dag.svg)

<figcaption markdown="1">

Internal imports point downward only; optional tensor-network and exact-diagonalization adapters require explicit imports of `gaussianx.tn` or `gaussianx.ed`.

</figcaption>

</figure>

<details id="package-responsibilities-and-boundaries" markdown="1">
<summary>Import rules</summary>

`operator.Holstein` may import the state it acts on, whereas importing the driver that optimizes that state would invert the layer hierarchy.

`driver` and `fock` do not import each other or `observable`, and none of the three imports `models`.

[API reference](https://sirui-lu.com/gaussianx/reference/gaussianx/) · [Import checks](https://github.com/LionSR/gaussianx/blob/main/test/variational/test_library_contracts.py)

</details>

## One optimization step { #variational-execution-and-automatic-differentiation-dataflow }

For a Gaussian state $|\Phi\rangle$ dressed by a unitary $U$, evaluate $\tilde H = U^\dagger H U$ in $|\Phi\rangle$ using Wick’s theorem.

<figure class="doc-figure" markdown="1">

[![Start with a trial state, transform the operator, evaluate the energy and its derivatives, then move to a new point on the state manifold. Repeat with the updated state.](../assets/architecture/execution_pipeline.svg)](../assets/architecture/execution_pipeline.svg)

<figcaption markdown="1">

The [minimizer](../reference/gaussianx/minimizers/index.md) computes gradients with JAX and applies a manifold retraction to map each tangent step back onto the state manifold.

</figcaption>

</figure>

Averaging over the [phonons](ngsmps.ipynb) leaves an electronic Hamiltonian for exact diagonalization or a matrix product state solver.

<details markdown="1">
<summary>Derivatives and constraints</summary>

Each state defines its tangent projection and inner product. Special derivative rules handle [repeated eigenvalues](../reference/gaussianx/geometry/tangent.md) and [vanishing overlaps](../reference/gaussianx/gaussian/transition.md).

</details>

## A state as a JAX PyTree { #variational-state-pytrees-and-ansatz-composition }

In the [two-site example](https://github.com/LionSR/gaussianx#more-examples), `NonGaussian` pairs a product state with a Lang–Firsov transformation.

<figure class="doc-figure" markdown="1">

[![The ProductGaussian branch contains Delta_R, Gamma_b and Gamma_f. The LangFirsov branch contains lam and the static flag fixed_number.](../assets/architecture/pytree_manifolds.svg)](../assets/architecture/pytree_manifolds.svg)

<figcaption markdown="1">

The displacement, both covariance matrices, and the coupling array are JAX array leaves, while `fixed_number` is static metadata.

</figcaption>

</figure>

## Compiled loops and checkpoints { #design-invariants }

Each optimization or evolution step returns updated arrays with the same PyTree structure, allowing loops to be compiled with `jax.lax.scan` or `jax.lax.while_loop` and batched with `jax.vmap`.

Restore [checkpoints](experiments.ipynb) using the same PyTree structure, [mode ordering, and covariance conventions](../notation.md), since permuting modes changes the physical state without changing array shapes.
