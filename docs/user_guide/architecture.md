# Package architecture { #architecture-and-dependency-layering }

Can the same solver handle a Slater determinant and an electron dressed by phonons? Yes. `GroundState` asks the state how to take a step and the Hamiltonian how much that step changes the energy.

## Package layers { #five-layer-dependency-dag }

<figure class="doc-figure" markdown="1">

[![Five layers, from models and experiments at the top to solvers, operators, states and mathematical kernels below. The tn and ed adapters sit outside the core.](../assets/architecture/layers_dag.svg)](../assets/architecture/layers_dag.svg)

<figcaption markdown="1">

Imports between layers run downward. A solver can use an operator, and an operator can use a state. Neither needs to know which model called it.

</figcaption>

</figure>

To [add a model](new_model.ipynb), start with the terms in [`operator`](../reference/gaussianx/operator/index.md). If the physics calls for a different family of states, the change belongs in [`vqs`](../reference/gaussianx/vqs/index.md). You can keep the driver in either case.

<details id="package-responsibilities-and-boundaries" markdown="1">
<summary>Which way can an import go?</summary>

Take the `Holstein` operator. It can use a state and the mathematical kernels below it. Importing the driver that optimizes that state would reverse the dependency. For the same reason, `vqs` and `transformations` keep operators and solvers out of their top-level imports.

`driver` and `fock` work independently of each other and of `observable`. All three keep `models` out of their imports. External backends live outside the stack. Import `gaussianx.tn` or `gaussianx.ed` explicitly when you need one.

The [contract tests](https://github.com/LionSR/gaussianx/blob/main/test/variational/test_library_contracts.py) check these imports. The [API reference](../reference/gaussianx/index.md) shows where each object lives.

</details>

## One optimization step { #variational-execution-and-automatic-differentiation-dataflow }

Suppose the trial state is $U|\Phi\rangle$, where $|\Phi\rangle$ is a Gaussian reference and $U$ is a unitary transformation. To evaluate its energy, transform the Hamiltonian $H$ into the reference frame. The resulting operator $\tilde H = U^\dagger H U$ acts on the Gaussian reference, where Wick’s theorem applies.

<figure class="doc-figure" markdown="1">

[![Start with a trial state, transform the operator, evaluate the energy and its derivatives, then move to a new point on the state manifold. Repeat with the updated state.](../assets/architecture/execution_pipeline.svg)](../assets/architecture/execution_pipeline.svg)

<figcaption markdown="1">

JAX differentiates the energy with respect to the trial parameters. A retraction maps the proposed tangent step back onto the state manifold, keeping the new state within the chosen family.

</figcaption>

</figure>

The [minimizer](../reference/gaussianx/minimizers/index.md) can ask any compatible state to project a proposed direction and measure its length. Special derivative rules handle [repeated eigenvalues](../reference/gaussianx/geometry/tangent.md) and [vanishing overlaps](../reference/gaussianx/gaussian/transition.md).

For [electron–phonon models](ngsmps.ipynb), averaging over just the phonons leaves an effective electronic Hamiltonian. Either an exact solver or a matrix product state solver can take over at that point.

## A state as a JAX PyTree { #variational-state-pytrees-and-ansatz-composition }

JAX sees a nested state as a tree of arrays. In the [two-site electron–phonon example](https://github.com/LionSR/gaussianx#more-examples), `NonGaussian` pairs a product of boson and fermion states with a Lang–Firsov transformation.

<figure class="doc-figure" markdown="1">

[![The ProductGaussian branch contains Delta_R, Gamma_b and Gamma_f. The LangFirsov branch contains lam and the static flag fixed_number.](../assets/architecture/pytree_manifolds.svg)](../assets/architecture/pytree_manifolds.svg)

<figcaption markdown="1">

The four array leaves hold the boson displacement, the two covariances and the displacement coupling. The grids show their shapes. JAX treats `fixed_number` as static metadata.

</figcaption>

</figure>

## What changes between steps? { #design-invariants }

Each update returns a new PyTree. The arrays change while the structure stays fixed. JAX can compile the iteration with `jax.lax.while_loop` or `jax.lax.scan` and batch independent runs with `jax.vmap`.

A [checkpoint](experiments.ipynb) saves the array leaves. To restore it, supply a matching tree and keep the same [mode order and covariance conventions](../notation.md). A matrix can have the right shape and still describe the wrong state if you swap the modes.
