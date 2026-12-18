# Package architecture { #architecture-and-dependency-layering }

A model specifies the physics. A state represents a family of trial solutions. A driver searches that family or evolves a state in time. For example, the same `GroundState` driver can optimize a Slater determinant or a Gaussian state dressed by phonons.

## Package layers { #five-layer-dependency-dag }

<figure class="doc-figure" markdown="1">

[![Five layers, from models and experiments at the top to solvers, operators, states and mathematical kernels below. The tn and ed adapters sit outside the core.](../assets/architecture/layers_dag.svg)](../assets/architecture/layers_dag.svg)

<figcaption markdown="1">

Imports between layers run downward. A solver can use an operator, and an operator can use a state. Neither needs to know which model called it.

</figcaption>

</figure>

If you are [adding a model](new_model.ipynb), start with the terms in [`operator`](../reference/gaussianx/operator/index.md). A new family of trial states belongs in [`vqs`](../reference/gaussianx/vqs/index.md). For a sweep over couplings, [`experiment`](experiments.ipynb) handles checkpoints and run IDs.

<details id="package-responsibilities-and-boundaries" markdown="1">
<summary>Import rules for contributors</summary>

- The mathematical kernels depend only on each other, the standard library, JAX, NumPy and `fermix`.
- `vqs` and `transformations` keep operators and solvers out of their top-level imports.
- `operator` includes `Holstein`, `SpinBoson` and `Polaron`. It uses layers 0–2 only and never imports `driver`, `fock`, `observable`, `models`, `tn` or `ed`.
- `driver` and `fock` are independent of each other and of `observable`. All three are independent of `models`.
- Import `gaussianx.tn` or `gaussianx.ed` explicitly to use an external backend. The core never imports these adapters.

The [contract tests](https://github.com/LionSR/gaussianx/blob/main/test/variational/test_library_contracts.py) inspect Python imports. See the [API reference](../reference/gaussianx/index.md) for individual modules.

</details>

## One optimization step { #variational-execution-and-automatic-differentiation-dataflow }

Suppose the trial state is $U|\Phi\rangle$, where $|\Phi\rangle$ is a Gaussian reference and $U$ is a unitary transformation. To evaluate its energy, transform the Hamiltonian $H$ into the reference frame. The resulting operator $\tilde H = U^\dagger H U$ acts on the Gaussian reference, where Wick’s theorem applies.

<figure class="doc-figure" markdown="1">

[![Start with a trial state, transform the operator, evaluate the energy and its derivatives, then move to a new point on the state manifold. Repeat with the updated state.](../assets/architecture/execution_pipeline.svg)](../assets/architecture/execution_pipeline.svg)

<figcaption markdown="1">

JAX differentiates the energy with respect to the trial parameters. A retraction maps the proposed tangent step back onto the state manifold, keeping the new state within the chosen family.

</figcaption>

</figure>

For [electron–phonon models](ngsmps.ipynb), averaging over just the phonons leaves an effective electronic Hamiltonian. Either an exact solver or a matrix product state solver can take over at that point.

## A state as a JAX PyTree { #variational-state-pytrees-and-ansatz-composition }

JAX sees a nested state as a tree of arrays. In the [two-site electron–phonon example](https://github.com/LionSR/gaussianx#more-examples), `NonGaussian` pairs a product of boson and fermion states with a Lang–Firsov transformation.

<figure class="doc-figure" markdown="1">

[![The ProductGaussian branch contains Delta_R, Gamma_b and Gamma_f. The LangFirsov branch contains lam and the static flag fixed_number.](../assets/architecture/pytree_manifolds.svg)](../assets/architecture/pytree_manifolds.svg)

<figcaption markdown="1">

The four array leaves hold the boson displacement, the two covariances and the displacement coupling. The grids show their shapes. JAX treats `fixed_number` as static metadata.

</figcaption>

</figure>

## Design invariants

- **Immutable parameters.** A state update returns a new PyTree. [Checkpoints](experiments.ipynb) store the array leaves so a run can resume with the same structure.
- **Manifold operations.** The state defines how to project a proposed direction, measure its length and retract a step. The [minimizers](../reference/gaussianx/minimizers/index.md) use those operations across different state families.
- **Differentiable kernels.** Spectral functions and overlap routines use special derivative rules at repeated eigenvalues and vanishing overlaps. See [`geometry.tangent`](../reference/gaussianx/geometry/tangent.md) and [`gaussian.transition`](../reference/gaussianx/gaussian/transition.md).
- **Compiled iterations.** Core optimization and integration loops use `jax.lax.while_loop` or `jax.lax.scan`, so they can run inside `jax.jit` and `jax.vmap`.
- **Shared conventions.** The [notation guide](../notation.md) fixes the mode order, covariance signs, purity conditions and entropy units.
