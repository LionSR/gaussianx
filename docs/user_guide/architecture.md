# Package architecture

To add a model, define an operator in `gaussianx.operator` or a trial state in `gaussianx.vqs` (see [Writing a new model](new_model.ipynb)). `minimizers.minimize` handles both Slater determinants and phonon-dressed electrons.

## Package layers

<figure class="doc-figure">

[![Five layers, from models and experiments at the top to solvers, operators, states and mathematical kernels below. The tn and ed adapters sit outside the core.](../assets/architecture/layers_dag.svg)](../assets/architecture/layers_dag.svg)

<figcaption>

Internal imports point downward only; optional tensor-network and exact-diagonalization adapters require explicit imports of `gaussianx.tn` or `gaussianx.ed`.

</figcaption>

</figure>

<details id="package-responsibilities-and-boundaries">
<summary>Import rules</summary>

`operator.Holstein` may import the state it acts on, whereas importing the driver that optimizes that state would invert the layer hierarchy.

`driver` and `fock` do not import each other or `observable`, and none of the three imports `models`. These boundaries are enforced by [`test_library_contracts.py`](https://github.com/LionSR/gaussianx/blob/main/test/variational/test_library_contracts.py).

</details>

## One optimization step

For a Gaussian state $|\Phi\rangle$ dressed by a unitary $U$, evaluate $\tilde H = U^\dagger H U$ in $|\Phi\rangle$ using Wick’s theorem.

<figure class="doc-figure">

[![Start with a trial state, transform the operator, evaluate the energy and its derivatives, then move to a new point on the state manifold. Repeat with the updated state.](../assets/architecture/execution_pipeline.svg)](../assets/architecture/execution_pipeline.svg)

<figcaption>

The minimizer computes gradients with JAX and applies a manifold retraction to map each tangent step back onto the state manifold.

</figcaption>

</figure>

Averaging over the phonons leaves an electronic Hamiltonian for exact diagonalization or a matrix product state solver.

<details>
<summary>Derivatives and constraints</summary>

Each state defines its tangent projection and inner product. Custom derivative rules in `geometry.tangent` and `gaussian.transition` handle repeated eigenvalues and vanishing overlaps.

</details>

## A state as a JAX PyTree

In the two-site Holstein example, `NonGaussian` pairs a product state with a Lang–Firsov transformation.

<figure class="doc-figure">

[![The ProductGaussian branch contains Delta_R, Gamma_b and Gamma_f. The LangFirsov branch contains lam and the static flag fixed_number.](../assets/architecture/pytree_manifolds.svg)](../assets/architecture/pytree_manifolds.svg)

<figcaption>

The displacement, both covariance matrices, and the coupling array are JAX array leaves, while `fixed_number` is static metadata.

</figcaption>

</figure>

## Compiled loops and checkpoints

Each optimization or evolution step returns updated arrays with the same PyTree structure, allowing loops to be compiled with `jax.lax.scan` or `jax.lax.while_loop` and batched with `jax.vmap`.

Restore checkpoints using the same PyTree structure, mode ordering, and covariance conventions (see [Notation and units](../notation.md)), since permuting modes changes the physical state without changing array shapes.

## Precision and GPUs

JAX computes in single precision unless 64-bit types are enabled. The examples and benchmarks use double precision, inside `with jax.enable_x64():`.

On NVIDIA GPUs of the Ampere generation and later, JAX also multiplies single-precision matrices with a relative error of about $3\times10^{-4}$. Set the environment variable `JAX_DEFAULT_MATMUL_PRECISION=highest` to reduce it to about $10^{-7}$. Double precision is not affected.

The first call of a function compiles it, which can take more than a minute for a large determinant on these GPUs. A program that uses double precision throughout should set `JAX_ENABLE_X64=1`, which shortens this time: `with jax.enable_x64():` does not reach the threads that compile the kernels for determinants. Set `JAX_COMPILATION_CACHE_DIR` to a directory to reuse compiled programs in later runs.

## Sampled states

A state that has no closed-form energy is described by one function, its kernel $K(x,y)$ in a register $x$ that is sampled. A second register may be Gaussian for every $x$ and is then traced exactly. The register $x$ can hold fermion occupations, spins, gauge angles or phonon coordinates.

The choice of register is part of the ansatz. An electron-phonon state can sample the occupations $n$ and trace displaced phonons, or sample the phonon coordinates $x$ and trace electrons whose orbitals depend on $x$. The first is suited to fast phonons, the second to slow ones. `FermiGibbs` and `BoseGibbs` serve in either role, and `Product` samples both registers together.

| Quantity | Obtained from the kernel |
|---|---|
| Distribution of the samples | $K(x,x)$ |
| Jump between configurations | $K(y,x)/K(x,x)$ |
| Electric or kinetic energy | second derivative in the first argument at $y=x$ |
| Force | derivative of the local value and of $\ln K(x,x)$ |
| Metric of a flow | mixed derivative with separate parameters on the two sides |
| Entropy and free-energy flow | the Gaussian reference, if the dressing is unitary |
| Rényi entropies | products of kernels between replicas, if no register was traced out |

An operator is a sum of terms $A_\alpha\otimes L_{\alpha1}\cdots L_{\alpha k}$. The factor $A_\alpha$ acts on the sampled register and selects the configuration $y$. The linear forms $L$ act on the Gaussian register, and their matrix element between the states at $x$ and $y$ follows from the generalized Wick theorem. For fermions the overlap and the product are Pfaffians of one bordered matrix, so nothing is divided by the overlap and orthogonal states need no special case.

The parts live in separate layers:

- `gaussianx.gaussian.generalized_wick` evaluates ordered products between two Gaussian states: determinants, thermal and paired fermions, displaced bosons.
- `gaussianx.vqs.conditional` defines controls, Gaussian targets and `Conditional`, which joins them through any map such as a neural network.
- `gaussianx.operator.local` defines operators by their local values. `Dressed` combines an action on the sampled register with a product on the Gaussian one.
- `gaussianx.operator.local.objective` averages local values over given configurations. Its derivative is the variational force.

`gaussianx` draws independent samples where the state allows it: `gaussianx.vqs.occupations.sample` for determinants, and the method `sample` of thermal registers and normalizing flows. It contains no Markov chains. The package [mcgaussianx](https://github.com/LionSR/mcgaussianx) adds them for any state with a `log_probability`, together with neural wavefunctions and the connection to NetKet.

To add an ansatz, provide `log_kernel(x, y)`, `log_probability(x)` and `entropy()`. If a register is traced out, also provide `moments(x, y)` for `Diagonal`, and `transition(x, y)` and `control.log_kernel(x, y)` for `Dressed`. The operators, samplers and forces then apply unchanged. Compare it with a sum over all configurations of a small system, and reproduce a paper that uses it before extending it.
