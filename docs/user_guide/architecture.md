# Architecture and dependency layering

gaussianx organizes its packages as a five-layer directed acyclic graph (DAG) with an isolated optional tensor-network leaf (`gaussianx.tn`). Low-level mathematical engines remain reusable, testable in isolation, and decoupled from specific physics models, while AST inspection in `test/variational/test_library_contracts.py` enforces import boundaries and forbids heavy top-level external dependencies (`scipy`, `diffrax`, `quimb`, `netket`, `pfapack`, `cotengra`, `feedforwardtns`) across `src/gaussianx/`.

## Five-layer dependency DAG

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Five-Layer Package DAG, Optional [tn] Leaf, and AST Contract Guards</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Five-Layer Dependency DAG](../assets/architecture/layers_dag.svg)](../assets/architecture/layers_dag.svg)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Layering contract:** Higher layers may import any lower layer (`Layer 0` through `Layer 4`), while upward imports and forbidden cross-module couplings are blocked by AST checks in `test/variational/test_library_contracts.py`. Inside Layer 3, `driver` is strictly isolated from `observable` and `models`. The optional `gaussianx.tn` package (`uv pip install -e '.[tn]'`) is a leaf adapter that imports only Layer 0 (`geometry.krylov`) and Layer 1 (`vqs.matter_backend`), loads `quimb` lazily at call sites, and plugs into `models.ngsed` at runtime through the `MatterBackend` protocol.

</div>
</div>

### Package responsibilities and boundaries

| Layer | Packages | Core responsibilities | AST-enforced boundary |
|---|---|---|---|
| **Layer 0** | `gaussian`, `geometry`, `dynamics`, `group`, `lattice`, `quadrature` | Boson/fermion covariances, Wick moments, $O(n^2)$-AD Pfaffians, bi-Gaussian `transition`, Wigner phase-space kernels (`gaussian.wigner`), metaplectic/twist kernels; non-Kähler $(g,\omega)$ tangent geometry, `safe_svd`, Daleckii–Krein, `projection`, Ehresmann `horizontal` lifts, Berry phase, Krylov/Lanczos, Chart B `spin_cartan`; RK4/midpoint/GL4 steppers; $\mathrm{SU}(2)/\mathrm{SU}(d)$ primitives; lattices & Peierls phases; quadrature grids. | Pure stdlib + JAX + NumPy only; zero imports from `vqs`, `operator`, `driver`, `observable`, `models`, or `tn`. |
| **Layer 1** | `_state`, `transformations`, `vqs` | Immutable `VariationalState` PyTree contract (`_state`); symbolic non-Gaussian unitaries and filters (`WeylLangFirsov`, `ConditionalWeyl`, `CartanPhase`, `ParityFilter`, parity decoupling, `GaussLawElimination1D`, `ComposedTransformation`); single-sector Gaussian/coherent states, `ProductState`/`NonGaussian`, multi-reference `GaussianSum`/`GaussianMixture`/`SymmetryProjectedState`, open-system `WignerGaussianSum`, `ExactKet`, and the `MatterBackend` protocol. | Zero top-level imports from `operator`, `driver`, `observable`, `models`, or `tn`. |
| **Layer 2** | `operator` | Ordered-operator algebraic IR (`operator.terms`: `OperatorWord`, `OperatorSum`), pullback composition, partial contraction, bi-Gaussian matrix elements and zero-Fock-basis `energy_variance` (`operator.contraction`), plus analytic sector Hamiltonians (`Harmonic`, `QuadraticFermion`, `Hubbard`, `BoseHubbard`, `SpinHamiltonian`, `Schwinger1D`, `SU2Gauge1D`, `coupled`). | Provides pure Hamiltonian & contraction semantics with no optimizer, integrator, or timestep state. |
| **Layer 3** | `solvers`, `minimizers`, `driver`, `observable`, `plotting` | Scalar roots and compiled `lax.while_loop` minimizers (`lbfgs`, `fermion_cayley_bb`, `grassmann_rcg`, `minimize_gaussian_sum`); compiled evolution and relaxation drivers (`RealTime`, `ImaginaryTime`, `GroundState`, `FreeEnergy`, `evolve`, `relax_stationary`); stationary/dynamical response (`implicit_jvp`, `branch_derivative`, `flow_susceptibility`), `tangent.linearize`, $O(N)$ Woodbury `low_rank`, causal `spectra`, `coexistence`, exact and SWAP Rényi-2 `entanglement`; lazy Matplotlib figure style (`plotting`). | `driver` never imports `observable`, `models`, or `tn`; `observable` never imports `models` or `tn`. |
| **Layer 4** | `models.*`, `experiment` | Domain-specific reductions, phase charts, and moving-frame solvers (`holstein`, `ngsed`, `wigner_vmg`, `tv_beyond_mf`, `hubbard_fed`, `bose_hubbard`, `qsk`, `lgt`, `kondo_parity`, `anderson_holstein`, `bose_polaron`, `fermi_polaron`, `boson_kondo`, `polaron`, `impurity`, `ions`, `helium`); typed `msgspec` configs (`Config`, `Choice`, `Resources`), SHA-256 `Run` store, `cache_or_run`, Equinox checkpoints, and lazy `tyro` CLIs (`experiment`). | Full-stack consumers of Layers 0–3; no core package imports `gaussianx.tn`. |
| **Optional `[tn]`** | `tn` | `QuimbMPSBackend` (`DMRG2`), SVD-compressed MPO builder (`mpo_builder`), symmetric two-site TDVP (`tdvp`), and canonical $O(N^2 \chi^3 d)$ Jordan–Wigner sweeps (`observables`) for [Non-Gaussian MPS (`[tn]`)](ngsmps.md). | Isolated leaf: never imports `driver`, `models`, or `observable`; never imported by core `gaussianx`. |

## Variational execution and automatic differentiation dataflow

A typical simulation composes immutable PyTree states, symbolic frame pullbacks, analytic contractions, and compiled variational loops without constructing a many-body transformation matrix or synchronizing back to Python inside inner iterations.

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Variational Execution, Symbolic Pullback, and Smooth-AD Dataflow</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Variational Execution Pipeline](../assets/architecture/execution_pipeline.svg)](../assets/architecture/execution_pipeline.svg)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Compiled execution envelope:** Stages 1–4 execute inside pure JAX (`jax.jit`, `jax.vmap`, and `jax.grad`/`jax.jvp`) with zero host synchronization. Non-Gaussian frames transform operators symbolically ($\tilde{H} = U^\dagger H U$) and supply moving-frame horizontal lifts ($O = U^{-1}\partial U$) when time-dependent. Layer-0 smooth-AD kernels keep reverse- and forward-mode derivatives finite across singular values and overlaps, while drivers and Riemannian minimizers retract states onto their exact physical manifold at every step. For coupled electron–phonon systems, partial phonon contraction produces an `EffectiveHubbardHamiltonian` consumed identically by `ExactMatterBackend` (in-JAX) or `QuimbMPSBackend` (`[tn]`).

</div>
</div>

## Variational state PyTrees and ansatz composition

All variational manifolds—from single-sector Gaussian covariances to multi-reference linear superpositions, Wigner phase-space mixtures, and hybrid correlated-matter states—share the single frozen PyTree interface defined in `gaussianx._state`.

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — VariationalState PyTree Contract and Ansatz Composition Hierarchy</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Variational State PyTree Hierarchy](../assets/architecture/pytree_manifolds.svg)](../assets/architecture/pytree_manifolds.svg)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Uniform state contract:** Every state separates differentiable `jax.Array` leaves from static configuration metadata (`field(metadata={"static": True})`), updates fields by name via `copy.replace(state, **params)` without mutating inputs, and serializes directly with `equinox.tree_serialise_leaves`. See [Gaussian Superpositions (LCGS)](lcgs.md), [Non-Gaussian MPS (`[tn]`)](ngsmps.md), and [Writing a New Model](new_model.md) for usage patterns across each family.

</div>
</div>

## Design invariants

1. **Pure JAX PyTrees:** Variational states, Hamiltonians, and transformations are frozen `@jax.tree_util.register_dataclass` objects. Dynamic numerical parameters are JAX array leaves; discrete metadata (`N`, `sector`, `kind`, `cov_kind`, `even_parity`) is marked static. Any state checkpoints directly via `equinox.tree_serialise_leaves` and integrates with [Reproducible Experiments](experiments.md).
2. **Smooth automatic differentiation at degeneracies and zeros:** Core kernels avoid $1/(s_i - s_j)$ and $\sqrt{0}$ gradient singularities through `geometry.tangent.safe_svd`, Daleckii–Krein `symmetric_function`, Golub–Pereyra masked solves, $O(n^2)$-memory singular-congruence Pfaffian `custom_jvp` (`gaussian.pfaffian`), division-free bi-Gaussian cofactors (`gaussian.transition`), Wigner generating-function contractions (`gaussian.wigner`), and polynomial `z.real**2 + z.imag**2`.
3. **Pure `lax.while_loop` / `lax.scan` core solvers:** `minimizers.lbfgs`, `minimizers.fermion_cayley_bb`, `minimizers.grassmann_rcg`, `minimizers.minimize_gaussian_sum`, `models.qsk.optimize_chart_b`, and `driver._loops` avoid Python-loop host synchronizations so callers can compose `jax.jit` (with opt-in `donate=True`) and `jax.vmap` across parameter grids, couplings, and disorder realizations.
4. **Fixed physical conventions:** [Notation](../notation.md) fixes $\hbar = k_B = 1$, mode ordering ($R = (x, p)^T$, $C = (c, c^\dagger)^T$, spin order $(\downarrow, \uparrow)$), covariance signs, pure-state manifold invariants ($\Gamma_b \sigma \Gamma_b = \sigma$, $\Gamma_f^2 = \Gamma_f$), and entropy units (nats by default; optional `units="bits"`).
