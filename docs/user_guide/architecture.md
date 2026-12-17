# Architecture and dependency layering

gaussianx organizes its packages as a five-layer directed acyclic graph (DAG) with isolated optional leaf adapters (`gaussianx.tn` and `gaussianx.ed`). Low-level mathematical engines remain reusable, testable in isolation, and decoupled from specific physics models, while AST inspection in `test/variational/test_library_contracts.py` verifies import boundaries automatically and forbids heavy top-level external dependencies across `src/gaussianx/`.

## Five-layer dependency DAG

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Five-Layer Package DAG, Optional Leaf Adapters, and AST Contract Guards</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Five-Layer Dependency DAG](../assets/architecture/layers_dag.svg)](../assets/architecture/layers_dag.svg)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Layering contract:** Higher layers may import any lower layer (`Layer 0` through `Layer 4`), while upward imports and forbidden cross-module couplings are blocked by AST checks in `test/variational/test_library_contracts.py`. Inside Layer 3, `driver`, `fock`, and `observable` stay mutually decoupled and never import `models`, `tn`, or `ed`. Optional leaf packages (`gaussianx.tn`, `gaussianx.ed`) isolate external tensor-network and sparse-ED dependencies with zero imports from core packages.

</div>
</div>

### Package responsibilities and boundaries

| Layer | Packages | Core responsibilities | AST-enforced boundary |
|---|---|---|---|
| **Layer 0: Math engines** | `dynamics`, `geometry` (`manifolds`), `group`, `lattice`, `quadrature`, `gaussian` (`canonical`, `fock_slater`, `lindblad`, `wigner`) | Pure mathematical primitives: RK4/midpoint/GL4 steppers, Riemannian `Manifold` protocol and retractions, non-Kähler $(g, \omega)$ geometry, `safe_svd`, Daleckii–Krein, Krylov/Lanczos, Chart B Schur, $\mathrm{SU}(2)/\mathrm{SU}(d)$ Lie groups, periodic/tilted lattices, quadrature grids, canonical fixed-count DP, Fock-basis Slater combinatorics, Wick contractions, `fermix`-backed $O(n^2)$-AD Pfaffians and determinants, Wigner phase-space kernels (`gaussian.wigner`), Lindblad FGS kernels (`gaussian.lindblad`), metaplectic lifts, and bi-Gaussian transitions. | Pure stdlib + JAX + NumPy + `fermix>=0.2.0`; zero imports from Layers 1–4, `tn`, or `ed`. |
| **Layer 1: States and pullbacks** | `_state`, `transformations` (`fock_unitary`), `vqs` (`CanonicalSpinSlater`, `QuartetGaussian`, `WignerGaussianSum`, `matter_backend`) | Immutable PyTree state contract and universal Riemannian manifold protocol (`retract`, `retract_step`, `riemannian_grad`, `tangent_inner`, `transport`, `project_tangent`, `perturb`; Equinox checkpointing), unitary and filter pullbacks (`WeylLangFirsov`, `ConditionalWeyl`, `CartanPhase`, `ParityDecoupling`, `GaussLawElimination1D`, `SpinControlledRotation`), and variational manifolds (`BosonGaussian`, `FermionGaussian`, `BlochBosonGaussian`, `SpinSlater`, `CanonicalSpinSlater`, `QuartetGaussian`, `GaussianSum`, `GaussianMixture`, `SymmetryProjectedState`, `WignerGaussianSum`, coherent and cluster states, `ExactKet`, `MatterBackend`). | Zero top-level imports from Layers 2–4, `tn`, or `ed`. |
| **Layer 2: Operators** | `operator.terms`, `operator.contraction`, `operator.*` (`fock_hubbard`) | Algebraic `OperatorWord`/`OperatorSum` IR, pullback composition, partial contractions, exact zero-Fock-basis `energy_variance`, off-diagonal `matrix_element`, and analytic Hamiltonians (`Hubbard`, `fock_hubbard`, `BoseHubbard`, `Spin`, `Schwinger`, `DensityPhonon`, `InFrame`). | Pure Hamiltonian & contraction semantics with no optimizer, integrator, or timestep state. |
| **Layer 3: Solvers, drivers, exact Fock, and observables** | `minimizers/` (`lbfgs`, `riemannian`, `lcgs`), `solvers`, `driver/`, `fock/`, `observable/`, `plotting` | Unified `minimize()` over `ManifoldProblem` / `AbstractMinimizer` -> `SolveResult` (`LBFGS`, `RiemannianBB`, `RiemannianArmijo`, `RiemannianCG`, `VarPro`, `GreedyFED`, `BoutinBauer`, `fermion_cayley_bb`, `grassmann_rcg`), line-searched Newton (`optimistix`/`lineax`), `RealTime` (autonomous $H$ and time-dependent $H(t)$), `ImaginaryTime`, `GroundState`, `FreeEnergy`, pure-JAX exact Fock engine (`FermionFock`, `BosonFock`, `SpinFock`, `ProductSpace`, `compile`, `lift`, `solve`), linear response, tangent spectra, Woodbury response, and Rényi-2 entanglement. | `driver`, `fock`, and `observable` stay mutually decoupled and never import `models`, `tn`, or `ed`. |
| **Layer 4: Models and workflows** | `models.*` (`holstein`, `ngsed`, `wigner_vmg`, `tv_beyond_mf`, `hubbard_fed`, `kraus_hubbard`, `ising`, `bose_hubbard`, `qsk`, `lgt`, `kondo_parity`, `anderson_holstein`, `bose_polaron`, `fermi_polaron`, `boson_kondo`, `polaron`, `impurity`, `ions`, `helium`), `experiment/` | Specialized physics reductions, phase charts, and moving-frame solvers, plus SHA-256 content-addressed sweeps (`Config`, `Choice`, `Resources`, `Run`, `cache_or_run`, Equinox checkpoints, lazy `tyro` CLIs). | Full-stack consumers of Layers 0–3; no core package imports `gaussianx.tn` or `gaussianx.ed`. |
| **Optional leaf adapters** | `tn/` (`[tn]`), `ed/` (`[ed]`, `[quspin]`) | Explicit-import-only `MatterBackend` adapters: `QuimbMPSBackend` (DMRG2 and 2-site TDVP), `NetKetEDBackend`, and `QuSpinEDBackend` for [Non-Gaussian MPS (`[tn]`)](ngsmps.ipynb). | Isolated leaves: never imported by core `gaussianx`; `tn` and `ed` never import `driver`, `models`, `observable`, or each other. |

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

All variational manifolds—from single-sector Gaussian covariances to multi-reference linear superpositions, Wigner phase-space mixtures, quartet states, and hybrid correlated-matter states—share the single frozen PyTree interface defined in `gaussianx._state`.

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

**Uniform state contract:** Every state separates differentiable `jax.Array` leaves from static configuration metadata (`field(metadata={"static": True})`), updates fields by name via `copy.replace(state, **params)` without mutating inputs, and serializes directly with `equinox.tree_serialise_leaves`. See [Gaussian Superpositions (LCGS)](lcgs.ipynb), [Non-Gaussian MPS (`[tn]`)](ngsmps.ipynb), and [Writing a New Model](new_model.ipynb) for usage patterns across each family.

</div>
</div>

## Design invariants

1. **Pure JAX PyTrees:** Variational states, Hamiltonians, and transformations are frozen `@jax.tree_util.register_dataclass` dataclasses. Dynamic numerical parameters are JAX array leaves, while discrete configuration (`N`, `sector`, `kind`, `cov_kind`, `even_parity`) carries `metadata={"static": True}` and integrates directly with [Reproducible Experiments](experiments.ipynb).
2. **Universal manifold protocol:** Every `VariationalState` exposes `retract`, `retract_step`, `riemannian_grad`, `tangent_inner`, `transport`, `project_tangent`, and `perturb` (defaulting to Euclidean Frobenius geometry unless overridden by curved manifolds such as `FermionGaussian`, `BosonGaussian`, `SpinSlater`, `CanonicalSpinSlater`, or `SpinCoherent`). Any `VariationalState` passes directly into `minimizers.minimize(...)`, `driver.GroundState(..., solver=...)`, and `driver.FreeEnergy(..., solver=...)`.
3. **Smooth automatic differentiation at degeneracies and zeros:** Core kernels avoid $1/(s_i - s_j)$ and $\sqrt{0}$ gradient singularities using `geometry.tangent.safe_svd`, Daleckii–Krein `symmetric_function`, Golub–Pereyra masked solves, `fermix`-accelerated Pfaffians and determinants with singular-congruence `custom_jvp`, division-free bi-Gaussian cofactors (`gaussian.transition`), Wigner generating-function contractions (`gaussian.wigner`), and polynomial `z.real**2 + z.imag**2`.
4. **Compiled `lax` solver loops:** Core optimizers and integrators (`minimizers.LBFGS`, `minimizers.RiemannianBB`, `minimizers.RiemannianArmijo`, `minimizers.RiemannianCG`, `minimizers.fermion_cayley_bb`, `minimizers.grassmann_rcg`, `models.qsk.optimize_chart_b`, `driver._loops`) run inside `jax.lax.while_loop` or `jax.lax.scan` with zero Python host synchronizations, enabling direct `jax.jit` and `jax.vmap` composition across parameter grids and disorder realizations.
5. **Fixed physical conventions:** [Notation](../notation.md) fixes $\hbar = k_B = 1$, mode ordering ($R = (x, p)^T$, $C = (c, c^\dagger)^T$, spin order $(\downarrow, \uparrow)$), covariance signs, pure-state manifold invariants ($\Gamma_b \sigma \Gamma_b = \sigma$, $\Gamma_f^2 = \Gamma_f$), and entropy units (nats by default; optional `units="bits"`).
