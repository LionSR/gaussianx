# Architecture and dependency layering

gaussianx organizes its packages into a five-layer directed acyclic graph so mathematical kernels remain reusable, testable in isolation, and decoupled from specific physics models. AST inspection in `test/variational/test_library_contracts.py` verifies every import boundary automatically.

<div class="doc-figure" markdown="1">
<div class="doc-figure-canvas" markdown="1">

![gaussianx five-layer dependency architecture](../assets/overview/architecture_dag.svg)

</div>
<div class="doc-figure-caption" markdown="1">

Strict downward dependency graph across Layers 0–4 and optional leaf adapters. All variational states, transformations, and operators are immutable JAX PyTrees; optional leaf packages (`gaussianx.tn`, `gaussianx.ed`) isolate external tensor-network and sparse-ED dependencies with zero imports from core packages.

</div>
</div>

## Layer reference

| Layer | Packages | Role and import boundary |
|---|---|---|
| **Layer 0: Math engines** | `dynamics`, `geometry` (`manifolds`), `group`, `lattice`, `quadrature`, `gaussian` (`canonical`, `fock_slater`) | Pure mathematical primitives: RK4/midpoint/GL4 steppers, Riemannian `Manifold` protocol and retractions, non-Kähler $(g, \omega)$ geometry, `safe_svd`, Daleckii–Krein, Krylov/Lanczos, Chart B Schur, $\mathrm{SU}(2)/\mathrm{SU}(d)$ Lie groups, periodic/tilted lattices, quadrature grids, canonical fixed-count DP, Fock-basis Slater combinatorics, Wick contractions, `fermix`-backed $O(n^2)$-AD Pfaffians and determinants, metaplectic lifts, and bi-Gaussian transitions. Depends only on stdlib, JAX, NumPy, and `fermix>=0.2.0`; zero imports from Layers 1–4, `tn`, or `ed`. |
| **Layer 1: States and pullbacks** | `_state`, `transformations` (`fock_unitary`), `vqs` (`CanonicalSpinSlater`, `matter_backend`) | Immutable PyTree state contract and universal Riemannian manifold protocol (`retract`, `retract_step`, `riemannian_grad`, `tangent_inner`, `transport`, `project_tangent`, `perturb`; Equinox checkpointing), unitary and filter pullbacks (`WeylLangFirsov`, `ConditionalWeyl`, `CartanPhase`, `ParityDecoupling`, `GaussLawElimination1D`, `SpinControlledRotation`), and variational manifolds (`BosonGaussian`, `FermionGaussian`, `BlochBosonGaussian`, `SpinSlater`, `CanonicalSpinSlater`, `GaussianSum`, `GaussianMixture`, `SymmetryProjectedState`, coherent and cluster states, `ExactKet`, `MatterBackend`). Zero top-level imports from Layers 2–4, `tn`, or `ed`. |
| **Layer 2: Operators** | `operator.terms`, `operator.contraction`, `operator.*` (`fock_hubbard`) | Algebraic `OperatorWord`/`OperatorSum` IR, pullback composition, partial contractions, exact zero-Fock-basis `energy_variance`, off-diagonal `matrix_element`, and analytic Hamiltonians (`Hubbard`, `fock_hubbard`, `BoseHubbard`, `Spin`, `Schwinger`, `DensityPhonon`, `InFrame`). |
| **Layer 3: Solvers, drivers, exact Fock, and observables** | `minimizers/` (`lbfgs`, `riemannian`, `lcgs`), `solvers`, `driver/`, `fock/`, `observable/`, `plotting` | Unified `minimize()` over `ManifoldProblem` / `AbstractMinimizer` -> `SolveResult` (`LBFGS`, `RiemannianBB`, `RiemannianArmijo`, `RiemannianCG`, `VarPro`, `GreedyFED`, `BoutinBauer`, `fermion_cayley_bb`, `grassmann_rcg`), line-searched Newton (`optimistix`/`lineax`), `RealTime` (autonomous $H$ and time-dependent $H(t)$), `ImaginaryTime`, `GroundState`, `FreeEnergy`, pure-JAX exact Fock engine (`FermionFock`, `BosonFock`, `SpinFock`, `ProductSpace`, `compile`, `lift`, `solve`), linear response, tangent spectra, Woodbury response, and Rényi-2 entanglement. `driver`, `fock`, and `observable` stay mutually decoupled and never import `models`, `tn`, or `ed`. |
| **Layer 4: Models and workflows** | `models.*` (including `ising.py`), `experiment/` | Specialized physics reductions (Holstein, Bose–Hubbard, open transverse-field Ising, QSK, 1+1D LGT, parity Kondo/SC/Anderson, Anderson–Holstein, polarons, bosonic Kondo, NGSED, ions, helium) and SHA-256 content-addressed sweeps (`Config`, `Choice`, `Resources`, `Run`, `cache_or_run`, lazy `tyro` CLI). |
| **Optional leaf adapters** | `tn/` (`[tn]`), `ed/` (`[ed]`, `[quspin]`) | Explicit-import-only `MatterBackend` adapters with deferred call-site imports: thin `quimb` tensor-network bridge (`sites`, multi-statistics `OperatorSum` $\to$ `quimb` MPO compiler `mpo_builder`, canonical sweeps `observables`, real/imaginary-time 2-site `tdvp`, `QuimbMPSBackend` & `solve_dmrg2` delegating MPS/MPO/DMRG2 directly to `quimb.tensor`, Fishman–White Givens bridge `gaussian_init`, and generalized nonlocal `ngsmps`), `NetKetEDBackend`, and `QuSpinEDBackend`. Never imported by core `gaussianx` packages; `tn` and `ed` never import `driver`, `models`, `observable`, or each other. |

## Design invariants

1. **Pure JAX PyTrees:** Variational states, Hamiltonians, and transformations are frozen `@jax.tree_util.register_dataclass` dataclasses. Dynamic numerical parameters are JAX array leaves, while discrete configuration (`N`, `sector`, `kind`) carries `metadata={"static": True}`.
2. **Universal manifold protocol:** Every `VariationalState` exposes `retract`, `retract_step`, `riemannian_grad`, `tangent_inner`, `transport`, `project_tangent`, and `perturb` (defaulting to Euclidean Frobenius geometry unless overridden by curved manifolds such as `FermionGaussian`, `BosonGaussian`, `SpinSlater`, `CanonicalSpinSlater`, or `SpinCoherent`). Any `VariationalState` passes directly into `minimizers.minimize(...)`, `driver.GroundState(..., solver=...)`, and `driver.FreeEnergy(..., solver=...)`.
3. **Smooth automatic differentiation at degeneracies and zeros:** Core kernels avoid $1/(s_i - s_j)$ and $\sqrt{0}$ gradient singularities using `geometry.tangent.safe_svd`, Daleckii–Krein `symmetric_function`, Golub–Pereyra masked solves, `fermix`-accelerated Pfaffians and determinants with singular-congruence `custom_jvp`, and polynomial `z.real**2 + z.imag**2`.
4. **Compiled `lax` solver loops:** Core optimizers and integrators (`minimizers.LBFGS`, `minimizers.RiemannianBB`, `minimizers.RiemannianArmijo`, `minimizers.RiemannianCG`, `minimizers.fermion_cayley_bb`, `minimizers.grassmann_rcg`, `models.qsk.optimize_chart_b`, `driver._loops`) run inside `jax.lax.while_loop` or `jax.lax.scan` with zero Python host synchronizations, enabling direct `jax.jit` and `jax.vmap` composition across parameter grids and disorder realizations.
5. **Fixed physical conventions:** [Notation](../notation.md) fixes mode ordering ($R = (x, p)^T$, $C = (c, c^\dagger)^T$, spin order $(\downarrow, \uparrow)$), covariance signs, and entropy units (nats by default, with optional `units="bits"`).
