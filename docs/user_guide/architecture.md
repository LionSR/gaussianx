# Architecture and dependency layering

gaussianx arranges its packages in five layers, plus two optional leaf adapters (`gaussianx.tn` and `gaussianx.ed`). Low-level math stays separate from physics models. AST tests in `test/variational/test_library_contracts.py` enforce every import rule and block heavy external dependencies at top level.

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

**Layer rule:** Code may import from lower layers (`Layer 0` through `Layer 4`), never upward. Inside Layer 3, `driver`, `fock`, and `observable` do not import each other or `models`. Optional leaf packages (`gaussianx.tn`, `gaussianx.ed`) wrap external tensor-network and sparse-ED tools without adding core dependencies.

</div>
</div>

### Package responsibilities and boundaries

| Layer | Packages | What it provides | AST-enforced boundary |
|---|---|---|---|
| **Layer 0: Math engines** | `dynamics`, `geometry` (`manifolds`), `group`, `lattice`, `quadrature`, `gaussian` (`canonical`, `fock_slater`, `lindblad`, `wigner`) | ODE steppers (RK4, midpoint, GL4); Riemannian `Manifold` protocol and retractions; non-Kähler $(g, \omega)$ geometry, `safe_svd`, Daleckii–Krein, Krylov/Lanczos, Chart B Schur; $\mathrm{SU}(2)/\mathrm{SU}(d)$ Lie groups; lattices and quadrature grids; canonical fixed-count DP; Fock-basis Slater overlaps; Wick contractions; `fermix`-backed $O(n^2)$-AD Pfaffians and determinants; Wigner phase-space kernels (`gaussian.wigner`); Lindblad FGS kernels (`gaussian.lindblad`); metaplectic lifts and bi-Gaussian transitions. | Stdlib, JAX, NumPy, and `fermix>=0.2.0` only; no imports from Layers 1–4, `tn`, or `ed`. |
| **Layer 1: States and pullbacks** | `_state`, `transformations` (`fock_unitary`), `vqs` (`CanonicalSpinSlater`, `QuartetGaussian`, `WignerGaussianSum`, `matter_backend`) | Frozen PyTree state contract and manifold operations (`retract`, `retract_step`, `riemannian_grad`, `tangent_inner`, `transport`, `project_tangent`, `perturb`); unitary and filter pullbacks (`WeylLangFirsov`, `ConditionalWeyl`, `CartanPhase`, `ParityDecoupling`, `GaussLawElimination1D`, `SpinControlledRotation`); variational states (`BosonGaussian`, `FermionGaussian`, `BlochBosonGaussian`, `SpinSlater`, `CanonicalSpinSlater`, `QuartetGaussian`, `GaussianSum`, `GaussianMixture`, `SymmetryProjectedState`, `WignerGaussianSum`, coherent and cluster states, `ExactKet`, `MatterBackend`). | No top-level imports from Layers 2–4, `tn`, or `ed`. |
| **Layer 2: Operators** | `operator.terms`, `operator.contraction`, `operator.*` (`fock_hubbard`) | Algebraic `OperatorWord`/`OperatorSum` IR, pullback composition, partial contractions, exact zero-Fock-basis `energy_variance`, off-diagonal `matrix_element`, and analytic Hamiltonians (`Hubbard`, `fock_hubbard`, `BoseHubbard`, `Spin`, `Schwinger`, `Holstein`, `SpinBoson`, `Polaron`, `DensityPhonon`, `InFrame`). | Layers 0–2 only; zero imports from `driver`, `fock`, `observable`, `models`, `tn`, or `ed`. |
| **Layer 3: Solvers, drivers, exact Fock, and observables** | `minimizers/` (`lbfgs`, `riemannian`, `lcgs`), `solvers`, `driver/`, `fock/`, `observable/`, `plotting` | Unified `minimize()` (`LBFGS`, `RiemannianBB`, `RiemannianArmijo`, `RiemannianCG`, `VarPro`, `GreedyFED`, `BoutinBauer`, `fermion_cayley_bb`, `grassmann_rcg`); line-searched Newton (`optimistix`/`lineax`); `RealTime`, `ImaginaryTime`, `GroundState`, `FreeEnergy`; pure-JAX exact Fock engine (`FermionFock`, `BosonFock`, `SpinFock`, `ProductSpace`, `compile`, `lift`, `solve`); linear response, tangent spectra, Woodbury response, and Rényi-2 entanglement. | `driver`, `fock`, and `observable` do not import each other, `models`, `tn`, or `ed`. |
| **Layer 4: Models and workflows** | `models.*` (`holstein`, `ngsed`, `wigner_vmg`, `tv_beyond_mf`, `hubbard_fed`, `kraus_hubbard`, `ising`, `bose_hubbard`, `qsk`, `lgt`, `kondo_parity`, `anderson_holstein`, `bose_polaron`, `fermi_polaron`, `boson_kondo`, `polaron`, `impurity`, `ions`, `helium`), `experiment/` | Physics models, phase charts, moving-frame solvers, and SHA-256 content-addressed runs (`Config`, `Choice`, `Resources`, `Run`, `cache_or_run`, Equinox checkpoints, lazy `tyro` CLIs). | Uses Layers 0–3; core packages never import `gaussianx.tn` or `gaussianx.ed`. |
| **Optional leaf adapters** | `tn/` (`[tn]`), `ed/` (`[ed]`, `[quspin]`) | Explicit-import `MatterBackend` adapters with deferred imports: thin `quimb` bridge (`sites`, multi-statistics `OperatorSum` $\to$ `quimb` MPO compiler `mpo_builder`, canonical sweeps `observables`, 2-site `tdvp`, `QuimbMPSBackend` & `solve_dmrg2`, Fishman–White Givens bridge `gaussian_init`, and nonlocal `ngsmps`), `NetKetEDBackend`, and `QuSpinEDBackend` for [Non-Gaussian MPS (`[tn]`)](ngsmps.ipynb). | Never imported by core `gaussianx`; `tn` and `ed` do not import `driver`, `models`, `observable`, or each other. |

## Variational execution and automatic differentiation dataflow

A run combines frozen PyTree states, symbolic frame pullbacks, analytic contractions, and compiled loops. It never builds a full many-body transformation matrix or returns to Python inside inner steps.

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

**Compiled loop:** Stages 1–4 run inside pure JAX (`jax.jit`, `jax.vmap`, `jax.grad`, `jax.jvp`) with no host sync. Non-Gaussian frames transform operators symbolically ($\tilde{H} = U^\dagger H U$) and supply moving-frame connections ($O = U^{-1}\partial U$). Smooth-AD kernels keep derivatives finite at degenerate spectra and zero overlaps. Drivers and minimizers retract states onto their exact manifold after each step. For electron–phonon models, partial phonon contraction produces an `EffectiveHubbardHamiltonian` used by both `ExactMatterBackend` (in JAX) and `QuimbMPSBackend` (`[tn]`).

</div>
</div>

## Variational state PyTrees and ansatz composition

Every variational state—single-sector Gaussian, linear superposition, Wigner mixture, quartet state, or hybrid correlated-matter state—uses the same frozen PyTree interface from `gaussianx._state`.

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

**Uniform state contract:** Dynamic parameters are `jax.Array` leaves; discrete settings carry `field(metadata={"static": True})`. States update through `copy.replace(state, **params)` without mutation and checkpoint with `equinox.tree_serialise_leaves`. See [Gaussian Superpositions (LCGS)](lcgs.ipynb), [Non-Gaussian MPS (`[tn]`)](ngsmps.ipynb), and [Writing a New Model](new_model.ipynb).

</div>
</div>

## Design invariants

1. **Frozen JAX PyTrees:** States, Hamiltonians, and transformations are frozen `@jax.tree_util.register_dataclass` types. Numerical parameters are JAX arrays; discrete metadata (`N`, `sector`, `kind`, `cov_kind`, `even_parity`) is static. Any state checkpoints directly with [Reproducible Experiments](experiments.ipynb).
2. **One manifold protocol:** Every `VariationalState` defines `retract`, `retract_step`, `riemannian_grad`, `tangent_inner`, `transport`, `project_tangent`, and `perturb`. Curved manifolds (`FermionGaussian`, `BosonGaussian`, `SpinSlater`, `CanonicalSpinSlater`, `SpinCoherent`) override the Euclidean default, so any state works with `minimizers.minimize(...)`, `driver.GroundState`, and `driver.FreeEnergy`.
3. **Finite derivatives everywhere:** Kernels avoid $1/(s_i - s_j)$ and $\sqrt{0}$ blowups using `geometry.tangent.safe_svd`, Daleckii–Krein `symmetric_function`, Golub–Pereyra masked solves, `fermix` Pfaffians with singular-congruence `custom_jvp`, division-free bi-Gaussian cofactors (`gaussian.transition`), Wigner generating functions (`gaussian.wigner`), and `z.real**2 + z.imag**2`.
4. **Compiled `lax` loops:** Core optimizers and integrators (`LBFGS`, `RiemannianBB`, `RiemannianArmijo`, `RiemannianCG`, `fermion_cayley_bb`, `grassmann_rcg`, `models.qsk.optimize_chart_b`, `driver._loops`) run in `jax.lax.while_loop` or `jax.lax.scan`. Callers can compose `jax.jit` and `jax.vmap` across couplings and disorder samples.
5. **Fixed physics conventions:** [Notation](../notation.md) fixes $\hbar = k_B = 1$, mode order ($R = (x, p)^T$, $C = (c, c^\dagger)^T$, spin order $(\downarrow, \uparrow)$), covariance signs, pure-state invariants ($\Gamma_b \sigma \Gamma_b = \sigma$, $\Gamma_f^2 = \Gamma_f$), and entropy units (nats by default; optional `units="bits"`).
