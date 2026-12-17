# Architecture and dependency layering

gaussianx organizes its packages as a five-layer directed acyclic graph so low-level mathematical engines remain reusable, testable in isolation, and independent of specific physics models. AST inspection in `test/variational/test_library_contracts.py` checks these import boundaries automatically.

```
Layer 0 — Pure Mathematical Engines (std + JAX + NumPy only; zero vqs/operator/fock/models/tn/ed imports)
  ├── gaussianx.dynamics     RK4, symplectic implicit midpoint, 4th-order Gauss-Legendre (GL4)
  ├── gaussianx.geometry     Riemannian Manifold protocol & retractions (manifolds.py: EuclideanManifold,
  │                        GrassmannManifold, retract_orthonormal, retract_hfb_uv, retract_bloch),
  │                        non-Kähler (g, ω), safe_svd, Daleckii-Krein, Golub-Pereyra,
  │                        project_flow, horizontal lifts, Berry phase, Krylov/Lanczos, Chart B Schur
  ├── gaussianx.group        SU(2) quaternions & SU(d) coherent-state primitives
  ├── gaussianx.lattice      Periodic / tilted / hypercubic / open / folded lattices & Peierls phases
  ├── gaussianx.quadrature   Gauss-Legendre, log-mapped, composite, midpoint & Gauss-Hermite grids
  └── gaussianx.gaussian     Boson/fermion covariances, canonical fixed-count DP (canonical.py),
                           Fock-basis Slater combinatorics (fock_slater.py), Wick, fermix-backed
                           O(n^2)-AD Pfaffian & determinant, overlaps, transition cofactors,
                           Kähler Schmidt & Mp(2N)/Spin(2N) lifts, Bargmann-Husimi & fermion twists

Layer 1 — Variational Manifolds & Transformations
  ├── gaussianx._state                  Immutable PyTree contract & universal Riemannian manifold protocol
  │                                     (retract, retract_step, riemannian_grad, tangent_inner,
  │                                     transport, project_tangent, perturb; Equinox checkpointing)
  ├── gaussianx.transformations         Unitary/Filter pullbacks, CartanPhase, ParityDecoupling, LGT,
  │                                     WeylLangFirsov, ConditionalWeyl, SpinControlledRotation (fock_unitary)
  └── gaussianx.vqs                     Gaussian, BlochBoson, SpinSlater, CanonicalSpinSlater,
                                        GaussianSum/GaussianMixture/SymmetryProjectedState, SpinCoherent,
                                        SUnCoherent, Cluster, ExactKet, MatterBackend/ExactMatterBackend,
                                        Product, Transformed

Layer 2 — Structured Operators & Contraction Engine
  ├── gaussianx.operator.terms          OperatorWord / OperatorSum algebraic IR
  ├── gaussianx.operator.contraction    Pullback composition, partial contraction, matrix_element,
  │                                     zero-Fock-basis energy_variance & universal evaluate()
  └── gaussianx.operator.*              Analytic Hamiltonians (Harmonic, Hubbard, fock_hubbard,
                                        BoseHubbard, Spin, Schwinger/SU2, DensityPhonon, InFrame)

Layer 3 — Solvers, Drivers, Exact Fock Reference & Observables
  │  (driver never imports fock, observable, models, tn, or ed;
  │   fock never imports driver, observable, models, tn, or ed;
  │   observable never imports models, tn, or ed)
  ├── gaussianx.minimizers              Modular solver package (lbfgs, riemannian, lcgs): unified minimize()
  │                                     over ManifoldProblem / AbstractMinimizer -> SolveResult,
  │                                     LBFGS, RiemannianBB, RiemannianArmijo, RiemannianCG,
  │                                     VarPro, GreedyFED, BoutinBauer, fermion_cayley_bb, grassmann_rcg
  ├── gaussianx.solvers                 Line-searched Newton & root finding (optimistix / lineax)
  ├── gaussianx.driver                  RealTime (autonomous H and time-dependent H(t)), ImaginaryTime,
  │                                     GroundState, FreeEnergy (RK4 / midpoint / GL4 or pluggable solver=...)
  ├── gaussianx.fock                    Exact Fock-space spaces (FermionFock, BosonFock, SpinFock,
  │                                     ProductSpace), dense/matrix-free operator compilation, state lifting,
  │                                     transformation application, Krylov/eigh solvers & fermionic partial traces
  └── gaussianx.observable              Response (implicit_jvp, branch_derivative, flow_susceptibility),
                                        tangent spectra, O(N) Woodbury low_rank, exact & MC Rényi-2 entanglement

Layer 4 — Specialized Physics Reductions & Workflows
  ├── gaussianx.models.*                Holstein, Bose-Hubbard, open transverse-field Ising (ising.py),
  │                                     QSK, 1+1D LGT, parity Kondo/SC/Anderson, Anderson-Holstein
  │                                     moving polaron, Bose/Fermi polarons, bosonic Kondo,
  │                                     NGSED, polaron, impurity, ions, helium
  └── gaussianx.experiment              Typed msgspec Config/Choice/Resources, SHA-256 Run store,
                                        atomic Equinox checkpoints, cache_or_run & lazy tyro CLI

Optional Leaf Adapters (explicit import only; never imported by core gaussianx)
  ├── gaussianx.tn                      Optional quimb MPS/DMRG2/TDVP adapter (.[tn]) implementing MatterBackend
  └── gaussianx.ed                      Optional external sparse Lanczos / symmetry-sector ED bridges
                                        implementing MatterBackend for large Hilbert spaces via NetKet
                                        (.[ed], NetKetEDBackend) and QuSpin (.[quspin], QuSpinEDBackend);
                                        use gaussianx.fock for small-N pure-JAX exact Fock calculations
                                        with zero optional dependencies
```

## Design invariants

1. Pure JAX PyTrees: variational states, Hamiltonians, and transformations are frozen `@jax.tree_util.register_dataclass` objects. Dynamic numerical parameters are JAX array leaves; discrete metadata (`N`, `sector`, `kind`) is marked static.
2. Universal manifold protocol: every `VariationalState` exposes `retract`, `retract_step`, `riemannian_grad`, `tangent_inner`, `transport`, `project_tangent`, and `perturb` (defaulting to the Euclidean Frobenius geometry unless overridden by a curved manifold such as `FermionGaussian`, `BosonGaussian`, `SpinSlater`, `CanonicalSpinSlater`, or `SpinCoherent`). Any `VariationalState` passes directly into `minimizers.minimize(...)`, `driver.GroundState(..., solver=...)`, and `driver.FreeEnergy(..., solver=...)`.
3. Smooth automatic differentiation at degeneracies and zeros: core kernels avoid $1/(s_i - s_j)$ and $\sqrt{0}$ gradient singularities through `safe_svd`, Daleckii–Krein `symmetric_function`, Golub–Pereyra masked solves, `fermix`-backed singular congruence Pfaffian and determinant `custom_jvp` rules, and polynomial `z.real**2 + z.imag**2`.
4. Pure `lax.while_loop` core solvers: `minimizers.LBFGS`, `minimizers.RiemannianBB`, `minimizers.RiemannianArmijo`, `minimizers.RiemannianCG`, `minimizers.fermion_cayley_bb`, `minimizers.grassmann_rcg`, `models.qsk.optimize_chart_b`, and `driver._loops` avoid Python-loop host synchronizations so callers can compose `jax.jit` and `jax.vmap` across parameter grids and disorder realizations.
5. Fixed physical conventions: [Notation](../notation.md) fixes mode ordering ($R = (x, p)^T$, $C = (c, c^\dagger)^T$, spin order $(\downarrow, \uparrow)$), covariance signs, and entropy units (nats by default; optional `units="bits"`).
