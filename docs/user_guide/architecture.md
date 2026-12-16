# Architecture & Dependency Layering

FlowNGS enforces a strict directed acyclic graph (DAG) across packages so low-level mathematical engines remain reusable, testable in isolation, and completely decoupled from specific models. This DAG is verified automatically in CI by AST inspection.

```
Layer 0 — Pure Mathematical Engines (std + JAX + NumPy only; zero vqs/operator/models imports)
  ├── flowngs.dynamics     RK4, symplectic implicit midpoint, 4th-order Gauss-Legendre (GL4)
  ├── flowngs.geometry     Non-Kähler (g, ω), safe_svd, Daleckii-Krein, Golub-Pereyra,
  │                        project_flow, horizontal lifts, Berry phase, Krylov/Lanczos, Chart B Schur
  ├── flowngs.group        SU(2) quaternions & SU(d) coherent-state primitives
  ├── flowngs.lattice      Periodic / tilted / hypercubic / open / folded lattices & Peierls phases
  ├── flowngs.quadrature   Gauss-Legendre, log-mapped, composite, midpoint & Gauss-Hermite grids
  └── flowngs.gaussian     Boson/fermion covariances, Wick, O(n^2)-AD Pfaffian, overlaps,
                           Kähler Schmidt & Mp(2N)/Spin(2N) lifts, Bargmann-Husimi & fermion twists

Layer 1 — Variational Manifolds & Transformations
  ├── flowngs._state                  Immutable PyTree contracts (checkpoint directly via `equinox.tree_serialise_leaves`)
  ├── flowngs.transformations         Unitary/Filter pullbacks, CartanPhase, ParityDecoupling, LGT, WeylLangFirsov
  └── flowngs.vqs                     Gaussian, BlochBoson, Slater, SpinCoherent, Cluster, ExactKet, Product, Transformed

Layer 2 — Structured Operators & Contraction Engine
  ├── flowngs.operator.terms          OperatorWord / OperatorSum algebraic IR
  ├── flowngs.operator.contraction    Pullback composition, partial contraction & universal evaluate()
  └── flowngs.operator.*              Analytic Hamiltonians (Harmonic, Hubbard, BoseHubbard, Spin, Schwinger/SU2, ...)

Layer 3 — Solvers, Drivers & Observables (driver never imports observable or models)
  ├── flowngs.solvers / minimizers    Line-searched Newton, L-BFGS, pure-JAX fermion_cayley_bb & grassmann_rcg
  ├── flowngs.driver                  RealTime, ImaginaryTime, GroundState, FreeEnergy (RK4 / midpoint / GL4)
  └── flowngs.observable              Response (implicit_jvp, branch_derivative, flow_susceptibility),
                                      tangent spectra, O(N) Woodbury low_rank, exact & MC Rényi-2 entanglement

Layer 4 — Specialized Physics Reductions
  └── flowngs.models.*                Holstein, Bose-Hubbard, QSK, 1+1D LGT, parity Kondo/SC/Anderson,
                                      Anderson-Holstein moving polaron, Bose/Fermi polarons, bosonic Kondo,
                                      NGSED, polaron, impurity, ions
```

## Key Design Invariants

1. **Pure JAX PyTrees everywhere:** Variational states, Hamiltonians, and transformations are frozen `@jax.tree_util.register_dataclass` objects. Dynamic numerical parameters are JAX array leaves; discrete structure (`N`, `sector`, `kind`) is static metadata.
2. **Smooth AD at degeneracies and zeros:** All core kernels avoid `1/(s_i - s_j)` and `sqrt(0)` singularities (`safe_svd`, Daleckii–Krein `symmetric_function`, Golub–Pereyra masked solves, singular congruence Pfaffian `custom_jvp`, polynomial `z.real**2 + z.imag**2`).
3. **Pure `lax.while_loop` core solvers:** `minimizers.lbfgs`, `minimizers.fermion_cayley_bb`, `minimizers.grassmann_rcg`, `models.qsk.optimize_chart_b`, and `driver._loops` avoid Python-loop host syncs so callers can freely compose `jax.jit` and `jax.vmap` across parameter grids and disorder realizations.
4. **Strict physical conventions:** See the [Notation reference](../notation.md) for mode ordering (`R = (x, p)`, `C = (c, c†)`, spin order `(↓, ↑)`), covariance signs, and entropy units (nats by default; optional `units="bits"`).
