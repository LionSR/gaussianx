# Architecture and dependency layering

gaussianx organizes its packages as a five-layer directed acyclic graph so low-level mathematical engines remain reusable, testable in isolation, and independent of specific physics models. AST inspection in `test/variational/test_library_contracts.py` checks these import boundaries automatically.

```
Layer 0 — Pure Mathematical Engines (std + JAX + NumPy only; zero vqs/operator/models imports)
  ├── gaussianx.dynamics     RK4, symplectic implicit midpoint, 4th-order Gauss-Legendre (GL4)
  ├── gaussianx.geometry     Non-Kähler (g, ω), safe_svd, Daleckii-Krein, Golub-Pereyra,
  │                        project_flow, horizontal lifts, Berry phase, Krylov/Lanczos, Chart B Schur
  ├── gaussianx.group        SU(2) quaternions & SU(d) coherent-state primitives
  ├── gaussianx.lattice      Periodic / tilted / hypercubic / open / folded lattices & Peierls phases
  ├── gaussianx.quadrature   Gauss-Legendre, log-mapped, composite, midpoint & Gauss-Hermite grids
  └── gaussianx.gaussian     Boson/fermion covariances, Wick, O(n^2)-AD Pfaffian, overlaps,
                           Kähler Schmidt & Mp(2N)/Spin(2N) lifts, Bargmann-Husimi & fermion twists

Layer 1 — Variational Manifolds & Transformations
  ├── gaussianx._state                  Immutable PyTree contracts (checkpoint directly via `equinox.tree_serialise_leaves`)
  ├── gaussianx.transformations         Unitary/Filter pullbacks, CartanPhase, ParityDecoupling, LGT, WeylLangFirsov
  └── gaussianx.vqs                     Gaussian, BlochBoson, Slater, SpinCoherent, Cluster, ExactKet, Product, Transformed

Layer 2 — Structured Operators & Contraction Engine
  ├── gaussianx.operator.terms          OperatorWord / OperatorSum algebraic IR
  ├── gaussianx.operator.contraction    Pullback composition, partial contraction & universal evaluate()
  └── gaussianx.operator.*              Analytic Hamiltonians (Harmonic, Hubbard, BoseHubbard, Spin, Schwinger/SU2, ...)

Layer 3 — Solvers, Drivers, Exact Fock Reference & Observables (driver never imports observable, fock, or models; fock never imports driver, observable, models, tn, or ed)
  ├── gaussianx.solvers / minimizers    Line-searched Newton, L-BFGS, pure-JAX fermion_cayley_bb & grassmann_rcg
  ├── gaussianx.driver                  RealTime, ImaginaryTime, GroundState, FreeEnergy (RK4 / midpoint / GL4)
  ├── gaussianx.fock                    Exact Fock-space spaces, dense/matrix-free operator compilation, state lifting,
  │                                     transformation application, Krylov/eigh solvers & fermionic partial traces
  └── gaussianx.observable              Response (implicit_jvp, branch_derivative, flow_susceptibility),
                                      tangent spectra, O(N) Woodbury low_rank, exact & MC Rényi-2 entanglement

Layer 4 — Specialized Physics Reductions
  └── gaussianx.models.*                Holstein, Bose-Hubbard, QSK, 1+1D LGT, parity Kondo/SC/Anderson,
                                      Anderson-Holstein moving polaron, Bose/Fermi polarons, bosonic Kondo,
                                      NGSED, polaron, impurity, ions

Optional Leaf Adapters (explicit import only; never imported by core gaussianx)
  ├── gaussianx.tn                      Optional quimb MPS/DMRG2/TDVP adapter (.[tn]) implementing MatterBackend
  └── gaussianx.ed                      Optional external sparse Lanczos / symmetry-sector ED bridges for large
                                      Hilbert spaces via NetKet (.[ed]) and QuSpin (.[quspin]); use gaussianx.fock
                                      for small-N pure-JAX exact Fock calculations with zero optional dependencies
```

## Design invariants

1. Pure JAX PyTrees: variational states, Hamiltonians, and transformations are frozen `@jax.tree_util.register_dataclass` objects. Dynamic numerical parameters are JAX array leaves; discrete metadata (`N`, `sector`, `kind`) is marked static.
2. Smooth automatic differentiation at degeneracies and zeros: core kernels avoid $1/(s_i - s_j)$ and $\sqrt{0}$ gradient singularities through `safe_svd`, Daleckii–Krein `symmetric_function`, Golub–Pereyra masked solves, singular congruence Pfaffian `custom_jvp`, and polynomial `z.real**2 + z.imag**2`.
3. Pure `lax.while_loop` core solvers: `minimizers.lbfgs`, `minimizers.fermion_cayley_bb`, `minimizers.grassmann_rcg`, `models.qsk.optimize_chart_b`, and `driver._loops` avoid Python-loop host synchronizations so callers can compose `jax.jit` and `jax.vmap` across parameter grids and disorder realizations.
4. Fixed physical conventions: [Notation](../notation.md) fixes mode ordering ($R = (x, p)^T$, $C = (c, c^\dagger)^T$, spin order $(\downarrow, \uparrow)$), covariance signs, and entropy units (nats by default; optional `units="bits"`).
