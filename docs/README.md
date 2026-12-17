# gaussianx documentation

gaussianx is a JAX library for deterministic Gaussian and non-Gaussian variational calculations in quantum many-body physics. It implements variational manifolds, unitary and filter pullbacks, non-Kähler TDVP geometry, compiled Riemannian and symplectic solvers, and analytic contraction kernels for bosonic, fermionic, spin, lattice gauge, polaron, and impurity systems.

## Navigation

- [Quickstart](user_guide/quickstart.md): installation, `OperatorSum` Hamiltonians, `fermion_cayley_bb` ground states, symplectic `gl4` dynamics, and Equinox checkpointing.
- [Architecture](user_guide/architecture.md): five-layer dependency DAG from pure math kernels (Layer 0) to specialized physics models (Layer 4).
- [Writing a New Model](user_guide/new_model.md): defining a Hamiltonian via `OperatorSum` or a custom PyTree, and registering a non-Kähler manifold via `tangent_geometry()`.
- [Gaussian Superpositions (LCGS)](user_guide/lcgs.md): linear combinations, symmetry projections, canonical mixtures, exact energy variance, and bosonic multi-Gaussian AD-TDVP.
- [Non-Gaussian MPS (`[tn]`)](user_guide/ngsmps.md): two-layer `MatterBackend` contract, `ExactMatterBackend` and optional `QuimbMPSBackend` (DMRG2 and 2-site TDVP), and custom tensor-network adapters.
- [Reproducible Experiments](user_guide/experiments.md): typed `Config`/`Choice`/`Resources` specs, SHA-256 content-addressed `Run` directories, Equinox checkpointing, `cache_or_run`, and typed `tyro` CLIs.
- [Notation](notation.md): basis definitions ($R=(x,p)^T$, $C=(c,c^\dagger)^T$, spin order $(\downarrow,\uparrow)$), covariance signs, and entropy units.
- [Benchmarks](benchmarks/index.md): side-by-side comparisons of published figures and gaussianx reproductions, grouped by physical system and variational method.
- [API Reference](reference/): module documentation generated from `src/gaussianx/` docstrings.

## Import guide

Short top-level names re-export the underlying modules directly with no wrapper layer and no array copies; for example, `ng.bosons is ng.gaussian.bosons` and `ng.holstein is ng.models.holstein`.

| Subpackage | Direct module paths |
|---|---|
| Dynamics, lattices, and quadrature | [`gaussianx.dynamics`](reference/gaussianx/dynamics.md), [`gaussianx.lattice`](reference/gaussianx/lattice.md), [`gaussianx.quadrature`](reference/gaussianx/quadrature.md) |
| Gaussian kernels | [`gaussianx.gaussian`](reference/gaussianx/gaussian/index.md)`.{bosons,fermions,wick,overlap,fermion_overlap,`[`transition`](reference/gaussianx/gaussian/transition.md)`,boson_twist,fermion_twist,pfaffian,metaplectic,strings,position}` |
| Non-Kähler geometry and Lie groups | [`gaussianx.geometry`](reference/gaussianx/geometry/index.md)`.{tangent,projection,horizontal,phase,krylov,spin_cartan}`, [`gaussianx.group`](reference/gaussianx/group/index.md)`.{su2,sun}` |
| Variational states and pullbacks | [`gaussianx.vqs`](reference/gaussianx/vqs/index.md)`.{gaussian,bloch_boson,slater,`[`gaussian_sum`](reference/gaussianx/vqs/gaussian_sum.md)`,coherent,exact_sector,`[`matter_backend`](reference/gaussianx/vqs/matter_backend.md)`,composite}`, [`gaussianx.transformations`](reference/gaussianx/transformations/index.md)`.{base,cartan,composition,conditional_weyl,coordinates,displacement,gauge_1d,parity,rotor}` |
| Operators and contractions | [`gaussianx.operator`](reference/gaussianx/operator/index.md)`.{terms,contraction,quadratic,hubbard,bose_hubbard,spin,schwinger,coupled}` |
| Solvers, drivers, exact Fock, and observables | [`gaussianx.minimizers`](reference/gaussianx/minimizers/index.md), [`gaussianx.solvers`](reference/gaussianx/solvers.md), [`gaussianx.driver`](reference/gaussianx/driver/index.md)`.evolution`, [`gaussianx.fock`](reference/gaussianx/fock/index.md)`.{spaces,compile,lift,solve}`, [`gaussianx.observable`](reference/gaussianx/observable/index.md)`.{response,`[`linear_response`](reference/gaussianx/observable/linear_response.md)`,low_rank,entanglement,spectra,coexistence,tangent}` |
| Specialized models | [`gaussianx.models`](reference/gaussianx/models/index.md)`.{holstein,bose_hubbard,qsk,lgt,kondo_parity,anderson_holstein,bose_polaron,boson_kondo,fermi_polaron,ngsed,polaron,impurity,ions,helium}` |
| Optional adapters (`[tn]`, `[ed]`, `[quspin]`), experiments, and plotting | [`gaussianx.tn`](reference/gaussianx/tn/index.md)`.{mpo_builder,observables,quimb_backend,tdvp}`, [`gaussianx.ed`](reference/gaussianx/ed/index.md)`.{netket_bridge,quspin_bridge}`, [`gaussianx.experiment`](reference/gaussianx/experiment/index.md)`.{config,store,cli}`, [`gaussianx.plotting`](reference/gaussianx/plotting.md) |

## Building the documentation locally

The API reference is generated from `src/gaussianx/` docstrings by `mkdocs`, `mkdocs-gen-files`, `mkdocstrings`, and MathJax v3:

```sh
uv pip install -e '.[docs]'
.venv/bin/mkdocs serve --watch src
```

Contributors and coding agents should read [AGENTS.md](https://github.com/LionSR/gaussianx/blob/main/AGENTS.md) for package-layering rules, PyTree contracts, differentiation guidelines, and verification commands.
