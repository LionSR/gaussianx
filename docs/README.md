# FlowNGS documentation

FlowNGS is a JAX library for deterministic Gaussian and non-Gaussian variational calculations in quantum many-body physics. It implements variational manifolds, unitary and filter pullbacks, non-Kähler TDVP geometry, compiled Riemannian and symplectic solvers, and analytic contraction kernels for bosonic, fermionic, spin, lattice gauge, polaron, and impurity systems.

## Navigation

- [Quickstart](user_guide/quickstart.md): installation, `OperatorSum` Hamiltonians, `fermion_cayley_bb` ground states, symplectic `gl4` dynamics, and Equinox checkpointing.
- [Architecture](user_guide/architecture.md): five-layer dependency DAG from pure math kernels (Layer 0) to specialized physics models (Layer 4).
- [Writing a New Model](user_guide/new_model.md): defining a Hamiltonian via `OperatorSum` or a custom PyTree, and registering a non-Kähler manifold via `tangent_geometry()`.
- [Notation](notation.md): basis definitions ($R=(x,p)^T$, $C=(c,c^\dagger)^T$, spin order $(\downarrow,\uparrow)$), covariance signs, and entropy units.
- [Benchmarks](benchmarks/index.md): side-by-side comparisons of published figures and FlowNGS reproductions, grouped by physical system and variational method.
- [API Reference](reference/): module documentation generated from `src/flowngs/` docstrings.

## Import guide

Short top-level names re-export the underlying modules directly with no wrapper layer and no array copies; for example, `ng.bosons is ng.gaussian.bosons` and `ng.holstein is ng.models.holstein`.

| Subpackage | Direct module paths |
|---|---|
| Gaussian kernels | `flowngs.gaussian.{bosons,fermions,wick,overlap,fermion_overlap,boson_twist,fermion_twist,pfaffian,metaplectic,strings,position}` |
| Non-Kähler geometry and Lie groups | `flowngs.geometry.{tangent,projection,horizontal,phase,krylov,spin_cartan}`, `flowngs.group.{su2,sun}` |
| Lattices and quadrature | `flowngs.lattice`, `flowngs.quadrature` |
| Variational states and pullbacks | `flowngs.vqs.*`, `flowngs.transformations.*` |
| Operators and contractions | `flowngs.operator.{terms,contraction,quadratic,hubbard,bose_hubbard,spin,schwinger,coupled}` |
| Solvers, drivers, and observables | `flowngs.minimizers`, `flowngs.solvers`, `flowngs.driver.*`, `flowngs.observable.{response,low_rank,entanglement,spectra,coexistence,tangent}` |
| Specialized models | `flowngs.models.{holstein,bose_hubbard,qsk,lgt,kondo_parity,anderson_holstein,bose_polaron,boson_kondo,fermi_polaron,ngsed,polaron,impurity,ions,helium}` |

## Building the documentation locally

The API reference is generated from `src/flowngs/` docstrings by `mkdocs`, `mkdocs-gen-files`, `mkdocstrings`, and MathJax v3:

```sh
uv pip install -e '.[docs]'
.venv/bin/mkdocs serve --watch src
```

Contributors and coding agents should read [AGENTS.md](https://github.com/LionSR/FlowNGS/blob/main/AGENTS.md) for package-layering rules, PyTree contracts, differentiation guidelines, and verification commands.
