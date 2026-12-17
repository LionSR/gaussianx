# gaussianx documentation

gaussianx is a JAX library for deterministic Gaussian and non-Gaussian variational physics across bosonic, fermionic, spin, lattice gauge, polaron, and quantum impurity systems. Start with the runnable [Quickstart notebook](user_guide/quickstart.ipynb) to run a first calculation, or browse side-by-side literature reproductions under [Benchmarks](benchmarks/index.md).

<div class="doc-gallery" markdown="1">
<div class="doc-card" markdown="1">
<div class="doc-card-img" markdown="1">

[![2D Hubbard-Holstein NGSED phase diagram](assets/benchmarks/wang_2020_ngsed/repro_fig2_hh_phase_diagram.webp)](benchmarks/electron_phonon/wang_2020_ngsed.md)

</div>
<div class="doc-card-body" markdown="1">

**2D Hubbard–Holstein NGSED:** CDW–AFM phase diagram, pairing peak, and momentum-resolved screening on a 10-site cluster ($D_e = 63{,}504$). [View benchmark](benchmarks/electron_phonon/wang_2020_ngsed.md)

</div>
</div>
<div class="doc-card" markdown="1">
<div class="doc-card-img" markdown="1">

[![Multi-Gaussian bosonic AD-TDVP](assets/benchmarks/lcgs/repro_fig1_boson_tdvp.webp)](benchmarks/lcgs/gaussian_superpositions.md)

</div>
<div class="doc-card-body" markdown="1">

**Multi-Gaussian bosonic AD-TDVP:** Kerr cat-state revivals and Bose–Hubbard dimer fidelity against Fock ED under symplectic GL4 evolution. [View benchmark](benchmarks/lcgs/gaussian_superpositions.md)

</div>
</div>
<div class="doc-card" markdown="1">
<div class="doc-card-img" markdown="1">

[![1+1D U(1) lattice gauge theory string breaking](assets/benchmarks/sala_2018_lgt/repro_fig2_3_u1_dynamics.webp)](benchmarks/lgt/sala_2018_lgt.md)

</div>
<div class="doc-card-body" markdown="1">

**1+1D $\mathrm{U}(1)$ lattice gauge theory:** Real-time electric-flux string breaking after exact Gauss-law elimination. [View benchmark](benchmarks/lgt/sala_2018_lgt.md)

</div>
</div>
<div class="doc-card" markdown="1">
<div class="doc-card-img" markdown="1">

[![3D Bose polaron phase map and quasiparticle weight](assets/benchmarks/christianen_bose_polaron/repro_fig2_polaron_phase_map.webp)](benchmarks/polarons/christianen_bose_polaron.md)

</div>
<div class="doc-card-body" markdown="1">

**3D Bose polaron:** Quasiparticle weight $Z$, critical coupling contour $a^*(n_0)$, and beyond-mean-field energy shift. [View benchmark](benchmarks/polarons/christianen_bose_polaron.md)

</div>
</div>
</div>

## Navigation

- **[Quickstart](user_guide/quickstart.ipynb)** *(notebook)*: Installation, `OperatorSum` Hamiltonians, unified `driver.GroundState` / `FreeEnergy` / `RealTime`, `minimizers.RiemannianBB`, exact `gaussianx.fock` cross-checks, and Equinox checkpointing.
- **[Architecture](user_guide/architecture.md):** Five-layer dependency DAG from math kernels (Layer 0) to specialized physics models (Layer 4) and optional leaf adapters (`[tn]`, `[ed]`, `[quspin]`).
- **[Writing a New Model](user_guide/new_model.ipynb)** *(notebook)*: Defining a Hamiltonian through `OperatorSum` or a custom PyTree, implementing the universal Riemannian manifold protocol or `tangent_geometry()`, and verifying small systems against `gaussianx.fock`.
- **[Gaussian Superpositions (LCGS)](user_guide/lcgs.ipynb)** *(notebook)*: Linear combinations, symmetry projections, canonical mixtures, exact energy variance, and bosonic multi-Gaussian AD-TDVP.
- **[Non-Gaussian MPS (`gaussianx.tn`)](user_guide/ngsmps.ipynb)** *(notebook)*: Pure-JAX tensor-network engine (`LocalSite`, `MPS`/`MPO`, `build_mpo`, `dmrg2`, `tdvp2_step`, `JaxMPSBackend`, `ngsmps`), two-layer `MatterBackend` contract, `ExactMatterBackend`, optional `QuimbMPSBackend` (`[tn]`), optional `NetKetEDBackend`/`QuSpinEDBackend`, and custom tensor-network adapters.
- **[Reproducible Experiments](user_guide/experiments.ipynb)** *(notebook)*: Typed `Config`/`Choice`/`Resources` specs, SHA-256 content-addressed `Run` directories, Equinox checkpointing, `cache_or_run`, and typed `tyro` CLIs.
- **[Notation](notation.md):** Canonical basis definitions ($R=(x,p)^T$, $C=(c,c^\dagger)^T$, spin order $(\downarrow,\uparrow)$), covariance signs, and entropy units.
- **[Benchmarks](benchmarks/index.md):** Side-by-side comparisons of published figures and gaussianx reproductions grouped by physical system and variational method.
- **[API Reference](reference/gaussianx/index.md):** Module documentation generated directly from `src/gaussianx/` docstrings.

## Package architecture

<div class="doc-figure" markdown="1">
<div class="doc-figure-canvas" markdown="1">

![gaussianx five-layer dependency architecture](assets/overview/architecture_dag.svg)

</div>
<div class="doc-figure-caption" markdown="1">

Five-layer directed acyclic architecture enforced by AST import tests. Core packages depend on JAX and `fermix>=0.2.0`; explicit-import leaf packages (`gaussianx.tn`, `gaussianx.ed`) provide the pure-JAX tensor-network engine and isolate optional `quimb`, `netket`, and `quspin` adapters behind deferred call-site imports. See [Architecture](user_guide/architecture.md) for layer rules and design invariants.

</div>
</div>

## Import guide

Short top-level names re-export the underlying modules directly with no wrapper layer and no array copies; for example, `ng.bosons is ng.gaussian.bosons` and `ng.holstein is ng.models.holstein`.

| Subpackage | Direct module paths |
|---|---|
| Dynamics, lattices, and quadrature | [`gaussianx.dynamics`](reference/gaussianx/dynamics.md), [`gaussianx.lattice`](reference/gaussianx/lattice.md), [`gaussianx.quadrature`](reference/gaussianx/quadrature.md) |
| Gaussian kernels | [`gaussianx.gaussian`](reference/gaussianx/gaussian/index.md)`.{`[`bosons`](reference/gaussianx/gaussian/bosons.md)`,`[`fermions`](reference/gaussianx/gaussian/fermions.md)`,`[`canonical`](reference/gaussianx/gaussian/canonical.md)`,`[`fock_slater`](reference/gaussianx/gaussian/fock_slater.md)`,`[`wick`](reference/gaussianx/gaussian/wick.md)`,`[`overlap`](reference/gaussianx/gaussian/overlap.md)`,`[`fermion_overlap`](reference/gaussianx/gaussian/fermion_overlap.md)`,`[`transition`](reference/gaussianx/gaussian/transition.md)`,`[`boson_twist`](reference/gaussianx/gaussian/boson_twist.md)`,`[`fermion_twist`](reference/gaussianx/gaussian/fermion_twist.md)`,`[`pfaffian`](reference/gaussianx/gaussian/pfaffian.md)`,`[`metaplectic`](reference/gaussianx/gaussian/metaplectic.md)`,`[`strings`](reference/gaussianx/gaussian/strings.md)`,`[`position`](reference/gaussianx/gaussian/position.md)`}` |
| Non-Kähler geometry, manifolds, and Lie groups | [`gaussianx.geometry`](reference/gaussianx/geometry/index.md)`.{`[`manifolds`](reference/gaussianx/geometry/manifolds.md)`,`[`tangent`](reference/gaussianx/geometry/tangent.md)`,`[`projection`](reference/gaussianx/geometry/projection.md)`,`[`horizontal`](reference/gaussianx/geometry/horizontal.md)`,`[`phase`](reference/gaussianx/geometry/phase.md)`,`[`krylov`](reference/gaussianx/geometry/krylov.md)`,`[`spin_cartan`](reference/gaussianx/geometry/spin_cartan.md)`}`, [`gaussianx.group`](reference/gaussianx/group/index.md)`.{`[`su2`](reference/gaussianx/group/su2.md)`,`[`sun`](reference/gaussianx/group/sun.md)`}` |
| Variational states and pullbacks | [`gaussianx.vqs`](reference/gaussianx/vqs/index.md)`.{`[`gaussian`](reference/gaussianx/vqs/gaussian.md)`,`[`bloch_boson`](reference/gaussianx/vqs/bloch_boson.md)`,`[`slater`](reference/gaussianx/vqs/slater.md)`,`[`gaussian_sum`](reference/gaussianx/vqs/gaussian_sum.md)`,`[`coherent`](reference/gaussianx/vqs/coherent.md)`,`[`exact_sector`](reference/gaussianx/vqs/exact_sector.md)`,`[`matter_backend`](reference/gaussianx/vqs/matter_backend.md)`,`[`composite`](reference/gaussianx/vqs/composite.md)`}`, [`gaussianx.transformations`](reference/gaussianx/transformations/index.md)`.{`[`base`](reference/gaussianx/transformations/base.md)`,`[`cartan`](reference/gaussianx/transformations/cartan.md)`,`[`composition`](reference/gaussianx/transformations/composition.md)`,`[`conditional_weyl`](reference/gaussianx/transformations/conditional_weyl.md)`,`[`coordinates`](reference/gaussianx/transformations/coordinates.md)`,`[`displacement`](reference/gaussianx/transformations/displacement.md)`,`[`fock_unitary`](reference/gaussianx/transformations/fock_unitary.md)`,`[`gauge_1d`](reference/gaussianx/transformations/gauge_1d.md)`,`[`parity`](reference/gaussianx/transformations/parity.md)`,`[`rotor`](reference/gaussianx/transformations/rotor.md)`}` |
| Operators and contractions | [`gaussianx.operator`](reference/gaussianx/operator/index.md)`.{`[`terms`](reference/gaussianx/operator/terms.md)`,`[`contraction`](reference/gaussianx/operator/contraction.md)`,`[`quadratic`](reference/gaussianx/operator/quadratic.md)`,`[`hubbard`](reference/gaussianx/operator/hubbard.md)`,`[`fock_hubbard`](reference/gaussianx/operator/fock_hubbard.md)`,`[`bose_hubbard`](reference/gaussianx/operator/bose_hubbard.md)`,`[`spin`](reference/gaussianx/operator/spin.md)`,`[`schwinger`](reference/gaussianx/operator/schwinger.md)`,`[`coupled`](reference/gaussianx/operator/coupled.md)`}` |
| Solvers, drivers, exact Fock, and observables | [`gaussianx.minimizers`](reference/gaussianx/minimizers/index.md)`.{`[`lbfgs`](reference/gaussianx/minimizers/lbfgs.md)`,`[`riemannian`](reference/gaussianx/minimizers/riemannian.md)`,`[`lcgs`](reference/gaussianx/minimizers/lcgs.md)`}`, [`gaussianx.solvers`](reference/gaussianx/solvers.md), [`gaussianx.driver`](reference/gaussianx/driver/index.md)`.`[`evolution`](reference/gaussianx/driver/evolution.md), [`gaussianx.fock`](reference/gaussianx/fock/index.md)`.{`[`spaces`](reference/gaussianx/fock/spaces.md)`,`[`compile`](reference/gaussianx/fock/compile.md)`,`[`lift`](reference/gaussianx/fock/lift.md)`,`[`solve`](reference/gaussianx/fock/solve.md)`}`, [`gaussianx.observable`](reference/gaussianx/observable/index.md)`.{`[`response`](reference/gaussianx/observable/response.md)`,`[`linear_response`](reference/gaussianx/observable/linear_response.md)`,`[`low_rank`](reference/gaussianx/observable/low_rank.md)`,`[`entanglement`](reference/gaussianx/observable/entanglement.md)`,`[`spectra`](reference/gaussianx/observable/spectra.md)`,`[`coexistence`](reference/gaussianx/observable/coexistence.md)`,`[`tangent`](reference/gaussianx/observable/tangent.md)`,`[`fock_estimators`](reference/gaussianx/observable/fock_estimators.md)`}` |
| Specialized models | [`gaussianx.models`](reference/gaussianx/models/index.md)`.{`[`holstein`](reference/gaussianx/models/holstein/index.md)`,`[`bose_hubbard`](reference/gaussianx/models/bose_hubbard.md)`,`[`qsk`](reference/gaussianx/models/qsk.md)`,`[`lgt`](reference/gaussianx/models/lgt.md)`,`[`kondo_parity`](reference/gaussianx/models/kondo_parity.md)`,`[`anderson_holstein`](reference/gaussianx/models/anderson_holstein.md)`,`[`bose_polaron`](reference/gaussianx/models/bose_polaron/index.md)`,`[`boson_kondo`](reference/gaussianx/models/boson_kondo.md)`,`[`fermi_polaron`](reference/gaussianx/models/fermi_polaron.md)`,`[`ngsed`](reference/gaussianx/models/ngsed.md)`,`[`polaron`](reference/gaussianx/models/polaron.md)`,`[`impurity`](reference/gaussianx/models/impurity.md)`,`[`ions`](reference/gaussianx/models/ions.md)`,`[`ising`](reference/gaussianx/models/ising.md)`,`[`helium`](reference/gaussianx/models/helium.md)`}` |
| Leaf tensor networks, optional ED adapters (`[tn]`, `[ed]`, `[quspin]`), experiments, and plotting | [`gaussianx.tn`](reference/gaussianx/tn/index.md)`.{`[`sites`](reference/gaussianx/tn/sites.md)`,`[`mps`](reference/gaussianx/tn/mps.md)`,`[`mpo_builder`](reference/gaussianx/tn/mpo_builder.md)`,`[`observables`](reference/gaussianx/tn/observables.md)`,`[`tdvp`](reference/gaussianx/tn/tdvp.md)`,`[`dmrg`](reference/gaussianx/tn/dmrg.md)`,`[`ngsmps`](reference/gaussianx/tn/ngsmps.md)`,`[`quimb_backend`](reference/gaussianx/tn/quimb_backend.md)`}`, [`gaussianx.ed`](reference/gaussianx/ed/index.md)`.{`[`netket_bridge`](reference/gaussianx/ed/netket_bridge.md)`,`[`quspin_bridge`](reference/gaussianx/ed/quspin_bridge.md)`}`, [`gaussianx.experiment`](reference/gaussianx/experiment/index.md)`.{`[`config`](reference/gaussianx/experiment/config.md)`,`[`store`](reference/gaussianx/experiment/store.md)`,`[`cli`](reference/gaussianx/experiment/cli.md)`}`, [`gaussianx.plotting`](reference/gaussianx/plotting.md) |

## Building the documentation locally

Generate and preview the documentation site (including `mkdocstrings` API pages and MathJax v3 equations) from the repository root:

```sh
uv pip install -e '.[docs]'
.venv/bin/mkdocs serve --watch src
```

Contributors and coding agents should consult [AGENTS.md](https://github.com/LionSR/gaussianx/blob/main/AGENTS.md) for package-layering rules, PyTree contracts, smooth-differentiation guidelines, and verification commands.
