# gaussianx documentation

gaussianx is a JAX library for deterministic Gaussian and non-Gaussian variational physics across bosonic, fermionic, spin, lattice gauge, polaron, and quantum impurity systems. Start with the runnable [Quickstart notebook](user_guide/quickstart.ipynb) to run a first calculation, or browse side-by-side literature reproductions under [Benchmarks](benchmarks/index.md).

<div class="doc-gallery" markdown="1">
<div class="doc-card" markdown="1">
<div class="doc-card-img" markdown="1">

[![2D Hubbard-Holstein NGSED phase diagram](assets/benchmarks/wang_2020_ngsed/repro_fig2_hh_phase_diagram.webp)](benchmarks/electron_phonon/wang_2020_ngsed.md)

</div>
<div class="doc-card-body" markdown="1">

**2D Hubbard–Holstein NGSED:** CDW–AFM phase diagram, pairing peak, and excitation gap on a 10-site cluster ($D_e = 63{,}504$). [View benchmark](benchmarks/electron_phonon/wang_2020_ngsed.md)

</div>
</div>
<div class="doc-card" markdown="1">
<div class="doc-card-img" markdown="1">

[![Multi-Gaussian bosonic AD-TDVP Kerr cat revival](assets/benchmarks/lcgs/repro_2103_kerr_cat_revival.webp)](benchmarks/lcgs/gaussian_superpositions.md)

</div>
<div class="doc-card-body" markdown="1">

**Multi-Gaussian bosonic AD-TDVP:** Kerr cat-state revival, Fock-ED infidelity, and Yurke–Stoler Wigner interference under symplectic GL4 evolution. [View benchmark](benchmarks/lcgs/gaussian_superpositions.md)

</div>
</div>
<div class="doc-card" markdown="1">
<div class="doc-card-img" markdown="1">

[![1+1D U(1) lattice gauge theory string breaking](assets/benchmarks/sala_2018_lgt/repro_fig3_u1_free_string.webp)](benchmarks/lgt/sala_2018_lgt.md)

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

**3D Bose polaron:** Li–Cs quasiparticle weight $Z$ phase maps and critical coupling contour $a^*(n_0)$ across bath interaction strengths. [View benchmark](benchmarks/polarons/christianen_bose_polaron.md)

</div>
</div>
</div>

## Navigation

- **[Quickstart](user_guide/quickstart.ipynb)** *(notebook)*: Installation, `OperatorSum` Hamiltonians, unified `driver.GroundState` / `FreeEnergy` / `RealTime`, `minimizers.RiemannianBB`, exact `gaussianx.fock` cross-checks, and Equinox checkpointing.
- **[Architecture](user_guide/architecture.md):** Five-layer dependency DAG from math kernels (Layer 0) to specialized physics models (Layer 4) and optional leaf adapters (`[tn]`, `[ed]`, `[quspin]`).
- **[Writing a New Model](user_guide/new_model.ipynb)** *(notebook)*: Defining a Hamiltonian through `OperatorSum` or a custom PyTree, implementing the universal Riemannian manifold protocol or `tangent_geometry()`, and verifying small systems against `gaussianx.fock`.
- **[Gaussian Superpositions (LCGS)](user_guide/lcgs.ipynb)** *(notebook)*: Linear combinations, symmetry projections, canonical mixtures, exact energy variance, and bosonic multi-Gaussian AD-TDVP.
- **[Non-Gaussian MPS (`[tn]`)](user_guide/ngsmps.ipynb)** *(notebook)*: Two-layer `MatterBackend` contract, `ExactMatterBackend`, thin `quimb` tensor-network bridge (`QuimbMPSBackend`, multi-statistics `build_mpo`/`solve_dmrg2`, 2-site real/imaginary-time TDVP, Fishman–White Gaussian-to-MPS Givens compression, and generalized nonlocal NGSMPS), plus optional `NetKetEDBackend`/`QuSpinEDBackend`.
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

Five-layer directed acyclic architecture enforced by AST import tests. Core packages depend on JAX and `fermix>=0.2.0`; optional leaf adapters (`gaussianx.tn`, `gaussianx.ed`) isolate `quimb`, `netket`, and `quspin` behind deferred call-site imports. See [Architecture](user_guide/architecture.md) for layer rules and design invariants.

</div>
</div>

## Building the documentation locally

Generate and preview the documentation site (including `mkdocstrings` API pages and MathJax v3 equations) from the repository root:

```sh
uv pip install -e '.[docs]'
.venv/bin/mkdocs serve --watch src
```

Contributors and coding agents should consult [AGENTS.md](https://github.com/LionSR/gaussianx/blob/main/AGENTS.md) for package-layering rules, PyTree contracts, smooth-differentiation guidelines, and verification commands.
