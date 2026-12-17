# gaussianx documentation

gaussianx is a JAX library for deterministic Gaussian and non-Gaussian variational physics. It covers bosonic, fermionic, spin, lattice gauge, polaron, and impurity models.

Start with the [Introduction to Methods](user_guide/introduction.md) to see what `gaussianx` solves, open the [Quickstart notebook](user_guide/quickstart.ipynb) to run code, or browse paper reproductions under [Benchmarks](benchmarks/index.md).

<div class="doc-gallery" markdown="1">
<div class="doc-card" markdown="1">
<div class="doc-card-img" markdown="1">

[![2D Hubbard-Holstein NGSED phase diagram](assets/benchmarks/wang_2020_ngsed/repro_fig2_hh_phase_diagram.webp)](benchmarks/electron_phonon/wang_2020_ngsed.md)

</div>
<div class="doc-card-body" markdown="1">

**2D Hubbard–Holstein NGSED:** CDW–AFM phase diagram, pairing peak, and screening on a 10-site cluster ($D_e = 63{,}504$). [View benchmark](benchmarks/electron_phonon/wang_2020_ngsed.md)

</div>
</div>
<div class="doc-card" markdown="1">
<div class="doc-card-img" markdown="1">

[![Multi-Gaussian bosonic AD-TDVP](assets/benchmarks/lcgs/repro_fig1_boson_tdvp.webp)](benchmarks/lcgs/gaussian_superpositions.md)

</div>
<div class="doc-card-body" markdown="1">

**Multi-Gaussian bosonic AD-TDVP:** Kerr cat revivals and Bose–Hubbard dimer fidelity against exact Fock ED. [View benchmark](benchmarks/lcgs/gaussian_superpositions.md)

</div>
</div>
<div class="doc-card" markdown="1">
<div class="doc-card-img" markdown="1">

[![1+1D U(1) lattice gauge theory string breaking](assets/benchmarks/sala_2018_lgt/repro_fig2_3_u1_dynamics.webp)](benchmarks/lgt/sala_2018_lgt.md)

</div>
<div class="doc-card-body" markdown="1">

**1+1D $\mathrm{U}(1)$ lattice gauge theory:** Real-time string breaking after exact Gauss-law elimination. [View benchmark](benchmarks/lgt/sala_2018_lgt.md)

</div>
</div>
<div class="doc-card" markdown="1">
<div class="doc-card-img" markdown="1">

[![3D Bose polaron phase map and quasiparticle weight](assets/benchmarks/christianen_bose_polaron/repro_2108_fig6_lics_z.webp)](benchmarks/polarons/christianen_bose_polaron.md)

</div>
<div class="doc-card-body" markdown="1">

**3D Bose polaron:** Quasiparticle weight $Z$, critical coupling contour $a^*(n_0)$, and beyond-mean-field energy shift. [View benchmark](benchmarks/polarons/christianen_bose_polaron.md)

</div>
</div>
</div>

## Navigation

- **[Introduction to Methods](user_guide/introduction.md):** Entry-level guide to Gaussian states, non-Gaussian frames, LCGS, Wigner phase space, hybrid NGSED/NGSMPS, and which problems `gaussianx` solves.
- **[Quickstart](user_guide/quickstart.ipynb)** *(notebook)*: Install gaussianx, build an `OperatorSum` Hamiltonian, run `GroundState`, `FreeEnergy`, and `RealTime`, check small systems against `gaussianx.fock`, and save checkpoints.
- **[Architecture](user_guide/architecture.md):** How the five package layers fit together and what AST tests check.
- **[Writing a New Model](user_guide/new_model.ipynb)** *(notebook)*: Define a Hamiltonian, implement the manifold protocol or `tangent_geometry()`, and test against exact Fock ED.
- **[Gaussian Superpositions (LCGS)](user_guide/lcgs.ipynb)** *(notebook)*: Linear combinations, symmetry projections, thermal mixtures, exact energy variance, and bosonic multi-Gaussian TDVP.
- **[Non-Gaussian MPS (`[tn]`)](user_guide/ngsmps.ipynb)** *(notebook)*: The `MatterBackend` contract, `ExactMatterBackend`, the thin `quimb` bridge (`QuimbMPSBackend`, `build_mpo`/`solve_dmrg2`, 2-site TDVP, Fishman–White Givens compression, nonlocal NGSMPS), and external ED adapters.
- **[Reproducible Experiments](user_guide/experiments.ipynb)** *(notebook)*: Typed configs, SHA-256 run directories, checkpoints, `cache_or_run`, and `tyro` CLIs.
- **[Notation](notation.md):** Basis orderings ($R=(x,p)^T$, $C=(c,c^\dagger)^T$, spin order $(\downarrow,\uparrow)$), covariance signs, and entropy units.
- **[Benchmarks](benchmarks/index.md):** One-to-one comparisons of published figures and tables against gaussianx reproductions.
- **[API Reference](reference/gaussianx/index.md):** Module reference built directly from `src/gaussianx/` docstrings.

## Package architecture

<div class="doc-figure" markdown="1">
<div class="doc-figure-canvas" markdown="1">

![gaussianx five-layer dependency architecture](assets/architecture/layers_dag.svg)

</div>
<div class="doc-figure-caption" markdown="1">

Five-layer package graph checked by AST import tests. Core packages depend only on JAX and `fermix>=0.2.0`. Optional leaf adapters (`gaussianx.tn`, `gaussianx.ed`) keep `quimb`, `netket`, and `quspin` out of core imports. See [Architecture](user_guide/architecture.md) for layer rules and design details.

</div>
</div>

## Building the documentation locally

Build and preview the docs site from the repository root:

```sh
uv pip install -e '.[docs]'
.venv/bin/mkdocs serve --watch src
```

See [AGENTS.md](https://github.com/LionSR/gaussianx/blob/main/AGENTS.md) for package-layer rules, PyTree contracts, smooth-AD guidelines, and test commands.
