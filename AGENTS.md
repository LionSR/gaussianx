# AGENTS.md

Engineering invariants, scientific conventions, and verification commands for contributors and coding agents working in gaussianx (`src/gaussianx/`).

User-facing installation and examples live in [README.md](README.md). Mathematical symbols, basis orderings, and sign conventions live in [NOTATION.md](NOTATION.md).

## 1. Package layering and directory boundaries

Packages form a five-layer directed acyclic graph verified by AST inspection in [test/variational/test_library_contracts.py](test/variational/test_library_contracts.py). Keep all internal imports strictly downward and acyclic: `PACKAGE_ORDER` in that file fixes the order inside each layer. Import library modules at module level, except where `DEFERRED_IMPORTS` records a cycle, and import only public names from another package.

| Layer | Packages | Permitted internal imports |
|---|---|---|
| Layer 0 (math engines) | `dynamics`, `results`, `geometry` (including `manifolds`), `group`, `lattice`, `quadrature`, `gaussian` (including `canonical`, `fock_slater`) | Standard library, JAX, NumPy, `fermix`, and Layer 0 siblings only. Zero imports from `vqs`, `transformations`, `operator`, `driver`, `fock`, `observable`, `models`, `tn`, or `ed`. |
| Layer 1 (variational states and pullbacks) | `_state`, `_words` (operator words and their pullback), `transformations` (including `fock_unitary`), `vqs` (including `CanonicalSpinSlater`, `matter_backend`) | Layer 0 and Layer 1 (`vqs` may import `transformations`). Zero imports from `operator`, `driver`, `fock`, `observable`, `models`, `tn`, or `ed`, except the evaluator that `_words` imports inside a function. |
| Layer 2 (operators and contractions) | `operator` (`terms`, `contraction`, analytic Hamiltonians, `fock_hubbard`) | Layers 0–2. |
| Layer 3 (solvers, drivers, exact Fock, observables) | `solvers`, `minimizers/` (`lbfgs`, `riemannian`, `lcgs`), `driver/`, `fock/` (`spaces`, `compile`, `lift`, `solve`), `observable/`, `plotting` | Layers 0–3. `driver` must never import `fock`, `observable`, `models`, `tn`, or `ed`; `fock` must never import `driver`, `observable`, `models`, `tn`, or `ed`; `observable` must never import `models`, `tn`, or `ed`. |
| Layer 4 (specialized models and workflows) | `models.*` (including `models/ising.py`), `experiment/`, `reference/` | Layers 0–4. |
| Optional leaf adapters | `tn/` (`[tn]` Quimb), `ed/` (`[quspin]` QuSpin) | Optional extras with deferred third-party imports; the rest of `gaussianx` never imports them. `tn` must never import `driver`, `models`, `observable`, or `ed`; `ed` must never import `driver`, `observable`, `models`, or `tn`. |

Directory roles:

- **`src/gaussianx/`:** Reusable library code. When a physics kernel, solver, observable, or analysis helper written for a benchmark applies across models or papers, move it into `src/gaussianx/` and import it from the benchmark to avoid duplication.
- **`benchmarks/`:** Reproductions of published calculations that test the library, sweep scripts, CSV datasets, and figures. Benchmarks are internal reproduction code; neither `src/gaussianx/` nor `test/` may import from `benchmarks/`. Comparisons with experiments, which depend on many theories and assumptions, go to [LionSR/physics](https://github.com/LionSR/physics) (`reproductions/`), with general code moved into `src/gaussianx/`.
- **`examples/`:** Short teaching scripts that finish in seconds on CPU.
- **`test/`:** Deterministic unit and contract tests with no network downloads and no benchmark imports.

## 2. Scientific and notation invariants

Every convention in [NOTATION.md](NOTATION.md) is part of the scientific API. Changing ordering, normalization, units, or signs requires updating `NOTATION.md` and adding a numerical test checking both conventions.

1. **Units and basis ordering:**
   - Set $\hbar = k_B = 1$. Mode counts $N_b$ and $N_f$ count physical modes; doubled vectors have trailing length $2N_b$ and $2N_f$.
   - Use blocked doubled vectors: $R = (x, p)^T$ with $[R_i, R_j] = 2i\sigma_{ij}$, $C = (c, c^\dagger)^T$, and $A = (a_1, a_2)^T$ with $\lbrace A_i, A_j\rbrace = 2\delta_{ij}$.
   - For spinful fermions, order all $\downarrow$ orbitals before all $\uparrow$ orbitals before Nambu doubling.
   - Batch axes precede trailing mode axes.
   - Entropy defaults to nats ($\mathcal{P} = \mathrm{tr}\thinspace\rho^2$, $S_2 = -\ln\mathcal{P}$); support `units="bits"` when comparing with base-2 literature.
2. **Expectation values and sectors:**
   - `state.expect(H)` returns the total energy of the system. State explicitly in benchmark logs and tables whether reported values are total, per site, or shifted.
   - Pure Gaussian states satisfy $\Gamma_b \sigma \Gamma_b = \sigma$ and $\Gamma_m^2 = -I$; never impose purity on a thermal physical block. Pass pure inputs to ground-state flows and strictly mixed inputs to finite-temperature free-energy flows (`FreeEnergy`).
   - Do not mix states of different constraints: a state found at a fixed filling (`branch.root`, `sublattice.solve_at_filling`) is stationary only together with its chemical potential, and a flow that keeps the filling (`holstein.flow`) determines the chemical potential itself.
3. **Phases and moving frames:**
   - Never infer a global phase from a covariance matrix alone. Phase-resolved overlaps use explicit ket states (`BosonKet`, `SlaterKet`, `HFBKet`), oriented Slater orbitals, bipartite pair blocks, or exact metaplectic lifts (`gaussian.metaplectic`).
   - A time-dependent unitary requires its moving-frame connection $O = U_S^{-1}\partial U_S$; differentiating the energy alone omits the connection term. `operator.InFrame(H, U)` represents a fixed frame and requires explicit connection handling for moving-frame real-time dynamics.
   - `ConditionalWeyl` provides two-quadrature conditional displacement for Hamiltonian real time; never fabricate missing conjugate coordinates for momentum-only gates (`LangFirsov`).
4. **Verification of claims:**
   - Check theorem statements, parameter regimes, counts, paper titles, arXiv identifiers, and numerical results directly against source files or freshly executed runs.
   - Distinguish analytical identities from numerical or variational approximations. A thermal Gibbs state and a Rényi-2 optimum at the same inverse temperature are generally distinct states.
   - A comparison must be able to fail: never build a reference from the run it tests, count two evaluations of one formula as agreement, or drop computed data that disagree. The [independent audit](https://sirui-lu.com/gaussianx/benchmarks/protocol/#independent-audit) lists the checks.
   - For benchmark differences, use the [reproduction protocol](https://sirui-lu.com/gaussianx/benchmarks/protocol/). Keep the stated settings as a baseline, try alternatives supported by the paper where useful, and distinguish inferred settings from open questions.
   - In benchmark code, call `.checked()` on every `SolveResult`, or, when a run is capped on purpose, store its `converged` flag or residual in the same row as the number.

## 3. JAX, PyTree, and numerical rules

### PyTrees and state contracts

- Variational states, transformations, and Hamiltonians are immutable `@jax.tree_util.register_dataclass` frozen dataclasses (`slots=True, eq=False` where appropriate).
- Dynamic numerical parameters are JAX array leaves; discrete configuration (`N`, `sector`, `kind`, flags) uses `field(metadata={"static": True})`.
- Access and update fields by name using `copy.replace(state, **params)` to preserve unchanged buffers without copies; avoid indexing states by flat offsets or tuple positions.
- `n_parameters` counts stored scalar entries (a complex entry counts once) and may exceed the number of independent tangent directions.
- Drivers return new states and never mutate inputs.

### Precision, devices, and dependencies

- Never call `jax.config.update("jax_enable_x64", True)` or select a device at module import time. Scope 64-bit precision at call sites with `with jax.enable_x64():`.
- Support CPU, CUDA, and ROCm backends: check `jax.default_backend() == "gpu"` so the same code runs across CUDA and ROCm, and accept `JAX_PLATFORMS` in `("cuda", "rocm", "gpu", "cpu")`. Three things run on a CPU and fail on a GPU: `jnp.linalg.eigh` of an exactly zero matrix can return NaN eigenvalues (call `geometry.eigh` where the matrix can vanish); convolutions, including `jnp.convolve`, fail on Volta and older GPUs, which cuDNN 9.11 dropped; and host callbacks (`solvers.host`) need a CPU device next to the GPU (`JAX_PLATFORMS=cuda,cpu`).
- Reuse JAX stdlib (`jax.scipy.linalg`, `jax.scipy.special`, `jax.lax`) and the core and optional dependencies declared in [pyproject.toml](pyproject.toml) (among them `fermix`, `optax`, `optimistix`, `lineax`, `diffrax`, `quimb`, and `lrux`) before implementing any new numerical kernel, root finder, linear solver, optimizer, ODE stepper, or PyTree helper. Reuse Layer 0–3 primitives (`lattice`, `quadrature`, `geometry`, `minimizers`, `operator.contraction`, `observable.entanglement`, `observable.response`, `gaussian.metaplectic`).
- Tensor-network workflows (`gaussianx.tn`, `[tn]` extra) bridge directly to `quimb.tensor` (`MatrixProductState`, `MatrixProductOperator`, `DMRG2`, `compress`, `gate_split`); never reimplement generic MPS/MPO containers or DMRG solvers inside `gaussianx`. Only keep `gaussianx`-specific bridge layers (`sites`, `OperatorSum -> quimb MPO`, long-range `tdvp2_step`, Fishman–White Gaussian-to-MPS initialization, and non-Gaussian pullback/NGSMPS engines).
- On a GPU, XLA runs `x.at[i].set(v)` and `x.at[i].multiply(v)` with a complex128 `x` as a loop over the entries, about 13 µs each. With many indices, or under `jax.vmap`, use `add` on zeros, `jnp.where`, or a gather.

### Smooth differentiation, compiled loops, and memory

- Avoid $1/(s_i - s_j)$ and $\sqrt{0}$ gradient singularities by using `geometry.tangent.safe_svd`, Daleckii–Krein `symmetric_function`, Golub–Pereyra masked solves, polynomial `z.real**2 + z.imag**2`, and $O(n^2)$-memory reverse-AD `gaussian.pfaffian.pf_and_adjugate`.
- Do not write a time-evolution loop in a model or benchmark. Use `driver` for variational states, `fock.evolve` for a constant Hamiltonian in Fock space, and `dynamics.record_steps` for a custom step, non-uniform output times, or noise.
- A public function whose `lax.cond`, `scan`, or `while_loop` bodies are closures recompiles on every call outside `jit`. Decorate it with `jax.jit`.
- Write core minimizers and evolution loops (`minimizers.LBFGS`, `minimizers.riemannian_armijo`, the `minimizers.lcgs` minimizers, `models.qsk.optimize_chart_b`, `dynamics.record_steps`) with `jax.lax.while_loop` or `jax.lax.scan` and zero Python host-sync loops so callers can compose `jax.jit` and `jax.vmap`.
- Manifold updates must preserve physical symmetries (particle–hole symmetry $\tau_x \Omega^* \tau_x = +\Omega$ and $G + \tau_x G^* \tau_x = I$ for paired fermions; symplectic purity $\Gamma_b \sigma \Gamma_b = \sigma$ via closed-form geodesic retractions for bosons) and guard Armijo steps with `isfinite` checks so GPU floating-point rounding cannot violate variational bounds.
- `solver.run(..., donate=True)` is opt-in for exclusively owned states. Never donate leaves shared with another live state or Hamiltonian. Real imaginary-time trajectories should remain real for real inputs and couplings; complex dynamics may promote. Use `benchmarks/methods/memory.py` to audit staging and transfers, keeping in mind that XLA compiler byte counts report static buffer estimates and differ from runtime allocator peaks or vendor-library traces.
- Inspect convergence flags returned by `observable.response.implicit_jvp(F, x, p, dp)`: a small linear residual does not bound derivative error near a singular root or phase transition.

## 4. Documentation, docstrings, and figures

Use plain titles and direct technical prose in the README, guides, tutorials, and figures. Name the subject directly and avoid rhetorical questions, conversational prompts, mannered phrasing, and repeated explanations.

GitHub looks for formulas in a Markdown file after Markdown has removed every backslash before punctuation. Write `\thinspace`, `\lbrace`, and `\Vert` instead of `\,`, `\{`, and `\|`, put a percent sign outside of the formula, and begin a formula after a space or `(`. `docs/src/formulas.test.ts` states the other rules and checks every file.

### API docstrings (`Griffe` and KaTeX)

- Use raw strings (`r"""..."""`) in NumPy-style docstrings under `src/gaussianx/` with LaTeX math (`$...$` inline, `$$...$$` display) for mathematical expressions. Avoid `\operatorname{...}` and `\bm{...}` (use `\mathrm{...}` and `\mathbf{...}`), and keep `$...$` out of Markdown headings.
- Insert a blank line before Markdown bullet lists (`- ...`) so Markdown parses list blocks properly.
- Keep zero Python `SyntaxWarning`s: `python3 -W error -m py_compile` must pass on every source file.
- The API reference discovers public modules from `src/gaussianx/`. A completed benchmark adds its record under `docs/benchmarks/<topic>/` without editing any shared list ([Add a paper](docs/CONTRIBUTING.md#add-a-paper)).
- Follow the [reproduction principles](https://sirui-lu.com/gaussianx/benchmarks/protocol/#principles) and [benchmark authoring guide](docs/CONTRIBUTING.md#benchmark-pages). Record each claim against the paper's own references, and reuse the shared data, tags, and templates for the ledger, queue, and website.
- Before a reproduction is merged, and again when its claims or data change, have it [audited](https://sirui-lu.com/gaussianx/benchmarks/protocol/#independent-audit) by a person or agent that did not write the code or record. The auditor does not edit any files; paste the returned `audit` block into the record and never refresh its digest without running a new audit.

### Figures (`gaussianx.plotting`)

- Wrap Matplotlib calls in `with ng.plotting.style():`, use `ng.plotting.signed_colors()` for signed fields, and export every figure with `ng.plotting.savefig(fig, path, webp=...)`, which writes a timestamp-free PDF and, when `webp` is given, the WebP asset for the docs. Do not call `fig.savefig` or `render_webp` directly for a PDF or WebP figure.
- Render every new or modified PDF to PNG (`pdftoppm -png -r 150`) and visually inspect legends, insets, axis limits, labels, and overlaps before committing.

### Experiments and HPC sweeps (`gaussianx.experiment`)

- Write new simulation drivers and HPC parameter sweeps with `gaussianx.experiment`: declare typed parameters as `Config` / `Choice` structs (excluding hardware settings via `Resources` and continuation counters via an `identity` property), store outputs in content-addressed `Run` directories via `cache_or_run`, run a grid of configs with `sweep`, and expose entry points through `run_cli` / `subcommand_cli` (`tyro`) for typed parameter validation and deterministic directory naming. A script for the data files of a paper declares, for each file, its configs and the function that evaluates their finished runs, and passes this dictionary to `make_files`, which provides the stages `run`, `collect` and `plot` and the options `--figures`, `--shard` and `--workers`. To draw the figures from these files, pass `partial(draw_figures, FIGURES, ...)` as the argument `plot` of `make_files`, where `FIGURES` maps the name of each figure to its function and its files.
- Save results in two formats. A table or curve is a CSV file (UTF-8, LF, one header row) written with `write_rows`. A multi-dimensional array is a NetCDF4 file (`.nc`) written with `write_arrays` from an `xarray.Dataset` with named dimensions, coordinate values, and units in `attrs`; complex variables are stored as `name_re` and `name_im`. Do not write new `.npz` files, and convert existing ones only when rerunning their benchmark. Keep each committed data file under 10 MB; archive larger data externally and record the DOI and checksum.
- Commit a figure only when its result changes, since every regenerated PDF or WebP is stored in full in the history.
- Keep `tyro`, `pandas`, and `xarray` optional (`[benchmarks]` extra) via lazy imports in library code; inspect sweeps from the terminal with `python -m gaussianx.experiment {list,show,table}`.

### Running benchmarks (profile first, then scale)

- **Time a small instance before scaling a stage.** Check that the kernel compiles once, is batched with `jax.vmap` / `jax.lax.scan` over trajectories, parameter points, and random starts, and neither loops in Python nor recompiles per parameter point. Fix the code before requesting more cores.
- **Share compiled programs between processes.** When many processes run the same program, set `JAX_COMPILATION_CACHE_DIR` to a common directory: each process still traces, but only the first one compiles.
- **Put general speedups in the library.** A faster kernel, a better algorithm, or a compile-once batched evaluation belongs in `src/gaussianx/` at the lowest layer where it is reusable, extends an existing primitive instead of duplicating it, and comes with a test. Only per-figure choices (job splitting, grids, sample counts) stay in the benchmark script; do not add a fast path that serves a single figure.
- **Declare a scan once.** A benchmark declares its `Config` and grid of configs once and uses `gaussianx.experiment.sweep(grid, compute)`, or `make_files`, which calls it, as its sole scan loop: every point is cached under its identity digest and computed once, so scripts should not implement custom stage caches, per-point checkpoint files, worker pools, or `--force` flags. `shard=(i, n)` selects the points whose digest is `i` modulo `n`, so task `i` of a Slurm job array runs `script.py --shard $SLURM_ARRAY_TASK_ID n` into a shared run root, and the same script runs unchanged on a laptop or a GPU. On one node, `workers=k` computes the shard with `k` spawned single-thread processes, each of which takes the next point when it is free, in place of a hand-written process pool; `gaussianx.experiment.process_map(fn, *iterables, workers=k)` does the same for calls that are not configs. A long evolution for a single point runs in chunks through `Run.trajectory(driver, n_steps, observe)` and a long solve through `Run.checkpointed(init, advance, finished)`; both save after each chunk and resume bit for bit (`minimizers.lbfgs(..., keep_state=True)` carries the L-BFGS memory across chunks); scripts should not implement custom checkpoint formats or resume flags. Cost-only knobs (batch size, workers, checkpoint cadence) go in `Resources`; tables come from `records(runs)` and arrays from `stacked(runs)`, not from hand-written merge code.
- **Look a reference up before computing it.** Exact levels, Monte Carlo curves and other reference results of finite lattices are shared in one library with one key per physical problem. `ed.exact(problem)`, `ed.ftlm(problem)` for thermodynamics beyond full diagonalization, and `reference.lookup(problem, method)` read what any earlier run stored, and `reference.save` adds the result of another method. Do not write a new exact diagonalization or a private cache for a lattice model; add missing problems to `benchmarks/methods/reference_library.py`.
- **Match the job layout to the kernel.** `benchmarks/methods/cores.py` times generic kernels as threads, as separate processes, and as `jax.shard_map` devices. Measured on 48- and 72-core x86 nodes and V100/P100 GPUs with JAX 0.12 (December 2026): threads speed up large dense matmul (up to 25×) and matrix-free contractions (5–7×), dense `eigh` by at most 3.5×, and batched small kernels, scans, and Lanczos not at all; a node full of independent single-thread processes runs batched small kernels at 65–99% efficiency but memory-bound kernels at 16–45%; `shard_map` scales across GPUs (1.76× on two) but gives no speedup across CPU devices for a single kernel, while independent minimizations split by `minimizers.over_starts` across forced host devices ran 7× faster on 8 of them. A sweep of small problems therefore takes one single-thread process per shard, and large dense kernels take a few threaded workers or a GPU.
- **Report measurements.** Give wall time before and after a code change on the same instance, and the agreement of the results to roundoff.
- **Run long computations as batch jobs.** Anything beyond about a minute of wall time (benchmark stages, sweeps, exact diagonalization, slow test runs) goes to a cluster through the scheduler, never to a workstation or a login node. Job scripts and cluster paths stay out of the repository.
- **Request the cores a job uses.** Compare CPU time with elapsed time a few minutes into a job and resize the request; prefer several right-sized jobs to one oversized job. Do not cancel an advanced job unless a code or parameter change invalidates its result.

## 5. Verification commands

Run the checks that match what you changed. While working, run the test files that cover the change (`.venv/bin/python -m pytest -q test/<dir>/test_<name>.py`), once per change to the code. CI runs lint, the fast tier and the scripts in `examples/` on pull requests that touch code, the full suite on `main` and nightly, and the documentation checks on every pull request, so a local run of a whole tier is optional; if you run one, run it once, at the end.

```sh
# 1. Zero invalid escape sequences or SyntaxWarnings
.venv/bin/python -W error -m py_compile $(find src/gaussianx -name '*.py')

# 2. Lint (rules in pyproject.toml)
uvx ruff check src test examples benchmarks

# 3. Fast test tier, as run on pull requests (includes DAG, PyTree, and smooth-AD contracts).
#    Mark a test `@pytest.mark.slow` when it takes more than about ten seconds; main and the
#    nightly run include those.
.venv/bin/python -m pytest -q -m "not slow"

# 4. Adapters to quimb and QuSpin, after a change to `tn/` or `ed/`
#    (needs the `tn` and `quspin` extras; CI runs test/ed on pull requests, test/tn only nightly).
.venv/bin/python -m pytest -q test/tn test/ed

# 5. After a change to docs/, docstrings, benchmark data, or citation metadata (Node.js 26 LTS and uv)
npm ci --prefix docs
npm --prefix docs test
npm --prefix docs run check
npm --prefix docs run build

# 6. Optional, after a change to state donation or staging: memory check (CPU or GPU)
.venv/bin/python benchmarks/methods/memory.py
JAX_PLATFORMS=cuda .venv/bin/python benchmarks/methods/memory.py
```

## 6. Periodic architecture, unification, and HPC audits

At the end of every major wave of new models or benchmarks, run one structured cleanup pass to consolidate shared primitives:

1. **Unify the models:** Inspect `src/gaussianx/models/` for repeated mathematical primitives (manifold retractions, Cayley/geodesic steps, L-BFGS/Krylov loops, Ramsey overlap pipelines, recoil operators, symmetry projections) and for kernels that the [reuse rule](#precision-devices-and-dependencies) already covers. Hoist the shared ones into Layers 0–3.
2. **Empty the benchmarks of library code:** Apply the [directory roles](#1-package-layering-and-directory-boundaries) to Hamiltonian builders, analytical baselines, and correlation, conductance, and entropy post-processors.
3. **Match HPC hardware:** [Profile before scaling](#running-benchmarks-profile-first-then-scale) on the available hardware (CPU, V100/P100, MI300A). Cancel redundant or queue-blocked runs and route jobs to the fastest available hardware for their linear-algebra profile (dense $O(n^3)$ Pfaffians and large-batch QSK on GPU/APU; moderate-size parallel scans on idle multi-core CPU nodes).
4. **Keep every page self-contained and direct:** Audit user guides, benchmark pages, and API docstrings so each page states the physical system, ansatz, regime of validity, and comparison limits cleanly without promotional language.

## 7. Project scope

- Neural tensor networks (`FeedforwardTNS`) and Rényi VMC live in separate repositories. Cross-benchmarks compare matched Hamiltonians, boundary conditions, units, and observables without adding a runtime dependency.
- The table in [section 1](#1-package-layering-and-directory-boundaries) names the packages; the [API reference](https://sirui-lu.com/gaussianx/reference/gaussianx/) lists every module.

## 8. Citation and Agentic Publication Protocol

Citation metadata live in [CITATION.cff](CITATION.cff) (checked against `pyproject.toml`, `README.md`, and this section by `docs/src/citation.test.ts`).

```bibtex
@misc{lu2026gaussianx,
  author       = {Lu, Sirui},
  title        = {{gaussianx: Deterministic Gaussian and Non-Gaussian Variational Many-Body Physics in JAX}},
  year         = {2026},
  howpublished = {Software, version 0.1.0},
  url          = {https://github.com/LionSR/gaussianx},
  note         = {Documentation: https://sirui-lu.com/gaussianx/}
}
```

- **Reproduction records:** Cite the original paper (exact arXiv or APP revision) alongside the `gaussianx` record (`npm --prefix docs run cite -- [--json] <record>`, or `/citations/<slug>.{bib,json}` and `/citations/index.json`).
- **APP v1.1.0:** Under the [Agentic Publication Protocol](https://github.com/LionSR/AgenticPublicationProtocol/blob/main/PROTOCOL.md), this repository is `agent-readable` (`AGENTS.md` + `CLAUDE.md` pointing to `@AGENTS.md`). Per-record JSON exports include `(repo_url, tag, commit, tree)`, `digest`, and `data_files`; records may reference APP-listed papers via `papers[].app`.
