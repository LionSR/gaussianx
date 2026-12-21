# Open problems

Unresolved physical controversies formulated as reproducible, falsifiable benchmarks in `gaussianx`. Unlike [Benchmarks](../benchmarks/index.md) (reproductions of published theory) and [Experiments](../benchmarks/experiments/index.md) (comparisons with published measurements), each page here fixes a contested Hamiltonian or measured dataset, specifies discriminating observables and mandatory failure checks, lists existing local baselines alongside missing library kernels, and invites independent theory or experimental submissions under the [reproduction protocol](../benchmarks/protocol.md).

## Scope and publication boundary

- **Public problem pages** define the disputed claim, fixed benchmark target, falsification criteria, mandatory null/failure checks, current baselines, and external contribution format.
- **Unpublished discoveries** (new mechanisms, optimized control schedules, or full phase diagrams intended for standalone preprints) remain out of the public result tables until their corresponding preprints are posted, at which point they merge cleanly into the same comparison ledger.

## Required structure for each problem page

Every page follows the verification standards in the [reproduction protocol](../benchmarks/protocol.md) and contains eight fixed sections:

1. **Disputed claim:** Explicit competing positions tied to verified arXiv identifiers, journal citations, figures, or equations.
2. **Fixed benchmark target:** Exact Hamiltonian, conventions, boundary conditions, units ($\hbar = k_B = 1$ unless comparing directly to experimental Hz/MHz/dB), and fixed parameter grid or measured dataset.
3. **Discriminating observables and falsification criteria:** Quantitative metrics that separate the competing interpretations without post-hoc retuning.
4. **Mandatory null and failure checks:** Exact-submanifold identities, thermodynamic/electromagnetic sum rules, or exact small-system benchmarks that any candidate solver must pass—and inputs on which an invalid approximation must fail.
5. **Existing `gaussianx` baselines and required kernels:** Local runs already saved in the repository, explicit convergence/variance checks, and an explicit accounting of what works today versus what requires new library kernels.
6. **Known pitfalls and confounding artifacts:** Methodological failure modes (variational traps, basis cutoffs, ensemble choice, gauge/stiffness artifacts, optical inversion assumptions) that any proposed resolution must rule out.
7. **Starter workflow and external submissions:** Planned `gaussianx.experiment` driver layout and how independent solvers (QMC, DMRG, ED, or experimental tables) enter the shared comparison table.
8. **Fact-check log:** Independent verification notes against external literature and local repository files.

## Open problems index

| Problem | Status | Primary physics focus | Committed baselines on disk |
|---|---|---|---|
| [Finite-range squeezing & 2D Dicke spin–motion dynamics](spin_motion_squeezing.md) | `open` | 2D dipolar Rydberg squeezing variance budget and 60–100 ion nonuniform Dicke spin–motion dynamics | `benchmarks/nonuniform_dicke/` |
| [Dark-cavity control of competing orders](cavity_competing_orders.md) | `open` | Passive-cavity no-go boundary, irreducible superfluid stiffness, and competing CDW/SC order | `benchmarks/cavity_qed/`, `benchmarks/cavity_ferroelectric/`, `benchmarks/coexistence/`, `benchmarks/reuse/` |
| [Strong-coupling and finite-temperature Bose polarons](finite_t_bose_polaron.md) | `open` | Injection vs. ejection spectra across $T_c$, Efimov/trimer hybridization, and thermal narrowing | `benchmarks/bose_polaron/` |
| [Holstein/SSH–Hubbard phase separation and THz pumping](ssh_holstein_pump_and_ps.md) | `open` | Phase separation vs. superconductivity and transverse-Meissner / optical criteria for light-induced pairing | `benchmarks/ngsmps/`, `benchmarks/ngsed/`, `benchmarks/coexistence/`, `benchmarks/domains/` |
