# Open problems

Questions on which published theories or experiments disagree. Each page states the dispute, what we can calculate today, and what would settle it. Contributions are welcome.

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

## Problems

- [Missing squeezing and spin in large quantum simulators](spin_motion_squeezing.md)
- [Can an empty cavity strengthen superconductivity?](cavity_competing_orders.md)
- [Bose polarons at strong coupling and finite temperature](finite_t_bose_polaron.md)
- [Superconductivity or phase separation from lattice vibrations](ssh_holstein_pump_and_ps.md)
