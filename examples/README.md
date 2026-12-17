# gaussianx examples

From the repository root with Python 3.12+ and the core package installed:

```sh
uv pip install -e .
.venv/bin/python -B examples/oscillator.py
.venv/bin/python -B examples/hubbard.py
.venv/bin/python -B examples/moving_frame.py
.venv/bin/python -B examples/operator_sum_and_drivers.py
.venv/bin/python -B examples/non_kahler_tdvp.py
.venv/bin/python -B examples/spin_cartan_qsk.py
.venv/bin/python -B examples/bose_hubbard_spectra.py
.venv/bin/python -B examples/parity_and_lgt.py
```

### Foundations
- [Oscillator](oscillator.py): Gaussian ground state of a harmonic oscillator matching exact $\langle x^2\rangle$ and energy.
- [Hubbard dimer](hubbard.py): Stationary Slater determinant energy vs doubles variance on a 2-site Hubbard dimer.
- [Moving frame](moving_frame.py): Conditional Lang–Firsov displacement creating position–occupation correlations at fixed entropy.

### Composable Library Workflows
- [OperatorSum & Drivers](operator_sum_and_drivers.py): Compose interacting fermionic and bosonic Hamiltonians from `gaussianx.lattice` + `gaussianx.operator` words, solve with `GroundState(solver="riemannian_bb")` / imaginary time, linearize tangent excitations, and quench with symplectic GL4.
- [Non-Kähler TDVP & Symplectic GL4](non_kahler_tdvp.py): Compare symplectic GL4 vs RK4 energy conservation, and evolve a spin chain with Lagrangian TDVP, conserved-energy projection, and Berry phase tracking.
- [Spin Cartan & QSK](spin_cartan_qsk.py): Optimize product and Cartan-entangled GCS states (`ChartBState` Schur solver) on a 6-spin QSK sample against exact diagonalization, and compute exact Rényi-2 entanglement.
- [Bose–Hubbard Spectra](bose_hubbard_spectra.py): Solve a fixed-density 1D Bose–Hubbard ring via both $O(N)$ Bloch Gaussian and real-space `BosonGaussian`, then extract the Bogoliubov excitation spectrum.
- [Parity Impurity, Cayley-BB & Checkpointing](parity_and_lgt.py): Solve a parity-decoupled Kondo chain with pure-JAX Riemannian Cayley–BB, verify symplectic GL4 purity & energy conservation under a quench, and checkpoint the PyTree with `equinox.tree_serialise_leaves`.
