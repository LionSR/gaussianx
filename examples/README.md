# gaussianx examples

Short self-contained scripts illustrating core gaussianx workflows. Every script runs on CPU in a few seconds using only the core package.

## Running the scripts

From the repository root with Python 3.12 or newer:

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

## Foundations

- **[Oscillator](oscillator.py):** Gaussian ground state of a harmonic oscillator matching the exact position variance $\langle x^2 \rangle$ and ground-state energy.
- **[Hubbard dimer](hubbard.py):** Stationary Slater determinant energy compared against exact doubles variance on a 2-site Hubbard dimer.
- **[Moving frame](moving_frame.py):** Conditional Lang–Firsov displacement generating position–occupation correlations at fixed entropy.

## Composable library workflows

- **[OperatorSum and drivers](operator_sum_and_drivers.py):** Compose interacting fermionic and bosonic Hamiltonians from `gaussianx.lattice` and `gaussianx.operator` words, solve ground states with `GroundState(solver="riemannian_bb")` and imaginary time, linearize tangent excitations, and run a symplectic GL4 quench.
- **[Non-Kähler TDVP and symplectic GL4](non_kahler_tdvp.py):** Compare symplectic GL4 against RK4 energy conservation, then evolve a spin chain under Lagrangian TDVP, conserved-energy projection, and Berry phase tracking.
- **[Spin Cartan and QSK](spin_cartan_qsk.py):** Optimize product and Cartan-entangled generalized coherent states (`ChartBState` Schur solver) on a 6-spin quantum Sherrington–Kirkpatrick instance against exact diagonalization, and compute exact Rényi-2 entanglement.
- **[Bose–Hubbard spectra](bose_hubbard_spectra.py):** Solve a fixed-density 1D Bose–Hubbard ring with both $O(N)$ `BlochBosonGaussian` and real-space `BosonGaussian`, then extract the Bogoliubov excitation spectrum.
- **[Parity impurity, Cayley–BB, and checkpointing](parity_and_lgt.py):** Solve a parity-decoupled Kondo chain with pure-JAX Riemannian Cayley–BB, verify symplectic GL4 purity and energy conservation under a quench, and serialize the PyTree with `equinox.tree_serialise_leaves`.
