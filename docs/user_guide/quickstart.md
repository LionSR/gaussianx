# Quickstart

gaussianx is a JAX library for deterministic Gaussian and non-Gaussian variational calculations. Each calculation separates five components:

1. Physical system (`gaussianx.lattice`, `gaussianx.quadrature`, `gaussianx.operator`)
2. Variational manifold (`gaussianx.vqs`, `gaussianx.transformations`)
3. Physical question (`gaussianx.driver`, `gaussianx.observable`)
4. Evaluation kernel (`gaussianx.gaussian`, `gaussianx.group`, `gaussianx.operator.contraction`)
5. Numerical solver (`gaussianx.dynamics`, `gaussianx.minimizers`, `gaussianx.solvers`, `gaussianx.geometry`)

## Installation

gaussianx requires Python 3.12 or newer. The core package requires no SciPy, C++ compiler, or MPI installation:

```sh
uv venv --python 3.12
uv pip install -e .
```

Optional extras: `.[test]`, `.[solvers]` (Diffrax), `.[tn]` (quimb/cotengra), `.[figures]`, `.[benchmarks]`, `.[docs]`.

## First calculation: ground state, quench, and checkpointing

Enable 64-bit precision with `with jax.enable_x64():` for variational optimization and spectral calculations:

```python
import jax
import gaussianx as ng

with jax.enable_x64():
    # 1. Periodic lattice and structured OperatorSum Hamiltonian
    lat = ng.lattice.PeriodicLattice.chain(8)
    t_mat = lat.hopping_matrix(t=1.0)
    V_mat = 1.5 * lat.adjacency_matrix()
    H = (
        ng.operator.fermion_quadratic_word(t_mat)
        + ng.operator.fermion_density_density_word(V_mat)
    )

    # 2. Pure fermionic Gaussian initial state (half-filled Fermi sea)
    init = ng.vqs.FermionGaussian.fermi_sea(t_mat, n_occ=4)

    # 3. Pure-JAX Riemannian Cayley-BB ground state (jit and vmap compatible)
    sol = ng.minimizers.fermion_cayley_bb(H, init, normal_only=True, tol=1e-10)
    print(f"E0 = {float(sol.value):.8f}, converged = {bool(sol.converged)}")

    # 4. Real-time quench with the 4th-order symplectic Gauss-Legendre integrator
    H_quench = ng.operator.fermion_quadratic_word(t_mat)
    final, energies = ng.driver.RealTime(
        H_quench, sol.x, dt=0.05, integrator="gl4"
    ).trajectory(100, lambda st, op, _: st.expect(op), stride=5)

    # 5. Checkpoint any gaussianx PyTree directly with Equinox
    import equinox as eqx
    eqx.tree_serialise_leaves("ground_state.eqx", sol.x)
    restored = eqx.tree_deserialise_leaves("ground_state.eqx", init)
```

## Choosing a variational state and solver

| Problem | State (`gaussianx.vqs`, `gaussianx.transformations`) | Solver |
|---|---|---|
| Pure or thermal bosons | `Coherent`, `BosonGaussian`, `BlochBosonGaussian` | `driver.GroundState`, `driver.FreeEnergy`, `models.bose_hubbard` |
| Pure or thermal fermions | `FermionGaussian`, `SpinSlater` | `minimizers.fermion_cayley_bb`, `minimizers.grassmann_rcg`, `driver.FreeEnergy` |
| Spins and Cartan entanglers | `SpinCoherent`, `SUnCoherent`, `ClusterState`, `NonGaussian(..., CartanPhase)` | `geometry.spin_cartan`, `models.qsk`, `minimizers.lbfgs` |
| Non-Kähler real-time TDVP | Any state implementing `tangent_geometry()` | `driver.RealTime(..., principle="lagrangian"\|"mclachlan"\|"kahlerized", conserve=..., track_phase=True)` |
| Parity-decoupled impurities and 1+1D LGT | `SpinParityDecoupling`, `AndersonParity`, `BosonParityDecoupling`, `GaussLawElimination1D` | `minimizers.fermion_cayley_bb`, `driver.RealTime(..., integrator="gl4")` |
| Coupled exact matter and phonons | `ExactKet` with `WeylLangFirsov` | `models.ngsed.solve_ngsed_ground`, `evolve_td_ngsed` |
