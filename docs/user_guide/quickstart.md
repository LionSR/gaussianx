# Quickstart

FlowNGS is a deterministic Gaussian and non-Gaussian variational physics library in JAX. Every calculation separates **five independent dimensions**:

1. **Physical system** (`flowngs.lattice`, `flowngs.quadrature`, `flowngs.operator`)
2. **Variational manifold** (`flowngs.vqs`, `flowngs.transformations`)
3. **Physical question** (`flowngs.driver`, `flowngs.observable`)
4. **Evaluation kernel** (`flowngs.gaussian`, `flowngs.group`, `flowngs.operator.contraction`)
5. **Numerical solver** (`flowngs.dynamics`, `flowngs.minimizers`, `flowngs.solvers`, `flowngs.geometry`)

## Installation

FlowNGS requires Python 3.12+ and a pure-JAX core (no SciPy, C++ compiler, or MPI dependency):

```sh
uv venv --python 3.12
uv pip install -e .
```

Optional extras: `.[test]`, `.[solvers]` (Diffrax), `.[pfaffian]` (Fermix), `.[figures]`, `.[benchmarks]`, `.[docs]`.

## First calculation: build an interacting model, relax, evolve symplectically, checkpoint

Always enable 64-bit precision (`with jax.enable_x64():`) for variational and spectral calculations:

```python
import jax
import jax.numpy as jnp
import flowngs as ng

with jax.enable_x64():
    # 1. Periodic lattice and structured OperatorSum Hamiltonian (zero custom energy code!)
    lat = ng.lattice.PeriodicLattice.chain(8)
    t_mat = lat.hopping_matrix(t=1.0)
    V_mat = 1.5 * lat.adjacency_matrix()
    H = (
        ng.operator.fermion_quadratic_word(t_mat)
        + ng.operator.fermion_density_density_word(V_mat)
    )

    # 2. Pure fermionic Gaussian initial state (half-filled Fermi sea)
    init = ng.vqs.FermionGaussian.fermi_sea(t_mat, n_occ=4)

    # 3. Pure-JAX Riemannian Cayley-BB ground state (jit + vmap compatible)
    sol = ng.minimizers.fermion_cayley_bb(H, init, normal_only=True, tol=1e-10)
    print(f"E0 = {float(sol.value):.8f}, converged = {bool(sol.converged)}")

    # 4. Real-time quench with 4th-order symplectic Gauss-Legendre integrator
    H_quench = ng.operator.fermion_quadratic_word(t_mat)
    final, energies = ng.driver.RealTime(
        H_quench, sol.x, dt=0.05, integrator="gl4"
    ).trajectory(100, lambda st, op, _: st.expect(op), stride=5)

    # 5. Checkpointing any FlowNGS PyTree directly with Equinox (already a dependency)
    import equinox as eqx
    eqx.tree_serialise_leaves("ground_state.eqx", sol.x)
    restored = eqx.tree_deserialise_leaves("ground_state.eqx", init)
```

## Choosing a variational state & solver

| Problem | State (`flowngs.vqs` / `transformations`) | Recommended solver |
|---|---|---|
| Pure / thermal bosons | `Coherent`, `BosonGaussian`, `BlochBosonGaussian` | `driver.GroundState`, `driver.FreeEnergy`, `models.bose_hubbard` |
| Pure / thermal fermions | `FermionGaussian`, `SpinSlater` | `minimizers.fermion_cayley_bb`, `minimizers.grassmann_rcg`, `driver.FreeEnergy` |
| Spins & Cartan entanglers | `SpinCoherent`, `SUnCoherent`, `ClusterState`, `NonGaussian(..., CartanPhase)` | `geometry.spin_cartan` / `models.qsk`, `minimizers.lbfgs` |
| Non-Kähler real-time TDVP | Any state with `tangent_geometry()` | `driver.RealTime(..., principle="lagrangian"\|"mclachlan"\|"kahlerized", conserve=..., track_phase=True)` |
| Parity-decoupled impurities & LGT | `SpinParityDecoupling`, `AndersonParity`, `BosonParityDecoupling`, `GaussLawElimination1D` | `minimizers.fermion_cayley_bb`, `driver.RealTime(..., integrator="gl4")` |
| Coupled exact matter + phonons | `ExactKet` + `WeylLangFirsov` | `models.ngsed.solve_ngsed_ground`, `evolve_td_ngsed` |
