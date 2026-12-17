# Quickstart

gaussianx is a JAX library for deterministic Gaussian and non-Gaussian variational calculations. Each calculation separates five components:

1. Physical system (`gaussianx.lattice`, `gaussianx.quadrature`, `gaussianx.operator`)
2. Variational manifold (`gaussianx.vqs`, `gaussianx.transformations`)
3. Physical question (`gaussianx.driver`, `gaussianx.observable`, `gaussianx.fock`)
4. Evaluation kernel (`gaussianx.gaussian`, `gaussianx.group`, `gaussianx.operator.contraction`)
5. Numerical solver (`gaussianx.dynamics`, `gaussianx.minimizers`, `gaussianx.solvers`, `gaussianx.geometry`)

## Installation

gaussianx requires Python 3.12 or newer. The core package requires no SciPy, C++ compiler, or MPI installation:

```sh
uv venv --python 3.12
uv pip install -e .
```

Optional extras: `.[test]`, `.[solvers]` (Diffrax), `.[reference]` (pfapack), `.[tn]` (quimb/cotengra), `.[ed]` (NetKet), `.[quspin]` (QuSpin), `.[figures]`, `.[benchmarks]`, `.[docs]`.

## Ground state, finite-temperature free energy, and exact Fock cross-check

Enable 64-bit precision with `with jax.enable_x64():` for variational optimization, symplectic dynamics, and spectral calculations. On a half-filled 6-site spinless $t\text{--}V$ ring ($t = 1$, $V = 1.5$), `driver.GroundState` and `minimizers.RiemannianBB` minimize the energy on the pure fermionic Gaussian manifold, `gaussianx.fock` checks the variational upper bound against exact diagonalization in the fixed-number sector $N = 3$, and `driver.FreeEnergy` minimizes the canonical free energy $F(\rho) = \operatorname{tr}(\rho H) - T S(\rho)$ on the strictly mixed manifold:

```python
import tempfile
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import gaussianx as ng

with jax.enable_x64():
    # 1. Periodic lattice and structured OperatorSum Hamiltonian
    lat = ng.lattice.PeriodicLattice.chain(6)
    t_mat = lat.hopping_matrix(t=1.0)
    V_mat = 1.5 * lat.adjacency_matrix()
    H = (
        ng.operator.fermion_quadratic_word(t_mat)
        + ng.operator.fermion_density_density_word(V_mat)
    )

    # 2. Pure fermionic Gaussian ground state via unified GroundState + RiemannianBB
    init = ng.vqs.FermionGaussian.fermi_sea(t_mat, n_occ=3)
    gs = ng.driver.GroundState(
        H, init, dt=0.25, solver="riemannian_bb", normal_only=True
    ).solve(tol=1e-10, max_steps=400)
    e_var = float(gs.state.expect(H))

    # 3. Direct minimizers.minimize call with explicit RiemannianBB solver
    res = ng.minimizers.minimize(H, init, solver=ng.minimizers.RiemannianBB(tol=1e-10, max_steps=400))
    assert float(res.objective) <= e_var + 1e-10

    # 4. Exact Fock-space cross-check in the N = 3 sector (zero optional dependencies)
    space = ng.fock.FermionFock(6, n_particles=3)
    H_ed = ng.fock.compile_operator(H, space)
    e_exact, _ = ng.fock.ground_state(H_ed)
    assert e_var >= float(e_exact) - 1e-12
    print(f"E_var = {e_var:.8f}, E_exact = {float(e_exact):.8f}")

    # 5. Finite-temperature variational free energy on the strictly mixed manifold
    mixed0 = ng.vqs.FermionGaussian(0.5 * jnp.eye(12))
    thermal = ng.driver.FreeEnergy(H, mixed0, dt=0.05, T=0.5).solve(
        tol=1e-8, max_steps=3000
    )
    f_thermal = float(thermal.state.expect(H) - 0.5 * thermal.state.entropy())
    print(f"F(T=0.5) = {f_thermal:.8f}, residual = {thermal.residual:.2e}")

    # 6. Checkpoint any gaussianx PyTree directly with Equinox
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "ground_state.eqx"
        eqx.tree_serialise_leaves(ckpt, gs.state)
        restored = eqx.tree_deserialise_leaves(ckpt, init)
        assert float(jnp.max(jnp.abs(restored.Gamma_f - gs.state.Gamma_f))) == 0.0
```

## Real-time dynamics: autonomous quenches and time-dependent Hamiltonians $H(t)$

`driver.RealTime` integrates autonomous Hamiltonians $H$ and time-dependent callables $H(t)$ with fixed-step RK4, symplectic implicit midpoint, 4th-order symplectic Gauss–Legendre (`integrator="gl4"`), or adaptive Diffrax solvers (`diffeqsolve`):

```python
import jax
import jax.numpy as jnp
import gaussianx as ng

with jax.enable_x64():
    lat = ng.lattice.PeriodicLattice.chain(6)
    t_mat = lat.hopping_matrix(t=1.0)
    H_int = (
        ng.operator.fermion_quadratic_word(t_mat)
        + ng.operator.fermion_density_density_word(1.5 * lat.adjacency_matrix())
    )
    init = ng.vqs.FermionGaussian.fermi_sea(t_mat, n_occ=3)
    gs = ng.driver.GroundState(
        H_int, init, dt=0.25, solver="riemannian_bb", normal_only=True
    ).solve(tol=1e-10, max_steps=400)

    # Autonomous quench with symplectic GL4
    H_free = ng.operator.fermion_quadratic_word(t_mat)
    _, e_quench = ng.driver.RealTime(
        H_free, gs.state, dt=0.05, integrator="gl4"
    ).trajectory(80, lambda st, op, _: st.expect(op), stride=8)
    print(f"Autonomous GL4 quench drift: {float(jnp.max(jnp.abs(e_quench - e_quench[0]))):.2e}")

    # Non-autonomous interaction ramp H(t)
    V_adj = lat.adjacency_matrix()
    def H_of_t(t):
        v_t = 1.5 * jnp.exp(-0.5 * t)
        return ng.operator.fermion_quadratic_word(t_mat) + ng.operator.fermion_density_density_word(v_t * V_adj)

    final_t, e_ramp = ng.driver.RealTime(
        H_of_t, gs.state, dt=0.05, integrator="gl4"
    ).trajectory(40, lambda st, t, op, _: st.expect(op), stride=10)
    print(f"Ramp energy: E(0) = {float(e_ramp[0]):.6f} -> E(2.0) = {float(e_ramp[-1]):.6f}")
```

## Choosing a variational state and solver

| Problem | State (`gaussianx.vqs`, `gaussianx.transformations`) | Solver |
|---|---|---|
| Pure or thermal bosons | `Coherent`, `BosonGaussian`, `BlochBosonGaussian` | `driver.GroundState`, `driver.FreeEnergy`, `minimizers.RiemannianBB`, `models.bose_hubbard` |
| Pure or thermal fermions | `FermionGaussian`, `SpinSlater`, `CanonicalSpinSlater` | `driver.GroundState(..., solver="riemannian_bb")`, `minimizers.RiemannianCG`, `minimizers.fermion_cayley_bb`, `driver.FreeEnergy` |
| Linear combinations and mixtures | `GaussianSum`, `GaussianMixture`, `SymmetryProjectedState` | `minimizers.VarPro`, `minimizers.GreedyFED`, `minimizers.BoutinBauer`, `minimizers.minimize_gaussian_mixture` |
| Spins, Ising, and Cartan entanglers | `SpinCoherent`, `SUnCoherent`, `ClusterState`, `NonGaussian(..., CartanPhase)` | `geometry.spin_cartan`, `models.qsk`, `models.ising`, `minimizers.LBFGS` |
| Non-Kähler real-time TDVP | Any state implementing `tangent_geometry()` | `driver.RealTime(..., principle="lagrangian"\|"mclachlan"\|"kahlerized", conserve=..., track_phase=True)` |
| Parity-decoupled impurities and 1+1D LGT | `SpinParityDecoupling`, `AndersonParity`, `BosonParityDecoupling`, `GaussLawElimination1D` | `driver.GroundState(..., solver="riemannian_bb")`, `minimizers.fermion_cayley_bb`, `driver.RealTime(..., integrator="gl4")` |
| Coupled exact matter or MPS and phonons | `ExactKet` with `WeylLangFirsov`, `MatterBackend` (`ExactMatterBackend`, `QuimbMPSBackend`, `NetKetEDBackend`, `QuSpinEDBackend`) | `models.ngsed.solve_ngsed_ground`, `solve_ngsmps_realspace_ground`, `evolve_td_ngsed` |
| Small-$N$ exact Fock verification | Any `VariationalState` lifted via `fock.to_fock` / `fock.state_vector` | `fock.compile_operator`, `fock.ground_state`, `fock.expm_step`, `fock.partial_trace` |
