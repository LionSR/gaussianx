# Writing a new physical model

A physical Hamiltonian can be defined either as an algebraic `OperatorSum` or as a custom PyTree. Both interfaces work with `driver`, `minimizers`, `observable.tangent`, and `observable.response` without custom integration loops.

## Path 1: compose an `OperatorSum`

When the Hamiltonian is a sum of one-body, density–density, spin, or cross-sector terms, construct it from the word builders in `gaussianx.operator`:

```python
import jax
import jax.numpy as jnp
import gaussianx as ng

with jax.enable_x64():
    lat = ng.lattice.PeriodicLattice.square(4, 4)
    H = (
        ng.operator.boson_quadratic_word(lat.hopping_matrix(t=1.0), kind="boson_hopping")
        + ng.operator.boson_density_density_word(2.0 * jnp.eye(lat.n_sites))
        - 1.5 * ng.operator.boson_quadratic_word(jnp.eye(lat.n_sites), kind="boson_hopping")
    )

    state0 = ng.vqs.BosonGaussian.coherent(0.8 * jnp.ones(lat.n_sites))
    gs = ng.driver.GroundState(H, state0, dt=0.02).solve(tol=1e-8, max_steps=3000)
    lin = ng.observable.tangent.linearize(H, gs.state)
    print("Lowest collective frequencies:", lin.modes().frequencies[:5])
```

`OperatorSum` evaluates on `FermionGaussian`, `BosonGaussian`, `Coherent`, `SpinCoherent`, `SUnCoherent`, `ClusterState`, `ProductGaussian`, `ProductState`, and `TransformedState` / `NonGaussian` states dressed by `CartanPhase` or `LocalRotation`.

## Path 2: custom Hamiltonian PyTree

For a model with specialized analytic Wick contractions or a bespoke coordinate frame, define a frozen JAX dataclass carrying a matching `sector` and a scalar `energy(self, state)` method:

```python
from dataclasses import dataclass, field
import jax
import jax.numpy as jnp
from jax import Array
import gaussianx as ng

@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class QuarticAnharmonicChain:
    omega: Array
    lam: Array
    sector: str = field(default="boson", metadata={"static": True})

    def energy(self, state: ng.vqs.BosonGaussian) -> Array:
        n = self.omega.size
        x = state.Delta_R[:n]
        p = state.Delta_R[n:]
        Gxx = jnp.diagonal(state.Gamma_b[:n, :n])
        Gpp = jnp.diagonal(state.Gamma_b[n:, n:])
        # Exact Gaussian Wick: <x^2> = x^2 + Gxx, <x^4> = x^4 + 6 x^2 Gxx + 3 Gxx^2
        x2 = x**2 + Gxx
        x4 = x**4 + 6.0 * (x**2) * Gxx + 3.0 * (Gxx**2)
        return 0.25 * jnp.sum(self.omega * (x2 + p**2 + Gpp)) + self.lam * jnp.sum(x4)

with jax.enable_x64():
    H = QuarticAnharmonicChain(omega=jnp.ones(4), lam=jnp.asarray(0.05))
    gs = ng.driver.GroundState(H, ng.vqs.BosonGaussian.vacuum(4), dt=0.05).solve(
        tol=1e-10, max_steps=2000
    )
    thermal = ng.driver.FreeEnergy(
        H, ng.vqs.BosonGaussian.thermal(2.0 * jnp.eye(8)), dt=0.05, T=0.5
    ).solve(tol=1e-9, max_steps=3000)

    # Time-dependent Hamiltonian H(t) with non-autonomous RealTime
    def H_drive(t):
        return QuarticAnharmonicChain(omega=jnp.ones(4), lam=0.05 + 0.02 * jnp.sin(t))

    _, energies = ng.driver.RealTime(H_drive, gs.state, dt=0.05, integrator="gl4").trajectory(
        40, lambda st, t, op, _: st.expect(op), stride=10
    )
    print(f"E_gs = {float(gs.state.expect(H)):.6f}, E_drive(2.0) = {float(energies[-1]):.6f}")
```

JAX computes the projected energy fields for `RealTime`, `ImaginaryTime`, `GroundState`, `FreeEnergy`, `observable.tangent.linearize`, and `observable.response.flow_susceptibility`. Supply an optional `fields(self, state)` method only when an analytic derivative avoids forming a large intermediate array.

## Registering a custom variational manifold

Every subclass of `gaussianx._state.VariationalState` inherits the universal Layer-1 Riemannian manifold protocol with Euclidean defaults:

- `retract(self)` and `retract_step(self, tangent, step)` (retracting an update onto the manifold, e.g., via `geometry.manifolds.retract_orthonormal`, `retract_hfb_uv`, or `retract_bloch`),
- `riemannian_grad(self, euc_grad)` (mapping a JAX Wirtinger gradient to the tangent space $T_x\mathcal{M}$),
- `tangent_inner(self, u, v)` (real Riemannian inner product on $T_x\mathcal{M}$),
- `transport(self, tangent, to_state)` (vector transport between tangent spaces),
- `project_tangent(self, euc_grad, *, real_time=False)` (projected flow tangent),
- `perturb(self, key, scale=0.25)` (deterministic manifold-retracted perturbation).

Overriding these methods makes a custom variational state compatible with `minimizers.minimize(...)`, `RiemannianBB`, `RiemannianArmijo`, `RiemannianCG`, `LBFGS`, `driver.GroundState(..., solver=...)`, and `driver.FreeEnergy(..., solver=...)`.

To also support all four non-Kähler TDVP principles (`"lagrangian"`, `"mclachlan"`, `"kahlerized"`, `"imaginary_time"`), conserved-quantity projection, and Berry phase tracking, implement:

- `tangent_geometry(self) -> gaussianx.geometry.TangentGeometry` returning the metric and symplectic form $(g, \omega)$ defined by $2\langle V_\mu|V_\nu\rangle = g_{\mu\nu} + i\omega_{\mu\nu}$,
- `imaginary_force(self, H)` (required when `principle="mclachlan"`),
- `berry_connection(self)` (required when `track_phase=True`).

The manifold then supports `driver.RealTime(H, state, dt=..., principle="mclachlan", conserve=(H,), track_phase=True)`.

## Verifying a new model with exact Fock ED (`gaussianx.fock` and `gaussianx.ed`)

Before scaling to large system sizes, cross-check any `OperatorSum`, custom Hamiltonian, variational state, or non-Gaussian transformation on a small Hilbert space using the unified Layer-3 exact Fock engine `gaussianx.fock` (pure JAX and NumPy, zero optional dependencies):

```python
import jax
import jax.numpy as jnp
import gaussianx as ng

with jax.enable_x64():
    lat = ng.lattice.PeriodicLattice.chain(4)
    H = (
        ng.operator.fermion_quadratic_word(lat.hopping_matrix(t=1.0))
        + ng.operator.fermion_density_density_word(1.5 * lat.adjacency_matrix())
    )
    space = ng.fock.FermionFock(4, n_particles=2)  # fixed-N sector (dim = 6)

    H_ed = ng.fock.compile_operator(H, space)
    e_exact, psi_exact = ng.fock.ground_state(H_ed)

    ket = ng.vqs.SlaterKet.fermi_sea(lat.hopping_matrix(t=1.0), n_occ=2)
    psi_var = ng.fock.state_vector(ket, space)
    assert float(jnp.abs(ket.expect(H) - ng.fock.expect(H_ed, psi_var))) < 1e-13
    assert float(jnp.real(ket.expect(H))) >= float(e_exact) - 1e-12
```

`gaussianx.fock` provides canonical `FermionFock` (full $2^N$, fixed-$K$, and spin-factorized `(n_dn, n_up)` wrapping `SpinSectorSpace`), `BosonFock` (per-mode and graded total-excitation cutoff), `SpinFock` (spin-$S$, $\mathrm{SU}(d)$, and cluster charges), and `ProductSpace`, together with dense/matrix-free `compile_operator`, `to_fock` / `state_vector` / `density_matrix`, `apply_transformation`, Krylov/dense `ground_state` and `expm_step`, and exact fermionic `partial_trace`, `vn_entropy`, and `renyi2_entropy`. For larger Hilbert spaces or explicit spatial and spin symmetry blocks (`kblock`, `pblock`, `zblock`), import the optional sparse-ED bridges in `gaussianx.ed` (`NetKetEDBackend` via `.[ed]` and `QuSpinEDBackend` via `.[quspin]`, both implementing `MatterBackend`).
