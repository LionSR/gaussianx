# Writing a New Physical Model

There are two ways to introduce a new physical Hamiltonian in FlowNGS — both plug directly into `driver`, `minimizers`, `observable.tangent`, and `observable.response` with zero bespoke integration loops.

## Path 1: Compose an `OperatorSum` (zero energy boilerplate)

Whenever your Hamiltonian is a sum of standard one-body, density–density, spin, or cross-sector terms, construct it directly from `flowngs.operator` word builders:

```python
import jax
import jax.numpy as jnp
import flowngs as ng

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

`OperatorSum` works seamlessly across `FermionGaussian`, `BosonGaussian`, `Coherent`, `SpinCoherent`, `SUnCoherent`, `ClusterState`, `ProductGaussian`, `ProductState`, and `TransformedState` / `NonGaussian` dressed by `CartanPhase` or `LocalRotation`.

## Path 2: Custom Hamiltonian PyTree (for specialized contractions)

For a model with custom analytical Wick reductions or specialized frames, define a frozen JAX dataclass with a matching `sector` and scalar `energy(self, state)`:

```python
from dataclasses import dataclass, field
import jax
import jax.numpy as jnp
from jax import Array
import flowngs as ng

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
```

JAX automatically derives the projected energy fields for `RealTime`, `ImaginaryTime`, `GroundState`, `FreeEnergy`, `observable.tangent.linearize`, and `observable.response.flow_susceptibility`. Supply an optional `fields(self, state)` method only when an analytic derivative avoids forming an unnecessary intermediate.

## Adding a new non-Kähler manifold

To plug a new variational manifold into all four principles (`"lagrangian"`, `"mclachlan"`, `"kahlerized"`, `"imaginary_time"`), conserved-quantity projection, and Berry phase tracking, implement:

- `tangent_geometry(self) -> flowngs.geometry.TangentGeometry` returning `(g, omega)` with $2\langle V_\mu|V_\nu\rangle = g_{\mu\nu} + i\omega_{\mu\nu}$,
- optionally `imaginary_force(self, H)` (required strictly for `"mclachlan"`),
- optionally `berry_connection(self)` (required for `track_phase=True`).

Then `driver.RealTime(H, state, dt=..., principle="mclachlan", conserve=(H,), track_phase=True)` works out of the box.
