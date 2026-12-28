"""Time evolution on a manifold that is not Kähler, where the variational principles differ."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

import gaussianx as ng

# Displacements (x1, x2, p1, p2) = T z of two modes. For r = 0 they would form a complex plane.
r = 0.6
T = np.array([[np.cosh(r), 0], [np.sinh(r), 0], [0, np.cosh(r)], [0, -np.sinh(r)]])


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class Plane:
    """Coherent states with the displacements T z (arXiv:2004.01015, Example 20)."""

    z: jax.Array
    sector = "boson"

    @property
    def coherent(self):
        return ng.vqs.Coherent(T @ self.z)

    @property
    def Delta_R(self):
        return self.coherent.Delta_R

    @property
    def Gamma_b(self):
        return self.coherent.Gamma_b

    def tangent_geometry(self):
        return self.coherent.tangent_geometry().pullback(T)

    def berry_connection(self):
        return T.T @ self.coherent.berry_connection()

    def imaginary_force(self, H):
        # The Hamiltonian below keeps coherent states coherent, so their velocity is the exact one.
        velocity = self.coherent.real_time_rhs(H).Delta_R
        return T.T @ self.coherent.tangent_geometry().metric @ velocity


def main():
    # 1. Error of the integrator: a squeezed oscillator, whose Gaussian states evolve exactly
    H = ng.operator.Harmonic(jnp.array([[2.2, 0.3], [0.3, 0.9]]))
    start = ng.vqs.BosonGaussian(jnp.array([0.8, -0.4]), jnp.array([[1.6, 0.25], [0.25, (1 + 0.25**2) / 1.6]]))
    drift = {}
    for integrator in ("rk4", "gl4"):
        end = ng.driver.RealTime(H, start, dt=0.08, integrator=integrator).run(500)
        drift[integrator] = abs(end.expect(H) - start.expect(H))
        print(f"{integrator}: energy drift {drift[integrator]:.1e} after 500 steps")
    assert drift["gl4"] < 1e-13 and drift["gl4"] < 1e-6 * drift["rk4"]

    # 2. Error of the projection: two coupled modes with displacements in a plane
    h = jnp.array([[1.1, -0.3], [-0.3, 1.9]])
    H = ng.operator.Harmonic(jnp.kron(jnp.eye(2), h), constant=-jnp.trace(h) / 2)
    start = Plane(jnp.array([1.0, 0.4]))
    exact = ng.driver.RealTime(H, start.coherent, dt=0.02, integrator="gl4").run(100)
    for name, options in {
        "Lagrangian": {"principle": "lagrangian"},
        "McLachlan": {"principle": "mclachlan"},
        "McLachlan, energy conserved": {"principle": "mclachlan", "conserve": (H,)},
    }.items():
        end = ng.driver.RealTime(H, start, dt=0.02, integrator="gl4", track_phase=True, **options).run(100)
        change = abs(H.energy(end.state) - H.energy(start))
        distance = jnp.linalg.norm(end.state.Delta_R - exact.Delta_R)
        print(f"{name}: energy drift {change:.1e}, distance from the exact state {distance:.2f}, phase {end.phase:.3f}")
        assert (change < 1e-12) == (name != "McLachlan")


if __name__ == "__main__":
    with jax.enable_x64():
        main()
