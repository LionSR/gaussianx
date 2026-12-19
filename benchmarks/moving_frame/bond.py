"""One physical bond in Einstein and rescaled coordinates, pure and thermal."""

import jax
import jax.numpy as jnp
from numpy.testing import assert_allclose

from gaussianx import driver, operator, transformations, vqs


def problem(T, *, rescaled=False):
    omega, g = 1.25, 0.63
    I = jnp.eye(2)
    t = jnp.array([[0.0, -1.0], [-1.0, 0.0]])
    rho = jnp.array([[0.515, 0.335], [0.335, 0.515]]) if T else 0.5 * jnp.ones((2, 2))
    # x' = x/a, p' = a p. A sublattice phase flips the single hopping sign.
    a = omega**0.5 if rescaled else 1.0
    if rescaled:
        t = -t
        rho = rho.at[0, 1].multiply(-1).at[1, 0].multiply(-1)
    H = operator.DensityPhonon(
        t, omega * a**2 * I, omega / a**2 * I, g * a * I, constant=-omega
    )
    nu = 1.2 if T else 1.0
    b = vqs.BosonGaussian(
        jnp.zeros(4), nu * jnp.diag(jnp.array([a**-2] * 2 + [a**2] * 2))
    )
    Z = jnp.zeros_like(I)
    f = vqs.FermionGaussian(jnp.block([[I - rho.T, Z], [Z, rho]]))
    U = transformations.LangFirsov(0.2 * I / a, fixed_number=not T)
    return H, vqs.NonGaussian(vqs.ProductGaussian(b, f), U)


def run(T, dt, rescaled):
    H, y = problem(T, rescaled=rescaled)
    flow = driver.GroundState(H, y, dt) if T == 0 else driver.FreeEnergy(H, y, dt, T)
    point = flow.solve(tol=1.0e-8, max_steps=5000).checked()
    state = point.value
    E = state.expect(H)
    S = state.entropy()
    assert E - T * S < y.expect(H) - T * y.entropy()
    print(
        f"{T=}, {dt=}, {rescaled=}: E={E:.11f}, S={S:.10f}, f={E - T * S:.11f}, steps={point.steps}, residual={point.residual:.2g}"
    )
    return jnp.array([E, S, E - T * S])


if __name__ == "__main__":
    with jax.enable_x64():
        for T in (0.0, 0.5):
            target = run(T, 0.02, False)
            for dt, rescaled in [(0.01, False), (0.02, True)]:
                assert_allclose(run(T, dt, rescaled), target, atol=2.0e-8, rtol=0.0)
