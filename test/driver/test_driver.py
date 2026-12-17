from copy import replace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vargaussx import driver, holstein, operator, vqs


def test_invalid_inputs():
    H = operator.Harmonic(jnp.eye(2))
    vacuum = vqs.BosonGaussian.vacuum(1)
    with pytest.raises(ValueError, match="strictly mixed"):
        driver.FreeEnergy(H, vacuum, 0.01, T=0.5).run(1)
    with pytest.raises(ValueError, match="positive integration step"):
        driver.RealTime(H, vacuum, 0.0)
    with pytest.raises(ValueError, match="nonnegative"):
        driver.RealTime(H, vacuum, 0.01).run(-1)
    with pytest.raises(TypeError, match="boson sector"):
        driver.ImaginaryTime(H, vqs.FermionGaussian(jnp.eye(2) / 2), 0.01)
    with pytest.raises(TypeError, match="pure state"):
        driver.RealTime(
            operator.Polaron(0.5, 1.0), replace(vacuum, Gamma_b=2 * jnp.eye(2)), 0.01
        )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_evolution_dtype(dtype):
    h = jnp.array([[0.2, -1.0], [-1.0, -0.2]], dtype=dtype)
    H = operator.Hubbard(h, -1.0)
    s = vqs.FermionGaussian(jnp.diag(jnp.array([0, 1, 0, 1, 1, 0, 1, 0], dtype=dtype)))
    imaginary = driver.ImaginaryTime(H, s, 0.01)
    assert imaginary.run(0) is s
    assert imaginary.run(1).Gamma_f.dtype == dtype
    for run in (
        driver.RealTime(H, s, 0.01),
        driver.ImaginaryTime(
            operator.Hubbard(
                1j * jnp.array([[0.0, -1.0], [1.0, 0.0]], dtype=dtype), -1.0
            ),
            s,
            0.01,
        ),
    ):
        assert run.run(1).Gamma_f.dtype == jnp.result_type(dtype, 1j)


def test_state_only_donation():
    H = operator.Harmonic(jnp.diag(jnp.array([2.0, 1.0])))
    state = vqs.BosonGaussian.vacuum(1)
    solver = driver.RealTime(H, state, dt=0.01)
    with jax.transfer_guard_device_to_host("disallow_explicit"):
        expected = solver.run(5)
        assert not state.Gamma_b.is_deleted()
        actual = solver.run(5, donate=True)
        jax.block_until_ready(actual)
    jax.tree.map(np.testing.assert_allclose, actual, expected)
    np.testing.assert_allclose(H.h_b, np.diag([2.0, 1.0]))


@pytest.mark.parametrize("T", [0.0, 0.5])
def test_coupled_state(T):
    H = operator.Holstein.nearest_neighbor((2,), omega_b=1.25, g=0.63)
    seed = holstein.initial_state(H, T)
    solver = (
        driver.ImaginaryTime(H, seed, 0.02)
        if T == 0
        else driver.FreeEnergy(H, seed, 0.02, T)
    )
    result = solver.run(4)

    def objective(y):
        return y.expect(H) - T * y.entropy()

    assert objective(result) < objective(seed)
    assert jax.tree.structure(result) == jax.tree.structure(seed)
    obs = holstein.observables(result, H, T)
    np.testing.assert_allclose(objective(result), 2 * obs["free_energy"], atol=1.0e-12)


def test_exhausted_solver_does_not_return_a_state():
    H = operator.Holstein.nearest_neighbor((2,), omega_b=1.25, g=0.63)
    with pytest.raises(RuntimeError, match="after 1 steps: residual="):
        holstein.relax(H, 0.5, max_steps=1)


def test_field_errors_propagate():
    class Broken(NamedTuple):
        sector = "boson"

        def fields(self, state):
            raise ArithmeticError("singular chart")

        def energy(self, state):
            return 0.0

    with pytest.raises(ArithmeticError, match="singular chart"):
        driver.ImaginaryTime(Broken(), vqs.BosonGaussian.vacuum(1), dt=0.01).run(1)
