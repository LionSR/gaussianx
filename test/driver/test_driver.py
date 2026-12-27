from copy import replace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

import gaussianx as ng
from gaussianx import driver, holstein, operator, vqs
from gaussianx.gaussian import bosons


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
        holstein.relax(H, 0.5, max_steps=1).checked()


def test_field_errors_propagate():
    class Broken(NamedTuple):
        sector = "boson"

        def fields(self, state):
            raise ArithmeticError("singular chart")

        def energy(self, state):
            return 0.0

    with pytest.raises(ArithmeticError, match="singular chart"):
        driver.ImaginaryTime(Broken(), vqs.BosonGaussian.vacuum(1), dt=0.01).run(1)


@pytest.mark.parametrize(
    "solver",
    [
        ng.minimizers.ImaginaryTimeFlow(0.05, 1e-7, 1500, retract_every=10),
        "lbfgs",
        ng.minimizers.LBFGS(memory=4),
        ng.minimizers.LBFGS(radius=0.5),
    ],
)
def test_ground_state_solvers(solver):
    """`minimizers.minimize` reaches the ground state by flow or L-BFGS across manifolds."""
    with jax.enable_x64():
        h_b = jnp.diag(jnp.array([2.0, 1.5, 1.6, 1.2]))
        H_b = operator.Harmonic(h_b, jnp.array([0.3, -0.2, 0.1, 0.2]))
        bg0 = vqs.BosonGaussian.coherent(jnp.array([0.4 + 0.1j, -0.2 + 0.3j]))
        omega, _, _ = bosons.harmonic_modes(h_b[:2, :2], h_b[2:, 2:])
        f_b = jnp.array([0.3, -0.2, 0.1, 0.2])
        E_ref = float(0.5 * jnp.sum(omega) - f_b @ jnp.linalg.solve(h_b, f_b))

        gs = ng.minimizers.minimize(H_b, bg0, solver, tol=1e-7, max_steps=1500).checked()
        assert_allclose(gs.value.expect(H_b), E_ref, atol=1e-7)
        assert float(bosons.purity_defect(gs.value.Gamma_b)) < 1e-10

    # SUnCoherent supplies its geometry directly to L-BFGS.
    with jax.enable_x64():
        H_sun = operator.local_spin_word(
            jnp.array([[0], [1]]),
            jnp.broadcast_to(jnp.diag(jnp.array([1.0, 0.0, -1.0])), (2, 1, 3, 3)),
            jnp.array([1.0, 1.0]),
            sector="sun",
        )
        sun0 = vqs.SUnCoherent(
            jnp.broadcast_to(jnp.eye(3, dtype=jnp.complex128), (2, 3, 3))
        ).perturb(jax.random.PRNGKey(5), scale=0.4)
        gs_sun = ng.minimizers.minimize(H_sun, sun0, tol=1e-8, max_steps=300).checked()
        assert_allclose(gs_sun.value.expect(H_sun), -2.0, atol=1e-8)


def test_harmonic_modes_promotes_integer_blocks_and_preserves_float32():
    """Integer stiffness blocks promote to floating point; float32 inputs stay float32."""
    with jax.enable_x64():
        omega_i, sx_i, sp_i, ok_i = bosons.harmonic_modes(
            jnp.array([[2]], dtype=jnp.int32), jnp.array([[3]], dtype=jnp.int32), return_ok=True
        )
        assert bool(ok_i)
        assert jnp.issubdtype(omega_i.dtype, jnp.floating)
        assert_allclose(omega_i, jnp.array([jnp.sqrt(6.0)]), atol=1e-14)
        assert_allclose(sx_i @ sp_i.mT, jnp.eye(1), atol=1e-14)

        omega_f32, sx_f32, sp_f32 = bosons.harmonic_modes(
            jnp.array([[2.0]], dtype=jnp.float32), jnp.array([[3.0]], dtype=jnp.float32)
        )
        assert omega_f32.dtype == jnp.float32
        assert sx_f32.dtype == jnp.float32
        assert sp_f32.dtype == jnp.float32


def test_scans_inside_a_compiled_loop():
    k, vacuum = jnp.arange(1.0, 4.0), vqs.BosonGaussian.vacuum(3)
    spring, mixed = operator.Harmonic(jnp.diag(jnp.array([2.0, 1.0]))), vqs.BosonGaussian.thermal(jnp.eye(2))

    def over_couplings(g):
        return driver.ImaginaryTime(operator.SpinBoson(k, g * k, 0.3), vacuum).run(20).Delta_R

    def over_temperatures(T):
        return driver.FreeEnergy(spring, mixed, dt=T / 10, T=T).run(20).Gamma_b

    for scan, values in ((over_couplings, jnp.array([0.2, 0.7])), (over_temperatures, jnp.array([0.5, 0.8]))):
        assert_allclose(jax.lax.map(scan, values), [scan(value) for value in values], rtol=1e-12, atol=1e-15)
