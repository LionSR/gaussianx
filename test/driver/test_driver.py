from copy import replace
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

import gaussianx as ng
from gaussianx import driver, geometry, holstein, operator, vqs
from gaussianx.driver import evolution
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


@pytest.mark.parametrize("solver", ["flow", "lbfgs", ng.minimizers.LBFGS(memory=4)])
def test_free_energy_solvers(solver):
    """`minimizers.minimize` at `T > 0` matches the exact F(T) of thermal bosons and fermions."""
    with jax.enable_x64():
        T = 0.7
        # 1. Thermal BosonGaussian harmonic oscillator: exact F = T * sum log(2 sinh(omega / (2T))).
        h_b = jnp.diag(jnp.array([1.6, 1.1, 1.6, 1.1]))
        H_b = operator.Harmonic(h_b)
        omega = jnp.array([1.6, 1.1])
        F_exact_b = float(T * jnp.sum(jnp.log(2.0 * jnp.sinh(omega / (2.0 * T)))))

        bg_init = vqs.BosonGaussian(jnp.array([0.4, -0.3, 0.2, -0.1]), 2.5 * jnp.eye(4))
        flow = {"dt": 0.04} if solver == "flow" else {}
        fe_b = ng.minimizers.minimize(H_b, bg_init, solver, T=T, tol=1e-7, max_steps=1500, **flow).checked()
        F_b = float(fe_b.value.expect(H_b) - T * fe_b.value.entropy())
        assert bool(fe_b.value.is_mixed_interior())
        assert_allclose(F_b, F_exact_b, atol=1e-7)

        # 2. Thermal FermionGaussian free chain: exact F = -T * sum log(1 + exp(-eps_k / T)).
        h_f = ng.lattice.open_chain_hopping(3, t=1.0)
        H_f = operator.fermion_quadratic_word(h_f)
        eps = jnp.linalg.eigvalsh(h_f)
        F_exact_f = float(-T * jnp.sum(jnp.logaddexp(0.0, -eps / T)))

        fg_init = vqs.FermionGaussian(0.5 * jnp.eye(6, dtype=jnp.float64))
        flow = {"dt": 0.05} if solver == "flow" else {}
        fe_f = ng.minimizers.minimize(H_f, fg_init, solver, T=T, tol=1e-7, max_steps=1500, **flow).checked()
        F_f = float(fe_f.value.expect(H_f) - T * fe_f.value.entropy())
        assert bool(fe_f.value.is_mixed_interior())
        assert_allclose(F_f, F_exact_f, atol=1e-7)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class _Tier2TrackedState(vqs._base._EnergyState):
    """Minimal Tier-2 harmonic state counting Python traces in `imaginary_force`."""

    Delta_R: jax.Array
    sector = "boson"

    @property
    def Gamma_b(self):
        return jnp.eye(self.Delta_R.size, dtype=self.Delta_R.dtype)

    def is_pure(self):
        return True

    def entropy(self):
        return jnp.zeros((), dtype=self.Delta_R.dtype)

    def tangent_geometry(self):
        m = self.Delta_R.size
        n = m // 2
        eye = jnp.eye(n, dtype=self.Delta_R.dtype)
        z = jnp.zeros((n, n), dtype=self.Delta_R.dtype)
        sigma = jnp.block([[z, eye], [-eye, z]])
        return geometry.TangentGeometry(g=0.5 * jnp.eye(m, dtype=self.Delta_R.dtype), omega=0.5 * sigma)

    def berry_connection(self):
        x, p = jnp.split(self.Delta_R, 2)
        return 0.25 * jnp.concatenate((p, -x))

    def imaginary_force(self, H):
        _MCLACHLAN_TRACES[0] += 1
        dE = jax.grad(H.energy)(self).Delta_R
        x, p = jnp.split(dE, 2)
        return 0.5 * jnp.concatenate((p, -x))


_MCLACHLAN_TRACES = [0]


def test_driver_rhs_xla_cache_hit_mclachlan_and_track_phase():
    """Repeated .run() calls with principle='mclachlan' / 'lagrangian' + track_phase=True compile ONCE."""
    with jax.enable_x64():
        H = operator.Harmonic(jnp.diag(jnp.array([1.7, 1.3])))

        # A. Tier-2 principle="mclachlan" + track_phase=True
        _MCLACHLAN_TRACES[0] = 0
        st0 = _Tier2TrackedState(jnp.array([0.8, -0.4]))
        drv_mc = driver.RealTime(H, st0, dt=0.02, principle="mclachlan", track_phase=True)
        out1 = drv_mc.run(5)
        traces_after_1 = _MCLACHLAN_TRACES[0]
        cache_after_1 = evolution._run._cache_size()
        assert traces_after_1 >= 1

        # Second call on the SAME driver AND a fresh driver with identical options: ZERO retracing!
        out2 = drv_mc.run(5)
        drv_mc2 = driver.RealTime(
            operator.Harmonic(jnp.diag(jnp.array([2.1, 0.9]))),
            _Tier2TrackedState(jnp.array([-0.5, 0.6])),
            dt=0.03,
            principle="mclachlan",
            track_phase=True,
        )
        out3 = drv_mc2.run(5)
        assert _MCLACHLAN_TRACES[0] == traces_after_1, (
            f"Expected zero XLA recompilation on repeated mclachlan+track_phase calls, "
            f"got {_MCLACHLAN_TRACES[0]} traces vs {traces_after_1} after first call."
        )
        assert evolution._run._cache_size() == cache_after_1
        assert_allclose(out1.state.Delta_R, out2.state.Delta_R, atol=1e-15)
        assert jnp.isfinite(out3.phase)

        # B. Coherent principle="lagrangian" + track_phase=True + dynamic conserve=(OperatorSum,)
        c0 = vqs.Coherent(jnp.array([0.6, -0.3]))
        drv_lag = driver.RealTime(H, c0, dt=0.02, principle="lagrangian", track_phase=True)
        _ = drv_lag.run(4)
        cache_lag_1 = evolution._run._cache_size()
        _ = drv_lag.run(4)
        drv_lag_b = driver.RealTime(H, vqs.Coherent(jnp.array([0.2, 0.5])), dt=0.02, principle="lagrangian", track_phase=True)
        _ = drv_lag_b.run(4)
        assert evolution._run._cache_size() == cache_lag_1
