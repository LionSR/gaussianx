"""Fixed mean number and stationarity are independent requirements."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianx import filling, holstein, two_sublattice


@pytest.mark.parametrize("mixing", [0.6, 1.0])
def test_partially_filled_shell(mixing):
    model = holstein.nearest_neighbor((4, 4), 10.0, 0.0)
    T = 1e-9
    found = filling.solve(model, T, 0.25, pairing=0.0, mixing=mixing)
    (state, mu), raw = found.value, found.residual
    data = filling.observables(state, model, T)
    assert raw <= 1e-8
    assert data["pair"] == 0
    assert abs(data["filling"] - 0.25) < 5e-9
    # One occupied level below four degenerate levels at −2, each 3/4 full.
    # The adjacent μ on the low side misses ν by more than 9e−9.
    shell = 1 / (1 + np.exp((-2 - float(mu)) / T))
    assert abs((1 + 4 * shell) / 16 - 0.25) < 2e-9


@pytest.mark.parametrize("x64,T", [(True, 1e-11), (False, 1e-3)])
def test_number_unresolved_even_at_fixed_point(x64, T):
    with jax.enable_x64(x64):
        model = holstein.nearest_neighbor((4, 4), 10.0, 0.0)
        opts = {"pairing": 0.0, "mixing": 1.0, "max_steps": 10}
        with pytest.raises(RuntimeError, match="filling"):
            filling.solve(model, T, 0.25, **opts).checked()
        found = filling.solve(model, T, 0.25, filling_atol=2e-6, **opts).checked()
        state, _ = found.value
        assert found.residual == 0
        assert (
            1e-8 < abs(filling.observables(state, model, T)["filling"] - 0.25) <= 2e-6
        )


def test_number_checked_on_returned_state():
    model = holstein.nearest_neighbor((4, 4), 10.0, 0.0)
    # The initial half-filled seed meets this loose map tolerance. Its
    # frozen-field target satisfies the number equation but the seed doesn't.
    opts = {"pairing": 0.0, "tol": 10.0, "filling_atol": 1e-12}
    with pytest.raises(RuntimeError, match="filling"):
        filling.solve(model, 0.2, 0.25, max_steps=0, **opts).checked()
    found = filling.solve(model, 0.2, 0.25, **opts).checked()
    state, _ = found.value
    assert found.steps > 0
    assert abs(filling.observables(state, model, 0.2)["filling"] - 0.25) <= 1e-12


def test_normal_number_null():
    # A saturated closed shell has zero uniform number variance. Only the
    # uniform displacement equation is fixed analytically, not regularised.
    model = holstein.nearest_neighbor((2,), 10.0, 2.0)
    with pytest.raises(RuntimeError, match="residual"):
        filling.solve(model, 1e-3, 0.5, pairing=0.0, max_steps=0).checked()
    state, _ = filling.solve(model, 1e-3, 0.5, pairing=0.0).checked().value
    assert_allclose(state.lam[0], model.g / model.omega_b)
    assert_allclose(state.q[0], 0)
    assert_allclose(filling.observables(state, model, 1e-3)["filling"], 0.5)


def test_nonuniform_null_not_repaired():
    # Two disconnected dimers also have D = K = 0 for their number difference.
    hopping = jnp.array([[0.0, 0.0], [-1.0, 0.0]])
    model = holstein.Model(hopping, 10.0, 2.0)
    with pytest.raises(RuntimeError, match="residual"):
        filling.solve(model, 1e-3, 0.5, pairing=0.0).checked()


def test_paired_chemical_potential():
    model = holstein.nearest_neighbor((4, 4), 10.0, 5.0)

    def point(nu):
        found = filling.solve(model, 0.2, nu, tol=1e-10)
        (state, mu), raw = found.value, found.residual
        data = filling.observables(state, model, 0.2)
        assert raw <= 1e-10 and abs(data["pair"]) > 0.1
        assert abs(data["filling"] - nu) < 1e-10
        return mu, data["free_energy"]

    # μ = ∂f/∂(2ν), including the density-dependent Hartree term.
    nu, h = 0.6, 1e-4
    slope = (point(nu + h)[1] - point(nu - h)[1]) / (4 * h)
    assert_allclose(point(nu)[0], slope, rtol=0, atol=1e-7)


def test_superconductor_of_the_checkerboard_solver():
    """At the chemical potential of the filling, the solver with two sites in the unit cell finds the same state."""
    model, T = holstein.nearest_neighbor((4, 4), 10.0, 5.0), 0.2
    state, mu = filling.solve(model, T, 0.6, tol=1e-10).checked().value
    general = two_sublattice.solve(model, T, mu, pairing=0.5).checked().value
    data, expected = (
        filling.observables(state, model, T),
        two_sublattice.observables(general, model, T, mu),
    )
    for name in ("filling", "energy", "entropy", "doublon", "pair", "Delta_0"):
        assert_allclose(data[name], expected[name], rtol=0, atol=2e-8, err_msg=name)


@pytest.mark.parametrize(
    "options", [{"tol": np.inf}, {"filling_atol": 0}, {"max_steps": -1}]
)
def test_invalid_controls(options):
    model = holstein.nearest_neighbor((4,), 10.0, 0.0)
    with pytest.raises(ValueError):
        filling.solve(model, 0.2, 0.25, **options)


def test_mapped_fillings_and_invalid_targets():
    with jax.enable_x64():
        model = holstein.nearest_neighbor((4, 4), 10.0, 5.0)

        def one(nu):
            found = filling.solve(model, 0.2, nu, tol=1e-10)
            return found.value[1], found.residual, found.converged

        with pytest.raises(ValueError, match="filling"):
            one(1.0)
        batch = jnp.array([0.3, 0.7, 0.0, 1.0, jnp.nan])
        mu, residual, ok = jax.jit(jax.vmap(one))(batch)
        np.testing.assert_array_equal(ok, [True, True, False, False, False])
        assert np.isinf(residual[2:]).all()
        assert np.isnan(mu[2:]).all()
        assert_allclose(mu[:2], [one(0.3)[0], one(0.7)[0]], rtol=0, atol=1e-10)
        assert_allclose(mu[0]+mu[1], -10.0, rtol=0, atol=1e-10)
