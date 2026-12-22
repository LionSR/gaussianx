"""Checked continuation of checkerboard Holstein roots on a small lattice."""

import jax
import jax.numpy as jnp
import pytest
from numpy.testing import assert_allclose

from gaussianx import holstein
from gaussianx import two_sublattice as two
from gaussianx.models.holstein import branch

SHAPE, OMEGA, NU = (8, 8), 10.0, 0.6


def _superconductor(g, T):
    model = holstein.nearest_neighbor(SHAPE, OMEGA, g)
    mu = -2 * g**2 / OMEGA + 0.2
    return model, *branch.root(
        (two.initial_state(model, mu, pairing=1.0), mu), model, T, NU
    )


def test_path_independent_root():
    with jax.enable_x64():
        model, x, row = _superconductor(4.3, 0.5)
        assert branch.order(row) == "SC" and row["steps"] >= 1
        assert_allclose(row["filling"], NU, rtol=0, atol=1e-11)
        # Fixing the returned μ instead of the filling gives the same root.
        _, fixed = branch.root(x, model, 0.5, row["mu"], coordinate="mu")
        assert_allclose(fixed["filling"], NU, rtol=0, atol=1e-11)

        _, moved, followed = branch.follow(x, model, 0.5, NU, (4.4, 0.52))
        _, _, direct = _superconductor(4.4, 0.52)
        assert moved.g == 4.4
        for key in ("mu", "Delta_0", "free_energy"):
            assert_allclose(followed[key], direct[key], rtol=0, atol=1e-9, err_msg=key)

        seed = two.initial_state(model, row["mu"], pairing=1.0), row["mu"]
        with pytest.raises(RuntimeError, match="Newton"):
            branch.root(seed, model, 0.5, NU, max_steps=1)


def test_follow_through_loss_of_pairing():
    with jax.enable_x64():
        model, x, row = _superconductor(4.3, 0.62)
        assert row["Delta_0"] > 0.2
        # The square-root onset exceeds max_jump; the smallest substep accepts it.
        y, _, hot = branch.follow(x, model, 0.62, NU, (4.3, 0.68), halvings=2)
        assert branch.order(hot) == "normal"
        assert_allclose(hot["filling"], NU, rtol=0, atol=1e-11)
        assert hot["residual"] < 1e-9
        # A symmetric root stays symmetric on the way back.
        assert (
            branch.order(branch.follow(y, model, 0.68, NU, (4.3, 0.62))[2]) == "normal"
        )


def test_charge_order_survives_a_pairing_seed():
    with jax.enable_x64():
        model = holstein.nearest_neighbor(SHAPE, OMEGA, 5.0)
        T, mu = 0.5, -4.8
        seed = two.initial_state(model, mu, pairing=0.0, staggered=1.0)
        _, row = branch.root(
            (branch.warm_start(seed, model, T, mu), mu), model, T, mu, coordinate="mu"
        )
        assert branch.order(row) == "CDW" and row["filling"] < 0.51
        paired = two.initial_state(model, mu, pairing=1.0, staggered=1.0)
        relaxed = branch.measure(
            (branch.warm_start(paired, model, T, mu, 400), mu), model, T
        )
        assert branch.order(relaxed) == "CDW"
        assert_allclose(relaxed["free_energy"], row["free_energy"], rtol=0, atol=1e-10)


def test_uniform_root_where_charge_order_sets_in():
    """The uniform root stays uniform at the coupling where its staggered stiffness vanishes."""
    with jax.enable_x64():
        model, T = holstein.nearest_neighbor(SHAPE, OMEGA, 4.3), 0.8
        mu = -2 * 4.3**2 / OMEGA + 0.2
        seed = two.initial_state(model, mu, pairing=0.0), mu
        x, _ = branch.root(seed, model, T, NU, uniform=True)
        to = 4.5959502076955, T
        x, model, row = branch.follow(x, model, T, NU, to, uniform=True)
        stiffness, _, ok = two.density_stiffness(
            x[0], model, T, jnp.full(2, x[1]), jnp.full(2, NU)
        )
        assert ok.all() and abs(stiffness[1, 1]) < 1e-9
        assert abs(row["rho_s"]) < 1e-14 and row["steps"] <= 10


def test_root_of_a_gapped_state_at_low_temperature():
    """The search must not divide by the number fluctuations of the insulator, which are about 1e-11."""
    with jax.enable_x64():
        model = holstein.nearest_neighbor(SHAPE, OMEGA, 4.3)
        T, mu = 0.06, -2 * 4.3**2 / OMEGA
        seed = two.initial_state(model, mu, pairing=0.0, staggered=1.0)
        start = branch.warm_start(seed, model, T, mu), mu
        _, row = branch.root(start, model, T, mu, coordinate="mu")
        assert branch.order(row) == "CDW" and row["steps"] <= 10


@pytest.mark.parametrize(
    "rho_s, Delta_0, label",
    [(0, 0, "normal"), (0, -0.3, "SC"), (-0.2, 1e-9, "CDW"), (0.2, 0.3, "mixed")],
)
def test_order_labels(rho_s, Delta_0, label):
    assert branch.order({"rho_s": rho_s, "Delta_0": Delta_0}) == label
