"""Verified stationary roots of the Holstein model on a small lattice."""

import jax
import pytest
from numpy.testing import assert_allclose

from gaussianx import holstein
from gaussianx import two_sublattice as two
from gaussianx.models.holstein import branch

SHAPE, OMEGA = (8, 8), 10.0


def test_root_at_fixed_filling_and_at_fixed_potential():
    with jax.enable_x64():
        model, T, mu = holstein.nearest_neighbor(SHAPE, OMEGA, 4.3), 0.5, -3.5
        start = two.initial_state(model, mu, pairing=1.0), mu
        x, row = branch.root(start, model, T, 0.6)
        assert branch.order(row) == "SC" and row["steps"] >= 1
        assert_allclose(row["filling"], 0.6, rtol=0, atol=1e-11)
        _, fixed = branch.root(x, model, T, row["mu"], coordinate="mu")
        assert_allclose(fixed["filling"], 0.6, rtol=0, atol=1e-11)
        with pytest.raises(RuntimeError, match="Newton"):
            branch.root(start, model, T, 0.6, max_steps=1)


def test_root_of_a_gapped_state_at_low_temperature():
    """The search must not divide by the number fluctuations of the insulator, which are about 1e-11."""
    with jax.enable_x64():
        model = holstein.nearest_neighbor(SHAPE, OMEGA, 4.3)
        T, mu = 0.06, -2 * 4.3**2 / OMEGA
        start = two.solve(model, T, mu, pairing=0.0, staggered=1.0, max_steps=100).value, mu
        _, row = branch.root(start, model, T, mu, coordinate="mu")
        assert branch.order(row) == "CDW" and row["steps"] <= 10


@pytest.mark.parametrize(
    "rho_s, Delta_0, label",
    [(0, 0, "normal"), (0, -0.3, "SC"), (-0.2, 1e-9, "CDW"), (0.2, 0.3, "mixed")],
)
def test_order_labels(rho_s, Delta_0, label):
    assert branch.order({"rho_s": rho_s, "Delta_0": Delta_0}) == label
