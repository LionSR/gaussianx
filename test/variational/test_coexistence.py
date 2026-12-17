"""Common tangents of compressible phases with analytic equations of state."""

import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianx import solvers
from gaussianx.observable.coexistence import (
    PAIR,
    Tangent,
    crossing,
    endpoint,
    grand_potential,
    responses,
)


def _branches(mu):
    # f_i(n) = 1 − n/2 + k_i (n − n_i)²/2. Solve df/dn = μ for total n.
    def phase(n0, k):
        n = n0 + (mu + 0.5) / k
        return n / 2, 1 - n / 2 + k * (n - n0) ** 2 / 2

    return phase(0.5, 1), phase(1.5, 2)


def _reversed(mu):
    return _branches(mu)[::-1]


@pytest.mark.parametrize("branches", [_branches, _reversed])
def test_quadratic_phases(branches):
    # Optimized Ω_i = 1 − n_i δ − δ²/(2 k_i), δ = μ + 1/2: equal at δ = 0.
    reverse = branches is _reversed
    line = crossing(branches, (-0.75, -0.25), xtol=1e-13, atol=1e-13)
    assert_allclose(line.mu, -0.5, rtol=0, atol=1e-13)
    assert_allclose(line.grand_potential, 1, rtol=0, atol=1e-13)
    assert_allclose(
        (line.filling_a, line.filling_b),
        (0.75, 0.25) if reverse else (0.25, 0.75),
        rtol=0,
        atol=1e-13,
    )
    assert line.fraction(line.filling_a) == 0
    assert line.fraction(line.filling_b) == 1
    assert_allclose(line.fraction(0.375), 0.75 if reverse else 0.25, atol=1e-12)
    assert_allclose(
        line.free_energy(np.array([0.25, 0.375, 0.75])), [0.75, 0.625, 0.25]
    )
    assert grand_potential(-0.5, 0.375, 0.625) == 1


@pytest.mark.parametrize("filling", [0.24, 0.76, np.nan])
def test_no_lever_rule_extrapolation(filling):
    with pytest.raises(ValueError, match="outside"):
        Tangent(-0.5, 1, 0.75, 0.25).fraction(filling)


def test_no_crossing_or_lost_branch():
    with pytest.raises(RuntimeError, match="No root"):
        crossing(_branches, (-0.45, -0.3), xtol=1e-12)

    def unphysical(mu):
        # The denser phase would win on the low-μ side.
        (n, f), (m, g) = _branches(mu)
        return (m, f), (n, g)

    with pytest.raises(RuntimeError, match="No root"):
        crossing(unphysical, (-0.75, -0.25), xtol=1e-12)

    def merged(mu):
        return (0.5, 1.0), (0.5, 1.0)

    with pytest.raises(ValueError, match="distinct"):
        crossing(merged, (-1, 1), xtol=1e-12)

    def stalled(mu):
        a, (n, f) = _branches(mu)
        return a, (jnp.where(mu > -0.6, jnp.nan, n), f)

    with pytest.raises(RuntimeError, match="No root"):
        crossing(stalled, (-0.75, -0.25), xtol=1e-12)

    def lost(mu):
        raise RuntimeError("stationarity failed")

    with pytest.raises(RuntimeError, match="stationarity failed"):
        crossing(solvers.host(lost, PAIR), (-1, 1), xtol=1e-12)


def test_host_branches_and_tolerance():
    seen = []

    def on_host(mu):
        seen.append(mu)
        return _branches(mu)

    line = crossing(solvers.host(on_host, PAIR), (-0.75, -0.2), xtol=1e-13)
    assert_allclose(line.mu, -0.5, rtol=0, atol=1e-13)
    assert all(isinstance(mu, float) for mu in seen) and 3 <= len(seen) <= 12
    # A wide μ tolerance does not excuse a grand-potential mismatch.
    with pytest.raises(RuntimeError, match="Unresolved"):
        crossing(_branches, (-0.75, -0.2), xtol=0.1, atol=1e-12)


def _held(x):
    # Shift f_B by the control and hold phase B at n = 1.7; A follows its μ.
    mu = -0.5 + 2 * (1.7 - 1.5)
    a, b = _branches(mu)
    return mu, a, (b[0], b[1] + x)


def test_tangent_endpoint():
    # At δ = μ + 1/2 = 0.4 the unshifted Ω_B − Ω_A is −δ + δ²/4 = −0.36.
    x, line = endpoint(_held, (0.3, 0.4), xtol=1e-14, atol=1e-14)
    assert_allclose(x, 0.36, rtol=0, atol=1e-14)
    assert_allclose(
        (line.mu, line.filling_a, line.filling_b), (-0.1, 0.45, 0.85), atol=1e-15
    )
    assert_allclose(line.grand_potential, 1 - 0.5 * 0.4 - 0.4**2 / 2, atol=1e-15)
    with pytest.raises(RuntimeError, match="No root"):
        endpoint(_held, (0.37, 0.4), xtol=1e-14)
    with pytest.raises(RuntimeError, match="Unresolved"):
        endpoint(_held, (0.3, 0.4), xtol=0.05, atol=1e-14)


def test_neighbor_responses():
    line = crossing(_branches, (-0.75, -0.25), xtol=1e-13)
    # n_i = n0_i + δ/k_i for total density, so ∂ν/∂μ = 1/(2 k_i).
    assert_allclose(responses(_branches, line, 1e-3), (0.5, 0.25), atol=1e-12)
    assert_allclose(
        responses(solvers.host(_branches, PAIR), line, 1e-3), (0.5, 0.25), atol=1e-12
    )
    wrong = Tangent(line.mu, line.grand_potential, 0.3, line.filling_b)
    with pytest.raises(RuntimeError, match="differs"):
        responses(_branches, wrong, 1e-3)
    with pytest.raises(RuntimeError, match="exchange"):
        responses(_reversed, line, 1e-3)

    def unstable(mu):
        a, (n, f) = _branches(mu)
        return a, (1.5 - n, f)

    with pytest.raises(RuntimeError, match="Negative"):
        responses(unstable, Tangent(-0.5, 1, 0.25, 0.75), 1e-3, atol=1)
