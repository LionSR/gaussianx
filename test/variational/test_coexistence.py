"""Common tangents of compressible phases with analytic equations of state."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from flowngs.observable.coexistence import (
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


@pytest.mark.parametrize("reverse", [False, True])
def test_quadratic_phases(reverse):
    def branches(mu):
        pair = _branches(mu)
        return pair[::-1] if reverse else pair

    def analytic_root(mismatch, lo, hi):
        # Optimized Ω_i = 1 − n_i δ − δ²/(2 k_i), δ = μ + 1/2.
        for mu in (lo, -0.375, hi):
            delta = mu + 0.5
            gap = -delta + delta**2 / 4
            assert mismatch(mu) == (-gap if reverse else gap)
        return -0.5

    line = crossing(branches, (-0.75, -0.25), solve=analytic_root)
    assert line.mu == -0.5
    assert line.grand_potential == 1
    assert (line.filling_a, line.filling_b) == (
        (0.75, 0.25) if reverse else (0.25, 0.75)
    )
    assert line.fraction(line.filling_a) == 0
    assert line.fraction(line.filling_b) == 1
    assert line.fraction(0.375) == (0.75 if reverse else 0.25)
    assert_allclose(
        line.free_energy(np.array([0.25, 0.375, 0.75])), [0.75, 0.625, 0.25]
    )
    assert grand_potential(-0.5, 0.375, 0.625) == 1


@pytest.mark.parametrize("filling", [0.24, 0.76, np.nan])
def test_no_lever_rule_extrapolation(filling):
    with pytest.raises(ValueError, match="outside"):
        Tangent(-0.5, 1, 0.75, 0.25).fraction(filling)


def test_no_crossing_or_lost_branch():
    def unexpected_solve(*args):
        pytest.fail("Invalid bracket reached the root solver")

    with pytest.raises(ValueError, match="enclose"):
        crossing(_branches, (-0.45, -0.3), solve=unexpected_solve)

    def merged(mu):
        return (0.5, 1), (0.5, 1)

    with pytest.raises(ValueError, match="distinct"):
        crossing(merged, (-1, 1), solve=unexpected_solve)

    def lost(mu):
        raise RuntimeError("stationarity failed")

    with pytest.raises(RuntimeError, match="stationarity failed"):
        crossing(lost, (-1, 1), solve=unexpected_solve)


@pytest.mark.parametrize("bad_mu", [-0.49, -1, np.nan])
def test_check_solver_result(bad_mu):
    with pytest.raises(RuntimeError, match="Unresolved|outside"):
        crossing(_branches, (-0.75, -0.25), solve=lambda gap, a, b: bad_mu)


def _held(shift):
    # Shift f_B by a control and hold phase B at n = 1.7; A follows its μ.
    def phases(x):
        mu = -0.5 + 2 * (1.7 - 1.5)
        a, b = _branches(mu)
        return mu, a, (b[0], b[1] + shift(x))

    return phases


def test_tangent_endpoint():
    # At δ = μ + 1/2 = 0.4 the unshifted Ω_B − Ω_A is −δ + δ²/4 = −0.36.
    x, line = endpoint(
        _held(lambda x: x),
        (0.3, 0.4),
        solve=lambda gap, lo, hi: (lo * gap(hi) - hi * gap(lo)) / (gap(hi) - gap(lo)),
        atol=1e-15,
    )
    assert_allclose(x, 0.36, rtol=0, atol=1e-14)
    assert_allclose(
        (line.mu, line.filling_a, line.filling_b), (-0.1, 0.45, 0.85), atol=1e-15
    )
    assert_allclose(line.grand_potential, 1 - 0.5 * 0.4 - 0.4**2 / 2, atol=1e-15)
    with pytest.raises(ValueError, match="enclose"):
        endpoint(_held(lambda x: x), (0.37, 0.4), solve=None)
    with pytest.raises(RuntimeError, match="Unresolved"):
        endpoint(_held(lambda x: x), (0.3, 0.4), solve=lambda gap, lo, hi: 0.35)


def test_neighbor_responses():
    line = crossing(_branches, (-0.75, -0.25), solve=lambda *_: -0.5)
    # n_i = n0_i + δ/k_i for total density, so ∂ν/∂μ = 1/(2 k_i).
    assert_allclose(responses(_branches, line, 1e-3), (0.5, 0.25), atol=1e-12)
    wrong = Tangent(line.mu, line.grand_potential, 0.3, line.filling_b)
    with pytest.raises(RuntimeError, match="differs"):
        responses(_branches, wrong, 1e-3)
    with pytest.raises(RuntimeError, match="exchange"):
        responses(lambda mu: _branches(mu)[::-1], line, 1e-3)

    def unstable(mu):
        a, (n, f) = _branches(mu)
        return a, (1.5 - n, f)

    with pytest.raises(RuntimeError, match="Negative"):
        responses(unstable, Tangent(-0.5, 1, 0.25, 0.75), 1e-3, atol=1)
