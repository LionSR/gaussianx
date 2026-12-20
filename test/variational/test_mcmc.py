"""Deterministic checks for scalar chain diagnostics."""

import numpy as np
import pytest

from gaussianx.observable.mcmc import diagnostics


def test_independent_draws():
    x = np.random.default_rng(42).normal(3, 2, (4, 4096))
    d = diagnostics(x)
    assert set(d) == {"mean", "mcse", "ess", "rhat", "tau"}
    assert all(type(v) is float and np.isfinite(v) for v in d.values())
    np.testing.assert_allclose(d["mean"], x.mean())
    np.testing.assert_allclose(d["rhat"], 1, atol=0.01)
    assert 0.9 * x.size < d["ess"] <= x.size
    np.testing.assert_allclose(d["mcse"], 2 / np.sqrt(x.size), rtol=0.1)


def test_ar1_autocorrelation_time():
    phi = 0.8
    x = np.random.default_rng(7).normal(size=(4, 8192))
    for i in range(1, x.shape[1]):
        x[:, i] += phi * x[:, i - 1]
    d = diagnostics(x)
    np.testing.assert_allclose(d["tau"], (1 + phi) / (1 - phi), rtol=0.2)
    np.testing.assert_allclose(d["ess"] * d["tau"], x.size)
    np.testing.assert_allclose(d["mcse"], x.std(ddof=1) / np.sqrt(d["ess"]))


def test_split_rhat_and_odd_middle_draw():
    # The halves have means 1 and 5, sample variances 1, and length 3.
    x = np.array([[0, 1, 2, 10, 4, 5, 6]])
    d = diagnostics(x)
    np.testing.assert_allclose(d["rhat"], np.sqrt(2 / 3 + 8))
    assert d["mean"] == 4.0


def test_stuck_chains():
    for x in (np.ones((2, 8)), [[0] * 4, [1] * 4], [[0] * 4, range(4)], [[0, 0, 1, 1]]):
        d = diagnostics(x)
        assert d["mean"] == np.mean(x)
        assert d["ess"] == 0
        assert d["rhat"] == d["tau"] == d["mcse"] == np.inf


def test_invalid_samples():
    for x in (np.ones(8), np.empty((0, 8)), np.ones((2, 3)), [[0, 1, 2, np.nan]]):
        with np.testing.assert_raises(ValueError):
            diagnostics(x)


def test_iid_weights():
    from gaussianx.observable.mcmc import importance_statistics

    stats = importance_statistics([1, 3, 10], [2000, 2000, -np.inf])
    assert stats["mean"] == 2 and stats["ess"] == 2
    assert stats["mcse"] == pytest.approx(np.sqrt(0.75))
    with pytest.raises(ValueError):
        importance_statistics([1, 2], [-np.inf, -np.inf])
