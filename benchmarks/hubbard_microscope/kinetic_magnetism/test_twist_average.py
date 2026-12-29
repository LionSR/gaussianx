"""Regression tests for the signed boundary-condition average."""

import numpy as np

from twist_average import moments_and_replicates, sign_statistics, variance


def test_four_twists_are_normalized_before_averaging():
    # Each row holds [sign, sign * density, sign * P(hole), sign * P(hole) * bond].
    # Physical density means: 1.05, 0.95, 0.85, 0.75, despite different signs
    # and different numbers of chains. All four Hamiltonians have equal weight.
    signs = [0.8, 0.4, 0.2, 0.1]
    density = [1.05, 0.95, 0.85, 0.75]
    p = [0.1, 0.2, 0.3, 0.4]
    bonds = [-0.4, -0.2, 0.1, 0.3]
    groups = [np.tile(s * np.array([1, d, h, h * b]), (i + 2, 1))
              for i, (s, d, h, b) in enumerate(zip(signs, density, p, bonds))]
    mean, replicates = moments_and_replicates(groups)
    np.testing.assert_allclose(mean, [1, np.mean(density), np.mean(p), np.mean(np.multiply(p, bonds))])
    # Conditional moment is ratio of equal-weight joint and event probabilities,
    # not the average of the four conditional moments or a pooled signed ratio.
    np.testing.assert_allclose(mean[3] / mean[2], 0.07)
    pooled = np.concatenate(groups).mean(0)
    assert abs(pooled[1] / pooled[0] - mean[1]) > 0.04
    for replica in replicates:
        np.testing.assert_allclose(replica, np.broadcast_to(mean, replica.shape))


def test_jackknife_groups_with_different_sizes():
    groups = [np.array([[1, 2], [1, 4]], float), np.array([[1, 0], [1, 1], [1, 3]], float)]
    mean, replicates = moments_and_replicates(groups)
    np.testing.assert_allclose(mean, [1, (3 + 4 / 3) / 2])
    expected = sum(np.var(g[:, 1], ddof=1) / len(g) for g in groups) / 4
    np.testing.assert_allclose(variance(tuple(r[:, 1] for r in replicates)), expected)
    # Reordering the groups cannot change the physical average or variance.
    other, parts = moments_and_replicates(groups[::-1])
    np.testing.assert_allclose(other, mean)
    np.testing.assert_allclose(variance(tuple(r[:, 1] for r in parts)), expected)


def test_worst_sign_cannot_hide_in_pooled_signal():
    groups = [np.array([[1., 0.], [1., 0.], [1., 0.]]),
              np.array([[0.1, 0.], [-0.1, 0.], [0.05, 0.]])]
    means, errors, significance = sign_statistics(groups)
    assert means[0] == 1 and errors[0] == 0
    assert significance < 1
    assert sign_statistics(groups[:1])[-1] == np.inf


def test_one_twist_recovers_original_signed_ratio():
    g = np.array([[0.5, 0.2], [0.2, 0.1], [0.8, 0.1]])
    mean, parts = moments_and_replicates([g])
    np.testing.assert_allclose(mean, g.sum(0) / g[:, 0].sum())
    for i, value in enumerate(parts[0]):
        left = np.delete(g, i, axis=0)
        np.testing.assert_allclose(value, left.sum(0) / left[:, 0].sum())


def test_reduce_restarts_twist_indices_for_each_batch(monkeypatch):
    from types import SimpleNamespace

    import reduce

    # Different non-multiples of four ensure that labels cannot be assigned
    # correctly by concatenating all arrays first and then taking index % 4.
    def run(n):
        rows = np.broadcast_to(np.arange(n)[:, None, None] % 4, (n, 4, 1)).copy()
        batch = SimpleNamespace(chains=n, **dict.fromkeys(reduce.KEY, 0))
        return SimpleNamespace(complete=True, config_path=batch,
                               load_arrays=lambda: {"signed": rows, "observable": ["sign"]})

    monkeypatch.setattr(reduce.ex, "runs", lambda _: [run(9), run(10)])
    monkeypatch.setattr(reduce.ex, "load", lambda batch, _: batch)
    [(groups, names)] = reduce.collect(None).values()
    assert names == ["sign"]
    assert [g.shape[1] for g in groups] == [6, 5, 4, 4]
    for t, group in enumerate(groups):
        np.testing.assert_array_equal(group, np.full_like(group, t))


def test_comparison_uses_worst_twist_sign():
    from compare import sign_resolved

    legacy = {"sign": 0.6, "sign error": 0.01}
    assert sign_resolved(legacy)
    assert not sign_resolved(legacy | {"min sign significance": 2})
    assert sign_resolved(legacy | {"min sign significance": 11})
