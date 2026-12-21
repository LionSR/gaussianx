"""Deterministic checks independent of the SciPy Gaussian implementation."""

from itertools import combinations
from math import comb

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import helmert

from gaussianx.models import conditional_xy as xy


@pytest.fixture(autouse=True)
def precision():
    with jax.enable_x64():
        yield


def couplings(n):
    x = np.triu(np.random.default_rng(n).normal(size=(n, n)), 1)
    return x + x.T


def _spin_sector(K, k):
    n = len(K)
    sets = list(combinations(range(n), k))
    X = np.zeros((len(sets), n))
    H = np.zeros((len(sets), len(sets)))
    for i, S in enumerate(sets):
        X[i, list(S)] = 1
        for j, T in enumerate(sets):
            diff = set(S) ^ set(T)
            if len(diff) == 2:
                H[i, j] = -K[tuple(diff)]
    return X, H


@pytest.mark.parametrize("n", [3, 4, 5, 6, 7, 8])
def test_exact_spin_blocks(n):
    K = couplings(n)
    Q = helmert(n).T
    all_blocks = jax.jit(jax.vmap(xy.params, in_axes=(None, 0)))(K, np.arange(n + 1))
    for k, (e, A, B, f) in enumerate(zip(*map(np.asarray, all_blocks), strict=True)):
        X, H = _spin_sector(K, k)
        v = np.ones(len(H)) / np.sqrt(len(H))
        out = e * v
        assert_allclose(v @ H @ v, e, atol=2e-14)
        if min(k, n - k) >= 1:
            U = X @ Q / np.sqrt(comb(n - 2, k - 1))
            assert_allclose(U.T @ H @ U, A + e * np.eye(n - 1), atol=2e-14)
            assert_allclose(U.T @ H @ v, f, atol=2e-14)
            out += U @ f
        else:
            assert not (A.any() or f.any())
        if min(k, n - k) >= 2:
            # Embed the two-boson source into pairs, then raise to k up spins.
            T = Q @ B @ Q.T
            assert_allclose(T.sum(1), 0, atol=2e-14)
            assert_allclose(T.diagonal(), 0, atol=2e-14)
            pair = ((X @ T) * X).sum(1) / (2 * np.sqrt(comb(n - 4, k - 2)))
            assert_allclose(pair @ pair, (B * B).sum() / 2, atol=2e-14)
            out += pair
        else:
            assert not B.any()
        assert_allclose(out, H @ v, atol=2e-14)


@pytest.mark.parametrize("n", [7, 8])
def test_exact_one_axis_twisting(n):
    # H = g Jz^2 + constant. Sparse, negative and repeated samples.
    g = 0.63
    K = g * (np.ones((n, n)) - np.eye(n))
    t = np.array([0.0, 0.18, -0.18, 0.18, 7 * np.pi / g + 0.22])
    x = g * t
    r = xy.trajectory(K, t)
    p = np.cos(x) ** (n - 1)
    y = 1 + (n - 1) / 2 * (1 - np.cos(2 * x) ** (n - 2))
    c = (n - 1) * np.sin(x) * np.cos(x) ** (n - 2)
    xi = (1 + y - np.hypot(y - 1, 2 * c)) / (2 * p * p)
    assert_allclose(
        [r.polarization, r.var_y, r.cov_yz, r.wineland],
        [p, y, c, xi],
        atol=2e-12,
        rtol=0,
    )
    assert_allclose(r.populations[:, 0], 1, atol=2e-13)
    assert_allclose(r.populations[:, 1:], 0, atol=2e-13)
    assert_allclose(r.missing, 0, atol=2e-12)


@pytest.mark.parametrize("D", [0, 1, 2])
def test_squeezed_density_and_missing(D):
    # Four-site row-balanced exchange. Only k=2 excites, by independent
    # squeezers with A=f=e=0 and B=sqrt(2/3) K restricted to contrasts.
    K = np.array(
        [[0, 1, -0.4, -0.6], [1, 0, -0.6, -0.4], [-0.4, -0.6, 0, 1], [-0.6, -0.4, 1, 0]]
    )
    t = np.array([0.0, 0.34, 1.5])
    s = t[:, None] * np.sqrt(2 / 3) * np.linalg.eigvalsh(K)
    p0 = 1 / np.prod(np.cosh(s), axis=1)
    p2 = p0 * (np.tanh(s) ** 2).sum(1) / 2
    retained = p0 + (D == 2) * p2
    dist = np.zeros((len(t), D + 1))
    dist[:, 0] = 10 / 16 + 6 / 16 * p0 / retained
    if D == 2:
        dist[:, 2] = 6 / 16 * p2 / retained
    r = xy.trajectory(K, t, D)
    assert_allclose(r.missing, 6 / 16 * (1 - retained), atol=3e-14)
    assert_allclose(r.populations, dist, atol=3e-14)
    assert_allclose(r.populations.sum(1), 1, atol=3e-14)
    assert r.missing[-1] > 0


def test_grid_and_permutation():
    K = couplings(9)
    perm = np.random.default_rng(42).permutation(len(K))
    a = xy.trajectory(K[np.ix_(perm, perm)], np.arange(6) * 0.08)
    b = xy.trajectory_grid(K, 0.08, 6)
    for x, y in zip(a, b, strict=True):
        assert_allclose(x, y, atol=2e-13, rtol=2e-13)


@pytest.mark.parametrize("D", [0, 4])
def test_jit_grad(D):
    K = couplings(8)
    # Includes exact degeneracy at t=0. Hold that sample fixed for differences.
    t = np.array([0.0, 0.17, 0.41])
    h = np.random.default_rng(1).normal(size=K.shape)
    dt = np.array([0.0, 0.13, -0.08])

    def objective(K, t):
        x = xy.trajectory(K, t, D)
        return sum(jnp.sum(y * y) for y in x)

    grad = jax.jit(jax.grad(objective, (0, 1)))
    a, b = grad(K, t)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert_allclose(a, a.T, atol=1e-14)
    assert_allclose(a.diagonal(), 0, atol=1e-14)
    eps = 2e-6
    fd = (
        objective(K + eps * h, t + eps * dt) - objective(K - eps * h, t - eps * dt)
    ) / (2 * eps)
    assert_allclose(jnp.sum(a * h) + b @ dt, fd, rtol=3e-7, atol=2e-8)
    a, b = grad(K * 0, t)
    assert np.isfinite(a).all() and np.isfinite(b).all()


def test_invalid_inputs():
    K = couplings(4)
    for D in (-1, 3):
        with pytest.raises(ValueError):
            xy.trajectory(K, np.ones(1), D)
    for times in (np.empty(0), np.ones((1, 1))):
        with pytest.raises(ValueError):
            xy.trajectory(K, times)
    with pytest.raises(ValueError):
        xy.trajectory(K, np.ones(1), variant="other")
    with pytest.raises(TypeError):
        xy.params(1j * K, 1)


def test_deficit_densities_of_states():
    # In a fixed-k spin basis J+J- is kI plus the Johnson graph adjacency.
    # At d=2 there are already n extra (double occupancy) directions.
    n, k = 8, 4
    _, neg_adj = _spin_sector(np.ones((n, n)), k)
    spectrum = np.linalg.eigvalsh(k * np.eye(len(neg_adj)) - neg_adj)
    for d in range(k + 1):
        value = (k - d) * (n - k + 1 - d)
        spin = np.count_nonzero(np.isclose(spectrum, value))
        osc = comb(n - 2 + d, d)
        assert spin == comb(n, d) - (comb(n, d - 1) if d else 0)
        assert (osc == spin) == (d <= 1)
        if d == 2:
            assert osc - spin == n
