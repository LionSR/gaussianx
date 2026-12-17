"""Ordered Gaussian contractions, checked by canonical operator identities."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from vargaussx import bosons, fermions, wick


def _paired(theta):
    # u|0⟩ + v c₀† c₁†|0⟩, annihilated by u c₀ − v c₁† and u c₁ + v c₀†.
    u, v = jnp.cos(theta), jnp.exp(0.7j) * jnp.sin(theta)
    pair = u * v * jnp.array([[0, -1], [1, 0]])
    I = jnp.eye(2)
    return jnp.block([[u**2 * I, pair], [pair.conj().T, abs(v) ** 2 * I]])


def test_fermion_pair_and_car():
    theta = 0.41
    u, v = np.cos(theta), np.exp(0.7j) * np.sin(theta)
    G = _paired(theta)
    c0, c1, cd0, cd1 = jnp.eye(4)
    d0, d1 = u * c0 - v * cd1, u * c1 + v * cd0
    dd0, dd1 = u * cd0 - v.conjugate() * c1, u * cd1 + v.conjugate() * c0
    rows = jnp.array([[c0, c1], [cd0, cd1], [d0, dd0], [dd0, d0]])
    assert_allclose(
        wick.fermion_moment(G, rows), [-u * v, u * v.conjugate(), 1, 0], atol=1e-14
    )
    # Crossing once changes the sign, even for complex quasiparticles.
    product = jnp.stack([d0, d1, dd0, dd1])
    assert_allclose(jax.jit(wick.fermion_moment)(G, product), -1, atol=1e-14)


def test_paired_density_correlations():
    G = _paired(0.63)
    n, D = fermions.density_correlations(G)
    i, j = np.indices((2, 2))
    rows = jnp.eye(4)[np.stack([i + 2, i, j + 2, j], axis=-1)]
    nn = wick.fermion_moment(G, rows)
    # Either both modes are filled or neither is; nᵢ² = nᵢ also tests contact terms.
    assert_allclose(nn, np.sin(0.63) ** 2, atol=1e-14)
    assert_allclose(nn - jnp.outer(n, n), D, atol=1e-14)


def test_anomalous_zero_crossing():
    def amplitude(theta):
        return wick.fermion_moment(_paired(theta), jnp.eye(4)[:2])

    phase = -np.exp(0.7j)
    assert_allclose(amplitude(1e-14), 1e-14 * phase, rtol=1e-13, atol=0)
    value, slope = jax.jvp(amplitude, (0.0,), (1.0,))
    assert value == 0
    assert_allclose(slope, phase, rtol=1e-13)


def test_long_fermion_order_and_crossings():
    # Fifteen vacuum pairs in the same order cross 105 times. Nesting them
    # instead gives +1. A third string has adjacent identical annihilators.
    C = jnp.eye(30)
    G = jnp.diag(jnp.repeat(jnp.array([1.0, 0.0]), 15))
    nested = jnp.concatenate((C[:15], C[15:][::-1]))
    rows = jnp.stack([C, nested, C.at[1].set(C[0])])
    moment = jax.jit(wick.fermion_moment)
    assert_allclose(moment(G, rows), [-1, 1, 0], atol=1e-14)
    assert_allclose(moment(G, rows[:, :-1]), np.zeros(3))


def test_long_fermion_contact_terms_and_tangent():
    # c₀ c₁ n₀⁴ = c₀ c₁. Antisymmetrizing both contraction orders would
    # lose the contact terms in the repeated projectors.
    c0, c1, cd0, _ = jnp.eye(4)
    rows = jnp.stack([c0, c1] + [cd0, c0] * 4)
    batch = jnp.stack([rows, rows.at[0].multiply(-1)])

    def amplitude(theta):
        return wick.fermion_moment(_paired(theta), batch)

    theta = 0.35
    value, slope = jax.jvp(jax.jit(amplitude), (theta,), (1.0,))
    phase = np.exp(0.7j) * np.array([-1, 1])
    assert_allclose(value, phase * np.sin(2 * theta) / 2, atol=1e-14)
    assert_allclose(slope, phase * np.cos(2 * theta), atol=1e-14)


def test_displaced_squeezed_oscillator():
    # b = α + u a + v a†, with a in vacuum. Nonzero x-p covariance.
    alpha, v = 0.2 - 0.4j, 0.3 + 0.2j
    u = np.sqrt(1 + abs(v) ** 2)
    d = 2 * jnp.array([alpha.real, alpha.imag])
    xp = 2 * u * v.imag
    G = jnp.array([[abs(u + v) ** 2, xp], [xp, abs(u - v) ** 2]])
    b = jnp.array([1, 1j]) / 2
    bd = b.conj()
    rows = jnp.array([[b, b], [b, bd], [bd, b]])
    n = abs(alpha) ** 2 + abs(v) ** 2
    assert_allclose(wick.boson_moment(d, G, rows), [alpha**2 + u * v, n + 1, n])
    # ⟨b†² b²⟩ = ‖b²|0⟩‖², separating the vacuum, one- and two-quantum terms.
    fourth = abs(alpha**2 + u * v) ** 2 + 4 * abs(alpha * v) ** 2 + 2 * abs(v) ** 4
    assert_allclose(wick.boson_moment(d, G, jnp.stack([bd, bd, b, b])), fourth)

    # W = exp(i qᵀd) D_a(z). Normal order in a, then use a D_a(z)|0⟩ = z D_a(z)|0⟩.
    q = jnp.array([[0.0, 0.0], [0.17, -0.31], [20.0, -1.0]])
    zeta = 1j * q[:, 0] - q[:, 1]
    z = u * zeta - v * zeta.conj()
    chi = jnp.exp(1j * (q @ d) - abs(z) ** 2 / 2)
    number = jnp.stack([bd, b])
    for side in ("left", "right"):
        a, ad = (0, -z.conj()) if side == "left" else (z, 0)
        expected = (alpha.conjugate() + u * ad + v.conjugate() * a) * (
            alpha + u * a + v * ad
        ) + abs(v) ** 2
        actual = wick.weyl_moment(d, G, q, number, side=side)
        assert_allclose(actual, chi * expected, rtol=2e-12, atol=0)


def test_momentum_dressing_and_commutator():
    w = jnp.array([[0.2, -0.4], [1e-14, 0.0]])
    q = jnp.concatenate((jnp.zeros_like(w), -w), axis=-1)
    d = jnp.array([0.0, 0.0, -0.3, 0.1])
    G = jnp.diag(jnp.array([1.0, 1.0, 1.5, 2.0]))
    chi = bosons.momentum_dressing(G[2:, 2:], w) * jnp.exp(-1j * (w @ d[2:]))
    assert_allclose(jax.jit(wick.weyl_moment)(d, G, q), chi, rtol=1e-14)
    # [exp(−i pᵀw), x] = −2w exp(−i pᵀw) in blocked order.
    x = jnp.eye(4)[:2, None, :]
    left = wick.weyl_moment(d, G, q[:, None], x)
    right = wick.weyl_moment(d, G, q[:, None], x, side="right")
    assert_allclose(left - right, -2 * w * chi[:, None], rtol=1e-14, atol=0)


def test_order_eight():
    # Nested vacuum contractions have unit weight. For x⁸ all 7!! pairings survive.
    C = jnp.eye(8)
    G = jnp.diag(jnp.array([1.0] * 4 + [0.0] * 4))
    rows = jnp.concatenate((C[:4], C[4:][::-1]))
    assert wick.fermion_moment(G, rows) == 1
    x = jnp.tile(jnp.array([1.0, 0.0]), (8, 1))
    assert wick.boson_moment(jnp.zeros(2), jnp.eye(2), x) == 105


def test_static_orders_and_batch_axes():
    rows = jnp.empty((3, 0, 2))
    G = jnp.eye(2)[None, None].repeat(2, axis=0)
    assert_allclose(wick.boson_moment(jnp.zeros(2), G, rows), np.ones((2, 3)))
    assert_allclose(wick.fermion_moment(G / 2, rows), np.ones((2, 3)))
    assert_allclose(wick.fermion_moment(G / 2, jnp.ones((3, 3, 2))), np.zeros((2, 3)))
    with pytest.raises(ValueError, match="at most 8"):
        wick.boson_moment(jnp.zeros(2), G, jnp.ones((9, 2)))
    with pytest.raises(ValueError, match="side"):
        wick.weyl_moment(jnp.zeros(2), G, jnp.zeros(2), side="middle")
