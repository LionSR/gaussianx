"""Signed fermion overlaps in fixed phase charts, without a many-body basis."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from flowngs.fermion_overlap import bipartite_thouless_overlap, slater_overlap


def test_slater_frame_gauge_and_conjugation():
    e0, e1, e2 = jnp.eye(3)
    X = jnp.stack(((e0 + 1j * e1) / jnp.sqrt(2), e2), axis=-1)
    Y = jnp.stack((e1, e2), axis=-1)
    overlap = jax.jit(slater_overlap)
    xy = overlap(X, Y)
    assert_allclose(xy, -1j / np.sqrt(2))
    assert_allclose(overlap(Y, X), xy.conj())

    # The projector is unchanged; the frame exchange and phase are observable.
    U = jnp.array([[0, 1j], [1, 0]])
    Z = X @ U
    assert_allclose(Z @ Z.conj().T, X @ X.conj().T)
    assert_allclose(overlap(X, Z), -1j, atol=1e-14)
    assert_allclose(overlap(Z, Y), 1j * xy, atol=1e-14)
    assert_allclose(overlap(X, X[:, ::-1]), -1, atol=1e-14)


def test_slater_particle_sectors():
    X = jnp.eye(3)
    vacuum = X[:, :0]
    assert_allclose(slater_overlap(vacuum, vacuum), 1)
    assert_allclose(slater_overlap(X[:, :1], X[:, 1:2]), 0)
    assert_allclose(slater_overlap(X[None], vacuum), [0])
    with pytest.raises(ValueError, match="mode space"):
        slater_overlap(X, jnp.eye(2))


def test_one_pair_vacuum_self_negative_zero_and_complex():
    f = jnp.array([[0], [2], [2j]])
    g = jnp.array([0, 2, -2, -0.5, 1 - 2j, 1e12j])
    F, G = f[..., None, None], g[..., None, None]
    overlap = jax.jit(bipartite_thouless_overlap)
    fg = overlap(F, G)
    expected = (1 + f.conj() * g) / jnp.sqrt((1 + abs(f) ** 2) * (1 + abs(g) ** 2))
    assert_allclose(fg, expected, rtol=1e-13, atol=1e-14)
    assert_allclose(overlap(G, F), fg.conj(), rtol=1e-13, atol=1e-14)


def test_independent_pairs_in_rotated_blocks():
    # Common changes of the down and up mode bases preserve the vacuum.
    U = jnp.array([[1, 0], [0, 1j], [0, 1]]) / jnp.array([1, np.sqrt(2)])
    V = jnp.array([[1, 1], [1j, -1j]]) / np.sqrt(2)
    f = jnp.array([2.0, 0.6j])
    g = jnp.array([-2.0, 1.0 - 0.3j])
    F, G = (U * f) @ V.T, (U * g) @ V.T
    norm = jnp.sqrt((1 + abs(f) ** 2) * (1 + abs(g) ** 2))
    expected = jnp.prod((1 + f.conj() * g) / norm)
    assert_allclose(bipartite_thouless_overlap(F, G), expected, atol=1e-14)
    with pytest.raises(ValueError, match="mode dimensions"):
        bipartite_thouless_overlap(F, G.T)


def test_pair_phase_tangent():
    F = jnp.array([[2.0j]])
    value, tangent = jax.jvp(
        lambda t: bipartite_thouless_overlap(F, jnp.exp(1j * t) * F),
        (jnp.pi,),
        (1.0,),
    )
    assert_allclose(value, -0.6, atol=1e-14)
    assert_allclose(tangent, -0.8j, atol=1e-14)
