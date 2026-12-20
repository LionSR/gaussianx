"""Finite-volume checks of the attractive Hubbard projector."""

from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx.lattice import rectangular_hopping
from gaussianx.models.hubbard_projector import _cut, _heat_bath, project


def test_heat_bath_against_conditional_determinants():
    """Probe both sides of each conditional probability with independent uniforms."""
    rng = np.random.default_rng(706)
    left, right = rng.normal(size=(2, 5, 3))
    gamma = 0.6
    old = np.array([1, 1, -1, 1, -1])

    def overlap(signs):
        return left.T @ (np.exp(gamma * signs[:, None]) * right)

    def weight(signs):
        return np.exp(-gamma * sum(signs)) * np.linalg.det(overlap(signs)) ** 2

    uniforms, results = [], []
    for flips in product([True, False], repeat=5):
        signs, draws = old.copy(), []
        for i, flip in enumerate(flips):
            other = signs.copy()
            other[i] *= -1
            p = weight(other) / (weight(signs) + weight(other))
            draws.append(p + (-1 if flip else 1) * 1e-7)
            if flip:
                signs = other
        uniforms.append(draws)
        results.append(signs)
    with jax.enable_x64():
        update = jax.vmap(
            lambda u: _heat_bath(
                jnp.asarray(left), jnp.asarray(right), jnp.asarray(old), gamma, u
            )
        )
        new, inv = update(jnp.asarray(uniforms))
        np.testing.assert_array_equal(new, results)
        np.testing.assert_allclose(
            inv, [np.linalg.inv(overlap(y)) for y in results], atol=1e-10, rtol=1e-11
        )


def test_dimer_projection_by_complete_enumeration():
    """Sum every field and compare to a direct two-particle Trotter product."""
    g, dt = 3.1, 0.13
    gamma = np.arccosh(np.exp(g * dt / 2))
    t = np.array([[0.0, -1.0], [-1.0, 0.0]])
    half = np.cosh(dt / 2) * np.eye(2) - np.sinh(dt / 2) * t
    kinetic = np.kron(t, np.eye(2)) + np.kron(np.eye(2), t)
    pairs = np.diag([1.0, 0.0, 0.0, 1.0])
    kick = np.kron(half, half)
    B = kick @ np.diag(np.exp(dt * g * np.diag(pairs))) @ kick
    trial = np.array([[0.6], [0.8]])
    psi = B @ np.kron(trial[:, 0], trial[:, 0])
    expected = [psi @ op @ psi / (2 * (psi @ psi)) for op in (kinetic, pairs)]
    signs = np.array(list(product([1, -1], repeat=4))).reshape(-1, 2, 2)
    d = np.exp(gamma * signs)
    ket = half @ ((half @ trial) * d[:, 0, :, None])
    bra = half @ ((half @ trial) * d[:, 1, :, None])
    m = bra.swapaxes(1, 2) @ ket
    weights = np.exp(-gamma * signs.sum(axis=(1, 2))) * m[:, 0, 0] ** 2
    with jax.enable_x64():
        cut = jax.vmap(
            lambda l, r, inv: _cut(
                jnp.asarray(t),
                jnp.asarray(half),
                jnp.asarray(np.linalg.inv(half)),
                l,
                r,
                inv,
            )
        )
        kin, double, residual = cut(half @ bra, np.linalg.inv(half) @ ket, 1 / m)
        np.testing.assert_allclose(residual, 0.0, atol=1e-14)
        np.testing.assert_allclose(
            np.average([kin, double], weights=weights, axis=1), expected, atol=1e-14
        )


def test_projector_sweeps_and_cuts():
    with jax.enable_x64():
        h = rectangular_hopping((4,), pbc=True)
        trial = jnp.full((4, 1), 0.5)
        params = dict(slices=12, sweeps=3, stride=2, stabilize=3)
        key = jax.random.key(601)
        sample = jax.jit(lambda g: project(key, h, trial, g, 0.1, **params))
        free = sample(0.0)
        np.testing.assert_allclose(free.kinetic, -1.0, atol=1e-13)
        np.testing.assert_allclose(free.double, 1 / 16, atol=1e-13)
        x = sample(4.0)
        assert np.all(np.abs(x.fields) == 1) and x.double.shape == (3, 6)
        np.testing.assert_allclose(x.trace_error, 0.0, atol=1e-12)
        # Rebuild the last end cut from the saved fields, without QR.
        levels, U = np.linalg.eigh(h)
        half = (U * np.exp(-0.05 * levels)) @ U.T
        ket = np.asarray(trial)
        for plane in np.asarray(x.fields)[::-1]:
            ket = half @ (
                np.exp(np.arccosh(np.exp(0.2)) * plane[:, None]) * (half @ ket)
            )
        rho = ket @ (np.asarray(trial).T / (np.asarray(trial).T @ ket))
        np.testing.assert_allclose(
            x.double[-1, -1], np.mean(np.diag(rho) ** 2), atol=1e-12
        )
        np.testing.assert_allclose(x.kinetic[-1, -1], np.trace(h @ rho) / 2, atol=1e-12)
        with pytest.raises(ValueError, match="real"):
            project(key, 1j * h, trial, 4.0, 0.1, **params)
        with pytest.raises(ValueError, match="stride"):
            project(key, h, trial, 4.0, 0.1, slices=7, sweeps=2)
