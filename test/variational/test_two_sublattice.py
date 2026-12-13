"""Checkerboard thermodynamics and stationarity against unprojected real space."""

from copy import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from flowngs import holstein, sublattice
from flowngs import two_sublattice as two


def _dense(state, shape):
    coords = np.indices(shape).reshape(len(shape), -1)
    parity = coords.sum(axis=0) % 2
    r = tuple(coords[:, :, None] - coords[:, None, :])
    indices = (*r, parity[:, None], parity[None, :])
    return sublattice.State(
        **{name: two._ifft(x)[indices] for name, x in state.parameters.items()}
    )


def _compare(state, dense, model, T, mu):
    data = two.observables(state, model, T, mu)
    ref = sublattice.observables(dense, model, T, mu)
    for key, value in ref.items():
        # First two C-order sites represent A and B.
        expected = value[:2] if value.ndim else value
        assert_allclose(data[key], expected, atol=2e-10, rtol=0, err_msg=key)


def test_mixed_step():
    model = holstein.nearest_neighbor((4, 6), omega_b=3.0, g=1.3)
    T, mu = 0.7, -0.8
    seed = two.initial_state(model, mu, pairing=(0.6, 0.3), staggered=0.4)
    # Nonstationary, including asymmetric λ and a dispersive phonon field.
    step, _, _ = two.correction(seed, model, T, mu)
    state = jax.tree.map(lambda a, b: a + 0.6 * b, seed, step)
    assert jnp.max(jnp.abs(state.lam - state.lam.mT)) > 1e-5
    dense = _dense(state, model.hopping.shape)
    _compare(state, dense, model, T, mu)
    delta, _, gap = two.correction(state, model, T, mu)
    direct, _, dense_gap = sublattice.correction(dense, model, T, mu)
    assert_allclose(gap, dense_gap, atol=1e-12)
    expanded = _dense(delta, model.hopping.shape)
    for name, value in direct.parameters.items():
        assert_allclose(expanded.parameters[name], value, atol=1e-12, rtol=0)

    # Independently count the two hopping directions and both spins.
    t, _ = sublattice._lattice(model.hopping)
    ref = sublattice.reference(dense, model, T)
    w = dense.lam.T[:, None] - dense.lam.T[None, :]
    u = t * jnp.exp(-jnp.sum((w @ ref.P) * w, axis=-1) / 2)
    L = jnp.diag((-2 * u * ref.rho).sum(axis=1)) + 2 * u * ref.rho
    K = model.omega_b * jnp.eye(t.shape[0]) + 4 * dense.lam @ L @ dense.lam.T
    assert_allclose(dense.K_p + expanded.K_p, K, atol=1e-12, rtol=0)


@pytest.mark.parametrize("pairing,staggered", [(1.0, 0.0), (0.0, 1.0)])
def test_doped_branch(pairing, staggered):
    model = holstein.nearest_neighbor((4, 4), omega_b=10.0, g=5.0)
    T, mu = 0.2, -4.70518289
    opts = {"pairing": pairing, "staggered": staggered, "tol": 1e-11}
    state, _, residual = two.solve(model, T, mu, **opts)
    dense, _, _ = sublattice.solve(model, T, mu, **opts)
    assert residual <= opts["tol"]
    _compare(state, dense, model, T, mu)
    expanded = _dense(state, model.hopping.shape)
    sublattice.solve(model, T, mu, start=expanded, max_steps=0)
    data = two.observables(state, model, T, mu)
    assert data["filling"] > 0.5
    assert data["Delta_0" if pairing else "rho_s"] > 0.1


def test_solver_guards():
    model = holstein.nearest_neighbor((4,), omega_b=2.0, g=0.5)
    seed = two.initial_state(model, -0.2)
    with pytest.raises(RuntimeError, match="residual"):
        two.solve(model, 0.5, -0.2, max_steps=0)
    with pytest.raises(ValueError, match="real singlet"):
        two.solve(model, 0.5, -0.2, start=replace(seed, Delta=1j * seed.Delta))
