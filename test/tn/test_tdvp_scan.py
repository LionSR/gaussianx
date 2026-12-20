"""Check the padded spin sweep against dense and adaptive-rank evolution."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianx.tn.tdvp import _tdvp2_scan, tdvp2_step

qtn = pytest.importorskip("quimb.tensor")


def _chain(n, chi):
    rng = np.random.default_rng(42)
    x, y, z = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    spinors = rng.normal(size=(n, 2)) + 1j * rng.normal(size=(n, 2))
    spinors[0] = [1, -1j]
    spinors /= np.linalg.norm(spinors, axis=1, keepdims=True)
    state = np.zeros((n, chi, 2, chi), complex)
    state[:, 0, :, 0] = spinors
    # Random local fields and exponentially decaying Z-Z interactions.
    mpo = np.zeros((n, 3, 3, 2, 2), complex)
    mpo[:, 0, 0] = mpo[:, 2, 2] = np.eye(2)
    mpo[:, 0, 1] = z
    mpo[:, 1, 1] = 0.6 * np.eye(2)
    mpo[:, 1, 2] = 0.7 * z
    mpo[:, 0, 2] = np.einsum("ip,pab->iab", rng.normal(size=(n, 3)), [x, y, z])
    return state, mpo


def _operator(w):
    return qtn.MatrixProductOperator([w[0, 0], *w[1:-1], w[-1, :, -1]], shape="lrud")


def _ket(a):
    """Check the padded orthogonality center, then contract using Quimb."""
    assert np.all(a[0, 1:] == 0)
    assert np.all(a[-1, :, :, 1:] == 0)
    assert_allclose(np.linalg.norm(a[0]), 1, atol=1e-12, rtol=0)
    right = a[1:].reshape(len(a) - 1, a.shape[1], -1)
    for b in right:
        assert_allclose(
            b @ b.conj().T, np.diag(np.any(b != 0, axis=1)), atol=1e-11, rtol=0
        )
    return (
        qtn.MatrixProductState([a[0, 0], *a[1:-1], a[-1, :, :, 0]], shape="lpr")
        .to_dense()
        .ravel()
    )


def test_padded_scan_under_jit_vmap_matches_dense_and_drops_null_sectors():
    a, w = _chain(3, 5)
    local = w.copy()
    local[:, 0, 1] = 0
    batch = np.stack([w, local])

    def run(state, mpo, times):
        def step(center, dt):
            return _tdvp2_scan(center, mpo, dt, 10), None

        return jax.lax.scan(step, state, times)[0]

    times = np.array([0.03, 0.07, -0.01])
    with jax.enable_x64():
        got = np.asarray(
            jax.jit(jax.vmap(run, in_axes=(None, 0, None)))(a, batch, times)
        )
    for out, h in zip(got, batch, strict=True):
        energies, vecs = np.linalg.eigh(_operator(h).to_dense())
        expected = vecs @ (
            np.exp(-1j * times.sum() * energies) * (vecs.conj().T @ _ket(a))
        )
        assert_allclose(_ket(out), expected, atol=2e-11, rtol=0)
    # The fully local branch must stay rank one despite the five padded slots.
    assert not np.any(got[1, :, 1:])
    assert not np.any(got[1, :, :, :, 1:])


def test_truncated_scan_matches_quimb_tdvp2_step():
    a, w = _chain(5, 2)
    psi = qtn.MPS_product_state(a[:, 0, :, 0])
    mpo = _operator(w)
    with jax.enable_x64():
        state = jnp.asarray(a)
        for dt in (0.04, 0.06):
            state = _tdvp2_scan(state, w, dt, 12)
            psi = tdvp2_step(psi, mpo, dt, max_bond=2, krylov_m=12)
            assert_allclose(
                _ket(np.asarray(state)), psi.to_dense().ravel(), atol=1e-10, rtol=0
            )
