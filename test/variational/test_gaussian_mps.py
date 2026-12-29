"""Open-chain Gaussian fMPS contraction tests."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import block_diag

from gaussianx.vqs import GaussianFPEPS


def dense_reference(st, ends):
    """Independent dense shifted solve, with no block elimination."""
    A, B, D = map(np.asarray, (st.A, st.B, st.D))
    n, v, _ = D.shape
    f = A.shape[-1]
    chi = v // 2
    g = np.zeros((n * v, n * v), dtype=D.dtype)
    for i in range(n - 1):
        a = slice(i * v, i * v + chi)
        b = slice((i+1) * v + chi, (i+2) * v)
        g[a, b] = np.eye(chi)
        g[b, a] = -np.eye(chi)
    g[chi:v, chi:v] = ends[0]
    g[-v:-chi, -v:-chi] = ends[1]
    Z = block_diag(*D) - g + st.reg * np.eye(n*v)
    B = block_diag(*B)
    out = block_diag(*A) + B @ np.linalg.solve(Z, B.T)
    out = (out - out.T) / 2
    return out.reshape(n, f, n, f).transpose(0, 2, 1, 3)


@pytest.mark.parametrize("n,chi,f", [(1, 2, 1), (3, 2, 1), (9, 4, 2), (7, 1, 1)])
def test_open_chain_dense(n, chi, f):
    with jax.enable_x64():
        size = 2*f + 2*chi
        # Well-conditioned mixed fiducials and endpoint states. Non-TI.
        k = jax.random.normal(jax.random.key(n), (n, size, size), dtype=jnp.float64)
        M = (k-k.mT) / (10*size)
        st = GaussianFPEPS(M, f, chi, dim=1, pure=False, reg=1e-4)
        ends = np.zeros((2,chi,chi))
        if chi % 2 == 0:
            ends[:] = np.kron(np.eye(chi//2), [[0, .7], [-.7, 0]])
        onsite, cross = st.open_chain_covariances(ends=ends)
        ref = dense_reference(st, ends)
        np.testing.assert_allclose(onsite, ref[np.arange(n), np.arange(n)], atol=1e-10)
        np.testing.assert_allclose(cross, ref[np.arange(n-1), np.arange(1,n)], atol=1e-10)


def test_open_chain_homogeneous_gradient_and_product():
    with jax.enable_x64():
        st = GaussianFPEPS.product_vacuum(1, 2, dim=1)
        on, off = st.open_chain_covariances(20)
        np.testing.assert_allclose(on, np.broadcast_to(st.A, on.shape), atol=1e-12)
        np.testing.assert_allclose(off, 0, atol=1e-12)
        # Compare an inhomogeneous stack to the homogeneous convenience API.
        rng = jax.random.key(41)
        K = jax.random.normal(rng, (6,6), dtype=jnp.float64)
        M = (K-K.T)/30
        st = GaussianFPEPS(M, 1, 2, dim=1, pure=False, reg=1e-3)
        on, off = st.open_chain_covariances(5)
        stacked = GaussianFPEPS(jnp.broadcast_to(M,(5,6,6)), 1, 2, dim=1, pure=False, reg=1e-3)
        on2, off2 = stacked.open_chain_covariances()
        np.testing.assert_allclose(on, on2, atol=1e-12)
        np.testing.assert_allclose(off, off2, atol=1e-12)
        def loss(m):
            on, off = GaussianFPEPS(m, 1, 2, dim=1, pure=False, reg=1e-3).open_chain_covariances(5)
            return jnp.sum(on**2) + jnp.sum(off**2)
        grad = jax.grad(loss)(M)
        direction = (K-K.T)
        h = 1e-6
        finite = (loss(M+h*direction)-loss(M-h*direction))/(2*h)
        np.testing.assert_allclose(jnp.sum(grad*direction), finite, rtol=2e-6, atol=2e-8)


def test_open_chain_pure_fiducials():
    with jax.enable_x64():
        n = 7
        keys = jax.random.split(jax.random.key(7), n)
        M = jax.vmap(lambda key: GaussianFPEPS.random(key, 1, 2, dim=1).M)(keys)
        st = GaussianFPEPS(M, 1, 2, dim=1)
        on, off = st.open_chain_covariances()
        ends = np.broadcast_to([[0., 1.], [-1., 0.]], (2, 2, 2))
        ref = dense_reference(st, ends)
        full = ref.transpose(0, 2, 1, 3).reshape(2*n, 2*n)
        np.testing.assert_allclose(full @ full.T, np.eye(2*n), atol=1e-10)
        np.testing.assert_allclose(on, ref[np.arange(n), np.arange(n)], atol=1e-10)
        np.testing.assert_allclose(off, ref[np.arange(n-1), np.arange(1,n)], atol=1e-10)
