"""Occupation patterns of number-conserving Gaussian states against exact probabilities."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx.gaussian import fock_slater


@pytest.mark.parametrize("eigenvalues", [[1.0, 1.0, 0.0, 0.0], [0.9, 0.6, 0.3, 0.0]])
def test_sample_occupations_has_exact_probabilities(eigenvalues):
    n = 40_000
    with jax.enable_x64():
        rng = np.random.default_rng(1)
        U, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
        P = (U * eigenvalues) @ U.conj().T
        keys = jax.random.split(jax.random.key(2), n)
        draws = np.asarray(jax.vmap(lambda k: fock_slater.sample_occupations(k, jnp.asarray(P)))(keys))
    counts = np.bincount(draws @ [1, 2, 4, 8], minlength=16)
    # P(S) = det(D_S P + (1 - D_S)(1 - P)).
    exact = []
    for s in range(16):
        d = np.diag([(s >> i & 1) for i in range(4)])
        exact.append(np.linalg.det(d @ P + (np.eye(4) - d) @ (np.eye(4) - P)).real)
    np.testing.assert_allclose(np.sum(exact), 1.0, atol=1e-12)
    error = np.sqrt(np.maximum(exact, 1e-12) / n)
    assert np.all(np.abs(counts / n - exact) < 5 * error + 1e-9)
