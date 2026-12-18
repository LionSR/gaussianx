"""Unit tests for `gaussianx.geometry.krylov` (including `lanczos_ground_state_restarted`)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianx.geometry import krylov


def _random_hermitian(rng: np.random.Generator, n: int, *, complex_mat: bool, shift: float = 0.0) -> jax.Array:
    A = rng.normal(size=(n, n))
    if complex_mat:
        A = A + 1j * rng.normal(size=(n, n))
    H = 0.5 * (A + A.conj().T)
    if shift != 0.0:
        H = H + shift * np.eye(n)
    return jnp.asarray(H)


@pytest.mark.parametrize("complex_mat", [False, True], ids=["real_sym", "complex_herm"])
@pytest.mark.parametrize("shift", [0.0, 25.0], ids=["indefinite", "positive_definite"])
def test_lanczos_ground_state_restarted_matches_eigh(complex_mat, shift):
    """Compare `lanczos_ground_state_restarted` vs `jnp.linalg.eigh` on real symmetric & complex Hermitian matrices."""
    with jax.enable_x64():
        rng = np.random.default_rng(101 + int(complex_mat) + int(shift))
        n = 48
        H = _random_hermitian(rng, n, complex_mat=complex_mat, shift=shift)
        evals, evecs = jnp.linalg.eigh(H)
        e_exact, psi_exact = evals[0], evecs[:, 0]

        v0_raw = rng.normal(size=(n,)) + (1j * rng.normal(size=(n,)) if complex_mat else 0.0)
        v0 = jnp.asarray(v0_raw)

        # Deliberately small Krylov dimension m=10 forces multiple restarts to converge.
        e0, psi0 = krylov.lanczos_ground_state_restarted(
            lambda v: H @ v, v0, m=10, max_restarts=15, tol=1e-11
        )
        res = jnp.linalg.norm(H @ psi0 - e0 * psi0)
        assert float(res) <= 1e-11
        assert_allclose(jnp.linalg.norm(psi0), 1.0, atol=1e-14)
        assert_allclose(e0, e_exact, atol=1e-11)
        assert_allclose(jnp.abs(jnp.vdot(psi_exact, psi0)), 1.0, atol=1e-10)


def test_lanczos_restarted_real_seed_complex_operator_and_2d_shape():
    """Verify automatic real->complex promotion and multi-D array shapes (e.g. `(D_dn, D_up)`)."""
    with jax.enable_x64():
        rng = np.random.default_rng(202)
        d1, d2 = 6, 7
        n = d1 * d2
        H = _random_hermitian(rng, n, complex_mat=True, shift=12.0)
        evals, evecs = jnp.linalg.eigh(H)

        # Real 2D initial state applied to complex Hermitian matrix-free operator.
        psi_init = jnp.asarray(rng.normal(size=(d1, d2)), dtype=jnp.float64)

        def matvec_2d(psi):
            return (H @ psi.ravel()).reshape((d1, d2))

        e0, psi0 = krylov.lanczos_ground_state_restarted(
            matvec_2d, psi_init, m=12, max_restarts=15, tol=1e-11
        )
        assert psi0.shape == (d1, d2)
        assert jnp.iscomplexobj(psi0)
        res = jnp.linalg.norm(matvec_2d(psi0) - e0 * psi0)
        assert float(res) <= 1e-11
        assert_allclose(e0, evals[0], atol=1e-11)
        assert_allclose(jnp.abs(jnp.vdot(evecs[:, 0], psi0.ravel())), 1.0, atol=1e-10)


def test_lanczos_breakdown_positive_definite_and_exact_eigenvector():
    """Post-breakdown inactive slots must never select padded 0.0 on positive-definite Hamiltonians."""
    with jax.enable_x64():
        # Strictly positive diagonal matrix; invariant subspace of dim 2 while m=12.
        diag = jnp.array([3.0, 5.0, 7.0, 9.0, 11.0], dtype=jnp.float64)
        v_sub = jnp.array([1.0, 1.0, 0.0, 0.0, 0.0], dtype=jnp.float64)

        e_sub, psi_sub = krylov.lanczos_ground_state(lambda v: diag * v, v_sub, m=5)
        assert_allclose(e_sub, 3.0, atol=1e-13)
        assert_allclose(jnp.linalg.norm(psi_sub), 1.0, atol=1e-13)
        assert_allclose(jnp.abs(psi_sub[0]), 1.0, atol=1e-13)

        # Exact ground eigenvector seed on positive-definite matrix across restarts:
        v_exact = jnp.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float64)
        e_r, psi_r = krylov.lanczos_ground_state_restarted(
            lambda v: diag * v, v_exact, m=10, max_restarts=4, tol=1e-12
        )
        assert_allclose(e_r, 3.0, atol=1e-13)
        assert_allclose(jnp.abs(psi_r[0]), 1.0, atol=1e-13)
        assert float(jnp.linalg.norm(diag * psi_r - e_r * psi_r)) < 1e-13


def test_lanczos_restarted_jit_and_vmap_composability():
    """`lanczos_ground_state_restarted` composes cleanly under `jax.jit(jax.vmap(...))`."""
    with jax.enable_x64():
        rng = np.random.default_rng(303)
        batch, n = 4, 24
        Hs = jnp.stack(
            [_random_hermitian(rng, n, complex_mat=True, shift=5.0) for _ in range(batch)]
        )
        v0s = jnp.asarray(rng.normal(size=(batch, n)) + 1j * rng.normal(size=(batch, n)))

        @jax.jit
        def solve_batch(H_batch, v_batch):
            return jax.vmap(
                lambda H, v: krylov.lanczos_ground_state_restarted(
                    lambda x: H @ x, v, m=10, max_restarts=12, tol=1e-11
                )
            )(H_batch, v_batch)

        e0s, psis = solve_batch(Hs, v0s)
        exact_evals = jnp.linalg.eigvalsh(Hs)[:, 0]
        assert_allclose(e0s, exact_evals, atol=1e-11)
        residuals = jax.vmap(lambda H, e, p: jnp.linalg.norm(H @ p - e * p))(Hs, e0s, psis)
        assert bool(jnp.all(residuals <= 1e-11))


def test_lanczos_restarted_invalid_args():
    with pytest.raises(ValueError, match="m >= 1"):
        krylov.lanczos_ground_state_restarted(lambda v: v, jnp.ones(4), m=0)
    with pytest.raises(ValueError, match="max_restarts >= 1"):
        krylov.lanczos_ground_state_restarted(lambda v: v, jnp.ones(4), max_restarts=0)


def test_lanczos_extremal_eigs_stops_at_tolerance():
    """With `tol` the recursion ends once the wanted Ritz pairs converge and applies no further matvec."""
    with jax.enable_x64():
        rng = np.random.default_rng(404)
        n, m = 400, 120
        Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
        spectrum = np.concatenate(([10.0, 7.0], rng.uniform(-1.0, 1.0, size=n - 2)))
        H = jnp.asarray((Q * spectrum) @ Q.T)
        v0 = jnp.asarray(rng.normal(size=n))
        calls = []

        def matvec(x):
            jax.debug.callback(lambda: calls.append(1))
            return H @ x

        for which, target in [("LA", [10.0, 7.0]), ("LM", [10.0, 7.0]), ("SA", np.sort(spectrum)[:2])]:
            calls.clear()
            evals, vecs = krylov.lanczos_extremal_eigs(matvec, v0, k=2, m=m, which=which, tol=1e-10)
            n_stopped = len(calls)
            calls.clear()
            full, _ = krylov.lanczos_extremal_eigs(matvec, v0, k=2, m=m, which=which)
            assert len(calls) == m
            if which != "SA":
                # Two isolated eigenvalues converge long before the subspace is exhausted
                assert n_stopped < m // 3
                assert float(jnp.max(jnp.linalg.norm(vecs @ H - evals[:, None] * vecs, axis=1))) < 1e-8
            assert n_stopped <= m
            assert_allclose(evals, full, atol=1e-8)
            assert_allclose(full, target, atol=1e-8)


def test_lanczos_extremal_eigs_marks_pairs_beyond_an_exhausted_krylov_space():
    """An operator with one distinct eigenvalue exhausts the Krylov space at once: the second pair is missing."""
    with jax.enable_x64():
        v0 = jnp.asarray(np.random.default_rng(7).normal(size=12))
        for which in ("LA", "SA", "LM"):
            evals, vecs = krylov.lanczos_extremal_eigs(lambda x: 3.0 * x, v0, k=2, m=8, which=which, tol=1e-10)
            assert_allclose(evals[0], 3.0, atol=1e-13)
            assert bool(jnp.isnan(evals[1]))
            assert_allclose(jnp.abs(vecs[0]), jnp.abs(v0) / jnp.linalg.norm(v0), atol=1e-13)
            assert_allclose(vecs[1], 0.0, atol=0.0)
