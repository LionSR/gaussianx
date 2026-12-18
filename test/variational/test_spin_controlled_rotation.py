"""Tests for Issue #17: Fock-basis Slater primitives, SpinControlledRotation, and Fock Hubbard evaluation."""

import functools
import itertools
import math
import os
import tempfile

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianx import operator, vqs
from gaussianx.gaussian import canonical, fock_slater
from gaussianx.operator import fock_hubbard
from gaussianx.transformations import SpinControlledRotation


# ---------------------------------------------------------------------------
# Helpers for exact small-sector verification
# ---------------------------------------------------------------------------


def _all_sector_indices(n_sites: int, n_occ: int) -> jnp.ndarray:
    combs = list(itertools.combinations(range(n_sites), n_occ))
    if n_occ == 0:
        return jnp.empty((1, 0), dtype=jnp.int32)
    return jnp.asarray(combs, dtype=jnp.int32)


def _random_unitary(rng: np.random.Generator, n: int, *, complex_entries: bool = True) -> jnp.ndarray:
    mat = rng.normal(size=(n, n))
    if complex_entries:
        mat = mat + 1j * rng.normal(size=(n, n))
    q, r = np.linalg.qr(mat)
    diag = np.diag(r)
    phase = np.where(np.abs(diag) > 0, diag / np.where(np.abs(diag) > 0, np.abs(diag), 1.0), 1.0)
    return jnp.asarray(q * phase[None, :])


@functools.partial(jax.jit, static_argnames=("stale_control",))
def _exact_full_fock_expectation(H, state, *, stale_control: bool = False):
    """Exact sum over all Fock states (and canonical eigenlabels) using division-free hamiltonian_action."""
    ref = state.reference if isinstance(state, vqs.NonGaussian) else state
    L = H.hopping.shape[0]
    if isinstance(ref, vqs.SpinSlater):
        n_dn, n_up = ref.down.shape[1], ref.up.shape[1]
        dn_all = _all_sector_indices(L, n_dn)
        up_all = _all_sector_indices(L, n_up)
        n_d, n_u = dn_all.shape[0], up_all.shape[0]
        sd = jnp.repeat(dn_all, n_u, axis=0)
        su = jnp.tile(up_all, (n_d, 1))
        psi, Hpsi = fock_hubbard.hamiltonian_action(H, state, sd, su, stale_control=stale_control)
        return jnp.sum(jnp.conj(psi) * Hpsi)

    # CanonicalSpinSlater: exact Boltzmann-weighted sum over all eigenlabels and Fock states (vectorized).
    dn_all = _all_sector_indices(L, ref.n_dn)
    up_all = _all_sector_indices(L, ref.n_up)
    n_d, n_u = dn_all.shape[0], up_all.shape[0]
    sd = jnp.repeat(dn_all, n_u, axis=0)
    su = jnp.tile(up_all, (n_d, 1))
    dim = n_d * n_u

    log_Z_dn = canonical.canonical_log_partition(ref.x_dn, ref.n_dn)
    log_Z_up = canonical.canonical_log_partition(ref.x_up, ref.n_up)
    bits_a_dn = fock_slater.indices_to_bits(dn_all, L).astype(ref.x_dn.dtype)
    bits_a_up = fock_slater.indices_to_bits(up_all, L).astype(ref.x_up.dtype)
    p_dn = jnp.exp(-(bits_a_dn @ ref.x_dn) - log_Z_dn)
    p_up = jnp.exp(-(bits_a_up @ ref.x_up) - log_Z_up)
    w_all = jnp.outer(p_dn, p_up).ravel()

    sd_grid = jnp.broadcast_to(sd[:, None, :], (dim, dim, ref.n_dn))
    su_grid = jnp.broadcast_to(su[:, None, :], (dim, dim, ref.n_up))
    ad_grid = jnp.broadcast_to(sd[None, :, :], (dim, dim, ref.n_dn))
    au_grid = jnp.broadcast_to(su[None, :, :], (dim, dim, ref.n_up))
    psi, Hpsi = fock_hubbard.hamiltonian_action(
        H, state, sd_grid, su_grid, ad_grid, au_grid, stale_control=stale_control
    )
    per_label = jnp.sum(jnp.conj(psi) * Hpsi, axis=0)
    return jnp.sum(w_all * per_label)


@functools.partial(jax.jit, static_argnames=("stale_control", "use_collapsed"))
def _exact_down_marginal_expectation(
    H, state, *, stale_control: bool = False, use_collapsed: bool = True
):
    """Exact expectation summing P(d) * down_marginal_energy(d) over all C(L, n_dn) down configs."""
    ref = state.reference if isinstance(state, vqs.NonGaussian) else state
    L = H.hopping.shape[0]
    if isinstance(ref, vqs.SpinSlater):
        n_dn = ref.down.shape[1]
        dn_all = _all_sector_indices(L, n_dn)
        probs = jnp.abs(fock_slater.slater_fock_amplitude(ref.down, dn_all)) ** 2
        d_bits = fock_slater.indices_to_bits(dn_all, L)
        vals = fock_hubbard.down_marginal_energy(H, state, d_bits, stale_control=stale_control)
        return jnp.sum(probs * vals)

    dn_all = _all_sector_indices(L, ref.n_dn)
    d_bits = fock_slater.indices_to_bits(dn_all, L)
    n_d = dn_all.shape[0]
    log_Z_dn = canonical.canonical_log_partition(ref.x_dn, ref.n_dn)
    bits_a_dn = fock_slater.indices_to_bits(dn_all, L).astype(ref.x_dn.dtype)
    p_a = jnp.exp(-(bits_a_dn @ ref.x_dn) - log_Z_dn)
    # Vectorized W_dn_all[i] = V_dn[:, dn_all[i]], shape (n_d, L, n_dn)
    W_dn_all = jnp.swapaxes(ref.V_dn[:, dn_all], 0, 1)
    # p_d_given_a[i, j] = |<dn_all[j] | W_dn_all[i]>|^2
    amps = fock_slater.slater_fock_amplitude(W_dn_all[:, None, :, :], dn_all[None, :, :])
    p_d_given_a = jnp.abs(amps) ** 2  # (n_d, n_d)
    if use_collapsed:
        probs = p_a @ p_d_given_a
        vals = fock_hubbard.down_marginal_energy(H, state, d_bits, stale_control=stale_control)
        return jnp.sum(probs * vals)

    # Conditioned on (a_dn, d) — fully vectorized over (i, j)
    d_grid = jnp.broadcast_to(d_bits[None, :, :], (n_d, n_d, L))
    a_grid = jnp.broadcast_to(dn_all[:, None, :], (n_d, n_d, ref.n_dn))
    vals = fock_hubbard.down_marginal_energy(H, state, d_grid, a_grid, stale_control=stale_control)
    return jnp.sum(p_a[:, None] * p_d_given_a * vals)


def _dense_hubbard_matrix(H: operator.Hubbard, n_dn: int, n_up: int) -> jnp.ndarray:
    """Exact small-sector Hubbard matrix in down-then-up Fock ordering for independent verification."""
    h = np.asarray(H.hopping)
    L = h.shape[0]
    U_arr = np.broadcast_to(np.asarray(H.U), (L,))
    dn_all = list(itertools.combinations(range(L), n_dn))
    up_all = list(itertools.combinations(range(L), n_up))
    dn_pos = {c: i for i, c in enumerate(dn_all)}
    up_pos = {c: i for i, c in enumerate(up_all)}
    dim = len(dn_all) * len(up_all)
    mat = np.zeros((dim, dim), dtype=np.complex128)

    for idn, d_comb in enumerate(dn_all):
        d_bits = np.zeros(L, dtype=np.int32)
        d_bits[list(d_comb)] = 1
        for iup, u_comb in enumerate(up_all):
            u_bits = np.zeros(L, dtype=np.int32)
            u_bits[list(u_comb)] = 1
            row = idn * len(up_all) + iup
            # Diagonal onsite + U
            mat[row, row] += np.sum(np.diag(h).real * (d_bits + u_bits)) + np.sum(U_arr * d_bits * u_bits)
            # Down hops: <s | h_{ij} c_i^dag c_j | s'>
            for i in range(L):
                for j in range(L):
                    if i == j or abs(h[i, j]) == 0.0:
                        continue
                    if d_bits[i] == 1 and d_bits[j] == 0:
                        lo, hi = min(i, j), max(i, j)
                        sgn = -1.0 if (np.sum(d_bits[lo + 1 : hi]) % 2) else 1.0
                        dp = tuple(sorted((set(d_comb) - {i}) | {j}))
                        col = dn_pos[dp] * len(up_all) + iup
                        mat[row, col] += h[i, j] * sgn
                    if u_bits[i] == 1 and u_bits[j] == 0:
                        lo, hi = min(i, j), max(i, j)
                        sgn = -1.0 if (np.sum(u_bits[lo + 1 : hi]) % 2) else 1.0
                        up = tuple(sorted((set(u_comb) - {i}) | {j}))
                        col = idn * len(up_all) + up_pos[up]
                        mat[row, col] += h[i, j] * sgn
    return jnp.asarray(mat)


# ---------------------------------------------------------------------------
# Layer 0: fock_slater primitives, nodal AD, and O(L n^2) sampler
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_fock_slater_primitives_nodal_ad_and_sampler():
    """Verify slater_fock_amplitude, smooth nodal AD, log_amplitude, and exact O(L n^2) Fock sampler."""
    with jax.enable_x64():
        rng = np.random.default_rng(1701)

        # 1. Amplitude & log-amplitude vs jnp.linalg.det on real/complex + empty/full sectors
        for complex_entries in (False, True):
            U_full = _random_unitary(rng, 5, complex_entries=complex_entries)
            for n_occ in (0, 1, 2, 5):
                W = U_full[:, :n_occ]
                all_idx = _all_sector_indices(5, n_occ)
                amps = fock_slater.slater_fock_amplitude(W, all_idx)
                signs, logabs = fock_slater.slater_fock_log_amplitude(W, all_idx)
                assert_allclose(jnp.sum(jnp.abs(amps) ** 2), 1.0, atol=1e-13)
                assert_allclose(signs * jnp.exp(logabs), amps, atol=1e-13)
                if n_occ > 0:
                    ref_dets = jnp.linalg.det(W[all_idx, :])
                    assert_allclose(amps, ref_dets, atol=1e-13)
                else:
                    assert_allclose(amps, jnp.ones((1,), dtype=W.dtype), atol=0.0)

        # 2. Smooth exact raw derivatives through a Slater nodal zero (singular submatrix!)
        W_node = jnp.array(
            [
                [1.0, 2.0, 0.5],
                [2.0, 4.0, 1.0],
                [-0.3, 0.7, 1.1],
                [0.4, -0.2, 0.9],
                [0.1, 0.3, -0.8],
            ],
            dtype=jnp.float64,
        )
        idx_sing = jnp.array([0, 1, 2], dtype=jnp.int32)
        assert_allclose(fock_slater.slater_fock_amplitude(W_node, idx_sing), 0.0, atol=1e-14)
        dW = jnp.asarray(rng.normal(size=W_node.shape))
        val, jvp_val = jax.jvp(lambda X: fock_slater.slater_fock_amplitude(X, idx_sing), (W_node,), (dW,))
        grad_W = jax.grad(lambda X: fock_slater.slater_fock_amplitude(X, idx_sing))(W_node)
        h = 1e-6
        fd_val = (
            fock_slater.slater_fock_amplitude(W_node + h * dW, idx_sing)
            - fock_slater.slater_fock_amplitude(W_node - h * dW, idx_sing)
        ) / (2.0 * h)
        assert jnp.isfinite(jvp_val) and bool(jnp.all(jnp.isfinite(grad_W)))
        assert_allclose(jvp_val, fd_val, atol=1e-9)
        assert_allclose(jnp.sum(grad_W * dW), fd_val, atol=1e-9)

        # 3. Exact O(L n^2) projection-determinantal sampler (n=0, n=L, real & complex)
        U_real = _random_unitary(rng, 5, complex_entries=False)
        U_cplx = _random_unitary(rng, 5, complex_entries=True)

        # Edge sectors n=0 and n=L
        s0 = fock_slater.sample_slater_fock(jax.random.PRNGKey(0), U_cplx[:, :0], n_samples=16)
        assert s0.sorted_indices.shape == (16, 0)
        assert_allclose(s0.log_prob, 0.0, atol=0.0)

        sL = fock_slater.sample_slater_fock(jax.random.PRNGKey(1), U_cplx, n_samples=16)
        assert sL.sorted_indices.shape == (16, 5)
        assert bool(jnp.all(sL.sorted_indices == jnp.arange(5)[None, :]))
        assert_allclose(sL.log_prob, 0.0, atol=0.0)

        # Intermediate sectors (real & complex) under jax.jit
        for seed, W in [(10, U_real[:, :2]), (20, U_cplx[:, :3])]:
            L, n = W.shape
            n_samples = 6_000
            draws = jax.jit(lambda k, M: fock_slater.sample_slater_fock(k, M, n_samples=n_samples))(
                jax.random.PRNGKey(seed), W
            )
            assert draws.sorted_indices.shape == (n_samples, n)
            assert draws.log_prob.shape == (n_samples,)
            # Strictly ascending unique indices
            assert bool(jnp.all(jnp.diff(draws.sorted_indices, axis=-1) > 0))
            assert bool(jnp.all((draws.sorted_indices >= 0) & (draws.sorted_indices < L)))

            # Exact Born log_prob matches ln |det W[I, :]|^2 on sampled draws
            exact_amps = jax.jit(fock_slater.slater_fock_amplitude)(W, draws.sorted_indices[:256])
            assert_allclose(draws.log_prob[:256], 2.0 * jnp.log(jnp.abs(exact_amps)), atol=1e-12)

            # Empirical configuration frequencies match exact Born distribution
            all_idx = _all_sector_indices(L, n)
            exact_probs = np.asarray(jnp.abs(fock_slater.slater_fock_amplitude(W, all_idx)) ** 2)
            idx_np = np.asarray(draws.sorted_indices)
            codes_all = np.sum(np.asarray(all_idx) * (L ** np.arange(n)), axis=-1)
            codes_draw = np.sum(idx_np * (L ** np.arange(n)), axis=-1)
            emp_probs = np.array([np.mean(codes_draw == c) for c in codes_all], dtype=np.float64)
            assert_allclose(emp_probs, exact_probs, atol=0.025)


# ---------------------------------------------------------------------------
# Criterion 1: Unitarity, orthogonality, entropy, zero-rot, atomic & dimer
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_criterion1_unitarity_orthogonality_entropy_and_pytree_contracts():
    """Verify unitarity, exact eigenlabel orthogonality (+ non-unitary negative control), entropy, and PyTree/Equinox."""
    with jax.enable_x64():
        rng = np.random.default_rng(1702)
        L = 4

        # 1. Unitarity across real, complex, linear, and conditional_permutation controls
        d_batch = jnp.array(
            [[0, 0, 0, 0], [1, 0, 1, 0], [0, 1, 1, 0], [1, 1, 0, 1], [1, 1, 1, 1]],
            dtype=jnp.int32,
        )
        U_real = SpinControlledRotation(
            B_k=jnp.asarray(rng.normal(scale=0.6, size=(L, L, L))),
            B_0=jnp.asarray(rng.normal(scale=0.4, size=(L, L))),
        )
        U_cplx = SpinControlledRotation(
            B_k=jnp.asarray(rng.normal(scale=0.5, size=(L, L, L)) + 1j * rng.normal(scale=0.5, size=(L, L, L))),
            B_0=jnp.asarray(rng.normal(scale=0.3, size=(L, L)) + 1j * rng.normal(scale=0.3, size=(L, L))),
            chi_1=jnp.asarray(rng.normal(scale=0.7, size=(L,))),
            chi_0=jnp.asarray(0.42),
        )
        U_perm = SpinControlledRotation.conditional_permutation(L)

        for U_test in (U_real, U_cplx, U_perm):
            R = U_test.rotation_matrix(d_batch)
            eye = jnp.broadcast_to(jnp.eye(L, dtype=R.dtype), R.shape)
            assert_allclose(R.conj().mT @ R, eye, atol=1e-13)
            assert_allclose(R @ R.conj().mT, eye, atol=1e-13)
        assert not jnp.iscomplexobj(U_real.rotation_matrix(d_batch))
        assert jnp.iscomplexobj(U_cplx.rotation_matrix(d_batch))

        # 2. Exact orthogonality on all 24 eigenlabels of CanonicalSpinSlater (L=4, n_dn=2, n_up=1)
        V_dn = _random_unitary(rng, L, complex_entries=True)
        V_up = _random_unitary(rng, L, complex_entries=True)
        x_dn = jnp.array([-1.3, -0.2, 0.6, 1.4], dtype=jnp.float64)
        x_up = jnp.array([-0.9, 0.1, 0.5, 1.7], dtype=jnp.float64)
        can_ref = vqs.CanonicalSpinSlater(V_dn=V_dn, V_up=V_up, x_dn=x_dn, x_up=x_up, n_dn=2, n_up=1)
        ng_state = vqs.NonGaussian(can_ref, U_cplx)

        dn_all = _all_sector_indices(L, 2)  # (6, 2)
        up_all = _all_sector_indices(L, 1)  # (4, 1)
        n_d, n_u = dn_all.shape[0], up_all.shape[0]
        sd = jnp.repeat(dn_all, n_u, axis=0)  # (24, 2)
        su = jnp.tile(up_all, (n_d, 1))       # (24, 1)

        # Psi[s, a] = <s | U | a> (vectorized in one jitted call)
        dim24 = n_d * n_u
        sd_2d = jnp.broadcast_to(sd[:, None, :], (dim24, dim24, 2))
        su_2d = jnp.broadcast_to(su[:, None, :], (dim24, dim24, 1))
        ad_2d = jnp.broadcast_to(sd[None, :, :], (dim24, dim24, 2))
        au_2d = jnp.broadcast_to(su[None, :, :], (dim24, dim24, 1))
        Psi = jax.jit(lambda s1, s2, a1, a2: U_cplx.amplitude(can_ref, s1, s2, a1, a2))(
            sd_2d, su_2d, ad_2d, au_2d
        )  # (24, 24)
        Gram = Psi.conj().T @ Psi
        assert_allclose(Gram, jnp.eye(24), atol=1e-13)

        # Importance-sampling orthogonality check via sample_joint on a pure SpinSlater eigenstate
        a0, a1 = 0, 5
        ref_a0 = vqs.SpinSlater(down=V_dn[:, sd[a0]], up=V_up[:, su[a0]])

        @jax.jit
        def _orth_check(key):
            draws = U_cplx.sample_joint(key, ref_a0, n_samples=4_000)
            p0 = U_cplx.amplitude(can_ref, draws.s_dn_idx, draws.s_up_idx, sd[a0], su[a0])
            p1 = U_cplx.amplitude(can_ref, draws.s_dn_idx, draws.s_up_idx, sd[a1], su[a1])
            return draws.log_prob, p0, p1

        lp_draw, psi_a0, psi_a1 = _orth_check(jax.random.PRNGKey(77))
        assert_allclose(lp_draw, 2.0 * jnp.log(jnp.abs(psi_a0)), atol=1e-12)
        est_overlap = jnp.mean(psi_a1 / psi_a0)
        assert float(jnp.abs(est_overlap)) < 0.05

        # Negative control: invalid row-conditioned non-unitary map fails orthogonality!
        d_bits_all = fock_slater.indices_to_bits(sd, L).astype(jnp.float64)
        R_bad = (1.0 + 0.55 * d_bits_all)[:, :, None] * U_cplx.rotation_matrix(d_bits_all)
        Psi_bad_cols = []
        for a in range(n_d * n_u):
            W_dn_a = V_dn[:, sd[a]]
            W_up_a = V_up[:, su[a]]
            amp_dn = fock_slater.slater_fock_amplitude(W_dn_a, sd)
            amp_up = fock_slater.slater_fock_amplitude(jnp.matmul(R_bad, W_up_a), su)
            Psi_bad_cols.append(amp_dn * amp_up)
        Psi_bad = jnp.stack(Psi_bad_cols, axis=-1)
        Gram_bad = Psi_bad.conj().T @ Psi_bad
        assert float(jnp.max(jnp.abs(Gram_bad - jnp.eye(24)))) > 0.3
        # Even after column normalization, distinct eigenlabels are no longer orthogonal!
        Psi_bad_norm = Psi_bad / jnp.linalg.norm(Psi_bad, axis=0, keepdims=True)
        Gram_bad_norm = Psi_bad_norm.conj().T @ Psi_bad_norm
        off_diag_err = jnp.max(jnp.abs(Gram_bad_norm - jnp.eye(24)))
        assert float(off_diag_err) > 0.05

        # 3. Exact entropy invariance & Cauchy-Binet collapsed_density_element spectrum check
        assert_allclose(ng_state.entropy(), can_ref.entropy(), atol=1e-15)
        assert_allclose(vqs.NonGaussian(can_ref, U_perm).entropy(), can_ref.entropy(), atol=1e-15)
        assert float(vqs.NonGaussian(ref_a0, U_cplx).entropy()) == 0.0

        # Build dense 24x24 density matrix via collapsed_density_element (vectorized)
        rho_cb = jax.jit(
            lambda s1, s2, t1, t2: U_cplx.collapsed_density_element(can_ref, s1, s2, t1, t2)
        )(sd_2d, su_2d, ad_2d, au_2d)
        # Cross-check against explicit eigenlabel spectral decomposition Psi diag(p_0) Psi^dagger
        log_Z_dn = canonical.canonical_log_partition(x_dn, 2)
        log_Z_up = canonical.canonical_log_partition(x_up, 1)
        p_dn = jnp.exp(-(fock_slater.indices_to_bits(dn_all, L) @ x_dn) - log_Z_dn)
        p_up = jnp.exp(-(fock_slater.indices_to_bits(up_all, L) @ x_up) - log_Z_up)
        p_joint = jnp.outer(p_dn, p_up).ravel()
        rho_exact = (Psi * p_joint[None, :]) @ Psi.conj().T
        assert_allclose(rho_cb, rho_exact, atol=1e-13)
        assert_allclose(rho_cb, rho_cb.conj().T, atol=1e-13)
        assert_allclose(jnp.trace(rho_cb).real, 1.0, atol=1e-13)
        evals = jnp.linalg.eigvalsh(rho_cb)
        assert_allclose(jnp.sort(evals), jnp.sort(p_joint), atol=1e-12)
        S_dense = -jnp.sum(jnp.where(evals > 1e-15, evals * jnp.log(jnp.maximum(evals, 1e-30)), 0.0))
        assert_allclose(S_dense, ng_state.entropy(), atol=1e-12)

        # 4. PyTree, jit, vmap, grad, and Equinox checkpoint round-trip
        for st in (ng_state, vqs.NonGaussian(can_ref, U_perm)):
            leaves, treedef = jax.tree.flatten(st)
            rebuilt = jax.tree.unflatten(treedef, leaves)
            assert jax.tree.all(jax.tree.map(lambda a, b: jnp.allclose(a, b, atol=0.0), st, rebuilt))
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "spin_ctrl.eqx")
                eqx.tree_serialise_leaves(path, st)
                restored = eqx.tree_deserialise_leaves(path, st)
                assert jax.tree.all(jax.tree.map(lambda a, b: jnp.allclose(a, b, atol=0.0), st, restored))

        batched_U = jax.tree.map(lambda x: jnp.stack([x, x], axis=0), U_cplx)
        R_vmap = jax.jit(jax.vmap(lambda u: u.rotation_matrix(d_batch[1])))(batched_U)
        assert_allclose(R_vmap[0], U_cplx.rotation_matrix(d_batch[1]), atol=1e-14)
        assert_allclose(R_vmap[1], U_cplx.rotation_matrix(d_batch[1]), atol=1e-14)


@pytest.mark.slow
def test_criterion1_zero_rotation_atomic_hubbard_and_exact_dimer():
    """Verify zero-rotation match, atomic-limit conditional permutation vs #16 oracle, and exact 2-site Hubbard dimer."""
    with jax.enable_x64():
        rng = np.random.default_rng(1703)

        # 1. Zero-rotation control matches SpinSlater & CanonicalSpinSlater Hubbard.energy to < 1e-13
        L = 4
        h_raw = rng.normal(size=(L, L)) + 1j * rng.normal(size=(L, L))
        h_mat = jnp.asarray(0.5 * (h_raw + h_raw.conj().T))
        U_site = jnp.array([1.3, 2.7, -0.5, 3.2], dtype=jnp.float64)
        H = operator.Hubbard(h_mat, U_site)
        U_zero = SpinControlledRotation.zero(L)

        W_dn = _random_unitary(rng, L, complex_entries=True)[:, :2]
        W_up = _random_unitary(rng, L, complex_entries=True)[:, :1]
        slater = vqs.SpinSlater(down=W_dn, up=W_up)
        ng_slater = vqs.NonGaussian(slater, U_zero)

        E_sl_ref = slater.expect(H)
        assert_allclose(_exact_full_fock_expectation(H, ng_slater), E_sl_ref, atol=1e-13)
        assert_allclose(_exact_down_marginal_expectation(H, ng_slater), E_sl_ref, atol=1e-13)

        can_ref = vqs.CanonicalSpinSlater.thermal_fermi_sea(h_mat, n_dn=2, n_up=1, beta=1.1)
        ng_can = vqs.NonGaussian(can_ref, U_zero)
        E_can_ref = can_ref.expect(H)
        assert_allclose(_exact_full_fock_expectation(H, ng_can), E_can_ref, atol=1e-13)
        assert_allclose(_exact_down_marginal_expectation(H, ng_can, use_collapsed=True), E_can_ref, atol=1e-13)
        assert_allclose(_exact_down_marginal_expectation(H, ng_can, use_collapsed=False), E_can_ref, atol=1e-13)

        # 2. Conditional permutation matches #16's exact atomic_hubbard_canonical to < 1e-12
        for (n_sites, n_dn, n_up) in [(1, 0, 1), (4, 2, 2), (11, 6, 8), (32, 13, 16)]:
            eye = jnp.eye(n_sites, dtype=jnp.float64)
            x_dn = jnp.zeros(n_sites, dtype=jnp.float64)
            U_perm = SpinControlledRotation.conditional_permutation(n_sites)
            H_doublon = operator.Hubbard(jnp.zeros((n_sites, n_sites), dtype=jnp.float64), 1.0)

            @jax.jit
            def _eval_atomic(key, x_up_arr):
                ref_a = vqs.CanonicalSpinSlater(
                    V_dn=eye, V_up=eye, x_dn=x_dn, x_up=x_up_arr, n_dn=n_dn, n_up=n_up
                )
                st_a = vqs.NonGaussian(ref_a, U_perm)
                draws_a = U_perm.sample_joint(key, ref_a, n_samples=16)
                d_vals_a = fock_hubbard.down_marginal_energy(H_doublon, st_a, draws_a.bits_dn)
                return d_vals_a, st_a.entropy()

            for beta_U in (-3.5, 0.0, 1.7, 6.0):
                oracle = canonical.atomic_hubbard_canonical(n_sites, n_dn, n_up, beta_U)
                x_up = jnp.where(jnp.arange(n_sites) < n_dn, float(beta_U), 0.0)
                d_vals, S = _eval_atomic(jax.random.PRNGKey(n_sites + 100 * n_dn), x_up)
                # Zero-variance identity: every down configuration yields exact oracle doublons!
                assert_allclose(d_vals, jnp.full_like(d_vals, oracle.doublons), rtol=1e-12, atol=1e-12)
                F_beta = beta_U * jnp.mean(d_vals) - S
                assert_allclose(S, oracle.entropy, rtol=1e-12, atol=1e-12)
                assert_allclose(F_beta, oracle.free_energy_beta, rtol=1e-12, atol=1e-12)

        # Full Fock check on (4, 2, 2) atomic Hubbard
        oracle4 = canonical.atomic_hubbard_canonical(4, 2, 2, 2.4)
        ref4 = vqs.CanonicalSpinSlater(
            V_dn=jnp.eye(4), V_up=jnp.eye(4),
            x_dn=jnp.zeros(4), x_up=jnp.array([2.4, 2.4, 0.0, 0.0]),
            n_dn=2, n_up=2,
        )
        st4 = vqs.NonGaussian(ref4, SpinControlledRotation.conditional_permutation(4))
        H_atom4 = operator.Hubbard(jnp.zeros((4, 4)), 1.0)
        assert_allclose(_exact_full_fock_expectation(H_atom4, st4).real, oracle4.doublons, atol=1e-12)

        # 3. Exact 2-site Hubbard dimer (t=1, U=4)
        t_val, U_val = 1.0, 4.0
        h_dimer = jnp.array([[0.0, -t_val], [-t_val, 0.0]], dtype=jnp.float64)
        H_dimer = operator.Hubbard(h_dimer, U_val)
        H_doub = operator.Hubbard(jnp.zeros((2, 2), dtype=jnp.float64), 1.0)
        bonding = jnp.array([[1.0], [1.0]], dtype=jnp.float64) / math.sqrt(2.0)
        ref_dimer = vqs.SpinSlater(down=bonding, up=bonding)

        alpha_star = 0.5 * math.atan2(4.0 * t_val, -U_val)
        E0_exact = 0.5 * (U_val - math.sqrt(U_val**2 + 16.0 * t_val**2))
        D0_exact = math.cos(alpha_star) ** 2

        U_dimer = SpinControlledRotation.dimer(alpha_star)
        st_dimer = vqs.NonGaussian(ref_dimer, U_dimer)

        # Every single Fock state (0,0), (0,1), (1,0), (1,1) has local_energy == E0_exact (exact eigenstate!)
        sd_all = jnp.array([[0], [0], [1], [1]], dtype=jnp.int32)
        su_all = jnp.array([[0], [1], [0], [1]], dtype=jnp.int32)
        e_locs = fock_hubbard.local_energy(H_dimer, st_dimer, sd_all, su_all)
        assert_allclose(e_locs, jnp.full((4,), E0_exact), atol=1e-13)
        assert_allclose(_exact_full_fock_expectation(H_dimer, st_dimer).real, E0_exact, atol=1e-13)

        # Every down bitstring has down_marginal_energy == E0_exact and doublon density == cos^2(alpha*)
        d_pair = jnp.array([[1, 0], [0, 1]], dtype=jnp.int32)
        e_margs = fock_hubbard.down_marginal_energy(H_dimer, st_dimer, d_pair)
        d_margs = fock_hubbard.down_marginal_energy(H_doub, st_dimer, d_pair)
        assert_allclose(e_margs, jnp.full((2,), E0_exact), atol=1e-13)
        assert_allclose(d_margs, jnp.full((2,), D0_exact), atol=1e-13)
        assert_allclose(_exact_full_fock_expectation(H_doub, st_dimer).real, D0_exact, atol=1e-13)

        # Smooth gradient w.r.t. alpha vanishes at alpha* and matches -U sin(2a) - 4t cos(2a)
        def dimer_energy(a):
            st = vqs.NonGaussian(ref_dimer, SpinControlledRotation.dimer(a))
            return fock_hubbard.down_marginal_energy(H_dimer, st, d_pair[0]).real

        assert_allclose(jax.grad(dimer_energy)(alpha_star), 0.0, atol=1e-13)
        a_probe = 0.7
        assert_allclose(
            jax.grad(dimer_energy)(a_probe),
            -U_val * math.sin(2.0 * a_probe) - 4.0 * t_val * math.cos(2.0 * a_probe),
            atol=1e-13,
        )

        # Exact thermal dimer limits via CanonicalSpinSlater
        beta = 1.7
        T = 1.0 / beta
        # (a) Non-interacting thermal dimer (U = 0, alpha = pi/4)
        H_dimer_free = operator.Hubbard(h_dimer, 0.0)
        can_free = vqs.CanonicalSpinSlater.thermal_fermi_sea(h_dimer, n_dn=1, n_up=1, beta=beta)
        st_free = vqs.NonGaussian(can_free, SpinControlledRotation.dimer(0.25 * math.pi))
        F_free_got = _exact_down_marginal_expectation(H_dimer_free, st_free).real - T * st_free.entropy()
        F_free_exact = -2.0 * T * math.log(2.0 * math.cosh(beta * t_val))
        assert_allclose(F_free_got, F_free_exact, atol=1e-13)

        # (b) Atomic thermal dimer (t = 0, alpha = pi/2)
        H_dimer_atom = operator.Hubbard(jnp.zeros((2, 2)), U_val)
        H2 = jnp.array([[1.0, 1.0], [1.0, -1.0]], dtype=jnp.float64) / math.sqrt(2.0)
        can_atom = vqs.CanonicalSpinSlater(
            V_dn=H2, V_up=H2,
            x_dn=jnp.zeros(2), x_up=jnp.array([0.0, beta * U_val]),
            n_dn=1, n_up=1,
        )
        st_atom_d = vqs.NonGaussian(can_atom, SpinControlledRotation.dimer(0.5 * math.pi))
        F_atom_got = _exact_down_marginal_expectation(H_dimer_atom, st_atom_d).real - T * st_atom_d.entropy()
        F_atom_exact = -T * math.log(2.0 + 2.0 * math.exp(-beta * U_val))
        assert_allclose(F_atom_got, F_atom_exact, atol=1e-13)

        # (c) Low-T interacting thermal dimer recovers E0
        can_lowT = vqs.CanonicalSpinSlater.thermal_fermi_sea(h_dimer, n_dn=1, n_up=1, beta=40.0)
        st_lowT = vqs.NonGaussian(can_lowT, SpinControlledRotation.dimer(alpha_star))
        assert_allclose(_exact_down_marginal_expectation(H_dimer, st_lowT).real, E0_exact, atol=1e-12)


# ---------------------------------------------------------------------------
# Criterion 2: Complex Peierls, JW signs, relabeling, control-changing hop & stale negative control
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_criterion2_complex_peierls_jw_signs_relabeling_and_stale_control():
    """Verify Peierls Hermiticity/phase gradient, 4-mode JW signs, relabeling invariance, and stale-control failure."""
    with jax.enable_x64():
        rng = np.random.default_rng(1704)
        L = 4

        # 1. Explicit 4-mode Jordan-Wigner sign checks
        # Hop 0 <-> 2 across occupied site 1 flips sign (-1); across empty site 1 keeps sign (+1).
        assert int(fock_slater.single_hop_sign(jnp.array([1, 1, 0, 0]), 2, 0)) == -1
        assert int(fock_slater.single_hop_sign(jnp.array([1, 1, 0, 0]), 0, 2)) == -1
        assert int(fock_slater.single_hop_sign(jnp.array([1, 0, 0, 1]), 2, 0)) == +1
        assert int(fock_slater.single_hop_sign(jnp.array([1, 1, 1, 0]), 3, 0)) == +1
        assert int(fock_slater.single_hop_sign(jnp.array([1, 1, 1, 0]), 3, 1)) == -1
        assert int(fock_slater.single_hop_sign(jnp.array([0, 1, 1, 1]), 0, 2)) == -1

        # Cross-check NNN hopping (0<->2, 1<->3) with complex phases on SpinSlater vs analytic Hubbard.energy
        h_nnn = jnp.zeros((L, L), dtype=jnp.complex128)
        t_02 = -0.7 * jnp.exp(0.4j)
        t_13 = -0.5 * jnp.exp(-0.3j)
        h_nnn = (
            h_nnn.at[0, 2].set(t_02).at[2, 0].set(jnp.conj(t_02))
            .at[1, 3].set(t_13).at[3, 1].set(jnp.conj(t_13))
            .at[0, 1].set(-1.0).at[1, 0].set(-1.0)
        )
        H_nnn = operator.Hubbard(h_nnn, jnp.array([1.2, 0.8, 2.1, -0.4]))
        sl_nnn = vqs.SpinSlater(
            down=_random_unitary(rng, L, complex_entries=True)[:, :2],
            up=_random_unitary(rng, L, complex_entries=True)[:, :2],
        )
        assert_allclose(
            _exact_full_fock_expectation(H_nnn, vqs.NonGaussian(sl_nnn, SpinControlledRotation.zero(L))),
            sl_nnn.expect(H_nnn),
            atol=1e-13,
        )

        # 2. Complex Peierls hopping t_{ij} = -exp(i * phi): Hermiticity, reverse-hop conjugacy & phase gradient
        def make_peierls_hubbard(phi):
            t_bond = -jnp.exp(1j * phi)
            h = jnp.zeros((L, L), dtype=jnp.complex128)
            for i in range(L):
                j = (i + 1) % L
                h = h.at[i, j].add(t_bond).at[j, i].add(jnp.conj(t_bond))
            h = h + jnp.diag(jnp.array([0.2, -0.3, 0.5, -0.1], dtype=jnp.complex128))
            return operator.Hubbard(h, jnp.array([2.5, 3.0, 1.8, 2.2]))

        phi0 = jnp.asarray(0.63, dtype=jnp.float64)
        H_p = make_peierls_hubbard(phi0)
        edges_p, t_edge_p, _ = fock_slater.hopping_matrix_to_edges(H_p.hopping)

        # Reverse-hop conjugacy check on a connected pair s <-> s'
        b_dn_a = jnp.array([1, 0, 1, 0], dtype=jnp.int32)
        b_dn_b = jnp.array([0, 1, 1, 0], dtype=jnp.int32)
        b_up_0 = jnp.array([1, 1, 0, 0], dtype=jnp.int32)
        hops_a = fock_slater.hubbard_connected_hops(b_dn_a, b_up_0, edges_p, t_edge_p)
        hops_b = fock_slater.hubbard_connected_hops(b_dn_b, b_up_0, edges_p, t_edge_p)
        # Edge 0 is (0, 1)
        assert bool(hops_a.dn_valid[0]) and bool(hops_b.dn_valid[0])
        assert_allclose(hops_a.dn_matrix_elements[0], jnp.conj(hops_b.dn_matrix_elements[0]), atol=1e-15)
        assert_allclose(hops_a.dn_hop_weights[0], -jnp.exp(1j * phi0), atol=1e-15)
        assert_allclose(hops_b.dn_hop_weights[0], -jnp.exp(-1j * phi0), atol=1e-15)

        # Build nontrivial complex SpinControlledRotation (with B_k, B_0, chi_1)
        U_ctrl = SpinControlledRotation(
            B_k=jnp.asarray(rng.normal(scale=0.7, size=(L, L, L)) + 1j * rng.normal(scale=0.5, size=(L, L, L))),
            B_0=jnp.asarray(rng.normal(scale=0.3, size=(L, L)) + 1j * rng.normal(scale=0.3, size=(L, L))),
            chi_1=jnp.array([0.45, -0.62, 0.31, -0.28], dtype=jnp.float64),
            chi_0=jnp.asarray(0.17, dtype=jnp.float64),
        )
        can_p = vqs.CanonicalSpinSlater(
            V_dn=_random_unitary(rng, L, complex_entries=True),
            V_up=_random_unitary(rng, L, complex_entries=True),
            x_dn=jnp.array([-1.1, -0.3, 0.5, 1.3]),
            x_up=jnp.array([-0.8, 0.2, 0.7, 1.5]),
            n_dn=2,
            n_up=2,
        )
        sl_p = vqs.SpinSlater(down=can_p.V_dn[:, :2], up=can_p.V_up[:, :2])
        ng_sl_p = vqs.NonGaussian(sl_p, U_ctrl)
        ng_can_p = vqs.NonGaussian(can_p, U_ctrl)

        # Complex phase gradient g_phi via AD through both local_energy & down_marginal_energy vs FD
        @jax.jit
        def E_fock_phi(phi):
            return _exact_full_fock_expectation(make_peierls_hubbard(phi), ng_sl_p).real

        @jax.jit
        def E_marg_phi(phi):
            return _exact_down_marginal_expectation(make_peierls_hubbard(phi), ng_sl_p).real

        @jax.jit
        def E_can_marg_phi(phi):
            return _exact_down_marginal_expectation(make_peierls_hubbard(phi), ng_can_p).real

        g_fock = jax.jit(jax.grad(E_fock_phi))(phi0)
        g_marg = jax.jit(jax.grad(E_marg_phi))(phi0)
        h_fd = 1e-6
        g_fd = (E_fock_phi(phi0 + h_fd) - E_fock_phi(phi0 - h_fd)) / (2.0 * h_fd)
        assert abs(float(g_fock)) > 0.05
        assert_allclose(g_fock, g_marg, atol=1e-12)
        assert_allclose(g_fock, g_fd, atol=1e-9)

        g_can = jax.jit(jax.grad(E_can_marg_phi))(phi0)
        g_can_fd = (E_can_marg_phi(phi0 + h_fd) - E_can_marg_phi(phi0 - h_fd)) / (2.0 * h_fd)
        assert_allclose(g_can, g_can_fd, atol=1e-9)

        # 3. Simultaneous site & orbital relabeling invariance + spin-block exchange (-1)^{n_up * n_dn}
        # Spin-block exchange sign check across all (n_dn, n_up) in {0..3}^2
        perm_swap = jnp.concatenate((jnp.arange(L, 2 * L), jnp.arange(L)))
        for nd in range(4):
            for nu in range(4):
                d_idx = jnp.arange(nd, dtype=jnp.int32)
                u_idx = jnp.arange(nu, dtype=jnp.int32)
                full_idx = jnp.concatenate((d_idx, L + u_idx))
                got_sgn = int(fock_slater.relabel_fock_sign(full_idx, perm_swap))
                expected_sgn = -1 if ((nd * nu) % 2) else 1
                assert got_sgn == expected_sgn

        # Simultaneous site permutation pi: old site i -> new site pi[i]
        perm = jnp.array([2, 0, 3, 1], dtype=jnp.int32)
        inv_perm = jnp.argsort(perm)
        # P_pi[pi[i], i] = 1 => (P_pi M)[pi[i], :] = M[i, :] => M[inv_perm]
        H_rel = operator.Hubbard(
            H_p.hopping[inv_perm][:, inv_perm],
            H_p.U[inv_perm],
        )
        sl_rel = vqs.SpinSlater(down=sl_p.down[inv_perm], up=sl_p.up[inv_perm])
        U_rel = SpinControlledRotation(
            B_k=U_ctrl.B_k[inv_perm][:, inv_perm, :][:, :, inv_perm],
            B_0=U_ctrl.B_0[inv_perm][:, inv_perm],
            chi_1=U_ctrl.chi_1[inv_perm],
            chi_0=U_ctrl.chi_0,
        )
        ng_rel = vqs.NonGaussian(sl_rel, U_rel)

        dn_all = _all_sector_indices(L, 2)
        up_all = _all_sector_indices(L, 2)
        sd_grid = jnp.repeat(dn_all, up_all.shape[0], axis=0)
        su_grid = jnp.tile(up_all, (dn_all.shape[0], 1))
        sd_new = jnp.sort(perm[sd_grid], axis=-1)
        su_new = jnp.sort(perm[su_grid], axis=-1)
        sgn_dn = fock_slater.relabel_fock_sign(sd_grid, perm)
        sgn_up = fock_slater.relabel_fock_sign(su_grid, perm)

        amps_orig = U_ctrl.amplitude(sl_p, sd_grid, su_grid)
        amps_new = U_rel.amplitude(sl_rel, sd_new, su_new)
        assert_allclose(amps_new, sgn_dn * sgn_up * amps_orig, atol=1e-13)

        eloc_orig = jax.jit(lambda s1, s2: fock_hubbard.local_energy(H_p, ng_sl_p, s1, s2))(
            sd_grid, su_grid
        )
        eloc_new = jax.jit(lambda s1, s2: fock_hubbard.local_energy(H_rel, ng_rel, s1, s2))(
            sd_new, su_new
        )
        assert_allclose(eloc_new, eloc_orig, atol=1e-12)

        assert_allclose(
            _exact_down_marginal_expectation(H_rel, ng_rel),
            _exact_down_marginal_expectation(H_p, ng_sl_p),
            atol=1e-12,
        )

        # 4. Control-changing down hop test + stale-control negative test vs dense Fock matrix!
        H_dense = _dense_hubbard_matrix(H_p, 2, 2)

        # Pure state dense check
        psi_vec = U_ctrl.amplitude(sl_p, sd_grid, su_grid)
        E_dense_sl = jnp.vdot(psi_vec, H_dense @ psi_vec)
        assert abs(float(E_dense_sl.imag)) < 1e-14

        E_loc_ok = _exact_full_fock_expectation(H_p, ng_sl_p, stale_control=False)
        E_marg_ok = _exact_down_marginal_expectation(H_p, ng_sl_p, stale_control=False)
        assert_allclose(E_loc_ok, E_dense_sl, atol=1e-12)
        assert_allclose(E_marg_ok, E_dense_sl, atol=1e-12)
        assert abs(float(E_loc_ok.imag)) < 1e-13

        # Thermal canonical state dense check (vectorized collapsed_density_element)
        dim36 = sd_grid.shape[0]
        rho_can = jax.jit(
            lambda s1, s2, t1, t2: U_ctrl.collapsed_density_element(can_p, s1, s2, t1, t2)
        )(
            jnp.broadcast_to(sd_grid[:, None, :], (dim36, dim36, 2)),
            jnp.broadcast_to(su_grid[:, None, :], (dim36, dim36, 2)),
            jnp.broadcast_to(sd_grid[None, :, :], (dim36, dim36, 2)),
            jnp.broadcast_to(su_grid[None, :, :], (dim36, dim36, 2)),
        )
        E_dense_can = jnp.trace(rho_can @ H_dense)
        assert abs(float(E_dense_can.imag)) < 1e-13
        E_can_loc_ok = _exact_full_fock_expectation(H_p, ng_can_p, stale_control=False)
        E_can_marg_ok = _exact_down_marginal_expectation(H_p, ng_can_p, stale_control=False)
        assert_allclose(E_can_loc_ok, E_dense_can, atol=1e-12)
        assert_allclose(E_can_marg_ok, E_dense_can, atol=1e-12)

        # Unbiased Monte Carlo check with sample_joint + down_marginal_energy (jitted)
        mc_vals = jax.jit(
            lambda k: fock_hubbard.down_marginal_energy(
                H_p, ng_can_p, U_ctrl.sample_joint(k, can_p, n_samples=1500).bits_dn
            )
        )(jax.random.PRNGKey(909))
        mc_mean = float(jnp.mean(mc_vals.real))
        mc_se = float(jnp.std(mc_vals.real) / math.sqrt(1500))
        assert abs(mc_mean - float(E_dense_can.real)) < 4.0 * max(mc_se, 1e-3)

        # Negative control: stale_control=True breaks BOTH energy (by O(1)) AND Hermiticity!
        E_loc_stale = _exact_full_fock_expectation(H_p, ng_sl_p, stale_control=True)
        E_marg_stale = _exact_down_marginal_expectation(H_p, ng_sl_p, stale_control=True)
        assert_allclose(E_loc_stale, E_marg_stale, atol=1e-12)
        assert float(jnp.abs(E_loc_stale - E_dense_sl)) > 0.2

        E_can_stale = _exact_down_marginal_expectation(H_p, ng_can_p, stale_control=True)
        assert float(jnp.abs(E_can_stale - E_dense_can)) > 0.1

        # Hermiticity check on distinct states <psi_a | H | psi_b> vs <psi_b | H | psi_a>*
        # (using two different Slater states under the same U_ctrl):
        # stale_control=False satisfies <psi_a | H | psi_b> = <psi_b | H | psi_a>* to < 1e-13,
        # while stale_control=True breaks Hermiticity by O(1) whenever U depends on d!
        sl_b = vqs.SpinSlater(down=can_p.V_dn[:, [0, 3]], up=can_p.V_up[:, [1, 3]])
        ng_b = vqs.NonGaussian(sl_b, U_ctrl)
        psi_a, Hpsi_a_ok = fock_hubbard.hamiltonian_action(H_p, ng_sl_p, sd_grid, su_grid, stale_control=False)
        psi_b, Hpsi_b_ok = fock_hubbard.hamiltonian_action(H_p, ng_b, sd_grid, su_grid, stale_control=False)
        assert_allclose(jnp.vdot(psi_a, Hpsi_b_ok), jnp.conj(jnp.vdot(psi_b, Hpsi_a_ok)), atol=1e-13)

        _, Hpsi_a_stale = fock_hubbard.hamiltonian_action(H_p, ng_sl_p, sd_grid, su_grid, stale_control=True)
        # Furthermore, Hpsi_a_stale disagrees with H_dense @ psi_a by O(1) and breaks pairwise Hermiticity!
        assert float(jnp.linalg.norm(Hpsi_a_ok - H_dense @ psi_a)) < 1e-12
        assert float(jnp.linalg.norm(Hpsi_a_stale - H_dense @ psi_a)) > 0.5
        # Check Hermiticity defect on a single down-hop pair (d, u) <-> (d', u) with pure down-hop H_dn:
        # On exact action: psi*(s) (H_dn psi)(s) summed over a pair {s, s'} is strictly real;
        # on stale action, the pair sum has a large imaginary part breaking pairwise Hermiticity!
        h_single_bond = jnp.zeros((L, L), dtype=jnp.complex128).at[0, 1].set(-jnp.exp(1j * phi0)).at[1, 0].set(-jnp.exp(-1j * phi0))
        H_bond = operator.Hubbard(h_single_bond, 0.0)
        s_dn_1 = jnp.array([0, 2], dtype=jnp.int32)
        s_dn_2 = jnp.array([1, 2], dtype=jnp.int32)
        s_up_fix = jnp.array([0, 1], dtype=jnp.int32)
        # Only bond (0, 1) connects s_dn_1 <-> s_dn_2 (up sites 0, 1 are both occupied so up hop is blocked!).
        p1, hp1_ok = fock_hubbard.hamiltonian_action(H_bond, ng_sl_p, s_dn_1, s_up_fix, stale_control=False)
        p2, hp2_ok = fock_hubbard.hamiltonian_action(H_bond, ng_sl_p, s_dn_2, s_up_fix, stale_control=False)
        assert_allclose(jnp.conj(p1) * hp1_ok, jnp.conj(jnp.conj(p2) * hp2_ok), atol=1e-13)
        assert abs(float((jnp.conj(p1) * hp1_ok + jnp.conj(p2) * hp2_ok).imag)) < 1e-13

        _, hp1_st = fock_hubbard.hamiltonian_action(H_bond, ng_sl_p, s_dn_1, s_up_fix, stale_control=True)
        _, hp2_st = fock_hubbard.hamiltonian_action(H_bond, ng_sl_p, s_dn_2, s_up_fix, stale_control=True)
        pair_defect = jnp.abs(jnp.conj(p1) * hp1_st - jnp.conj(jnp.conj(p2) * hp2_st))
        assert float(pair_defect) > 1e-3
        assert abs(float((jnp.conj(p1) * hp1_st + jnp.conj(p2) * hp2_st).imag)) > 1e-3

        # Also verify exact dimer ground state loses zero-variance eigenstate property under stale_control=True
        t_d, U_d = 1.0, 4.0
        H_d = operator.Hubbard(jnp.array([[0.0, -t_d], [-t_d, 0.0]]), U_d)
        alpha_d = 0.5 * math.atan2(4.0 * t_d, -U_d)
        bonding2 = jnp.array([[1.0], [1.0]]) / math.sqrt(2.0)
        st_d = vqs.NonGaussian(vqs.SpinSlater(bonding2, bonding2), SpinControlledRotation.dimer(alpha_d))
        sd2 = jnp.array([[0], [0], [1], [1]], dtype=jnp.int32)
        su2 = jnp.array([[0], [1], [0], [1]], dtype=jnp.int32)
        eloc_d_ok = fock_hubbard.local_energy(H_d, st_d, sd2, su2, stale_control=False)
        eloc_d_st = fock_hubbard.local_energy(H_d, st_d, sd2, su2, stale_control=True)
        assert float(jnp.std(eloc_d_ok)) < 1e-13
        assert float(jnp.std(eloc_d_st)) > 0.5


# ---------------------------------------------------------------------------
# Criterion 3: Explicit Wick violation & directed same-spin obstruction
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_criterion3_wick_violation_and_same_spin_obstruction():
    """Verify 2-site & 3-mode thermal Wick violations (+ 3 null controls) and same-spin correlation obstruction."""
    with jax.enable_x64():
        rng = np.random.default_rng(1705)

        # 1. 2-site fixed-(1,1) Wick violation: <n_{1,dn} n_{1,up}> = 1/2 (and 0 swapped) vs Gaussian Wick 1/4
        bonding = jnp.array([[1.0], [1.0]], dtype=jnp.float64) / math.sqrt(2.0)
        ref2 = vqs.SpinSlater(down=bonding, up=bonding)
        H_n1dn_n1up = operator.Hubbard(jnp.zeros((2, 2)), jnp.array([0.0, 1.0]))

        for alpha, expected_n1n1 in [(0.0, 0.5), (0.5 * math.pi, 0.0)]:
            st = vqs.NonGaussian(ref2, SpinControlledRotation.dimer(alpha))
            # Check exact marginals <n_{1,dn}> = 1/2 and <n_{1,up}> = 1/2
            sd = jnp.array([[0], [0], [1], [1]], dtype=jnp.int32)
            su = jnp.array([[0], [1], [0], [1]], dtype=jnp.int32)
            probs = jnp.abs(st.transformation.amplitude(ref2, sd, su)) ** 2
            n1_dn = float(jnp.sum(probs * (sd[:, 0] == 1)))
            n1_up = float(jnp.sum(probs * (su[:, 0] == 1)))
            n1_both = float(jnp.sum(probs * ((sd[:, 0] == 1) & (su[:, 0] == 1))))
            assert_allclose(n1_dn, 0.5, atol=1e-14)
            assert_allclose(n1_up, 0.5, atol=1e-14)
            wick_pred = n1_dn * n1_up
            assert_allclose(wick_pred, 0.25, atol=1e-14)
            assert_allclose(n1_both, expected_n1n1, atol=1e-14)
            assert abs(n1_both - wick_pred) > 0.24
            # Cross-check via down_marginal_energy
            assert_allclose(
                _exact_down_marginal_expectation(H_n1dn_n1up, st).real,
                expected_n1n1,
                atol=1e-14,
            )

        # 2. 3-mode full-rank thermal Wick violation:
        #    Cov(n_c, n_1) = r (1 - r) (v - u) sin^2(alpha) with zero 1-body coherence + 3 null controls.
        L3 = 3
        eye3 = jnp.eye(L3, dtype=jnp.float64)

        def eval_3mode_cov(x_dn, x_up, alpha, n_dn=1, n_up=1):
            ref3 = vqs.CanonicalSpinSlater(
                V_dn=eye3, V_up=eye3, x_dn=x_dn, x_up=x_up, n_dn=n_dn, n_up=n_up
            )
            # Control mode c = site 0 (spin-down); target modes (1, 2) = sites (1, 2) (spin-up).
            # Rotate (1, 2) by angle alpha when d_0 == 1.
            B_k = jnp.zeros((L3, L3, L3), dtype=jnp.float64)
            B_k = B_k.at[0, 2, 1].set(alpha).at[0, 1, 2].set(-alpha)
            U3 = SpinControlledRotation(B_k=B_k)

            # Exact diagonal Fock probabilities via collapsed_density_element
            dn_all = _all_sector_indices(L3, n_dn)
            up_all = _all_sector_indices(L3, n_up)
            sd = jnp.repeat(dn_all, up_all.shape[0], axis=0)
            su = jnp.tile(up_all, (dn_all.shape[0], 1))
            probs = U3.collapsed_density_element(ref3, sd, su, sd, su).real
            assert_allclose(jnp.sum(probs), 1.0, atol=1e-13)

            d_bits = fock_slater.indices_to_bits(sd, L3).astype(jnp.float64)
            u_bits = fock_slater.indices_to_bits(su, L3).astype(jnp.float64)
            nc = d_bits[:, 0]
            n1 = u_bits[:, 1]
            mean_nc = float(jnp.sum(probs * nc))
            mean_n1 = float(jnp.sum(probs * n1))
            mean_nc_n1 = float(jnp.sum(probs * nc * n1))
            cov = mean_nc_n1 - mean_nc * mean_n1

            m_dn, m_up = ref3.occupations()
            r, u, v = float(m_dn[0]), float(m_up[1]), float(m_up[2])
            return cov, r, u, v

        # Nontrivial full-rank point (both n_up=1 and n_up=2 sectors!)
        x_dn_nt = jnp.array([-0.4, 0.3, 0.9], dtype=jnp.float64)
        x_up_nt = jnp.array([0.2, 1.4, -0.9], dtype=jnp.float64)
        alpha_nt = 0.87
        for n_up in (1, 2):
            cov, r, u, v = eval_3mode_cov(x_dn_nt, x_up_nt, alpha_nt, n_dn=1, n_up=n_up)
            expected = r * (1.0 - r) * (v - u) * (math.sin(alpha_nt) ** 2)
            assert 0.1 < r < 0.9 and v > u + 0.2
            assert cov > 0.02  # Strictly positive Wick violation (impossible for normal Gaussian states!)
            assert_allclose(cov, expected, atol=1e-13)

        # Null control 1: r in {0, 1} (empty and full down sectors, plus extreme x_dn_0 = +-80)
        for n_dn_null in (0, 3):
            cov0, r0, _, _ = eval_3mode_cov(x_dn_nt, x_up_nt, alpha_nt, n_dn=n_dn_null, n_up=1)
            assert r0 in (0.0, 1.0)
            assert_allclose(cov0, 0.0, atol=1e-14)
        for x_c_ext in (-80.0, 80.0):
            cov_ext, _, _, _ = eval_3mode_cov(
                jnp.array([x_c_ext, 0.0, 0.0]), x_up_nt, alpha_nt, n_dn=1, n_up=1
            )
            assert_allclose(cov_ext, 0.0, atol=1e-13)

        # Null control 2: u == v (degenerate target mode costs)
        cov_eq, _, u_eq, v_eq = eval_3mode_cov(
            x_dn_nt, jnp.array([-0.5, 0.7, 0.7]), alpha_nt, n_dn=1, n_up=1
        )
        assert_allclose(u_eq, v_eq, atol=1e-15)
        assert_allclose(cov_eq, 0.0, atol=1e-14)

        # Null control 3: alpha == 0
        cov_a0, _, _, _ = eval_3mode_cov(x_dn_nt, x_up_nt, 0.0, n_dn=1, n_up=1)
        assert_allclose(cov_a0, 0.0, atol=1e-14)

        # 3. Directed same-spin correlation obstruction: Cov(n_{i,dn}, n_{j,dn}) <= 0 for ALL i != j
        L4 = 4
        off_mask = ~jnp.eye(L4, dtype=jnp.bool_)
        for trial in range(2):
            cplx = bool(trial % 2)
            V_dn = _random_unitary(rng, L4, complex_entries=cplx)
            V_up = _random_unitary(rng, L4, complex_entries=cplx)
            U_rand = SpinControlledRotation(
                B_k=jnp.asarray(
                    rng.normal(scale=1.2, size=(L4, L4, L4))
                    + (1j * rng.normal(scale=1.2, size=(L4, L4, L4)) if cplx else 0.0)
                ),
                B_0=jnp.asarray(
                    rng.normal(scale=0.8, size=(L4, L4))
                    + (1j * rng.normal(scale=0.8, size=(L4, L4)) if cplx else 0.0)
                ),
                chi_1=jnp.asarray(rng.normal(size=(L4,))),
                chi_0=jnp.asarray(0.5),
            )

            # Pure SpinSlater + trained U_rand
            sl4 = vqs.SpinSlater(down=V_dn[:, :2], up=V_up[:, :2])
            st_sl = vqs.NonGaussian(sl4, U_rand)
            cov_sl = fock_hubbard.exact_density_correlations_down(st_sl)
            assert_allclose(cov_sl, fock_hubbard.exact_density_correlations_down(sl4), atol=1e-14)
            assert_allclose(jnp.sum(cov_sl, axis=-1), 0.0, atol=1e-13)
            assert float(jnp.max(jnp.where(off_mask, cov_sl, -jnp.inf))) <= 1e-15

            # Thermal CanonicalSpinSlater + trained U_rand
            x_dn4 = jnp.asarray(rng.normal(scale=1.5, size=(L4,)))
            x_up4 = jnp.asarray(rng.normal(scale=1.5, size=(L4,)))
            can4 = vqs.CanonicalSpinSlater(V_dn=V_dn, V_up=V_up, x_dn=x_dn4, x_up=x_up4, n_dn=2, n_up=2)
            st_can = vqs.NonGaussian(can4, U_rand)
            cov_can = fock_hubbard.exact_density_correlations_down(st_can)
            assert_allclose(cov_can, fock_hubbard.exact_density_correlations_down(can4), atol=1e-14)
            assert_allclose(jnp.sum(cov_can, axis=-1), 0.0, atol=1e-13)
            assert float(jnp.max(jnp.where(off_mask, cov_can, -jnp.inf))) <= 1e-15

            # Cross-check analytic exact_density_correlations_down against full Fock enumeration
            dn_all = _all_sector_indices(L4, 2)
            up_all = _all_sector_indices(L4, 2)
            sd = jnp.repeat(dn_all, up_all.shape[0], axis=0)
            su = jnp.tile(up_all, (dn_all.shape[0], 1))
            probs = U_rand.collapsed_density_element(can4, sd, su, sd, su).real
            d_bits = fock_slater.indices_to_bits(sd, L4).astype(jnp.float64)
            mean_d = probs @ d_bits
            centered_d = d_bits - mean_d[None, :]
            cov_enum = (centered_d * probs[:, None]).T @ centered_d
            assert_allclose(cov_can, cov_enum, atol=1e-13)

        # Contrast: target spin-up CAN achieve strictly positive Cov(n_{0,up}, n_{1,up}) > 0!
        # L=4, n_dn=1 (uniform over sites 0, 1), n_up=2 (reference occupies (0, 1)).
        # When d_0=1, R_up = I keeps up electrons on (0, 1); when d_1=1, R_up swaps (0,1) <-> (2,3).
        # Result: up electrons occupy (0,1) with prob 1/2 and (2,3) with prob 1/2 => Cov(n_{0,up}, n_{1,up}) = +1/4!
        W_dn_c = jnp.array([[1.0], [1.0], [0.0], [0.0]], dtype=jnp.float64) / math.sqrt(2.0)
        W_up_c = jnp.eye(4, 2, dtype=jnp.float64)
        ref_pos = vqs.SpinSlater(down=W_dn_c, up=W_up_c)
        B_k_pos = jnp.zeros((4, 4, 4), dtype=jnp.float64)
        # On d_1 = 1: rotate (0 <-> 2) and (1 <-> 3) by pi/2
        half_pi = 0.5 * math.pi
        B_k_pos = (
            B_k_pos.at[1, 2, 0].set(half_pi).at[1, 0, 2].set(-half_pi)
            .at[1, 3, 1].set(half_pi).at[1, 1, 3].set(-half_pi)
        )
        U_pos = SpinControlledRotation(B_k=B_k_pos)
        dn_1 = _all_sector_indices(4, 1)
        up_2 = _all_sector_indices(4, 2)
        sd_p = jnp.repeat(dn_1, up_2.shape[0], axis=0)
        su_p = jnp.tile(up_2, (dn_1.shape[0], 1))
        probs_p = jnp.abs(U_pos.amplitude(ref_pos, sd_p, su_p)) ** 2
        u_bits_p = fock_slater.indices_to_bits(su_p, 4).astype(jnp.float64)
        mean_u = probs_p @ u_bits_p
        cov_up_01 = float(jnp.sum(probs_p * (u_bits_p[:, 0] - mean_u[0]) * (u_bits_p[:, 1] - mean_u[1])))
        assert_allclose(cov_up_01, 0.25, atol=1e-13)
        # Meanwhile spin-down remains strictly non-positive off-diagonal!
        cov_dn_pos = fock_hubbard.exact_density_correlations_down(vqs.NonGaussian(ref_pos, U_pos))
        assert float(jnp.max(jnp.where(off_mask, cov_dn_pos, -jnp.inf))) <= 1e-15
