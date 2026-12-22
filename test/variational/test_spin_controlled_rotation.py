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


@jax.jit
def _exact_full_fock_expectation(H, state):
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
        psi, Hpsi = fock_hubbard.hamiltonian_action(H, state, sd, su)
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
    psi, Hpsi = fock_hubbard.hamiltonian_action(H, state, sd_grid, su_grid, ad_grid, au_grid)
    per_label = jnp.sum(jnp.conj(psi) * Hpsi, axis=0)
    return jnp.sum(w_all * per_label)


@functools.partial(jax.jit, static_argnames=("use_collapsed",))
def _exact_down_marginal_expectation(H, state, *, use_collapsed: bool = True):
    """Exact expectation summing P(d) * down_marginal_energy(d) over all C(L, n_dn) down configs."""
    ref = state.reference if isinstance(state, vqs.NonGaussian) else state
    L = H.hopping.shape[0]
    if isinstance(ref, vqs.SpinSlater):
        n_dn = ref.down.shape[1]
        dn_all = _all_sector_indices(L, n_dn)
        probs = jnp.abs(fock_slater.slater_fock_amplitude(ref.down, dn_all)) ** 2
        d_bits = fock_slater.indices_to_bits(dn_all, L)
        vals = fock_hubbard.down_marginal_energy(H, state, d_bits)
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
        vals = fock_hubbard.down_marginal_energy(H, state, d_bits)
        return jnp.sum(probs * vals)

    # Conditioned on (a_dn, d) — fully vectorized over (i, j)
    d_grid = jnp.broadcast_to(d_bits[None, :, :], (n_d, n_d, L))
    a_grid = jnp.broadcast_to(dn_all[:, None, :], (n_d, n_d, ref.n_dn))
    vals = fock_hubbard.down_marginal_energy(H, state, d_grid, a_grid)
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


def _sector_grid(L, n_dn, n_up):
    """All (down, up) occupied-site tuples of a sector, the down index running slowest."""
    dn, up = _all_sector_indices(L, n_dn), _all_sector_indices(L, n_up)
    return jnp.repeat(dn, len(up), axis=0), jnp.tile(up, (len(dn), 1))


def _pairs(sd, su):
    """Every ordered pair of sector states: (sd, su) along rows and along columns."""
    n = len(sd)
    rows = [jnp.broadcast_to(x[:, None], (n, n, x.shape[-1])) for x in (sd, su)]
    return rows, [jnp.swapaxes(x, 0, 1) for x in rows]


def _random_rotation(rng, L=4):
    """Complex linear control with a constant generator and number-dependent phases."""
    B = 0.5 * (rng.normal(size=(L + 1, L, L)) + 1j * rng.normal(size=(L + 1, L, L)))
    return SpinControlledRotation(
        B_k=jnp.asarray(B[:L]), B_0=jnp.asarray(B[L]), chi_1=jnp.asarray(0.5 * rng.normal(size=L)), chi_0=jnp.asarray(0.42)
    )


def _random_thermal(rng, n_dn, n_up):
    return vqs.CanonicalSpinSlater(
        V_dn=_random_unitary(rng, 4),
        V_up=_random_unitary(rng, 4),
        x_dn=jnp.array([-1.3, -0.2, 0.6, 1.4]),
        x_up=jnp.array([-0.9, 0.1, 0.5, 1.7]),
        n_dn=n_dn,
        n_up=n_up,
    )


def _peierls_hubbard(phi):
    """Four-site ring with nearest and diagonal complex hops, so that Jordan-Wigner signs matter."""
    nearest, diagonal = -jnp.exp(1j * phi), -0.5 * jnp.exp(-0.5j * phi)
    h = jnp.diag(jnp.array([0.2, -0.3, 0.5, -0.1], dtype=jnp.complex128))
    for i, j, t in ((0, 1, nearest), (1, 2, nearest), (2, 3, nearest), (3, 0, nearest), (0, 2, diagonal), (1, 3, diagonal)):
        h = h.at[i, j].add(t).at[j, i].add(jnp.conj(t))
    return operator.Hubbard(h, jnp.array([2.5, 3.0, 1.8, 2.2]))


# ---------------------------------------------------------------------------
# Slater amplitudes in the Fock basis and their sampler
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_occ", [0, 2, 5])
def test_slater_fock_amplitudes(n_occ):
    """Amplitudes are the minors of the orbital matrix, and the sign-logarithm form agrees with them."""
    with jax.enable_x64():
        W = _random_unitary(np.random.default_rng(1701), 5)[:, :n_occ]
        sites = _all_sector_indices(5, n_occ)
        amplitudes = fock_slater.slater_fock_amplitude(W, sites)
        signs, logabs = fock_slater.slater_fock_log_amplitude(W, sites)
        assert_allclose(amplitudes, np.linalg.det(np.asarray(W)[np.asarray(sites)]) if n_occ else 1.0, atol=1e-13)
        assert_allclose(signs * jnp.exp(logabs), amplitudes, atol=1e-13)


def test_slater_amplitude_gradient_at_a_node():
    """Where the occupied rows are linearly dependent the amplitude is zero, and its gradient is the cofactor matrix."""
    with jax.enable_x64():
        W = jnp.array([[1.0, 2.0, 0.5], [2.0, 4.0, 1.0], [-0.3, 0.7, 1.1], [0.4, -0.2, 0.9]])
        value, gradient = jax.value_and_grad(fock_slater.slater_fock_amplitude)(W, jnp.array([0, 1, 2]))
        a, b, c = np.asarray(W[:3])
        assert_allclose(value, 0.0, atol=1e-14)
        assert_allclose(gradient[:3], [np.cross(b, c), np.cross(c, a), np.cross(a, b)], atol=1e-12)
        assert_allclose(gradient[3], 0.0, atol=0.0)


def test_slater_fock_sampler():
    """Samples are ascending site tuples drawn with the Born probabilities that the sampler reports."""
    with jax.enable_x64():
        U = _random_unitary(np.random.default_rng(1701), 5)
        empty = fock_slater.sample_slater_fock(jax.random.key(0), U[:, :0], n_samples=16)
        assert empty.sorted_indices.shape == (16, 0)
        full = fock_slater.sample_slater_fock(jax.random.key(1), U, n_samples=16)
        assert jnp.all(full.sorted_indices == jnp.arange(5))
        assert_allclose(jnp.stack([empty.log_prob, full.log_prob]), 0.0, atol=1e-12)

        W, n_samples = U[:, :3], 6_000
        draws = jax.jit(lambda key: fock_slater.sample_slater_fock(key, W, n_samples=n_samples))(jax.random.key(20))
        sites = _all_sector_indices(5, 3)
        probabilities = jnp.abs(fock_slater.slater_fock_amplitude(W, sites)) ** 2
        which = jnp.all(draws.sorted_indices[:, None] == sites, axis=-1)
        assert jnp.all(jnp.sum(which, axis=-1) == 1)
        assert_allclose(draws.log_prob, jnp.log(probabilities)[jnp.argmax(which, axis=-1)], atol=1e-12)
        assert_allclose(jnp.mean(which, axis=0), probabilities, atol=0.025)


# ---------------------------------------------------------------------------
# Unitarity, entropy, and solvable limits
# ---------------------------------------------------------------------------


def test_rotation_matrices_are_unitary():
    """Each control configuration selects a unitary; serialization and batching keep the layer intact."""
    with jax.enable_x64():
        controls = jnp.array([[0, 0, 0, 0], [1, 0, 1, 0], [0, 1, 1, 0], [1, 1, 1, 1]])
        layer = _random_rotation(np.random.default_rng(1702))
        for U in (layer, SpinControlledRotation.conditional_permutation(4)):
            rotations = U.rotation_matrix(controls)
            assert_allclose(rotations.conj().mT @ rotations, np.broadcast_to(np.eye(4), (4, 4, 4)), atol=1e-13)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "layer.eqx")
            eqx.tree_serialise_leaves(path, layer)
            assert eqx.tree_equal(layer, eqx.tree_deserialise_leaves(path, layer))
        batch = jax.tree.map(lambda x: jnp.stack([x, 0.5 * x]), layer)
        batched = jax.vmap(lambda u: u.rotation_matrix(controls))(batch)
        assert_allclose(batched[0], layer.rotation_matrix(controls), atol=1e-14)


def test_thermal_density_matrix_keeps_its_spectrum():
    """U maps the 24 eigenstates to an orthonormal set, and the collapsed density matrix is their thermal mixture."""
    with jax.enable_x64():
        rng = np.random.default_rng(1702)
        reference, U = _random_thermal(rng, 2, 1), _random_rotation(rng)
        sd, su = _sector_grid(4, 2, 1)
        rows, columns = _pairs(sd, su)
        psi = jax.jit(U.amplitude)(reference, *rows, *columns)
        assert_allclose(psi.conj().T @ psi, jnp.eye(24), atol=1e-13)

        log_p = 0.0
        for sites, x, n in ((sd, reference.x_dn, 2), (su, reference.x_up, 1)):
            log_p += -(fock_slater.indices_to_bits(sites, 4) @ x) - canonical.canonical_log_partition(x, n)
        rho = jax.jit(U.collapsed_density_element)(reference, *rows, *columns)
        assert_allclose(rho, (psi * jnp.exp(log_p)) @ psi.conj().T, atol=1e-13)
        assert_allclose(vqs.NonGaussian(reference, U).entropy(), -jnp.sum(jnp.exp(log_p) * log_p), atol=1e-12)


@pytest.mark.parametrize("n_sites, n_dn, n_up", [(1, 0, 1), (11, 6, 8)])
def test_conditional_permutation_solves_the_atomic_limit(n_sites, n_dn, n_up):
    """The conditional permutation gives the exact doublon number on every sample, and the exact free energy."""
    with jax.enable_x64():
        eye = jnp.eye(n_sites)
        U = SpinControlledRotation.conditional_permutation(n_sites)
        doublons = operator.Hubbard(jnp.zeros((n_sites, n_sites)), 1.0)

        @jax.jit
        def evaluate(beta_U):
            x_up = jnp.where(jnp.arange(n_sites) < n_dn, beta_U, 0.0)
            reference = vqs.CanonicalSpinSlater(
                V_dn=eye, V_up=eye, x_dn=jnp.zeros(n_sites), x_up=x_up, n_dn=n_dn, n_up=n_up
            )
            state = vqs.NonGaussian(reference, U)
            draws = U.sample_joint(jax.random.key(1), reference, n_samples=16)
            return fock_hubbard.down_marginal_energy(doublons, state, draws.bits_dn), state.entropy()

        for beta_U in (-3.5, 1.7):
            exact = canonical.atomic_hubbard_canonical(n_sites, n_dn, n_up, beta_U)
            by_sample, entropy = evaluate(beta_U)
            assert_allclose(by_sample, jnp.full(16, exact.doublons), rtol=1e-12, atol=1e-12)
            assert_allclose(entropy, exact.entropy, rtol=1e-12, atol=1e-12)
            assert_allclose(beta_U * exact.doublons - entropy, exact.free_energy_beta, rtol=1e-12, atol=1e-12)


def test_conditional_permutation_with_trainable_rotation():
    """Composed conditional_permutation applies exp(A(d)) P(d), preserves entropy, and differentiates smoothly."""
    with jax.enable_x64():
        rng = np.random.default_rng(1706)
        L = 4
        controls = jnp.array([[0, 0, 1, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0]])
        U_perm = SpinControlledRotation.conditional_permutation(L)
        U_zero = SpinControlledRotation.zero(L, mode="conditional_permutation", dtype=jnp.float64)
        assert_allclose(U_zero.rotation_matrix(controls), U_perm.rotation_matrix(controls), atol=1e-14)

        B_k = jnp.asarray(0.2 * rng.normal(size=(L, L, L)))
        B_0 = jnp.asarray(0.2 * rng.normal(size=(L, L)))
        U_lin = SpinControlledRotation(B_k=B_k, B_0=B_0, mode="linear")
        U_comp = SpinControlledRotation(B_k=B_k, B_0=B_0, mode="conditional_permutation")

        R_comp = U_comp.rotation_matrix(controls)
        R_expected = U_lin.rotation_matrix(controls) @ U_perm.rotation_matrix(controls)
        assert_allclose(R_comp, R_expected, atol=1e-13)
        assert_allclose(R_comp.conj().mT @ R_comp, np.broadcast_to(np.eye(L), (4, L, L)), atol=1e-13)

        # Complex generators also compose smoothly into unitary rotations.
        B_k_c = B_k + 1j * jnp.asarray(0.1 * rng.normal(size=(L, L, L)))
        B_0_c = B_0 + 1j * jnp.asarray(0.1 * rng.normal(size=(L, L)))
        U_comp_c = SpinControlledRotation(B_k=B_k_c, B_0=B_0_c, mode="conditional_permutation")
        R_comp_c = U_comp_c.rotation_matrix(controls)
        assert_allclose(
            R_comp_c,
            SpinControlledRotation(B_k=B_k_c, B_0=B_0_c, mode="linear").rotation_matrix(controls)
            @ U_perm.rotation_matrix(controls),
            atol=1e-13,
        )
        assert_allclose(R_comp_c.conj().mT @ R_comp_c, np.broadcast_to(np.eye(L), (4, L, L)), atol=1e-13)

        H = _peierls_hubbard(0.25)
        ref = _random_thermal(rng, 2, 2)
        sd, su = _sector_grid(L, 2, 2)
        rows, cols = _pairs(sd, su)
        psi = jax.jit(U_comp.amplitude)(ref, *rows, *cols)
        assert_allclose(psi.conj().T @ psi, jnp.eye(len(sd)), atol=1e-12)

        state = vqs.NonGaussian(ref, U_comp)
        e_full = _exact_full_fock_expectation(H, state).real
        e_dm = _exact_down_marginal_expectation(H, state).real
        assert_allclose(e_dm, e_full, atol=1e-12)

        def energy_of_theta(theta):
            u = SpinControlledRotation(
                B_k=B_k.at[0, 0, 1].add(theta),
                B_0=B_0.at[1, 2].add(0.5 * theta),
                mode="conditional_permutation",
            )
            return _exact_down_marginal_expectation(H, vqs.NonGaussian(ref, u)).real

        g_ad = float(jax.grad(energy_of_theta)(0.0))
        eps = 1e-6
        g_fd = float((energy_of_theta(eps) - energy_of_theta(-eps)) / (2.0 * eps))
        assert_allclose(g_ad, g_fd, rtol=1e-6, atol=1e-7)


def test_canonical_spin_slater_atomic_mott_and_free_energy():
    """CanonicalSpinSlater.atomic_mott and fock_hubbard.atomic_mott_reference match dense Fock traces."""
    with jax.enable_x64():
        L = 4
        # Nonzero complex Peierls hopping, site-dependent diagonal potential, and site-dependent U_i.
        base = _peierls_hubbard(0.4)
        onsite = jnp.array([-0.7, 0.3, -0.2, 0.9])
        U_sites = jnp.array([5.0, 7.0, 9.0, 11.0])
        H = operator.Hubbard(base.hopping + jnp.diag(onsite), U_sites)

        for n_dn, n_up in ((2, 2), (2, 1), (0, 2)):
            for T in (0.7, 2.3):
                ref, mott_F = fock_hubbard.atomic_mott_reference(H, n_dn, n_up, T)
                direct = vqs.CanonicalSpinSlater.atomic_mott(
                    L, n_dn, n_up, float(jnp.mean(U_sites)) / T, dtype=jnp.float64
                )
                assert_allclose(ref.V_dn, jnp.eye(L), atol=1e-15)
                assert_allclose(ref.V_up, jnp.eye(L), atol=1e-15)
                assert_allclose(jnp.mean(ref.x_dn), 0.0, atol=1e-15)
                assert_allclose(jnp.mean(ref.x_up), 0.0, atol=1e-15)
                assert_allclose(ref.x_up, direct.x_up, atol=1e-14)

                state = vqs.NonGaussian(ref, SpinControlledRotation.conditional_permutation(L))
                e_full = _exact_full_fock_expectation(H, state).real
                e_dm = _exact_down_marginal_expectation(H, state).real
                assert_allclose(e_dm, e_full, atol=1e-12)
                assert_allclose(e_full - T * state.entropy(), mott_F, atol=1e-12)

        # Attractive interaction and smooth jit/grad w.r.t. temperature T.
        H_attr = operator.Hubbard(base.hopping, -3.5)
        f_of_T = jax.jit(lambda temp: fock_hubbard.atomic_mott_reference(H_attr, 2, 2, temp)[1])
        T0, eps = 1.25, 1e-6
        g_ad = float(jax.grad(f_of_T)(T0))
        g_fd = float((f_of_T(T0 + eps) - f_of_T(T0 - eps)) / (2.0 * eps))
        assert_allclose(g_ad, g_fd, rtol=1e-6, atol=1e-7)


def test_select_spin_controlled_chart():
    """Variational chart selection picks 'linear' at weak coupling and 'conditional_permutation' at strong coupling."""
    with jax.enable_x64():
        T = 1.0
        H_weak = operator.Hubbard.square((2, 2), U=2.0, t=1.0, pbc=False)
        gauss_weak = vqs.CanonicalSpinSlater.thermal_fermi_sea(H_weak.hopping, n_dn=2, n_up=2, beta=1.0 / T)
        sel_weak = fock_hubbard.select_spin_controlled_chart(H_weak, gauss_weak, T, chart="auto")
        assert sel_weak.mode == "linear"
        assert sel_weak.reference is gauss_weak
        assert sel_weak.mott_free_energy is not None
        assert float(sel_weak.gaussian_free_energy) < float(sel_weak.mott_free_energy)

        H_strong = operator.Hubbard.square((2, 2), U=12.0, t=1.0, pbc=False)
        gauss_strong = vqs.CanonicalSpinSlater.thermal_fermi_sea(H_strong.hopping, n_dn=2, n_up=2, beta=1.0 / T)
        sel_strong = fock_hubbard.select_spin_controlled_chart(H_strong, gauss_strong, T, chart="auto")
        assert sel_strong.mode == "conditional_permutation"
        assert sel_strong.mott_free_energy is not None
        assert float(sel_strong.mott_free_energy) < float(sel_strong.gaussian_free_energy)
        mott_state = vqs.NonGaussian(
            sel_strong.reference, SpinControlledRotation.conditional_permutation(4)
        )
        assert_allclose(
            _exact_full_fock_expectation(H_strong, mott_state).real - T * mott_state.entropy(),
            sel_strong.mott_free_energy,
            atol=1e-12,
        )

        # Explicit overrides and T = 0 handling.
        assert fock_hubbard.select_spin_controlled_chart(H_strong, gauss_strong, T, chart="linear").mode == "linear"
        assert (
            fock_hubbard.select_spin_controlled_chart(
                H_weak, gauss_weak, T, chart="conditional_permutation"
            ).mode
            == "conditional_permutation"
        )

        _, V0 = jnp.linalg.eigh(H_weak.hopping)
        slater = vqs.SpinSlater(down=V0[:, :2], up=V0[:, :2])
        sel_t0 = fock_hubbard.select_spin_controlled_chart(H_weak, slater, 0.0, chart="auto")
        assert sel_t0.mode == "linear"
        assert sel_t0.reference is slater
        assert sel_t0.mott_free_energy is None
        assert_allclose(sel_t0.gaussian_free_energy, slater.expect(H_weak), atol=1e-13)

        with pytest.raises(ValueError, match="T > 0"):
            fock_hubbard.select_spin_controlled_chart(H_weak, slater, 0.0, chart="conditional_permutation")
        with pytest.raises(ValueError, match="Unknown chart"):
            fock_hubbard.select_spin_controlled_chart(H_weak, gauss_weak, T, chart="bogus")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="non-negative"):
            fock_hubbard.select_spin_controlled_chart(H_weak, gauss_weak, -0.5)


def test_hubbard_dimer():
    """One angle solves the two-site Hubbard model: the local energy is constant, and the thermal limits are exact."""
    with jax.enable_x64():
        t, U, beta = 1.0, 4.0, 1.7
        h = jnp.array([[0.0, -t], [-t, 0.0]])
        H = operator.Hubbard(h, U)
        bonding = jnp.array([[1.0], [1.0]]) / math.sqrt(2.0)
        reference = vqs.SpinSlater(down=bonding, up=bonding)
        downs = jnp.array([[1, 0], [0, 1]])

        @jax.jit
        def energies(alpha):
            state = vqs.NonGaussian(reference, SpinControlledRotation.dimer(alpha))
            marginal = fock_hubbard.down_marginal_energy(H, state, downs).real
            return fock_hubbard.local_energy(H, state, *_sector_grid(2, 1, 1)), marginal

        alpha = 0.5 * math.atan2(4.0 * t, -U)
        ground = 0.5 * (U - math.sqrt(U**2 + 16.0 * t**2))
        for values in energies(alpha):
            assert_allclose(values, jnp.full(values.shape, ground), atol=1e-13)
        slope = jax.jit(jax.grad(lambda a: energies(a)[1][0]))(0.7)
        assert_allclose(slope, -U * math.sin(1.4) - 4.0 * t * math.cos(1.4), atol=1e-13)

        # Free particles (alpha = pi/4) and isolated atoms (alpha = pi/2) at finite temperature
        free = vqs.CanonicalSpinSlater.thermal_fermi_sea(h, n_dn=1, n_up=1, beta=beta)
        hadamard = jnp.array([[1.0, 1.0], [1.0, -1.0]]) / math.sqrt(2.0)
        atoms = vqs.CanonicalSpinSlater(
            V_dn=hadamard, V_up=hadamard, x_dn=jnp.zeros(2), x_up=jnp.array([0.0, beta * U]), n_dn=1, n_up=1
        )
        for hamiltonian, thermal, angle, exact in (
            (operator.Hubbard(h, 0.0), free, 0.25 * math.pi, -2.0 * math.log(2.0 * math.cosh(beta * t))),
            (operator.Hubbard(0.0 * h, U), atoms, 0.5 * math.pi, -math.log(2.0 + 2.0 * math.exp(-beta * U))),
        ):
            state = vqs.NonGaussian(thermal, SpinControlledRotation.dimer(angle))
            energy = _exact_down_marginal_expectation(hamiltonian, state).real
            assert_allclose(beta * energy - state.entropy(), exact, atol=1e-12)


# ---------------------------------------------------------------------------
# Energies against dense Fock space
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["pure", "thermal"])
def test_energies_match_dense_fock(kind):
    """Both energy evaluations match the dense Hubbard matrix with complex hops, where hops change the control."""
    with jax.enable_x64():
        rng = np.random.default_rng(1704)
        H, U, reference = _peierls_hubbard(0.63), _random_rotation(rng), _random_thermal(rng, 2, 2)
        sd, su = _sector_grid(4, 2, 2)
        H_dense = _dense_hubbard_matrix(H, 2, 2)
        if kind == "pure":
            reference = vqs.SpinSlater(down=reference.V_dn[:, :2], up=reference.V_up[:, :2])
            state = vqs.NonGaussian(reference, U)
            psi, H_psi = jax.jit(fock_hubbard.hamiltonian_action)(H, state, sd, su)
            assert_allclose(H_psi, H_dense @ psi, atol=1e-12)
            exact = jnp.vdot(psi, H_dense @ psi)
        else:
            state = vqs.NonGaussian(reference, U)
            rows, columns = _pairs(sd, su)
            exact = jnp.trace(jax.jit(U.collapsed_density_element)(reference, *rows, *columns) @ H_dense)
            by_label = _exact_down_marginal_expectation(H, state, use_collapsed=False)
            assert_allclose(by_label, exact, atol=1e-12)
        assert_allclose(_exact_full_fock_expectation(H, state), exact, atol=1e-12)
        assert_allclose(_exact_down_marginal_expectation(H, state), exact, atol=1e-12)


def test_energy_gradient_in_the_peierls_phase():
    """The thermal energy has the derivative Tr(rho dH/dphi), which is linear in the hopping matrix."""
    with jax.enable_x64():
        rng = np.random.default_rng(1704)
        state = vqs.NonGaussian(_random_thermal(rng, 2, 2), _random_rotation(rng))

        @jax.jit
        def energy_and_slope(phi):
            return jax.value_and_grad(lambda x: _exact_down_marginal_expectation(_peierls_hubbard(x), state).real)(phi)

        phi, step = 0.63, 1e-5
        (_, slope), (up, _), (down, _) = (energy_and_slope(x) for x in (phi, phi + step, phi - step))
        assert abs(slope) > 0.05
        assert_allclose(slope, (up - down) / (2.0 * step), atol=1e-8)


def test_relabeling_sites_and_spins():
    """Amplitudes pick up the fermionic permutation sign, and local energies stay unchanged."""
    with jax.enable_x64():
        L = 4
        for occupied, created, removed, sign in (
            ([1, 1, 0, 0], 2, 0, -1), ([1, 0, 0, 1], 2, 0, 1), ([1, 1, 1, 0], 3, 0, 1), ([1, 1, 1, 0], 3, 1, -1)
        ):  # fmt: skip
            assert int(fock_slater.single_hop_sign(jnp.array(occupied), created, removed)) == sign
        # Exchanging the two spin blocks gives (-1)^(n_dn n_up).
        exchange = jnp.roll(jnp.arange(2 * L), L)
        for n_dn, n_up in ((1, 1), (1, 2), (3, 3)):
            occupied = jnp.concatenate([jnp.arange(n_dn), L + jnp.arange(n_up)])
            assert int(fock_slater.relabel_fock_sign(occupied, exchange)) == (-1) ** (n_dn * n_up)

        rng = np.random.default_rng(1705)
        H, U, thermal = _peierls_hubbard(0.63), _random_rotation(rng), _random_thermal(rng, 2, 2)
        down, up = thermal.V_dn[:, :2], thermal.V_up[:, :2]
        new_site = jnp.array([2, 0, 3, 1])
        old = jnp.argsort(new_site)
        H_new = operator.Hubbard(H.hopping[old][:, old], H.U[old])
        U_new = SpinControlledRotation(
            B_k=U.B_k[old][:, old][:, :, old], B_0=U.B_0[old][:, old], chi_1=U.chi_1[old], chi_0=U.chi_0
        )

        @jax.jit
        def evaluate(H, U, down, up, sd, su):
            state = vqs.NonGaussian(vqs.SpinSlater(down=down, up=up), U)
            return U.amplitude(state.reference, sd, su), fock_hubbard.local_energy(H, state, sd, su)

        sd, su = _sector_grid(L, 2, 2)
        amplitude, energy = evaluate(H, U, down, up, sd, su)
        moved = (jnp.sort(new_site[x], axis=-1) for x in (sd, su))
        new_amplitude, new_energy = evaluate(H_new, U_new, down[old], up[old], *moved)
        sign = fock_slater.relabel_fock_sign(sd, new_site) * fock_slater.relabel_fock_sign(su, new_site)
        assert_allclose(new_amplitude, sign * amplitude, atol=1e-13)
        assert_allclose(new_energy, energy, atol=1e-11)


# ---------------------------------------------------------------------------
# Correlations beyond Wick's theorem
# ---------------------------------------------------------------------------


def test_control_and_target_densities_are_correlated():
    """Rotating two up modes when site 0 holds a down electron gives Cov = r (1 - r) (v - u) sin^2(alpha).

    The state has no coherence between these modes, so Wick's theorem would give zero.
    """
    with jax.enable_x64():
        alpha, eye = 0.87, jnp.eye(3)
        B = jnp.zeros((3, 3, 3)).at[0, 2, 1].set(alpha).at[0, 1, 2].set(-alpha)
        U = SpinControlledRotation(B_k=B)
        for n_up in (1, 2):
            reference = vqs.CanonicalSpinSlater(
                V_dn=eye, V_up=eye, x_dn=jnp.array([-0.4, 0.3, 0.9]), x_up=jnp.array([0.2, 1.4, -0.9]), n_dn=1, n_up=n_up
            )
            sd, su = _sector_grid(3, 1, n_up)
            p = jax.jit(U.collapsed_density_element)(reference, sd, su, sd, su).real
            control, target = fock_slater.indices_to_bits(sd, 3)[:, 0], fock_slater.indices_to_bits(su, 3)[:, 1]
            covariance = p @ (control * target) - (p @ control) * (p @ target)
            (r, *_), (_, u, v) = reference.occupations()
            assert covariance > 0.02
            assert_allclose(covariance, r * (1.0 - r) * (v - u) * math.sin(alpha) ** 2, atol=1e-13)


def test_only_the_target_spin_can_bunch():
    """Down densities keep the non-positive covariances of the reference; up electrons can gain Cov = +1/4."""
    with jax.enable_x64():
        rng = np.random.default_rng(1705)
        reference, U = _random_thermal(rng, 2, 2), _random_rotation(rng)
        state = vqs.NonGaussian(reference, U)
        covariance = fock_hubbard.exact_density_correlations_down(state)
        sd, su = _sector_grid(4, 2, 2)
        p = jax.jit(U.collapsed_density_element)(reference, sd, su, sd, su).real
        assert_allclose(covariance, np.cov(fock_slater.indices_to_bits(sd, 4).T, aweights=p, ddof=0), atol=1e-13)
        assert jnp.max(covariance - jnp.diag(jnp.diag(covariance))) <= 1e-15

        # A down electron on site 1 moves the up pair from sites (0, 1) to (2, 3).
        quarter = 0.5 * math.pi * (jnp.eye(4, k=-2) - jnp.eye(4, k=2))
        U = SpinControlledRotation(B_k=jnp.zeros((4, 4, 4)).at[1].set(quarter))
        down = jnp.array([[1.0], [1.0], [0.0], [0.0]]) / math.sqrt(2.0)
        sd, su = _sector_grid(4, 1, 2)
        p = jnp.abs(U.amplitude(vqs.SpinSlater(down=down, up=jnp.eye(4, 2)), sd, su)) ** 2
        up_covariance = np.cov(fock_slater.indices_to_bits(su, 4).T, aweights=p, ddof=0)
        assert_allclose(up_covariance[0, 1], 0.25, atol=1e-13)


@pytest.mark.parametrize("n_dn, n_up", [(2, 0), (0, 2), (0, 0)])
def test_batched_samples_of_an_empty_spin_sector(n_dn, n_up):
    """A batch of samples is evaluated like its rows when one spin species has no particle."""
    with jax.enable_x64():
        rng = np.random.default_rng(11)
        H = _peierls_hubbard(0.4)
        reference = vqs.SpinSlater(down=_random_unitary(rng, 4)[:, :n_dn], up=_random_unitary(rng, 4)[:, :n_up])
        sd, su = _sector_grid(4, n_dn, n_up)
        for evaluate in (fock_hubbard.local_energy, fock_hubbard.hamiltonian_action):
            batched = evaluate(H, reference, sd, su)
            rows = [evaluate(H, reference, sd[i], su[i]) for i in range(len(sd))]
            for got, want in zip(jax.tree.leaves(batched), jax.tree.leaves(jax.tree.map(lambda *x: jnp.stack(x), *rows))):
                assert_allclose(got, want, atol=1e-13)
