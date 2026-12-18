"""Tests for Issue #18: signed overlaps through nodes, Fock force estimators, lift Gram, and qualification."""

import itertools
import math

import fermix
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianx import observable, operator, vqs
from gaussianx.gaussian import canonical, fock_slater, pfaffian
from gaussianx.gaussian.fermion_overlap import (
    bipartite_thouless_overlap,
    slater_overlap,
    thouless_overlap,
    thouless_slog_overlap,
)
from gaussianx.observable.fock_estimators import (
    UNSUPPORTED_DERIVATIVE_REGIMES,
    FockSamples,
    NodeQualificationReport,
    enumerate_fock_support,
    fock_collapsed_kernel_force,
    fock_connected_ket_force,
    fock_covariance_force,
    fock_importance_force,
    fock_lift_gram,
    qualify_node_support,
)
from gaussianx.transformations import SpinControlledRotation


# ---------------------------------------------------------------------------
# Helpers and independent oracles
# ---------------------------------------------------------------------------


def _cauchy_roots_of_unity_oracle(holo_fn, *, radius: float = 0.25, n_roots: int = 32):
    """Independent roots-of-unity Cauchy-integral oracle for (f(0), f'(0), f''(0))."""
    k = np.arange(n_roots, dtype=np.float64)
    omega = np.exp(2j * np.pi * k / n_roots)
    vals = np.array([complex(holo_fn(radius * w)) for w in omega], dtype=np.complex128)
    d0 = np.mean(vals)
    d1 = np.mean(vals * omega ** (-1)) / radius
    d2 = 2.0 * np.mean(vals * omega ** (-2)) / (radius**2)
    return d0, d1, d2


def _laplace_pfaffian(A: np.ndarray) -> complex:
    """Independent memoized Laplace expansion of Pf(A) for small skew matrices (exact, O(2^n n))."""
    n = len(A)
    if n == 0:
        return 1.0 + 0.0j
    if n % 2 == 1:
        return 0.0 + 0.0j
    memo: dict[int, complex] = {0: 1.0 + 0.0j}

    def _rec(mask: int) -> complex:
        cached = memo.get(mask)
        if cached is not None:
            return cached
        # Pick the lowest set bit i
        lsb = mask & -mask
        i = lsb.bit_length() - 1
        rem = mask ^ lsb
        total = 0.0 + 0.0j
        pos = 0
        m = rem
        while m:
            b = m & -m
            j = b.bit_length() - 1
            val = A[i, j]
            if val != 0:
                sub = _rec(rem ^ b)
                total += (val * sub) if (pos % 2 == 0) else (-val * sub)
            pos += 1
            m ^= b
        memo[mask] = total
        return total

    return _rec((1 << n) - 1)


def _exact_det_poly_taylor(M0: np.ndarray, M1: np.ndarray):
    """Independent cofactor / elementary-minor oracle for det(M0 + t M1) at t = 0."""
    # Exact polynomial coefficients via explicit column expansion of det(M0 + t M1)
    n = M0.shape[0]
    c0 = np.linalg.det(M0)
    c1 = 0.0 + 0.0j
    for col in range(n):
        B = M0.copy()
        B[:, col] = M1[:, col]
        c1 += np.linalg.det(B)
    c2 = 0.0 + 0.0j
    for col1 in range(n):
        for col2 in range(col1 + 1, n):
            B = M0.copy()
            B[:, col1] = M1[:, col1]
            B[:, col2] = M1[:, col2]
            c2 += np.linalg.det(B)
    return c0, c1, 2.0 * c2


def _random_unitary(rng: np.random.Generator, n: int, *, complex_entries: bool = True) -> jnp.ndarray:
    mat = rng.normal(size=(n, n))
    if complex_entries:
        mat = mat + 1j * rng.normal(size=(n, n))
    q, r = np.linalg.qr(mat)
    diag = np.diag(r)
    phase = np.where(np.abs(diag) > 0, diag / np.where(np.abs(diag) > 0, np.abs(diag), 1.0), 1.0)
    return jnp.asarray(q * phase[None, :])


def _make_jitted_derivs_012(fn_of_args_and_t):
    """Build a single jitted evaluator for (f(0), f'_fwd, f''_fwd, f'_rev, f''_rev) compiled once per dtype."""

    @jax.jit
    def _eval(*args):
        t0 = jnp.asarray(0.0, dtype=jnp.float64)

        def f(t):
            return fn_of_args_and_t(*args, t)

        val = f(t0)
        d1_fwd = jax.jacfwd(f)(t0)
        d2_fwd = jax.jacfwd(jax.jacfwd(f))(t0)
        if jnp.iscomplexobj(val):
            d1_rev = jax.grad(lambda t: f(t).real)(t0) + 1j * jax.grad(lambda t: f(t).imag)(t0)
            d2_rev = jax.jacfwd(jax.grad(lambda t: f(t).real))(t0) + 1j * jax.jacfwd(
                jax.grad(lambda t: f(t).imag)
            )(t0)
        else:
            d1_rev = jax.grad(f)(t0)
            d2_rev = jax.jacfwd(jax.grad(f))(t0)
        return val, d1_fwd, d2_fwd, d1_rev, d2_rev

    return _eval


_DET_SMOOTH_012 = _make_jitted_derivs_012(lambda M0, H1, t: pfaffian.det_smooth(M0 + t * H1))
_SLATER_OV_012 = _make_jitted_derivs_012(lambda X, Y0, Y1, t: slater_overlap(X, Y0 + t * Y1))
_PF_012 = _make_jitted_derivs_012(lambda A0, B1, t: pfaffian.pf(A0 + t * B1))
_BIP_TH_012 = _make_jitted_derivs_012(
    lambda F, G0, G1, t: bipartite_thouless_overlap(F, G0 + t * G1)
)
_TH_OV_012 = _make_jitted_derivs_012(lambda F, G0, G1, t: thouless_overlap(F, G0 + t * G1))


def _derivs_012(fn, t0: float = 0.0):
    """Evaluate 0th, 1st, and 2nd derivatives w.r.t. real scalar t via forward & reverse JAX AD."""
    t_arr = jnp.asarray(t0, dtype=jnp.float64)
    val = fn(t_arr)
    d1_fwd = jax.jacfwd(fn)(t_arr)
    d2_fwd = jax.jacfwd(jax.jacfwd(fn))(t_arr)
    if jnp.iscomplexobj(val):
        d1_rev = jax.grad(lambda t: fn(t).real)(t_arr) + 1j * jax.grad(lambda t: fn(t).imag)(t_arr)
        d2_rev = jax.jacfwd(jax.grad(lambda t: fn(t).real))(t_arr) + 1j * jax.jacfwd(
            jax.grad(lambda t: fn(t).imag)
        )(t_arr)
    else:
        d1_rev = jax.grad(fn)(t_arr)
        d2_rev = jax.jacfwd(jax.grad(fn))(t_arr)
    return val, d1_fwd, d2_fwd, d1_rev, d2_rev


def _dense_hubbard_matrix(H: operator.Hubbard, n_dn: int, n_up: int) -> jnp.ndarray:
    """Exact dense Hubbard Hamiltonian in down-then-up Fock ordering for independent verification."""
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
            mat[row, row] += np.sum(np.diag(h).real * (d_bits + u_bits)) + np.sum(
                U_arr * d_bits * u_bits
            )
            for i in range(L):
                for j in range(L):
                    if i == j or abs(h[i, j]) == 0.0:
                        continue
                    if d_bits[i] == 1 and d_bits[j] == 0:
                        lo, hi = min(i, j), max(i, j)
                        sgn = -1.0 if (np.sum(d_bits[lo + 1 : hi]) % 2) else 1.0
                        dp = tuple(sorted((set(d_comb) - {i}) | {j}))
                        mat[row, dn_pos[dp] * len(up_all) + iup] += h[i, j] * sgn
                    if u_bits[i] == 1 and u_bits[j] == 0:
                        lo, hi = min(i, j), max(i, j)
                        sgn = -1.0 if (np.sum(u_bits[lo + 1 : hi]) % 2) else 1.0
                        up = tuple(sorted((set(u_comb) - {i}) | {j}))
                        mat[row, idn * len(up_all) + up_pos[up]] += h[i, j] * sgn
    return jnp.asarray(mat)


# ---------------------------------------------------------------------------
# Criterion 1: Regular, approaching-zero, exact singular (real & complex, d0/d1/d2)
# ---------------------------------------------------------------------------


EPS_GRID = (0.5, 1e-3, 1e-6, 1e-10, 1e-14, 0.0)


@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("corank", [1, 2])
def test_criterion1_det_smooth_and_slater_overlap_through_nodes(complex_, corank):
    """det_smooth and slater_overlap match cofactor & Cauchy oracles for 0th/1st/2nd derivatives through rank-2 zeros."""
    rng = np.random.default_rng(1801 + int(complex_) * 10 + corank)
    dtype = np.complex128 if complex_ else np.float64

    def rmat(r, c):
        m = rng.normal(scale=0.6, size=(r, c))
        return (m + 1j * rng.normal(scale=0.6, size=(r, c))) if complex_ else m

    # 1. General det_smooth on 4x4 matrices with corank 1 and corank 2
    U = np.asarray(_random_unitary(rng, 4, complex_entries=complex_))
    V = np.asarray(_random_unitary(rng, 4, complex_entries=complex_))
    H1 = rmat(4, 4).astype(dtype)

    for eps in EPS_GRID:
        diag = np.array([eps if i < corank else 0.9 + 0.25 * i for i in range(4)], dtype=dtype)
        M0 = U @ np.diag(diag) @ V.conj().T
        o0, o1, o2 = _exact_det_poly_taylor(M0, H1)
        c0, c1, c2 = _cauchy_roots_of_unity_oracle(lambda z: np.linalg.det(M0 + z * H1), radius=0.3)
        assert_allclose([o0, o1, o2], [c0, c1, c2], atol=1e-12, rtol=1e-12)

        M0_j, H1_j = jnp.asarray(M0), jnp.asarray(H1)
        val, d1_f, d2_f, d1_r, d2_r = _DET_SMOOTH_012(M0_j, H1_j)
        assert_allclose(val, o0, atol=1e-12, rtol=1e-12)
        assert_allclose(d1_f, o1, atol=1e-11, rtol=1e-11)
        assert_allclose(d1_r, o1, atol=1e-11, rtol=1e-11)
        assert_allclose(d2_f, o2, atol=1e-10, rtol=1e-10)
        assert_allclose(d2_r, o2, atol=1e-10, rtol=1e-10)
        if eps == 0.0 and corank == 2:
            assert abs(o0) < 1e-14 and abs(o1) < 1e-14 and abs(o2) > 1e-3

    # 2. slater_overlap(X, Y(t)) on (6 modes, 3 occupied) frames through rank-1 and rank-2 orthogonal nodes
    Q_full = np.asarray(_random_unitary(rng, 6, complex_entries=complex_))
    X = Q_full[:, :3]
    # Perturbation mixes occupied & virtual orbitals
    Y1 = rmat(6, 3).astype(dtype)

    for eps in EPS_GRID:
        cols = []
        for k in range(3):
            if k < corank:
                # Angle towards virtual orbital Q_full[:, 3 + k], exact zero overlap at eps = 0
                c = eps * Q_full[:, k] + np.sqrt(1.0 - eps * eps) * Q_full[:, 3 + k]
            else:
                c = np.sqrt(0.75) * Q_full[:, k] + np.sqrt(0.25) * Q_full[:, 3 + k]
            cols.append(c)
        Y0 = np.stack(cols, axis=-1).astype(dtype)
        # Apply a random occupied-space unitary so singular directions are non-axis-aligned
        W_occ = np.asarray(_random_unitary(rng, 3, complex_entries=complex_))
        Y0 = Y0 @ W_occ
        M0_sl = X.conj().T @ Y0
        M1_sl = X.conj().T @ Y1
        o0, o1, o2 = _exact_det_poly_taylor(M0_sl, M1_sl)
        c0, c1, c2 = _cauchy_roots_of_unity_oracle(
            lambda z: np.linalg.det(X.conj().T @ (Y0 + z * Y1)), radius=0.3
        )
        assert_allclose([o0, o1, o2], [c0, c1, c2], atol=1e-12, rtol=1e-12)

        X_j, Y0_j, Y1_j = jnp.asarray(X), jnp.asarray(Y0), jnp.asarray(Y1)
        val, d1_f, d2_f, d1_r, d2_r = _SLATER_OV_012(X_j, Y0_j, Y1_j)
        assert_allclose(val, o0, atol=1e-12, rtol=1e-12)
        assert_allclose(d1_f, o1, atol=1e-11, rtol=1e-11)
        assert_allclose(d1_r, o1, atol=1e-11, rtol=1e-11)
        assert_allclose(d2_f, o2, atol=1e-10, rtol=1e-10)
        assert_allclose(d2_r, o2, atol=1e-10, rtol=1e-10)
        if eps == 0.0 and corank == 2:
            assert abs(o2) > 1e-3


@pytest.mark.slow
@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("n_zero_pairs", [1, 2])
def test_criterion1_pfaffian_and_thouless_overlaps_through_nodes(complex_, n_zero_pairs):
    """pfaffian.pf, bipartite_thouless_overlap, and thouless_overlap match exact & Cauchy oracles through rank-2/4 zeros."""
    rng = np.random.default_rng(1811 + int(complex_) * 10 + n_zero_pairs)
    dtype = np.complex128 if complex_ else np.float64

    def rmat(r, c):
        m = rng.normal(scale=0.5, size=(r, c))
        return (m + 1j * rng.normal(scale=0.5, size=(r, c))) if complex_ else m

    # 1. pfaffian.pf on 6x6 dense skew matrix with 1 or 2 vanishing 2x2 blocks (corank 2 or 4)
    Q6 = np.asarray(_random_unitary(rng, 6, complex_entries=complex_))
    B1_raw = rmat(6, 6).astype(dtype)
    B1 = B1_raw - B1_raw.T
    J2 = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=dtype)

    for eps in EPS_GRID:
        ts = [eps if k < n_zero_pairs else 0.8 + 0.3 * k for k in range(3)]
        T0 = np.zeros((6, 6), dtype=dtype)
        for k, tk in enumerate(ts):
            T0[2 * k : 2 * k + 2, 2 * k : 2 * k + 2] = tk * J2
        A0 = Q6 @ T0 @ Q6.T
        A0 = 0.5 * (A0 - A0.T)

        o0, o1, o2 = _cauchy_roots_of_unity_oracle(
            lambda z: _laplace_pfaffian(A0 + z * B1), radius=0.3, n_roots=24
        )
        # Also verify exact closed-form value at t = 0: det(Q6) * prod(ts)
        assert_allclose(o0, np.linalg.det(Q6) * np.prod(ts), atol=1e-12)

        A0_j, B1_j = jnp.asarray(A0), jnp.asarray(B1)
        val, d1_f, d2_f, d1_r, d2_r = _PF_012(A0_j, B1_j)
        assert_allclose(val, o0, atol=1e-12, rtol=1e-12)
        assert_allclose(d1_f, o1, atol=1e-11, rtol=1e-11)
        assert_allclose(d1_r, o1, atol=1e-11, rtol=1e-11)
        assert_allclose(d2_f, o2, atol=1e-10, rtol=1e-10)
        assert_allclose(d2_r, o2, atol=1e-10, rtol=1e-10)
        if eps == 0.0 and n_zero_pairs == 2:
            assert abs(o0) < 1e-14 and abs(o1) < 1e-14 and abs(o2) > 1e-3

    # 2. bipartite_thouless_overlap(F, G(t)) on (3, 3) rotated cross blocks
    U3 = np.asarray(_random_unitary(rng, 3, complex_entries=complex_))
    V3 = np.asarray(_random_unitary(rng, 3, complex_entries=complex_))
    f_vals = np.array([1.5, 1.2, 0.7], dtype=dtype)
    if complex_:
        f_vals = f_vals * np.exp(1j * np.array([0.3, -0.5, 0.4]))
    F_bip = (U3 * f_vals[None, :]) @ V3.T
    G1_bip = rmat(3, 3).astype(dtype)
    det_F = np.linalg.det(np.eye(3) + F_bip.conj().T @ F_bip).real

    for eps in EPS_GRID:
        # 1 + conj(f_k) * g_k = eps for k < n_zero_pairs
        g_vals = np.array(
            [
                (eps - 1.0) / np.conj(f_vals[k]) if k < n_zero_pairs else 0.4 + 0.2 * k
                for k in range(3)
            ],
            dtype=dtype,
        )
        G0_bip = (U3 * g_vals[None, :]) @ V3.T

        def _holo_bip(z):
            Gz = G0_bip + z * G1_bip
            GHz = G0_bip.conj().T + z * G1_bip.conj().T
            num = np.linalg.det(np.eye(3) + F_bip.conj().T @ Gz)
            det_G = np.linalg.det(np.eye(3) + GHz @ Gz)
            return num / np.sqrt(det_F * det_G)

        o0, o1, o2 = _cauchy_roots_of_unity_oracle(_holo_bip, radius=0.05, n_roots=32)
        F_j, G0_j, G1_j = jnp.asarray(F_bip), jnp.asarray(G0_bip), jnp.asarray(G1_bip)
        val, d1_f, d2_f, d1_r, d2_r = _BIP_TH_012(F_j, G0_j, G1_j)
        assert_allclose(val, o0, atol=1e-12, rtol=1e-12)
        assert_allclose(d1_f, o1, atol=1e-11, rtol=1e-11)
        assert_allclose(d1_r, o1, atol=1e-11, rtol=1e-11)
        assert_allclose(d2_f, o2, atol=1e-10, rtol=1e-10)
        assert_allclose(d2_r, o2, atol=1e-10, rtol=1e-10)
        if eps == 0.0 and n_zero_pairs == 2:
            assert abs(o0) < 1e-14 and abs(o1) < 1e-14 and abs(o2) > 1e-3

    # 3. thouless_overlap(F, G(t)) on full skew matrices (n=5 odd modes, rotated dense skew basis!)
    n = 5
    U5 = np.asarray(_random_unitary(rng, n, complex_entries=complex_))
    f_pair = np.array([1.6, 1.1], dtype=dtype)
    if complex_:
        f_pair = f_pair * np.exp(1j * np.array([0.4, -0.6]))

    def _build_skew(pair_amps):
        S = np.zeros((n, n), dtype=dtype)
        for k, a in enumerate(pair_amps):
            S[2 * k, 2 * k + 1] = a
            S[2 * k + 1, 2 * k] = -a
        M = U5 @ S @ U5.T
        return 0.5 * (M - M.T)

    F_th = _build_skew(f_pair)
    G1_raw = rmat(n, n).astype(dtype)
    G1_th = 0.5 * (G1_raw - G1_raw.T)
    det_F_th = np.linalg.det(np.eye(n) + F_th.conj().T @ F_th).real
    sign_n = (-1) ** (n * (n + 1) // 2)
    eye_n = np.eye(n, dtype=np.complex128)

    for eps in EPS_GRID:
        # In rotated basis, 1 + conj(f_k) * g_k = eps for k < n_zero_pairs
        g_pair = np.array(
            [
                (eps - 1.0) / np.conj(f_pair[k]) if k < n_zero_pairs else 0.5 + 0.3 * k
                for k in range(2)
            ],
            dtype=dtype,
        )
        G0_th = _build_skew(g_pair)

        def _holo_th(z):
            Gz = G0_th + z * G1_th
            GHz = G0_th.conj().T + z * G1_th.conj().T
            rob = np.block([[Gz, -eye_n], [eye_n, -F_th.conj()]])
            num = sign_n * _laplace_pfaffian(rob)
            det_G = np.linalg.det(np.eye(n) + GHz @ Gz)
            return num * ((det_F_th * det_G) ** (-0.25))

        o0, o1, o2 = _cauchy_roots_of_unity_oracle(_holo_th, radius=0.05, n_roots=32)
        F_j, G0_j, G1_j = jnp.asarray(F_th), jnp.asarray(G0_th), jnp.asarray(G1_th)
        val, d1_f, d2_f, d1_r, d2_r = _TH_OV_012(F_j, G0_j, G1_j)
        assert_allclose(val, o0, atol=1e-12, rtol=1e-12)
        assert_allclose(d1_f, o1, atol=1e-11, rtol=1e-11)
        assert_allclose(d1_r, o1, atol=1e-11, rtol=1e-11)
        assert_allclose(d2_f, o2, atol=1e-10, rtol=1e-10)
        assert_allclose(d2_r, o2, atol=1e-10, rtol=1e-10)
        if eps == 0.0 and n_zero_pairs == 2:
            assert abs(o0) < 1e-14 and abs(o1) < 1e-14 and abs(o2) > 1e-3


@pytest.mark.slow
def test_criterion1_upstream_fermix_failure_and_slog_documentation():
    """Confirm raw upstream fermix fails at exact zeros while gaussianx succeeds, and verify thouless_slog_overlap."""
    # 1. Sparse exact zero from benchmarks/pfaffian/README.md: Pf(x) = x with exact dPf/dx(0) = 1.
    def _sparse_skew(x):
        A = jnp.zeros((8, 8), dtype=jnp.float64).at[0, 2].set(x)
        A = A.at[1, 4].set(1.0).at[3, 5].set(1.0).at[6, 7].set(1.0)
        return A - A.T

    raw_pf_grad = float(jax.grad(lambda x: fermix.pf(_sparse_skew(x)))(0.0))
    safe_pf_grad = float(jax.grad(lambda x: pfaffian.pf(_sparse_skew(x)))(0.0))
    assert abs(raw_pf_grad - 1.0) > 0.5  # Known upstream fermix failure at exact zero (returns 0.0)
    assert_allclose(safe_pf_grad, 1.0, atol=1e-15)

    # 2. Exact singular determinant 2nd derivative: M(t) = diag(0, 0, 2, 3) + t * H1
    rng = np.random.default_rng(1820)
    H1 = jnp.asarray(rng.normal(size=(4, 4)))
    M0 = jnp.diag(jnp.array([0.0, 0.0, 2.0, 3.0], dtype=jnp.float64))
    _, _, exact_d2 = _exact_det_poly_taylor(np.asarray(M0), np.asarray(H1))
    assert abs(exact_d2) > 0.5

    raw_det_d2 = float(jax.jacfwd(jax.jacfwd(lambda t: fermix.det(M0 + t * H1)))(0.0))
    safe_det_d2 = float(jax.jacfwd(jax.jacfwd(lambda t: pfaffian.det_smooth(M0 + t * H1)))(0.0))
    assert abs(raw_det_d2 - exact_d2) > 0.5  # Raw fermix.det drops 2nd derivative at rank-2 zero
    assert_allclose(safe_det_d2, exact_d2, atol=1e-12)

    # 3. Closed-form exact polynomial check on thouless_overlap at exact zero:
    #    F = 2 J, G(t) = (-0.5 + t) J => <F|G(t)> = 2t / sqrt(5 * (1 + (-0.5 + t)^2))
    J2 = jnp.array([[0.0, 1.0], [-1.0, 0.0]], dtype=jnp.float64)
    F = 2.0 * J2

    def _th_exact(t):
        return thouless_overlap(F, (-0.5 + t) * J2)

    val, d1_f, d2_f, d1_r, d2_r = _derivs_012(_th_exact, 0.0)
    # Closed-form Taylor of 2t / sqrt(5 * (1.25 - t + t^2)) = 2t / sqrt(6.25 - 5t + 5t^2):
    # f(0) = 0, f'(0) = 2 / 2.5 = 0.8, f''(0) = 2 * 0.8 * (5 / (2 * 6.25)) = 0.64
    assert_allclose(val, 0.0, atol=1e-15)
    assert_allclose([d1_f, d1_r], [0.8, 0.8], atol=1e-13)
    assert_allclose([d2_f, d2_r], [0.64, 0.64], atol=1e-13)

    # 4. thouless_slog_overlap: exact on nonsingular points, (0, -inf) at zero, documented unsupported derivative
    phase_0, logabs_0 = thouless_slog_overlap(F, -0.5 * J2)
    assert float(phase_0) == 0.0 and bool(jnp.isneginf(logabs_0))
    doc = thouless_slog_overlap.__doc__ or ""
    assert "unsupported" in doc.lower() and "exact zero" in doc.lower()

    def _slog_reconstructed(t):
        ph, la = thouless_slog_overlap(F, (0.3 + t) * J2)
        return ph * jnp.exp(la)

    val_s, d1_s = jax.value_and_grad(_slog_reconstructed)(0.0)
    val_r, d1_r = jax.value_and_grad(lambda t: thouless_overlap(F, (0.3 + t) * J2))(0.0)
    assert_allclose(val_s, val_r, atol=1e-14)
    assert_allclose(d1_s, d1_r, atol=1e-13)


# ---------------------------------------------------------------------------
# Criterion 2: Force estimators, second moments, moving Fock node, off-support tangent
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_criterion2_all_estimators_and_second_moments_pure_and_canonical():
    """Compare connected-ket, covariance, collapsed-kernel, and importance forces & second moments against exact Fock."""
    rng = np.random.default_rng(1831)
    L, n_dn, n_up = 3, 1, 1

    # Complex Peierls 3-site Hubbard ring with onsite disorder and site-dependent U
    phi = 0.37
    t_b = -jnp.exp(1j * phi)
    h = jnp.zeros((L, L), dtype=jnp.complex128)
    for i in range(L):
        j = (i + 1) % L
        h = h.at[i, j].add(t_b).at[j, i].add(jnp.conj(t_b))
    h = h + jnp.diag(jnp.array([0.2, -0.35, 0.15], dtype=jnp.complex128))
    H = operator.Hubbard(h, jnp.array([2.4, 3.1, 1.9], dtype=jnp.float64))
    H_dense = _dense_hubbard_matrix(H, n_dn, n_up)

    # Base unitary generators + phase directions
    G0 = jnp.asarray(rng.normal(scale=0.35, size=(L, L, L)) + 1j * rng.normal(scale=0.25, size=(L, L, L)))
    G1 = jnp.asarray(rng.normal(scale=0.35, size=(L, L, L)) + 1j * rng.normal(scale=0.25, size=(L, L, L)))
    B0_base = jnp.asarray(rng.normal(scale=0.2, size=(L, L)) + 1j * rng.normal(scale=0.2, size=(L, L)))
    c_dir = jnp.array([0.4, -0.3, 0.5], dtype=jnp.float64)

    V_dn = _random_unitary(rng, L, complex_entries=True)
    V_up = _random_unitary(rng, L, complex_entries=True)
    slater_ref = vqs.SpinSlater(down=V_dn[:, :n_dn], up=V_up[:, :n_up])

    # --- A. Pure SpinSlater + SpinControlledRotation ---
    def pure_state_fn(th):
        U_rot = SpinControlledRotation(
            B_k=th[0] * G0 + th[1] * G1,
            B_0=B0_base,
            chi_1=th[2] * c_dir,
            chi_0=jnp.asarray(0.0, dtype=jnp.float64),
        )
        return vqs.NonGaussian(slater_ref, U_rot)

    params_pure = jnp.array([0.6, -0.4, 0.5], dtype=jnp.float64)
    full_sup = enumerate_fock_support(L, n_dn, n_up, include_labels=False)

    def _exact_pure_energy(th):
        st = pure_state_fn(th)
        psi = st.transformation.amplitude(st.reference, full_sup.s_dn_idx, full_sup.s_up_idx)
        return jnp.vdot(psi, H_dense @ psi).real

    E_exact, g_exact = jax.value_and_grad(_exact_pure_energy)(params_pure)
    st0 = pure_state_fn(params_pure)
    psi0 = st0.transformation.amplitude(st0.reference, full_sup.s_dn_idx, full_sup.s_up_idx)
    H2_exact = float(jnp.vdot(H_dense @ psi0, H_dense @ psi0).real)
    probs0 = jnp.abs(psi0) ** 2
    assert float(jnp.min(jnp.abs(psi0))) > 1e-2  # Regular support with no nodes

    # (a) Division-free connected-ket force (exact_support & Born-weighted sampled)
    ck_exact = fock_connected_ket_force(H, pure_state_fn, params_pure, full_sup, mode="exact_support")
    assert_allclose(ck_exact.energy, E_exact, atol=1e-12)
    assert_allclose(ck_exact.force, g_exact, atol=1e-12)
    assert_allclose(ck_exact.second_moment, H2_exact, atol=1e-12)

    born_sup = FockSamples(full_sup.s_dn_idx, full_sup.s_up_idx, weights=probs0)
    ck_born = fock_connected_ket_force(H, pure_state_fn, params_pure, born_sup, mode="sampled")
    assert_allclose(ck_born.energy, E_exact, atol=1e-12)
    assert_allclose(ck_born.force, g_exact, atol=1e-12)
    assert_allclose(ck_born.second_moment, H2_exact, atol=1e-12)

    # (b) Covariance force (Born-weighted exact & Monte Carlo draws)
    cov_born = fock_covariance_force(H, pure_state_fn, params_pure, born_sup)
    assert_allclose(cov_born.energy, E_exact, atol=1e-12)
    assert_allclose(cov_born.force, g_exact, atol=1e-12)
    assert_allclose(cov_born.second_moment, H2_exact, atol=1e-12)
    assert bool(jnp.all(cov_born.force_var > 0))
    assert float(cov_born.min_abs_amp) > 1e-2

    # (c) Collapsed kernel force (full_fock & down_marginal)
    col_ff = fock_collapsed_kernel_force(
        H, pure_state_fn, params_pure, full_sup, kernel="full_fock", mode="exact_support"
    )
    assert_allclose(col_ff.energy, E_exact, atol=1e-12)
    assert_allclose(col_ff.force, g_exact, atol=1e-12)
    assert_allclose(col_ff.second_moment, H2_exact, atol=1e-12)

    dn_bits_all = fock_slater.indices_to_bits(jnp.arange(L, dtype=jnp.int32)[:, None], L)
    col_dm = fock_collapsed_kernel_force(
        H, pure_state_fn, params_pure, dn_bits_all, kernel="down_marginal", mode="exact_support"
    )
    assert_allclose(col_dm.energy, E_exact, atol=1e-12)
    assert_allclose(col_dm.force, g_exact, atol=1e-12)

    # (d) Full-support importance force (uniform exact + outer jax.jit compatibility)
    D = int(full_sup.s_dn_idx.shape[0])
    log_q_unif = jnp.full((D,), -math.log(D), dtype=jnp.float64)
    imp_unif = jax.jit(lambda th: fock_importance_force(H, pure_state_fn, th, full_sup, log_q_unif))(
        params_pure
    )
    assert_allclose(imp_unif.energy, E_exact, atol=1e-12)
    assert_allclose(imp_unif.force, g_exact, atol=1e-12)
    assert_allclose(imp_unif.estimated_norm, 1.0, atol=1e-12)
    assert_allclose(imp_unif.second_moment, H2_exact, atol=1e-12)
    assert 1.0 <= float(imp_unif.ess) <= D
    assert float(imp_unif.nonzero_weight_fraction) == 1.0

    # --- B. Mixed CanonicalSpinSlater + SpinControlledRotation (varying U AND thermal x_dn/x_up!) ---
    x_dn0 = jnp.array([-0.7, 0.1, 0.6], dtype=jnp.float64)
    x_up0 = jnp.array([-0.5, 0.2, 0.3], dtype=jnp.float64)
    dx_dir = jnp.array([0.5, -0.2, -0.3], dtype=jnp.float64)

    def can_state_fn(th):
        ref = vqs.CanonicalSpinSlater(
            V_dn=V_dn,
            V_up=V_up,
            x_dn=x_dn0 + th[2] * dx_dir,
            x_up=x_up0 - 0.6 * th[2] * dx_dir,
            n_dn=n_dn,
            n_up=n_up,
        )
        U_rot = SpinControlledRotation(
            B_k=th[0] * G0 + th[1] * G1,
            B_0=B0_base,
            chi_1=0.3 * th[0] * c_dir,
            chi_0=jnp.asarray(0.0, dtype=jnp.float64),
        )
        return vqs.NonGaussian(ref, U_rot)

    params_can = jnp.array([0.45, -0.35, 0.4], dtype=jnp.float64)
    full_joint = enumerate_fock_support(L, n_dn, n_up, include_labels=True)

    def _exact_can_energy(th):
        st = can_state_fn(th)
        s1 = jnp.broadcast_to(full_sup.s_dn_idx[:, None, :], (D, D, n_dn))
        u1 = jnp.broadcast_to(full_sup.s_up_idx[:, None, :], (D, D, n_up))
        s2 = jnp.broadcast_to(full_sup.s_dn_idx[None, :, :], (D, D, n_dn))
        u2 = jnp.broadcast_to(full_sup.s_up_idx[None, :, :], (D, D, n_up))
        rho = st.transformation.collapsed_density_element(st.reference, s1, u1, s2, u2)
        return jnp.trace(rho @ H_dense).real

    E_can, g_can = jax.value_and_grad(_exact_can_energy)(params_can)
    st_c0 = can_state_fn(params_can)
    s1 = jnp.broadcast_to(full_sup.s_dn_idx[:, None, :], (D, D, n_dn))
    u1 = jnp.broadcast_to(full_sup.s_up_idx[:, None, :], (D, D, n_up))
    s2 = jnp.broadcast_to(full_sup.s_dn_idx[None, :, :], (D, D, n_dn))
    u2 = jnp.broadcast_to(full_sup.s_up_idx[None, :, :], (D, D, n_up))
    rho_c0 = st_c0.transformation.collapsed_density_element(st_c0.reference, s1, u1, s2, u2)
    H2_can = float(jnp.trace(rho_c0 @ (H_dense @ H_dense)).real)

    # Joint connected-ket exact support
    ck_can = fock_connected_ket_force(H, can_state_fn, params_can, full_joint, mode="exact_support")
    assert_allclose(ck_can.energy, E_can, atol=1e-12)
    assert_allclose(ck_can.force, g_can, atol=1e-12)
    assert_allclose(ck_can.second_moment, H2_can, atol=1e-12)

    # Joint exact-Born covariance force
    log_Z_dn = canonical.canonical_log_partition(st_c0.reference.x_dn, n_dn)
    log_Z_up = canonical.canonical_log_partition(st_c0.reference.x_up, n_up)
    b_ad = fock_slater.indices_to_bits(full_joint.a_dn_idx, L).astype(jnp.float64)
    b_au = fock_slater.indices_to_bits(full_joint.a_up_idx, L).astype(jnp.float64)
    p0_j = jnp.exp(-(b_ad @ st_c0.reference.x_dn) - log_Z_dn - (b_au @ st_c0.reference.x_up) - log_Z_up)
    psi_j = st_c0.transformation.amplitude(
        st_c0.reference,
        full_joint.s_dn_idx,
        full_joint.s_up_idx,
        full_joint.a_dn_idx,
        full_joint.a_up_idx,
    )
    joint_born = FockSamples(
        full_joint.s_dn_idx,
        full_joint.s_up_idx,
        full_joint.a_dn_idx,
        full_joint.a_up_idx,
        weights=p0_j * (jnp.abs(psi_j) ** 2),
    )
    cov_can = fock_covariance_force(H, can_state_fn, params_can, joint_born)
    assert_allclose(cov_can.energy, E_can, atol=1e-12)
    assert_allclose(cov_can.force, g_can, atol=1e-12)
    assert_allclose(cov_can.second_moment, H2_can, atol=1e-12)

    # Collapsed eigenlabel-summed force (full_fock & down_marginal, exact_support & Born-weighted sampled)
    col_can_ff = fock_collapsed_kernel_force(
        H, can_state_fn, params_can, full_sup, kernel="full_fock", mode="exact_support"
    )
    assert_allclose(col_can_ff.energy, E_can, atol=1e-12)
    assert_allclose(col_can_ff.force, g_can, atol=1e-12)

    phys_born = FockSamples(
        full_sup.s_dn_idx, full_sup.s_up_idx, weights=jnp.diagonal(rho_c0).real
    )
    col_can_ff_s = fock_collapsed_kernel_force(
        H, can_state_fn, params_can, phys_born, kernel="full_fock", mode="sampled"
    )
    assert_allclose(col_can_ff_s.energy, E_can, atol=1e-12)
    assert_allclose(col_can_ff_s.force, g_can, atol=1e-12)

    col_can_dm = fock_collapsed_kernel_force(
        H, can_state_fn, params_can, dn_bits_all, kernel="down_marginal", mode="exact_support"
    )
    assert_allclose(col_can_dm.energy, E_can, atol=1e-12)
    assert_allclose(col_can_dm.force, g_can, atol=1e-12)

    # Collapsed importance force (physical samples only, no eigenlabels)
    imp_can = fock_importance_force(H, can_state_fn, params_can, full_sup, log_q_unif)
    assert_allclose(imp_can.energy, E_can, atol=1e-12)
    assert_allclose(imp_can.force, g_can, atol=1e-12)
    assert_allclose(imp_can.estimated_norm, 1.0, atol=1e-12)

    # Monte Carlo unbiased check with sample_joint (under outer jax.jit)
    mc = st_c0.transformation.sample_joint(jax.random.PRNGKey(1832), st_c0.reference, n_samples=4000)
    col_mc = jax.jit(
        lambda m: fock_collapsed_kernel_force(
            H, can_state_fn, params_can, m, kernel="down_marginal", mode="sampled"
        )
    )(mc)
    mc_se = jnp.sqrt(col_mc.force_var / 4000.0)
    assert bool(jnp.all(jnp.abs(col_mc.force_flat - g_can) < 4.5 * jnp.maximum(mc_se, 1e-3)))


@pytest.mark.slow
def test_criterion2_moving_fock_node_divergence_and_division_free_recovery():
    """At a moving Fock node psi(x0)=0 with dpsi(x0)!=0, covariance force fails/blows up while connected-ket & importance are exact."""
    # Exact 2-site Hubbard dimer:
    # U(alpha)|+,+> = cos(alpha)(|0,0>+|1,1>)/sqrt(2) + sin(alpha)(|0,1>+|1,0>)/sqrt(2)
    # E(alpha) = U cos^2(alpha) - 2t sin(2 alpha), dE/dalpha = -U sin(2 alpha) - 4t cos(2 alpha).
    # At alpha* = pi/2: |0,0> and |1,1> are EXACT MOVING NODES (psi = 0, dpsi = -1/sqrt(2), Hpsi = -sqrt(2) t != 0),
    # exact force is +4t = +4.0, and exact <H^2> = 4 t^2 = 4.0!
    t_val, U_val = 1.0, 4.0
    H_dimer = operator.Hubbard(jnp.array([[0.0, -t_val], [-t_val, 0.0]], dtype=jnp.float64), U_val)
    bonding = jnp.array([[1.0], [1.0]], dtype=jnp.float64) / math.sqrt(2.0)
    ref_dimer = vqs.SpinSlater(down=bonding, up=bonding)

    def dimer_state_fn(alpha):
        return vqs.NonGaussian(ref_dimer, SpinControlledRotation.dimer(alpha))

    full_sup = enumerate_fock_support(2, 1, 1)  # [(0,0), (0,1), (1,0), (1,1)]
    alpha_node = jnp.asarray(0.5 * math.pi, dtype=jnp.float64)
    exact_force_node = 4.0 * t_val
    exact_H2_node = 4.0 * (t_val**2)

    # Active Born support at alpha* = pi/2: ONLY |0,1> and |1,0> (|0,0> and |1,1> have zero probability!)
    active_sup = FockSamples(
        s_dn_idx=jnp.array([[0], [1]], dtype=jnp.int32),
        s_up_idx=jnp.array([[1], [0]], dtype=jnp.int32),
        weights=jnp.array([0.5, 0.5], dtype=jnp.float64),
    )

    # 1. Sampled covariance force on active Born support misses the entire nodal force (+4.0 -> 0.0) AND drops <H^2>!
    cov_node = fock_covariance_force(H_dimer, dimer_state_fn, alpha_node, active_sup)
    assert_allclose(cov_node.force, 0.0, atol=1e-14)
    assert abs(float(cov_node.force) - exact_force_node) > 3.9
    assert_allclose(cov_node.second_moment, 0.0, atol=1e-14)

    # 2. Division-free connected-ket force (BOTH exact_support INCLUDING the node AND Born-sampled EXCLUDING the node!)
    #    recovers the exact derivative +4.0 to < 1e-13!
    ck_full = fock_connected_ket_force(
        H_dimer, dimer_state_fn, alpha_node, full_sup, mode="exact_support"
    )
    assert float(ck_full.min_abs_amp) < 1e-15
    assert_allclose(ck_full.force, exact_force_node, atol=1e-13)
    assert_allclose(ck_full.second_moment, exact_H2_node, atol=1e-13)

    ck_born = fock_connected_ket_force(
        H_dimer, dimer_state_fn, alpha_node, active_sup, mode="sampled"
    )
    assert_allclose(ck_born.force, exact_force_node, atol=1e-13)

    # 3. Full-support importance force (uniform q = 1/4 covering all 4 states including the two exact nodes)
    #    recovers exact force +4.0 and exact <H^2> = 4.0 to < 1e-13!
    log_q_unif = jnp.full((4,), -math.log(4.0), dtype=jnp.float64)
    imp_node = fock_importance_force(H_dimer, dimer_state_fn, alpha_node, full_sup, log_q_unif)
    assert_allclose(imp_node.force, exact_force_node, atol=1e-13)
    assert_allclose(imp_node.second_moment, exact_H2_node, atol=1e-13)
    assert_allclose(imp_node.nodal_fraction, 0.5, atol=1e-14)
    assert_allclose(imp_node.ess, 2.0, atol=1e-13)

    # 4. Near-node variance blowup scaling: as delta -> 0, covariance force_var diverges as ~1/delta^2,
    #    while sampled connected-ket force_var stays O(1) bounded (also verifies outer jax.jit compatibility)!
    @jax.jit
    def _eval_near_node(a):
        st_a = dimer_state_fn(a)
        probs_a = jnp.abs(
            st_a.transformation.amplitude(st_a.reference, full_sup.s_dn_idx, full_sup.s_up_idx)
        ) ** 2
        born_a = FockSamples(full_sup.s_dn_idx, full_sup.s_up_idx, weights=probs_a)
        return (
            fock_covariance_force(H_dimer, dimer_state_fn, a, born_a),
            fock_connected_ket_force(H_dimer, dimer_state_fn, a, born_a, mode="sampled"),
        )

    cov_vars = []
    ck_vars = []
    for delta in (1e-1, 1e-2, 1e-3, 1e-4):
        a = jnp.asarray(0.5 * math.pi - delta, dtype=jnp.float64)
        c_res, k_res = _eval_near_node(a)
        exact_g = -U_val * math.sin(2.0 * float(a)) - 4.0 * t_val * math.cos(2.0 * float(a))
        assert_allclose(c_res.force, exact_g, atol=1e-10)
        assert_allclose(k_res.force, exact_g, atol=1e-10)
        cov_vars.append(float(c_res.force_var[0]))
        ck_vars.append(float(k_res.force_var[0]))

    # Covariance variance grows by ~100x per decade in delta (>1e7 at delta=1e-4),
    # while connected-ket variance converges to the exact finite limit 4*U^2 = 64.0!
    assert cov_vars[-1] > 1e7
    assert cov_vars[-1] / cov_vars[0] > 1e5
    assert max(ck_vars) < 100.0
    assert_allclose(ck_vars[-1], 4.0 * (U_val**2), atol=0.1)

    # 5. qualify_node_support catches the moving node and raises ValueError in strict mode!
    rep = qualify_node_support(
        H_dimer, dimer_state_fn, alpha_node, active_sup, full_support=full_sup, strict=False
    )
    assert not rep.passed
    assert rep.has_moving_node
    assert rep.max_nodal_tangent_norm > 0.5
    assert rep.max_nodal_force_leak > 3.5
    assert rep.force_abs_diff > 3.5
    with pytest.raises(ValueError, match="Moving Fock node"):
        qualify_node_support(
            H_dimer, dimer_state_fn, alpha_node, active_sup, full_support=full_sup, strict=True
        )


@pytest.mark.slow
def test_criterion2_off_support_tangent_direction_caught_by_qualification():
    """A tangent outside the sampled support has finite zero log-score yet misses true force & triggers strict stop."""
    rng = np.random.default_rng(1840)
    L, n_dn, n_up = 3, 1, 1
    h = jnp.array(
        [[0.0, -1.0, -0.8], [-1.0, 0.0, -1.0], [-0.8, -1.0, 0.0]], dtype=jnp.float64
    )
    H = operator.Hubbard(h, jnp.array([2.0, 3.0, 2.5], dtype=jnp.float64))

    # Down/up orbitals with nonzero amplitude on all 3 sites
    V_dn = _random_unitary(rng, L, complex_entries=False)
    V_up = _random_unitary(rng, L, complex_entries=False)
    sl_ref = vqs.SpinSlater(down=V_dn[:, :1], up=V_up[:, :1])

    # Parameter 0 rotates up orbitals ONLY when down-spin occupies site 0 (d = [1, 0, 0]).
    # Parameter 1 rotates up orbitals ONLY when down-spin occupies site 2 (d = [0, 0, 1]).
    J01 = jnp.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=jnp.float64)
    J12 = jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=jnp.float64)

    def state_fn(th):
        B_k = jnp.stack(
            [th[0] * J01, jnp.zeros((3, 3), dtype=jnp.float64), th[1] * J12], axis=0
        )
        return vqs.NonGaussian(sl_ref, SpinControlledRotation(B_k=B_k))

    params = jnp.array([0.4, 0.5], dtype=jnp.float64)
    full_sup = enumerate_fock_support(L, n_dn, n_up)
    st0 = state_fn(params)
    amps_full = st0.transformation.amplitude(st0.reference, full_sup.s_dn_idx, full_sup.s_up_idx)
    probs_full = jnp.abs(amps_full) ** 2

    # Partial sampled support: ONLY configurations with down-spin at site 0 or 1 (omits site 2!)
    keep = full_sup.s_dn_idx[:, 0] != 2
    partial_probs = probs_full[keep]
    partial_probs = partial_probs / jnp.sum(partial_probs)
    partial_samp = FockSamples(
        s_dn_idx=full_sup.s_dn_idx[keep],
        s_up_idx=full_sup.s_up_idx[keep],
        weights=partial_probs,
    )

    # Sampled log-score for parameter 1 is FINITE and IDENTICALLY ZERO on every sampled config,
    # so covariance force returns 0.0 while true full-support force in direction 1 is nonzero!
    cov_partial = fock_covariance_force(H, state_fn, params, partial_samp)
    ck_full = fock_connected_ket_force(H, state_fn, params, full_sup, mode="exact_support")
    assert bool(jnp.all(jnp.isfinite(cov_partial.score)))
    assert_allclose(cov_partial.score[:, 1], 0.0, atol=1e-15)
    assert_allclose(cov_partial.force_flat[1], 0.0, atol=1e-15)
    assert abs(float(ck_full.force_flat[1])) > 0.05

    # Independent Gram check: parameter 1 is in ker(G_samp) while active in G_full!
    g_samp = fock_lift_gram(state_fn, params, partial_samp, mode="sampled")
    g_full = fock_lift_gram(state_fn, params, full_sup, mode="exact_support")
    assert int(g_samp.rank) == 1 and int(g_full.rank) == 2
    assert_allclose(g_samp.gram[1, :], 0.0, atol=1e-15)
    assert float(g_full.gram[1, 1]) > 1e-2

    # qualify_node_support catches missing tangent coverage AND raises ValueError in strict mode!
    rep = qualify_node_support(
        H, state_fn, params, partial_samp, full_support=full_sup, strict=False
    )
    assert not rep.passed
    assert rep.missing_tangent_directions == 1
    assert rep.nullspace_leakage is not None and rep.nullspace_leakage > 1e-2
    with pytest.raises(ValueError, match="missing|misses|nullspace"):
        qualify_node_support(
            H, state_fn, params, partial_samp, full_support=full_sup, strict=True
        )

    # Even with a zero Hamiltonian (where force difference is 0!), the independent Gram gate STILL catches it!
    H_zero = operator.Hubbard(jnp.zeros((L, L), dtype=jnp.float64), 0.0)
    rep_geom = qualify_node_support(
        H_zero, state_fn, params, partial_samp, full_support=full_sup, strict=False
    )
    assert not rep_geom.passed
    assert rep_geom.force_abs_diff < 1e-14
    assert rep_geom.missing_tangent_directions == 1
    with pytest.raises(ValueError, match="misses"):
        qualify_node_support(
            H_zero, state_fn, params, partial_samp, full_support=full_sup, strict=True
        )


# ---------------------------------------------------------------------------
# Criterion 3: Independent lift Gram, gauge invariance, unsupported regimes & strict gate
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_criterion3_independent_lift_gram_pure_mixed_and_gauge_invariance():
    """Verify fock_lift_gram against dense Fubini-Study & Hilbert-Schmidt oracles, PSD, phase gauge invariance, and MC."""
    rng = np.random.default_rng(1850)
    L, n_dn, n_up = 3, 1, 1
    V_dn = _random_unitary(rng, L, complex_entries=True)
    V_up = _random_unitary(rng, L, complex_entries=True)
    G0 = jnp.asarray(rng.normal(scale=0.3, size=(L, L, L)) + 1j * rng.normal(scale=0.3, size=(L, L, L)))
    G1 = jnp.asarray(rng.normal(scale=0.3, size=(L, L, L)) + 1j * rng.normal(scale=0.3, size=(L, L, L)))
    c_dir = jnp.array([0.4, -0.5, 0.2], dtype=jnp.float64)

    # 1. Pure state with an explicit global phase parameter th[3] (chi_0 = th[3])
    sl_ref = vqs.SpinSlater(down=V_dn[:, :1], up=V_up[:, :1])

    def pure_fn(th):
        U = SpinControlledRotation(
            B_k=th[0] * G0 + th[1] * G1,
            chi_1=th[2] * c_dir,
            chi_0=th[3],  # pure global phase gauge!
        )
        return vqs.NonGaussian(sl_ref, U)

    th_p = jnp.array([0.5, -0.3, 0.7, 1.1], dtype=jnp.float64)
    full_sup = enumerate_fock_support(L, n_dn, n_up)

    # Independent dense Fubini-Study oracle
    def psi_vec_fn(th):
        st = pure_fn(th)
        return st.transformation.amplitude(st.reference, full_sup.s_dn_idx, full_sup.s_up_idx)

    psi0 = psi_vec_fn(th_p)
    J_psi = jax.jacfwd(psi_vec_fn)(th_p)  # (D, 4)
    c_vec = J_psi.conj().T @ psi0
    Q_dense = J_psi.conj().T @ J_psi - jnp.outer(c_vec, c_vec.conj())
    G_dense = 0.5 * (Q_dense.real + Q_dense.real.T)

    # Both purified and hilbert_schmidt exact_support must match G_dense identically on a pure state!
    res_pur = fock_lift_gram(pure_fn, th_p, full_sup, mode="exact_support", lift="purified")
    res_hs = fock_lift_gram(pure_fn, th_p, full_sup, mode="exact_support", lift="hilbert_schmidt")
    assert_allclose(res_pur.gram, G_dense, atol=1e-13)
    assert_allclose(res_pur.qgt, Q_dense, atol=1e-13)
    assert_allclose(res_hs.gram, G_dense, atol=1e-13)

    # Symmetry, PSD, and exact global-phase gauge invariance (row/col 3 == 0, rank == 3)
    assert_allclose(res_pur.gram, res_pur.gram.T, atol=1e-15)
    assert float(jnp.min(res_pur.eigenvalues)) >= -1e-13
    assert_allclose(res_pur.gram[3, :], 0.0, atol=1e-14)
    assert_allclose(res_pur.gram[:, 3], 0.0, atol=1e-14)
    assert int(res_pur.rank) == 3

    # Changing global phase th[3] leaves the entire Gram matrix invariant!
    res_shifted = fock_lift_gram(
        pure_fn, th_p.at[3].set(-2.3), full_sup, mode="exact_support", lift="purified"
    )
    assert_allclose(res_shifted.gram, res_pur.gram, atol=1e-13)

    # Exact-Born weighted sampled Gram matches exact_support Gram
    born_sup = FockSamples(full_sup.s_dn_idx, full_sup.s_up_idx, weights=jnp.abs(psi0) ** 2)
    res_samp = fock_lift_gram(pure_fn, th_p, born_sup, mode="sampled", lift="purified")
    assert_allclose(res_samp.gram, G_dense, atol=1e-13)

    # 2. Mixed CanonicalSpinSlater: verify BOTH purified lift and two-copy Hilbert-Schmidt lift
    x_dn0 = jnp.array([-0.8, 0.1, 0.7], dtype=jnp.float64)
    x_up0 = jnp.array([-0.6, 0.2, 0.4], dtype=jnp.float64)
    dx_dir = jnp.array([0.4, -0.1, -0.3], dtype=jnp.float64)

    def can_fn(th):
        ref = vqs.CanonicalSpinSlater(
            V_dn=V_dn,
            V_up=V_up,
            x_dn=x_dn0 + th[2] * dx_dir,
            x_up=x_up0 - 0.5 * th[2] * dx_dir,
            n_dn=n_dn,
            n_up=n_up,
        )
        U = SpinControlledRotation(
            B_k=th[0] * G0 + th[1] * G1,
            chi_0=th[3],  # global phase gauge
        )
        return vqs.NonGaussian(ref, U)

    th_c = jnp.array([0.4, -0.5, 0.3, 0.9], dtype=jnp.float64)
    full_joint = enumerate_fock_support(L, n_dn, n_up, include_labels=True)

    # Exact dense purified ket oracle
    def psi_pur_vec_fn(th):
        st = can_fn(th)
        ref = st.reference
        lz_d = canonical.canonical_log_partition(ref.x_dn, n_dn)
        lz_u = canonical.canonical_log_partition(ref.x_up, n_up)
        bd = fock_slater.indices_to_bits(full_joint.a_dn_idx, L).astype(jnp.float64)
        bu = fock_slater.indices_to_bits(full_joint.a_up_idx, L).astype(jnp.float64)
        sqrt_p = jnp.exp(0.5 * (-(bd @ ref.x_dn) - lz_d - (bu @ ref.x_up) - lz_u))
        amps = st.transformation.amplitude(
            ref, full_joint.s_dn_idx, full_joint.s_up_idx, full_joint.a_dn_idx, full_joint.a_up_idx
        )
        return sqrt_p * amps

    pur0 = psi_pur_vec_fn(th_c)
    J_pur = jax.jacfwd(psi_pur_vec_fn)(th_c)
    c_pur = J_pur.conj().T @ pur0
    G_pur_dense = (J_pur.conj().T @ J_pur - jnp.outer(c_pur, c_pur.conj())).real
    G_pur_dense = 0.5 * (G_pur_dense + G_pur_dense.T)

    res_can_pur = fock_lift_gram(can_fn, th_c, full_joint, mode="exact_support", lift="purified")
    assert_allclose(res_can_pur.gram, G_pur_dense, atol=1e-13)
    assert float(jnp.min(res_can_pur.eigenvalues)) >= -1e-13
    assert_allclose(res_can_pur.gram[3, :], 0.0, atol=1e-14)
    assert int(res_can_pur.rank) == 3

    # Exact dense Hilbert-Schmidt oracle: (1/2) Tr((d_a rho)^dag (d_b rho))
    D = int(full_sup.s_dn_idx.shape[0])
    s1 = jnp.broadcast_to(full_sup.s_dn_idx[:, None, :], (D, D, n_dn))
    u1 = jnp.broadcast_to(full_sup.s_up_idx[:, None, :], (D, D, n_up))
    s2 = jnp.broadcast_to(full_sup.s_dn_idx[None, :, :], (D, D, n_dn))
    u2 = jnp.broadcast_to(full_sup.s_up_idx[None, :, :], (D, D, n_up))

    def rho_dense_fn(th):
        st = can_fn(th)
        return st.transformation.collapsed_density_element(st.reference, s1, u1, s2, u2)

    drho_dense = jax.jacfwd(rho_dense_fn)(th_c)
    G_hs_dense = 0.5 * jnp.einsum("ija,ijb->ab", jnp.conj(drho_dense), drho_dense).real
    G_hs_dense = 0.5 * (G_hs_dense + G_hs_dense.T)

    res_can_hs = fock_lift_gram(can_fn, th_c, full_sup, mode="exact_support", lift="hilbert_schmidt")
    assert_allclose(res_can_hs.gram, G_hs_dense, atol=1e-13)
    assert float(jnp.min(res_can_hs.eigenvalues)) >= -1e-13
    assert_allclose(res_can_hs.gram[3, :], 0.0, atol=1e-14)

    # Two-copy sampled Hilbert-Schmidt Gram matches dense G_hs_dense within MC tolerance and stays PSD!
    st_c = can_fn(th_c)
    draws1 = st_c.transformation.sample_joint(jax.random.PRNGKey(1851), st_c.reference, n_samples=2500)
    draws2 = st_c.transformation.sample_joint(jax.random.PRNGKey(1852), st_c.reference, n_samples=2500)
    res_hs_mc = jax.jit(
        lambda d1, d2: fock_lift_gram(
            can_fn, th_c, d1, mode="sampled", lift="hilbert_schmidt", samples_copy2=d2
        )
    )(draws1, draws2)
    assert float(jnp.min(res_hs_mc.eigenvalues)) >= -1e-13
    assert_allclose(res_hs_mc.gram, G_hs_dense, atol=0.06)


@pytest.mark.slow
def test_criterion3_qualification_passes_regular_and_stops_on_unqualified():
    """qualify_node_support passes regular supports, documents unsupported regimes, and strictly blocks unqualified cases."""
    rng = np.random.default_rng(1860)
    L, n_dn, n_up = 2, 1, 1
    H = operator.Hubbard(jnp.array([[0.0, -1.0], [-1.0, 0.0]], dtype=jnp.float64), 3.0)
    bonding = jnp.array([[1.0], [1.0]], dtype=jnp.float64) / math.sqrt(2.0)
    ref = vqs.SpinSlater(down=bonding, up=bonding)

    def dimer_fn(alpha):
        return vqs.NonGaussian(ref, SpinControlledRotation.dimer(alpha))

    full_sup = enumerate_fock_support(L, n_dn, n_up)

    # 1. Qualified regular point (alpha = 0.65: all 4 amplitudes >= 0.42, exact force & full Gram coverage)
    alpha_reg = jnp.asarray(0.65, dtype=jnp.float64)
    st_reg = dimer_fn(alpha_reg)
    probs_reg = jnp.abs(
        st_reg.transformation.amplitude(st_reg.reference, full_sup.s_dn_idx, full_sup.s_up_idx)
    ) ** 2
    reg_samp = FockSamples(full_sup.s_dn_idx, full_sup.s_up_idx, weights=probs_reg)

    report_ok = qualify_node_support(H, dimer_fn, alpha_reg, reg_samp, strict=True)
    assert isinstance(report_ok, NodeQualificationReport)
    assert report_ok.passed
    assert report_ok.reasons == ()
    assert not report_ok.has_moving_node
    assert report_ok.force_abs_diff < 1e-12
    assert report_ok.missing_tangent_directions == 0
    assert report_ok.nullspace_leakage == 0.0

    # Verify unsupported derivative regimes documentation is exposed via both report & observable namespace
    assert report_ok.unsupported_regimes == UNSUPPORTED_DERIVATIVE_REGIMES
    joined_docs = " ".join(report_ok.unsupported_regimes).lower()
    assert "slogdet" in joined_docs and "slogpf" in joined_docs and "log|psi" in joined_docs
    assert observable.qualify_node_support is qualify_node_support

    # 2. Unqualified exact node inside samples -> raises ValueError
    alpha_node = jnp.asarray(0.5 * math.pi, dtype=jnp.float64)
    with pytest.raises(ValueError, match="Exact nodal"):
        qualify_node_support(H, dimer_fn, alpha_node, full_sup, strict=True)

    # 3. Unqualified near-zero amplitude inside samples (delta = 1e-6 -> |psi| ~ 7e-7 < near_zero_tol) -> raises ValueError
    alpha_near = jnp.asarray(0.5 * math.pi - 1e-6, dtype=jnp.float64)
    st_near = dimer_fn(alpha_near)
    probs_near = jnp.abs(
        st_near.transformation.amplitude(st_near.reference, full_sup.s_dn_idx, full_sup.s_up_idx)
    ) ** 2
    near_samp = FockSamples(full_sup.s_dn_idx, full_sup.s_up_idx, weights=probs_near)
    with pytest.raises(ValueError, match="Near-zero"):
        qualify_node_support(H, dimer_fn, alpha_near, near_samp, strict=True)

    # 4. Qualified regular mixed CanonicalSpinSlater (physical collapsed support without eigenlabels)
    V_dn = _random_unitary(rng, L, complex_entries=True)
    V_up = _random_unitary(rng, L, complex_entries=True)

    def can_dimer_fn(th):
        c_ref = vqs.CanonicalSpinSlater(
            V_dn=V_dn,
            V_up=V_up,
            x_dn=jnp.array([-0.5, 0.5]) + th[1] * jnp.array([0.4, -0.4]),
            x_up=jnp.array([-0.3, 0.3]),
            n_dn=1,
            n_up=1,
        )
        return vqs.NonGaussian(c_ref, SpinControlledRotation.dimer(th[0]))

    th_can_ok = jnp.array([0.65, 0.2], dtype=jnp.float64)
    st_can_ok = can_dimer_fn(th_can_ok)
    diag_probs = jax.vmap(
        lambda sd, su: st_can_ok.transformation.collapsed_density_element(
            st_can_ok.reference, sd, su, sd, su
        ).real
    )(full_sup.s_dn_idx, full_sup.s_up_idx)
    phys_samp = FockSamples(full_sup.s_dn_idx, full_sup.s_up_idx, weights=diag_probs)
    report_can_ok = qualify_node_support(H, can_dimer_fn, th_can_ok, phys_samp, strict=True)
    assert report_can_ok.passed
    assert report_can_ok.force_abs_diff < 1e-12
    assert report_can_ok.missing_tangent_directions == 0
