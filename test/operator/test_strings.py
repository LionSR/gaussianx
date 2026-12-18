"""Jordan–Wigner strings in paired Gaussians, checked against spin matrices."""

import math
from functools import reduce

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianx.gaussian import fermions, strings

N = 6
_LOWER = np.array([[0, 0], [1, 0.0]])
_Z = np.diag([1.0, -1.0])


def _site(op, i):
    return reduce(np.kron, [op if k == i else np.eye(2) for k in range(N)])


SM = [_site(_LOWER, i) for i in range(N)]
SZ = [_site(_Z, i) for i in range(N)]
# σ⁺_i = exp(iπ Σ_{l<i} n_l) c_i†, written with spin matrices only.
C = [
    reduce(np.matmul, [-SZ[l] for l in range(i)], np.eye(2**N)) @ SM[i]
    for i in range(N)
]
NAMBU = C + [c.conj().T for c in C]


def _quadratic(rng, pairing=1.0):
    h = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    D = pairing * (rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N)))
    H = sum(
        h[i, j] * C[i].conj().T @ C[j] + D[i, j] * C[i] @ C[j]
        for i in range(N)
        for j in range(N)
    )
    return H + H.conj().T


def _covariance(rho):
    return jnp.array(
        [[np.trace(rho @ a @ b.conj().T) for b in NAMBU] for a in NAMBU], complex
    )


def _spin_tables(expect):
    hop = np.array(
        [[expect(SM[i].conj().T @ SM[j]) for j in range(N)] for i in range(N)]
    )
    pair = np.array([[expect(SM[i] @ SM[j]) for j in range(N)] for i in range(N)])
    parity = np.array(
        [
            [
                expect(
                    reduce(
                        np.matmul,
                        [-SZ[l] for l in range(min(i, j) + 1, max(i, j))],
                        np.eye(2**N),
                    )
                )
                for j in range(N)
            ]
            for i in range(N)
        ]
    )
    return hop, pair, parity


@pytest.mark.slow
@pytest.mark.parametrize("temperature", [0.0, 2.5])
def test_endpoints_orientation_and_order(temperature):
    # Complex paired Gaussian, pure or mixed. The reference uses only tensor
    # products of Pauli matrices: no fermionic sign convention is shared.
    energies, U = np.linalg.eigh(_quadratic(np.random.default_rng(3)))
    weights = (
        np.exp(-(energies - energies[0]) / temperature)
        if temperature
        else np.eye(2**N)[0]
    )
    rho = (U * weights / weights.sum()) @ U.conj().T
    Gamma_f = _covariance(rho)
    assert abs(Gamma_f[:N, N:]).max() > 0.1

    hop, pair, parity = _spin_tables(lambda op: np.trace(rho @ op))
    assert abs(pair[0, N - 1]) > 5e-4 and abs(hop[0, N - 1]) > 5e-4
    assert_allclose(strings.hopping(Gamma_f), hop, atol=1e-14)
    assert_allclose(strings.pairing(Gamma_f), pair, atol=1e-14)
    assert_allclose(strings.parity(Gamma_f), parity, atol=1e-14)
    batch = jnp.stack([Gamma_f, Gamma_f.conj()])
    assert_allclose(jax.jit(strings.hopping)(batch), [hop, hop.conj()], atol=1e-14)


def _one_site_string(G, i, l, j):
    """⟨c_i†(1 − 2 n_l) c_j⟩ by its three contractions, i < l < j."""
    cd_c, cd_cd, c_c = G[N:, N:], G[N:, :N], G[:N, N:]  # ⟨c†c⟩, ⟨c†c†⟩, ⟨cc⟩
    four = cd_cd[i, l] * c_c[l, j] - cd_c[i, l] * cd_c[l, j] + cd_c[i, j] * cd_c[l, l]
    return cd_c[i, j] - 2 * four


def _rotated(angle):
    # A real rotation of the Majorana covariance keeps a mixed product state
    # Gaussian and generates complex pairing between all sites.
    n = jnp.array([0.2, 0.35, 0.7, 0.4, 0.9, 0.1])
    Gamma_m = fermions.majorana_covariance(jnp.diag(jnp.concatenate((1 - n, n))))
    A = jnp.array(np.random.default_rng(1).normal(size=(2 * N, 2 * N)))
    O = jax.scipy.linalg.expm(angle * (A - A.T))
    return fermions.nambu_covariance(O @ Gamma_m @ O.T)


@pytest.mark.slow
def test_zero_parity_with_finite_insertion():
    def n1(angle):
        return _rotated(angle)[N + 1, N + 1].real

    # Tune the rotation so that the only interior site is half filled.
    angle = 0.1
    for _ in range(30):
        angle = angle - (n1(angle) - 0.5) / jax.grad(n1)(angle)
    G = _rotated(angle)
    assert abs(strings.parity(G)[0, 2]) < 1e-14
    assert abs(G[N, 1] * G[1, N + 2]) > 1e-3  # the anomalous contraction

    def actual(angle):
        return strings.hopping(_rotated(angle))[0, 2]

    def expected(angle):
        return _one_site_string(_rotated(angle), 0, 1, 2)

    value, slope = jax.jvp(actual, (angle,), (1.0,))
    assert abs(value) > 1e-2
    assert_allclose((value, slope), jax.jvp(expected, (angle,), (1.0,)), rtol=1e-12)


def test_derivative_where_every_insertion_vanishes():
    # In a Fock state all transfers vanish and the bordered matrices lose
    # rank through zero rows. Rotate by exp(−iθQ): d⟨O⟩/dθ = i⟨[Q, O]⟩.
    occupied = [1, 0, 1, 1, 0, 0]
    psi = np.eye(2**N)[int("".join(str(1 - n) for n in occupied), 2)]
    Q = _quadratic(np.random.default_rng(11))

    def expect(op):
        return psi @ op @ psi

    def slope(op):
        return 1j * expect(Q @ op - op @ Q)

    Gamma_f, tangent = (
        _covariance(np.outer(psi, psi)),
        _covariance(1j * (np.outer(psi, psi) @ Q - Q @ np.outer(psi, psi))),
    )
    assert_allclose(jnp.diag(Gamma_f)[N:], occupied, atol=1e-15)
    for function, values, slopes in zip(
        (strings.hopping, strings.pairing, strings.parity),
        _spin_tables(expect),
        _spin_tables(slope),
    ):
        value, derivative = jax.jvp(function, (Gamma_f,), (tangent,))
        assert_allclose(value, values, atol=1e-14)
        assert_allclose(derivative, slopes, atol=1e-13)
    assert abs(_spin_tables(slope)[0][0, N - 1]) > 1e-2


def _bordered_determinants(C):
    """Number-conserving ⟨c_i† P_ij c_j⟩: rows [i, I], columns [j, I]."""
    n = len(C)
    result = np.array(C)
    for i in range(n):
        for j in range(i + 2, n):
            inner = np.arange(i + 1, j)
            rows, cols = np.r_[i, inner], np.r_[j, inner]
            block = C[np.ix_(rows, cols)]
            block[1:] = np.eye(j - i)[1:] - 2 * block[1:]
            result[i, j] = result[j, i] = np.linalg.det(block)
    return result


@pytest.mark.slow
def test_number_conserving_limit():
    rng = np.random.default_rng(42)
    Q = np.linalg.qr(rng.normal(size=(7, 7)))[0]
    C = (Q * np.linspace(0.08, 0.89, 7)) @ Q.T
    Gamma_f = fermions.normal_covariance(jnp.array(C))
    assert_allclose(strings.hopping(Gamma_f), _bordered_determinants(C), atol=1e-14)
    assert_allclose(strings.pairing(Gamma_f), 0, atol=1e-15)

    # Half-filled middle site: the parity vanishes, the transfer does not.
    def transfer(a):
        C = jnp.array([[0.5, a, 0.0], [a, 0.5, 0.15], [0.0, 0.15, 0.5]])
        return strings.hopping(fermions.normal_covariance(C))[0, 2].real

    assert_allclose(jax.value_and_grad(transfer)(0.2), [0.06, 0.30], atol=1e-15)
    v = jnp.array([0.5, jnp.sqrt(0.5), 0.5])
    slater = fermions.normal_covariance(jnp.outer(v, v))
    assert_allclose(strings.hopping(slater)[0, 2], 0.25, atol=1e-15)


@pytest.mark.slow
def test_pairing_fixed_number_fast_path():
    """Verify strings.pairing(..., fixed_number=True) fast path is exact on normal & paired states under JIT."""
    rng = np.random.default_rng(202607)
    Q = np.linalg.qr(rng.normal(size=(7, 7)))[0]
    C = (Q * np.linspace(0.1, 0.85, 7)) @ Q.T
    G_norm = fermions.normal_covariance(jnp.asarray(C))

    jit_pair = jax.jit(lambda g: strings.pairing(g, fixed_number=True))
    assert_allclose(jit_pair(G_norm), jnp.zeros((7, 7)), atol=1e-15)

    # Batched number-conserving covariances:
    G_norm_batch = jnp.stack([G_norm, G_norm.conj()])
    assert_allclose(jit_pair(G_norm_batch), jnp.zeros((2, 7, 7)), atol=1e-15)

    # Safe fallback on genuinely paired state (single & batched):
    G_paired = _rotated(0.35)
    assert float(jnp.max(jnp.abs(G_paired[:N, N:]))) > 1e-2
    assert_allclose(jit_pair(G_paired), strings.pairing(G_paired), atol=1e-14)
    G_mix_batch = jnp.stack([G_paired, G_paired.conj()])
    assert_allclose(jit_pair(G_mix_batch), strings.pairing(G_mix_batch), atol=1e-14)


def _random_fermion_cov(rng: np.random.Generator, N: int, *, complex_val: bool = True, paired: bool = True) -> jnp.ndarray:
    r"""Build a valid Nambu covariance $\Gamma_f = \langle C C^\dagger \rangle$, $C = (c, c^\dagger)$, of shape (2N, 2N)."""
    if paired:
        # Random Hermitian BdG Hamiltonian -> mixed thermal covariance at beta = 1.1
        A = rng.normal(size=(N, N)) + (1j * rng.normal(size=(N, N)) if complex_val else 0.0)
        h = 0.5 * (A + A.conj().T)
        B = rng.normal(size=(N, N)) + (1j * rng.normal(size=(N, N)) if complex_val else 0.0)
        delta = 0.4 * (B - B.T)
        H_bdg = np.block([[h, delta], [delta.conj().T, -h.T]])
        return fermions.thermal_covariance(jnp.asarray(1.1 * H_bdg))
    # Number-conserving half-filled translation-invariant ring with n_l = 1/2 on every site
    k = 2.0 * np.pi * np.arange(N) / N
    occ_k = np.zeros(N, dtype=np.float64)
    occ_k[np.argsort(-np.cos(k), kind="stable")[: N // 2]] = 1.0
    F = np.exp(1j * np.outer(np.arange(N), k)) / math.sqrt(N)
    rho = (F.conj() * occ_k[None, :]) @ F.T  # rho_ij = <c_i^dag c_j>
    zero = np.zeros((N, N), dtype=np.complex128)
    return jnp.asarray(np.block([[np.eye(N) - rho.T, zero], [zero, rho]]))


def test_nested_jw_strings_schur_vs_exact_all_regimes():
    """Verify Schur-complement `nested_jw_strings` & `all_interval_zz_correlations` across all pivot regimes."""
    with jax.enable_x64():
        rng = np.random.default_rng(2025)

        # Regime A: Generic complex mixed paired state (rank-2 fast path)
        N = 8
        Gf_gen = _random_fermion_cov(rng, N, complex_val=True, paired=True)
        out = jax.jit(lambda g: strings.nested_jw_strings(g, include_pairing=True, include_zz=True))(Gf_gen)
        P_ref = strings.parity(Gf_gen)
        H_ref = strings.hopping(Gf_gen)
        Pair_ref = strings.pairing(Gf_gen)
        np.testing.assert_allclose(out["parity"], P_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(out["hopping"], H_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(out["pairing"], Pair_ref, rtol=1e-12, atol=1e-12)

        # Regime B: Half-filled translation-invariant chain where Gamma_{m, l, N+l} == 0 on EVERY site (rank-4 path!)
        N_hf = 10
        Gf_hf = _random_fermion_cov(rng, N_hf, complex_val=True, paired=False)
        Gm_hf = fermions.majorana_covariance(Gf_hf)
        np.testing.assert_allclose(np.diag(np.asarray(Gm_hf)[:N_hf, N_hf:]), 0.0, atol=1e-14)
        out_hf = jax.jit(lambda g: strings.nested_jw_strings(g, include_pairing=True, include_zz=True))(Gf_hf)
        np.testing.assert_allclose(out_hf["parity"], strings.parity(Gf_hf), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(out_hf["hopping"], strings.hopping(Gf_hf), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(out_hf["pairing"], strings.pairing(Gf_hf), rtol=1e-12, atol=1e-12)

        # Regime C: Singular disconnected state (decoupled Bell dimers where 4x4 block can be singular -> fallback!)
        N_s = 8
        Gm_sing = np.zeros((2 * N_s, 2 * N_s), dtype=np.float64)
        # Pair site 0 with site 3 (skipping 1,2), site 1 with site 2, site 4..7 empty/full
        # Build valid skew-symmetric orthogonal Majorana covariance via permutation of dimers
        pairs = [(0, 3), (1, 2), (4, 5), (6, 7)]
        for a_i, b_i in pairs:
            Gm_sing[a_i, b_i] = 1.0
            Gm_sing[b_i, a_i] = -1.0
            Gm_sing[N_s + a_i, N_s + b_i] = 1.0
            Gm_sing[N_s + b_i, N_s + a_i] = -1.0
        Gf_sing = fermions.nambu_covariance(jnp.asarray(Gm_sing))
        np.testing.assert_allclose(fermions.majorana_covariance(Gf_sing), Gm_sing, atol=1e-13)
        out_sing = strings.nested_jw_strings(Gf_sing, include_pairing=True, include_zz=True)
        np.testing.assert_allclose(out_sing["parity"], strings.parity(Gf_sing), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(out_sing["hopping"], strings.hopping(Gf_sing), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(out_sing["pairing"], strings.pairing(Gf_sing), rtol=1e-12, atol=1e-12)

        # Regime D: Batched (3, 2N, 2N) input under jax.jit
        Gf_batch = jnp.stack(
            [
                _random_fermion_cov(rng, N, complex_val=True, paired=True),
                _random_fermion_cov(rng, N, complex_val=True, paired=False),
                Gf_sing,
            ],
            axis=0,
        )
        out_b = jax.jit(lambda g: strings.nested_jw_strings(g, include_pairing=True, include_zz=True))(Gf_batch)
        np.testing.assert_allclose(out_b["hopping"], jax.vmap(strings.hopping)(Gf_batch), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(out_b["parity"], jax.vmap(strings.parity)(Gf_batch), rtol=1e-12, atol=1e-12)

        # Regime E: reverse-mode gradients agree along physical covariances. (Raw-entry gradients
        # need not: the two evaluations read different triangles of the skew Majorana covariance.)
        W_test = jnp.asarray(rng.normal(size=(6, 6)), dtype=jnp.float64)
        theta0 = jnp.asarray(rng.normal(size=(4, 6, 6)), dtype=jnp.float64)

        def thermal(theta):
            A, B = theta[0] + 1j * theta[1], theta[2] + 1j * theta[3]
            h, delta = 0.5 * (A + A.conj().T), 0.4 * (B - B.T)
            return fermions.thermal_covariance(1.1 * jnp.block([[h, delta], [delta.conj().T, -h.T]]))

        refs = {"hopping": strings.hopping, "pairing": strings.pairing, "parity": strings.parity,
                "zz_string": strings.all_interval_zz_correlations}  # fmt: skip
        for key, ref in refs.items():
            g_fast = jax.grad(
                lambda t: jnp.real(jnp.sum(W_test * strings.nested_jw_strings(thermal(t), include_zz=True)[key]))
            )(theta0)
            g_ref = jax.grad(lambda t: jnp.real(jnp.sum(W_test * ref(thermal(t)))))(theta0)
            assert float(jnp.max(jnp.abs(g_ref))) > 1e-3
            np.testing.assert_allclose(g_fast, g_ref, rtol=1e-10, atol=1e-11)

        # Closed-interval Z strings: Schur sweep == Pfaffian table in every regime
        for Gf in (Gf_gen, Gf_hf, Gf_sing):
            np.testing.assert_allclose(
                strings.nested_jw_strings(Gf, include_zz=True)["zz_string"],
                strings.all_interval_zz_correlations(Gf),
                rtol=1e-12,
                atol=1e-12,
            )
        np.testing.assert_allclose(
            out_b["zz_string"], strings.all_interval_zz_correlations(Gf_batch), rtol=1e-12, atol=1e-12
        )


def test_jw_string_tables_match_exact_spin_chain():
    """Verify every string table against a dense 2^N thermal state of the Jordan-Wigner spin chain."""
    from scipy.linalg import expm

    with jax.enable_x64():
        rng = np.random.default_rng(404)
        N = 4
        A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        B = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        h, delta = 0.5 * (A + A.conj().T), 0.4 * (B - B.T)
        Omega = 0.9 * np.block([[h, delta], [delta.conj().T, -h.T]])
        Gf = fermions.thermal_covariance(jnp.asarray(Omega))

        # sigma^z = 2 n - 1 and sigma^+_l = exp(i pi sum_{k<l} n_k) c_l^dag
        sz, sp, eye2 = np.diag([1.0, -1.0]), np.array([[0.0, 1.0], [0.0, 0.0]]), np.eye(2)

        def site(op, l):
            out = np.eye(1)
            for k in range(N):
                out = np.kron(out, op if k == l else eye2)
            return out

        Z = [site(sz, l) for l in range(N)]
        Sp = [site(sp, l) for l in range(N)]
        chain = lambda ops: np.linalg.multi_dot([np.eye(2**N), np.eye(2**N), *ops])  # noqa: E731
        cdag = [chain([-Z[k] for k in range(l)]) @ Sp[l] for l in range(N)]
        C = [c.conj().T for c in cdag] + cdag
        H = 0.5 * sum(Omega[a, b] * C[a].conj().T @ C[b] for a in range(2 * N) for b in range(2 * N))
        rho = expm(-H)
        rho /= np.trace(rho)
        avg = lambda op: np.trace(rho @ op)  # noqa: E731
        np.testing.assert_allclose(
            Gf, [[avg(C[a] @ C[b].conj().T) for b in range(2 * N)] for a in range(2 * N)], atol=1e-12
        )

        hop, pair, par, zz = (np.zeros((N, N), dtype=np.complex128) for _ in range(4))
        for i in range(N):
            for j in range(N):
                lo, hi = min(i, j), max(i, j)
                hop[i, j] = avg(Sp[i] @ Sp[j].T)
                pair[i, j] = 0.0 if i == j else avg(Sp[i].T @ Sp[j].T)
                par[i, j] = avg(chain([-Z[l] for l in range(lo + 1, hi)]))
                zz[i, j] = avg(chain(Z[lo : hi + 1]))

        out = strings.nested_jw_strings(Gf, include_pairing=True, include_zz=True)
        exact = {"hopping": hop, "pairing": pair, "parity": par, "zz_string": zz}
        tables = {"hopping": strings.hopping, "pairing": strings.pairing, "parity": strings.parity,
                  "zz_string": strings.all_interval_zz_correlations}  # fmt: skip
        for key, ref in exact.items():
            np.testing.assert_allclose(tables[key](Gf), ref, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(out[key], ref, rtol=1e-11, atol=1e-11)
