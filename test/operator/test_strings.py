"""Jordan–Wigner strings in paired Gaussians, checked against spin matrices."""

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

_hopping, _pairing, _parity = (jax.jit(f) for f in (strings.hopping, strings.pairing, strings.parity))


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


@pytest.mark.parametrize("dtype", [float, complex])
@pytest.mark.parametrize("temperature", [0.0, 2.5])
def test_endpoints_orientation_and_order(temperature, dtype):
    # Paired Gaussian, pure or mixed. The reference uses only tensor
    # products of Pauli matrices: no fermionic sign convention is shared.
    H = _quadratic(np.random.default_rng(3))
    energies, U = np.linalg.eigh(H if dtype is complex else H.real)
    weights = (
        np.exp(-(energies - energies[0]) / temperature)
        if temperature
        else np.eye(2**N)[0]
    )
    rho = (U * weights / weights.sum()) @ U.conj().T
    Gamma_f = _covariance(rho)
    Gamma_f = Gamma_f if dtype is complex else Gamma_f.real
    assert abs(Gamma_f[:N, N:]).max() > 0.1

    hop, pair, parity = _spin_tables(lambda op: np.trace(rho @ op))
    assert abs(pair[0, N - 1]) > 1e-4 and abs(hop[0, N - 1]) > 1e-4
    assert_allclose(_hopping(Gamma_f), hop, atol=1e-14)
    assert_allclose(_pairing(Gamma_f), pair, atol=1e-14)
    assert_allclose(_parity(Gamma_f), parity, atol=1e-14)
    batch = jnp.stack([Gamma_f, Gamma_f.conj()])
    assert_allclose(_hopping(batch), [hop, hop.conj()], atol=1e-14)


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


def test_zero_parity_with_finite_insertion():
    def n1(angle):
        return _rotated(angle)[N + 1, N + 1].real

    # Tune the rotation so that the only interior site is half filled.
    angle = 0.1
    for _ in range(30):
        angle = angle - (n1(angle) - 0.5) / jax.grad(n1)(angle)
    G = _rotated(angle)
    assert abs(_parity(G)[0, 2]) < 1e-14
    assert abs(G[N, 1] * G[1, N + 2]) > 1e-3  # the anomalous contraction

    def actual(angle):
        return _hopping(_rotated(angle))[0, 2]

    def expected(angle):
        return _one_site_string(_rotated(angle), 0, 1, 2)

    value, slope = jax.jvp(actual, (angle,), (1.0,))
    assert abs(value) > 1e-2
    assert_allclose((value, slope), jax.jvp(expected, (angle,), (1.0,)), rtol=1e-12)


@pytest.mark.parametrize("dtype", [float, complex])
@pytest.mark.parametrize("state", ["Fock", "bonds"])
def test_derivative_where_the_transfer_vanishes(state, dtype):
    # In a Fock state every transfer vanishes. With hopping only on the bonds (0, 1), (2, 3), (4, 5) at a finite
    # temperature so does the transfer from 0 to 3, and the block of the sites 1 and 2 in between is zero, which
    # the border does not repair. Rotate both by exp(-iθQ): d⟨O⟩/dθ = i⟨[Q, O]⟩.
    if state == "Fock":
        rho = np.diag(np.eye(2**N)[int("010110", 2)])  # sites 0, 2 and 5 are occupied
    else:
        H = sum(C[i].T @ C[i + 1] + C[i + 1].T @ C[i] for i in (0, 2, 4))
        energies, U = np.linalg.eigh(H)
        rho = (U * np.exp(-energies)) @ U.T / np.exp(-energies).sum()
    Q = _quadratic(np.random.default_rng(11))
    Q = Q if dtype is complex else 1j * Q.imag
    slope = 1j * (rho @ Q - Q @ rho)

    Gamma_f, tangent = _covariance(rho), _covariance(slope)
    if dtype is float:
        Gamma_f, tangent = Gamma_f.real, tangent.real
    values, slopes = (_spin_tables(lambda op: np.trace(matrix @ op)) for matrix in (rho, slope))
    assert abs(values[0][0, 3]) < 1e-15 and abs(slopes[0][0, 3]) > 1e-2
    for function, value, derivative in zip((_hopping, _pairing, _parity), values, slopes):
        actual = jax.jvp(function, (Gamma_f,), (tangent,))
        assert_allclose(actual[0], value, atol=1e-14)
        assert_allclose(actual[1], derivative, atol=1e-13)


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
            result[i, j] = np.linalg.det(block)
            result[j, i] = result[i, j].conj()
    return result


@pytest.mark.parametrize("n, dtype", [(N, float), (20, float), (20, complex)])
def test_number_conserving_limit(n, dtype):
    """Every string is a determinant, also where strings of different length share a batch."""
    entries = np.random.default_rng(42).normal(size=(n, n, 2)) @ [1, 1j]
    Q = np.linalg.qr(entries if dtype is complex else entries.real)[0]
    C = (Q * np.linspace(0.08, 0.89, n)) @ Q.conj().T
    Gamma_f = fermions.normal_covariance(jnp.array(C))
    assert_allclose(_hopping(Gamma_f), _bordered_determinants(C), rtol=1e-11, atol=1e-14)
    assert_allclose(_pairing(Gamma_f), 0, atol=1e-15)
    between = np.ones((n, n))
    for i in range(n):
        for j in range(i, n):
            between[i, j] = between[j, i] = np.linalg.det((np.eye(n) - 2 * C)[i + 1 : j, i + 1 : j]).real
    assert_allclose(_parity(Gamma_f), between, rtol=1e-11, atol=1e-14)


def test_transfer_across_a_half_filled_site():
    # Half-filled middle site: the parity vanishes, the transfer does not.
    def transfer(a):
        C = jnp.array([[0.5, a, 0.0], [a, 0.5, 0.15], [0.0, 0.15, 0.5]])
        return _hopping(fermions.normal_covariance(C))[0, 2].real

    assert_allclose(jax.value_and_grad(transfer)(0.2), [0.06, 0.30], atol=1e-15)
    v = jnp.array([0.5, jnp.sqrt(0.5), 0.5])
    slater = fermions.normal_covariance(jnp.outer(v, v))
    assert_allclose(_hopping(slater)[0, 2], 0.25, atol=1e-15)
