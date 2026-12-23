"""Products between two different Gaussian states against explicit Fock-space matrices."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg as sl

from gaussianx.fock import FermionFock
from gaussianx.gaussian import generalized_wick as gw

N = 4


@pytest.fixture(autouse=True)
def _double_precision():
    with jax.enable_x64():
        yield


def modes():
    return [np.asarray(c) for c in FermionFock(N).fermion_ops()[0]]


def cases(rng):
    """Name, transition, and the operator X with S<L...> = tr(L... X)."""
    c = modes()
    normal = lambda *s: rng.normal(size=s) + 1j * rng.normal(size=s)
    second = lambda h: sum(h[i, j] * c[i].T @ c[j] for i in range(N) for j in range(N))
    vacuum = np.eye(2**N)[0]

    def determinant(W):
        state = vacuum
        for w in W.T[::-1]:
            state = sum(x * m.T for x, m in zip(w, c, strict=True)) @ state
        return state

    a, b = (np.linalg.qr(normal(N, 2))[0] for _ in range(2))
    yield "slater", gw.orbitals(a, b.conj().T @ a, b.conj().T), np.outer(determinant(a), determinant(b).conj())
    b = sl.null_space(a.conj().T)  # orthogonal frames, zero overlap
    yield "orthogonal", gw.orbitals(a, b.conj().T @ a, b.conj().T), np.outer(determinant(a), determinant(b).conj())

    h, ka, kb = (x + x.conj().T for x in (normal(N, N), normal(N, N), normal(N, N)))
    Wa, Wb = sl.expm(1j * ka), sl.expm(1j * kb)
    f = np.linalg.inv(np.eye(N) + sl.expm(h))
    rho = sl.expm(-second(h))
    X = sl.expm(1j * second(ka)) @ rho @ sl.expm(-1j * second(kb)) / np.trace(rho)
    yield "thermal", gw.orbitals(Wa @ f, np.eye(N) - f + Wb.conj().T @ Wa @ f, Wb.conj().T), X

    F, G = (x - x.T for x in (normal(N, N), normal(N, N)))
    paired = lambda F: sl.expm(sum(F[i, j] * c[i].T @ c[j].T for i in range(N) for j in range(N)) / 2) @ vacuum
    yield "paired", gw.pairs(F, G), np.outer(paired(G), paired(F).conj())


def test_overlaps_and_ordered_products_of_every_family():
    rng = np.random.default_rng(3)
    c = modes()
    C = np.array([*c, *(m.T for m in c)])
    for name, t, X in cases(rng):
        for k in (0, 2, 4, 6):
            rows = rng.normal(size=(k, 2 * N)) + 1j * rng.normal(size=(k, 2 * N))
            product = np.eye(2**N)
            for row in rows:
                product = product @ np.tensordot(row, C, 1)
            exact = np.trace(product @ X)
            value, scale = t.product(jnp.asarray(rows))
            np.testing.assert_allclose(value * np.exp(scale), exact, atol=1e-9 * max(1, abs(exact)), err_msg=f"{name} {k}")
            if name != "orthogonal" and k:
                np.testing.assert_allclose(t.moments(jnp.asarray(rows)), exact / np.trace(X), rtol=1e-8, err_msg=f"{name} {k}")


def test_displaced_thermal_mode():
    cut, a, b = 60, 0.4, -0.3
    low = np.diag(np.sqrt(np.arange(1, cut)), 1)
    x, p = low + low.T, -1j * (low - low.T)
    rho = np.diag(np.exp(-0.9 * np.arange(cut)))
    rho = rho / np.trace(rho)
    nu = 1 / np.tanh(0.45)
    t = gw.displaced(jnp.array([a]), jnp.array([b]), jnp.array([nu]), jnp.array([nu]))
    X = sl.expm(1j * a * p) @ rho @ sl.expm(-1j * b * p)
    value, scale = t.product(jnp.array([[1.0, 0], [0.5, 2], [0, 1]]))
    np.testing.assert_allclose(value * np.exp(scale), np.trace(x @ (0.5 * x + 2 * p) @ p @ X), atol=1e-8)
