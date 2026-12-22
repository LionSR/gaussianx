"""Purified Hubbard states against the two-site Fock space and free fermions."""

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose
import pytest

from gaussianx import fock
from gaussianx.models import hubbard_purified as hp

U, MU = 8.0, 3.5


@pytest.fixture(scope="module")
def dimer():
    """A generic state and a map from states to vectors, up to a phase, in 256 dimensions."""
    with jax.enable_x64():
        space = fock.FermionFock(8)
        A = np.array(sum(space.majorana_ops(bit_order="lsb"), [])).reshape(2, 2, 4, 256, 256)
        A = A.transpose(1, 0, 2, 3, 4).reshape(16, 256, 256)
        n = np.array([np.diag(x).real for x in space.number_ops()])
        bits = np.arange(256)[None] >> np.arange(8)[:, None] & 1
        assert sorted(map(tuple, n.T)) == sorted(map(tuple, bits.T))
        pairs = jnp.asarray(np.einsum("pij,qjk->pqik", A, A))

        @jax.jit
        def vector(state):
            C = hp._contraction(hp._correlations(state.covariance, state.lattice), [(0, 0), (0, 1)], 0, state.lattice)
            parent = jnp.einsum("pq,pqij->ij", 0.25j * C.reshape(16, 16).imag, pairs)
            psi = jnp.linalg.eigh(0.5 * (parent + parent.conj().T))[1][:, 0]
            a, b = bits[:4], bits[4:]
            phase = jnp.einsum("ax,ab,bx->x", a, state.bond, b)
            for s, occ in enumerate((a, b)):
                phase += sum(x * occ[p] * occ[q] for x, p, q in zip(state.onsite[s], *hp.PAIRS))
                phase += state.linear[s] @ occ
            return jnp.kron(state.lift[1], state.lift[0]) @ (jnp.exp(-1j * phase) * psi)

        state = hp.PurifiedHubbard.infinite_temperature(1, jax.random.key(3), noise=0.25)
        yield state, vector, A


def _site(operator, j):
    return np.kron(np.eye(16), operator) if j == 0 else np.kron(operator, np.eye(16))


def _hamiltonian(A):
    c = 0.5 * (A.reshape(2, 2, 4, 256, 256)[:, 0] + 1j * A.reshape(2, 2, 4, 256, 256)[:, 1])
    hop = -sum(c[0, s].conj().T @ c[1, s] for s in (0, 1))
    ops = hp.site_operators()
    return hop + hop.conj().T + sum(_site(U * ops["doublon"] - MU * ops["density"], j) for j in (0, 1))


def test_dimer_energy_and_correlations_match_fock(dimer):
    state, vector, A = dimer
    with jax.enable_x64():
        psi = np.asarray(vector(state))
        mean = lambda O: np.vdot(psi, O @ psi).real  # noqa: E731
        assert_allclose(jax.jit(hp.energy)(state, U, MU), mean(_hamiltonian(A)) / 2, atol=1e-11)

        ops, result = hp.site_operators(), hp.correlations(state, ((0, 1),))
        d, h = (np.array([mean(_site(ops[k], j)) for j in (0, 1)]) for k in ("doublon", "hole"))
        both = [mean(_site(ops["doublon"], i) @ _site(ops["hole"], 1 - i)) for i in (0, 1)]
        assert_allclose(result["doublon"], d.mean(), atol=1e-11)
        assert_allclose(result["doublon_hole"][0], np.mean(both) - d @ h[::-1] / 2, atol=1e-11)
        spin = sum(mean(_site(ops["spin_" + k], 0) @ _site(ops["spin_" + k], 1)) for k in "xyz") / 3
        assert_allclose(result["spin"][0], spin, atol=1e-11)


@pytest.mark.slow
def test_dimer_metric_and_force_match_fock(dimer):
    state, vector, A = dimer
    with jax.enable_x64():
        _, metric, force = jax.jit(hp.metric_and_force)(state, U, MU)
        psi, H, step = np.asarray(vector(state)), _hamiltonian(A), 1e-4
        directions = np.random.default_rng(6).normal(size=(12, force.size))
        # Isolate each group of coordinates as well as mixing them.
        n = state.covariance.shape[0] * 120
        for k, keep in enumerate((slice(0, n), slice(n, n + 36), slice(n + 36, None))):
            mask = np.zeros(force.size)
            mask[keep] = 1
            directions[3 * k : 3 * k + 3] *= mask

        def shifted(v):
            phi = np.asarray(vector(state.move(jnp.asarray(v))))
            return phi * np.exp(-1j * np.angle(np.vdot(psi, phi)))

        D = np.array([(shifted(step * v) - shifted(-step * v)) / (2 * step) for v in directions])
        D -= np.outer(D @ psi.conj(), psi)
        assert_allclose(directions @ metric @ directions.T, (D.conj() @ D.T).real, rtol=1e-5, atol=1e-5)
        assert_allclose(directions @ force, -0.5 * (D.conj() @ H @ psi).real, rtol=1e-5, atol=1e-5)


@pytest.mark.slow
def test_noninteracting_cooling_is_exact():
    with jax.enable_x64():
        L, mu, betas = 4, -0.7, np.array([0.5, 1.5])
        state = hp.PurifiedHubbard.infinite_temperature(L, jax.random.key(0), noise=1e-4)
        _, path = hp.cool(state, betas, 0.0, mu, max_dbeta=0.05, gaussian=True)
        k = 2 * np.pi * np.arange(L) / L
        e = (-2 * np.cos(k)[:, None] - 2 * np.cos(k) - mu).ravel()
        f = 1 / (np.exp(betas[:, None] * e) + 1)
        assert_allclose(path.energy, 2 * np.mean(e * f, axis=1), atol=2e-3)
        assert_allclose(path.observables["density"], 2 * f.mean(axis=1), atol=2e-3)
        assert_allclose(path.observables["doublon"], f.mean(axis=1) ** 2, atol=2e-3)
        omega = -2 * np.mean(np.log1p(np.exp(-betas[:, None] * e)), axis=1) / betas
        assert_allclose(path.grand_potential, omega, atol=2e-3)
