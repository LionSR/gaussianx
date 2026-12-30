"""Energy filters of the fermion Ising chain against its full spectrum, from the matrix or from sums over all levels."""

from functools import partial, reduce
from math import comb

import jax
import numpy as np
import pytest

from gaussianx.gaussian.fermions import paired_fock_return
from gaussianx.lattice import PeriodicLattice
from gaussianx.models.ising_filter import canonical_magnetization, filter_fock, filtered_magnetization, momentum_modes
from gaussianx.observable.spectra import cosine_filter

assert_close = partial(np.testing.assert_allclose, rtol=0)


def dense_modes(n, g, h):
    """Annihilation operators, particle number, levels and eigenvectors of Eq. (13) in real space."""
    z, lower = np.diag([1, -1]), np.array([[0, 1], [0, 0]])
    a = [reduce(np.kron, [z] * i + [lower] + [np.eye(2)] * (n - i - 1)) for i in range(n)]
    number = sum(c.T @ c for c in a)
    bonds = sum((b + b.T) @ (c - c.T) for b, c in zip(a, a[1:] + a[:1], strict=True))
    levels, u = np.linalg.eigh(g / 2 * bonds + h * (number - n / 2 * np.eye(2**n)))
    return a, number, levels, u


@pytest.mark.parametrize("g,h", [(1, 2), (2, 1), (0.4, 0.4)])
def test_ensembles_dense(g, h):
    n = 4
    _, number, levels, u = dense_modes(n, g, h)
    magnetization = np.diag(u.T @ number @ u) / n
    beta, energy = np.array([0, 1, 5]), np.array([-2, -0.5, 0, 1])
    gibbs = np.exp(-np.outer(beta, levels))
    weights = np.cos((energy[:, None] - levels) / n) ** (n**2)
    with jax.enable_x64():
        canonical = canonical_magnetization(n, g, h, beta)
        filtered, log_trace = filtered_magnetization(n, g, h, energy, 1)
    assert_close(canonical, gibbs @ magnetization / gibbs.sum(axis=1), atol=1e-13)
    assert_close(filtered, weights @ magnetization / weights.sum(axis=1), atol=1e-13)
    assert_close(log_trace, np.log(weights.mean(axis=1)), atol=1e-12)


def all_sums(values):
    """The sums of plus or minus half of every value, for all choices of the signs."""
    return reduce(lambda sums, value: np.concatenate([sums - value / 2, sums + value / 2]), values, np.zeros(1))


@pytest.mark.parametrize("g,h", [(1, 2), (2, 1)])
@pytest.mark.parametrize("delta,power", [(1, 400), (4, 26)])
def test_filtered_magnetization_of_all_levels(g, h, delta, power):
    """All 2^20 eigenstates. Energies below the ground state, and one beyond half a period of the filter."""
    n, energy = 20, np.array([-30, -28.25, -20.5, 0, 40])
    normal = h + g * np.cos(2 * np.pi * np.arange(n) / n)
    gap = np.hypot(normal, g * np.sin(2 * np.pi * np.arange(n) / n))
    levels, magnetization = all_sums(gap), 0.5 + all_sums(normal / gap) / n
    weights = np.cos((levels - energy[:, None]) / n) ** power
    with jax.enable_x64():
        filtered, log_trace = filtered_magnetization(n, g, h, energy, delta)
    assert_close(filtered, weights @ magnetization / weights.sum(axis=1), atol=1e-13)
    assert_close(log_trace, np.log(weights.mean(axis=1)), atol=1e-12)


@pytest.mark.parametrize("delta,power", [(1, 10_000), (4, 626)])
def test_filtered_magnetization_of_equal_gaps(delta, power):
    """Free spins, for which the binomial coefficients count the levels of 100 sites. The trace falls to 1e-33."""
    n, h, energy = 100, 2, np.array([[-110, -99.5], [-40, 0]])
    k = np.arange(n + 1)
    weights = np.array([comb(n, i) / 2**n for i in k]) * np.cos((h * (k - n / 2) - energy[..., None]) / n) ** power
    with jax.enable_x64():
        filtered, log_trace = filtered_magnetization(n, 0, h, energy, delta)
    assert_close(filtered, weights @ k / n / weights.sum(axis=-1), atol=1e-13)
    assert_close(log_trace, np.log(weights.sum(axis=-1)), atol=1e-11)


def test_filtered_fock_fourier_basis():
    """All 64 Fock states versus real-space (13) with exact filter (7)."""
    n = 6
    a, _, levels, u = dense_modes(n, 1, 2)
    bits = np.array(list(np.ndindex(*(2,) * n)))
    with jax.enable_x64():
        chain = PeriodicLattice.chain(n)
        # Eq. (15) has the opposite sign to F_qr. Site origin only changes phases.
        b = np.einsum("qr,rij->qij", np.asarray(chain.F_qr).conj(), a)
        states = np.eye(2**n, dtype=complex)[:1]
        for mode in b:
            states = np.stack([states, states @ mode.conj()], axis=1).reshape(-1, 2**n)
        prob = abs(states @ u) ** 2
        times, _ = cosine_filter(n, 1)
        echo = paired_fock_return(bits, *momentum_modes(chain, 1, 2), chain.q_neg_idx, times)
        mean, weight, energy = filter_fock(bits, 1, 2, 1, detuning=0.37)
    assert_close(echo, prob @ np.exp(-1j * np.outer(levels, times)), atol=3e-13)
    mass = prob * np.cos((levels - (prob @ levels)[:, None] - 0.37) / n) ** (n * n)
    assert_close(mean, prob @ levels, atol=1e-13)
    assert_close(weight, mass.sum(axis=1), atol=1e-13)
    assert_close(energy, mass @ levels / mass.sum(axis=1) / n, atol=1e-13)


def test_filter_budget():
    with jax.enable_x64():
        for scale, terms in [(100, 3000), (10, 300), (4, 120)]:
            times, weights = cosine_filter(scale, 0.1)
            assert len(times) == terms + 1 and times[-1] == 60
            assert 0 < 1 - float(weights.sum()) < 3e-9
        with pytest.raises(ValueError):
            cosine_filter(1, 0)
