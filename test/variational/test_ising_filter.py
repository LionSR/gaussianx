"""Independent full-space check of Appendix B, including the periodic bond."""

from functools import reduce

import jax
import numpy as np
import pytest

from gaussianx.models.ising_filter import (
    canonical_magnetization,
    filtered_magnetization,
)


def dense_modes(n, g, h):
    z, lower = np.diag([1, -1]), np.array([[0, 1], [0, 0]])
    a = [
        reduce(np.kron, [z] * i + [lower] + [np.eye(2)] * (n - i - 1)) for i in range(n)
    ]
    number = sum(c.T @ c for c in a)
    bonds = sum((b + b.T) @ (c - c.T) for b, c in zip(a, a[1:] + a[:1], strict=True))
    levels, u = np.linalg.eigh(g / 2 * bonds + h * (number - n / 2 * np.eye(2**n)))
    return a, number, levels, u


@pytest.mark.parametrize("g,h", [(1, 2), (2, 1), (0.4, 0.4)])
def test_ensemble_dense(g, h):
    n = 4
    _, number, levels, u = dense_modes(n, g, h)
    occ = np.diag(u.T @ number @ u) / n
    beta = np.array([0, 1, 5])
    energy = np.array([-2, -0.5, 0, 1])
    gibbs = np.exp(-np.outer(beta, levels))
    # delta=1: all Fourier terms retained for N=4.
    filt = np.cos((energy[:, None] - levels) / n) ** (n**2)
    with jax.enable_x64():
        canonical = canonical_magnetization(n, g, h, beta)
        filtered, mass = filtered_magnetization(n, g, h, energy, 1)
    np.testing.assert_allclose(
        canonical, gibbs @ occ / gibbs.sum(axis=1), atol=1e-13, rtol=0
    )
    np.testing.assert_allclose(
        filtered, filt @ occ / filt.sum(axis=1), atol=1e-13, rtol=0
    )
    np.testing.assert_allclose(mass, filt.mean(axis=1), atol=1e-13, rtol=0)


def test_unresolved_trace():
    with jax.enable_x64():
        m, mass = filtered_magnetization(4, 0, 0, np.array([2 * np.pi]), 1)
    assert abs(float(mass[0])) < 1e-14
    assert np.isnan(m[0])


def test_filtered_fock_fourier_basis():
    """All 64 Fock states versus real-space (13) with exact filter (7)."""
    from gaussianx.gaussian.fermions import paired_fock_return
    from gaussianx.lattice import PeriodicLattice
    from gaussianx.models.ising_filter import filter_fock, momentum_modes
    from gaussianx.observable.spectra import cosine_filter

    n = 6
    a, _, levels, u = dense_modes(n, 1, 2)
    bits = np.array(list(np.ndindex(*(2,) * n)))
    with jax.enable_x64():
        c = PeriodicLattice.chain(n)
        # Eq. (15) has the opposite sign to F_qr. Site origin only changes phases.
        b = np.einsum("qr,rij->qij", np.asarray(c.F_qr).conj(), a)
        states = np.eye(2**n, dtype=complex)[:1]
        for mode in b:
            states = np.stack([states, states @ mode.conj()], axis=1).reshape(-1, 2**n)
        prob = abs(states @ u) ** 2
        args = (bits, *momentum_modes(c, 1, 2), c.q_neg_idx)
        t, w = cosine_filter(n, 1)
        echo = paired_fock_return(*args, t)
        mean, d, e = filter_fock(*args, t, w, detuning=0.37)
    np.testing.assert_allclose(
        echo, prob @ np.exp(-1j * np.outer(levels, t)), atol=3e-13, rtol=0
    )
    target = prob @ levels + 0.37
    mass = prob * np.cos((levels - target[:, None]) / n) ** (n * n)
    np.testing.assert_allclose(mean, prob @ levels, atol=1e-13, rtol=0)
    np.testing.assert_allclose(d, mass.sum(axis=1), atol=1e-13, rtol=0)
    np.testing.assert_allclose(
        e, mass @ levels / mass.sum(axis=1) / n, atol=1e-13, rtol=0
    )


def test_filter_budget():
    from gaussianx.observable.spectra import cosine_filter

    with jax.enable_x64():
        for s, r in [(100, 3000), (10, 300), (4, 120)]:
            t, w = cosine_filter(s, 0.1)
            assert len(t) == r + 1 and t[-1] == 60
            assert 0 < 1 - float(w.sum()) < 3e-9
        with pytest.raises(ValueError):
            cosine_filter(1, 0)
