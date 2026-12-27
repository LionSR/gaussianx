"""Spin–Holstein chain of trapped ions: averages of a dressed state against its vector, and the model's matrices."""

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from gaussianx import fock
from gaussianx.gaussian import bosons
from gaussianx.models import ions
from gaussianx.transformations import LangFirsov
from gaussianx.vqs import BosonGaussian, FermionGaussian, NonGaussian


def _random_state(n_oscillators, N):
    """Squeezed moving oscillators and complex paired spins, dressed by random displacements."""
    keys = jax.random.split(jax.random.key(0), 3)
    spins = FermionGaussian.vacuum(N, dtype=complex).perturb(keys[0], 5.0)
    oscillators = BosonGaussian.vacuum(n_oscillators).perturb(keys[1], 0.2)
    U = LangFirsov(0.2 * jax.random.normal(keys[2], (n_oscillators, N)))
    return NonGaussian(ions.SpinPhononState(oscillators, spins), U)


def _gram(left, right):
    return np.array([[np.vdot(a, b) for b in right] for a in left])


def test_averages_of_a_dressed_paired_state():
    with jax.enable_x64():
        state = _random_state(2, 4)
        phonons, chain = fock.BosonFock(2, 10), fock.FermionFock(4)
        psi = np.asarray(fock.state_vector(state, fock.ProductSpace((phonons, chain)))).reshape(-1, chain.dim)
        # In the occupation basis the spin flips are the fermion operators without their signs.
        lower = [abs(np.asarray(c)) for c in chain.fermion_ops()[0]]
        flipped, occupied = [psi @ s.T for s in lower], [psi @ (s.T @ s) for s in lower]
        x, p = ([np.asarray(op) @ psi for op in ops] for ops in phonons.quadrature_ops())

        moments, rho, xn = state.density_moments(), _gram(flipped, flipped), _gram(x, occupied)
        assert_allclose(moments.rho, rho, atol=1e-6)
        assert_allclose(moments.xx, _gram(x, x), atol=1e-6)
        assert_allclose(moments.pp, _gram(p, p), atol=1e-6)
        assert_allclose(moments.xn, xn, atol=1e-6)
        assert_allclose(ions.correlator(moments), xn - _gram(x, [psi]) * np.diagonal(rho), atol=1e-6)
        pairs = np.array([[np.vdot(psi, f @ s.T) for s in lower] for f in flipped])
        assert_allclose(ions.pair_order(state), pairs, atol=1e-6)
        bonds = [flipped[i] @ lower[i + 1].T for i in range(3)]
        assert_allclose(ions.pair_correlations(state), _gram(bonds, bonds), atol=1e-6)

        # Annihilation operators of the normal modes of K. The displacement of the state has a momentum too.
        K = jnp.array([[2.0, -0.7], [-0.7, 1.3]])
        _, S_x, S_p = map(np.asarray, bosons.harmonic_modes(K, jnp.eye(2)))
        lowered = [sum(S_p[l, k] * x[l] + 1j * S_x[l, k] * p[l] for l in range(2)) / 2 for k in range(2)]
        displaced, fluctuating = ions.phonons(K, moments)
        assert_allclose(displaced, np.mean(_gram([psi], lowered).real ** 2), atol=1e-7)
        assert_allclose(displaced + fluctuating, np.trace(_gram(lowered, lowered)).real / 2, atol=1e-7)


def test_energy_with_relaxed_oscillators():
    N, F_bar = 4, 0.45
    with jax.enable_x64():
        state = _random_state(N, N)
        K = ions.stiffness(N, 0.3)
        hopping = jnp.asarray(np.random.default_rng(0).normal(size=(N, N)))
        hopping = hopping + hopping.T
        H = ions.spin_holstein(K, hopping, F_bar)
        m = state.density_moments()
        oscillators = jnp.sum(K * m.xx) / 4 + jnp.trace(m.pp) / 4
        assert_allclose(H.energy(state), jnp.sum(hopping * m.rho).real + oscillators - 2 * F_bar * jnp.trace(m.xn))

        relaxed = H.relax(state)
        assert_allclose(H.energy(relaxed), H.relaxed_energy(state))
        assert H.energy(relaxed) < H.energy(state) - 0.1
        assert_allclose(jax.grad(H.energy)(relaxed).reference.bosons.Delta_R[:N], 0, atol=1e-13)


def test_stiffness_of_several_traps():
    beta, omega_z = jnp.array([0.1, 0.3, 0.5]), jnp.array([1.0, 2.0, 3.0])
    assert_allclose(ions.stiffness(3, beta, omega_z), [ions.stiffness(3, *trap) for trap in zip(beta, omega_z)])


def test_exchange_of_a_stiff_chain():
    # Weakly coupled ions mediate the dipolar exchange -β F² / (m r³).
    beta = 1e-6
    with jax.enable_x64():
        J = ions.exchange(ions.stiffness(6, beta, coefficient=1.0), force=2.0, mass=3.0)
    assert_allclose(J[0, 1:], -beta * 4 / 3 / np.arange(1, 6) ** 3, rtol=1e-4)
