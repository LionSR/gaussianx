"""`gaussianx.models.cavity_kondo` against exact Fock spaces, dense couplings, direct integrals and the scaling with the ring length."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx import fock
from gaussianx.gaussian.fermions import nambu_hamiltonian
from gaussianx.models import cavity_kondo as ck
from gaussianx.models.kondo_parity import ParityKondoHamiltonian
from gaussianx.vqs import FermionGaussian, SlaterKet


def _definitions(n_cutoff, n_electrons, j, eta, L, include_momentum_exchange):
    """Momenta, energies, couplings J_kk' and attraction of the paper, with m = omega_c = hbar = 1."""
    k = 2.0 * np.pi / L * np.arange(-n_cutoff, n_cutoff + 1)
    k_F = np.pi * n_electrons / (2.0 * L)
    J = j * np.pi * k_F / L * np.ones((k.size, k.size))
    if include_momentum_exchange:
        xi_g = eta / np.sqrt(n_electrons) / (1.0 + 2.0 * eta**2) ** 0.75
        J = J * (1.0 - 0.5 * xi_g**2 * (k[:, None] - k) ** 2)
    return k, 0.5 * k**2, J, eta**2 / (n_electrons * (1.0 + 2.0 * eta**2))


@pytest.mark.parametrize(("eta", "include_momentum_exchange"), [(0.0, False), (1.3, True)])
def test_exchange_matches_dense_couplings_between_all_momenta(eta, include_momentum_exchange):
    """`from_ring` is the `ParityKondoHamiltonian` with the matrix J_kk', on Slater states and on their covariances."""
    ring = dict(n_cutoff=5, n_electrons=10, j=0.8, eta=eta, L=12.0, include_momentum_exchange=include_momentum_exchange)
    H = ck.CavityKondoHamiltonian.from_ring(**ring, hz=0.17, sigma_x_imp=-1.0)
    k, energies, J, attraction = _definitions(**ring)
    dense = ParityKondoHamiltonian.create(
        jnp.diag(energies), Jx=J, Jy=J, Jz=J, contacts=jnp.eye(k.size), hz=0.17, sigma_x_imp=-1.0
    )

    @jax.jit
    def evaluate(ket):
        return [
            (
                H.energy(state) + attraction * H.total_momentum_squared(state),
                H.kondo.impurity_mz(state),
                H.momentum_spin_correlations(state),
            )
            for state in (ket, FermionGaussian(ket.Gamma_f))
        ], (dense.energy(ket), dense.impurity_mz(ket), dense.exchange_correlations(ket, dense.contacts)[1].sum(axis=0))

    # The bath parity vanishes in the singlet and not in a random Slater state.
    seed, sigma_x = ck.singlet_orbital_seed(5, 5)
    assert sigma_x == -1.0
    random, _ = np.linalg.qr(np.random.default_rng(123).normal(size=seed.orbitals.shape))
    for ket in (seed, SlaterKet(jnp.asarray(random))):
        paths, reference = evaluate(ket)
        for path in paths:
            for value, expected in zip(path, reference, strict=True):
                np.testing.assert_allclose(value, expected, rtol=1e-11, atol=1e-12)


@functools.cache
def _fock_operators():
    """Occupation of three momenta, exchange operator of every pair of them, and the decoupling."""
    space = fock.FermionFock(6)
    c, cd = ([np.asarray(x) for x in ops] for ops in space.fermion_ops())
    pauli = np.array([[[0, 1], [1, 0]], [[0, 1j], [-1j, 0]], [[-1, 0], [0, 1]]])  # in the order (down, up)
    impurity = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])

    def exchange(i, l):
        bath = [sum(x[s, t] * cd[3 * s + i] @ c[3 * t + l] for s in range(2) for t in range(2)) for x in pauli]
        return 0.25 * sum(np.kron(a, b) for a, b in zip(impurity, bath, strict=True))

    number = [np.kron(np.eye(2), cd[i] @ c[i] + cd[3 + i] @ c[3 + i]) for i in range(3)]
    n_up = sum(cd[3 + i] @ c[3 + i] for i in range(3))
    decoupling = np.eye(2 * space.dim) + 1j * np.kron(impurity[1], fock.expm_herm(n_up, 1j * np.pi))
    table = np.array([[exchange(i, l) for l in range(3)] for i in range(3)])
    return space, np.array(number), table, np.kron(impurity[2], np.eye(space.dim)), decoupling / np.sqrt(2.0)


def _fock_hamiltonian(ring, hz=0.0):
    """Dense Hamiltonian on 128 states, and the squared total momentum."""
    _, number, exchange, sigma_z, _ = _fock_operators()
    k, energies, J, attraction = _definitions(**ring)
    momentum = np.tensordot(k, number, axes=1)
    H = np.tensordot(energies, number, axes=1) + np.tensordot(J, exchange, axes=2) - 0.5 * hz * sigma_z
    return H - attraction * momentum @ momentum, momentum @ momentum


def test_energy_and_observables_vs_ed():
    """Both forms of the exchange match Fock space for thermal, paired and Slater states, also at <P> = 0."""
    space, _, exchange, sigma_z, decoupling = _fock_operators()
    rng = np.random.default_rng(2404)
    A, B = rng.normal(size=(2, 6, 6)) + 1j * rng.normal(size=(2, 6, 6))
    thermal = FermionGaussian.thermal(0.5 * nambu_hamiltonian(jnp.asarray(A + A.conj().T), jnp.asarray(B - B.T)))
    A, B = rng.normal(size=(2, 6, 6))
    paired = FermionGaussian.ground_state_bdg(nambu_hamiltonian(jnp.asarray(A + A.T), jnp.asarray(B - B.T)))
    singlet, _ = ck.singlet_orbital_seed(1, 1)

    @jax.jit
    def evaluate(H, state):
        return (
            H.energy(state),
            H.total_momentum_squared(state),
            H.kondo.impurity_mz(state),
            H.momentum_spin_correlations(state),
        )

    ring = dict(n_cutoff=1, n_electrons=6, j=0.85, eta=1.3, L=5.0)
    for include_momentum_exchange, sigma_x in ((False, 1.0), (True, -1.0)):
        ring["include_momentum_exchange"] = include_momentum_exchange
        H = ck.CavityKondoHamiltonian.from_ring(**ring, hz=0.23, sigma_x_imp=sigma_x)
        H_fock, momentum_squared = _fock_hamiltonian(ring, hz=0.23)
        impurity = np.array([[1.0, sigma_x], [sigma_x, 1.0]]) / 2.0
        for state in (thermal, paired, singlet, FermionGaussian(singlet.Gamma_f)):
            rho = decoupling @ np.kron(impurity, fock.density_matrix(state, space)) @ decoupling.conj().T
            expected = [np.sum(rho * op.T).real for op in (H_fock, momentum_squared, sigma_z)]
            expected.append(np.einsum("xy,ilyx->il", rho, exchange).real)
            for value, exact in zip(evaluate(H, state), expected, strict=True):
                np.testing.assert_allclose(value, exact, rtol=1e-12, atol=1e-12)


def test_ground_state_search_is_variational_and_leaves_the_triplet():
    """From the singlet and from the triplet seed, the energy ends just above that of the exact ground state."""
    ring = dict(n_cutoff=1, n_electrons=6, j=0.8, eta=1.5, L=5.0)
    H = ck.CavityKondoHamiltonian.from_ring(**ring)
    seed, _ = ck.singlet_orbital_seed(1, 1)
    # The opposite relative spin sign is a triplet, whose descent stops on a saddle point at +0.976.
    triplet = SlaterKet(seed.orbitals.at[3:, -1].multiply(-1.0))
    energies = [ck.solve_cavity_kondo_ground(H, state).checked().objective for state in (seed, triplet)]

    _, number, *_ = _fock_operators()
    three_electrons = np.flatnonzero(np.isclose(np.diagonal(number.sum(axis=0)).real, 3.0))
    H_fock, _ = _fock_hamiltonian(ring | {"include_momentum_exchange": False})
    exact = np.linalg.eigvalsh(H_fock[np.ix_(three_electrons, three_electrons)])[0]
    assert min(energies) >= exact - 1e-11
    assert max(energies) - exact < 0.05


def test_screening_cloud_is_the_integral_of_the_correlations():
    """The Fourier series equals the integral of <S_imp . s(x)> over |x| < xi, and the length is where it reaches 1 - f."""
    chi = np.random.default_rng(24).normal(size=(4, 4))
    chi = chi + chi.T
    n = np.arange(4)
    nodes, weights = np.polynomial.legendre.leggauss(30)
    r = np.array([0.03, 0.2, 0.5])
    x = np.multiply.outer(r, nodes)
    density = np.einsum("nm,rxnm->rx", chi, np.cos(2.0 * np.pi * x[..., None, None] * (n - n[:, None])))
    np.testing.assert_allclose(ck.cumulative_kondo_screening(chi, r), r * (density @ weights), atol=1e-12)

    seed, _ = ck.singlet_orbital_seed(3, 3)
    H = ck.CavityKondoHamiltonian.from_ring(3, 6, 0.8, L=6.0)
    singlet = H.momentum_spin_correlations(seed)
    length, trace = ck.extract_kondo_length_ratio(singlet, f=0.1)
    np.testing.assert_allclose(trace, -0.75, atol=1e-12)
    assert 0.0 < length < 0.5
    np.testing.assert_allclose(ck.cumulative_kondo_screening(singlet, length), -0.9 * 0.75, atol=1e-6)


@pytest.mark.slow
def test_cavity_enhancement_is_independent_of_the_ring_length():
    """T_K grows with eta as poor person's scaling says, and is exactly proportional to 1 / L^2."""
    n_electrons = 30  # the 31 electrons of the seed are this Fermi sea and the partner of the impurity
    seed, sigma_x = ck.singlet_orbital_seed(15, 15)

    def follow(L, etas):
        """Kondo temperature and <P_e^2> along a path in eta, and the singlet sum rule at every point."""
        state, found = seed, []
        for eta in etas:
            H = ck.CavityKondoHamiltonian.from_ring(15, n_electrons, 0.8, eta, L=L, sigma_x_imp=sigma_x)
            ground = ck.solve_cavity_kondo_ground(H, state, gtol=1e-12)
            state = ground.value
            assert abs(ground.aux["impurity_mz"]) < 1e-9
            np.testing.assert_allclose(jnp.trace(H.momentum_spin_correlations(state)), -0.75, atol=2e-3)
            T_K = ck.extract_kondo_temperature(H, state, gtol=1e-12).T_K
            found.append((T_K, float(ground.aux["momentum_squared"])))
        return np.array(found).T

    T_K, momentum_squared = follow(30.0, (0.0, 0.5, 1.0, 2.0))
    assert np.all(np.diff(T_K) > 0.0)
    assert ck.photon_electron_entanglement(momentum_squared[2], 1.0, n_electrons) > 0.0
    scaling = ck.poor_mans_kondo_temperature(1.0, 0.8, n_electrons)  # Eq. (29), in leading order of the coupling
    np.testing.assert_allclose(T_K[2] / T_K[0] - 1.0, scaling - 1.0, rtol=0.35)

    # Twice the length rescales every energy by the exact binary factor 1/4, so the two searches along the
    # same path agree to roundoff. Paths with other values of eta end with a relative difference of
    # about gtol * max(eps_k) / hz = 4e-8 from the finite difference in the field.
    T_K_2L, momentum_squared_2L = follow(60.0, (0.0, 0.5, 1.0))
    np.testing.assert_allclose(T_K_2L, T_K[:3] / 4.0, rtol=1e-10)
    photons, photons_2L = (
        ck.kondo_induced_photons(p2[2], 1.0, n_electrons) for p2 in (momentum_squared, momentum_squared_2L)
    )
    assert photons > 0.0
    np.testing.assert_allclose(photons_2L, photons / 4.0, rtol=1e-10)
