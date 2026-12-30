"""The U(1) and SU(2) gauge theories on a chain (`operator.schwinger`, `models.lgt`) against exact Fock space."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx import driver, fock, minimizers
from gaussianx.models import lgt
from gaussianx.operator import SU2Gauge1D, Schwinger1D
from gaussianx.transformations import TwoSpinParityDecoupling
from gaussianx.transformations.gauge_1d import electric_kernel, staggered_chain
from gaussianx.vqs import FermionGaussian, SlaterKet

# Two fermions on three sites, with the static charges at both ends.
N, CHARGES = 3, (0, 2)
EPS, MASS, G, PENALTY = 1.0, 0.7, 1.15, 0.3


@jax.jit
def _measure(H, state):
    static = None if H.n1 is None else H.static_correlations(state)
    return H.energy(state), H.color_flux_sq(state), static


def _su2(N, *, charges=None, sector=(1.0, -1.0), **options):
    """`SU2Gauge1D` with arrays for all numbers, so that sectors and positions share one compilation."""
    if charges is not None:
        options |= dict(zip(("n1", "n2", "s1", "s2"), (*charges, *sector)))
    return jax.tree.map(jnp.asarray, SU2Gauge1D(N, EPS, MASS, G, **options))


@functools.cache
def _states():
    """A random paired state and a random determinant of even number, with their kets."""
    M, space = 2 * N, fock.FermionFock(2 * N)
    rng = np.random.default_rng(3)
    A, B = rng.normal(size=(2, M, M)) + 1j * rng.normal(size=(2, M, M))
    h, pairing = A + A.conj().T, B - B.T
    paired = FermionGaussian.ground_state_bdg(jnp.asarray(np.block([[h, pairing], [pairing.conj().T, -h.T]])))
    _, vectors = np.linalg.eigh(np.asarray(fock.density_matrix(paired, space)))
    normal = SlaterKet.fermi_sea(jnp.asarray(h), 2)
    return (paired, vectors[:, -1]), (normal, np.asarray(fock.state_vector(normal, space)))


@functools.cache
def _charges_and_chain():
    """The color charges `Q[a, n]` of the fermions and their hopping and mass."""
    c, cd = (np.asarray(ops) for ops in fock.FermionFock(2 * N).fermion_ops())
    onsite = np.einsum("anij,bnjk->abnik", cd.reshape(2, N, *cd[0].shape), c.reshape(2, N, *c[0].shape))
    sigma = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    chain = np.kron(np.eye(2), staggered_chain(N, EPS, MASS))
    return 0.5 * np.einsum("cab,abnij->cnij", sigma, onsite), np.einsum("mn,mij,njk->ik", chain, cd, c, optimize=True)


def _hamiltonian(Q, chain, kernel):
    K = np.asarray(electric_kernel(kernel, N)) + PENALTY
    return chain + 0.5 * G**2 * np.einsum("nm,anij,amjk->ik", K, Q, Q, optimize=True)


def _flux(Q):
    """Operators of the squared field, minus the product of the total charges on both sides of every link."""
    left = Q.cumsum(axis=1)[:, :-1]
    return -np.einsum("anij,anjk->nik", left, np.sum(Q, axis=1)[:, None] - left, optimize=True)


@pytest.mark.parametrize("kernel", ["obc", "neutral_sym"])
def test_su2_vacuum_energy_and_flux_match_fock_space(kernel):
    Q, chain = _charges_and_chain()
    exact = _hamiltonian(Q, chain, kernel)
    H = _su2(N, kernel=kernel, penalty=PENALTY)
    for state, psi in _states():
        energy, flux, _ = _measure(H, state)
        np.testing.assert_allclose(energy, np.vdot(psi, exact @ psi).real, atol=1e-11)
        np.testing.assert_allclose(flux, [np.vdot(psi, x @ psi).real for x in _flux(Q)], atol=1e-11)


def test_su2_static_charges_match_fock_space_in_all_sectors():
    """Energy, flux and correlations of the decoupled static charges, for a determinant and for a paired state."""
    spins, fermions = fock.SpinFock(2, spin=0.5), fock.FermionFock(2 * N)
    Q, chain = _charges_and_chain()
    Q, chain = np.kron(np.eye(4), Q), np.kron(np.eye(4), chain)
    q = np.array([[np.kron(x, np.eye(fermions.dim)) for x in component] for component in spins.spin_ops()])
    total = Q.copy()
    total[:, CHARGES] += q
    operators = [_hamiltonian(total, chain, "obc"), *_flux(total), *(q[:, 0] @ q[:, 1])]
    operators += [q[a, i] @ Q[a, n] for i in range(2) for a in range(3) for n in range(N)]
    space = fock.ProductSpace((spins, fermions))
    frame = [np.asarray(fock.apply_transformation(TwoSpinParityDecoupling(), x, space, dagger=True)) for x in operators]
    for s1 in (-1.0, 1.0):
        for s2 in (-1.0, 1.0):
            charges = np.kron(np.array([1.0, s1]) / np.sqrt(2.0), [1.0, 0.0] if s2 > 0 else [0.0, 1.0])
            H = _su2(N, charges=CHARGES, sector=(s1, s2), penalty=PENALTY)
            for state, psi in _states():
                ket = np.kron(charges, psi)
                exact = [np.vdot(ket, x @ ket).real for x in frame]
                energy, flux, static = _measure(H, state)
                found = [energy, *flux, *static.mutual, *static.first.ravel(), *static.second.ravel()]
                np.testing.assert_allclose(found, exact, atol=1e-11)


def test_su2_string_of_the_bare_vacuum():
    """The static charges form a singlet in one sector, which is not the same for N = 2 and 4, and else a triplet."""
    for N in (2, 4):
        s1, s2 = lgt.su2_singlet_sector(N)
        for sign, product in ((1, -0.75), (-1, 0.25)):
            H = _su2(N, charges=(0, N - 1), sector=(sign * s1, s2))
            _, flux, static = _measure(H, lgt.su2_bare_vacuum(N))
            np.testing.assert_allclose(static.mutual.sum(), product, atol=1e-12)
            if sign > 0:
                np.testing.assert_allclose(flux, 0.75, atol=1e-12)


@pytest.mark.parametrize("n1, n2, number", [(1, 2, 4), (1, 3, 6), (0, 2, 2)])
def test_su2_screened_charges(n1, n2, number):
    """Each static charge forms a singlet with a fermion, and the energy is differentiable where parities vanish."""
    N, sector = 4, lgt.su2_singlet_sector(number)
    H = _su2(N, charges=(n1, n2), sector=sector)
    state = lgt.su2_screened_charges(H, number)
    assert state.n_occ == number
    _, _, static = _measure(H, state)
    np.testing.assert_allclose(static.mutual, 0.0, atol=1e-12)
    np.testing.assert_allclose(static.first, -0.25 * np.eye(N)[[n1] * 3], atol=1e-12)
    np.testing.assert_allclose(static.second, -0.25 * np.eye(N)[[n2] * 3], atol=1e-12)
    step = 1e-5 * np.random.default_rng(4).normal(size=state.orbitals.shape)
    up, down = (_measure(H, SlaterKet(state.orbitals + sign * step))[0] for sign in (1, -1))
    slope = jax.grad(lambda state: H.energy(state))(state)
    np.testing.assert_allclose(jnp.sum(slope.orbitals * step), 0.5 * (up - down), atol=1e-10)


def test_static_charges_need_two_sites_and_an_even_number():
    H = _su2(4, charges=(0, 3))
    with pytest.raises(ValueError, match="even number"):
        H.energy(SlaterKet(jnp.eye(8)[:, :3]))
    with pytest.raises(ValueError, match="to be even"):
        lgt.su2_screened_charges(H, 3)
    with pytest.raises(ValueError, match="no color singlet"):
        lgt.su2_singlet_sector(3)
    for charges in ((-1, 2), (1, 4), (2, 2)):
        with pytest.raises(ValueError, match="two different sites"):
            _su2(4, charges=charges)


def test_u1_string():
    """The string is the normalized vector phi_1^dagger phi_4 |psi>, and its energy is conserved in time."""
    N, n1, n2 = 6, 1, 4
    space = fock.FermionFock(N)
    c, cd = (np.asarray(ops) for ops in space.fermion_ops())
    A = np.random.default_rng(19).normal(size=(2, N, N))
    state = SlaterKet.fermi_sea(jnp.asarray(A[0] + A[0].T + 1j * (A[1] - A[1].T)), N // 2)
    psi = cd[n1] @ c[n2] @ np.asarray(fock.state_vector(state, space))
    string = lgt.u1_string(state, n1, n2)
    overlap = np.vdot(psi, np.asarray(fock.state_vector(string, space))) / np.linalg.norm(psi)
    np.testing.assert_allclose(abs(overlap), 1.0, atol=1e-13)
    with pytest.raises(ValueError, match="is empty"):
        lgt.u1_string(string, n1, n2)
    with pytest.raises(ValueError, match="already full"):
        lgt.u1_string(string, n1, 0)

    H = Schwinger1D(N, jnp.asarray(1.0), jnp.asarray(0.5), jnp.asarray(1.0))
    vacuum = minimizers.minimize(H, lgt.u1_bare_vacuum(N), tol=1e-10).checked().value
    _, energies = driver.RealTime(H, lgt.u1_string(vacuum, n1, n2), dt=0.02).trajectory(
        50, lambda state, H, _: H.energy(state), stride=10
    )
    np.testing.assert_allclose(energies, energies[0], atol=1e-10)


def test_u1_screened_charges_cancel_the_field():
    """Two pairs of a hole at one charge and a fermion at the other leave no field between them."""
    N, n1, n2, pairs = 14, 3, 10, 2
    charges = jnp.zeros(N).at[jnp.array([n1, n2])].set(jnp.array([1.0, -1.0]) * pairs)
    H = Schwinger1D(N, jnp.asarray(1.0), jnp.asarray(0.5), jnp.asarray(1.0), q_ext=charges)
    flux = H.electric_flux(lgt.u1_screened_charges(N, n1, n2, pairs))
    np.testing.assert_allclose(flux, [0, 0, -1, 1, 0, 0, 0, 0, 0, 1, -1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(H.electric_flux(lgt.u1_bare_vacuum(N))[n1:n2], pairs, atol=1e-12)
