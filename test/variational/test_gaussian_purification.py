"""Purifications of Gaussian states: canonical form, entanglement and complexity (`arXiv:2009.11884`)."""

import math
from types import SimpleNamespace

import jax
import jax.numpy as jnp
from jax.scipy.linalg import block_diag, expm
from jax.test_util import check_grads
import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.linalg import logm

from gaussianx import fock, vqs
from gaussianx.gaussian import bosons, fermions, metaplectic
from gaussianx.geometry.manifolds import SymplecticGroupManifold, UnitaryGroupManifold
from gaussianx.lattice import circulant_matrix
from gaussianx.observable import purification as pur


def klein_gordon(sites, *, n=100, mass=0.1, spacing=1.0):
    """Vacuum of the Klein-Gordon field on the given sites of a ring."""
    omega = np.sqrt(mass**2 + (2 / spacing * np.sin(np.pi * np.arange(n) / n)) ** 2)
    x, p = (circulant_matrix(np.fft.ifft(w).real) for w in (1 / omega, omega))
    return metaplectic.restrict_covariance(block_diag(x, p), sites)


def ising(sites, *, n=100, J=1.0, h=1.0, parity=1):
    """Lowest state of the given fermion parity of the transverse-field Ising ring, on the given sites."""
    shift = jnp.eye(n, k=-1).at[0, -1].set(-parity)
    ground = fermions.bipartite_ground_state(h * jnp.eye(n) - J * shift, parity=parity)
    return metaplectic.restrict_covariance(ground, sites)


def mixed_state(rng, kind, n):
    """Covariance of a random mixed state of `n` modes that correlates x with p, or a_1 with a_2."""
    A = rng.normal(size=(2 * n, 2 * n))
    if kind == "boson":
        return jnp.asarray(A @ A.T + 1.5 * np.eye(2 * n))
    values, vectors = np.linalg.eigh(1j * (A - A.T))
    return jnp.asarray((-1j * (vectors * np.tanh(values)) @ vectors.conj().T).real)


API = {
    "boson": SimpleNamespace(
        group=SymplecticGroupManifold(),
        entropy=bosons.entropy,
        purification=pur.boson_canonical_purification,
        entanglement=pur.gaussian_eop_boson,
        complexity=pur.gaussian_cop_boson,
        bounds=pur.eop_analytical_bounds_boson,
    ),
    "fermion": SimpleNamespace(
        group=UnitaryGroupManifold(),
        entropy=lambda Gamma: fermions.entropy(fermions.nambu_covariance(Gamma)),
        purification=pur.fermion_canonical_purification,
        entanglement=pur.gaussian_eop_fermion,
        complexity=pur.gaussian_cop_fermion,
        bounds=pur.eop_analytical_bounds_fermion,
    ),
}


@pytest.mark.parametrize("parity", [1, -1])
@pytest.mark.parametrize("smallest", [0.4, 0.0])
def test_ground_state_of_given_parity(parity, smallest):
    """Three modes with and without a zero mode, compared with exact diagonalization at fixed parity."""
    u, s, vh = np.linalg.svd(np.random.default_rng(3).normal(size=(3, 3)))
    M = (u * [*s[:2], smallest]) @ vh
    space = fock.FermionFock(3)
    a_1, a_2 = (np.array(ops) for ops in space.majorana_ops())
    H = 1j * np.einsum("ij,iab,jbc->ac", M, a_1, a_2)
    sector = np.flatnonzero((-1) ** np.asarray(space.occupations).sum(1) == parity)
    psi = np.zeros(space.dim, complex)
    psi[sector] = np.linalg.eigh(H[np.ix_(sector, sector)])[1][:, 0]
    cross = 1j * np.einsum("a,iab,jbc,c->ij", psi.conj(), a_1, a_2, psi)
    Gamma = fermions.bipartite_ground_state(jnp.asarray(M), parity=parity)
    assert_allclose(Gamma, np.block([[np.zeros((3, 3)), cross], [-cross.T, np.zeros((3, 3))]]), atol=1e-13)


def test_fermion_canonical_purification():
    """A pure state that restricts to the given one, and whose amplitudes in Fock space are those of the root."""
    Gamma = mixed_state(np.random.default_rng(2009), "fermion", 3)
    pure = pur.fermion_canonical_purification(Gamma, 4)
    assert_allclose(pure @ pure, -np.eye(14), atol=1e-13)
    assert_allclose(metaplectic.restrict_covariance(pure, range(3)), Gamma, atol=1e-13)
    rho = fock.density_matrix(vqs.FermionGaussian(fermions.nambu_covariance(Gamma)), fock.FermionFock(3))
    start = pur.exact_eop_fermion(rho, 1, 2, 2, 2, n_restarts=1, max_steps=0).objective
    assert_allclose(pur.eop_analytical_bounds_fermion(Gamma, 1, 2)["reflected"], start, rtol=1e-12)


def test_boson_canonical_purification():
    """A pure state that restricts to the given one, and whose amplitudes in Fock space are those of the root."""
    A = np.random.default_rng(6).normal(size=(4, 4))
    Omega = 3 * np.eye(4) + 0.4 * (A + A.T)
    Gamma = bosons.thermal_covariance(jnp.asarray(Omega))
    pure = pur.boson_canonical_purification(Gamma, 3)
    assert bosons.purity_defect(pure) < 1e-13
    assert_allclose(metaplectic.restrict_covariance(pure, range(2)), Gamma, atol=1e-13)
    levels = 16
    x, p = fock.BosonFock(2, levels, total_cutoff=False).quadrature_ops()
    R = np.array([*x, *p])
    root = expm(-np.einsum("ij,iab,jbc->ac", Omega, R, R, optimize=True) / 8)
    amplitudes = (root / np.linalg.norm(root)).reshape((levels,) * 4).transpose(0, 2, 1, 3).reshape(levels**2, -1)
    exact = fock.vn_entropy(amplitudes @ amplitudes.conj().T)
    assert_allclose(pur.eop_analytical_bounds_boson(Gamma, 1, 1)["reflected"], exact, rtol=1e-6)


@pytest.mark.parametrize("kind", ["boson", "fermion"])
def test_local_transformations_change_no_bound_and_no_minimum(kind):
    api, rng = API[kind], np.random.default_rng(99)
    Gamma, local = mixed_state(rng, kind, 3), jnp.eye(6)
    for modes in (jnp.array([0, 3]), jnp.array([1, 2, 4, 5])):
        generator = api.group.project_algebra(jnp.asarray(0.5 * rng.normal(size=(len(modes), len(modes)))))
        local = local.at[jnp.ix_(modes, modes)].set(expm(generator))
    results = []
    for state in (Gamma, local @ Gamma @ local.T):
        minimum = api.entanglement(state, 1, 2, n_restarts=2).checked().objective
        bounds = api.bounds(state, 1, 2)
        assert max(bounds["mutual_info_half"], bounds["hashing"]) < minimum
        assert minimum < min(bounds["reflected"], bounds["marginal"])
        results.append([minimum, *bounds.values()])
    assert_allclose(*results, rtol=1e-10)


@pytest.mark.parametrize("kind", ["boson", "fermion"])
def test_bounds_of_pure_and_of_uncorrelated_states(kind):
    """One mode in each part, in a pure state and without correlations."""
    api = API[kind]
    one, other = (mixed_state(np.random.default_rng(seed), kind, 1) for seed in (4, 5))
    S, S_other = api.entropy(one), api.entropy(other)
    pure = api.purification(one)
    product = jnp.zeros((4, 4)).at[::2, ::2].set(one).at[1::2, 1::2].set(other)
    for state, expected in ((pure, (S, S, 2 * S, S)), (product, (0, 0, 0, min(S, S_other)))):
        bounds = api.bounds(state, 1, 1)
        found = [bounds[name] for name in ("mutual_info_half", "hashing", "reflected", "marginal")]
        assert_allclose(found, expected, atol=1e-12)


@pytest.mark.parametrize("kind", ["boson", "fermion"])
def test_more_ancillas_than_modes(kind):
    """The first start has the copy of A in A' and the copy of B in B', and the minima do not change."""
    api, Gamma = API[kind], mixed_state(np.random.default_rng(8), kind, 2)
    start = api.entanglement(Gamma, 1, 1, 2, 2, n_restarts=1, max_steps=0).objective
    assert_allclose(start, api.bounds(Gamma, 1, 1)["reflected"], rtol=1e-12)
    minimum = api.entanglement(Gamma, 1, 1, n_restarts=2).objective
    assert_allclose(api.entanglement(Gamma, 1, 1, 2, 2, n_restarts=2).objective, minimum, rtol=1e-10)
    minimum = api.complexity(Gamma, n_restarts=2).objective
    assert_allclose(api.complexity(Gamma, 3, n_restarts=2).objective, minimum, rtol=1e-10)


def test_published_entanglement_of_purification():
    """Values of Table VI for two sites of the critical Ising ring and for one and two sites of the scalar field."""
    pair = ising((0, 11))
    gaussian = pur.gaussian_eop_fermion(pair, 1, 1, n_restarts=2).objective
    assert_allclose(gaussian, 0.00288040, atol=1e-8)
    # No purification of the two sites lies lower than the best Gaussian one.
    rho = fock.density_matrix(vqs.FermionGaussian(fermions.nambu_covariance(pair)), fock.FermionFock(2))
    assert_allclose(pur.exact_eop_fermion(rho, 1, 1, n_restarts=2).objective, gaussian, rtol=1e-10)
    field = klein_gordon((0, 11, 12))
    best, swapped = (pur.gaussian_eop_boson(field, 1, 2, *split, n_restarts=2).objective for split in ((1, 2), (2, 1)))
    assert_allclose([best, swapped], [0.02073452, 0.11482986], atol=5e-7)


def test_published_complexity_of_purification():
    """Values printed in the notebook of the paper, whose fermionic complexity lacks a factor sqrt(2)."""
    sites = (0, 6, 7, 8)
    assert_allclose(pur.gaussian_cop_boson(klein_gordon(sites), n_restarts=2).objective, 0.9804720651, atol=1e-10)
    chain = pur.gaussian_cop_fermion(ising(sites, J=2.5, h=2.0), n_restarts=2)
    assert_allclose(chain.objective / math.sqrt(2), 1.0433954041, atol=2e-6)
    # One mode of occupation n: the closest purification is cos(phi)|00> + sin(phi)|11>.
    mode = pur.gaussian_cop_fermion((2 * 0.6 - 1) * bosons.symplectic_matrix(1), n_restarts=2)
    assert_allclose(mode.objective, math.sqrt(2) * math.asin(math.sqrt(0.6)), atol=1e-10)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_complexity_of_occupied_modes(n):
    """Rotations by pi fill the modes in pairs, and the last one of an odd number is filled with an ancilla."""
    for filling in (1.0, 1 - 1e-9):
        state = (2 * filling - 1) * bosons.symplectic_matrix(n)
        found = pur.gaussian_cop_fermion(state, n_restarts=4, tol=1e-8).checked()
        last = 2 * math.asin(math.sqrt(filling)) ** 2 if n % 2 else 0
        assert_allclose(found.objective**2, n // 2 * math.pi**2 / 2 + last, rtol=1e-8)


@pytest.mark.parametrize("scale", [0.0, 1e-5, 0.4])
def test_complexity_and_its_derivative(scale):
    """The matrix logarithm of Eq. (180), and slopes at equal, close and distant states."""
    rng = np.random.default_rng(42)
    for group, vacuum, squared, factor in (
        (SymplecticGroupManifold(), jnp.eye(6), pur.boson_gaussian_complexity_sq, 1 / 8),
        (UnitaryGroupManifold(), -bosons.symplectic_matrix(3), pur.fermion_gaussian_complexity_sq, -1 / 8),
    ):
        rotation, target = (expm(group.project_algebra(jnp.asarray(s * rng.normal(size=(6, 6))))) for s in (0.3, scale))
        reference = rotation @ vacuum @ rotation.T
        state = target @ reference @ target.T
        log_ratio = logm(np.asarray(state @ jnp.linalg.inv(reference)))
        assert_allclose(squared(state, reference), factor * np.trace(log_ratio @ log_ratio).real, rtol=1e-8, atol=1e-25)

        def along(angles):
            rotation = target @ expm(group.project_algebra(angles))
            return squared(rotation @ reference @ rotation.T, reference)

        check_grads(along, (jnp.zeros((6, 6)),), order=1, modes=["rev"], atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("nu", [(1.3, 2.0), (1.7, 1.7)])
def test_derivatives_at_equal_symplectic_eigenvalues(nu):
    """Entropy and canonical purification of two bosonic modes, and the slope zero of the entropy at a pure state."""
    S = expm(SymplecticGroupManifold.project_algebra(jnp.asarray(np.random.default_rng(7).normal(size=(4, 4)))))
    half = (S * jnp.array([*nu, *nu])) @ S.T / 2
    for function in (pur.boson_gaussian_entropy, pur.boson_canonical_purification):
        check_grads(lambda G: function(G + G.T), (half,), order=1, modes=["rev"], atol=1e-6, rtol=1e-6, eps=1e-5)
    assert_allclose(jax.grad(pur.boson_gaussian_entropy)(S @ S.T), 0, atol=1e-12)
