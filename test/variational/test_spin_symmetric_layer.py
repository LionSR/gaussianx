"""Orbital rotations of some sites controlled by the occupations of others, and exact observables before the layer."""

import copy
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import unitary_group

from gaussianx import fock, operator, vqs
from gaussianx.gaussian import canonical, fock_slater
from gaussianx.observable.fock_estimators import enumerate_fock_support
from gaussianx.operator import fock_hubbard
from gaussianx.operator.fock_hubbard.sampling import unwrap_fock_state
from gaussianx.transformations import SpinSymmetricControlLayer


# ---------------------------------------------------------------------------
# States and Hamiltonians on four sites
# ---------------------------------------------------------------------------


@jax.jit
def _density_matrix(state):
    """Elements <s|U rho_0 U^dagger|t> between all configurations of the sector."""
    reference, U, *sector = unwrap_fock_state(state)
    rho = U.collapsed_density_element(reference, *enumerate_fock_support(*sector, include_labels=True)[:4])
    return rho.reshape(math.isqrt(rho.size), -1)


def _random_layer(rng, control, target, mode, *, n_sites=4):
    """A complex controlled rotation with control-dependent and constant generators and phases."""
    nc, nt = len(control), len(target)
    B_k, B_0 = (
        jnp.asarray(scale * (rng.normal(size=shape) + 1j * rng.normal(size=shape)))
        for scale, shape in ((0.6, (nc, nt, nt)), (0.4, (nt, nt)))
    )
    return SpinSymmetricControlLayer(
        B_k=B_k,
        B_0=B_0,
        chi_1=jnp.asarray(rng.normal(scale=0.5, size=nc)),
        chi_0=jnp.asarray(0.23),
        control_sites=control,
        target_sites=target,
        n_sites=n_sites,
        control_mode=mode,
    )


def _peierls_hubbard(phi):
    """Four-site ring with complex nearest and next-nearest hops, so that every Jordan-Wigner sign matters."""
    nearest, diagonal = -jnp.exp(1j * phi), -0.35 * jnp.exp(-0.5j * phi)
    h = jnp.diag(jnp.array([0.25, -0.35, 0.45, -0.15], dtype=jnp.complex128))
    ring = [(i, (i + 1) % 4, nearest) for i in range(4)]
    for i, j, t in (*ring, (0, 2, diagonal), (3, 1, diagonal)):
        h = h.at[i, j].add(t).at[j, i].add(jnp.conj(t))
    return operator.Hubbard(h, jnp.array([2.4, 3.1, 1.7, 2.8]))


def _references(n_dn, n_up):
    """A pure and a thermal state with independent complex orbitals for both spins."""
    rng = np.random.default_rng(1904)
    V_dn, V_up = (jnp.asarray(unitary_group.rvs(4, random_state=rng)) for _ in range(2))
    thermal = vqs.CanonicalSpinSlater(
        V_dn=V_dn,
        V_up=V_up,
        x_dn=jnp.array([-1.1, -0.2, 0.5, 1.4]),
        x_up=jnp.array([-0.7, 0.1, 0.6, 1.6]),
        n_dn=n_dn,
        n_up=n_up,
    )
    return {"pure": vqs.SpinSlater(down=V_dn[:, :n_dn], up=V_up[:, :n_up]), "thermal": thermal}


def _terms(H, control, target):
    """The terms of H that `prelayer_hubbard_expectation` reports separately."""
    h, U = np.asarray(H.hopping), np.asarray(H.U)
    site = np.arange(len(h))
    c, t = np.isin(site, control), np.isin(site, target)
    diagonal = np.eye(len(h), dtype=bool)
    masks = {
        "total": (np.ones_like(diagonal), np.ones_like(c)),
        "onsite_control": (diagonal & c, 0),
        "target_hops_and_onsite": (np.outer(~c, ~c), 0),
        "control_control_hops": (np.outer(c, c) & ~diagonal, 0),
        "control_target_hops": (np.outer(c, ~c) | np.outer(~c, c), 0),
        "doublons_control": (0 * diagonal, ~t),
        "doublons_target": (0 * diagonal, t),
    }
    return {name: operator.Hubbard(h * hops, U * sites) for name, (hops, sites) in masks.items()}


# ---------------------------------------------------------------------------
# The four-site singlet, unitarity, spin symmetry, and sampling
# ---------------------------------------------------------------------------


def test_singlet_witness_has_positive_same_spin_covariance():
    """The controlled rotation of two bonding dimers gives Cov(n_0, n_2) = -sin(4 theta)/8 for equal spins.

    A Slater determinant allows only negative values. The state stays a singlet, and its 1-RDM is not idempotent.
    """
    dimers = jnp.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]) / math.sqrt(2.0)
    reference = vqs.SpinSlater(down=dimers, up=dimers)

    @jax.jit
    def covariances(theta):
        state = vqs.NonGaussian(reference, SpinSymmetricControlLayer.singlet_witness(theta=theta))
        return fock_hubbard.prelayer_density_correlations(state)

    for theta in (-math.pi / 8.0, 0.27):
        same_dn, same_up, opposite = covariances(theta)
        assert_allclose(same_dn[0, 2], -0.125 * math.sin(4.0 * theta), atol=1e-13)
        assert_allclose(same_dn, same_up, atol=1e-14)
        for cov in (same_dn, opposite):
            assert_allclose(jnp.sum(cov, axis=-1), 0.0, atol=1e-13)
    slope = jax.jit(jax.grad(lambda theta: covariances(theta)[0][0, 2]))(0.27)
    assert_allclose(slope, -0.5 * math.cos(4.0 * 0.27), atol=1e-12)

    state = vqs.NonGaussian(reference, SpinSymmetricControlLayer.singlet_witness(theta=-math.pi / 8.0))
    spin_squared, (down, up) = jax.jit(
        lambda s: (fock_hubbard.total_spin_squared(s), fock_hubbard.prelayer_one_body_density(s))
    )(state)
    assert_allclose(spin_squared, 0.0, atol=1e-13)
    assert_allclose(down, up, atol=1e-13)
    assert_allclose(jnp.linalg.eigvalsh(down), [0.25, 0.25, 0.75, 0.75], atol=1e-13)


def test_layer_is_unitary_and_keeps_the_entropy():
    """The layer maps the complete set of Fock states to an orthonormal set, so the thermal entropy is unchanged."""
    U = _random_layer(np.random.default_rng(1), (2, 0), (3, 1), "charge")
    reference = _references(2, 2)["thermal"]
    pairs = enumerate_fock_support(4, 2, 2, include_labels=True)[:4]
    psi = jax.jit(U.amplitude)(reference, *pairs).reshape(36, 36)
    assert_allclose(psi.conj().T @ psi, jnp.eye(36), atol=1e-13)
    state = vqs.NonGaussian(reference, U)
    weights = jnp.linalg.eigvalsh(_density_matrix(state))
    assert_allclose(state.entropy(), -jnp.sum(weights * jnp.log(weights)), atol=1e-12)


def test_charge_control_preserves_total_spin_and_opposite_spin_control_does_not():
    """Charge control commutes with SU(2) rotations; opposite-spin control keeps only the exchange of both spins."""
    rng = np.random.default_rng(1901)
    orbitals = jnp.asarray(unitary_group.rvs(4, random_state=rng))
    singlet = vqs.SpinSlater(down=orbitals[:, :2], up=orbitals[:, :2])
    spin_squared = jax.jit(fock_hubbard.total_spin_squared)
    charge = _random_layer(rng, (0, 1), (2, 3), "charge")
    opposite = copy.replace(charge, control_mode="opposite_spin")
    thermal = _references(2, 2)["thermal"]
    assert_allclose(spin_squared(vqs.NonGaussian(thermal, charge)), spin_squared(thermal), atol=1e-12)

    state = vqs.NonGaussian(singlet, opposite)
    P_dn, P_up = jax.jit(fock_hubbard.prelayer_one_body_density)(state)
    assert_allclose(P_dn, P_up, atol=1e-13)
    assert spin_squared(state) > 1e-3


@pytest.mark.parametrize("kind, mode", [("pure", "opposite_spin"), ("thermal", "charge")])
def test_joint_sampler_follows_the_born_distribution(kind, mode):
    """Reported log-probabilities are exact, and configuration frequencies match the diagonal of the density matrix."""
    reference = _references(2, 2)[kind]
    U = _random_layer(np.random.default_rng(3), (0, 1), (2, 3), mode)
    n_samples = 20_000
    draws = jax.jit(lambda key: U.sample_joint(key, reference, n_samples=n_samples))(jax.random.key(1903))
    labels = (draws.s_dn_idx, draws.s_up_idx)
    log_label = 0.0
    if kind == "thermal":
        labels += (draws.a_dn_idx, draws.a_up_idx)
        for occupied, x in zip(labels[2:], (reference.x_dn, reference.x_up), strict=True):
            log_label += -(fock_slater.indices_to_bits(occupied, 4) @ x) - canonical.canonical_log_partition(x, 2)
    amplitude = jax.jit(U.amplitude)(reference, *labels)
    assert_allclose(draws.log_prob, log_label + 2.0 * jnp.log(jnp.abs(amplitude)), atol=1e-11)

    sites, drawn = (jnp.concatenate(x, axis=-1) for x in (enumerate_fock_support(4, 2, 2)[:2], labels[:2]))
    which = jnp.all(drawn[:, None] == sites, axis=-1)
    assert jnp.all(jnp.sum(which, axis=-1) == 1)
    probabilities = jnp.diag(_density_matrix(vqs.NonGaussian(reference, U))).real
    assert_allclose(jnp.mean(which, axis=0), probabilities, atol=0.015)


# ---------------------------------------------------------------------------
# Energies and observables against dense Fock space
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kind, control, target, mode, n_dn, n_up",
    [
        ("pure", (2, 0), (3, 1), "charge", 2, 1),  # interleaved and unsorted supports
        ("thermal", (2, 0), (3, 1), "opposite_spin", 2, 2),
        ("thermal", (1,), (0, 3), "charge", 1, 2),  # site 2 is a spectator
        ("pure", (0, 1), (2, 3), "charge", 0, 2),  # empty down sector
        ("thermal", (0, 1), (2, 3), "charge", 4, 2),  # full down sector
    ],
)
def test_observables_match_dense_fock(kind, control, target, mode, n_dn, n_up):
    """Each energy term, the 1-RDMs, the density covariances, and S^2 match dense Fock space."""
    H = _peierls_hubbard(0.58)
    U = _random_layer(np.random.default_rng(5), control, target, mode)
    state = vqs.NonGaussian(_references(n_dn, n_up)[kind], U)
    rho, space = _density_matrix(state), fock.FermionFock(8, n_particles=(n_dn, n_up))

    def mean(op):
        return jnp.trace(rho @ fock.to_dense(op, space))

    energies, densities, covariances, spin_squared = jax.jit(
        lambda H, state: (
            fock_hubbard.prelayer_hubbard_expectation(H, state, return_breakdown=True),
            fock_hubbard.prelayer_one_body_density(state),
            fock_hubbard.prelayer_density_correlations(state),
            fock_hubbard.total_spin_squared(state),
        )
    )(H, state)
    for name, term in _terms(H, control, target).items():
        assert_allclose(getattr(energies, name), mean(term), atol=1e-12, err_msg=name)
    # The total spin squared is the sum of S_i . S_j over all pairs of sites.
    assert_allclose(spin_squared, mean(operator.fermion_spin_exchange_word(2.0 * jnp.ones((4, 4)))), atol=1e-12)

    for density, e in zip(densities, np.split(np.eye(8), 2), strict=True):
        exact = [[mean(operator.fermion_quadratic_word(np.outer(e[i], e[j]))) for i in range(4)] for j in range(4)]
        assert_allclose(density, exact, atol=1e-12)
    exact = np.cov(space.occupations.T, aweights=jnp.diag(rho).real, ddof=0)
    for covariance, block in zip(covariances, (np.s_[:4, :4], np.s_[4:, 4:], np.s_[:4, 4:]), strict=True):
        assert_allclose(covariance, exact[block], atol=1e-12)


def test_observables_at_low_temperature():
    """With mode costs of order 10^4 a thermal state has the observables of its lowest determinant."""
    H, U = _peierls_hubbard(0.58), _random_layer(np.random.default_rng(8), (0, 1), (2, 3), "charge")
    pure, thermal = _references(2, 2).values()

    @jax.jit
    def observables(reference):
        state = vqs.NonGaussian(reference, U)
        return (
            fock_hubbard.prelayer_hubbard_expectation(H, state),
            *fock_hubbard.prelayer_one_body_density(state),
            *fock_hubbard.prelayer_density_correlations(state),
        )

    cold = copy.replace(thermal, x_dn=1e4 * thermal.x_dn, x_up=1e4 * thermal.x_up)
    for found, exact in zip(observables(cold), observables(pure), strict=True):
        assert_allclose(found, exact, atol=1e-12)


@pytest.mark.parametrize("kind", ["pure", "thermal"])
def test_hamiltonian_action_and_local_energy_match_dense_fock(kind):
    """The action on amplitudes equals the dense Hamiltonian times the state, for pure states and thermal labels."""
    H = _peierls_hubbard(0.58)
    U = _random_layer(np.random.default_rng(6), (2, 0), (3, 1), "charge")
    state = vqs.NonGaussian(_references(2, 1)[kind], U)
    support = enumerate_fock_support(4, 2, 1, include_labels=kind == "thermal")
    labels = [x for x in support[:4] if x is not None]
    psi, H_psi = (x.reshape(24, -1) for x in jax.jit(fock_hubbard.hamiltonian_action)(H, state, *labels))
    assert_allclose(H_psi, fock.to_dense(H, fock.FermionFock(8, n_particles=(2, 1))) @ psi, atol=1e-12)
    assert_allclose(jax.jit(fock_hubbard.local_energy)(H, state, *labels).reshape(24, -1) * psi, H_psi, atol=1e-12)


# ---------------------------------------------------------------------------
# Argument checks and the certificate
# ---------------------------------------------------------------------------


def test_invalid_supports_and_shapes_raise():
    valid = {"n_sites": 4, "control_sites": (0, 1), "target_sites": (2, 3)}
    for change, message in (
        ({"target_sites": (1, 2)}, "strictly disjoint"),
        ({"control_sites": (0, 0)}, "duplicate"),
        ({"target_sites": (2, 2)}, "duplicate"),
        ({"control_sites": (0, 4)}, "out of range"),
        ({"target_sites": (-1, 3)}, "out of range"),
        ({"control_mode": "invalid"}, "control_mode"),
    ):
        with pytest.raises(ValueError, match=message):
            SpinSymmetricControlLayer(**(valid | change))
    occupied = jnp.array([1, 0])
    for name, shape in (("B_k", (2, 3, 3)), ("B_0", (3, 3))):
        with pytest.raises(ValueError, match=f"{name} must have shape"):
            SpinSymmetricControlLayer(**valid, **{name: jnp.zeros(shape)}).rotation_matrix(occupied)
    with pytest.raises(ValueError, match="chi_1 must have shape"):
        SpinSymmetricControlLayer(**valid, chi_1=jnp.zeros(3)).phase_from_control(occupied, occupied)

    # Functions for the other layer name the right one, and the number of control sites is limited.
    W4 = jnp.eye(4, 2, dtype=jnp.float64)
    st4 = vqs.NonGaussian(vqs.SpinSlater(W4, W4), SpinSymmetricControlLayer.singlet_witness())
    H4 = operator.Hubbard(jnp.zeros((4, 4)), 1.0)
    with pytest.raises(TypeError, match="prelayer_hubbard_expectation"):
        fock_hubbard.down_marginal_energy(H4, st4, jnp.array([1, 1, 0, 0]))
    with pytest.raises(TypeError, match="prelayer_density_correlations"):
        fock_hubbard.exact_density_correlations_down(st4)
    with pytest.raises(ValueError, match="max_exact_control_sites"):
        fock_hubbard.prelayer_hubbard_expectation(H4, st4, max_exact_control_sites=1)


def test_prelayer_energy_compiles_with_an_edge_list():
    """A static edge list restricts the control-changing hops also inside a compiled function."""
    H = _peierls_hubbard(0.58)
    layer = _random_layer(np.random.default_rng(7), (2, 0), (3, 1), "charge")
    state = vqs.NonGaussian(_references(2, 2)["thermal"], layer)
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])

    def energy(H, state):
        return fock_hubbard.prelayer_hubbard_expectation(H, state, edges=edges)

    assert_allclose(jax.jit(energy)(H, state), energy(H, state), atol=1e-12)
