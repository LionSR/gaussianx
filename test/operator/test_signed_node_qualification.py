"""Energy gradients from Fock configurations, the Gram matrix of the tangent vectors, and supports with nodes."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import ortho_group, unitary_group

from gaussianx import fock, operator, vqs
from gaussianx.gaussian import canonical, fock_slater
from gaussianx.observable.fock_estimators import (
    FockSamples,
    enumerate_fock_support,
    fock_collapsed_kernel_force,
    fock_connected_ket_force,
    fock_covariance_force,
    fock_importance_force,
    fock_lift_gram,
    qualify_node_support,
)
from gaussianx.transformations import SpinControlledRotation


# ---------------------------------------------------------------------------
# A random state without nodes
# ---------------------------------------------------------------------------


_SITES = 3


def _random_rotation_family(kind):
    """`theta -> state` on a three-site ring: a random controlled rotation on a pure or a thermal reference."""
    rng = np.random.default_rng(1831)
    L = _SITES
    V_dn, V_up = (jnp.asarray(unitary_group.rvs(L, random_state=rng)) for _ in range(2))
    G = jnp.asarray(0.3 * (rng.normal(size=(2, L, L, L)) + 1j * rng.normal(size=(2, L, L, L))))
    phases, levels = jnp.array([0.4, -0.3, 0.5]), jnp.array([0.5, -0.2, -0.3])

    def state(theta):
        if kind == "pure":
            reference = vqs.SpinSlater(down=V_dn[:, :1], up=V_up[:, :1])
        else:
            x_dn, x_up = jnp.array([-0.7, 0.1, 0.6]), jnp.array([-0.5, 0.2, 0.3])
            x_dn, x_up = x_dn + theta[1] * levels, x_up - 0.6 * theta[1] * levels
            reference = vqs.CanonicalSpinSlater(V_dn=V_dn, V_up=V_up, x_dn=x_dn, x_up=x_up, n_dn=1, n_up=1)
        rotation = SpinControlledRotation(B_k=theta[0] * G[0] + 0.4 * G[1], chi_1=theta[1] * phases, chi_0=theta[2])
        return vqs.NonGaussian(reference, rotation)

    return state, jnp.array([0.6, -0.4, 0.5])


def _purified(state, support):
    """Amplitudes sqrt(p_a) <s|U|a> of a pure or purified thermal state."""
    reference = state.reference
    labels = (support.s_dn_idx, support.s_up_idx)
    if isinstance(reference, vqs.SpinSlater):
        return state.transformation.amplitude(reference, *labels)
    log_p = 0.0
    for a, x in ((support.a_dn_idx, reference.x_dn), (support.a_up_idx, reference.x_up)):
        log_p += -(fock_slater.indices_to_bits(a, _SITES) @ x) - canonical.canonical_log_partition(x, 1)
    return jnp.exp(0.5 * log_p) * state.transformation.amplitude(reference, *labels, support.a_dn_idx, support.a_up_idx)


def _ring():
    """Hubbard ring with a flux and different sites."""
    hops = -jnp.exp(0.37j) * jnp.roll(jnp.eye(_SITES), 1, axis=1)
    h = hops + hops.conj().T + jnp.diag(jnp.array([0.2, -0.35, 0.15]))
    return operator.Hubbard(h, jnp.array([2.4, 3.1, 1.9]))


@pytest.mark.parametrize("kind", ["pure", "thermal"])
def test_force_estimators_match_dense_fock(kind):
    """With exact weights each estimator returns the exact energy, gradient, and <H^2> of a complex Hubbard ring."""
    H = _ring()
    H_dense = fock.to_dense(H, fock.FermionFock(2 * _SITES, n_particles=(1, 1)))
    state, theta = _random_rotation_family(kind)
    physical = enumerate_fock_support(_SITES, 1, 1)
    joint = enumerate_fock_support(_SITES, 1, 1, include_labels=kind == "thermal")

    def by_state(theta):
        return _purified(state(theta), joint).reshape(len(physical.s_dn_idx), -1)

    @jax.jit
    def evaluate(theta):
        def energy(theta):
            psi = by_state(theta)
            return jnp.vdot(psi, H_dense @ psi).real

        psi = by_state(theta)
        probabilities = jnp.abs(psi) ** 2
        born = joint._replace(weights=probabilities.ravel())
        marginal = physical._replace(weights=jnp.sum(probabilities, axis=1))
        uniform = jnp.full(len(physical.s_dn_idx), -math.log(len(physical.s_dn_idx)))
        exact = jax.value_and_grad(energy)(theta), jnp.sum(jnp.abs(H_dense @ psi) ** 2)
        return exact, {
            "connected": fock_connected_ket_force(H, state, theta, joint, mode="exact_support"),
            "covariance": fock_covariance_force(H, state, theta, born),
            "importance": fock_importance_force(H, state, theta, physical, uniform),
            "collapsed": fock_collapsed_kernel_force(H, state, theta, marginal),
            "down marginal": fock_collapsed_kernel_force(H, state, theta, marginal, kernel="down_marginal"),
            "down support": fock_collapsed_kernel_force(
                H, state, theta, jnp.eye(_SITES, dtype=jnp.int32), kernel="down_marginal", mode="exact_support"
            ),
        }

    ((energy, gradient), second_moment), estimates = evaluate(theta)
    assert jnp.linalg.norm(gradient) > 0.01
    for name, estimate in estimates.items():
        assert_allclose(estimate.energy, energy, atol=1e-12, err_msg=name)
        assert_allclose(estimate.force, gradient, atol=1e-12, err_msg=name)
    for name in ("connected", "covariance"):
        assert_allclose(estimates[name].second_moment, second_moment, atol=1e-12, err_msg=name)
    assert_allclose(estimates["importance"].estimated_norm, 1.0, atol=1e-12)
    # Each average over more variables lowers the variance. A pure state has no labels to average over.
    covariance, collapsed, marginal = (
        estimates[name].force_var for name in ("covariance", "collapsed", "down marginal")
    )
    assert_allclose(collapsed[2], 0.0, atol=1e-14)
    assert jnp.all(marginal[:2] < collapsed[:2])
    if kind == "pure":
        assert_allclose(collapsed, covariance, atol=1e-12)
    else:
        assert jnp.all(collapsed[:2] < covariance[:2])


@pytest.mark.parametrize("kind", ["pure", "thermal"])
def test_phase_of_the_state_has_no_gradient(kind):
    """The last parameter is the phase of the whole state. Its gradient vanishes for every choice of samples."""
    H = _ring()
    state, theta = _random_rotation_family(kind)
    support = enumerate_fock_support(_SITES, 1, 1, include_labels=kind == "thermal")
    samples = jax.tree.map(lambda x: x[::4], support)

    @jax.jit
    def evaluate(theta):
        return {
            "covariance": fock_covariance_force(H, state, theta, samples),
            "connected": fock_connected_ket_force(H, state, theta, samples, mode="sampled"),
            "collapsed": fock_collapsed_kernel_force(H, state, theta, samples),
            "down marginal": fock_collapsed_kernel_force(H, state, theta, samples, kernel="down_marginal"),
            "importance": fock_importance_force(H, state, theta, samples, jnp.zeros(len(samples.s_dn_idx))),
        }

    for name, estimate in evaluate(theta).items():
        assert_allclose(estimate.force[2], 0.0, atol=1e-13, err_msg=name)
        assert jnp.all(jnp.abs(estimate.force[:2]) > 1e-3), name


@pytest.mark.parametrize("kind", ["pure", "thermal"])
def test_lift_gram_matches_dense_geometry(kind):
    """Both Gram matrices match dense derivatives of the state, and a global phase does not enter them."""
    state, theta = _random_rotation_family(kind)
    physical = enumerate_fock_support(_SITES, 1, 1)
    joint = enumerate_fock_support(_SITES, 1, 1, include_labels=kind == "thermal")
    size = len(physical.s_dn_idx)

    def ket(theta):
        return _purified(state(theta), joint)

    def density(theta):
        psi = ket(theta).reshape(size, -1)
        return psi @ psi.conj().T

    @jax.jit
    def evaluate(theta):
        psi, dpsi = ket(theta), jax.jacfwd(ket)(theta)
        drho = jax.jacfwd(density)(theta).reshape(size**2, -1)
        connection = dpsi.conj().T @ psi
        exact = dpsi.conj().T @ dpsi - jnp.outer(connection, connection.conj()), 0.5 * (drho.conj().T @ drho)
        born = joint._replace(weights=jnp.abs(psi) ** 2)
        return exact, (
            fock_lift_gram(state, theta, joint, mode="exact_support", lift="purified"),
            fock_lift_gram(state, theta, born, mode="sampled", lift="purified"),
            fock_lift_gram(state, theta, physical, mode="exact_support", lift="hilbert_schmidt"),
        )

    (purified, hilbert_schmidt), (by_support, by_samples, by_density) = evaluate(theta)
    assert_allclose(by_support.qgt, purified, atol=1e-13)
    assert_allclose(by_support.gram, purified.real, atol=1e-13)
    assert_allclose(by_samples.gram, purified.real, atol=1e-13)
    assert_allclose(by_density.gram, hilbert_schmidt.real, atol=1e-13)
    assert int(by_support.rank) == 2
    for result in (by_support, by_density):
        assert_allclose(result.gram[2], 0.0, atol=1e-14)
        assert jnp.min(result.eigenvalues) >= -1e-13


def test_hilbert_schmidt_gram_from_two_sample_copies():
    """Two independent sample sets estimate the Hilbert-Schmidt Gram matrix of a thermal state without bias."""
    state, theta = _random_rotation_family("thermal")
    physical = enumerate_fock_support(_SITES, 1, 1)

    @jax.jit
    def evaluate(theta, *keys):
        s = state(theta)
        first, second = (s.transformation.sample_joint(key, s.reference, n_samples=2500) for key in keys)
        return (
            fock_lift_gram(state, theta, first, mode="sampled", lift="hilbert_schmidt", samples_copy2=second),
            fock_lift_gram(state, theta, physical, mode="exact_support", lift="hilbert_schmidt"),
        )

    sampled, exact = evaluate(theta, *jax.random.split(jax.random.key(1851)))
    assert jnp.min(sampled.eigenvalues) >= -1e-13
    assert_allclose(sampled.gram, exact.gram, atol=0.06)


# ---------------------------------------------------------------------------
# Amplitudes that pass through zero, and samples that leave out configurations
# ---------------------------------------------------------------------------


def _dimer():
    """Hubbard dimer with t = 1, U = 4, and its states cos(a) (|0,0> + |1,1>)/sqrt(2) + sin(a) (|0,1> + |1,0>)/sqrt(2).

    The energy is 4 cos(a)^2 - 2 sin(2 a). At a = pi/2 the two configurations with a doublon are nodes, but their
    amplitudes have the derivative -1/sqrt(2). There the gradient of the energy is 4, and <H^2> = 4.
    """
    bonding = jnp.array([[1.0], [1.0]]) / math.sqrt(2.0)
    reference = vqs.SpinSlater(down=bonding, up=bonding)
    H = operator.Hubbard(jnp.array([[0.0, -1.0], [-1.0, 0.0]]), 4.0)
    return H, lambda a: vqs.NonGaussian(reference, SpinControlledRotation.dimer(a))


def _born(state, support):
    """The support with the probability of each configuration as its weight."""
    sites = support.s_dn_idx, support.s_up_idx
    probabilities = state.transformation.collapsed_density_element(state.reference, *sites, *sites).real
    return support._replace(weights=probabilities)


def test_gradient_at_a_node():
    """Samples of the state contain no nodes, so that the covariance misses the whole gradient of a pure state.

    The connected ket and the exact average over the up spins are right, and so are samples of another distribution.
    """
    H, state = _dimer()
    support = enumerate_fock_support(2, 1, 1)
    singly = FockSamples(jnp.array([[0], [1]]), jnp.array([[1], [0]]), weights=jnp.array([0.5, 0.5]))
    node = jnp.asarray(0.5 * math.pi)

    @jax.jit
    def evaluate(a):
        return {
            "covariance": fock_covariance_force(H, state, a, singly),
            "collapsed": fock_collapsed_kernel_force(H, state, a, singly),
            "down marginal": fock_collapsed_kernel_force(H, state, a, singly, kernel="down_marginal"),
            "connected": fock_connected_ket_force(H, state, a, singly, mode="sampled"),
            "support": fock_connected_ket_force(H, state, a, support),
            "importance": fock_importance_force(H, state, a, support, jnp.full(4, -math.log(4.0))),
        }

    estimates = evaluate(node)
    for name, estimate in estimates.items():
        gradient = 0.0 if name in ("covariance", "collapsed") else 4.0
        assert_allclose(estimate.force, gradient, atol=1e-13, err_msg=name)
    assert_allclose([estimates[name].second_moment for name in ("support", "importance")], 4.0, atol=1e-13)
    assert estimates["support"].min_abs_amp < 1e-15
    assert_allclose([estimates["importance"].nodal_fraction, estimates["importance"].ess], [0.5, 2.0], atol=1e-13)

    report = qualify_node_support(H, state, node, singly, full_support=support, strict=False)
    assert not report.passed and report.has_moving_node
    found = report.max_nodal_tangent_norm, report.max_nodal_force_leak, report.force_abs_diff
    assert_allclose(found, [math.sqrt(0.5), 4.0, 4.0], atol=1e-12)


def test_variance_near_a_node():
    """At a distance d from the node, the variance is 16/d^2 for the covariance and 4 U^2 for the connected ket."""
    H, state = _dimer()
    support = enumerate_fock_support(2, 1, 1)

    @jax.jit
    def evaluate(a):
        born = _born(state(a), support)
        return fock_covariance_force(H, state, a, born), fock_connected_ket_force(H, state, a, born, mode="sampled")

    distance = 1e-4
    a = 0.5 * math.pi - distance
    covariance, connected = evaluate(a)
    for estimate in (covariance, connected):
        assert_allclose(estimate.force, -4.0 * math.sin(2.0 * a) - 4.0 * math.cos(2.0 * a), atol=1e-10)
    assert_allclose(covariance.force_var * distance**2, 16.0, rtol=1e-3)
    assert_allclose(connected.force_var, 64.0, rtol=2e-3)


def test_tangent_outside_the_sampled_support():
    """Samples without the configurations that a parameter changes give it no gradient, which the Gram matrix shows."""
    rng = np.random.default_rng(1840)
    hopping = -jnp.array([[0.0, 1.0, 0.8], [1.0, 0.0, 1.0], [0.8, 1.0, 0.0]])
    H = operator.Hubbard(hopping, jnp.array([2.0, 3.0, 2.5]))
    down, up = (jnp.asarray(ortho_group.rvs(3, random_state=rng)[:, :1]) for _ in range(2))
    reference = vqs.SpinSlater(down=down, up=up)

    def state(theta):
        """Rotate up orbitals 0 and 1 if site 0 holds the down electron, and orbitals 1 and 2 if site 2 holds it."""
        B = jnp.zeros((3, 3, 3)).at[0, 1, 0].set(theta[0]).at[2, 2, 1].set(theta[1])
        return vqs.NonGaussian(reference, SpinControlledRotation(B_k=B - B.mT))

    theta = jnp.array([0.4, 0.5])
    support = enumerate_fock_support(3, 1, 1)
    born = _born(state(theta), support)
    partial = jax.tree.map(lambda x: x[support.s_dn_idx[:, 0] != 2], born)

    covariance, connected = jax.jit(
        lambda theta: (
            fock_covariance_force(H, state, theta, partial),
            fock_connected_ket_force(H, state, theta, support, mode="exact_support"),
        )
    )(theta)
    assert_allclose(covariance.score[:, 1], 0.0, atol=1e-15)
    assert_allclose(covariance.force[1], 0.0, atol=1e-15)
    assert abs(connected.force[1]) > 0.05
    with pytest.raises(ValueError, match="missing|misses|nullspace"):
        qualify_node_support(H, state, theta, partial, full_support=support, strict=True)

    # With a zero Hamiltonian the gradients agree, but the Gram matrix still lacks a direction.
    report = qualify_node_support(
        operator.Hubbard(jnp.zeros((3, 3)), 0.0), state, theta, partial, full_support=support, strict=False
    )
    assert not report.passed
    assert report.force_abs_diff < 1e-14
    assert report.missing_tangent_directions == 1
    assert report.nullspace_leakage > 1e-2


def test_qualification_of_supports():
    """Samples at or close to a node are refused, and a thermal state without nodes passes without eigenlabels."""
    H, state = _dimer()
    support = enumerate_fock_support(2, 1, 1)
    with pytest.raises(ValueError, match="Exact nodal"):
        qualify_node_support(H, state, jnp.asarray(0.5 * math.pi), support, strict=True)
    near = jnp.asarray(0.5 * math.pi - 1e-6)
    with pytest.raises(ValueError, match="Near-zero"):
        qualify_node_support(H, state, near, _born(state(near), support), strict=True)

    rng = np.random.default_rng(1860)
    V_dn, V_up = (jnp.asarray(unitary_group.rvs(2, random_state=rng)) for _ in range(2))

    def thermal(theta):
        x_dn = jnp.array([-0.5, 0.5]) + theta[1] * jnp.array([0.4, -0.4])
        reference = vqs.CanonicalSpinSlater(
            V_dn=V_dn, V_up=V_up, x_dn=x_dn, x_up=jnp.array([-0.3, 0.3]), n_dn=1, n_up=1
        )
        return vqs.NonGaussian(reference, SpinControlledRotation.dimer(theta[0]))

    theta = jnp.array([0.65, 0.2])
    report = qualify_node_support(H, thermal, theta, _born(thermal(theta), support), strict=True)
    assert report.passed and report.reasons == () and not report.has_moving_node
    assert report.force_abs_diff < 1e-12
    assert report.missing_tangent_directions == 0
