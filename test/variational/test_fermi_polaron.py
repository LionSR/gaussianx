"""Mobile impurities in a Fermi sea (arXiv:2008.02416 and arXiv:2209.10998) against exact references."""

from copy import replace
import math

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.linalg import block_diag
from scipy.optimize import linear_sum_assignment

from gaussianx import driver, fock
from gaussianx.models import fermi_polaron as fp
from gaussianx.observable import tangent
from gaussianx.operator import terms
from gaussianx.vqs import FermionGaussian, SlaterKet


def ring():
    return fp.FermiPolaron1D.ring(N=3, gamma=5.0, M=1.2, lam_mult=2.0, Q=0.4 * math.pi)


def box():
    return fp.FermiPolaron2DCartesian.box(1.37, dp_over_kF=0.9, k_lam_over_kF=1.6, K0=(0.5, -0.3))


def disk():
    return fp.FermiPolaron2DRadial.from_scattering(
        1.0, m_imp=1.5, dp_over_kF=0.5, k_lam_over_kF=3.0, n_lam=2
    )


def random_frames(rng, *shape):
    """Complex matrices with orthonormal columns."""
    return jnp.linalg.qr(jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape)))[0]


def random_radial(rng, H, extra=0):
    return fp.RadialSlater(
        random_frames(rng, H.n_p, H.N_F + extra), random_frames(rng, H.n_lam, H.n_p, H.N_F)
    )


def all_channels(state, *outer):
    """One determinant with the orbitals of all channels in the order of n, between those of `outer`."""
    return SlaterKet(jnp.asarray(block_diag(*outer, *state.Xr[::-1], state.X0, *state.Xr, *outer)))


@pytest.mark.parametrize("model", [ring, box])
def test_energy_equals_that_in_fock_space(model):
    H, rng = model(), np.random.default_rng(2008)
    n = H.n_modes
    space = fock.FermionFock(n)
    k, occupations = np.asarray(H.k), np.asarray(space.occupations)
    contact = sum(space.fermion_ops()[0])
    recoil = np.sum((np.asarray(H.K) - occupations @ k.T) ** 2, axis=1)
    diagonal = occupations @ np.sum(k**2, axis=0) / (2.0 * H.m) + 0.5 * H.inv_M * recoil
    exact = np.diag(diagonal) + H.g / H.L ** len(k) * contact.conj().T @ contact

    h, D = rng.normal(size=(2, n, n)) + 1j * rng.normal(size=(2, n, n))
    h, D = h + h.conj().T, D - D.T
    paired = FermionGaussian.thermal(jnp.asarray(np.block([[h, D], [D.conj().T, -h.T]]) / n))
    assert jnp.linalg.norm(paired.pairing_matrix) > 0.1
    for state in (SlaterKet(random_frames(rng, n, H.N)), paired):
        reference = jnp.trace(fock.density_matrix(state, space) @ exact).real
        assert_allclose(H.energy(state), reference, rtol=1e-12)


def test_radial_energy_equals_that_in_fock_space():
    """The channels |n| <= 2 between the Fermi seas of n = -3 and 3, with P^2 = (P_+ P_- + P_- P_+) / 2."""
    H = fp.FermiPolaron2DRadial.from_scattering(1.2, m_imp=1.5, dp_over_kF=1.0, k_lam_over_kF=2.0, n_lam=2)
    assert (H.n_p, H.N_F) == (2, 1)
    rng, p = np.random.default_rng(2209), np.asarray(H.p)
    space = fock.FermionFock(14, 7)

    def one_body(channels, matrix):
        word = terms.fermion_quadratic_word(np.kron(channels, matrix))
        return fock.compile_operator(word, space, mode="matvec")

    kinetic = one_body(np.eye(7), np.diag(p**2 / (2.0 * H.m)))
    contact = one_body(np.diag(np.eye(7)[3]), H.g * H.dp / (2.0 * np.pi) * np.sqrt(np.outer(p, p)))
    momenta = [one_body(np.eye(7, k=k), np.diag(p)) for k in (-1, 1)]

    def exact(state):
        ket = fock.state_vector(all_channels(state, np.eye(2, 1)), space)
        recoil = sum(jnp.sum(jnp.abs(P(ket)) ** 2) for P in momenta)
        return jnp.vdot(ket, kinetic(ket) + contact(ket)).real + 0.25 * H.inv_M * recoil

    # The energy of the model leaves out constants of the outer channels.
    a, b = random_radial(rng, H), random_radial(rng, H)
    assert_allclose(H.energy(a) - H.energy(b), exact(a) - exact(b), rtol=1e-12)


@pytest.mark.parametrize("model", [ring, box, disk])
def test_mean_field_is_the_derivative_of_the_energy(model):
    # With repulsion only the recoil exchange has negative weights.
    H, rng = replace(model(), g=1.3), np.random.default_rng(5)
    state = random_radial(rng, H, 1) if model is disk else SlaterKet(random_frames(rng, H.n_modes, H.N))

    def error(change_weights):
        """Largest difference between dE and 2 w h X; JAX returns conjugate gradients."""

        def compare(X, gradient, h, w):
            h = replace(h, weights=change_weights(h.weights)).dense()
            return jnp.max(jnp.abs(gradient.conj() - 2.0 * w * h @ X))

        gradient = jax.grad(H.energy)(state)
        return max(jax.tree.leaves(jax.tree.map(compare, state, gradient, H.mean_field(state), H.multiplicity)))

    assert error(lambda w: w) < 1e-12
    assert error(jnp.abs) > 1e-2


def test_coupling_binds_one_fermion_with_the_energy_E_B():
    for H in (box(), disk()):
        wave = np.ones(H.n_modes) / H.L if hasattr(H, "L") else np.sqrt(H.p * H.dp / (2.0 * np.pi))
        for factor in (1.0, 1.01):
            h = np.diag(H.kinetic) + factor * H.g * np.outer(wave, wave)
            assert (abs(np.linalg.eigvalsh(h)[0] + H.E_B) < 1e-12) == (factor == 1.0)


def test_ground_state_does_not_depend_on_the_direction_of_the_momentum():
    H = fp.FermiPolaron2DCartesian.box(1.37, dp_over_kF=0.5, k_lam_over_kF=2.5)
    x, y = (fp.ground_state(H.with_params(K0=K0), tol=1e-11).checked() for K0 in ((0.75, 0.0), (0.0, 0.75)))
    assert_allclose(x.objective, y.objective, rtol=1e-11)
    sea = H.fermi_sea()
    assert_allclose(fp.residue(x.value, sea), fp.residue(y.value, sea), rtol=1e-9)
    assert 0.0 < fp.residue(x.value, sea) < 1.0


def test_followed_ground_states_stay_on_their_branch():
    """With attraction the branches from Q = 0 and Q = 2 k_F cross near k_F and go on as excited states."""
    H = fp.FermiPolaron1D.ring(N=9, gamma=-5.0, lam_mult=3.0)
    sea = H.fermi_sea()
    shifted = SlaterKet(jnp.roll(sea.orbitals, 1, axis=0))

    def energies(state, *momenta):
        followed = fp.follow_ground_state([H.with_Q(q * H.k_F) for q in momenta], state)
        return dict(zip(momenta, (result.objective / H.E_F for result in followed), strict=True))

    up, down = energies(sea, 0.0, 0.4, 0.8, 1.2), energies(shifted, 2.0, 1.6, 1.2, 1.0, 0.8)
    assert up[1.2] > down[1.2] + 0.1
    assert_allclose(up[0.8], down[0.8], rtol=1e-9)  # here the upper branch has ended


def test_collective_modes_match_the_linearized_flow():
    """Every frequency on the ring is one of the dense linearized equations of motion."""
    H = ring()
    X = fp.ground_state(H, tol=1e-13, max_steps=2000).checked().value.orbitals
    modes = fp.collective_modes(H, SlaterKet(X))
    assert len(modes) == (H.n_modes - H.N) * H.N
    flow = tangent.linearize(H, FermionGaussian.from_density(X @ X.T)).modes().frequencies.real

    def error(omega):
        # The flow also has modes that change the particle number.
        cost = np.abs(omega[:, None] - np.asarray(flow))
        return cost[linear_sum_assignment(cost)].max()

    assert error(modes) < 1e-11
    assert error(np.concatenate([modes[:1], modes[:1], modes[2:]])) > 1e-3


def test_radial_collective_modes_match_the_hessian_of_all_channels():
    """The five channels vary on their own, without the symmetry between n and -n."""
    H = disk()
    ground = fp.ground_state(H, tol=1e-12).checked().value
    frames = [np.asarray(X) for X in (*ground.Xr[::-1], ground.X0, *ground.Xr)]
    bases = [np.linalg.qr(X, mode="complete")[0] for X in frames]
    shape = (len(frames), H.n_p - H.N_F, H.N_F)
    size, sea = math.prod(shape), np.eye(H.n_p, H.N_F)

    def energy(v):
        """Eq. (24) of arXiv:2209.10998 for the orbitals U_occ (1 - Z^† Z / 2) + U_emp Z with Z = x + i y."""
        Z = (v[:size] + 1j * v[size:]).reshape(shape)
        X = [
            U @ jnp.concatenate([jnp.eye(H.N_F) - 0.5 * z.conj().T @ z, z]) for U, z in zip(bases, Z)
        ]
        contact = jnp.sum(abs2(jnp.sqrt(H.p) @ X[H.n_lam]))
        exchange = sum(
            jnp.sum(abs2(a.conj().T @ (H.p[:, None] * b))) for a, b in zip([sea, *X], [*X, sea])
        )
        return (
            sum(H.kinetic @ jnp.sum(abs2(x), axis=1) for x in X)
            + H.g * H.dp / (2.0 * math.pi) * contact
            - 0.5 * H.inv_M * exchange
        )

    def abs2(z):
        return z.real**2 + z.imag**2

    origin = jnp.zeros(2 * size)
    assert_allclose(energy(origin), H.energy(ground), rtol=1e-13)
    assert_allclose(jax.grad(energy)(origin), 0.0, atol=1e-10)
    hessian = np.asarray(jax.hessian(energy)(origin))
    # i dZ/dt = dE/dZ^* couples the real and imaginary parts.
    squares = np.linalg.eigvals(hessian[:size, :size] @ hessian[size:, size:]).real / 4.0
    assert_allclose(hessian[:size, size:], 0.0, atol=1e-12)
    assert_allclose(fp.collective_modes(H, ground), np.sqrt(np.sort(squares)), rtol=1e-10)


def test_ramsey_evolution_follows_the_flow_of_gaussian_states():
    H = fp.FermiPolaron1D.ring(N=7, gamma=5.0, lam_mult=3.0, Q=math.pi / 2.0)
    sea, dt, n_steps = H.fermi_sea(), 0.002 * H.t_F, 200
    run = fp.evolve_ramsey(H, sea, dt, n_steps, n_fp=7, observer=H.momentum)
    assert run.unitarity_error < 1e-12
    assert run.energy_drift < 1e-10
    assert_allclose(run.S[0], 1.0, atol=1e-14)
    assert_allclose(abs(run.S[-1]) ** 2, fp.residue(run.state, sea), rtol=1e-12)
    assert run.observed.shape == (n_steps + 1, 1)
    assert_allclose(run.observed[-1], H.momentum(run.state), rtol=1e-12)

    X = sea.orbitals
    flow = driver.RealTime(H, FermionGaussian.from_density(X @ X.T), dt / 2.0).run(2 * n_steps)
    X = run.state.orbitals
    assert_allclose(X.conj() @ X.T, flow.density_matrix, atol=1e-7)


@pytest.mark.parametrize("model", [ring, disk])
def test_ramsey_signal_of_the_ground_state_rotates_with_its_energy(model):
    H = model()
    ground = fp.ground_state(H, tol=1e-12).checked()
    run = fp.evolve_ramsey(H, ground.value, 0.02, 100, E_ref=1.0)
    assert_allclose(run.S, np.exp(1j * (1.0 - ground.objective) * run.t), atol=1e-9)


def test_radial_molecule_evolves_unitarily():
    H = fp.FermiPolaron2DRadial.from_scattering(4.0, dp_over_kF=0.25, k_lam_over_kF=8.0, n_lam=3)
    density = fp.density_profile_radial(H, np.linspace(0.0, 0.4, 3))
    molecule = fp.molecular_wavefunction_radial(H)
    run = fp.evolve_ramsey(H, molecule, 0.005 / H.E_F, 80, n_fp=7, observer=density)
    assert run.unitarity_error < 1e-12
    assert run.energy_drift < 1e-10
    assert_allclose(
        molecule.overlap(run.state), all_channels(molecule).overlap(all_channels(run.state)), rtol=1e-12
    )
    # The density at the impurity is the derivative of the energy in the coupling, and that of the
    # Fermi sea is constant up to the distance that the channels resolve.
    contact = jax.grad(lambda g: replace(H, g=g).energy(run.state))(H.g)
    assert_allclose(run.observed[-1, 0], contact, rtol=1e-12)
    assert_allclose(density(H.fermi_sea()), H.k_F**2 / (4.0 * math.pi), rtol=1e-7)


def test_correlations_of_a_ring_satisfy_their_sum_rules():
    H = fp.FermiPolaron1D.ring(N=7, gamma=5.0, lam_mult=3.0, Q=math.pi / 2.0)
    state = fp.ground_state(H, tol=1e-12).checked().value
    impurity_momentum = H.Q - H.momentum(state)[0]
    k, n_k = fp.momentum_distribution_1d(H, state)
    assert n_k.min() > -1e-11
    assert_allclose(n_k.sum(), 1.0, atol=1e-11)
    assert_allclose(k @ n_k, impurity_momentum, atol=1e-10)

    x = jnp.linspace(0.0, H.L, 256, endpoint=False)
    assert_allclose(jnp.mean(fp.pair_correlator_1d(H, state, x)), 1.0, atol=1e-11)

    Q, at_rest = fp.find_zero_velocity_momentum(H, state, lo_over_kF=0.9, hi_over_kF=1.4, q_tol=1e-6)
    assert_allclose(H.momentum(at_rest.value)[0], Q, atol=1e-5)
    assert at_rest.objective > fp.ground_state(H, state).objective


def test_mcguire_dispersion():
    dispersion = fp.mcguire_1d_dispersion
    # Figs. 1 and 4 of arXiv:2008.02416
    assert_allclose([dispersion(1.0, gamma) for gamma in (5.0, -5.0)], [0.427765, 0.833862], atol=1e-5)
    # With repulsion the curve is flat at the edge of the zone, where the rapidity diverges.
    for gamma in (0.3, 5.0, 1e4):
        assert_allclose(dispersion(1.0 - np.array([1e-6, 1e-9]), gamma), dispersion(1.0, gamma), rtol=1e-9)
    assert_allclose(dispersion([0.0, 2.0], 5.0), 0.0, atol=1e-14)
    assert_allclose(dispersion([0.5, 1.5], 1e-10), 0.25, atol=1e-6)
    assert_allclose(dispersion(1.0, 1e4), 0.0, atol=1e-3)
