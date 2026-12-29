"""Dephased wires (arXiv:2004.07797), few Gaussian states for impurity models (arXiv:1609.00735) and non-Gaussianity."""

from functools import partial
import math

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.integrate import quad

from gaussianx import fock, operator
from gaussianx.gaussian import fermions
from gaussianx.models import dephasing_wire as dw
from gaussianx.models import impurity_rank as ir
from gaussianx.observable import non_gaussianity as ng_obs
from gaussianx.vqs import FermionGaussian, SlaterKet

ring = dw.DephasingWireParams.local_dephasing_chain
driven_chain = partial(
    dw.DephasingWireParams.boundary_driven_chain,
    3,
    gamma=1.2,
    gamma_L_plus=1.1,
    gamma_L_minus=0.2,
    gamma_R_plus=0.25,
    gamma_R_minus=0.95,
)


def random_determinant(rng, n_modes, n_occ):
    frame = rng.normal(size=(n_modes, n_occ)) + 1j * rng.normal(size=(n_modes, n_occ))
    return SlaterKet(jnp.asarray(np.linalg.qr(frame)[0]))


def test_gaussian_states_have_no_connected_correlations():
    rng = np.random.default_rng(11)
    space = fock.FermionFock(4)
    h, D = rng.normal(size=(2, 4, 4)) + 1j * rng.normal(size=(2, 4, 4))
    h, D = h + h.conj().T, D - D.T
    thermal = FermionGaussian.thermal(0.3 * fermions.nambu_hamiltonian(jnp.asarray(h), jnp.asarray(D)))
    determinant, paired = random_determinant(rng, 4, 2), ir.critical_majorana_free_hfb_ket(4)
    for state, exact in (
        (determinant, fock.state_vector(determinant, space)),
        (paired, fock.state_vector(paired, space)),
        (thermal, fock.density_matrix(thermal, space)),
    ):
        d = ng_obs.fock_non_gaussianity_diagnostics(exact, space)
        assert_allclose(d.Gamma_f, state.Gamma_f, atol=1e-13)
        assert_allclose(d.relative_entropy, 0.0, atol=1e-12)
        assert jnp.linalg.norm(d.four_pt) > 0.1
        assert_allclose(d.cumulant, 0.0, atol=1e-13)
    assert d.state_entropy > 1.0


# ---------------------------------------------------------------------------
# Dephased wires
# ---------------------------------------------------------------------------


def master_equation(wire, psi0=None, times=None):
    """Diagnostics of the exact density matrix at `times`, or by default in the steady state."""
    qutip = pytest.importorskip("qutip")
    L = wire.n_sites
    H, jumps = wire.lindblad_operators([qutip.fdestroy(L, j) for j in range(L)])
    if times is None:
        states = [qutip.steadystate(H, jumps)]
    else:
        rho0 = qutip.Qobj(np.outer(psi0, np.conj(psi0)), dims=H.dims)
        options = {"method": "vern9", "atol": 1e-14, "rtol": 1e-13}
        states = qutip.mesolve(H, rho0, np.asarray(times), jumps, options=options).states
    space = fock.FermionFock(L)
    return [ng_obs.fock_non_gaussianity_diagnostics(jnp.asarray(rho.full()), space) for rho in states]


@pytest.mark.parametrize("model", [partial(ring, 3, gamma=1.4), partial(ring, 4, J=0.8, gamma=1.4), driven_chain])
def test_equations_of_motion_match_the_master_equation(model):
    wire = model()
    L = wire.n_sites
    ket = random_determinant(np.random.default_rng(L), L, 2)
    C0 = ket.Gamma_f[L:, L:]
    times, (C, G), _ = dw.evolve(
        wire, (C0, jnp.zeros((L,) * 4)), 0.0025, 200, observe=lambda state: state, integrator="gl4", stride=50
    )
    exact = master_equation(wire, fock.state_vector(ket, fock.FermionFock(L)), times)
    assert_allclose(C, np.stack([d.two_pt for d in exact]), atol=1e-12)
    assert_allclose(G, np.stack([d.cumulant for d in exact]), atol=1e-11)
    # The last state includes the 20 steps after the last sample.
    assert_allclose(dw.evolve(wire, C0, 0.0025, 200, integrator="gl4", stride=60)[2], C[-1], atol=1e-14)
    # Dephasing drives a Gaussian state out of the Gaussian states.
    assert exact[0].relative_entropy < 1e-12
    assert exact[-1].relative_entropy > 1e-3


def test_steady_state_of_a_driven_chain():
    wire = driven_chain()
    C = dw.solve_two_point_ness(wire)
    G = dw.solve_four_point_cumulant_ness(wire, C)
    (exact,) = master_equation(wire)
    assert_allclose(C, exact.two_pt, atol=1e-10)
    assert_allclose(G, exact.cumulant, atol=1e-10)
    assert jnp.linalg.norm(G) > 1e-2
    # The current through both bonds is what the left reservoir supplies. No bond closes the ring.
    n = dw.density(C)[0]
    supplied = 1.1 * (1.0 - n) - 0.2 * n
    assert supplied > 0.1
    assert_allclose(dw.bond_current(C, wire), [supplied, supplied, 0.0], atol=1e-12)


@pytest.mark.parametrize("gamma", [0.5, 4.0, 15.0])
def test_sum_rules_of_the_green_functions_at_the_dephased_site(gamma):
    k_F = 0.6 * math.pi
    mu = -2.0 * math.cos(k_F)
    retarded = jax.jit(lambda w: dw.local_dephasing_retarded_greens(w, gamma, mu=mu).imag)
    keldysh = jax.jit(lambda w: dw.local_dephasing_keldysh_greens(w, gamma, k_F=k_F).imag)

    def integral(f):
        """Integral over all frequencies, split at the edges of the band and at the Fermi energy."""
        ends = (-np.inf, -2.0 - mu, 0.0, 2.0 - mu, np.inf)
        return sum(quad(f, a, b, epsabs=1e-10, limit=200)[0] for a, b in zip(ends[:-1], ends[1:]))

    assert_allclose(integral(retarded), -math.pi, atol=1e-8)
    # In the center of the band, 1 / G_0^R = 2i J.
    assert_allclose(dw.local_dephasing_retarded_greens(-mu, gamma, mu=mu), -1j / (2.0 + 0.5 * gamma), atol=1e-14)
    n = dw.steady_density(0, gamma, k_F=k_F)
    assert_allclose(integral(keldysh), 2.0 * math.pi * (2.0 * n - 1.0), atol=1e-7)


def test_ring_relaxes_to_the_steady_density_of_the_infinite_chain():
    N, k_F, x = 160, 41 * math.pi / 160, jnp.arange(9)
    # At t = 60, the density front has not yet come back around the ring.
    C = dw.evolve_local_dephasing_momentum_strang(N, 2.0, 0.05, 1200, k_F=k_F)[2]
    steady = dw.steady_density(x, 2.0, k_F=k_F)
    assert_allclose(dw.density(C)[x], steady, atol=1.5e-3)
    assert steady[1] < 0.15 < 0.24 < steady[3] < k_F / math.pi
    # Dephasing changes neither an empty nor a full band.
    assert_allclose(dw.steady_density(x, 2.0, k_F=0.0), 0.0, atol=1e-14)
    assert_allclose(dw.steady_density(x, 2.0, k_F=math.pi), 1.0, atol=1e-14)


@pytest.mark.parametrize("N", [13, 20])
def test_density_of_the_dephased_site_gives_the_two_point_function_of_the_ring(N):
    dt, gammas = 0.01, jnp.asarray([0.0, 1.0, 6.0])
    times, n0, C = jax.vmap(lambda gamma: dw.evolve_local_dephasing_momentum_strang(N, gamma, dt, 400))(gammas)
    n_particles = {13: 3.0, 20: 5.0}[N]  # All momenta |k| <= pi / 4
    for i, gamma in enumerate(gammas):
        sea = dw.fermi_sea(N)
        reference_times, n, last = dw.evolve(ring(N, gamma=gamma), sea, dt, 400)
        assert_allclose(times[i], reference_times)
        assert_allclose(n0[i], n[:, 0], atol=2e-5)
        assert_allclose(C[i], last, atol=2e-5)
        assert_allclose(jnp.trace(C[i]), n_particles, atol=1e-11)
    # Without dephasing the Fermi sea does not change, and dephasing removes fermions from it.
    assert_allclose(C[0], sea, atol=1e-12)
    assert jnp.vdot(sea, C[1]).real < n_particles - 0.05


def test_ring_keeps_its_fermions_in_single_precision_and_has_finite_derivatives():
    with jax.enable_x64(False):
        C = dw.evolve_local_dephasing_momentum_strang(100, 15.0, 0.01, 5000)[2]
        assert_allclose(jnp.trace(C), 25.0, atol=1e-3)
    # At this rate, the amplitude that a step leaves at site 0 underflows.
    slope = jax.grad(lambda gamma: dw.evolve_local_dephasing_momentum_strang(20, gamma, 0.1, 10)[1][-1])
    assert_allclose(slope(2e4), 0.0, atol=1e-12)


def test_density_correlations_near_the_dephased_site():
    N, l_window, dt, window = 12, 3, 0.05, np.arange(-3, 4)

    def excess(C, D):
        """What Wick's theorem does not give of the density covariance."""
        return D - fermions.density_correlations(fermions.normal_covariance(C))[1]

    exact_times, (C, cumulant), _ = dw.evolve(
        ring(N, gamma=2.0),
        (dw.fermi_sea(N), jnp.zeros((N,) * 4)),
        dt / 2.0,
        160,
        observe=lambda state: (state[0][window[:, None], window], dw.density_cumulant(state)[window[:, None], window]),
        stride=80,
    )
    pairs = [dw.evolve_local_dephasing_pairs(N, 2.0, dt / m, 80 * m, l_window=l_window, stride=40 * m) for m in (1, 2)]
    # The steps have an error of order dt^2.
    times, C_pairs, D_pairs = (((4.0 * fine - coarse) / 3.0) for coarse, fine in zip(*pairs))
    assert_allclose(times, exact_times)
    assert_allclose(C_pairs, C, atol=1e-6)
    assert_allclose(excess(C_pairs, D_pairs), cumulant, atol=1e-6)
    assert jnp.max(jnp.abs(cumulant[-1])) > 0.015

    # The average over the noise converges to the same steps.
    sse = partial(dw.evolve_local_dephasing_sse, N, dt=dt, n_steps=80, l_window=l_window, stride=40)
    _, C, D, _ = sse(gamma=2.0, n_traj=20_000, chunk_size=500, seed=1)
    assert_allclose(C, pairs[0][1], atol=6e-3)
    assert_allclose(excess(C, D), excess(*pairs[0][1:]), atol=6e-4)
    _, C, D, n0 = sse(gamma=0.0, n_traj=5, chunk_size=2, n_store_trajs=2)
    assert_allclose(n0, 0.25, atol=1e-12)
    assert_allclose(excess(C, D), 0.0, atol=1e-12)

    # The sites -N/2 and N/2 of a ring are the same.
    for D in (
        dw.evolve_local_dephasing_pairs(N, 2.0, dt, 1, l_window=N // 2)[2],
        dw.evolve_local_dephasing_sse(N, 2.0, dt, 1, 1, l_window=N // 2)[2],
    ):
        assert_allclose(D[:, 0], D[:, -1], atol=1e-14)
    with pytest.raises(ValueError, match="window"):
        dw.evolve_local_dephasing_pairs(N, 2.0, dt, 1, l_window=N)


# ---------------------------------------------------------------------------
# Impurity models
# ---------------------------------------------------------------------------


def test_zolotarev_approximation_equioscillates():
    omega, degree = 1e-4, 4
    x = np.geomspace(omega, 1.0, 20_001)
    error = ir.zolotarev_sqrt(x, omega, degree) / np.sqrt(x) - 1.0
    largest = np.max(np.abs(error))
    # The best approximation reaches its largest error with alternating signs in 2 d + 2 points.
    signs = np.sign(error[np.abs(error) > (1.0 - 1e-5) * largest])
    assert np.sum(signs[1:] != signs[:-1]) + 1 == 2 * degree + 2
    for omega, degree in ((1e-6, 4), (1e-4, 6), (1e-8, 12)):
        x = np.geomspace(omega, 1.0, 20_001)
        largest = np.max(np.abs(ir.zolotarev_sqrt(x, omega, degree) / np.sqrt(x) - 1.0))
        assert_allclose(largest, 4.0 * math.exp(-(2 * degree + 1) * math.pi**2 / math.log(16.0 / omega)), rtol=1e-3)
        assert largest < ir.zolotarev_error_bound(omega, degree)
    x = np.linspace(0.0, 1.0, 2001)
    for degree in (4, 12):
        assert np.max(np.abs(ir.newman_sqrt(x, degree) - np.sqrt(x))) < 3.0 * math.exp(-math.sqrt(2 * degree + 1))


def test_majorana_chain_with_an_interacting_impurity():
    space = fock.FermionFock(8)
    # Table of arXiv:1609.00735, Eq. (175)
    for U, listed in ((1.0, -10.009325), (8.0, -9.890108), (64.0, -9.812209)):
        H = ir.critical_majorana_impurity_hamiltonian(8, U)
        assert_allclose(fock.ground_state(fock.compile_operator(H, space))[0], listed, atol=1e-6)

    H, ket = ir.critical_majorana_impurity_hamiltonian(8, 0.0), ir.critical_majorana_free_hfb_ket(8)
    assert_allclose(ket.expect(H), fock.ground_state(fock.compile_operator(H, space))[0], rtol=1e-13)
    # The mode of zero energy is empty in both precisions, so that the parity is even.
    with jax.enable_x64(False):
        single = ir.critical_majorana_free_hfb_ket(3)
    for state in (ket, single):
        space = fock.FermionFock(state.n_modes)
        odd = space.occupations.sum(axis=-1) % 2 == 1
        assert_allclose(fock.state_vector(state, space)[odd], 0.0, atol=1e-6)
    # In a pure Gaussian state, two modes are entangled with two modes of the bath and no others.
    impurity = ng_obs.majorana_bath_excitation_spectrum(ket.Gamma_f, range(2, 8))
    bath = ng_obs.majorana_bath_excitation_spectrum(ket.Gamma_f, (0, 1))
    assert impurity[1] > 1e-2
    assert_allclose(bath, jnp.concatenate([impurity, jnp.zeros(4)]), atol=1e-13)


def test_few_bath_orbitals_give_the_energy_of_an_impurity_model():
    L, rng = 5, np.random.default_rng(1609)
    h, W, H = ir.siam_chain_hamiltonian(L, 4.0, V=0.6)
    space = fock.FermionFock(2 * L, n_particles=(2, 2))
    energy = fock.ground_state(fock.compile_operator(H, space))[0]
    # Phases of the modes make the hopping complex and change no energy.
    phases = np.exp(2j * np.pi * rng.random(2 * L))
    h = phases[:, None] * h * phases.conj()
    H = operator.fermion_quadratic_word(h) + operator.fermion_density_density_word(W)
    E, psi = fock.ground_state(fock.compile_operator(H, space))
    assert_allclose(E, energy, rtol=1e-12)

    exact = ng_obs.fock_non_gaussianity_diagnostics(psi, space, compute_four_point=False)
    orbitals = ng_obs.bath_natural_orbitals(exact.two_pt, impurity_indices=(0, L))
    sigma = orbitals.excitation_spectrum
    assert_allclose(ng_obs.majorana_bath_excitation_spectrum(exact.Gamma_f, (0, L)), sigma, atol=1e-13)
    with pytest.raises(ValueError, match="distinct"):
        ng_obs.bath_natural_orbitals(exact.two_pt, impurity_indices=(0, -L))
    assert exact.relative_entropy > 1e-2

    errors = [ir.compressed_impurity_fock_energy(h, W, orbitals, k, n_particles=4) - E for k in (0, 2, 4, 6, 8)]
    assert errors[0] > 1.0
    assert 0.0 < errors[3] < 1e-5
    assert_allclose(errors[4], 0.0, atol=1e-12)

    # Freeze the orbitals b_k = sum_i R_ik c_i one after the other, from the last one on.
    full = fock.FermionFock(2 * L)
    frozen = psi = space.to_full(psi).astype(complex)
    for k in range(7, -1, -1):
        b = orbitals.rotation[:, 2 + k]

        def number(state):
            lowered = sum(b[i] * full.apply_c(state, i) for i in range(2 * L))
            return sum(b[i].conj() * full.apply_cd(lowered, i) for i in range(2 * L))

        assert_allclose(jnp.vdot(psi, number(psi)), orbitals.occupations[k], atol=1e-12)
        occupied = number(frozen)
        frozen = occupied if orbitals.occupations[k] > 0.5 else frozen - occupied
        distance, bound = jnp.linalg.norm(psi - frozen), orbitals.truncation_bound(k)
        assert 0.5 * bound < distance < bound * (1.0 + 1e-9)
