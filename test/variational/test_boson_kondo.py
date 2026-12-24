"""Bosonic Kondo model of 1905.08523 and 1905.09615: Fock space, published equations and solvable limits."""

import copy

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx import dynamics, fock, minimizers
from gaussianx.gaussian import bosons
from gaussianx.models import boson_kondo as bk
from gaussianx.vqs import BosonGaussian, BosonKet

SX = np.array([[0, 1], [1, 0]])
SY = np.array([[0, -1j], [1j, 0]])
SZ = np.array([[1, 0], [0, -1]])


@pytest.fixture(autouse=True)
def _x64():
    with jax.enable_x64():
        yield


def _energy_and_fields(H, state):
    """Energy, 2 dE/dDelta_R and 4 dE/dGamma_b of a Gaussian state."""
    E, g = jax.value_and_grad(H.energy)(state)
    return E, 2.0 * g.Delta_R, 2.0 * (g.Gamma_b + g.Gamma_b.T)


def _symmetric(rng, n):
    a = rng.normal(scale=0.35, size=(n, n))
    return a + a.T


def test_energy_matches_fock_space():
    """Lab-frame Hamiltonian, energy and magnetization of a squeezed displaced state on two spatial modes."""
    rng = np.random.default_rng(1905)
    nb, hz, lam = 2, 0.41, 1.75
    eps = rng.uniform(0.4, 1.4, size=2 * nb)
    exchange = [_symmetric(rng, nb) for _ in range(3)]
    space = fock.BosonFock(2 * nb, 6, total_cutoff=True)
    b = [np.asarray(m) for m in space.boson_ops()[0]]
    spin_id, bath_id = np.eye(2), np.eye(space.dim)

    def bilinear(matrix):
        pairs = np.ndenumerate(matrix)
        return sum(x * b[m].conj().T @ b[n] for (m, n), x in pairs)

    N_up = bilinear(np.diag([1.0] * nb + [0.0] * nb))
    H_lab = np.kron(spin_id, bilinear(np.diag(eps))) + 0.5 * hz * np.kron(SZ, bath_id)
    for sigma, g in zip((SX, SY, SZ), exchange, strict=True):
        H_lab = H_lab + 0.5 * np.kron(sigma, bilinear(0.5 * np.kron(sigma, g)))
    excess = np.kron(SZ, bath_id) + 2.0 * np.kron(spin_id, N_up) - np.eye(2 * space.dim)
    H_lab = H_lab + lam * excess @ excess

    H = bk.BosonicKondoHamiltonian(jnp.asarray(eps), *map(jnp.asarray, exchange), hz, lam)
    lab = fock.compile_operator(H.to_operator_sum(), fock.ProductSpace((fock.SpinFock(1), space)))
    np.testing.assert_allclose(lab.to_dense(), H_lab, atol=1e-12)

    state = BosonGaussian.vacuum(2 * nb).perturb(jax.random.key(3), scale=0.05)
    assert float(jnp.linalg.norm(state.Gamma_b - jnp.eye(4 * nb))) > 0.1
    psi = np.asarray(fock.state_vector(state, space, normalize=True))
    parity = np.asarray(space.parity_op(range(nb)))
    U = (np.eye(2 * space.dim) + 1j * np.kron(SY, parity)) / np.sqrt(2.0)
    for s in (1.0, -1.0):
        psi_lab = U @ np.kron(np.array([1.0, s]) / np.sqrt(2.0), psi)
        H_s = copy.replace(H, sector_sign=s)
        np.testing.assert_allclose(H_s.energy(state), np.vdot(psi_lab, H_lab @ psi_lab).real, atol=1e-6)
        np.testing.assert_allclose(
            H_s.magnetization(state), np.vdot(psi_lab, np.kron(SZ, bath_id) @ psi_lab).real, atol=1e-6
        )


@pytest.mark.parametrize("s", [1.0, -1.0])
def test_fields_match_published_equations(s):
    """Gradients of the energy against Eqs. (18)-(22) of 1905.09615."""
    rng = np.random.default_rng(1905)
    nb, hz = 2, 0.41
    M = 2 * nb
    eps = jnp.asarray(rng.uniform(0.4, 1.4, size=M))
    H = bk.BosonicKondoHamiltonian(eps, *(jnp.asarray(_symmetric(rng, nb)) for _ in range(3)), hz, sector_sign=s)
    state = BosonGaussian.vacuum(M).perturb(jax.random.key(3), scale=0.3)
    _, h_Delta, h_b = _energy_and_fields(H, state)

    d, Gamma = np.asarray(state.Delta_R), np.asarray(state.Gamma_b)
    h0, Sigma_g = map(np.asarray, H.couplings())
    H0 = np.kron(np.eye(2), h0)
    Sz = np.kron(np.diag([1.0, -1.0]), np.eye(nb))
    up2 = np.eye(2 * M) + np.kron(np.eye(2), Sz)  # twice the projector on spin-up quadratures
    GB = up2 @ Gamma + 2.0 * np.eye(2 * M) - up2
    GB_inv = np.linalg.inv(GB)
    p = np.exp(-0.5 * d @ GB_inv @ up2 @ d) / np.sqrt(np.linalg.det(0.5 * GB))
    left, right = np.hstack([np.eye(M), -1j * np.eye(M)]), np.vstack([np.eye(M), 1j * np.eye(M)])
    inner = 0.5 * (Gamma - np.eye(2 * M)) + np.outer(d, d) @ GB_inv
    Omega = -Sz * p @ left @ GB_inv.T @ inner @ right
    E1 = (0.25 * np.trace(Sigma_g.T @ Omega) + 0.5 * hz * s * p).real
    Phi = np.outer(d, d) @ GB_inv @ up2
    G = left.T @ Sz @ Sigma_g @ right.T

    def sym(A):
        return 0.5 * (A + A.T)

    expected = (H0 @ d - 2.0 * E1 * GB_inv @ up2 @ d - p * GB_inv @ sym(G) @ GB_inv.T @ d).real
    np.testing.assert_allclose(h_Delta, expected, rtol=1e-12, atol=1e-12)
    one = np.eye(2 * M)
    change = 2.0 * E1 * GB_inv @ up2 @ (Phi - one) + p * GB_inv @ G @ GB_inv.T @ (2.0 * Phi - one)
    np.testing.assert_allclose(h_b, (H0 + sym(change)).real, rtol=1e-12, atol=1e-12)


def _two_mode_quench():
    g = jnp.array([[-0.9, 0.25], [0.25, -0.4]])
    H = bk.BosonicKondoHamiltonian(jnp.array([-1.2, 0.7, -1.2, 0.7]), g, g, g, 0.3, 2.5)
    return H, BosonKet(BosonGaussian.coherent(jnp.array([0.0, 0.0, 0.65, -0.35])))


def test_ramsey_amplitude_matches_published_equations():
    """The overlap of `BosonKet` against the equations (26)-(29) of 1905.09615 for theta(t) and Xi(t)."""
    H, ket0 = _two_mode_quench()
    M = 2 * H.n_modes
    dt, n_steps, stride = 0.002, 100, 5
    run = bk.evolve_bosonic_kondo(H, ket0, dt, n_steps, stride=stride)

    one = jnp.eye(M, dtype=complex)
    B = jnp.block([[one, one], [-1j * one, 1j * one]])  # Eq. (27)
    phi0 = ket0.state.Delta_R

    def rhs(y):
        phi, Gamma, theta, Xi = y
        E, h_phi, h_Gamma = _energy_and_fields(H, BosonGaussian(phi, Gamma))
        block = 0.5 * (B.conj().T @ h_Gamma @ B)
        h, h_pair = block[:M, :M], block[:M, M:]
        dtheta = (
            -E
            + 0.25 * (phi - phi0) @ h_phi
            + 0.25 * jnp.trace(h_Gamma @ Gamma)
            - 0.5 * jnp.trace(h)
            - jnp.trace(h_pair.conj() @ Xi)
        )
        dXi = -1j * (0.5 * h_pair + h @ Xi + Xi @ h.T + 2.0 * Xi @ h_pair.conj() @ Xi)
        return bosons.apply_sigma(h_phi, axis=-1), bosons.real_time_rhs(Gamma, h_Gamma), dtheta, dXi

    def step(y, _):
        y = dynamics.rk4_step(rhs, y, dt)
        dbeta = (0.5 * (B.conj().T @ (y[0] - phi0)))[:M].conj()
        return y, jnp.exp(1j * y[2] - 0.5 * jnp.vdot(dbeta, dbeta) + dbeta @ y[3] @ dbeta)

    start = (phi0, ket0.state.Gamma_b, jnp.zeros((), complex), jnp.zeros((M, M), complex))
    _, S = jax.jit(lambda y: jax.lax.scan(step, y, length=n_steps))(start)
    np.testing.assert_allclose(run.S[1:], S[stride - 1 :: stride], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(run.E, run.E[0], rtol=1e-9)
    assert float(bosons.purity_defect(run.final_state.state.Gamma_b)) < 1e-11


def test_ramsey_evolution_continues_from_the_final_state():
    """Two half-length runs join into the full one when the second keeps the original ket as its reference."""
    H, ket0 = _two_mode_quench()
    full = bk.evolve_bosonic_kondo(H, ket0, 0.002, 80, stride=4)
    first = bk.evolve_bosonic_kondo(H, ket0, 0.002, 40, stride=4)
    second = bk.evolve_bosonic_kondo(H, first.final_state, 0.002, 40, stride=4, reference=ket0)
    assert abs(complex(full.S[10]) - 1.0) > 1e-3
    for name in ("S", "mz", "E", "S_tot_z"):
        np.testing.assert_allclose(getattr(second, name), getattr(full, name)[10:], rtol=1e-11, atol=1e-11)


def test_rydberg_bath():
    """Free modes without a potential; for 87Rb(87s) the published bound states and an analytic Ramsey signal."""
    free = bk.build_rydberg_bath(4, n_grid=1200, potentials=lambda r: (0.0 * r, 0.0 * r))
    momenta = np.pi * np.arange(1, 5) / (free.R - free.r0)
    np.testing.assert_allclose(free.eps, bk.HARTREE_KHZ * momenta**2 / (2.0 * bk.RB87_MASS), rtol=2e-4)
    assert free.bound_energies_mean.size == 0 and not np.any(free.g_mn)

    bath = bk.build_rydberg_bath(n_modes=12, n_grid=500)
    np.testing.assert_allclose(bath.bound_energies_mean, [-21.5, -13.1, -3.8], atol=0.8)
    outermost = bath.V_mean[bath.r_grid > 13000.0]
    np.testing.assert_allclose(outermost.min(), -61.0, atol=3.0)

    H = bk.BosonicKondoHamiltonian.from_bath(bath, anisotropy=0.0, hz=12.5)
    run = bk.evolve_bosonic_kondo(H, bk.initial_state(bath, 1.2e12), dt=0.00025, n_steps=100, stride=20)
    S, shift = bk.mean_field_ramsey(bath, 1.2e12, run.t, hz=12.5)
    np.testing.assert_allclose(run.S, S, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(run.E[0], shift, rtol=1e-12)
    np.testing.assert_allclose(run.mz, 1.0, atol=1e-13)


def test_static_atoms_match_fock_space():
    """Atoms at fixed positions are modes with one boson each, which the exchange flips but does not move."""
    v0, g_par, g_perp = jnp.array([-0.7, 0.4, 0.2]), jnp.array([0.9, -0.5, 1.4]), jnp.array([1.3, 0.6, -0.8])
    H = bk.BosonicKondoHamiltonian(jnp.tile(v0, 2), jnp.diag(g_perp), jnp.diag(g_perp), jnp.diag(g_par))
    space = fock.ProductSpace((fock.SpinFock(1), fock.BosonFock(6, 3, total_cutoff=True)))
    atoms = space.factors[1].vacuum()
    for site in (3, 4, 5):  # spin-down modes
        atoms = space.factors[1].apply_bd(atoms, site)
    psi0 = jnp.kron(jnp.array([1.0, 0.0]), atoms)
    t = jnp.linspace(0.0, 6.0, 25)

    def magnetization(psi):
        up, down = jnp.sum(jnp.abs(psi.reshape(2, -1)) ** 2, axis=1)
        return up - down

    H_lab = fock.compile_operator(H.to_operator_sum(), space)
    omega = jnp.linspace(-400.0, 400.0, 16001)
    spectrum, mz, mean = bk.static_central_spin(v0, g_par, g_perp, t, omega, 0.1)
    np.testing.assert_allclose(mz, fock.evolve(H_lab, psi0, t, magnetization), atol=1e-10)
    assert float(mz.min()) < 0.0
    np.testing.assert_allclose(mean, fock.expect(H_lab, psi0), rtol=1e-12)
    np.testing.assert_allclose(jnp.trapezoid(spectrum, omega), jnp.pi, rtol=1e-3)


def test_static_atoms_have_the_mean_field_detuning():
    """Uniform random positions average the detuning to rho times the volume integral of V_mean."""
    bath = bk.build_rydberg_bath(n_modes=4, n_grid=500)
    t, omega, n = jnp.linspace(0.0, 0.1, 11), jnp.linspace(-400.0, 50.0, 46), 1000
    mc = bk.static_central_spin_mc(jax.random.key(0), bath, 3.0e12, t, omega, gamma=8.0, n_samples=n)
    shell = 4.0 * jnp.pi * bath.r_grid**2 * 3.0e12 * bk.BOHR_CM**3 * (bath.r_grid < 18000.0)
    mean = jnp.trapezoid(shell * bath.V_mean, bath.r_grid)
    error = jnp.sqrt(jnp.trapezoid(shell * bath.V_mean**2, bath.r_grid) / n)
    assert abs(float(mc.mean_omega - mean)) < 4.0 * float(error) < 0.2 * abs(float(mean))
    np.testing.assert_allclose(mc.mz_samples[:, 0], 1.0, atol=1e-12)


@pytest.mark.parametrize("s", [1.0, -1.0])
def test_ground_state_is_variational(s):
    """Imaginary time stays above the exact energy of its parity sector and finds the vacuum, exact for s = -1."""
    exchange = (jnp.array([[g]]) for g in (-0.6, -0.6, -0.4))
    H = bk.BosonicKondoHamiltonian(jnp.array([1.2, 1.5]), *exchange, 0.55, sector_sign=s)
    space = fock.ProductSpace((fock.SpinFock(1), fock.BosonFock(2, 14, total_cutoff=True)))
    parity = jnp.kron(SZ, space.factors[1].parity_op((0,)))
    other_sector = 50.0 * (jnp.eye(space.dim) - s * parity)
    exact = fock.eigh(fock.to_dense(H.to_operator_sum(), space) + other_sector)[0][0]

    start = BosonGaussian.coherent(jnp.array([0.2, -0.15]))
    found = minimizers.minimize(H, start, minimizers.ImaginaryTimeFlow(0.05, 1e-9, 2000)).checked()
    assert found.objective >= exact - 1e-11
    if s < 0:
        np.testing.assert_allclose(found.objective, exact, rtol=1e-10)
