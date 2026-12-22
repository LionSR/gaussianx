"""Exact ED & variational tests for 1+1D U(1) Schwinger & SU(2) LGT (`SU2Gauge1D`, `models.lgt`)."""

import functools

import numpy as np
import jax
import jax.numpy as jnp

from gaussianx import driver, fock
from gaussianx.models import lgt
from gaussianx.operator import QuadraticFermion, SU2Gauge1D, Schwinger1D
from gaussianx.transformations import TwoSpinParityDecoupling
from gaussianx.transformations.gauge_1d import obc_electric_kernel
from gaussianx.vqs import FermionGaussian, SlaterKet


@jax.jit
def _su2_energy(H: SU2Gauge1D, st: FermionGaussian):
    return H.energy(st)


@jax.jit
def _su2_energy_grad(H: SU2Gauge1D, st: FermionGaussian):
    return jax.grad(lambda s: H.energy(s))(st)


@jax.jit
def _su2_charge_observables(H: SU2Gauge1D, st: FermionGaussian):
    """Energy, static correlation and its components, static-dynamical correlations at both charges, color flux."""
    return (
        H.energy(st),
        H.static_correlation(st),
        H.static_correlation_components(st),
        H.static_dynamical_correlation(st, charge=1),
        H.static_dynamical_correlation(st, charge=2),
        H.color_flux_sq(st),
    )


def _su2(N, eps, mass, g, *, charges=None, sector=(1.0, 1.0), **options):
    """`SU2Gauge1D` with array-valued couplings, so that sectors and positions share one compilation."""
    if charges is not None:
        options |= dict(zip(("n1", "n2"), jnp.asarray(charges, dtype=jnp.int32)))
        options |= dict(zip(("s1", "s2"), jnp.asarray(sector)))
    return SU2Gauge1D(N, jnp.asarray(eps), jnp.asarray(mass), jnp.asarray(g), **options)


def _assert_density_gradient_matches_differences(H, C, rng):
    """Directional derivative of the energy in the density matrix of a number-conserving state."""
    dC = rng.normal(size=C.shape) + 1j * rng.normal(size=C.shape)
    dC = 0.5 * (dC + dC.conj().T)
    step = 1e-5
    up, down = (_su2_energy(H, FermionGaussian.from_density(C + sign * step * dC)) for sign in (1, -1))
    direction = FermionGaussian.from_density(C + dC).Gamma_f - FermionGaussian.from_density(C).Gamma_f
    slope = jnp.sum(_su2_energy_grad(H, FermionGaussian.from_density(C)).Gamma_f * direction).real
    np.testing.assert_allclose(slope, (up - down) / (2 * step), atol=1e-6)


def _ed_fermion_state(Omega_f: np.ndarray, sp: fock.FermionFock, c, cd, *, pure_even: bool = True):
    """Build exact density matrix and Nambu Γ_f for a paired Gaussian state."""
    M = sp.n_modes
    C_ops = c + cd
    K = np.asarray(fock.to_dense(QuadraticFermion(jnp.asarray(Omega_f)), sp))
    ev, V = np.linalg.eigh(0.5 * (K + K.conj().T))
    even_mask = (np.round(np.sum(np.asarray(sp.occupations), axis=1)).astype(int) % 2) == 0
    if pure_even:
        for idx in range(len(ev)):
            psi = V[:, idx]
            if np.linalg.norm(psi[~even_mask]) < 1e-12:
                rho = np.outer(psi, psi.conj())
                break
    else:
        rho = np.asarray(fock.density_matrix(FermionGaussian.thermal(jnp.asarray(Omega_f)), sp))
        psi = None
    Gf = np.array(
        [[np.trace(rho @ C_ops[a] @ C_ops[b].conj().T) for b in range(2 * M)] for a in range(2 * M)]
    )
    return psi, rho, Gf, even_mask


def _ed_slater_state(H_sp: np.ndarray, n_occ: int, sp: fock.FermionFock):
    """Build exact Slater ket, density matrix, and Nambu Γ_f via `gaussianx.fock`."""
    _, U = np.linalg.eigh(0.5 * (H_sp + H_sp.conj().T))
    occ = U[:, :n_occ]
    psi = np.asarray(fock.state_vector(SlaterKet(jnp.asarray(occ)), sp, normalize=True))
    rho = np.outer(psi, psi.conj())
    C = occ.conj() @ occ.T
    st = FermionGaussian.from_density(jnp.asarray(C))
    return psi, rho, st


_N, _COUPLINGS = 3, (1.0, 0.7, 1.15)


@functools.cache
def _random_states_and_ladder_operators():
    """A random paired state and a random Slater state of even number, with their kets, and all ladder operators."""
    M = 2 * _N
    sp = fock.FermionFock(M)
    c, cd = ([np.asarray(x) for x in ops] for ops in sp.fermion_ops())
    rng = np.random.default_rng(303)
    A = rng.normal(size=(M, M)) + 1j * rng.normal(size=(M, M))
    B = rng.normal(size=(M, M)) + 1j * rng.normal(size=(M, M))
    H_sp, D_sp = 0.5 * (A + A.conj().T), 0.5 * (B - B.T)
    Omega_f = np.block([[H_sp, D_sp], [D_sp.conj().T, -H_sp.T]])
    psi_p, _, Gf_p, even = _ed_fermion_state(Omega_f, sp, c, cd, pure_even=True)
    psi_n, _, st_n = _ed_slater_state(H_sp, 2, sp)
    return (FermionGaussian(jnp.asarray(Gf_p)), psi_p), (st_n, psi_n), even, (c, cd)


@functools.cache
def _su2_color_charges_and_hopping():
    """Color charges `Q[a, n]` and the hopping plus staggered mass on the dynamical fermions."""
    N, (eps, mass, _) = _N, _COUPLINGS
    *_, (c, cd) = _random_states_and_ladder_operators()
    red, green = (c[:N], cd[:N]), (c[N:], cd[N:])
    raising = [red[1][n] @ green[0][n] for n in range(N)]
    Q = np.array(
        [
            [0.5 * (S + S.conj().T) for S in raising],
            [-0.5j * (S - S.conj().T) for S in raising],
            [0.5 * (red[1][n] @ red[0][n] - green[1][n] @ green[0][n]) for n in range(N)],
        ]
    )
    H_free = np.zeros_like(Q[0, 0])
    for c_color, cd_color in (red, green):
        for n in range(N):
            H_free += mass * (-1) ** (n + 1) * cd_color[n] @ c_color[n]
        for n in range(N - 1):
            hop = cd_color[n] @ c_color[n + 1]
            H_free += eps * (hop + hop.conj().T)
    return Q, H_free


def _electric_energy(Q, g):
    """Coulomb energy `g^2 / 2 sum K_nm Q[a, n] Q[a, m]` of the open chain."""
    field = np.tensordot(np.asarray(obc_electric_kernel(Q.shape[1])), Q, axes=(1, 1)).swapaxes(0, 1)
    return 0.5 * g**2 * np.einsum("anij,anjk->ik", Q, field, optimize=True)


def test_su2_vacuum_energy_and_flux_vs_ed():
    """Without static charges the energy and the color flux match Fock space for paired and normal states."""
    N, (eps, mass, g) = _N, _COUPLINGS
    paired, normal, *_ = _random_states_and_ladder_operators()
    Q, H_free = _su2_color_charges_and_hopping()
    H_vac_ed = H_free + _electric_energy(Q, g)

    H = _su2(N, eps, mass, g, kernel="obc")
    for state, psi in (paired, normal):
        np.testing.assert_allclose(_su2_energy(H, state), np.vdot(psi, H_vac_ed @ psi).real, atol=1e-11)
        partial = [Q[:, : ell + 1].sum(axis=1) for ell in range(N - 1)]
        flux = [sum(np.linalg.norm(q @ psi) ** 2 for q in charge) for charge in partial]
        np.testing.assert_allclose(jax.jit(H.color_flux_sq)(state), flux, atol=1e-11)


def test_su2_two_charge_energy_and_observables_vs_ed():
    """In all four static-charge sectors the energy matches Fock space, and both evaluation routes agree."""
    N, (eps, mass, g) = _N, _COUPLINGS
    charges = (0, N - 1)
    (st_p, psi_p), (st_n, psi_n), *_ = _random_states_and_ladder_operators()
    # The static charges are spins 1/2 that add to the color charge of their sites.
    Q, H_free = _su2_color_charges_and_hopping()
    spins = fock.SpinFock(2, spin=0.5)
    space = fock.ProductSpace((spins, fock.FermionFock(2 * N)))
    Q = np.array([[np.kron(np.eye(4), q) for q in component] for component in Q])
    for a, component in enumerate(spins.spin_ops()):
        for site, spin in zip(charges, component, strict=True):
            Q[a, site] += np.kron(spin, np.eye(len(H_free)))
    H_full = np.kron(np.eye(4), H_free) + _electric_energy(Q, g)
    H_decoupled = np.asarray(fock.apply_transformation(TwoSpinParityDecoupling(), H_full, space, dagger=True))
    without_field = _su2_energy(_su2(N, eps, mass, 0.0, kernel="obc"), st_p)
    for s1 in (-1.0, 1.0):
        for s2 in (-1.0, 1.0):
            static = np.kron(np.array([1.0, s1]) / np.sqrt(2.0), [1.0, 0.0] if s2 > 0 else [0.0, 1.0])

            def exact(psi):
                ket = np.kron(static, psi)
                return np.vdot(ket, H_decoupled @ ket).real

            general, normal = (
                _su2(N, eps, mass, g, charges=charges, sector=(s1, s2), kernel="obc", normal_only=flag)
                for flag in (False, True)
            )
            paired = _su2_charge_observables(general, st_p)
            np.testing.assert_allclose(paired[0], exact(psi_p), atol=1e-11)
            # Gauss law: the electric energy is the summed color flux.
            np.testing.assert_allclose(0.5 * g**2 * jnp.sum(paired[-1]), paired[0] - without_field, atol=1e-11)

            by_pfaffian = _su2_charge_observables(general, st_n)
            by_determinant = _su2_charge_observables(normal, st_n)
            np.testing.assert_allclose(by_determinant[0], exact(psi_n), atol=1e-11)
            for a, b in zip(by_pfaffian, by_determinant, strict=True):
                np.testing.assert_allclose(a, b, atol=1e-11)


def test_su2_gauss_law_and_gradient_of_the_neutral_kernel():
    """With the symmetric neutral kernel the electric energy is the summed color flux, and AD matches differences."""
    N, eps, mass, g = 3, 1.0, 0.7, 1.15
    rng = np.random.default_rng(303)
    A = rng.normal(size=(2 * N, 2 * N)) + 1j * rng.normal(size=(2 * N, 2 * N))
    _, U = np.linalg.eigh(A + A.conj().T)
    C = jnp.asarray(U[:, :2].conj() @ U[:, :2].T)
    H, H_free = (
        _su2(N, eps, mass, coupling, charges=(0, N - 1), sector=(1.0, -1.0), kernel="neutral_sym", normal_only=True)
        for coupling in (g, 0.0)
    )
    state = FermionGaussian.from_density(C)
    flux = jax.jit(H.color_flux_sq)(state)
    np.testing.assert_allclose(
        0.5 * g**2 * jnp.sum(flux), _su2_energy(H, state) - _su2_energy(H_free, state), atol=1e-11
    )
    _assert_density_gradient_matches_differences(H, C, rng)


def test_su2_iN_sign_of_the_bare_string():
    """On the bare vacuum the string singlet has C2 = -3/4; its sector carries the sign i^N, opposite for N=2 and 4."""
    for N, sector in ((2, (1.0, -1.0)), (4, (-1.0, -1.0))):
        H = _su2(N, 1.0, 1.0, 1.0, charges=(0, N - 1), sector=sector)
        vacuum = lgt.su2_bare_vacuum(N, dtype=jnp.complex128)
        _, total, components, _, _, flux = _su2_charge_observables(H, vacuum)
        np.testing.assert_allclose(components, -0.25, atol=1e-12)
        np.testing.assert_allclose(total, -0.75, atol=1e-12)
        np.testing.assert_allclose(flux, 0.75, atol=1e-12)
        # Reversing only the first parity selects a triplet on the same vacuum.
        triplet = _su2(N, 1.0, 1.0, 1.0, charges=(0, N - 1), sector=(-sector[0], sector[1]))
        _, product, *_ = _su2_charge_observables(triplet, vacuum)
        np.testing.assert_allclose(product, 0.25, atol=1e-12)


def test_su2_broken_string_seed():
    """Each static charge is screened by a local singlet, and the energy stays differentiable where parities vanish."""
    rng = np.random.default_rng(404)
    for (n1, n2), sector in (((1, 2), (-1.0, -1.0)), ((1, 3), (1.0, -1.0))):
        seed = lgt.su2_broken_string_seed(4, n1, n2, s1=sector[0], s2=sector[1])
        H = _su2(4, 1.0, 1.0, 1.0, charges=(n1, n2), sector=sector)
        _, total, _, at_first, at_second, flux = _su2_charge_observables(H, seed)
        np.testing.assert_allclose(total, 0.0, atol=1e-12)
        np.testing.assert_allclose(at_first[:, n1], -0.25, atol=1e-12)
        np.testing.assert_allclose(at_second[:, n2], -0.25, atol=1e-12)
        np.testing.assert_allclose(flux, 0.0, atol=1e-12)
        _assert_density_gradient_matches_differences(H, seed.density_matrix, rng)


def test_u1_string_seed_and_solvers():
    """Verify exact u1_string_seed against Fock-space φ_{n1}† φ_{n2} |vac⟩ and LGT solvers/dynamics."""
    N = 6
    sp = fock.FermionFock(N)
    c_j, cd_j = sp.fermion_ops()
    c, cd = [np.asarray(x) for x in c_j], [np.asarray(x) for x in cd_j]
    rng = np.random.default_rng(19)
    A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    psi_vac, _, st_vac = _ed_slater_state(0.5 * (A + A.conj().T), N // 2, sp)

    n1, n2 = 1, 4
    psi_str = cd[n1] @ c[n2] @ psi_vac
    psi_str /= np.linalg.norm(psi_str)
    rho_str = np.outer(psi_str, psi_str.conj())
    C_ed = np.array([[np.trace(rho_str @ cd[i] @ c[j]) for j in range(N)] for i in range(N)])

    st_str = lgt.u1_string_seed(st_vac, n1, n2)
    np.testing.assert_allclose(st_str.density_matrix, C_ed, atol=1e-13)
    assert bool(st_str.is_pure())
    # A second annihilation at n2 or creation at n1 would give a zero vector.
    with np.testing.assert_raises_regex(ValueError, "is empty"):
        lgt.u1_string_seed(st_str, n1, n2)
    with np.testing.assert_raises_regex(ValueError, "already full"):
        lgt.u1_string_seed(st_str, n1, 0)

    # Solve U(1) ground state and evolve dynamical string — check energy conservation & purity
    H_u1 = Schwinger1D(N, jnp.asarray(1.0), jnp.asarray(0.5), jnp.asarray(1.0), kernel="obc")
    gs = lgt.solve_u1_ground(H_u1, tol=1e-10)
    assert gs.residual <= 1e-10 and gs.aux["purity_error"] < 1e-13
    st0 = lgt.u1_string_seed(gs.value, 1, 4)
    _, (energies, fluxes) = driver.RealTime(H_u1, st0, dt=0.02).trajectory(
        50, lambda s, h, _: (h.energy(s), h.electric_flux(s)), stride=10
    )
    np.testing.assert_allclose(energies, energies[0], atol=1e-10)
    assert fluxes.shape == (6, N - 1)
