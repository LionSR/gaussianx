"""Exact ED and mathematical-contract tests for `gaussianx.models.kondo_parity`."""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx import fock, lattice
from gaussianx.gaussian.fermions import nambu_hamiltonian
from gaussianx.models import cavity_kondo as ck, kondo_parity as kp
from gaussianx.operator import Hubbard, QuadraticFermion
from gaussianx.transformations import TwoSpinParityDecoupling
from gaussianx.vqs import FermionGaussian, SpinSectorSpace


def _build_ed_gaussian(Omega_f: np.ndarray, sp: fock.FermionFock, c, cd, *, pure: bool, excite: bool = False):
    n = sp.n_modes
    C_ops = c + cd
    if not pure:
        rho = np.asarray(fock.density_matrix(FermionGaussian.thermal(jnp.asarray(Omega_f)), sp))
    else:
        K = np.asarray(fock.to_dense(QuadraticFermion(jnp.asarray(Omega_f)), sp))
        _, evecs = np.linalg.eigh(0.5 * (K + K.conj().T))
        psi = evecs[:, 1 if excite else 0]
        rho = np.outer(psi, psi.conj())
    Gamma_f = np.zeros((2 * n, 2 * n), dtype=np.complex128)
    for a in range(2 * n):
        for b in range(2 * n):
            Gamma_f[a, b] = np.trace(rho @ C_ops[a] @ C_ops[b].conj().T)
    return rho, Gamma_f


@jax.jit
def _kondo_observables(H, state):
    """Energy, impurity field response, spin correlations, pairing, number, parity, and total spin."""
    sc = H.spin_correlations(state)
    return dict(
        energy=H.energy(state),
        mz=H.impurity_mz(state),
        chi=jnp.stack((sc.chi_x, sc.chi_y, sc.chi_z)),
        sum_chi=sc.sum_chi,
        pairing=H.pairing_profile(state),
        number=H.bath_number(state),
        parity=H.bath_parity(state),
        spin_squared=H.total_spin_squared(state),
    )


def test_parity_kondo_hamiltonian_and_observables_vs_ed():
    """Energy and observables match Fock space for both parity dressings, real pure and complex thermal baths."""
    L = 3
    n_modes = 2 * L
    dim_b = 1 << n_modes
    I_b = np.eye(dim_b, dtype=np.complex128)
    SX = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    SY = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    SZ = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    I2 = np.eye(2, dtype=np.complex128)

    sp_k = fock.FermionFock(n_modes)
    c_j, cd_j = sp_k.fermion_ops()
    c, cd = [np.asarray(x) for x in c_j], [np.asarray(x) for x in cd_j]
    c_dn, cd_dn = c[:L], cd[:L]
    c_up, cd_up = c[L:], cd[L:]
    N_dn = sum(cd_dn[j] @ c_dn[j] for j in range(L))
    N_up = sum(cd_up[j] @ c_up[j] for j in range(L))
    N_tot = N_dn + N_up

    h_bath = np.array([[-0.3, -1.0, 0.0], [-1.0, 0.2, -0.9], [0.0, -0.9, 0.1]], dtype=np.float64)
    U_attr = 1.8
    Jx, Jy, Jz = 1.2, 0.85, 1.5
    hz = 0.37

    H_bath = np.zeros((dim_b, dim_b), dtype=np.complex128)
    for j in range(L):
        for l in range(L):
            if h_bath[j, l] != 0:
                H_bath += h_bath[j, l] * (cd_dn[j] @ c_dn[l] + cd_up[j] @ c_up[l])
        H_bath -= U_attr * (cd_up[j] @ c_up[j] @ cd_dn[j] @ c_dn[j])

    sx_l = [cd_up[j] @ c_dn[j] + cd_dn[j] @ c_up[j] for j in range(L)]
    sy_l = [-1j * cd_up[j] @ c_dn[j] + 1j * cd_dn[j] @ c_up[j] for j in range(L)]
    sz_l = [cd_up[j] @ c_up[j] - cd_dn[j] @ c_dn[j] for j in range(L)]

    H_full = (
        np.kron(I2, H_bath)
        + 0.25 * Jx * np.kron(SX, sx_l[1])
        + 0.25 * Jy * np.kron(SY, sy_l[1])
        + 0.25 * Jz * np.kron(SZ, sz_l[1])
        - 0.5 * hz * np.kron(SZ, I_b)
    )
    Sx_b, Sy_b, Sz_b = sum(sx_l), sum(sy_l), sum(sz_l)
    S2_full = 0.25 * (
        (np.kron(SX, I_b) + np.kron(I2, Sx_b)) @ (np.kron(SX, I_b) + np.kron(I2, Sx_b))
        + (np.kron(SY, I_b) + np.kron(I2, Sy_b)) @ (np.kron(SY, I_b) + np.kron(I2, Sy_b))
        + (np.kron(SZ, I_b) + np.kron(I2, Sz_b)) @ (np.kron(SZ, I_b) + np.kron(I2, Sz_b))
    )

    P_spin_up = np.asarray(fock.expm_herm(N_up, 1j * np.pi))
    P_global_sc = 0.5 * (1 + 1j) * np.asarray(fock.expm_herm(N_up - N_dn, 0.5j * np.pi)) + 0.5 * (
        1 - 1j
    ) * np.asarray(fock.expm_herm(N_up - N_dn, -0.5j * np.pi))
    P_N_tot = np.asarray(fock.expm_herm(N_tot, 1j * np.pi))

    rng = np.random.default_rng(2026)
    A = rng.normal(size=(n_modes, n_modes)) + 1j * rng.normal(size=(n_modes, n_modes))
    B = rng.normal(size=(n_modes, n_modes)) + 1j * rng.normal(size=(n_modes, n_modes))
    Om_c = np.block([[0.5 * (A + A.conj().T), 0.5 * (B - B.T)], [0.5 * (B - B.T).conj().T, -0.5 * (A + A.conj().T).T]])
    # Real paired states take the SVD route of the twisted overlap.
    Ar = rng.normal(size=(n_modes, n_modes))
    Br = rng.normal(size=(n_modes, n_modes))
    Om_r = np.block([[0.5 * (Ar + Ar.T), 0.5 * (Br - Br.T)], [0.5 * (Br - Br.T).T, -0.5 * (Ar + Ar.T)]])

    plus_x = np.array([1.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
    minus_x = np.array([1.0, -1.0], dtype=np.complex128) / math.sqrt(2.0)

    couplings = dict(Jx=Jx, Jy=Jy, Jz=Jz, contacts=(1,), hz=hz, U_attr=U_attr)
    cases = [
        ("spin_up", P_spin_up, 1.0, plus_x, dict(pure=True, excite=False)),
        ("spin_up", P_spin_up, -1.0, minus_x, dict(pure=True, excite=True)),
        ("global_sc", P_global_sc, -1.0, minus_x, dict(pure=False)),
    ]
    for mode, P_b, s_imp, ket_imp, kind in cases:
        H = kp.ParityKondoHamiltonian.create(jnp.asarray(h_bath), **couplings, sigma_x_imp=s_imp, mode=mode)
        rho_b, Gf = _build_ed_gaussian(Om_r if kind["pure"] else Om_c, sp_k, c, cd, **kind)
        U_P = (np.kron(I2, I_b) + 1j * np.kron(SY, P_b)) / math.sqrt(2.0)
        rho = U_P @ np.kron(np.outer(ket_imp, ket_imp.conj()), rho_b) @ U_P.conj().T
        trace = lambda op: np.sum(rho * op.T)
        expected = dict(
            energy=trace(H_full).real,
            mz=trace(np.kron(SZ, I_b)).real,
            chi=[
                [0.25 * trace(np.kron(S, s_j)).real for s_j in s_bath]
                for S, s_bath in ((SX, sx_l), (SY, sy_l), (SZ, sz_l))
            ],
            pairing=[U_attr * np.trace(rho_b @ c_dn[j] @ c_up[j]) for j in range(L)],
            number=np.trace(rho_b @ N_tot).real,
            parity=np.trace(rho_b @ P_N_tot).real,
            spin_squared=trace(S2_full).real,
        )
        state = FermionGaussian(jnp.asarray(Gf.real if kind["pure"] else Gf))
        obs = _kondo_observables(H, state)
        for name, value in expected.items():
            np.testing.assert_allclose(obs[name], value, atol=1e-11, err_msg=f"{mode}/{s_imp}/{name}")


def test_kondo_exchange_on_a_basis_site():
    bath = lattice.Lattice.from_unit_cell([[1.0]], (2,), basis=[[0.0], [0.5]])
    site = bath.site_index((1,), basis=0)
    H = kp.sc_kondo_lattice(bath, U=0.0, J=1.2, impurity=site)

    def energy(j, sign):
        # A localized electron in the parity frame. At the impurity the
        # two spinors give the singlet and a triplet component.
        orbital = jnp.zeros(8).at[j].set(1).at[4 + j].set(sign)
        return FermionGaussian.from_density(jnp.outer(orbital, orbital) / 2).expect(H)

    np.testing.assert_allclose(
        [energy(2, -1), energy(2, 1), energy(3, -1)], [-0.9, 0.3, 0.0], atol=1e-14
    )


@jax.jit
def _two_impurity_observables(H, state):
    """Energy, correlations of the impurities with each other and of the first one with the bath, and pairing."""
    chi = H.spin_correlations(state)
    return H.energy(state), H.impurity_correlation(state), jnp.stack(chi[:3]), H.pairing_profile(state)


def test_two_impurity_kondo_and_observables_vs_ed():
    """All four sectors match Fock space for paired baths, and states of total spin zero lie only in (-1, -1)."""
    L, sites, J, U_attr = 3, (0, 2), 0.9, 1.4
    h_bath = jnp.array([[-0.3, -1.0, 0.0], [-1.0, 0.2, -0.9], [0.0, -0.9, 0.1]])
    space = fock.FermionFock(2 * L)
    even = np.asarray(space.occupations).sum(axis=1) % 2 == 0
    # Spin operators with the component on the first axis and the site or the impurity on the second one.
    s = np.array(space.spin_ops())
    S = np.array(fock.SpinFock(2, spin=0.5).spin_ops())
    R_x, _, R_z = (np.asarray(fock.expm_herm(component.sum(axis=0), 1j * np.pi)) for component in s)
    one = np.eye(4 * space.dim)
    U = (one + 4j * np.kron(S[1, 0] @ S[2, 1], R_z)) @ (one + 2j * np.kron(S[1, 1], R_x)) / 2.0

    H_full = np.kron(np.eye(4), fock.to_dense(Hubbard(h_bath, -U_attr), space))
    H_full = H_full + J * sum(np.kron(S[a, i], s[a, j]) for a in range(3) for i, j in enumerate(sites))
    total = [np.kron(S[a].sum(axis=0), np.eye(space.dim)) + np.kron(np.eye(4), s[a].sum(axis=0)) for a in range(3)]
    spin_squared = U.conj().T @ sum(x @ x for x in total) @ U

    rng = np.random.default_rng(1805)
    A, B = rng.normal(size=(2, 2 * L, 2 * L)) + 1j * rng.normal(size=(2, 2 * L, 2 * L))
    random = nambu_hamiltonian(jnp.asarray(A + A.conj().T), jnp.asarray(B - B.T))
    # The ground state of the pairing Hamiltonian has odd parity in the stronger field, unlike the start.
    starts = [kp.two_impurity_kondo_seed(h_bath, sites, delta0=0.5, zeeman=zeeman) for zeeman in (0.3, 2.0)]
    states = [*starts, FermionGaussian.ground_state_bdg(random)]
    c, _ = space.fermion_ops()
    for s1 in (-1.0, 1.0):
        for s2 in (-1.0, 1.0):
            impurities = np.kron([1.0, s1], [1.0, 0.0] if s2 > 0 else [0.0, 1.0]) / np.sqrt(2.0)
            sector = np.kron(impurities[:, None], np.eye(space.dim)[:, even])
            spins = np.linalg.eigvalsh(sector.T @ spin_squared @ sector)
            assert set(np.round(spins, 6)) == ({0.0, 6.0} if s1 == s2 == -1 else {2.0, 6.0})

            H = kp.TwoImpurityKondoHamiltonian(h_bath, sites, J, U_attr, TwoSpinParityDecoupling(s1, s2))
            for state in states:
                psi = np.asarray(fock.state_vector(state, space))
                np.testing.assert_allclose(psi[~even], 0.0, atol=1e-13)
                ket = U @ np.kron(impurities, psi)
                table = ket.reshape(4, -1)
                expected = (
                    np.vdot(ket, H_full @ ket).real,
                    np.einsum("ix,aij,ajk,kx->", table.conj(), S[:, 0], S[:, 1], table).real,
                    np.einsum("ix,aij,alxy,jy->al", table.conj(), S[:, 0], s, table).real,
                    [U_attr * np.vdot(psi, c[j] @ c[L + j] @ psi) for j in range(L)],
                )
                for value, exact in zip(_two_impurity_observables(H, state), expected, strict=True):
                    np.testing.assert_allclose(value, exact, atol=1e-11)


def test_sc_kondo_bcs_seeds_and_parity_sectors():
    """`2501.05562`: the even sector holds a doublet and the odd sector a singlet, which wins at strong coupling."""
    N, U = 3, 2.0
    H = kp.sc_kondo_chain(N, U, J=3.0)
    energies = []
    seeds = kp.bcs_parity_seeds(H.h_bath, U, N // 2, pi_shift_even=False, pi_shift_odd=True)
    for seed, parity, spin_squared in zip(seeds, (1.0, -1.0), (0.75, 0.0), strict=True):
        res = kp.solve_parity_ground(H, seed, dt=0.05, tol=1e-8, max_steps=2000)
        # The relaxed doublet admits a small S=3/2 admixture (`2501.05562` App. B.2).
        for state, atol in ((seed, 1e-10), (res.value, 5e-3)):
            obs = _kondo_observables(H, state)
            np.testing.assert_allclose(obs["parity"], parity, atol=1e-10)
            np.testing.assert_allclose(obs["number"], float(N), atol=1e-8)
            np.testing.assert_allclose(obs["spin_squared"], spin_squared, atol=atol)
        energies.append(float(obs["energy"]))
    np.testing.assert_allclose(obs["sum_chi"], -0.75, atol=2e-3)
    assert energies[1] < energies[0]


@jax.jit
def _anderson_observables(H, state):
    """Energy, impurity occupation and magnetization, and spin correlations."""
    sc = H.spin_correlations(state)
    return H.energy(state), H.impurity_occupancy(state), H.impurity_mz(state), jnp.stack((sc.chi_x, sc.chi_y, sc.chi_z))


def test_anderson_parity_hamiltonian_and_observables_vs_ed():
    """Energy, occupation, magnetization, and spin correlations match Fock space for both global parities."""
    L = 2
    n_m = 1 + 2 * L
    sp_a = fock.FermionFock(n_m)
    c_j, cd_j = sp_a.fermion_ops()
    c, cd = [np.asarray(x) for x in c_j], [np.asarray(x) for x in cd_j]
    f, fd = c[0], cd[0]
    b_dn, bd_dn = c[1 : 1 + L], cd[1 : 1 + L]
    b_up, bd_up = c[1 + L :], cd[1 + L :]
    dim = sp_a.dim
    I_t = np.eye(dim, dtype=np.complex128)
    P_z = np.asarray(fock.expm_herm(sum(bd_up[j] @ b_up[j] for j in range(L)), 1j * np.pi))

    eps_d, U, V, hz = -0.45, 1.1, 0.35, 0.18
    h_b = np.array([[0.05, -1.0], [-1.0, -0.05]], dtype=np.float64)

    rng = np.random.default_rng(1904)
    A = rng.normal(size=(n_m, n_m))
    B = rng.normal(size=(n_m, n_m))
    Om_r = np.block([[0.5 * (A + A.T), 0.5 * (B - B.T)], [0.5 * (B - B.T).T, -0.5 * (A + A.T)]])
    rho, Gf = _build_ed_gaussian(Om_r, sp_a, c, cd, pure=True, excite=False)
    st = FermionGaussian(jnp.asarray(Gf.real))

    for gamma in (+1.0, -1.0):
        H_and = kp.AndersonParityHamiltonian.create(
            jnp.asarray(h_b), eps_d=eps_d, U=U, V=V, hz=hz, gamma=gamma
        )
        H2 = (
            eps_d * I_t
            + 0.5 * U * (fd @ f)
            + (eps_d + 0.5 * U) * gamma * (P_z @ fd @ f)
            - hz * gamma * (P_z @ (I_t - fd @ f))
        )
        for i in range(L):
            for j in range(L):
                H2 += h_b[i, j] * (bd_dn[i] @ b_dn[j] + bd_up[i] @ b_up[j])
        H_V_half = 0.5 * V * (
            bd_up[0] @ (fd + f)
            + gamma * bd_dn[0] @ (fd - f)
            - P_z @ (gamma * bd_up[0] + bd_dn[0]) @ (fd + f)
        )
        H2 += H_V_half + H_V_half.conj().T

        energy, n_d, m_z, chi = _anderson_observables(H_and, st)
        np.testing.assert_allclose(energy, np.trace(rho @ H2).real, atol=1e-11)
        np.testing.assert_allclose(n_d, (1.0 + gamma * np.trace(rho @ P_z @ fd @ f)).real, atol=1e-11)
        np.testing.assert_allclose(m_z, (gamma * np.trace(rho @ P_z @ (I_t - fd @ f))).real, atol=1e-11)
        P_s = I_t - fd @ f
        for j in range(L):
            sx_j = bd_up[j] @ b_dn[j] + bd_dn[j] @ b_up[j]
            sy_j = -1j * bd_up[j] @ b_dn[j] + 1j * bd_dn[j] @ b_up[j]
            sz_j = bd_up[j] @ b_up[j] - bd_dn[j] @ b_dn[j]
            expected = (
                0.25 * gamma * np.trace(rho @ P_s @ sx_j).real,
                (-0.25j * np.trace(rho @ P_z @ P_s @ sy_j)).real,
                0.25 * gamma * np.trace(rho @ P_z @ P_s @ sz_j).real,
            )
            np.testing.assert_allclose(chi[:, j], expected, atol=1e-11)


def test_anderson_ground_state_is_a_kondo_singlet():
    """At the symmetric point the relaxed impurity is singly occupied, unpolarized, and spin-isotropic."""
    H = kp.anderson_chain(N_bath=5, eps_d=-0.5, U=1.0, V=0.4, gamma=1.0)
    seed = kp.anderson_seed(H.h_bath, f_occ=0.0, gamma=1.0)
    res = kp.solve_parity_ground(H, seed, dt=0.1, tol=1e-9, max_steps=2000)
    _, n_d, m_z, chi = _anderson_observables(H, res.value)
    np.testing.assert_allclose(n_d, 1.0, atol=1e-6)
    np.testing.assert_allclose(m_z, 0.0, atol=1e-7)
    np.testing.assert_allclose(chi[1], chi[2], atol=1e-8)
    np.testing.assert_allclose(chi[0], chi[1], atol=2e-3)


def test_bethe_ansatz_magnetization_continuity_and_limits():
    """Verify Andrei–Lowenstein Bethe Ansatz low-field slope 1/4, branch continuity, and anchors."""
    xc = math.sqrt(8.0 / (math.pi * math.e))
    # Continuity across x_c:
    m_left = kp.bethe_ansatz_magnetization(xc - 1e-10)
    m_right = kp.bethe_ansatz_magnetization(xc + 1e-10)
    np.testing.assert_allclose(m_left, m_right, atol=1e-9)
    # Low-field susceptibility dm/d(h/T_K)|_0 = 1/4:
    m_small = kp.bethe_ansatz_magnetization(1e-5)
    np.testing.assert_allclose(m_small / 1e-5, 0.25, rtol=1e-9)
    # Published 1802.03861 Fig. 5 anchors:
    assert 0.19 < kp.bethe_ansatz_magnetization(1.0) < 0.205
    assert 0.31 < kp.bethe_ansatz_magnetization(3.0) < 0.325
    assert kp.bethe_ansatz_magnetization(100.0) > 0.42


def test_anderson_parity_spin_symmetric_singlet_projection():
    """`spin_symmetric=True` keeps m_z = 0, leaves n_d free, and reaches the exact singlet energy closely."""
    with pytest.raises(ValueError, match="hz"):
        kp.anderson_chain(N_bath=5, eps_d=-0.5, U=1.0, V=0.2, hz=0.1, spin_symmetric=True)

    L_bath = 5
    n_sites = 1 + L_bath
    sector = SpinSectorSpace.create(n_sites, 3, 3)
    occupations = np.asarray(fock.FermionFock.from_spin_sector(sector).occupations)
    n_d = occupations[:, 0] + occupations[:, n_sites]
    # Mixed valence off the symmetric point, and a nearly empty Hubbard shell that fills doubly.
    for eps_d, U, V, f_occ in ((-0.35, 1.0, 0.3, 0.0), (-0.5, 0.05, 0.2, 1.0)):
        hopping = np.diag([V] + [-1.0] * (n_sites - 2), 1)
        hopping = jnp.asarray(hopping + hopping.T).at[0, 0].set(eps_d)
        onsite = jnp.zeros(n_sites).at[0].set(U)
        E_ed, psi = fock.ground_state(fock.compile_operator(Hubbard(hopping, onsite), sector))

        H = kp.anderson_chain(L_bath, eps_d=eps_d, U=U, V=V, gamma=1.0, spin_symmetric=True)
        seed = kp.anderson_seed(H.h_bath, f_occ=f_occ, gamma=1.0)
        res = kp.solve_parity_ground(H, seed, dt=0.1, tol=1e-9, max_steps=600)
        energy, occupation, m_z, _ = _anderson_observables(H, res.value)
        assert abs(float(m_z)) < 1e-12
        assert -1e-9 < float(energy - E_ed) < 1e-2
        np.testing.assert_allclose(occupation, np.sum(np.abs(np.asarray(psi)) ** 2 * n_d), atol=2e-2)
        assert abs(float(occupation) - 1.0) > 0.05


@pytest.mark.parametrize("n_pair", [2, 3])
def test_singlet_seeds_are_singlets_in_both_parity_sectors(n_pair):
    """The relative spin sign follows the parity of the pairs; the wrong one gives a stationary triplet."""
    M, parity = 2 * n_pair + 1, (-1.0) ** n_pair
    chain = lattice.open_chain_hopping(M, t=1.0)
    for state, sigma_x in (kp.kondo_singlet_seed(chain), ck.singlet_orbital_seed(M // 2, n_pair)):
        assert sigma_x == parity
        H = kp.ParityKondoHamiltonian.create(chain, Jx=1.0, Jy=1.0, Jz=1.0, sigma_x_imp=sigma_x)
        np.testing.assert_allclose(H.total_spin_squared(state), 0.0, atol=1e-12)

    leads, sigma_x = kp.two_lead_singlet_seed(M)
    junction = kp.two_lead_kondo_chain(M, 1.0, 1.0, sigma_x_imp=sigma_x)
    np.testing.assert_allclose(junction.total_spin_squared(leads), 0.0, atol=1e-12)
    np.testing.assert_allclose(junction.bath_number(leads), 2 * M - 1, atol=1e-12)

    H = kp.anderson_chain(N_bath=M, eps_d=-4.0, U=8.0, V=1.2, gamma=parity)
    seed = kp.anderson_seed(H.h_bath, gamma=parity, mix_eps=0.0)
    np.testing.assert_allclose(H.spin_correlations(seed).sum_chi, -0.75, atol=1e-12)


def test_lbfgs_matches_rk4():
    """Verify L-BFGS matches the RK4 imaginary-time flow to <1e-10 on folded Kondo L=4."""
    H = kp.folded_kondo_chain(4, 2.0, 2.0)
    seed, sx = kp.kondo_singlet_seed(H.h_bath, theta=0.2 * math.pi)
    H = kp.folded_kondo_chain(4, 2.0, 2.0, sigma_x_imp=sx)
    r_opt = kp.solve_parity_ground(H, seed, dt=0.05, tol=1e-9, max_steps=400, method="lbfgs")
    r_rk = kp.solve_parity_ground(H, seed, dt=0.05, tol=1e-9, max_steps=1200, method="rk4")
    obs_opt, obs_rk = _kondo_observables(H, r_opt.value), _kondo_observables(H, r_rk.value)
    np.testing.assert_allclose(obs_opt["energy"], obs_rk["energy"], atol=1e-10)
    np.testing.assert_allclose(obs_opt["mz"], obs_rk["mz"], atol=1e-6)


@functools.cache
def _d4_and_full_lattice():
    params = dict(U=2.0, J=3.0, hz=0.4)
    return kp.sc_kondo_square_2d_d4(5, **params), kp.sc_kondo_square_2d(5, 5, **params)


@jax.jit
def _imaginary_and_real_time_flows(H, state):
    return state.imaginary_time_rhs(H), state.real_time_rhs(H)


def test_d4_observables_match_unreduced_square_lattice():
    """On 5x5 sites, where all five irreps occur, the D4 blocks reproduce every observable."""
    H_d4, H_full = _d4_and_full_lattice()
    geom = H_d4.geometry
    assert geom.irrep_names == ("A1", "A2", "B1", "B2", "Ex")

    @jax.jit
    def reduced_observables(state):
        sc = H_d4.spin_correlations(state)
        grids = (H_d4.pairing_profile(state), sc.chi_x, sc.chi_y, sc.chi_z)
        return (
            (H_d4.energy(state), H_d4.impurity_mz(state), H_d4.bath_number(state), H_d4.bath_parity(state), sc.sum_chi),
            [geom.orbit_to_grid(grid).reshape(-1) for grid in grids],
        )

    for state in kp.d4_bcs_parity_seeds(H_d4):
        full = geom.expand_state(state)
        for a, b in zip(geom.project_state(full).blocks, state.blocks, strict=True):
            np.testing.assert_allclose(a, b, atol=1e-13)
        scalars, grids = reduced_observables(state)
        obs = _kondo_observables(H_full, full)
        np.testing.assert_allclose(
            scalars, [obs[k] for k in ("energy", "mz", "number", "parity", "sum_chi")], atol=1e-11
        )
        np.testing.assert_allclose(grids[0], obs["pairing"], atol=1e-11)
        np.testing.assert_allclose(grids[1:], obs["chi"], atol=1e-11)

        offset = np.arange(5) - 2
        radius = kp.kondo_cloud_radius(sum(obs["chi"]), np.add.outer(offset**2, offset**2).reshape(-1))
        chi = H_d4.spin_correlations(state).chi
        np.testing.assert_allclose(kp.kondo_cloud_radius(chi, geom.r2_orb, geom.w_orb), radius, atol=1e-11)
    assert math.isnan(kp.kondo_cloud_radius(np.zeros(3), np.arange(3)))


def test_d4_flows_match_unreduced_square_lattice():
    """The reduced imaginary- and real-time velocities expand to those of the full lattice."""
    H_d4, H_full = _d4_and_full_lattice()
    geom = H_d4.geometry
    state, _ = kp.d4_bcs_parity_seeds(H_d4)
    reduced_flows = _imaginary_and_real_time_flows(H_d4, state)
    full_flows = _imaginary_and_real_time_flows(H_full, geom.expand_state(state))
    for reduced, full in zip(reduced_flows, full_flows, strict=True):
        np.testing.assert_allclose(geom.expand_state(reduced).Gamma_f, full.Gamma_f, atol=1e-11)
        assert float(jnp.max(jnp.abs(full.Gamma_f))) > 1e-2


def test_d4_ground_state_is_stationary_on_the_full_lattice():
    """The reduced solver converges to a stationary point of the unreduced Hamiltonian."""
    H_d4, H_full = _d4_and_full_lattice()
    seed, _ = kp.d4_bcs_parity_seeds(H_d4)
    res = kp.solve_parity_ground(H_d4, seed, dt=0.05, tol=1e-8, max_steps=600)
    flow, _ = _imaginary_and_real_time_flows(H_full, H_d4.geometry.expand_state(res.value))
    np.testing.assert_allclose(flow.Gamma_f, 0.0, atol=1e-6)


def test_d4_reduction_drops_the_empty_irrep_on_3x3():
    """Three by three sites carry no A2 orbital; the remaining blocks still give the full energy."""
    H_d4 = kp.sc_kondo_square_2d_d4(3, U=2.0, J=2.5)
    geom = H_d4.geometry
    assert "A2" not in geom.irrep_names
    assert sum(m * int(d) for m, d in zip(geom.block_sizes, geom.multiplicities)) == 9
    state, _ = kp.d4_bcs_parity_seeds(H_d4)
    H_full = kp.sc_kondo_square_2d(3, 3, U=2.0, J=2.5)
    np.testing.assert_allclose(
        jax.jit(H_d4.energy)(state), jax.jit(H_full.energy)(geom.expand_state(state)), atol=1e-11
    )


def test_d4_sc_bulk_gap_solves_unreduced_bdg_gap_equation():
    """The orbit-resolved bulk gap is a fixed point of the BdG gap equation on the full lattice."""
    from gaussianx import lattice
    from gaussianx.observable.mean_field import bdg_gap_step

    with jax.enable_x64():
        L, U = 3, 2.0
        geom = kp.build_d4_square_geometry(L)
        d_orb = kp.d4_sc_bulk_gap(geom, U).value
        assert d_orb.shape == (geom.n_orb,) and np.all(d_orb > 0.1)
        h1 = lattice.open_chain_hopping(L)
        eye = jnp.eye(L)
        h_full = jnp.kron(h1, eye) + jnp.kron(eye, h1)
        d_site = jnp.asarray(geom.orbit_to_grid(jnp.asarray(d_orb))).reshape(-1)
        np.testing.assert_allclose(bdg_gap_step(h_full, d_site, jnp.asarray(U)), d_site, atol=1e-9)
        np.testing.assert_array_equal(kp.d4_sc_bulk_gap(geom, U).checked().value, d_orb)
        with pytest.raises(RuntimeError):
            kp.d4_sc_bulk_gap(geom, U, n_iter=2).checked()


@pytest.mark.parametrize("L", [5, 17])
def test_bcs_gap_profile_matches_d4_reduced_gap_on_full_lattice(L):
    """The unreduced gap profile (289 sites at L = 17) equals the D4 orbit gap lifted to the grid."""
    from gaussianx import lattice

    with jax.enable_x64():
        U = 2.0
        h1 = lattice.open_chain_hopping(L)
        eye = jnp.eye(L)
        h_full = jnp.kron(h1, eye) + jnp.kron(eye, h1)
        d_full = kp.bcs_gap_profile(h_full + 0.5 * U * jnp.eye(L * L), U)
        geom = kp.build_d4_square_geometry(L)
        d_d4 = geom.orbit_to_grid(jnp.asarray(kp.d4_sc_bulk_gap(geom, U).value))
        np.testing.assert_allclose(np.asarray(d_full), np.asarray(d_d4).reshape(-1), atol=1e-8)
        assert float(jnp.min(d_full)) > 0.1
        with pytest.raises(RuntimeError, match="residual"):
            kp.bcs_gap_profile(h_full + 0.5 * U * jnp.eye(L * L), U, tol=0.0, max_steps=2)


def test_fixed_parity_matches_both_twists_on_a_parity_sector():
    """In a fixed bath-parity sector one twist reproduces the observables and the flow of both twists."""
    N = 5
    H_both = kp.sc_kondo_chain(N, U=2.0, J=3.0, hz=0.25)
    seeds = kp.bcs_parity_seeds(H_both.h_bath, 2.0, N // 2)

    # A number-conserving rotation makes the states complex and keeps their parity.
    rng = np.random.default_rng(202605)
    K = rng.normal(scale=0.12, size=(2 * N, 2 * N)) + 1j * rng.normal(scale=0.12, size=(2 * N, 2 * N))
    K = 0.5 * (K + K.conj().T)
    generator = np.kron(np.diag([1.0, 0.0]), K) - np.kron(np.diag([0.0, 1.0]), K.T)
    rotation = jax.scipy.linalg.expm(jnp.asarray(-1j * generator))

    @jax.jit
    def measure(H, state):
        sc = H.spin_correlations(state)
        return H.energy(state), H.impurity_mz(state), sc.chi_x, sc.chi_y, sc.chi_z, state.real_time_rhs(H).Gamma_f

    for parity, seed in zip((1, -1), seeds, strict=True):
        state = FermionGaussian(rotation @ seed.Gamma_f @ rotation.conj().T)
        H_fixed = kp.sc_kondo_chain(N, U=2.0, J=3.0, hz=0.25, fixed_parity=parity)
        for got, want in zip(measure(H_fixed, state), measure(H_both, state), strict=True):
            np.testing.assert_allclose(got, want, atol=1e-11)


def test_bcs_only_drops_hartree_fock_terms():
    """`bcs_only=True` removes the Hartree-Fock contraction and the -U/2 chemical potential."""
    N, U = 5, 2.0
    H, H_mu0, H_bcs = (
        kp.sc_kondo_chain(N, U=U, J=3.0, hz=0.25, **options) for options in ({}, dict(mu=0.0), dict(bcs_only=True))
    )
    state, _ = kp.bcs_parity_seeds(H.h_bath, U, N // 2)
    density = state.Gamma_f[2 * N :, 2 * N :]
    rho_dn, rho_up, rho_du = jnp.diag(density[:N, :N]), jnp.diag(density[N:, N:]), jnp.diag(density[:N, N:])
    hartree_fock = -U * jnp.sum(rho_dn * rho_up - jnp.abs(rho_du) ** 2)
    shift = 0.5 * U * jnp.sum(rho_dn + rho_up)
    np.testing.assert_allclose(H_mu0.energy(state) - H_bcs.energy(state), hartree_fock, atol=1e-11)
    np.testing.assert_allclose(H.energy(state) - H_bcs.energy(state), shift + hartree_fock, atol=1e-11)
