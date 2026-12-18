"""Exact ED & variational tests for 1+1D U(1) Schwinger & SU(2) LGT (`SU2Gauge1D`, `models.lgt`)."""

import numpy as np
import jax
import jax.numpy as jnp

from gaussianx import fock
from gaussianx.models import lgt
from gaussianx.models.lgt import su2_two_charge_dense_check
from gaussianx.operator import QuadraticFermion, SU2Gauge1D, Schwinger1D
from gaussianx.transformations.gauge_1d import obc_electric_kernel
from gaussianx.vqs import FermionGaussian, SlaterKet
import pytest


@jax.jit
def _eval_su2_vac(H: SU2Gauge1D, st: FermionGaussian):
    return H.energy(st), H.color_flux_sq(st)


@jax.jit
def _eval_su2_energy(H: SU2Gauge1D, st: FermionGaussian):
    return H.energy(st)


@jax.jit
def _eval_su2_energy_and_flux(H: SU2Gauge1D, st: FermionGaussian):
    return H.energy(st), H.color_flux_sq(st)


@jax.jit
def _eval_su2_two_charge_full(H: SU2Gauge1D, st: FermionGaussian):
    return (
        H.energy(st),
        H.static_correlation(st),
        H.static_dynamical_correlation(st, charge=1),
        H.static_dynamical_correlation(st, charge=2),
        H.color_flux_sq(st),
    )


@jax.jit
def _eval_su2_singlet(H: SU2Gauge1D, st: FermionGaussian):
    return (
        H.static_correlation_components(st),
        H.static_correlation(st),
        H.color_flux_sq(st),
    )


@jax.jit
def _eval_su2_broken(H: SU2Gauge1D, st: FermionGaussian):
    return (
        H.static_correlation(st),
        H.static_dynamical_correlation(st, charge=1),
        H.static_dynamical_correlation(st, charge=2),
        H.color_flux_sq(st),
    )


@jax.jit
def _su2_pf_energy(H: SU2Gauge1D, G: jax.Array):
    return H.energy(FermionGaussian(G))


@jax.jit
def _su2_pf_grad(H: SU2Gauge1D, G: jax.Array):
    return jax.grad(lambda G_: H.energy(FermionGaussian(G_)))(G)


@jax.jit
def _su2_nm_energy(H: SU2Gauge1D, C: jax.Array):
    return H.energy(FermionGaussian.from_density(C))


@jax.jit
def _su2_nm_grad(H: SU2Gauge1D, C: jax.Array):
    return jax.grad(lambda C_: H.energy(FermionGaussian.from_density(C_)))(C)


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


@pytest.mark.slow
def test_su2_two_charge_energy_observables_and_grad_vs_ed():
    """Verify SU2Gauge1D (vacuum + all 4 H_2 sectors, paired & normal) against dense ED at N=2, 3."""
    eps, mass, g_val = 1.0, 0.7, 1.15
    for N in (2, 3):
        M = 2 * N
        sp = fock.FermionFock(M)
        c_j, cd_j = sp.fermion_ops()
        c, cd = [np.asarray(x) for x in c_j], [np.asarray(x) for x in cd_j]
        K = np.asarray(obc_electric_kernel(N))
        n1, n2 = 0, N - 1
        ed = su2_two_charge_dense_check(N, K, eps=eps, mass=mass, g=g_val, n1=n1, n2=n2)

        # Build exact vacuum H_Θ in Fock space (no static charges)
        c_r, cd_r = c[:N], cd[:N]
        c_g, cd_g = c[N:], cd[N:]
        Qx = [0.5 * (cd_r[n] @ c_g[n] + cd_g[n] @ c_r[n]) for n in range(N)]
        Qy = [0.5 * (-1j * cd_r[n] @ c_g[n] + 1j * cd_g[n] @ c_r[n]) for n in range(N)]
        Qz = [0.5 * (cd_r[n] @ c_r[n] - cd_g[n] @ c_g[n]) for n in range(N)]
        Q_vec = [Qx, Qy, Qz]
        dim_f = 1 << M
        H_vac_ed = np.zeros((dim_f, dim_f), dtype=np.complex128)
        for n in range(N - 1):
            H_vac_ed += eps * (
                cd_r[n] @ c_r[n + 1] + cd_r[n + 1] @ c_r[n] + cd_g[n] @ c_g[n + 1] + cd_g[n + 1] @ c_g[n]
            )
        for n in range(N):
            H_vac_ed += mass * ((-1) ** (n + 1)) * (cd_r[n] @ c_r[n] + cd_g[n] @ c_g[n])
        for a in range(3):
            for n in range(N):
                for m in range(N):
                    if K[n, m] != 0.0:
                        H_vac_ed += 0.5 * (g_val**2) * K[n, m] * (Q_vec[a][n] @ Q_vec[a][m])

        rng = np.random.default_rng(300 + N)
        A = rng.normal(size=(M, M)) + 1j * rng.normal(size=(M, M))
        B = rng.normal(size=(M, M)) + 1j * rng.normal(size=(M, M))
        H_sp = 0.5 * (A + A.conj().T)
        D_sp = 0.5 * (B - B.T)
        Omega_f = np.block([[H_sp, D_sp], [D_sp.conj().T, -H_sp.T]])

        # 1. Pure paired even-N state (tests general normal_only=False Pfaffian path)
        psi_p, rho_p, Gf_p, even_mask = _ed_fermion_state(Omega_f, sp, c, cd, pure_even=True)
        st_p = FermionGaussian(jnp.asarray(Gf_p))

        # 2. Pure normal Slater state with even N_occ = 2 (tests BOTH normal_only=False and True!)
        psi_n, rho_n, st_n = _ed_slater_state(H_sp, 2, sp)

        # Vacuum check (both paired & normal)
        H_vac = SU2Gauge1D(N, jnp.asarray(eps), jnp.asarray(mass), jnp.asarray(g_val), kernel="obc")
        H_vac_n = SU2Gauge1D(
            N, jnp.asarray(eps), jnp.asarray(mass), jnp.asarray(g_val), kernel="obc", normal_only=True
        )
        e_vac_p, flux_p = _eval_su2_vac(H_vac, st_p)
        np.testing.assert_allclose(e_vac_p, np.trace(rho_p @ H_vac_ed).real, atol=1e-12)
        np.testing.assert_allclose(_eval_su2_energy(H_vac, st_n), np.trace(rho_n @ H_vac_ed).real, atol=1e-12)
        np.testing.assert_allclose(_eval_su2_energy(H_vac_n, st_n), np.trace(rho_n @ H_vac_ed).real, atol=1e-12)

        # Exact link flux check on vacuum
        for ell in range(N - 1):
            L2_ed = sum(sum(Q_vec[a][j] for j in range(ell + 1)) @ sum(Q_vec[a][j] for j in range(ell + 1)) for a in range(3))
            np.testing.assert_allclose(flux_p[ell], np.trace(rho_p @ L2_ed).real, atol=1e-12)

        H_kin_mass = SU2Gauge1D(N, jnp.asarray(eps), jnp.asarray(mass), jnp.asarray(0.0), kernel="obc")
        e_kin_mass_p = float(_eval_su2_energy(H_kin_mass, st_p))
        e_kin_mass_n = float(_eval_su2_energy(H_kin_mass, st_n))
        n1_arr, n2_arr = jnp.asarray(n1, dtype=jnp.int32), jnp.asarray(n2, dtype=jnp.int32)

        # Two-static-charge check across ALL 4 (s1, s2) sectors!
        for s1 in (-1.0, 1.0):
            v1 = np.array([1.0, s1], dtype=np.complex128) / np.sqrt(2.0)
            for s2 in (-1.0, 1.0):
                v2 = np.array([1.0, 0.0] if s2 > 0 else [0.0, 1.0], dtype=np.complex128)
                v_spin = np.kron(v1, v2)

                H2_pf = SU2Gauge1D(
                    N, jnp.asarray(eps), jnp.asarray(mass), jnp.asarray(g_val),
                    n1=n1_arr, n2=n2_arr, s1=jnp.asarray(s1), s2=jnp.asarray(s2), kernel="obc", normal_only=False
                )
                H2_nm = SU2Gauge1D(
                    N, jnp.asarray(eps), jnp.asarray(mass), jnp.asarray(g_val),
                    n1=n1_arr, n2=n2_arr, s1=jnp.asarray(s1), s2=jnp.asarray(s2), kernel="obc", normal_only=True
                )

                # Paired state vs exact transformed Hamiltonian
                psi_tot_p = np.kron(v_spin, psi_p[even_mask])
                e_ed_p = float(np.vdot(psi_tot_p, ed["H_transformed_even"] @ psi_tot_p).real)
                e_pf_p, flux_pf_p = _eval_su2_energy_and_flux(H2_pf, st_p)
                np.testing.assert_allclose(e_pf_p, e_ed_p, atol=1e-12)

                # Normal state: BOTH normal_only=False and normal_only=True match ED!
                psi_tot_n = np.kron(v_spin, psi_n[even_mask])
                e_ed_n = float(np.vdot(psi_tot_n, ed["H_transformed_even"] @ psi_tot_n).real)
                e_pf_n, sc_pf_n, cdyn1_pf_n, cdyn2_pf_n, flux_pf_n = _eval_su2_two_charge_full(H2_pf, st_n)
                e_nm_n, sc_nm_n, cdyn1_nm_n, cdyn2_nm_n, flux_nm_n = _eval_su2_two_charge_full(H2_nm, st_n)
                np.testing.assert_allclose(e_pf_n, e_ed_n, atol=1e-12)
                np.testing.assert_allclose(e_nm_n, e_ed_n, atol=1e-12)

                # Observables match between paired Pfaffian and normal SVD paths!
                np.testing.assert_allclose(sc_pf_n, sc_nm_n, atol=1e-12)
                np.testing.assert_allclose(cdyn1_pf_n, cdyn1_nm_n, atol=1e-12)
                np.testing.assert_allclose(cdyn2_pf_n, cdyn2_nm_n, atol=1e-12)
                np.testing.assert_allclose(flux_pf_n, flux_nm_n, atol=1e-12)

                # Exact Gauss-law electric energy identity for BOTH obc and neutral_sym kernels!
                e_elec_pf = float(e_pf_p) - e_kin_mass_p
                np.testing.assert_allclose(0.5 * (g_val**2) * jnp.sum(flux_pf_p), e_elec_pf, atol=1e-12)

                H2_sym = SU2Gauge1D(
                    N, jnp.asarray(eps), jnp.asarray(mass), jnp.asarray(g_val),
                    n1=n1_arr, n2=n2_arr, s1=jnp.asarray(s1), s2=jnp.asarray(s2), kernel="neutral_sym", normal_only=True,
                )
                e_sym_n, flux_sym_n = _eval_su2_energy_and_flux(H2_sym, st_n)
                e_elec_sym = float(e_sym_n) - e_kin_mass_n
                np.testing.assert_allclose(0.5 * (g_val**2) * jnp.sum(flux_sym_n), e_elec_sym, atol=1e-12)

        # Finite-difference gradient check at N=2 for BOTH paired and normal paths!
        if N == 2:
            H2_pf = SU2Gauge1D(
                N, jnp.asarray(eps), jnp.asarray(mass), jnp.asarray(g_val),
                n1=jnp.asarray(0, dtype=jnp.int32), n2=jnp.asarray(1, dtype=jnp.int32),
                s1=jnp.asarray(-1.0), s2=jnp.asarray(-1.0), kernel="obc", normal_only=False
            )
            H2_nm = SU2Gauge1D(
                N, jnp.asarray(eps), jnp.asarray(mass), jnp.asarray(g_val),
                n1=jnp.asarray(0, dtype=jnp.int32), n2=jnp.asarray(1, dtype=jnp.int32),
                s1=jnp.asarray(-1.0), s2=jnp.asarray(-1.0), kernel="obc", normal_only=True
            )
            dG_raw = rng.normal(size=st_p.Gamma_f.shape) + 1j * rng.normal(size=st_p.Gamma_f.shape)
            dG = jnp.asarray(0.5 * (dG_raw + dG_raw.conj().T))
            eps_fd = 1e-6
            g_pf = _su2_pf_grad(H2_pf, st_p.Gamma_f)
            fd_pf = (
                _su2_pf_energy(H2_pf, st_p.Gamma_f + eps_fd * dG)
                - _su2_pf_energy(H2_pf, st_p.Gamma_f - eps_fd * dG)
            ) / (2.0 * eps_fd)
            ad_pf = jnp.real(jnp.sum(g_pf * dG))
            np.testing.assert_allclose(ad_pf, fd_pf, rtol=1e-7, atol=1e-7)

            dC_raw = rng.normal(size=(M, M)) + 1j * rng.normal(size=(M, M))
            dC = jnp.asarray(0.5 * (dC_raw + dC_raw.conj().T))
            g_nm = _su2_nm_grad(H2_nm, st_n.density_matrix)
            fd_nm = (
                _su2_nm_energy(H2_nm, st_n.density_matrix + eps_fd * dC)
                - _su2_nm_energy(H2_nm, st_n.density_matrix - eps_fd * dC)
            ) / (2.0 * eps_fd)
            ad_nm = jnp.real(jnp.sum(g_nm * dC))
            np.testing.assert_allclose(ad_nm, fd_nm, rtol=1e-7, atol=1e-7)


@pytest.mark.slow
def test_su2_iN_sign_n2_n4_and_singular_broken_string_seed():
    """Verify exact i^N sign at N=2 (i^2=-1) and N=4 (i^4=+1), plus exact singular broken-string seed."""
    # 1. On bare strong-coupling Dirac sea with N sites (N_tot = N):
    #    - N=2: 1 odd site occupied by (r,g) -> N_r=1, N_g=1 -> Px=Py=Pz=-1, i^2=-1 => i^N Py = +1!
    #      Check singlet sector (-i^2, -1) = (+1, -1): C2 = 0.25*(-s1*s2*Px + s2*(i^2 Py) + s1*Pz)
    #      = 0.25*(-(1)(-1)(-1) + (-1)(+1) + (1)(-1)) = 0.25*(-1 - 1 - 1) = -3/4!
    #    - N=4: 2 odd sites occupied -> N_r=2, N_g=2 -> Px=Py=Pz=+1, i^4=+1 => i^N Py = +1!
    #      Check singlet sector (-i^4, -1) = (-1, -1): C2 = 0.25*(-(-1)(-1)(+1) + (-1)(+1) + (-1)(+1)) = -3/4!
    for N, (s1_sing, s2_sing) in [(2, (1.0, -1.0)), (4, (-1.0, -1.0))]:
        vac = lgt.su2_bare_vacuum(N, dtype=jnp.complex128)
        for normal_only in (False, True):
            H = SU2Gauge1D(
                N, jnp.asarray(1.0), jnp.asarray(1.0), jnp.asarray(1.0),
                n1=jnp.asarray(0, dtype=jnp.int32), n2=jnp.asarray(N - 1, dtype=jnp.int32),
                s1=jnp.asarray(s1_sing), s2=jnp.asarray(s2_sing),
                normal_only=normal_only,
            )
            comps, sc, flux = _eval_su2_singlet(H, vac)
            np.testing.assert_allclose(comps, jnp.array([-0.25, -0.25, -0.25]), atol=1e-13)
            np.testing.assert_allclose(sc, -0.75, atol=1e-13)
            # Inside string (0..N-2), color flux squared is exactly 3/4!
            np.testing.assert_allclose(flux, jnp.full(N - 1, 0.75), atol=1e-13)

    # 2. Exact singular broken-string seed at N=4 (n1=1, n2=2 -> odd L=1, s1=-1, s2=-1;
    #    and n1=1, n2=3 -> even L=2, s1=+1, s2=-1):
    #    C_2 == 0, C_dyn == -0.25 per component at n1 & n2 (sum = -3/4), flux == 0 everywhere,
    #    AND smooth finite jax.grad right at exact <P_x> = <P_y> = <P_z> = 0!
    rng = np.random.default_rng(404)
    for (n1, n2, s1, s2) in [(1, 2, -1.0, -1.0), (1, 3, 1.0, -1.0)]:
        seed = lgt.su2_broken_string_seed(4, n1, n2, s1=s1, s2=s2)
        for normal_only in (False, True):
            H = SU2Gauge1D(
                4, jnp.asarray(1.0), jnp.asarray(1.0), jnp.asarray(1.0),
                n1=jnp.asarray(n1, dtype=jnp.int32), n2=jnp.asarray(n2, dtype=jnp.int32),
                s1=jnp.asarray(s1), s2=jnp.asarray(s2), normal_only=normal_only,
            )
            sc, cdyn1, cdyn2, flux = _eval_su2_broken(H, seed)
            np.testing.assert_allclose(sc, 0.0, atol=1e-13)
            np.testing.assert_allclose(cdyn1[:, n1], jnp.array([-0.25, -0.25, -0.25]), atol=1e-13)
            np.testing.assert_allclose(cdyn2[:, n2], jnp.array([-0.25, -0.25, -0.25]), atol=1e-13)
            np.testing.assert_allclose(flux, jnp.zeros(3), atol=1e-13)

            g_seed = _su2_nm_grad(H, seed.density_matrix)
            assert jnp.all(jnp.isfinite(g_seed))
            dC_r = rng.normal(size=seed.density_matrix.shape) + 1j * rng.normal(size=seed.density_matrix.shape)
            dC = jnp.asarray(0.5 * (dC_r + dC_r.conj().T))
            eps_fd = 1e-6
            fd = (
                _su2_nm_energy(H, seed.density_matrix + eps_fd * dC)
                - _su2_nm_energy(H, seed.density_matrix - eps_fd * dC)
            ) / (2.0 * eps_fd)
            ad = jnp.real(jnp.sum(g_seed * dC))
            np.testing.assert_allclose(ad, fd, rtol=1e-6, atol=1e-6)


def test_su2_half_filled_seeds():
    """Both half-filled seeds are pure with N fermions, also when two charges add two."""
    N, n1 = 8, 1
    H = SU2Gauge1D(
        N, jnp.asarray(1.0), jnp.asarray(0.5), jnp.asarray(1.0), kernel="obc", normal_only=True
    )
    string = lgt.su2_string_seed(lgt.solve_su2_ground(H, tol=1e-8).state, seed=3)
    broken = [lgt.su2_broken_string_seed(N, n1, n2, half_filled=True) for n2 in (2, 3, 4, 5)]
    for state in (string, *broken):
        np.testing.assert_allclose(jnp.trace(state.density_matrix).real, N, atol=1e-12)
        assert bool(state.is_pure())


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

    # Solve U(1) ground state and evolve dynamical string — check energy conservation & purity!
    H_u1 = Schwinger1D(N, jnp.asarray(1.0), jnp.asarray(0.5), jnp.asarray(1.0), kernel="obc")
    gs = lgt.solve_u1_ground(H_u1, tol=1e-10)
    assert gs.residual <= 1e-10 and gs.purity_error < 1e-13
    st0 = lgt.u1_string_seed(gs.state, 1, 4)
    _, obs = lgt.evolve_lgt(
        H_u1, st0, dt=0.02, n_steps=50,
        observe=lambda s, h, _: (h.energy(s), h.electric_flux(s)),
        stride=10,
    )
    energies, fluxes = obs
    np.testing.assert_allclose(energies, energies[0], atol=1e-10)
    assert fluxes.shape == (6, N - 1)
