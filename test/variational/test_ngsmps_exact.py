"""Pure-JAX exact unit tests for `gaussianx.tn` (`sites`, `ngsmps`, Givens circuit, dressed Cooper pairs).

Runs with zero `quimb` import in `gaussianx/cpu` CI (< 15 s).
"""

from __future__ import annotations

import math
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx import fock, vqs
from gaussianx.tn import (
    BosonSite,
    ElectronPhononSystem,
    LocalSite,
    SpinSite,
    SpinfulFermionSite,
    SpinlessFermionSite,
    cooper_channel_bonds,
    cooper_channel_correlations,
    correlation_matrix_to_givens_circuit,
    dressed_pair_correlations,
    effective_V_nn,
    natural_gradient_phonon_step,
    optimal_squeezing_gamma_pp,
    optimize_phonons_natural_gradient,
    phonon_softening_matrix,
    pullback_effective_hamiltonian,
    solve_ngsmps_ground,
)
from gaussianx.transformations.displacement import WeylLangFirsov


@pytest.fixture(autouse=True)
def _quimb_blocked(monkeypatch):
    """Make `import quimb` raise during each test, whether or not an earlier test loaded it."""
    monkeypatch.setitem(sys.modules, "quimb", None)


def test_sites_algebra_and_givens_circuit_pure_jax():
    """Verify LocalSite CAR/CCR/SU(2) algebras and Fishman-White Givens circuit without importing quimb."""
    with jax.enable_x64():
        # Spinful fermion canonical anticommutation and SU(2) spin algebra
        sf = SpinfulFermionSite()
        assert isinstance(sf, LocalSite) and sf.dim == 4 and sf.fermionic
        I4 = sf.op("I")
        cu, cud = sf.op("c_up"), sf.op("c_up_dag")
        cd, cdd = sf.op("c_dn"), sf.op("c_dn_dag")
        np.testing.assert_allclose(cu @ cud + cud @ cu, I4, atol=1e-14)
        np.testing.assert_allclose(cd @ cdd + cdd @ cd, I4, atol=1e-14)
        np.testing.assert_allclose(cu @ cdd + cdd @ cu, 0.0, atol=1e-14)
        np.testing.assert_allclose(
            sf.op("Sx") @ sf.op("Sy") - sf.op("Sy") @ sf.op("Sx"), 1j * sf.op("Sz"), atol=1e-14
        )

        # Spinless fermion anticommutation
        sl = SpinlessFermionSite()
        assert isinstance(sl, LocalSite) and sl.dim == 2 and sl.fermionic
        c, cdag = sl.op("c"), sl.op("c_dag")
        np.testing.assert_allclose(c @ cdag + cdag @ c, sl.op("I"), atol=1e-14)

        # BosonSite [a, a†] = 1 and [x, p] = 2i on lower subspace
        bs = BosonSite(cutoff=4)
        assert isinstance(bs, LocalSite) and bs.dim == 5 and not bs.fermionic
        a, adag, x, p = bs.op("a"), bs.op("a_dag"), bs.op("x"), bs.op("p")
        np.testing.assert_allclose((a @ adag - adag @ a)[:4, :4], jnp.eye(4), atol=1e-14)
        np.testing.assert_allclose((x @ p - p @ x)[:4, :4], 2j * jnp.eye(4), atol=1e-14)

        # SpinSite spin-1/2 (Pauli) and spin-1
        sp_half = SpinSite(0.5, pauli=True)
        np.testing.assert_allclose(
            sp_half.op("Sx") @ sp_half.op("Sy") - sp_half.op("Sy") @ sp_half.op("Sx"),
            2j * sp_half.op("Sz"),
            atol=1e-14,
        )
        sp_one = SpinSite(1.0, pauli=False)
        assert sp_one.dim == 3
        np.testing.assert_allclose(
            sp_one.op("Sx") @ sp_one.op("Sy") - sp_one.op("Sy") @ sp_one.op("Sx"),
            1j * sp_one.op("Sz"),
            atol=1e-14,
        )

        # Pure-NumPy Fishman-White Givens circuit single-particle reconstruction (real & complex)
        rng = np.random.default_rng(2026)
        L, n_f = 6, 3
        for is_cplx in (False, True):
            raw = rng.normal(size=(L, L)) + (1j * rng.normal(size=(L, L)) if is_cplx else 0.0)
            _, evecs = np.linalg.eigh(0.5 * (raw + raw.conj().T))
            U = evecs[:, :n_f]
            C_ref = U.conj() @ U.T
            occ, gates = correlation_matrix_to_givens_circuit(C_ref, tol=1e-12)
            assert sum(occ) == n_f
            if not is_cplx:
                assert all(g.is_real() for g in gates)
            U_tot = np.eye(L, dtype=np.complex128 if is_cplx else np.float64)
            for g in gates:
                k = g.site
                U_tot[:, k : k + 2] = U_tot[:, k : k + 2] @ g.matrix_2x2(force_complex=is_cplx)
            P_rec = U_tot @ np.diag(occ) @ U_tot.conj().T
            np.testing.assert_allclose(P_rec.conj(), C_ref, atol=1e-12)


def test_phonon_natural_gradient_matches_lbfgs():
    """Both phonon solvers reach the same state, which obeys Eq. (9) for the squeezing and Eq. (10) for the interaction."""
    with jax.enable_x64():
        L, n_dn, n_up = 4, 2, 2
        sys_nl = ElectronPhononSystem.chain_1d(L, t=1.0, U=4.0, omega=1.0, g0=0.65, r_g=2)
        pytest.importorskip("quspin")
        from gaussianx.ed import QuSpinEDBackend

        ed_be = QuSpinEDBackend(L, n_dn, n_up)

        res_lbfgs = solve_ngsmps_ground(
            sys_nl,
            ed_be,
            max_iter=30,
            tol=1e-9,
            squeezing="full",
            gauge="zero_far_field",
            phonon_solver="lbfgs",
        ).checked().value
        res_ng = solve_ngsmps_ground(
            sys_nl,
            ed_be,
            max_iter=30,
            tol=1e-9,
            squeezing="full",
            gauge="zero_far_field",
            phonon_solver="natural_gradient",
        ).checked().value

        # Eq. (10) V_total = V_inst + V_ret identity & pullback consistency
        V_tot, V_inst, V_ret = effective_V_nn(sys_nl, res_ng.weyl)
        np.testing.assert_allclose(np.asarray(V_tot), np.asarray(V_inst + V_ret), atol=1e-14)
        np.testing.assert_allclose(np.asarray(V_tot), np.asarray(res_ng.V_total), atol=1e-14)
        assert float(jnp.min(jnp.linalg.eigvalsh(V_inst))) < 0.0
        assert float(jnp.min(jnp.linalg.eigvalsh(V_ret))) >= -1e-12

        # Eq. (9) squeezing fixed point self-consistency
        G_pp_eq9, G_xx_eq9 = optimal_squeezing_gamma_pp(
            sys_nl.omega,
            sys_nl.t_bare,
            res_ng.one_rdm,
            res_ng.weyl.W_x,
            squeezing="full",
        )
        np.testing.assert_allclose(
            np.asarray(G_pp_eq9 @ G_xx_eq9), np.eye(L), atol=1e-12
        )
        np.testing.assert_allclose(
            np.asarray(res_ng.bosons.Gamma_b[L:, L:]), np.asarray(G_pp_eq9), atol=1e-6
        )

        # Natural gradient agrees with L-BFGS to < 1e-7
        assert abs(res_ng.energy - res_lbfgs.energy) < 1e-7
        np.testing.assert_allclose(
            np.asarray(res_ng.weyl.W_x), np.asarray(res_lbfgs.weyl.W_x), atol=1e-6
        )
        np.testing.assert_allclose(
            np.asarray(res_ng.bosons.Gamma_b), np.asarray(res_lbfgs.bosons.Gamma_b), atol=1e-6
        )
        np.testing.assert_allclose(
            np.asarray(res_ng.bosons.Delta_R), np.asarray(res_lbfgs.bosons.Delta_R), atol=1e-6
        )

        # Verify softening matrix kappa & min_softening_eig against explicit Eq. (10)/(A16)
        W_np = np.asarray(res_ng.weyl.W_x, dtype=np.float64)
        t_eff_np = np.asarray(res_ng.effective_hamiltonian.t_mat, dtype=np.float64)
        rho_np = np.real(np.asarray(res_ng.one_rdm))
        kappa_ref = np.zeros((L, L), dtype=np.float64)
        for i in range(L):
            for j in range(L):
                if i == j:
                    continue
                lam_ij = W_np[:, i] - W_np[:, j]
                kappa_ref += 2.0 * np.outer(lam_ij, lam_ij) * t_eff_np[i, j] * rho_np[i, j]
        kappa_fn = phonon_softening_matrix(
            sys_nl.t_bare, res_ng.one_rdm, res_ng.weyl.W_x, res_ng.bosons.Gamma_b[L:, L:]
        )
        np.testing.assert_allclose(np.asarray(kappa_fn), kappa_ref, atol=1e-12)
        eig_ref = float(np.linalg.eigvalsh(np.asarray(sys_nl.omega) - kappa_ref)[0])
        assert res_ng.min_softening_eig is not None
        assert abs(res_ng.min_softening_eig - eig_ref) < 1e-12

        # Direct optimize_phonons_natural_gradient strict monotonic descent from cold start
        W_cold = 0.05 * jnp.linalg.solve(sys_nl.omega, sys_nl.g_eph)
        ng_opt = optimize_phonons_natural_gradient(
            sys_nl,
            res_lbfgs.one_rdm,
            res_lbfgs.density,
            res_lbfgs.density_density,
            W_x_init=W_cold,
            max_steps=150,
            tol=1e-10,
            squeezing="full",
            gauge="zero_far_field",
        )
        assert ng_opt.converged
        assert len(ng_opt.aux["energy_history"]) >= 2
        assert np.all(np.diff(ng_opt.aux["energy_history"]) <= 0.0)
        assert abs(ng_opt.aux["min_softening_eig"] - eig_ref) < 1e-6

        # Pullback effective Hamiltonian energy matches variational total energy
        H_pb, _, _, _, _ = pullback_effective_hamiltonian(
            sys_nl,
            res_ng.weyl.W_x,
            res_ng.bosons.Gamma_b[L:, L:],
            res_ng.density,
            Delta_x=res_ng.bosons.Delta_R[:L],
        )
        assert abs(float(H_pb.expect_from_moments(res_ng.moments)) - res_ng.energy) < 1e-12
        np.testing.assert_allclose(jnp.diag(res_ng.one_rdm), res_ng.density, atol=1e-12)


def test_translation_invariant_phonons_agree_between_solvers():
    """Natural gradient and L-BFGS reach one energy, and a spin-resolved gradient step lowers it."""
    with jax.enable_x64():
        sys4 = ElectronPhononSystem.chain_1d(4, t=1.0, U=4.0, omega=1.0, g0=0.65, r_g=2)
        pytest.importorskip("quspin")
        from gaussianx.ed import QuSpinEDBackend

        ed4 = QuSpinEDBackend(4, 2, 2)
        res_star_lbfgs = solve_ngsmps_ground(
            sys4, ed4, max_iter=25, tol=1e-9, translation_invariant=True, phonon_solver="lbfgs"
        ).checked().value
        res_star_ng = solve_ngsmps_ground(
            sys4, ed4, max_iter=25, tol=1e-9, translation_invariant=True, phonon_solver="natural_gradient"
        ).checked().value
        assert abs(res_star_ng.energy - res_star_lbfgs.energy) < 1e-7

        mom4 = res_star_lbfgs.moments
        assert mom4 is not None
        rho_2 = jnp.block(
            [[mom4.one_rdm_dn, jnp.zeros((4, 4))], [jnp.zeros((4, 4)), mom4.one_rdm_up]]
        )
        n_2 = jnp.concatenate([jnp.real(jnp.diag(mom4.one_rdm_dn)), jnp.real(jnp.diag(mom4.one_rdm_up))])
        nn_2 = jnp.block([[mom4.nn_dd, mom4.nn_du], [mom4.nn_du.T, mom4.nn_uu]])
        W_2 = jnp.concatenate([0.1 * res_star_lbfgs.weyl.W_x, 0.1 * res_star_lbfgs.weyl.W_x], axis=1)
        step_2 = natural_gradient_phonon_step(
            sys4, jnp.zeros((4,)), jnp.eye(4), W_2, rho_2, n_2, nn_2, dtau=0.5, reg=1e-8
        )
        assert step_2.objective < step_2.aux["energy_history"][0]
        assert np.all(np.isfinite(np.asarray(step_2.value["W_x"])))


def _random_dressed_pair(seed: int, L: int, *, momentum: bool = False):
    """Random singlet-sector electrons, two squeezed phonon modes and a Lang-Firsov gate."""
    rng = np.random.default_rng(seed)
    space = vqs.SpinSectorSpace.create(L, 1, 1)
    psi = rng.normal(size=space.shape) + 1j * rng.normal(size=space.shape)
    ket = vqs.ExactKet(jnp.asarray(psi / np.linalg.norm(psi)), space)
    A = rng.normal(scale=0.16, size=(2, 2))
    w, Q = np.linalg.eigh(0.5 * (A + A.T))
    zero = np.zeros((2, 2))
    Gamma = np.block([[(Q * np.exp(-w)) @ Q.T, zero], [zero, (Q * np.exp(w)) @ Q.T]])
    Delta = rng.normal(scale=0.18, size=4) * np.array([1, 1, momentum, momentum])
    W = jnp.asarray(rng.normal(scale=0.14, size=(2, L)))
    weyl = WeylLangFirsov(W, jnp.zeros_like(W))
    return ket, weyl, vqs.BosonGaussian(jnp.asarray(Delta), jnp.asarray(Gamma))


def _bare_pairs(ket, bonds) -> vqs.PairCorrelations:
    """Pair correlations of one down and one up electron, whose amplitudes are indexed by their two sites."""
    psi = np.asarray(ket.psi)
    on_site = np.diag(psi)
    bond = np.array([(psi[i, j] + psi[j, i]) / math.sqrt(2.0) for i, j in bonds])
    return vqs.PairCorrelations(
        P_s_ij=jnp.asarray(np.outer(on_site.conj(), on_site)), P_bond=jnp.asarray(np.outer(bond.conj(), bond))
    )


def _fock_bond_correlations(ket, weyl, bosons, bonds) -> np.ndarray:
    """<B_a^dag B_b> of the singlet bond operators in the dressed state, on a truncated phonon space."""
    L = ket.space.shape[0]
    phonons = fock.BosonFock(2, cutoff=8)
    electrons = fock.FermionFock(2 * L, n_particles=(1, 1))
    bare = jnp.kron(ket.psi.reshape(-1), fock.state_vector(bosons, phonons))
    dressed = fock.apply_transformation(weyl, bare, fock.ProductSpace((electrons, phonons)))
    psi = np.asarray(dressed).reshape(L, L, phonons.dim)
    pairs = np.stack([(psi[j, i] + psi[i, j]) / math.sqrt(2.0) for i, j in bonds])
    return pairs.conj() @ pairs.T


def test_dressed_pairs_of_a_dimer_match_fock():
    """Franck-Condon dressed s, bond and extended-s pair correlations, with a phonon momentum."""
    with jax.enable_x64():
        ket, weyl, bosons = _random_dressed_pair(777, 2, momentum=True)
        bonds = [(0, 0), (1, 1), (0, 1)]
        exact = _fock_bond_correlations(ket, weyl, bosons, bonds)
        bare = _bare_pairs(ket, bonds)
        dressed = dressed_pair_correlations(weyl, bosons, bare, bonds=bonds)
        np.testing.assert_allclose(dressed.P_bond, exact, atol=1e-6)
        np.testing.assert_allclose(2.0 * dressed.P_s_ij, exact[:2, :2], atol=1e-6)
        np.testing.assert_allclose(cooper_channel_correlations(dressed, bonds, "s*"), exact[2:, 2:], atol=1e-6)
        with pytest.raises(ValueError, match="there are 2 bonds"):
            cooper_channel_correlations(dressed, bonds[:2], "s*")
        with pytest.raises(ValueError, match="needs the bonds"):
            cooper_channel_correlations(bare._replace(P_bond=bare.P_bond[:2, :2]), bonds[:2], "s*")


@pytest.mark.parametrize(
    "shape, channel", [((2, 2), "s*"), ((2, 2), "d_x2y2"), ((1, 3), "d_plaquette")]
)
def test_dressed_cooper_channels_match_fock(shape, channel):
    """Extended-s, d-wave and plaquette channels combine the bond correlations with their form factors."""
    with jax.enable_x64():
        ket, weyl, bosons = _random_dressed_pair(778, math.prod(shape))
        geometry = dict(shape=shape, pbc_x=False, pbc_y=True)
        _, bonds, form = cooper_channel_bonds(channel, **geometry)
        bare = _bare_pairs(ket, bonds)
        dressed = cooper_channel_correlations(
            dressed_pair_correlations(weyl, bosons, bare, bonds=bonds), bonds, channel, **geometry
        )
        exact = np.asarray(form) @ _fock_bond_correlations(ket, weyl, bosons, bonds) @ np.asarray(form).T
        assert np.max(np.abs(exact)) > 1e-2
        np.testing.assert_allclose(dressed, exact, atol=1e-6)
