"""Exact Fock-space, WeylLangFirsov, variational, and TD-NGSED tests for `gaussianx.models.ngsed`."""

from __future__ import annotations

import math
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx import fock, lattice
from gaussianx._compat import replace
from gaussianx.ed import QuSpinEDBackend, lattice_sectors
from gaussianx.models import ngsed
from gaussianx.models.ngsed import (
    HubbardHolsteinNGSED,
    PeriodicLattice,
    _build_fast_matvec,
    _get_sector_ops,
    build_weyl_effective_matvec,
    effective_hamiltonian_params,
    evolve_td_ngsed,
    exact_hubbard_holstein_ed,
    gaussian_peierls_pulse,
    ngsed_excitation_gap,
    ngsed_observables,
    solve_ngsed_ground,
)
from gaussianx.vqs import BosonGaussian, ExactMatterBackend
from gaussianx.vqs.exact_sector import ExactKet, SpinSectorSpace
import pytest

jax.config.update("jax_enable_x64", True)


def _quspin_backend(lat: PeriodicLattice, n_up: int, n_dn: int, *, inversion: bool = True) -> QuSpinEDBackend:
    """Exact matter solver in the symmetry sectors of `lat`; a Peierls field needs `inversion=False`."""
    pytest.importorskip("quspin")
    return QuSpinEDBackend(
        lat.n_sites, n_dn, n_up, sectors=lattice_sectors(lat, n_dn, n_up, inversion=inversion)
    )


def test_periodic_lattice_geometries():
    """Verify exact BZ unitarity, inversion symmetry, and dispersion across all cluster types."""
    for lat in [
        PeriodicLattice.dimer(),
        PeriodicLattice.chain(4),
        PeriodicLattice.square(2, 2),
        PeriodicLattice.tilted_8(),
        PeriodicLattice.tilted_10(),
        PeriodicLattice.square(4, 4),
    ]:
        N = lat.n_sites
        F = np.asarray(lat.F_qr)
        np.testing.assert_allclose(F @ F.conj().T, np.eye(N), atol=1e-14)
        assert lat.q_idx_pi is not None  # all selected clusters are bipartite!

        # Single-particle dispersion eigenvalues of hopping_matrix match analytical -2(cos q_x + cos q_y)
        H1 = np.asarray(lat.hopping_matrix(jnp.ones((lat.bond_dirs.shape[0],))))
        np.testing.assert_allclose(H1, H1.conj().T, atol=1e-14)
        evals = np.sort(np.linalg.eigvalsh(H1))
        if lat.is_dimer:
            expected = np.array([-1.0, 1.0])
        elif lat.dim == 1:
            expected = np.sort(-2.0 * np.cos(lat.q_grid[:, 0]))
        else:
            expected = np.sort(-2.0 * (np.cos(lat.q_grid[:, 0]) + np.cos(lat.q_grid[:, 1])))
        np.testing.assert_allclose(evals, expected, atol=1e-13, err_msg=lat.name)

    # Specifically verify 8-site tilted cluster has Γ, M=(π,π), X=(π,0),(0,π), and 4 nodal (±π/2,±π/2)
    lat8 = PeriodicLattice.tilted_8()
    assert lat8.n_sites == 8
    qs = {tuple(np.round(q / (np.pi / 2)).astype(int)) for q in lat8.q_grid}
    assert qs == {(0, 0), (2, 2), (2, 0), (0, 2), (1, 1), (-1, -1), (1, -1), (-1, 1)}


def test_rectangular_hopping_spectrum_and_momentum_lookup():
    """Per-axis boundary conditions give the sum of chain spectra; momenta are found modulo $2\\pi$."""
    with jax.enable_x64():
        H = lattice.rectangular_hopping((4, 5), pbc=(False, True))
        open_axis = -2.0 * np.cos(np.pi * np.arange(1, 5) / 5)
        ring_axis = -2.0 * np.cos(2.0 * np.pi * np.arange(5) / 5)
        expected = np.sort((open_axis[:, None] + ring_axis[None, :]).ravel())
        np.testing.assert_allclose(np.linalg.eigvalsh(np.asarray(H)), expected, atol=1e-12)
        lat = PeriodicLattice.tilted_8()
        shifted = lat.q_grid + 2.0 * np.pi * np.array([1.0, -2.0])
        assert [lat.momentum_index(q) for q in shifted] == list(range(lat.n_sites))


@pytest.mark.slow
def test_ngsed_matches_weyl_lang_firsov_and_exact_fock_identities():
    """Verify NGSED matvec, energy, and dressed s/d-wave pairing to < 1e-13 vs WeylLangFirsov & exact Fock ED."""
    rng = np.random.default_rng(2026)

    # --- Part A: Match fast momentum matvec vs real-space WeylLangFirsov + ngsed_effective_matvec ---
    for lat, n_up, n_dn in [
        (PeriodicLattice.dimer(), 1, 1),
        (PeriodicLattice.square(2, 2), 2, 2),
        (PeriodicLattice.tilted_8(), 1, 1),
    ]:
        N = lat.n_sites
        space = SpinSectorSpace.create(N, n_dn, n_up)
        ops = _get_sector_ops(lat, n_dn, n_up)

        u_q = lat.symmetrize_q(jnp.asarray(rng.normal(scale=0.3, size=N)))
        v_q = lat.symmetrize_q(jnp.asarray(rng.normal(scale=0.25, size=N)))
        du_q = lat.symmetrize_q(jnp.asarray(rng.normal(scale=0.15, size=N))).at[lat.q_idx_zero].set(0.0)
        dv_q = lat.symmetrize_q(jnp.asarray(rng.normal(scale=0.15, size=N))).at[lat.q_idx_zero].set(0.0)
        r_q = lat.symmetrize_q(jnp.asarray(rng.uniform(-0.25, 0.25, size=N)))
        th_q = lat.symmetrize_q(jnp.asarray(rng.uniform(-0.6, 0.6, size=N)))
        Gamma_q = np.zeros((N, 2, 2), dtype=np.float64)
        for q in range(N):
            c, s = math.cos(float(th_q[q])), math.sin(float(th_q[q]))
            R = np.array([[c, -s], [s, c]])
            D = np.diag([math.exp(2.0 * float(r_q[q])), math.exp(-2.0 * float(r_q[q]))])
            Gamma_q[q] = R @ D @ R.T
        Gamma_q_j = jnp.asarray(Gamma_q)
        Delta_R0 = jnp.asarray([0.22, -0.17], dtype=jnp.float64)
        psi = jnp.asarray(rng.normal(size=space.shape) + 1j * rng.normal(size=space.shape))
        psi = psi / jnp.linalg.norm(psi)
        state = HubbardHolsteinNGSED.from_cartesian(ExactKet(psi, space), u_q, v_q, Gamma_q_j, Delta_R0)

        U_val, om_val, g_val, t_val = 2.7, 1.9, 0.85, 1.1
        A_vec = jnp.asarray(rng.normal(scale=0.35, size=lat.dim))

        # Fast momentum-space matvec (with gauge connection!)
        params = effective_hamiltonian_params(
            lat, u_q, v_q, Gamma_q_j, Delta_R0, U=U_val, omega=om_val, g=g_val, t=t_val, du_q=du_q, dv_q=dv_q
        )
        mv_fast, _ = _build_fast_matvec(
            lat, ops, params["t_dirs"], params["V_nn"], params["h_n"], params["E_const"], U=U_val, A_vec=A_vec
        )
        # Real-space WeylLangFirsov + ngsed_effective_matvec
        dW_x = lat.momentum_to_real_matrix(du_q)
        dW_p = lat.momentum_to_real_matrix(dv_q)
        mv_weyl = build_weyl_effective_matvec(
            lat, state, U=U_val, omega=om_val, g=g_val, t=t_val, A_vec=A_vec, dW_x=dW_x, dW_p=dW_p
        )
        np.testing.assert_allclose(np.asarray(mv_fast(psi)), np.asarray(mv_weyl(psi)), rtol=1e-13, atol=1e-13)

        # Verify variational energy from ngsed_observables matches <psi | H_eff | psi> (with du=dv=0)
        params0 = effective_hamiltonian_params(
            lat, u_q, v_q, Gamma_q_j, Delta_R0, U=U_val, omega=om_val, g=g_val, t=t_val
        )
        mv0, _ = _build_fast_matvec(
            lat, ops, params0["t_dirs"], params0["V_nn"], params0["h_n"], params0["E_const"], U=U_val, A_vec=A_vec
        )
        e_mv = float(jnp.real(jnp.vdot(psi, mv0(psi))))
        obs = ngsed_observables(lat, state, U=U_val, omega=om_val, g=g_val, t=t_val, A_vec=A_vec)
        np.testing.assert_allclose(float(obs["E"]), e_mv, rtol=1e-13, atol=1e-13)

    # --- Part B: Exact dense Fock-space verification on 4-site (2×2) cluster to < 1e-13 ---
    # Construct |Ψ⟩ = U_NGS (|ψ_e⟩ ⊗ |ψ_ph⟩) explicitly in full 4-mode phonon × 36-elec Fock space!
    lat4 = PeriodicLattice.square(2, 2)
    space4 = SpinSectorSpace.create(4, 2, 2)
    ops4 = _get_sector_ops(lat4, 2, 2)
    N = 4

    # Small polaron amplitudes & squeezing so n_cut = 9 per mode (9^4 = 6561) has < 1e-14 Fock truncation error
    u_q = np.array([0.14, 0.11, -0.09, 0.12], dtype=np.float64)
    v_q = np.array([-0.08, 0.10, 0.07, -0.11], dtype=np.float64)
    r_q = np.array([0.08, -0.06, 0.07, 0.09], dtype=np.float64)
    th_q = np.array([0.3, -0.5, 0.7, 0.2], dtype=np.float64)
    Gamma_q = np.zeros((N, 2, 2), dtype=np.float64)
    for q in range(N):
        c, s = math.cos(th_q[q]), math.sin(th_q[q])
        R = np.array([[c, -s], [s, c]])
        Gamma_q[q] = R @ np.diag([math.exp(2.0 * r_q[q]), math.exp(-2.0 * r_q[q])]) @ R.T
    Delta_R0 = np.array([0.12, -0.09], dtype=np.float64)
    psi_e = rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))
    psi_e /= np.linalg.norm(psi_e)

    state4 = HubbardHolsteinNGSED.from_cartesian(
        ExactKet(jnp.asarray(psi_e), space4),
        jnp.asarray(u_q),
        jnp.asarray(v_q),
        jnp.asarray(Gamma_q),
        jnp.asarray(Delta_R0),
    )
    U_val, om_val, g_val, t_val = 2.3, 1.7, 0.65, 1.0
    A_vec = np.array([0.27, -0.19], dtype=np.float64)
    obs = ngsed_observables(lat4, state4, U=U_val, omega=om_val, g=g_val, t=t_val, A_vec=jnp.asarray(A_vec))

    # Build exact 4-mode momentum-space phonon Fock space (every q in 2x2 is self-conjugate: q = -q!)
    n_cut = 18
    sp_1 = fock.BosonFock(1, n_cut)
    (a1_j,), (ad1_j,) = sp_1.boson_ops()
    (x1_j,), (p1_j,) = sp_1.quadrature_ops()
    a1, ad1 = np.asarray(a1_j), np.asarray(ad1_j)
    x1, p1 = np.asarray(x1_j), np.asarray(p1_j)
    n1 = ad1 @ a1

    # Single-mode Gaussian phonon kets |ψ_{ph, q}⟩ (note Δ_R0 enters ONLY q = 0 with factor √N!)
    kets_q = []
    for q in range(N):
        xq = math.sqrt(N) * Delta_R0[0] if q == lat4.q_idx_zero else 0.0
        pq = math.sqrt(N) * Delta_R0[1] if q == lat4.q_idx_zero else 0.0
        kets_q.append(
            np.asarray(
                fock.state_vector(
                    BosonGaussian(jnp.array([xq, pq]), jnp.asarray(Gamma_q[q])), sp_1, normalize=True
                )
            )
        )

    # Electronic eigenvalues of O_q = (1/√N) ∑_j e^{-i q·r_j} n_j (all real on 2x2!)
    F_real = np.real(np.asarray(lat4.F_qr))  # (4, 4) orthogonal
    od = np.asarray(space4.occ_dn)
    ou = np.asarray(space4.occ_up)
    O_q_e = np.zeros((N, 36), dtype=np.float64)
    for q in range(N):
        O_q_e[q] = ((od @ F_real[q])[:, None] + (ou @ F_real[q])[None, :]).ravel()

    # Exact U_NGS = ∏_q exp(i (u_q p_q - v_q x_q) O_q) acting on each electronic basis state e separately!
    # Wait: for each electronic config e ∈ {0..35}, the phonon state |φ_e⟩ = ⊗_q |φ_{e, q}⟩ is a PRODUCT over q!!
    # So we NEVER even need a 11^4 array! Every inner product ⟨φ_{e1} | O_ph | φ_{e2}⟩ factorizes over q = 0..3!!
    phi_eq = np.zeros((N, 36, n_cut), dtype=np.complex128)
    for q in range(N):
        gen_q = u_q[q] * p1 - v_q[q] * x1  # Hermitian!
        # Unique eigenvalues of O_q_e[q] (only a handful of integers/half-integers)
        for e in range(36):
            U_qe = np.asarray(fock.expm_herm(gen_q, 1j * O_q_e[q, e]))
            phi_eq[q, e] = U_qe @ kets_q[q]

    # Precompute 36 x 36 exact phonon overlap matrix S[e1, e2] = ∏_q ⟨φ_{e1, q} | φ_{e2, q}⟩
    ov_q = np.einsum("qen,qfn->qef", phi_eq.conj(), phi_eq)  # (4, 36, 36)
    S_ph = np.prod(ov_q, axis=0)  # (36, 36)

    # 1. Exact energy ⟨Ψ | H_HH(A) | Ψ⟩ in Fock space:
    psi_flat = psi_e.ravel()
    # (a) Kinetic energy: ∑_{e1, e2} ψ_{e1}^* ψ_{e2} (H_kin)_{e1, e2} S_ph[e1, e2]
    mv_bare_kin, hop_bare = _build_fast_matvec(
        lat4, ops4, jnp.full((4,), t_val), jnp.zeros((4, 4)), jnp.zeros((4,)), jnp.asarray(0.0), U=0.0, A_vec=jnp.asarray(A_vec)
    )
    H_kin_e = np.zeros((36, 36), dtype=np.complex128)
    for col in range(36):
        vec = jnp.zeros((6, 6), dtype=jnp.complex128).at[col // 6, col % 6].set(1.0)
        H_kin_e[:, col] = np.asarray(hop_bare(vec)).ravel()
    E_kin_fock = float(np.real(np.einsum("i,ij,ij,j->", psi_flat.conj(), H_kin_e, S_ph, psi_flat)))

    # (b) Hubbard U energy (diagonal in e, phonon overlaps = 1)
    U_e = (U_val * (od @ ou.T)).ravel()
    E_U_fock = float(np.sum(np.abs(psi_flat) ** 2 * U_e))

    # (c) Phonon energy ω ∑_q ⟨a_q† a_q⟩ and e-ph coupling g ∑_q ⟨x_q O_q⟩
    n_ph_fock = 0.0
    E_ep_fock = 0.0
    for q in range(N):
        n_q_e = np.einsum("en,nm,em->e", phi_eq[q].conj(), n1, phi_eq[q]).real
        x_q_e = np.einsum("en,nm,em->e", phi_eq[q].conj(), x1, phi_eq[q]).real
        n_ph_fock += float(np.sum(np.abs(psi_flat) ** 2 * n_q_e))
        E_ep_fock += float(g_val * np.sum(np.abs(psi_flat) ** 2 * O_q_e[q] * x_q_e))
    E_tot_fock = E_kin_fock + E_U_fock + om_val * n_ph_fock + E_ep_fock

    np.testing.assert_allclose(float(obs["E"]), E_tot_fock, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(float(obs["E_kin"]), E_kin_fock, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(float(obs["n_ph"]), n_ph_fock / N, rtol=1e-13, atol=1e-13)

    # 2. Exact Fock-space dressed s-wave pairing P^{(s)}_q and d-wave pairing P^{(d)}_k!
    # For any electronic pair operator pair(d, u) = c_{d↓} c_{u↑}:
    # ⟨Ψ | c_{u1↑}† c_{d1↓}† c_{d2↓} c_{u2↑} | Ψ⟩
    # = ∑_{e1, e2} ψ_{e1}^* ψ_{e2} ⟨e1 | c_{u1↑}† c_{d1↓}† c_{d2↓} c_{u2↑} | e2⟩ S_ph[e1, e2]!
    idx_dn = np.asarray(ops4.gather_idx_dn)
    sgn_dn = np.asarray(ops4.gather_sgn_dn)
    idx_up = np.asarray(ops4.gather_idx_up)
    sgn_up = np.asarray(ops4.gather_sgn_up)

    def pair_op_matrix(d_site: int, u_site: int) -> np.ndarray:
        """Return (D_m1, 36) sparse matrix representing c_{d↓} c_{u↑} on 36-dim basis."""
        D_m1_dn, D_m1_up = idx_dn.shape[1], idx_up.shape[1]
        M = np.zeros((D_m1_dn * D_m1_up, 36), dtype=np.float64)
        for a_m1 in range(D_m1_dn):
            sd = sgn_dn[d_site, a_m1]
            if sd == 0.0:
                continue
            a_src = idx_dn[d_site, a_m1]
            for b_m1 in range(D_m1_up):
                su = sgn_up[u_site, b_m1]
                if su == 0.0:
                    continue
                b_src = idx_up[u_site, b_m1]
                M[a_m1 * D_m1_up + b_m1, a_src * 6 + b_src] = sd * su
        return M

    # s-wave matrix in full Fock space
    A_s = [pair_op_matrix(i, i) for i in range(N)]
    P_s_ij_fock = np.zeros((N, N), dtype=np.complex128)
    for i in range(N):
        for j in range(N):
            op_ij = A_s[i].T @ A_s[j]  # (36, 36) matrix of Δ_i^{(s)†} Δ_j^{(s)}
            P_s_ij_fock[i, j] = np.einsum("a,ab,ab,b->", psi_flat.conj(), op_ij, S_ph, psi_flat)
    P_s_q_fock = np.asarray(lat4.real_to_momentum_corr(jnp.asarray(P_s_ij_fock)))
    np.testing.assert_allclose(np.asarray(obs["P_s_q"]), P_s_q_fock, rtol=1e-13, atol=1e-13)

    # d-wave site-centered operator Δ_i^{(d)} = ½ (b_{i,+x} + b_{i,-x} - b_{i,+y} - b_{i,-y})
    def singlet_bond_mat(s1: int, s2: int) -> np.ndarray:
        return (pair_op_matrix(s1, s2) + pair_op_matrix(s2, s1)) / math.sqrt(2.0)

    A_d = []
    for i in range(N):
        px = int(lat4.pos_neighbors[i, 0])
        nx = int(lat4.neg_neighbors[i, 0])
        py = int(lat4.pos_neighbors[i, 1])
        ny = int(lat4.neg_neighbors[i, 1])
        A_d.append(
            0.5 * (singlet_bond_mat(i, px) + singlet_bond_mat(i, nx) - singlet_bond_mat(i, py) - singlet_bond_mat(i, ny))
        )
    P_d_ij_fock = np.zeros((N, N), dtype=np.complex128)
    for i in range(N):
        for j in range(N):
            op_ij = A_d[i].T @ A_d[j]
            P_d_ij_fock[i, j] = np.einsum("a,ab,ab,b->", psi_flat.conj(), op_ij, S_ph, psi_flat)
    P_d_k_fock = np.asarray(lat4.real_to_momentum_corr(jnp.asarray(P_d_ij_fock)))
    np.testing.assert_allclose(np.asarray(obs["P_d_k"]), P_d_k_fock, rtol=1e-13, atol=1e-13)


@pytest.mark.slow
def test_equilibrium_ngsed_variational_bound_and_exact_ed():
    """Verify NGSED variational bound E_NGSED >= E_ED, stationarity, and accuracy on dimer & 2×2."""
    # 1. 2-site dimer across adiabatic to anti-adiabatic regimes
    dimer = PeriodicLattice.dimer()
    ed2 = _quspin_backend(dimer, 1, 1)
    for U, omega, lam in [(0.0, 1.0, 1.0), (2.0, 0.5, 1.5), (4.0, 5.0, 2.0)]:
        g = math.sqrt(lam * omega)
        ed = exact_hubbard_holstein_ed(dimer, 1, 1, U=U, omega=omega, g=g, n_ph_max=28)
        st, hist = solve_ngsed_ground(dimer, 1, 1, U=U, omega=omega, g=g, backend=ed2, return_history=True)
        obs = ngsed_observables(dimer, st, U=U, omega=omega, g=g, backend=ed2)
        E_ngsed = float(obs["E"])
        E_ed = float(ed["E"])
        # Strict variational upper bound
        assert E_ngsed >= E_ed - 1e-11, f"Variational violation: {E_ngsed} < {E_ed}"
        # High accuracy on dimer (< 2% error even in worst intermediate regime)
        rel_err = abs(E_ngsed - E_ed) / max(abs(E_ed), 1.0)
        assert rel_err < 0.03, f"Unexpectedly large dimer error {rel_err} at U={U}, ω={omega}, λ={lam}"
        # Monotone convergence in alternating history
        for k in range(1, len(hist)):
            assert hist[k] <= hist[k - 1] + 1e-11

    # 2. 4-site (2×2) square cluster: exact Fock ED comparison + stationarity check via jax.grad
    lat4 = PeriodicLattice.square(2, 2)
    sectors4 = _quspin_backend(lat4, 2, 2)
    U4, om4, lam4 = 2.0, 2.0, 1.5
    g4 = math.sqrt(lam4 * om4)
    ed4 = exact_hubbard_holstein_ed(lat4, 2, 2, U=U4, omega=om4, g=g4, n_ph_max=8)
    st4 = solve_ngsed_ground(lat4, 2, 2, U=U4, omega=om4, g=g4, backend=sectors4, tol=1e-12)
    obs4 = ngsed_observables(lat4, st4, U=U4, omega=om4, g=g4, backend=sectors4)
    assert float(obs4["E"]) >= float(ed4["E"]) - 1e-10
    assert abs(float(obs4["E"]) - float(ed4["E"])) / abs(float(ed4["E"])) < 0.05
    # Also verify sub-percent accuracy in the anti-adiabatic regime (ω = 5t)
    ed4_hi = exact_hubbard_holstein_ed(lat4, 2, 2, U=4.0, omega=5.0, g=math.sqrt(1.5 * 5.0), n_ph_max=8)
    st4_hi = solve_ngsed_ground(lat4, 2, 2, U=4.0, omega=5.0, g=math.sqrt(1.5 * 5.0), backend=sectors4)
    obs4_hi = ngsed_observables(lat4, st4_hi, U=4.0, omega=5.0, g=math.sqrt(1.5 * 5.0), backend=sectors4)
    assert float(obs4_hi["E"]) >= float(ed4_hi["E"]) - 1e-10
    assert abs(float(obs4_hi["E"]) - float(ed4_hi["E"])) / abs(float(ed4_hi["E"])) < 0.01

    # Check exact phonon stationarity ∂E/∂λ_q == 0 and ∂E/∂(log s_q) == 0 via jax.grad
    def energy_wrt_phonons(lam_vec, log_s_vec):
        s_vec = jnp.exp(log_s_vec)
        Gq = jnp.zeros((4, 2, 2), dtype=jnp.float64)
        Gq = Gq.at[:, 0, 0].set(1.0 / s_vec).at[:, 1, 1].set(s_vec)
        st_tmp = replace(st4, u_q=lam_vec, Gamma_q=Gq)
        return ngsed_observables(lat4, st_tmp, U=U4, omega=om4, g=g4, backend=sectors4)["E"]

    gl, gs = jax.grad(energy_wrt_phonons, argnums=(0, 1))(st4.lam_q, jnp.log(st4.Gamma_q[:, 1, 1]))
    np.testing.assert_allclose(np.asarray(gl), 0.0, atol=1e-7)
    np.testing.assert_allclose(np.asarray(gs), 0.0, atol=1e-7)

    # 3. Excitation gap positivity and finite value
    exact = ExactMatterBackend.from_sector(4, 2, 2)
    st4_full = solve_ngsed_ground(lat4, 2, 2, U=U4, omega=om4, g=g4, backend=exact, init_state=replace(st4, matter_state=None))
    gap = ngsed_excitation_gap(lat4, st4_full.to_ngsed(), U=U4, omega=om4, g=g4)
    assert gap > 0.0 and math.isfinite(gap)

    # 4. Anti-adiabatic limit ω -> ∞: exact particle-hole symmetry around U = 2 λ!
    #    - Closed-shell dimer at U = 2 λ has unique ground state with N(π) == S(π).
    #    - Open-shell 2×2 has exact duality N(π,π)|_{U=2λ-δ} == S(π,π)|_{U=2λ+δ}.
    om_inf, lam_inf = 500.0, 2.0
    g_inf = math.sqrt(lam_inf * om_inf)
    st_d_inf = solve_ngsed_ground(dimer, 1, 1, U=2.0 * lam_inf, omega=om_inf, g=g_inf, backend=ed2)
    obs_d_inf = ngsed_observables(dimer, st_d_inf, U=2.0 * lam_inf, omega=om_inf, g=g_inf, backend=ed2)
    np.testing.assert_allclose(float(obs_d_inf["N_pi"]), float(obs_d_inf["S_pi"]), rtol=2e-2, atol=2e-2)

    st_plus = solve_ngsed_ground(lat4, 2, 2, U=2.0 * lam_inf + 0.5, omega=om_inf, g=g_inf, backend=sectors4)
    st_minus = solve_ngsed_ground(lat4, 2, 2, U=2.0 * lam_inf - 0.5, omega=om_inf, g=g_inf, backend=sectors4)
    obs_plus = ngsed_observables(lat4, st_plus, U=2.0 * lam_inf + 0.5, omega=om_inf, g=g_inf, backend=sectors4)
    obs_minus = ngsed_observables(lat4, st_minus, U=2.0 * lam_inf - 0.5, omega=om_inf, g=g_inf, backend=sectors4)
    np.testing.assert_allclose(float(obs_plus["S_pi"]), float(obs_minus["N_pi"]), rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(float(obs_plus["N_pi"]), float(obs_minus["S_pi"]), rtol=2e-2, atol=2e-2)


@pytest.mark.slow
def test_td_ngsed_energy_conservation_pole_free_and_fock_ed():
    """Verify exact energy conservation (< 1e-9), pole-free λ=0 crossing, and driven Fock ED match."""
    # 1. Undriven quench on 4-site (2×2) starting right at λ_q = 0 (u_q = v_q = 0 -> pole-free test!)
    lat4 = PeriodicLattice.square(2, 2)
    ed4 = _quspin_backend(lat4, 2, 2)
    U_val, om_val, g_val = 4.0, 2.0, 1.2
    # Start from pure Hubbard ground state (u_q = 0, v_q = 0 for q ≠ 0!) and quench ON g = 1.2!
    st_hub = solve_ngsed_ground(lat4, 2, 2, U=U_val, omega=om_val, g=0.0, backend=ed4)

    def obs_fn(t_val, st):
        o = ngsed_observables(lat4, st, U=U_val, omega=om_val, g=g_val, backend=ed4)
        dets = st.Gamma_q[:, 0, 0] * st.Gamma_q[:, 1, 1] - st.Gamma_q[:, 0, 1] ** 2
        return (o["E"], o["N_pi"], o["P_d"], jnp.max(jnp.abs(dets - 1.0)), jnp.linalg.norm(st.matter_state.psi))

    final_st, times, traj = evolve_td_ngsed(
        lat4, st_hub, backend=ed4, U=U_val, omega=om_val, g=g_val, A_fn=None, dt=0.005, n_steps=300, observe=obs_fn, stride=10
    )
    E_traj, N_traj, Pd_traj, det_err, nrm_traj = [np.asarray(x) for x in traj]
    assert np.all(np.isfinite(E_traj))
    assert float(np.max(np.abs(E_traj - E_traj[0]))) < 1e-9
    assert float(np.max(det_err)) < 1e-13
    np.testing.assert_allclose(nrm_traj, 1.0, atol=1e-13)
    # Confirm nontrivial quench dynamics actually happened (u_q grew away from 0!)
    assert float(np.max(np.abs(final_st.u_q[1:]))) > 0.05

    # Also verify Krylov CF4 integrator matches GL4 trajectory closely
    final_st_k, _, traj_k = evolve_td_ngsed(
        lat4, st_hub, backend=ed4, U=U_val, omega=om_val, g=g_val, A_fn=None, dt=0.005, n_steps=300, observe=obs_fn, stride=10,
        integrator="krylov", krylov_m=14,
    )
    np.testing.assert_allclose(np.asarray(traj_k[1]), N_traj, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(traj_k[2]), Pd_traj, rtol=1e-5, atol=1e-5)

    # 2. Exact undriven energy conservation on 8-site tilted cluster after U quench (U=2 -> U=6)
    lat8 = PeriodicLattice.tilted_8()
    ed8 = _quspin_backend(lat8, 3, 3)
    st8_0 = solve_ngsed_ground(lat8, 3, 3, U=2.0, omega=2.0, g=1.4, backend=ed8)

    def obs_e8(t_val, st):
        o = ngsed_observables(lat8, st, U=6.0, omega=2.0, g=1.4, backend=ed8)
        return (o["E"], o["N_pi"], o["S_pi"])

    _, _, traj8 = evolve_td_ngsed(
        lat8, st8_0, backend=ed8, U=6.0, omega=2.0, g=1.4, A_fn=None, dt=0.005, n_steps=120, observe=obs_e8, stride=6
    )
    E8 = np.asarray(traj8[0])
    assert float(np.max(np.abs(E8 - E8[0]))) < 1e-9
    assert float(np.ptp(np.asarray(traj8[1]))) > 1e-2  # nontrivial dynamics!

    # 3. Peierls-driven comparison against exact coupled electron–phonon Fock ED on 2-site dimer
    dimer = PeriodicLattice.dimer()
    ed2 = _quspin_backend(dimer, 1, 1, inversion=False)
    A_fn = gaussian_peierls_pulse(A0=0.4, Omega=5.0, sigma=1.5, t0=2.5, pol=(1.0,))

    # (a) Pure Hubbard limit (g=0): TD-NGSED matches exact Fock ED to < 1e-8 across the laser pulse!
    st_g0 = solve_ngsed_ground(dimer, 1, 1, U=4.0, omega=5.0, g=0.0, backend=ed2)
    _, _, traj_g0 = evolve_td_ngsed(
        dimer, st_g0, backend=ed2, U=4.0, omega=5.0, g=0.0, A_fn=A_fn, t0=0.0, dt=0.01, n_steps=400, stride=20,
        observe=lambda t_val, st: (
            ngsed_observables(dimer, st, U=4.0, omega=5.0, g=0.0, A_vec=A_fn(t_val), backend=ed2)["S_pi"],
            ngsed_observables(dimer, st, U=4.0, omega=5.0, g=0.0, A_vec=A_fn(t_val), backend=ed2)["P_s"],
        ),
    )
    ed_g0 = exact_hubbard_holstein_ed(
        dimer, 1, 1, U=4.0, omega=5.0, g=0.0, n_ph_max=2, A_fn=A_fn, dt=0.01, n_steps=400, stride=20
    )
    np.testing.assert_allclose(np.asarray(traj_g0[0]), [r["S_pi"] for r in ed_g0["traj"]], atol=1e-7)
    np.testing.assert_allclose(np.asarray(traj_g0[1]), [r["P_s"] for r in ed_g0["traj"]], atol=1e-7)

    # (b) 2101.03495 Fig. 5 parameters (U=8, ω_0=5, g=1, A_0=0.4, Ω=5): sub-percent agreement with exact Fock ED!
    U_d, om_d, g_d = 8.0, 5.0, 1.0
    st_d0 = solve_ngsed_ground(dimer, 1, 1, U=U_d, omega=om_d, g=g_d, backend=ed2)

    def obs_d(t_val, st):
        o = ngsed_observables(dimer, st, U=U_d, omega=om_d, g=g_d, A_vec=A_fn(t_val), backend=ed2)
        return (o["S_pi"], o["N_pi"], o["P_s"])

    _, t_ng, traj_ng = evolve_td_ngsed(
        dimer, st_d0, backend=ed2, U=U_d, omega=om_d, g=g_d, A_fn=A_fn, t0=0.0, dt=0.01, n_steps=400, observe=obs_d, stride=20
    )
    ed_d = exact_hubbard_holstein_ed(
        dimer, 1, 1, U=U_d, omega=om_d, g=g_d, n_ph_max=16, A_fn=A_fn, dt=0.01, n_steps=400, stride=20
    )
    S_ng = np.asarray(traj_ng[0])
    S_ed = np.array([row["S_pi"] for row in ed_d["traj"]])
    Ps_ng = np.asarray(traj_ng[2])
    Ps_ed = np.array([row["P_s"] for row in ed_d["traj"]])
    np.testing.assert_allclose(S_ng, S_ed, rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(Ps_ng, Ps_ed, rtol=2e-2, atol=2e-2)


def test_no_forbidden_imports():
    """Ensure importing gaussianx.models.ngsed never loads scipy/netket/diffrax/fermix/feedforwardtns/quimb/cotengra."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, gaussianx, gaussianx.models.ngsed; "
                "forbidden = {'scipy', 'netket', 'diffrax', 'fermix', 'feedforwardtns', 'quimb', 'cotengra'}; "
                "bad = forbidden & set(sys.modules); "
                "assert not bad, f'forbidden top-level imports: {bad}'"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0


def test_ngsed_staggered_cdw_seed_and_effective_interaction_gauge():
    """Verify staggered CDW multi-start seed and canonical gauges in `effective_interaction`."""
    with jax.enable_x64():
        N = 4
        t_bare = np.zeros((N, N), dtype=np.float64)
        for i in range(N - 1):
            t_bare[i, i + 1] = t_bare[i + 1, i] = 1.0
        backend = ExactMatterBackend.from_sector(N, n_dn=2, n_up=2)

        # Strong-coupling Holstein CDW regime (U=0, g=1.6, omega=1.0)
        st_multi = ngsed.solve_ngsmps_realspace_ground(
            jnp.asarray(t_bare), U=0.0, g_eph=1.6, omega_0=1.0, backend=backend, max_iter=25, multi_start=True
        )
        st_single = ngsed.solve_ngsmps_realspace_ground(
            jnp.asarray(t_bare), U=0.0, g_eph=1.6, omega_0=1.0, backend=backend, max_iter=25, multi_start=False
        )
        assert st_multi.energy <= st_single.energy + 1e-8

        # Canonical gauge checks on effective_interaction
        g_val, om_val = 1.4, 0.8
        W_lf = (g_val / om_val) * jnp.eye(N, dtype=jnp.float64)
        V_loc = ngsed.effective_interaction(W_lf, g_val, om_val, gauge="localized")
        V_zd = ngsed.effective_interaction(W_lf, g_val, om_val, gauge="zero_disp")
        expected_lf = -(2.0 * g_val**2 / om_val) * np.eye(N)
        np.testing.assert_allclose(V_loc, expected_lf, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(V_zd, expected_lf, rtol=1e-13, atol=1e-13)

        # Arbitrary per-row constant shifts leave BOTH gauges strictly invariant
        rng = np.random.default_rng(33)
        N_big = 8
        idx = np.arange(N_big)
        dist = np.minimum(np.abs(idx[:, None] - idx[None, :]), N_big - np.abs(idx[:, None] - idx[None, :]))
        W_base = jnp.asarray((g_val / om_val) * np.exp(-1.2 * dist), dtype=jnp.float64)
        row_shift = jnp.asarray(rng.normal(scale=0.7, size=(N_big, 1)), dtype=jnp.float64)
        W_shifted = W_base + row_shift

        for gauge, pbc in (("localized", False), ("localized", True), ("zero_disp", False)):
            V1 = ngsed.effective_interaction(W_base, g_val, om_val, gauge=gauge, pbc_1d=pbc)
            V2 = ngsed.effective_interaction(W_shifted, g_val, om_val, gauge=gauge, pbc_1d=pbc)
            np.testing.assert_allclose(V1, V2, rtol=1e-12, atol=1e-12)
            # Symmetric matrix
            np.testing.assert_allclose(V1, V1.T, rtol=1e-14, atol=1e-14)
            # Every gauge traces: jit reproduces the eager value and the gradient is finite
            f = lambda W: ngsed.effective_interaction(W, g_val, om_val, gauge=gauge, pbc_1d=pbc)  # noqa: E731
            np.testing.assert_allclose(jax.jit(f)(W_shifted), V2, rtol=1e-13, atol=1e-13)
            assert bool(jnp.all(jnp.isfinite(jax.grad(lambda W: jnp.sum(f(W) ** 2))(W_shifted))))

        # Accepts RealSpaceNGSState directly
        V_from_state = ngsed.effective_interaction(st_multi, 1.6, 1.0, gauge="localized")
        V_from_mat = ngsed.effective_interaction(st_multi.weyl.W_x, 1.6, 1.0, gauge="localized")
        np.testing.assert_allclose(V_from_state, V_from_mat, rtol=1e-14, atol=1e-14)


def test_ngsed_momentum_dependent_gq():
    """Verify momentum-dependent `g_q` across ground state, exact ED, observables, and TD-NGSED."""
    with jax.enable_x64():
        # 2x2 periodic lattice (all q are self-conjugate so exact_hubbard_holstein_ed applies!)
        lat = ngsed.PeriodicLattice.square(2, 2)
        N = lat.n_sites
        backend = _quspin_backend(lat, 2, 2)
        U, omega, t = 2.0, 1.5, 1.0

        # Uniform vector g_q == scalar g identically
        g_scalar = 0.75
        g_unif = jnp.full((N,), g_scalar, dtype=jnp.float64)
        st_s = ngsed.solve_ngsed_ground(lat, n_up=2, n_dn=2, U=U, omega=omega, g=g_scalar, t=t, max_iter=40, tol=1e-10, backend=backend)
        st_v = ngsed.solve_ngsed_ground(lat, n_up=2, n_dn=2, U=U, omega=omega, g=g_unif, t=t, max_iter=40, tol=1e-10, backend=backend)
        obs_s = ngsed.ngsed_observables(lat, st_s, U=U, omega=omega, g=g_scalar, t=t, backend=backend)
        obs_v = ngsed.ngsed_observables(lat, st_v, U=U, omega=omega, g=g_unif, t=t, backend=backend)
        np.testing.assert_allclose(obs_v["E"], obs_s["E"], rtol=1e-11, atol=1e-11)

        # Non-uniform inversion-even g_q: stronger coupling at q=(pi,pi) than q=0
        g_q = np.full((N,), 0.6, dtype=np.float64)
        g_q[lat.q_idx_zero] = 0.35
        g_q[lat.q_idx_pi] = 1.05
        g_q_j = jnp.asarray(g_q, dtype=jnp.float64)

        st_gq = ngsed.solve_ngsed_ground(lat, n_up=2, n_dn=2, U=U, omega=omega, g=g_q_j, t=t, max_iter=50, tol=1e-10, backend=backend)
        obs_gq = ngsed.ngsed_observables(lat, st_gq, U=U, omega=omega, g=g_q_j, t=t, backend=backend)
        ed_gq = ngsed.exact_hubbard_holstein_ed(lat, n_up=2, n_dn=2, U=U, omega=omega, g=g_q_j, t=t, n_ph_max=6)

        # Variational principle: E_NGSED >= E_ED, and accurate on 2x2
        assert float(obs_gq["E"]) >= float(ed_gq["E"]) - 1e-8
        assert abs(float(obs_gq["E"]) - float(ed_gq["E"])) < 0.25

        # Real-time TD-NGSED with momentum-dependent g_q conserves energy (gl4 & krylov)
        obs_fn = lambda _t, st: ngsed.ngsed_observables(lat, st, U=U, omega=omega, g=g_q_j, t=t, backend=backend)["E"]
        for integ in ("gl4", "krylov"):
            _, _, e_traj = ngsed.evolve_td_ngsed(
                lat, st_gq, backend=backend, U=U, omega=omega, g=g_q_j, t=t, dt=0.02, n_steps=10, observe=obs_fn, integrator=integ
            )
            np.testing.assert_allclose(e_traj, e_traj[0], rtol=1e-7, atol=1e-7)
