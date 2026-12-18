"""Unit and physics-invariant tests for `gaussianx.models.topological_wqed` (arXiv:1811.04390)."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gaussianx as ng
from gaussianx.models import topological_wqed as twq


def test_ssh_band_structure_topology_and_greens_functions():
    """Verify SSH dispersion, Zak phase, winding number, and complex Green's functions vs k-integral."""
    with jax.enable_x64():
        params = twq.SSHBathParams(J=1.0, delta=0.3, Delta=0.0, g=0.4, n_cells=40)
        leaves, treedef = jax.tree.flatten(params)
        rebuilt = jax.tree.unflatten(treedef, leaves)
        assert rebuilt.n_cells == 40
        assert float(rebuilt.delta) == pytest.approx(0.3)

        # Winding number & Zak phase
        assert twq.ssh_winding_number(0.3) == 0
        assert twq.ssh_winding_number(-0.3) == 1
        assert twq.ssh_zak_phase(0.3) == pytest.approx(0.0, abs=1e-12)
        assert twq.ssh_zak_phase(-0.3) == pytest.approx(math.pi, abs=1e-12)

        # Dispersion edges
        e_lo, e_mid_lo, e_mid_hi, e_hi = twq.ssh_band_edges(J=1.2, delta=-0.25)
        assert e_lo == pytest.approx(-2.4)
        assert e_mid_lo == pytest.approx(-0.6)
        assert e_mid_hi == pytest.approx(0.6)
        assert e_hi == pytest.approx(2.4)
        assert float(twq.ssh_dispersion(0.0, J=1.2, delta=-0.25)) == pytest.approx(2.4)
        assert float(twq.ssh_dispersion(math.pi, J=1.2, delta=-0.25)) == pytest.approx(0.6)

        # Complex Green's functions across all 4 quadrants vs dense k-integral
        J, delta = 1.0, 0.3
        ks = np.linspace(-np.pi, np.pi, 32768, endpoint=False)
        fk = -J * ((1.0 + delta) + (1.0 - delta) * np.exp(-1j * ks))
        w2 = np.abs(fk) ** 2

        for z in [0.25 + 0.15j, -1.4 + 0.08j, 1.4 - 0.08j, 2.5 + 0.05j, -2.5 - 0.05j]:
            for x in [-2, -1, 0, 1, 2]:
                gaa_ref = np.mean(z * np.exp(1j * ks * x) / (z**2 - w2))
                gab_ref = np.mean(np.conj(fk) * np.exp(1j * ks * x) / (z**2 - w2))
                gaa = complex(twq.ssh_greens_aa(z, x, J=J, delta=delta, sheet=1))
                gab = complex(twq.ssh_greens_ab(z, x, J=J, delta=delta, sheet=1))
                assert abs(gaa - gaa_ref) < 1e-13
                assert abs(gab - gab_ref) < 1e-13

        # Self-energy analytic derivative vs exact JAX autodiff (<1e-14)
        z0 = jnp.asarray(1.3 - 0.25j, dtype=jnp.complex128)
        d_re = jax.jacfwd(lambda x: jnp.real(twq.self_energy_single(x + 1j * z0.imag, J=1.0, delta=0.5, g=0.4)))(
            z0.real
        )
        d_im = jax.jacfwd(lambda x: jnp.imag(twq.self_energy_single(x + 1j * z0.imag, J=1.0, delta=0.5, g=0.4)))(
            z0.real
        )
        exact_d = complex(twq.self_energy_single_deriv(z0, J=1.0, delta=0.5, g=0.4))
        assert abs(exact_d - complex(float(d_re), float(d_im))) < 1e-14


@pytest.mark.parametrize("delta", [0.2, -0.2, 0.5, -0.5])
def test_chiral_midgap_bound_state_exact_properties(delta):
    """Chiral mid-gap BS has C_{j,a} = 0 (<1e-14), strict one-sided C_{j,b}, exact xi and residue."""
    with jax.enable_x64():
        J, g = 1.0, 0.4
        energies, residues = twq.solve_single_qe_bound_states(0.0, J=J, delta=delta, g=g)
        assert abs(energies[1]) < 1e-14
        r0_exact = 1.0 / (1.0 + g**2 / (4.0 * J**2 * abs(delta)))
        assert residues[1] == pytest.approx(r0_exact, rel=1e-14, abs=1e-14)

        js = np.arange(-50, 51)
        bs = twq.single_qe_bound_state_wavefunction(energies[1], js, J=J, delta=delta, g=g, sublattice="A")

        # Exact vanishing on sublattice A
        assert np.max(np.abs(bs.C_a)) < 1e-14

        # Exact one-sided localization on sublattice B
        if delta > 0:
            assert np.max(np.abs(bs.C_b[js < 0])) < 1e-14
            # Check exact analytical formula for j >= 0
            j_pos = js[js >= 0]
            expected = (g * bs.C_e / (J * (1.0 + delta))) * ((-1.0) ** j_pos) * (
                ((1.0 - delta) / (1.0 + delta)) ** j_pos
            )
            np.testing.assert_allclose(bs.C_b[js >= 0], expected, atol=1e-14)
        else:
            assert np.max(np.abs(bs.C_b[js >= 0])) < 1e-14

        # Exact localization length xi = 1 / ln((1 + |delta|) / (1 - |delta|))
        xi_exact = float(twq.chiral_localization_length(delta))
        assert bs.inv_length == pytest.approx(1.0 / xi_exact, rel=1e-14)

        # Normalization |C_e|^2 + sum(|C_a|^2 + |C_b|^2) == 1
        norm = bs.C_e**2 + float(np.sum(bs.C_a**2 + bs.C_b**2))
        assert norm == pytest.approx(1.0, abs=1e-11)


def test_off_diagonal_disorder_chiral_protection():
    """Off-diagonal disorder preserves E_BS = 0 and C_{j,a} = 0 to machine precision."""
    with jax.enable_x64():
        rng = np.random.default_rng(7)
        n_cells = 41
        c0 = n_cells // 2
        w = 0.5
        H = twq.build_ssh_single_excitation_hamiltonian(
            n_cells,
            J=1.0,
            delta=0.2,
            emitters=[(c0, 0, 0.0, 0.4)],
            periodic=False,
            eps_1=rng.uniform(-w / 2, w / 2, n_cells),
            eps_2=rng.uniform(-w / 2, w / 2, n_cells),
        )
        evals, evecs = np.linalg.eigh(np.asarray(H))
        idx = int(np.argmax(np.abs(evecs[0, :])))
        assert abs(evals[idx]) < 1e-13
        ca = evecs[1::2, idx]
        assert np.max(np.abs(ca)) < 1e-13


def test_finite_chain_vs_contour_dynamics_and_propagators():
    """Contour decomposition matches exact finite-chain dynamics (<1e-12), sum rule, and expm/Krylov."""
    with jax.enable_x64():
        J, delta, g = 1.0, 0.5, 0.4
        # 1. Exact sum rule C_e(0) == 1 across band-gap and in-band detunings
        for Delta in [-2.5, -1.5, 0.0, 1.5, 2.5]:
            dec = twq.single_qe_contour_decomposition(Delta, J=J, delta=delta, g=g, t=0.0)
            assert abs(dec.C_e - 1.0) < 1e-12

        # 2. Finite PBC chain (N=250) vs infinite-bath contour at Delta = 1.5
        N = 250
        H = twq.build_ssh_single_excitation_hamiltonian(
            N, J=J, delta=delta, emitters=[(N // 2, 0, 1.5, g)], periodic=True
        )
        psi0 = jnp.zeros((2 * N + 1,), dtype=jnp.complex128).at[0].set(1.0)
        ts = np.array([0.0, 2.0, 8.0, 20.0])
        traj = np.asarray(twq.evolve_single_excitation(H, psi0, ts))
        for k_t, t_val in enumerate(ts):
            dec = twq.single_qe_contour_decomposition(1.5, J=J, delta=delta, g=g, t=float(t_val))
            assert abs(traj[k_t, 0] - dec.C_e) < 1e-12

        # 3. Single-step expm & Krylov propagators agree with eigendecomposition (<1e-13)
        H_small = twq.build_ssh_single_excitation_hamiltonian(
            20, J=J, delta=0.3, emitters=[(10, 0, 0.0, g)], periodic=False
        )
        v0 = jnp.zeros((41,), dtype=jnp.complex128).at[0].set(1.0)
        psi_eig = twq.evolve_single_excitation(H_small, v0, [0.5])[0]
        psi_expm = twq.evolve_single_excitation_expm(H_small, v0, 0.5, method="expm")
        psi_kry = twq.evolve_single_excitation_expm(H_small, v0, 0.5, method="krylov", krylov_m=30)
        np.testing.assert_allclose(psi_expm, psi_eig, atol=1e-13)
        np.testing.assert_allclose(psi_kry, psi_eig, atol=1e-13)

        # 4. Extended OBC edge-state pole Eq. (S22) matches N=40 full diagonalization
        _, _, w0_s22 = twq.extended_edge_green_poles_1qe(40, J=1.0, delta=-0.3, g=0.2, qe_cell=19, qe_sub=1)
        H_40 = twq.build_ssh_single_excitation_hamiltonian(
            40, J=1.0, delta=-0.3, emitters=[(19, 1, 0.0, 0.2)], periodic=False
        )
        ev40 = np.linalg.eigvalsh(np.asarray(H_40))
        w0_exact = float(np.sort(np.abs(ev40))[1])
        assert abs(w0_s22 - w0_exact) / w0_exact < 1e-5


def test_two_qe_bound_states_and_dipolar_coupling():
    """Verify two-QE critical detunings, symmetry E_-(Delta) = -E_+(-Delta), and chiral dipolar coupling."""
    with jax.enable_x64():
        d_out, d_mid = twq.two_qe_critical_detunings(0, J=1.0, delta=0.5, g=0.8)
        assert d_out == pytest.approx(2.0 - 0.64 * 0.5 / 1.5, rel=1e-13)
        assert d_mid == pytest.approx(1.0 - 0.64 * 0.5 / 1.5, rel=1e-13)

        # Above d_out -> upper BS exists; below d_out -> ceases to exist
        _, _, e_hi_above = twq.solve_two_qe_bound_states(d_out + 0.1, 0, J=1.0, delta=0.5, g=0.8, sector="+")
        _, _, e_hi_below = twq.solve_two_qe_bound_states(d_out - 0.1, 0, J=1.0, delta=0.5, g=0.8, sector="+")
        assert e_hi_above is not None and e_hi_above > 2.0
        assert e_hi_below is None

        # Antisymmetric/symmetric reflection symmetry: E_-(Delta) = -E_+(-Delta)
        ep_lo, ep_mid, ep_hi = twq.solve_two_qe_bound_states(0.3, 0, J=1.0, delta=0.5, g=0.8, sector="+")
        em_lo, em_mid, em_hi = twq.solve_two_qe_bound_states(-0.3, 0, J=1.0, delta=0.5, g=0.8, sector="-")
        assert ep_lo is not None and em_hi is not None and ep_lo == pytest.approx(-em_hi, abs=1e-12)
        assert ep_mid is not None and em_mid is not None and ep_mid == pytest.approx(-em_mid, abs=1e-12)

        # Exact dipolar coupling vanishes for delta < 0, x12 >= 0 and agrees with Markov at small g
        assert twq.exact_dipolar_coupling_midgap(0, J=1.0, delta=-0.3, g=0.4) < 1e-14
        j_ex = twq.exact_dipolar_coupling_midgap(1, J=1.0, delta=0.5, g=0.01)
        j_mk = abs(float(twq.markov_dipolar_midgap(1, J=1.0, delta=0.5, g=0.01)))
        assert abs(j_ex - j_mk) / j_mk < 1e-4


def test_topological_spin_chain_matches_fock_ed_and_fermion_gaussian():
    """Cross-check U(1)-sector ED, SpinHamiltonian, OperatorSum/SpinFock ED, and xi->0 FermionGaussian."""
    with jax.enable_x64():
        n_cells = 4  # N_e = 8 spins -> dim = 256 in SpinFock
        n_e = 2 * n_cells
        space = ng.fock.SpinFock(n_e, spin=0.5)
        sx_ops, _, sz_ops = space.spin_ops(pauli=True)

        for delta_sign in (+1, -1):
            xi, mu = 1.5, 0.35
            H_sum = twq.build_topological_spin_operator_sum(n_cells, xi, mu, delta_sign=delta_sign)
            H_fock = ng.fock.compile_operator(H_sum, space)
            e0_fock, psi_fock = ng.fock.ground_state(H_fock)

            # Verify SpinHamiltonian expectation on a generic SpinCoherent state matches Fock (<1e-13)
            H_spin = twq.build_topological_spin_hamiltonian(n_cells, xi, mu, delta_sign=delta_sign)
            sc = ng.vqs.SpinCoherent.from_angles(
                jnp.linspace(0.3, 1.4, n_e), jnp.linspace(-0.5, 0.7, n_e)
            )
            psi_sc = ng.fock.state_vector(sc, space)
            e_sc_fock = float(ng.fock.expect(H_fock, psi_sc).real)
            e_sc_var = float(sc.expect(H_spin))
            assert abs(e_sc_var - e_sc_fock) < 1e-13

            # Verify U(1) sector solver across all sectors matches exact SpinFock ground state (<1e-13)
            sec_energies = []
            sec_states = []
            for n_up in range(n_e + 1):
                ek, psik = twq.solve_spin_chain_u1_sector(
                    n_cells, n_up, xi, mu=mu, delta_sign=delta_sign, dense_threshold=512
                )
                sec_energies.append(ek)
                sec_states.append((n_up, psik))
            best_i = int(np.argmin(sec_energies))
            best_n_up, best_psi = sec_states[best_i]
            assert abs(sec_energies[best_i] - float(e0_fock)) < 1e-13

            # Verify matrix-free Lanczos path (dense_threshold=0) agrees with dense (<1e-11)
            e_lan, psi_lan = twq.solve_spin_chain_u1_sector(
                n_cells, best_n_up, xi, mu=mu, delta_sign=delta_sign, dense_threshold=0, tol=1e-12
            )
            assert abs(e_lan - sec_energies[best_i]) < 1e-11

            # Verify connected correlations C_z(r), C_x(r) against exact SpinFock (for non-degenerate delta > 0)
            if delta_sign > 0:
                r_vals, cz_u1, cx_u1 = twq.spin_chain_correlations_u1(
                    best_psi, n_cells, best_n_up, ref_site=2, max_r=5
                )
                m0z = float(ng.fock.expect(sz_ops[2], psi_fock).real)
                for r in r_vals:
                    mrz = float(ng.fock.expect(sz_ops[2 + r], psi_fock).real)
                    cz_ref = float(ng.fock.expect(sz_ops[2] @ sz_ops[2 + r], psi_fock).real) - m0z * mrz
                    cx_ref = float(ng.fock.expect(sx_ops[2] @ sx_ops[2 + r], psi_fock).real)
                    assert abs(cz_u1[r] - cz_ref) < 1e-12
                    assert abs(cx_u1[r] - cx_ref) < 1e-12

        # Exact xi -> 0+ free-fermion FermionGaussian limit vs SpinFock ED (<1e-13)
        for delta_sign, mu in [(+1, 0.3), (+1, 1.4), (-1, 0.3)]:
            fg, e_fg, mz_fg = twq.nearest_neighbor_fermion_gaussian_limit(
                n_cells, mu=mu, delta_sign=delta_sign
            )
            assert isinstance(fg, ng.vqs.FermionGaussian)
            H_sum_0 = twq.build_topological_spin_operator_sum(n_cells, xi=0.0, mu=mu, delta_sign=delta_sign)
            e0_ed, _ = ng.fock.ground_state(ng.fock.compile_operator(H_sum_0, space))
            assert abs(e_fg - float(e0_ed)) < 1e-13
            if delta_sign > 0 and mu < 1.0:
                assert mz_fg == pytest.approx(0.0, abs=1e-14)
            elif delta_sign > 0 and mu > 1.0:
                assert mz_fg == pytest.approx(1.0, abs=1e-14)


def test_single_photon_scattering_unitarity_and_eit():
    """Verify exact scattering unitarity |t|^2 + |r|^2 = 1 (<1e-14), alpha symmetry, and EIT peak."""
    with jax.enable_x64():
        ks = jnp.linspace(0.05, math.pi - 0.05, 50)
        # 1-QE scattering unitarity and alpha <-> 1 - alpha symmetry
        for delta in (0.5, -0.5):
            for band in (1, -1):
                for alpha in (0.0, 0.3, 0.7, 1.0):
                    t1, r1 = twq.scattering_1qe(ks, 1.5 * band, J=1.0, delta=delta, g=0.4, alpha=alpha, band=band)
                    unitarity = np.asarray(jnp.abs(t1) ** 2 + jnp.abs(r1) ** 2)
                    np.testing.assert_allclose(unitarity, 1.0, atol=1e-14)

                t_a, _ = twq.scattering_1qe(ks, 1.5 * band, J=1.0, delta=delta, g=0.4, alpha=0.3, band=band)
                t_b, _ = twq.scattering_1qe(ks, 1.5 * band, J=1.0, delta=delta, g=0.4, alpha=0.7, band=band)
                np.testing.assert_allclose(np.asarray(t_a), np.asarray(t_b), atol=1e-14)

        # 2-QE scattering unitarity
        for delta in (0.5, -0.5):
            for x12 in (0, 1, 2, 3):
                for band in (1, -1):
                    t2, r2 = twq.scattering_2qe(ks, 1.65 * band, J=1.0, delta=delta, g=0.1, x12=x12, band=band)
                    unitarity = np.asarray(jnp.abs(t2) ** 2 + jnp.abs(r2) ** 2)
                    np.testing.assert_allclose(unitarity, 1.0, atol=1e-14)

        # Fig. 5B topological subradiance vs V-type EIT peak
        detunings = twq.find_subradiant_detunings(2, J=1.0, delta=0.5, band=1)
        assert len(detunings) >= 1
        delta_s = float(detunings[np.argmin(np.abs(detunings - 1.65))])
        assert delta_s == pytest.approx(1.651487, abs=1e-4)

        # At delta = +0.5, Gamma_12 = +/- Gamma_e (perfect dark state) and J_12 = 0
        gamma_e = float(twq.markov_decay_rate_single(delta_s, J=1.0, delta=0.5, g=0.1))
        j12_triv, g12_triv = twq.markov_coupling_ab(2, delta_s, J=1.0, delta=0.5, g=0.1)
        assert abs(j12_triv) < 1e-10
        assert abs(abs(g12_triv) - gamma_e) < 1e-10

        # At delta = -0.5, EIT peak reaches exact perfect transmission |t_2QE|^2 == 1
        w_eit = twq.two_qe_eit_frequency(delta_s, x12=2, J=1.0, delta=-0.5, g=0.1)
        assert (w_eit - delta_s) / gamma_e == pytest.approx(0.5255, abs=1e-2)
        k_scan = jnp.linspace(0.5, 2.5, 4000)
        t_topo, _ = twq.scattering_2qe(k_scan, delta_s, J=1.0, delta=-0.5, g=0.1, x12=2, band=1)
        assert float(jnp.max(jnp.abs(t_topo) ** 2)) == pytest.approx(1.0, abs=1e-6)


def test_topological_spin_chain_matches_quimb_dmrg2():
    """Cross-check exact U(1)-sector ED against bond-dim-4 MPO quimb.tensor.DMRG2 at N_e = 12."""
    qtn = pytest.importorskip("quimb.tensor")
    with jax.enable_x64():
        n_cells = 6  # N_e = 12 spins
        xi = 2.0
        lam = -math.exp(-1.0 / xi)
        I2 = np.eye(2, dtype=np.float64)
        sp = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
        sm = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
        arrays = []
        N = 2 * n_cells
        for site in range(N):
            W = np.zeros((4, 4, 2, 2), dtype=np.float64)
            W[0, 0] = I2
            W[3, 3] = I2
            if site % 2 == 0:
                W[0, 1] = sp
                W[0, 2] = sm
                W[1, 1] = I2
                W[2, 2] = I2
            else:
                W[1, 3] = sm
                W[2, 3] = sp
                W[1, 1] = lam * I2
                W[2, 2] = lam * I2
            arrays.append(W[0] if site == 0 else (W[:, 3] if site == N - 1 else W))
        mpo = qtn.MatrixProductOperator(arrays, shape="lrud")
        dmrg = qtn.DMRG2(mpo, bond_dims=[16, 32, 64], cutoffs=1e-12)
        dmrg.solve(tol=1e-11, verbosity=0)

        e0_u1, psi_u1 = twq.solve_spin_chain_u1_sector(n_cells, n_cells, xi, dense_threshold=0, tol=1e-12)
        assert abs(e0_u1 - float(dmrg.energy)) < 1e-10

        _, cz_u1, cx_u1 = twq.spin_chain_correlations_u1(psi_u1, n_cells, n_cells, ref_site=4, max_r=5)
        sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
        sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.float64)
        psi_mps = dmrg.state
        for r in range(1, 6):
            cz_dmrg = float(np.real(psi_mps.correlation(sz, 4, 4 + r)))
            cx_dmrg = float(np.real(psi_mps.correlation(sx, 4, 4 + r)))
            assert abs(cz_u1[r] - cz_dmrg) < 1e-8
            assert abs(cx_u1[r] - cx_dmrg) < 1e-8

