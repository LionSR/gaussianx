"""Unit and physics-invariant tests for `gaussianx.models.topological_wqed` (arXiv:1811.04390)."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gaussianx as ng
from gaussianx.models import topological_wqed as twq


def test_periodic_ssh_bath_has_both_bands_at_every_momentum():
    # In a one-cell ring the intra- and intercell bonds have the same endpoints.
    for n in (1, 2, 7):
        k = 2 * np.pi * np.arange(n) / n
        h = twq.build_ssh_bath_hamiltonian(n, J=1.0, delta=0.2, periodic=True)
        plane_waves = np.exp(1j * np.outer(np.arange(n), k)) / np.sqrt(n)
        f = -1.2 - 0.8 * np.exp(-1j * k)
        np.testing.assert_allclose(
            h[::2, 1::2] @ plane_waves, plane_waves * f, rtol=0, atol=2e-15
        )


def test_disorder_on_a_cut_ssh_bond_has_zero_response():
    def hoppings(noise):
        h = twq.build_ssh_single_excitation_hamiltonian(
            3, 1.0, 0.2, [(0, 1, 0.1, 0.3)], eps_2=noise
        )
        return h[2, 3] + h[4, 5] + h[6, 1]

    x = jnp.array([0.1, -0.3, 0.2])
    value, derivative = jax.jit(jax.value_and_grad(hoppings))(x)
    np.testing.assert_allclose(value, -1.8, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(derivative, [1.0, 1.0, 0.0])


def test_ssh_bond_phases_preserve_the_midgap_decay_length():
    # On an open chain all bond phases can be removed by site rotations.
    # The zero mode on B decays by |t_inter/t_intra| = 1/3 per cell.
    phase = np.exp(0.37j * np.arange(9))
    h = twq.build_ssh_single_excitation_hamiltonian(
        9,
        1.0,
        0.5,
        [(4, 0, 0.0, 0.4j)],
        eps_1=1.5 * (1 - phase),
        eps_2=0.5 * (1 - phase**2),
    )
    np.testing.assert_array_equal(h, h.T.conj())
    assert h[9, 0] == 0.4j
    energy, decay = twq.disorder_bound_state_inv_length(h, 4, one_sided=True)
    np.testing.assert_allclose([energy, decay], [0.0, np.log(3)], rtol=0, atol=1e-13)


def test_ssh_band_structure_topology_and_greens_functions():
    """Verify SSH dispersion, Zak phase, winding number, and complex Green's functions vs k-integral."""
    with jax.enable_x64():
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
    """Contour decomposition matches exact finite-chain dynamics (<1e-12) and the sum rule."""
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
        traj = np.asarray(ng.fock.evolve(H, psi0, ts))
        for k_t, t_val in enumerate(ts):
            dec = twq.single_qe_contour_decomposition(1.5, J=J, delta=delta, g=g, t=float(t_val))
            assert abs(traj[k_t, 0] - dec.C_e) < 1e-12

        # 3. Extended OBC edge-state pole Eq. (S22) matches N=40 full diagonalization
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
        assert e_hi_above > 2.0
        assert np.isnan(e_hi_below)
        # The symmetric middle bound state of the trivial bath exists only below d_mid (Fig. S4b)
        assert abs(twq.solve_two_qe_bound_states(d_mid - 0.1, 0, J=1.0, delta=0.5, g=0.8, sector="+")[1]) < 1.0
        assert np.isnan(twq.solve_two_qe_bound_states(d_mid + 0.1, 0, J=1.0, delta=0.5, g=0.8, sector="+")[1])

        # Antisymmetric/symmetric reflection symmetry: E_-(Delta) = -E_+(-Delta)
        ep_lo, ep_mid, ep_hi = twq.solve_two_qe_bound_states(0.3, 0, J=1.0, delta=0.5, g=0.8, sector="+")
        em_lo, em_mid, em_hi = twq.solve_two_qe_bound_states(-0.3, 0, J=1.0, delta=0.5, g=0.8, sector="-")
        assert float(ep_lo) == pytest.approx(-float(em_hi), abs=1e-12)
        assert float(ep_mid) == pytest.approx(-float(em_mid), abs=1e-12)

        # Exact dipolar coupling vanishes for delta < 0, x12 >= 0 and agrees with Markov at small g
        assert twq.exact_dipolar_coupling_midgap(0, J=1.0, delta=-0.3, g=0.4) < 1e-14
        j_ex = float(twq.exact_dipolar_coupling_midgap(1, J=1.0, delta=0.5, g=0.01))
        j_mk = abs(float(twq.markov_dipolar_midgap(1, J=1.0, delta=0.5, g=0.01)))
        assert abs(j_ex - j_mk) / j_mk < 1e-4
        # No symmetric middle bound state once the gap is small compared with g^2 / J (d_mid < 0)
        assert twq.two_qe_critical_detunings(0, J=1.0, delta=0.02, g=0.4)[1] < 0.0
        assert np.isnan(twq.exact_dipolar_coupling_midgap(0, J=1.0, delta=0.02, g=0.4))

        # Closed-form Eq. (15) equals the first-sheet self-energy at z = 0 for both topologies and orders
        xs = np.arange(-4, 5)
        for delta in (0.3, -0.3, 0.7, -0.7):
            closed = np.asarray(twq.markov_dipolar_midgap(xs, J=1.3, delta=delta, g=0.4))
            sigma = np.asarray(twq.self_energy_ab(0.0, xs, J=1.3, delta=delta, g=0.4)).real
            np.testing.assert_allclose(closed, sigma, atol=1e-15)
            assert np.all((closed != 0.0) == ((xs >= 0) if delta > 0 else (xs < 0)))


def test_bound_states_match_finite_chain_diagonalization():
    """Pole-equation energies and wavefunctions equal the gap eigenstates of a periodic chain."""
    with jax.enable_x64():
        J, delta, g, N = 1.0, 0.2, 0.4, 200
        c0 = N // 2
        js = np.arange(N) - c0

        # One emitter at Delta = 2.2 J (Fig. 3A, top row): E_BS = 2.33 J
        energies, residues = twq.solve_single_qe_bound_states(2.2, J=J, delta=delta, g=g)
        H = twq.build_ssh_single_excitation_hamiltonian(N, J, delta, [(c0, 0, 2.2, g)], periodic=True)
        evals, evecs = np.linalg.eigh(np.asarray(H))
        assert float(energies[2]) == pytest.approx(2.33, abs=5e-3)
        assert abs(evals[-1] - float(energies[2])) < 1e-12
        vec = evecs[:, -1] * np.sign(evecs[0, -1])
        bs = twq.single_qe_bound_state_wavefunction(float(energies[2]), js, J=J, delta=delta, g=g)
        assert vec[0] ** 2 == pytest.approx(float(residues[2]), abs=1e-12)
        np.testing.assert_allclose(vec[1::2], bs.C_a, atol=1e-12)
        np.testing.assert_allclose(vec[2::2], bs.C_b, atol=1e-12)
        # Upper gap: the two sublattices carry opposite signs
        assert bs.C_a[c0] > 0.0 > bs.C_b[c0]

        # Two emitters at A_c and B_{c+1}: every gap eigenvalue is a pole of the +/- sector
        for dlt in (0.5, -0.5):
            H2 = twq.build_ssh_single_excitation_hamiltonian(
                N, J, dlt, [(c0, 0, 0.3, 0.8), (c0 + 1, 1, 0.3, 0.8)], periodic=True
            )
            ev2 = np.linalg.eigvalsh(np.asarray(H2))
            gaps = ev2[(np.abs(ev2) > 2.0 * J + 1e-6) | (np.abs(ev2) < 2.0 * abs(dlt) * J - 1e-6)]
            poles = np.concatenate(
                [np.asarray(twq.solve_two_qe_bound_states(0.3, 1, J=J, delta=dlt, g=0.8, sector=sec)) for sec in "+-"]
            )
            poles = np.sort(poles[np.isfinite(poles)])
            assert len(poles) == len(gaps) >= 4
            np.testing.assert_allclose(gaps, poles, atol=1e-9)


def test_band_edge_power_law_and_collective_decay():
    """Branch-cut t^-3 law at a band edge and the topology-dependent collective decay (Eq. 19)."""
    with jax.enable_x64():
        # Lower band edge, Fig. S3 parameters: the edge detour dominates D(t) and follows |K_0|^2
        for t_val, rtol in ((200.0, 2e-3), (1000.0, 2e-4)):
            dec = twq.single_qe_contour_decomposition(-2.0, J=1.0, delta=0.5, g=0.2, t=t_val)
            k0 = float(twq.asymptotic_band_edge_decay(t_val, x0=-2.0, delta=0.5, g=0.2))
            assert abs(dec.bc_contributions[0]) ** 2 == pytest.approx(k0, rel=rtol)
        # |K_0|^2 is dimensionless: invariant under J, g, x0 -> s J, s g, s x0 and t -> t / s
        assert float(twq.asymptotic_band_edge_decay(50.0, x0=-3.0, delta=0.5, g=0.3, J=1.5)) == pytest.approx(
            float(twq.asymptotic_band_edge_decay(75.0, x0=-2.0, delta=0.5, g=0.2, J=1.0)), rel=1e-13
        )

        # Gamma_12^AB = Gamma_e sign(Delta) cos(k x12 - phi(k)) depends on the sign of delta through phi
        for delta in (0.5, -0.5):
            for Delta in (1.3, 1.65, -1.2, -1.8):
                k = math.acos((Delta**2 - 2.0 * (1.0 + delta**2)) / (2.0 * (1.0 - delta**2)))
                phi = float(twq.ssh_bloch_phase(k, delta=delta))
                gamma_e = float(twq.markov_decay_rate_single(Delta, delta=delta, g=0.1))
                for x12 in (-2, -1, 0, 1, 2):
                    _, gamma_12 = twq.markov_coupling_ab(x12, Delta, delta=delta, g=0.1)
                    assert gamma_12 == pytest.approx(gamma_e * math.copysign(1.0, Delta) * math.cos(k * x12 - phi), abs=1e-10)


def test_scattering_matches_t_matrix_and_published_formula():
    """Transmission amplitudes equal the T-matrix built from the bath Green's functions, and Eq. (21)."""
    with jax.enable_x64():
        J, eta = 1.0, 1e-12
        for delta in (0.5, -0.5):
            for band in (1, -1):
                # exp(i k j) moves to the right for band * sin(k) < 0; t(-k) = conj(t(k)) otherwise
                ks = -band * np.linspace(0.3, math.pi - 0.3, 9)
                fk = np.asarray(twq.ssh_bloch_coupling(ks, J=J, delta=delta))
                wk, phi = np.abs(fk), np.angle(fk)
                E = band * wk
                z = E + 1j * eta
                v_g = np.abs(np.asarray(twq.ssh_group_velocity(ks, J=J, delta=delta)))
                # Bloch amplitudes of the incoming wave on (A_0, B_0) and (A_0, B_x)
                amp_a, amp_b = 1.0 / math.sqrt(2.0), band * np.exp(-1j * phi) / math.sqrt(2.0)

                def greens(x):
                    return np.asarray(twq.ssh_greens_aa(z, 0, J=J, delta=delta)), np.asarray(
                        twq.ssh_greens_ab(z, x, J=J, delta=delta)
                    )

                # One emitter coupled to A_0 and B_0 with g alpha and g (1 - alpha), Eq. (20)
                Delta, g = 1.5 * band, 0.4
                g_aa, g_ab = greens(0)
                for alpha in (0.0, 0.3, 1.0):
                    ca, cb = g * alpha, g * (1.0 - alpha)
                    sigma = (ca**2 + cb**2) * g_aa + 2.0 * ca * cb * g_ab
                    t_ref = 1.0 - 1j * np.abs(ca * amp_a + cb * amp_b) ** 2 / (v_g * (z - Delta - sigma))
                    t_mod, _ = twq.scattering_1qe(ks, Delta, J=J, delta=delta, g=g, alpha=alpha, band=band)
                    np.testing.assert_allclose(np.asarray(t_mod), t_ref, atol=1e-9)

                # Two emitters on A_0 and B_x, Eq. (21)
                Delta, g = 1.65 * band, 0.1
                for x12 in (0, 2, 3):
                    g_aa, g_ab = greens(x12)
                    v = g * np.stack([amp_a * np.ones_like(ks), amp_b * np.exp(1j * ks * x12)], axis=-1)
                    M = (z - Delta - g**2 * g_aa)[:, None, None] * np.eye(2) - (g**2 * g_ab)[:, None, None] * (
                        1.0 - np.eye(2)
                    )
                    t_ref = 1.0 - 1j * np.einsum("ki,kij,kj->k", v.conj(), np.linalg.inv(M), v) / v_g
                    t_mod, _ = twq.scattering_2qe(ks, Delta, J=J, delta=delta, g=g, x12=x12, band=band)
                    np.testing.assert_allclose(np.asarray(t_mod), t_ref, atol=1e-9)
                    a_r = 2.0 * J**2 * (1.0 - delta**2) * (E - Delta) * np.sin(ks)
                    t_eq18 = a_r**2 / (
                        g**4 * wk**2 * np.exp(2j * (ks * x12 - phi)) - (g**2 * wk + band * 1j * a_r) ** 2
                    )
                    np.testing.assert_allclose(np.asarray(t_mod), t_eq18, atol=1e-12)


def test_batched_disorder_and_localization_length():
    """Batched disordered chains reproduce the clean 1/lambda and the chiral protection of the middle state."""
    with jax.enable_x64():
        rng = np.random.default_rng(3)
        n_cells, c0, delta, g = 41, 20, 0.5, 0.4
        eps = rng.uniform(-0.25, 0.25, (2, 6, n_cells))
        for Delta, one_sided in ((0.0, True), (2.06, False)):
            clean = twq.build_ssh_single_excitation_hamiltonian(n_cells, 1.0, delta, [(c0, 0, Delta, g)])
            e_bs, inv_len = twq.disorder_bound_state_inv_length(clean, c0, one_sided=one_sided)
            e_ref = float(twq.solve_single_qe_bound_states(Delta, delta=delta, g=g)[0][1 if one_sided else 2])
            bs = twq.single_qe_bound_state_wavefunction(e_ref, [0], delta=delta, g=g)
            assert float(e_bs) == pytest.approx(e_ref, abs=1e-9)
            assert float(inv_len) == pytest.approx(bs.inv_length, rel=2e-2)

        off = twq.build_ssh_single_excitation_hamiltonian(
            n_cells, 1.0, delta, [(c0, 0, 0.0, g)], eps_1=eps[0], eps_2=eps[1]
        )
        diag = twq.build_ssh_single_excitation_hamiltonian(
            n_cells, 1.0, delta, [(c0, 0, 0.0, g)], eps_a=eps[0], eps_b=eps[1]
        )
        assert off.shape == diag.shape == (6, 2 * n_cells + 1, 2 * n_cells + 1)
        single = twq.build_ssh_single_excitation_hamiltonian(
            n_cells, 1.0, delta, [(c0, 0, 0.0, g)], eps_1=eps[0, 3], eps_2=eps[1, 3]
        )
        np.testing.assert_array_equal(np.asarray(off[3]), np.asarray(single))
        e_off, inv_off = twq.disorder_bound_state_inv_length(off, c0, one_sided=True)
        e_diag, _ = twq.disorder_bound_state_inv_length(diag, c0, one_sided=True)
        assert np.max(np.abs(e_off)) < 1e-13 < np.min(np.abs(e_diag))
        assert inv_off.shape == (6,) and np.all(inv_off > 0.0)


def test_topological_spin_chain_matches_fock_ed_and_fermion_gaussian():
    """Cross-check U(1)-sector ED, SpinHamiltonian, SpinFock ED, and xi->0 FermionGaussian."""
    with jax.enable_x64():
        n_cells = 4  # N_e = 8 spins -> dim = 256 in SpinFock
        n_e = 2 * n_cells
        space = ng.fock.SpinFock(n_e, spin=0.5)
        sx_ops, sy_ops, sz_ops = space.spin_ops(pauli=True)

        for delta_sign in (+1, -1):
            xi, mu = 1.5, 0.35
            H_spin = twq.build_topological_spin_hamiltonian(n_cells, xi, mu, delta_sign=delta_sign)
            H_fock = ng.fock.compile_operator(H_spin, space)
            # Eq. (16): sum_{i<j} J_ij (s+_i s-_j + h.c.) - (mu / 2) sum_i sz_i
            sx, sy, sz = (jnp.stack(ops) for ops in (sx_ops, sy_ops, sz_ops))
            J_ij = twq.chiral_spin_couplings(n_cells, xi, delta_sign=delta_sign)
            exchange = sum(jnp.einsum("ij,iab,jbc->ac", J_ij, s, s) for s in (sx, sy))
            np.testing.assert_allclose(H_fock.to_dense(), 0.25 * exchange - 0.5 * mu * sz.sum(axis=0), atol=1e-14)
            e0_fock, psi_fock = ng.fock.ground_state(H_fock)

            # Verify SpinHamiltonian expectation on a generic SpinCoherent state matches Fock (<1e-13)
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
            H_spin_0 = twq.build_topological_spin_hamiltonian(n_cells, xi=0.0, mu=mu, delta_sign=delta_sign)
            e0_ed, _ = ng.fock.ground_state(ng.fock.compile_operator(H_spin_0, space))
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

