"""Fast pure-JAX unit tests for calibrated trapped-ion Rabi–Hubbard physics (`arXiv:2110.03227`).

Runs with ZERO `quimb` dependency in core CPU CI (< 15 s):
- Verifies calibrated 171Yb+ Coulomb chain collective modes (SM Eqs. (S4)–(S9), Secs. V.B, V.C, VI.A);
- Verifies exact `gaussianx.fock` local & collective ground states and Schrödinger dynamics on N=2;
- Verifies exact 4N x 4N Holstein–Primakoff weak-coupling accuracy and strong-coupling parametric instability (SM Sec. VI.C, Fig. S10).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gaussianx as ng

rh = ng.rabi_hubbard


def test_calibrated_dynamics_modes_match_sm_sec_vi_a():
    """Calibrated 171Yb+ dynamics chains (N=2, 4, 16) match SM Sec. VI.A local & collective frequencies to < 0.5 kHz."""
    with jax.enable_x64():
        # N=2: w0 = 2 kHz, w_i = (0, 0) kHz, delta_k = (-29.25, +29.25) kHz
        s2 = rh.rabi_hubbard_dynamics_experiment(2, rh.TWO_PI * 7.0)
        np.testing.assert_allclose(s2.omega_0_khz, 2.0, atol=1e-12)
        np.testing.assert_allclose(s2.local_omega_khz, [0.0, 0.0], atol=0.1)
        np.testing.assert_allclose(s2.delta_k_khz, [-29.25, 29.25], atol=0.15)
        assert float(s2.delta_k_khz[0]) < 0.0 < float(s2.delta_k_khz[-1])

        # N=4: w0 = 2 kHz, w_i = (11.5, -6.5, -6.5, 11.5) kHz, delta_k = (-29.4, -5.1, 15.2, 29.3) kHz
        s4 = rh.rabi_hubbard_dynamics_experiment(4, rh.TWO_PI * 6.0)
        np.testing.assert_allclose(s4.omega_0_khz, 2.0, atol=1e-12)
        np.testing.assert_allclose(s4.local_omega_khz, [11.5, -6.5, -6.5, 11.5], atol=0.15)
        np.testing.assert_allclose(s4.delta_k_khz, [-29.4, -5.1, 15.2, 29.3], atol=0.2)

        # N=16: SM Sec. VI.A local & collective frequencies
        s16 = rh.rabi_hubbard_dynamics_experiment(16, rh.TWO_PI * 6.0)
        exp_wi_16 = [
            51.5, 35.9, 22.9, 11.7, 2.5, -4.1, -9.3, -11.1,
            -11.1, -9.3, -4.1, 2.5, 11.7, 22.9, 35.9, 51.5,
        ]
        exp_dk_16 = [
            -62.8, -50.0, -37.0, -26.0, -14.0, -4.0, 6.2, 15.2,
            23.8, 31.6, 38.9, 45.5, 51.4, 56.4, 60.4, 63.0,
        ]
        np.testing.assert_allclose(s16.omega_0_khz, 2.0, atol=1e-12)
        np.testing.assert_allclose(s16.local_omega_khz, exp_wi_16, atol=0.2)
        np.testing.assert_allclose(s16.delta_k_khz, exp_dk_16, atol=0.25)
        # Lab modes match measured spectrum within experimental calibration tolerance (< 0.5 kHz)
        lab_diff_khz = (np.asarray(s16.lab_modes_mhz) - np.asarray(s16.measured_modes_mhz)) * 1e3
        assert float(np.max(np.abs(lab_diff_khz))) < 0.5


def test_calibrated_qpt_and_uniform_chains_match_sm_sec_v():
    """QPT presets (N=2, 6, 10, 14, 16) and uniform chain satisfy delta_0 > 0, w0 ~ w_center, and exact g_c^mf."""
    with jax.enable_x64():
        for N in (2, 6, 10, 14, 16):
            sys = rh.rabi_hubbard_qpt_experiment(N, 0.0)
            assert sys.n_sites == N
            # All collective modes strictly positive with delta_0 near 2.0-2.2 kHz
            assert 1.8 < float(sys.delta_k_khz[0]) < 2.4
            assert float(sys.g_c_mf_khz) == pytest.approx(
                0.5 * np.sqrt(float(sys.omega_0_khz[0]) * float(sys.delta_k_khz[0])), rel=1e-12
            )
            # Trap frequency shift shifts all collective modes rigidly
            shifted = sys.with_trap_shift(0.3)
            np.testing.assert_allclose(
                shifted.delta_k_khz - sys.delta_k_khz, 0.3, atol=1e-12
            )

        # N=6 QPT lab modes match measured modes to < 0.5 kHz
        s6 = rh.rabi_hubbard_qpt_experiment(6, 0.0)
        diff6 = (np.asarray(s6.lab_modes_mhz) - np.asarray(s6.measured_modes_mhz)) * 1e3
        assert float(np.max(np.abs(diff6))) <= 0.50

        # Uniform chain SM Sec. V.B
        u10 = rh.rabi_hubbard_uniform_chain(10, rh.TWO_PI * 4.8)
        assert float(u10.delta_k_khz[0]) == pytest.approx(2.0, abs=1e-11)
        assert float(u10.omega_0_khz[0]) == pytest.approx(float(u10.local_omega_khz[5]), abs=1e-11)


@pytest.mark.slow
def test_exact_fock_ground_and_dynamics_n2():
    """Exact `gaussianx.fock` local & collective solvers agree on N=2 ground state and dynamics."""
    with jax.enable_x64():
        # Ground state below critical point: local vs collective basis match to < 1e-10
        s2_q = rh.rabi_hubbard_qpt_experiment(2, rh.TWO_PI * 2.5)
        g_loc = rh.exact_rabi_hubbard_fock_ground(s2_q, cutoff=12, mode_basis="local")
        g_col = rh.exact_rabi_hubbard_fock_ground(s2_q, cutoff=12, mode_basis="collective")
        np.testing.assert_allclose(g_loc.energy, g_col.energy, atol=1e-10)
        np.testing.assert_allclose(g_loc.sigma_z, g_col.sigma_z, atol=1e-10)
        np.testing.assert_allclose(g_loc.corr_xx, g_col.corr_xx, atol=1e-10)
        np.testing.assert_allclose(g_loc.n_local, g_col.n_local, atol=1e-10)
        np.testing.assert_allclose(g_loc.n_collective, g_col.n_collective, atol=1e-10)
        # Unbroken Z2 symmetry: <sigma_x> == 0
        np.testing.assert_allclose(g_loc.sigma_x, 0.0, atol=1e-11)

        # Dynamics at N=2, g = 2*pi*7 kHz (Fig. 3a-c): energy conserved, local==collective, S > 1 bit
        s2_d = rh.rabi_hubbard_dynamics_experiment(2, rh.TWO_PI * 7.0)
        d_loc = rh.exact_rabi_hubbard_fock_dynamics(
            s2_d, t_max=0.4, n_steps=40, cutoff=10, mode_basis="local", compute_entanglement=True
        )
        d_col = rh.exact_rabi_hubbard_fock_dynamics(
            s2_d, t_max=0.4, n_steps=40, cutoff=10, mode_basis="collective"
        )
        np.testing.assert_allclose(d_loc.energy, d_loc.energy[0], atol=1e-11)
        np.testing.assert_allclose(d_loc.sigma_z, d_col.sigma_z, atol=1e-5)
        np.testing.assert_allclose(d_loc.n_local, d_col.n_local, atol=1e-5)
        np.testing.assert_allclose(d_loc.n_collective, d_col.n_collective, atol=1e-5)
        # Phonon-enhanced entanglement exceeds 1-spin max of 1 bit (Fig. 3b peaks near 1.43 bits)
        assert d_loc.entanglement_bits is not None
        assert float(jnp.max(d_loc.entanglement_bits)) > 1.35
        assert float(jnp.min(d_loc.sigma_z[:, 0])) < -0.55


def test_holstein_primakoff_weak_match_and_strong_instability():
    """Holstein–Primakoff matches exact Fock at weak coupling and detects parametric instability at strong coupling (SM Fig. S10)."""
    with jax.enable_x64():
        times = jnp.linspace(0.0, 0.2, 41)

        # Weak coupling N=2, g = 2*pi*1 kHz: stable (max Re(eig) == 0) and tracks exact Fock closely
        s2_weak = rh.rabi_hubbard_dynamics_experiment(2, rh.TWO_PI * 1.0)
        hp_w = rh.holstein_primakoff_dynamics(s2_weak, times)
        ex_w = rh.exact_rabi_hubbard_fock_dynamics(
            s2_weak, t_max=0.2, n_steps=40, cutoff=6, mode_basis="local"
        )
        assert not hp_w.unstable
        assert hp_w.max_real_eig < 1e-9
        np.testing.assert_allclose(hp_w.sigma_z, ex_w.sigma_z, atol=5e-3)
        np.testing.assert_allclose(hp_w.n_local, ex_w.n_local, atol=5e-3)

        # N=4 and N=16: weak g=1 kHz is dynamically stable; strong g=6 kHz has positive real eigenvalue!
        for N in (4, 16):
            s_w = rh.rabi_hubbard_dynamics_experiment(N, rh.TWO_PI * 1.0)
            s_s = rh.rabi_hubbard_dynamics_experiment(N, rh.TWO_PI * 6.0)
            hp_nw = rh.holstein_primakoff_dynamics(s_w, jnp.array([0.0, 0.05]))
            hp_ns = rh.holstein_primakoff_dynamics(s_s, jnp.array([0.0, 0.05]))
            assert not hp_nw.unstable
            assert hp_nw.max_real_eig < 1e-8
            assert hp_ns.unstable
            assert hp_ns.max_real_eig > 20.0
            # Unstable HP violates the physical spin bound <sigma_z> >= -1 by t = 50 us
            assert float(jnp.min(hp_ns.sigma_z[-1])) < -1.0
