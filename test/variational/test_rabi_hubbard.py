"""Fast pure-JAX unit tests for calibrated trapped-ion Rabi–Hubbard physics (`arXiv:2110.03227`).

Runs with ZERO `quimb` dependency in core CPU CI (< 15 s):
- Verifies 171Yb+ Coulomb chain collective modes against measured ones (SM Eqs. (S4)–(S9)) and the uniform chain of SM Sec. V.B;
- Verifies exact `gaussianx.fock` local & collective ground states and Schrödinger dynamics on N=2;
- Verifies exact 4N x 4N Holstein–Primakoff weak-coupling accuracy and strong-coupling parametric instability (SM Sec. VI.C, Fig. S10).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gaussianx as ng

rh = ng.rabi_hubbard


def _two_ions(g_khz):
    """Two ions 5.266 um apart, driven so that the collective modes have opposite signs."""
    return rh.rabi_hubbard_ion_chain((5.266,), 2.4422, 31.25, -27.25, rh.TWO_PI * g_khz)


def _four_ions(g_khz):
    """Four ions with two negative and two positive collective modes."""
    return rh.rabi_hubbard_ion_chain(
        (6.536, 6.113, 6.536), 2.4607, 31.28, -27.28, rh.TWO_PI * g_khz
    )


def test_ion_chain_modes_match_measured_frequencies():
    """Spacings and detunings alone give the local and collective frequencies measured on the ion trap."""
    with jax.enable_x64():
        s2 = _two_ions(7.0)
        np.testing.assert_allclose(s2.omega_0_khz, 2.0, atol=1e-12)
        np.testing.assert_allclose(s2.local_omega_khz, [0.0, 0.0], atol=0.1)
        np.testing.assert_allclose(s2.delta_k_khz, [-29.25, 29.25], atol=0.15)

        s4 = _four_ions(6.0)
        np.testing.assert_allclose(s4.omega_0_khz, 2.0, atol=1e-12)
        np.testing.assert_allclose(s4.local_omega_khz, [11.5, -6.5, -6.5, 11.5], atol=0.15)
        np.testing.assert_allclose(s4.delta_k_khz, [-29.4, -5.1, 15.2, 29.3], atol=0.2)

        measured_mhz = [2.3527, 2.386, 2.415, 2.439, 2.459, 2.4732]
        s6 = rh.rabi_hubbard_ion_chain(
            (5.847, 5.164, 4.990, 5.164, 5.847), 2.4732, 171.49, -73.54, 0.0
        )
        np.testing.assert_allclose(s6.lab_modes_mhz, measured_mhz, atol=0.5e-3)
        assert 1.8 < float(s6.delta_k_khz[0]) < 2.4
        assert float(s6.g_c_mf_khz) == pytest.approx(
            0.5 * np.sqrt(float(s6.omega_0_khz[0]) * float(s6.delta_k_khz[0])), rel=1e-12
        )
        # A trap-frequency shift moves all collective modes rigidly
        np.testing.assert_allclose(
            s6.with_trap_shift(0.3).delta_k_khz - s6.delta_k_khz, 0.3, atol=1e-12
        )


def test_uniform_chain_lowest_mode_and_central_spin_frequency():
    """The uniform chain of SM Sec. V.B has delta_0 = 2 kHz and w0 equal to the central ion's frequency."""
    with jax.enable_x64():
        u10 = rh.rabi_hubbard_uniform_chain(10, rh.TWO_PI * 4.8)
        assert float(u10.delta_k_khz[0]) == pytest.approx(2.0, abs=1e-11)
        assert float(u10.omega_0_khz[0]) == pytest.approx(float(u10.local_omega_khz[5]), abs=1e-11)


@pytest.mark.slow
def test_exact_fock_ground_and_dynamics_n2():
    """Exact `gaussianx.fock` local & collective solvers agree on N=2 ground state and dynamics."""
    with jax.enable_x64():
        # Ground state below critical point: local vs collective basis match to < 1e-10
        s2_q = rh.rabi_hubbard_ion_chain((5.262,), 2.4577, 88.0, -32.5, rh.TWO_PI * 2.5)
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
        s2_d = _two_ions(7.0)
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
        s2_weak = _two_ions(1.0)
        hp_w = rh.holstein_primakoff_dynamics(s2_weak, times)
        ex_w = rh.exact_rabi_hubbard_fock_dynamics(
            s2_weak, t_max=0.2, n_steps=40, cutoff=6, mode_basis="local"
        )
        assert not hp_w.unstable
        assert hp_w.max_real_eig < 1e-9
        np.testing.assert_allclose(hp_w.sigma_z, ex_w.sigma_z, atol=5e-3)
        np.testing.assert_allclose(hp_w.n_local, ex_w.n_local, atol=5e-3)

        # N=4: weak g=1 kHz is dynamically stable; strong g=6 kHz has a positive real eigenvalue
        hp_nw = rh.holstein_primakoff_dynamics(_four_ions(1.0), jnp.array([0.0, 0.05]))
        hp_ns = rh.holstein_primakoff_dynamics(_four_ions(6.0), jnp.array([0.0, 0.05]))
        assert not hp_nw.unstable
        assert hp_nw.max_real_eig < 1e-8
        assert hp_ns.unstable
        assert hp_ns.max_real_eig > 20.0
        # Unstable HP violates the physical spin bound <sigma_z> >= -1 by t = 50 us
        assert float(jnp.min(hp_ns.sigma_z[-1])) < -1.0
