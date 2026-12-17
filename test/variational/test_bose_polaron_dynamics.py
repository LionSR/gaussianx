"""Tests for Shchadilova, Schmidt, Grusdt & Demler (arXiv:1604.06469) Bose polaron quench dynamics."""

import math

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.models.bose_polaron import quench_dynamics as qd


def test_lippmann_schwinger_polaron_and_bound_state_limits():
    """Verify saddle-point polaron energy, shifted resonance, and vacuum two-body dimer limit."""
    with jax.enable_x64():
        model = qd.BosePolaronQuenchModel.build(a_bb=0.05, cutoff=20.0, n_k=160)
        # Lippmann-Schwinger UV integral int_0^Lambda (k^2 dk / 2pi^2)(2 mu_red / k^2) = mu_red * Lambda / pi^2
        np.testing.assert_allclose(model.uv_sum, model.mu_red * 20.0 / (math.pi**2), rtol=1e-13)

        # Shifted resonance a0^{-1} > 0 for a_bb = 0.05 (moves resonance into positive 1/a_IB)
        a0_inv = model.a0_inv()
        assert 0.8 < a0_inv < 1.8

        # Weak-coupling attractive and repulsive polaron asymptotes
        e_att = float(model.polaron_energy(-4.0))
        e_rep = float(model.polaron_energy(6.0))
        assert -3.0 < e_att < -2.0
        assert 2.0 < e_rep < 3.2

        # Ideal BEC (a_bb = 0): a0^{-1} == 0 identically (since W_k == 1 and Omega_k == k^2 / (2 mu_red))
        ideal = qd.BosePolaronQuenchModel.build(a_bb=0.0, cutoff=20.0, n_k=160)
        np.testing.assert_allclose(ideal.a0_inv(), 0.0, atol=1e-13)
        # Vacuum / large-cutoff dimer binding energy -> -1 / (2 mu_red a_IB^2) = -1 / a_IB^2
        # (with finite-cutoff correction O(1 / (Lambda a_IB)))
        ideal_hi = qd.BosePolaronQuenchModel.build(a_bb=0.0, cutoff=200.0, n_k=240)
        de_2 = ideal_hi.bound_state_binding_energy(2.0)
        np.testing.assert_allclose(de_2, -4.0, rtol=3e-2)
        # No bound state on the attractive side
        assert math.isnan(ideal_hi.bound_state_binding_energy(-2.0))


def test_coherent_quench_energy_conservation_and_short_time_chevy_match():
    """Implicit midpoint conserves variational energy to 1e-13 and matches Chevy at short time & weak coupling."""
    with jax.enable_x64():
        model = qd.BosePolaronQuenchModel.build(a_bb=0.05, cutoff=20.0, n_k=120)
        for inv_a in (-2.0, 0.0, 2.5, 4.0):
            traj = qd.coherent_quench(model, inv_a, t_max=3.0, n_steps=1200)
            assert float(traj.energy_drift) < 1e-11
            np.testing.assert_allclose(float(jnp.abs(traj.overlap[0])), 1.0, atol=1e-15)
            assert float(jnp.min(traj.phonon_number)) >= -1e-14

        # Weak attractive coupling (1/a_IB = -4): Chevy and coherent state agree closely at short time
        t_short = jnp.linspace(0.0, 0.3, 121)
        coh = qd.coherent_quench(model, -4.0, t_max=0.3, n_steps=120)
        chv = qd.chevy_quench(model, -4.0, t_short)
        np.testing.assert_allclose(
            np.asarray(coh.phonon_number[:25]), np.asarray(chv.phonon_number[:25]), rtol=0.15, atol=1e-2
        )

        # Repulsive side (1/a_IB = 4.0): coherent state exhibits multi-phonon oscillations > 1,
        # whereas single-excitation Chevy is strictly bounded by N_ph <= 1.
        coh_rep = qd.coherent_quench(model, 4.0, t_max=4.0, n_steps=1600)
        chv_rep = qd.chevy_quench(model, 4.0, coh_rep.times)
        assert float(jnp.max(coh_rep.phonon_number)) > 1.5
        assert float(jnp.max(chv_rep.phonon_number)) <= 1.0 + 1e-12


def test_rf_spectrum_sum_rule_and_multiphonon_comb():
    """RF spectrum obeys unit sum rule and resolves equidistant multi-phonon peaks at 1/a_IB = 2.5."""
    with jax.enable_x64():
        model = qd.BosePolaronQuenchModel.build(a_bb=0.05, cutoff=20.0, n_k=140)
        w_grid = jnp.linspace(-40.0, 30.0, 701)
        dw = float(w_grid[1] - w_grid[0])

        # Sum rule check at attractive polaron 1/a_IB = -2.0
        traj_att = qd.coherent_quench(model, -2.0, t_max=10.0, n_steps=2000)
        A_att = qd.rf_spectrum_from_overlap(traj_att.times, traj_att.overlap, w_grid, eta=0.35)
        norm_att = float(jnp.sum(A_att) * dw / (2.0 * math.pi))
        np.testing.assert_allclose(norm_att, 1.0, rtol=3e-2)
        # Attractive polaron peak sits near E_pol(-2.0)
        w_peak = float(w_grid[int(jnp.argmax(A_att))])
        e_pol = float(model.polaron_energy(-2.0))
        np.testing.assert_allclose(w_peak, e_pol, atol=0.4)

        # Repulsive side 1/a_IB = 2.5: coherent quench displays multiple bound-state peaks spaced by |Delta E|
        traj_rep = qd.coherent_quench(model, 2.5, t_max=12.0, n_steps=2400)
        A_rep = qd.rf_spectrum_from_overlap(traj_rep.times, traj_rep.overlap, w_grid, eta=0.35)
        de = model.bound_state_binding_energy(2.5)
        assert de < -2.0
        e_pol_rep = float(model.polaron_energy(2.5))
        # Verify local maxima exist near E_pol + m * de for m = 0, 1, 2
        for m in (0, 1, 2):
            target = e_pol_rep + m * de
            mask = jnp.abs(w_grid - target) < 1.2
            assert float(jnp.max(jnp.where(mask, A_rep, 0.0))) > 0.05

        # Chevy and SCT ideal-BEC spectral sum rules
        ideal = qd.BosePolaronQuenchModel.build(a_bb=0.0, cutoff=20.0, n_k=120)
        A_chv = qd.chevy_rf_spectrum(ideal, -2.0, w_grid, eta=0.4)
        np.testing.assert_allclose(float(jnp.sum(A_chv) * dw / (2.0 * math.pi)), 1.0, rtol=3e-2)
        A_sct = qd.sct_rf_spectrum_ideal_bec(-2.0, w_grid, cutoff=20.0, eta=0.45, n_k=64, n_iters=18)
        np.testing.assert_allclose(float(jnp.sum(A_sct) * dw / (2.0 * math.pi)), 1.0, rtol=2e-2)
