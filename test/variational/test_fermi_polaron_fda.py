"""Unit tests for Layer 3 fermion_fda and Layer 4 heavy_fda (arXiv:1702.08587)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.fock import FermionFock
from gaussianx.models.fermi_polaron import heavy_fda as hfda
from gaussianx.observable import fermion_fda as fda


def _unitary_expm(h_mat: jax.Array, t: float) -> jax.Array:
    """Exact unitary propagator exp(-i H t) via spectral decomposition."""
    evals, evecs = jnp.linalg.eigh(h_mat)
    return (evecs * jnp.exp(-1j * evals * t)[None, :]) @ jnp.conj(evecs).T


def _many_body_quad(h_sp: jax.Array, c_list: list[jax.Array], cd_list: list[jax.Array]) -> jax.Array:
    n = h_sp.shape[0]
    dim = c_list[0].shape[0]
    h_mb = jnp.zeros((dim, dim), dtype=jnp.complex128)
    for a in range(n):
        for b in range(n):
            val = h_sp[a, b]
            if abs(complex(val)) > 0.0:
                h_mb = h_mb + val * (cd_list[a] @ c_list[b])
    return h_mb


def test_fda_matches_exact_fock_grand_canonical() -> None:
    """Exact Levitov–Klich determinant matches full 2^N Fock grand-canonical trace to < 1e-13."""
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(2026)
    n_modes = 6
    a1 = rng.normal(size=(n_modes, n_modes)) + 1j * rng.normal(size=(n_modes, n_modes))
    a2 = rng.normal(size=(n_modes, n_modes)) + 1j * rng.normal(size=(n_modes, n_modes))
    h_i = jnp.asarray(0.5 * (a1 + a1.conj().T), dtype=jnp.complex128)
    h_f = jnp.asarray(0.5 * (a2 + a2.conj().T), dtype=jnp.complex128)

    space = FermionFock(n_modes=n_modes)
    c_list, cd_list = space.fermion_ops()
    H_i = _many_body_quad(h_i, c_list, cd_list)
    H_f = _many_body_quad(h_f, c_list, cd_list)
    N_op = sum(cd_list[m] @ c_list[m] for m in range(n_modes))

    mu = 0.25
    temp = 0.7
    beta = 1.0 / temp
    # Exact grand-canonical density matrix in full 2^N Fock space
    eig_H, vec_H = jnp.linalg.eigh(H_i - mu * N_op)
    weights = jnp.exp(-beta * (eig_H - jnp.min(eig_H)))
    weights = weights / jnp.sum(weights)
    rho_i = (vec_H * weights[None, :]) @ jnp.conj(vec_H).T

    times = np.array([0.0, 0.37, 1.25, 2.8])
    sys = fda.diagonalize_fda_pair(h_i, h_f)
    occ_i = fda.fermi_dirac(sys.e_init, mu, temp)

    s_ramsey = np.asarray(fda.fda_ramsey_overlap(sys.e_init, sys.e_final, sys.overlap_u, occ_i, jnp.asarray(times)))
    s_echo = np.asarray(fda.fda_spin_echo_overlap(sys.e_init, sys.e_final, sys.overlap_u, occ_i, jnp.asarray(times)))

    for idx, t in enumerate(times):
        u_i_pos = _unitary_expm(H_i, -t)  # exp(+i H_i t)
        u_f_neg = _unitary_expm(H_f, t)  # exp(-i H_f t)
        ref_ramsey = complex(jnp.trace(rho_i @ u_i_pos @ u_f_neg))
        assert abs(s_ramsey[idx] - ref_ramsey) < 1e-13

        u_ih_pos = _unitary_expm(H_i, -0.5 * t)
        u_fh_pos = _unitary_expm(H_f, -0.5 * t)
        u_ih_neg = _unitary_expm(H_i, 0.5 * t)
        u_fh_neg = _unitary_expm(H_f, 0.5 * t)
        ref_echo = complex(jnp.trace(rho_i @ u_ih_pos @ u_fh_pos @ u_ih_neg @ u_fh_neg))
        assert abs(s_echo[idx] - ref_echo) < 1e-13

    # Also check fda_general_product at t = 1.25
    t_val = 1.25
    ui_sp = _unitary_expm(h_i, -t_val)
    uf_sp = _unitary_expm(h_f, t_val)
    s_gen = complex(fda.fda_general_product(h_i, occ_i, [ui_sp, uf_sp]))
    assert abs(s_gen - s_ramsey[2]) < 1e-13


def test_chemical_potential_free_fermi_limits() -> None:
    """Verify exact 3D and 2D chemical potential mu(T) against Sommerfeld and exact limits."""
    assert abs(fda.chemical_potential_free_fermi(0.0, dim=3) - 1.0) < 1e-14
    t_low = 0.05
    mu_sommerfeld = 1.0 - (math.pi**2 / 12.0) * (t_low**2)
    mu_num = fda.chemical_potential_free_fermi(t_low, dim=3)
    assert abs(mu_num - mu_sommerfeld) < 2e-4
    # High-T classical Boltzmann limit: mu(T) < 0 at T = 1.0
    assert fda.chemical_potential_free_fermi(1.0, dim=3) < 0.0
    # 2D closed form: mu(T) = T ln(exp(1/T) - 1)
    t_2d = 0.4
    assert abs(fda.chemical_potential_free_fermi(t_2d, dim=2) - t_2d * math.log(math.expm1(1.0 / t_2d))) < 1e-14


def test_anderson_fano_bound_state_fumi_and_tan_ope() -> None:
    """Verify exact two-channel bound state, Fumi's theorem, and Braaten–Tan OPE tail."""
    jax.config.update("jax_enable_x64", True)
    grid = hfda.build_radial_box_grid(box_radius=180.0, k_dense=2.2, k_max=2500.0, n_uv=100)

    # Repulsive bound state at inv_a=1.0, r*=0.71
    h_rep, has_mol = hfda.build_anderson_fano_hamiltonian(grid, inv_a=1.0, r_star=0.71)
    assert has_mol
    e_rep = np.linalg.eigvalsh(h_rep)
    eb_exact = hfda.bound_state_energy(1.0, r_star=0.71)
    assert eb_exact is not None
    assert abs(e_rep[0] - eb_exact) < 1e-4

    # Fumi level-shift sum in attractive & mixed regimes converges O(1/R) to exact Fumi's theorem
    grid_fine = hfda.build_radial_box_grid(box_radius=360.0, k_dense=1.5, k_max=2500.0, n_uv=100)
    for inv_a in (-0.91, -0.10):
        errs = []
        for g in (grid, grid_fine):
            e0 = g.k**2
            n_f = int(np.sum(e0 <= 1.0))
            ef_box = float(0.5 * (e0[n_f - 1] + e0[n_f]))
            h_mat, _ = hfda.build_anderson_fano_hamiltonian(g, inv_a=inv_a, r_star=0.71)
            ef = np.linalg.eigvalsh(h_mat)
            box_shift = float(np.sum(ef[:n_f] - e0[:n_f]))
            fumi_val = hfda.fumi_energy(inv_a, r_star=0.71, ef=ef_box)
            errs.append(abs(box_shift - fumi_val))
        assert errs[1] < 0.005
        assert errs[1] < 0.65 * errs[0]

    # Tan contact and OPE crossover scaling at inv_a_i = -0.5, inv_a_f = -4.0
    c_val = hfda.tan_contact_heavy_impurity(-0.5)
    assert abs(c_val - 3.571405) < 1e-4
    a_10 = float(hfda.tan_ope_rf_tail(10.0, -0.5, -4.0))
    a_100 = float(hfda.tan_ope_rf_tail(100.0, -0.5, -4.0))
    assert abs(a_10 - 4.2344e-3) < 1e-5
    assert abs(a_100 - 3.0013e-5) < 1e-7


def test_toeplitz_universal_scaling_and_cusp() -> None:
    """Verify Toeplitz pi*T/4 maximum decoherence cusp and universal sqrt(gamma_L)+sqrt(gamma_SL) scaling."""
    # Maximum decoherence cusp at delta_F = pi/2 <=> inv_a = -r_star (Fig. 9a & Fig. 13)
    temp = 0.05
    res_cusp = hfda.toeplitz_rates(inv_a=-0.8, r_star=0.8, temperature=temp)
    assert abs(res_cusp.gamma_leading - (math.pi * temp / 4.0)) / (math.pi * temp / 4.0) < 0.03

    # Universal scaling sqrt(gamma_L) + sqrt(gamma_SL) = sqrt(pi * T) at low T across all 3 regimes (Fig. 14)
    target = math.sqrt(math.pi * temp)
    for inv_a in (-1.5, -0.5, 0.5):
        res = hfda.toeplitz_rates(inv_a=inv_a, r_star=0.8, temperature=temp)
        assert res.gamma_subleading > res.gamma_leading > 0.0
        lhs = math.sqrt(res.gamma_leading) + math.sqrt(res.gamma_subleading)
        assert abs(lhs - target) / target < 0.02

    # Analytic continuation of Im ln sigma(E) into lower Riemann sheet in mixed regime (Fig. 12)
    e_grid = np.linspace(0.0, 1.6, 800)
    log_sig = hfda.toeplitz_log_symbol_unwrapped(e_grid, inv_a=-0.5, r_star=0.8, temperature=0.114)
    assert abs(np.imag(log_sig[-1])) < 0.05
    # Must dip below -pi at low energy in the mixed regime
    assert np.imag(log_sig[1]) < -math.pi


def test_ramsey_spin_echo_and_biexponential_crossover() -> None:
    """Verify Decoherence5 Ramsey/spin-echo equality at long times and HigherContrast bi-exponential crossover."""
    jax.config.update("jax_enable_x64", True)
    grid = hfda.build_radial_box_grid(box_radius=260.0, k_dense=2.2, k_max=1500.0, n_uv=80)

    # 1. Decoherence5: k_F a = -1.1 (inv_a = -1/1.1), k_F r* = 0.8, T = 0.05 (well inside R = 260)
    inv_a = -1.0 / 1.1
    ts = np.array([10.0, 20.0, 40.0, 80.0, 120.0])
    s_ram = np.abs(np.asarray(hfda.heavy_polaron_ramsey(grid, inv_a, 0.8, 0.05, ts)))
    s_se = np.abs(np.asarray(hfda.heavy_polaron_spin_echo(grid, inv_a, 0.8, 0.05, ts)))
    # Spin-echo decays strictly faster in quantum regime (3x power-law exponent), so |S_SE| < |S_ram|
    assert np.all(s_se < s_ram)
    # Long-time exponential decay rates (t in [40, 120]) agree with each other and Toeplitz gamma_L
    g_ram = -(math.log(s_ram[-1]) - math.log(s_ram[2])) / (ts[-1] - ts[2])
    g_se = -(math.log(s_se[-1]) - math.log(s_se[2])) / (ts[-1] - ts[2])
    g_toep = hfda.toeplitz_rates(inv_a, 0.8, 0.05).gamma_leading
    assert abs(g_ram - g_se) / g_toep < 0.06
    assert abs(g_ram - g_toep) / g_toep < 0.06
    assert abs(g_se - g_toep) / g_toep < 0.06

    # Contour-rotated bottom-of-band integral obeys exact t^{-3/2} scaling at large t
    fb_pair = hfda.bosonization_fb_integral(np.array([50.0, 500.0]), -0.5, 0.8)
    assert abs(abs(fb_pair[0] / fb_pair[1]) / (10.0**1.5) - 1.0) < 0.01

    # 2. HigherContrast (Fig. 18): T = 0.2, inv_a = -0.61, r* = 1.1
    # Leading branch B decays as t^{-3/2} exp(-gamma_L t), so effective slope on [t2, t3] is gamma_L + 1.5 / t_mid
    t_cross = np.array([10.0, 25.0, 60.0, 95.0])
    s_cross = np.abs(np.asarray(hfda.heavy_polaron_ramsey(grid, -0.61, 1.1, 0.2, t_cross)))
    g_early = -(math.log(s_cross[1]) - math.log(s_cross[0])) / (t_cross[1] - t_cross[0])
    g_late = -(math.log(s_cross[3]) - math.log(s_cross[2])) / (t_cross[3] - t_cross[2])
    rates = hfda.toeplitz_rates(-0.61, 1.1, 0.2)
    assert g_early > 1.5 * g_late
    g_late_pred = rates.gamma_leading + 1.5 * (math.log(t_cross[3] / t_cross[2]) / (t_cross[3] - t_cross[2]))
    assert abs(g_late - g_late_pred) / g_late_pred < 0.05
