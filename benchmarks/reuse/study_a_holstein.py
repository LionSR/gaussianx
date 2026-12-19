"""PRD §4 Study A: Carry a Holstein preparation across experiments.

Demonstrates two forms of reuse without re-deriving equations or re-scanning:
  1. Saved-root branch derivative reuse (50×50, g=5, ω_b=10, T=0.2, ν=0.60):
     Recover the mixed-order and uniform SC roots via `benchmarks.temperature.cuts`,
     invoke unified `gaussianx.observable.linear_response.branch_derivative` (GMRES)
     ONCE per root to obtain BOTH dμ/dν and the reconstructed staggered density
     slope dρ_s/dν (plus df/dν = 2μ) from the exact same 20,001-component tangent,
     verify against refined independent finite-difference solves (h and h/2) and
     the stiffness reciprocity identity (K = ∂(μ,b)/∂(ν,ρ_s)), and record the
     ν = 0.605 branch-loss detection.
  2. 4×4 family inclusion & fixed-frame quench (t=1, ω_b=10, g_-=4 -> g_+=3, T=0.5, ν=1/2):
     Prepare the uniform paired equilibrium on the common domain
     (k = ω_b exp(2s), D_b = ω_b exp(s)/T), embed it into two-sublattice,
     site-resolved `sublattice`, and full `ProductGaussian` + `LangFirsov`,
     verify exact agreement of energy, entropy, density, displacement, and
     dressed pairing (plus a shared nonstationary variation and an explicit
     out-of-domain point), release spatial restrictions from independent seeds,
     and quench g_- = 4 -> g_+ = 3 in the fixed frame (`operator.InFrame`),
     verifying the connected quench work E(0^+) - E(0^-) = (g_+ - g_-) Σ_i ⟨X_i n_i⟩_-
     and exact mean phonon momentum oscillation P̄(t) = 0.2 sin(10 t) versus the
     undriven control P̄(t) = 0.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax.flatten_util import ravel_pytree
from jax.scipy.linalg import block_diag
from matplotlib.figure import Figure

from benchmarks.temperature import cuts
from gaussianx import driver, dynamics, operator, plotting, solvers, transformations, vqs
from gaussianx.experiment import timed
from gaussianx.lattice import circulant_matrix
from gaussianx.models import holstein
from gaussianx.models.holstein import sublattice as sub
from gaussianx.models.holstein import two_sublattice as two
from gaussianx.models.holstein import uniform as uni
from gaussianx.observable.linear_response import branch_derivative

HERE = Path(__file__).parent


def fold_uniform_symbol(symbol_k: jax.Array) -> jax.Array:
    """Fold a translation-invariant momentum symbol A(k) into two-sublattice Bloch blocks."""
    l0, l1 = symbol_k.shape
    shifted = jnp.roll(symbol_k, (l0 // 2, l1 // 2), axis=(0, 1))
    a_even = 0.5 * (symbol_k[: l0 // 2] + shifted[: l0 // 2])
    a_odd = 0.5 * (symbol_k[: l0 // 2] - shifted[: l0 // 2])
    row0 = jnp.stack([a_even, a_odd], axis=-1)
    row1 = jnp.stack([a_odd, a_even], axis=-1)
    return jnp.stack([row0, row1], axis=-2)


def uniform_to_two_sublattice(state_u: uni.State, omega_b: float, T: float) -> two.State:
    """Exact inclusion map from `uniform.State` on the common domain into `two_sublattice.State`."""
    h_k = 2.0 * T * state_u.q[1]
    delta_k = 2.0 * T * state_u.q[0]
    kp_k = omega_b * jnp.exp(2.0 * state_u.squeeze)
    return two.State(
        fold_uniform_symbol(h_k),
        fold_uniform_symbol(delta_k),
        fold_uniform_symbol(kp_k),
        fold_uniform_symbol(state_u.lam),
    )


def uniform_to_sublattice(state_u: uni.State, omega_b: float, T: float) -> sub.State:
    """Exact inclusion map from `uniform.State` on the common domain into real-space `sublattice.State`."""
    h_r = jnp.fft.ifftn(2.0 * T * state_u.q[1]).real
    delta_r = jnp.fft.ifftn(2.0 * T * state_u.q[0]).real
    kp_r = jnp.fft.ifftn(omega_b * jnp.exp(2.0 * state_u.squeeze)).real
    lam_r = jnp.fft.ifftn(state_u.lam).real
    return sub.State(
        circulant_matrix(h_r),
        circulant_matrix(delta_r),
        circulant_matrix(kp_r),
        circulant_matrix(lam_r),
    )


def uniform_to_product_gaussian(
    state_u: uni.State, model: holstein.Model, T: float
) -> tuple[vqs.ProductGaussian, transformations.LangFirsov]:
    """Embed ANY `uniform.State` (even outside the thermal-generator domain) into ProductGaussian + LangFirsov."""
    _, r, _, _, X_k, P_k = uni.reference(state_u)
    x_r, z_r = jnp.fft.ifftn(r, axes=(1, 2)).real
    rho_r = 0.5 * (jnp.zeros_like(z_r).at[0, 0].set(1.0) - z_r)
    F_r = -0.5 * x_r
    rho_mat = circulant_matrix(rho_r)
    F_mat = circulant_matrix(F_r)
    X_mat = circulant_matrix(jnp.fft.ifftn(X_k).real)
    P_mat = circulant_matrix(jnp.fft.ifftn(P_k).real)
    lam_mat = circulant_matrix(jnp.fft.ifftn(state_u.lam).real)

    N = model.hopping.size
    ref_stub = sub.Reference(rho_mat, F_mat, X_mat, P_mat, jnp.asarray(0.0), jnp.asarray(0.0))
    Gamma_f = sub.nambu_covariance(ref_stub)
    Gamma_b = block_diag(X_mat, P_mat)

    n_site = 2.0 * jnp.diag(rho_mat)
    G_mat = model.g * jnp.eye(N) - model.omega_b * lam_mat
    delta_x = -2.0 * (G_mat @ n_site) / model.omega_b
    Delta_R = jnp.concatenate([delta_x, jnp.zeros(N, dtype=delta_x.dtype)])

    ref_pg = vqs.ProductGaussian(
        vqs.BosonGaussian(Delta_R, Gamma_b),
        vqs.FermionGaussian(Gamma_f),
    )
    lam_spin = jnp.concatenate([lam_mat, lam_mat], axis=1)
    return ref_pg, transformations.LangFirsov(lam_spin)


def build_density_phonon(model: holstein.Model) -> operator.DensityPhonon:
    """Build the laboratory `operator.DensityPhonon` Hamiltonian (no μ, zero point omitted)."""
    t_site = circulant_matrix(model.hopping)
    N = t_site.shape[0]
    hopping_spin = block_diag(t_site, t_site)
    K = model.omega_b * jnp.eye(N, dtype=t_site.dtype)
    B_x = model.g * jnp.concatenate(
        [jnp.eye(N, dtype=t_site.dtype), jnp.eye(N, dtype=t_site.dtype)], axis=1
    )
    return operator.DensityPhonon(
        hopping=hopping_spin,
        K_x=K,
        K_p=K,
        B_x=B_x,
        V=None,
        constant=-0.5 * model.omega_b * N,
    )


def run_part1_saved_roots():
    """Part 1: 50×50 saved-root branch derivative reuse and ν = 0.605 branch-loss check."""
    T, nu = cuts.T0, cuts.NU
    model, solve, (_, mixed, sc) = next(cuts.anchors())
    support_fn = jax.jit(two.support)

    def residual(y, target):
        s, mu = y
        return two.constrained_residual(s, model, T, mu, target, coordinate="filling")

    def readouts_map():
        return {
            "mu": lambda y, target: y[1],
            "rho_s": lambda y, target: two.observables(y[0], model, T, y[1])["rho_s"],
            "free_energy": lambda y, target: two.observables(y[0], model, T, y[1])["free_energy"],
        }

    @jax.jit
    def single_branch_deriv(x, target):
        return branch_derivative(
            residual,
            x,
            target,
            jnp.asarray(1.0),
            readouts=readouts_map(),
            method="gmres",
            tol=1e-10,
            restart=24,
            maxiter=4,
            root_tol=1e-9,
        )

    def probe_fd(x, center, h):
        (lo_x, lo_m), (hi_x, hi_m) = (solve(x, model, T, nu + d) for d in (-h, h))
        for key in ("rho_s", "Delta_0", "Delta_pi"):
            np.testing.assert_allclose([lo_m[key], hi_m[key]], center[key], rtol=0, atol=0.01)
        vec = (ravel_pytree(hi_x)[0] - ravel_pytree(lo_x)[0]) / (2.0 * h)
        dmu = (hi_m["mu"] - lo_m["mu"]) / (2.0 * h)
        drho = (hi_m["rho_s"] - lo_m["rho_s"]) / (2.0 * h)
        df = (hi_m["free_energy"] - lo_m["free_energy"]) / (2.0 * h)
        return np.asarray(vec), dmu, drho, df, max(lo_m["residual"], hi_m["residual"])

    results = []
    roots_checked = {}
    for name, (s, mu) in (("mixed", mixed), ("SC", sc)):
        if name == "SC":
            s = jax.tree.map(lambda a: 0.5 * (a + a[..., ::-1, ::-1]), s)
        x = (s, mu)
        x, center = solve(x, model, T, nu)
        roots_checked[name] = x
        min_a, min_k = (float(v) for v in support_fn(x[0], model, T, x[1]))
        assert center["steps"] <= 2 and min_a > 1e-3 and min_k > 1e-3
        orders = [center[k] for k in ("rho_s", "Delta_0", "Delta_pi")]
        expected_orders = [0.214, 1.657, -0.326] if name == "mixed" else [0.0, 2.002, 0.0]
        np.testing.assert_allclose(orders, expected_orders, atol=1e-3)

        obs_full = {
            k: float(v)
            for k, v in jax.device_get(two.observables(x[0], model, T, x[1])).items()
            if jnp.ndim(v) == 0
        }

        (du, da, rel_res, ok), ms_impl = timed(5, single_branch_deriv, x, nu)
        assert bool(ok) and float(rel_res) < 1e-10, f"{name} GMRES failed: {rel_res=}, {ok=}"
        dmu_ad = float(da["mu"])
        drho_ad = float(da["rho_s"])
        df_ad = float(da["free_energy"])

        # Thermodynamic identity df/dν = 2μ from the exact same tangent:
        np.testing.assert_allclose(df_ad, 2.0 * float(x[1]), rtol=1e-9, atol=1e-9)

        # Independent refined FD solves at h and h/2:
        (vec_h, dmu_h, drho_h, df_h, raw_h), ms_fd = timed(3, probe_fd, x, center, cuts.H)
        vec_h2, dmu_h2, drho_h2, df_h2, raw_h2 = probe_fd(x, center, cuts.H / 2.0)

        vec_ext = (4.0 * vec_h2 - vec_h) / 3.0
        dmu_ext = (4.0 * dmu_h2 - dmu_h) / 3.0
        drho_ext = (4.0 * drho_h2 - drho_h) / 3.0

        v_ad = np.asarray(ravel_pytree(du)[0])
        rel_vec = float(np.linalg.norm(v_ad - vec_ext) / np.linalg.norm(v_ad))
        assert rel_vec < 1e-6, f"{name} full tangent mismatch: {rel_vec=}"
        np.testing.assert_allclose(dmu_ad, dmu_ext, rtol=1e-7, atol=0.0)
        if name == "mixed":
            np.testing.assert_allclose(dmu_ad, -6.932226017, rtol=1e-7)
            np.testing.assert_allclose(drho_ad, drho_ext, rtol=1e-7, atol=0.0)
        else:
            np.testing.assert_allclose(dmu_ad, 1.593054929, rtol=1e-7)
            np.testing.assert_allclose(drho_ad, 0.0, atol=1e-12)
            # FD floor is ~atol / (2h) ~ 1e-11 / 2e-5 ~ 1e-6; use absolute tolerance for zero quantity.
            np.testing.assert_allclose(drho_ext, 0.0, atol=1e-7)

        # Cross-check with stiffness matrix K = ∂(μ, b)/∂(ν, ρ_s) from library_architecture.md §5:
        mu_vec = jnp.array([x[1], x[1]])
        dens_vec = jnp.array([nu + center["rho_s"], nu - center["rho_s"]])
        K_mat, k_errs, k_ok = two.density_stiffness(
            x[0], model, T, mu_vec, dens_vec, tol=1e-10, restart=24, maxiter=4
        )
        assert bool(jnp.all(k_ok))
        K_np = np.asarray(K_mat)
        # Reciprocity K_12 == K_21 (up to GMRES tol) and identity dρ_s/dν = -K_21/K_22:
        np.testing.assert_allclose(K_np[0, 1], K_np[1, 0], rtol=1e-8, atol=1e-9)
        drho_from_K = -K_np[1, 0] / K_np[1, 1]
        dmu_from_K = K_np[0, 0] + K_np[0, 1] * drho_from_K
        np.testing.assert_allclose(drho_ad, drho_from_K, rtol=1e-7, atol=1e-10)
        np.testing.assert_allclose(dmu_ad, dmu_from_K, rtol=1e-7, atol=1e-10)

        results.append(
            {
                "section": "part1_saved_roots",
                "branch": name,
                "nu": nu,
                "mu": float(x[1]),
                "free_energy": obs_full["free_energy"],
                "grand_potential": obs_full["grand_potential"],
                "energy": obs_full["energy"],
                "entropy": obs_full["entropy"],
                "rho_s": center["rho_s"],
                "Delta_0": center["Delta_0"],
                "Delta_pi": center["Delta_pi"],
                "raw_residual": center["residual"],
                "min_A": min_a,
                "min_K": min_k,
                "dmu_dnu_ad": dmu_ad,
                "dmu_dnu_fd_h": dmu_h,
                "dmu_dnu_fd_h2": dmu_h2,
                "dmu_dnu_extrap": dmu_ext,
                "drho_s_dnu_ad": drho_ad,
                "drho_s_dnu_fd_h": drho_h,
                "drho_s_dnu_fd_h2": drho_h2,
                "drho_s_dnu_extrap": drho_ext,
                "df_dnu_ad": df_ad,
                "K11_fixed_rho_s": float(K_np[0, 0]),
                "K12": float(K_np[0, 1]),
                "K21": float(K_np[1, 0]),
                "K22_stiffness": float(K_np[1, 1]),
                "gmres_rel_res": float(rel_res),
                "tangent_rel_err": rel_vec,
                "fd_max_raw_res": max(raw_h, raw_h2),
                "ms_implicit": ms_impl,
                "ms_fd_pair": ms_fd,
            }
        )
        print(
            f"[Part 1] {name:5s}: μ={float(x[1]):.10f}, f={obs_full['free_energy']:.8f}, "
            f"dμ/dν={dmu_ad:.10f} (FD_ext={dmu_ext:.10f}), "
            f"dρ_s/dν={drho_ad:.10f} (FD_ext={drho_ext:.10f}), "
            f"K11(fixed ρ_s)={K_np[0, 0]:+.6f}, rel_res={float(rel_res):.2e}, "
            f"vec_err={rel_vec:.2e}, {ms_impl:.1f}ms vs {ms_fd:.1f}ms"
        )

    # Branch-loss continuation check at ν = 0.60002, 0.601, 0.605:
    @jax.jit
    def newton_phys(x_init, target_nu):
        y, steps, _ = solvers.newton(residual, x_init, target_nu, atol=1e-11, max_steps=80)
        return y, steps

    x_cur = roots_checked["mixed"]
    loss_rows = []
    for nu_step in (0.60002, 0.601, 0.605):
        x_cur, n_steps = newton_phys(x_cur, nu_step)
        m_row = holstein.branch.measure(x_cur, model, T)
        assert m_row["residual"] < 1e-9 and abs(m_row["filling"] - nu_step) < 1e-10, (
            f"Unconverged continuation at ν={nu_step}: {m_row}"
        )
        order_label = holstein.branch.order(m_row)
        branch_lost = order_label != "mixed"
        sc_diff = np.nan
        if branch_lost:
            sc_at_nu, _ = newton_phys(roots_checked["SC"], nu_step)
            sc_diff = float(dynamics.max_abs(jax.tree.map(lambda a, b: a - b, x_cur, sc_at_nu)))
            assert sc_diff < 1e-8, f"Expected collapse to uniform SC at ν={nu_step}, got {sc_diff=}"
        loss_rows.append(
            {
                "section": "part1_branch_loss",
                "nu": nu_step,
                "mu": m_row["mu"],
                "rho_s": m_row["rho_s"],
                "Delta_0": m_row["Delta_0"],
                "Delta_pi": m_row["Delta_pi"],
                "free_energy": m_row["free_energy"],
                "raw_residual": m_row["residual"],
                "newton_steps": int(n_steps),
                "order_label": order_label,
                "branch_lost": branch_lost,
                "diff_to_uniform_SC": sc_diff,
            }
        )
        print(
            f"[Part 1 continuation] ν={nu_step:.5f}: label={order_label:5s} "
            f"ρ_s={m_row['rho_s']:+.3e} Δ_π={m_row['Delta_pi']:+.3e} "
            f"res={m_row['residual']:.2e} branch_lost={branch_lost} diff_SC={sc_diff:.2e}"
        )
    assert loss_rows[-1]["branch_lost"] and loss_rows[-1]["order_label"] == "SC"
    return results, loss_rows


def run_part2_inclusion_and_quench():
    """Part 2: 4×4 family inclusion (common domain + out-of-domain + release) & fixed-frame quench."""
    shape = (4, 4)
    N = 16
    omega_b = 10.0
    g_minus = 4.0
    g_plus = 3.0
    T = 0.5
    nu_target = 0.5
    mu_half = -2.0 * g_minus**2 / omega_b

    model_minus = holstein.nearest_neighbor(shape, omega_b, g_minus)
    model_plus = holstein.nearest_neighbor(shape, omega_b, g_plus)

    # 1. Solve the uniform paired equilibrium via `uniform.relax` (and confirm stationarity):
    pt_u = uni.relax(model_minus, T, pairing=0.1, dt=0.02, tol=1e-10, max_steps=30_000).checked()
    state_u = pt_u.value
    # Verify common-domain relation D_b == ω_b exp(s) / T at stationarity:
    db_domain = omega_b * jnp.exp(state_u.squeeze) / T
    domain_gap_eq = float(jnp.max(jnp.abs(state_u.D_b - db_domain)))
    assert domain_gap_eq < 1e-8, f"Stationary uniform state off common domain: {domain_gap_eq}"
    # Enforce exact common-domain D_b for machine-precision embedding comparison:
    state_u_cd = uni.State(state_u.q, state_u.squeeze, state_u.lam, db_domain)
    obs_u_cd = {
        k: float(v) for k, v in jax.device_get(uni.observables(state_u_cd, model_minus, T)).items()
    }

    # 2. Embed into two_sublattice, site-resolved sublattice, and full ProductGaussian + LangFirsov:
    state_two = uniform_to_two_sublattice(state_u_cd, omega_b, T)
    state_sub = uniform_to_sublattice(state_u_cd, omega_b, T)
    ref_pg, lf = uniform_to_product_gaussian(state_u_cd, model_minus, T)
    ng_state = vqs.NonGaussian(ref_pg, lf)
    H_minus_dp = build_density_phonon(model_minus)
    H_plus_dp = build_density_phonon(model_plus)

    obs_two = {
        k: float(jnp.mean(v))
        for k, v in jax.device_get(two.observables(state_two, model_minus, T, mu_half)).items()
    }
    obs_sub = {
        k: float(jnp.mean(v))
        for k, v in jax.device_get(sub.observables(state_sub, model_minus, T, mu_half)).items()
    }

    # Measurements directly on ProductGaussian + LangFirsov:
    E_pg_minus = float(H_minus_dp.energy(ng_state)) / N
    S_pg = float(ng_state.entropy()) / N
    F_pg = E_pg_minus - T * S_pg
    mom_minus = ng_state.density_moments()
    n_site_pg = np.asarray(jnp.diag(mom_minus.rho).real)
    n_spin_sum_pg = n_site_pg[:N] + n_site_pg[N:]
    filling_pg = float(np.mean(n_spin_sum_pg) / 2.0)
    disp_pg = float(np.mean(mom_minus.x))
    # Dressed physical pair amplitude ⟨c_{i↓} c_{i↑}⟩ = exp(-2 (λᵀ P λ)_{ii}) F_{ii}:
    P_pg = ref_pg.bosons.Gamma_b[N:, N:]
    lam_site = state_sub.lam
    a_diag = jnp.diag(lam_site.T @ P_pg @ lam_site)
    F_diag = jnp.diag(ref_pg.fermions.Gamma_f[:N, 3 * N :]).real
    pair_pg = float(jnp.mean(jnp.exp(-2.0 * a_diag) * F_diag))

    # Assert exact agreement across ALL FOUR descriptions!
    for label, obs_d in (("two_sublattice", obs_two), ("sublattice", obs_sub)):
        np.testing.assert_allclose(obs_d["energy"], obs_u_cd["energy"], rtol=0, atol=1e-12, err_msg=label)
        np.testing.assert_allclose(obs_d["entropy"], obs_u_cd["entropy"], rtol=0, atol=1e-12, err_msg=label)
        np.testing.assert_allclose(obs_d["free_energy"], obs_u_cd["free_energy"], rtol=0, atol=1e-12, err_msg=label)
        np.testing.assert_allclose(obs_d["displacement"], obs_u_cd["displacement"], rtol=0, atol=1e-12, err_msg=label)
        np.testing.assert_allclose(obs_d["pair"], obs_u_cd["pair"], rtol=0, atol=1e-12, err_msg=label)
        np.testing.assert_allclose(obs_d["filling"], nu_target, rtol=0, atol=1e-12, err_msg=label)

    np.testing.assert_allclose(E_pg_minus, obs_u_cd["energy"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(S_pg, obs_u_cd["entropy"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(F_pg, obs_u_cd["free_energy"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(disp_pg, obs_u_cd["displacement"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(pair_pg, obs_u_cd["pair"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(filling_pg, nu_target, rtol=0, atol=1e-12)

    # 3. Shared nonstationary variation on the common domain (shift squeeze s -> s + 0.03, D_b = ω_b e^s / T):
    s_pert = state_u_cd.squeeze + 0.03
    state_u_ns = uni.State(
        state_u_cd.q * 0.92, s_pert, state_u_cd.lam, omega_b * jnp.exp(s_pert) / T
    )
    f_u_ns = float(uni.observables(state_u_ns, model_minus, T)["free_energy"])
    f_two_ns = float(
        two.observables(uniform_to_two_sublattice(state_u_ns, omega_b, T), model_minus, T, mu_half)[
            "free_energy"
        ]
    )
    f_sub_ns = float(
        sub.observables(uniform_to_sublattice(state_u_ns, omega_b, T), model_minus, T, mu_half)[
            "free_energy"
        ]
    )
    ref_ns, lf_ns = uniform_to_product_gaussian(state_u_ns, model_minus, T)
    f_pg_ns = float(H_minus_dp.energy(vqs.NonGaussian(ref_ns, lf_ns)) - T * ref_ns.entropy()) / N
    np.testing.assert_allclose([f_two_ns, f_sub_ns, f_pg_ns], f_u_ns, rtol=0, atol=1e-12)

    # Verify directional derivative along the shared nonstationary variation matches between uniform & ProductGaussian!
    def f_uni_alpha(alpha):
        s_a = state_u_ns.squeeze + alpha * 0.1
        st = uni.State(state_u_ns.q, s_a, state_u_ns.lam, omega_b * jnp.exp(s_a) / T)
        return uni.observables(st, model_minus, T)["free_energy"]

    def f_pg_alpha(alpha):
        s_a = state_u_ns.squeeze + alpha * 0.1
        st = uni.State(state_u_ns.q, s_a, state_u_ns.lam, omega_b * jnp.exp(s_a) / T)
        r_a, l_a = uniform_to_product_gaussian(st, model_minus, T)
        return (H_minus_dp.energy(vqs.NonGaussian(r_a, l_a)) - T * r_a.entropy()) / N

    df_uni_dir = float(jax.grad(f_uni_alpha)(0.0))
    df_pg_dir = float(jax.grad(f_pg_alpha)(0.0))
    assert abs(df_uni_dir) > 1e-4, "Expected nonzero gradient at nonstationary point"
    np.testing.assert_allclose(df_pg_dir, df_uni_dir, rtol=1e-11, atol=1e-12)

    # 4. Out-of-domain test: change D_b independently at fixed squeeze s (breaks D_b = ω_b e^s / T):
    # At ω_b/T = 20, scaling D_b by 0.1 puts phonons at D_b ≈ 2 (thermally populated, strictly outside sublattice):
    state_u_ood = uni.State(state_u_cd.q, state_u_cd.squeeze, state_u_cd.lam, state_u_cd.D_b * 0.1)
    obs_u_ood = {
        k: float(v) for k, v in jax.device_get(uni.observables(state_u_ood, model_minus, T)).items()
    }
    # ProductGaussian still represents it EXACTLY (arbitrary Γ_b), whereas sublattice forces D_b = √(ω_b k)/T:
    ref_ood, lf_ood = uniform_to_product_gaussian(state_u_ood, model_minus, T)
    f_pg_ood = float(H_minus_dp.energy(vqs.NonGaussian(ref_ood, lf_ood)) - T * ref_ood.entropy()) / N
    f_sub_ood = float(
        sub.observables(uniform_to_sublattice(state_u_ood, omega_b, T), model_minus, T, mu_half)[
            "free_energy"
        ]
    )
    np.testing.assert_allclose(f_pg_ood, obs_u_ood["free_energy"], rtol=0, atol=1e-12)
    ood_discrepancy = abs(f_sub_ood - obs_u_ood["free_energy"])
    assert ood_discrepancy > 1e-3, f"Expected sublattice out-of-domain discrepancy, got {ood_discrepancy}"

    # 5. Release spatial restrictions on 4×4 (search from independent staggered / random seeds at ν = 1/2):
    # Note: at the uniform point itself, staggered slope vanishes by symmetry; verify raw residual == 0!
    _, raw_uniform_in_sub, _ = sub.correction(state_sub, model_minus, T, mu_half)
    assert float(raw_uniform_in_sub) < 1e-8
    # Search from independent seeds: (a) checkerboard CDW seed, (b) random spatial seed + signed staggered perturbation:
    rng = np.random.default_rng(42)
    seed_cdw = sub.initial_state(model_minus, mu_half, pairing=0.0, staggered=0.8)
    st_cdw, mu_cdw = (
        sub.solve_at_filling(model_minus, T, nu_target, start=(seed_cdw, mu_half), tol=1e-10)
        .checked()
        .value
    )
    obs_cdw = {
        k: float(jnp.mean(v))
        for k, v in jax.device_get(sub.observables(st_cdw, model_minus, T, mu_cdw)).items()
    }
    # Perturb the embedded uniform paired state with a signed staggered perturbation + pairing:
    parity = 1 - 2 * (np.indices(model_minus.hopping.shape).sum(axis=0).ravel() % 2)
    pert_h = state_sub.h - jnp.diag(0.4 * parity + 0.05 * rng.normal(size=N))
    seed_pert = sub.State(pert_h, state_sub.Delta, state_sub.K_p, state_sub.lam)
    st_rel, mu_rel = (
        sub.solve_at_filling(model_minus, T, nu_target, start=(seed_pert, mu_half), tol=1e-10)
        .checked()
        .value
    )
    obs_rel = {
        k: float(jnp.mean(v))
        for k, v in jax.device_get(sub.observables(st_rel, model_minus, T, mu_rel)).items()
    }
    print(
        f"[Part 2 inclusion] f_uniform={obs_u_cd['free_energy']:.10f} (exact across 4 families, "
        f"sub raw_res={float(raw_uniform_in_sub):.2e}), "
        f"f_released_CDW={obs_cdw['free_energy']:.10f} (ρ_s={obs_cdw['rho_s']:+.4f}), "
        f"f_released_pert={obs_rel['free_energy']:.10f} (ρ_s={obs_rel['rho_s']:+.4f}), "
        f"OOD_gap={ood_discrepancy:.4e}"
    )

    # 6. Fixed-frame quench g_- = 4 -> g_+ = 3 using `operator.InFrame` + `driver.RealTime`:
    # Retain original prepared state `ref_pg` and fixed `lf` (with λ from g_- = 4)!
    H_frame_quench = operator.InFrame(H_plus_dp, lf)
    H_frame_control = operator.InFrame(H_minus_dp, lf)

    # Instantaneous work at t = 0: E(0^+) - E(0^-) = (g_+ - g_-) Σ_i ⟨X_i n_i⟩_-
    E_0_minus_tot = float(H_frame_control.energy(ref_pg))
    E_0_plus_tot = float(H_frame_quench.energy(ref_pg))
    work_direct = E_0_plus_tot - E_0_minus_tot
    xn_diag = np.asarray(
        jnp.diag(mom_minus.xn[:, :N]) + jnp.diag(mom_minus.xn[:, N:])
    )  # ⟨X_i (n_{i↓} + n_{i↑})⟩_-
    sum_xn_full = float(np.sum(xn_diag))
    sum_xn_disc = float(np.sum(np.asarray(mom_minus.x) * n_spin_sum_pg))
    sum_xn_conn = sum_xn_full - sum_xn_disc
    work_formula = (g_plus - g_minus) * sum_xn_full
    work_disc = (g_plus - g_minus) * sum_xn_disc
    work_conn = (g_plus - g_minus) * sum_xn_conn
    np.testing.assert_allclose(work_direct, work_formula, rtol=1e-12, atol=1e-12)
    assert abs(work_conn) > 1.0, "Connected electron-phonon correlation must contribute substantially!"

    print(
        f"[Part 2 quench work] E(0^-)={E_0_minus_tot:.8f}, E(0^+)={E_0_plus_tot:.8f}, "
        f"W_total={work_direct:.10f} == (g_+-g_-)Σ⟨X_i n_i⟩_-={work_formula:.10f} "
        f"(disconnected={work_disc:.6f}, connected={work_conn:.6f})"
    )

    # Real-time evolution for t ∈ [0, 1.5] (more than 2 full phonon periods 2π/ω_b ≈ 0.6283):
    dt = 0.0025
    n_steps = 600
    stride = 2  # 301 saved points, Δt_save = 0.005

    def observe_quench(state_ref, H_fr, _init):
        ng = vqs.NonGaussian(state_ref, H_fr.transformation)
        m = ng.density_moments()
        x_phys_mean = jnp.mean(m.x)
        p_phys_mean = jnp.mean(state_ref.bosons.Delta_R[N:])
        energy_tot = H_fr.energy(state_ref)
        n_tot = jnp.mean(jnp.diag(m.rho).real) * 2.0
        # Physical onsite pair amplitude |⟨c_{i↓} c_{i↑}⟩|:
        P_b = state_ref.bosons.Gamma_b[N:, N:]
        p_ref = state_ref.bosons.Delta_R[N:]
        lam_s = H_fr.transformation.lam[:, :N]
        kern = lam_s.T @ P_b @ lam_s
        phase = p_ref @ lam_s
        F_diag_t = jnp.diag(state_ref.fermions.Gamma_f[:N, 3 * N :])
        pair_t = jnp.mean(jnp.abs(jnp.exp(-2.0 * jnp.diag(kern) - 2j * phase) * F_diag_t))
        return jnp.array([x_phys_mean, p_phys_mean, energy_tot, n_tot, pair_t])

    _, traj_q = driver.RealTime(H_frame_quench, ref_pg, dt).trajectory(
        n_steps, observe_quench, stride=stride
    )
    _, traj_c = driver.RealTime(H_frame_control, ref_pg, dt).trajectory(
        n_steps, observe_quench, stride=stride
    )
    traj_q = np.asarray(traj_q)
    traj_c = np.asarray(traj_c)
    ts = np.arange(traj_q.shape[0]) * (dt * stride)

    # Exact analytic checks:
    # X̄(t) = -0.6 - 0.2 cos(10 t),  P̄(t) = +0.2 sin(10 t)
    x_exact = -0.6 - 0.2 * np.cos(omega_b * ts)
    p_exact = 0.2 * np.sin(omega_b * ts)
    max_p_err_q = float(np.max(np.abs(traj_q[:, 1] - p_exact)))
    max_x_err_q = float(np.max(np.abs(traj_q[:, 0] - x_exact)))
    max_e_drift_q = float(np.max(np.abs(traj_q[:, 2] - E_0_plus_tot)))
    max_p_err_c = float(np.max(np.abs(traj_c[:, 1])))
    max_x_err_c = float(np.max(np.abs(traj_c[:, 0] - (-0.8))))
    max_e_drift_c = float(np.max(np.abs(traj_c[:, 2] - E_0_minus_tot)))

    assert max_p_err_q < 1e-8, f"Quench P̄(t) error too large: {max_p_err_q}"
    assert max_x_err_q < 1e-8, f"Quench X̄(t) error too large: {max_x_err_q}"
    assert max_e_drift_q < 1e-8, f"Quench energy drift too large: {max_e_drift_q}"
    assert max_p_err_c < 1e-11, f"Control P̄(t) error too large: {max_p_err_c}"
    assert max_x_err_c < 1e-11, f"Control X̄(t) error too large: {max_x_err_c}"
    assert max_e_drift_c < 1e-9, f"Control energy drift too large: {max_e_drift_c}"

    print(
        f"[Part 2 dynamics] max|P̄ - 0.2 sin(10t)|={max_p_err_q:.2e}, "
        f"max|X̄ - (-0.6-0.2 cos(10t))|={max_x_err_q:.2e}, "
        f"ΔE_quench={max_e_drift_q:.2e}, max|P̄_ctrl|={max_p_err_c:.2e}"
    )

    inclusion_rows = [
        {
            "section": "part2_inclusion",
            "representation": "uniform (common domain)",
            "energy": obs_u_cd["energy"],
            "entropy": obs_u_cd["entropy"],
            "free_energy": obs_u_cd["free_energy"],
            "filling": nu_target,
            "displacement": obs_u_cd["displacement"],
            "pair": obs_u_cd["pair"],
            "rho_s": 0.0,
        },
        {
            "section": "part2_inclusion",
            "representation": "two_sublattice (embedded)",
            "energy": obs_two["energy"],
            "entropy": obs_two["entropy"],
            "free_energy": obs_two["free_energy"],
            "filling": obs_two["filling"],
            "displacement": obs_two["displacement"],
            "pair": obs_two["pair"],
            "rho_s": obs_two["rho_s"],
        },
        {
            "section": "part2_inclusion",
            "representation": "sublattice (embedded)",
            "energy": obs_sub["energy"],
            "entropy": obs_sub["entropy"],
            "free_energy": obs_sub["free_energy"],
            "filling": obs_sub["filling"],
            "displacement": obs_sub["displacement"],
            "pair": obs_sub["pair"],
            "rho_s": obs_sub["rho_s"],
        },
        {
            "section": "part2_inclusion",
            "representation": "ProductGaussian+LangFirsov (embedded)",
            "energy": E_pg_minus,
            "entropy": S_pg,
            "free_energy": F_pg,
            "filling": filling_pg,
            "displacement": disp_pg,
            "pair": pair_pg,
            "rho_s": 0.0,
        },
        {
            "section": "part2_inclusion",
            "representation": "sublattice (released, CDW seed)",
            "energy": obs_cdw["energy"],
            "entropy": obs_cdw["entropy"],
            "free_energy": obs_cdw["free_energy"],
            "filling": obs_cdw["filling"],
            "displacement": obs_cdw["displacement"],
            "pair": obs_cdw["pair"],
            "rho_s": obs_cdw["rho_s"],
        },
        {
            "section": "part2_inclusion",
            "representation": "sublattice (released, perturbed seed)",
            "energy": obs_rel["energy"],
            "entropy": obs_rel["entropy"],
            "free_energy": obs_rel["free_energy"],
            "filling": obs_rel["filling"],
            "displacement": obs_rel["displacement"],
            "pair": obs_rel["pair"],
            "rho_s": obs_rel["rho_s"],
        },
    ]

    quench_summary = {
        "section": "part2_quench_summary",
        "E_0_minus_total": E_0_minus_tot,
        "E_0_plus_total": E_0_plus_tot,
        "work_direct": work_direct,
        "work_formula": work_formula,
        "work_disconnected": work_disc,
        "work_connected": work_conn,
        "max_P_err_quench": max_p_err_q,
        "max_X_err_quench": max_x_err_q,
        "max_E_drift_quench": max_e_drift_q,
        "max_P_err_control": max_p_err_c,
        "max_X_err_control": max_x_err_c,
        "nonstationary_f_uniform": f_u_ns,
        "nonstationary_df_uniform": df_uni_dir,
        "nonstationary_df_pg": df_pg_dir,
        "ood_f_uniform": obs_u_ood["free_energy"],
        "ood_f_pg": f_pg_ood,
        "ood_f_sublattice": f_sub_ood,
        "ood_discrepancy": ood_discrepancy,
    }
    return inclusion_rows, quench_summary, ts, traj_q, traj_c, p_exact, x_exact


@plotting.style()
def make_figure(part1_rows, loss_rows, quench_summary, ts, traj_q, traj_c, p_exact, x_exact):
    """Build clean two-panel publication figure `study_a_holstein.pdf`."""
    fig = Figure(figsize=(8.8, 3.25))
    ax1, ax2 = fig.subplots(1, 2)

    # Panel (a): 50×50 saved-root single-tangent branch derivatives vs refined FD
    mix, sc = part1_rows[0], part1_rows[1]
    labels = [
        r"Mixed $d\mu/d\nu$",
        r"Mixed $K_{11}$" + "\n" + r"(fixed $\rho_s$)",
        r"Mixed $d\rho_s/d\nu$",
        r"SC $d\mu/d\nu$",
    ]
    ad_vals = [mix["dmu_dnu_ad"], mix["K11_fixed_rho_s"], mix["drho_s_dnu_ad"], sc["dmu_dnu_ad"]]
    fd_vals = [
        mix["dmu_dnu_extrap"],
        mix["K11_fixed_rho_s"],
        mix["drho_s_dnu_extrap"],
        sc["dmu_dnu_extrap"],
    ]
    x_pos = np.arange(len(labels))
    colors = [plotting.RUST, plotting.GRAY, plotting.BLUE, plotting.INK]
    ax1.axhline(0.0, color=plotting.GRAY, lw=0.6)
    bars = ax1.bar(x_pos, ad_vals, width=0.52, color=colors, alpha=0.82, label="Single-tangent AD (GMRES)")
    ax1.plot(
        [0, 2, 3],
        [fd_vals[0], fd_vals[2], fd_vals[3]],
        "o",
        color="white",
        markeredgecolor=plotting.INK,
        markersize=5.2,
        zorder=5,
        label="Refined FD (Richardson)",
    )
    for idx, (bar, val) in enumerate(zip(bars, ad_vals)):
        va = "bottom" if val >= 0 else "top"
        dy = 0.35 if val >= 0 else -0.45
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + dy,
            f"{val:+.3f}",
            ha="center",
            va=va,
            fontsize=7.5,
            color=plotting.INK,
        )
    ax1.set_title(r"(a) $50\times50$ saved-root single-tangent reuse ($\nu=0.60$)")
    ax1.set_xticks(x_pos, labels, fontsize=7.8)
    ax1.set_ylabel("Branch derivative")
    ax1.set_ylim(-15.8, 4.6)
    ax1.legend(loc="lower left", fontsize=7.4)

    # Panel (b): 4×4 fixed-frame quench g_- = 4 -> g_+ = 3 phonon momentum oscillation & work
    ax2.axhline(0.0, color=plotting.GRAY, lw=0.5)
    ax2.plot(ts, traj_q[:, 1], color=plotting.BLUE, lw=1.6, label=r"Quench $g: 4\to 3$ (fixed frame)")
    ax2.plot(
        ts[::12],
        p_exact[::12],
        "o",
        color=plotting.RUST,
        markersize=3.2,
        label=r"Exact $0.2\sin(10t)$",
    )
    ax2.plot(ts, traj_c[:, 1], color=plotting.GRAY, lw=1.0, ls="--", label="No quench (control)")
    ax2.set_title(r"(b) $4\times4$ fixed-frame quench ($g_-=4\to g_+=3$, $\omega_b=10$)")
    ax2.set_xlabel(r"Time $t$ ($1/t_{\mathrm{hop}}$)")
    ax2.set_ylabel(r"Mean phonon momentum $\bar{P}(t)$")
    ax2.set_xlim(0.0, float(ts[-1]))
    ax2.set_ylim(-0.29, 0.35)
    ax2.legend(loc="upper right", fontsize=7.3, ncol=1)
    w_tot = quench_summary["work_direct"]
    w_conn = quench_summary["work_connected"]
    ax2.text(
        0.03,
        0.06,
        rf"Work $E(0^+)-E(0^-) = {w_tot:+.3f}$ (conn. ${w_conn:+.3f}$)",
        transform=ax2.transAxes,
        fontsize=7.5,
        color=plotting.INK,
    )

    plotting.savepdf(fig, HERE / "study_a_holstein.pdf")


def main():
    part1_rows, loss_rows = run_part1_saved_roots()
    inclusion_rows, quench_summary, ts, traj_q, traj_c, p_exact, x_exact = (
        run_part2_inclusion_and_quench()
    )
    all_rows = part1_rows + loss_rows + inclusion_rows + [quench_summary]
    pd.DataFrame(all_rows).to_csv(HERE / "study_a_holstein.csv", index=False, lineterminator="\n")
    make_figure(part1_rows, loss_rows, quench_summary, ts, traj_q, traj_c, p_exact, x_exact)
    print("Saved study_a_holstein.csv and study_a_holstein.pdf successfully.")


if __name__ == "__main__":
    with jax.enable_x64():
        main()
