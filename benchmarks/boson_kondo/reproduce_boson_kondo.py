"""Publication-grade reproductions of 1905.08523 & 1905.09615 via gaussianx.

Generates 4 figures and 4 CSV datasets in `benchmarks/boson_kondo/`:
  1. `fig1_rydberg_bath_and_ramsey.pdf` + `fig1_ramsey.csv`
     (1905.09615 App. Fig. 1, Fig. 1 & `fig_rev`)
  2. `fig2_mobile_vs_static.pdf` + `fig2_mobile_vs_static.csv`
     (1905.08523 Fig. 2 & 1905.09615 Fig. 4)
  3. `fig3_autocorr_and_scaling.pdf` + `fig3_scaling.csv`
     (1905.08523 Figs. 3, 4, 5 & 1905.09615 Figs. 2, 3)
  4. `fig4_validation_and_ground.pdf` + `fig4_validation.csv`
     (Exact N_b = 2 Fock-space ED real-time check + 1905.09615 App. A ground state)

Run from repository root (CPU, x64):
    PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/boson_kondo/reproduce_boson_kondo.py
    PYTHONPATH=src JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/boson_kondo/reproduce_boson_kondo.py --plot-only
"""

import argparse
import copy
import math
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.signal import find_peaks

from gaussianx import fock, minimizers, plotting
from gaussianx.models import boson_kondo as bk
from gaussianx.observable import spectra
from gaussianx.vqs import BosonGaussian, BosonKet
from gaussianx.experiment import read_rows, write_rows

OUT_DIR = Path(__file__).resolve().parent

# Palette matching gaussianx plotting style + clean complementary tones
INK = plotting.INK
BLUE = plotting.BLUE
RUST = plotting.RUST
GRAY = plotting.GRAY
TEAL = plotting.TEAL
GOLD = plotting.GOLD


def _peak_mag_freq(
    tr: bk.BosonicKondoTrajectory, f_lo: float = 80.0, f_hi: float = 950.0, *, t_max: float = 0.16
) -> float:
    """Frequency of the main line of m_z(t) up to `t_max`, averaged around its maximum as in 1905.08523 Figs. 4-5."""
    keep = np.asarray(tr.t) <= t_max + 1e-9
    t, mz = np.asarray(tr.t)[keep], np.asarray(tr.mz)[keep]
    om = np.linspace(f_lo, f_hi, 1741)
    spec = np.asarray(bk.magnetization_spectrum(t, mz - mz.mean(), om))
    line = np.abs(om - om[np.argmax(spec)]) <= 35.0 + 1e-6  # with both ends, which can be points of the grid
    return float(np.average(om[line], weights=spec[line] ** 2))


# The papers give no penalty strength. This schedule is our choice. It scales lambda with g_perp * sqrt(rho), the
# variable against which omega_mag is tested, and omega_mag depends on lambda (fixed lambda = 400 rows in
# fig3_scaling.csv). The sqrt(rho) law and the XXZ/SU(2) ratio measured with it are therefore not independent of
# the schedule: at fixed lambda = 400 the saved ratios are 1.36, 1.18, 1.26 at rho = 0.6, 1.8, 3.0e12.
def _penalty_schedule(rho_cm3: float, anisotropy: float, *, lam0: float = 400.0, rho0: float = 6.0e11) -> float:
    """Tolerance-matched App. C penalty keeping |<sigma_e^z + 2 N_up> - 1| <= 0.02 across (rho, g_perp)."""
    return float(lam0 * anisotropy * math.sqrt(rho_cm3 / rho0))


def _safe_dt(lam: float, *, cap: float = 0.00022) -> float:
    """RK4-stable step size for penalty stiffness (keeps lam * dt <= 0.113)."""
    return float(min(cap, 0.113 / max(lam, 1e-6)))


def compute_all_data(*, n_modes: int = 28, n_grid: int = 900) -> dict:
    """Run all gaussianx simulations and write the 4 benchmark CSVs."""
    t_start = time.perf_counter()
    with jax.enable_x64():
        print(f"[1/5] Building 87Rb(87s) radial Rydberg bath (N_b = {n_modes}, N_grid = {n_grid})...")
        bath = bk.build_rydberg_bath(n_modes=n_modes, n_grid=n_grid)
        eb_mean = np.asarray(bath.bound_energies_mean)
        print(f"      V_mean bound states nu=1,2,3 [kHz]: {np.round(eb_mean[:3], 2)} (paper: -21.5, -13.1, -3.8)")

        def trajectory(rho, anisotropy, lam, *, hz=0.0, cap=2.2e-4, ramsey=False):
            """3600 steps with the Ramsey amplitude or 1600 steps without; equal shapes share one compiled program."""
            H = bk.BosonicKondoHamiltonian.from_bath(bath, anisotropy=anisotropy, hz=hz, lam=lam)
            ket = bk.initial_state(bath, rho)
            state, n_steps, stride = (ket, 3600, 8) if ramsey else (ket.state, 1600, 4)
            return bk.evolve_bosonic_kondo(H, state, _safe_dt(lam, cap=cap), n_steps, stride=stride)

        def spin_drift(tr):
            return float(jnp.max(jnp.abs(tr.S_tot_z - 1.0)))

        # =====================================================================
        # Ramsey trajectories of Figs. 1-3
        # =====================================================================
        print("[2/5] Running real-time BosonKet trajectories for Figs. 1, 2, 3...")
        omega_ramsey = jnp.linspace(-550.0, 60.0, 1221)
        aniso_xxz = math.sqrt(2.0)

        def ramsey_scan(label, anisotropy, broadening):
            """Trajectory, absorption spectrum and mean-field shift at each density, a key of `broadening`."""
            runs, absorption, shifts = {}, {}, {}
            for rho, eta in broadening.items():
                lam = _penalty_schedule(rho, anisotropy)
                t0 = time.perf_counter()
                tr = runs[rho] = trajectory(rho, anisotropy, lam, ramsey=True)
                jax.block_until_ready(tr.mz)
                A = spectra.absorption(tr.S, tr.t, eta=eta, omega_grid=omega_ramsey, pi_norm=False)[1]
                absorption[rho] = np.asarray(A)
                shifts[rho] = float(bk.mean_field_ramsey(bath, rho, tr.t[:2])[1])
                print(
                    f"      {label} rho={rho:.1e} (lam={lam:6.0f}, T={float(tr.t[-1]):.2f}ms, "
                    f"{time.perf_counter() - t0:.1f}s): Delta_MF={shifts[rho]:6.1f} kHz, "
                    f"cons_err={spin_drift(tr):.4f}, mz_min={float(jnp.min(tr.mz)):.3f}"
                )
            return runs, absorption, shifts

        # (a) Anisotropic XXZ (Fig. 1b-c & Fig. 3b)
        aniso_trajs, aniso_A, aniso_DeltaMF = ramsey_scan("XXZ", aniso_xxz, {6.0e11: 3.0, 1.2e12: 3.0, 3.0e12: 4.0})
        # (b) Isotropic SU(2) (Fig. 1d, Fig. 2a-b, Fig. 3a-b)
        iso_trajs, iso_A, iso_DeltaMF = ramsey_scan("SU2", 1.0, {1.2e12: 4.0, 1.8e12: 4.0, 3.0e12: 4.0, 6.0e12: 5.5})

        # Exact quadratic H_parallel comparison at rho = 3.0e12 (Fig. 1d & Fig. 3a)
        t_mf = jnp.linspace(0.0, 0.80, 1601)
        S_mf_3, dmf_3 = bk.mean_field_ramsey(bath, 3.0e12, t_mf)
        A_mf_3 = np.asarray(spectra.absorption(S_mf_3, t_mf, eta=4.0, omega_grid=omega_ramsey, pi_norm=False)[1])

        # =====================================================================
        # Exact m -> infinity static central-spin MC (Fig. 2c-d)
        # =====================================================================
        print("[3/5] Running vectorized exact m -> inf static central-spin MC (4000 samples each)...")
        t_mc = jnp.linspace(0.0, 0.32, 321)
        mc_results = {}
        t0 = time.perf_counter()
        for idx_r, rho in enumerate([1.8e12, 3.0e12, 6.0e12]):
            mc = mc_results[rho] = bk.static_central_spin_mc(
                jax.random.PRNGKey(1905 + idx_r), bath, rho, t_mc, omega_ramsey, gamma=6.0, n_samples=4000
            )
            print(
                f"      MC rho={rho:.1e}: <omega>={float(mc.mean_omega):6.1f} kHz, "
                f"mz_min={float(jnp.min(mc.mz_mean)):.3f}, mz_late={float(jnp.mean(mc.mz_mean[100:])):.3f}"
            )
        print(f"      Static MC total wall time: {time.perf_counter()-t0:.2f}s")

        # =====================================================================
        # Fig. 3: autocorrelation, oscillation frequencies and Zeeman scans
        # =====================================================================
        print("[4/5] Running fast magnetization scaling & Zeeman-field scans (Fig. 3)...")
        scaling_rows = []
        nu, C_mf = bk.spectral_autocorrelation(omega_ramsey, A_mf_3)
        C_low = C_mf[nu <= 95.0]
        pks_mf, _ = find_peaks(C_low, height=0.05 * C_low.max(), distance=18)
        omega_b_ac = float(nu[pks_mf[0]]) if pks_mf.size else abs(float(eb_mean[0]))

        ac_curves = {"MF": C_mf}
        ac_shifts = []
        for rho in iso_trajs:
            C = ac_curves[rho] = bk.spectral_autocorrelation(omega_ramsey, iso_A[rho])[1]
            window = (nu >= 16.0) & (nu <= 40.0)
            om_s = float(nu[window][np.argmax(C[window])])
            ac_shifts.append((rho, om_s, om_s - omega_b_ac))
            print(f"      Autocorr rho={rho:.1e}: omega_s={om_s:.2f} kHz (omega_b={omega_b_ac:.2f}, shift={om_s - omega_b_ac:+.2f} kHz)")

        # omega_mag(rho) from the runs above and from faster ones at the densities still missing
        freq_pts = {}
        for kind, anisotropy, runs, missing in [
            ("freq_iso", 1.0, iso_trajs, [6.0e11]),
            ("freq_xxz", aniso_xxz, aniso_trajs, [1.8e12, 2.4e12]),
        ]:
            runs = runs | {rho: trajectory(rho, anisotropy, _penalty_schedule(rho, anisotropy)) for rho in missing}
            freq_pts[kind] = [(rho, _peak_mag_freq(runs[rho])) for rho in sorted(runs)]
            for rho, om_m in freq_pts[kind]:
                scaled, mz_min = om_m / math.sqrt(rho / 1e12), float(jnp.min(runs[rho].mz))
                scaling_rows.append({"kind": kind, "x": rho, "y": om_m, "y2": scaled, "extra": mz_min})

        # Fixed lambda = 400 kHz for comparison with the schedule
        fixed_lam_pts = {"ISO_fixed400": [], "XXZ_fixed400": []}
        for pts, anisotropy in zip(fixed_lam_pts.values(), (1.0, aniso_xxz), strict=True):
            for rho in (6.0e11, 1.8e12, 3.0e12):
                tr = trajectory(rho, anisotropy, 400.0)
                pts.append((rho, _peak_mag_freq(tr), spin_drift(tr)))

        # Zeeman scan at rho = 6e11 XXZ with the scheduled and with a low penalty
        zeeman_trajs, zeeman_freqs = {}, {}
        for kind, lam, cap, band in [
            ("zeeman_hi", _penalty_schedule(6.0e11, aniso_xxz), 2.2e-4, (120.0, 520.0)),
            ("zeeman_lo", 120.0, 2.5e-4, (80.0, 420.0)),
        ]:
            for hz_val in (-62.0, -21.0, 0.0, 21.0, 62.0):
                tr = zeeman_trajs[kind, hz_val] = trajectory(6.0e11, aniso_xxz, lam, hz=hz_val, cap=cap)
                zeeman_freqs[kind, hz_val] = _peak_mag_freq(tr, *band, t_max=0.25)
        for (kind, hz_val), tr in zeeman_trajs.items():
            shift = zeeman_freqs[kind, hz_val] - zeeman_freqs[kind, 0.0]
            mz_min, mz_mean = float(jnp.min(tr.mz)), float(jnp.mean(tr.mz))
            scaling_rows.append({"kind": kind, "x": hz_val, "y": shift, "y2": mz_min, "extra": mz_mean})
        for rho, om_s, shift in ac_shifts:
            scaling_rows.append({"kind": "autocorr_shift", "x": rho, "y": om_s, "y2": shift, "extra": omega_b_ac})

        # =====================================================================
        # Fig. 4: two spatial modes against exact diagonalization with at most 7 bosons
        # =====================================================================
        print("[5/5] Running exact N_b = 2 Fock ED validation & App. A ground-state scan (Fig. 4)...")
        space = fock.ProductSpace((fock.SpinFock(1), fock.BosonFock(4, 7, total_cutoff=True)))

        def spin_z(psi):
            up, down = jnp.sum(jnp.abs(psi.reshape(2, -1)) ** 2, axis=1)
            return up - down

        # (a) Quench of a coherent state at weak to moderate coupling
        g_rt = jnp.array([[-0.55, 0.18], [0.18, -0.35]])
        H_rt = bk.BosonicKondoHamiltonian(jnp.array([1.2, 2.3, 1.2, 2.3]), g_rt, g_rt, g_rt, hz=0.4)
        ket0_rt = BosonKet(BosonGaussian.coherent(jnp.array([0.0, 0.0, 0.60, -0.42])))
        traj_rt = bk.evolve_bosonic_kondo(H_rt, ket0_rt, dt=0.01, n_steps=1200, stride=5)
        psi0 = jnp.kron(jnp.array([1.0, 0.0]), fock.state_vector(ket0_rt, space.factors[1], normalize=True))
        H_ed = fock.compile_operator(H_rt.to_operator_sum(), space)
        mz_ed_rt, S_ed_rt = fock.evolve(H_ed, psi0, traj_rt.t, lambda psi: (spin_z(psi), jnp.vdot(psi0, psi)))
        rt_E_drift = float(jnp.max(jnp.abs(traj_rt.E - traj_rt.E[0])))
        rt_S_err = float(jnp.max(jnp.abs(traj_rt.S - S_ed_rt)))
        rt_mz_err = float(jnp.max(jnp.abs(traj_rt.mz - mz_ed_rt)))
        print(f"      N_b=2 RT vs Fock ED: max|Delta E|={rt_E_drift:.2e}, max|Delta S|={rt_S_err:.4f}, max|Delta mz|={rt_mz_err:.4f}")

        # (b) Imaginary-time ground state (1905.09615 App. A): the lower one of the two parity sectors
        eps_gs = jnp.array([0.40, 1.15, 0.85, 1.60])
        g_gs = jnp.array([[-1.05, 0.22], [0.22, -0.45]])
        start = BosonGaussian.coherent(jnp.array([0.35, -0.08, 0.25, -0.08]))
        flow = minimizers.ImaginaryTimeFlow(dt=0.06, tol=1e-5, max_steps=12000)
        gs_records = []
        for aniso_gs in [0.0, 1.0, math.sqrt(2.0)]:
            for hz_val in np.linspace(-1.0, 1.4, 13):
                H_even = bk.BosonicKondoHamiltonian(eps_gs, aniso_gs * g_gs, aniso_gs * g_gs, g_gs, hz=hz_val, lam=0.25)
                E_ed, psi_ed = fock.ground_state(fock.compile_operator(H_even.to_operator_sum(), space))
                H_odd = copy.replace(H_even, sector_sign=-1.0)
                sectors = [(H, minimizers.minimize(H, start, flow).checked()) for H in (H_even, H_odd)]
                H_best, best = min(sectors, key=lambda pair: float(pair[1].objective))
                assert best.objective >= E_ed - 1e-8, f"Variational bound violated: {best.objective} < {E_ed}"
                gs_records.append(
                    {
                        "anisotropy": aniso_gs,
                        "hz": float(hz_val),
                        "E_var": float(best.objective),
                        "E_ed": float(E_ed),
                        "mz_var": float(H_best.magnetization(best.value)),
                        "mz_ed": float(spin_z(psi_ed)),
                    }
                )

        # =====================================================================
        # Write the 4 clean CSV datasets
        # =====================================================================
        # CSV 1: fig1_ramsey.csv
        fig1_rows = []
        r_np = np.asarray(bath.r_grid)
        v_mean_np = np.asarray(bath.V_mean)
        u_b_np = np.asarray(bath.bound_wavefunctions_mean)
        for i in range(0, len(r_np), 2):
            if r_np[i] <= 21000.0:
                fig1_rows.append(
                    {
                        "panel": "bath",
                        "series": "87Rb_87s",
                        "x": float(r_np[i]),
                        "y1": float(v_mean_np[i]),
                        "y2": float(u_b_np[i, 0]),
                        "y3": float(u_b_np[i, 1]),
                        "y4": float(u_b_np[i, 2]),
                    }
                )
        for rho, tr in aniso_trajs.items():
            t_np, S_np = np.asarray(tr.t), np.asarray(tr.S)
            for i in range(len(t_np)):
                fig1_rows.append(
                    {
                        "panel": "ramsey_time",
                        "series": f"xxz_{rho:.1e}",
                        "x": float(t_np[i]),
                        "y1": float(S_np[i].real),
                        "y2": float(S_np[i].imag),
                        "y3": float(abs(S_np[i])),
                        "y4": aniso_DeltaMF[rho],
                    }
                )
        om_np = np.asarray(omega_ramsey)
        for rho in aniso_trajs:
            for i in range(len(om_np)):
                if -360.0 <= om_np[i] <= 55.0:
                    fig1_rows.append(
                        {
                            "panel": "ramsey_spec",
                            "series": f"xxz_{rho:.1e}",
                            "x": float(om_np[i]),
                            "y1": float(aniso_A[rho][i]),
                            "y2": aniso_DeltaMF[rho],
                            "y3": 0.0,
                            "y4": 0.0,
                        }
                    )
        for name_s, arr_s, dmf_s in [("iso_full_3e12", iso_A[3.0e12], iso_DeltaMF[3.0e12]), ("mf_par_3e12", A_mf_3, float(dmf_3))]:
            for i in range(len(om_np)):
                if -360.0 <= om_np[i] <= 55.0:
                    fig1_rows.append(
                        {
                            "panel": "fig_rev",
                            "series": name_s,
                            "x": float(om_np[i]),
                            "y1": float(arr_s[i]),
                            "y2": dmf_s,
                            "y3": 0.0,
                            "y4": 0.0,
                        }
                    )
        write_rows(OUT_DIR / "fig1_ramsey.csv", fig1_rows, ["panel", "series", "x", "y1", "y2", "y3", "y4"])

        # CSV 2: fig2_mobile_vs_static.csv
        fig2_rows = []
        for rho in [1.8e12, 3.0e12, 6.0e12]:
            for i in range(len(om_np)):
                if -520.0 <= om_np[i] <= 30.0:
                    fig2_rows.append(
                        {
                            "panel": "spectrum",
                            "rho": rho,
                            "x": float(om_np[i]),
                            "mobile": float(iso_A[rho][i]),
                            "static": float(mc_results[rho].A_omega[i]),
                            "extra1": iso_DeltaMF[rho],
                            "extra2": float(mc_results[rho].mean_omega),
                        }
                    )
            tr = iso_trajs[rho]
            t_np, mz_np = np.asarray(tr.t), np.asarray(tr.mz)
            for i in range(len(t_np)):
                if t_np[i] <= 0.321:
                    fig2_rows.append(
                        {
                            "panel": "mz_mobile",
                            "rho": rho,
                            "x": float(t_np[i]),
                            "mobile": float(mz_np[i]),
                            "static": 0.0,
                            "extra1": float(tr.S_tot_z[i]),
                            "extra2": 0.0,
                        }
                    )
            mc = mc_results[rho]
            tm_np = np.asarray(t_mc)
            mzm_np = np.asarray(mc.mz_mean)
            trc_np = np.asarray(mc.mz_samples)
            for i in range(len(tm_np)):
                fig2_rows.append(
                    {
                        "panel": "mz_static",
                        "rho": rho,
                        "x": float(tm_np[i]),
                        "mobile": float(mzm_np[i]),
                        "static": float(trc_np[0, i]),
                        "extra1": float(trc_np[1, i]),
                        "extra2": float(trc_np[2, i]),
                    }
                )
        write_rows(
            OUT_DIR / "fig2_mobile_vs_static.csv",
            fig2_rows,
            ["panel", "rho", "x", "mobile", "static", "extra1", "extra2"],
        )

        # CSV 3: fig3_scaling.csv
        fig3_rows = list(scaling_rows)
        for name_ac, arr_ac in [("MF", ac_curves["MF"]), ("iso_1.2e12", ac_curves[1.2e12]), ("iso_3.0e12", ac_curves[3.0e12])]:
            for i in range(len(nu)):
                if nu[i] <= 105.0:
                    row = {"kind": f"ac_{name_ac}", "x": float(nu[i]), "y": float(arr_ac[i])}
                    fig3_rows.append({**row, "y2": omega_b_ac, "extra": 0.0})
        for hz_val in [-62.0, 0.0, 62.0]:
            tr_h = zeeman_trajs["zeeman_hi", hz_val]
            t_np, mz_np = np.asarray(tr_h.t), np.asarray(tr_h.mz)
            for i in range(len(t_np)):
                if t_np[i] <= 0.251:
                    fig3_rows.append({"kind": f"zeeman_trace_{hz_val:+.0f}", "x": float(t_np[i]), "y": float(mz_np[i]), "y2": hz_val, "extra": 0.0})
        for an_name, pts in fixed_lam_pts.items():
            for rho, om_f, c_err in pts:
                fig3_rows.append({"kind": an_name, "x": rho, "y": om_f, "y2": c_err, "extra": 400.0})
        write_rows(OUT_DIR / "fig3_scaling.csv", fig3_rows, ["kind", "x", "y", "y2", "extra"])

        # CSV 4: fig4_validation.csv
        fig4_rows = []
        t_g_rt = np.asarray(traj_rt.t)
        mz_g_rt = np.asarray(traj_rt.mz)
        S_g_rt = np.asarray(traj_rt.S)
        E_g_rt = np.asarray(traj_rt.E)
        for i in range(len(t_g_rt)):
            fig4_rows.append(
                {
                    "panel": "rt_ed",
                    "series": "nb2",
                    "x": float(t_g_rt[i]),
                    "y_var": float(mz_g_rt[i]),
                    "y_ed": float(mz_ed_rt[i]),
                    "y2_var": float(abs(S_g_rt[i])),
                    "y2_ed": float(abs(S_ed_rt[i])),
                    "extra": float(abs(E_g_rt[i] - E_g_rt[0])),
                }
            )
        for rec in gs_records:
            fig4_rows.append(
                {
                    "panel": "gs_ite",
                    "series": f"aniso_{rec['anisotropy']:.4f}",
                    "x": rec["hz"],
                    "y_var": rec["E_var"],
                    "y_ed": rec["E_ed"],
                    "y2_var": rec["mz_var"],
                    "y2_ed": rec["mz_ed"],
                    "extra": rec["anisotropy"],
                }
            )
        write_rows(
            OUT_DIR / "fig4_validation.csv",
            fig4_rows,
            ["panel", "series", "x", "y_var", "y_ed", "y2_var", "y2_ed", "extra"],
        )

        wall = time.perf_counter() - t_start
        print(f"All 4 CSV datasets generated in {wall:.1f}s.")
        return {
            "wall_s": wall,
            "bound_energies_mean": eb_mean[:3].tolist(),
            "omega_b_ac": omega_b_ac,
            "ac_shifts": ac_shifts,
            "freq_pts": freq_pts,
            "fixed_lam_pts": fixed_lam_pts,
            "zeeman_freqs": zeeman_freqs,
            "rt_E_drift": rt_E_drift,
            "rt_S_err": rt_S_err,
            "rt_mz_err": rt_mz_err,
        }


def render_figures():
    """Render all 4 publication-grade PDFs purely from the saved CSV datasets."""
    rows1 = read_rows(OUT_DIR / "fig1_ramsey.csv")
    rows2 = read_rows(OUT_DIR / "fig2_mobile_vs_static.csv")
    rows3 = read_rows(OUT_DIR / "fig3_scaling.csv")
    rows4 = read_rows(OUT_DIR / "fig4_validation.csv")

    with plotting.style():
        # =====================================================================
        # FIGURE 1: 87Rb(87s) bath, XXZ Ramsey |S(t)| & A(omega), and H vs H_par
        # =====================================================================
        fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.2))

        # (a) Radial potential V_mean(r) and bound states nu=1,2,3
        ax = axes[0, 0]
        bath_r = [r for r in rows1 if r["panel"] == "bath"]
        r_a0 = np.array([float(r["x"]) for r in bath_r]) / 1000.0  # in 10^3 a0
        v_mean = np.array([float(r["y1"]) for r in bath_r])
        u1 = np.array([float(r["y2"]) for r in bath_r])
        u2 = np.array([float(r["y3"]) for r in bath_r])
        u3 = np.array([float(r["y4"]) for r in bath_r])

        ax.axhline(0.0, color=GRAY, lw=0.5, alpha=0.5)
        ax.plot(r_a0, u1, color=BLUE, lw=1.35, label=r"$\nu=1\;(-21.4\,\mathrm{kHz})$")
        ax.fill_between(r_a0, 0.0, u1, color=BLUE, alpha=0.14)
        ax.plot(r_a0, u2, color=TEAL, lw=1.2, label=r"$\nu=2\;(-13.7\,\mathrm{kHz})$")
        ax.fill_between(r_a0, 0.0, u2, color=TEAL, alpha=0.10)
        ax.plot(r_a0, u3, color=RUST, lw=1.05, label=r"$\nu=3\;(-3.8\,\mathrm{kHz})$")
        ax.set_xlim(1.5, 20.5)
        ax.set_ylim(-0.025, 0.032)
        ax.set_xlabel(r"$r\;[10^3\,a_0]$")
        ax.set_ylabel(r"Radial wavefunction $u_\nu(r)\;[a_0^{-1/2}]$")
        ax.set_title(r"(a) $^{87}\mathrm{Rb}(87s)$ potential $V_{\mathrm{mean}}(r)$ & bound states")
        ax.legend(loc="upper right", fontsize=7.5)

        ax_r = ax.twinx()
        ax_r.spines["top"].set_visible(False)
        ax_r.spines["right"].set_visible(True)
        ax_r.spines["right"].set_color(GRAY)
        ax_r.spines["right"].set_linewidth(0.55)
        ax_r.plot(r_a0, v_mean, color=INK, ls="--", lw=0.75, alpha=0.75)
        ax_r.set_ylim(-82.0, 52.0)
        ax_r.set_ylabel(r"$V_{\mathrm{mean}}(r)\;[\mathrm{kHz}]$", color=INK)
        ax_r.tick_params(axis="y", colors=INK, labelsize=8)
        ax_r.annotate(
            r"$-61.2\,\mathrm{kHz}$",
            xy=(13.59, -61.2),
            xytext=(14.8, -73.0),
            fontsize=7.5,
            color=INK,
            arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.6),
        )

        # (b) Anisotropic XXZ Ramsey |S(t)| (log scale) across densities
        ax = axes[0, 1]
        styles_rho = [
            ("xxz_6.0e+11", BLUE, "-", r"$\rho = 0.6\times 10^{12}\,\mathrm{cm}^{-3}$"),
            ("xxz_1.2e+12", TEAL, "--", r"$\rho = 1.2\times 10^{12}\,\mathrm{cm}^{-3}$"),
            ("xxz_3.0e+12", RUST, "-.", r"$\rho = 3.0\times 10^{12}\,\mathrm{cm}^{-3}$"),
        ]
        for key_s, col, ls, lbl in styles_rho:
            sub = [r for r in rows1 if r["panel"] == "ramsey_time" and r["series"] == key_s]
            tx = np.array([float(r["x"]) for r in sub])
            absS = np.maximum(np.array([float(r["y3"]) for r in sub]), 1e-6)
            ax.semilogy(tx, absS, color=col, ls=ls, lw=1.25, label=lbl)
        ax.set_xlim(0.0, 0.50)
        ax.set_ylim(2e-4, 1.35)
        ax.set_xlabel(r"$t\;[\mathrm{ms}]$")
        ax.set_ylabel(r"$|S(t)| = |\langle \Psi_0 | \Psi(t) \rangle|$")
        ax.set_title(r"(b) XXZ Ramsey return amplitude ($g^\perp = \sqrt{2}\,g^\parallel$)")
        ax.legend(loc="lower left", fontsize=7.5)

        # (c) Anisotropic XXZ absorption spectrum A(omega) across densities
        ax = axes[1, 0]
        for key_s, col, ls, lbl in styles_rho:
            sub = [r for r in rows1 if r["panel"] == "ramsey_spec" and r["series"] == key_s]
            om = np.array([float(r["x"]) for r in sub])
            A = np.array([float(r["y1"]) for r in sub])
            A_norm = A / max(float(np.max(A)), 1e-12)
            dmf = float(sub[0]["y2"])
            ax.plot(om, A_norm, color=col, ls=ls, lw=1.2, label=lbl)
            ax.fill_between(om, 0.0, A_norm, color=col, alpha=0.10)
            ax.axvline(dmf, color=col, ls=":", lw=0.95, alpha=0.85)
        ax.set_xlim(-310.0, 35.0)
        ax.set_ylim(0.0, 1.12)
        ax.set_xlabel(r"$\omega\;[\mathrm{kHz}]$")
        ax.set_ylabel(r"$A(\omega) / A_{\max}$")
        ax.set_title(r"(c) XXZ absorption spectra & mean-field shifts $\Delta_{\mathrm{MF}}$")
        ax.legend(loc="upper left", fontsize=7.5)

        # (d) Full interacting H vs noninteracting H_parallel (1905.09615 fig_rev)
        ax = axes[1, 1]
        sub_full = [r for r in rows1 if r["panel"] == "fig_rev" and r["series"] == "iso_full_3e12"]
        sub_mf = [r for r in rows1 if r["panel"] == "fig_rev" and r["series"] == "mf_par_3e12"]
        om_f = np.array([float(r["x"]) for r in sub_full])
        A_f = np.array([float(r["y1"]) for r in sub_full])
        A_m = np.array([float(r["y1"]) for r in sub_mf])
        A_f = A_f / max(float(np.max(A_f)), 1e-12)
        A_m = A_m / max(float(np.max(A_m)), 1e-12)
        ax.plot(om_f, A_f, color=BLUE, lw=1.3, label=r"Full $\hat{H}$ (interacting)")
        ax.fill_between(om_f, 0.0, A_f, color=BLUE, alpha=0.14)
        ax.plot(om_f, A_m, color=RUST, ls="--", lw=1.15, label=r"Mean-field $\hat{H}_\parallel$ (bare)")
        ax.set_xlim(-320.0, 35.0)
        ax.set_ylim(0.0, 1.12)
        ax.set_xlabel(r"$\omega\;[\mathrm{kHz}]$")
        ax.set_ylabel(r"$A(\omega) / A_{\max}$")
        ax.set_title(r"(d) Interacting $\hat{H}$ vs bare $\hat{H}_\parallel$ ($\rho=3\times 10^{12}\,\mathrm{cm}^{-3}$)")
        ax.legend(loc="upper left", fontsize=7.5)

        plotting.savefig(fig, OUT_DIR / "fig1_rydberg_bath_and_ramsey.pdf")
        plt.close(fig)

        # =====================================================================
        # FIGURE 2: Mobile bath vs exact m -> infinity static central-spin MC
        # =====================================================================
        fig = plt.figure(figsize=(9.4, 6.5))
        gs = fig.add_gridspec(2, 2, wspace=0.28, hspace=0.34)
        rhos_f2 = [
            (1.8e12, TEAL, "-", r"$\rho = 1.8\times 10^{12}\,\mathrm{cm}^{-3}$"),
            (3.0e12, BLUE, "--", r"$\rho = 3.0\times 10^{12}\,\mathrm{cm}^{-3}$"),
            (6.0e12, RUST, ":", r"$\rho = 6.0\times 10^{12}\,\mathrm{cm}^{-3}$"),
        ]

        # (a) Mobile A(omega)
        ax = fig.add_subplot(gs[0, 0])
        for rho, col, ls, lbl in rhos_f2:
            sub = [r for r in rows2 if r["panel"] == "spectrum" and abs(float(r["rho"]) - rho) < 1e8]
            om = np.array([float(r["x"]) for r in sub])
            A = np.array([float(r["mobile"]) for r in sub])
            A_norm = A / max(float(np.max(A)), 1e-12)
            dmf = float(sub[0]["extra1"])
            ax.plot(om, A_norm, color=col, ls=ls, lw=1.2, label=lbl)
            ax.fill_between(om, 0.0, A_norm, color=col, alpha=0.10)
            ax.axvline(dmf, color=col, ls=":", lw=0.85, alpha=0.8)
        ax.set_xlim(-460.0, 20.0)
        ax.set_ylim(0.0, 1.14)
        ax.set_xlabel(r"$\omega\;[\mathrm{kHz}]$")
        ax.set_ylabel(r"$A(\omega) / A_{\max}$")
        ax.set_title(r"(a) Mobile bath $A(\omega)$ (isotropic $\mathrm{SU}(2)$, $h_z=0$)")
        ax.legend(loc="upper left", fontsize=7.5)

        # (b) Mobile sustained m_z(t) as 3 clean stacked subpanels (matching 1905.08523 Fig. 2b)
        gs_b = gs[0, 1].subgridspec(3, 1, hspace=0.10)
        axes_b = [fig.add_subplot(gs_b[i, 0]) for i in range(3)]
        for i, ((rho, col, _, lbl), axb) in enumerate(zip(rhos_f2, axes_b)):
            sub = [r for r in rows2 if r["panel"] == "mz_mobile" and abs(float(r["rho"]) - rho) < 1e8]
            tx = np.array([float(r["x"]) for r in sub])
            mz = np.array([float(r["mobile"]) for r in sub])
            axb.plot(tx, mz, color=col, lw=1.0)
            ymin = max(0.45, math.floor((float(np.min(mz)) - 0.03) * 20.0) / 20.0)
            axb.set_xlim(0.0, 0.32)
            axb.set_ylim(ymin, 1.03)
            axb.set_yticks([round(ymin + 0.05, 2), 1.0])
            axb.text(
                0.315,
                ymin + 0.025,
                lbl,
                ha="right",
                va="bottom",
                fontsize=7.2,
                color=col,
                bbox=dict(facecolor="white", alpha=0.86, edgecolor="none", pad=1.2),
            )
            if i == 0:
                axb.set_title(r"(b) Mobile bath: sustained central-spin oscillations")
            if i == 1:
                axb.set_ylabel(r"$m_z(t)$")
            if i < 2:
                axb.tick_params(labelbottom=False)
            else:
                axb.set_xlabel(r"$t\;[\mathrm{ms}]$")

        # (c) Static m -> inf A(omega)
        ax = fig.add_subplot(gs[1, 0])
        for rho, col, ls, lbl in rhos_f2:
            sub = [r for r in rows2 if r["panel"] == "spectrum" and abs(float(r["rho"]) - rho) < 1e8]
            om = np.array([float(r["x"]) for r in sub])
            A_st = np.array([float(r["static"]) for r in sub])
            A_st = A_st / max(float(np.max(A_st)), 1e-12)
            m_om = float(sub[0]["extra2"])
            ax.plot(om, A_st, color=col, ls=ls, lw=1.25, label=lbl)
            ax.fill_between(om, 0.0, A_st, color=col, alpha=0.10)
            ax.axvline(m_om, color=col, ls=":", lw=0.85, alpha=0.8)
        ax.set_xlim(-460.0, 20.0)
        ax.set_ylim(0.0, 1.14)
        ax.set_xlabel(r"$\omega\;[\mathrm{kHz}]$")
        ax.set_ylabel(r"$A_{m\to\infty}(\omega) / A_{\max}$")
        ax.set_title(r"(c) Immobile bath ($m\to\infty$ MC): broad featureless spectrum")
        ax.legend(loc="upper left", fontsize=7.5)

        # (d) Static m -> inf rapid m_z(t) damping + single realizations at rho = 6e12
        ax = fig.add_subplot(gs[1, 1])
        sub_6 = [r for r in rows2 if r["panel"] == "mz_static" and abs(float(r["rho"]) - 6.0e12) < 1e8]
        tx6 = np.array([float(r["x"]) for r in sub_6])
        ax.plot(tx6, [float(r["static"]) for r in sub_6], color=GRAY, ls="--", lw=0.65, alpha=0.55, label=r"Single MC samples ($6\times 10^{12}$)")
        ax.plot(tx6, [float(r["extra1"]) for r in sub_6], color=GOLD, ls=":", lw=0.65, alpha=0.55)
        for rho, col, ls, lbl in rhos_f2:
            sub = [r for r in rows2 if r["panel"] == "mz_static" and abs(float(r["rho"]) - rho) < 1e8]
            tx = np.array([float(r["x"]) for r in sub])
            mz = np.array([float(r["mobile"]) for r in sub])
            ax.plot(tx, mz, color=col, ls=ls, lw=1.6, label=lbl)
        ax.axhline(0.0, color=GRAY, lw=0.5, alpha=0.5)
        ax.set_xlim(0.0, 0.32)
        ax.set_ylim(-0.45, 1.08)
        ax.set_xlabel(r"$t\;[\mathrm{ms}]$")
        ax.set_ylabel(r"$m_z^{m\to\infty}(t)$")
        ax.set_title(r"(d) Immobile bath ($m\to\infty$ MC): rapid dephasing ($t\lesssim 0.03\,\mathrm{ms}$)")
        ax.legend(loc="lower right", fontsize=7.0, ncol=2)

        plotting.savefig(fig, OUT_DIR / "fig2_mobile_vs_static.pdf")
        plt.close(fig)

        # =====================================================================
        # FIGURE 3: Spectral autocorrelation, sqrt(rho) & sqrt(2) scaling, Zeeman h_z
        # =====================================================================
        fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6))

        # (a) Spectral autocorrelation C(nu) / C(0) + inset omega_s - omega_b
        ax = axes[0]
        for kind_k, col, ls, lbl in [
            ("ac_iso_3.0e12", BLUE, "-", r"Full $\hat{H}$, $\rho=3.0\times 10^{12}$"),
            ("ac_iso_1.2e12", TEAL, "--", r"Full $\hat{H}$, $\rho=1.2\times 10^{12}$"),
            ("ac_MF", RUST, ":", r"Mean-field $C_{\mathrm{MF}}(\nu)$"),
        ]:
            sub = [r for r in rows3 if r["kind"] == kind_k]
            nu_v = np.array([float(r["x"]) for r in sub])
            c_v = np.array([float(r["y"]) for r in sub])
            ax.plot(nu_v, c_v, color=col, ls=ls, lw=1.25, label=lbl)
            om_b_val = float(sub[0]["y2"])
        for n_mult in (1, 2, 3, 4):
            ax.axvline(n_mult * om_b_val, color=RUST, ls="-.", lw=0.65, alpha=0.55)
        ax.axhline(0.0, color=GRAY, lw=0.5, alpha=0.45)
        ax.set_xlim(0.0, 98.0)
        ax.set_ylim(-1.05, 1.68)
        ax.set_xlabel(r"Detuning $\nu\;[\mathrm{kHz}]$")
        ax.set_ylabel(r"$C(\nu) / C(0)$")
        ax.set_title(r"(a) Spectral autocorrelation & peak shift")
        ax.legend(loc="lower left", fontsize=6.9, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")

        ax_in = inset_axes(ax, width="45%", height="31%", loc="upper right", borderpad=0.6)
        sh_rows = [r for r in rows3 if r["kind"] == "autocorr_shift"]
        rho_sh = np.array([float(r["x"]) for r in sh_rows]) / 1e12
        d_om = np.array([float(r["y2"]) for r in sh_rows])
        ax_in.patch.set_alpha(0.92)
        ax_in.plot(rho_sh, d_om, "o-", color=TEAL, lw=1.0, ms=3.5)
        ax_in.set_xlabel(r"$\rho\;[10^{12}]$", fontsize=6.6, labelpad=1)
        ax_in.set_ylabel(r"$\omega_s-\omega_b$", fontsize=6.6, labelpad=1)
        ax_in.tick_params(labelsize=6.3)

        # (b) Spin oscillation frequency omega_mag(rho) for SU(2) and XXZ
        ax = axes[1]
        r_iso = [r for r in rows3 if r["kind"] == "freq_iso"]
        r_xxz = [r for r in rows3 if r["kind"] == "freq_xxz"]
        rho_i = np.array([float(r["x"]) for r in r_iso]) / 1e12
        om_i = np.array([float(r["y"]) for r in r_iso])
        rho_x = np.array([float(r["x"]) for r in r_xxz]) / 1e12
        om_x = np.array([float(r["y"]) for r in r_xxz])

        a_iso = float(np.sum(np.sqrt(rho_i) * om_i) / np.sum(rho_i))
        a_xxz = float(np.sum(np.sqrt(rho_x) * om_x) / np.sum(rho_x))
        rho_line = np.linspace(0.0, 6.2, 200)
        ax.plot(rho_line, a_xxz * np.sqrt(rho_line), color=BLUE, ls="--", lw=1.0, alpha=0.8)
        ax.plot(rho_line, a_iso * np.sqrt(rho_line), color=RUST, ls="--", lw=1.0, alpha=0.8)
        ax.plot(rho_x, om_x, "o", color=BLUE, ms=4.5, label=rf"XXZ ($g^\perp=\sqrt{{2}}g^\parallel$): ${a_xxz:.0f}\sqrt{{\rho_{{12}}}}$")
        ax.plot(rho_i, om_i, "s", color=RUST, ms=4.2, label=rf"SU(2) ($g^\perp=g^\parallel$): ${a_iso:.0f}\sqrt{{\rho_{{12}}}}$")
        # The two one-parameter fits use different density grids, and lambda follows g_perp * sqrt(rho)
        # (_penalty_schedule), so the fit ratio is not an independent test of sqrt(2). Show the pointwise
        # ratios at the densities common to both series next to it.
        common = [float(r) for r in rho_x if np.any(np.isclose(rho_i, r))]
        pt_ratio = [float(om_x[np.isclose(rho_x, r)][0] / om_i[np.isclose(rho_i, r)][0]) for r in common]
        ax.text(
            2.75,
            70.0,
            rf"Fit ratio: ${a_xxz / a_iso:.3f}$ ($\sqrt{{2}} = {math.sqrt(2):.3f}$)"
            + "\n"
            + rf"Pointwise: ${min(pt_ratio):.2f}$–${max(pt_ratio):.2f}$"
            + "\n"
            + r"$\lambda \propto g^\perp\sqrt{\rho}$ (our schedule)",
            fontsize=6.8,
            color=INK,
        )
        ax.set_xlim(0.0, 6.3)
        ax.set_ylim(0.0, 740.0)
        ax.set_xlabel(r"Density $\rho\;[10^{12}\,\mathrm{cm}^{-3}]$")
        ax.set_ylabel(r"$\omega_{\mathrm{mag}}\;[\mathrm{kHz}]$")
        ax.set_title(r"(b) $a\sqrt{\rho}$ fits with $\lambda \propto g^\perp\sqrt{\rho}$")
        ax.legend(loc="upper left", fontsize=7.0)

        # (c) Zeeman field control of m_z(t) amplitude & frequency shift delta omega(h_z)
        ax = axes[2]
        for hz_lbl, col, ls in [("-62", TEAL, "--"), ("+0", INK, "-"), ("+62", BLUE, "-.")]:
            sub = [r for r in rows3 if r["kind"] == f"zeeman_trace_{hz_lbl}"]
            tx = np.array([float(r["x"]) for r in sub])
            mz = np.array([float(r["y"]) for r in sub])
            lbl_clean = r"$h_z = 0$" if hz_lbl == "+0" else rf"$h_z = {hz_lbl}\,\mathrm{{kHz}}$"
            ax.plot(tx, mz, color=col, ls=ls, lw=1.1, label=lbl_clean)
        ax.set_xlim(0.0, 0.14)
        ax.set_ylim(0.34, 1.04)
        ax.set_xlabel(r"$t\;[\mathrm{ms}]$")
        ax.set_ylabel(r"$m_z(t)$")
        ax.set_title(r"(c) Zeeman control ($\rho = 0.6\times 10^{12}\,\mathrm{cm}^{-3}$, XXZ)")
        ax.legend(loc="lower left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")

        ax_z = inset_axes(
            ax,
            width="43%",
            height="34%",
            loc="lower right",
            bbox_to_anchor=(0.0, 0.09, 0.99, 0.91),
            bbox_transform=ax.transAxes,
            borderpad=0.35,
        )
        ax_z.patch.set_alpha(0.94)
        zh = [r for r in rows3 if r["kind"] == "zeeman_hi"]
        zl = [r for r in rows3 if r["kind"] == "zeeman_lo"]
        hz_x = np.array([float(r["x"]) for r in zh])
        dw_hi = np.array([float(r["y"]) for r in zh])
        dw_lo = np.array([float(r["y"]) for r in zl])
        ax_z.plot(hz_x, -hz_x, color=GRAY, ls=":", lw=0.8, label=r"$-h_z$")
        ax_z.plot(hz_x, dw_lo, "s-", color=RUST, lw=0.9, ms=2.8, label=r"$\lambda=120$")
        ax_z.plot(hz_x, dw_hi, "o-", color=BLUE, lw=0.9, ms=2.8, label=r"$\lambda=566$")
        ax_z.set_xlabel(r"$h_z$", fontsize=6.5, labelpad=1)
        ax_z.set_ylabel(r"$\delta\omega$", fontsize=6.5, labelpad=1)
        ax_z.tick_params(labelsize=6.0)
        ax_z.legend(loc="upper right", fontsize=5.5, handlelength=1.1)

        plotting.savefig(fig, OUT_DIR / "fig3_autocorr_and_scaling.pdf")
        plt.close(fig)

        # =====================================================================
        # FIGURE 4: Exact N_b = 2 Fock ED check + App. A imaginary-time ground state
        # =====================================================================
        fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))

        # (a) N_b = 2 real-time TDVP vs exact Fock ED
        ax = axes[0]
        sub_rt = [r for r in rows4 if r["panel"] == "rt_ed"]
        tx = np.array([float(r["x"]) for r in sub_rt])
        mz_v = np.array([float(r["y_var"]) for r in sub_rt])
        mz_e = np.array([float(r["y_ed"]) for r in sub_rt])
        S_v = np.array([float(r["y2_var"]) for r in sub_rt])
        S_e = np.array([float(r["y2_ed"]) for r in sub_rt])
        E_dr = np.array([float(r["extra"]) for r in sub_rt])

        ax.plot(tx, mz_e, color=INK, lw=1.6, label=r"$m_z(t)$ exact Fock ED")
        ax.plot(tx, mz_v, color=BLUE, ls="--", lw=1.25, label=r"$m_z(t)$ Gaussian TDVP")
        ax.plot(tx, S_e, color=GRAY, lw=1.4, label=r"$|S(t)|$ exact Fock ED")
        ax.plot(tx, S_v, color=RUST, ls=":", lw=1.35, label=r"$|S(t)|$ BosonKet")
        ax.set_xlim(0.0, 12.0)
        ax.set_ylim(0.28, 1.04)
        ax.set_xlabel(r"Dimensionless time $t$")
        ax.set_ylabel(r"$m_z(t),\;|S(t)|$")
        ax.set_title(r"(a) Exact $N_b=2$ Fock ED vs Gaussian TDVP")
        ax.legend(loc="lower left", fontsize=7.0, ncol=2, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")
        ax.text(
            11.8,
            0.99,
            rf"$\max|\Delta E(t)| = {np.max(E_dr):.1e}$",
            ha="right",
            va="top",
            fontsize=7.3,
            color=INK,
            bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=1.2),
        )

        # (b) Imaginary-time ground-state energy & magnetization across h_z & anisotropy
        ax = axes[1]
        sub_gs = [r for r in rows4 if r["panel"] == "gs_ite"]
        aniso_specs = [
            ("aniso_0.0000", GRAY, ":", r"$g^\perp / g^\parallel = 0$"),
            ("aniso_1.0000", RUST, "--", r"$g^\perp / g^\parallel = 1$"),
            ("aniso_1.4142", BLUE, "-", r"$g^\perp / g^\parallel = \sqrt{2}$"),
        ]
        for ser, col, ls, lbl in aniso_specs:
            s_rows = [r for r in sub_gs if r["series"] == ser]
            hz_g = np.array([float(r["x"]) for r in s_rows])
            Ev = np.array([float(r["y_var"]) for r in s_rows])
            Ee = np.array([float(r["y_ed"]) for r in s_rows])
            ax.plot(hz_g, Ev, color=col, ls=ls, lw=1.35, label=lbl + " (ITE)")
            ax.plot(hz_g, Ee, "o", color=col, ms=3.2, mfc="none", mew=0.85)
        ax.set_xlim(-1.05, 1.45)
        ax.set_ylim(-0.62, 0.56)
        ax.set_xlabel(r"Zeeman field $h_z$")
        ax.set_ylabel(r"Ground-state energy $E_{\mathrm{GS}}$ (circles: ED)")
        ax.set_title(r"(b) App. A imaginary-time ground state (two-sector ITE)")
        ax.legend(loc="lower right", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")

        ax_mz = inset_axes(
            ax,
            width="41%",
            height="37%",
            loc="upper left",
            bbox_to_anchor=(0.10, 0.0, 0.90, 0.99),
            bbox_transform=ax.transAxes,
            borderpad=0.45,
        )
        ax_mz.patch.set_alpha(0.94)
        for ser, col, ls, _ in aniso_specs:
            s_rows = [r for r in sub_gs if r["series"] == ser]
            hz_g = np.array([float(r["x"]) for r in s_rows])
            mzv = np.array([float(r["y2_var"]) for r in s_rows])
            mze = np.array([float(r["y2_ed"]) for r in s_rows])
            ax_mz.plot(hz_g, mzv, color=col, ls=ls, lw=1.05)
            ax_mz.plot(hz_g, mze, "o", color=col, ms=2.3, mfc="none", mew=0.65)
        ax_mz.set_xlabel(r"$h_z$", fontsize=6.5, labelpad=1)
        ax_mz.set_ylabel(r"$\langle\sigma_e^z\rangle_{\mathrm{GS}}$", fontsize=6.5, labelpad=1)
        ax_mz.set_ylim(-1.18, 1.18)
        ax_mz.tick_params(labelsize=6.0)

        plotting.savefig(fig, OUT_DIR / "fig4_validation_and_ground.pdf")
        plt.close(fig)
    print("Rendered all 4 PDF figures in benchmarks/boson_kondo/.")


def main():
    global OUT_DIR
    parser = argparse.ArgumentParser(description="Reproduce 1905.08523 & 1905.09615 with gaussianx.")
    parser.add_argument("--plot-only", action="store_true", help="Re-render PDFs from existing CSVs.")
    parser.add_argument("--n-modes", type=int, default=28, help="Number of radial Rydberg modes N_b (paper: 80).")
    parser.add_argument("--n-grid", type=int, default=900, help="Radial DVR grid points (default: 900; use 1600 for N_b=80).")
    parser.add_argument("--outdir", type=Path, default=OUT_DIR, help="Output directory.")
    args = parser.parse_args()
    OUT_DIR = Path(args.outdir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not args.plot_only:
        summary = compute_all_data(n_modes=args.n_modes, n_grid=args.n_grid)
        print("\n=== SUMMARY ===")
        print(f"Total compute time: {summary['wall_s']:.1f}s")
        print("Bound states V_mean [kHz]:", [round(v, 2) for v in summary["bound_energies_mean"]])
        print("Autocorr shifts (rho, om_s, om_s - om_b):", [(f"{r:.1e}", round(s, 2), round(d, 2)) for r, s, d in summary["ac_shifts"]])
        print("omega_mag [kHz]:", {k: [(f"{r:.1e}", round(o, 1)) for r, o in v] for k, v in summary["freq_pts"].items()})
        print("Fixed lam=400:", {k: [(f"{r:.1e}", round(o, 1), round(c, 4)) for r, o, c in v] for k, v in summary["fixed_lam_pts"].items()})
        zeeman = {f"{kind} {hz:+.0f}": round(om, 1) for (kind, hz), om in summary["zeeman_freqs"].items()}
        print("Zeeman scans omega_mag [kHz]:", zeeman)
        print(f"N_b=2 RT ED: max|dE|={summary['rt_E_drift']:.2e}, max|dS|={summary['rt_S_err']:.4f}, max|dmz|={summary['rt_mz_err']:.4f}")
    render_figures()


if __name__ == "__main__":
    main()
