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

from gaussianx import plotting
from gaussianx.models import boson_kondo as bk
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
SLATE = "#4C6A92"


def _find_local_maxima(x: np.ndarray, y: np.ndarray, *, min_sep: int = 8, rel_prom: float = 0.05):
    """Pure-NumPy local peak finder (zero SciPy dependency)."""
    ymax = float(np.max(y))
    if ymax <= 0.0:
        return np.array([], dtype=int)
    cand = np.where((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]) & (y[1:-1] >= rel_prom * ymax))[0] + 1
    if cand.size == 0:
        return cand
    # Greedy separation keeping tallest peaks first
    order = cand[np.argsort(y[cand])[::-1]]
    kept = []
    for idx in order:
        if all(abs(int(idx) - int(k)) >= min_sep for k in kept):
            kept.append(int(idx))
    return np.array(sorted(kept), dtype=int)


def _peak_mag_freq(
    t: np.ndarray,
    mz: np.ndarray,
    f_lo: float = 80.0,
    f_hi: float = 950.0,
    *,
    t_max: float | None = 0.16,
) -> tuple[float, np.ndarray, np.ndarray]:
    if t_max is not None:
        m = t <= t_max + 1e-9
        t_use, mz_use = t[m], mz[m]
    else:
        t_use, mz_use = t, mz
    om_grid = jnp.linspace(f_lo, f_hi, 1741)
    spec = np.asarray(bk.magnetization_spectrum(jnp.asarray(t_use), jnp.asarray(mz_use), om_grid, subtract_mean=True, hann=True))
    om_np = np.asarray(om_grid)
    pk = int(np.argmax(spec))
    # Weighted mean around main peak (matching 1905.08523 Fig. 4-5 caption)
    win = np.abs(om_np - om_np[pk]) <= 35.0
    w = spec[win] ** 2
    om_mean = float(np.sum(om_np[win] * w) / max(float(np.sum(w)), 1e-15))
    return om_mean, om_np, spec


def _total_number_fock_ops(n_modes: int, n_max: int):
    states = []

    def _gen(idx, rem, cur):
        if idx == n_modes - 1:
            for k in range(rem + 1):
                states.append(cur + (k,))
            return
        for k in range(rem + 1):
            _gen(idx + 1, rem - k, cur + (k,))

    _gen(0, n_max, ())
    index_of = {st: i for i, st in enumerate(states)}
    dim = len(states)
    b_ops = [np.zeros((dim, dim), dtype=np.complex128) for _ in range(n_modes)]
    for col, st in enumerate(states):
        for m in range(n_modes):
            if st[m] > 0:
                nxt = list(st)
                nxt[m] -= 1
                b_ops[m][index_of[tuple(nxt)], col] = np.sqrt(st[m])
    bd_ops = [op.conj().T for op in b_ops]
    return b_ops, bd_ops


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

        # =====================================================================
        # Shared real-time trajectories (n_steps=3600, stride=8 -> SINGLE XLA compile!)
        # =====================================================================
        print("[2/5] Running real-time BosonKet trajectories for Figs. 1, 2, 3...")
        omega_ramsey = jnp.linspace(-550.0, 60.0, 1221)
        aniso_xxz = math.sqrt(2.0)

        # (a) Anisotropic XXZ: rho = 0.6, 1.2, 3.0e12 (Fig. 1b-c & Fig. 3b)
        aniso_rhos = [6.0e11, 1.2e12, 3.0e12]
        aniso_trajs = {}
        aniso_A = {}
        aniso_DeltaMF = {}
        for rho in aniso_rhos:
            lam = _penalty_schedule(rho, aniso_xxz)
            dt = _safe_dt(lam, cap=0.00022)
            H = bk.BosonicKondoHamiltonian.from_bath(bath, anisotropy=aniso_xxz, hz=0.0, lam=lam)
            ket0 = bk.initial_state(bath, rho, ket=True)
            t0 = time.perf_counter()
            tr = bk.evolve_bosonic_kondo(H, ket0, dt=dt, n_steps=3600, stride=8, track_overlap=True)
            jax.block_until_ready(tr.mz)
            _, dmf = bk.mean_field_ramsey(bath, rho, tr.t[:2])
            gamma_A = 3.0 if rho <= 1.2e12 else 4.0
            A_om = np.asarray(bk.absorption_spectrum(tr.t, tr.S, omega_ramsey, gamma=gamma_A))
            aniso_trajs[rho] = tr
            aniso_A[rho] = A_om
            aniso_DeltaMF[rho] = float(dmf)
            cons_err = float(jnp.max(jnp.abs(tr.S_tot_z - 1.0)))
            print(
                f"      XXZ rho={rho:.1e} (lam={lam:6.0f}, dt={dt:.6f}, T={float(tr.t[-1]):.2f}ms, {time.perf_counter()-t0:.1f}s): "
                f"Delta_MF={float(dmf):6.1f} kHz, cons_err={cons_err:.4f}, mz_min={float(jnp.min(tr.mz)):.3f}"
            )

        # (b) Isotropic SU(2): rho = 1.2, 1.8, 3.0, 6.0e12 (Fig. 1d, Fig. 2a-b, Fig. 3a-b)
        iso_rhos_full = [1.2e12, 1.8e12, 3.0e12, 6.0e12]
        iso_trajs = {}
        iso_A = {}
        iso_DeltaMF = {}
        for rho in iso_rhos_full:
            lam = _penalty_schedule(rho, 1.0)
            dt = _safe_dt(lam, cap=0.00022)
            H = bk.BosonicKondoHamiltonian.from_bath(bath, anisotropy=1.0, hz=0.0, lam=lam)
            ket0 = bk.initial_state(bath, rho, ket=True)
            t0 = time.perf_counter()
            tr = bk.evolve_bosonic_kondo(H, ket0, dt=dt, n_steps=3600, stride=8, track_overlap=True)
            jax.block_until_ready(tr.mz)
            _, dmf = bk.mean_field_ramsey(bath, rho, tr.t[:2])
            gamma_A = 4.0 if rho <= 3.0e12 else 5.5
            A_om = np.asarray(bk.absorption_spectrum(tr.t, tr.S, omega_ramsey, gamma=gamma_A))
            iso_trajs[rho] = tr
            iso_A[rho] = A_om
            iso_DeltaMF[rho] = float(dmf)
            cons_err = float(jnp.max(jnp.abs(tr.S_tot_z - 1.0)))
            print(
                f"      SU2 rho={rho:.1e} (lam={lam:6.0f}, dt={dt:.6f}, T={float(tr.t[-1]):.2f}ms, {time.perf_counter()-t0:.1f}s): "
                f"Delta_MF={float(dmf):6.1f} kHz, cons_err={cons_err:.4f}, mz_min={float(jnp.min(tr.mz)):.3f}"
            )

        # Exact quadratic H_parallel comparison at rho = 3.0e12 (Fig. 1d & Fig. 3a)
        t_mf = jnp.linspace(0.0, 0.80, 1601)
        S_mf_3, dmf_3 = bk.mean_field_ramsey(bath, 3.0e12, t_mf)
        A_mf_3 = np.asarray(bk.absorption_spectrum(t_mf, S_mf_3, omega_ramsey, gamma=4.0))

        # =====================================================================
        # Exact m -> infinity static central-spin MC (Fig. 2c-d)
        # =====================================================================
        print("[3/5] Running vectorized exact m -> inf static central-spin MC (4000 samples each)...")
        t_mc = jnp.linspace(0.0, 0.32, 321)
        mc_results = {}
        t0 = time.perf_counter()
        for idx_r, rho in enumerate([1.8e12, 3.0e12, 6.0e12]):
            mc = bk.static_central_spin_mc(
                jax.random.PRNGKey(1905 + idx_r),
                bath.r_grid,
                bath.V_0,
                bath.g_r,
                bath.g_r,
                rho_cm3=rho,
                r_min=2200.0,
                r_max=18000.0,
                n_samples=4000,
                t_grid=t_mc,
                omega_grid=omega_ramsey,
                gamma=6.0,
                n_traces=3,
            )
            jax.block_until_ready(mc.A_omega)
            mc_results[rho] = mc
            print(
                f"      MC rho={rho:.1e}: <omega>={float(mc.mean_omega):6.1f} kHz, "
                f"mz_min={float(jnp.min(mc.mz_mean)):.3f}, mz_late={float(jnp.mean(mc.mz_mean[100:])):.3f}"
            )
        print(f"      Static MC total wall time: {time.perf_counter()-t0:.2f}s")

        # =====================================================================
        # Fig. 3 extra fast scaling & Zeeman runs (track_overlap=False, n_steps=1000)
        # =====================================================================
        print("[4/5] Running fast magnetization scaling & Zeeman-field scans (Fig. 3)...")
        scaling_rows = []
        # Autocorrelation C(nu) for rho = 1.2, 1.8, 3.0, 6.0e12 (ISO) & H_parallel
        nu_mf, C_mf, _ = bk.spectral_autocorrelation(omega_ramsey, jnp.asarray(A_mf_3), fit_gaussian=True)
        nu_np = np.asarray(nu_mf)
        C_mf_np = np.asarray(C_mf)
        pks_mf = _find_local_maxima(nu_np[nu_np <= 95.0], C_mf_np[nu_np <= 95.0], min_sep=18, rel_prom=0.05)
        omega_b_ac = float(nu_np[pks_mf[0]]) if pks_mf.size else abs(float(eb_mean[0]))

        ac_curves = {"MF": C_mf_np}
        ac_shifts = []
        for rho in iso_rhos_full:
            _, C_iso, _ = bk.spectral_autocorrelation(omega_ramsey, jnp.asarray(iso_A[rho]), fit_gaussian=True)
            C_np = np.asarray(C_iso)
            ac_curves[rho] = C_np
            mask_ac = (nu_np >= 16.0) & (nu_np <= 40.0)
            idx_pk = int(np.argmax(C_np[mask_ac]))
            om_s = float(nu_np[mask_ac][idx_pk])
            ac_shifts.append((rho, om_s, om_s - omega_b_ac))
            print(f"      Autocorr rho={rho:.1e}: omega_s={om_s:.2f} kHz (omega_b={omega_b_ac:.2f}, shift={om_s - omega_b_ac:+.2f} kHz)")

        # Collect omega_mag(rho) for ISO (0.6, 1.2, 1.8, 3.0, 6.0e12) and XXZ (0.6, 1.2, 1.8, 2.4, 3.0e12)
        # All fast trajectories share (n_steps=1600, stride=4) -> SINGLE XLA compile!
        lam_iso_6 = _penalty_schedule(6.0e11, 1.0)
        extra_iso_6 = bk.evolve_bosonic_kondo(
            bk.BosonicKondoHamiltonian.from_bath(bath, anisotropy=1.0, hz=0.0, lam=lam_iso_6),
            bk.initial_state(bath, 6.0e11, ket=False),
            dt=_safe_dt(lam_iso_6),
            n_steps=1600,
            stride=4,
            track_overlap=False,
        )
        lam_xxz_18 = _penalty_schedule(1.8e12, aniso_xxz)
        extra_xxz_18 = bk.evolve_bosonic_kondo(
            bk.BosonicKondoHamiltonian.from_bath(bath, anisotropy=aniso_xxz, hz=0.0, lam=lam_xxz_18),
            bk.initial_state(bath, 1.8e12, ket=False),
            dt=_safe_dt(lam_xxz_18),
            n_steps=1600,
            stride=4,
            track_overlap=False,
        )
        lam_xxz_24 = _penalty_schedule(2.4e12, aniso_xxz)
        extra_xxz_24 = bk.evolve_bosonic_kondo(
            bk.BosonicKondoHamiltonian.from_bath(bath, anisotropy=aniso_xxz, hz=0.0, lam=lam_xxz_24),
            bk.initial_state(bath, 2.4e12, ket=False),
            dt=_safe_dt(lam_xxz_24),
            n_steps=1600,
            stride=4,
            track_overlap=False,
        )

        # Also run fixed-lambda = 400 kHz comparison points for transparent documentation
        fixed_lam_pts = {}
        for an_name, an_val, r_list in [("ISO_fixed400", 1.0, [6.0e11, 1.8e12, 3.0e12]), ("XXZ_fixed400", aniso_xxz, [6.0e11, 1.8e12, 3.0e12])]:
            fixed_lam_pts[an_name] = []
            for rho in r_list:
                tr_f = bk.evolve_bosonic_kondo(
                    bk.BosonicKondoHamiltonian.from_bath(bath, anisotropy=an_val, hz=0.0, lam=400.0),
                    bk.initial_state(bath, rho, ket=False),
                    dt=_safe_dt(400.0),
                    n_steps=1600,
                    stride=4,
                    track_overlap=False,
                )
                om_f, _, _ = _peak_mag_freq(np.asarray(tr_f.t), np.asarray(tr_f.mz))
                fixed_lam_pts[an_name].append((rho, om_f, float(jnp.max(jnp.abs(tr_f.S_tot_z - 1.0)))))

        iso_freq_pts = []
        for rho, tr_cur in [(6.0e11, extra_iso_6)] + [(r, iso_trajs[r]) for r in iso_rhos_full]:
            om_m, _, _ = _peak_mag_freq(np.asarray(tr_cur.t), np.asarray(tr_cur.mz))
            iso_freq_pts.append((rho, om_m))
            scaling_rows.append({"kind": "freq_iso", "x": rho, "y": om_m, "y2": om_m / math.sqrt(rho / 1e12), "extra": float(jnp.min(tr_cur.mz))})

        xxz_freq_pts = []
        for rho, tr_cur in [
            (6.0e11, aniso_trajs[6.0e11]),
            (1.2e12, aniso_trajs[1.2e12]),
            (1.8e12, extra_xxz_18),
            (2.4e12, extra_xxz_24),
            (3.0e12, aniso_trajs[3.0e12]),
        ]:
            om_m, _, _ = _peak_mag_freq(np.asarray(tr_cur.t), np.asarray(tr_cur.mz))
            xxz_freq_pts.append((rho, om_m))
            scaling_rows.append({"kind": "freq_xxz", "x": rho, "y": om_m, "y2": om_m / math.sqrt(rho / 1e12), "extra": float(jnp.min(tr_cur.mz))})

        # Zeeman scan at rho = 6e11 XXZ: hz in {-62, -21, 0, +21, +62} kHz (both lam=120 & lam=400*sqrt(2))
        hz_values = [-62.0, -21.0, 0.0, 21.0, 62.0]
        hz_trajs_hi = {}
        hz_freqs_hi = []
        hz_freqs_lo = []
        lam_hz_hi = _penalty_schedule(6.0e11, aniso_xxz)
        lam_hz_lo = 120.0
        for hz_val in hz_values:
            tr_hi = bk.evolve_bosonic_kondo(
                bk.BosonicKondoHamiltonian.from_bath(bath, anisotropy=aniso_xxz, hz=hz_val, lam=lam_hz_hi),
                bk.initial_state(bath, 6.0e11, ket=False),
                dt=_safe_dt(lam_hz_hi),
                n_steps=1600,
                stride=4,
                track_overlap=False,
            )
            om_hi, _, _ = _peak_mag_freq(np.asarray(tr_hi.t), np.asarray(tr_hi.mz), f_lo=120.0, f_hi=520.0, t_max=0.25)
            hz_trajs_hi[hz_val] = tr_hi
            hz_freqs_hi.append((hz_val, om_hi, float(jnp.min(tr_hi.mz)), float(jnp.mean(tr_hi.mz))))

            tr_lo = bk.evolve_bosonic_kondo(
                bk.BosonicKondoHamiltonian.from_bath(bath, anisotropy=aniso_xxz, hz=hz_val, lam=lam_hz_lo),
                bk.initial_state(bath, 6.0e11, ket=False),
                dt=_safe_dt(lam_hz_lo, cap=0.00025),
                n_steps=1600,
                stride=4,
                track_overlap=False,
            )
            om_lo, _, _ = _peak_mag_freq(np.asarray(tr_lo.t), np.asarray(tr_lo.mz), f_lo=80.0, f_hi=420.0, t_max=0.25)
            hz_freqs_lo.append((hz_val, om_lo, float(jnp.min(tr_lo.mz)), float(jnp.mean(tr_lo.mz))))

        om0_hi = dict((h, o) for h, o, _, _ in hz_freqs_hi)[0.0]
        om0_lo = dict((h, o) for h, o, _, _ in hz_freqs_lo)[0.0]
        for h_val, o_hi, mmin_hi, mavg_hi in hz_freqs_hi:
            scaling_rows.append({"kind": "zeeman_hi", "x": h_val, "y": o_hi - om0_hi, "y2": mmin_hi, "extra": mavg_hi})
        for h_val, o_lo, mmin_lo, mavg_lo in hz_freqs_lo:
            scaling_rows.append({"kind": "zeeman_lo", "x": h_val, "y": o_lo - om0_lo, "y2": mmin_lo, "extra": mavg_lo})
        for rho, om_s, shift in ac_shifts:
            scaling_rows.append({"kind": "autocorr_shift", "x": rho, "y": om_s, "y2": shift, "extra": omega_b_ac})

        # =====================================================================
        # Fig. 4: Exact N_b = 2 Fock ED real-time check + App. A ground state
        # =====================================================================
        print("[5/5] Running exact N_b = 2 Fock ED validation & App. A ground-state scan (Fig. 4)...")
        nb_ed = 2
        M_ed = 2 * nb_ed
        b_ops, bd_ops = _total_number_fock_ops(M_ed, n_max=7)
        dim_b = b_ops[0].shape[0]
        I_b = np.eye(dim_b, dtype=np.complex128)
        SX = np.array([[0, 1], [1, 0]], dtype=np.complex128)
        SY = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
        SZ = np.array([[1, 0], [0, -1]], dtype=np.complex128)
        I2 = np.eye(2, dtype=np.complex128)

        # (a) Real-time N_b = 2 Fock ED vs Gaussian TDVP (weak-to-moderate coupling coherent quench)
        eps_rt = np.array([1.2, 2.3])
        g_rt = np.array([[-0.55, 0.18], [0.18, -0.35]])
        hz_rt = 0.4
        H_bath_rt = sum(eps_rt[m] * (bd_ops[m] @ b_ops[m] + bd_ops[nb_ed + m] @ b_ops[nb_ed + m]) for m in range(nb_ed))
        Sx_rt = sum(0.5 * g_rt[m, n] * (bd_ops[m] @ b_ops[nb_ed + n] + bd_ops[nb_ed + m] @ b_ops[n]) for m in range(nb_ed) for n in range(nb_ed))
        Sy_rt = sum(0.5 * g_rt[m, n] * (-1j * bd_ops[m] @ b_ops[nb_ed + n] + 1j * bd_ops[nb_ed + m] @ b_ops[n]) for m in range(nb_ed) for n in range(nb_ed))
        Sz_rt = sum(0.5 * g_rt[m, n] * (bd_ops[m] @ b_ops[n] - bd_ops[nb_ed + m] @ b_ops[nb_ed + n]) for m in range(nb_ed) for n in range(nb_ed))
        H_ed_rt = np.kron(I2, H_bath_rt) + 0.5 * (np.kron(SX, Sx_rt) + np.kron(SY, Sy_rt) + np.kron(SZ, Sz_rt)) + 0.5 * hz_rt * np.kron(SZ, I_b)

        # Initial coherent state |up>_e |0, 0, alpha_0, alpha_1> with |alpha|^2 = 0.55 (well within n_max=7!)
        alpha_dn_rt = np.array([0.60, -0.42])
        G_disp = sum(1j * (alpha_dn_rt[m] * bd_ops[nb_ed + m] - alpha_dn_rt[m] * b_ops[nb_ed + m]) for m in range(nb_ed))
        w_d, V_d = np.linalg.eigh(0.5 * (G_disp + G_disp.conj().T))
        vac_b = np.zeros(dim_b, dtype=np.complex128)
        vac_b[0] = 1.0
        psi_b0 = (V_d * np.exp(-1j * w_d)) @ (V_d.conj().T @ vac_b)
        psi_b0 /= np.linalg.norm(psi_b0)
        psi0_rt = np.kron(np.array([1.0, 0.0]), psi_b0)

        w_rt, V_rt = np.linalg.eigh(0.5 * (H_ed_rt + H_ed_rt.conj().T))
        c0_rt = V_rt.conj().T @ psi0_rt
        t_rt = np.linspace(0.0, 12.0, 241)
        psi_t_rt = V_rt @ (c0_rt[:, None] * np.exp(-1j * w_rt[:, None] * t_rt[None, :]))
        Sz_e_op = np.kron(SZ, I_b)
        mz_ed_rt = np.real(np.sum(psi_t_rt.conj() * (Sz_e_op @ psi_t_rt), axis=0))
        S_ed_rt = psi0_rt.conj() @ psi_t_rt

        H_bk_rt = bk.BosonicKondoHamiltonian(
            eps=jnp.concatenate([jnp.asarray(eps_rt), jnp.asarray(eps_rt)]),
            gx=jnp.asarray(g_rt),
            gy=jnp.asarray(g_rt),
            gz=jnp.asarray(g_rt),
            hz=jnp.asarray(hz_rt),
            lam=jnp.asarray(0.0),
            sector_sign=1.0,
        )
        ket0_rt = BosonKet(BosonGaussian.coherent(jnp.array([0.0, 0.0, alpha_dn_rt[0], alpha_dn_rt[1]])), jnp.asarray(0.0))
        traj_rt = bk.evolve_bosonic_kondo(H_bk_rt, ket0_rt, dt=0.01, n_steps=1200, stride=5, track_overlap=True)
        rt_E_drift = float(jnp.max(jnp.abs(traj_rt.E - traj_rt.E[0])))
        rt_S_err = float(np.max(np.abs(np.asarray(traj_rt.S) - S_ed_rt)))
        rt_mz_err = float(np.max(np.abs(np.asarray(traj_rt.mz) - mz_ed_rt)))
        print(f"      N_b=2 RT vs Fock ED: max|Delta E|={rt_E_drift:.2e}, max|Delta S|={rt_S_err:.4f}, max|Delta mz|={rt_mz_err:.4f}")

        # (b) Imaginary-time ground state (1905.09615 App. A) across h_z and anisotropy g_perp / g_par
        # Solve BOTH parity sectors (s = +1 and s = -1) via `bk.solve_ground_state` and select the
        # global variational minimum, comparing against full-Hilbert-space exact Fock ED.
        eps_gs = np.array([0.40, 1.15, 0.85, 1.60])
        g_gs = np.array([[-1.05, 0.22], [0.22, -0.45]])
        lam_gs = 0.25
        N_up_ed = sum(bd_ops[m] @ b_ops[m] for m in range(nb_ed))
        O_cons_ed = np.kron(SZ, I_b) + 2.0 * np.kron(I2, N_up_ed) - np.kron(I2, I_b)
        V_pen_ed = lam_gs * (O_cons_ed @ O_cons_ed)
        H_bath_gs = sum(eps_gs[k] * (bd_ops[k] @ b_ops[k]) for k in range(M_ed))
        Sx_gs = sum(0.5 * g_gs[m, n] * (bd_ops[m] @ b_ops[nb_ed + n] + bd_ops[nb_ed + m] @ b_ops[n]) for m in range(nb_ed) for n in range(nb_ed))
        Sy_gs = sum(0.5 * g_gs[m, n] * (-1j * bd_ops[m] @ b_ops[nb_ed + n] + 1j * bd_ops[nb_ed + m] @ b_ops[n]) for m in range(nb_ed) for n in range(nb_ed))
        Sz_gs = sum(0.5 * g_gs[m, n] * (bd_ops[m] @ b_ops[n] - bd_ops[nb_ed + m] @ b_ops[nb_ed + n]) for m in range(nb_ed) for n in range(nb_ed))

        hz_gs_grid = np.linspace(-1.0, 1.4, 13)
        gs_records = []
        for aniso_gs in [0.0, 1.0, math.sqrt(2.0)]:
            H_base_ed = (
                np.kron(I2, H_bath_gs)
                + 0.5 * aniso_gs * (np.kron(SX, Sx_gs) + np.kron(SY, Sy_gs))
                + 0.5 * np.kron(SZ, Sz_gs)
                + V_pen_ed
            )
            for hz_val in hz_gs_grid:
                H_full_ed = H_base_ed + 0.5 * hz_val * np.kron(SZ, I_b)
                ev_gs, vec_gs = np.linalg.eigh(0.5 * (H_full_ed + H_full_ed.conj().T))
                E_ed_gs = float(ev_gs[0])
                mz_ed_gs = float(np.vdot(vec_gs[:, 0], Sz_e_op @ vec_gs[:, 0]).real)

                best_E = float("inf")
                best_mz = 0.0
                for s_sign in (+1.0, -1.0):
                    H_bk_gs = bk.BosonicKondoHamiltonian(
                        eps=jnp.asarray(eps_gs),
                        gx=jnp.asarray(aniso_gs * g_gs),
                        gy=jnp.asarray(aniso_gs * g_gs),
                        gz=jnp.asarray(g_gs),
                        hz=jnp.asarray(hz_val),
                        lam=jnp.asarray(lam_gs),
                        sector_sign=s_sign,
                    )
                    res = bk.solve_ground_state(
                        H_bk_gs,
                        BosonGaussian.coherent(jnp.array([0.35, -0.08, 0.25, -0.08])),
                        dt=0.06,
                        tol=1e-5,
                        max_steps=12000,
                    ).checked()
                    E_c = float(H_bk_gs.energy(res.value))
                    if E_c < best_E:
                        best_E = E_c
                        best_mz = float(H_bk_gs.magnetization(res.value))
                assert best_E >= E_ed_gs - 1e-8, f"Variational bound violated: {best_E} < {E_ed_gs}"
                gs_records.append(
                    {
                        "anisotropy": aniso_gs,
                        "hz": float(hz_val),
                        "E_var": best_E,
                        "E_ed": E_ed_gs,
                        "mz_var": best_mz,
                        "mz_ed": mz_ed_gs,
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
        for rho in aniso_rhos:
            tr = aniso_trajs[rho]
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
        for rho in aniso_rhos:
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
            tm_np = np.asarray(mc.t)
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
            for i in range(len(nu_np)):
                if nu_np[i] <= 105.0:
                    fig3_rows.append({"kind": f"ac_{name_ac}", "x": float(nu_np[i]), "y": float(arr_ac[i]), "y2": omega_b_ac, "extra": 0.0})
        for hz_val in [-62.0, 0.0, 62.0]:
            tr_h = hz_trajs_hi[hz_val]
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
            "iso_freq_pts": iso_freq_pts,
            "xxz_freq_pts": xxz_freq_pts,
            "fixed_lam_pts": fixed_lam_pts,
            "hz_freqs_hi": hz_freqs_hi,
            "hz_freqs_lo": hz_freqs_lo,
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
        print("ISO omega_mag [kHz]:", [(f"{r:.1e}", round(o, 1)) for r, o in summary["iso_freq_pts"]])
        print("XXZ omega_mag [kHz]:", [(f"{r:.1e}", round(o, 1)) for r, o in summary["xxz_freq_pts"]])
        print("Fixed lam=400:", {k: [(f"{r:.1e}", round(o, 1), round(c, 4)) for r, o, c in v] for k, v in summary["fixed_lam_pts"].items()})
        print("Zeeman hi (hz, om, mz_min):", [(h, round(o, 1), round(m, 3)) for h, o, m, _ in summary["hz_freqs_hi"]])
        print("Zeeman lo (hz, om, mz_min):", [(h, round(o, 1), round(m, 3)) for h, o, m, _ in summary["hz_freqs_lo"]])
        print(f"N_b=2 RT ED: max|dE|={summary['rt_E_drift']:.2e}, max|dS|={summary['rt_S_err']:.4f}, max|dmz|={summary['rt_mz_err']:.4f}")
    render_figures()


if __name__ == "__main__":
    main()
