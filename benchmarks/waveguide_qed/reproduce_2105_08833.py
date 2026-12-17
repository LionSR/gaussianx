r"""Reproduction of Ashida, Yokota, İmamoğlu & Demler, *Nonperturbative Waveguide Quantum Electrodynamics* (`arXiv:2105.08833`, PRR 4, 023194, 2022).

Uses `gaussianx.models.waveguide_qed` (asymptotically decoupled non-Gaussian
polaron frame, `gaussianx.fock.BosonFock`, `gaussianx.quadrature`,
`gaussianx.minimizers.lbfgs`, `gaussianx.solvers.bracketed`, and
`gaussianx.dynamics.gl4_step`), orchestrated via `gaussianx.experiment` typed
`Config` / `Choice` / `Resources` / `cache_or_run` / `run_cli`.

Suites
------
- `static`: Renormalized frequencies $\Omega_n$, displacements $\xi_n$, AD vs.
  Coulomb photon numbers for the two lowest eigenstates (`Fig. 2 / fig_xi`),
  vacuum-dressed double-well barrier $v_{\mathrm{eff}}(g)$ (`Fig. 4 / fig_veff`),
  two-emitter couplings $\mu_{21}, m_{\mathrm{eff}}$ (`Fig. 7 / fig_G12`), and
  gapless circuit-QED reentrant phase boundary (`Fig. 9 / fig_frg`).
- `spectrum`: Full $L = 19$ ($M_e = 10, N_c = 2$) excitation spectrum with
  $\mathbb{Z}_2$-BIC and quasi-BIC closeups (`Fig. 3 / fig_sp`), effective
  two-level AD-RWA / AD-Rabi vs. Coulomb-RWA comparison (`Fig. 5 / fig_rwa_rev`),
  and $N_c = 0\text{--}4$ photon-cutoff convergence across $g \in [0.1, 50]$
  (`Fig. 10 / fig_nc`).
- `quench`: All three real-time quench protocols $d_i \to d_f$ in DSC and ESC
  regimes (`Fig. 6(a–i) / fig_quench`) plus short-time `gl4_step` verification.
- `scattering`: Nonperturbative single-photon scattering $T(\omega), R(\omega)$
  and linewidth turnover (AD vs. RWA), plus $N_b = 200$ continuum waveguide
  canonical vs. `lbfgs` variational polaron dressing and virtual photon cloud.
- `plot`: Render all 9 publication PDFs in `benchmarks/waveguide_qed/` and
  220-DPI gallery WebPs in `docs/assets/benchmarks/ashida_2022_waveguide_qed/`.
- `all`: Run `static`, `spectrum`, `quench`, `scattering`, and `plot` in order.

Run from the repository root::

    python benchmarks/waveguide_qed/reproduce_2105_08833.py --suite all
"""

from __future__ import annotations

import csv
import io
import math
from pathlib import Path
import platform
import resource
import sys
import time
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
ASSETS_DIR = (
    REPO_ROOT / "docs" / "assets" / "benchmarks" / "ashida_2022_waveguide_qed"
)
RUNS_ROOT = BENCH_DIR / "runs"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gaussianx import plotting
from gaussianx.experiment import Choice, Config, Resources, cache_or_run, run_cli
from gaussianx.models import waveguide_qed as wq


# ---------------------------------------------------------------------------
# Generic hardware & memory telemetry (no hostnames or local user paths)
# ---------------------------------------------------------------------------


def _hardware_label() -> str:
    mach = platform.machine().lower()
    sys_name = platform.system().lower()
    if sys_name == "darwin" and ("arm" in mach or "aarch" in mach):
        return "Apple Silicon CPU (float64)"
    return f"CPU ({mach}, float64)"


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system().lower() == "darwin":
        return float(rss) / (1024.0 * 1024.0)
    return float(rss) / 1024.0


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _save_fig_and_webp(fig, stem: str, *, webp_dpi: int = 220) -> None:
    from PIL import Image

    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor("white")
    pdf_path = BENCH_DIR / f"{stem}.pdf"
    webp_path = ASSETS_DIR / f"{stem}.webp"
    plotting.savepdf(fig, pdf_path)

    buf = io.BytesIO()
    fig.savefig(
        buf,
        format="png",
        dpi=webp_dpi,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.1,
    )
    buf.seek(0)
    with Image.open(buf) as img:
        img.convert("RGB").save(webp_path, format="WEBP", quality=92, method=6)


# ---------------------------------------------------------------------------
# Typed experiment configurations (gaussianx.experiment)
# ---------------------------------------------------------------------------


class WaveguideQEDTask(Choice):
    """Tagged union base for arXiv:2105.08833 reproduction tasks."""


class StaticParametersTask(WaveguideQEDTask):
    """Fig. 2 (fig_xi), Fig. 4 (fig_veff), Fig. 7 (fig_G12), Fig. 9 (fig_frg)."""

    m_xi: int = 10
    m_veff: int = 15
    n_g_xi_modes: int = 61
    n_g_xi_photons: int = 37
    n_g_veff: int = 121
    n_r_g12: int = 101
    n_eta_frg: int = 120

    @property
    def slug(self) -> str:
        return f"static-M{self.m_xi}-{self.m_veff}-frg{self.n_eta_frg}"


class SpectrumTask(WaveguideQEDTask):
    """Fig. 3 (fig_sp), Fig. 5 (fig_rwa_rev), and Fig. 10 (fig_nc)."""

    m_sp: int = 10
    n_g_sp: int = 75
    n_g_zoom: int = 45
    n_g_rwa_lin: int = 45
    n_g_rwa_log: int = 45
    m_nc: int = 7
    nc_max: int = 4

    @property
    def slug(self) -> str:
        return f"spectrum-M{self.m_sp}-ng{self.n_g_sp}-nc{self.nc_max}"


class QuenchTask(WaveguideQEDTask):
    """Fig. 6(a-i) (fig_quench): all three DSC/ESC quench protocols + GL4 check."""

    m_dsc: int = 21  # L = 41 cavities
    m_esc: int = 11  # L = 21 cavities
    t_max: float = 300.0
    n_times: int = 301
    n_photon_cutoff: int = 2

    @property
    def slug(self) -> str:
        return f"quench-M{self.m_dsc}-{self.m_esc}-T{int(self.t_max)}"


class ScatteringContinuumTask(WaveguideQEDTask):
    """Single-photon AD vs RWA scattering + N_b=200 continuum variational polaron."""

    m_scat: int = 15
    n_freqs: int = 301
    n_g_gamma: int = 45
    n_modes_cont: int = 200

    @property
    def slug(self) -> str:
        return f"scattering-M{self.m_scat}-cont{self.n_modes_cont}"


class WaveguideConfig(Config):
    """Top-level CLI configuration for `reproduce_2105_08833.py`."""

    suite: Literal["static", "spectrum", "quench", "scattering", "plot", "all"] = "all"
    force: bool = False
    resources: Resources = Resources()


# ---------------------------------------------------------------------------
# Suite 1: Static parameters (fig_xi, fig_veff, fig_G12, fig_frg)
# ---------------------------------------------------------------------------


def _run_static(task: StaticParametersTask, run) -> dict[str, Any]:
    t0 = time.perf_counter()
    with jax.enable_x64():
        # --- Fig. 2 (fig_xi): Omega_n, xi_n, and 2-lowest-state photon counts ---
        g_modes = np.geomspace(1e-2, 1e2, task.n_g_xi_modes)
        ad_fn = jax.jit(
            lambda gv: wq.waveguide_ad_diagonalize(
                wq.waveguide_qed_bath(task.m_xi, g=gv, bandwidth=0.2, v=0.5, d=1.2)
            )
        )
        om_all = np.zeros((len(g_modes), task.m_xi))
        xi_all = np.zeros((len(g_modes), task.m_xi))
        for i, gv in enumerate(g_modes):
            out = ad_fn(jnp.asarray(gv))
            om_all[i] = np.asarray(out["omega_dressed"])
            xi_all[i] = np.asarray(out["xi_n"])

        g_ph = np.geomspace(1e-2, 50.0, task.n_g_xi_photons)
        solve_even = jax.jit(
            lambda gv: wq.solve_waveguide_qed_ground(
                wq.waveguide_qed_bath(task.m_xi, g=gv, bandwidth=0.2, v=0.5, d=1.2),
                n_photon_cutoff=2,
                alpha_cutoff=10,
                n_grid=141,
                x_max=3.2,
                n_eig=2,
                parity_sector="even",
            )
        )
        solve_odd = jax.jit(
            lambda gv: wq.solve_waveguide_qed_ground(
                wq.waveguide_qed_bath(task.m_xi, g=gv, bandwidth=0.2, v=0.5, d=1.2),
                n_photon_cutoff=2,
                alpha_cutoff=10,
                n_grid=141,
                x_max=3.2,
                n_eig=2,
                parity_sector="odd",
            )
        )
        n_ad_gs = np.zeros(len(g_ph))
        n_ad_ex = np.zeros(len(g_ph))
        n_coul_gs = np.zeros(len(g_ph))
        n_coul_ex = np.zeros(len(g_ph))
        for i, gv in enumerate(g_ph):
            se = solve_even(jnp.asarray(gv))
            so = solve_odd(jnp.asarray(gv))
            n_ad_gs[i] = float(se.photon_number_ad)
            n_coul_gs[i] = float(se.photon_number_coulomb)
            n_ad_ex[i] = float(so.photon_number_ad)
            n_coul_ex[i] = float(so.photon_number_coulomb)

        # --- Fig. 4 (fig_veff): Effective potential barrier v_eff(g) ---
        g_veff = np.geomspace(1e-2, 1e2, task.n_g_veff)
        veff_ad = jax.jit(
            lambda gv: wq.waveguide_ad_diagonalize(
                wq.waveguide_qed_bath(task.m_veff, g=gv, bandwidth=0.1, v=0.5, d=1.0)
            )["xi_sq"]
        )
        xi_sq_veff = np.array([float(veff_ad(jnp.asarray(gv))) for gv in g_veff])
        veff_d10, deff_d10 = wq.double_well_effective_barrier(
            0.5, 1.0, jnp.asarray(xi_sq_veff)
        )
        veff_d06, deff_d06 = wq.double_well_effective_barrier(
            0.5, 0.6, jnp.asarray(xi_sq_veff)
        )
        veff_d10 = np.asarray(veff_d10)
        veff_d06 = np.asarray(veff_d06)

        # Representative spatial V_eff(Q) profiles for insets
        q_prof = np.linspace(-1.6, 1.6, 161)
        g_samples = (0.05, 1.0, 20.0)
        prof_d10 = {}
        prof_d06 = {}
        for gs in g_samples:
            x2 = float(veff_ad(jnp.asarray(gs)))
            prof_d10[gs] = np.asarray(
                wq.waveguide_effective_potential(
                    lambda q: 0.5 * (1.0 - (q / 1.0) ** 2) ** 2,
                    jnp.asarray(q_prof),
                    x2,
                )
            )
            prof_d06[gs] = np.asarray(
                wq.waveguide_effective_potential(
                    lambda q: 0.5 * (1.0 - (q / 0.6) ** 2) ** 2,
                    jnp.asarray(q_prof),
                    x2,
                )
            )

        # --- Fig. 7 (fig_G12): Two-emitter mu_21(r) and m_eff(r) ---
        rs = np.linspace(0.0, 5.0, task.n_r_g12)
        g12_data = {}
        for gv in (0.5, 2.0, 5.0):
            res = wq.two_emitter_waveguide_parameters(jnp.asarray(rs), g=gv, J=0.2)
            g12_data[gv] = {
                "mu_21": np.asarray(res["mu_21"]),
                "m_eff": np.asarray(res["m_eff"]),
            }

        # --- Fig. 9 (fig_frg): Circuit-QED reentrant localization boundary ---
        etas_lo = np.linspace(0.02, 0.94, 48, endpoint=False)
        etas_mid = np.linspace(0.94, 1.06, 36, endpoint=False)
        etas_hi = np.linspace(1.06, 1.50, 36)
        etas = np.concatenate([etas_lo, etas_mid, etas_hi])
        cq = wq.circuit_qed_reentrant_phase(
            jnp.asarray(etas), e_c=1.0, W=30.0, phi0=1.0, n_modes=200, n_freq_quad=128
        )
        inv_vc = np.asarray(cq["inv_v_c"])
        ec_eff_inf = np.asarray(cq["ec_eff_exact"])
        ec_eff_m = np.asarray(cq["ec_eff_finite_M"])

    wall_s = time.perf_counter() - t0
    peak_mb = _peak_rss_mb()

    # Save arrays to run dir & summary CSVs to BENCH_DIR
    run.save_arrays(
        {
            "g_modes": g_modes,
            "om_all": om_all,
            "xi_all": xi_all,
            "g_ph": g_ph,
            "n_ad_gs": n_ad_gs,
            "n_ad_ex": n_ad_ex,
            "n_coul_gs": n_coul_gs,
            "n_coul_ex": n_coul_ex,
            "g_veff": g_veff,
            "xi_sq_veff": xi_sq_veff,
            "veff_d10": veff_d10,
            "veff_d06": veff_d06,
            "q_prof": q_prof,
            "prof_d10_005": prof_d10[0.05],
            "prof_d10_100": prof_d10[1.0],
            "prof_d10_2000": prof_d10[20.0],
            "prof_d06_005": prof_d06[0.05],
            "prof_d06_100": prof_d06[1.0],
            "prof_d06_2000": prof_d06[20.0],
            "rs": rs,
            "mu21_05": g12_data[0.5]["mu_21"],
            "meff_05": g12_data[0.5]["m_eff"],
            "mu21_20": g12_data[2.0]["mu_21"],
            "meff_20": g12_data[2.0]["m_eff"],
            "mu21_50": g12_data[5.0]["mu_21"],
            "meff_50": g12_data[5.0]["m_eff"],
            "etas": etas,
            "inv_vc": inv_vc,
            "ec_eff_inf": ec_eff_inf,
            "ec_eff_m": ec_eff_m,
        }
    )

    _write_csv(
        BENCH_DIR / "fig_xi_photons.csv",
        ["g", "n_ad_gs", "n_ad_ex1", "n_coul_gs", "n_coul_ex1"],
        [
            {
                "g": f"{g_ph[i]:.6g}",
                "n_ad_gs": f"{n_ad_gs[i]:.8e}",
                "n_ad_ex1": f"{n_ad_ex[i]:.8e}",
                "n_coul_gs": f"{n_coul_gs[i]:.8e}",
                "n_coul_ex1": f"{n_coul_ex[i]:.8e}",
            }
            for i in range(len(g_ph))
        ],
    )
    _write_csv(
        BENCH_DIR / "fig_veff_barrier.csv",
        ["g", "xi_sq", "v_eff_d10", "v_eff_d06"],
        [
            {
                "g": f"{g_veff[i]:.6g}",
                "xi_sq": f"{xi_sq_veff[i]:.8e}",
                "v_eff_d10": f"{veff_d10[i]:.8e}",
                "v_eff_d06": f"{veff_d06[i]:.8e}",
            }
            for i in range(len(g_veff))
        ],
    )
    _write_csv(
        BENCH_DIR / "fig_G12_two_emitter.csv",
        ["r", "mu21_g0.5", "meff_g0.5", "mu21_g2", "meff_g2", "mu21_g5", "meff_g5"],
        [
            {
                "r": f"{rs[i]:.4f}",
                "mu21_g0.5": f"{g12_data[0.5]['mu_21'][i]:.8f}",
                "meff_g0.5": f"{g12_data[0.5]['m_eff'][i]:.8f}",
                "mu21_g2": f"{g12_data[2.0]['mu_21'][i]:.8f}",
                "meff_g2": f"{g12_data[2.0]['m_eff'][i]:.8f}",
                "mu21_g5": f"{g12_data[5.0]['mu_21'][i]:.8f}",
                "meff_g5": f"{g12_data[5.0]['m_eff'][i]:.8f}",
            }
            for i in range(len(rs))
        ],
    )
    _write_csv(
        BENCH_DIR / "fig_frg_circuit_qed.csv",
        ["eta", "inv_v_c", "ec_eff_exact", "ec_eff_finite_M"],
        [
            {
                "eta": f"{etas[i]:.6f}",
                "inv_v_c": f"{inv_vc[i]:.6f}",
                "ec_eff_exact": f"{ec_eff_inf[i]:.6f}",
                "ec_eff_finite_M": f"{ec_eff_m[i]:.6f}",
            }
            for i in range(len(etas))
        ],
    )

    i_cusp = int(np.argmax(inv_vc))
    return {
        "wall_s": round(wall_s, 3),
        "peak_rss_mb": round(peak_mb, 1),
        "hardware": _hardware_label(),
        "veff_d10_min": float(np.min(veff_d10)),
        "veff_d06_zero_span": [
            float(g_veff[veff_d06 <= 1e-12][0]),
            float(g_veff[veff_d06 <= 1e-12][-1]),
        ],
        "n_coul_gs_g50": float(n_coul_gs[-1]),
        "n_ad_gs_g50": float(n_ad_gs[-1]),
        "frg_cusp_eta": float(etas[i_cusp]),
        "frg_cusp_inv_vc": float(inv_vc[i_cusp]),
    }


# ---------------------------------------------------------------------------
# Suite 2: Spectrum, two-level models, and N_c convergence (fig_sp, fig_rwa_rev, fig_nc)
# ---------------------------------------------------------------------------


def _run_spectrum(task: SpectrumTask, run) -> dict[str, Any]:
    t0 = time.perf_counter()
    with jax.enable_x64():
        # --- Fig. 3 (fig_sp): L=19 (M_e=10), J=0.1, v=0.5, d=0.87, N_c=2 ---
        def _solve_sp_point(gv):
            par = wq.waveguide_qed_bath(task.m_sp, g=gv, bandwidth=0.1, v=0.5, d=0.87)
            se = wq.solve_waveguide_qed_ground(
                par,
                n_photon_cutoff=2,
                alpha_cutoff=10,
                n_grid=101,
                x_max=3.8,
                n_eig=24,
                parity_sector="even",
            )
            so = wq.solve_waveguide_qed_ground(
                par,
                n_photon_cutoff=2,
                alpha_cutoff=10,
                n_grid=101,
                x_max=3.8,
                n_eig=24,
                parity_sector="odd",
            )
            return se.ed_energies, so.ed_energies, se.matter_energies

        sp_jit = jax.jit(_solve_sp_point)

        g_sp = np.linspace(0.04, 5.0, task.n_g_sp)
        ev_sp = np.zeros((len(g_sp), 42))
        dec_sp = np.zeros((len(g_sp), 6))
        for i, gv in enumerate(g_sp):
            ee, eo, em = sp_jit(jnp.asarray(gv))
            merged = np.sort(np.concatenate([np.asarray(ee), np.asarray(eo)]))
            e0 = merged[0]
            ev_sp[i] = merged[1:43] - e0
            em_np = np.asarray(em)
            dec_sp[i] = em_np[1:7] - em_np[0]

        # Zoom (a): exact Z_2 BIC around g in [0.95, 1.40]
        g_za = np.linspace(0.95, 1.40, task.n_g_zoom)
        ee_za = np.zeros((len(g_za), 24))
        eo_za = np.zeros((len(g_za), 24))
        for i, gv in enumerate(g_za):
            ee, eo, _ = sp_jit(jnp.asarray(gv))
            ee_np = np.asarray(ee)
            eo_np = np.asarray(eo)
            e0 = min(ee_np[0], eo_np[0])
            ee_za[i] = ee_np - e0
            eo_za[i] = eo_np - e0

        # Zoom (b): quasi-BIC around g in [1.75, 2.20]
        g_zb = np.linspace(1.75, 2.20, task.n_g_zoom)
        ee_zb = np.zeros((len(g_zb), 24))
        eo_zb = np.zeros((len(g_zb), 24))
        for i, gv in enumerate(g_zb):
            ee, eo, _ = sp_jit(jnp.asarray(gv))
            ee_np = np.asarray(ee)
            eo_np = np.asarray(eo)
            e0 = min(ee_np[0], eo_np[0])
            ee_zb[i] = ee_np - e0
            eo_zb[i] = eo_np - e0

        # --- Fig. 5 (fig_rwa_rev): Exact ED vs AD-RWA, Coulomb-RWA, AD-Rabi ---
        def _solve_rwa_point(gv):
            par = wq.waveguide_qed_bath(task.m_sp, g=gv, bandwidth=0.1, v=0.5, d=0.87)
            se = wq.solve_waveguide_qed_ground(
                par,
                n_photon_cutoff=2,
                alpha_cutoff=14,
                n_grid=161,
                x_max=3.2,
                n_eig=2,
                parity_sector="even",
            )
            so = wq.solve_waveguide_qed_ground(
                par,
                n_photon_cutoff=2,
                alpha_cutoff=14,
                n_grid=161,
                x_max=3.2,
                n_eig=2,
                parity_sector="odd",
            )
            tl_bare = wq.solve_waveguide_two_level_models(
                se, n_rabi_photons=2, use_veff_derivative=False
            )
            tl_veff = wq.solve_waveguide_two_level_models(
                se, n_rabi_photons=2, use_veff_derivative=True
            )
            e_ed = so.ed_energies[0] - se.ed_energies[0]
            return (
                e_ed,
                tl_bare["E_jc_ad"],
                tl_veff["E_jc_ad"],
                tl_bare["E_rabi_ad"],
                tl_veff["E_rabi_ad"],
                tl_bare["E_jc_coulomb"],
                se.delta_g,
            )

        rwa_jit = jax.jit(_solve_rwa_point)

        g_rwa_a = np.linspace(0.02, 2.5, task.n_g_rwa_lin)
        rwa_a = np.zeros((len(g_rwa_a), 7))
        for i, gv in enumerate(g_rwa_a):
            rwa_a[i] = [float(x) for x in rwa_jit(jnp.asarray(gv))]

        g_rwa_b = np.linspace(0.05, 13.5, task.n_g_rwa_log)
        rwa_b = np.zeros((len(g_rwa_b), 7))
        for i, gv in enumerate(g_rwa_b):
            rwa_b[i] = [float(x) for x in rwa_jit(jnp.asarray(gv))]

        # --- Fig. 10 (fig_nc): Convergence vs N_c = 0..4 across 6 couplings ---
        nc_couplings = (0.1, 0.5, 1.0, 5.0, 10.0, 50.0)
        nc_vals = list(range(0, task.nc_max + 1))
        n_lvls = 7
        nc_ex = np.zeros((len(nc_couplings), len(nc_vals), n_lvls))
        for j, nc in enumerate(nc_vals):
            @jax.jit
            def _solve_nc(gv, _nc=nc):
                par = wq.waveguide_qed_bath(
                    task.m_nc, g=gv, bandwidth=0.2, v=0.5, d=0.87
                )
                se = wq.solve_waveguide_qed_ground(
                    par,
                    n_photon_cutoff=_nc,
                    alpha_cutoff=8,
                    n_grid=101,
                    x_max=3.8,
                    n_eig=8,
                    parity_sector="even",
                )
                so = wq.solve_waveguide_qed_ground(
                    par,
                    n_photon_cutoff=_nc,
                    alpha_cutoff=8,
                    n_grid=101,
                    x_max=3.8,
                    n_eig=8,
                    parity_sector="odd",
                )
                return se.ed_energies, so.ed_energies

            for i, gv in enumerate(nc_couplings):
                ee, eo = _solve_nc(jnp.asarray(gv))
                merged = np.sort(np.concatenate([np.asarray(ee), np.asarray(eo)]))
                nc_ex[i, j] = merged[1 : 1 + n_lvls] - merged[0]

    wall_s = time.perf_counter() - t0
    peak_mb = _peak_rss_mb()

    run.save_arrays(
        {
            "g_sp": g_sp,
            "ev_sp": ev_sp,
            "dec_sp": dec_sp,
            "g_za": g_za,
            "ee_za": ee_za,
            "eo_za": eo_za,
            "g_zb": g_zb,
            "ee_zb": ee_zb,
            "eo_zb": eo_zb,
            "g_rwa_a": g_rwa_a,
            "rwa_a": rwa_a,
            "g_rwa_b": g_rwa_b,
            "rwa_b": rwa_b,
            "nc_couplings": np.array(nc_couplings),
            "nc_vals": np.array(nc_vals),
            "nc_ex": nc_ex,
        }
    )

    _write_csv(
        BENCH_DIR / "fig_rwa_comparison.csv",
        [
            "g",
            "E_ed",
            "E_jc_ad_bare",
            "E_jc_ad_veff",
            "E_rabi_ad_bare",
            "E_rabi_ad_veff",
            "E_jc_coulomb",
            "Delta_g",
        ],
        [
            {
                "g": f"{g_rwa_b[i]:.5f}",
                "E_ed": f"{rwa_b[i, 0]:.10e}",
                "E_jc_ad_bare": f"{rwa_b[i, 1]:.10e}",
                "E_jc_ad_veff": f"{rwa_b[i, 2]:.10e}",
                "E_rabi_ad_bare": f"{rwa_b[i, 3]:.10e}",
                "E_rabi_ad_veff": f"{rwa_b[i, 4]:.10e}",
                "E_jc_coulomb": f"{rwa_b[i, 5]:.10e}",
                "Delta_g": f"{rwa_b[i, 6]:.10e}",
            }
            for i in range(len(g_rwa_b))
        ],
    )
    _write_csv(
        BENCH_DIR / "fig_nc_convergence.csv",
        ["g", "N_c", "E1", "E2", "E3", "E4", "E5", "E6", "E7"],
        [
            {
                "g": f"{nc_couplings[i]:.2f}",
                "N_c": int(nc_vals[j]),
                "E1": f"{nc_ex[i, j, 0]:.10e}",
                "E2": f"{nc_ex[i, j, 1]:.10e}",
                "E3": f"{nc_ex[i, j, 2]:.10e}",
                "E4": f"{nc_ex[i, j, 3]:.10e}",
                "E5": f"{nc_ex[i, j, 4]:.10e}",
                "E6": f"{nc_ex[i, j, 5]:.10e}",
                "E7": f"{nc_ex[i, j, 6]:.10e}",
            }
            for i in range(len(nc_couplings))
            for j in range(len(nc_vals))
        ],
    )

    rel_nc2_vs_nc4 = np.abs(nc_ex[:, 2, 0] - nc_ex[:, 4, 0]) / np.maximum(
        np.abs(nc_ex[:, 4, 0]), 1e-14
    )
    return {
        "wall_s": round(wall_s, 3),
        "peak_rss_mb": round(peak_mb, 1),
        "hardware": _hardware_label(),
        "sp_E1_at_g1": float(np.interp(1.0, g_sp, ev_sp[:, 0])),
        "sp_E1_at_g5": float(ev_sp[-1, 0]),
        "max_rel_err_nc2_vs_nc4": float(np.max(rel_nc2_vs_nc4)),
    }


# ---------------------------------------------------------------------------
# Suite 3: Real-time quench dynamics (fig_quench a-i)
# ---------------------------------------------------------------------------


def _run_quench(task: QuenchTask, run) -> dict[str, Any]:
    t0 = time.perf_counter()
    with jax.enable_x64():
        times = jnp.linspace(0.0, task.t_max, task.n_times)

        # Protocol A (a, d, g): g=1.2, J=0.1, v=0.5, d_i=0.6 -> d_f=0.87 (L=41)
        pa_i = wq.waveguide_qed_bath(task.m_dsc, g=1.2, bandwidth=0.1, v=0.5, d=0.6)
        pa_f = wq.waveguide_qed_bath(task.m_dsc, g=1.2, bandwidth=0.1, v=0.5, d=0.87)
        qa = wq.evolve_waveguide_quench(
            pa_i,
            pa_f,
            times,
            n_photon_cutoff=task.n_photon_cutoff,
            alpha_cutoff=8,
            n_grid=121,
            x_max=4.2,
            integrator="exact",
        )

        # Protocol B (b, e, h): g=1.3, J=0.2, v=1.0, d_i=0.9 -> d_f=2.7 (L=41)
        pb_i = wq.waveguide_qed_bath(task.m_dsc, g=1.3, bandwidth=0.2, v=1.0, d=0.9)
        pb_f = wq.waveguide_qed_bath(task.m_dsc, g=1.3, bandwidth=0.2, v=1.0, d=2.7)
        qb = wq.evolve_waveguide_quench(
            pb_i,
            pb_f,
            times,
            n_photon_cutoff=task.n_photon_cutoff,
            alpha_cutoff=8,
            n_grid=121,
            x_max=5.5,
            integrator="exact",
        )

        # Protocol C (c, f, i): g=5.0, J=0.1, v=1.0, d_i=2.0 -> d_f=2.5 (L=21)
        pc_i = wq.waveguide_qed_bath(task.m_esc, g=5.0, bandwidth=0.1, v=1.0, d=2.0)
        pc_f = wq.waveguide_qed_bath(task.m_esc, g=5.0, bandwidth=0.1, v=1.0, d=2.5)
        qc = wq.evolve_waveguide_quench(
            pc_i,
            pc_f,
            times,
            n_photon_cutoff=task.n_photon_cutoff,
            alpha_cutoff=10,
            n_grid=121,
            x_max=5.0,
            integrator="exact",
        )

        # Short-time GL4 integrator verification on Protocol A (L=15, t in [0, 10])
        t_gl = jnp.linspace(0.0, 10.0, 41)
        pgl_i = wq.waveguide_qed_bath(8, g=1.2, bandwidth=0.1, v=0.5, d=0.6)
        pgl_f = wq.waveguide_qed_bath(8, g=1.2, bandwidth=0.1, v=0.5, d=0.87)
        q_gl_ex = wq.evolve_waveguide_quench(
            pgl_i, pgl_f, t_gl, n_photon_cutoff=2, alpha_cutoff=8, n_grid=101, integrator="exact"
        )
        q_gl_4 = wq.evolve_waveguide_quench(
            pgl_i,
            pgl_f,
            t_gl,
            n_photon_cutoff=2,
            alpha_cutoff=8,
            n_grid=101,
            integrator="gl4",
            substeps=8,
        )
        gl4_max_err = float(jnp.max(jnp.abs(q_gl_4["n_x_t"] - q_gl_ex["n_x_t"])))
        gl4_e_drift = float(q_gl_4["energy_drift"])
        gl4_n_drift = float(q_gl_4["norm_drift"])

    wall_s = time.perf_counter() - t0
    peak_mb = _peak_rss_mb()

    run.save_arrays(
        {
            "times": np.asarray(times),
            "xa": np.asarray(qa["x_sites"]),
            "na_xt": np.asarray(qa["n_x_t"]),
            "na_0": np.asarray(qa["n_origin_t"]),
            "ea_post": np.asarray(qa["post_energies"]),
            "wa": np.asarray(qa["weights"]),
            "xb": np.asarray(qb["x_sites"]),
            "nb_xt": np.asarray(qb["n_x_t"]),
            "nb_0": np.asarray(qb["n_origin_t"]),
            "eb_post": np.asarray(qb["post_energies"]),
            "wb": np.asarray(qb["weights"]),
            "xc": np.asarray(qc["x_sites"]),
            "nc_xt": np.asarray(qc["n_x_t"]),
            "nc_0": np.asarray(qc["n_origin_t"]),
            "ec_post": np.asarray(qc["post_energies"]),
            "wc": np.asarray(qc["weights"]),
        }
    )

    _write_csv(
        BENCH_DIR / "fig_quench_traces.csv",
        ["t", "n0_proto_a", "n0_proto_b", "n0_proto_c"],
        [
            {
                "t": f"{float(times[i]):.4f}",
                "n0_proto_a": f"{float(qa['n_origin_t'][i]):.8f}",
                "n0_proto_b": f"{float(qb['n_origin_t'][i]):.8f}",
                "n0_proto_c": f"{float(qc['n_origin_t'][i]):.8f}",
            }
            for i in range(len(times))
        ],
    )

    # Extract ESC oscillation period T_osc = 2*pi / (E_BS1 - E_GS)
    wc_np = np.asarray(qc["weights"])
    ec_np = np.asarray(qc["post_energies"])
    top_c = np.argsort(wc_np)[::-1]
    e_bs1_c = float(ec_np[top_c[1]]) if ec_np[top_c[1]] > 1e-4 else float(ec_np[top_c[2]])
    t_osc_c = 2.0 * math.pi / e_bs1_c

    return {
        "wall_s": round(wall_s, 3),
        "peak_rss_mb": round(peak_mb, 1),
        "hardware": _hardware_label(),
        "n0_t0_abc": [
            float(qa["n_origin_t"][0]),
            float(qb["n_origin_t"][0]),
            float(qc["n_origin_t"][0]),
        ],
        "t_osc_esc": round(t_osc_c, 3),
        "gl4_max_err": gl4_max_err,
        "gl4_energy_drift": gl4_e_drift,
        "gl4_norm_drift": gl4_n_drift,
    }


# ---------------------------------------------------------------------------
# Suite 4: Single-photon scattering + N_b=200 continuum variational polaron
# ---------------------------------------------------------------------------


def _run_scattering(task: ScatteringContinuumTask, run) -> dict[str, Any]:
    t0 = time.perf_counter()
    with jax.enable_x64():
        # --- Single-photon scattering spectra at g = 0.05, 0.35, 0.80 (J=0.3) ---
        freqs = jnp.linspace(0.71, 1.29, task.n_freqs)
        g_spec = (0.05, 0.35, 0.80)
        spec_out = {}
        max_unitarity_err = 0.0
        for gv in g_spec:
            par = wq.waveguide_qed_bath(task.m_scat, g=gv, bandwidth=0.3, v=0.5, d=0.87)
            st = wq.solve_waveguide_qed_ground(par, n_photon_cutoff=0, n_grid=121, x_max=3.8)
            sc = wq.waveguide_single_photon_scattering(st, freqs)
            u_err = float(jnp.max(jnp.abs(sc["T"] + sc["R"] - 1.0)))
            max_unitarity_err = max(max_unitarity_err, u_err)
            spec_out[gv] = {
                "T": np.asarray(sc["T"]),
                "R": np.asarray(sc["R"]),
                "T_rwa": np.asarray(sc["T_rwa"]),
                "res_ad": float(sc["resonance_ad"]),
                "res_rwa": float(sc["resonance_rwa"]),
            }

        # --- Linewidth turnover Gamma_AD vs Gamma_WW across g in [0.02, 5.0] ---
        g_gam = np.geomspace(0.02, 5.0, task.n_g_gamma)
        gam_ad = np.zeros(len(g_gam))
        gam_ww = np.zeros(len(g_gam))
        w_res_ad = np.zeros(len(g_gam))
        for i, gv in enumerate(g_gam):
            par = wq.waveguide_qed_bath(task.m_scat, g=gv, bandwidth=0.3, v=0.5, d=0.87)
            st = wq.solve_waveguide_qed_ground(par, n_photon_cutoff=0, n_grid=101, x_max=3.8)
            # Evaluate linewidth at band center wc = 1.0 (in-band proxy) and at Delta_g
            sc_c = wq.waveguide_single_photon_scattering(st, jnp.array([1.0]))
            gam_ad[i] = float(sc_c["Gamma_ad"][0])
            gam_ww[i] = float(sc_c["Gamma_ww"][0])
            w_res_ad[i] = float(st.delta_g)

        # --- N_b = 200 continuum waveguide: canonical vs L-BFGS variational polaron ---
        alphas = (0.15, 0.50, 1.20)
        cont_out = {}
        for alp in alphas:
            p_c = wq.waveguide_qed_bath(
                task.n_modes_cont,
                alpha=alp,
                omega_uv=4.0,
                omega_min=0.04,
                bath_kind="continuum",
                v=0.5,
                d=1.0,
            )
            st_can = wq.solve_waveguide_qed_ground(
                p_c, n_photon_cutoff=0, alpha_cutoff=6, n_grid=101, x_max=3.8, optimize_polaron=False
            )
            st_opt = wq.solve_waveguide_qed_ground(
                p_c, n_photon_cutoff=0, alpha_cutoff=6, n_grid=101, x_max=3.8, optimize_polaron=True
            )
            cont_out[alp] = {
                "omega_k": np.asarray(p_c.omega_k),
                "omega_dressed": np.asarray(st_can.omega_dressed),
                "xi_can": np.asarray(st_can.xi_n),
                "xi_opt": np.asarray(st_opt.xi_n),
                "occ_coul_can": np.asarray(st_can.mode_occupations_coulomb),
                "occ_coul_opt": np.asarray(st_opt.mode_occupations_coulomb),
                "e_can": float(st_can.ed_energies[0]),
                "e_opt": float(st_opt.ed_energies[0]),
                "n_coul_opt": float(st_opt.photon_number_coulomb),
            }

    wall_s = time.perf_counter() - t0
    peak_mb = _peak_rss_mb()

    run.save_arrays(
        {
            "freqs": np.asarray(freqs),
            "T_005": spec_out[0.05]["T"],
            "T_rwa_005": spec_out[0.05]["T_rwa"],
            "T_035": spec_out[0.35]["T"],
            "T_rwa_035": spec_out[0.35]["T_rwa"],
            "T_080": spec_out[0.80]["T"],
            "T_rwa_080": spec_out[0.80]["T_rwa"],
            "g_gam": g_gam,
            "gam_ad": gam_ad,
            "gam_ww": gam_ww,
            "w_res_ad": w_res_ad,
            "cont_wk": cont_out[0.15]["omega_k"],
            "cont_om_015": cont_out[0.15]["omega_dressed"],
            "cont_xi_can_015": cont_out[0.15]["xi_can"],
            "cont_xi_opt_015": cont_out[0.15]["xi_opt"],
            "cont_occ_015": cont_out[0.15]["occ_coul_opt"],
            "cont_om_050": cont_out[0.50]["omega_dressed"],
            "cont_xi_can_050": cont_out[0.50]["xi_can"],
            "cont_xi_opt_050": cont_out[0.50]["xi_opt"],
            "cont_occ_050": cont_out[0.50]["occ_coul_opt"],
            "cont_om_120": cont_out[1.20]["omega_dressed"],
            "cont_xi_can_120": cont_out[1.20]["xi_can"],
            "cont_xi_opt_120": cont_out[1.20]["xi_opt"],
            "cont_occ_120": cont_out[1.20]["occ_coul_opt"],
        }
    )

    _write_csv(
        BENCH_DIR / "scattering_linewidth.csv",
        ["g", "Gamma_ad", "Gamma_ww", "Delta_g"],
        [
            {
                "g": f"{g_gam[i]:.6g}",
                "Gamma_ad": f"{gam_ad[i]:.8e}",
                "Gamma_ww": f"{gam_ww[i]:.8e}",
                "Delta_g": f"{w_res_ad[i]:.8e}",
            }
            for i in range(len(g_gam))
        ],
    )

    return {
        "wall_s": round(wall_s, 3),
        "peak_rss_mb": round(peak_mb, 1),
        "hardware": _hardware_label(),
        "max_unitarity_err": max_unitarity_err,
        "cont_de_var": {
            f"alpha_{a:.2f}": round(cont_out[a]["e_can"] - cont_out[a]["e_opt"], 6)
            for a in alphas
        },
        "cont_n_coul": {
            f"alpha_{a:.2f}": round(cont_out[a]["n_coul_opt"], 4) for a in alphas
        },
    }


# ---------------------------------------------------------------------------
# Suite 5: Publication figures (9 PDFs + 9 220-DPI gallery WebPs)
# ---------------------------------------------------------------------------


def _plot_all(static_run, spec_run, quench_run, scat_run) -> float:
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from matplotlib.colors import LogNorm

    t0 = time.perf_counter()
    st = static_run.load_arrays()
    sp = spec_run.load_arrays()
    qu = quench_run.load_arrays()
    sc = scat_run.load_arrays()

    # 1. repro_2105_fig_xi (matches Fig. 2 / fig_xi.pdf)
    with plotting.style():
        fig, axes = plt.subplots(3, 1, figsize=(5.8, 7.6), sharex=False)
        gm = st["g_modes"]
        om = st["om_all"]
        xi = st["xi_all"]

        # (a) Renormalized photon frequencies Omega_n
        ax = axes[0]
        ax.loglog(gm, om[:, 0], color=plotting.RUST, lw=1.6, label=r"Dominant mode $n = 0$")
        for idx, n in enumerate((1, 3, 5, 7, 9)):
            ax.loglog(
                gm,
                om[:, n],
                color=plotting.BLUE,
                ls="--",
                lw=1.0,
                alpha=0.85,
                label=r"Continuum modes $n \neq 0$" if idx == 0 else None,
            )
        ax.set_ylabel(r"$\Omega_n / \omega_c$")
        ax.set_xlim(1e-2, 1e2)
        ax.set_ylim(0.7, 220.0)
        ax.set_title(r"(a) Renormalized frequencies $\Omega_n$ ($J = 0.2$)")
        ax.legend(loc="upper left")
        ax.annotate(
            r"$\Omega_0 \simeq \sqrt{\omega_c^2 + 2g^2}$",
            xy=(15.0, np.sqrt(1.0 + 2.0 * 225.0)),
            xytext=(1.8, 35.0),
            fontsize=8,
            color=plotting.RUST,
            arrowprops={"arrowstyle": "->", "color": plotting.RUST, "lw": 0.8},
        )

        # (b) Displacement parameters xi_n
        ax = axes[1]
        ax.loglog(gm, xi[:, 0], color=plotting.RUST, lw=1.6, label=r"Dominant $\xi_0$")
        for idx, n in enumerate((1, 3, 5, 7, 9)):
            ax.loglog(
                gm,
                np.maximum(xi[:, n], 1e-6),
                color=plotting.BLUE,
                ls="--",
                lw=1.0,
                alpha=0.85,
                label=r"Continuum $\xi_{n \neq 0}$" if idx == 0 else None,
            )
        ax.set_ylabel(r"$\xi_n / x_{\omega_c}$")
        ax.set_xlim(1e-2, 1e2)
        ax.set_ylim(1e-4, 0.9)
        ax.set_title(r"(b) Displacement parameters $\xi_n$")
        ax.legend(loc="lower left")
        ax.text(0.05, 0.08, r"$\propto g$", color=plotting.RUST, fontsize=8)
        ax.text(14.0, 0.21, r"$\propto g^{-1/2}$", color=plotting.RUST, fontsize=8)
        ax.text(10.0, 0.00055, r"$\propto g^{-1}$", color=plotting.BLUE, fontsize=8)

        # (c) Total photon numbers (2 lowest eigenstates, AD vs Coulomb)
        ax = axes[2]
        gp = st["g_ph"]
        ax.loglog(
            gp,
            np.maximum(st["n_coul_gs"], 1e-8),
            color=plotting.BLUE,
            ls="--",
            lw=1.5,
            label=r"Coulomb $\langle \hat{N}\rangle_{\mathrm{C}}$ (GS)",
        )
        ax.loglog(
            gp,
            np.maximum(st["n_coul_ex"], 1e-8),
            color=plotting.TEAL,
            ls="-.",
            lw=1.3,
            label=r"Coulomb $\langle \hat{N}\rangle_{\mathrm{C}}$ (1st ex.)",
        )
        ax.loglog(
            gp,
            np.maximum(st["n_ad_gs"], 1e-8),
            color=plotting.RUST,
            lw=1.6,
            label=r"AD frame $\langle \hat{N}\rangle_{U}$ (GS)",
        )
        ax.loglog(
            gp,
            np.maximum(st["n_ad_ex"], 1e-8),
            color=plotting.GOLD,
            lw=1.4,
            label=r"AD frame $\langle \hat{N}\rangle_{U}$ (1st ex.)",
        )
        ax.set_xlabel(r"$g / \omega_c$")
        ax.set_ylabel(r"Total photon number")
        ax.set_xlim(1e-2, 50.0)
        ax.set_ylim(2e-7, 40.0)
        ax.set_title(r"(c) Total photons in two lowest eigenstates ($v = 0.5, d = 1.2$)")
        ax.legend(loc="lower left", ncol=2, fontsize=7.5)
        ax.text(14.0, 4.5e-5, r"$\propto g^{-3}$", color=plotting.RUST, fontsize=8)

        _save_fig_and_webp(fig, "repro_2105_fig_xi")
        plt.close(fig)

    # 2. repro_2105_fig_sp (matches Fig. 3 / fig_sp.pdf)
    with plotting.style():
        fig = plt.figure(figsize=(9.2, 4.6))
        gs = GridSpec(2, 2, width_ratios=[1.55, 1.0], figure=fig)
        ax_m = fig.add_subplot(gs[:, 0])
        ax_a = fig.add_subplot(gs[0, 1])
        ax_b = fig.add_subplot(gs[1, 1])

        g_sp = sp["g_sp"]
        ev_sp = sp["ev_sp"]
        dec_sp = sp["dec_sp"]

        ax_m.axhspan(0.9, 1.1, color=plotting.BLUE, alpha=0.07, lw=0)
        for k in range(ev_sp.shape[1]):
            ax_m.plot(
                g_sp,
                ev_sp[:, k],
                color=plotting.BLUE,
                lw=0.75,
                alpha=0.88,
                label="AD-frame ED ($N_c = 2$)" if k == 0 else None,
            )
        for k in range(3):
            ax_m.plot(
                g_sp,
                dec_sp[:, k],
                color=plotting.RUST,
                ls="--",
                lw=1.2,
                label="Decoupled excitations" if k == 0 else None,
            )
        # Highlight boxes for zooms (a) and (b)
        from matplotlib.patches import Rectangle

        ax_m.add_patch(
            Rectangle((0.95, 0.90), 0.45, 0.20, fill=False, ec=plotting.INK, lw=0.8, ls=":")
        )
        ax_m.text(
            1.17,
            1.14,
            "(a)",
            fontsize=8,
            ha="center",
            color=plotting.INK,
            bbox={"fc": "white", "ec": "none", "pad": 1.0, "alpha": 0.85},
        )
        ax_m.add_patch(
            Rectangle((1.75, 0.90), 0.45, 0.20, fill=False, ec=plotting.INK, lw=0.8, ls=":")
        )
        ax_m.text(
            1.97,
            1.14,
            "(b)",
            fontsize=8,
            ha="center",
            color=plotting.INK,
            bbox={"fc": "white", "ec": "none", "pad": 1.0, "alpha": 0.85},
        )

        ax_m.set_xlim(0.0, 5.0)
        ax_m.set_ylim(0.0, 2.05)
        ax_m.set_xlabel(r"$g / \omega_c$")
        ax_m.set_ylabel(r"$(E - E_{\mathrm{GS}}) / \omega_c$")
        ax_m.set_title(r"Excitation spectrum ($L = 19, J = 0.1, v = 0.5, d = 0.87$)")
        ax_m.legend(loc="upper right", fontsize=7.8)

        # Closeup (a): exact Z_2 BIC (even vs odd parity)
        g_za = sp["g_za"]
        ee_za = sp["ee_za"]
        eo_za = sp["eo_za"]
        ax_a.axhspan(0.9, 1.1, color=plotting.BLUE, alpha=0.06, lw=0)
        for k in range(ee_za.shape[1]):
            ax_a.plot(
                g_za,
                ee_za[:, k],
                color=plotting.RUST,
                lw=1.05,
                label="Even parity (BIC)" if k == 0 else None,
            )
        for k in range(eo_za.shape[1]):
            ax_a.plot(
                g_za,
                eo_za[:, k],
                color=plotting.BLUE,
                lw=0.85,
                alpha=0.85,
                label="Odd parity (continuum)" if k == 0 else None,
            )
        ax_a.set_xlim(0.95, 1.40)
        ax_a.set_ylim(0.90, 1.10)
        ax_a.set_ylabel(r"$(E - E_{\mathrm{GS}}) / \omega_c$")
        ax_a.set_title(r"(a) Exact $\mathbb{Z}_2$-BIC (no anticrossings)")
        ax_a.legend(loc="lower left", fontsize=7.2)

        # Closeup (b): quasi-BIC (tiny anticrossings within same parity)
        g_zb = sp["g_zb"]
        ee_zb = sp["ee_zb"]
        eo_zb = sp["eo_zb"]
        ax_b.axhspan(0.9, 1.1, color=plotting.BLUE, alpha=0.06, lw=0)
        for k in range(eo_zb.shape[1]):
            ax_b.plot(g_zb, eo_zb[:, k], color=plotting.BLUE, lw=0.95, alpha=0.9)
        for k in range(ee_zb.shape[1]):
            ax_b.plot(g_zb, ee_zb[:, k], color=plotting.RUST, lw=0.75, alpha=0.55)
        ax_b.set_xlim(1.75, 2.20)
        ax_b.set_ylim(0.90, 1.10)
        ax_b.set_xlabel(r"$g / \omega_c$")
        ax_b.set_ylabel(r"$(E - E_{\mathrm{GS}}) / \omega_c$")
        ax_b.set_title(r"(b) Quasi-BIC (tiny anticrossings)")

        _save_fig_and_webp(fig, "repro_2105_fig_sp")
        plt.close(fig)

    # 3. repro_2105_fig_veff (matches Fig. 4 / fig_veff.pdf)
    with plotting.style():
        fig, axes = plt.subplots(2, 1, figsize=(6.0, 6.2), sharex=True)
        gv = st["g_veff"]
        q_p = st["q_prof"]

        configs_v = [
            (
                axes[0],
                st["veff_d10"],
                r"(a) Partial barrier suppression ($J = 0.1, v = 0.5, d = 1.0$)",
                [st["prof_d10_005"], st["prof_d10_100"], st["prof_d10_2000"]],
                (-1.55, 1.55),
                (0.0, 0.85),
                [
                    ([0.04, 0.09, 0.20, 0.30], r"$g = 0.05$"),
                    ([0.39, 0.52, 0.22, 0.31], r"$g = 1.0$"),
                    ([0.77, 0.09, 0.20, 0.30], r"$g = 20$"),
                ],
            ),
            (
                axes[1],
                st["veff_d06"],
                r"(b) Complete barrier collapse & restoration ($J = 0.1, v = 0.5, d = 0.6$)",
                [st["prof_d06_005"], st["prof_d06_100"], st["prof_d06_2000"]],
                (-1.05, 1.05),
                (0.0, 0.95),
                [
                    ([0.04, 0.09, 0.20, 0.30], r"$g = 0.05$"),
                    ([0.39, 0.48, 0.22, 0.31], r"$g = 1.0$"),
                    ([0.77, 0.09, 0.20, 0.30], r"$g = 20$"),
                ],
            ),
        ]
        for ax, yv, title, profs, qlim, vlim, inset_specs in configs_v:
            ax.semilogx(gv, yv, color=plotting.BLUE, lw=1.7)
            ax.axhline(0.5, color=plotting.GRAY, ls=":", lw=0.8)
            ax.set_xlim(1e-2, 1e2)
            ax.set_ylim(-0.03, 0.57)
            ax.set_ylabel(r"$v_{\mathrm{eff}} / \omega_c$")
            ax.set_title(title)

            for (rect, lbl), prof, g_pt in zip(inset_specs, profs, (0.05, 1.0, 20.0)):
                y_pt = float(np.interp(g_pt, gv, yv))
                ax.plot([g_pt], [y_pt], "o", color=plotting.RUST, ms=4.2, zorder=5)
                iax = ax.inset_axes(rect)
                iax.set_facecolor("white")
                p_shift = prof - np.min(prof)
                iax.plot(q_p, p_shift, color=plotting.RUST, lw=1.2)
                iax.set_xlim(*qlim)
                iax.set_ylim(*vlim)
                iax.set_xticks([])
                iax.set_yticks([])
                iax.set_title(lbl, fontsize=7.2, pad=2, loc="center")
                for spn in ("top", "right"):
                    iax.spines[spn].set_visible(False)

        axes[1].set_xlabel(r"$g / \omega_c$")
        _save_fig_and_webp(fig, "repro_2105_fig_veff")
        plt.close(fig)

    # 4. repro_2105_fig_rwa_rev (matches Fig. 5 / fig_rwa_rev.pdf)
    with plotting.style():
        fig, axes = plt.subplots(2, 1, figsize=(5.8, 6.0))
        ga = sp["g_rwa_a"]
        ra = sp["rwa_a"]
        gb = sp["g_rwa_b"]
        rb = sp["rwa_b"]

        # (a) AD-RWA vs Coulomb-RWA vs ED
        ax = axes[0]
        ax.plot(ga, ra[:, 0], color=plotting.BLUE, lw=1.7, label="AD-frame ED")
        ax.plot(
            ga[::2],
            ra[::2, 1],
            "o",
            color=plotting.TEAL,
            ms=4.0,
            mfc="none",
            mew=1.1,
            label="AD-frame RWA (Eq. 33)",
        )
        ax.plot(
            ga,
            ra[:, 5],
            color=plotting.RUST,
            ls="--",
            lw=1.4,
            label="Coulomb-gauge RWA (Eq. 36)",
        )
        ax.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.7)
        ax.set_xlim(0.0, 2.5)
        ax.set_ylim(-0.08, 1.05)
        ax.set_xlabel(r"$g / \omega_c$")
        ax.set_ylabel(r"$E_{\mathrm{ex}} / \omega_c$")
        ax.set_title(r"(a) Two-level RWA comparison ($J = 0.1, v = 0.5, d = 0.87$)")
        ax.legend(loc="upper right", fontsize=7.8)

        # (b) AD-Rabi vs ED over 9 decades
        ax = axes[1]
        ax.semilogy(gb, np.maximum(rb[:, 0], 1e-12), color=plotting.BLUE, lw=1.7, label="AD-frame ED")
        ax.semilogy(
            gb[::2],
            np.maximum(rb[::2, 3], 1e-12),
            "o",
            color=plotting.TEAL,
            ms=4.0,
            mfc="none",
            mew=1.1,
            label="AD-frame Quantum Rabi (Eq. 39)",
        )
        mask_rwa = rb[:, 1] > 1e-10
        ax.semilogy(
            gb[mask_rwa],
            rb[mask_rwa, 1],
            color=plotting.RUST,
            ls=":",
            lw=1.3,
            label="AD-RWA literal Eq. (34)",
        )
        ax.set_xlim(0.0, 13.5)
        ax.set_ylim(1e-9, 2.0)
        ax.set_xlabel(r"$g / \omega_c$")
        ax.set_ylabel(r"$E_{\mathrm{ex}} / \omega_c$")
        ax.set_title(r"(b) Exponential degeneracy across DSC–ESC regimes")
        ax.legend(loc="upper right", fontsize=7.8)

        _save_fig_and_webp(fig, "repro_2105_fig_rwa_rev")
        plt.close(fig)

    # 5. repro_2105_fig_quench (matches Fig. 6 a-i / fig_quench.pdf)
    with plotting.style():
        fig, axes = plt.subplots(3, 3, figsize=(10.6, 8.2))
        times = qu["times"]
        cols = [
            (
                qu["xa"],
                qu["na_xt"],
                qu["na_0"],
                qu["ea_post"],
                qu["wa"],
                0.1,
                r"(a) $g=1.2, J=0.1$ ($d: 0.6\!\to\!0.87$)",
                r"(d) $n_{x=0}(t)$ (DSC, BIC)",
                r"(g) Post-quench weights $|c_i|$",
                (0.0, 1.5),
            ),
            (
                qu["xb"],
                qu["nb_xt"],
                qu["nb_0"],
                qu["eb_post"],
                qu["wb"],
                0.2,
                r"(b) $g=1.3, J=0.2$ ($d: 0.9\!\to\!2.7$)",
                r"(e) $n_{x=0}(t)$ (DSC, quasi-BIC)",
                r"(h) Post-quench weights $|c_i|$",
                (0.0, 1.5),
            ),
            (
                qu["xc"],
                qu["nc_xt"],
                qu["nc_0"],
                qu["ec_post"],
                qu["wc"],
                0.1,
                r"(c) $g=5.0, J=0.1$ ($d: 2.0\!\to\!2.5$)",
                r"(f) $n_{x=0}(t)$ (ESC confinement)",
                r"(i) Post-quench weights $|c_i|$",
                (0.0, 1.3),
            ),
        ]

        for col_i, (xs_c, n_xt, n_0, e_post, w_c, J_c, t1, t2, t3, elim) in enumerate(cols):
            # Row 0: Spatiotemporal map n_x(t)
            ax0 = axes[0, col_i]
            vmin = 1e-4 if col_i < 2 else 1e-5
            vmax = float(np.max(n_xt))
            pcm = ax0.pcolormesh(
                xs_c,
                times,
                np.maximum(n_xt, vmin),
                norm=LogNorm(vmin=vmin, vmax=vmax),
                cmap="inferno",
                shading="auto",
                rasterized=True,
                edgecolors="none",
            )
            cbar = fig.colorbar(pcm, ax=ax0, pad=0.02, aspect=22)
            cbar.ax.tick_params(labelsize=7)
            if col_i == 2:
                cbar.set_label(r"$n_x(t)$", fontsize=8)
            if col_i < 2:
                t_lc = np.linspace(0.0, min(float(times[-1]), float(xs_c[-1]) / J_c), 80)
                ax0.plot(J_c * t_lc, t_lc, color="white", ls="--", lw=0.75, alpha=0.65)
                ax0.plot(-J_c * t_lc, t_lc, color="white", ls="--", lw=0.75, alpha=0.65)
            ax0.set_title(t1, fontsize=8.8)
            ax0.set_xlabel(r"Site $x$")
            if col_i == 0:
                ax0.set_ylabel(r"Time $\omega_c t$")
            ax0.set_ylim(0.0, float(times[-1]))

            # Row 1: Emitter-site photon trace n_{x=0}(t)
            ax1 = axes[1, col_i]
            ax1.plot(times, n_0, color=plotting.BLUE, lw=1.1)
            ax1.set_title(t2, fontsize=8.8)
            ax1.set_xlabel(r"Time $\omega_c t$")
            if col_i == 0:
                ax1.set_ylabel(r"$n_{x=0}(t)$")
            ax1.set_xlim(0.0, float(times[-1]))

            # Row 2: Post-quench weights |c_i|
            ax2 = axes[2, col_i]
            ax2.axvspan(1.0 - J_c, 1.0 + J_c, color=plotting.BLUE, alpha=0.10, lw=0)
            mask = (e_post >= elim[0]) & (e_post <= elim[1]) & (w_c > 1e-4)
            ax2.vlines(e_post[mask], 0.0, w_c[mask], color=plotting.RUST, lw=1.25)
            ax2.plot(e_post[mask], w_c[mask], "o", color=plotting.RUST, ms=3.0)
            ax2.set_xlim(-0.04, elim[1])
            ax2.set_ylim(0.0, 1.05)
            ax2.set_title(t3, fontsize=8.8)
            ax2.set_xlabel(r"$(E_i - E_{\mathrm{GS}}) / \omega_c$")
            if col_i == 0:
                ax2.set_ylabel(r"Weight $|c_i|$")

        _save_fig_and_webp(fig, "repro_2105_fig_quench")
        plt.close(fig)

    # 6. repro_2105_fig_G12 (matches Fig. 7 / fig_G12.pdf)
    with plotting.style():
        fig, axes = plt.subplots(2, 1, figsize=(5.6, 5.6), sharex=True)
        rs = st["rs"]
        styles_g = [
            (0.5, st["mu21_05"], st["meff_05"], plotting.BLUE, "-"),
            (2.0, st["mu21_20"], st["meff_20"], plotting.TEAL, "--"),
            (5.0, st["mu21_50"], st["meff_50"], plotting.RUST, "-."),
        ]
        for gv, mu_v, me_v, col, ls in styles_g:
            lbl = rf"$g / \omega_c = {gv:g}$"
            axes[0].plot(rs, mu_v, color=col, ls=ls, lw=1.6, label=lbl)
            axes[1].semilogy(rs, me_v, color=col, ls=ls, lw=1.6, label=lbl)

        axes[0].axhline(0.0, color=plotting.GRAY, ls=":", lw=0.7)
        axes[0].set_ylabel(r"$\mu_{21} / m^{-1}$")
        axes[0].set_title(r"(a) Waveguide-mediated coupling $\mu_{21}$ ($J = 0.2$)")
        axes[0].legend(loc="lower right")
        axes[0].set_xlim(0.0, 5.0)

        axes[1].set_xlabel(r"Emitter separation $|x_1 - x_2|$")
        axes[1].set_ylabel(r"$m_{\mathrm{eff}} / m$")
        axes[1].set_title(r"(b) Position-dependent effective mass $m_{\mathrm{eff}}$")
        axes[1].set_ylim(1.0, 80.0)

        _save_fig_and_webp(fig, "repro_2105_fig_G12")
        plt.close(fig)

    # 7. repro_2105_fig_frg (matches Fig. 9 / fig_frg.pdf)
    with plotting.style():
        fig, ax = plt.subplots(figsize=(6.2, 4.4))
        etas = st["etas"]
        inv_vc = st["inv_vc"]
        ec_inf = st["ec_eff_inf"]

        ax.plot(etas, inv_vc, color=plotting.BLUE, lw=1.8, label="AD Dyson–SCHA boundary")
        ax.fill_between(etas, 0.0, inv_vc, color=plotting.BLUE, alpha=0.10)
        ax.fill_between(etas, inv_vc, 225.0, color=plotting.RUST, alpha=0.06)
        ax.axvline(1.0, color=plotting.GRAY, ls=":", lw=0.9)

        ax.text(0.56, 20.0, "Localized", fontsize=9.5, color=plotting.BLUE, fontweight="bold")
        ax.text(1.12, 168.0, "Delocalized", fontsize=9.5, color=plotting.RUST, fontweight="bold")
        ax.annotate(
            "",
            xy=(1.42, 82.0),
            xytext=(0.12, 82.0),
            arrowprops={"arrowstyle": "->", "color": plotting.RUST, "lw": 1.3, "ls": "--"},
        )
        ax.text(0.68, 89.0, "Reentrant delocalization", fontsize=8, ha="center", color=plotting.RUST)
        ax.annotate(
            r"Cusp $\eta = 1$, $1/v_c = 173.2$",
            xy=(1.0, float(np.max(inv_vc))),
            xytext=(1.08, 192.0),
            fontsize=7.6,
            color=plotting.INK,
            arrowprops={"arrowstyle": "->", "color": plotting.INK, "lw": 0.75},
        )

        ax.set_xlim(0.0, 1.50)
        ax.set_ylim(0.0, 215.0)
        ax.set_xlabel(r"Normalized coupling $\eta = \alpha E_C / (\pi W)$")
        ax.set_ylabel(r"Inverse barrier $1 / v_c$")
        ax.set_title(r"Circuit-QED reentrant phase diagram ($E_C = 1, W = 30, \varphi_0 = 1$)")

        # Clean upper-left inset (leaves cusp at eta=1 100% unobstructed!)
        iax = ax.inset_axes([0.07, 0.56, 0.37, 0.34])
        iax.set_facecolor("white")
        iax.plot(etas, ec_inf, color=plotting.INK, lw=1.4, label=r"$M \to \infty$")
        iax.plot(etas, st["ec_eff_m"], color=plotting.TEAL, ls="--", lw=1.1, label=r"$M = 200$")
        iax.axvline(1.0, color=plotting.GRAY, ls=":", lw=0.7)
        iax.set_xlim(0.0, 1.5)
        iax.set_ylim(-0.04, 0.60)
        iax.set_xlabel(r"$\eta$", fontsize=7.5, labelpad=1)
        iax.set_ylabel(r"$E_C^{\mathrm{eff}} / E_C$", fontsize=7.5, labelpad=1)
        iax.tick_params(labelsize=6.8)
        iax.legend(loc="upper left", fontsize=6.5)

        _save_fig_and_webp(fig, "repro_2105_fig_frg")
        plt.close(fig)

    # 8. repro_2105_fig_nc (matches Fig. 10 / fig_nc.pdf)
    with plotting.style():
        fig, axes = plt.subplots(2, 3, figsize=(9.6, 5.6), sharex=True)
        st_nc_c = sp["nc_couplings"]
        nc_v = sp["nc_vals"]
        nc_ex = sp["nc_ex"]
        colors_lvl = [
            plotting.BLUE,
            plotting.RUST,
            plotting.TEAL,
            plotting.GOLD,
            plotting.PLUM,
            plotting.INK,
            plotting.GRAY,
        ]
        # Match published fig_nc.pdf y-axis windows so converged excitations read clearly
        ylims_nc = [
            (0.74, 1.15),
            (0.58, 1.15),
            (0.32, 1.18),
            (-0.03, 0.88),
            (-0.02, 0.42),
            (-0.004, 0.105),
        ]
        for idx, ax in enumerate(axes.flat):
            gv = float(st_nc_c[idx])
            for lv in range(nc_ex.shape[2]):
                ax.plot(
                    nc_v,
                    nc_ex[idx, :, lv],
                    "o--",
                    color=colors_lvl[lv % len(colors_lvl)],
                    lw=1.05,
                    ms=3.4,
                    mfc="white",
                    mew=1.0,
                    label=rf"$E_{lv + 1}$" if idx == 3 else None,
                )
            ax.set_ylim(*ylims_nc[idx])
            ax.set_title(rf"$g / \omega_c = {gv:g}$", fontsize=9.2)
            ax.set_xticks(nc_v)
            if idx >= 3:
                ax.set_xlabel(r"Photon cutoff $N_c$")
            if idx % 3 == 0:
                ax.set_ylabel(r"$(E_k - E_{\mathrm{GS}}) / \omega_c$")
        handles_nc, labels_nc = axes[1, 0].get_legend_handles_labels()
        fig.suptitle(
            r"AD-frame excitation convergence vs. $N_c$ ($J = 0.2, v = 0.5, d = 0.87, L = 13$)",
            fontsize=10.5,
        )
        fig.legend(
            handles_nc,
            labels_nc,
            loc="lower center",
            ncol=7,
            fontsize=7.6,
            bbox_to_anchor=(0.5, -0.045),
        )
        _save_fig_and_webp(fig, "repro_2105_fig_nc")
        plt.close(fig)

    # 9. repro_2105_scattering_continuum (clean 2x2 grid with ZERO overlapping insets!)
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.8))

        # (a) Single-photon transmission T(omega) AD vs RWA
        ax = axes[0, 0]
        fr = sc["freqs"]
        ax.plot(fr, sc["T_005"], color=plotting.BLUE, lw=1.4, label=r"AD $g = 0.05$")
        ax.plot(fr, sc["T_rwa_005"], color=plotting.BLUE, ls=":", lw=1.1, alpha=0.85, label=r"RWA $g = 0.05$")
        ax.plot(fr, sc["T_035"], color=plotting.TEAL, lw=1.5, label=r"AD $g = 0.35$")
        ax.plot(fr, sc["T_rwa_035"], color=plotting.TEAL, ls="--", lw=1.05, alpha=0.75, label=r"RWA $g = 0.35$")
        ax.plot(fr, sc["T_080"], color=plotting.RUST, lw=1.5, label=r"AD $g = 0.80$")
        ax.set_xlim(0.71, 1.29)
        ax.set_ylim(-0.04, 1.08)
        ax.set_xlabel(r"Probe frequency $\omega / \omega_c$")
        ax.set_ylabel(r"Transmission $T(\omega) = |t(\omega)|^2$")
        ax.set_title(r"(a) Single-photon scattering ($J = 0.3$, $|t|^2 + |r|^2 = 1$)")
        ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.67), fontsize=7.3)

        # (b) On-resonance linewidth turnover Gamma_AD vs Wigner-Weisskopf Gamma_WW
        ax = axes[0, 1]
        ax.loglog(sc["g_gam"], sc["gam_ad"], color=plotting.RUST, lw=1.6, label=r"Nonperturbative $\Gamma_{\mathrm{AD}}$")
        ax.loglog(sc["g_gam"], sc["gam_ww"], color=plotting.GRAY, ls="--", lw=1.2, label=r"Wigner–Weisskopf $\Gamma_{\mathrm{WW}} \propto g^2$")
        ax.set_xlim(0.02, 5.0)
        ax.set_ylim(1e-4, 30.0)
        ax.set_xlabel(r"$g / \omega_c$")
        ax.set_ylabel(r"Decay rate $\Gamma(\omega_c) / \omega_c$")
        ax.set_title(r"(b) Nonperturbative linewidth turnover & suppression")
        ax.legend(loc="upper left", fontsize=7.6)
        ax.text(0.05, 0.003, r"$\propto g^2$", color=plotting.GRAY, fontsize=8)
        ax.text(0.45, 0.00055, r"Quasi-BIC suppression", color=plotting.RUST, fontsize=7.8)

        # (c) N_b = 200 continuum waveguide polaron dressing xi_n (canonical vs L-BFGS)
        ax = axes[1, 0]
        ax.semilogy(
            sc["cont_om_015"][1:],
            np.maximum(sc["cont_xi_can_015"][1:], 1e-6),
            color=plotting.BLUE,
            ls="--",
            lw=1.1,
            alpha=0.75,
            label=r"$\alpha = 0.15$ canonical",
        )
        ax.semilogy(
            sc["cont_om_015"][1:],
            np.maximum(sc["cont_xi_opt_015"][1:], 1e-6),
            color=plotting.BLUE,
            lw=1.5,
            label=r"$\alpha = 0.15$ L-BFGS",
        )
        ax.semilogy(
            sc["cont_om_050"][1:],
            np.maximum(sc["cont_xi_can_050"][1:], 1e-6),
            color=plotting.TEAL,
            ls="--",
            lw=1.1,
            alpha=0.75,
            label=r"$\alpha = 0.50$ canonical",
        )
        ax.semilogy(
            sc["cont_om_050"][1:],
            np.maximum(sc["cont_xi_opt_050"][1:], 1e-6),
            color=plotting.TEAL,
            lw=1.5,
            label=r"$\alpha = 0.50$ L-BFGS",
        )
        ax.semilogy(
            sc["cont_om_120"][1:],
            np.maximum(sc["cont_xi_opt_120"][1:], 1e-6),
            color=plotting.RUST,
            lw=1.5,
            label=r"$\alpha = 1.20$ L-BFGS",
        )
        ax.set_xlim(0.0, 4.0)
        ax.set_ylim(5e-4, 0.45)
        ax.set_xlabel(r"Mode frequency $\Omega_n / \omega_c$")
        ax.set_ylabel(r"Mode dressing $\xi_n / x_{\omega_c}$")
        ax.set_title(r"(c) $N_b = 200$ continuum IR regularization ($\Omega_{\mathrm{UV}} = 4$)")
        ax.legend(loc="lower center", ncol=2, fontsize=7.0)

        # (d) N_b = 200 ground-state virtual photon cloud <a_k^dag a_k>_C
        ax = axes[1, 1]
        wk = sc["cont_wk"]
        ax.semilogy(wk, np.maximum(sc["cont_occ_015"], 1e-6), color=plotting.BLUE, lw=1.5, label=r"$\alpha = 0.15$")
        ax.semilogy(wk, np.maximum(sc["cont_occ_050"], 1e-6), color=plotting.TEAL, lw=1.5, label=r"$\alpha = 0.50$")
        ax.semilogy(wk, np.maximum(sc["cont_occ_120"], 1e-6), color=plotting.RUST, lw=1.5, label=r"$\alpha = 1.20$")
        ax.set_xlim(0.0, 4.0)
        ax.set_ylim(2e-5, 1.5e-2)
        ax.set_xlabel(r"Bare mode frequency $\omega_k / \omega_c$")
        ax.set_ylabel(r"Virtual photon density $\langle a_k^\dagger a_k\rangle_{\mathrm{C}}$")
        ax.set_title(r"(d) $N_b = 200$ continuum virtual photon cloud")
        ax.legend(loc="upper right", fontsize=7.8)

        _save_fig_and_webp(fig, "repro_2105_scattering_continuum")
        plt.close(fig)

    return time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Typed CLI driver (gaussianx.experiment.run_cli)
# ---------------------------------------------------------------------------


def main(cfg: WaveguideConfig) -> None:
    """Execute requested reproduction suite(s) with content-addressed caching."""
    t_static = StaticParametersTask()
    t_spec = SpectrumTask()
    t_quench = QuenchTask()
    t_scat = ScatteringContinuumTask()

    suite = cfg.suite
    run_static = run_spec = run_quench = run_scat = None

    if suite in ("static", "all", "plot"):
        run_static = cache_or_run(
            t_static,
            lambda r: _run_static(t_static, r),
            root=RUNS_ROOT,
            slug=t_static.slug,
            force=cfg.force and suite in ("static", "all"),
        )
        print(f"[static]     metrics = {run_static.metrics}", flush=True)

    if suite in ("spectrum", "all", "plot"):
        run_spec = cache_or_run(
            t_spec,
            lambda r: _run_spectrum(t_spec, r),
            root=RUNS_ROOT,
            slug=t_spec.slug,
            force=cfg.force and suite in ("spectrum", "all"),
        )
        print(f"[spectrum]   metrics = {run_spec.metrics}", flush=True)

    if suite in ("quench", "all", "plot"):
        run_quench = cache_or_run(
            t_quench,
            lambda r: _run_quench(t_quench, r),
            root=RUNS_ROOT,
            slug=t_quench.slug,
            force=cfg.force and suite in ("quench", "all"),
        )
        print(f"[quench]     metrics = {run_quench.metrics}", flush=True)

    if suite in ("scattering", "all", "plot"):
        run_scat = cache_or_run(
            t_scat,
            lambda r: _run_scattering(t_scat, r),
            root=RUNS_ROOT,
            slug=t_scat.slug,
            force=cfg.force and suite in ("scattering", "all"),
        )
        print(f"[scattering] metrics = {run_scat.metrics}", flush=True)

    if suite in ("plot", "all"):
        plot_s = _plot_all(run_static, run_spec, run_quench, run_scat)
        print(f"[plot]       rendered 9 PDFs + 9 220-DPI WebPs in {plot_s:.2f}s", flush=True)

        # Write consolidated computational-resources CSV
        rows = []
        for name, r_obj, desc in (
            ("static", run_static, "Figs. 2, 4, 7, 9 (M_e=10-15, N_c=2; M=200 circuit QED)"),
            ("spectrum", run_spec, "Figs. 3, 5, 10 (L=19 N_c=2; L=13 N_c=0..4)"),
            ("quench", run_quench, "Fig. 6(a-i) (L=41 & L=21, N_c=2, T=300 + GL4 check)"),
            ("scattering", run_scat, "AD vs RWA scattering (M_e=15) & N_b=200 continuum L-BFGS"),
        ):
            m = r_obj.metrics
            rows.append(
                {
                    "suite": name,
                    "scope": desc,
                    "hardware": m["hardware"],
                    "wall_s": f"{m['wall_s']:.3f}",
                    "peak_rss_mb": f"{m['peak_rss_mb']:.1f}",
                }
            )
        rows.append(
            {
                "suite": "plot",
                "scope": "9 publication PDFs + 9 220-DPI gallery WebPs",
                "hardware": _hardware_label(),
                "wall_s": f"{plot_s:.3f}",
                "peak_rss_mb": f"{_peak_rss_mb():.1f}",
            }
        )
        _write_csv(
            BENCH_DIR / "compute_summary.csv",
            ["suite", "scope", "hardware", "wall_s", "peak_rss_mb"],
            rows,
        )


if __name__ == "__main__":
    run_cli(WaveguideConfig, main)
