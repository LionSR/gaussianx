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
- `cutoff`: One quench protocol at a chosen photon cutoff $N_c$ with the
  matrix-free Krylov propagator, for the convergence of `Fig. 6(a–f)` in $N_c$.
  Not part of `all`; `plot` uses whichever of these runs are saved.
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

from itertools import pairwise
import json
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
from gaussianx.experiment import (
    Choice,
    Config,
    Resources,
    cache_or_run,
    read_rows,
    run_cli,
    runs,
    write_rows,
)
from gaussianx.models import waveguide_qed as wq


# ---------------------------------------------------------------------------
# Generic hardware & memory telemetry (no hostnames or local user paths)
# ---------------------------------------------------------------------------


def _hardware_label() -> str:
    mach = platform.machine().lower()
    sys_name = platform.system().lower()
    if sys_name == "darwin" and ("arm" in mach or "aarch" in mach):
        return "Apple Silicon CPU (float64)"
    if jax.default_backend() == "gpu":
        return "GPU (float64)"
    return f"CPU ({mach}, float64)"


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system().lower() == "darwin":
        return float(rss) / (1024.0 * 1024.0)
    return float(rss) / 1024.0


def _sweep(fn, xs):
    """Evaluate `fn` over `xs` in one compiled map, 16 points at a time, as NumPy arrays."""
    out = jax.jit(lambda x: jax.lax.map(fn, x, batch_size=16))(jnp.asarray(xs))
    return jax.tree.map(np.asarray, out)


def _save_fig_and_webp(fig, stem: str, *, webp_dpi: int = 220) -> None:
    fig.patch.set_facecolor("white")
    plotting.savefig(
        fig,
        BENCH_DIR / f"{stem}.pdf",
        webp=ASSETS_DIR / f"{stem}.webp",
        dpi=webp_dpi,
        vector=False,
    )


# ---------------------------------------------------------------------------
# Typed experiment configurations (gaussianx.experiment)
# ---------------------------------------------------------------------------


class WaveguideQEDTask(Choice):
    """Tagged union base for arXiv:2105.08833 reproduction tasks."""


class StaticParametersTask(WaveguideQEDTask):
    """Fig. 2 (fig_xi), Fig. 4 (fig_veff), Fig. 7 (fig_G12), Fig. 9 (fig_frg)."""

    m_xi: int = 10
    m_xi_modes: int = 43  # L = 85 for Fig. 2(a, b), inferred from the size scan
    m_xi_scan: tuple[int, ...] = (10, 20, 40, 42, 43, 44, 46, 50, 100)
    m_veff: int = 15
    n_g_xi_modes: int = 61
    n_g_xi_photons: int = 37
    n_g_veff: int = 121
    n_r_g12: int = 101
    n_eta_frg: int = 120

    @property
    def slug(self) -> str:
        return f"static-M{self.m_xi}-{self.m_xi_modes}-{self.m_veff}-scan{len(self.m_xi_scan)}-frg{self.n_eta_frg}"


class SpectrumTask(WaveguideQEDTask):
    """Fig. 3 (fig_sp), Fig. 5 (fig_rwa_rev), and Fig. 10 (fig_nc)."""

    m_sp: int = 10
    alpha_sp: int = 28
    n_g_sp: int = 181
    n_g_zoom: int = 71
    n_g_rwa: int = 111
    m_nc: int = 10
    nc_max: int = 4

    @property
    def slug(self) -> str:
        return f"spectrum-M{self.m_sp}-a{self.alpha_sp}-ng{self.n_g_sp}-Mnc{self.m_nc}-nc{self.nc_max}"


class QuenchTask(WaveguideQEDTask):
    """Fig. 6(a-i) (fig_quench): all three DSC/ESC quench protocols + GL4 check."""

    m_dsc: int = 21  # L = 41 cavities
    m_esc: int = 11  # L = 21 cavities
    n_map: int = 201
    n_trace: int = 2001
    n_photon_cutoff: int = 2
    alpha_cutoff: int = 24

    @property
    def slug(self) -> str:
        return f"quench-M{self.m_dsc}-{self.m_esc}-nc{self.n_photon_cutoff}-a{self.alpha_cutoff}"


class QuenchCutoffTask(WaveguideQEDTask):
    """One Fig. 6 protocol at one photon cutoff with the matrix-free Krylov integrator."""

    protocol: Literal["a", "b", "c"] = "a"
    n_photon_cutoff: int = 4
    alpha_cutoff: int = 24
    dt: float = 0.05
    t_max: float = 0.0  # 0 selects the published heat-map window
    krylov_dim: int = 16
    cavities: int = 0  # 0 selects the published array length

    @property
    def slug(self) -> str:
        size = f"-L{self.cavities}" if self.cavities else ""
        return (
            f"cutoff-{self.protocol}-nc{self.n_photon_cutoff}-a{self.alpha_cutoff}"
            f"-dt{self.dt:g}-T{self.t_max:g}{size}"
        )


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

    suite: Literal["static", "spectrum", "quench", "cutoff", "scattering", "plot", "all"] = "all"
    force: bool = False
    cutoff: QuenchCutoffTask = QuenchCutoffTask()
    resources: Resources = Resources()


# ---------------------------------------------------------------------------
# Suite 1: Static parameters (fig_xi, fig_veff, fig_G12, fig_frg)
# ---------------------------------------------------------------------------


def _run_static(task: StaticParametersTask, run) -> dict[str, Any]:
    t0 = time.perf_counter()
    with jax.enable_x64():
        # --- Fig. 2 (fig_xi): Omega_n, xi_n, and 2-lowest-state photon counts ---
        g_modes = np.geomspace(1e-2, 1e2, task.n_g_xi_modes)

        def _ad(gv, m=task.m_xi):
            ad = wq.waveguide_ad_diagonalize(
                wq.waveguide_qed_bath(m, g=gv, bandwidth=0.2, v=0.5, d=1.2)
            )
            return ad["omega_dressed"], ad["xi_n"]

        om_all, xi_all = _sweep(lambda gv: _ad(gv, task.m_xi_modes), g_modes)

        # The paper does not state L for Fig. 2(a,b); xi_n scales as L^(-1/2) for n != 0.
        g_scan = np.geomspace(0.1, 30.0, 100)
        size_scan = []
        for m in task.m_xi_scan:
            _, xi_m = _sweep(lambda gv, m=m: _ad(gv, m), g_scan)
            size_scan.append(
                {
                    "L": 2 * m - 1,
                    "xi0_g0.1": f"{xi_m[0, 0]:.6f}",
                    "xi0_max": f"{xi_m[:, 0].max():.6f}",
                    "xi_rest_g0.1": f"{xi_m[0, 1:].max():.6f}",
                    "xi_rest_max": f"{xi_m[:, 1:].max():.6f}",
                    "g_at_xi_rest_max": f"{g_scan[xi_m[:, 1:].max(axis=1).argmax()]:.4f}",
                }
            )

        g_ph = np.geomspace(1e-2, 50.0, task.n_g_xi_photons)

        def _photons(gv):
            par = wq.waveguide_qed_bath(task.m_xi, g=gv, bandwidth=0.2, v=0.5, d=1.2)
            kw = dict(n_photon_cutoff=2, alpha_cutoff=10, n_grid=141, x_max=3.2, n_eig=2)
            se = wq.solve_waveguide_qed_ground(par, parity_sector="even", **kw)
            so = wq.solve_waveguide_qed_ground(par, parity_sector="odd", **kw)
            return (
                se.photon_number_ad,
                so.photon_number_ad,
                se.photon_number_coulomb,
                so.photon_number_coulomb,
            )

        n_ad_gs, n_ad_ex, n_coul_gs, n_coul_ex = _sweep(_photons, g_ph)

        # --- Fig. 4 (fig_veff): Effective potential barrier v_eff(g) ---
        g_veff = np.geomspace(1e-2, 1e2, task.n_g_veff)
        veff_ad = jax.jit(
            lambda gv: wq.waveguide_ad_diagonalize(
                wq.waveguide_qed_bath(task.m_veff, g=gv, bandwidth=0.1, v=0.5, d=1.0)
            )["xi_sq"]
        )
        xi_sq_veff = _sweep(veff_ad, g_veff)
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

    write_rows(
        BENCH_DIR / "fig_xi_photons.csv",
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
        ["g", "n_ad_gs", "n_ad_ex1", "n_coul_gs", "n_coul_ex1"],
    )
    write_rows(BENCH_DIR / "fig_xi_size_scan.csv", size_scan, list(size_scan[0]))
    write_rows(
        BENCH_DIR / "fig_veff_barrier.csv",
        [
            {
                "g": f"{g_veff[i]:.6g}",
                "xi_sq": f"{xi_sq_veff[i]:.8e}",
                "v_eff_d10": f"{veff_d10[i]:.8e}",
                "v_eff_d06": f"{veff_d06[i]:.8e}",
            }
            for i in range(len(g_veff))
        ],
        ["g", "xi_sq", "v_eff_d10", "v_eff_d06"],
    )
    write_rows(
        BENCH_DIR / "fig_G12_two_emitter.csv",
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
        ["r", "mu21_g0.5", "meff_g0.5", "mu21_g2", "meff_g2", "mu21_g5", "meff_g5"],
    )
    write_rows(
        BENCH_DIR / "fig_frg_circuit_qed.csv",
        [
            {
                "eta": f"{etas[i]:.6f}",
                "inv_v_c": f"{inv_vc[i]:.6f}",
                "ec_eff_exact": f"{ec_eff_inf[i]:.6f}",
                "ec_eff_finite_M": f"{ec_eff_m[i]:.6f}",
            }
            for i in range(len(etas))
        ],
        ["eta", "inv_v_c", "ec_eff_exact", "ec_eff_finite_M"],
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
        def _sectors(gv, *, m, J, n_photon_cutoff, alpha_cutoff, n_eig):
            par = wq.waveguide_qed_bath(m, g=gv, bandwidth=J, v=0.5, d=0.87)
            kw = dict(
                n_photon_cutoff=n_photon_cutoff,
                alpha_cutoff=alpha_cutoff,
                n_grid=161,
                x_max=3.2,
                n_eig=n_eig,
            )
            se = wq.solve_waveguide_qed_ground(par, parity_sector="even", **kw)
            so = wq.solve_waveguide_qed_ground(par, parity_sector="odd", **kw)
            return se, so

        def _solve_sp_point(gv):
            se, so = _sectors(
                gv, m=task.m_sp, J=0.1, n_photon_cutoff=2, alpha_cutoff=task.alpha_sp, n_eig=43
            )
            e0 = jnp.minimum(se.ed_energies[0], so.ed_energies[0])
            return (
                se.ed_energies - e0,
                so.ed_energies - e0,
                se.matter_energies[1:13] - se.matter_energies[0],
            )

        # Main grid and the published closeup windows (a) exact Z_2 BIC, (b) quasi BIC.
        # One sweep over the joined grid compiles the point solver once.
        g_sp = np.geomspace(0.1, 15.0, task.n_g_sp)
        g_za = np.linspace(1.0, 1.35, task.n_g_zoom)
        g_zb = np.linspace(1.75, 2.20, task.n_g_zoom)
        cuts = [len(g_sp), len(g_sp) + len(g_za)]
        ee, eo, dec = _sweep(_solve_sp_point, np.concatenate([g_sp, g_za, g_zb]))
        (ee_sp, ee_za, ee_zb), (eo_sp, eo_za, eo_zb) = np.split(ee, cuts), np.split(eo, cuts)
        dec_sp = dec[: len(g_sp)]
        ev_sp = np.sort(np.concatenate([ee_sp, eo_sp], axis=1), axis=1)[:, 1:43]

        # --- Fig. 5 (fig_rwa_rev): ED vs AD-RWA, Coulomb-RWA, AD-Rabi ---
        def _solve_rwa_point(gv):
            se, so = _sectors(
                gv, m=task.m_sp, J=0.1, n_photon_cutoff=2, alpha_cutoff=14, n_eig=2
            )
            tl_bare = wq.solve_waveguide_two_level_models(
                se, n_rabi_photons=2, use_veff_derivative=False
            )
            tl_veff = wq.solve_waveguide_two_level_models(
                se, n_rabi_photons=2, use_veff_derivative=True
            )
            return jnp.stack(
                [
                    so.ed_energies[0] - se.ed_energies[0],
                    tl_bare["E_jc_ad"],
                    tl_veff["E_jc_ad"],
                    tl_bare["E_rabi_ad"],
                    tl_veff["E_rabi_ad"],
                    tl_bare["E_jc_coulomb"],
                    se.delta_g,
                ]
            )

        g_rwa = np.geomspace(0.1, 16.0, task.n_g_rwa)
        rwa = _sweep(_solve_rwa_point, g_rwa)

        # --- Fig. 10 (fig_nc): Convergence vs N_c = 0..4 across 6 couplings ---
        nc_couplings = (0.1, 0.5, 1.0, 5.0, 10.0, 50.0)
        nc_vals = list(range(0, task.nc_max + 1))
        n_lvls = 7
        nc_ex = np.zeros((len(nc_couplings), len(nc_vals), n_lvls))
        for j, nc in enumerate(nc_vals):

            def _solve_nc(gv, _nc=nc):
                se, so = _sectors(
                    gv, m=task.m_nc, J=0.2, n_photon_cutoff=_nc, alpha_cutoff=10, n_eig=8
                )
                return se.ed_energies, so.ed_energies

            ee, eo = _sweep(_solve_nc, nc_couplings)
            merged = np.sort(np.concatenate([ee, eo], axis=1), axis=1)
            nc_ex[:, j] = merged[:, 1 : 1 + n_lvls] - merged[:, :1]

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
            "g_rwa": g_rwa,
            "rwa": rwa,
            "nc_couplings": np.array(nc_couplings),
            "nc_vals": np.array(nc_vals),
            "nc_ex": nc_ex,
        }
    )

    write_rows(
        BENCH_DIR / "fig_rwa_comparison.csv",
        [
            {
                "g": f"{g_rwa[i]:.5f}",
                "E_ed": f"{rwa[i, 0]:.10e}",
                "E_jc_ad_bare": f"{rwa[i, 1]:.10e}",
                "E_jc_ad_veff": f"{rwa[i, 2]:.10e}",
                "E_rabi_ad_bare": f"{rwa[i, 3]:.10e}",
                "E_rabi_ad_veff": f"{rwa[i, 4]:.10e}",
                "E_jc_coulomb": f"{rwa[i, 5]:.10e}",
                "Delta_g": f"{rwa[i, 6]:.10e}",
            }
            for i in range(len(g_rwa))
        ],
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
    )
    write_rows(
        BENCH_DIR / "fig_nc_convergence.csv",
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
        ["g", "N_c", "E1", "E2", "E3", "E4", "E5", "E6", "E7"],
    )

    # Lowest excitation at N_c = 2 against N_c = 4; splittings below 1e-9 are numerical zeros.
    resolved = nc_ex[:, 4, 0] > 1e-9
    rel_nc2_vs_nc4 = np.abs(nc_ex[resolved, 2, 0] / nc_ex[resolved, 4, 0] - 1.0)
    return {
        "wall_s": round(wall_s, 3),
        "peak_rss_mb": round(peak_mb, 1),
        "hardware": _hardware_label(),
        "sp_E1_at_g1": float(np.interp(1.0, g_sp, ev_sp[:, 0])),
        "sp_E1_at_g5": float(np.interp(5.0, g_sp, ev_sp[:, 0])),
        "max_rel_err_nc2_vs_nc4": float(np.max(rel_nc2_vs_nc4)),
    }


# ---------------------------------------------------------------------------
# Suite 3: Real-time quench dynamics (fig_quench a-i)
# ---------------------------------------------------------------------------


# Fig. 6 protocols: coupling, hopping, barrier, d_i -> d_f, heat-map and trace windows.
QUENCH_PROTOCOLS = {
    "a": dict(g=1.2, J=0.1, v=0.5, d_i=0.6, d_f=0.87, x_max=4.2, t_map=200.0, t_trace=21.0),
    "b": dict(g=1.3, J=0.2, v=1.0, d_i=0.9, d_f=2.7, x_max=5.5, t_map=100.0, t_trace=50.0),
    "c": dict(g=5.0, J=0.1, v=1.0, d_i=2.0, d_f=2.5, x_max=5.0, t_map=200.0, t_trace=100.0),
}


def _run_quench(task: QuenchTask, run) -> dict[str, Any]:
    t0 = time.perf_counter()
    arrays: dict[str, np.ndarray] = {}
    traces: list[dict[str, str]] = []
    norms = {}
    with jax.enable_x64():
        for key, pr in QUENCH_PROTOCOLS.items():
            m = task.m_esc if key == "c" else task.m_dsc
            p_i, p_f = (
                wq.waveguide_qed_bath(m, g=pr["g"], bandwidth=pr["J"], v=pr["v"], d=d)
                for d in (pr["d_i"], pr["d_f"])
            )
            t_map = np.linspace(0.0, pr["t_map"], task.n_map)
            t_trace = np.linspace(0.0, pr["t_trace"], task.n_trace)
            q = wq.evolve_waveguide_quench(
                p_i,
                p_f,
                jnp.concatenate([jnp.asarray(t_map), jnp.asarray(t_trace)]),
                n_photon_cutoff=task.n_photon_cutoff,
                alpha_cutoff=task.alpha_cutoff,
                n_grid=161,
                x_max=pr["x_max"],
                integrator="exact",
            )
            n_xt = np.asarray(q["n_x_t"])
            arrays |= {
                f"x_{key}": np.asarray(q["x_sites"]),
                f"t_map_{key}": t_map,
                f"n_xt_{key}": n_xt[: task.n_map],
                f"t_trace_{key}": t_trace,
                f"n0_{key}": np.asarray(q["n_origin_t"])[task.n_map :],
                f"e_post_{key}": np.asarray(q["post_energies"]),
                f"w_{key}": np.asarray(q["weights"]),
            }
            norms[key] = float(q["initial_norm"])
            traces += [
                {"panel": "def"[ "abc".index(key)], "t": f"{t:.4f}", "n0": f"{n:.8f}"}
                for t, n in zip(t_trace, arrays[f"n0_{key}"])
            ]

        # Short-time GL4 integrator verification on protocol (a) (L=15, t in [0, 10])
        t_gl = jnp.linspace(0.0, 10.0, 41)
        pgl_i = wq.waveguide_qed_bath(8, g=1.2, bandwidth=0.1, v=0.5, d=0.6)
        pgl_f = wq.waveguide_qed_bath(8, g=1.2, bandwidth=0.1, v=0.5, d=0.87)
        kw = dict(n_photon_cutoff=2, alpha_cutoff=8, n_grid=101)
        q_gl_ex = wq.evolve_waveguide_quench(pgl_i, pgl_f, t_gl, integrator="exact", **kw)
        q_gl_4 = wq.evolve_waveguide_quench(
            pgl_i, pgl_f, t_gl, integrator="gl4", substeps=8, **kw
        )

    wall_s = time.perf_counter() - t0
    run.save_arrays(arrays)
    write_rows(BENCH_DIR / "fig_quench_traces.csv", traces, ["panel", "t", "n0"])

    # Bound-state ladder spacing in protocol (c): the two largest weights are adjacent rungs.
    top = np.sort(arrays["e_post_c"][np.argsort(arrays["w_c"])[::-1][:2]])
    return {
        "wall_s": round(wall_s, 3),
        "peak_rss_mb": round(_peak_rss_mb(), 1),
        "hardware": _hardware_label(),
        "n0_t0_abc": [float(arrays[f"n0_{k}"][0]) for k in "abc"],
        "n0_range_abc": [
            [float(arrays[f"n0_{k}"].min()), float(arrays[f"n0_{k}"].max())] for k in "abc"
        ],
        "initial_norm_abc": [norms[k] for k in "abc"],
        "ladder_spacing_c": float(top[1] - top[0]),
        "gl4_max_err": float(jnp.max(jnp.abs(q_gl_4["n_x_t"] - q_gl_ex["n_x_t"]))),
        "gl4_energy_drift": float(q_gl_4["energy_drift"]),
        "gl4_norm_drift": float(q_gl_4["norm_drift"]),
    }


# ---------------------------------------------------------------------------
# Suite 3b: Photon-cutoff convergence of the quench (matrix-free Krylov)
# ---------------------------------------------------------------------------


def _cavities(m: int) -> int:
    """Array length of a mirror-symmetric waveguide with `m` even modes."""
    return 2 * m - 1


def _published_cavities(protocol: str) -> int:
    defaults = QuenchTask()
    return _cavities(defaults.m_esc if protocol == "c" else defaults.m_dsc)


def _run_quench_cutoff(task: QuenchCutoffTask, run) -> dict[str, Any]:
    pr = QUENCH_PROTOCOLS[task.protocol]
    m = (task.cavities or _published_cavities(task.protocol)) // 2 + 1
    t_max = task.t_max or pr["t_map"]
    times = np.linspace(0.0, t_max, int(round(t_max / task.dt)) + 1)
    t0 = time.perf_counter()
    with jax.enable_x64():
        p_i, p_f = (
            wq.waveguide_qed_bath(m, g=pr["g"], bandwidth=pr["J"], v=pr["v"], d=d)
            for d in (pr["d_i"], pr["d_f"])
        )
        q = wq.evolve_waveguide_quench(
            p_i,
            p_f,
            jnp.asarray(times),
            n_photon_cutoff=task.n_photon_cutoff,
            alpha_cutoff=task.alpha_cutoff,
            n_grid=161,
            x_max=pr["x_max"],
            integrator="krylov",
            substeps=1,
            krylov_dim=task.krylov_dim,
        )
        q = jax.tree.map(np.asarray, q)
    wall_s = time.perf_counter() - t0
    run.save_arrays({"times": times, "x": q["x_sites"], "n_xt": q["n_x_t"]})
    return {
        "wall_s": round(wall_s, 3),
        "peak_rss_mb": round(_peak_rss_mb(), 1),
        "hardware": _hardware_label(),
        "steps": len(times) - 1,
        "n0_t0": float(q["n_origin_t"][0]),
        "initial_norm": float(q["initial_norm"]),
        "ground_residual": float(q["ground_residual"]),
        "energy_drift": float(q["energy_drift"]),
        "norm_drift": float(q["norm_drift"]),
    }


def _cutoff_runs() -> dict[str, dict[tuple[int, int], dict[str, Any]]]:
    """Saved Krylov runs by protocol and (cavities, photon cutoff), keeping the longest run of each."""
    found: dict[str, dict[tuple[int, int], dict[str, Any]]] = {k: {} for k in QUENCH_PROTOCOLS}
    reference = QuenchCutoffTask()
    for run in runs(RUNS_ROOT):
        if not (run.complete and run.arrays_path.is_file()):
            continue
        cfg = run.raw_config
        # Traces are compared sample by sample, so keep one time step and emitter basis.
        if cfg.get("type") != QuenchCutoffTask.__name__ or any(
            cfg[name] != getattr(reference, name) for name in ("alpha_cutoff", "dt", "krylov_dim")
        ):
            continue
        arrays = run.load_arrays() | {"metrics": run.metrics}
        key = cfg["protocol"]
        # Runs saved before the `cavities` option used the published length.
        size = (cfg.get("cavities") or _published_cavities(key), int(cfg["n_photon_cutoff"]))
        best = found[key].get(size)
        if best is None or arrays["times"][-1] > best["times"][-1]:
            found[key][size] = arrays
    return found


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

    write_rows(
        BENCH_DIR / "scattering_linewidth.csv",
        [
            {
                "g": f"{g_gam[i]:.6g}",
                "Gamma_ad": f"{gam_ad[i]:.8e}",
                "Gamma_ww": f"{gam_ww[i]:.8e}",
                "Delta_g": f"{w_res_ad[i]:.8e}",
            }
            for i in range(len(g_gam))
        ],
        ["g", "Gamma_ad", "Gamma_ww", "Delta_g"],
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


def _plot_all(static_run, spec_run, quench_run, scat_run, cutoff_runs) -> float:
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from matplotlib.colors import LogNorm

    t0 = time.perf_counter()
    st = static_run.load_arrays()
    sp = spec_run.load_arrays()
    qu = quench_run.load_arrays()
    sc = scat_run.load_arrays()

    # Array lengths quoted in the paper record, which reads them back as measurements.
    static_cfg, spec_cfg, quench_cfg = (r.raw_config for r in (static_run, spec_run, quench_run))
    settings = {
        "fig2": {"cavities": _cavities(st["om_all"].shape[1]), "cavities_c": _cavities(static_cfg["m_xi"])},
        "fig4": {"cavities": _cavities(static_cfg["m_veff"])},
        "fig5": {"cavities": _cavities(spec_cfg["m_sp"])},
        "fig6": {
            "cavities_ab": _cavities(quench_cfg["m_dsc"]),
            "cavities_c": _cavities(quench_cfg["m_esc"]),
            # Shorter array of the photon-cutoff scan of panels (d, e).
            "cavities_cutoff_scan": min(
                cavities for key in "ab" for cavities, _ in cutoff_runs[key] if cavities != _published_cavities(key)
            ),
        },
        "fig10": {"cavities": _cavities(spec_cfg["m_nc"])},
    }
    (BENCH_DIR / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")

    # 1. repro_2105_fig_xi (matches Fig. 2 / fig_xi.pdf)
    with plotting.style():
        fig, axes = plt.subplots(3, 1, figsize=(5.8, 7.6), sharex=False)
        gm = st["g_modes"]
        om = st["om_all"]
        xi = st["xi_all"]

        # (a) Renormalized photon frequencies Omega_n
        ax = axes[0]
        ax.loglog(gm, om[:, 0], color=plotting.RUST, lw=1.6, label=r"Dominant mode $n = 0$")
        for idx, n in enumerate(range(1, om.shape[1], 4)):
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
        ax.set_xlim(0.1, 30.0)
        ax.set_ylim(0.6, 50.0)
        ax.set_title(r"(a) Renormalized frequencies $\Omega_n$ ($J = 0.2$, $L = 85$, every fourth mode)")
        ax.legend(loc="upper left")
        ax.annotate(
            r"$\Omega_0 \simeq \sqrt{\omega_c^2 + 2g^2}$",
            xy=(8.0, np.sqrt(1.0 + 2.0 * 64.0)),
            xytext=(0.9, 20.0),
            fontsize=8,
            color=plotting.RUST,
            arrowprops={"arrowstyle": "->", "color": plotting.RUST, "lw": 0.8},
        )

        # (b) Displacement parameters xi_n
        ax = axes[1]
        ax.loglog(gm, xi[:, 0], color=plotting.RUST, lw=1.6, label=r"Dominant $\xi_0$")
        for idx, n in enumerate(range(1, om.shape[1], 4)):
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
        ax.set_xlim(0.1, 30.0)
        ax.set_ylim(5e-3, 0.5)
        ax.set_title(r"(b) Displacement parameters $\xi_n$ ($L = 85$)")
        ax.legend(loc="lower right")
        ax.text(10.0, 0.21, r"$\propto g^{-1/2}$", color=plotting.RUST, fontsize=8)
        ax.text(4.0, 0.022, r"$\propto g^{-1}$", color=plotting.BLUE, fontsize=8)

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
        ax.set_xlim(0.1, 30.0)
        ax.set_ylim(1e-4, 10.0)
        ax.set_title(r"(c) Total photons in two lowest eigenstates ($v = 0.5, d = 1.2$)")
        ax.legend(loc="lower left", ncol=2, fontsize=7.5)
        ax.text(4.0, 2.5e-3, r"$\propto g^{-3}$", color=plotting.RUST, fontsize=8)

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
            ax_m.loglog(
                g_sp,
                ev_sp[:, k],
                color=plotting.BLUE,
                lw=0.6,
                alpha=0.88,
                label="AD-frame ED ($N_c = 2$)" if k == 0 else None,
            )
        for k in range(dec_sp.shape[1]):
            below = np.where(dec_sp[:, k] < 0.9, dec_sp[:, k], np.nan)
            ax_m.loglog(
                g_sp,
                below,
                color=plotting.RUST,
                ls="--",
                lw=0.9,
                label="Decoupled excitations" if k == 0 else None,
            )
        for lbl, (g_lo, g_hi) in (("(a)", (1.0, 1.35)), ("(b)", (1.75, 2.20))):
            ax_m.plot(
                [g_lo, g_hi, g_hi, g_lo, g_lo],
                [0.85, 0.85, 1.11, 1.11, 0.85],
                color=plotting.INK,
                lw=0.8,
                ls=":",
            )
            ax_m.text(np.sqrt(g_lo * g_hi), 0.78, lbl, fontsize=8, ha="center", color=plotting.INK)

        ax_m.set_xlim(0.1, 15.0)
        ax_m.set_ylim(0.15, 2.0)
        ax_m.set_xticks([0.1, 0.5, 1, 5, 10], ["0.1", "0.5", "1", "5", "10"])
        ax_m.set_yticks([0.2, 0.5, 1, 2], ["0.2", "0.5", "1", "2"])
        ax_m.minorticks_off()
        ax_m.set_xlabel(r"$g / \omega_c$")
        ax_m.set_ylabel(r"$(E - E_{\mathrm{GS}}) / \omega_c$")
        ax_m.set_title(r"Excitation spectrum ($L = 19, J = 0.1, v = 0.5, d = 0.87$)")
        ax_m.legend(loc="lower left", fontsize=7.8)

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
        ax_a.set_xlim(1.0, 1.35)
        ax_a.set_ylim(0.85, 1.11)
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
        ax_b.set_ylim(0.85, 1.11)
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
        fig, axes = plt.subplots(2, 1, figsize=(5.8, 6.6))
        g_r = sp["g_rwa"]
        rw = sp["rwa"]
        pub = read_rows(BENCH_DIR / "published_fig5_digitized.csv")

        def _published(ax, panel):
            pts = np.array(
                [(float(r["g"]), float(r["E_two_level"])) for r in pub if r["panel"] == panel]
            )
            ax.loglog(
                pts[:, 0], pts[:, 1], "s", color=plotting.GRAY, ms=5.5, mfc="none", mew=1.0,
                label="Published dots (digitized)",
            )

        # (a) AD-frame RWA and Coulomb-gauge RWA against ED
        ax = axes[0]
        ax.loglog(g_r, rw[:, 0], color=plotting.BLUE, lw=1.7, label="ED (AD frame)")
        ax.loglog(
            g_r[::5], rw[::5, 2], "o", color=plotting.TEAL, ms=4.0, mfc="none", mew=1.1,
            label="RWA (AD frame)",
        )
        coul = np.where(rw[:, 5] > 0, rw[:, 5], np.nan)
        ax.loglog(g_r, coul, color=plotting.RUST, ls="--", lw=1.4, label="RWA (Coulomb gauge)")
        _published(ax, "a")
        ax.set_xlim(0.1, 5.0)
        ax.set_ylim(0.01, 1.0)
        ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5], ["0.1", "0.2", "0.5", "1", "2", "5"])
        ax.minorticks_off()
        ax.set_ylabel(r"$(E - E_{\mathrm{GS}}) / \omega_c$")
        ax.set_title(r"(a) Rotating-wave two-level models ($J = 0.1, v = 0.5, d = 0.87$)")
        ax.legend(loc="lower left", fontsize=7.6)

        # (b) AD-frame quantum Rabi model against ED
        ax = axes[1]
        ax.loglog(g_r, rw[:, 0], color=plotting.BLUE, lw=1.7, label="ED (AD frame)")
        ax.loglog(
            g_r[::5], rw[::5, 4], "o", color=plotting.TEAL, ms=4.0, mfc="none", mew=1.1,
            label="Rabi (AD frame)",
        )
        _published(ax, "b")
        ax.set_xlim(0.1, 16.0)
        ax.set_ylim(1e-10, 1.0)
        ax.set_xticks([0.1, 0.5, 1, 5, 10], ["0.1", "0.5", "1", "5", "10"])
        ax.minorticks_off()
        ax.set_xlabel(r"$g / \omega_c$")
        ax.set_ylabel(r"$(E - E_{\mathrm{GS}}) / \omega_c$")
        ax.set_title(r"(b) Quantum Rabi model in the AD frame")
        ax.legend(loc="lower left", fontsize=7.6)

        _save_fig_and_webp(fig, "repro_2105_fig_rwa_rev")
        plt.close(fig)

    # 5. repro_2105_fig_quench (matches Fig. 6 a-i / fig_quench.pdf)
    with plotting.style():
        fig, axes = plt.subplots(3, 3, figsize=(10.6, 8.2))
        # Published colour ranges, trace windows and weight axes of Fig. 6
        panels = {
            "a": dict(vmax=1e-2, wlim=(1e-4, 1.5), elim=(-0.1, 1.7)),
            "b": dict(vmax=1e-1, wlim=(1e-3, 1.5), elim=(-0.03, 1.3)),
            "c": dict(vmax=1e-2, wlim=(1e-3, 1.5), elim=(-0.03, 1.3)),
        }
        for col_i, (key, pn) in enumerate(panels.items()):
            pr = QUENCH_PROTOCOLS[key]
            # Panels (a-f) use the largest photon cutoff that covers the window, if one is saved.
            x_map, t_map, n_map = qu[f"x_{key}"], qu[f"t_map_{key}"], qu[f"n_xt_{key}"]
            t_trace, n_trace, nc_label = qu[f"t_trace_{key}"], qu[f"n0_{key}"], 2
            for (cavities, nc), r in sorted(cutoff_runs[key].items()):
                if cavities != _published_cavities(key):
                    continue
                origin = r["n_xt"][:, len(r["x"]) // 2]
                if r["times"][-1] >= pr["t_trace"] - 1e-9:
                    keep = r["times"] <= pr["t_trace"] + 1e-9
                    t_trace, n_trace, nc_label = r["times"][keep], origin[keep], nc
                if r["times"][-1] >= pr["t_map"] - 1e-9:
                    keep = r["times"] <= pr["t_map"] + 1e-9
                    step = max(int(keep.sum()) // 400, 1)
                    x_map, t_map, n_map = r["x"], r["times"][keep][::step], r["n_xt"][keep][::step]
            title = (
                rf"$g={pr['g']:g}, J={pr['J']:g}, v={pr['v']:g}$, "
                rf"$d: {pr['d_i']:g}\!\to\!{pr['d_f']:g}$"
            )
            ax0 = axes[0, col_i]
            vmin = 10**-4.5
            pcm = ax0.pcolormesh(
                x_map,
                t_map,
                np.clip(n_map, vmin, pn["vmax"]),
                norm=LogNorm(vmin=vmin, vmax=pn["vmax"]),
                cmap="viridis",
                shading="auto",
                rasterized=True,
                edgecolors="none",
            )
            cbar = fig.colorbar(pcm, ax=ax0, pad=0.02, aspect=22)
            cbar.ax.tick_params(labelsize=7)
            cbar.set_label(r"$n_x$ (clipped)", fontsize=8)
            ax0.set_title(f"({'abc'[col_i]}) {title}", fontsize=8.8)
            ax0.set_xlabel(r"Site $x$")
            ax0.set_ylabel(r"$t$")

            ax1 = axes[1, col_i]
            ax1.plot(t_trace, n_trace, color=plotting.BLUE, lw=0.9)
            ax1.set_title(
                f"({'def'[col_i]}) photon number at the emitter ($N_c = {nc_label}$)", fontsize=8.8
            )
            ax1.set_xlabel(r"$t$")
            ax1.set_ylabel(r"$n_{x=0}$")
            ax1.set_xlim(0.0, pr["t_trace"])

            ax2 = axes[2, col_i]
            e_post, w_c = qu[f"e_post_{key}"], qu[f"w_{key}"]
            ax2.axvspan(1.0 - pr["J"], 1.0 + pr["J"], color=plotting.BLUE, alpha=0.10, lw=0)
            mask = (e_post <= pn["elim"][1]) & (w_c > pn["wlim"][0])
            ax2.semilogy(e_post[mask], w_c[mask], "o", color=plotting.RUST, ms=3.2, mfc="none")
            ax2.set_xlim(*pn["elim"])
            ax2.set_ylim(*pn["wlim"])
            ax2.set_title(f"({'ghi'[col_i]}) initial weights", fontsize=8.8)
            ax2.set_xlabel(r"$(E_i - E_{\mathrm{GS}}) / \omega_c$")
            ax2.set_ylabel(r"$|c_i|$")

        _save_fig_and_webp(fig, "repro_2105_fig_quench")
        plt.close(fig)

    # 5b. Photon-cutoff convergence of the emitter-site traces (no published counterpart)
    cutoff_rows, trace_rows = [], []
    if any(cutoff_runs.values()):
        with plotting.style():
            fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.6))
            colors = {2: plotting.GRAY, 4: plotting.TEAL, 6: plotting.RUST, 8: plotting.BLUE, 10: plotting.PLUM}
            for ax, (key, by_size) in zip(axes, cutoff_runs.items()):
                pr = QUENCH_PROTOCOLS[key]
                panel = "def"["abc".index(key)]
                published = _published_cavities(key)
                traces = {}
                for (cavities, nc), r in sorted(by_size.items()):
                    keep = r["times"] <= pr["t_trace"] + 1e-9
                    traces[cavities, nc] = (r["times"][keep], r["n_xt"][keep, len(r["x"]) // 2])
                    trace_rows += [
                        {"panel": panel, "L": cavities, "N_c": nc, "t": f"{t:g}", "n0": f"{n:.8f}"}
                        for t, n in zip(*traces[cavities, nc])
                    ]
                for (cavities, nc), (t, n0) in traces.items():
                    short = cavities != published
                    if short and (published, nc) in traces:
                        continue  # identical to the published length, see fig_quench_cutoff.csv
                    ax.plot(
                        t,
                        n0,
                        color=colors.get(nc, plotting.INK),
                        lw=0.9,
                        ls="--" if short else "-",
                        label=rf"$N_c = {nc}$" + (f", $L = {cavities}$" if short else ""),
                    )
                # Successive cutoffs on each array length, and each shorter array against the published one.
                same_length = [(lo, hi) for lo, hi in pairwise(traces) if lo[0] == hi[0]]
                against_published = [
                    (s, (published, s[1])) for s in traces if s[0] != published and (published, s[1]) in traces
                ]
                for lo, hi in same_length + against_published:
                    n = min(len(traces[lo][0]), len(traces[hi][0]))
                    diff = np.abs(traces[lo][1][:n] - traces[hi][1][:n])
                    cutoff_rows.append(
                        {
                            "panel": panel,
                            "L": lo[0],
                            "N_c": lo[1],
                            "L_reference": hi[0],
                            "N_c_reference": hi[1],
                            "t_window": f"{traces[lo][0][n - 1]:g}",
                            "max_abs_diff": f"{diff.max():.3e}",
                            "mean_abs_diff": f"{diff.mean():.3e}",
                        }
                    )
                ax.set_xlim(0.0, pr["t_trace"])
                ax.set_xlabel(r"$t$")
                ax.set_ylabel(r"$n_{x=0}$")
                ax.set_title(f"({panel}) $g = {pr['g']:g}$", fontsize=8.8)
                ax.legend(fontsize=7.4, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
            _save_fig_and_webp(fig, "repro_2105_quench_cutoff")
            plt.close(fig)
        write_rows(
            BENCH_DIR / "fig_quench_cutoff.csv",
            cutoff_rows,
            ["panel", "L", "N_c", "L_reference", "N_c_reference", "t_window", "max_abs_diff", "mean_abs_diff"],
        )
        write_rows(BENCH_DIR / "fig_quench_cutoff_traces.csv", trace_rows, ["panel", "L", "N_c", "t", "n0"])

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

        pub9 = np.array(
            [
                (float(r["eta"]), float(r["inv_v"]))
                for r in read_rows(BENCH_DIR / "published_fig9_digitized.csv")
            ]
        )
        ax.plot(etas, inv_vc, color=plotting.BLUE, lw=1.8, label="Gaussian variational boundary")
        ax.fill_between(etas, 0.0, inv_vc, color=plotting.BLUE, alpha=0.10)
        ax.plot(
            pub9[:, 0], pub9[:, 1], color=plotting.GRAY, ls="--", lw=1.3,
            label="Published FRG boundary (digitized)",
        )
        ax.axvline(1.0, color=plotting.GRAY, ls=":", lw=0.9)
        ax.text(0.80, 12.0, "localized", fontsize=9, color=plotting.BLUE)
        ax.text(0.25, 150.0, "delocalized", fontsize=9, color=plotting.RUST)
        ax.legend(loc="center right", fontsize=7.6)

        ax.set_xlim(0.0, 1.50)
        ax.set_ylim(0.0, 215.0)
        ax.set_xlabel(r"Normalized coupling $\eta = \alpha E_C / (\pi W)$")
        ax.set_ylabel(r"Inverse barrier $1 / v_c$")
        ax.set_title(r"Circuit-QED phase boundary ($E_C = 1, W = 30, \varphi_0 = 1$)")

        iax = ax.inset_axes([0.09, 0.30, 0.30, 0.26])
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
            (0.75, 1.1),
            (0.6, 1.1),
            (0.3, 1.1),
            (-0.1, 0.9),
            (-0.05, 0.45),
            (-0.02, 0.1),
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
            r"Excitation energies against the photon cutoff $N_c$ ($J = 0.2, v = 0.5, d = 0.87, L = 19$)",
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

    if suite == "cutoff":
        run_cut = cache_or_run(
            cfg.cutoff,
            lambda r: _run_quench_cutoff(cfg.cutoff, r),
            root=RUNS_ROOT,
            slug=cfg.cutoff.slug,
            force=cfg.force,
        )
        print(f"[cutoff]     {cfg.cutoff.slug} metrics = {run_cut.metrics}", flush=True)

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
        cutoff_runs = _cutoff_runs()
        plot_s = _plot_all(run_static, run_spec, run_quench, run_scat, cutoff_runs)
        print(f"[plot]       rendered 9 PDFs + 9 220-DPI WebPs in {plot_s:.2f}s", flush=True)

        # Write consolidated computational-resources CSV
        rows = []
        for name, r_obj, desc in (
            ("static", run_static, "Figs. 2, 4, 7, 9 (L=19 to 85, N_c=2; L scan of xi_n; circuit QED)"),
            ("spectrum", run_spec, "Figs. 3, 5, 10 (L=19, N_c=2; Fig. 10 N_c=0..4)"),
            ("quench", run_quench, "Fig. 6(a-i) (L=41 and L=21, N_c=2, alpha_c=24, GL4 check)"),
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
        for key, by_size in cutoff_runs.items():
            for (cavities, nc), r in sorted(by_size.items()):
                m = r["metrics"]
                rows.append(
                    {
                        "suite": "cutoff",
                        "scope": f"Fig. 6 protocol {key}, L={cavities}, N_c={nc}, t <= {r['times'][-1]:g}, Krylov",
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
        write_rows(
            BENCH_DIR / "compute_summary.csv",
            rows,
            ["suite", "scope", "hardware", "wall_s", "peak_rss_mb"],
        )


if __name__ == "__main__":
    run_cli(WaveguideConfig, main)
