r"""Strict 1-to-1 reproduction of Ashida et al., *Quantum Electrodynamic Control of Matter: Cavity-Enhanced Ferroelectric Phase Transition* (`arXiv:2003.13695`, Phys. Rev. X 10, 041027, 2020).

Uses `gaussianx.models.cavity_ferroelectric` (Layer 4 pure-JAX multimode polariton
dispersion solver, spatial mode-profile & 2D electric-flux evaluator, Drude
lossy-cavity Newton solver, and finite-temperature Gaussian variational solver)
orchestrated via `gaussianx.experiment` (`Choice`, `Config`, `Resources`,
`cache_or_run`, `run_cli`).

Covers all **10 / 10** numerical figures of `arXiv:2003.13695` in strict 1-to-1
published-vs-reproduced correspondence:

- `dispersion` (Figs. 4, 6, 7, 9, 10, 11, 12):
  - Fig. 4 (`fig4.pdf`): Bulk phonon–polariton branches $\omega_{\mathbf{k}\pm}, \Omega^\parallel$.
  - Fig. 6 (`fig6.pdf`): 6-panel cavity polariton bands across all $(\Lambda, P)$ sectors + zooms.
  - Fig. 7 (`fig_app_loss.pdf`): Complex $\mathrm{RTM}_0(q=0)$ frequency vs. Drude loss $\gamma$.
  - Fig. 9 (`figapp1.pdf`): TM spatial mode profiles at low ($q=0.1$) and high ($q=7$) momentum.
  - Fig. 10 (`figapp2.pdf`): TE spatial mode profiles at low momentum ($q=0.1$).
  - Fig. 11 (`fig7.pdf`): $\mathrm{RTM}_0$ 2D electric flux lines + $E_z(x, z)$ maps & 1D profiles.
  - Fig. 12 (`fig8.pdf`): $\mathrm{RTM}_0$ roton dispersion at $\omega_p = 2\Omega$ ($g/\Omega = 0.5, 1.5, 4$).
- `variational` (Figs. 3, 8, 14):
  - Fig. 3 (`fig3.pdf`): Bulk vs. cavity dispersions and $(r, d)$ / $(r, \omega_p)$ phase diagrams.
  - Fig. 8 (`fig9.pdf`): Variational free-energy landscapes $F_v(r_{\mathrm{eff}})$ and $U \in \{1, 2, 3\}$ phase diagrams.
  - Fig. 14 (`fig10.pdf`): Self-consistently softened $\mathrm{RTM}_0(q)$ at $r = -45, U = 1$ for $d = 4, 3, 2, 1$.
- `plot`: Render all 10 publication PDFs in `benchmarks/cavity_ferroelectric/`
  and 220-DPI gallery WebPs in `docs/assets/benchmarks/ashida_2020_cavity_ferroelectric/`.

Run from the repository root::

    python benchmarks/cavity_ferroelectric/reproduce_2003_13695.py --suite all
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import time
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "benchmarks" / "ashida_2020_cavity_ferroelectric"
RUNS_ROOT = BENCH_DIR / "runs"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gaussianx import plotting
from gaussianx.experiment import Choice, Config, Resources, cache_or_run, run_cli
from gaussianx.models import cavity_ferroelectric as cf

# Single unreported unit-cell volume scale calibrated to match the published bulk
# U = 1 critical tuning r_c^{bulk} = -164.9 at the paper's soft-mode threshold r_eff* = 0.17.
ASHIDA_UNIT_CELL_VOLUME = 2.021589e-4
ASHIDA_R_EFF_THRESHOLD = 0.17


# ---------------------------------------------------------------------------
# Typed experiment configurations (gaussianx.experiment)
# ---------------------------------------------------------------------------


class CavityFerroTask(Choice):
    """Tagged union base for arXiv:2003.13695 benchmark tasks."""


class BulkDispersionTask(CavityFerroTask):
    """Fig. 4: Bulk phonon-polariton dispersions."""

    g: float = 3.5
    k_max: float = 7.0
    n_k: int = 351

    @property
    def slug(self) -> str:
        return f"fig4-bulk-g{self.g:.2f}-nk{self.n_k}"


class CavityBandsTask(CavityFerroTask):
    """Fig. 6: Full 6-panel cavity polariton band structure."""

    d: float = 1.0
    g: float = 3.5
    omega_p: float = 5.0
    q_max: float = 7.0
    n_q: int = 241
    n_res_per_parity: int = 3

    @property
    def slug(self) -> str:
        return f"fig6-bands-d{self.d:.1f}-g{self.g:.2f}-wp{self.omega_p:.1f}-nq{self.n_q}"


class CavityLossTask(CavityFerroTask):
    """Fig. 7 (fig_app_loss.pdf): Complex RTM_0(q=0) vs Drude loss gamma."""

    d: float = 1.0
    g: float = 3.5
    omega_p: float = 5.0
    omegas: tuple[float, ...] = (1.0, 0.5, 0.1, 0.01)
    n_gamma: int = 101

    @property
    def slug(self) -> str:
        return f"fig7-loss-d{self.d:.1f}-wp{self.omega_p:.1f}-ng{self.n_gamma}"


class ModeProfilesTask(CavityFerroTask):
    """Figs. 9 & 10 (figapp1, figapp2): TM and TE spatial mode profiles."""

    d: float = 1.0
    g: float = 3.5
    omega_p: float = 5.0
    q_low: float = 0.1
    q_high: float = 7.0
    n_z: int = 801

    @property
    def slug(self) -> str:
        return f"fig9-10-profiles-d{self.d:.1f}-nz{self.n_z}"


class RTM0FieldsTask(CavityFerroTask):
    """Fig. 11 (fig7.pdf): RTM_0 2D electric flux maps & 1D profiles."""

    d: float = 1.0
    g: float = 3.5
    omega_p: float = 5.0
    q_low: float = 0.1
    q_high: float = 7.0
    n_x: int = 161
    n_z_2d: int = 121
    n_z_1d: int = 601

    @property
    def slug(self) -> str:
        return f"fig11-rtm0-fields-nx{self.n_x}-nz{self.n_z_2d}"


class RotonDispersionTask(CavityFerroTask):
    """Fig. 12 (fig8.pdf): RTM_0 roton dispersion at omega_p = 2."""

    d: float = 1.0
    omega_p: float = 2.0
    g_values: tuple[float, ...] = (0.5, 1.5, 4.0)
    q_max: float = 5.0
    n_q: int = 251

    @property
    def slug(self) -> str:
        return f"fig12-roton-wp{self.omega_p:.1f}-nq{self.n_q}"


class PhaseDiagramTask(CavityFerroTask):
    """Fig. 3(c) & Fig. 8(b): Cavity phase diagrams r_c(d, U, omega_p)."""

    g: float = 3.5
    omega_p: float = 5.0
    lambda_c: float = 100.0
    unit_cell_volume: float = ASHIDA_UNIT_CELL_VOLUME
    r_eff_threshold: float = ASHIDA_R_EFF_THRESHOLD
    d_markers: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0, 5.0)
    d_curve: tuple[float, ...] = (0.6, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5)
    wp_inset: tuple[float, ...] = (5.0, 10.0, 15.0, 20.0, 25.0)
    U_values: tuple[float, ...] = (1.0, 2.0, 3.0)
    n_q: int = 40

    @property
    def slug(self) -> str:
        return f"fig3-8-phase-Lc{int(self.lambda_c)}-nq{self.n_q}"


class FreeEnergyLandscapeTask(CavityFerroTask):
    """Fig. 8(a) (fig9.pdf): Variational free-energy landscapes F_v(r_eff)."""

    g: float = 3.5
    omega_p: float = 5.0
    lambda_c: float = 100.0
    U: float = 1.0
    unit_cell_volume: float = ASHIDA_UNIT_CELL_VOLUME
    r_values: tuple[float, ...] = (-20.0, -40.0, -60.0)
    d_values: tuple[float, ...] = (1.0, 3.0)
    r_eff_min: float = 0.08
    r_eff_max: float = 4.0
    n_grid: int = 80
    n_q: int = 40

    @property
    def slug(self) -> str:
        return f"fig8-free-energy-ng{self.n_grid}-nq{self.n_q}"


class SofteningTask(CavityFerroTask):
    """Fig. 14 (fig10.pdf): Self-consistently softened RTM_0(q) at r = -45."""

    r: float = -45.0
    U: float = 1.0
    g: float = 3.5
    omega_p: float = 5.0
    lambda_c: float = 100.0
    unit_cell_volume: float = ASHIDA_UNIT_CELL_VOLUME
    d_values: tuple[float, ...] = (4.0, 3.0, 2.0, 1.0)
    q_max: float = 7.0
    n_q_disp: int = 201
    n_q_quad: int = 40

    @property
    def slug(self) -> str:
        return f"fig14-softening-r{int(self.r)}-nq{self.n_q_quad}"


class TaskConfig(Config):
    """Single cached experiment configuration for `cache_or_run`."""

    task: CavityFerroTask
    resources: Resources = Resources()


class SuiteConfig(Config):
    """Top-level CLI configuration for `reproduce_2003_13695.py`."""

    suite: Literal["all", "dispersion", "variational", "plot"] = "all"
    force: bool = False
    resources: Resources = Resources()


# ---------------------------------------------------------------------------
# CSV utilities
# ---------------------------------------------------------------------------


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path, str_cols: set[str] | None = None) -> list[dict[str, Any]]:
    str_cols = str_cols or set()
    rows: list[dict[str, Any]] = []
    with path.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows.append(
                {
                    k: (v if k in str_cols else (float(v) if v != "" else float("nan")))
                    for k, v in row.items()
                }
            )
    return rows


# ---------------------------------------------------------------------------
# Task runners (pure JAX float64 via gaussianx.models.cavity_ferroelectric)
# ---------------------------------------------------------------------------


def _run_fig4_bulk(task: BulkDispersionTask) -> dict[str, Any]:
    t0 = time.perf_counter()
    p = cf.ashida_default_params(r=1.0, g=task.g)
    ks = jnp.linspace(0.0, task.k_max, task.n_k)
    disp = cf.bulk_polariton_dispersion(p, ks, omega_eff=1.0)
    rows = [
        {
            "k": float(ks[i]),
            "omega_lower": float(disp.lower[i]),
            "omega_upper": float(disp.upper[i]),
            "omega_longitudinal": float(disp.longitudinal[i]),
        }
        for i in range(task.n_k)
    ]
    return {"rows": rows, "wall_s": time.perf_counter() - t0}


def _run_fig6_bands(task: CavityBandsTask) -> dict[str, Any]:
    t0 = time.perf_counter()
    p = cf.ashida_default_params(r=1.0, g=task.g, omega_p=task.omega_p)
    qs = jnp.linspace(0.02, task.q_max, task.n_q)
    bands = cf.cavity_band_structure(
        p, qs, L_cavity=task.d, omega_eff=1.0, n_res_per_parity=task.n_res_per_parity
    )
    rows: list[dict[str, Any]] = []
    for i in range(task.n_q):
        rows.append(
            {
                "q": float(qs[i]),
                "rtm0": float(bands.rtm_even[0, i]),
                "rtm2": float(bands.rtm_even[1, i]),
                "rtm4": float(bands.rtm_even[2, i]),
                "rtm1": float(bands.rtm_odd[0, i]),
                "rtm3": float(bands.rtm_odd[1, i]),
                "rtm5": float(bands.rtm_odd[2, i]),
                "rte0": float(bands.rte_even[0, i]),
                "rte2": float(bands.rte_even[1, i]),
                "rte4": float(bands.rte_even[2, i]),
                "rte1": float(bands.rte_odd[0, i]),
                "rte3": float(bands.rte_odd[1, i]),
                "rte5": float(bands.rte_odd[2, i]),
                "as1": float(bands.as1[i]),
                "ss": float(bands.ss[i]),
                "as2": float(bands.as2[i]),
                "tm1": float(bands.tm1[i]),
                "tm2": float(bands.tm2[i]),
                "te0": float(bands.te0[i]),
                "te1": float(bands.te1[i]),
                "longitudinal": float(bands.longitudinal[i]),
                "bulk_lower": float(bands.bulk_lower[i]),
                "bulk_upper": float(bands.bulk_upper[i]),
            }
        )
    return {"rows": rows, "wall_s": time.perf_counter() - t0}


def _run_fig7_loss(task: CavityLossTask) -> dict[str, Any]:
    t0 = time.perf_counter()
    p = cf.ashida_default_params(r=1.0, g=task.g, omega_p=task.omega_p)
    gammas = jnp.linspace(0.0, 1.0, task.n_gamma)

    @jax.jit
    def _sweep_omega(om_val: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        w0 = cf.cavity_loss_self_energy(p, omega_bare=om_val, gamma=0.0, L_cavity=task.d).omega_lossless

        def _step(w_prev, gam):
            res = cf.cavity_loss_self_energy(
                p, omega_bare=om_val, gamma=gam, L_cavity=task.d, w_init=w_prev
            )
            return res.omega, (res.omega, res.residual)

        _, (w_seq, res_seq) = jax.lax.scan(_step, w0.astype(jnp.complex128), gammas)
        return w_seq, res_seq, w0

    rows: list[dict[str, Any]] = []
    gammas_np = np.asarray(gammas, dtype=float)
    for om in task.omegas:
        w_seq, res_seq, w0 = _sweep_omega(jnp.asarray(om))
        w_np = np.asarray(w_seq, dtype=complex)
        r_np = np.asarray(res_seq, dtype=float)
        w0_f = float(w0)
        for i in range(task.n_gamma):
            rows.append(
                {
                    "omega_bare": float(om),
                    "gamma": float(gammas_np[i]),
                    "re_omega": float(w_np[i].real),
                    "im_omega": float(w_np[i].imag),
                    "omega_lossless": w0_f,
                    "residual": float(r_np[i]),
                }
            )
    return {"rows": rows, "wall_s": time.perf_counter() - t0}


def _run_fig9_10_profiles(task: ModeProfilesTask) -> dict[str, Any]:
    t0 = time.perf_counter()
    p = cf.ashida_default_params(r=1.0, g=task.g, omega_p=task.omega_p)
    qs = jnp.array([task.q_low, task.q_high])
    bands = cf.cavity_band_structure(p, qs, L_cavity=task.d, omega_eff=1.0, n_res_per_parity=3)
    zs = jnp.linspace(-2.0 * task.d, 2.0 * task.d, task.n_z)

    tm_specs = [
        ("TM2", bands.tm2, 1),
        ("TM1", bands.tm1, -1),
        ("SS", bands.ss, 1),
        ("AS2", bands.as2, -1),
        ("AS1", bands.as1, -1),
        ("RTM5", bands.rtm_odd[2], -1),
        ("RTM4", bands.rtm_even[2], 1),
        ("RTM3", bands.rtm_odd[1], -1),
        ("RTM2", bands.rtm_even[1], 1),
        ("RTM1", bands.rtm_odd[0], -1),
    ]
    tm_rows: list[dict[str, Any]] = []
    for q_idx, q_tag, q_val in ((0, "low", task.q_low), (1, "high", task.q_high)):
        for name, w_arr, parity in tm_specs:
            w_val = float(w_arr[q_idx])
            ux, iuz = cf.cavity_mode_profile(
                zs, w_val, q_val, task.d, 1.0, task.g, task.omega_p, pol="TM", parity=parity
            )
            # Match visual orientation of published figapp1.pdf (overall phase is arbitrary)
            ux_np = np.asarray(ux, dtype=float)
            iuz_np = np.asarray(iuz, dtype=float)
            mid = len(ux_np) // 2
            if name in ("SS", "RTM3", "RTM5") and ux_np[mid + 25] < 0:
                ux_np, iuz_np = -ux_np, -iuz_np
            elif name == "RTM1":
                if (q_tag == "low" and ux_np[mid + 25] < 0) or (q_tag == "high" and iuz_np[mid] < 0):
                    ux_np, iuz_np = -ux_np, -iuz_np
            elif name == "RTM2" and ux_np[mid] > 0:
                ux_np, iuz_np = -ux_np, -iuz_np
            elif name == "RTM4" and ux_np[mid] < 0:
                ux_np, iuz_np = -ux_np, -iuz_np
            elif name in ("AS1", "AS2") and iuz_np[mid] < 0:
                ux_np, iuz_np = -ux_np, -iuz_np
            elif name == "TM2" and iuz_np[-10] < 0:
                ux_np, iuz_np = -ux_np, -iuz_np
            elif name == "TM1":
                if (q_tag == "low" and ux_np[mid + 60] < 0) or (q_tag == "high" and iuz_np[mid] < 0):
                    ux_np, iuz_np = -ux_np, -iuz_np

            for i in range(task.n_z):
                tm_rows.append(
                    {
                        "q_tag": q_tag,
                        "q": float(q_val),
                        "mode": name,
                        "omega": w_val,
                        "z": float(zs[i]),
                        "ux": float(ux_np[i]),
                        "iuz": float(iuz_np[i]),
                    }
                )

    te_specs = [
        ("TE1", bands.te1, -1),
        ("TE0", bands.te0, 1),
        ("RTE5", bands.rte_odd[2], -1),
        ("RTE4", bands.rte_even[2], 1),
        ("RTE3", bands.rte_odd[1], -1),
        ("RTE2", bands.rte_even[1], 1),
        ("RTE1", bands.rte_odd[0], -1),
        ("RTE0", bands.rte_even[0], 1),
    ]
    te_rows: list[dict[str, Any]] = []
    for name, w_arr, parity in te_specs:
        w_val = float(w_arr[0])
        uy, _ = cf.cavity_mode_profile(
            zs, w_val, task.q_low, task.d, 1.0, task.g, task.omega_p, pol="TE", parity=parity
        )
        uy_np = np.asarray(uy, dtype=float)
        if name in ("TE0", "RTE0", "RTE4") and uy_np[len(uy_np) // 2] < 0:
            uy_np = -uy_np
        elif name == "RTE2" and uy_np[len(uy_np) // 2] > 0:
            uy_np = -uy_np
        elif name in ("TE1", "RTE1", "RTE5") and uy_np[len(uy_np) // 2 + 25] < 0:
            uy_np = -uy_np
        elif name == "RTE3" and uy_np[len(uy_np) // 2 + 25] > 0:
            uy_np = -uy_np
        for i in range(task.n_z):
            te_rows.append(
                {
                    "q": float(task.q_low),
                    "mode": name,
                    "omega": w_val,
                    "z": float(zs[i]),
                    "uy": float(uy_np[i]),
                }
            )

    return {"tm_rows": tm_rows, "te_rows": te_rows, "wall_s": time.perf_counter() - t0}


def _run_fig11_rtm0_fields(task: RTM0FieldsTask) -> dict[str, Any]:
    t0 = time.perf_counter()
    p = cf.ashida_default_params(r=1.0, g=task.g, omega_p=task.omega_p)
    qs = jnp.array([task.q_low, task.q_high])
    rtm0_w = cf.cavity_polariton_dispersion(
        p, qs, n_z=0, omega_eff=1.0, L_cavity=task.d, pol="TM", parity=1
    ).lower

    zs_1d = jnp.linspace(-2.0 * task.d, 2.0 * task.d, task.n_z_1d)
    qx_1d = jnp.linspace(-2.0 * jnp.pi, 2.0 * jnp.pi, task.n_x)
    z_2d = jnp.linspace(-1.0 * task.d, 1.0 * task.d, task.n_z_2d)

    rows_1d: list[dict[str, Any]] = []
    maps_2d: dict[str, dict[str, Any]] = {}
    for idx, (tag, q_val) in enumerate((("low", task.q_low), ("high", task.q_high))):
        w_val = float(rtm0_w[idx])
        ux, iuz = cf.cavity_mode_profile(
            zs_1d, w_val, q_val, task.d, 1.0, task.g, task.omega_p, pol="TM", parity=1
        )
        sign = -1.0 if float(ux[task.n_z_1d // 2]) < 0.0 else 1.0
        ux_np = sign * np.asarray(ux, dtype=float)
        iuz_np = sign * np.asarray(iuz, dtype=float)
        for i in range(task.n_z_1d):
            rows_1d.append(
                {
                    "q_tag": tag,
                    "q": float(q_val),
                    "omega": w_val,
                    "z": float(zs_1d[i]),
                    "ux": float(ux_np[i]),
                    "iuz": float(iuz_np[i]),
                }
            )

        X_qx, Z_2d = jnp.meshgrid(qx_1d, z_2d)
        Ex, Ez = cf.cavity_electric_field_2d(
            X_qx / q_val, Z_2d, w_val, q_val, task.d, 1.0, task.g, task.omega_p, parity=1
        )
        maps_2d[tag] = {
            "q": float(q_val),
            "omega": w_val,
            "qx": np.asarray(qx_1d, dtype=float).tolist(),
            "z": np.asarray(z_2d, dtype=float).tolist(),
            "Ex": (sign * np.asarray(Ex, dtype=float)).tolist(),
            "Ez": (sign * np.asarray(Ez, dtype=float)).tolist(),
        }

    return {"rows_1d": rows_1d, "maps_2d": maps_2d, "wall_s": time.perf_counter() - t0}


def _run_fig12_roton(task: RotonDispersionTask) -> dict[str, Any]:
    t0 = time.perf_counter()
    qs = jnp.linspace(0.05, task.q_max, task.n_q)
    rows: list[dict[str, Any]] = []
    minima: list[dict[str, Any]] = []
    for g_val in task.g_values:
        p = cf.ashida_default_params(r=1.0, g=g_val, omega_p=task.omega_p)
        w_rtm0 = np.asarray(
            cf.cavity_polariton_dispersion(
                p, qs, n_z=0, omega_eff=1.0, L_cavity=task.d, pol="TM", parity=1
            ).lower,
            dtype=float,
        )
        i_min = int(np.argmin(w_rtm0))
        minima.append(
            {
                "g": float(g_val),
                "q_min": float(qs[i_min]),
                "omega_min": float(w_rtm0[i_min]),
                "omega_q0": float(w_rtm0[0]),
            }
        )
        for i in range(task.n_q):
            rows.append({"g": float(g_val), "q": float(qs[i]), "omega": float(w_rtm0[i])})
    return {"rows": rows, "minima": minima, "wall_s": time.perf_counter() - t0}


def _run_fig3_8_phase(task: PhaseDiagramTask) -> dict[str, Any]:
    t0 = time.perf_counter()
    phase_rows: list[dict[str, Any]] = []
    for U_val in task.U_values:
        p = cf.ashida_default_params(
            r=-1.0,
            U=U_val,
            g=task.g,
            omega_p=task.omega_p,
            lambda_c=task.lambda_c,
            unit_cell_volume=task.unit_cell_volume,
            n_q=task.n_q,
        )
        rc_bulk = float(
            cf.find_critical_tuning(
                p, T=1.0, L_cavity=None, r_eff_threshold=task.r_eff_threshold
            ).r_c
        )
        phase_rows.append(
            {
                "U": float(U_val),
                "d": float("inf"),
                "is_marker": 0,
                "r_c": rc_bulk,
                "r_c_bulk": rc_bulk,
            }
        )
        d_all = sorted(set(task.d_curve) | set(task.d_markers))
        marker_set = set(task.d_markers)
        for d_val in d_all:
            rc_d = float(
                cf.find_critical_tuning(
                    p, T=1.0, L_cavity=d_val, r_eff_threshold=task.r_eff_threshold
                ).r_c
            )
            phase_rows.append(
                {
                    "U": float(U_val),
                    "d": float(d_val),
                    "is_marker": 1 if d_val in marker_set else 0,
                    "r_c": rc_d,
                    "r_c_bulk": rc_bulk,
                }
            )

    wp_rows: list[dict[str, Any]] = []
    for wp_val in task.wp_inset:
        pw = cf.ashida_default_params(
            r=-1.0,
            U=1.0,
            g=task.g,
            omega_p=wp_val,
            lambda_c=task.lambda_c,
            unit_cell_volume=task.unit_cell_volume,
            n_q=task.n_q,
        )
        rc_wp = float(
            cf.find_critical_tuning(
                pw, T=1.0, L_cavity=1.0, r_eff_threshold=task.r_eff_threshold
            ).r_c
        )
        wp_rows.append({"d": 1.0, "omega_p": float(wp_val), "r_c": rc_wp})

    return {
        "phase_rows": phase_rows,
        "wp_rows": wp_rows,
        "wall_s": time.perf_counter() - t0,
    }


def _run_fig8_free_energy(task: FreeEnergyLandscapeTask) -> dict[str, Any]:
    t0 = time.perf_counter()
    # Log-spaced + linear hybrid grid to resolve both small-r_eff bowls and large-r_eff tails
    r_grid = np.unique(
        np.concatenate(
            [
                np.geomspace(task.r_eff_min, 1.5, task.n_grid // 2),
                np.linspace(1.5, task.r_eff_max, task.n_grid - task.n_grid // 2 + 1),
            ]
        )
    )
    r_grid_j = jnp.asarray(r_grid)
    rows: list[dict[str, Any]] = []
    minima: list[dict[str, Any]] = []

    for r_val in task.r_values:
        p = cf.ashida_default_params(
            r=r_val,
            U=task.U,
            g=task.g,
            omega_p=task.omega_p,
            lambda_c=task.lambda_c,
            unit_cell_volume=task.unit_cell_volume,
            n_q=task.n_q,
        )
        for label, L_cav in [("d=1", 1.0), ("d=3", 3.0), ("bulk", None)]:
            st = cf.solve_ferroelectric_self_consistent(p, T=1.0, L_cavity=L_cav)
            # Subtract r_eff-independent UV zero-point offset f0(r_ref=1.0) so
            # curves directly reveal the renormalized Landau free-energy well.
            if L_cav is None:
                f0_ref, _ = cf._bulk_f0_and_sigma2(p, jnp.asarray(1.0), jnp.asarray(1.0))
            else:
                f0_ref, _ = cf._cavity_sigma2_integrand(
                    p, jnp.asarray(1.0), jnp.asarray(1.0), jnp.asarray(L_cav)
                )
            f0_ref_f = float(f0_ref)
            fv_vals = np.asarray(
                jax.vmap(lambda re: cf.variational_free_energy(p, re, 0.0, 1.0, L_cav))(
                    r_grid_j
                ),
                dtype=float,
            )
            dfv = fv_vals - f0_ref_f
            minima.append(
                {
                    "r": float(r_val),
                    "geometry": label,
                    "r_eff_star": float(st.r_eff),
                    "omega_eff_star": float(st.omega_eff),
                    "delta_Fv_min": float(st.free_energy) - f0_ref_f,
                    "residual": float(st.residual),
                }
            )
            for i in range(len(r_grid)):
                rows.append(
                    {
                        "r": float(r_val),
                        "geometry": label,
                        "r_eff": float(r_grid[i]),
                        "delta_Fv": float(dfv[i]),
                    }
                )
    return {"rows": rows, "minima": minima, "wall_s": time.perf_counter() - t0}


def _run_fig14_softening(task: SofteningTask) -> dict[str, Any]:
    t0 = time.perf_counter()
    p = cf.ashida_default_params(
        r=task.r,
        U=task.U,
        g=task.g,
        omega_p=task.omega_p,
        lambda_c=task.lambda_c,
        unit_cell_volume=task.unit_cell_volume,
        n_q=task.n_q_quad,
    )
    st_bulk = cf.solve_ferroelectric_self_consistent(p, T=1.0, L_cavity=None)
    om_bulk = float(st_bulk.omega_eff)
    qs = jnp.linspace(0.05, task.q_max, task.n_q_disp)
    rows: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = [
        {"geometry": "bulk", "d": float("inf"), "omega_eff_star": om_bulk}
    ]
    for d_val in task.d_values:
        st = cf.solve_ferroelectric_self_consistent(p, T=1.0, L_cavity=d_val)
        om_star = float(st.omega_eff)
        w_rtm0 = np.asarray(
            cf.cavity_polariton_dispersion(
                p, qs, n_z=0, omega_eff=om_star, L_cavity=d_val, pol="TM", parity=1
            ).lower,
            dtype=float,
        )
        summary.append(
            {
                "geometry": f"d={int(d_val)}",
                "d": float(d_val),
                "omega_eff_star": om_star,
                "rtm0_q0": float(w_rtm0[0]),
                "rtm0_q7": float(w_rtm0[-1]),
            }
        )
        for i in range(task.n_q_disp):
            rows.append(
                {
                    "d": float(d_val),
                    "omega_eff_star": om_star,
                    "omega_eff_bulk": om_bulk,
                    "q": float(qs[i]),
                    "omega_rtm0": float(w_rtm0[i]),
                }
            )
    return {"rows": rows, "summary": summary, "wall_s": time.perf_counter() - t0}


def _execute_task(cfg: TaskConfig) -> dict[str, Any]:
    with jax.enable_x64():
        t = cfg.task
        if isinstance(t, BulkDispersionTask):
            return _run_fig4_bulk(t)
        if isinstance(t, CavityBandsTask):
            return _run_fig6_bands(t)
        if isinstance(t, CavityLossTask):
            return _run_fig7_loss(t)
        if isinstance(t, ModeProfilesTask):
            return _run_fig9_10_profiles(t)
        if isinstance(t, RTM0FieldsTask):
            return _run_fig11_rtm0_fields(t)
        if isinstance(t, RotonDispersionTask):
            return _run_fig12_roton(t)
        if isinstance(t, PhaseDiagramTask):
            return _run_fig3_8_phase(t)
        if isinstance(t, FreeEnergyLandscapeTask):
            return _run_fig8_free_energy(t)
        if isinstance(t, SofteningTask):
            return _run_fig14_softening(t)
        raise TypeError(f"Unsupported task type {type(t).__name__}.")


def _run_cached(task: CavityFerroTask, suite_cfg: SuiteConfig) -> dict[str, Any]:
    tcfg = TaskConfig(task=task, resources=suite_cfg.resources)

    def _compute(run: Any) -> dict[str, Any]:
        payload = _execute_task(tcfg)
        (run.path / "payload.json").write_text(json.dumps(payload), encoding="utf-8")
        return {"wall_s": float(payload["wall_s"])}

    run = cache_or_run(
        tcfg,
        _compute,
        root=RUNS_ROOT,
        slug=task.slug,
        force=suite_cfg.force,
    )
    return json.loads((run.path / "payload.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Strict 1-to-1 Publication Figure Rendering (10 PDFs + 10 220-DPI WebPs)
# ---------------------------------------------------------------------------


def _save_pdf_and_webp(fig: Any, pdf_name: str, webp_name: str) -> None:
    import matplotlib.pyplot as plt
    from docs.scripts.render_figure import render_figure_to_webp

    pdf_path = BENCH_DIR / pdf_name
    webp_path = ASSETS_DIR / webp_name
    plotting.savepdf(fig, pdf_path)
    plt.close(fig)
    render_figure_to_webp(pdf_path, webp_path, dpi=220, max_width=1500)
    print(f"  saved {pdf_path.name} + {webp_path.relative_to(REPO_ROOT)}", flush=True)


def plot_all_figures(fig11_maps: dict[str, Any] | None = None) -> None:
    """Render all 10 strict 1-to-1 publication PDFs and 220-DPI gallery WebPs."""
    import matplotlib.gridspec as gridspec
    import matplotlib.pyplot as plt

    # Load saved CSV datasets
    fig4_rows = _read_csv(BENCH_DIR / "fig4_bulk_dispersion.csv")
    fig6_rows = _read_csv(BENCH_DIR / "fig6_cavity_bands.csv")
    fig7_rows = _read_csv(BENCH_DIR / "fig7_cavity_loss.csv")
    fig9_rows = _read_csv(BENCH_DIR / "fig9_tm_profiles.csv", str_cols={"q_tag", "mode"})
    fig10_rows = _read_csv(BENCH_DIR / "fig10_te_profiles.csv", str_cols={"mode"})
    fig11_1d_rows = _read_csv(BENCH_DIR / "fig11_rtm0_1d.csv", str_cols={"q_tag"})
    fig12_rows = _read_csv(BENCH_DIR / "fig12_roton.csv")
    phase_rows = _read_csv(BENCH_DIR / "fig3_8_phase_diagram.csv")
    wp_rows = _read_csv(BENCH_DIR / "fig3_wp_inset.csv")
    fv_rows = _read_csv(BENCH_DIR / "fig8_free_energy.csv", str_cols={"geometry"})
    fig14_rows = _read_csv(BENCH_DIR / "fig14_softening.csv")

    if fig11_maps is None:
        with jax.enable_x64():
            fig11_maps = _run_fig11_rtm0_fields(RTM0FieldsTask())["maps_2d"]

    # ------------------------------------------------------------------
    # 1. Fig. 3 — Bulk vs. cavity dispersions & (r, d) / (r, omega_p) phase diagram
    # ------------------------------------------------------------------
    with plotting.style():
        fig = plt.figure(figsize=(6.4, 7.6), constrained_layout=False)
        gs = gridspec.GridSpec(
            2, 2, height_ratios=[1.0, 2.05], hspace=0.25, wspace=0.22,
            left=0.11, right=0.97, top=0.95, bottom=0.07, figure=fig,
        )
        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1])
        ax_c = fig.add_subplot(gs[1, :])

        # (a) Bulk phonon-polariton dispersion
        ks = np.array([r["k"] for r in fig4_rows])
        w_lo = np.array([r["omega_lower"] for r in fig4_rows])
        w_up = np.array([r["omega_upper"] for r in fig4_rows])
        ax_a.plot(ks, w_lo, "-", color=plotting.INK, lw=1.4)
        ax_a.plot(ks, w_up, "-", color=plotting.INK, lw=1.4)
        ax_a.axhline(1.0, color=plotting.GRAY, ls="--", lw=0.85)
        ax_a.plot(ks, ks, ":", color=plotting.GRAY, lw=0.85)
        ax_a.set_xlim(0.0, 5.5)
        ax_a.set_ylim(0.0, 6.2)
        ax_a.set_yticks([1.0])
        ax_a.set_yticklabels([r"$\Omega$"])
        ax_a.set_xticks([])
        ax_a.set_xlabel(r"$k$")
        ax_a.set_ylabel(r"$\omega$")
        ax_a.set_title("(a) Bulk", fontsize=10.0)

        # (b) Cavity configuration: upper SS + softened RTM_0
        qs = np.array([r["q"] for r in fig6_rows])
        w_ss = np.array([r["ss"] for r in fig6_rows])
        w_rtm0 = np.array([r["rtm0"] for r in fig6_rows])
        p_soft = cf.ashida_default_params(r=0.09, g=3.5, omega_p=5.0)
        w_rtm0_soft = np.asarray(
            cf.cavity_polariton_dispersion(
                p_soft, jnp.asarray(qs), n_z=0, omega_eff=0.30, L_cavity=1.0, pol="TM", parity=1
            ).lower,
            dtype=float,
        )
        ax_b.plot(qs, w_ss, "-", color=plotting.BLUE, lw=1.4, label=r"$\mathrm{SS}$")
        ax_b.plot(qs, w_rtm0, "--", color=plotting.RUST, lw=1.25, label=r"$\mathrm{RTM}_0$ (bare)")
        ax_b.plot(qs, w_rtm0_soft, "-", color=plotting.RUST, lw=1.45, label=r"$\mathrm{RTM}_0$ (soft)")
        ax_b.axhline(1.0, color=plotting.GRAY, ls="--", lw=0.85)
        ax_b.annotate(
            "",
            xy=(1.2, 0.18),
            xytext=(1.2, 1.02),
            arrowprops={"arrowstyle": "-|>", "color": plotting.INK, "lw": 1.3},
        )
        ax_b.set_xlim(0.0, 5.5)
        ax_b.set_ylim(0.0, 6.2)
        ax_b.set_yticks([])
        ax_b.set_xticks([])
        ax_b.set_xlabel(r"$q$")
        ax_b.set_ylabel(r"$\omega$")
        ax_b.set_title("(b) Cavity configuration", fontsize=10.0)
        ax_b.legend(loc="upper right", fontsize=7.0, frameon=False)

        # (c) Phase diagram (r, d) at U = 1
        u1 = [r for r in phase_rows if abs(r["U"] - 1.0) < 1e-9]
        rc_bulk = [r["r_c"] for r in u1 if not np.isfinite(r["d"])][0]
        curve = sorted([r for r in u1 if np.isfinite(r["d"])], key=lambda x: x["d"])
        markers = [r for r in curve if int(round(r["is_marker"])) == 1]

        d_c = np.array([r["d"] for r in curve])
        r_c = np.array([r["r_c"] for r in curve])
        d_shade = np.concatenate([[0.0], d_c, [5.7]])
        r_shade = np.concatenate([[r_c[0]], r_c, [r_c[-1]]])
        ax_c.fill_betweenx(d_shade, -255.0, r_shade, color=plotting.BLUE, alpha=0.10, lw=0)
        ax_c.fill_betweenx(d_shade, r_shade, 110.0, color=plotting.RUST, alpha=0.07, lw=0)
        ax_c.plot(r_c, d_c, ":", color=plotting.TEAL, lw=1.15, alpha=0.85)
        ax_c.axvline(rc_bulk, color=plotting.INK, ls="--", lw=1.2, label=rf"Bulk $r_c = {rc_bulk:.1f}$")
        ax_c.plot(
            [r["r_c"] for r in markers],
            [r["d"] for r in markers],
            "o",
            color=plotting.TEAL,
            mfc="#8FD3C5",
            mec=plotting.TEAL,
            mew=1.4,
            ms=6.5,
            zorder=5,
            label=r"Cavity ($d = 1\text{–}5$)",
        )
        ax_c.annotate(
            "",
            xy=(-95.0, 1.05),
            xytext=(-95.0, 4.75),
            arrowprops={"arrowstyle": "-|>", "color": plotting.INK, "lw": 1.3},
        )
        ax_c.text(-210.0, 1.3, "FE", fontsize=13, fontweight="bold", color=plotting.INK)
        ax_c.text(28.0, 1.3, "PE", fontsize=13, fontweight="bold", color=plotting.INK)
        ax_c.set_xlim(-255.0, 110.0)
        ax_c.set_ylim(0.0, 5.7)
        ax_c.set_xlabel(r"Order tuning parameter $r$")
        ax_c.set_ylabel(r"Dielectric thickness $d$")
        ax_c.set_title(r"(c) Cavity-enhanced ferroelectric phase diagram ($U = 1, \omega_p = 5$)", fontsize=9.8)
        ax_c.legend(loc="lower left", fontsize=7.8, frameon=False)

        # Inset: (r, omega_p) at d = 1
        ax_in = ax_c.inset_axes([0.63, 0.36, 0.33, 0.58])
        wps = np.array([r["omega_p"] for r in wp_rows])
        rcs_wp = np.array([r["r_c"] for r in wp_rows])
        wp_shade = np.concatenate([[3.5], wps, [26.8]])
        rc_wp_shade = np.concatenate([[rcs_wp[0]], rcs_wp, [rcs_wp[-1]]])
        ax_in.fill_betweenx(wp_shade, -100.0, rc_wp_shade, color=plotting.BLUE, alpha=0.10, lw=0)
        ax_in.fill_betweenx(wp_shade, rc_wp_shade, 0.0, color=plotting.RUST, alpha=0.07, lw=0)
        ax_in.plot(rcs_wp, wps, ":", color=plotting.TEAL, lw=1.0)
        ax_in.plot(
            rcs_wp,
            wps,
            "o",
            color=plotting.TEAL,
            mfc="#8FD3C5",
            mec=plotting.TEAL,
            mew=1.2,
            ms=5.2,
            zorder=5,
        )
        ax_in.text(0.08, 0.88, r"$d = 1$", transform=ax_in.transAxes, fontsize=8.5, color=plotting.INK)
        ax_in.set_xlim(-100.0, 0.0)
        ax_in.set_ylim(3.5, 26.8)
        ax_in.set_yticks([5, 10, 15, 20, 25])
        ax_in.set_xlabel(r"$r$", fontsize=8.0)
        ax_in.set_ylabel(r"$\omega_p$", fontsize=8.0)
        ax_in.spines["top"].set_visible(True)
        ax_in.spines["right"].set_visible(True)
        _save_pdf_and_webp(fig, "repro_2003_fig3.pdf", "repro_2003_fig3.webp")

    # ------------------------------------------------------------------
    # 2. Fig. 4 — Bulk phonon-polariton dispersion
    # ------------------------------------------------------------------
    with plotting.style():
        fig, ax = plt.subplots(figsize=(4.4, 4.1))
        ks = np.array([r["k"] for r in fig4_rows])
        ax.plot(ks, [r["omega_upper"] for r in fig4_rows], "-", color=plotting.INK, lw=1.45, label=r"$\omega_{\mathbf{k}\pm}$ (transverse)")
        ax.plot(ks, [r["omega_lower"] for r in fig4_rows], "-", color=plotting.INK, lw=1.45)
        ax.plot(ks, [r["omega_longitudinal"] for r in fig4_rows], "-", color=plotting.BLUE, lw=1.35, label=r"$\Omega^{\parallel} = \sqrt{\Omega^2 + g^2}$")
        ax.axhline(1.0, color=plotting.GRAY, ls="--", lw=0.95, label=r"Bare phonon $\Omega$")
        ax.plot(ks, ks, ":", color=plotting.GRAY, lw=1.0, label=r"Light cone $c k$")
        ax.set_xlim(0.0, 7.0)
        ax.set_ylim(0.0, 7.0)
        ax.set_xlabel(r"$k\;[\Omega / c]$")
        ax.set_ylabel(r"$\omega\;[\Omega]$")
        ax.set_title(r"Bulk phonon–polariton dispersions ($g = 3.5\,\Omega$)", fontsize=9.6)
        ax.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.9, edgecolor="none")
        _save_pdf_and_webp(fig, "repro_2003_fig4.pdf", "repro_2003_fig4.webp")

    # ------------------------------------------------------------------
    # 3. Fig. 6 — 6-panel cavity polariton bands across all (Lambda, P) sectors
    # ------------------------------------------------------------------
    with plotting.style():
        fig, axes = plt.subplots(2, 3, figsize=(10.2, 6.4))
        (a, b, c_ax), (d_ax, e_ax, f_ax) = axes
        qs = np.array([r["q"] for r in fig6_rows])
        b_lo = np.array([r["bulk_lower"] for r in fig6_rows])
        b_up = np.array([r["bulk_upper"] for r in fig6_rows])

        def _plot_bulk_ref(ax_obj: Any, include_up: bool = True) -> None:
            ax_obj.plot(qs, b_lo, ":", color=plotting.INK, lw=0.95)
            if include_up:
                ax_obj.plot(qs, b_up, ":", color=plotting.INK, lw=0.95)

        # (a) (TM, +), (L, ±)
        a.plot(qs, [r["tm2"] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.25)
        a.plot(qs, [r["ss"] for r in fig6_rows], "-", color=plotting.RUST, lw=1.45)
        a.plot(qs, [r["longitudinal"] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.15)
        a.plot(qs, [r["rtm0"] for r in fig6_rows], "-", color=plotting.RUST, lw=1.45)
        a.plot(qs, [r["rtm2"] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.1)
        a.plot(qs, [r["rtm4"] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.0)
        _plot_bulk_ref(a, True)
        a.text(3.3, 5.7, r"$\mathrm{TM}_2$", fontsize=8.5)
        a.text(3.3, 4.45, r"$\mathrm{SS}\;(=\mathrm{TM}_0)$", fontsize=8.5, color=plotting.RUST)
        a.text(3.3, 3.15, r"$\mathrm{L}_\pm$", fontsize=8.5)
        a.text(3.4, 1.25, r"$\mathrm{RTM}_{n\in\mathrm{even}}$", fontsize=8.2)
        a.set_title(r"(a) $(\mathrm{TM}, +),\;(\mathrm{L}, \pm)$", fontsize=9.4)
        a.set_xlim(0.0, 7.0)
        a.set_ylim(0.0, 7.0)
        a.set_xlabel(r"$q\;[\Omega/c]$")
        a.set_ylabel(r"$\omega\;[\Omega]$")

        # (b) (TM, -)
        b.plot(qs, [r["tm1"] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.25)
        b.plot(qs, [r["as2"] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.25)
        b.plot(qs, [r["as1"] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.25)
        for key in ("rtm1", "rtm3", "rtm5"):
            b.plot(qs, [r[key] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.05)
        _plot_bulk_ref(b, True)
        b.text(3.95, 6.20, r"$\mathrm{TM}_1$", fontsize=8.5)
        b.text(4.6, 4.5, r"$\mathrm{AS}_2$", fontsize=8.5)
        b.text(4.3, 1.25, r"$\mathrm{RTM}_{n\in\mathrm{odd}}$", fontsize=8.2)
        b.text(4.6, 0.28, r"$\mathrm{AS}_1$", fontsize=8.5)
        b.set_title(r"(b) $(\mathrm{TM}, -)$", fontsize=9.4)
        b.set_xlim(0.0, 7.0)
        b.set_ylim(0.0, 7.0)
        b.set_xlabel(r"$q\;[\Omega/c]$")
        b.set_ylabel(r"$\omega\;[\Omega]$")

        # (c) (TE, ±)
        c_ax.plot(qs, [r["te1"] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.25)
        c_ax.plot(qs, [r["te0"] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.25)
        for key in ("rte0", "rte1", "rte2", "rte3", "rte4", "rte5"):
            c_ax.plot(qs, [r[key] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.05)
        _plot_bulk_ref(c_ax, True)
        c_ax.text(0.55, 5.45, r"$\mathrm{TE}_1$", fontsize=8.5)
        c_ax.text(0.55, 4.42, r"$\mathrm{TE}_0$", fontsize=8.5)
        c_ax.text(0.55, 1.35, r"$\mathrm{RTE}_n$", fontsize=8.5)
        c_ax.set_title(r"(c) $(\mathrm{TE}, \pm)$", fontsize=9.4)
        c_ax.set_xlim(0.0, 7.0)
        c_ax.set_ylim(0.0, 7.0)
        c_ax.set_xlabel(r"$q\;[\Omega/c]$")
        c_ax.set_ylabel(r"$\omega\;[\Omega]$")

        # (d) Zoom (TM, +), RTM_{n in even}
        d_ax.plot(qs, [r["rtm0"] for r in fig6_rows], "-", color=plotting.RUST, lw=1.55)
        d_ax.plot(qs, [r["rtm2"] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.25)
        d_ax.plot(qs, [r["rtm4"] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.25)
        _plot_bulk_ref(d_ax, False)
        d_ax.text(0.45, 0.925, r"$\mathrm{RTM}_4$", fontsize=8.5)
        d_ax.text(0.45, 0.855, r"$\mathrm{RTM}_2$", fontsize=8.5)
        d_ax.text(0.45, 0.615, r"$\mathrm{RTM}_0$", fontsize=8.5, color=plotting.RUST)
        d_ax.set_title(r"(d) $(\mathrm{TM}, +),\;\mathrm{RTM}_{n\in\mathrm{even}}$", fontsize=9.4)
        d_ax.set_xlim(0.0, 7.0)
        d_ax.set_ylim(0.50, 1.005)
        d_ax.set_xlabel(r"$q\;[\Omega/c]$")
        d_ax.set_ylabel(r"$\omega\;[\Omega]$")

        # (e) Zoom (TM, -), RTM_{n in odd}
        e_ax.plot(qs, [r["rtm1"] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.35)
        e_ax.plot(qs, [r["rtm3"] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.25)
        e_ax.plot(qs, [r["rtm5"] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.25)
        _plot_bulk_ref(e_ax, False)
        e_ax.text(0.45, 0.955, r"$\mathrm{RTM}_5$", fontsize=8.5)
        e_ax.text(0.45, 0.912, r"$\mathrm{RTM}_3$", fontsize=8.5)
        e_ax.text(0.45, 0.768, r"$\mathrm{RTM}_1$", fontsize=8.5)
        e_ax.set_title(r"(e) $(\mathrm{TM}, -),\;\mathrm{RTM}_{n\in\mathrm{odd}}$", fontsize=9.4)
        e_ax.set_xlim(0.0, 7.0)
        e_ax.set_ylim(0.68, 1.02)
        e_ax.set_xlabel(r"$q\;[\Omega/c]$")
        e_ax.set_ylabel(r"$\omega\;[\Omega]$")

        # (f) Zoom (TE, ±), RTE_n
        for key in ("rte0", "rte1", "rte2", "rte3", "rte4", "rte5"):
            f_ax.plot(qs, [r[key] for r in fig6_rows], "-", color=plotting.PLUM, lw=1.25)
        _plot_bulk_ref(f_ax, False)
        f_ax.text(0.35, 0.855, r"$\mathrm{RTE}_2$", fontsize=8.4)
        f_ax.text(0.35, 0.745, r"$\mathrm{RTE}_1$", fontsize=8.4)
        f_ax.text(0.35, 0.498, r"$\mathrm{RTE}_0$", fontsize=8.4)
        f_ax.set_title(r"(f) $(\mathrm{TE}, \pm),\;\mathrm{RTE}_n$", fontsize=9.4)
        f_ax.set_xlim(0.0, 7.0)
        f_ax.set_ylim(0.47, 1.025)
        f_ax.set_xlabel(r"$q\;[\Omega/c]$")
        f_ax.set_ylabel(r"$\omega\;[\Omega]$")

        _save_pdf_and_webp(fig, "repro_2003_fig6.pdf", "repro_2003_fig6.webp")

    # ------------------------------------------------------------------
    # 4. Fig. 7 (fig_app_loss.pdf) — Drude lossy cavity complex RTM_0(q=0)
    # ------------------------------------------------------------------
    with plotting.style():
        fig, (ax_re, ax_im) = plt.subplots(1, 2, figsize=(7.6, 3.6))
        om_styles = [
            (1.0, plotting.BLUE, r"$\Omega = 1$"),
            (0.5, plotting.PLUM, r"$\Omega = 0.5$"),
            (0.1, plotting.TEAL, r"$\Omega = 0.1$"),
            (0.01, plotting.RUST, r"$\Omega = 0.01$"),
        ]
        for om_val, col, lbl in om_styles:
            sub = [r for r in fig7_rows if abs(r["omega_bare"] - om_val) < 1e-9]
            gs_v = [r["gamma"] for r in sub]
            ax_re.plot(gs_v, [r["re_omega"] for r in sub], "-", color=col, lw=1.45, label=lbl)
            ax_im.plot(gs_v, [r["im_omega"] for r in sub], "-", color=col, lw=1.45, label=lbl)

        ax_re.annotate(
            "",
            xy=(0.48, 0.03),
            xytext=(0.70, 0.48),
            arrowprops={"arrowstyle": "-|>", "color": plotting.INK, "lw": 1.25},
        )
        ax_re.text(0.18, 0.42, r"$\Omega$ decrease", fontsize=8.8)
        ax_re.set_xlim(0.0, 1.02)
        ax_re.set_ylim(-0.02, 0.58)
        ax_re.set_xlabel(r"Loss rate $\gamma$")
        ax_re.set_ylabel(r"$\mathrm{Re}[\omega(q=0)]$")
        ax_re.set_title(r"(a) $\mathrm{RTM}_0$ real frequency", fontsize=9.6)
        ax_re.legend(loc="upper right", bbox_to_anchor=(0.99, 0.85), fontsize=7.6, frameon=False)

        ax_im.annotate(
            "",
            xy=(0.76, -0.004),
            xytext=(0.56, -0.055),
            arrowprops={"arrowstyle": "-|>", "color": plotting.INK, "lw": 1.25},
        )
        ax_im.text(0.06, -0.052, r"$\Omega$ decrease", fontsize=8.8)
        ax_im.set_xlim(0.0, 1.02)
        ax_im.set_ylim(-0.082, 0.004)
        ax_im.set_xlabel(r"Loss rate $\gamma$")
        ax_im.set_ylabel(r"$\mathrm{Im}[\omega(q=0)]$")
        ax_im.set_title(r"(b) $\mathrm{RTM}_0$ damping rate", fontsize=9.6)
        _save_pdf_and_webp(fig, "repro_2003_fig7_loss.pdf", "repro_2003_fig7_loss.webp")

    # ------------------------------------------------------------------
    # 5. Fig. 8 (fig9.pdf) — Variational free-energy landscapes & U=1,2,3 phase diagrams
    # ------------------------------------------------------------------
    with plotting.style():
        fig = plt.figure(figsize=(5.4, 9.6))
        outer = gridspec.GridSpec(2, 1, height_ratios=[1.25, 1.0], hspace=0.26, figure=fig)
        gs_a = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=outer[0], hspace=0.10)
        gs_b = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=outer[1], hspace=0.08)

        geom_styles = [
            ("d=1", plotting.RUST, r"$d = 1$"),
            ("d=3", plotting.BLUE, r"$d = 3$"),
            ("bulk", plotting.TEAL, r"Bulk"),
        ]
        for idx, r_val in enumerate((-20.0, -40.0, -60.0)):
            ax = fig.add_subplot(gs_a[idx])
            sub_r = [row for row in fv_rows if abs(row["r"] - r_val) < 1e-9]
            ymins = []
            for g_key, col, lbl in geom_styles:
                sub = [row for row in sub_r if row["geometry"] == g_key]
                xs = np.array([row["r_eff"] for row in sub])
                ys = np.array([row["delta_Fv"] for row in sub])
                ymins.append(float(np.min(ys)))
                ax.plot(xs, ys, "-", color=col, lw=1.4, label=lbl if idx == 0 else None)
                imin = int(np.argmin(ys))
                ax.plot([xs[imin]], [ys[imin]], "o", color=col, ms=3.8, zorder=5)
            y_lo = min(ymins)
            span = max(abs(y_lo) * 0.45, 22.0)
            ax.set_xlim(0.05, 4.0)
            ax.set_ylim(y_lo - 0.10 * span, y_lo + span)
            ax.text(0.81, 0.80, rf"$r = {int(r_val)}$", transform=ax.transAxes, fontsize=9.0)
            if idx == 0:
                ax.set_title(r"(a) Variational free energy $\Delta F_v(r_{\mathrm{eff}})$", fontsize=9.6)
                ax.legend(loc="upper center", ncol=3, fontsize=7.8, frameon=False)
                ax.annotate(
                    r"$d$ decrease",
                    xy=(1.02, y_lo + 0.16 * span),
                    xytext=(2.30, y_lo + 0.62 * span),
                    arrowprops={"arrowstyle": "-|>", "color": plotting.INK, "lw": 1.15},
                    fontsize=8.2,
                )
            if idx == 1:
                ax.set_ylabel(r"$\Delta F_v = F_v - F_0^{\mathrm{ref}}$")
            if idx < 2:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(r"$r_{\mathrm{eff}}$")

        for idx, U_val in enumerate((1.0, 2.0, 3.0)):
            ax = fig.add_subplot(gs_b[idx])
            sub_u = [row for row in phase_rows if abs(row["U"] - U_val) < 1e-9]
            rc_bulk = [row["r_c"] for row in sub_u if not np.isfinite(row["d"])][0]
            curve = sorted([row for row in sub_u if np.isfinite(row["d"])], key=lambda x: x["d"])
            markers = [row for row in curve if int(round(row["is_marker"])) == 1]

            ax.axvline(rc_bulk, color=plotting.INK, ls="--", lw=1.2)
            ax.axvline(0.0, color=plotting.RUST, ls="--", lw=1.0)
            ax.plot([row["r_c"] for row in curve], [row["d"] for row in curve], ":", color=plotting.TEAL, lw=1.2)
            ax.plot(
                [row["r_c"] for row in markers],
                [row["d"] for row in markers],
                "o",
                color=plotting.TEAL,
                mfc="#8FD3C5",
                mec=plotting.TEAL,
                mew=1.2,
                ms=5.2,
                zorder=5,
            )
            fe_x_positions = {1.0: -290.0, 2.0: -385.0, 3.0: -420.0}
            ax.text(0.10, 0.75, rf"$U = {int(U_val)}$", transform=ax.transAxes, fontsize=9.2)
            ax.text(fe_x_positions[U_val], 2.5, "FE", fontsize=9.5, fontweight="bold")
            ax.text(-35.0, 2.5, "PE", fontsize=9.5, fontweight="bold")
            ax.set_xlim(-535.0, 15.0)
            ax.set_ylim(0.0, 5.7)
            ax.set_yticks([0, 1, 2, 3, 4, 5])
            if idx == 0:
                ax.set_title(r"(b) Phase diagrams for $U = 1, 2, 3$ ($\omega_p = 5$)", fontsize=9.6)
            if idx == 1:
                ax.set_ylabel(r"Dielectric thickness $d$")
            if idx < 2:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(r"Order tuning parameter $r$")

        _save_pdf_and_webp(fig, "repro_2003_fig8_variational.pdf", "repro_2003_fig8_variational.webp")

    # ------------------------------------------------------------------
    # 6. Fig. 9 (figapp1.pdf) — TM spatial mode profiles (low q & high q)
    # ------------------------------------------------------------------
    with plotting.style():
        fig, axes = plt.subplots(5, 4, figsize=(11.4, 5.8), sharex=True)
        col_specs = [
            ("low", ["TM2", "TM1", "SS", "AS2", "AS1"], r"low $q = 0.1$"),
            ("high", ["TM2", "TM1", "SS", "AS2", "AS1"], r"high $q = 7$"),
            ("low", ["RTM5", "RTM4", "RTM3", "RTM2", "RTM1"], r"low $q = 0.1$"),
            ("high", ["RTM5", "RTM4", "RTM3", "RTM2", "RTM1"], r"high $q = 7$"),
        ]
        pretty_tm = {
            "TM2": r"$\mathrm{TM}_2$",
            "TM1": r"$\mathrm{TM}_1$",
            "SS": r"$\mathrm{SS}\;(=\mathrm{TM}_0)$",
            "AS2": r"$\mathrm{AS}_2$",
            "AS1": r"$\mathrm{AS}_1$",
            "RTM5": r"$\mathrm{RTM}_5$",
            "RTM4": r"$\mathrm{RTM}_4$",
            "RTM3": r"$\mathrm{RTM}_3$",
            "RTM2": r"$\mathrm{RTM}_2$",
            "RTM1": r"$\mathrm{RTM}_1$",
        }
        for col_i, (q_tag, modes, col_title) in enumerate(col_specs):
            for row_i, m_name in enumerate(modes):
                ax = axes[row_i, col_i]
                sub = [r for r in fig9_rows if r["q_tag"] == q_tag and r["mode"] == m_name]
                zs = np.array([r["z"] for r in sub])
                ux = np.array([r["ux"] for r in sub])
                iuz = np.array([r["iuz"] for r in sub])
                # Break iuz across interfaces z = ±0.5 where Ez jumps across dielectric step
                mask_l = zs < -0.5
                mask_c = (zs >= -0.5) & (zs <= 0.5)
                mask_r = zs > 0.5
                ax.axhline(0.0, color=plotting.GRAY, lw=0.5, alpha=0.55)
                ax.axvline(-0.5, color=plotting.INK, ls="--", lw=0.75)
                ax.axvline(0.5, color=plotting.INK, ls="--", lw=0.75)
                ax.plot(zs, ux, "-", color=plotting.RUST, lw=1.15, label="in-plane" if row_i == 0 else None)
                ax.plot(zs[mask_l], iuz[mask_l], "-", color=plotting.BLUE, lw=1.05, label="out-of-plane" if row_i == 0 else None)
                ax.plot(zs[mask_c], iuz[mask_c], "-", color=plotting.BLUE, lw=1.05)
                ax.plot(zs[mask_r], iuz[mask_r], "-", color=plotting.BLUE, lw=1.05)
                ax.set_xlim(-2.0, 2.0)
                ax.set_yticks([])
                lbl_y = 0.72 if (m_name in ("RTM5", "RTM4", "RTM3", "RTM2", "RTM1") or (m_name == "SS" and q_tag == "low")) else 0.12
                ax.text(
                    0.96,
                    lbl_y,
                    pretty_tm[m_name],
                    transform=ax.transAxes,
                    ha="right",
                    fontsize=7.6,
                )
                if row_i == 0:
                    ax.set_title(col_title, fontsize=9.2)
                    ax.legend(loc="upper left", fontsize=6.4, handlelength=1.1, frameon=False)
                if row_i == 2 and col_i == 0:
                    ax.set_ylabel("field [a.u.]")
                if row_i == 4:
                    ax.set_xlabel(r"$z\;[d]$")
        _save_pdf_and_webp(fig, "repro_2003_fig9_tm_profiles.pdf", "repro_2003_fig9_tm_profiles.webp")

    # ------------------------------------------------------------------
    # 7. Fig. 10 (figapp2.pdf) — TE spatial mode profiles (low q = 0.1)
    # ------------------------------------------------------------------
    with plotting.style():
        fig, axes = plt.subplots(4, 2, figsize=(7.6, 5.2), sharex=True)
        te_cols = [
            ["TE1", "TE0", "RTE5", "RTE4"],
            ["RTE3", "RTE2", "RTE1", "RTE0"],
        ]
        pretty_te = {
            "TE1": r"$\mathrm{TE}_1$",
            "TE0": r"$\mathrm{TE}_0$",
            "RTE5": r"$\mathrm{RTE}_5$",
            "RTE4": r"$\mathrm{RTE}_4$",
            "RTE3": r"$\mathrm{RTE}_3$",
            "RTE2": r"$\mathrm{RTE}_2$",
            "RTE1": r"$\mathrm{RTE}_1$",
            "RTE0": r"$\mathrm{RTE}_0$",
        }
        for col_i, modes in enumerate(te_cols):
            for row_i, m_name in enumerate(modes):
                ax = axes[row_i, col_i]
                sub = [r for r in fig10_rows if r["mode"] == m_name]
                zs = np.array([r["z"] for r in sub])
                uy = np.array([r["uy"] for r in sub])
                ax.axhline(0.0, color=plotting.GRAY, lw=0.5, alpha=0.55)
                ax.axvline(-0.5, color=plotting.INK, ls="--", lw=0.75)
                ax.axvline(0.5, color=plotting.INK, ls="--", lw=0.75)
                ax.plot(zs, uy, "-", color=plotting.RUST, lw=1.25, label="in-plane" if row_i == 0 else None)
                ax.set_xlim(-2.0, 2.0)
                ax.set_yticks([])
                lbl_y_te = 0.16 if m_name == "TE1" else 0.72
                ax.text(0.95, lbl_y_te, pretty_te[m_name], transform=ax.transAxes, ha="right", fontsize=8.4)
                if row_i == 0:
                    ax.legend(loc="upper left", fontsize=7.4, frameon=False)
                if row_i == 1 and col_i == 0:
                    ax.set_ylabel("field [a.u.]")
                if row_i == 3:
                    ax.set_xlabel(r"$z\;[d]$")
        fig.suptitle(r"TE mode spatial profiles ($q = 0.1\,\Omega/c, d = c/\Omega$)", fontsize=10.0)
        _save_pdf_and_webp(fig, "repro_2003_fig10_te_profiles.pdf", "repro_2003_fig10_te_profiles.webp")

    # ------------------------------------------------------------------
    # 8. Fig. 11 (fig7.pdf) — RTM_0 2D electric flux maps & 1D profiles
    # ------------------------------------------------------------------
    with plotting.style():
        fig = plt.figure(figsize=(9.4, 5.4), constrained_layout=False)
        gs = gridspec.GridSpec(
            2, 2, height_ratios=[2.1, 1.0], hspace=0.32, wspace=0.38,
            left=0.07, right=0.93, top=0.93, bottom=0.10, figure=fig,
        )
        for col_i, (tag, title_2d, lbl_1d) in enumerate(
            (
                ("low", r"(a) $\mathrm{RTM}_0$ low $q = 0.1$", "(c)"),
                ("high", r"(b) $\mathrm{RTM}_0$ high $q = 7$", "(d)"),
            )
        ):
            ax_2d = fig.add_subplot(gs[0, col_i])
            m = fig11_maps[tag]
            qx = np.asarray(m["qx"], dtype=float)
            z_arr = np.asarray(m["z"], dtype=float)
            Ex = np.asarray(m["Ex"], dtype=float)
            Ez = np.asarray(m["Ez"], dtype=float)
            # Use shared signed color map anchored at zero for out-of-plane E_z
            sc = plotting.signed_colors()
            im = ax_2d.pcolormesh(qx, z_arr, Ez, shading="gouraud", **sc)
            ax_2d.streamplot(
                qx,
                z_arr,
                Ex,
                Ez,
                color=plotting.INK,
                linewidth=0.8,
                density=0.95,
                arrowsize=0.8,
            )
            ax_2d.axhline(0.5, color=plotting.INK, lw=2.6)
            ax_2d.axhline(-0.5, color=plotting.INK, lw=2.6)
            ax_2d.set_xlim(-2.0 * np.pi, 2.0 * np.pi)
            ax_2d.set_ylim(-1.0, 1.0)
            ax_2d.set_xlabel(r"$x\;[1/q]$")
            ax_2d.set_ylabel(r"$z\;[d]$")
            ax_2d.set_title(title_2d, fontsize=9.8)
            cbar = fig.colorbar(im, ax=ax_2d, fraction=0.042, pad=0.02)
            cbar.ax.tick_params(labelsize=7.0)
            cbar.set_label(r"$E_z$", fontsize=8.0)

            ax_1d = fig.add_subplot(gs[1, col_i])
            sub = [r for r in fig11_1d_rows if r["q_tag"] == tag]
            zs = np.array([r["z"] for r in sub])
            ux = np.array([r["ux"] for r in sub])
            iuz = np.array([r["iuz"] for r in sub])
            mask_l = zs < -0.5
            mask_c = (zs >= -0.5) & (zs <= 0.5)
            mask_r = zs > 0.5
            ax_1d.axhline(0.0, color=plotting.GRAY, lw=0.5, alpha=0.55)
            ax_1d.axvline(-0.5, color=plotting.INK, ls="--", lw=0.8)
            ax_1d.axvline(0.5, color=plotting.INK, ls="--", lw=0.8)
            ax_1d.plot(zs, ux, "-", color=plotting.RUST, lw=1.35, label="in-plane")
            ax_1d.plot(zs[mask_l], iuz[mask_l], "-", color=plotting.BLUE, lw=1.2, label="out-of-plane")
            ax_1d.plot(zs[mask_c], iuz[mask_c], "-", color=plotting.BLUE, lw=1.2)
            ax_1d.plot(zs[mask_r], iuz[mask_r], "-", color=plotting.BLUE, lw=1.2)
            ax_1d.set_xlim(-2.0, 2.0)
            ax_1d.set_yticks([])
            ax_1d.set_xlabel(r"$z\;[d]$")
            if col_i == 0:
                ax_1d.set_ylabel("field [a.u.]")
            ax_1d.set_title(f"{lbl_1d} 1D spatial profile", fontsize=9.2)
            ax_1d.legend(loc="upper left" if col_i == 0 else "lower left", fontsize=7.2, frameon=False)
        _save_pdf_and_webp(fig, "repro_2003_fig11_rtm0_fields.pdf", "repro_2003_fig11_rtm0_fields.webp")

    # ------------------------------------------------------------------
    # 9. Fig. 12 (fig8.pdf) — RTM_0 roton dispersion at omega_p = 2
    # ------------------------------------------------------------------
    with plotting.style():
        fig, axes = plt.subplots(3, 1, figsize=(4.6, 5.8), sharex=True)
        for idx, g_val in enumerate((0.5, 1.5, 4.0)):
            ax = axes[idx]
            sub = [r for r in fig12_rows if abs(r["g"] - g_val) < 1e-9]
            qs = np.array([r["q"] for r in sub])
            ws = np.array([r["omega"] for r in sub])
            i_min = int(np.argmin(ws))
            ax.plot(qs, ws, "-", color=plotting.PLUM, lw=1.55)
            ax.plot([qs[i_min]], [ws[i_min]], "o", color=plotting.RUST, ms=4.5, zorder=5)
            span = float(np.max(ws) - np.min(ws))
            ax.annotate(
                rf"$q^* = {qs[i_min]:.2f},\;\omega_{{\min}} = {ws[i_min]:.4f}$",
                xy=(qs[i_min], ws[i_min]),
                xytext=(max(qs[i_min] + 1.15, 2.55), ws[i_min] + 0.03 * span),
                arrowprops={"arrowstyle": "->", "color": plotting.GRAY, "lw": 0.9},
                fontsize=7.8,
                color=plotting.INK,
                ha="left",
                va="bottom",
            )
            g_str = f"{g_val:g}"
            ax.text(0.06, 0.80, rf"$g / \Omega = {g_str}$", transform=ax.transAxes, fontsize=9.2)
            ax.set_xlim(0.0, 5.0)
            if idx == 0:
                ax.set_title(r"$\mathrm{RTM}_0$ roton dispersion ($d = c/\Omega, \omega_p = 2\,\Omega$)", fontsize=9.4)
            if idx == 1:
                ax.set_ylabel(r"$\omega\;[\Omega]$")
        axes[-1].set_xlabel(r"$q\;[\Omega / c]$")
        _save_pdf_and_webp(fig, "repro_2003_fig12_roton.pdf", "repro_2003_fig12_roton.webp")

    # ------------------------------------------------------------------
    # 10. Fig. 14 (fig10.pdf) — Self-consistently softened RTM_0(q) at r = -45
    # ------------------------------------------------------------------
    with plotting.style():
        fig, ax = plt.subplots(figsize=(5.2, 4.1))
        d_styles = [
            (4.0, plotting.PLUM, r"$d = 4$"),
            (3.0, plotting.TEAL, r"$d = 3$"),
            (2.0, plotting.GOLD, r"$d = 2$"),
            (1.0, plotting.RUST, r"$d = 1$"),
        ]
        om_bulk = fig14_rows[0]["omega_eff_bulk"]
        ax.axhline(
            om_bulk,
            color=plotting.INK,
            ls="--",
            lw=1.35,
            label=rf"Bulk $\Omega_{{\mathrm{{eff}}}}^* = {om_bulk:.3f}$",
        )
        for d_val, col, lbl in d_styles:
            sub = [r for r in fig14_rows if abs(r["d"] - d_val) < 1e-9]
            om_star = sub[0]["omega_eff_star"]
            ax.plot(
                [r["q"] for r in sub],
                [r["omega_rtm0"] for r in sub],
                "-",
                color=col,
                lw=1.55,
                label=rf"{lbl} ($\Omega_{{\mathrm{{eff}}}}^* = {om_star:.3f}$)",
            )
        ax.annotate(
            "",
            xy=(5.9, 0.43),
            xytext=(5.9, 0.68),
            arrowprops={"arrowstyle": "-|>", "color": plotting.INK, "lw": 1.25},
        )
        ax.text(4.35, 0.61, r"$d$ decrease", fontsize=8.8)
        ax.set_xlim(0.0, 7.0)
        ax.set_ylim(0.0, 0.92)
        ax.set_xlabel(r"$q$")
        ax.set_ylabel(r"$\omega$")
        ax.set_title(r"Softened $\mathrm{RTM}_0(q)$ mode ($r = -45, U = 1, \omega_p = 5$)", fontsize=9.6)
        ax.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.9, edgecolor="none")
        _save_pdf_and_webp(fig, "repro_2003_fig14_softening.pdf", "repro_2003_fig14_softening.webp")


# ---------------------------------------------------------------------------
# Suite orchestrator (tyro CLI via gaussianx.experiment.run_cli)
# ---------------------------------------------------------------------------


def run_suite(cfg: SuiteConfig) -> None:
    t_start = time.perf_counter()
    do_disp = cfg.suite in ("all", "dispersion")
    do_var = cfg.suite in ("all", "variational")
    do_plot = cfg.suite in ("all", "plot")

    timings: list[dict[str, Any]] = []
    fig11_maps: dict[str, Any] | None = None

    if do_disp:
        print("=== Running Suite: dispersion (Figs. 4, 6, 7, 9, 10, 11, 12) ===", flush=True)
        for fig_tag, task, csv_out in (
            ("Fig. 4 (bulk dispersion)", BulkDispersionTask(), "fig4_bulk_dispersion.csv"),
            ("Fig. 6 (cavity bands)", CavityBandsTask(), "fig6_cavity_bands.csv"),
            ("Fig. 7 (Drude loss)", CavityLossTask(), "fig7_cavity_loss.csv"),
            ("Fig. 12 (roton)", RotonDispersionTask(), "fig12_roton.csv"),
        ):
            res = _run_cached(task, cfg)
            _write_csv(BENCH_DIR / csv_out, res["rows"])
            timings.append({"figure": fig_tag, "slug": task.slug, "wall_s": round(res["wall_s"], 3)})
            print(f"  {fig_tag}: {res['wall_s']:.2f}s", flush=True)
            if "minima" in res:
                for m in res["minima"]:
                    print(
                        f"    roton g={m['g']}: q*={m['q_min']:.3f}, w_min={m['omega_min']:.5f}, w(0)={m['omega_q0']:.5f}",
                        flush=True,
                    )

        t_prof = ModeProfilesTask()
        res_prof = _run_cached(t_prof, cfg)
        _write_csv(BENCH_DIR / "fig9_tm_profiles.csv", res_prof["tm_rows"])
        _write_csv(BENCH_DIR / "fig10_te_profiles.csv", res_prof["te_rows"])
        timings.append(
            {"figure": "Figs. 9 & 10 (TM/TE profiles)", "slug": t_prof.slug, "wall_s": round(res_prof["wall_s"], 3)}
        )
        print(f"  Figs. 9 & 10 (TM/TE profiles): {res_prof['wall_s']:.2f}s", flush=True)

        t_f11 = RTM0FieldsTask()
        res_f11 = _run_cached(t_f11, cfg)
        _write_csv(BENCH_DIR / "fig11_rtm0_1d.csv", res_f11["rows_1d"])
        fig11_maps = res_f11["maps_2d"]
        timings.append(
            {"figure": "Fig. 11 (RTM0 2D fields)", "slug": t_f11.slug, "wall_s": round(res_f11["wall_s"], 3)}
        )
        print(f"  Fig. 11 (RTM0 2D fields): {res_f11['wall_s']:.2f}s", flush=True)

    if do_var:
        print("=== Running Suite: variational (Figs. 3, 8, 14) ===", flush=True)
        t_ph = PhaseDiagramTask()
        res_ph = _run_cached(t_ph, cfg)
        _write_csv(BENCH_DIR / "fig3_8_phase_diagram.csv", res_ph["phase_rows"])
        _write_csv(BENCH_DIR / "fig3_wp_inset.csv", res_ph["wp_rows"])
        timings.append(
            {"figure": "Figs. 3(c) & 8(b) (phase diagrams)", "slug": t_ph.slug, "wall_s": round(res_ph["wall_s"], 3)}
        )
        print(f"  Figs. 3(c) & 8(b) (phase diagrams): {res_ph['wall_s']:.2f}s", flush=True)

        t_fv = FreeEnergyLandscapeTask()
        res_fv = _run_cached(t_fv, cfg)
        _write_csv(BENCH_DIR / "fig8_free_energy.csv", res_fv["rows"])
        timings.append(
            {"figure": "Fig. 8(a) (free energy)", "slug": t_fv.slug, "wall_s": round(res_fv["wall_s"], 3)}
        )
        print(f"  Fig. 8(a) (free energy): {res_fv['wall_s']:.2f}s", flush=True)
        for m in res_fv["minima"]:
            print(
                f"    r={m['r']:5.1f} {m['geometry']:4s}: r_eff*={m['r_eff_star']:.4f}, om_eff*={m['omega_eff_star']:.4f}, res={m['residual']:.2e}",
                flush=True,
            )

        t_s14 = SofteningTask()
        res_s14 = _run_cached(t_s14, cfg)
        _write_csv(BENCH_DIR / "fig14_softening.csv", res_s14["rows"])
        timings.append(
            {"figure": "Fig. 14 (RTM0 softening)", "slug": t_s14.slug, "wall_s": round(res_s14["wall_s"], 3)}
        )
        print(f"  Fig. 14 (RTM0 softening): {res_s14['wall_s']:.2f}s", flush=True)
        for s in res_s14["summary"]:
            print(f"    {s}", flush=True)

    if do_plot:
        print("=== Running Suite: plot (10 PDFs + 10 220-DPI WebPs) ===", flush=True)
        t_p0 = time.perf_counter()
        with jax.enable_x64():
            plot_all_figures(fig11_maps=fig11_maps)
        plot_s = time.perf_counter() - t_p0
        timings.append({"figure": "Plot all 10 figures", "slug": "plot-all", "wall_s": round(plot_s, 3)})
        print(f"  Rendered all 10 figures in {plot_s:.2f}s", flush=True)

    if timings:
        _write_csv(BENCH_DIR / "timings.csv", timings)

    print(f"Finished suite={cfg.suite!r} in {time.perf_counter() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    run_cli(SuiteConfig, run_suite)
