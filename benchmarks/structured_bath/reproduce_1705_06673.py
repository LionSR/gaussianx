#!/usr/bin/env python3
r"""Reproduction of A. González-Tudela & J. I. Cirac (2017):

1. *Quantum Emitters in Two-dimensional Structured Reservoirs in the Non-Perturbative Regime*,
   Phys. Rev. Lett. **119**, 143602 (2017) (`arXiv:1705.06673`, Figs. 1–3).
2. *Markovian and Non-Markovian Dynamics of Quantum Emitters coupled to Two-dimensional
   Structured Reservoirs*, Phys. Rev. A **96**, 043811 (2017) (`arXiv:1705.06677`, Figs. 1–15).

Recomputes the 18 figures of both papers using
`gaussianx.models.structured_bath`, orchestrated through `gaussianx.experiment`
(`Config`, `Choice`, `Resources`, `Run`, `cache_or_run`, and typed `tyro` `run_cli`).

Run from the repository root::

    PYTHONPATH="$PWD/src" python benchmarks/structured_bath/reproduce_1705_06673.py --suite all
    PYTHONPATH="$PWD/src" python benchmarks/structured_bath/reproduce_1705_06673.py --suite plot
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import resource
import sys
import time
from typing import Literal

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
RUNS_ROOT = BENCH_DIR / "runs"
DATA_DIR = BENCH_DIR / "data"
ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "benchmarks" / "gonzalez_tudela_2017_structured_bath"

if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from gaussianx import plotting  # noqa: E402
from gaussianx.experiment import (  # noqa: E402
    Choice,
    Config,
    Resources,
    Run,
    cache_or_run,
    read_rows,
    run_cli,
    write_rows,
)
from gaussianx.models import structured_bath as sb  # noqa: E402


# ---------------------------------------------------------------------------
# Typed experiment configurations (`gaussianx.experiment`)
# ---------------------------------------------------------------------------


class StructuredBathTask(Choice):
    """Tagged union base for arXiv:1705.06673 & arXiv:1705.06677 benchmark stages."""


class DispersionSelfEnergyTask(StructuredBathTask):
    """Stage 1: 2D dispersion, group velocity, DOS, and single-QE self-energy (PRL Fig. 1, PRA Fig. 1)."""

    n_k_surf: int = 81
    n_k_map: int = 201
    n_e: int = 1201

    @property
    def slug(self) -> str:
        return f"stage1-disp-dos-nk{self.n_k_map}-ne{self.n_e}"


class Chain1DTask(StructuredBathTask):
    """Stage 2: 1D structured reservoir benchmarks (PRA Figs. 2–5)."""

    L_1d: int = 512
    n_delta: int = 81

    @property
    def slug(self) -> str:
        return f"stage2-1d-chain-L{self.L_1d}-nd{self.n_delta}"


class SingleQE2DTask(StructuredBathTask):
    """Stage 3: 2D single-QE dynamics, spatial/k-space maps, and 3-sheet resolvent (PRL Fig. 2, PRA Figs. 6–8)."""

    L_2d: int = 512
    n_delta: int = 121
    dt: float = 0.2

    @property
    def slug(self) -> str:
        return f"stage3-2d-single-L{self.L_2d}-nd{self.n_delta}"


class TwoQE2DTask(StructuredBathTask):
    """Stage 4: 2D two-QE resolvent, diagonal dynamics, pole scaling, and asymptotic log law (PRA Figs. 9–12)."""

    L_2d: int = 512
    n_delta: int = 96
    n_diag_max: int = 25
    n_asymp_max: int = 150
    dt: float = 0.2

    @property
    def slug(self) -> str:
        return f"stage4-2d-two-L{self.L_2d}-nd{self.n_delta}-nmax{self.n_asymp_max}"


class MultiQE2DTask(StructuredBathTask):
    """Stage 5: 4-QE perfect subradiance and bath loss (PRL Fig. 3, PRA Figs. 13, 15)."""

    L_prl3: int = 512
    L_trap: int = 256
    dt_prl3: float = 0.25

    @property
    def slug(self) -> str:
        return f"stage5-2d-multi-L{self.L_prl3}-{self.L_trap}"


class LatticeSizeTask(StructuredBathTask):
    """Stage 6: four-emitter or many-emitter lattice runs at one lattice side (PRA Figs. 13, 14)."""

    study: Literal["four", "many"]
    L: int
    dt: float = 0.25

    @property
    def slug(self) -> str:
        return f"stage6-{self.study}-L{self.L}"


class BenchmarkCLI(Config):
    """Top-level typed CLI configuration for reproducing arXiv:1705.06673 & arXiv:1705.06677."""

    suite: Literal["all", "stage1", "stage2", "stage3", "stage4", "stage5", "stage6", "plot"] = "all"
    force: bool = False
    # Stage 6 repeats the lattice runs on each side. The largest one is plotted.
    lattice_sides: tuple[int, ...] = (256, 512, 1024, 2048)
    dpi: int = 220
    resources: Resources = Resources(workers=1)


# ---------------------------------------------------------------------------
# Stage 1: Dispersion, DOS, and self-energy (PRL Fig. 1, PRA Fig. 1)
# ---------------------------------------------------------------------------


_CONTOUR_PARTS = {
    "lbs": "lbs_residue", "ubs": "ubs_residue", "up2": "up_ii_residue", "up3": "up_iii_residue",
    "lbc": "bc_lower", "mbc": "bc_middle", "ubc": "bc_upper", "bc": "bc_total",
}


def _scan_contour(decompose, deltas: np.ndarray) -> dict[str, np.ndarray]:
    """Batched t = 0 contour parts over detuning: magnitudes, pole rates and sum-rule error."""

    def point(delta):
        dec = decompose(delta)
        out = {key: jnp.abs(getattr(dec, name)) for key, name in _CONTOUR_PARTS.items()}
        out["gam2"] = jnp.where(dec.up_ii_valid, -2.0 * jnp.imag(dec.up_ii_pole), 0.0)
        out["gam3"] = jnp.where(dec.up_iii_valid, -2.0 * jnp.imag(dec.up_iii_pole), 0.0)
        out["sr"] = jnp.abs(dec.sum_rule_total - 1.0)
        return out

    return {key: np.asarray(val) for key, val in jax.jit(jax.vmap(point))(jnp.asarray(deltas)).items()}


def _prefixed(scans: dict[str, dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {f"{name}_{key}": val for name, scan in scans.items() for key, val in scan.items()}


def _compute_stage1(cfg: DispersionSelfEnergyTask):
    def _fn(run: Run):
        t0 = time.perf_counter()
        with jax.enable_x64():
            ks_s = np.linspace(-np.pi, np.pi, cfg.n_k_surf)
            kxs, kys = np.meshgrid(ks_s, ks_s, indexing="ij")
            ws = np.asarray(sb.bath_dispersion_2d(kxs, kys, J=1.0))

            ks_m = np.linspace(-np.pi, np.pi, cfg.n_k_map)
            kxm, kym = np.meshgrid(ks_m, ks_m, indexing="ij")
            wm = np.asarray(sb.bath_dispersion_2d(kxm, kym, J=1.0))

            # Avoid exact E = 0 and E = +-4 to keep finite plotting points while approaching singularities cleanly
            e_grid = np.linspace(-6.0, 6.0, cfg.n_e)
            e_safe = np.where(np.abs(e_grid) < 1e-4, np.where(e_grid >= 0, 1e-4, -1e-4), e_grid)
            e_safe = np.where(np.abs(np.abs(e_safe) - 4.0) < 1e-4, np.sign(e_safe) * 3.9999, e_safe)
            dos = np.asarray(sb.bath_dos_2d(e_safe, J=1.0))
            sig_ret = np.asarray(sb.bath_self_energy_2d_retarded(e_safe, g=1.0, J=1.0))
            delta_w = np.real(sig_ret)
            gamma_half = -np.imag(sig_ret)  # Gamma_e / 2

            dt = time.perf_counter() - t0
            metrics = {
                "stage": "stage1",
                "wall_s": dt,
                "dos_edge": float(sb.bath_dos_2d(3.999999, J=1.0)),
                "delta_w_0p": float(np.real(sb.bath_self_energy_2d_retarded(1e-6, g=1.0, J=1.0))),
                "gamma_half_edge": float(-np.imag(sb.bath_self_energy_2d_retarded(3.999999, g=1.0, J=1.0))),
            }
            arrays = {
                "ks_s": ks_s,
                "ws": ws,
                "ks_m": ks_m,
                "wm": wm,
                "e_grid": e_safe,
                "dos": dos,
                "delta_w": delta_w,
                "gamma_half": gamma_half,
            }
            print(
                f"[Stage 1: Dispersion & Self-Energy] done in {dt:.2f}s "
                f"(D(4-)={metrics['dos_edge']:.6f}, dw(0+)={metrics['delta_w_0p']:.6f})"
            )
            return metrics, arrays

    return _fn


# ---------------------------------------------------------------------------
# Stage 2: 1D structured reservoir benchmarks (PRA Figs. 2–5)
# ---------------------------------------------------------------------------


def _compute_stage2(cfg: Chain1DTask):
    def _fn(run: Run):
        t0 = time.perf_counter()
        with jax.enable_x64():
            # PRA Fig. 2: 1D single QE dynamics for g=0.4J, Delta/J = -3, -2, -1, 0, tJ in [0, 40]
            t_fig2 = np.linspace(0.0, 40.0, 201)
            deltas_fig2 = np.array([-3.0, -2.0, -1.0, 0.0])
            pops_fig2 = np.zeros((len(deltas_fig2), len(t_fig2)))
            for i, d_val in enumerate(deltas_fig2):
                em = sb.EmitterConfig(
                    positions=((cfg.L_1d // 2,),),
                    detunings=jnp.array([d_val]),
                    couplings=jnp.array([0.4]),
                    initial_amplitudes=jnp.array([1.0 + 0.0j]),
                )
                res, _ = sb.evolve_emitters_1d_lattice(em, cfg.L_1d, t_fig2, J=1.0, dt=0.05)
                pops_fig2[i] = np.asarray(res.collective_population)

            # PRA Fig. 3: 1D single QE t=0 decomposition & UP decay rate, g=0.4J, Delta/J in [-4, 4]
            deltas_1d = np.linspace(-4.0, 4.0, cfg.n_delta)
            # Slightly offset exact band-edge grid points +-2.0 to avoid singular cut touch
            deltas_1d = np.where(np.abs(np.abs(deltas_1d) - 2.0) < 1e-6, deltas_1d + 1e-3, deltas_1d)

            # PRA Fig. 3 (one emitter) and Fig. 4 (two emitters at n12 = 1, 2 with both parities)
            scans_1d = {
                name: _scan_contour(
                    lambda d, r1=r1, par=par: sb.decompose_resolvent_1d(d, 0.4, J=1.0, r=r1, parity=par), deltas_1d
                )
                for name, r1, par in (("s1", 0, None), ("n1p", 1, +1), ("n1m", 1, -1), ("n2p", 2, +1), ("n2m", 2, -1))
            }

            # PRA Fig. 5: 1D two-QE subradiant dynamics, g=0.1J
            # Panel (a): Delta=0, n12 = 2, 10, 18, 26, 34, 42, tJ in [0, 40]
            # At Delta = 0 the resonant momentum is pi/2, so cos(k n12) = -1 for n12 = 2 mod 4
            # and the symmetric state is the subradiant one.
            t_5a = np.linspace(0.0, 40.0, 201)
            n12_5a = np.array([2, 10, 18, 26, 34, 42])
            pops_5a = np.zeros((len(n12_5a), len(t_5a)))
            rsb_5a = np.zeros(len(n12_5a))
            bath_5b = None
            c_mid = cfg.L_1d // 2
            for i, d_sep in enumerate(n12_5a):
                x1 = c_mid - int(d_sep) // 2
                x2 = x1 + int(d_sep)
                # cos(pi/2 * d_sep) = -1 for d_sep = 2 mod 4 -> symmetric state (+) is subradiant
                sgn_sub = 1.0 if (int(d_sep) % 4 == 2) else -1.0
                em = sb.EmitterConfig(
                    positions=((x1,), (x2,)),
                    detunings=jnp.array([0.0, 0.0]),
                    couplings=jnp.array([0.1, 0.1]),
                    initial_amplitudes=jnp.array([1.0, sgn_sub], dtype=jnp.complex128) / math.sqrt(2.0),
                )
                rec = int(d_sep) == 42
                res, b_hist = sb.evolve_emitters_1d_lattice(
                    em, cfg.L_1d, t_5a, J=1.0, dt=0.05, record_bath=rec
                )
                pops_5a[i] = np.asarray(res.collective_population)
                # Exact analytic plateau R_sb = 1 / (1 + n12 * Gamma_e / (2 v_g))
                # At Delta=0: Gamma_e = g^2/J = 0.01, v_g = 2J = 2 -> Gamma_e/(2 v_g) = g^2/(4 J^2) = 0.0025
                rsb_5a[i] = (1.0 / (1.0 + d_sep * (0.1**2) / 4.0)) ** 2
                if rec and b_hist is not None:
                    # Extract 50 sites around the two emitters [x1 - 4 : x2 + 4]
                    lo_s = x1 - 4
                    hi_s = x2 + 4
                    bath_5b = np.abs(np.asarray(b_hist[:, lo_s:hi_s])) ** 2

            # Panel (c): Delta = -sqrt(2) J (k = pi/4), n12 = 8n for n = 1..6, tJ in [0, 80]
            # cos(pi/4 * 8n) = +1 -> ANTISYMMETRIC |Phi_-> is subradiant!
            t_5c = np.linspace(0.0, 80.0, 321)
            n_5c = np.array([1, 2, 3, 4, 5, 6])
            pops_5c = np.zeros((len(n_5c), len(t_5c)))
            rsb_5c = np.zeros(len(n_5c))
            delta_5c = -math.sqrt(2.0)
            for i, nv in enumerate(n_5c):
                d_sep = 8 * int(nv)
                x1 = c_mid - d_sep // 2
                x2 = x1 + d_sep
                em = sb.EmitterConfig(
                    positions=((x1,), (x2,)),
                    detunings=jnp.array([delta_5c, delta_5c]),
                    couplings=jnp.array([0.1, 0.1]),
                    initial_amplitudes=jnp.array([1.0, -1.0], dtype=jnp.complex128) / math.sqrt(2.0),
                )
                res, _ = sb.evolve_emitters_1d_lattice(em, cfg.L_1d, t_5c, J=1.0, dt=0.05)
                pops_5c[i] = np.asarray(res.collective_population)
                # At Delta = -sqrt(2)J: Gamma_e = 2 g^2 / sqrt(2) = sqrt(2) g^2, v_g = sqrt(2) J -> Gamma_e/(2 v_g) = g^2/(2 J^2)
                rsb_5c[i] = (1.0 / (1.0 + d_sep * (0.1**2) / 2.0)) ** 2

            dt = time.perf_counter() - t0
            metrics = {
                "stage": "stage2",
                "wall_s": dt,
                "max_sum_rule_err_1d": float(max(scan["sr"].max() for scan in scans_1d.values())),
                "fig5a_n42_final": float(pops_5a[-1, -1]),
                "fig5a_n42_exact": float(rsb_5a[-1]),
                "fig5c_n6_final": float(pops_5c[-1, -1]),
                "fig5c_n6_exact": float(rsb_5c[-1]),
            }
            arrays = {
                "t_fig2": t_fig2,
                "deltas_fig2": deltas_fig2,
                "pops_fig2": pops_fig2,
                "deltas_1d": deltas_1d,
                **_prefixed(scans_1d),
                "t_5a": t_5a, "n12_5a": n12_5a, "pops_5a": pops_5a, "rsb_5a": rsb_5a,
                "bath_5b": bath_5b,
                "t_5c": t_5c, "n_5c": n_5c, "pops_5c": pops_5c, "rsb_5c": rsb_5c,
            }
            print(
                f"[Stage 2: 1D Chain Figs. 2-5] done in {dt:.2f}s "
                f"(max sum-rule err={metrics['max_sum_rule_err_1d']:.2e})"
            )
            return metrics, arrays

    return _fn


# ---------------------------------------------------------------------------
# Stage 3: 2D single-QE dynamics & 3-sheet resolvent (PRL Fig. 2, PRA Figs. 6–8)
# ---------------------------------------------------------------------------


def _compute_stage3(cfg: SingleQE2DTask):
    def _fn(run: Run):
        t0 = time.perf_counter()
        with jax.enable_x64():
            # 1. Exact thermodynamic-limit dynamics for PRA Fig. 6(a) (11 Deltas from -5 to 0, tJ in [0, 400])
            #    and PRL Fig. 2(a) (subset Delta = -3, -2, -1, 0)
            t_lin = np.linspace(0.0, 400.0, 401)
            deltas_11 = np.linspace(-5.0, 0.0, 11)
            pops_11 = np.zeros((len(deltas_11), len(t_lin)))
            for i, d_val in enumerate(deltas_11):
                c_t = sb.evolve_single_emitter_2d_exact(d_val, 0.1, t_lin, J=1.0, n_quad=160)
                pops_11[i] = np.abs(np.asarray(c_t)) ** 2

            # 2. Ultra-long-time log-log Van Hove dynamics at Delta = 0 for g = 0.1, 0.2, 0.3
            #    (PRL Fig. 2a inset: g=0.1, tJ in [0.1, 1e4]; PRA Fig. 8: g=0.1, 0.2, 0.3, tJ in [1, 1e4])
            t_log = np.geomspace(0.1, 1e4, 500)
            gs_vh = np.array([0.1, 0.2, 0.3])
            pops_vh_log = np.zeros((len(gs_vh), len(t_log)))
            for i, g_val in enumerate(gs_vh):
                c_t = sb.evolve_single_emitter_2d_exact(0.0, g_val, t_log, J=1.0, n_quad=192)
                pops_vh_log[i] = np.abs(np.asarray(c_t)) ** 2

            # 3. Full 512x512 2D-FFT spatial & k-space bath maps at tJ = 100 for Delta/J = -3, -2, -1, 0
            #    (PRL Fig. 2b-c & PRA Fig. 6c-j)
            deltas_maps = np.array([-3.0, -2.0, -1.0, 0.0])
            t_map = np.linspace(0.0, 100.0, 101)
            L = cfg.L_2d
            bath_r_maps = np.zeros((len(deltas_maps), L, L), dtype=np.float32)
            bath_k_maps = np.zeros((len(deltas_maps), L, L), dtype=np.float32)
            fft_vs_exact_err = 0.0
            for i, d_val in enumerate(deltas_maps):
                em = sb.EmitterConfig(
                    positions=((L // 2, L // 2),),
                    detunings=jnp.array([d_val]),
                    couplings=jnp.array([0.1]),
                    initial_amplitudes=jnp.array([1.0 + 0.0j]),
                )
                res = sb.evolve_emitters_2d_lattice(em, L, L, t_map, J=1.0, dt=cfg.dt)
                bath_r_maps[i] = np.abs(np.asarray(res.final_bath_real)).astype(np.float32)
                bath_k_maps[i] = np.abs(np.fft.fftshift(np.asarray(res.final_bath_k))).astype(
                    np.float32
                )
                # Compare finite-lattice FFT against exact Bromwich at tJ = 100
                idx_11 = int(round((d_val + 5.0) * 2))
                err = abs(float(res.collective_population[-1]) - float(pops_11[idx_11, 100]))
                fft_vs_exact_err = max(fft_vs_exact_err, err)

            diag_frac_0 = float(
                sb.diagonal_emission_fraction(
                    jnp.asarray(bath_r_maps[-1]), half_angle_deg=15.0, exclude_radius=20.0
                )
            )
            diag_frac_m3 = float(
                sb.diagonal_emission_fraction(
                    jnp.asarray(bath_r_maps[0]), half_angle_deg=15.0, exclude_radius=20.0
                )
            )

            # 4. PRA Fig. 7: 2D single-QE 3-sheet Bromwich decomposition at g = J, Delta/J in [-6, 6]
            deltas_7 = np.linspace(-6.0, 6.0, cfg.n_delta)
            deltas_7 = np.where(np.abs(np.abs(deltas_7) - 4.0) < 1e-6, deltas_7 + 1e-3, deltas_7)
            d7 = _scan_contour(lambda d: sb.decompose_resolvent_2d(d, 1.0, J=1.0), deltas_7)
            max_sr_err = d7["sr"].max()

            dt = time.perf_counter() - t0
            # Locate Van Hove first dip time for g = 0.1, 0.2, 0.3
            dip_windows = (300.0, 100.0, 50.0)
            dip_times = [
                float(t_log[np.argmin(pops_vh_log[i, t_log < dip_windows[i]])]) for i in range(3)
            ]
            metrics = {
                "stage": "stage3",
                "wall_s": dt,
                "fft_vs_exact_max_err_t100": float(fft_vs_exact_err),
                "max_sum_rule_err_fig7": float(max_sr_err),
                "diag_cone_frac_Delta0": diag_frac_0,
                "diag_cone_frac_Delta_m3": diag_frac_m3,
                "vh_dip_times_g01_02_03": dip_times,
                "fig7_up_at_Delta0": float(d7["up2"][len(deltas_7) // 2]),
                "fig7_mbc_at_Delta0": float(d7["mbc"][len(deltas_7) // 2]),
                "fig7_gamma_at_Delta0": float(d7["gam2"][len(deltas_7) // 2]),
            }
            arrays = {
                "t_lin": t_lin, "deltas_11": deltas_11, "pops_11": pops_11,
                "t_log": t_log, "gs_vh": gs_vh, "pops_vh_log": pops_vh_log,
                "deltas_maps": deltas_maps, "bath_r_maps": bath_r_maps, "bath_k_maps": bath_k_maps,
                "deltas_7": deltas_7,
                **_prefixed({"d7": d7}),
            }
            print(
                f"[Stage 3: 2D Single QE PRL Fig. 2 & PRA Figs. 6-8] done in {dt:.2f}s "
                f"(FFT-vs-exact={fft_vs_exact_err:.2e}, SR err={max_sr_err:.2e}, "
                f"diag_frac(0)={diag_frac_0:.3f}, dips={[round(x,1) for x in dip_times]})"
            )
            return metrics, arrays

    return _fn


# ---------------------------------------------------------------------------
# Stage 4: 2D two-QE resolvent, dynamics, and scaling (PRA Figs. 9–12)
# ---------------------------------------------------------------------------


def _compute_stage4(cfg: TwoQE2DTask):
    def _fn(run: Run):
        t0 = time.perf_counter()
        with jax.enable_x64():
            # 1. PRA Fig. 9: 2D two-QE t=0 decomposition at g = J for r = (1, 0) and (1, 1)
            # Use even number of points so exact Delta = 0 and +-4 are not hit directly
            deltas_9 = np.linspace(-6.0, 6.0, cfg.n_delta)
            deltas_9 = np.where(np.abs(np.abs(deltas_9) - 4.0) < 1e-3, deltas_9 + 2e-3, deltas_9)
            deltas_9 = np.where(np.abs(deltas_9) < 1e-2, np.where(deltas_9 >= 0, 0.02, -0.02), deltas_9)

            scans_9 = {
                name: _scan_contour(
                    lambda d, r2=r2, par=par: sb.decompose_resolvent_2d(d, 1.0, J=1.0, r=r2, parity=par), deltas_9
                )
                for name, r2, par in (
                    ("f9_10m", (1, 0), -1), ("f9_10p", (1, 0), +1), ("f9_11m", (1, 1), -1), ("f9_11p", (1, 1), +1)
                )
            }

            # 2. PRA Fig. 10: 2D two-QE dynamics along diagonal n12=(n,n), n=2,4,6,8,10, g=0.1J, Delta=0
            t_10 = np.linspace(0.0, 100.0, 201)
            ns_10 = np.array([2, 4, 6, 8, 10])
            pops_10m = np.zeros((len(ns_10), len(t_10)))
            pops_10p = np.zeros((len(ns_10), len(t_10)))
            L = cfg.L_2d
            c = L // 2
            bath_10m = None
            bath_10p = None
            for i, n_sep in enumerate(ns_10):
                half = int(n_sep) // 2
                pos = ((c - half, c - half), (c - half + int(n_sep), c - half + int(n_sep)))
                for sgn, store, is_minus in ((-1.0, pops_10m, True), (+1.0, pops_10p, False)):
                    em = sb.EmitterConfig(
                        positions=pos,
                        detunings=jnp.array([0.0, 0.0]),
                        couplings=jnp.array([0.1, 0.1]),
                        initial_amplitudes=jnp.array([1.0, sgn], dtype=jnp.complex128) / math.sqrt(2.0),
                    )
                    res = sb.evolve_emitters_2d_lattice(em, L, L, t_10, J=1.0, dt=cfg.dt)
                    store[i] = np.asarray(res.collective_population)
                    if int(n_sep) == 4:
                        if is_minus:
                            bath_10m = np.abs(np.asarray(res.final_bath_real)).astype(np.float32)
                        else:
                            bath_10p = np.abs(np.asarray(res.final_bath_real)).astype(np.float32)

            # 3. PRA Fig. 11: 2D two-QE diagonal poles vs n in {1, 3, 5, ..., 25} for 8 log-spaced g/J in [5e-4, 1e-1]
            gs_11 = np.geomspace(5e-4, 1e-1, 8)
            ns_11 = np.arange(1, cfg.n_diag_max + 1, 2)  # odd n = 1, 3, ..., 25 (matches published markers!)
            gam_e_11 = np.zeros(len(gs_11))
            del_e_11 = np.zeros(len(gs_11))
            gam_sp_11 = np.zeros((len(gs_11), len(ns_11)))
            gam_sb_11 = np.zeros((len(gs_11), len(ns_11)))
            del_sp_11 = np.zeros((len(gs_11), len(ns_11)))
            r_sp_11 = np.zeros((len(gs_11), len(ns_11)))
            r_sb_11 = np.zeros((len(gs_11), len(ns_11)))

            for ig, gv in enumerate(gs_11):
                z_e, _, _ = sb.find_unstable_pole_2d(0.0, gv, 1.0, sheet=2)
                gam_e_11[ig] = -2.0 * float(jnp.imag(z_e))
                del_e_11[ig] = -float(jnp.real(z_e))
                z_prev = complex(-1.95 * del_e_11[ig], -0.9 * gam_e_11[ig])
                for jn, nv in enumerate(ns_11):
                    par_sp = 1 if (int(nv) % 2 == 0) else -1
                    z_sp, rsp, _ = sb.find_unstable_pole_2d(
                        0.0, gv, 1.0, sheet=2, r=(int(nv), int(nv)), parity=par_sp, z0=z_prev
                    )
                    z_prev = complex(z_sp)
                    gam_sp_11[ig, jn] = -2.0 * float(jnp.imag(z_sp))
                    del_sp_11[ig, jn] = -float(jnp.real(z_sp))
                    r_sp_11[ig, jn] = abs(complex(rsp))

                    gsb, rsb = sb.subradiant_pole_2d_diagonal(int(nv), gv, 1.0)
                    gam_sb_11[ig, jn] = float(gsb)
                    r_sb_11[ig, jn] = float(rsb)

            # 4. PRA Fig. 12: Subradiant pole vs 2n for n12 = (2n, 2n), g/J = 1e-4, 1e-3, 1e-2, 1e-1
            gs_12 = np.array([1e-4, 1e-3, 1e-2, 1e-1])
            ns_12 = np.unique(
                np.concatenate([np.array([1, 3, 6, 9, 13, 17, 21, 25]), np.round(np.geomspace(26, cfg.n_asymp_max, 24)).astype(int)])
            )
            gam_e_12 = np.zeros(len(gs_12))
            gam_sb_12 = np.zeros((len(gs_12), len(ns_12)))
            gam_asymp_12 = np.zeros((len(gs_12), len(ns_12)))
            for ig, gv in enumerate(gs_12):
                z_e, _, _ = sb.find_unstable_pole_2d(0.0, gv, 1.0, sheet=2)
                gam_e_12[ig] = -2.0 * float(jnp.imag(z_e))
                for jn, nv in enumerate(ns_12):
                    gsb, _ = sb.subradiant_pole_2d_diagonal(2 * int(nv), gv, 1.0)
                    gam_sb_12[ig, jn] = float(gsb)
                    gam_asymp_12[ig, jn] = float(sb.subradiant_rate_2d_asymptotic(int(nv), gv, 1.0))

            dt = time.perf_counter() - t0
            metrics = {
                "stage": "stage4",
                "wall_s": dt,
                "max_sum_rule_err_fig9": float(max(scan["sr"].max() for scan in scans_9.values())),
                "fig11_g5e4_n1_sp_sb": [
                    float(gam_sp_11[0, 0] / gam_e_11[0]),
                    float(gam_sb_11[0, 0] / gam_e_11[0]),
                ],
                "fig11_g1e1_n25_sp_sb": [
                    float(gam_sp_11[-1, -1] / gam_e_11[-1]),
                    float(gam_sb_11[-1, -1] / gam_e_11[-1]),
                ],
                "fig12_rel_err_g1e4_2n300": float(
                    abs(gam_sb_12[0, -1] - gam_asymp_12[0, -1]) / gam_sb_12[0, -1]
                ),
            }
            arrays = {
                "deltas_9": deltas_9,
                **_prefixed(scans_9),
                "t_10": t_10, "ns_10": ns_10, "pops_10m": pops_10m, "pops_10p": pops_10p,
                "bath_10m": bath_10m, "bath_10p": bath_10p,
                "gs_11": gs_11, "ns_11": ns_11, "gam_e_11": gam_e_11, "del_e_11": del_e_11,
                "gam_sp_11": gam_sp_11, "gam_sb_11": gam_sb_11, "del_sp_11": del_sp_11,
                "r_sp_11": r_sp_11, "r_sb_11": r_sb_11,
                "gs_12": gs_12, "ns_12": ns_12, "gam_e_12": gam_e_12,
                "gam_sb_12": gam_sb_12, "gam_asymp_12": gam_asymp_12,
            }
            print(
                f"[Stage 4: 2D Two-QE PRA Figs. 9-12] done in {dt:.2f}s "
                f"(Fig 9 SR err={metrics['max_sum_rule_err_fig9']:.2e}, "
                f"Fig 12 asymp err@2n=300={metrics['fig12_rel_err_g1e4_2n300']:.2e})"
            )
            return metrics, arrays

    return _fn


# ---------------------------------------------------------------------------
# Stage 5: 4-QE subradiance and bath loss (PRL Fig. 3, PRA Figs. 13, 15)
# ---------------------------------------------------------------------------


def _compute_stage5(cfg: MultiQE2DTask):
    def _fn(run: Run):
        t0 = time.perf_counter()
        with jax.enable_x64():
            # 1. PRL Fig. 3: g = 0.05J, Delta = 0, tJ in [0, 200] on L = 512
            #    2 QEs at n12 = (6, 6); 4 QEs at n = 3 -> (6,0),(0,6),(6,12),(12,6)
            L3 = cfg.L_prl3
            c3 = L3 // 2
            t_prl3 = np.linspace(0.0, 200.0, 201)

            em_2p = sb.EmitterConfig(
                positions=((c3 - 3, c3 - 3), (c3 + 3, c3 + 3)),
                detunings=jnp.array([0.0, 0.0]),
                couplings=jnp.array([0.05, 0.05]),
                initial_amplitudes=jnp.array([1.0, 1.0], dtype=jnp.complex128) / math.sqrt(2.0),
            )
            em_2m = sb.EmitterConfig(
                positions=((c3 - 3, c3 - 3), (c3 + 3, c3 + 3)),
                detunings=jnp.array([0.0, 0.0]),
                couplings=jnp.array([0.05, 0.05]),
                initial_amplitudes=jnp.array([1.0, -1.0], dtype=jnp.complex128) / math.sqrt(2.0),
            )
            res_2p = sb.evolve_emitters_2d_lattice(em_2p, L3, L3, t_prl3, J=1.0, dt=cfg.dt_prl3)
            res_2m = sb.evolve_emitters_2d_lattice(em_2m, L3, L3, t_prl3, J=1.0, dt=cfg.dt_prl3)
            res_4m = sb.directional_emission_plaquette(
                0.0, 0.05, J=1.0, n=3, phases=(1.0, -1.0, 1.0, -1.0), L=L3, t_grid=t_prl3, dt=cfg.dt_prl3
            )
            res_4p = sb.directional_emission_plaquette(
                0.0, 0.05, J=1.0, n=3, phases=(1.0, 1.0, 1.0, 1.0), L=L3, t_grid=t_prl3, dt=cfg.dt_prl3
            )

            # Crop panels (c, d, e) to match published framing: (b) full 512x512, (c,e) 256x256, (d) 40x40
            b_2p = np.abs(np.asarray(res_2p.final_bath_real)).astype(np.float32)
            b_2m = np.abs(np.asarray(res_2m.final_bath_real))[c3 - 128 : c3 + 128, c3 - 128 : c3 + 128].astype(np.float32)
            b_4m = np.abs(np.asarray(res_4m.final_bath_real))[c3 - 20 : c3 + 20, c3 - 20 : c3 + 20].astype(np.float32)
            b_4p = np.abs(np.asarray(res_4p.final_bath_real))[c3 - 128 : c3 + 128, c3 - 128 : c3 + 128].astype(np.float32)

            # 2. PRA Fig. 13: 4-QE perfect subradiance g = 0.05J, Delta = 0, n = 1..8, tJ in [0, 1000]
            t_13 = np.linspace(0.0, 1000.0, 251)
            ns_13 = np.arange(1, 9)
            pops_13 = np.zeros((len(ns_13), len(t_13)))
            r4_exact_13 = np.zeros(len(ns_13))
            for i, nv in enumerate(ns_13):
                c4 = sb.evolve_four_emitter_subradiant_exact(int(nv), 0.05, t_13, J=1.0, kappa=0.0)
                pops_13[i] = np.abs(np.asarray(c4)) ** 2
                r4_exact_13[i] = float(sb.four_emitter_subradiant_steady_amplitude(int(nv), 0.05, 1.0)) ** 2

            # Panel 13(b): Real-space trapped photon diamond for n = 8 at tJ = 1000 on 100x100 window
            Lt = cfg.L_trap
            ct = Lt // 2
            res_trap = sb.directional_emission_plaquette(
                0.0, 0.05, J=1.0, n=8, phases=(1.0, -1.0, 1.0, -1.0), L=Lt, t_grid=np.array([0.0, 1000.0]), dt=0.5
            )
            bath_13b = np.abs(np.asarray(res_trap.final_bath_real))[ct - 50 : ct + 50, ct - 50 : ct + 50].astype(np.float32)

            # 3. PRA Fig. 14(b): single-emitter 1/e time from the contour integral, which has no lattice
            t_14 = np.linspace(0.0, 360.0, 1441)
            contour_14 = np.stack([
                np.abs(np.asarray(sb.evolve_single_emitter_2d_exact(0.0, g, t_14, J=1.0))) ** 2 for g in _GS_MANY
            ])

            # 4. PRA Fig. 15(b): Bath loss kappa/g in {0, 0.01, 0.02, 0.05, 0.1}, n=1, g=0.1J, Delta=0
            t_15 = np.geomspace(0.01, 1e4, 240)
            k_ratios_15 = np.array([0.0, 0.01, 0.02, 0.05, 0.1])
            loss_15 = np.zeros((len(k_ratios_15), len(t_15)))
            for ik, kr in enumerate(k_ratios_15):
                c4_k = sb.evolve_four_emitter_subradiant_exact(1, 0.1, t_15, J=1.0, kappa=kr * 0.1)
                loss_15[ik] = np.maximum(1.0 - np.abs(np.asarray(c4_k)) ** 2, 1e-12)

            dt = time.perf_counter() - t0
            metrics = {
                "stage": "stage5",
                "wall_s": dt,
                "prl3_phi4m_t200": float(res_4m.collective_population[-1]),
                "prl3_phi4m_exact": float(sb.four_emitter_subradiant_steady_amplitude(3, 0.05, 1.0)) ** 2,
                "prl3_phi4p_t200": float(res_4p.collective_population[-1]),
                "fig13_n8_t1000": float(pops_13[-1, -1]),
                "fig13_n8_exact": float(r4_exact_13[-1]),
                "fig15_loss_t1e4": [float(loss_15[i, -1]) for i in range(len(k_ratios_15))],
            }
            arrays = {
                "t_prl3": t_prl3,
                "pop_2p": np.asarray(res_2p.collective_population),
                "pop_2m": np.asarray(res_2m.collective_population),
                "pop_4p": np.asarray(res_4p.collective_population),
                "pop_4m": np.asarray(res_4m.collective_population),
                "b_2p": b_2p, "b_2m": b_2m, "b_4m": b_4m, "b_4p": b_4p,
                "t_13": t_13, "ns_13": ns_13, "pops_13": pops_13, "r4_exact_13": r4_exact_13,
                "bath_13b": bath_13b,
                "gs_14": np.array(_GS_MANY), "t_cross_contour_14": _crossing_time(t_14, contour_14),
                "t_15": t_15, "k_ratios_15": k_ratios_15, "loss_15": loss_15,
            }
            print(
                f"[Stage 5: PRL Fig. 3 & PRA Figs. 13, 15] done in {dt:.2f}s "
                f"(|C4-(inf)|^2@n=8={metrics['fig13_n8_t1000']:.4f} vs {metrics['fig13_n8_exact']:.4f})"
            )
            return metrics, arrays

    return _fn


# ---------------------------------------------------------------------------
# Stage 6: lattice runs of the four- and many-emitter states at one side (PRA Figs. 13, 14)
# ---------------------------------------------------------------------------

_INV_E = math.exp(-1.0)
# Couplings of Fig. 14(b), with two weaker ones that bracket the published g = 0.05J series.
_GS_MANY = (0.035, 0.04, 0.05, 0.075, 0.1)


def _crossing_time(t: np.ndarray, pops: np.ndarray) -> np.ndarray:
    """First time each population falls to 1/e, linearly interpolated. NaN if it never does."""
    below = pops <= _INV_E
    i = np.argmax(below, axis=-1)
    p_hi = np.take_along_axis(pops, (i - 1)[..., None], axis=-1)[..., 0]
    p_lo = np.take_along_axis(pops, i[..., None], axis=-1)[..., 0]
    t_cross = t[i - 1] + (p_hi - _INV_E) / (p_hi - p_lo) * (t[i] - t[i - 1])
    return np.where(below.any(axis=-1), t_cross, np.nan)


def _compute_stage6(cfg: LatticeSizeTask):
    def _fn(run: Run):
        t0 = time.perf_counter()
        centre = cfg.L // 2
        if cfg.study == "four":
            # Fig. 13: g = 0.05J, emitters at distance 2n from the centre with alternating signs.
            ns = np.arange(1, 9)
            t = np.linspace(0.0, 1000.0, 1001)
            corners = np.array([(0, -2), (-2, 0), (0, 2), (2, 0)])
            positions = centre + ns[:, None, None] * corners
            couplings = np.full((len(ns), 4), 0.05)
            amplitudes = np.tile([0.5, -0.5, 0.5, -0.5], (len(ns), 1))
            arrays = {"t": t, "ns": ns}
        else:
            # Fig. 14: N_e emitters at (2j, 2j) in the symmetric state. A configuration with
            # fewer than 15 emitters is padded by uncoupled sites on the edge of the lattice.
            nes = np.arange(1, 16)
            t = np.linspace(0.0, 360.0, 1441)
            j = np.arange(nes[-1])
            active = j < nes[:, None]
            diagonal = centre - (nes[:, None] - 1) + 2 * j
            one_g = np.where(active[..., None], diagonal[..., None], np.stack([j, 0 * j], axis=-1))
            positions = np.tile(one_g, (len(_GS_MANY), 1, 1))
            couplings = (np.array(_GS_MANY)[:, None, None] * active).reshape(-1, nes[-1])
            amplitudes = np.tile(active / np.sqrt(nes[:, None]), (len(_GS_MANY), 1))
            arrays = {"t": t, "nes": nes, "gs": np.array(_GS_MANY)}

        amp = sb.evolve_emitter_batch_2d(positions, couplings, amplitudes, cfg.L, t, dt=cfg.dt, batch_size=8)
        pops = np.abs(np.asarray(amp)) ** 2
        if cfg.study == "four":
            arrays["pops"] = pops
            metrics = {"pop_n8_t1000": float(pops[-1, -1])}
        else:
            pops = pops.reshape(len(_GS_MANY), len(nes), len(t))
            t_cross = _crossing_time(t, pops)
            arrays |= {"pops": pops.astype(np.float32), "t_cross": t_cross}
            metrics = {"rate_ratio_15": [float(x) for x in t_cross[:, 0] / t_cross[:, -1]]}
        metrics |= {"stage": "stage6", "wall_s": time.perf_counter() - t0, "device": jax.devices()[0].device_kind}
        print(f"[Stage 6: {cfg.study} emitters, L = {cfg.L}] {metrics}")
        return metrics, arrays

    return _fn


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------


def _save_fig_pair(fig, pdf_name: str, webp_name: str, dpi: int) -> None:
    plotting.savefig(fig, BENCH_DIR / pdf_name, webp=ASSETS_DIR / webp_name, dpi=dpi, close=True)


def _draw_1d_contour_diagram(ax) -> None:
    """Clean complex-plane Bromwich contour diagram for 1D chain (PRA Fig. 3a)."""
    ax.set_xlim(-3.8, 3.8)
    ax.set_ylim(-2.6, 1.3)
    ax.axis("off")
    # Real and imaginary axes
    ax.annotate("", xy=(3.5, 0), xytext=(-3.5, 0), arrowprops=dict(arrowstyle="->", color=plotting.INK, lw=0.9))
    ax.annotate("", xy=(0, 1.15), xytext=(0, -2.4), arrowprops=dict(arrowstyle="->", color=plotting.INK, lw=0.9))
    ax.text(3.4, -0.28, r"$\mathrm{Re}(z)$", ha="right", fontsize=8.5)
    ax.text(0.15, 1.05, r"$\mathrm{Im}(z)$", ha="left", fontsize=8.5)

    # Branch cuts at +-2J
    for x_cut in (-1.7, 1.7):
        ax.plot([x_cut - 0.06, x_cut - 0.06, x_cut + 0.06, x_cut + 0.06], [-2.1, 0.0, 0.0, -2.1], color=plotting.BLUE, lw=1.4)
    ax.text(-2.05, -1.1, "Branch cut", rotation=90, va="center", ha="center", color=plotting.BLUE, fontsize=7.5)
    ax.text(2.05, -1.1, "Branch cut", rotation=-90, va="center", ha="center", color=plotting.BLUE, fontsize=7.5)

    # Bound state poles (red) and unstable pole (teal/green)
    ax.scatter([-2.65, 2.65], [0.0, 0.0], facecolors="none", edgecolors=plotting.RUST, s=42, lw=1.4, zorder=5)
    ax.scatter([-0.55], [-0.45], facecolors="none", edgecolors=plotting.TEAL, s=42, lw=1.4, zorder=5)
    ax.text(0.0, 0.85, "Bound states (LBS / UBS)", ha="center", color=plotting.RUST, fontsize=8)
    ax.annotate("", xy=(-2.6, 0.12), xytext=(-1.1, 0.78), arrowprops=dict(arrowstyle="->", color=plotting.RUST, lw=0.9))
    ax.annotate("", xy=(2.6, 0.12), xytext=(1.1, 0.78), arrowprops=dict(arrowstyle="->", color=plotting.RUST, lw=0.9))
    ax.annotate("Unstable pole", xy=(-0.55, -0.58), xytext=(0.15, -1.35),
                ha="center", color=plotting.TEAL, fontsize=8,
                arrowprops=dict(arrowstyle="->", color=plotting.TEAL, lw=0.9))

    # Integration contour (1st RS solid orange/gold, 2nd RS dashed)
    col_c = plotting.GOLD
    ax.plot([-3.1, 3.1], [0.22, 0.22], color=col_c, lw=1.3)
    # Outer left/right arcs (1st RS)
    th_l = np.linspace(np.pi, 1.38 * np.pi, 40)
    ax.plot(-1.7 + 1.4 * np.cos(th_l), 0.22 + 2.3 * np.sin(th_l), color=col_c, lw=1.2)
    th_r = np.linspace(0.0, -0.38 * np.pi, 40)
    ax.plot(1.7 + 1.4 * np.cos(th_r), 0.22 + 2.3 * np.sin(th_r), color=col_c, lw=1.2)
    # Branch cut detours: solid on 1st RS outer side, dashed on 2nd RS inner side
    ax.plot([-1.85, -1.85], [0.15, -2.05], color=col_c, lw=1.2)
    ax.plot([-1.55, -1.55], [-2.05, 0.15], color=col_c, lw=1.2, ls="--")
    ax.plot([1.55, 1.55], [0.15, -2.05], color=col_c, lw=1.2, ls="--")
    ax.plot([1.85, 1.85], [-2.05, 0.15], color=col_c, lw=1.2)
    ax.plot([-1.55, 1.55], [-2.05, -2.05], color=col_c, lw=1.2, ls="--")
    ax.text(-2.75, -1.0, "1st RS", color=col_c, fontsize=7.5)
    ax.text(2.35, -1.0, "1st RS", color=col_c, fontsize=7.5)
    ax.text(0.55, -1.88, "2nd RS", color=col_c, fontsize=7.5)
    ax.text(-3.65, 1.05, "(a)", fontsize=10, fontweight="bold")


def _draw_2d_contour_diagram(ax) -> None:
    """Clean 3-sheet complex-plane Bromwich contour diagram for 2D bath (PRA Fig. 7a)."""
    ax.set_xlim(-3.8, 3.8)
    ax.set_ylim(-2.6, 1.3)
    ax.axis("off")
    ax.annotate("", xy=(3.5, 0), xytext=(-3.5, 0), arrowprops=dict(arrowstyle="->", color=plotting.INK, lw=0.9))
    ax.annotate("", xy=(0, 1.15), xytext=(0, -2.4), arrowprops=dict(arrowstyle="->", color=plotting.INK, lw=0.9))
    ax.text(3.4, -0.28, r"$\mathrm{Re}(z)$", ha="right", fontsize=8.5)
    ax.text(0.15, -2.35, r"$\mathrm{Im}(z)$", ha="left", fontsize=8.5)

    # Three vertical branch cuts: -4J, 0 (Van Hove MBC), +4J
    for x_cut in (-1.8, 0.0, 1.8):
        ax.plot([x_cut - 0.05, x_cut - 0.05, x_cut + 0.05, x_cut + 0.05], [-2.1, 0.0, 0.0, -2.1], color=plotting.BLUE, lw=1.4)
    ax.text(-2.15, -1.1, "LBC", rotation=90, va="center", ha="center", color=plotting.BLUE, fontsize=7.5)
    ax.text(0.28, -1.65, "MBC", rotation=90, va="center", ha="center", color=plotting.BLUE, fontsize=7.5)
    ax.text(2.15, -1.1, "UBC", rotation=-90, va="center", ha="center", color=plotting.BLUE, fontsize=7.5)

    # Bound states (red) and two unstable poles UPII, UPIII (teal)
    ax.scatter([-2.7, 2.7], [0.0, 0.0], facecolors="none", edgecolors=plotting.RUST, s=42, lw=1.4, zorder=5)
    ax.scatter([-0.85, 0.85], [-0.55, -0.55], facecolors="none", edgecolors=plotting.TEAL, s=42, lw=1.4, zorder=5)
    ax.text(0.0, 0.88, "Bound states (LBS / UBS)", ha="center", color=plotting.RUST, fontsize=8)
    ax.annotate("", xy=(-2.65, 0.12), xytext=(-1.1, 0.80), arrowprops=dict(arrowstyle="->", color=plotting.RUST, lw=0.9))
    ax.annotate("", xy=(2.65, 0.12), xytext=(1.1, 0.80), arrowprops=dict(arrowstyle="->", color=plotting.RUST, lw=0.9))
    ax.text(-0.85, -0.32, "UPII", ha="center", color=plotting.TEAL, fontsize=7.5)
    ax.text(0.85, -0.32, "UPIII", ha="center", color=plotting.TEAL, fontsize=7.5)

    col_c = plotting.GOLD
    ax.plot([-3.2, 3.2], [0.22, 0.22], color=col_c, lw=1.3)
    ax.plot([-1.95, -1.95], [0.15, -2.05], color=col_c, lw=1.2)
    ax.plot([-1.65, -1.65], [-2.05, 0.15], color=col_c, lw=1.2, ls="--")
    ax.plot([-0.15, -0.15], [0.15, -2.05], color=col_c, lw=1.2, ls="--")
    ax.plot([0.15, 0.15], [-2.05, 0.15], color=col_c, lw=1.2, ls="--")
    ax.plot([1.65, 1.65], [0.15, -2.05], color=col_c, lw=1.2, ls="--")
    ax.plot([1.95, 1.95], [-2.05, 0.15], color=col_c, lw=1.2)
    ax.plot([-1.65, -0.15], [-2.05, -2.05], color=col_c, lw=1.2, ls="--")
    ax.plot([0.15, 1.65], [-2.05, -2.05], color=col_c, lw=1.2, ls="--")
    ax.text(-2.85, -1.0, "1st RS", color=col_c, fontsize=7.5)
    ax.text(2.4, -1.0, "1st RS", color=col_c, fontsize=7.5)
    ax.text(-0.9, -1.85, "2nd RS", ha="center", color=col_c, fontsize=7.5)
    ax.text(0.9, -1.85, "3rd RS", ha="center", color=col_c, fontsize=7.5)
    ax.text(-3.65, 1.05, "(a)", fontsize=10, fontweight="bold")


def _draw_optical_lattice_scheme(ax) -> None:
    """Clean Matplotlib schematic of state-dependent optical lattice (PRA Fig. 15a)."""
    ax.set_xlim(-3.2, 3.2)
    ax.set_ylim(-0.3, 3.2)
    ax.axis("off")
    x = np.linspace(-2.6, 2.6, 300)
    # Deep blue potential for localized emitter atoms b_i
    v_b = 0.55 + 0.45 * np.cos(2.5 * x)
    ax.plot(x, v_b, color=plotting.BLUE, lw=1.6)
    ax.axhline(0.55, xmin=0.08, xmax=0.92, color=plotting.INK, lw=0.8)
    for xc in (-1.256, 0.0, 1.256):
        w = 0.55 * np.exp(-((x - xc) / 0.28) ** 2)
        ax.fill_between(x, 0.0, w, color=plotting.BLUE, alpha=0.22)
    ax.scatter([0.0], [0.55], color=plotting.BLUE, s=65, zorder=5)
    ax.text(-2.85, 0.85, r"$b_i$", fontsize=9.5, color=plotting.INK)
    ax.text(2.75, 0.55, r"$\omega_e$", va="center", fontsize=9.5, color=plotting.INK)

    # Shallow red potential for hopping bath atoms a_k
    v_a = 1.95 + 0.07 * np.cos(2.5 * x)
    ax.plot(x, v_a, color=plotting.RUST, lw=1.4)
    ax.axhline(1.95, xmin=0.08, xmax=0.92, color=plotting.INK, lw=0.8)
    ax.scatter([0.0], [1.95], color=plotting.RUST, s=75, zorder=5)
    ax.text(0.32, 2.20, r"$a_{\mathbf{k}}$", fontsize=9.5, color=plotting.INK)
    ax.text(2.75, 1.95, r"$\omega_a$", va="center", fontsize=9.5, color=plotting.INK)
    ax.annotate("", xy=(-0.95, 1.75), xytext=(-0.18, 1.90),
                arrowprops=dict(arrowstyle="<->", connectionstyle="arc3,rad=0.25", color=plotting.RUST, lw=1.1))
    ax.annotate("", xy=(0.95, 1.75), xytext=(0.18, 1.90),
                arrowprops=dict(arrowstyle="<->", connectionstyle="arc3,rad=-0.25", color=plotting.RUST, lw=1.1))
    ax.text(0.65, 1.48, r"$J$", color=plotting.RUST, fontsize=9.5)

    # Coupling g and auxiliary Raman level
    ax.annotate("", xy=(0.0, 1.82), xytext=(0.0, 0.68),
                arrowprops=dict(arrowstyle="<->", color=plotting.INK, lw=1.2))
    ax.text(0.14, 1.25, r"$g$", fontsize=9.5, color=plotting.INK)
    ax.axhline(2.95, xmin=0.1, xmax=0.9, color=plotting.INK, lw=1.1)
    ax.axhline(2.78, xmin=0.1, xmax=0.9, color=plotting.GRAY, lw=0.8, ls=":")
    ax.text(2.75, 2.88, r"$\omega_{\mathrm{aux}}$", va="center", fontsize=9.5)
    ax.annotate("", xy=(-0.32, 2.78), xytext=(-0.32, 0.58),
                arrowprops=dict(arrowstyle="<->", color=plotting.GRAY, lw=0.7))
    ax.annotate("", xy=(-0.14, 2.78), xytext=(-0.14, 1.98),
                arrowprops=dict(arrowstyle="<->", color=plotting.GRAY, lw=0.7))
    ax.text(-3.05, 2.95, "(a)", fontsize=10, fontweight="bold")


# ---------------------------------------------------------------------------
# All 18 1-to-1 figure renderers
# ---------------------------------------------------------------------------


def render_all_figures(s1: dict, s2: dict, s3: dict, s4: dict, s5: dict, s6: dict, dpi: int) -> float:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes

    t0 = time.perf_counter()
    # Clean blue-white-amber field colormap resembling the paper's bath amplitude plots
    bath_cmap = LinearSegmentedColormap.from_list(
        "bath_field", ["#2855d8", "#6593eb", "#eef2f8", "#f3c552", "#c73524"], N=256
    )

    with plotting.style():
        # ===================================================================
        # 1. PRL Fig. 1 (arXiv:1705.06673 Fig. 1): 3D dispersion + 2D DOS
        # ===================================================================
        fig = plt.figure(figsize=(6.8, 3.2))
        ax1 = fig.add_subplot(1, 2, 1, projection="3d")
        kxs, kys = np.meshgrid(s1["ks_s"], s1["ks_s"], indexing="ij")
        ax1.plot_surface(kxs, kys, s1["ws"], cmap="turbo", edgecolor="none", alpha=0.92, antialiased=True)
        # Highlight omega(k) = 0 diamond contour: |kx| + |ky| = pi
        sq_x = np.array([np.pi, 0.0, -np.pi, 0.0, np.pi])
        sq_y = np.array([0.0, np.pi, 0.0, -np.pi, 0.0])
        ax1.plot(sq_x, sq_y, np.zeros_like(sq_x), color="black", lw=2.2, zorder=10)
        ax1.set_xlabel(r"$k_x$", labelpad=2)
        ax1.set_ylabel(r"$k_y$", labelpad=2)
        ax1.set_zlabel(r"$\omega(\mathbf{k})/J$", labelpad=2)
        ax1.set_xlim(-np.pi, np.pi)
        ax1.set_ylim(-np.pi, np.pi)
        ax1.set_zlim(-4, 4)
        ax1.set_xticks([-2, 0, 2])
        ax1.set_yticks([-2, 0, 2])
        ax1.set_zticks([-4, -2, 0, 2, 4])
        ax1.view_init(elev=24, azim=-48)
        ax1.text2D(0.02, 0.92, "(a)", transform=ax1.transAxes, fontsize=10, fontweight="bold")
        ax1.text2D(0.32, 0.14, r"$\omega(\mathbf{k})/J = 0$", transform=ax1.transAxes, fontsize=8.5)

        ax2 = fig.add_subplot(1, 2, 2)
        e_g = s1["e_grid"]
        mask = np.abs(e_g) <= 5.0
        dos_clip = np.minimum(s1["dos"][mask], 0.55)
        ax2.plot(e_g[mask], dos_clip, color=plotting.INK, lw=1.35)
        in_band = np.abs(e_g[mask]) < 4.0
        ax2.fill_between(e_g[mask], 0.0, dos_clip, where=in_band, color=plotting.BLUE, alpha=0.22)
        ax2.set_xlim(-5.0, 5.0)
        ax2.set_ylim(-0.02, 0.58)
        ax2.set_xticks([-4, 0, 4])
        ax2.set_yticks([])
        ax2.set_xlabel(r"$E/J$")
        ax2.set_ylabel(r"$D(E)$ (arb. units)", labelpad=22)
        ax2.text(0.04, 0.90, "(b)", transform=ax2.transAxes, fontsize=10, fontweight="bold")
        _save_fig_pair(fig, "repro_1705_06673_fig1.pdf", "repro_1705_06673_fig1.webp", dpi)

        # ===================================================================
        # 2. PRL Fig. 2 (arXiv:1705.06673 Fig. 2): Single QE dynamics + maps
        # ===================================================================
        fig = plt.figure(figsize=(5.4, 6.2))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0])
        ax_top = fig.add_subplot(gs[0, :])
        t_lin = s3["t_lin"]
        # Indices in deltas_11 = [-5, -4.5, -4, -3.5, -3, -2.5, -2, -1.5, -1, -0.5, 0]
        styles_prl2 = [
            (4, "-3", plotting.RUST, "^"),
            (6, "-2", plotting.TEAL, "p"),
            (8, "-1", plotting.GOLD, ">"),
            (10, "0", plotting.PLUM, "D"),
        ]
        stride = 8
        for idx11, lbl, col, mk in styles_prl2:
            ax_top.plot(
                t_lin[::stride], s3["pops_11"][idx11, ::stride],
                marker=mk, markersize=3.8, markerfacecolor="white",
                markeredgecolor=col, color=col, lw=0.7, label=rf"$\Delta/J = {lbl}$",
            )
        ax_top.set_xlim(0, 400)
        ax_top.set_ylim(0, 1.18)
        ax_top.set_xlabel(r"$tJ$")
        ax_top.set_ylabel(r"$|C_e(t)|^2$")
        ax_top.legend(loc="center right", bbox_to_anchor=(0.98, 0.34), ncol=1, fontsize=7.5)
        ax_top.text(0.03, 0.08, "(a)", transform=ax_top.transAxes, fontsize=10, fontweight="bold")

        ax_ins = inset_axes(ax_top, width="60%", height="46%", loc="upper right", borderpad=0.9)
        ax_ins.loglog(s3["t_log"], s3["pops_vh_log"][0], color=plotting.PLUM, lw=1.4)
        ax_ins.set_xlim(0.1, 1e4)
        ax_ins.set_ylim(1e-8, 3.0)
        ax_ins.set_xticks([0.1, 1, 10, 100, 1000, 1e4])
        ax_ins.set_yticks([1e-6, 1.0])
        ax_ins.set_xlabel(r"$tJ$", fontsize=7.5, labelpad=1)
        ax_ins.tick_params(labelsize=6.8)
        ax_ins.text(0.08, 0.22, r"$\Delta/J = 0$", transform=ax_ins.transAxes, color=plotting.PLUM, fontsize=7.8)

        for col_i, (map_i, panel_lbl, det_lbl) in enumerate([(0, "(b)", r"$\Delta/J = -3$"), (3, "(c)", r"$\Delta/J = 0$")]):
            ax_m = fig.add_subplot(gs[1, col_i])
            field = s3["bath_r_maps"][map_i]
            vmax = float(np.percentile(field, 99.92))
            ax_m.imshow(field.T, origin="lower", cmap=bath_cmap, vmin=0.0, vmax=max(vmax, 1e-6), extent=[0, field.shape[0], 0, field.shape[1]])
            ax_m.set_xlabel(r"$n_x$")
            if col_i == 0:
                ax_m.set_ylabel(r"$n_y$")
            else:
                ax_m.set_yticklabels([])
            ax_m.text(0.06, 0.88, r"$|C_{\mathbf{n}}|$", transform=ax_m.transAxes, color="white", fontsize=8.5)
            ax_m.text(0.84, 0.88, panel_lbl, transform=ax_m.transAxes, color="white", fontsize=10, fontweight="bold")
            ax_m.text(0.5, 0.08, det_lbl, transform=ax_m.transAxes, color="white", ha="center", fontsize=8.5)
        _save_fig_pair(fig, "repro_1705_06673_fig2.pdf", "repro_1705_06673_fig2.webp", dpi)

        # ===================================================================
        # 3. PRL Fig. 3 (arXiv:1705.06673 Fig. 3): 2-QE and 4-QE collective
        # ===================================================================
        fig = plt.figure(figsize=(5.4, 7.6))
        gs = fig.add_gridspec(3, 2, height_ratios=[1.1, 1.0, 1.0])
        ax_a = fig.add_subplot(gs[0, :])
        t3 = s5["t_prl3"]
        ax_a.plot(t3, s5["pop_4m"], color=plotting.BLUE, ls=":", lw=1.9, label=r"$|\Phi_{4,-}\rangle$")
        ax_a.plot(t3, s5["pop_2m"], color=plotting.INK, ls="-", lw=1.6, label=r"$|\Phi_{2,-}\rangle$")
        ax_a.plot(t3, s5["pop_2p"], color=plotting.RUST, ls="--", lw=1.6, label=r"$|\Phi_{2,+}\rangle$")
        ax_a.plot(t3, s5["pop_4p"], color=plotting.TEAL, ls="-.", lw=1.6, label=r"$|\Phi_{4,+}\rangle$")
        ax_a.set_xlim(0, 200)
        ax_a.set_ylim(0, 1.1)
        ax_a.set_xlabel(r"$tJ$")
        ax_a.set_ylabel(r"$|C_\alpha(t)|^2$")
        ax_a.legend(loc="lower left", ncol=2, fontsize=8)
        ax_a.text(0.90, 0.78, "(a)", transform=ax_a.transAxes, fontsize=10, fontweight="bold")

        panels_3 = [
            (gs[1, 0], s5["b_2p"], "(b)", r"$|\Phi_{2,+}\rangle$", True, False),
            (gs[1, 1], s5["b_2m"], "(c)", r"$|\Phi_{2,-}\rangle$", False, False),
            (gs[2, 0], s5["b_4m"], "(d)", r"$|\Phi_{4,-}\rangle$", True, True),
            (gs[2, 1], s5["b_4p"], "(e)", r"$|\Phi_{4,+}\rangle$", False, True),
        ]
        for gspec, fld, plbl, stlbl, show_y, show_x in panels_3:
            axm = fig.add_subplot(gspec)
            vmax = float(np.percentile(fld, 99.92)) if plbl != "(d)" else float(np.max(fld))
            axm.imshow(fld.T, origin="lower", cmap=bath_cmap, vmin=0.0, vmax=max(vmax, 1e-6), extent=[0, fld.shape[0], 0, fld.shape[1]])
            if show_y:
                axm.set_ylabel(r"$n_y$")
            if show_x:
                axm.set_xlabel(r"$n_x$")
            axm.text(0.06 if plbl == "(b)" else 0.80, 0.86, plbl, transform=axm.transAxes, color="white", fontsize=10, fontweight="bold")
            axm.text(0.50, 0.08, stlbl, transform=axm.transAxes, color="white", ha="center", fontsize=8.5)
        _save_fig_pair(fig, "repro_1705_06673_fig3.pdf", "repro_1705_06673_fig3.webp", dpi)

        # ===================================================================
        # 4. PRA Fig. 1 (arXiv:1705.06677 Fig. 1): Contours+v_g & Self-Energy
        # ===================================================================
        fig = plt.figure(figsize=(5.0, 6.4))
        gs = fig.add_gridspec(2, 1, height_ratios=[1.25, 1.0])
        ax_1a = fig.add_subplot(gs[0])
        im = ax_1a.imshow(
            s1["wm"].T, origin="lower", extent=[-np.pi, np.pi, -np.pi, np.pi],
            cmap="Spectral_r", vmin=-4.0, vmax=4.0, aspect="equal",
        )
        # Iso-energy contour arrows for E/J = -3, -2, -1, 0
        cs = ax_1a.contour(s1["ks_m"], s1["ks_m"], s1["wm"].T, levels=[-3.0, -2.0, -1.0, 0.0], colors="none")
        for segs in cs.allsegs:
            for seg in segs:
                if len(seg) < 8:
                    continue
                pts = seg[:: max(1, len(seg) // 28)]
                vx = 2.0 * np.sin(pts[:, 0])
                vy = 2.0 * np.sin(pts[:, 1])
                ax_1a.quiver(pts[:, 0], pts[:, 1], vx, vy, color="black", scale=28, width=0.0045, headwidth=3.2)
        cb = fig.colorbar(im, ax=ax_1a, fraction=0.046, pad=0.03)
        cb.set_label(r"$\omega(\mathbf{k})/J$")
        cb.set_ticks([-4, 0, 4])
        ax_1a.set_xlabel(r"$k_x$")
        ax_1a.set_ylabel(r"$k_y$")
        ax_1a.set_xticks([-2, 0, 2])
        ax_1a.set_yticks([-2, 0, 2])
        ax_1a.text(0.04, 0.90, "(a)", transform=ax_1a.transAxes, color="white", fontsize=10, fontweight="bold")

        ax_1b = fig.add_subplot(gs[1])
        eg = s1["e_grid"]
        # Split real part across E=0 to avoid vertical jump line
        m_neg = eg < 0
        m_pos = eg > 0
        ax_1b.plot(eg, np.minimum(s1["gamma_half"], 1.15), color=plotting.INK, lw=1.35, label=r"$\Gamma_e/(2J)$")
        ax_1b.plot(eg[m_neg], np.clip(s1["delta_w"][m_neg], -0.75, 0.75), color=plotting.RUST, ls="--", lw=1.35, label=r"$\delta\omega_e/J$")
        ax_1b.plot(eg[m_pos], np.clip(s1["delta_w"][m_pos], -0.75, 0.75), color=plotting.RUST, ls="--", lw=1.35)
        ax_1b.set_xlim(-6, 6)
        ax_1b.set_ylim(-0.75, 1.15)
        ax_1b.set_xlabel(r"$E/J$")
        ax_1b.set_ylabel(r"$\delta\omega_e/J,\;\Gamma_e/(2J)$")
        ax_1b.legend(loc="upper right", fontsize=8)
        ax_1b.text(0.03, 0.88, "(b)", transform=ax_1b.transAxes, fontsize=10, fontweight="bold")
        _save_fig_pair(fig, "repro_1705_06677_fig1.pdf", "repro_1705_06677_fig1.webp", dpi)

        # ===================================================================
        # 5. PRA Fig. 2 (arXiv:1705.06677 Fig. 2): 1D single QE dynamics
        # ===================================================================
        fig, ax = plt.subplots(figsize=(5.0, 3.2))
        st_1d = [
            (r"$\Delta = -3J$", plotting.GRAY, "s"),
            (r"$\Delta = -2J$", plotting.BLUE, "o"),
            (r"$\Delta = -J$", plotting.RUST, "^"),
            (r"$\Delta = 0$", plotting.TEAL, "p"),
        ]
        for i, (lbl, col, mk) in enumerate(st_1d):
            ax.plot(
                s2["t_fig2"][::5], s2["pops_fig2"][i, ::5],
                marker=mk, markersize=4.5, markerfacecolor="white",
                markeredgecolor=col, color=col, lw=0.8, label=lbl,
            )
        ax.set_xlim(-0.5, 40.5)
        ax.set_ylim(-0.02, 1.1)
        ax.set_xlabel(r"$tJ$")
        ax.set_ylabel(r"$|C_e(t)|^2$")
        ax.legend(loc="center right", fontsize=8)
        _save_fig_pair(fig, "repro_1705_06677_fig2.pdf", "repro_1705_06677_fig2.webp", dpi)

        # ===================================================================
        # 6. PRA Fig. 3 (arXiv:1705.06677 Fig. 3): 1D single QE contour+poles
        # ===================================================================
        fig = plt.figure(figsize=(4.8, 7.8))
        gs = fig.add_gridspec(3, 1, height_ratios=[1.15, 1.0, 0.9])
        _draw_1d_contour_diagram(fig.add_subplot(gs[0]))
        ax_b = fig.add_subplot(gs[1])
        d1 = s2["deltas_1d"]
        ax_b.plot(d1[s2["s1_lbs"] > 1e-3], s2["s1_lbs"][s2["s1_lbs"] > 1e-3], "s", ms=3.5, color=plotting.INK, mfc="#c8cfd4", label="LBS")
        ax_b.plot(d1[s2["s1_ubs"] > 1e-3], s2["s1_ubs"][s2["s1_ubs"] > 1e-3], "o", ms=3.5, color=plotting.BLUE, mfc="white", label="UBS")
        ax_b.plot(d1[s2["s1_up2"] > 1e-3], s2["s1_up2"][s2["s1_up2"] > 1e-3], "^", ms=3.5, color=plotting.RUST, mfc="white", label="UP")
        ax_b.plot(d1, s2["s1_lbc"], "p", ms=3.2, color=plotting.TEAL, mfc="white", label="LBC")
        ax_b.plot(d1, s2["s1_ubc"], ">", ms=3.2, color=plotting.GOLD, mfc="white", label="UBC")
        ax_b.set_xlim(-4, 4)
        ax_b.set_ylim(-0.02, 1.12)
        ax_b.set_ylabel("Contributions")
        ax_b.set_xticklabels([])
        ax_b.legend(loc="center", bbox_to_anchor=(0.5, 0.56), ncol=3, fontsize=7)
        ax_b.text(0.92, 0.12, "(b)", transform=ax_b.transAxes, fontsize=10, fontweight="bold")

        ax_c = fig.add_subplot(gs[2])
        d_dense = np.linspace(-4.0, 4.0, 600)
        markov_1d = 2.0 * np.pi * (0.4**2) * np.asarray(sb.bath_dos_1d(d_dense, J=1.0))
        ax_c.plot(d_dense, np.minimum(markov_1d, 0.6), color=plotting.INK, lw=1.3, label="Markov")
        ax_c.plot(d1[::2], s2["s1_gam2"][::2], "^", ms=3.8, color=plotting.RUST, mfc="white", label="UP")
        ax_c.set_xlim(-4, 4)
        ax_c.set_ylim(-0.01, 0.52)
        ax_c.set_xlabel(r"$\Delta/J$")
        ax_c.set_ylabel(r"$\Gamma_{\mathrm{UP}}/J,\;\Gamma_e(\Delta)/J$")
        ax_c.legend(loc="center left", fontsize=8)
        ax_c.text(0.92, 0.85, "(c)", transform=ax_c.transAxes, fontsize=10, fontweight="bold")
        _save_fig_pair(fig, "repro_1705_06677_fig3.pdf", "repro_1705_06677_fig3.webp", dpi)

        # ===================================================================
        # 7. PRA Fig. 4 (arXiv:1705.06677 Fig. 4): 1D two QEs n12 = 1, 2
        # ===================================================================
        fig, axes = plt.subplots(2, 3, figsize=(8.8, 4.8))
        d1 = s2["deltas_1d"]
        d_d = np.linspace(-2.2, 2.2, 500)
        dos_1d = np.asarray(sb.bath_dos_1d(d_d, J=1.0))
        k_1d = np.arccos(np.clip(-d_d / 2.0, -1.0, 1.0))
        gam_m_1d = 2.0 * np.pi * (0.4**2) * dos_1d

        rows_f4 = [
            (0, 1, "n1p", "n1m", "(a)", "(b)", "(c)"),
            (1, 2, "n2p", "n2m", "(d)", "(e)", "(f)"),
        ]
        for row_i, n12_val, kp, km, la, lb, lc in rows_f4:
            for col_i, key, plbl, ttl in [(0, kp, la, "Symmetric"), (1, km, lb, "Antisymmetric")]:
                ax = axes[row_i, col_i]
                ax.plot(d1[s2[f"{key}_lbs"] > 1e-3], s2[f"{key}_lbs"][s2[f"{key}_lbs"] > 1e-3], "s", ms=3, color=plotting.INK, mfc="#c8cfd4", label="LBS")
                ax.plot(d1[s2[f"{key}_ubs"] > 1e-3], s2[f"{key}_ubs"][s2[f"{key}_ubs"] > 1e-3], "o", ms=3, color=plotting.BLUE, mfc="white", label="UBS")
                ax.plot(d1[s2[f"{key}_up2"] > 1e-3], s2[f"{key}_up2"][s2[f"{key}_up2"] > 1e-3], "^", ms=3, color=plotting.RUST, mfc="white", label="UP")
                if n12_val == 1:
                    ax.plot(d1, s2[f"{key}_lbc"], "p", ms=2.6, color=plotting.TEAL, mfc="white", label="LBC")
                    ax.plot(d1, s2[f"{key}_ubc"], ">", ms=2.6, color=plotting.GOLD, mfc="white", label="UBC")
                else:
                    # At n12 = 2 each cut integral diverges logarithmically at t = 0. Only the sum is defined.
                    ax.plot(d1, s2[f"{key}_bc"], "D", ms=2.4, color=plotting.TEAL, mfc="white", label="LBC + UBC")
                ax.set_xlim(-4, 4)
                ax.set_ylim(-0.02, 1.2)
                if row_i == 0:
                    ax.set_title(ttl, loc="center", fontsize=9)
                    ax.set_xticklabels([])
                else:
                    ax.set_xlabel(r"$\Delta/J$")
                if col_i == 0:
                    ax.set_ylabel("Contributions")
                else:
                    ax.set_yticklabels([])
                ax.text(0.04, 0.88, plbl, transform=ax.transAxes, fontsize=9.5, fontweight="bold")
                ax.text(0.50, 0.44, rf"$n_{{12}} = {n12_val}$", transform=ax.transAxes, ha="center", fontsize=8.5)
                if col_i == 0:
                    ax.legend(loc="center", bbox_to_anchor=(0.5, 0.30), ncol=2, fontsize=6.5)

            ax_r = axes[row_i, 2]
            gp_mark = np.where(np.abs(d_d) < 2.0, gam_m_1d * (1.0 + np.cos(k_1d * n12_val)), 0.0)
            gm_mark = np.where(np.abs(d_d) < 2.0, gam_m_1d * (1.0 - np.cos(k_1d * n12_val)), 0.0)
            ax_r.plot(d_d, np.minimum(gp_mark, 1.2), color=plotting.INK, lw=1.2, label=r"$\Gamma_+$ Markov")
            ax_r.plot(d_d, np.minimum(gm_mark, 1.2), color=plotting.BLUE, lw=1.2, label=r"$\Gamma_-$ Markov")
            mask_in = np.abs(d1) <= 2.2
            ax_r.plot(d1[mask_in], s2[f"{kp}_gam2"][mask_in], "s", ms=3.2, color=plotting.INK, mfc="#c8cfd4")
            ax_r.plot(d1[mask_in], s2[f"{km}_gam2"][mask_in], "o", ms=3.2, color=plotting.BLUE, mfc="white")
            ax_r.set_xlim(-2.2, 2.2)
            ax_r.set_ylim(-0.02, 1.02)
            ax_r.set_ylabel(r"$\Gamma_\pm / J$")
            if row_i == 0:
                ax_r.set_xticklabels([])
                ax_r.legend(loc="upper center", fontsize=7)
            else:
                ax_r.set_xlabel(r"$\Delta/J$")
            ax_r.text(0.86, 0.86, lc, transform=ax_r.transAxes, fontsize=9.5, fontweight="bold")
            ax_r.text(0.50, 0.68, rf"$n_{{12}} = {n12_val},\; g/J = 0.4$", transform=ax_r.transAxes, ha="center", fontsize=8)
        _save_fig_pair(fig, "repro_1705_06677_fig4.pdf", "repro_1705_06677_fig4.webp", dpi)

        # ===================================================================
        # 8. PRA Fig. 5 (arXiv:1705.06677 Fig. 5): 1D subradiance + bath map
        # ===================================================================
        fig = plt.figure(figsize=(4.8, 7.6))
        gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.0, 1.0])
        cols_6 = [plotting.INK, plotting.BLUE, plotting.RUST, plotting.TEAL, plotting.GOLD, plotting.PLUM]
        mks_6 = ["s", "o", "^", "p", ">", "D"]

        ax_5a = fig.add_subplot(gs[0])
        for i in range(len(s2["n12_5a"])):
            ax_5a.axhline(s2["rsb_5a"][i], color=cols_6[i], lw=0.75, alpha=0.8)
            ax_5a.plot(
                s2["t_5a"][::4], s2["pops_5a"][i, ::4],
                marker=mks_6[i], ms=3.3, mfc="white", mec=cols_6[i], color=cols_6[i], lw=0.6,
                label=rf"$n_{{12}}={int(s2['n12_5a'][i])}$",
            )
        ax_5a.set_xlim(0, 40)
        ax_5a.set_ylim(0.76, 1.04)
        ax_5a.set_ylabel(r"$|C_{\mathrm{sb}}(t)|^2$")
        ax_5a.text(0.05, 0.08, r"$\Delta = 0$", transform=ax_5a.transAxes, fontsize=9)
        ax_5a.text(0.90, 0.88, "(a)", transform=ax_5a.transAxes, fontsize=10, fontweight="bold")
        ax_5a.legend(loc="lower left", bbox_to_anchor=(0.02, 0.20), ncol=2, fontsize=6.5)

        ax_5b = fig.add_subplot(gs[1])
        b5 = s2["bath_5b"]
        ax_5b.imshow(
            b5.T, origin="lower", aspect="auto", cmap=bath_cmap,
            extent=[s2["t_5a"][0], s2["t_5a"][-1], 0, b5.shape[1]],
            vmin=0.0, vmax=float(np.percentile(b5, 99.6)),
        )
        ax_5b.set_ylabel("Bath site")
        ax_5b.text(0.65, 0.86, r"$|C_n(t)|^2$ (b)", transform=ax_5b.transAxes, color="white", fontsize=9.5, fontweight="bold")
        ax_5b.text(0.06, 0.45, r"$n_{12} = 42$", transform=ax_5b.transAxes, color="white", rotation=90, va="center", fontsize=8.5)

        ax_5c = fig.add_subplot(gs[2])
        for i in range(len(s2["n_5c"])):
            ax_5c.axhline(s2["rsb_5c"][i], color=cols_6[i], lw=0.75, alpha=0.8)
            ax_5c.plot(
                s2["t_5c"][::6], s2["pops_5c"][i, ::6],
                marker=mks_6[i], ms=3.3, mfc="white", mec=cols_6[i], color=cols_6[i], lw=0.6,
                label=rf"$n={int(s2['n_5c'][i])}$",
            )
        ax_5c.set_xlim(0, 80)
        ax_5c.set_ylim(0.50, 1.04)
        ax_5c.set_xlabel(r"$tJ$")
        ax_5c.set_ylabel(r"$|C_{\mathrm{sb}}(t)|^2$")
        ax_5c.text(0.05, 0.08, r"$\Delta = -\sqrt{2}J,\; n_{12} = 8n$", transform=ax_5c.transAxes, fontsize=8.5)
        ax_5c.text(0.90, 0.88, "(c)", transform=ax_5c.transAxes, fontsize=10, fontweight="bold")
        ax_5c.legend(loc="lower right", ncol=3, fontsize=6.5)
        _save_fig_pair(fig, "repro_1705_06677_fig5.pdf", "repro_1705_06677_fig5.webp", dpi)

        # ===================================================================
        # 9. PRA Fig. 6 (arXiv:1705.06677 Fig. 6): 11 Detunings + 8 Maps
        # ===================================================================
        fig = plt.figure(figsize=(9.6, 3.6))
        gs = fig.add_gridspec(2, 5, width_ratios=[1.85, 1.0, 1.0, 1.0, 1.0])
        ax_6a = fig.add_subplot(gs[:, 0])
        cmap_11 = plt.get_cmap("coolwarm")
        for i, d_val in enumerate(s3["deltas_11"]):
            col = cmap_11(i / (len(s3["deltas_11"]) - 1))
            ax_6a.semilogy(s3["t_lin"], np.maximum(s3["pops_11"][i], 1e-6), color=col, lw=1.35)
        ax_6a.axvline(100.0, color=plotting.INK, ls=":", lw=0.9)
        ax_6a.set_xlim(0, 400)
        ax_6a.set_ylim(1e-5, 5.5)
        ax_6a.set_xlabel(r"$tJ$")
        ax_6a.set_ylabel(r"$|C_e(t)|^2$")
        ax_6a.annotate(
            r"$\Delta = 0$", xy=(220, 4e-4), xytext=(220, 1.35),
            ha="center", color=plotting.RUST, fontsize=8.5,
            arrowprops=dict(arrowstyle="->", color=plotting.INK, lw=0.9),
        )
        ax_6a.text(220, 2.9, r"$\Delta = -5J$", ha="center", color=plotting.BLUE, fontsize=8.5)
        ax_6a.text(0.88, 0.90, "(a)", transform=ax_6a.transAxes, fontsize=10, fontweight="bold")

        lbls_r = ["(c)", "(d)", "(e)", "(f)"]
        lbls_k = ["(g)", "(h)", "(i)", "(j)"]
        det_strs = [r"$\Delta = -3J$", r"$\Delta = -2J$", r"$\Delta = -J$", r"$\Delta = 0$"]
        for j in range(4):
            ax_r = fig.add_subplot(gs[0, j + 1])
            fr = s3["bath_r_maps"][j]
            ax_r.imshow(fr.T, origin="lower", cmap=bath_cmap, vmin=0.0, vmax=float(np.percentile(fr, 99.92)), extent=[0, fr.shape[0], 0, fr.shape[1]])
            ax_r.set_xticks([200, 400])
            ax_r.xaxis.tick_top()
            if j == 0:
                ax_r.set_ylabel(r"$|C_{\mathbf{n}}(t)|$")
                ax_r.set_yticks([200, 400])
            else:
                ax_r.set_yticks([])
            ax_r.text(0.06, 0.84, lbls_r[j], transform=ax_r.transAxes, color="white", fontsize=9, fontweight="bold")

            ax_k = fig.add_subplot(gs[1, j + 1])
            fk = s3["bath_k_maps"][j]
            ax_k.imshow(fk.T, origin="lower", cmap=bath_cmap, vmin=0.0, vmax=float(np.percentile(fk, 99.8)), extent=[-np.pi, np.pi, -np.pi, np.pi])
            ax_k.set_xticks([-np.pi, np.pi])
            ax_k.set_xticklabels([r"$-\pi$", r"$\pi$"])
            ax_k.set_xlabel(r"$k_x$", labelpad=1)
            if j == 0:
                ax_k.set_ylabel(r"$|C_{\mathbf{k}}(t)|$")
                ax_k.set_yticks([-np.pi, np.pi])
                ax_k.set_yticklabels([r"$-\pi$", r"$\pi$"])
            else:
                ax_k.set_yticks([])
            ax_k.text(0.06, 0.84, lbls_k[j], transform=ax_k.transAxes, color="white", fontsize=9, fontweight="bold")
            ax_k.text(0.5, 0.12 if j < 3 else 0.45, det_strs[j], transform=ax_k.transAxes, color="white", ha="center", fontsize=8)
        _save_fig_pair(fig, "repro_1705_06677_fig6.pdf", "repro_1705_06677_fig6.webp", dpi)

        # ===================================================================
        # 10. PRA Fig. 7 (arXiv:1705.06677 Fig. 7): 2D 3-sheet contour + poles
        # ===================================================================
        fig = plt.figure(figsize=(4.8, 7.8))
        gs = fig.add_gridspec(3, 1, height_ratios=[1.1, 1.15, 0.95])
        _draw_2d_contour_diagram(fig.add_subplot(gs[0]))

        ax_7b = fig.add_subplot(gs[1])
        d7 = s3["deltas_7"]
        ax_7b.axvspan(-0.5, 0.5, color=plotting.BLUE, alpha=0.14)
        ax_7b.plot(d7[s3["d7_lbs"] > 1e-3], s3["d7_lbs"][s3["d7_lbs"] > 1e-3], "s", ms=3.2, color=plotting.INK, mfc="#c8cfd4", label="LBS")
        ax_7b.plot(d7[s3["d7_ubs"] > 1e-3], s3["d7_ubs"][s3["d7_ubs"] > 1e-3], "o", ms=3.2, color=plotting.BLUE, mfc="white", label="UBS")
        ax_7b.plot(d7[s3["d7_up2"] > 1e-3], s3["d7_up2"][s3["d7_up2"] > 1e-3], "^", ms=3.2, color=plotting.RUST, mfc="white", label="UPII")
        ax_7b.plot(d7[s3["d7_up3"] > 1e-3], s3["d7_up3"][s3["d7_up3"] > 1e-3], "p", ms=3.2, color=plotting.TEAL, mfc="white", label="UPIII")
        ax_7b.plot(d7, s3["d7_lbc"], ">", ms=2.8, color=plotting.GOLD, mfc="white", label="LBC")
        ax_7b.plot(d7, s3["d7_mbc"], "*", ms=3.5, color="#8c564b", label="MBC")
        ax_7b.plot(d7, s3["d7_ubc"], "D", ms=2.6, color=plotting.PLUM, mfc="white", label="UBC")
        ax_7b.set_xlim(-6, 6)
        ax_7b.set_ylim(-0.03, 1.32)
        ax_7b.set_ylabel("Contributions")
        ax_7b.set_xticklabels([])
        ax_7b.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=6.5, columnspacing=0.8)
        ax_7b.text(0.92, 0.85, "(b)", transform=ax_7b.transAxes, fontsize=10, fontweight="bold")

        ax_7c = fig.add_subplot(gs[2])
        e_d = np.linspace(-6.0, 6.0, 600)
        e_d = np.where(np.abs(e_d) < 1e-3, 1e-3, e_d)
        markov_2d = 2.0 * np.pi * np.asarray(sb.bath_dos_2d(e_d, J=1.0))  # g=J -> Gamma_e(Delta)/J
        ax_7c.plot(e_d, np.minimum(markov_2d, 1.4), color=plotting.INK, lw=1.3, label="Markov")
        ax_7c.plot(d7[s3["d7_gam2"] > 0], s3["d7_gam2"][s3["d7_gam2"] > 0], "^", ms=3.4, color=plotting.RUST, mfc="white", label="UPII")
        ax_7c.plot(d7[s3["d7_gam3"] > 0], s3["d7_gam3"][s3["d7_gam3"] > 0], "p", ms=3.4, color=plotting.TEAL, mfc="white", label="UPIII")
        ax_7c.set_xlim(-6, 6)
        ax_7c.set_ylim(-0.02, 1.25)
        ax_7c.set_xlabel(r"$\Delta/J$")
        ax_7c.set_ylabel(r"$-2\,\mathrm{Im}(z_{\mathrm{UP}})/J,\;\Gamma_e(\Delta)/J$")
        ax_7c.legend(loc="lower left", fontsize=7.5)
        ax_7c.text(0.92, 0.86, "(c)", transform=ax_7c.transAxes, fontsize=10, fontweight="bold")
        _save_fig_pair(fig, "repro_1705_06677_fig7.pdf", "repro_1705_06677_fig7.webp", dpi)

        # ===================================================================
        # 11. PRA Fig. 8 (arXiv:1705.06677 Fig. 8): Log-log Van Hove decay
        # ===================================================================
        fig, ax = plt.subplots(figsize=(5.0, 3.3))
        cols_8 = [plotting.BLUE, plotting.GOLD, plotting.RUST]
        for i, gv in enumerate(s3["gs_vh"]):
            ax.loglog(s3["t_log"], s3["pops_vh_log"][i], color=cols_8[i], lw=1.55, label=rf"$g = {gv:.1f}J$")
        ax.set_xlim(1.0, 1e4)
        ax.set_ylim(1e-8, 2.0)
        ax.set_xlabel(r"$tJ$")
        ax.set_ylabel(r"$|C_e(t)|^2$")
        ax.legend(loc="center left", fontsize=8.5)
        ax.text(0.06, 0.14, r"$\Delta = 0$", transform=ax.transAxes, fontsize=9)
        _save_fig_pair(fig, "repro_1705_06677_fig8.pdf", "repro_1705_06677_fig8.webp", dpi)

        # ===================================================================
        # 12. PRA Fig. 9 (arXiv:1705.06677 Fig. 9): 2D two-QE (1,0) & (1,1)
        # ===================================================================
        fig, axes = plt.subplots(2, 4, figsize=(10.5, 4.8))
        d9 = s4["deltas_9"]
        e_d9 = np.linspace(-6.0, 6.0, 600)
        e_d9 = np.where(np.abs(e_d9) < 1e-3, 1e-3, e_d9)
        se_d9 = np.asarray(sb.bath_self_energy_2d_retarded(e_d9, 1.0, 1.0, r=(0, 0)))
        s10_d9 = np.asarray(sb.bath_self_energy_2d_retarded(e_d9, 1.0, 1.0, r=(1, 0)))
        s11_d9 = np.asarray(sb.bath_self_energy_2d_retarded(e_d9, 1.0, 1.0, r=(1, 1)))

        cols_f9 = [
            (0, "f9_10m", r"$\mathbf{n}=(1,0),\;\Sigma_-(z)$", -2.0 * np.imag(se_d9 - s10_d9), "(a)", "(e)"),
            (1, "f9_10p", r"$\mathbf{n}=(1,0),\;\Sigma_+(z)$", -2.0 * np.imag(se_d9 + s10_d9), "(b)", "(f)"),
            (2, "f9_11m", r"$\mathbf{n}=(1,1),\;\Sigma_-(z)$", -2.0 * np.imag(se_d9 - s11_d9), "(c)", "(g)"),
            (3, "f9_11p", r"$\mathbf{n}=(1,1),\;\Sigma_+(z)$", -2.0 * np.imag(se_d9 + s11_d9), "(d)", "(h)"),
        ]
        for ci, key, ttl, gam_mark, lt, lb in cols_f9:
            ax_t = axes[0, ci]
            ax_t.plot(d9[s4[f"{key}_lbs"] > 1e-3], s4[f"{key}_lbs"][s4[f"{key}_lbs"] > 1e-3], "s", ms=2.6, color=plotting.INK, mfc="#c8cfd4", label="LBS")
            ax_t.plot(d9[s4[f"{key}_ubs"] > 1e-3], s4[f"{key}_ubs"][s4[f"{key}_ubs"] > 1e-3], "o", ms=2.6, color=plotting.BLUE, mfc="white", label="UBS")
            ax_t.plot(d9[s4[f"{key}_up2"] > 1e-3], s4[f"{key}_up2"][s4[f"{key}_up2"] > 1e-3], "^", ms=2.6, color=plotting.RUST, mfc="white", label="UPII")
            ax_t.plot(d9[s4[f"{key}_up3"] > 1e-3], s4[f"{key}_up3"][s4[f"{key}_up3"] > 1e-3], "p", ms=2.6, color=plotting.TEAL, mfc="white", label="UPIII")
            ax_t.plot(d9, s4[f"{key}_bc"], ">", ms=2.4, color=plotting.GOLD, mfc="white", label="BC")
            ax_t.set_xlim(-6, 6)
            ax_t.set_ylim(-0.03, 1.38)
            ax_t.set_title(ttl, loc="center", fontsize=8.5)
            ax_t.set_xticklabels([])
            if ci == 0:
                ax_t.set_ylabel("Contributions")
                ax_t.legend(loc="center", bbox_to_anchor=(0.5, 0.34), ncol=2, fontsize=6.5)
            else:
                ax_t.set_yticklabels([])
            ax_t.text(0.04, 0.88, lt, transform=ax_t.transAxes, fontsize=9.5, fontweight="bold")

            ax_b = axes[1, ci]
            ax_b.plot(e_d9, np.minimum(gam_mark, 2.2), color=plotting.INK, lw=1.2, label="Markov")
            ax_b.plot(d9[s4[f"{key}_gam2"] > 0], s4[f"{key}_gam2"][s4[f"{key}_gam2"] > 0], "^", ms=2.8, color=plotting.RUST, mfc="white", label="UPII")
            ax_b.plot(d9[s4[f"{key}_gam3"] > 0], s4[f"{key}_gam3"][s4[f"{key}_gam3"] > 0], "p", ms=2.8, color=plotting.TEAL, mfc="white", label="UPIII")
            ax_b.set_xlim(-6, 6)
            ax_b.set_ylim(-0.03, 1.98)
            ax_b.set_xlabel(r"$\Delta/J$")
            if ci == 0:
                ax_b.set_ylabel(r"$\Gamma_\pm / J$")
                ax_b.legend(loc="upper left", fontsize=6.5)
            else:
                ax_b.set_yticklabels([])
            ax_b.text(0.04, 0.88, lb, transform=ax_b.transAxes, fontsize=9.5, fontweight="bold")
        _save_fig_pair(fig, "repro_1705_06677_fig9.pdf", "repro_1705_06677_fig9.webp", dpi)

        # ===================================================================
        # 13. PRA Fig. 10 (arXiv:1705.06677 Fig. 10): 2D two-QE diagonal dyn
        # ===================================================================
        fig = plt.figure(figsize=(6.4, 5.6))
        gs = fig.add_gridspec(2, 2, height_ratios=[0.95, 1.15])
        cols_5 = [plotting.INK, plotting.BLUE, plotting.RUST, plotting.TEAL, plotting.GOLD]

        ax_10a = fig.add_subplot(gs[0, 0])
        ax_10b = fig.add_subplot(gs[0, 1])
        for i, nv in enumerate(s4["ns_10"]):
            ax_10a.plot(s4["t_10"], s4["pops_10m"][i], color=cols_5[i], lw=1.45, label=rf"$n={int(nv)}$")
            ax_10b.plot(s4["t_10"], s4["pops_10p"][i], color=cols_5[i], lw=1.45, label=rf"$n={int(nv)}$")
        for ax_, yl, pl in ((ax_10a, r"$|C_-(t)|^2$", "(a)"), (ax_10b, r"$|C_+(t)|^2$", "(b)")):
            ax_.set_xlim(0, 100)
            ax_.set_ylim(0, 1.05)
            ax_.set_xlabel(r"$tJ$")
            ax_.set_ylabel(yl)
            ax_.text(0.86, 0.86, pl, transform=ax_.transAxes, fontsize=10, fontweight="bold")
        ax_10a.legend(loc="lower left", fontsize=7.5)
        ax_10b.legend(loc="center right", fontsize=7.5)

        for ci, (fld, pl) in enumerate([(s4["bath_10m"], "(c)"), (s4["bath_10p"], "(d)")]):
            axm = fig.add_subplot(gs[1, ci])
            axm.imshow(fld.T, origin="lower", cmap=bath_cmap, vmin=0.0, vmax=float(np.percentile(fld, 99.92)), extent=[0, fld.shape[0], 0, fld.shape[1]])
            axm.set_xlabel(r"$n_x$")
            if ci == 0:
                axm.set_ylabel(r"$n_y$")
            else:
                axm.set_yticklabels([])
            axm.text(0.84, 0.86, pl, transform=axm.transAxes, color="white", fontsize=10, fontweight="bold")
            axm.text(0.5, 0.08, r"$n = 4$", transform=axm.transAxes, color="white", ha="center", fontsize=8.5)
        _save_fig_pair(fig, "repro_1705_06677_fig10.pdf", "repro_1705_06677_fig10.webp", dpi)

        # ===================================================================
        # 14. PRA Fig. 11 (arXiv:1705.06677 Fig. 11): 2D two-QE pole scaling
        # ===================================================================
        fig, axes = plt.subplots(4, 1, figsize=(4.8, 8.2), sharex=True)
        ns11 = s4["ns_11"]
        gs11 = s4["gs_11"]
        cmap_8 = plt.get_cmap("turbo")
        for ig in range(len(gs11)):
            col = cmap_8(0.1 + 0.82 * ig / (len(gs11) - 1))
            sp_r = s4["gam_sp_11"][ig] / s4["gam_e_11"][ig]
            sb_r = s4["gam_sb_11"][ig] / s4["gam_e_11"][ig]
            axes[0].plot(ns11, sp_r, "-o", ms=3.0, mfc="white", mec=col, color=col, lw=1.1)
            axes[0].plot(ns11, sb_r, "--o", ms=3.0, mfc="white", mec=col, color=col, lw=1.1)
            axes[0].plot(ns11, sp_r + sb_r, ":", color=col, lw=0.9)
            axes[1].plot(ns11, s4["del_sp_11"][ig] / s4["del_e_11"][ig], color=col, lw=1.2)
            axes[2].plot(ns11, 1.0 - s4["r_sp_11"][ig], color=col, lw=1.2)
            axes[3].semilogy(ns11, np.maximum(1.0 - s4["r_sb_11"][ig], 1e-16), "--", color=col, lw=1.2)

        axes[0].set_ylim(0.0, 2.02)
        axes[0].set_ylabel(r"$\Gamma_{\mathrm{sp,sb}}/\bar{\Gamma}_e$")
        axes[0].annotate(
            r"$g = 10^{-1}J$", xy=(13, 0.72), xytext=(13, 0.14), ha="center",
            color=plotting.RUST, fontsize=8,
            arrowprops=dict(arrowstyle="<-", color=plotting.INK, lw=0.8),
        )
        axes[0].text(13, 0.04, r"$g = 5\times 10^{-4}J$", ha="center", color=plotting.BLUE, fontsize=8)
        axes[1].set_ylim(1.85, 2.005)
        axes[1].set_ylabel(r"$\delta_{\mathrm{sp}}/\delta_e$")
        axes[2].set_ylim(0.05, 0.155)
        axes[2].set_ylabel(r"$1 - |R_{\mathrm{sp}}|$")
        axes[3].set_ylim(1e-16, 1e-2)
        axes[3].set_ylabel(r"$1 - |R_{\mathrm{sb}}|$")
        axes[3].set_xlabel(r"$n$")
        axes[3].set_xlim(0.5, 25.5)
        for ax_, pl, py in zip(axes, ["(a)", "(b)", "(c)", "(d)"], [0.08, 0.85, 0.85, 0.10]):
            ax_.text(0.90 if pl != "(c)" else 0.04, py, pl, transform=ax_.transAxes, fontsize=9.5, fontweight="bold")
        _save_fig_pair(fig, "repro_1705_06677_fig11.pdf", "repro_1705_06677_fig11.webp", dpi)

        # ===================================================================
        # 15. PRA Fig. 12 (arXiv:1705.06677 Fig. 12): Log-log subradiant law
        # ===================================================================
        fig, ax = plt.subplots(figsize=(5.0, 3.3))
        st_12 = [
            (plotting.INK, "s", r"$g = 10^{-4}J$"),
            (plotting.BLUE, "o", r"$g = 10^{-3}J$"),
            (plotting.RUST, "^", r"$g = 10^{-2}J$"),
            (plotting.TEAL, "p", r"$g = 10^{-1}J$"),
        ]
        two_n = 2.0 * s4["ns_12"]
        for ig, (col, mk, lbl) in enumerate(st_12):
            ax.loglog(two_n, s4["gam_asymp_12"][ig] / s4["gam_e_12"][ig], color=col, lw=1.45)
            ax.loglog(two_n, s4["gam_sb_12"][ig] / s4["gam_e_12"][ig], mk, ms=3.8, mfc="white", mec=col, color=col, label=lbl)
        ax.set_xlim(1.8, 320)
        ax.set_ylim(0.10, 1.15)
        ax.set_xticks([5, 10, 50, 100])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_yticks([0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0])
        ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel(r"$2n$")
        ax.set_ylabel(r"$\Gamma_{\mathrm{sb}} / \bar{\Gamma}_e$")
        ax.legend(loc="lower right", fontsize=8)
        _save_fig_pair(fig, "repro_1705_06677_fig12.pdf", "repro_1705_06677_fig12.webp", dpi)

        # ===================================================================
        # 16. PRA Fig. 13 (arXiv:1705.06677 Fig. 13): 4-QE perfect subrad
        # ===================================================================
        fig = plt.figure(figsize=(4.8, 8.2))
        gs = fig.add_gridspec(3, 1, height_ratios=[0.95, 1.3, 0.85])
        ax_13a = fig.add_subplot(gs[0])
        # Lattice runs on the largest side, with the n = 8 curve read off the published panel.
        four = s6["four"][max(s6["four"])]
        for i in range(len(four["ns"])):
            col = cmap_8(0.1 + 0.82 * i / (len(four["ns"]) - 1))
            ax_13a.plot(four["t"], four["pops"][i], color=col, lw=1.35)
        # Inset: the n = 8 curve on the largest and on the 512 lattice against the published one.
        published_13 = read_rows(DATA_DIR / "published_fig13a_n8.csv", default=float)
        ax_i13a = ax_13a.inset_axes([0.50, 0.22, 0.36, 0.36])
        ax_i13a.plot(four["t"], four["pops"][-1], color=plotting.RUST, lw=1.0, label=rf"${max(s6['four'])}^2$")
        ax_i13a.plot(four["t"], s6["four"][512]["pops"][-1], color=plotting.BLUE, lw=1.0, ls="--", label=r"$512^2$")
        ax_i13a.plot(
            [row["tJ"] for row in published_13][::2], [row["population"] for row in published_13][::2],
            ".", ms=2.4, color=plotting.INK, label="published",
        )
        ax_i13a.set_xlim(250, 1000)
        ax_i13a.set_ylim(0.748, 0.776)
        ax_i13a.tick_params(labelsize=6.2)
        ax_i13a.legend(fontsize=5.8, frameon=False, loc="upper right", handlelength=1.6, borderaxespad=0.1)
        ax_13a.set_xlim(0, 1000)
        ax_13a.set_ylim(0.32, 1.06)
        ax_13a.set_xlabel(r"$tJ$")
        ax_13a.set_ylabel(r"$|C_4(t)|^2$")
        ax_13a.annotate(
            r"$n = 8$", xy=(180, 0.79), xytext=(180, 0.62), ha="center",
            color=plotting.RUST, fontsize=8.5,
            arrowprops=dict(arrowstyle="->", color=plotting.INK, lw=0.8),
        )
        ax_13a.text(240, 1.015, r"$n = 1$", ha="center", color=plotting.BLUE, fontsize=8.5)
        ax_13a.text(0.04, 0.05, r"$\mathbf{n}_1=(2n,0),\;\mathbf{n}_2=(0,2n)$" + "\n" + r"$\mathbf{n}_3=(2n,4n),\;\mathbf{n}_4=(4n,2n)$", transform=ax_13a.transAxes, fontsize=6.6)
        ax_13a.text(0.90, 0.08, "(a)", transform=ax_13a.transAxes, fontsize=10, fontweight="bold")

        ax_13b = fig.add_subplot(gs[1])
        b13 = s5["bath_13b"]
        ax_13b.imshow(b13.T, origin="lower", cmap=bath_cmap, vmin=0.0, vmax=float(np.max(b13)), extent=[0, b13.shape[0], 0, b13.shape[1]])
        ax_13b.set_xlabel(r"$n_x$")
        ax_13b.set_ylabel(r"$n_y$")
        ax_13b.text(0.88, 0.88, "(b)", transform=ax_13b.transAxes, color="white", fontsize=10, fontweight="bold")
        ax_13b.text(0.72, 0.08, r"$n = 8$", transform=ax_13b.transAxes, color="white", ha="center", fontsize=9)
        # Inset showing the 4 emitters and cancelling diagonal rays
        ax_i13 = inset_axes(ax_13b, width="38%", height="38%", loc="upper left", borderpad=0.4)
        ax_i13.set_facecolor("white")
        for g_l in range(-4, 5):
            ax_i13.axhline(g_l, color="#d0d4d8", lw=0.4)
            ax_i13.axvline(g_l, color="#d0d4d8", lw=0.4)
        pts4 = np.array([[0, -2], [-2, 0], [0, 2], [2, 0]])
        for px, py in pts4:
            ax_i13.plot([px - 1.4, px + 1.4], [py - 1.4, py + 1.4], color=plotting.RUST, lw=0.9)
            ax_i13.plot([px - 1.4, px + 1.4], [py + 1.4, py - 1.4], color=plotting.RUST, lw=0.9)
        ax_i13.scatter(pts4[:, 0], pts4[:, 1], color=plotting.BLUE, s=22, zorder=5)
        ax_i13.set_xlim(-3.5, 3.5)
        ax_i13.set_ylim(-3.5, 3.5)
        ax_i13.set_xticks([])
        ax_i13.set_yticks([])

        ax_13c = fig.add_subplot(gs[2])
        n_dense = np.linspace(1.0, 8.0, 100)
        ax_13c.plot(n_dense, (1.0 / (1.0 + (0.05 * n_dense) ** 2)) ** 2, color=plotting.INK, lw=1.35, label="Analytical")
        ax_13c.plot(four["ns"], four["pops"][:, -1], "s", ms=4.8, mfc="#c0c6cc", mec=plotting.INK, label=r"Lattice ($tJ=1000$)")
        ax_13c.set_xlim(0.8, 8.2)
        ax_13c.set_ylim(0.0, 1.1)
        ax_13c.set_xlabel(r"$n$")
        ax_13c.set_ylabel(r"$|C_4(\infty)|^2$")
        ax_13c.text(0.55, 0.25, r"$|C_4(\infty)|^2 = \left(1 + \frac{g^2 n^2}{J^2}\right)^{-2}$", transform=ax_13c.transAxes, ha="center", fontsize=8.5)
        ax_13c.text(0.90, 0.86, "(c)", transform=ax_13c.transAxes, fontsize=10, fontweight="bold")
        _save_fig_pair(fig, "repro_1705_06677_fig13.pdf", "repro_1705_06677_fig13.webp", dpi)

        # ===================================================================
        # 17. PRA Fig. 14 (arXiv:1705.06677 Fig. 14): Many-QE superradiance
        # ===================================================================
        fig, (ax_14a, ax_14b) = plt.subplots(2, 1, figsize=(4.8, 6.2))
        many = s6["many"][max(s6["many"])]
        in_panel = many["t"] <= 50.0
        t_14a, pops_14a = many["t"][in_panel], many["pops"][list(many["gs"]).index(0.1)][:, in_panel]
        for i in range(len(many["nes"])):
            col = cmap_8(0.08 + 0.84 * i / (len(many["nes"]) - 1))
            ax_14a.plot(t_14a, pops_14a[i], color=col, lw=1.25)
        ax_14a.axhline(math.exp(-1.0), color=plotting.GRAY, ls="--", lw=1.0)
        ax_14a.text(2.0, math.exp(-1.0) + 0.04, r"$e^{-1}$", color=plotting.GRAY, fontsize=8.5)
        ax_14a.set_xlim(0, 50)
        ax_14a.set_ylim(0, 1.25)
        ax_14a.set_xlabel(r"$tJ$")
        ax_14a.set_ylabel(r"$|C_{N_e}(t)|^2$")
        ax_14a.text(0.04, 0.88, "(a)", transform=ax_14a.transAxes, fontsize=10, fontweight="bold")
        ax_14a.text(0.32, 0.88, r"$g = 0.1J$", transform=ax_14a.transAxes, fontsize=9)
        ax_14a.annotate(
            r"$N_e = 15$", xy=(11, 0.35), xytext=(11, 0.90), ha="center",
            color=plotting.RUST, fontsize=8.5,
            arrowprops=dict(arrowstyle="->", color=plotting.INK, lw=0.8),
        )
        ax_14a.text(41, 0.50, r"$N_e = 1$", ha="center", color=plotting.PLUM, fontsize=8.5)

        ax_i14 = inset_axes(ax_14a, width="45%", height="38%", loc="upper right", borderpad=0.8)
        ax_i14.semilogy(t_14a, np.maximum(pops_14a[-1], 1e-6), color=plotting.RUST, lw=1.2)
        ax_i14.set_xlim(0, 50)
        ax_i14.set_ylim(1e-5, 2.0)
        ax_i14.tick_params(labelsize=6.8)

        st_14b = {
            0.05: (plotting.BLUE, "o", "white", r"$g = 0.05J$"),
            0.075: (plotting.RUST, "^", "white", r"$g = 0.075J$"),
            0.1: (plotting.INK, "s", "#c0c6cc", r"$g = 0.1J$"),
        }
        ratios_14 = many["t_cross"][:, :1] / many["t_cross"]
        published_14 = read_rows(DATA_DIR / "published_fig14b.csv", types={"N_e": int, "rate_ratio": float})
        for g, ratio in zip(many["gs"], ratios_14, strict=True):
            if float(g) not in st_14b:
                # Weaker couplings that bracket the published g = 0.05J markers.
                ax_14b.plot(many["nes"], ratio, ":", lw=0.9, color=plotting.GRAY)
                ax_14b.text(
                    15.25, ratio[-1], rf"${g:g}J$", fontsize=6, color=plotting.GRAY,
                    va="bottom" if ratio[-1] == ratios_14[:, -1].max() else "top",
                )
                continue
            col, mk, face, lbl = st_14b[float(g)]
            ax_14b.plot(many["nes"], ratio, mk, ms=4.5, mfc=face, mec=col, color=col, label=lbl)
            rows = [row for row in published_14 if row["label"] == f"g={g:g}J"]
            ax_14b.plot(
                [row["N_e"] for row in rows], [row["rate_ratio"] for row in rows], "x", ms=3.4, mew=0.9, color=col,
                label="published" if g == 0.05 else None,
            )
        ax_14b.set_xlim(0.4, 16.6)
        ax_14b.set_ylim(0, 6.0)
        ax_14b.set_xlabel(r"$N_e$")
        ax_14b.set_ylabel(r"$\Gamma_{N_e} / \Gamma_1$")
        ax_14b.legend(loc="upper left", fontsize=8)
        ax_14b.text(0.88, 0.08, "(b)", transform=ax_14b.transAxes, fontsize=10, fontweight="bold")
        _save_fig_pair(fig, "repro_1705_06677_fig14.pdf", "repro_1705_06677_fig14.webp", dpi)

        # ===================================================================
        # 18. PRA Fig. 15 (arXiv:1705.06677 Fig. 15): Optical lattice + loss
        # ===================================================================
        fig = plt.figure(figsize=(4.8, 6.4))
        gs = fig.add_gridspec(2, 1, height_ratios=[0.95, 1.15])
        _draw_optical_lattice_scheme(fig.add_subplot(gs[0]))
        ax_15b = fig.add_subplot(gs[1])
        st_15 = [
            (plotting.INK, "--", r"$\kappa/g = 0$"),
            (plotting.BLUE, "-", r"$\kappa/g = 0.01$"),
            (plotting.TEAL, "-", r"$\kappa/g = 0.02$"),
            (plotting.GOLD, "-", r"$\kappa/g = 0.05$"),
            (plotting.RUST, "-", r"$\kappa/g = 0.1$"),
        ]
        for ik, (col, ls, lbl) in enumerate(st_15):
            ax_15b.loglog(s5["t_15"], s5["loss_15"][ik], color=col, ls=ls, lw=1.5, label=lbl)
        ax_15b.set_xlim(0.01, 1e4)
        ax_15b.set_ylim(1e-5, 1.2)
        ax_15b.set_xlabel(r"$tJ$")
        ax_15b.set_ylabel(r"$1 - |C_4(t)|^2$")
        ax_15b.legend(loc="lower right", fontsize=8)
        ax_15b.text(0.04, 0.88, "(b)", transform=ax_15b.transAxes, fontsize=10, fontweight="bold")
        _save_fig_pair(fig, "repro_1705_06677_fig15.pdf", "repro_1705_06677_fig15.webp", dpi)

    return time.perf_counter() - t0


# ---------------------------------------------------------------------------
# CSV & summary export
# ---------------------------------------------------------------------------


def export_summary_tables(
    s1: dict, s2: dict, s3: dict, s4: dict, s5: dict, s6: dict, stage_wall_s: dict[str, float]
) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Single-QE Van Hove decay table (PRL Fig. 2 & PRA Fig. 8)
    rows_vh = [
        [f"{t:.6g}", *(f"{pop:.8e}" for pop in pops)]
        for t, pops in zip(s3["t_log"][::5], s3["pops_vh_log"][:, ::5].T, strict=True)
    ]
    write_rows(DATA_DIR / "van_hove_decay_2d.csv", rows_vh, ["tJ", "pop_g0.1", "pop_g0.2", "pop_g0.3"])

    # 2. 2-QE subradiant asymptotic comparison (PRA Fig. 12)
    rows_12 = []
    for ig, gv in enumerate(s4["gs_12"]):
        for jn, nv in enumerate(s4["ns_12"]):
            rows_12.append([
                f"{gv:.1e}", int(2 * nv),
                f"{s4['gam_sb_12'][ig, jn] / s4['gam_e_12'][ig]:.8f}",
                f"{s4['gam_asymp_12'][ig, jn] / s4['gam_e_12'][ig]:.8f}",
            ])
    write_rows(
        DATA_DIR / "two_qe_subradiant_scaling.csv",
        rows_12,
        ["g_over_J", "two_n", "gamma_sb_exact_over_Ge", "gamma_sb_asymp_over_Ge"],
    )

    # 3. 4-QE steady-state subradiance on each lattice side (PRA Fig. 13c)
    rows_13 = [
        [side, int(nv), f"{four['pops'][i, -1]:.8f}", f"{s5['pops_13'][i, -1]:.8f}", f"{s5['r4_exact_13'][i]:.8f}"]
        for side, four in s6["four"].items()
        for i, nv in enumerate(four["ns"])
    ]
    write_rows(
        DATA_DIR / "four_qe_subradiance.csv",
        rows_13,
        ["lattice_side", "n", "lattice_t1000", "resolvent_t1000", "eq62_R4_sq"],
    )

    # 4. Many-QE crossing times and rate ratios on each lattice side (PRA Fig. 14b). The second
    #    ratio takes the single-emitter time from the contour integral, which has no lattice.
    rows_14 = [
        [
            side, f"{g:g}", int(ne), f"{many['t_cross'][ig, i]:.4f}",
            f"{many['t_cross'][ig, 0] / many['t_cross'][ig, i]:.6f}",
            f"{s5['t_cross_contour_14'][ig] / many['t_cross'][ig, i]:.6f}",
        ]
        for side, many in s6["many"].items()
        for ig, g in enumerate(many["gs"])
        for i, ne in enumerate(many["nes"])
    ]
    write_rows(
        DATA_DIR / "many_qe_superradiance.csv",
        rows_14,
        ["lattice_side", "g_over_J", "N_e", "crossing_time", "rate_ratio", "rate_ratio_contour_single"],
    )

    summary = {
        "papers": ["arXiv:1705.06673", "arXiv:1705.06677"],
        "figures_compared": {"1705.06673": 3, "1705.06677": 15},
        "precision": "float64",
        # Wall times saved with each stage. Stages may come from different hosts (see README).
        "stage_wall_s": {name: round(wall_s, 3) for name, wall_s in stage_wall_s.items()},
    }
    (DATA_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Entry point (`gaussianx.experiment.run_cli`)
# ---------------------------------------------------------------------------


def main(cfg: BenchmarkCLI) -> None:
    t_all = time.perf_counter()
    stages = {
        "stage1": (DispersionSelfEnergyTask(), _compute_stage1),
        "stage2": (Chain1DTask(), _compute_stage2),
        "stage3": (SingleQE2DTask(), _compute_stage3),
        "stage4": (TwoQE2DTask(), _compute_stage4),
        "stage5": (MultiQE2DTask(), _compute_stage5),
    } | {
        f"stage6-{study}-{side}": (LatticeSizeTask(study=study, L=side), _compute_stage6)
        for side in cfg.lattice_sides
        for study in ("four", "many")
    }
    # One cached run per stage and, in stage 6, per study and lattice side.
    runs = {
        name: cache_or_run(task, compute(task), root=RUNS_ROOT, force=cfg.force and cfg.suite != "plot")
        for name, (task, compute) in stages.items()
        if cfg.suite in ("all", "plot") or name.startswith(cfg.suite)
    }

    if cfg.suite in ("all", "plot"):
        s1, s2, s3, s4, s5 = (runs[f"stage{k}"].load_arrays() for k in range(1, 6))
        s6 = {
            study: {side: runs[f"stage6-{study}-{side}"].load_arrays() for side in cfg.lattice_sides}
            for study in ("four", "many")
        }
        t_plot = render_all_figures(s1, s2, s3, s4, s5, s6, dpi=cfg.dpi)
        rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_rss_mb = rss_raw / (1024.0 * 1024.0) if sys.platform == "darwin" else rss_raw / 1024.0
        stage_wall_s = {name: float(run.metrics.get("wall_s", 0.0)) for name, run in runs.items()}
        export_summary_tables(s1, s2, s3, s4, s5, s6, stage_wall_s)
        print(
            f"[Plot & Export] rendered 18 PDFs + 18 WebPs in {t_plot:.2f}s | "
            f"compute sum={sum(stage_wall_s.values()):.2f}s | "
            f"session={time.perf_counter() - t_all:.2f}s | peak RSS={peak_rss_mb:.1f} MB"
        )


if __name__ == "__main__":
    run_cli(BenchmarkCLI, main)
