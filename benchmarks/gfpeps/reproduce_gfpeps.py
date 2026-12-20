r"""Reproducible benchmark suite for Gaussian Fermionic PEPS (GfPEPS) and Chiral Topological GfPEPS.

Reproduces the three landmark Cirac-circle GfPEPS papers using Layer-1
:class:`gaussianx.vqs.GaussianFPEPS`, Layer-4 :mod:`gaussianx.models.gfpeps`,
:mod:`gaussianx.minimizers`, :mod:`gaussianx.fock`, :mod:`gaussianx.plotting`,
and :mod:`gaussianx.experiment` (`Config`, `Choice`, `Resources`, `cache_or_run`,
`run_cli`):

1. C. V. Kraus, N. Schuch, F. Verstraete, and J. I. Cirac,
   Phys. Rev. A **81**, 052338 (2010), ``arXiv:0904.4667``.
2. T. B. Wahl, H.-H. Tu, N. Schuch, and J. I. Cirac,
   Phys. Rev. Lett. **111**, 236805 (2013), ``arXiv:1308.0316``.
3. T. B. Wahl, S. T. Haßler, H.-H. Tu, J. I. Cirac, and N. Schuch,
   Phys. Rev. B **90**, 115133 (2014), ``arXiv:1405.0447``.

Run from the repository root::

    python benchmarks/gfpeps/reproduce_gfpeps.py --suite all
    python benchmarks/gfpeps/reproduce_gfpeps.py --suite kraus
    python benchmarks/gfpeps/reproduce_gfpeps.py --suite wahl1308
    python benchmarks/gfpeps/reproduce_gfpeps.py --suite wahl1405
    python benchmarks/gfpeps/reproduce_gfpeps.py --suite guide
    python benchmarks/gfpeps/reproduce_gfpeps.py --suite plot
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import t as student_t

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "benchmarks" / "kraus_wahl_gfpeps"
RUNS_ROOT = BENCH_DIR / "runs"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from benchmarks.gfpeps.plot_kraus_wahl import parent_gaps, plot_kraus_wahl
from benchmarks.gfpeps.plot_wahl_2014 import plot_wahl_2014
from gaussianx import plotting
from gaussianx.experiment import Choice, Config, Resources, cache_or_run, read_rows, run_cli, write_rows
from gaussianx.models import gfpeps
from gaussianx.vqs import GaussianFPEPS, fhs_chern_number


# ---------------------------------------------------------------------------
# Typed experiment configurations (gaussianx.experiment)
# ---------------------------------------------------------------------------


class GfPEPSTask(Choice):
    """Tagged union base for Kraus / Wahl GfPEPS reproduction tasks."""


class Kraus0904Task(GfPEPSTask):
    """arXiv:0904.4667 critical & gapped GfPEPS, Fock check, and variational chi convergence."""

    n_corr: int = 4097
    n_gap: int = 129
    n_var_k: int = 10
    chi_list: tuple[int, ...] = (1, 2, 3)

    @property
    def slug(self) -> str:
        return f"kraus0904-N{self.n_corr}-chi{''.join(str(c) for c in self.chi_list)}"


class Wahl1308Task(GfPEPSTask):
    """arXiv:1308.0316 analytical chiral GfPEPS and 10x10 QWZ variational sweeps."""

    n_analytical: int = 500
    n_qwz: int = 10
    chi_fit: tuple[int, ...] = (2, 4, 6, 8)
    n_temps: int = 18
    n_es: int = 13

    @property
    def slug(self) -> str:
        return f"wahl1308-N{self.n_qwz}-T{self.n_temps}-es{self.n_es}"


class Wahl1405Task(GfPEPSTask):
    """arXiv:1405.0447 phase diagram, boundary spectra, entropy scaling, and disorder gap."""

    n_phase_grid: int = 21
    n_ky: int = 240
    boundary_doublings: int = 18
    # Fig. 10: 2 * 10^4 boundary sites, hopping shown for y <= 2000, periodic around the cylinder;
    # antiperiodic and four-times-larger runs check the tail.
    n_hop: int = 20000
    hop_y_max: int = 2000
    # Fig. 2: the 2000 x 2000 lattice; the other grids show how the exponent converges.
    n_bulk_corr: int = 2000
    bulk_grids: tuple[int, ...] = (500, 1000, 2000, 4000)
    # Fig. 9: even circumferences for the plot and 31 points from 4000 to 4600 for the fit.
    entropy_sizes: tuple[int, ...] = (2, 4, 6, 8, 10, 12, 20, 40, 100, 500, *range(4000, 4601, 20))
    entropy_fit_from: int = 4000
    disorder_sizes: tuple[int, ...] = (10, 20, 30, 40, 50, 60, 70, 80, 90, 100)
    disorder_samples: int = 225

    @property
    def slug(self) -> str:
        return f"wahl1405-dis{self.disorder_sizes[-1]}x{self.disorder_samples}"


class Wahl1405DisorderPoint(Config):
    """Disordered flat-band gaps at one torus size, cached so a rerun reuses finished sizes."""

    nv: int
    samples: int
    method: str = "auto"

    @property
    def slug(self) -> str:
        return f"wahl1405-gap-N{self.nv}-s{self.samples}-{self.method}-checked"


class GfPEPSRunConfig(Config):
    """Top-level typed CLI configuration for `reproduce_gfpeps.py`."""

    suite: Literal["all", "kraus", "wahl1308", "wahl1405", "guide", "plot"] = "all"
    force: bool = False
    resources: Resources = Resources()


# ---------------------------------------------------------------------------
# Hardware summary and CSV helpers
# ---------------------------------------------------------------------------


def _hardware_summary() -> dict[str, Any]:
    """Return generic, anonymized hardware metadata (zero hostnames or user paths)."""
    arch = platform.machine() or "unknown"
    os_name = platform.system() or "unknown"
    if os_name == "Darwin" and arch == "arm64":
        cpu_class = "Apple Silicon CPU (arm64)"
    else:
        cpu_class = f"{os_name} CPU ({arch})"
    return {
        "hardware_class": cpu_class,
        "logical_cores": os.cpu_count() or 1,
        "jax_backend": jax.default_backend(),
        "precision": "float64",
    }


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    # Keep reruns of the existing tables free of line-ending-only changes.
    ending = "\n"
    if path.exists():
        with path.open("rb") as previous:
            if previous.readline().endswith(b"\r\n"):
                ending = "\r\n"
    write_rows(path, rows, fieldnames, lineterminator=ending)


# ---------------------------------------------------------------------------
# Suite 1: Kraus–Schuch–Verstraete–Cirac (arXiv:0904.4667)
# ---------------------------------------------------------------------------


def _run_kraus_0904(task: Kraus0904Task, *, force: bool = False) -> dict[str, Any]:
    def _compute(run):
        t0 = time.perf_counter()
        with jax.enable_x64():
            # 1. Exact 2x2 Fock projection cross-check across 4 models
            fock_rows = []
            for label, st, bcx, bcy in [
                ("kraus_critical_chi1", gfpeps.kraus_critical_gfpeps(chi=1), "PBC", "PBC"),
                ("kraus_gapped_m0.5", gfpeps.kraus_gapped_gfpeps(mass=0.5), "PBC", "PBC"),
                ("wahl_chiral_sc", gfpeps.wahl_chiral_superconductor_gfpeps(0.5), "APBC", "APBC"),
                ("wahl_trivial_c0", gfpeps.wahl_trivial_gfpeps(0.45), "PBC", "PBC"),
            ]:
                G_fft = st.realspace_covariance(2, 2, bc_x=bcx, bc_y=bcy, method="fft")
                G_sch = st.realspace_schur_covariance(2, 2, bc_x=bcx, bc_y=bcy)
                G_fk, pnorm = gfpeps.fock_project_gfpeps(st, 2, 2, bc_x=bcx, bc_y=bcy)
                fock_rows.append(
                    {
                        "model": label,
                        "bc": f"{bcx}/{bcy}",
                        "proj_norm": float(pnorm),
                        "err_fft_vs_schur": float(jnp.max(jnp.abs(G_fft - G_sch))),
                        "err_fft_vs_fock": float(jnp.max(jnp.abs(G_fft - G_fk))),
                    }
                )
            _write_csv(
                BENCH_DIR / "kraus_0904_fock_check.csv",
                ["model", "bc", "proj_norm", "err_fft_vs_schur", "err_fft_vs_fock"],
                fock_rows,
            )

            # 2. Exact 4097x4097 odd-lattice critical correlations (0904.4667 Fig. 3b / Corr.pdf)
            # Note: p_k is odd under k -> -k, so ifft2(p_k) is purely imaginary (i.e. |ifft2(p_k)| = |ifft2(i p_k).real|);
            # q_k is even under k -> -k, so ifft2(q_k) is purely real!
            N = task.n_corr
            k = 2.0 * np.pi * np.arange(N, dtype=np.float64) / N
            kx, ky = np.meshgrid(k, k, indexing="ij")
            denom = -1.0 + np.sin(kx) * np.sin(ky)
            p_k = (np.sin(kx) - np.sin(ky)) / denom
            q_k = (np.cos(kx) * np.cos(ky)) / denom
            p_r = np.fft.ifft2(1.0j * p_k).real
            q_r = np.fft.ifft2(q_k).real

            # Sample logarithmic distances matching Corr.pdf (1..1023) with exact parity for each direction
            corr_rows = []
            # Directions for p_{n1,n2} (nonzero for n1 + n2 odd):
            #   n2 = 1 -> even n1; n2 = n1 + 1 -> all n1; n2 = 2*n1 -> odd n1
            # Directions for q_{n1,n2} (nonzero for n1 + n2 even):
            #   n2 = 1 -> odd n1; n2 = n1 -> all n1; n2 = 2*n1 -> even n1
            n1_pow = [1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, 255, 256, 511, 512, 1023]
            for kind, dir_name, n2_fn, parity_need in [
                ("p", "n2=1", lambda n: 1, 1),
                ("p", "n2=n1+1", lambda n: n + 1, 1),
                ("p", "n2=2n1", lambda n: 2 * n, 1),
                ("q", "n2=1", lambda n: 1, 0),
                ("q", "n2=n1", lambda n: n, 0),
                ("q", "n2=2n1", lambda n: 2 * n, 0),
            ]:
                for n1 in n1_pow:
                    n2 = n2_fn(n1)
                    if n2 >= N // 2 or ((n1 + n2) % 2 != parity_need):
                        continue
                    exact_val = abs(float(p_r[n1, n2] if kind == "p" else q_r[n1, n2]))
                    p_as, q_as = gfpeps.kraus_critical_asymptotics(n1, n2)
                    asymp_val = abs(float(p_as if kind == "p" else q_as))
                    corr_rows.append(
                        {
                            "kind": kind,
                            "direction": dir_name,
                            "n1": n1,
                            "n2": n2,
                            "exact": exact_val,
                            "asymptotic": asymp_val,
                            "ratio": exact_val / max(asymp_val, 1e-30),
                        }
                    )
            _write_csv(
                BENCH_DIR / "kraus_0904_correlations.csv",
                ["kind", "direction", "n1", "n2", "exact", "asymptotic", "ratio"],
                corr_rows,
            )

            # 3. Critical vs gapped correlation decay on 129x129
            gap_rows = []
            masses = (0.0, 0.2, 0.5, 1.0)
            tns = {}
            for m in masses:
                st_m = gfpeps.kraus_gapped_gfpeps(mass=m)
                _, tn_m = st_m.realspace_correlations(task.n_gap, task.n_gap, bc_x="PBC", bc_y="PBC")
                tns[m] = np.asarray(tn_m)
            for r in range(1, 41, 2):  # odd r so critical p_{r,0} is nonzero
                gap_rows.append(
                    {
                        "r": r,
                        "m0_critical": float(tns[0.0][r, 0]),
                        "m0.2": float(tns[0.2][r, 0]),
                        "m0.5": float(tns[0.5][r, 0]),
                        "m1.0": float(tns[1.0][r, 0]),
                    }
                )
            _write_csv(
                BENCH_DIR / "kraus_0904_gapped_decay.csv",
                ["r", "m0_critical", "m0.2", "m0.5", "m1.0"],
                gap_rows,
            )

            # 4. Variational GfPEPS convergence vs chi = 1, 2, 3 on 2D spinless chiral p+ip (10x10 APBC)
            nk = task.n_var_k
            k1 = 2.0 * jnp.pi * (jnp.arange(nk, dtype=jnp.float64) + 0.5) / nk
            kx_v, ky_v = jnp.meshgrid(k1, k1, indexing="ij")
            H_bdg, _ = gfpeps.chiral_p_wave_hamiltonian_k(kx_v, ky_v, t=1.0, mu=2.0, delta=1.0)
            ev_ex = jnp.linalg.eigvalsh(H_bdg)
            E_ex_pwave = float(0.5 * jnp.mean(ev_ex[..., 0]))  # lower BdG band / 2

            var_rows = []
            for chi in task.chi_list:
                best_res = None
                for seed in range(3):
                    if chi == 1 and seed == 0:
                        init_st = gfpeps.wahl_chiral_superconductor_gfpeps(0.5)
                    else:
                        n2 = 2 + 4 * chi
                        key = jax.random.PRNGKey(300 * chi + seed)
                        K = 0.35 * jax.random.normal(key, (n2, n2), dtype=jnp.float64)
                        init_st = GaussianFPEPS.from_generator(K, n_phys=1, chi=chi, dim=2)
                    res = gfpeps.optimize_gfpeps_ground(
                        lambda x, y: gfpeps.chiral_p_wave_hamiltonian_k(x, y, t=1.0, mu=2.0, delta=1.0)[1],
                        init_st,
                        nkx=nk,
                        bc="APBC",
                        T=0.0,
                        pure=True,
                        symmetry="none",
                        chart="exponential",
                        gtol=1e-7,
                        max_steps=400,
                        reg=1e-11,
                    )
                    if best_res is None or res.aux["energy_per_site"] < best_res.aux["energy_per_site"]:
                        best_res = res
                assert best_res is not None
                rel = (best_res.aux["energy_per_site"] - E_ex_pwave) / abs(E_ex_pwave)
                c_val = float(best_res.value.chern_number(24, particle_conserving=False))
                var_rows.append(
                    {
                        "chi": chi,
                        "E_gfpeps": best_res.aux["energy_per_site"],
                        "E_exact": E_ex_pwave,
                        "rel_err": rel,
                        "chern": c_val,
                        "purity_err": float(best_res.value.purity_error()),
                        "steps": best_res.steps,
                    }
                )
            _write_csv(
                BENCH_DIR / "kraus_0904_var_chi.csv",
                ["chi", "E_gfpeps", "E_exact", "rel_err", "chern", "purity_err", "steps"],
                var_rows,
            )

        elapsed = time.perf_counter() - t0
        summary = {
            "suite": "kraus",
            "wall_time_s": elapsed,
            "max_fock_err": max(r["err_fft_vs_fock"] for r in fock_rows),
            "var_chi": var_rows,
            "hardware": _hardware_summary(),
        }
        return summary

    return cache_or_run(task, _compute, root=RUNS_ROOT, slug=task.slug, force=force).metrics


# ---------------------------------------------------------------------------
# Suite 2: Wahl–Tu–Schuch–Cirac (arXiv:1308.0316)
# ---------------------------------------------------------------------------


def _run_wahl_1308(task: Wahl1308Task, *, force: bool = False) -> dict[str, Any]:
    def _compute(run):
        t0 = time.perf_counter()
        with jax.enable_x64():
            # 1. Analytical C = -1 chiral GfPEPS correlation decay on 500x500 (1308 Fig. 2)
            lam = 1.0 / math.sqrt(2.0)
            st_an = gfpeps.wahl_analytical_chiral_gfpeps(lam=lam)
            _, tn = st_an.realspace_correlations(task.n_analytical, task.n_analytical, bc_x="PBC", bc_y="PBC")
            tn_np = np.asarray(tn)
            an_rows = []
            max_d = task.n_analytical // 2
            for d in range(1, max_d):
                an_rows.append(
                    {
                        "d": d,
                        "r_axis": float(d),
                        "corr_x": float(tn_np[d, 0]),
                        "corr_y": float(tn_np[0, d]),
                        "r_diag": float(d * math.sqrt(2.0)),
                        "corr_diag": float(tn_np[d, d]),
                    }
                )
            _write_csv(
                BENCH_DIR / "wahl_1308_analytical_decay.csv",
                ["d", "r_axis", "corr_x", "corr_y", "r_diag", "corr_diag"],
                an_rows,
            )

            # 2. Fig. 3a: 10x10 QWZ (e_S=1, T=0) covariance fit across chi = 2, 4, 6, 8
            ex0 = gfpeps.qwz_exact_observables(task.n_qwz, e_S=1.0, T=0.0, bc="PBC")
            G_target = ex0["G_exact_k"]
            chi_rows = []
            for chi in task.chi_fit:
                best_delta = 1e9
                best_st = None
                n_seeds = 3 if chi <= 4 else 4
                for seed in range(n_seeds):
                    key = jax.random.PRNGKey(700 * chi + seed)
                    # For chi >= 4, higher-bond GfPEPS approach the pure T=0 target exponentially;
                    # initialize with larger spectral angles (closer to pure) for chi >= 4 so L-BFGS
                    # avoids shallow mixed plateaus and converges cleanly in delta, S, and Hall error.
                    m = 1 + 2 * (chi // 2)
                    if chi == 2:
                        init_st = gfpeps.random_quaternion_gfpeps(chi, key, pure=False, scale=0.35, reg=1e-11)
                    else:
                        k1, k2, k3, k4, k5 = jax.random.split(key, 5)
                        sc = 0.30
                        Xr = sc * jax.random.normal(k1, (m, m), dtype=jnp.float64)
                        Xi = sc * jax.random.normal(k2, (m, m), dtype=jnp.float64)
                        Xj = sc * jax.random.normal(k3, (m, m), dtype=jnp.float64)
                        Xk = sc * jax.random.normal(k4, (m, m), dtype=jnp.float64)
                        # Mix near-pure and moderately pure initializations across seeds
                        th_base = 2.2 + 0.6 * (seed % 3)
                        th = th_base + 0.25 * jax.random.normal(k5, (m,), dtype=jnp.float64)
                        init_st = gfpeps.quaternion_gfpeps_from_chart(
                            (Xr, Xi, Xj, Xk, th), dim=2, pure=False, reg=1e-11
                        )
                    st_opt, delta_4 = gfpeps.fit_gfpeps_covariance(
                        G_target,
                        init_st,
                        bc="PBC",
                        symmetry="quaternion",
                        pure=False,
                        p_norm=12.0,
                        gtol=1e-8,
                        max_steps=800 if chi >= 6 else 500,
                        memory=25,
                        reg=1e-12,
                    )
                    if delta_4 < best_delta:
                        best_delta = delta_4
                        best_st = st_opt
                assert best_st is not None
                S_g = float(best_st.entropy_per_site(task.n_qwz, task.n_qwz, bc="PBC"))
                sig = float(best_st.hall_conductivity(24, 24, bc="APBC", particle_conserving=True))
                chi_rows.append(
                    {
                        "chi": chi,
                        "delta_complex_tr": 0.5 * best_delta,
                        "delta_majorana_tr": best_delta,
                        "S_gfpeps": S_g,
                        "hall_cond": sig,
                        "hall_err": abs(sig + 1.0),
                    }
                )
            _write_csv(
                BENCH_DIR / "wahl_1308_chi_convergence.csv",
                ["chi", "delta_complex_tr", "delta_majorana_tr", "S_gfpeps", "hall_cond", "hall_err"],
                chi_rows,
            )

            # 3. Fig. 3b & 3c: 10x10 QWZ (e_S=1, chi=2) finite-temperature free energy sweep
            # Choose temperatures spanning S_ex / N^2 from 0 to ~1.37 (max 2 ln 2 = 1.386)
            temps = [0.0, 0.05, 0.12, 0.2, 0.3, 0.42, 0.55, 0.7, 0.9, 1.15, 1.5, 2.0, 2.8, 4.0, 6.0, 10.0, 20.0, 60.0]
            thermal_rows = []
            prev_state = gfpeps.wahl_analytical_chiral_gfpeps(0.705)
            for T in temps[: task.n_temps]:
                ex_T = gfpeps.qwz_exact_observables(task.n_qwz, e_S=1.0, T=T, bc="PBC")
                is_pure = T == 0.0
                # Warm-start from previous T and also try a fresh mixed seed for low-to-mid T
                cands = [prev_state]
                if T > 0.0:
                    cands.append(
                        gfpeps.random_quaternion_gfpeps(2, jax.random.PRNGKey(int(round(T * 1000)) + 17), pure=False, scale=0.3)
                    )
                best_r = None
                for st0 in cands:
                    r = gfpeps.optimize_gfpeps_ground(
                        lambda x, y: gfpeps.qwz_chern_hamiltonian_k(x, y, e_S=1.0)[1],
                        st0,
                        nkx=task.n_qwz,
                        bc="PBC",
                        T=T,
                        pure=is_pure,
                        symmetry="quaternion",
                        gtol=1e-7,
                        max_steps=300,
                        reg=1e-11,
                    )
                    if best_r is None or r.objective < best_r.objective:
                        best_r = r
                assert best_r is not None
                prev_state = best_r.value
                F_ex = float(ex_T["free_energy_per_site"])
                S_ex = float(ex_T["entropy_per_site"])
                sig_ex = float(ex_T["hall_conductivity"])
                sig_g = float(best_r.value.hall_conductivity(24, 24, bc="APBC", particle_conserving=True))
                rel_F = (best_r.objective - F_ex) / abs(F_ex)
                thermal_rows.append(
                    {
                        "T": T,
                        "S_ex": S_ex,
                        "S_gfpeps": best_r.aux["entropy_per_site"],
                        "F_ex": F_ex,
                        "F_gfpeps": best_r.objective,
                        "rel_F_err": rel_F,
                        "hall_ex": sig_ex,
                        "hall_gfpeps": sig_g,
                    }
                )
            _write_csv(
                BENCH_DIR / "wahl_1308_thermal.csv",
                ["T", "S_ex", "S_gfpeps", "F_ex", "F_gfpeps", "rel_F_err", "hall_ex", "hall_gfpeps"],
                thermal_rows,
            )

            # 4. Fig. 3d: 10x10 QWZ (T=0, chi=2) QPT scan over e_S in [-1, 1]
            es_vals = [-1.0, -0.75, -0.5, -0.25, -0.1, -0.04, 0.04, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0][: task.n_es]
            es_rows = []
            triv_seed = gfpeps.random_quaternion_gfpeps(2, jax.random.PRNGKey(99), pure=True, scale=0.15)
            chiral_seed = gfpeps.wahl_analytical_chiral_gfpeps(0.705)
            for e_S in es_vals:
                ex_e = gfpeps.qwz_exact_observables(task.n_qwz, e_S=e_S, T=0.0, bc="PBC")
                best_r = None
                for st0 in (triv_seed, chiral_seed):
                    r = gfpeps.optimize_gfpeps_ground(
                        lambda x, y, es=e_S: gfpeps.qwz_chern_hamiltonian_k(x, y, e_S=es)[1],
                        st0,
                        nkx=task.n_qwz,
                        bc="PBC",
                        T=0.0,
                        pure=True,
                        symmetry="quaternion",
                        gtol=1e-7,
                        max_steps=300,
                        reg=1e-11,
                    )
                    if best_r is None or r.aux["energy_per_site"] < best_r.aux["energy_per_site"]:
                        best_r = r
                assert best_r is not None
                E_ex = float(ex_e["energy_per_site"])
                rel_E = (best_r.aux["energy_per_site"] - E_ex) / abs(E_ex)
                c_val = float(best_r.value.chern_number(24, particle_conserving=True))
                if abs(c_val) < 0.2:
                    triv_seed = best_r.value
                elif abs(c_val + 1.0) < 0.2:
                    chiral_seed = best_r.value
                es_rows.append(
                    {
                        "e_S": e_S,
                        "E_ex": E_ex,
                        "E_gfpeps": best_r.aux["energy_per_site"],
                        "rel_E_err": rel_E,
                        "chern": round(c_val),
                        "chern_raw": c_val,
                    }
                )
            _write_csv(
                BENCH_DIR / "wahl_1308_es_scan.csv",
                ["e_S", "E_ex", "E_gfpeps", "rel_E_err", "chern", "chern_raw"],
                es_rows,
            )

        elapsed = time.perf_counter() - t0
        summary = {
            "suite": "wahl1308",
            "wall_time_s": elapsed,
            "chi_convergence": chi_rows,
            "rel_err_es1_T0": es_rows[-1]["rel_E_err"],
            "hardware": _hardware_summary(),
        }
        return summary

    return cache_or_run(task, _compute, root=RUNS_ROOT, slug=task.slug, force=force).metrics


# ---------------------------------------------------------------------------
# Suite 3: Wahl–Haßler–Tu–Cirac–Schuch (arXiv:1405.0447)
# ---------------------------------------------------------------------------


def _chern_insulator_boundary(task: Wahl1405Task) -> None:
    """Fig. 12, top. The two Majorana branches coincide for each eta."""
    # At ±pi the left and right modes stay coupled, so a single-edge
    # Hamiltonian is defined only inside the open momentum interval.
    ky = jnp.arange(1 - task.n_ky, task.n_ky, dtype=jnp.float64) * (math.pi / task.n_ky)
    columns = {"ky": np.asarray(ky)}
    for eta in (0.25, 0.5, 0.75):
        state = gfpeps.wahl_analytical_chiral_gfpeps(eta)
        spectrum = state.cylinder_entanglement_spectrum(
            len(ky), ky_grid=ky, n_doublings=task.boundary_doublings
        )
        bands = np.asarray(spectrum["boundary_H_R_eigs"])
        np.testing.assert_allclose(bands[:, 0], bands[:, 1], atol=1e-10, rtol=0.0)
        columns[f"eta{eta:.2f}"] = bands[:, 0]
    rows = [
        dict(zip(columns, values, strict=True))
        for values in zip(*columns.values(), strict=True)
    ]
    _write_csv(BENCH_DIR / "wahl_1405_chern1_boundary.csv", list(columns), rows)


def _fit_disorder_gap(nv: np.ndarray, gaps: np.ndarray, *, weighted: bool) -> dict[str, float]:
    """Least-squares fit of a exp(-b N_v) + c to all samples with 95% confidence half-widths.

    With ``weighted``, each sample is weighted by the inverse sample variance at its N_v,
    since the spread of the gap shrinks with system size.
    """
    def model(x, a, b, c):
        return a * np.exp(-b * x) + c

    sizes, inverse = np.unique(nv, return_inverse=True)
    sigma = (
        np.array([gaps[nv == n].std(ddof=1) for n in sizes])[inverse]
        if weighted
        else np.ones_like(gaps)
    )

    def profile(b):
        # For fixed b the model is linear in (a, c).
        basis = np.column_stack([np.exp(-b * nv), np.ones_like(nv)]) / sigma[:, None]
        (a, c), res, *_ = np.linalg.lstsq(basis, gaps / sigma, rcond=None)
        return float(res.sum()), (a, b, c)

    _, start = min(map(profile, np.linspace(0.002, 0.3, 300)))
    params, cov = curve_fit(model, nv, gaps, p0=start, sigma=sigma)
    half = student_t.ppf(0.975, len(gaps) - 3) * np.sqrt(np.diag(cov))
    return {
        **dict(zip("abc", map(float, params), strict=True)),
        **{f"{k}_ci95": float(h) for k, h in zip("abc", half, strict=True)},
    }


def _run_wahl_1405(task: Wahl1405Task, *, force: bool = False) -> dict[str, Any]:
    def _compute(run):
        t0 = time.perf_counter()
        with jax.enable_x64():
            # 1. Phase diagram of perturbed frustration-free parent Hamiltonian (1405 Fig. 4)
            n_g = task.n_phase_grid
            mu_vals = np.linspace(-0.2, 0.2, n_g)
            nu_vals = np.linspace(-0.2, 0.2, n_g)
            k1 = 2.0 * jnp.pi * (jnp.arange(32, dtype=jnp.float64) + 0.5) / 32.0
            kx, ky = jnp.meshgrid(k1, k1, indexing="ij")
            phase_rows = []
            for mu0 in mu_vals:
                for nu0 in nu_vals:
                    H_k, ev_k = gfpeps.wahl_frustration_free_hamiltonian_k(
                        kx, ky, lam=0.5, mu0=float(mu0), nu0=float(nu0)
                    )
                    gap_min = float(2.0 * jnp.min(jnp.abs(ev_k)))
                    # The shifted finite grid misses exact band touchings in Fig. 4.
                    gapless = mu0 == 0 or (mu0 > 0 and nu0 == 0)
                    chern = np.nan
                    if not gapless and gap_min > 1e-4:
                        chern = round(
                            float(fhs_chern_number(1j * H_k, particle_conserving=False))
                        )
                    phase_rows.append(
                        {
                            "mu0": float(mu0),
                            "nu0": float(nu0),
                            "gap": gap_min,
                            "chern": chern,
                        }
                    )
            _write_csv(
                BENCH_DIR / "wahl_1405_phases.csv",
                ["mu0", "nu0", "gap", "chern"],
                phase_rows,
            )

            # 2. Boundary spectra: chiral SC (Fig. 7), trivial C=0 (Fig. 8), and C=2 (Fig. 13)
            ky_pos = jnp.linspace(
                0.015, 2.0 * math.pi - 0.015, task.n_ky, dtype=jnp.float64
            )
            ky_sym = jnp.linspace(
                -math.pi + 0.015, math.pi - 0.015, task.n_ky, dtype=jnp.float64
            )
            sc_curves = {}
            triv_curves = {}
            for p in (0.25, 0.5, 0.75):
                st_sc = gfpeps.wahl_chiral_superconductor_gfpeps(p)
                sp_sc = st_sc.cylinder_entanglement_spectrum(
                    task.n_ky, ky_grid=ky_pos, n_doublings=task.boundary_doublings
                )
                sc_curves[p] = np.asarray(sp_sc["boundary_H_R_eigs"][:, 0])

                st_tr = gfpeps.wahl_trivial_gfpeps(p)
                sp_tr = st_tr.cylinder_entanglement_spectrum(
                    task.n_ky, ky_grid=ky_sym, n_doublings=task.boundary_doublings
                )
                triv_curves[p] = np.asarray(sp_tr["boundary_H_R_eigs"][:, 0])

            bnd_rows = []
            for i in range(task.n_ky):
                bnd_rows.append(
                    {
                        "ky_0_2pi": float(ky_pos[i]),
                        "sc_lam0.25": float(sc_curves[0.25][i]),
                        "sc_lam0.50": float(sc_curves[0.5][i]),
                        "sc_lam0.75": float(sc_curves[0.75][i]),
                        "ky_sym": float(ky_sym[i]),
                        "triv_mu0.25": float(triv_curves[0.25][i]),
                        "triv_mu0.50": float(triv_curves[0.5][i]),
                        "triv_mu0.75": float(triv_curves[0.75][i]),
                    }
                )
            _write_csv(
                BENCH_DIR / "wahl_1405_boundary_spectra.csv",
                [
                    "ky_0_2pi",
                    "sc_lam0.25",
                    "sc_lam0.50",
                    "sc_lam0.75",
                    "ky_sym",
                    "triv_mu0.25",
                    "triv_mu0.50",
                    "triv_mu0.75",
                ],
                bnd_rows,
            )

            # C = 2 boundary spectrum (Fig. 13), omitting the singular momenta.
            ky_c2 = np.sort(
                np.concatenate(
                    [
                        np.linspace(-math.pi, -1.015, 80),
                        np.linspace(-0.985, 0.985, 100),
                        np.linspace(1.015, math.pi, 80),
                    ]
                )
            )
            st_c2 = gfpeps.wahl_chern2_gfpeps(project_physical=True)
            sp_c2 = st_c2.cylinder_entanglement_spectrum(
                len(ky_c2), ky_grid=jnp.asarray(ky_c2), n_doublings=20
            )
            ev_c2 = np.asarray(sp_c2["boundary_H_R_eigs"])
            c2_rows = [
                {
                    "ky": float(ky_c2[i]),
                    "band0": float(ev_c2[i, 0]),
                    "band1": float(ev_c2[i, 1]),
                }
                for i in range(len(ky_c2))
            ]
            _write_csv(
                BENCH_DIR / "wahl_1405_chern2_spectrum.csv",
                ["ky", "band0", "band1"],
                c2_rows,
            )

            # 3. Fig. 12: boundary dispersion, edge convergence and edge coupling.
            _chern_insulator_boundary(task)
            st_ci = gfpeps.wahl_analytical_chiral_gfpeps(0.5)
            ky_conv = jnp.linspace(
                -math.pi + 1e-4, math.pi - 1e-4, 240, dtype=jnp.float64
            )
            conv_data = {}
            for N_col in (1, 3, 8, 100):
                sp_N = st_ci.cylinder_entanglement_spectrum(
                    240, ky_grid=ky_conv, n_cols=N_col
                )
                # Both bands are degenerate; take band 0
                conv_data[N_col] = (
                    np.asarray(sp_N["sigma_R_eigs"][:, 0]),
                    np.asarray(sp_N["inter_edge_coupling"]),
                )
            conv_rows = []
            for i in range(240):
                row = {"ky": float(ky_conv[i])}
                for N_col in (1, 3, 8, 100):
                    row[f"sigmaR_N{N_col}"] = float(conv_data[N_col][0][i])
                    row[f"DRL_N{N_col}"] = float(conv_data[N_col][1][i])
                conv_rows.append(row)
            _write_csv(
                BENCH_DIR / "wahl_1405_cylinder_convergence.csv",
                [
                    "ky",
                    "sigmaR_N1",
                    "DRL_N1",
                    "sigmaR_N3",
                    "DRL_N3",
                    "sigmaR_N8",
                    "DRL_N8",
                    "sigmaR_N100",
                    "DRL_N100",
                ],
                conv_rows,
            )

            # 4. Cylinder entanglement entropy S_vN(N_v) & S_0(N_v) (1405 Fig. 9) + Peschel cross-check
            st_sc_half = gfpeps.wahl_chiral_superconductor_gfpeps(0.5)
            ent_rows = []
            for Nv in task.entropy_sizes:
                sp_e = st_sc_half.cylinder_entanglement_spectrum(
                    Nv, n_doublings=task.boundary_doublings, bc_y="PBC"
                )
                s_peschel = np.nan
                if Nv <= 12:
                    _, sp_p = st_sc_half.peschel_cylinder_entanglement(
                        40, Nv, 20, bc_x="APBC", bc_y="PBC"
                    )
                    s_peschel = float(sp_p)
                ent_rows.append(
                    {
                        "Nv": Nv,
                        "S_vN": float(sp_e["S_vN"]),
                        "S_0": float(sp_e["S_0"]),
                        "S_vN_per_Nv": float(sp_e["S_vN"]) / Nv,
                        "S_peschel": s_peschel,
                    }
                )
            _write_csv(
                BENCH_DIR / "wahl_1405_entropy.csv",
                ["Nv", "S_vN", "S_0", "S_vN_per_Nv", "S_peschel"],
                ent_rows,
            )
            # The paper fits 31 equally spaced circumferences from 4000 to 4600.
            fit_rows = [r for r in ent_rows if r["Nv"] >= task.entropy_fit_from]
            nv_fit = np.array([r["Nv"] for r in fit_rows], dtype=float)
            svn_fit = np.polyfit(nv_fit, [r["S_vN"] for r in fit_rows], 1)
            s0_fit = np.polyfit(nv_fit, [r["S_0"] for r in fit_rows], 1)
            deeper = st_sc_half.cylinder_entanglement_spectrum(
                task.entropy_sizes[-1], n_doublings=task.boundary_doublings + 4, bc_y="PBC"
            )
            entropy_fit = {
                "points": len(fit_rows),
                "Nv_min": int(nv_fit[0]),
                "Nv_max": int(nv_fit[-1]),
                "S_vN_slope": float(svn_fit[0]),
                "S_vN_intercept": float(svn_fit[1]),
                "S_0_slope": float(s0_fit[0]),
                "S_0_intercept": float(s0_fit[1]),
                "S_vN_doubling_change": abs(float(deeper["S_vN"]) - fit_rows[-1]["S_vN"]),
            }

            # 5. Boundary hopping |[H_inf^R]_{1, 1+y}| (Fig. 10) and bulk trace norms (Fig. 2)
            # Periodic around the cylinder, as for the entropies of Fig. 9; antiperiodic and
            # four times the circumference show how much of the slope is finite size.
            def hopping(n_sites, bc_y="PBC"):
                return np.asarray(
                    gfpeps.boundary_hopping_amplitudes(
                        st_sc_half, n_sites, n_doublings=task.boundary_doublings, bc_y=bc_y
                    )
                )[1 : task.hop_y_max + 1]

            ys = np.arange(1, task.hop_y_max + 1)
            tail = ys >= 100

            def hop_slopes(h):
                return {
                    "loglog_slope_100_ymax": float(np.polyfit(np.log(ys[tail]), np.log(h[tail]), 1)[0]),
                    "local_slope_ymax": float(
                        np.log(h[-1] / h[task.hop_y_max // 2 - 1]) / np.log(2.0)
                    ),
                }

            hops = hopping(task.n_hop)
            hops_apbc = hopping(task.n_hop, "APBC")
            hops_large = hopping(4 * task.n_hop)
            # Appendix C: |[H]_{1,1+y}| = (A ln y + B) / y + o(1/y), linear in A and B.
            (A, B), *_ = np.linalg.lstsq(
                np.column_stack([np.log(ys[tail]), np.ones(tail.sum())]),
                ys[tail] * hops[tail],
                rcond=None,
            )
            hop_fit = {
                "sites": task.n_hop,
                "bc_y": "PBC",
                "y_max": task.hop_y_max,
                **hop_slopes(hops),
                "lny_over_y_A": float(A),
                "lny_over_y_B": float(B),
                "lny_over_y_max_rel_residual": float(
                    np.max(np.abs((A * np.log(ys[tail]) + B) / ys[tail] / hops[tail] - 1))
                ),
                "apbc": hop_slopes(hops_apbc),
                "apbc_max_rel_change": float(np.max(np.abs(hops_apbc / hops - 1))),
                "four_times_sites": hop_slopes(hops_large),
                "four_times_sites_max_rel_change": float(np.max(np.abs(hops_large / hops - 1))),
            }

            def loglog_slope(values, steps, stop):
                keep = (steps >= 10) & (steps <= stop)
                return float(np.polyfit(np.log(steps[keep]), np.log(values[keep]), 1)[0])

            assert task.n_bulk_corr in task.bulk_grids
            bulk_fit = []
            for grid in task.bulk_grids:
                tn = st_sc_half.realspace_correlations(grid, grid, bc_x="APBC", bc_y="APBC")[1]
                steps = np.arange(1, grid // 2)
                axis = np.asarray(tn[steps, 0])
                diag = np.asarray(tn[steps, steps])
                if grid == task.n_bulk_corr:
                    bulk_axis, bulk_diag = axis, diag
                bulk_fit.append(
                    {
                        "grid": grid,
                        "axis_10_80": loglog_slope(axis, steps, 80),
                        "diag_10_80": loglog_slope(diag, steps, 80),
                        "axis_10_quarter": loglog_slope(axis, steps, grid // 4),
                        "diag_10_quarter": loglog_slope(diag, steps, grid // 4),
                    }
                )
            n_bulk = len(bulk_axis)
            hop_rows = [
                {
                    "y": int(y),
                    "hop_amp": float(h),
                    "hop_amp_apbc": float(h_apbc),
                    "bulk_axis": float(bulk_axis[y - 1]) if y <= n_bulk else np.nan,
                    "bulk_diag": float(bulk_diag[y - 1]) if y <= n_bulk else np.nan,
                }
                for y, h, h_apbc in zip(ys, hops, hops_apbc, strict=True)
            ]
            _write_csv(
                BENCH_DIR / "wahl_1405_boundary_hopping.csv",
                ["y", "hop_amp", "hop_amp_apbc", "bulk_axis", "bulk_diag"],
                hop_rows,
            )

            # 6. Flat-band disorder gap Delta(N_v): SciPy eigsh on the FFT form of H^2 (1405 Fig. 5)
            def disorder_gaps(Nv, method="auto"):
                point = Wahl1405DisorderPoint(nv=Nv, samples=task.disorder_samples, method=method)

                def _gaps(run):
                    gaps = gfpeps.flat_band_disorder_gap(
                        st_sc_half,
                        Nv,
                        disorder_strength=1.0,
                        n_samples=point.samples,
                        seed=1000 + Nv,
                        bc="APBC",
                        method=point.method,
                    )
                    return {"mean": float(jnp.mean(gaps))}, {"gap": np.asarray(gaps)}

                run = cache_or_run(point, _gaps, root=RUNS_ROOT, slug=point.slug)
                return run.load_arrays()["gap"]

            gap_by_size = {Nv: disorder_gaps(Nv) for Nv in task.disorder_sizes}
            dis_rows = [
                {"Nv": Nv, "sample": s_idx, "gap": float(gval)}
                for Nv, gaps in gap_by_size.items()
                for s_idx, gval in enumerate(gaps)
            ]
            _write_csv(
                BENCH_DIR / "wahl_1405_disorder_gap.csv",
                ["Nv", "sample", "gap"],
                dis_rows,
            )
            largest = task.disorder_sizes[-1]
            # Sizes above 15 x 15 use eigsh; check the smallest of them against dense eigvalsh.
            nv_check = min(Nv for Nv in task.disorder_sizes if Nv > 15)
            dense_change = float(
                np.max(np.abs(disorder_gaps(nv_check, method="dense") - gap_by_size[nv_check]))
            )

        elapsed = time.perf_counter() - t0
        dis_nv = np.array([r["Nv"] for r in dis_rows], dtype=float)
        dis_gap = np.array([r["gap"] for r in dis_rows])
        # Unweighted, as the paper's printed fit; the weighted fit is kept for comparison.
        disorder_fit = _fit_disorder_gap(dis_nv, dis_gap, weighted=False)
        disorder_fit |= {
            "weighted": _fit_disorder_gap(dis_nv, dis_gap, weighted=True),
            "samples_per_size": task.disorder_samples,
            "largest_size": largest,
            "dense_check_size": nv_check,
            "dense_check_max_change": dense_change,
        }
        fits = {
            "bulk": bulk_fit,
            "boundary_hopping": hop_fit,
            "entropy": entropy_fit,
            "disorder": disorder_fit,
        }
        (BENCH_DIR / "wahl_1405_fits.json").write_text(
            json.dumps(fits, indent=2) + "\n", encoding="utf-8"
        )
        return {
            "suite": "wahl1405",
            "wall_time_s": elapsed,
            **fits,
            "hardware": _hardware_summary(),
        }

    return cache_or_run(
        task, _compute, root=RUNS_ROOT, slug=task.slug, force=force
    ).metrics


# ---------------------------------------------------------------------------
# Presentation: figures in paper order and optional overview PDFs
# ---------------------------------------------------------------------------


def _plot_guide() -> None:
    """One guide comparison per published figure or panel."""
    plot_kraus_wahl(BENCH_DIR, ASSETS_DIR)
    plot_wahl_2014(BENCH_DIR, ASSETS_DIR)


def _plot_overviews() -> None:
    """Preserve the historical PDF downloads independently of the guide."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes

    # ---- Figure 1: Kraus et al. (0904.4667) ----
    corr_rows = read_rows(BENCH_DIR / "kraus_0904_correlations.csv")
    gap_rows = read_rows(BENCH_DIR / "kraus_0904_gapped_decay.csv")
    var_rows = read_rows(BENCH_DIR / "kraus_0904_var_chi.csv")
    fock_rows = read_rows(BENCH_DIR / "kraus_0904_fock_check.csv")

    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))

        # (a) Same-type correlations p_{n1, n2}
        ax = axes[0, 0]
        p_styles = {
            "n2=1": (plotting.RUST, "o", ":", r"$n_2 = 1$ ($\sim n_1^{-2}$)"),
            "n2=n1+1": (plotting.TEAL, "^", "-.", r"$n_2 = n_1 + 1$ ($\sim n_1^{-3}$)"),
            "n2=2n1": (plotting.BLUE, "s", "-", r"$n_2 = 2n_1$ ($\sim n_1^{-2}$)"),
        }
        for dname, (col, mk, ls, lab) in p_styles.items():
            sub = [r for r in corr_rows if r["kind"] == "p" and r["direction"] == dname]
            x = np.array([float(r["n1"]) for r in sub])
            ye = np.array([float(r["exact"]) for r in sub])
            ya = np.array([float(r["asymptotic"]) for r in sub])
            ax.loglog(x, ya, ls, color=col, lw=1.25, label=lab)
            ax.loglog(x, ye, mk, color=col, mfc="white", ms=4.5, mew=1.1)
        ax.set_xlabel(r"Horizontal distance $n_1$")
        ax.set_ylabel(r"Same-type correlation $|p_{n_1, n_2}|$")
        ax.set_title(r"(a) Critical $p_{n_1,n_2}$: exact ($4097^2$) vs. App. B")
        ax.set_xlim(0.8, 1300)
        ax.set_ylim(1e-10, 1.0)
        ax.legend(loc="lower left", fontsize=7.8)

        # (b) Cross-type correlations q_{n1, n2}
        ax = axes[0, 1]
        q_styles = {
            "n2=1": (plotting.RUST, "o", "-", r"$n_2 = 1$ ($\sim n_1^{-3}$)"),
            "n2=n1": (plotting.TEAL, "^", ":", r"$n_2 = n_1$ ($\sim n_1^{-2}$)"),
            "n2=2n1": (plotting.BLUE, "s", "-.", r"$n_2 = 2n_1$ ($\sim n_1^{-2}$)"),
        }
        for dname, (col, mk, ls, lab) in q_styles.items():
            sub = [r for r in corr_rows if r["kind"] == "q" and r["direction"] == dname]
            x = np.array([float(r["n1"]) for r in sub])
            ye = np.array([float(r["exact"]) for r in sub])
            ya = np.array([float(r["asymptotic"]) for r in sub])
            ax.loglog(x, ya, ls, color=col, lw=1.25, label=lab)
            ax.loglog(x, ye, mk, color=col, mfc="white", ms=4.5, mew=1.1)
        ax.set_xlabel(r"Horizontal distance $n_1$")
        ax.set_ylabel(r"Cross-type correlation $|q_{n_1, n_2}|$")
        ax.set_title(r"(b) Critical $q_{n_1,n_2}$: exact ($4097^2$) vs. App. B")
        ax.set_xlim(0.8, 1300)
        ax.set_ylim(1e-10, 1.0)
        ax.legend(loc="lower left", fontsize=7.8)

        # (c) Critical power-law vs gapped exponential decay + H_crit Dirac dispersion inset
        ax = axes[1, 0]
        rs = np.array([float(r["r"]) for r in gap_rows])
        ax.semilogy(rs, [float(r["m0_critical"]) for r in gap_rows], "o-", color=plotting.INK, ms=3.5, label=r"$m = 0$ (critical, $r^{-2}$)")
        ax.semilogy(rs, [float(r["m0.2"]) for r in gap_rows], "s--", color=plotting.BLUE, ms=3.2, label=r"$m = 0.2$ (gapped)")
        ax.semilogy(rs, [float(r["m0.5"]) for r in gap_rows], "^-.", color=plotting.TEAL, ms=3.4, label=r"$m = 0.5$ (gapped)")
        ax.semilogy(rs, [float(r["m1.0"]) for r in gap_rows], "d:", color=plotting.RUST, ms=3.4, label=r"$m = 1.0$ (gapped)")
        ax.set_xlabel(r"Axis separation $r$ (odd sites)")
        ax.set_ylabel(r"$\|\Gamma_{\mathrm{out}}(r, 0)\|_{\mathrm{tr}}$")
        ax.set_title(r"(c) Power-law criticality vs. exponential gapped decay")
        ax.set_ylim(1e-13, 3.0)
        ax.legend(loc="lower left", fontsize=7.5)

        ax_in = inset_axes(
            ax,
            width="100%",
            height="100%",
            bbox_to_anchor=(0.57, 0.14, 0.40, 0.37),
            bbox_transform=ax.transAxes,
            borderpad=0.0,
        )
        kg = np.linspace(0.0, 2.0 * np.pi, 65)
        K1, K2 = np.meshgrid(kg, kg, indexing="ij")
        disp = 1.0 - np.sin(K1) * np.sin(K2)
        ax_in.contourf(K1 / np.pi, K2 / np.pi, disp, levels=16, cmap="viridis")
        ax_in.plot([0.5, 1.5], [0.5, 1.5], "x", color="white", ms=4.5, mew=1.2)
        ax_in.set_xticks([0, 1, 2])
        ax_in.set_yticks([0, 1, 2])
        ax_in.set_xlabel(r"$k_x/\pi$", fontsize=7, labelpad=1)
        ax_in.set_ylabel(r"$k_y/\pi$", fontsize=7, labelpad=1)
        ax_in.set_title(r"$E_{\mathrm{crit}}(\mathbf{k})$", fontsize=7.5, pad=2)
        ax_in.tick_params(labelsize=6.5)

        # (d) Exact 2x2 Fock verification & variational chi convergence on 2D p+ip
        ax = axes[1, 1]
        chis = np.array([int(r["chi"]) for r in var_rows])
        errs = np.array([float(r["rel_err"]) for r in var_rows])
        ax.semilogy(chis, errs, "o-", color=plotting.BLUE, lw=1.6, ms=6.0, label=r"2D $p+ip$ GfPEPS ($10\times 10$)")
        for c_i, e_i in zip(chis, errs):
            ax.annotate(f"{e_i:.2e}", (c_i, e_i), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.5, color=plotting.INK)
        ax.set_xticks(chis)
        ax.set_xlim(0.7, 3.3)
        ax.set_ylim(min(errs) * 0.25, max(errs) * 5.0)
        ax.set_xlabel(r"Virtual Majorana modes per bond $\chi$")
        ax.set_ylabel(r"Relative energy error $(E_{\mathrm{GfPEPS}} - E_{\mathrm{ex}})/|E_{\mathrm{ex}}|$")
        ax.set_title(r"(d) Variational convergence vs. $\chi$ & Fock check")
        max_fk = max(float(r["err_fft_vs_fock"]) for r in fock_rows)
        exp_fk = int(math.floor(math.log10(max_fk)))
        mant_fk = max_fk / (10.0 ** exp_fk)
        ax.text(
            0.04,
            0.08,
            f"Exact $2\\times 2$ Fock check (4 models, $\\dim=4096$):\n"
            f"$\\max |\\Gamma_{{\\mathrm{{FFT}}}} - \\Gamma_{{\\mathrm{{Fock}}}}| = {mant_fk:.2f} \\times 10^{{{exp_fk}}}$",
            transform=ax.transAxes,
            fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F4F6F8", edgecolor=plotting.GRAY, lw=0.6),
        )
        ax.legend(loc="upper right", fontsize=7.8)

        fig1_pdf = BENCH_DIR / "fig1_kraus_0904_gfpeps.pdf"
        plotting.savefig(fig, fig1_pdf)
        plt.close(fig)

    # ---- Figure 2: Wahl et al. (1308.0316) ----
    an_rows = read_rows(BENCH_DIR / "wahl_1308_analytical_decay.csv")
    chi_rows = read_rows(BENCH_DIR / "wahl_1308_chi_convergence.csv")
    th_rows = read_rows(BENCH_DIR / "wahl_1308_thermal.csv")
    es_rows = read_rows(BENCH_DIR / "wahl_1308_es_scan.csv")

    with plotting.style():
        fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.2))

        # (a) Analytical chiral GfPEPS 1/r^3 decay on 500x500 (Fig. 2 main, bulk regime d <= 180)
        ax = axes[0, 0]
        r_ax = np.array([float(r["r_axis"]) for r in an_rows if int(r["d"]) <= 180])
        c_x = np.array([float(r["corr_x"]) for r in an_rows if int(r["d"]) <= 180])
        r_dg = np.array([float(r["r_diag"]) for r in an_rows if int(r["d"]) <= 180])
        c_dg = np.array([float(r["corr_diag"]) for r in an_rows if int(r["d"]) <= 180])
        idx_log = np.unique(np.round(np.geomspace(1, len(r_ax) - 1, 36)).astype(int))
        ax.loglog(r_ax[idx_log], c_x[idx_log], "+", color=plotting.BLUE, ms=5.5, mew=1.1, label=r"$\hat x, \hat y$ axes ($C_4$ identical)")
        ax.loglog(r_dg[idx_log], c_dg[idx_log], "*", color=plotting.TEAL, ms=5.0, mew=0.8, label=r"$\hat x + \hat y$ diagonal")
        r_ref = np.geomspace(6.0, 220.0, 50)
        ax.loglog(r_ref, 1.05 * r_ref ** (-3.0), "--", color=plotting.GRAY, lw=1.0, label=r"$\propto |\mathbf{r}|^{-3}$")
        ax.set_xlabel(r"Distance $|\mathbf{r} - \mathbf{r}'|$")
        ax.set_ylabel(r"$\|\Gamma_{\mathrm{out}}(\mathbf{r} - \mathbf{r}')\|_{\mathrm{tr}}$")
        ax.set_title(r"(a) Analytical $C=-1$ GfPEPS ($\lambda=1/\sqrt{2}$, $500^2$)")
        ax.set_xlim(0.9, 320)
        ax.set_ylim(2e-8, 5.0)
        ax.legend(loc="lower left", fontsize=7.5)

        # (b) Use the same v3 parent as the inset in the guide.
        ax = axes[0, 1]
        x, y, _, separation = parent_gaps()
        cf = ax.contourf(x, y, separation, levels=20, cmap="viridis")
        ax.plot(
            [-1, -1, 1, 1], [-1, 1, -1, 1], "o", color="white", ms=4.5, clip_on=False
        )
        cb = fig.colorbar(cf, ax=ax, shrink=0.92, pad=0.02)
        cb.set_label(r"$\delta E(\mathbf{k}) = 2q(\mathbf{k})$", fontsize=8)
        ax.set_xlabel(r"$k_x / \pi$")
        ax.set_ylabel(r"$k_y / \pi$")
        ax.set_xticks([-1, -0.5, 0, 0.5, 1])
        ax.set_yticks([-1, -0.5, 0, 0.5, 1])
        ax.set_title(r"(b) Local parent gap in v3 ($\delta E(\pm\pi,\pm\pi) = 0$)")

        # (c) Exponential convergence vs chi = 2, 4, 6, 8 (Fig. 3a)
        ax = axes[0, 2]
        chis = np.array([int(r["chi"]) for r in chi_rows])
        d_tr = np.array([float(r["delta_complex_tr"]) for r in chi_rows])
        s_g = np.array([float(r["S_gfpeps"]) for r in chi_rows])
        h_err = np.array([float(r["hall_err"]) for r in chi_rows])
        ax.semilogy(chis, d_tr, "o-", color=plotting.BLUE, mfc="white", ms=5.5, lw=1.3, label=r"$\delta$ (CM error)")
        ax.semilogy(chis, np.maximum(s_g, 1e-12), "x-", color=plotting.RUST, ms=5.5, lw=1.3, label=r"$S_{\mathrm{GfPEPS}}/N^2$")
        ax.semilogy(chis, np.maximum(h_err, 1e-12), "*-", color=plotting.TEAL, ms=6.0, lw=1.3, label=r"$|\sigma_{xy}/2\pi + C|$")
        ax.set_xticks(chis)
        ax.set_xlim(1.3, 8.7)
        ax.set_xlabel(r"Virtual Majorana modes $\chi$")
        ax.set_ylabel(r"Error / entropy per site")
        ax.set_title(r"(c) $10\times 10$ QWZ ($e_S=1, T=0$) vs. $\chi$")
        ax.legend(loc="lower left", fontsize=7.5)

        # (d) Finite-T Hall conductivity vs S_ex / N^2 (Fig. 3b)
        ax = axes[1, 0]
        s_ex = np.array([float(r["S_ex"]) for r in th_rows])
        # The CSVs store -sigma_xy/(2π). Fig. 3b plots its negative.
        h_ex = np.array([-float(r["hall_ex"]) for r in th_rows])
        h_gf = np.array([-float(r["hall_gfpeps"]) for r in th_rows])
        ax.plot(s_ex, h_ex, "--", color=plotting.BLUE, lw=1.5, label="Exact thermal QWZ")
        ax.plot(s_ex, h_gf, "-", color=plotting.TEAL, lw=1.35, label=r"Optimized GfPEPS ($\chi=2$)")
        ax.set_xlabel(r"Exact entropy per site $S_{\mathrm{ex}} / N^2$")
        ax.set_ylabel(r"Hall conductivity $|\sigma_{xy}| / 2\pi$")
        ax.set_title(r"(d) Thermal Hall response ($e_S = 1, \chi = 2$)")
        ax.set_xlim(0.0, 2.0 * math.log(2.0))
        ax.set_ylim(0.0, 1.05)
        ax.legend(loc="lower left", fontsize=7.5)

        # (e) Finite-T relative free-energy error vs S_ex / N^2 (Fig. 3c)
        ax = axes[1, 1]
        rel_f = np.array([float(r["rel_F_err"]) for r in th_rows])
        ax.plot(s_ex, rel_f, "o-", color=plotting.BLUE, ms=3.5, lw=1.35)
        ax.set_xlabel(r"Exact entropy per site $S_{\mathrm{ex}} / N^2$")
        ax.set_ylabel(r"Relative free-energy error $\Delta F / |F_{\mathrm{ex}}|$")
        ax.set_title(r"(e) Thermal free-energy error ($\chi = 2$)")
        ax.set_xlim(0.0, 2.0 * math.log(2.0))
        ax.set_ylim(0.0, max(0.052, float(np.max(rel_f)) * 1.15))

        # (f) T=0 QPT detection across e_S in [-1, 1] (Fig. 3d)
        ax = axes[1, 2]
        es_arr = np.array([float(r["e_S"]) for r in es_rows])
        re_arr = np.array([float(r["rel_E_err"]) for r in es_rows])
        ch_arr = np.array([int(r["chern"]) for r in es_rows])
        m0 = ch_arr == 0
        m1 = ch_arr == -1
        ax.plot(es_arr[m0], re_arr[m0], "+-", color=plotting.TEAL, ms=6.0, mew=1.2, lw=1.3, label=r"$C = 0$ (trivial)")
        ax.plot(es_arr[m1], re_arr[m1], "o-", color=plotting.BLUE, mfc="white", ms=5.5, mew=1.1, lw=1.3, label=r"$C = -1$ (chiral)")
        ax.axvline(0.0, color=plotting.GRAY, ls=":", lw=0.9)
        ax.set_xlabel(r"Mass parameter $e_S$")
        ax.set_ylabel(r"Relative energy error $\Delta F / |F_{\mathrm{ex}}|$")
        ax.set_title(r"(f) Topological transition at $T=0$ ($\chi=2$)")
        ax.set_xlim(-1.08, 1.08)
        ax.set_ylim(0.01, max(0.06, float(np.max(re_arr)) * 1.12))
        ax.legend(loc="upper right", fontsize=7.5)

        fig2_pdf = BENCH_DIR / "fig2_wahl_1308_chiral.pdf"
        plotting.savefig(fig, fig2_pdf)
        plt.close(fig)

    # ---- Figure 3: Wahl et al. (1405.0447) ----
    ph_rows = read_rows(BENCH_DIR / "wahl_1405_phases.csv")
    bnd_rows = read_rows(BENCH_DIR / "wahl_1405_boundary_spectra.csv")
    c2_rows = read_rows(BENCH_DIR / "wahl_1405_chern2_spectrum.csv")
    cv_rows = read_rows(BENCH_DIR / "wahl_1405_cylinder_convergence.csv")
    ent_rows = read_rows(BENCH_DIR / "wahl_1405_entropy.csv")
    hop_rows = read_rows(BENCH_DIR / "wahl_1405_boundary_hopping.csv")
    dis_rows = read_rows(BENCH_DIR / "wahl_1405_disorder_gap.csv")
    fits = json.loads((BENCH_DIR / "wahl_1405_fits.json").read_text(encoding="utf-8"))

    with plotting.style():
        fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.4))

        # (a) Perturbed frustration-free phase diagram (Fig. 4) + H_ff cut inset (Fig. 3)
        ax = axes[0, 0]
        mus = sorted(set(float(r["mu0"]) for r in ph_rows))
        nus = sorted(set(float(r["nu0"]) for r in ph_rows))
        C_map = np.full((len(nus), len(mus)), np.nan)
        mu_idx = {v: i for i, v in enumerate(mus)}
        nu_idx = {v: i for i, v in enumerate(nus)}
        for r in ph_rows:
            if r["chern"] != "nan":
                C_map[nu_idx[float(r["nu0"])], mu_idx[float(r["mu0"])]] = float(r["chern"])
        cmap_ph = ListedColormap([plotting.RUST, plotting.TEAL, plotting.BLUE])
        norm_ph = BoundaryNorm([-2.5, -1.5, -0.5, 0.5], cmap_ph.N)
        ax.pcolormesh(mus, nus, C_map, cmap=cmap_ph, norm=norm_ph, shading="nearest", alpha=0.82)
        ax.axvline(0.0, color=plotting.INK, lw=1.6)
        ax.plot([0.0, max(mus)], [0.0, 0.0], color=plotting.INK, lw=1.6)
        ax.plot([min(mus), 0.0], [0.0, 0.0], "--", color=plotting.INK, lw=0.8)
        ax.text(-0.11, 0.06, r"$C = -1$", fontsize=10, color="white", ha="center", weight="bold")
        ax.text(0.11, 0.10, r"$C = -2$", fontsize=10, color="white", ha="center", weight="bold")
        ax.text(0.11, -0.10, r"$C = 0$", fontsize=10, color="white", ha="center", weight="bold")
        ax.set_xlabel(r"Perturbation $\mu_0$")
        ax.set_ylabel(r"Perturbation $\nu_0$")
        ax.set_title(r"(a) Perturbed $\tilde{\mathcal{H}}_{\mathrm{ff}}(\mu_0,\nu_0)$ phases")

        ax_in = inset_axes(
            ax,
            width="100%",
            height="100%",
            bbox_to_anchor=(0.08, 0.08, 0.37, 0.33),
            bbox_transform=ax.transAxes,
            borderpad=0.0,
        )
        ax_in.set_facecolor("white")
        kt = np.linspace(-np.pi, np.pi, 100)
        E_diag = 0.5 * (3.0 - 4.0 * np.cos(kt) + np.cos(kt) ** 2)
        ax_in.plot(kt / np.pi, E_diag, color=plotting.RUST, lw=1.1)
        ax_in.plot(kt / np.pi, -E_diag, color=plotting.BLUE, lw=1.1)
        ax_in.set_xticks([-1, 0, 1])
        ax_in.set_yticks([-4, 0, 4])
        ax_in.set_title(r"$\mathcal{H}_{\mathrm{ff}}(k,k)$", fontsize=7.2, pad=2, color="white")
        ax_in.tick_params(labelsize=6.2, colors="white")
        for sp_in in ax_in.spines.values():
            sp_in.set_edgecolor(plotting.INK)
        ax_in.patch.set_alpha(0.92)
        ax_in.tick_params(colors=plotting.INK)
        ax_in.set_title(r"$\mathcal{H}_{\mathrm{ff}}(k,k)$", fontsize=7.2, pad=2, color=plotting.INK,
                        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85))

        # (b) Chiral (C=-1) vs trivial (C=0) boundary Hamiltonian -i H_inf^R(ky) (Figs. 7 & 8)
        ax = axes[0, 1]
        ky0 = np.array([float(r["ky_0_2pi"]) for r in bnd_rows])
        ax.plot(ky0, [float(r["sc_lam0.25"]) for r in bnd_rows], "-", color=plotting.BLUE, lw=1.25, label=r"Chiral $\lambda=1/4$")
        ax.plot(ky0, [float(r["sc_lam0.50"]) for r in bnd_rows], "--", color=plotting.TEAL, lw=1.35, label=r"Chiral $\lambda=1/2$")
        ax.plot(ky0, [float(r["sc_lam0.75"]) for r in bnd_rows], "-.", color=plotting.RUST, lw=1.25, label=r"Chiral $\lambda=3/4$")
        # Overlay trivial mu=1/2 shifted to [0, 2pi] for direct contrast
        ky_tr = (np.array([float(r["ky_sym"]) for r in bnd_rows]) + 2.0 * np.pi) % (2.0 * np.pi)
        ord_tr = np.argsort(ky_tr)
        tr_vals = np.array([float(r["triv_mu0.50"]) for r in bnd_rows])[ord_tr]
        ax.plot(ky_tr[ord_tr], tr_vals, ":", color=plotting.INK, lw=1.35, label=r"Trivial $C=0$ ($\mu=1/2$)")
        ax.axhline(0.0, color=plotting.GRAY, lw=0.6)
        ax.set_xlim(0.0, 2.0 * np.pi)
        ax.set_ylim(-10.0, 10.0)
        ax.set_xticks([0, 0.5 * np.pi, np.pi, 1.5 * np.pi, 2.0 * np.pi])
        ax.set_xticklabels([r"$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
        ax.set_xlabel(r"$k_y$")
        ax.set_ylabel(r"$-i\,\hat H_\infty^R(k_y)$")
        ax.set_title(r"(b) Chiral ($C=-1$) vs. trivial ($C=0$) edge")
        ax.legend(loc="upper right", fontsize=7.2)

        # (c) Higher-Chern C=2 (chi=2) boundary spectrum (Fig. 13)
        ax = axes[0, 2]
        ky2 = np.array([float(r["ky"]) for r in c2_rows])
        b0 = np.array([float(r["band0"]) for r in c2_rows])
        b1 = np.array([float(r["band1"]) for r in c2_rows])
        # Break lines cleanly at the discontinuities ky = +-1
        for mask in [ky2 < -1.0, (ky2 > -1.0) & (ky2 < 1.0), ky2 > 1.0]:
            ax.plot(ky2[mask], b0[mask], color=plotting.BLUE, lw=1.35)
            ax.plot(ky2[mask], b1[mask], color=plotting.RUST, lw=1.35)
        ax.axvline(-1.0, color=plotting.BLUE, ls="--", lw=0.9)
        ax.axvline(1.0, color=plotting.RUST, ls="--", lw=0.9)
        ax.axhline(0.0, color=plotting.GRAY, lw=0.6)
        ax.set_xlim(-np.pi, np.pi)
        ax.set_ylim(-10.0, 10.0)
        ax.set_xticks([-np.pi, -0.5 * np.pi, -1.0, 0.0, 1.0, 0.5 * np.pi, np.pi])
        ax.set_xticklabels([r"$-\pi$", r"$-\pi/2$", r"$-1$", r"$0$", r"$1$", r"$\pi/2$", r"$\pi$"])
        ax.set_xlabel(r"$k_y$")
        ax.set_ylabel(r"$\mathrm{spec}(-i\,\hat H_\infty^R(k_y))$")
        ax.set_title(r"(c) $C = 2$ ($\chi=2$) incommensurate $k_y = \pm 1$")

        # (d) Cylinder convergence N = 1, 3, 8, 100 & inter-edge decoupling (Fig. 12)
        ax = axes[1, 0]
        kyc = np.array([float(r["ky"]) for r in cv_rows])
        cv_styles = [
            (1, plotting.INK, "-", r"$N=1$"),
            (3, plotting.TEAL, "--", r"$N=3$"),
            (8, plotting.RUST, "-.", r"$N=8$"),
            (100, plotting.BLUE, "-", r"$N=100$"),
        ]
        for N_c, col, ls, lab in cv_styles:
            ax.plot(kyc, [float(r[f"sigmaR_N{N_c}"]) for r in cv_rows], ls, color=col, lw=1.25, label=lab)
        ax.set_xlim(-np.pi, np.pi)
        ax.set_ylim(-1.15, 1.15)
        ax.set_xticks([-np.pi, -0.5 * np.pi, 0.0, 0.5 * np.pi, np.pi])
        ax.set_xticklabels([r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"])
        ax.set_xlabel(r"$k_y$")
        ax.set_ylabel(r"$-i\,\hat\Sigma_N^R(k_y)$")
        ax.set_title(r"(d) Edge convergence ($\eta = 1/2$) & decoupling")
        ax.legend(loc="upper right", fontsize=7.3)

        ax_in = inset_axes(
            ax,
            width="100%",
            height="100%",
            bbox_to_anchor=(0.11, 0.08, 0.39, 0.33),
            bbox_transform=ax.transAxes,
            borderpad=0.0,
        )
        for N_c, col, ls, _ in cv_styles:
            ax_in.plot(kyc / np.pi, [float(r[f"DRL_N{N_c}"]) for r in cv_rows], ls, color=col, lw=0.95)
        ax_in.set_xlim(-1, 1)
        ax_in.set_ylim(0, 1.05)
        ax_in.set_xticks([-1, 0, 1])
        ax_in.set_yticks([0, 0.5, 1])
        ax_in.set_title(r"$|\hat D_N^{RL}(k_y)|$", fontsize=7.2, pad=2)
        ax_in.tick_params(labelsize=6.2)

        # (e) Area-law entanglement entropy S_vN(N_v) vs S_0(N_v) (Fig. 9)
        ax = axes[1, 1]
        sub_e = [r for r in ent_rows if int(r["Nv"]) <= 12]
        nvs = np.array([int(r["Nv"]) for r in sub_e], dtype=float)
        svns = np.array([float(r["S_vN"]) for r in sub_e])
        s0s = np.array([float(r["S_0"]) for r in sub_e])
        spes = np.array([float(r["S_peschel"]) for r in sub_e])
        nv_line = np.linspace(0.0, 12.2, 50)
        ent = fits["entropy"]
        slope_vn = ent["S_vN_slope"]
        ax.plot(nv_line, slope_vn * nv_line + ent["S_vN_intercept"], "-", color=plotting.BLUE, lw=1.35, label=rf"$S_{{\mathrm{{vN}}}} = {slope_vn:.5f}\,N_v$")
        ax.plot(nv_line, ent["S_0_slope"] * nv_line + ent["S_0_intercept"], "--", color=plotting.RUST, lw=1.35, label=r"$S_0 = \ln(2)\,N_v - \ln(2)$")
        ax.plot(nvs, svns, "o", color=plotting.BLUE, ms=5.0, label="Boundary transfer matrix")
        ax.plot(nvs, spes, "x", color=plotting.INK, ms=5.5, mew=1.1, label="Peschel real-space check")
        ax.plot(nvs, s0s, "s", color=plotting.RUST, mfc="white", ms=5.0, mew=1.1)
        ax.set_xlim(0.0, 12.4)
        ax.set_ylim(-1.0, 8.2)
        ax.set_xlabel(r"Cylinder circumference $N_v$")
        ax.set_ylabel(r"Entanglement entropy (nats)")
        ax.set_title(r"(e) Area law $S_{\mathrm{vN}}$ vs. $S_0$ offset ($-\ln 2$)")
        ax.legend(loc="upper left", fontsize=7.2)

        # (f) Flat-band disorder gap Delta(N_v) (Fig. 5) + boundary ln(y)/y hopping inset (Fig. 10)
        ax = axes[1, 2]
        dis_nvs = sorted(set(int(r["Nv"]) for r in dis_rows))
        all_x = [int(r["Nv"]) for r in dis_rows]
        all_y = [float(r["gap"]) for r in dis_rows]
        ax.plot(all_x, all_y, "o", color=plotting.BLUE, mfc="none", ms=3.4, alpha=0.55, label="Disorder samples")
        a_f, b_f, c_f = (fits["disorder"][k] for k in "abc")
        nv_fit = np.linspace(0.0, max(dis_nvs) + 4.0, 100)
        ax.plot(nv_fit, a_f * np.exp(-b_f * nv_fit) + c_f, "--", color=plotting.INK, lw=1.4, label=rf"Fit: $c = {c_f:.3f}$")
        ax.set_xlabel(r"Torus size $N_v$ ($N_v \times N_v$)")
        ax.set_ylabel(r"Disordered flat-band gap $\Delta$")
        ax.set_title(r"(f) $\mathcal{H}_{\mathrm{fb}}$ disorder stability & edge tail")
        ax.set_xlim(0, max(dis_nvs) + 6)
        ax.set_ylim(1.12, 1.38)
        ax.legend(loc="lower left", fontsize=7.4)

        ax_in = inset_axes(
            ax,
            width="100%",
            height="100%",
            bbox_to_anchor=(0.54, 0.51, 0.43, 0.36),
            bbox_transform=ax.transAxes,
            borderpad=0.0,
        )
        yh = np.array([float(r["y"]) for r in hop_rows])
        hh = np.array([float(r["hop_amp"]) for r in hop_rows])
        ax_in.loglog(yh, hh, ".", color=plotting.TEAL, ms=2.5)
        y_ref = np.geomspace(5.0, max(yh), 40)
        ax_in.loglog(
            y_ref, 0.7 * np.log(y_ref) / y_ref, "--", color=plotting.RUST, lw=0.9
        )
        ax_in.set_title(
            r"$|[H_\infty^R]_{1,1+y}| \sim \frac{\ln y}{y}$", fontsize=7.0, pad=2
        )
        ax_in.tick_params(labelsize=6.0)

        fig3_pdf = BENCH_DIR / "fig3_wahl_1405_boundary.pdf"
        plotting.savefig(fig, fig3_pdf)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Typed CLI entrypoint (gaussianx.experiment.run_cli)
# ---------------------------------------------------------------------------


def main(cfg: GfPEPSRunConfig) -> None:
    timings: dict[str, Any] = {"hardware": _hardware_summary(), "suites": {}}
    if cfg.suite in ("all", "kraus"):
        res = _run_kraus_0904(Kraus0904Task(), force=cfg.force)
        timings["suites"]["kraus"] = res
        print(
            f"[kraus] done in {res['wall_time_s']:.2f}s (max Fock err = {res['max_fock_err']:.2e})"
        )
    if cfg.suite in ("all", "wahl1308"):
        res = _run_wahl_1308(Wahl1308Task(), force=cfg.force)
        timings["suites"]["wahl1308"] = res
        print(
            f"[wahl1308] done in {res['wall_time_s']:.2f}s (rel_err(e_S=1, T=0) = {res['rel_err_es1_T0']:.5f})"
        )
    if cfg.suite in ("all", "wahl1405"):
        res = _run_wahl_1405(Wahl1405Task(), force=cfg.force)
        timings["suites"]["wahl1405"] = res
        print(
            f"[wahl1405] done in {res['wall_time_s']:.2f}s "
            f"(S_vN slope = {res['entropy']['S_vN_slope']:.6f}, "
            f"disorder gap c = {res['disorder']['c']:.4f})"
        )
    if cfg.suite in ("all", "guide", "plot"):
        start = time.perf_counter()
        _plot_guide()
        if cfg.suite != "guide":
            _plot_overviews()
        elapsed = time.perf_counter() - start
        label = "guide" if cfg.suite == "guide" else "plot"
        timings["suites"][label] = {"suite": label, "wall_time_s": elapsed}
        print(f"[{label}] done in {elapsed:.2f}s")

    if cfg.suite == "all":
        (BENCH_DIR / "timings.json").write_text(
            json.dumps(timings, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    run_cli(GfPEPSRunConfig, main)
