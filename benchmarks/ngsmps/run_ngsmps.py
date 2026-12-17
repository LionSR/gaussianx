r"""Hubbard–Holstein 2-leg cylinder Non-Gaussian MPS (`VarGaussX[tn]` $\times$ `quimb`) benchmark.

Reproducible, content-addressed benchmark driver built on ``vargaussx.experiment``
(``Config`` / ``Choice`` / ``Resources`` / ``cache_or_run`` / ``records`` / ``run_cli``;
zero ``argparse``) targeting the real-space NGSMPS methodology of Jiang & Shi
(arXiv:2607.08176) on open 2-leg Hubbard–Holstein cylinders:

1. **Exact $2\times 4$ cross-check ($N = 8$, half-filled $(4, 4)$, $D = 4{,}900$):**
   Real-space ``WeylLangFirsov`` + ``BosonGaussian`` NGSMPS (``QuimbMPSBackend``,
   ``snake_order_2d(4, 2)``) benchmarked point-by-point against ``ExactMatterBackend``
   across $\lambda = g^2 / (t\omega_0) \in [0, 2.4]$ at $U/t = 3.0$, $\omega_0/t = 2.0$.

2. **Beyond-ED $2\times 6$ cylinder crossover ($N = 12$, half-filled $(6, 6)$,
   $D = 853{,}776$):**
   AFM $\leftrightarrow$ CDW / bipolaron crossover across $\lambda \in [0, 2.5]$,
   measuring staggered charge/spin structure factors $N(\pi, \pi)$ and $S(\pi, \pi)$,
   double occupancy $n_d$, inhomogeneous edge-vs-bulk polaron dressing $W_{x,ii}$,
   effective hopping renormalization $t_{\mathrm{eff}}/t$, and physical phonon density
   $n_{\mathrm{ph}}$.

3. **Bond-dimension convergence on $2\times 6$ ($N = 12$):**
   Convergence vs $\chi \in \{16, 32, 48, 64, 96, 128\}$ on both the AFM ($\lambda = 0.8$)
   and CDW/bipolaron ($\lambda = 2.0$) sides, plus direct comparison against static
   full Lang–Firsov ($W_x = (g/\omega_0) I$, $\Gamma_b = I$).

Run from the repository root::

    .venv_tn/bin/python benchmarks/ngsmps/run_ngsmps.py
    .venv_tn/bin/python benchmarks/ngsmps/run_ngsmps.py --suite plot
    .venv_tn/bin/python -m vargaussx.experiment list --root benchmarks/ngsmps/runs
"""

from __future__ import annotations

import csv
import math
import time
from pathlib import Path
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

import vargaussx as ng
from vargaussx.experiment import (
    Choice,
    Config,
    Resources,
    cache_or_run,
    records,
    run_cli,
)
from vargaussx.models.ngsed import solve_ngsmps_realspace_ground
from vargaussx.transformations.displacement import WeylLangFirsov
from vargaussx.vqs import EffectiveHubbardHamiltonian, ExactMatterBackend

BENCH_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Typed experiment configurations (vargaussx.experiment)
# ---------------------------------------------------------------------------


class NGSMPSBenchmarkTask(Choice):
    """Tagged union base for NGSMPS cylinder benchmark tasks."""


class ExactCheck2x4(NGSMPSBenchmarkTask):
    """Exact 2x4 (N=8, half-filled) cross-check: QuimbMPSBackend vs ExactMatterBackend."""

    Lx: int = 4
    Ly: int = 2
    U: float = 3.0
    omega: float = 2.0
    lam: float = 1.0
    max_bond: int = 192
    penalty: float = 15.0
    tol: float = 1e-9

    @property
    def slug(self) -> str:
        return f"exact-2x4-lam{self.lam:.2f}-chi{self.max_bond}"


class CylinderCrossover2x6(NGSMPSBenchmarkTask):
    """Beyond-ED 2x6 (N=12, half-filled) open cylinder AFM <-> CDW crossover."""

    Lx: int = 6
    Ly: int = 2
    U: float = 3.0
    omega: float = 2.0
    lam: float = 1.0
    max_bond: int = 64
    penalty: float = 12.0
    tol: float = 1e-6

    @property
    def slug(self) -> str:
        return f"cyl-2x6-lam{self.lam:.2f}-chi{self.max_bond}"


class BondConvergence2x6(NGSMPSBenchmarkTask):
    """Bond-dimension convergence on 2x6 (N=12) cylinder in AFM & CDW regimes."""

    Lx: int = 6
    Ly: int = 2
    U: float = 3.0
    omega: float = 2.0
    lam: float = 0.8
    max_bond: int = 64
    ansatz: Literal["ngsmps", "full_lf"] = "ngsmps"
    penalty: float = 12.0
    tol: float = 1e-6

    @property
    def slug(self) -> str:
        return f"conv-2x6-{self.ansatz}-lam{self.lam:.2f}-chi{self.max_bond}"


class SuiteConfig(Config):
    """Top-level CLI configuration for the NGSMPS cylinder benchmark suite."""

    suite: Literal["all", "exact", "crossover", "convergence", "plot"] = "all"
    root: str = str(BENCH_DIR / "runs")
    force: bool = False
    resources: Resources = Resources()


# ---------------------------------------------------------------------------
# Geometry and physical observable helpers
# ---------------------------------------------------------------------------


def open_ladder_hopping(Lx: int, Ly: int, *, t: float = 1.0) -> tuple[jnp.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Return `(t_bare, coords, nn_bonds)` for an open $L_x \\times L_y$ 2-leg ladder (`site = x * Ly + y`)."""
    N = Lx * Ly
    H = np.zeros((N, N), dtype=np.float64)
    coords = np.zeros((N, 2), dtype=np.int64)
    bonds: list[tuple[int, int]] = []
    for x in range(Lx):
        for y in range(Ly):
            i = x * Ly + y
            coords[i] = (x, y)
            if x + 1 < Lx:
                j = (x + 1) * Ly + y
                H[i, j] = H[j, i] = -t
                bonds.append((i, j))
            if y + 1 < Ly:
                j = x * Ly + (y + 1)
                H[i, j] = H[j, i] = -t
                bonds.append((i, j))
    return jnp.asarray(H, dtype=jnp.float64), coords, bonds


def measure_realspace_observables(
    Lx: int,
    Ly: int,
    coords: np.ndarray,
    bonds: list[tuple[int, int]],
    weyl: WeylLangFirsov,
    Delta_R: jnp.ndarray,
    Gamma_b: jnp.ndarray,
    moments: Any,
    *,
    g: float,
    omega: float,
) -> dict[str, float]:
    """Compute physical staggered charge/spin structure factors, dressing ratios, and phonon density."""
    N = Lx * Ly
    sgn = np.where((coords[:, 0] + coords[:, 1]) % 2 == 0, 1.0, -1.0)
    nn = np.asarray(moments.density_density, dtype=np.float64)
    ss = np.asarray(moments.spin_spin, dtype=np.float64)
    n_vec = np.asarray(moments.density, dtype=np.float64)

    N_pi = float((sgn @ nn @ sgn) / N)
    S_pi = float((sgn @ ss @ sgn) / N)
    n_d = float(moments.double_occ)
    m_z2 = float(np.mean(n_vec) - 2.0 * n_d)

    W_x = np.asarray(weyl.W_x, dtype=np.float64)
    x0 = np.asarray(Delta_R[:N], dtype=np.float64)
    G_xx = np.asarray(Gamma_b[:N, :N], dtype=np.float64)
    G_pp = np.asarray(Gamma_b[N:, N:], dtype=np.float64)

    # Physical phonon number per site: (1/(4N)) [tr(G_xx+G_pp-2I) + ||x0||^2 - 4 x0^T W_x n + 4 tr(W_x^T W_x C)]
    n_ph = float(
        0.25
        * (
            np.trace(G_xx + G_pp) - 2.0 * N
            + float(x0 @ x0)
            - 4.0 * float(x0 @ (W_x @ n_vec))
            + 4.0 * float(np.sum((W_x.T @ W_x) * nn))
        )
        / N
    )

    dress = np.real(np.asarray(weyl.hopping_dressing(Delta_R, Gamma_b)))
    t_eff_ratio = float(np.mean([dress[i, j] for i, j in bonds]))

    w_diag = np.diag(W_x)
    edge_mask = (coords[:, 0] == 0) | (coords[:, 0] == Lx - 1)
    bulk_mask = ~edge_mask
    lam_lf = g / omega if g > 1e-15 else 1.0
    w_loc_ratio = float(np.mean(w_diag) / lam_lf) if g > 1e-15 else 0.0
    w_edge_ratio = float(np.mean(w_diag[edge_mask]) / lam_lf) if g > 1e-15 else 0.0
    w_bulk_ratio = (
        float(np.mean(w_diag[bulk_mask]) / lam_lf)
        if (g > 1e-15 and np.any(bulk_mask))
        else w_loc_ratio
    )
    s_mean = float(np.mean(np.diag(G_pp)))

    return {
        "N_pi": N_pi,
        "S_pi": S_pi,
        "n_d": n_d,
        "m_z2": m_z2,
        "n_ph": n_ph,
        "t_eff_ratio": t_eff_ratio,
        "w_loc_ratio": w_loc_ratio,
        "w_edge_ratio": w_edge_ratio,
        "w_bulk_ratio": w_bulk_ratio,
        "s_mean": s_mean,
    }


# ---------------------------------------------------------------------------
# Cached task runners
# ---------------------------------------------------------------------------


def _run_exact_check_2x4(cfg: ExactCheck2x4) -> dict[str, Any]:
    from vargaussx.tn import QuimbMPSBackend, QuimbMPSConfig, snake_order_2d

    with jax.enable_x64():
        N = cfg.Lx * cfg.Ly
        n_half = N // 2
        g = math.sqrt(cfg.lam * cfg.omega)
        t_bare, coords, bonds = open_ladder_hopping(cfg.Lx, cfg.Ly, t=1.0)
        order = snake_order_2d(cfg.Lx, cfg.Ly)

        t0 = time.perf_counter()
        ed_be = ExactMatterBackend.from_sector(N, n_half, n_half, lanczos_m=48)
        res_ed = solve_ngsmps_realspace_ground(
            t_bare, cfg.U, g, cfg.omega, ed_be, max_iter=45, tol=1e-10, squeezing="diagonal"
        )
        t_ed = time.perf_counter() - t0

        t1 = time.perf_counter()
        mps_be = QuimbMPSBackend(
            N,
            n_half,
            n_half,
            config=QuimbMPSConfig(
                max_bond=cfg.max_bond,
                cutoff=1e-12,
                mpo_cutoff=1e-12,
                max_sweeps=12,
                dmrg_tol=1e-10,
                penalty=cfg.penalty,
                max_number_var=1e-5,
                local_eig_tol=1e-8,
                local_eig_ncv=16,
                site_order=order,
            ),
        )
        res_mps = solve_ngsmps_realspace_ground(
            t_bare, cfg.U, g, cfg.omega, mps_be, max_iter=45, tol=cfg.tol, squeezing="diagonal"
        )
        t_mps = time.perf_counter() - t1

        obs_ed = measure_realspace_observables(
            cfg.Lx, cfg.Ly, coords, bonds, res_ed.weyl, res_ed.bosons.Delta_R, res_ed.bosons.Gamma_b, res_ed.moments, g=g, omega=cfg.omega
        )
        obs_mps = measure_realspace_observables(
            cfg.Lx, cfg.Ly, coords, bonds, res_mps.weyl, res_mps.bosons.Delta_R, res_mps.bosons.Gamma_b, res_mps.moments, g=g, omega=cfg.omega
        )
        var_dn, var_up = mps_be.number_variance(res_mps.matter_state)

        return {
            "E_ed": float(res_ed.energy),
            "E_mps": float(res_mps.energy),
            "E_per_site_ed": float(res_ed.energy) / N,
            "E_per_site_mps": float(res_mps.energy) / N,
            "abs_dE": abs(float(res_mps.energy) - float(res_ed.energy)),
            "abs_dE_per_site": abs(float(res_mps.energy) - float(res_ed.energy)) / N,
            "number_var": float(var_dn + var_up),
            "N_pi_ed": obs_ed["N_pi"],
            "N_pi_mps": obs_mps["N_pi"],
            "S_pi_ed": obs_ed["S_pi"],
            "S_pi_mps": obs_mps["S_pi"],
            "n_d_ed": obs_ed["n_d"],
            "n_d_mps": obs_mps["n_d"],
            "n_ph_ed": obs_ed["n_ph"],
            "n_ph_mps": obs_mps["n_ph"],
            "w_loc_ratio_mps": obs_mps["w_loc_ratio"],
            "t_eff_ratio_mps": obs_mps["t_eff_ratio"],
            "iters_ed": len(res_ed.history),
            "iters_mps": len(res_mps.history),
            "wall_s_ed": t_ed,
            "wall_s_mps": t_mps,
        }


def _run_cylinder_crossover_2x6(cfg: CylinderCrossover2x6) -> dict[str, Any]:
    from vargaussx.tn import QuimbMPSBackend, QuimbMPSConfig, snake_order_2d

    with jax.enable_x64():
        N = cfg.Lx * cfg.Ly
        n_half = N // 2
        g = math.sqrt(cfg.lam * cfg.omega)
        t_bare, coords, bonds = open_ladder_hopping(cfg.Lx, cfg.Ly, t=1.0)
        order = snake_order_2d(cfg.Lx, cfg.Ly)

        t0 = time.perf_counter()
        mps_be = QuimbMPSBackend(
            N,
            n_half,
            n_half,
            config=QuimbMPSConfig(
                max_bond=cfg.max_bond,
                cutoff=1e-10,
                mpo_cutoff=1e-9,
                max_sweeps=8,
                dmrg_tol=cfg.tol,
                penalty=cfg.penalty,
                max_number_var=1e-4,
                local_eig_tol=1e-6,
                local_eig_ncv=12,
                site_order=order,
            ),
        )
        # Multi-start across the retarded crossover window [1.4, 2.3]
        use_multi = 1.4 <= cfg.lam <= 2.3
        init_frac = None if use_multi else (0.15 if cfg.lam < 1.4 else 0.92)
        init_W = None if init_frac is None else (init_frac * (g / cfg.omega)) * jnp.eye(N, dtype=jnp.float64)
        res = solve_ngsmps_realspace_ground(
            t_bare,
            cfg.U,
            g,
            cfg.omega,
            mps_be,
            max_iter=14,
            tol=cfg.tol,
            squeezing="diagonal",
            init_W_x=init_W,
            multi_start=use_multi,
        )
        wall = time.perf_counter() - t0
        obs = measure_realspace_observables(
            cfg.Lx, cfg.Ly, coords, bonds, res.weyl, res.bosons.Delta_R, res.bosons.Gamma_b, res.moments, g=g, omega=cfg.omega
        )
        var_dn, var_up = mps_be.number_variance(res.matter_state)

        return {
            "E": float(res.energy),
            "E_per_site": float(res.energy) / N,
            "number_var": float(var_dn + var_up),
            "iters": len(res.history),
            "wall_s": wall,
            **obs,
        }


def _run_bond_convergence_2x6(cfg: BondConvergence2x6) -> dict[str, Any]:
    from vargaussx.tn import QuimbMPSBackend, QuimbMPSConfig, snake_order_2d

    with jax.enable_x64():
        N = cfg.Lx * cfg.Ly
        n_half = N // 2
        g = math.sqrt(cfg.lam * cfg.omega)
        t_bare, coords, bonds = open_ladder_hopping(cfg.Lx, cfg.Ly, t=1.0)
        order = snake_order_2d(cfg.Lx, cfg.Ly)

        t0 = time.perf_counter()
        mps_be = QuimbMPSBackend(
            N,
            n_half,
            n_half,
            config=QuimbMPSConfig(
                max_bond=cfg.max_bond,
                cutoff=1e-10,
                mpo_cutoff=1e-9,
                max_sweeps=8,
                dmrg_tol=cfg.tol,
                penalty=cfg.penalty,
                max_number_var=1e-4,
                local_eig_tol=1e-6,
                local_eig_ncv=12,
                site_order=order,
            ),
        )

        if cfg.ansatz == "full_lf":
            # Static full Lang–Firsov frame: W_x = (g / omega) * I, vacuum phonons
            W_lf = (g / cfg.omega) * jnp.eye(N, dtype=jnp.float64)
            weyl = WeylLangFirsov(W_lf, jnp.zeros((N, N), dtype=jnp.float64))
            Delta_R = jnp.zeros((2 * N,), dtype=jnp.float64)
            Gamma_b = jnp.eye(2 * N, dtype=jnp.float64)
            K = cfg.omega * jnp.eye(N, dtype=jnp.float64)
            B_x = g * jnp.eye(N, dtype=jnp.float64)
            H_eff = EffectiveHubbardHamiltonian.from_weyl(
                weyl, Delta_R, Gamma_b, t_bare, K, K, B_x, U=cfg.U, subtract_zpe=True
            )
            H_eff = EffectiveHubbardHamiltonian(
                t_mat=H_eff.t_mat,
                U=H_eff.U,
                h_n=H_eff.h_n,
                V_nn=H_eff.V_nn,
                const_shift=H_eff.const_shift,
                peierls_omega=None,
            )
            m_st, mom = mps_be.solve_ground(H_eff, tol=cfg.tol)
            energy = float(mom.energy)
            iters = 1
            obs = measure_realspace_observables(
                cfg.Lx, cfg.Ly, coords, bonds, weyl, Delta_R, Gamma_b, mom, g=g, omega=cfg.omega
            )
        else:
            init_frac = 0.15 if cfg.lam < 1.5 else 0.92
            init_W = (init_frac * (g / cfg.omega)) * jnp.eye(N, dtype=jnp.float64)
            res = solve_ngsmps_realspace_ground(
                t_bare,
                cfg.U,
                g,
                cfg.omega,
                mps_be,
                max_iter=14,
                tol=cfg.tol,
                squeezing="diagonal",
                init_W_x=init_W,
                multi_start=False,
            )
            m_st = res.matter_state
            energy = float(res.energy)
            iters = len(res.history)
            obs = measure_realspace_observables(
                cfg.Lx, cfg.Ly, coords, bonds, res.weyl, res.bosons.Delta_R, res.bosons.Gamma_b, res.moments, g=g, omega=cfg.omega
            )

        wall = time.perf_counter() - t0
        var_dn, var_up = mps_be.number_variance(m_st)
        return {
            "E": energy,
            "E_per_site": energy / N,
            "number_var": float(var_dn + var_up),
            "iters": iters,
            "wall_s": wall,
            **obs,
        }


# ---------------------------------------------------------------------------
# CSV aggregation & publication figure generation
# ---------------------------------------------------------------------------


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def export_csvs(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Aggregate cached Run records via `vargaussx.experiment.records` into clean CSV tables."""
    all_recs = list(records(root=root))
    exact_rows: list[dict[str, Any]] = []
    cross_rows: list[dict[str, Any]] = []
    conv_rows: list[dict[str, Any]] = []

    for rec in all_recs:
        t = rec.get("type")
        if t == "ExactCheck2x4":
            exact_rows.append(
                {
                    "lam": rec["lam"],
                    "U": rec["U"],
                    "omega": rec["omega"],
                    "max_bond": rec["max_bond"],
                    "E_per_site_ed": rec["E_per_site_ed"],
                    "E_per_site_mps": rec["E_per_site_mps"],
                    "abs_dE": rec["abs_dE"],
                    "abs_dE_per_site": rec["abs_dE_per_site"],
                    "number_var": rec["number_var"],
                    "N_pi_ed": rec["N_pi_ed"],
                    "N_pi_mps": rec["N_pi_mps"],
                    "S_pi_ed": rec["S_pi_ed"],
                    "S_pi_mps": rec["S_pi_mps"],
                    "n_d_ed": rec["n_d_ed"],
                    "n_d_mps": rec["n_d_mps"],
                    "n_ph_mps": rec["n_ph_mps"],
                    "w_loc_ratio_mps": rec["w_loc_ratio_mps"],
                    "t_eff_ratio_mps": rec["t_eff_ratio_mps"],
                    "wall_s_ed": rec["wall_s_ed"],
                    "wall_s_mps": rec["wall_s_mps"],
                }
            )
        elif t == "CylinderCrossover2x6":
            cross_rows.append(
                {
                    "lam": rec["lam"],
                    "U": rec["U"],
                    "omega": rec["omega"],
                    "max_bond": rec["max_bond"],
                    "E_per_site": rec["E_per_site"],
                    "N_pi": rec["N_pi"],
                    "S_pi": rec["S_pi"],
                    "n_d": rec["n_d"],
                    "m_z2": rec["m_z2"],
                    "n_ph": rec["n_ph"],
                    "t_eff_ratio": rec["t_eff_ratio"],
                    "w_loc_ratio": rec["w_loc_ratio"],
                    "w_edge_ratio": rec["w_edge_ratio"],
                    "w_bulk_ratio": rec["w_bulk_ratio"],
                    "s_mean": rec["s_mean"],
                    "number_var": rec["number_var"],
                    "iters": rec["iters"],
                    "wall_s": rec["wall_s"],
                }
            )
        elif t == "BondConvergence2x6":
            conv_rows.append(
                {
                    "ansatz": rec["ansatz"],
                    "lam": rec["lam"],
                    "max_bond": rec["max_bond"],
                    "E_per_site": rec["E_per_site"],
                    "N_pi": rec["N_pi"],
                    "S_pi": rec["S_pi"],
                    "n_d": rec["n_d"],
                    "n_ph": rec["n_ph"],
                    "w_loc_ratio": rec["w_loc_ratio"],
                    "number_var": rec["number_var"],
                    "wall_s": rec["wall_s"],
                }
            )

    exact_rows.sort(key=lambda r: float(r["lam"]))
    cross_rows.sort(key=lambda r: float(r["lam"]))
    conv_rows.sort(key=lambda r: (str(r["ansatz"]), float(r["lam"]), int(r["max_bond"])))

    _write_csv(BENCH_DIR / "exact_check_2x4.csv", exact_rows)
    _write_csv(BENCH_DIR / "cylinder_2x6_crossover.csv", cross_rows)
    _write_csv(BENCH_DIR / "bond_convergence_2x6.csv", conv_rows)
    return exact_rows, cross_rows, conv_rows


def plot_figure(
    exact_rows: list[dict[str, Any]],
    cross_rows: list[dict[str, Any]],
    conv_rows: list[dict[str, Any]],
) -> Path:
    """Render publication 2x2 figure `fig1_ngsmps_cylinder.pdf` using `vargaussx.plotting.style()`."""
    import matplotlib.pyplot as plt
    from vargaussx.plotting import BLUE, GOLD, GRAY, INK, PLUM, RUST, TEAL, savepdf, style

    out_pdf = BENCH_DIR / "fig1_ngsmps_cylinder.pdf"
    with style():
        fig, axes = plt.subplots(2, 2, figsize=(7.8, 5.9))

        # --- Panel (a): 2x4 exact cross-check vs ExactMatterBackend ---
        ax = axes[0, 0]
        if exact_rows:
            lams = np.array([r["lam"] for r in exact_rows])
            e_ed = np.array([r["E_per_site_ed"] for r in exact_rows])
            e_mps = np.array([r["E_per_site_mps"] for r in exact_rows])
            de = np.maximum(np.array([r["abs_dE_per_site"] for r in exact_rows]), 1e-13)

            ax.plot(lams, e_ed, "-", color=INK, lw=1.3, label=r"Exact NGSED ($D = 4{,}900$)")
            ax.plot(
                lams,
                e_mps,
                "o",
                color=BLUE,
                ms=4.8,
                mfc="white",
                mew=1.2,
                label=r"NGSMPS ($\chi = 192$)",
            )
            ax.set_xlabel(r"$\lambda = g^2 / (t \omega_0)$")
            ax.set_ylabel(r"$E / N$ ($t$)")
            ax.set_title(r"(a) $2\times 4$ exact cross-check ($U=3t,\ \omega_0=2t$)")
            ax.legend(loc="lower left")

            ax_in = ax.inset_axes([0.57, 0.56, 0.40, 0.39])
            ax_in.set_facecolor("white")
            ax_in.semilogy(lams, de, "s-", color=RUST, ms=3.0, lw=1.0)
            ax_in.set_ylabel(r"$|\Delta E|/N$", fontsize=7, labelpad=1.5)
            ax_in.set_xlabel(r"$\lambda$", fontsize=7, labelpad=1.0)
            ax_in.tick_params(labelsize=6.5)
            ax_in.set_ylim(1e-13, 1e-6)
            ax_in.set_yticks([1e-12, 1e-9, 1e-6])

        # --- Panel (b): Beyond-ED 2x6 AFM <-> CDW crossover ---
        ax = axes[0, 1]
        if cross_rows:
            lams = np.array([r["lam"] for r in cross_rows])
            N_pi = np.array([r["N_pi"] for r in cross_rows])
            S_pi = np.array([r["S_pi"] for r in cross_rows])
            n_d = np.array([r["n_d"] for r in cross_rows])

            l0 = ax.axvline(1.5, color=GRAY, ls="--", lw=0.9, label=r"$\lambda = U/(2t) = 1.5$")
            (l1,) = ax.plot(lams, N_pi, "o-", color=RUST, ms=4.0, label=r"$N(\pi,\pi)$ (CDW)")
            (l2,) = ax.plot(lams, S_pi, "s-", color=BLUE, ms=3.8, label=r"$S(\pi,\pi)$ (AFM)")
            ax.set_xlabel(r"$\lambda = g^2 / (t \omega_0)$")
            ax.set_ylabel(r"Staggered structure factor")
            ax.set_title(r"(b) $2\times 6$ cylinder crossover ($N=12,\ D=8.5\times 10^5$)")

            ax2 = ax.twinx()
            ax2.spines["top"].set_visible(False)
            ax2.spines["right"].set_visible(True)
            ax2.spines["right"].set_color(TEAL)
            (l3,) = ax2.plot(lams, n_d, "^:", color=TEAL, ms=3.6, lw=1.1, label=r"$n_d$ (right axis)")
            ax2.set_ylabel(r"Double occupancy $n_d$", color=TEAL)
            ax2.tick_params(axis="y", colors=TEAL, labelsize=8)
            ax2.set_ylim(0.0, 0.55)
            ax.legend(handles=[l0, l1, l2, l3], loc="upper left", fontsize=7.4)

        # --- Panel (c): Inhomogeneous phonon dressing & hopping renormalization on 2x6 ---
        ax = axes[1, 0]
        if cross_rows:
            lams = np.array([r["lam"] for r in cross_rows])
            nz = lams > 0.0
            w_bulk = np.array([r["w_bulk_ratio"] for r in cross_rows])[nz]
            w_edge = np.array([r["w_edge_ratio"] for r in cross_rows])[nz]
            t_eff = np.array([r["t_eff_ratio"] for r in cross_rows])
            n_ph = np.array([r["n_ph"] for r in cross_rows])

            ax.axvline(1.5, color=GRAY, ls="--", lw=0.9)
            (c1,) = ax.plot(
                lams[nz], w_bulk, "o-", color=BLUE, ms=3.8,
                label=r"$\langle W_{ii}\rangle_{\mathrm{bulk}} / (g/\omega_0)$",
            )
            (c2,) = ax.plot(
                lams[nz], w_edge, "d--", color=PLUM, ms=3.6,
                label=r"$\langle W_{ii}\rangle_{\mathrm{edge}} / (g/\omega_0)$",
            )
            (c3,) = ax.plot(
                lams, t_eff, "s-", color=RUST, ms=3.6,
                label=r"$\langle t_{\mathrm{eff}}\rangle / t$",
            )
            ax.set_xlabel(r"$\lambda = g^2 / (t \omega_0)$")
            ax.set_ylabel(r"Dressing / renormalization ratio")
            ax.set_ylim(-0.04, 1.24)
            ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            ax.set_title(r"(c) Real-space polaron cloud & bandwidth ($2\times 6$)")

            ax2 = ax.twinx()
            ax2.spines["top"].set_visible(False)
            ax2.spines["right"].set_visible(True)
            ax2.spines["right"].set_color(GOLD)
            (c4,) = ax2.plot(
                lams, n_ph, "v:", color=GOLD, ms=3.6, lw=1.1, label=r"$n_{\mathrm{ph}}$ (right axis)"
            )
            ax2.set_ylabel(r"Phonon density $n_{\mathrm{ph}}$", color=GOLD)
            ax2.tick_params(axis="y", colors=GOLD, labelsize=8)
            ax2.set_ylim(-0.1, 3.0)
            ax.legend(handles=[c1, c2, c3, c4], loc="upper left", ncol=2, fontsize=6.9, columnspacing=0.9)

        # --- Panel (d): Bond-dimension convergence on 2x6 (AFM vs CDW & vs static full LF) ---
        ax = axes[1, 1]
        if conv_rows:
            for lam_val, color, marker, label in (
                (0.8, BLUE, "o", r"NGSMPS AFM ($\lambda = 0.8$)"),
                (2.4, RUST, "s", r"NGSMPS CDW ($\lambda = 2.4$)"),
            ):
                sub = [
                    r for r in conv_rows if r["ansatz"] == "ngsmps" and abs(float(r["lam"]) - lam_val) < 1e-9
                ]
                sub.sort(key=lambda r: int(r["max_bond"]))
                if len(sub) >= 2:
                    chis = np.array([int(r["max_bond"]) for r in sub])
                    es = np.array([float(r["E_per_site"]) for r in sub])
                    e_ref = es[-1]
                    errs = np.maximum(es[:-1] - e_ref, 1e-10)
                    ax.semilogy(chis[:-1], errs, f"{marker}-", color=color, ms=4.2, label=label)

                # Plot static full Lang–Firsov energy penalty at largest chi as horizontal reference
                sub_lf = [
                    r for r in conv_rows if r["ansatz"] == "full_lf" and abs(float(r["lam"]) - lam_val) < 1e-9
                ]
                if sub_lf and sub:
                    e_lf = float(sub_lf[-1]["E_per_site"])
                    gap = max(e_lf - float(sub[-1]["E_per_site"]), 1e-10)
                    ax.axhline(
                        gap,
                        color=color,
                        ls=":",
                        lw=1.1,
                        label=rf"Static LF gap ($\lambda = {lam_val:.1f}$)",
                    )

            ax.set_xlabel(r"MPS bond dimension $\chi$")
            ax.set_ylabel(r"$(E(\chi) - E(\chi_{\max})) / N$ ($t$)")
            ax.set_ylim(4e-7, 0.8)
            ax.set_title(r"(d) $2\times 6$ bond-dimension convergence ($\chi_{\max}=96$)")
            ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.43), fontsize=7.2)

        savepdf(fig, out_pdf)
        plt.close(fig)
    return out_pdf


# ---------------------------------------------------------------------------
# Suite runner (CLI entrypoint via vargaussx.experiment.run_cli — ZERO argparse!)
# ---------------------------------------------------------------------------


def run_suite(cfg: SuiteConfig) -> None:
    """Execute requested NGSMPS cylinder benchmark tasks and generate CSVs & figure."""
    root = Path(cfg.root)
    root.mkdir(parents=True, exist_ok=True)

    if cfg.suite in ("all", "exact"):
        for lam in (0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4):
            task = ExactCheck2x4(lam=lam)
            run = cache_or_run(
                task, lambda _r, t=task: _run_exact_check_2x4(t), root=root, force=cfg.force
            )
            m = run.metrics
            print(
                f"[exact 2x4] lam={lam:4.2f}  E/N={m['E_per_site_mps']:+.8f}  "
                f"|dE|/N={m['abs_dE_per_site']:.2e}  var={m['number_var']:.2e}  "
                f"t_mps={m['wall_s_mps']:.1f}s",
                flush=True,
            )

    if cfg.suite in ("all", "crossover"):
        for lam in (0.0, 0.4, 0.8, 1.2, 1.6, 1.9, 2.1, 2.4, 2.8):
            task = CylinderCrossover2x6(lam=lam)
            run = cache_or_run(
                task,
                lambda _r, t=task: _run_cylinder_crossover_2x6(t),
                root=root,
                force=cfg.force,
            )
            m = run.metrics
            print(
                f"[cyl 2x6]   lam={lam:4.2f}  E/N={m['E_per_site']:+.6f}  "
                f"N_pi={m['N_pi']:.3f}  S_pi={m['S_pi']:.3f}  n_d={m['n_d']:.3f}  "
                f"w_bulk={m['w_bulk_ratio']:.3f}  t_eff={m['t_eff_ratio']:.3f}  "
                f"t={m['wall_s']:.1f}s",
                flush=True,
            )

    if cfg.suite in ("all", "convergence"):
        for lam in (0.8, 2.4):
            for chi in (16, 24, 32, 48, 64, 96):
                task = BondConvergence2x6(lam=lam, max_bond=chi, ansatz="ngsmps")
                run = cache_or_run(
                    task,
                    lambda _r, t=task: _run_bond_convergence_2x6(t),
                    root=root,
                    force=cfg.force,
                )
                m = run.metrics
                print(
                    f"[conv 2x6]  ngsmps  lam={lam:4.2f}  chi={chi:3d}  "
                    f"E/N={m['E_per_site']:+.7f}  var={m['number_var']:.2e}  t={m['wall_s']:.1f}s",
                    flush=True,
                )
            lf_task = BondConvergence2x6(lam=lam, max_bond=96, ansatz="full_lf")
            lf_run = cache_or_run(
                lf_task,
                lambda _r, t=lf_task: _run_bond_convergence_2x6(t),
                root=root,
                force=cfg.force,
            )
            ml = lf_run.metrics
            print(
                f"[conv 2x6]  full_lf lam={lam:4.2f}  chi= 96  "
                f"E/N={ml['E_per_site']:+.7f}  var={ml['number_var']:.2e}  t={ml['wall_s']:.1f}s",
                flush=True,
            )

    exact_rows, cross_rows, conv_rows = export_csvs(root)
    out_pdf = plot_figure(exact_rows, cross_rows, conv_rows)
    print(f"Wrote CSVs and figure: {out_pdf}", flush=True)


if __name__ == "__main__":
    run_cli(SuiteConfig, run_suite)
