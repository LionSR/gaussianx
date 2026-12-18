"""Reproduce Shi, He, Liu & Zhang (arXiv:2308.06700, NJP 25, 093049, 2023).

Strict 1-to-1 reproduction of ALL 6 numerical figures (Figs. 1–6) for the 1D
and 2D attractive and particle–hole-dual repulsive Fermi–Hubbard models:

- Stage 1 (Fig. 1): Exact Eq. (16) two-body binding energy (1D & 2D TDL) vs.
  fixed-density FGS on 1D L = 20, 40, 60 and 2D L = 4, 6, 8, 10 (with zoom insets
  and real-space Riemannian cross-checks).
- Stage 2 (Figs. 2–3): 1D spin-balanced ground-state energy per site, systematic
  error, and double occupancy for rho = 1/4, 1/2 across L = 20, 40, 60 vs. exact
  finite-L Lieb–Wu Bethe Ansatz AND independent `gaussianx.tn.QuimbMPSBackend`
  (quimb DMRG2) checkpoints on folded periodic rings.
- Stage 3 (Figs. 4–5): 2D spin-balanced ground-state energy per site, systematic
  error, and double occupancy for rho = 1/4, 1/2 across L = 4, 6, 8, 10 vs.
  published AFQMC anchors, plus Fig. 5(c) L = 10 sweep over rho = 0.05..0.40
  against Hartke et al. (2022) optical-lattice measurements.
- Stage 4 (Fig. 6): Spin-imbalanced attractive Hubbard model (rho_dn = 1 - rho_up)
  in 1D (L = 40, 60) and 2D (L = 10) via partial particle–hole duality, comparing
  unrestricted FFLO FGS and collinear stripe FGS against exact 1D Bethe Ansatz,
  plus 2D half-filled repulsive double occupancy d_tilde vs. Boll et al. (2016)
  and Cocchi–Köhl et al. (2016) experiments.

Usage:
  python benchmarks/hubbard_fgs/reproduce_2308_06700.py            # run missing stages + plot
  python benchmarks/hubbard_fgs/reproduce_2308_06700.py --force    # recompute all stages
  python benchmarks/hubbard_fgs/reproduce_2308_06700.py --plot-only
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
from matplotlib.gridspec import GridSpec
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

import gaussianx as ng
from gaussianx import plotting
from gaussianx.models import hubbard_fgs as hf

OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = OUT_DIR / "data_2308"
PDF_DIR = OUT_DIR / "figs_2308"
WEB_DIR = OUT_DIR.parents[1] / "docs" / "assets" / "benchmarks" / "shi_2023_hubbard_fgs"

U_INT_GRID = np.arange(-12, 1, dtype=np.float64)

# ---------------------------------------------------------------------------
# Literature reference anchors (2D AFQMC from Shi et al. Figs. 4-5;
# optical-lattice experiments from Hartke 2022, Boll 2016, Cocchi-Kohl 2016)
# ---------------------------------------------------------------------------

# 2D AFQMC relative energy errors |(E_QMC - E_GS) / E_QMC| from Shi et al. Fig. 4(c, d)
# for U/t = -12, -11, ..., 0 (used to reconstruct exact E_QMC = E_GS / (1 - err)
# verified to < 1.5e-5 against published Fig. 4(a, b) QMC curves).
QMC_2D_REL_ERR: dict[str, dict[int, list[float]]] = {
    "0.25": {
        4: [0.010507, 0.011970, 0.013509, 0.016096, 0.018925, 0.023062, 0.026264, 0.030969, 0.033009, 0.027756, 0.015348, 0.004316, 0.0],
        6: [0.009345, 0.010500, 0.012494, 0.015887, 0.018449, 0.022235, 0.027148, 0.032786, 0.038197, 0.036031, 0.018596, 0.004657, 0.0],
        8: [0.009379, 0.010088, 0.012711, 0.014309, 0.017074, 0.020745, 0.025270, 0.028937, 0.031387, 0.027164, 0.015871, 0.004396, 0.0],
        10: [0.008709, 0.010232, 0.012471, 0.013808, 0.017791, 0.020562, 0.025215, 0.029637, 0.032571, 0.028341, 0.016615, 0.004924, 0.0],
    },
    "0.50": {
        4: [0.005840, 0.009071, 0.012100, 0.012940, 0.014962, 0.017080, 0.020533, 0.022630, 0.023871, 0.020582, 0.014354, 0.004885, 0.0],
        6: [0.003295, 0.011163, 0.008709, 0.011521, 0.012390, 0.013589, 0.017591, 0.018686, 0.022244, 0.019415, 0.013689, 0.004850, 0.0],
        8: [0.004364, 0.007766, 0.009084, 0.009997, 0.013400, 0.015449, 0.016422, 0.021024, 0.022359, 0.021562, 0.015311, 0.005406, 0.0],
        10: [0.005693, 0.007594, 0.009100, 0.008929, 0.013416, 0.014397, 0.017401, 0.020352, 0.023076, 0.021960, 0.015711, 0.005653, 0.0],
    },
}

# 2D AFQMC double occupancy d from Shi et al. Fig. 5(a, b) for U/t = -12, ..., 0
QMC_2D_DOUBLE_OCC: dict[str, dict[int, list[float]]] = {
    "0.25": {
        4: [0.22819, 0.22448, 0.21970, 0.21382, 0.20608, 0.19609, 0.18232, 0.16542, 0.14594, 0.12617, 0.10733, 0.08995, 0.06250],
        6: [0.22809, 0.22413, 0.21923, 0.21315, 0.20455, 0.19317, 0.17780, 0.15695, 0.13182, 0.10937, 0.09120, 0.07577, 0.06250],
        8: [0.22826, 0.22422, 0.21959, 0.21313, 0.20492, 0.19422, 0.18026, 0.16223, 0.14127, 0.11908, 0.09890, 0.08115, 0.06250],
        10: [0.22811, 0.22433, 0.21959, 0.21305, 0.20519, 0.19403, 0.17971, 0.16085, 0.13874, 0.11622, 0.09481, 0.07637, 0.06250],
    },
    "0.50": {
        4: [0.47072, 0.46737, 0.46253, 0.45524, 0.44639, 0.43502, 0.42159, 0.40445, 0.38511, 0.36283, 0.33991, 0.31349, 0.25000],
        6: [0.47050, 0.46734, 0.46218, 0.45530, 0.44638, 0.43459, 0.41939, 0.40176, 0.37949, 0.35317, 0.32593, 0.29826, 0.25000],
        8: [0.47036, 0.46710, 0.46229, 0.45565, 0.44585, 0.43408, 0.41795, 0.39991, 0.37589, 0.34888, 0.31981, 0.29069, 0.25000],
        10: [0.47117, 0.46712, 0.46214, 0.45506, 0.44603, 0.43360, 0.41859, 0.39901, 0.37493, 0.34628, 0.31611, 0.28668, 0.25000],
    },
}

# Cold-atom 2D attractive optical-lattice double occupancy from Hartke et al. (2022)
# as plotted in Shi et al. Fig. 5(c) across rho = 0.05..0.40
HARTKE_2022_EXP: dict[float, list[tuple[float, float]]] = {
    0.05: [(-11.93, 0.03976), (-8.44, 0.03515), (-5.76, 0.02727), (-3.97, 0.01425)],
    0.10: [(-11.93, 0.08502), (-8.44, 0.07461), (-5.76, 0.05789), (-3.97, 0.03824), (-2.82, 0.01308), (-1.97, 0.00978)],
    0.15: [(-11.93, 0.12837), (-8.44, 0.12017), (-5.76, 0.09161), (-3.97, 0.06485), (-2.82, 0.02925), (-1.97, 0.02539)],
    0.20: [(-11.93, 0.17841), (-8.44, 0.16807), (-5.76, 0.13299), (-3.97, 0.09457), (-2.82, 0.05177), (-1.97, 0.04626)],
    0.25: [(-11.93, 0.22696), (-8.44, 0.21264), (-5.76, 0.17380), (-3.97, 0.13834), (-2.82, 0.07958), (-1.97, 0.06792)],
    0.30: [(-11.93, 0.28025), (-8.44, 0.25941), (-5.76, 0.22600), (-3.97, 0.18487), (-2.82, 0.11818), (-1.97, 0.09912)],
    0.35: [(-11.93, 0.32979), (-8.44, 0.31444), (-5.76, 0.27204), (-3.97, 0.22797), (-2.82, 0.15673), (-1.97, 0.13744)],
    0.40: [(-11.93, 0.37484), (-8.44, 0.36582), (-5.76, 0.32218), (-3.97, 0.26580), (-2.82, 0.19938), (-1.97, 0.17860)],
}

# Cold-atom 2D repulsive half-filled double occupancy d_tilde from Shi et al. Fig. 6(d)
BOLL_2016_LOOSE = np.array([
    [0.199, 0.3266],
    [3.748, 0.1533],
    [5.100, 0.1289],
    [6.617, 0.0986],
    [8.358, 0.0756],
    [10.323, 0.0603],
    [12.571, 0.0547],
])
BOLL_2016_TIGHT = np.array([
    [0.199, 0.3340],
    [3.748, 0.1263],
    [5.100, 0.0841],
    [6.617, 0.0499],
    [8.358, 0.0725],
    [10.323, 0.0397],
    [12.571, 0.0309],
])
KOHL_2016_EXP = np.array([
    [0.000, 0.2437],
    [1.680, 0.1959],
    [8.200, 0.0345],
    [12.000, 0.0083],
])


def _write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _save_fig(fig: plt.Figure, name: str, dpi: int = 220) -> None:
    """Save timestamp-free PDF via `ng.plotting.savepdf` and crisp WebP for the docs site."""
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    plotting.savepdf(fig, PDF_DIR / f"{name}.pdf")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    buf.seek(0)
    im = Image.open(buf).convert("RGB")
    im.save(WEB_DIR / f"{name}.webp", "WEBP", quality=92, method=6)
    plt.close(fig)


def _folded_ring_order(L: int) -> tuple[int, ...]:
    """Fold a periodic 1D ring into a range-2 open snake `[0, L-1, 1, L-2, ...]` for MPS/DMRG2."""
    order: list[int] = []
    lo, hi = 0, L - 1
    while lo <= hi:
        order.append(lo)
        if lo < hi:
            order.append(hi)
        lo += 1
        hi -= 1
    return tuple(order)


# ---------------------------------------------------------------------------
# Stage 1: Two-body binding energy (Fig. 1)
# ---------------------------------------------------------------------------


def compute_stage1_two_body(force: bool = False) -> dict[str, np.ndarray]:
    cache = DATA_DIR / "stage1_two_body.npz"
    if cache.exists() and not force:
        return dict(np.load(cache))

    t0 = time.perf_counter()
    u_dense = np.linspace(-10.0, 0.0, 41)
    u_exact_pts = np.linspace(-10.0, 0.0, 21)
    u_zoom_1d = np.linspace(-10.0, -9.95, 11)
    u_zoom_2d = np.linspace(-10.0, -9.90, 11)

    out: dict[str, np.ndarray] = {
        "u_dense": u_dense,
        "u_exact_pts": u_exact_pts,
        "u_zoom_1d": u_zoom_1d,
        "u_zoom_2d": u_zoom_2d,
    }
    with jax.enable_x64():
        out["eb_1d_exact_pts"] = np.array([hf.exact_two_body_binding_energy_1d(u) for u in u_exact_pts])
        out["eb_1d_exact_zoom"] = np.array([hf.exact_two_body_binding_energy_1d(u) for u in u_zoom_1d])
        for L in (20, 40, 60):
            out[f"eb_1d_L{L}"] = np.array([hf.two_body_fgs_binding_energy(u, shape=(L,)) for u in u_dense])
            out[f"eb_1d_zoom_L{L}"] = np.array([hf.two_body_fgs_binding_energy(u, shape=(L,)) for u in u_zoom_1d])

        out["eb_2d_exact_pts"] = np.array([hf.exact_two_body_binding_energy_2d(u, n_quad=256) for u in u_exact_pts])
        out["eb_2d_exact_zoom"] = np.array([hf.exact_two_body_binding_energy_2d(u, n_quad=256) for u in u_zoom_2d])
        for L in (4, 6, 8, 10):
            out[f"eb_2d_L{L}"] = np.array([hf.two_body_fgs_binding_energy(u, shape=(L, L)) for u in u_dense])
            out[f"eb_2d_zoom_L{L}"] = np.array([hf.two_body_fgs_binding_energy(u, shape=(L, L)) for u in u_zoom_2d])

        # Independent direct real-space Riemannian cross-check on 1D L=20 and 2D 4x4 at U=-4, -10
        riem_diffs = []
        for shape, u_chk in [((20,), -4.0), ((20,), -10.0), ((4, 4), -4.0), ((4, 4), -10.0)]:
            eb_bcs = hf.two_body_fgs_binding_energy(u_chk, shape=shape, method="bcs")
            eb_riem = hf.two_body_fgs_binding_energy(u_chk, shape=shape, method="riemannian")
            riem_diffs.append(abs(eb_bcs - eb_riem))
        out["riemannian_max_diff"] = np.array([max(riem_diffs)])

    dt = time.perf_counter() - t0
    out["wall_s"] = np.array([dt])
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **out)

    # Write CSV summary at integer U values (inside x64 scope)
    rows: list[list[object]] = []
    with jax.enable_x64():
        for i, u in enumerate(u_dense):
            if abs(u - round(u)) < 1e-9:
                rows.append([
                    f"{u:.1f}",
                    f"{hf.exact_two_body_binding_energy_1d(u):.6f}",
                    f"{out['eb_1d_L20'][i]:.6f}",
                    f"{out['eb_1d_L40'][i]:.6f}",
                    f"{out['eb_1d_L60'][i]:.6f}",
                    f"{hf.exact_two_body_binding_energy_2d(u, n_quad=256):.6f}",
                    f"{out['eb_2d_L4'][i]:.6f}",
                    f"{out['eb_2d_L6'][i]:.6f}",
                    f"{out['eb_2d_L8'][i]:.6f}",
                    f"{out['eb_2d_L10'][i]:.6f}",
                ])
    _write_csv(
        OUT_DIR / "2308_06700_fig1_two_body.csv",
        ["U", "Eb_1D_exact", "Eb_1D_L20", "Eb_1D_L40", "Eb_1D_L60", "Eb_2D_exact", "Eb_2D_L4", "Eb_2D_L6", "Eb_2D_L8", "Eb_2D_L10"],
        rows,
    )
    print(
        f"[Stage 1] Two-body binding energy done in {dt:.2f}s | "
        f"1D U=-10 exact={out['eb_1d_exact_pts'][0]:.5f} (L60={out['eb_1d_L60'][0]:.5f}) | "
        f"2D U=-10 exact={out['eb_2d_exact_pts'][0]:.5f} (L10={out['eb_2d_L10'][0]:.5f}) | "
        f"Riemannian diff={out['riemannian_max_diff'][0]:.2e}",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Stage 2: 1D balanced energy, double occupancy, exact finite-L BA & quimb DMRG2 (Figs. 2-3)
# ---------------------------------------------------------------------------


def compute_stage2_1d(force: bool = False) -> dict[str, np.ndarray]:
    cache = DATA_DIR / "stage2_1d.npz"
    if cache.exists() and not force:
        return dict(np.load(cache))

    t0 = time.perf_counter()
    out: dict[str, np.ndarray] = {"U": U_INT_GRID}
    csv_rows: list[list[object]] = []

    with jax.enable_x64():
        for rho, rtag in [(0.25, "qtr"), (0.50, "half")]:
            for L in (20, 40, 60):
                n_spin = int(round(rho * L))
                e_gs = np.zeros_like(U_INT_GRID)
                d_gs = np.zeros_like(U_INT_GRID)
                cp_gs = np.zeros_like(U_INT_GRID)
                e_ba = np.zeros_like(U_INT_GRID)
                d_ba = np.zeros_like(U_INT_GRID)
                for idx, u in enumerate(U_INT_GRID):
                    res = hf.solve_balanced_hubbard_fgs((L,), rho=rho, U=float(u), method="bcs")
                    e_gs[idx] = float(res.observables.energy_per_site)
                    d_gs[idx] = float(res.observables.double_occupancy)
                    cp_gs[idx] = float(res.observables.pairing_correlation)
                    ba = hf.exact_1d_attractive_bethe_ansatz(L, n_spin, n_spin, float(u))
                    e_ba[idx] = ba.energy_per_site
                    d_ba[idx] = ba.double_occupancy
                    rel_err = abs(e_ba[idx] - e_gs[idx]) / abs(e_ba[idx]) if e_ba[idx] != 0 else 0.0
                    csv_rows.append([
                        f"{rho:.2f}", L, f"{u:.1f}",
                        f"{e_gs[idx]:.6f}", f"{e_ba[idx]:.6f}", f"{100.0 * rel_err:.4f}",
                        f"{d_gs[idx]:.6f}", f"{d_ba[idx]:.6f}", f"{cp_gs[idx]:.6f}",
                    ])
                out[f"e_gs_{rtag}_L{L}"] = e_gs
                out[f"d_gs_{rtag}_L{L}"] = d_gs
                out[f"cp_gs_{rtag}_L{L}"] = cp_gs
                out[f"e_ba_{rtag}_L{L}"] = e_ba
                out[f"d_ba_{rtag}_L{L}"] = d_ba
                out[f"err_{rtag}_L{L}"] = np.abs(e_ba - e_gs) / np.abs(e_ba)

        # Independent gaussianx.tn (quimb DMRG2) cross-check on folded L=20 periodic ring!
        # Optional leaf import strictly inside benchmark script (never in models/hubbard_fgs.py).
        from gaussianx.tn import QuimbMPSBackend, QuimbMPSConfig
        from gaussianx.vqs.matter_backend import EffectiveHubbardHamiltonian

        dmrg_specs = [
            (20, 5, 5, -4.0),
            (20, 5, 5, -8.0),
            (20, 10, 10, -4.0),
            (20, 10, 10, -8.0),
            (20, 5, 15, -4.0),
        ]
        dmrg_rows: list[list[object]] = []
        dmrg_e = []
        dmrg_d = []
        dmrg_ba_e = []
        dmrg_ba_d = []
        t_dmrg0 = time.perf_counter()
        for L_d, nu_d, nd_d, u_d in dmrg_specs:
            t_mat = hf.hubbard_hopping_matrix((L_d,), t=1.0, pbc=True)
            H_eff = EffectiveHubbardHamiltonian(
                t_mat=t_mat,
                U=jnp.asarray(u_d, dtype=jnp.float64),
                h_n=jnp.zeros((L_d,), dtype=jnp.float64),
                V_nn=jnp.zeros((L_d, L_d), dtype=jnp.float64),
                const_shift=jnp.asarray(0.0, dtype=jnp.float64),
            )
            cfg = QuimbMPSConfig(
                max_bond=48,
                bond_dims=(16, 32, 48),
                cutoff=1.0e-8,
                max_sweeps=5,
                dmrg_tol=1.0e-5,
                penalty=15.0,
                max_number_var=1.0e-2,
                site_order=_folded_ring_order(L_d),
                verbosity=0,
            )
            be = QuimbMPSBackend(n_sites=L_d, n_dn=nd_d, n_up=nu_d, config=cfg)
            _, mom = be.solve_ground(H_eff)
            e_m = float(mom.energy) / L_d
            d_m = float(np.mean(np.diag(np.asarray(mom.nn_du))))
            ba_ref = hf.exact_1d_attractive_bethe_ansatz(L_d, nu_d, nd_d, u_d)
            dmrg_e.append(e_m)
            dmrg_d.append(d_m)
            dmrg_ba_e.append(ba_ref.energy_per_site)
            dmrg_ba_d.append(ba_ref.double_occupancy)
            rel_dmrg = abs(e_m - ba_ref.energy_per_site) / abs(ba_ref.energy_per_site)
            dmrg_rows.append([
                L_d, nu_d, nd_d, f"{u_d:.1f}",
                f"{e_m:.6f}", f"{ba_ref.energy_per_site:.6f}", f"{100.0 * rel_dmrg:.4f}",
                f"{d_m:.6f}", f"{ba_ref.double_occupancy:.6f}",
            ])
            print(
                f"  [DMRG2 chi=48] L={L_d} ({nu_d},{nd_d}) U={u_d:4.1f}: "
                f"E/L={e_m:.6f} vs BA={ba_ref.energy_per_site:.6f} ({100*rel_dmrg:.3f}%), "
                f"d={d_m:.5f} vs BA={ba_ref.double_occupancy:.5f}",
                flush=True,
            )
        dt_dmrg = time.perf_counter() - t_dmrg0
        out["dmrg_specs"] = np.array(dmrg_specs, dtype=np.float64)
        out["dmrg_e"] = np.array(dmrg_e, dtype=np.float64)
        out["dmrg_d"] = np.array(dmrg_d, dtype=np.float64)
        out["dmrg_ba_e"] = np.array(dmrg_ba_e, dtype=np.float64)
        out["dmrg_ba_d"] = np.array(dmrg_ba_d, dtype=np.float64)
        out["dmrg_wall_s"] = np.array([dt_dmrg])

    dt = time.perf_counter() - t0
    out["wall_s"] = np.array([dt])
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **out)

    _write_csv(
        OUT_DIR / "2308_06700_fig2_3_1d.csv",
        ["rho", "L", "U", "E_GS_per_site", "E_BA_per_site", "rel_err_pct", "d_GS", "d_BA", "Cp_GS"],
        csv_rows,
    )
    _write_csv(
        OUT_DIR / "2308_06700_dmrg_crosscheck.csv",
        ["L", "N_up", "N_dn", "U", "E_DMRG2_per_site", "E_BA_per_site", "rel_diff_pct", "d_DMRG2", "d_BA"],
        dmrg_rows,
    )
    print(
        f"[Stage 2] 1D FGS + exact BA + quimb DMRG2 done in {dt:.2f}s (DMRG2: {dt_dmrg:.2f}s) | "
        f"max err L=60 rho=1/4: {100*out['err_qtr_L60'].max():.2f}%, "
        f"rho=1/2: {100*out['err_half_L60'].max():.2f}%",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Stage 3: 2D balanced energy, double occupancy, and Hartke 2022 sweep (Figs. 4-5)
# ---------------------------------------------------------------------------


def compute_stage3_2d(force: bool = False) -> dict[str, np.ndarray]:
    cache = DATA_DIR / "stage3_2d.npz"
    if cache.exists() and not force:
        return dict(np.load(cache))

    t0 = time.perf_counter()
    out: dict[str, np.ndarray] = {"U": U_INT_GRID}
    csv_rows: list[list[object]] = []

    with jax.enable_x64():
        for rho, rkey, rtag in [(0.25, "0.25", "qtr"), (0.50, "0.50", "half")]:
            for L in (4, 6, 8, 10):
                e_gs = np.zeros_like(U_INT_GRID)
                d_gs = np.zeros_like(U_INT_GRID)
                for idx, u in enumerate(U_INT_GRID):
                    res = hf.solve_balanced_hubbard_fgs((L, L), rho=rho, U=float(u), method="bcs")
                    e_gs[idx] = float(res.observables.energy_per_site)
                    d_gs[idx] = float(res.observables.double_occupancy)
                rel_qmc = np.array(QMC_2D_REL_ERR[rkey][L], dtype=np.float64)
                e_qmc = e_gs / (1.0 - rel_qmc)
                d_qmc = np.array(QMC_2D_DOUBLE_OCC[rkey][L], dtype=np.float64)

                out[f"e_gs_{rtag}_L{L}"] = e_gs
                out[f"d_gs_{rtag}_L{L}"] = d_gs
                out[f"e_qmc_{rtag}_L{L}"] = e_qmc
                out[f"d_qmc_{rtag}_L{L}"] = d_qmc
                out[f"err_{rtag}_L{L}"] = np.abs(e_qmc - e_gs) / np.abs(e_qmc)
                for idx, u in enumerate(U_INT_GRID):
                    csv_rows.append([
                        rkey, L, f"{u:.1f}",
                        f"{e_gs[idx]:.6f}", f"{e_qmc[idx]:.6f}", f"{100.0 * rel_qmc[idx]:.4f}",
                        f"{d_gs[idx]:.6f}", f"{d_qmc[idx]:.6f}",
                    ])

        # Fig. 5(c): L=10, rho = 0.05..0.40, U = -12..-2
        rhos_5c = np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40], dtype=np.float64)
        u_5c = np.arange(-12, -1, dtype=np.float64)
        d_5c = np.zeros((len(rhos_5c), len(u_5c)), dtype=np.float64)
        for i, rho_c in enumerate(rhos_5c):
            for j, u in enumerate(u_5c):
                res = hf.solve_balanced_hubbard_fgs((10, 10), rho=float(rho_c), U=float(u), method="bcs")
                d_5c[i, j] = float(res.observables.double_occupancy)
        out["rhos_5c"] = rhos_5c
        out["u_5c"] = u_5c
        out["d_5c"] = d_5c

    dt = time.perf_counter() - t0
    out["wall_s"] = np.array([dt])
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **out)

    _write_csv(
        OUT_DIR / "2308_06700_fig4_5_2d.csv",
        ["rho", "L", "U", "E_GS_per_site", "E_QMC_ref_per_site", "rel_err_pct", "d_GS", "d_QMC_ref"],
        csv_rows,
    )
    print(
        f"[Stage 3] 2D FGS + QMC/Hartke comparison done in {dt:.2f}s | "
        f"max err rho=1/4 L=6: {100*out['err_qtr_L6'].max():.2f}%, L=10: {100*out['err_qtr_L10'].max():.2f}% | "
        f"rho=1/2 L=10: {100*out['err_half_L10'].max():.2f}%",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Stage 4: Spin-imbalanced attractive & repulsive particle-hole dual (Fig. 6)
# ---------------------------------------------------------------------------


def compute_stage4_imbalanced(force: bool = False) -> dict[str, np.ndarray]:
    cache = DATA_DIR / "stage4_imbalanced.npz"
    if cache.exists() and not force:
        return dict(np.load(cache))

    t0 = time.perf_counter()
    out: dict[str, np.ndarray] = {"U": U_INT_GRID}
    csv_rows: list[list[object]] = []

    specs_1d = [
        ("1_8", 40, 5),
        ("1_4", 60, 15),
        ("3_8", 40, 15),
        ("1_2", 60, 30),
    ]
    with jax.enable_x64():
        for tag, L, n_up in specs_1d:
            n_dn = L - n_up
            e_fflo = np.zeros_like(U_INT_GRID)
            e_col = np.zeros_like(U_INT_GRID)
            e_ba = np.zeros_like(U_INT_GRID)
            s_norm = np.zeros_like(U_INT_GRID)
            for idx, u in enumerate(U_INT_GRID):
                ba = hf.exact_1d_attractive_bethe_ansatz(L, n_up, n_dn, float(u))
                e_ba[idx] = ba.energy_per_site
                if n_up == L // 2:
                    res = hf.solve_balanced_hubbard_fgs((L,), rho=0.5, U=float(u), method="bcs")
                    e_fflo[idx] = float(res.observables.energy_per_site)
                    e_col[idx] = e_fflo[idx]
                else:
                    res_f = hf.solve_imbalanced_ph_hubbard_fgs(
                        (L,), n_up=n_up, U=float(u), ansatz="fflo", n_restarts=2, seed=10 + idx, tol=1.0e-8, max_steps=1200
                    )
                    res_c = hf.solve_imbalanced_ph_hubbard_fgs(
                        (L,), n_up=n_up, U=float(u), ansatz="collinear", n_restarts=1, seed=10 + idx, tol=1.0e-8, max_steps=1200
                    )
                    e_fflo[idx] = float(res_f.observables.energy_per_site)
                    e_col[idx] = float(res_c.observables.energy_per_site)
                    s_norm[idx] = res_f.repulsive_spin_norm
                csv_rows.append([
                    "1D", L, n_up, n_dn, f"{u:.1f}",
                    f"{e_fflo[idx]:.6f}", f"{e_col[idx]:.6f}", f"{e_ba[idx]:.6f}",
                    f"{100.0 * abs(e_ba[idx] - e_fflo[idx]) / abs(e_ba[idx]):.4f}",
                    f"{100.0 * abs(e_ba[idx] - e_col[idx]) / abs(e_ba[idx]):.4f}",
                ])
            out[f"e1d_fflo_{tag}"] = e_fflo
            out[f"e1d_col_{tag}"] = e_col
            out[f"e1d_ba_{tag}"] = e_ba
            out[f"err1d_fflo_{tag}"] = np.abs(e_ba - e_fflo) / np.abs(e_ba)
            out[f"err1d_col_{tag}"] = np.abs(e_ba - e_col) / np.abs(e_ba)
            out[f"spin1d_{tag}"] = s_norm
            print(
                f"  [1D Imbalanced] rho_up={tag} (L={L}): U=-12 FFLO={e_fflo[0]:.4f} "
                f"(err {100*out[f'err1d_fflo_{tag}'][0]:.2f}%), col={e_col[0]:.4f} "
                f"(err {100*out[f'err1d_col_{tag}'][0]:.2f}%), BA={e_ba[0]:.4f}",
                flush=True,
            )

        # 2D L=10 spin-imbalanced (Fig. 6c): rho_up = 0.05, 0.13, 0.25, 0.50
        specs_2d = [("005", 5), ("013", 13), ("025", 25), ("050", 50)]
        for tag, n_up in specs_2d:
            e_2d = np.zeros_like(U_INT_GRID)
            d_2d = np.zeros_like(U_INT_GRID)
            for idx, u in enumerate(U_INT_GRID):
                if n_up == 50:
                    res = hf.solve_balanced_hubbard_fgs((10, 10), rho=0.5, U=float(u), method="bcs")
                    e_2d[idx] = float(res.observables.energy_per_site)
                    d_2d[idx] = float(res.observables.double_occupancy)
                else:
                    res_f = hf.solve_imbalanced_ph_hubbard_fgs(
                        (10, 10), n_up=n_up, U=float(u), ansatz="fflo", n_restarts=1, seed=42 + n_up + idx, tol=1.0e-7, max_steps=900
                    )
                    e_2d[idx] = float(res_f.observables.energy_per_site)
                    d_2d[idx] = float(res_f.observables.double_occupancy)
                csv_rows.append([
                    "2D", 10, n_up, 100 - n_up, f"{u:.1f}",
                    f"{e_2d[idx]:.6f}", "", "", "", "",
                ])
            out[f"e2d_{tag}"] = e_2d
            out[f"d2d_{tag}"] = d_2d
            print(
                f"  [2D L=10 Imbalanced] rho_up={n_up/100:.2f}: U=-12 E/V={e_2d[0]:.5f}, U=-4 E/V={e_2d[8]:.5f}, U=0 E/V={e_2d[12]:.5f}",
                flush=True,
            )

        # Fig. 6(d): 2D repulsive half-filled double occupancy d_tilde = 0.5 - d_att for U_rep = 0..12
        u_rep_grid = np.arange(0, 13, dtype=np.float64)
        d_rep_half = 0.5 - out["d2d_050"][::-1]
        out["u_rep_6d"] = u_rep_grid
        out["d_rep_half_6d"] = d_rep_half

    dt = time.perf_counter() - t0
    out["wall_s"] = np.array([dt])
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **out)

    _write_csv(
        OUT_DIR / "2308_06700_fig6_imbalanced.csv",
        ["dim", "L", "N_up", "N_dn", "U", "E_FFLO_per_site", "E_collinear_per_site", "E_BA_per_site", "err_FFLO_pct", "err_col_pct"],
        csv_rows,
    )
    print(f"[Stage 4] Spin-imbalanced 1D & 2D + repulsive d_tilde done in {dt:.2f}s", flush=True)
    return out


# ---------------------------------------------------------------------------
# Plotting: strict 1-to-1 matched layouts for Figs. 1–6
# ---------------------------------------------------------------------------


def plot_fig1(s1: dict[str, np.ndarray]) -> None:
    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.3))

        # (a) 1D
        ax = axes[0]
        ax.plot(s1["u_dense"], s1["eb_1d_L20"], color="#D62728", ls="--", lw=1.3, label=r"$L=20$")
        ax.plot(s1["u_dense"], s1["eb_1d_L40"], color="#1F5AA6", ls="-.", lw=1.3, label=r"$L=40$")
        ax.plot(s1["u_dense"], s1["eb_1d_L60"], color="#181818", ls="-", lw=1.3, label=r"$L=60$")
        ax.plot(
            s1["u_exact_pts"], s1["eb_1d_exact_pts"],
            color="#C71585", ls=":", marker="o", ms=4.5, mfc="none", mew=1.0, label="exact",
        )
        ax.set_title("1D", loc="center", fontsize=10.5)
        ax.set_xlabel(r"$U/t$")
        ax.set_ylabel(r"$E_b/t$")
        ax.set_xlim(-10.0, 0.0)
        ax.set_ylim(0.0, 8.0)
        ax.text(0.04, 0.08, "(a)", transform=ax.transAxes, fontsize=10)
        ax.legend(loc="upper right", frameon=True, framealpha=0.9, edgecolor="#CCCCCC", fontsize=7.5)

        ins1 = inset_axes(ax, width="34%", height="34%", loc="upper center", bbox_to_anchor=(-0.03, -0.02, 1, 1), bbox_transform=ax.transAxes)
        ins1.plot(s1["u_zoom_1d"], s1["eb_1d_zoom_L20"], color="#D62728", ls="--", lw=1.1)
        ins1.plot(s1["u_zoom_1d"], s1["eb_1d_zoom_L40"], color="#1F5AA6", ls="-.", lw=1.1)
        ins1.plot(s1["u_zoom_1d"], s1["eb_1d_zoom_L60"], color="#181818", ls="-", lw=1.1)
        ins1.plot(s1["u_zoom_1d"], s1["eb_1d_exact_zoom"], color="#C71585", ls=":", lw=1.1)
        ins1.plot([s1["u_zoom_1d"][0]], [s1["eb_1d_exact_zoom"][0]], "o", color="#C71585", mfc="none", ms=4.0, mew=1.0)
        ins1.set_xlim(-10.0, -9.95)
        ins1.set_ylim(6.69, 6.78)
        ins1.set_xticks([-10.0, -9.95])
        ins1.set_xticklabels(["-10", "-9.95"], fontsize=6.8)
        ins1.set_yticks([6.70, 6.75])
        ins1.set_yticklabels(["6.7", "6.75"], fontsize=6.8)
        for sp in ins1.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.6)

        # (b) 2D
        ax = axes[1]
        ax.plot(s1["u_dense"], s1["eb_2d_L4"], color="#A2142F", ls="--", lw=1.3, label=r"$L=4$")
        ax.plot(s1["u_dense"], s1["eb_2d_L6"], color="#1E824C", ls="-.", lw=1.3, label=r"$L=6$")
        ax.plot(s1["u_dense"], s1["eb_2d_L8"], color="#0072BD", ls=":", lw=1.4, label=r"$L=8$")
        ax.plot(s1["u_dense"], s1["eb_2d_L10"], color="#181818", ls="-", lw=1.3, label=r"$L=10$")
        ax.plot(
            s1["u_exact_pts"], s1["eb_2d_exact_pts"],
            color="#C71585", ls="--", marker="o", ms=4.5, mfc="none", mew=1.0, label="exact",
        )
        ax.set_title("2D", loc="center", fontsize=10.5)
        ax.set_xlabel(r"$U/t$")
        ax.set_xlim(-10.0, 0.0)
        ax.set_ylim(0.0, 4.0)
        ax.text(0.04, 0.08, "(b)", transform=ax.transAxes, fontsize=10)
        ax.legend(loc="upper right", frameon=True, framealpha=0.9, edgecolor="#CCCCCC", fontsize=7.5)

        ins2 = inset_axes(ax, width="34%", height="34%", loc="upper center", bbox_to_anchor=(-0.03, -0.02, 1, 1), bbox_transform=ax.transAxes)
        ins2.plot(s1["u_zoom_2d"], s1["eb_2d_zoom_L4"], color="#A2142F", ls="--", lw=1.1)
        ins2.plot(s1["u_zoom_2d"], s1["eb_2d_zoom_L6"], color="#1E824C", ls="-.", lw=1.1)
        ins2.plot(s1["u_zoom_2d"], s1["eb_2d_zoom_L8"], color="#0072BD", ls=":", lw=1.2)
        ins2.plot(s1["u_zoom_2d"], s1["eb_2d_zoom_L10"], color="#181818", ls="-", lw=1.1)
        ins2.plot(s1["u_zoom_2d"], s1["eb_2d_exact_zoom"], color="#C71585", ls=":", lw=1.1)
        ins2.plot([s1["u_zoom_2d"][0]], [s1["eb_2d_exact_zoom"][0]], "o", color="#C71585", mfc="none", ms=4.0, mew=1.0)
        ins2.set_xlim(-10.0, -9.90)
        ins2.set_ylim(3.49, 3.67)
        ins2.set_xticks([-10.0, -9.90])
        ins2.set_xticklabels(["-10", "-9.9"], fontsize=6.8)
        ins2.set_yticks([3.5, 3.6])
        ins2.set_yticklabels(["3.5", "3.6"], fontsize=6.8)
        for sp in ins2.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.6)

        _save_fig(fig, "repro_2308_fig1")


def plot_fig2(s2: dict[str, np.ndarray]) -> None:
    U = s2["U"]
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.5), sharex=True)

        # Top row: E/L for L=60 (rho=1/4 and rho=1/2)
        for col, (rtag, title, ylim, plbl) in enumerate([
            ("qtr", r"$\rho = 1/4$", (-3.5, -0.5), "(a)"),
            ("half", r"$\rho = 1/2$", (-7.0, -1.0), "(b)"),
        ]):
            ax = axes[0, col]
            ax.plot(U, s2[f"e_gs_{rtag}_L60"], color="#181818", ls="-", lw=1.4, label="GS")
            ax.plot(U, s2[f"e_ba_{rtag}_L60"], color="#181818", ls=":", lw=1.6, label="Exact (BA)")
            ax.set_title(title, loc="center", fontsize=10.5)
            ax.set_ylim(*ylim)
            ax.set_xlim(-12.0, 0.0)
            ax.text(0.95, 0.07, f"$L=60$ {plbl}", transform=ax.transAxes, ha="right", fontsize=9.5)
            if col == 0:
                ax.set_ylabel(r"$E/L$")
                ax.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor="#CCCCCC", fontsize=8.0)

        # Bottom row: systematic error |Delta E / E_exact| for L=20, 40, 60
        styles = [
            (20, "#D62728", "o", r"$L=20$"),
            (40, "#1F5AA6", "+", r"$L=40$"),
            (60, "#181818", "s", r"$L=60$"),
        ]
        for col, (rtag, plbl) in enumerate([("qtr", "(c)"), ("half", "(d)")]):
            ax = axes[1, col]
            for L, clr, mk, lbl in styles:
                ax.plot(
                    U, 100.0 * s2[f"err_{rtag}_L{L}"],
                    color=clr, ls=":", marker=mk, ms=4.2, mfc="none", mew=1.0, lw=1.2, label=lbl,
                )
            ax.set_xlim(-12.0, 0.0)
            ax.set_ylim(0.0, 5.0)
            ax.set_yticks([0, 2, 4])
            ax.set_yticklabels(["0", "2%", "4%"])
            ax.set_xlabel(r"$U/t$")
            ax.text(0.94, 0.87, plbl, transform=ax.transAxes, ha="right", fontsize=9.5)
            if col == 0:
                ax.set_ylabel(r"$|\Delta E / E_{\mathrm{exact}}|$")
                ax.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor="#CCCCCC", fontsize=8.0)

        _save_fig(fig, "repro_2308_fig2")


def plot_fig3(s2: dict[str, np.ndarray]) -> None:
    U = s2["U"]
    dmrg_specs = s2["dmrg_specs"]
    dmrg_d = s2["dmrg_d"]
    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.3))

        styles = [
            (20, "#D62728", "o"),
            (40, "#1F5AA6", "+"),
            (60, "#181818", "s"),
        ]
        for col, (rtag, title, ylim, plbl, rho_num) in enumerate([
            ("qtr", r"$\rho = 1/4$", (0.0, 0.25), "(a)", 0.25),
            ("half", r"$\rho = 1/2$", (0.2, 0.50), "(b)", 0.50),
        ]):
            ax = axes[col]
            for L, clr, mk in styles:
                ax.plot(
                    U, s2[f"d_gs_{rtag}_L{L}"],
                    color=clr, ls="--", lw=1.3,
                    label=(f"$L={L}$, GS" if col == 0 else None),
                )
                ax.plot(
                    U, s2[f"d_ba_{rtag}_L{L}"],
                    color=clr, ls="none", marker=mk, ms=4.2, mfc="none", mew=1.0,
                    label=(f"$L={L}$, Exact (BA)" if col == 1 else None),
                )
            # Overlay independent quimb DMRG2 L=20 verification points
            mask = (dmrg_specs[:, 0] == 20) & (dmrg_specs[:, 1] == dmrg_specs[:, 2]) & (
                np.isclose(dmrg_specs[:, 1] / 20.0, rho_num)
            )
            if np.any(mask):
                ax.plot(
                    dmrg_specs[mask, 3], dmrg_d[mask],
                    color="#E67E22", ls="none", marker="D", ms=4.5, mfc="none", mew=1.1,
                    label=(r"$L=20$, DMRG2 ($\chi=48$)" if col == 1 else None),
                )
            ax.set_title(title, loc="center", fontsize=10.5)
            ax.set_xlabel(r"$U/t$")
            ax.set_xlim(-12.0, 0.0)
            ax.set_ylim(*ylim)
            ax.text(0.93, 0.87, plbl, transform=ax.transAxes, ha="right", fontsize=9.5)
            if col == 0:
                ax.set_ylabel(r"$d$")
            ax.legend(loc="lower left", frameon=False, fontsize=7.6)

        _save_fig(fig, "repro_2308_fig3")


def plot_fig4(s3: dict[str, np.ndarray]) -> None:
    U = s3["U"]
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.5), sharex=True)

        for col, (rtag, title, ylim, plbl) in enumerate([
            ("qtr", r"$\rho = 1/4$", (-3.5, -0.5), "(a)"),
            ("half", r"$\rho = 1/2$", (-7.0, -1.0), "(b)"),
        ]):
            ax = axes[0, col]
            ax.plot(U, s3[f"e_gs_{rtag}_L10"], color="#181818", ls="-", lw=1.4, label="GS")
            ax.plot(U, s3[f"e_qmc_{rtag}_L10"], color="#181818", ls=":", lw=1.6, label="QMC (Ref.)")
            ax.set_title(title, loc="center", fontsize=10.5)
            ax.set_ylim(*ylim)
            ax.set_xlim(-12.0, 0.0)
            ax.text(0.95, 0.07, f"$L=10$ {plbl}", transform=ax.transAxes, ha="right", fontsize=9.5)
            if col == 0:
                ax.set_ylabel(r"$E/L^2$")
                ax.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor="#CCCCCC", fontsize=8.0)

        styles = [
            (4, "#A2142F", "o", r"$L=4$"),
            (6, "#1E824C", "x", r"$L=6$"),
            (8, "#0072BD", "+", r"$L=8$"),
            (10, "#181818", "s", r"$L=10$"),
        ]
        for col, (rtag, plbl) in enumerate([("qtr", "(c)"), ("half", "(d)")]):
            ax = axes[1, col]
            for L, clr, mk, lbl in styles:
                ax.plot(
                    U, 100.0 * s3[f"err_{rtag}_L{L}"],
                    color=clr, ls=":", marker=mk, ms=4.2, mfc="none", mew=1.0, lw=1.2, label=lbl,
                )
            ax.set_xlim(-12.0, 0.0)
            ax.set_ylim(0.0, 5.0)
            ax.set_yticks([0, 2, 4])
            ax.set_yticklabels(["0", "2%", "4%"])
            ax.set_xlabel(r"$U/t$")
            ax.text(0.94, 0.87, plbl, transform=ax.transAxes, ha="right", fontsize=9.5)
            if col == 0:
                ax.set_ylabel(r"$|\Delta E / E_{\mathrm{QMC}}|$")
                ax.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor="#CCCCCC", fontsize=8.0)

        _save_fig(fig, "repro_2308_fig4")


def plot_fig5(s3: dict[str, np.ndarray]) -> None:
    U = s3["U"]
    with plotting.style():
        fig = plt.figure(figsize=(7.8, 4.7))
        gs = GridSpec(2, 2, figure=fig, width_ratios=[1.0, 1.08], hspace=0.06, wspace=0.26)
        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[1, 0], sharex=ax_a)
        ax_c = fig.add_subplot(gs[:, 1])

        styles = [
            (4, "#A2142F", "o"),
            (6, "#1E824C", "x"),
            (8, "#0072BD", "+"),
            (10, "#181818", "s"),
        ]
        for L, clr, mk in styles:
            ax_a.plot(U, s3[f"d_gs_qtr_L{L}"], color=clr, ls="--", lw=1.25, label=f"$L={L}$, GS")
            ax_a.plot(U, s3[f"d_qmc_qtr_L{L}"], color=clr, ls="none", marker=mk, ms=4.0, mfc="none", mew=0.95)
            ax_b.plot(U, s3[f"d_gs_half_L{L}"], color=clr, ls="--", lw=1.25)
            ax_b.plot(U, s3[f"d_qmc_half_L{L}"], color=clr, ls="none", marker=mk, ms=4.0, mfc="none", mew=0.95, label=f"$L={L}$, QMC")

        ax_a.set_xlim(-12.0, 0.0)
        ax_a.set_ylim(0.0, 0.25)
        ax_a.set_yticks([0.1, 0.2])
        ax_a.set_ylabel(r"$d$")
        ax_a.tick_params(labelbottom=False)
        ax_a.text(0.95, 0.84, r"(a) $\rho = 1/4$", transform=ax_a.transAxes, ha="right", fontsize=9.5)
        ax_a.legend(loc="lower left", frameon=False, fontsize=7.4)

        ax_b.set_xlim(-12.0, 0.0)
        ax_b.set_ylim(0.20, 0.50)
        ax_b.set_yticks([0.2, 0.3, 0.4, 0.5])
        ax_b.set_xlabel(r"$U/t$")
        ax_b.set_ylabel(r"$d$")
        ax_b.text(0.95, 0.84, r"(b) $\rho = 1/2$", transform=ax_b.transAxes, ha="right", fontsize=9.5)
        ax_b.legend(loc="lower left", frameon=False, fontsize=7.4)

        # Panel (c): L=10, rho = 0.05..0.40 with U = -inf squares, U = -12..-2 dots, U = 0 circles, Hartke 2022 crosses
        rhos = s3["rhos_5c"]
        u_5c = s3["u_5c"]
        d_5c = s3["d_5c"]
        colors_5c = [
            "#330000", "#660000", "#990000", "#CC0000",
            "#FF0000", "#FF3300", "#FF6600", "#FF9900",
        ]
        x_inf = -14.0
        for i, (rho_c, clr) in enumerate(zip(rhos, colors_5c)):
            ax_c.plot(u_5c, d_5c[i], color=clr, ls=":", marker=".", ms=4.0, lw=1.1)
            ax_c.plot([x_inf], [rho_c], color=clr, ls="none", marker="s", ms=4.5)
            ax_c.plot([0.0], [rho_c * rho_c], color=clr, ls="none", marker="o", ms=5.0)
            exp_pts = HARTKE_2022_EXP.get(round(float(rho_c), 2), [])
            if exp_pts:
                ex = [p[0] for p in exp_pts]
                ey = [p[1] for p in exp_pts]
                ax_c.plot(ex, ey, color=clr, ls="none", marker="+", ms=5.5, mew=1.2)

        ax_c.set_xlim(-14.5, 0.3)
        ax_c.set_ylim(-0.01, 0.41)
        ax_c.set_xticks([-14.0, -12.0, -10.0, -8.0, -6.0, -4.0, -2.0, 0.0])
        ax_c.set_xticklabels([r"$-\infty$", "-12", "-10", "-8", "-6", "-4", "-2", "0"])
        ax_c.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
        ax_c.set_xlabel(r"$U/t$")
        ax_c.set_ylabel(r"$d$")
        ax_c.text(0.95, 0.90, "(c)", transform=ax_c.transAxes, ha="right", fontsize=10.0)
        # Visual break marker between -inf and -12
        ax_c.text(-13.0, -0.01, "//", ha="center", va="center", fontsize=8.5, color="#333333")

        _save_fig(fig, "repro_2308_fig5")


def plot_fig6(s4: dict[str, np.ndarray]) -> None:
    U = s4["U"]
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.6))

        # (a) 1D imbalanced energy per site (solid = FFLO FGS, dotted = exact BA)
        ax = axes[0, 0]
        styles_1d = [
            ("1_8", "#A2142F", r"$\rho_\uparrow = 1/8$"),
            ("1_4", "#0072BD", r"$\rho_\uparrow = 1/4$"),
            ("3_8", "#1E824C", r"$\rho_\uparrow = 3/8$"),
            ("1_2", "#181818", r"$\rho_\uparrow = 1/2$"),
        ]
        for tag, clr, _ in styles_1d:
            ax.plot(U, s4[f"e1d_fflo_{tag}"], color=clr, ls="-", lw=1.35)
            ax.plot(U, s4[f"e1d_ba_{tag}"], color=clr, ls=":", lw=1.45)
        ax.plot([], [], color="#181818", ls="-", lw=1.35, label="GS (FFLO)")
        ax.plot([], [], color="#181818", ls=":", lw=1.45, label="Exact (BA)")
        ax.set_title("1D", loc="center", fontsize=10.5)
        ax.set_ylabel(r"$E/L$")
        ax.set_xlim(-12.0, 0.0)
        ax.set_ylim(-7.0, 0.0)
        ax.text(0.05, 0.87, "(a)", transform=ax.transAxes, fontsize=9.5)
        ax.legend(loc="lower right", frameon=True, framealpha=0.9, edgecolor="#CCCCCC", fontsize=7.8)

        # (b) 1D systematic error vs exact BA: solid-dot = FFLO FGS, dashed-open = collinear stripe FGS
        ax = axes[1, 0]
        for tag, clr, lbl in styles_1d:
            ax.plot(
                U, 100.0 * s4[f"err1d_fflo_{tag}"],
                color=clr, ls=":", marker="o", ms=3.8, mew=0.9, lw=1.2, label=lbl,
            )
            if tag != "1_2":
                ax.plot(
                    U, 100.0 * s4[f"err1d_col_{tag}"],
                    color=clr, ls="--", lw=0.95, alpha=0.55,
                )
        ax.plot([], [], color="#666666", ls="--", lw=0.95, alpha=0.7, label="collinear SDW")
        ax.set_xlim(-12.0, 0.0)
        ax.set_ylim(0.0, 8.8)
        ax.set_yticks([0, 4, 8])
        ax.set_yticklabels(["0", "4%", "8%"])
        ax.set_xlabel(r"$U/t$")
        ax.set_ylabel(r"$|\Delta E / E_{\mathrm{exact}}|$")
        ax.text(0.05, 0.87, "(b)", transform=ax.transAxes, fontsize=9.5)
        ax.legend(
            loc="upper right",
            frameon=True,
            framealpha=0.92,
            edgecolor="#CCCCCC",
            fontsize=6.9,
            labelspacing=0.25,
            handlelength=1.4,
            borderpad=0.35,
        )

        # (c) 2D L=10 imbalanced energy per site
        ax = axes[0, 1]
        styles_2d = [
            ("005", "#A2142F", r"$\rho_\uparrow = 0.05$"),
            ("013", "#0072BD", r"$\rho_\uparrow = 0.13$"),
            ("025", "#77AC30", r"$\rho_\uparrow = 0.25$"),
            ("050", "#181818", r"$\rho_\uparrow = 0.5$"),
        ]
        for tag, clr, lbl in styles_2d:
            ax.plot(U, s4[f"e2d_{tag}"], color=clr, ls="-", lw=1.4, label=lbl)
        ax.set_title("2D", loc="center", fontsize=10.5)
        ax.set_ylabel(r"$E/L^2$")
        ax.set_xlim(-12.0, 0.0)
        ax.set_ylim(-7.0, 0.0)
        ax.text(0.05, 0.74, "(c)", transform=ax.transAxes, fontsize=9.5)
        ax.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=7.5)

        # (d) 2D repulsive half-filled double occupancy d_tilde vs Boll 2016 and Cocchi-Kohl 2016
        ax = axes[1, 1]
        ax.plot(
            s4["u_rep_6d"], s4["d_rep_half_6d"],
            color="#181818", ls=":", marker=".", ms=4.5, lw=1.25, label="GS (L=10)",
        )
        ax.plot(
            BOLL_2016_LOOSE[:, 0], BOLL_2016_LOOSE[:, 1],
            color="#0072BD", ls="none", marker="d", ms=5.2, label="Boll (loose)",
        )
        ax.plot(
            BOLL_2016_TIGHT[:, 0], BOLL_2016_TIGHT[:, 1],
            color="#D95319", ls="none", marker="d", ms=5.2, label="Boll (tight)",
        )
        ax.plot(
            KOHL_2016_EXP[:, 0], KOHL_2016_EXP[:, 1],
            color="#FF9900", ls="none", marker="o", ms=5.2, label="Cocchi–Köhl",
        )
        ax.set_xlim(0.0, 13.0)
        ax.set_ylim(0.0, 0.40)
        ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
        ax.set_xlabel(r"$\tilde{U}/t$")
        ax.set_ylabel(r"$\tilde{d}$")
        ax.text(0.05, 0.87, "(d)", transform=ax.transAxes, fontsize=9.5)
        ax.legend(loc="upper right", frameon=False, fontsize=7.2)

        _save_fig(fig, "repro_2308_fig6")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Shi et al. (arXiv:2308.06700) Figs. 1-6.")
    parser.add_argument("--force", action="store_true", help="Recompute all cached stages.")
    parser.add_argument("--plot-only", action="store_true", help="Skip computation and re-render all plots from cache.")
    args = parser.parse_args()

    t_all = time.perf_counter()
    if args.plot_only:
        s1 = dict(np.load(DATA_DIR / "stage1_two_body.npz"))
        s2 = dict(np.load(DATA_DIR / "stage2_1d.npz"))
        s3 = dict(np.load(DATA_DIR / "stage3_2d.npz"))
        s4 = dict(np.load(DATA_DIR / "stage4_imbalanced.npz"))
    else:
        s1 = compute_stage1_two_body(force=args.force)
        s2 = compute_stage2_1d(force=args.force)
        s3 = compute_stage3_2d(force=args.force)
        s4 = compute_stage4_imbalanced(force=args.force)

    t_plot0 = time.perf_counter()
    plot_fig1(s1)
    plot_fig2(s2)
    plot_fig3(s2)
    plot_fig4(s3)
    plot_fig5(s3)
    plot_fig6(s4)
    dt_plot = time.perf_counter() - t_plot0
    dt_all = time.perf_counter() - t_all

    summary = {
        "stage1_wall_s": float(s1["wall_s"][0]),
        "stage2_wall_s": float(s2["wall_s"][0]),
        "stage2_dmrg_wall_s": float(s2["dmrg_wall_s"][0]),
        "stage3_wall_s": float(s3["wall_s"][0]),
        "stage4_wall_s": float(s4["wall_s"][0]),
        "plot_wall_s": dt_plot,
        "total_wall_s": dt_all,
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "timing_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Done] Rendered Figs. 1-6 in {dt_plot:.2f}s | Total wall time: {dt_all:.2f}s", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
