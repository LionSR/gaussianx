r"""Reproduce all 6 numerical figures of Wang, Guo, Yi & Shi (`arXiv:2002.11298`, PRR 2, 043074, 2020).

Computes and caches all continuum cylindrical dipolar BEC Gaussian-state theory (GST)
and extended Gross–Pitaevskii (eGPE) datasets using `gaussianx.models.dipolar_bec`:

- Fig. 1 (`numstat.pdf`): Particle-number distribution (PND) at $N^* = 790$, $g_3^* = 6.73 \times 10^{-40}\hbar\,\mathrm{m}^6/\mathrm{s}$
  (comparing Gerry–Knight Eq. (7) sign convention and exact Eq. (6) Wick-consistent PND).
- Fig. 2 (`phnum.pdf`): $^{164}\mathrm{Dy}$ phase diagram $f_c(\varepsilon_{\mathrm{dd}}, N)$, dual cuts
  ($N=1000$ and $\varepsilon_{\mathrm{dd}}=1.92$), and energy components ($E_{\mathrm{kin}}, |E_{2B}|, E_{3B}$).
- Fig. 3 (`denwid.pdf`): Peak density $\log_{10} n_{\mathrm{peak}}$ and radial $1/e^2$ width $\sigma_\rho$.
- Fig. 4 (`dy162.pdf`): $^{162}\mathrm{Dy}$ SBL critical atom number $N_c(a_s)$ for GST ($a_{\mathrm{dd}} = 129\,a_B$)
  and first-principles 2D cylindrical eGPE ($a_{\mathrm{dd}} = 131\,a_B$).
- Fig. 5 (`squmodes.pdf`): Contour map of notably-populated squeezed modes (NPSMs, $N_{s,j}/N_s \ge 0.5\%$).
- Fig. 6 (`wave.pdf`): Coherent and squeezed radial/axial density profiles at $N = 700$ for
  $\varepsilon_{\mathrm{dd}} \in \{2.08, 1.92, 1.67, 1.33\}$.

Usage:
    OMP_NUM_THREADS=2 python benchmarks/dipolar_bec/reproduce_2002_11298.py
    OMP_NUM_THREADS=2 python benchmarks/dipolar_bec/reproduce_2002_11298.py --plot-only
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
from PIL import Image, ImageChops

import gaussianx as ng
from gaussianx.experiment import read_arrays, write_arrays
from gaussianx.models import dipolar_bec as db


BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "benchmarks" / "wang_2020_dipolar_bec"
CACHE_PATH = BENCH_DIR / "data_2002_11298.nc"

# Dimension names of the cached arrays; each grid is the coordinate of the dimension it names.
# Arrays left out (the Fig. 1 point and compute_s) are scalars.
CACHE_DIMS = (
    {name: ("fig1_bin_centers",) for name in ("fig1_bin_centers", "fig1_gk_binned", "fig1_exact_binned", "fig1_orth_binned")}
    | {
        name: ("cut_eps",)
        for name in ("cut_eps", "cut_eps_converged", "cut_eps_fc", "cut_eps_ekin", "cut_eps_e2b", "cut_eps_e3b", "cut_eps_etot")
    }
    | {name: ("cut_N",) for name in ("cut_N", "cut_N_fc", "cut_N_converged")}
    | {"pd_eps": ("pd_eps",), "pd_N": ("pd_N",)}
    | {name: ("pd_N", "pd_eps") for name in ("pd_fc", "pd_Etot", "pd_logn", "pd_sigr", "pd_npsm", "pd_converged")}
    | {name: ("dy162_as_gst",) for name in ("dy162_as_gst", "dy162_Nc_gst", "dy162_gst_converged")}
    | {name: ("dy162_as_egpe",) for name in ("dy162_as_egpe", "dy162_Nc_egpe_mu", "dy162_Nc_egpe_E0", "dy162_egpe_converged")}
    | {"fig6_r": ("fig6_r",), "fig6_z": ("fig6_z",)}
    | {name: ("fig6_eps",) for name in ("fig6_eps", "fig6_fc", "fig6_npsm", "fig6_converged")}
    | {name: ("fig6_eps", "fig6_r") for name in ("fig6_nc_r", "fig6_ns_r")}
    | {name: ("fig6_eps", "fig6_z") for name in ("fig6_nc_z", "fig6_ns_z")}
)
META_PATH = BENCH_DIR / "timing_2002_11298.json"
ORIG_SRC_DIR = (
    Path(os.environ["GAUSSIANX_PAPERS_DIR"]) / "2002.11298"
    if os.environ.get("GAUSSIANX_PAPERS_DIR")
    else BENCH_DIR / "_orig_paper_src"
)

# Exact experimental reference points extracted from the vector PDFs of arXiv:2002.11298
# Fig. 1 (Schmitt et al., Nature 539, 259, 2016, B = 6.624 G)
EXP_FIG1_BINS = np.array([650.0, 700.0, 750.0, 800.0, 850.0, 900.0, 1000.0, 1050.0, 1100.0])
EXP_FIG1_COUNTS = np.array(
    [0.08058, 0.27396, 0.27396, 0.21295, 0.09094, 0.04029, 0.01036, 0.01036, 0.01036]
)
PUB_FIG1_BINS = np.array(
    [650.0, 700.0, 750.0, 800.0, 850.0, 900.0, 950.0, 1000.0, 1050.0, 1100.0, 1150.0, 1200.0, 1250.0, 1300.0, 1350.0, 1400.0, 1450.0]
)
PUB_FIG1_RED = np.array(
    [0.00168, 0.32193, 0.32682, 0.13712, 0.07720, 0.04705, 0.02980, 0.01932, 0.01272, 0.00847, 0.00569, 0.00385, 0.00261, 0.00178, 0.00122, 0.00084, 0.00058]
)

# Fig. 2(a) (Schmitt et al., Nature 539, 259, 2016 — critical atom number for 164Dy)
EXP_FIG2_EPS = np.array([1.9402, 1.9782, 2.0096, 2.0359, 2.0592, 2.0800, 2.0988])
EXP_FIG2_N = np.array([987.6, 788.7, 727.8, 663.9, 557.7, 599.0, 506.2])

# Fig. 4 (Böttcher et al., PRR 1, 033088, 2019 — critical atom number for 162Dy)
EXP_FIG4_AS = np.array(
    [80.059, 82.170, 84.150, 85.997, 85.997, 87.757, 89.428, 92.463, 95.103, 95.147,
     96.378, 97.610, 98.754, 98.842, 99.853, 100.909, 101.921, 101.965, 102.889, 104.780]
)
EXP_FIG4_N = np.array(
    [1004.2, 1194.5, 1566.2, 1566.2, 1676.0, 1911.0, 2124.3, 2785.2, 3777.5, 3243.6,
     4767.7, 5390.4, 6120.2, 5623.4, 6384.8, 6521.3, 7956.7, 8659.7, 9545.1, 11794.8]
)


def _trim_whitespace(img: Image.Image, pad: int = 8) -> Image.Image:
    bg = Image.new(img.mode, img.size, (255, 255, 255))
    diff = ImageChops.difference(img.convert("RGB"), bg.convert("RGB"))
    bbox = diff.getbbox()
    if bbox is None:
        return img
    x0 = max(0, bbox[0] - pad)
    y0 = max(0, bbox[1] - pad)
    x1 = min(img.width, bbox[2] + pad)
    y1 = min(img.height, bbox[3] + pad)
    return img.crop((x0, y0, x1, y1))


def render_original_webps() -> None:
    """Render all 6 original PDF figures from arXiv:2002.11298 to crisp WebP images."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    mapping = [
        ("numstat.pdf", "orig_2002_fig1.webp"),
        ("phnum.pdf", "orig_2002_fig2.webp"),
        ("denwid.pdf", "orig_2002_fig3.webp"),
        ("dy162.pdf", "orig_2002_fig4.webp"),
        ("squmodes.pdf", "orig_2002_fig5.webp"),
        ("wave.pdf", "orig_2002_fig6.webp"),
    ]
    tmp_dir = Path("/tmp/dip2002_orig_render")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for pdf_name, out_name in mapping:
        src = ORIG_SRC_DIR / pdf_name
        if not src.exists():
            print(f"[warn] Original PDF not found: {src}")
            continue
        prefix = tmp_dir / pdf_name.replace(".pdf", "")
        subprocess.run(
            ["pdftoppm", "-png", "-r", "220", "-singlefile", str(src), str(prefix)],
            check=True,
        )
        png_path = Path(f"{prefix}.png")
        img = _trim_whitespace(Image.open(png_path).convert("RGB"), pad=10)
        img.save(ASSETS_DIR / out_name, format="WEBP", quality=92, method=6)
    print(f"Rendered 6 original WebP panels into {ASSETS_DIR}")


def pdf_to_webp(pdf_path: Path, webp_path: Path, dpi: int = 220) -> None:
    """Convert a generated PDF figure to a crisp WebP image."""
    tmp_prefix = Path("/tmp") / f"repro_dip_{pdf_path.stem}"
    subprocess.run(
        ["pdftoppm", "-png", "-r", str(dpi), "-singlefile", str(pdf_path), str(tmp_prefix)],
        check=True,
    )
    png_path = Path(f"{tmp_prefix}.png")
    img = _trim_whitespace(Image.open(png_path).convert("RGB"), pad=10)
    img.save(webp_path, format="WEBP", quality=92, method=6)
    png_path.unlink(missing_ok=True)


def compute_all_datasets() -> dict[str, np.ndarray]:
    """Run all first-principles GST and eGPE calculations and cache results."""
    t_start = time.perf_counter()
    species164 = db.DipolarSpecies.dy164()
    species162 = db.DipolarSpecies.dy162(a_dd_aB=129.0)
    species162_egpe = db.DipolarSpecies.dy162(a_dd_aB=131.0)

    # ------------------------------------------------------------------
    # 1. High-resolution grid (Nr=16, Nz_half=22, R=0.65, Z=3.6) for Figs 1, 2(b,c), 6
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    grid_hi = db.CylindricalDipolarGrid.create(Nr=16, Nz_half=22, R_max=0.65, Z_max=3.6, m_max=0)
    # Near the squeezed-vacuum boundary and the SBG/droplet transition the coherent amplitude is soft and L-BFGS
    # crawls (Fig. 6 at eps_dd = 1.33 needs 468 steps), so every GST solver gets a 1000-step cap.
    solver_hi = db.make_dipolar_gst_solver(grid_hi, gtol=1e-4, max_steps=1000, memory=15)
    print(f"[1/5] Built high-res grid (D={grid_hi.D}) in {time.perf_counter() - t0:.2f}s")

    # Fig. 1: N* = 790. The paper's caption gives B = 6.624 G and no eps_dd; eps_dd = 2.10 is set by hand
    # here and no other value is computed or saved.
    t1 = time.perf_counter()
    eps_fig1 = 2.10
    sol_fig1, st_fig1 = db.solve_dipolar_gst(
        grid_hi, 790.0, species164.g0_from_eps_dd(eps_fig1), species164.c_dd, species164.g3,
        fc_init=0.88, sigma_r=0.075, sigma_z=0.80, compiled_solver=solver_hi,
    )
    obs_fig1 = db.dipolar_observables(grid_hi, st_fig1, species164, eps_fig1)
    n_pnd, p_gk = db.particle_number_distribution(st_fig1, convention="gerry_knight_eq7", n_fft=4096)
    _, p_exact = db.particle_number_distribution(st_fig1, convention="exact", n_fft=4096)
    _, p_orth = db.particle_number_distribution(st_fig1, convention="orthogonal", n_fft=4096)
    fig1_bin_centers = np.arange(300.0, 1550.0, 50.0)
    fig1_gk_binned = np.array([float(np.sum(p_gk[max(0, int(c) - 25) : int(c) + 25])) for c in fig1_bin_centers])
    fig1_exact_binned = np.array([float(np.sum(p_exact[max(0, int(c) - 25) : int(c) + 25])) for c in fig1_bin_centers])
    fig1_orth_binned = np.array([float(np.sum(p_orth[max(0, int(c) - 25) : int(c) + 25])) for c in fig1_bin_centers])
    print(
        f"  Fig 1 (N=790, eps={eps_fig1:.2f}, {time.perf_counter() - t1:.1f}s): "
        f"fc={obs_fig1['f_c']:.4f} (Nc={obs_fig1['N_c']:.1f}), sigma_Wick={obs_fig1['sigma_N_wick']:.1f}, "
        f"peak_GK={np.max(fig1_gk_binned):.3f}"
    )

    # Fig. 6: Density profiles at N = 700 for eps_dd = [2.08, 1.92, 1.67, 1.33]
    t6 = time.perf_counter()
    fig6_eps = np.array([2.08, 1.92, 1.67, 1.33])
    r_eval = np.linspace(0.0, 0.40, 201)
    z_eval = np.linspace(0.0, 3.00, 241)
    fig6_nc_r = np.zeros((4, len(r_eval)))
    fig6_ns_r = np.zeros((4, len(r_eval)))
    fig6_nc_z = np.zeros((4, len(z_eval)))
    fig6_ns_z = np.zeros((4, len(z_eval)))
    fig6_fc = np.zeros(4)
    fig6_npsm = np.zeros(4, dtype=np.int32)
    fig6_converged = np.zeros(4, dtype=bool)
    prev_st = None
    for idx, eps in enumerate(fig6_eps):
        g0 = species164.g0_from_eps_dd(float(eps))
        init_a = db.initial_gst_state(
            grid_hi, 700.0, fc_init=0.88 if eps > 2.0 else 0.35,
            sigma_r=0.075 if eps > 2.0 else 0.13, sigma_z=0.80 if eps > 2.0 else 1.2,
        )
        sol_a, st_a = db.solve_dipolar_gst(
            grid_hi, 700.0, g0, species164.c_dd, species164.g3, init=init_a, compiled_solver=solver_hi
        )
        sol, st = sol_a, st_a
        if prev_st is not None:
            sol_b, st_b = db.solve_dipolar_gst(
                grid_hi, 700.0, g0, species164.c_dd, species164.g3, init=prev_st, compiled_solver=solver_hi
            )
            if float(sol_b.objective) < float(sol_a.objective):
                sol, st = sol_b, st_b
        prev_st = st
        obs = db.dipolar_observables(grid_hi, st, species164, float(eps), r_profile=r_eval, z_profile=z_eval)
        fig6_nc_r[idx] = obs["nc_r"]
        fig6_ns_r[idx] = obs["ns_r"]
        fig6_nc_z[idx] = obs["nc_z"]
        fig6_ns_z[idx] = obs["ns_z"]
        fig6_fc[idx] = obs["f_c"]
        fig6_npsm[idx] = obs["npsm_count"]
        fig6_converged[idx] = sol.converged
        print(
            f"  Fig 6 eps={eps:.2f}: fc={obs['f_c']:.4f}, NPSM={obs['npsm_count']}, "
            f"nc(0)={obs['n_c0_m3']:.2e}, ns(0)={obs['n_s0_m3']:.2e}, max_ns_z={np.max(obs['ns_z']):.2e}"
        )
    print(f"  Fig 6 completed in {time.perf_counter() - t6:.1f}s")

    # Fig. 2(b, c): Dense 1D cuts at N=1000 (eps in [1.2, 2.4]) and eps=1.92 (N in [400, 1400])
    t2bc = time.perf_counter()
    cut_eps = np.concatenate([
        np.linspace(1.20, 1.72, 14, endpoint=False),
        np.linspace(1.72, 1.90, 10, endpoint=False),
        np.linspace(1.90, 2.40, 11),
    ])
    cut_eps_fc = np.zeros_like(cut_eps)
    cut_eps_ekin = np.zeros_like(cut_eps)
    cut_eps_e2b = np.zeros_like(cut_eps)
    cut_eps_e3b = np.zeros_like(cut_eps)
    cut_eps_etot = np.zeros_like(cut_eps)
    cut_eps_converged = np.zeros(cut_eps.shape, dtype=bool)
    # Sweep downward from 2.40 to 1.20 with warm start
    prev_st = None
    for i in range(len(cut_eps) - 1, -1, -1):
        eps = float(cut_eps[i])
        g0 = species164.g0_from_eps_dd(eps)
        sol, st = db.solve_dipolar_gst(
            grid_hi, 1000.0, g0, species164.c_dd, species164.g3,
            init=prev_st, fc_init=0.92, sigma_r=0.075, sigma_z=0.80, compiled_solver=solver_hi,
        )
        # Near transition, cross-check against fresh SBG seed
        if 1.70 <= eps <= 1.92:
            sol2, st2 = db.solve_dipolar_gst(
                grid_hi, 1000.0, g0, species164.c_dd, species164.g3,
                fc_init=0.45, sigma_r=0.11, sigma_z=1.0, compiled_solver=solver_hi,
            )
            if float(sol2.objective) < float(sol.objective):
                sol, st = sol2, st2
        prev_st = st
        obs = db.dipolar_observables(grid_hi, st, species164, eps)
        cut_eps_fc[i] = obs["f_c"]
        cut_eps_ekin[i] = obs["E_kin_per_N_K"]
        cut_eps_e2b[i] = obs["E_2B_per_N_K"]
        cut_eps_e3b[i] = obs["E_3B_per_N_K"]
        cut_eps_etot[i] = obs["E_tot"]
        cut_eps_converged[i] = sol.converged

    cut_N = np.concatenate([
        np.linspace(400.0, 740.0, 9, endpoint=False),
        np.linspace(740.0, 920.0, 10, endpoint=False),
        np.linspace(920.0, 1400.0, 10),
    ])
    cut_N_fc = np.zeros_like(cut_N)
    cut_N_converged = np.zeros(cut_N.shape, dtype=bool)
    prev_st = None
    g0_192 = species164.g0_from_eps_dd(1.92)
    for i in range(len(cut_N) - 1, -1, -1):
        Nv = float(cut_N[i])
        sol, st = db.solve_dipolar_gst(
            grid_hi, Nv, g0_192, species164.c_dd, species164.g3,
            init=prev_st, fc_init=0.90, sigma_r=0.08, sigma_z=0.85, compiled_solver=solver_hi,
        )
        if 740.0 <= Nv <= 920.0:
            sol2, st2 = db.solve_dipolar_gst(
                grid_hi, Nv, g0_192, species164.c_dd, species164.g3,
                fc_init=0.45, sigma_r=0.11, sigma_z=1.0, compiled_solver=solver_hi,
            )
            if float(sol2.objective) < float(sol.objective):
                sol, st = sol2, st2
        prev_st = st
        cut_N_fc[i] = float(st.coherent_fraction())
        cut_N_converged[i] = sol.converged
    print(f"[2/5] Fig 2(b, c) dense 1D cuts completed in {time.perf_counter() - t2bc:.1f}s")

    # ------------------------------------------------------------------
    # 2. 2D Phase Diagram Sweep (Figs 2a, 3a, 3b, 5) on (eps_dd, N)
    # ------------------------------------------------------------------
    t_pd = time.perf_counter()
    grid_pd = db.CylindricalDipolarGrid.create(Nr=14, Nz_half=18, R_max=0.68, Z_max=3.8, m_max=0)
    solver_pd = db.make_dipolar_gst_solver(grid_pd, gtol=2e-4, max_steps=1000, memory=15)
    pd_eps = np.linspace(1.20, 2.40, 21)
    pd_N = np.linspace(400.0, 1400.0, 15)
    nE, nN = len(pd_eps), len(pd_N)
    pd_fc = np.zeros((nN, nE))
    pd_Etot = np.zeros((nN, nE))
    pd_logn = np.zeros((nN, nE))
    pd_sigr = np.zeros((nN, nE))
    pd_npsm = np.zeros((nN, nE), dtype=np.int32)
    pd_converged = np.zeros((nN, nE), dtype=bool)

    # Sweep top-down in N and right-to-left in eps_dd for super-fast warm starts!
    top_row_states: list[db.DipolarGSTState | None] = [None] * nE
    for iN in range(nN - 1, -1, -1):
        Nv = float(pd_N[iN])
        prev_in_row = None
        for iE in range(nE - 1, -1, -1):
            eps = float(pd_eps[iE])
            g0 = species164.g0_from_eps_dd(eps)
            init_cand = prev_in_row if prev_in_row is not None else top_row_states[iE]
            sol, st = db.solve_dipolar_gst(
                grid_pd, Nv, g0, species164.c_dd, species164.g3,
                init=init_cand, fc_init=0.90, sigma_r=0.08, sigma_z=0.85, compiled_solver=solver_pd,
            )
            # Check alternative branch right near the transition to avoid hysteresis
            fc_val = float(st.coherent_fraction())
            if 0.55 <= fc_val <= 0.86:
                alt_fc = 0.45 if fc_val > 0.72 else 0.90
                sol2, st2 = db.solve_dipolar_gst(
                    grid_pd, Nv, g0, species164.c_dd, species164.g3,
                    fc_init=alt_fc, sigma_r=0.09, sigma_z=0.90, compiled_solver=solver_pd,
                )
                if float(sol2.objective) < float(sol.objective):
                    sol, st = sol2, st2
            prev_in_row = st
            top_row_states[iE] = st
            obs = db.dipolar_observables(grid_pd, st, species164, eps)
            pd_fc[iN, iE] = obs["f_c"]
            pd_Etot[iN, iE] = obs["E_tot"]
            pd_logn[iN, iE] = obs["log10_n_peak"]
            pd_sigr[iN, iE] = obs["sigma_rho_um"]
            pd_npsm[iN, iE] = obs["npsm_count"]
            pd_converged[iN, iE] = sol.converged
    print(f"[3/5] 2D phase diagram ({nN}x{nE}={nN*nE} pts) completed in {time.perf_counter() - t_pd:.1f}s")

    # ------------------------------------------------------------------
    # 3. Fig. 4: 162Dy Critical Atom Number (GST a_dd=129 a_B & eGPE a_dd=131 a_B)
    # ------------------------------------------------------------------
    t4 = time.perf_counter()
    # GST 162Dy on larger box covering droplets up to N ~ 12000
    grid_162_gst = db.CylindricalDipolarGrid.create(Nr=12, Nz_half=18, R_max=0.95, Z_max=7.2, m_max=0)
    solver_162_gst = db.make_dipolar_gst_solver(grid_162_gst, gtol=2e-4, max_steps=1000, memory=15)
    dy162_as_gst = np.array([80.0, 82.5, 85.0, 87.5, 90.0, 92.5, 95.0, 97.5, 100.0, 102.5, 105.0, 106.0])
    dy162_Nc_gst = np.zeros_like(dy162_as_gst)
    dy162_gst_converged = np.ones(dy162_as_gst.shape, dtype=bool)  # all solves of a bisection

    # Bracketed bisection on SBL transition (fc crosses 0.72) with continuation brackets!
    # At a_s=80 -> N ~ 1700; monotonically rises to ~12000 at a_s=106!
    prev_nc = 1700.0
    for idx, a_s in enumerate(dy162_as_gst):
        g0 = species162.g0_from_as_aB(float(a_s))
        lo = max(800.0, 0.72 * prev_nc)
        hi = min(16000.0, 1.55 * prev_nc)
        # Ensure bracket straddles fc = 0.72
        for _ in range(4):
            sol, st_hi = db.solve_dipolar_gst(
                grid_162_gst, hi, g0, species162.c_dd, species162.g3,
                fc_init=0.85, sigma_r=0.11, sigma_z=1.6, compiled_solver=solver_162_gst,
            )
            dy162_gst_converged[idx] &= bool(sol.converged)
            if float(st_hi.coherent_fraction()) > 0.72:
                break
            hi *= 1.35
        for _ in range(4):
            sol, st_lo = db.solve_dipolar_gst(
                grid_162_gst, lo, g0, species162.c_dd, species162.g3,
                fc_init=0.55, sigma_r=0.14, sigma_z=1.8, compiled_solver=solver_162_gst,
            )
            dy162_gst_converged[idx] &= bool(sol.converged)
            if float(st_lo.coherent_fraction()) < 0.72:
                break
            lo *= 0.75
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            sol, st_m = db.solve_dipolar_gst(
                grid_162_gst, mid, g0, species162.c_dd, species162.g3,
                fc_init=0.78, sigma_r=0.12, sigma_z=1.7, compiled_solver=solver_162_gst,
            )
            dy162_gst_converged[idx] &= bool(sol.converged)
            if float(st_m.coherent_fraction()) > 0.72:
                hi = mid
            else:
                lo = mid
        prev_nc = 0.5 * (lo + hi)
        dy162_Nc_gst[idx] = prev_nc
        print(f"  162Dy GST a_s={a_s:5.1f} a_B: Nc = {prev_nc:.0f}")
    print(f"[4/5] 162Dy GST critical curve completed in {time.perf_counter() - t4:.1f}s")

    # First-principles 2D cylindrical eGPE critical curve (a_dd = 131 a_B, exact Q5)
    t4e = time.perf_counter()
    grid_162_egpe = db.CylindricalDipolarGrid.create(Nr=22, Nz_half=34, R_max=2.8, Z_max=18.0, m_max=0)
    dy162_as_egpe = np.array([80.0, 82.5, 85.0, 87.5, 90.0, 92.5, 95.0, 97.5, 100.0, 101.5])
    dy162_Nc_egpe_mu = np.zeros_like(dy162_as_egpe)
    dy162_Nc_egpe_E0 = np.zeros_like(dy162_as_egpe)
    dy162_egpe_converged = np.ones(dy162_as_egpe.shape, dtype=bool)

    # Compile a reusable eGPE solver on grid_162_egpe
    c_lhy_base = 1.0 / ((2.0 * jnp.pi * grid_162_egpe.W) ** 1.5)
    K_egpe = grid_162_egpe.K_e[0]
    Uc_egpe = grid_162_egpe.U_c
    Udd_egpe = grid_162_egpe.U_dd_e[0]

    def _egpe_loss(p_raw, Nv, g0, cdd, gqf):
        p = p_raw * jnp.sqrt(Nv / jnp.maximum(jnp.dot(p_raw, p_raw), 1e-30))
        p2 = p ** 2
        Ek = jnp.einsum("i,ij,j->", p, K_egpe, p)
        E2 = 0.5 * jnp.dot(p2, (g0 * Uc_egpe + cdd * Udd_egpe) @ p2)
        El = 0.4 * gqf * jnp.sum(c_lhy_base * (p2 ** 2.5))
        return Ek + E2 + El

    solve_egpe_jit = jax.jit(
        lambda p0, Nv, g0, cdd, gqf: ng.minimizers.lbfgs(_egpe_loss, p0, Nv, g0, cdd, gqf, gtol=1e-6, max_steps=500, memory=15)
    )
    psi0_egpe = db.initial_gst_state(grid_162_egpe, 1.0, fc_init=1.0, sigma_r=0.45, sigma_z=4.0).phi
    W_egpe = np.asarray(grid_162_egpe.W)

    for idx, a_s in enumerate(dy162_as_egpe):
        eps = species162_egpe.eps_dd_from_as_aB(float(a_s))
        a_s_um = float(a_s) * db.BOHR_RADIUS_SI / species162_egpe.length_unit_m
        g0 = 4.0 * np.pi * a_s_um
        gamma_qf = (32.0 / 3.0) * g0 * np.sqrt((a_s_um ** 3) / np.pi) * db.dipolar_lhy_q5(eps, exact_integral=True)

        # Bisect for localized droplet existence (mu < 0) and globally bound (E < 0)
        lo_m, hi_m = 1200.0, 18000.0
        for _ in range(11):
            mid = 0.5 * (lo_m + hi_m)
            sol = solve_egpe_jit(psi0_egpe * np.sqrt(mid), mid, g0, species162_egpe.c_dd, gamma_qf)
            dy162_egpe_converged[idx] &= bool(sol.converged)
            p = sol.value * jnp.sqrt(mid / jnp.maximum(jnp.dot(sol.value, sol.value), 1e-30))
            Et, mu = db.egpe_energy_and_mu(grid_162_egpe, p, g0, species162_egpe.c_dd, gamma_qf)
            n2d = (np.asarray(p) ** 2 / (2.0 * np.pi * W_egpe)).reshape(grid_162_egpe.Nr, grid_162_egpe.Nz_half)
            is_loc = (float(np.max(n2d[:, -2:])) < 0.05 * float(np.max(n2d))) and (float(mu) < 0.0)
            if is_loc:
                hi_m = mid
            else:
                lo_m = mid
        dy162_Nc_egpe_mu[idx] = 0.5 * (lo_m + hi_m)

        lo_e, hi_e = dy162_Nc_egpe_mu[idx], 22000.0
        for _ in range(10):
            mid = 0.5 * (lo_e + hi_e)
            sol = solve_egpe_jit(psi0_egpe * np.sqrt(mid), mid, g0, species162_egpe.c_dd, gamma_qf)
            dy162_egpe_converged[idx] &= bool(sol.converged)
            if float(sol.objective) < 0.0:
                hi_e = mid
            else:
                lo_e = mid
        dy162_Nc_egpe_E0[idx] = 0.5 * (lo_e + hi_e)
        print(
            f"  162Dy eGPE a_s={a_s:5.1f} a_B: Nc(mu<0)={dy162_Nc_egpe_mu[idx]:.0f}, "
            f"Nc(E<0)={dy162_Nc_egpe_E0[idx]:.0f}"
        )
    print(f"[5/5] 162Dy eGPE critical curve completed in {time.perf_counter() - t4e:.1f}s")

    compute_s = time.perf_counter() - t_start
    data = {
        "fig1_eps": np.array(eps_fig1),
        "fig1_fc": np.array(obs_fig1["f_c"]),
        "fig1_Nc": np.array(obs_fig1["N_c"]),
        "fig1_sigma_wick": np.array(obs_fig1["sigma_N_wick"]),
        "fig1_bin_centers": fig1_bin_centers,
        "fig1_gk_binned": fig1_gk_binned,
        "fig1_exact_binned": fig1_exact_binned,
        "fig1_orth_binned": fig1_orth_binned,
        "fig1_converged": np.array(sol_fig1.converged),
        "cut_eps": cut_eps,
        "cut_eps_converged": cut_eps_converged,
        "cut_eps_fc": cut_eps_fc,
        "cut_eps_ekin": cut_eps_ekin,
        "cut_eps_e2b": cut_eps_e2b,
        "cut_eps_e3b": cut_eps_e3b,
        "cut_eps_etot": cut_eps_etot,
        "cut_N": cut_N,
        "cut_N_fc": cut_N_fc,
        "cut_N_converged": cut_N_converged,
        "pd_eps": pd_eps,
        "pd_N": pd_N,
        "pd_fc": pd_fc,
        "pd_Etot": pd_Etot,
        "pd_logn": pd_logn,
        "pd_sigr": pd_sigr,
        "pd_npsm": pd_npsm,
        "pd_converged": pd_converged,
        "dy162_as_gst": dy162_as_gst,
        "dy162_Nc_gst": dy162_Nc_gst,
        "dy162_gst_converged": dy162_gst_converged,
        "dy162_as_egpe": dy162_as_egpe,
        "dy162_Nc_egpe_mu": dy162_Nc_egpe_mu,
        "dy162_Nc_egpe_E0": dy162_Nc_egpe_E0,
        "dy162_egpe_converged": dy162_egpe_converged,
        "fig6_eps": fig6_eps,
        "fig6_r": r_eval,
        "fig6_z": z_eval,
        "fig6_nc_r": fig6_nc_r,
        "fig6_ns_r": fig6_ns_r,
        "fig6_nc_z": fig6_nc_z,
        "fig6_ns_z": fig6_ns_z,
        "fig6_fc": fig6_fc,
        "fig6_npsm": fig6_npsm,
        "fig6_converged": fig6_converged,
        "compute_s": np.array(compute_s),
    }
    write_arrays(CACHE_PATH, data, CACHE_DIMS)

    # Export key summary CSVs for reproducibility audits
    with open(BENCH_DIR / "dy162_critical_number.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["a_s_aB", "N_crit_GST_129aB", "converged"])
        for a_s, nc, converged in zip(dy162_as_gst, dy162_Nc_gst, dy162_gst_converged):
            w.writerow([f"{a_s:.2f}", f"{nc:.1f}", bool(converged)])
    with open(BENCH_DIR / "fig6_peak_densities.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["eps_dd", "f_c", "NPSM", "nc_0_m3", "ns_0_m3", "max_ns_z_m3", "converged"])
        for idx, eps in enumerate(fig6_eps):
            w.writerow([
                f"{eps:.2f}",
                f"{fig6_fc[idx]:.4f}",
                int(fig6_npsm[idx]),
                f"{fig6_nc_r[idx, 0]:.4e}",
                f"{fig6_ns_r[idx, 0]:.4e}",
                f"{np.max(fig6_ns_z[idx]):.4e}",
                bool(fig6_converged[idx]),
            ])

    print(f"Total compute time: {compute_s:.1f}s (cached to {CACHE_PATH})")
    return data


def _extract_boundaries(pd_eps: np.ndarray, pd_N: np.ndarray, pd_Etot: np.ndarray, pd_fc: np.ndarray):
    """Extract smooth EG (E=0), Z2 (fc=0.015), and SBL (fc=0.73) boundary curves vs N."""
    eg_eps, z2_eps, sbl_eps = [], [], []
    for iN in range(len(pd_N)):
        # EG boundary: E_tot crosses 0
        E_row = pd_Etot[iN]
        idx_eg = np.where(E_row < 0.0)[0]
        if idx_eg.size > 0 and idx_eg[0] > 0:
            k = int(idx_eg[0])
            t = (0.0 - E_row[k - 1]) / (E_row[k] - E_row[k - 1])
            eg_eps.append(pd_eps[k - 1] + t * (pd_eps[k] - pd_eps[k - 1]))
        else:
            eg_eps.append(np.nan)
        # Z2 third-order boundary: fc crosses 0.02
        fc_row = pd_fc[iN]
        idx_z2 = np.where(fc_row > 0.02)[0]
        if idx_z2.size > 0 and idx_z2[0] > 0:
            k = int(idx_z2[0])
            t = (0.02 - fc_row[k - 1]) / max(fc_row[k] - fc_row[k - 1], 1e-12)
            z2_eps.append(pd_eps[k - 1] + t * (pd_eps[k] - pd_eps[k - 1]))
        else:
            z2_eps.append(np.nan)
        # SBL first-order boundary: steepest jump / fc crosses 0.72
        idx_sbl = np.where(fc_row > 0.72)[0]
        if idx_sbl.size > 0 and idx_sbl[0] > 0:
            k = int(idx_sbl[0])
            t = (0.72 - fc_row[k - 1]) / max(fc_row[k] - fc_row[k - 1], 1e-12)
            sbl_eps.append(pd_eps[k - 1] + t * (pd_eps[k] - pd_eps[k - 1]))
        else:
            sbl_eps.append(np.nan)
    return np.array(eg_eps), np.array(z2_eps), np.array(sbl_eps)


def plot_all_figures(data: dict[str, np.ndarray]) -> float:
    """Plot all 6 matched-layout figures into benchmarks/dipolar_bec/ and docs/assets/."""
    t_plot = time.perf_counter()
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    pd_eps = data["pd_eps"]
    pd_N = data["pd_N"]
    pd_fc = data["pd_fc"]
    pd_Etot = data["pd_Etot"]
    pd_logn = data["pd_logn"]
    pd_sigr = data["pd_sigr"]
    pd_npsm = data["pd_npsm"]
    eg_eps, _, _ = _extract_boundaries(pd_eps, pd_N, pd_Etot, pd_fc)

    with ng.plotting.style():
        # ------------------------------------------------------------------
        # Fig. 1: Particle Number Distribution (matched to numstat.pdf)
        # ------------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(5.4, 4.1))
        ax.bar(
            EXP_FIG1_BINS, EXP_FIG1_COUNTS, width=38.0,
            color="#0072BD", edgecolor="black", linewidth=0.8, alpha=0.92,
            label="Experiment (Schmitt et al.)", zorder=2,
        )
        ax.plot(
            data["fig1_bin_centers"], data["fig1_gk_binned"],
            "^", color="#E60000", markersize=7.5, linestyle="none",
            label=r"GST Eq. (7) (GK $-\xi$ sign)", zorder=4,
        )
        ax.plot(
            data["fig1_bin_centers"], data["fig1_exact_binned"],
            "--", color="#222222", linewidth=1.6,
            label=rf"GST exact Eq. (6) ($\sigma_N={float(data['fig1_sigma_wick']):.0f}$)", zorder=3,
        )
        ax.set_xlim(300, 1500)
        ax.set_ylim(0.0, 0.40)
        ax.set_xticks([300, 600, 900, 1200, 1500])
        ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
        ax.set_xlabel("Atom number")
        ax.set_ylabel("Relative counts (bin prob.)")
        ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.5)
        p1 = BENCH_DIR / "repro_2002_fig1.pdf"
        ng.plotting.savepdf(fig, p1)
        plt.close(fig)
        pdf_to_webp(p1, ASSETS_DIR / "repro_2002_fig1.webp")

        # ------------------------------------------------------------------
        # Fig. 2: Phase diagram + dual cuts + energy components (matched to phnum.pdf)
        # ------------------------------------------------------------------
        fig = plt.figure(figsize=(6.4, 5.5), layout="constrained")
        gs = GridSpec(2, 2, figure=fig, height_ratios=[1.25, 1.0])
        ax_a = fig.add_subplot(gs[0, :])
        ax_b = fig.add_subplot(gs[1, 0])
        ax_c = fig.add_subplot(gs[1, 1])

        cmap_jet = plt.get_cmap("jet").copy()
        mesh = ax_a.pcolormesh(
            pd_eps, pd_N, pd_fc, cmap=cmap_jet, shading="gouraud", vmin=0.0, vmax=1.0
        )
        # Smooth white EG mask left of the E_tot = 0 contour (zero staircase!)
        valid_eg = ~np.isnan(eg_eps)
        if np.any(valid_eg):
            eg_x = np.concatenate([[1.20], eg_eps[valid_eg], [1.20]])
            eg_y = np.concatenate([[pd_N[valid_eg][0]], pd_N[valid_eg], [pd_N[valid_eg][-1]]])
            ax_a.fill(eg_x, eg_y, color="white", zorder=3)
            ax_a.plot(eg_eps[valid_eg], pd_N[valid_eg], "-.", color="white", linewidth=1.2, zorder=4)
        ax_a.contour(pd_eps, pd_N, pd_fc, levels=[0.015], colors="white", linestyles=":", linewidths=2.2, zorder=4)
        ax_a.contour(pd_eps, pd_N, pd_fc, levels=[0.73], colors="black", linestyles="--", linewidths=2.2, zorder=5)
        ax_a.plot(
            EXP_FIG2_EPS, EXP_FIG2_N, "^",
            markerfacecolor="white", markeredgecolor="black", markersize=7.0, markeredgewidth=1.1, zorder=6,
        )
        ax_a.text(1.22, 470, "EG", color="black", fontsize=11, fontweight="bold", zorder=7)
        ax_a.text(1.52, 780, "SBG", color="black", fontsize=11, fontweight="bold", zorder=7)
        ax_a.text(2.11, 1080, "SBL", color="white", fontsize=11, fontweight="bold", zorder=7)
        ax_a.text(2.30, 1270, "(a)", color="white", fontsize=11, fontweight="bold", zorder=7)
        ax_a.set_xlim(1.2, 2.4)
        ax_a.set_ylim(400, 1400)
        ax_a.set_xticks([1.2, 1.5, 1.8, 2.1, 2.4])
        ax_a.set_yticks([400, 600, 800, 1000, 1200, 1400])
        ax_a.set_xlabel(r"$\varepsilon_{\mathrm{dd}}$")
        ax_a.set_ylabel(r"$N$")
        cbar = fig.colorbar(mesh, ax=ax_a, pad=0.025, fraction=0.042)
        cbar.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

        # Panel (b): Dual-axis f_c cuts
        ln1 = ax_b.plot(data["cut_eps"], data["cut_eps_fc"], "-", color="#E60000", linewidth=1.6, label=r"$N=1000$")
        ax_b.set_xlim(1.2, 2.4)
        ax_b.set_ylim(0.0, 1.0)
        ax_b.set_xticks([1.2, 1.5, 1.8, 2.1, 2.4])
        ax_b.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax_b.set_xlabel(r"$\varepsilon_{\mathrm{dd}}$", color="#E60000")
        ax_b.tick_params(axis="x", colors="#E60000")
        ax_b.set_ylabel(r"$f_c$")
        ax_b_top = ax_b.twiny()
        ln2 = ax_b_top.plot(data["cut_N"], data["cut_N_fc"], "--", color="#0033CC", linewidth=1.6, label=r"$\varepsilon_{\mathrm{dd}}=1.92$")
        ax_b_top.set_xlim(400, 1400)
        ax_b_top.set_xticks([400, 600, 800, 1000, 1200, 1400])
        ax_b_top.set_xlabel(r"$N$", color="#0033CC")
        ax_b_top.tick_params(axis="x", colors="#0033CC")
        lns = ln1 + ln2
        ax_b.legend(lns, [l.get_label() for l in lns], loc="lower right", frameon=False, fontsize=8.5)
        ax_b.text(1.26, 0.86, "(b)", fontsize=10.5)

        # Panel (c): Energy components per atom (in K, with 10^-6 multiplier)
        scale_uK = 1e6
        ax_c.plot(data["cut_eps"], data["cut_eps_ekin"] * scale_uK, "-", color="#0033CC", linewidth=1.6, label=r"$E_{\mathrm{kin}}$")
        ax_c.plot(data["cut_eps"], np.abs(data["cut_eps_e2b"]) * scale_uK, "--", color="#E60000", linewidth=1.6, label=r"$|E_{2B}|$")
        ax_c.plot(data["cut_eps"], data["cut_eps_e3b"] * scale_uK, "-.", color="black", linewidth=1.6, label=r"$E_{3B}$")
        ax_c.set_xlim(1.2, 2.4)
        ax_c.set_ylim(0.0, 2.0)
        ax_c.set_xticks([1.2, 1.5, 1.8, 2.1, 2.4])
        ax_c.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
        ax_c.set_xlabel(r"$\varepsilon_{\mathrm{dd}}$")
        ax_c.set_ylabel(r"Energy / $N$ (K)")
        ax_c.text(1.22, 2.05, r"$\times 10^{-6}$", fontsize=8.5)
        ax_c.legend(loc="center left", bbox_to_anchor=(0.04, 0.50), frameon=False, fontsize=8.5)
        ax_c.text(1.26, 1.72, "(c)", fontsize=10.5)

        p2 = BENCH_DIR / "repro_2002_fig2.pdf"
        ng.plotting.savepdf(fig, p2)
        plt.close(fig)
        pdf_to_webp(p2, ASSETS_DIR / "repro_2002_fig2.webp")

        # ------------------------------------------------------------------
        # Fig. 3: Peak density log10(n_peak) and radial width sigma_rho (matched to denwid.pdf)
        # ------------------------------------------------------------------
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.8, 5.4), sharex=False, layout="constrained")

        m1 = ax1.pcolormesh(pd_eps, pd_N, pd_logn, cmap=cmap_jet, shading="gouraud", vmin=21.1, vmax=22.7)
        if np.any(valid_eg):
            ax1.fill(eg_x, eg_y, color="white", zorder=3)
        ax1.contour(pd_eps, pd_N, pd_fc, levels=[0.015], colors="black", linestyles=":", linewidths=2.2, zorder=4)
        ax1.contour(pd_eps, pd_N, pd_fc, levels=[0.73], colors="white", linestyles="--", linewidths=2.2, zorder=5)
        ax1.text(2.30, 1260, "(a)", color="white", fontsize=11, fontweight="bold", zorder=6)
        ax1.set_xlim(1.2, 2.4)
        ax1.set_ylim(400, 1400)
        ax1.set_xticks([1.2, 1.5, 1.8, 2.1, 2.4])
        ax1.set_yticks([400, 600, 800, 1000, 1200, 1400])
        ax1.set_xlabel(r"$\varepsilon_{\mathrm{dd}}$")
        ax1.set_ylabel(r"$N$")
        c1 = fig.colorbar(m1, ax=ax1, pad=0.03, fraction=0.045)
        c1.set_ticks([21.5, 22.0, 22.5])
        c1.set_label(r"$\log_{10}(n_{\mathrm{peak}}/\mathrm{m}^{-3})$", fontsize=9)

        m2 = ax2.pcolormesh(pd_eps, pd_N, pd_sigr, cmap=cmap_jet, shading="gouraud", vmin=0.085, vmax=0.27)
        if np.any(valid_eg):
            ax2.fill(eg_x, eg_y, color="white", zorder=3)
        ax2.contour(pd_eps, pd_N, pd_fc, levels=[0.015], colors="black", linestyles=":", linewidths=2.2, zorder=4)
        ax2.contour(pd_eps, pd_N, pd_fc, levels=[0.73], colors="white", linestyles="--", linewidths=2.2, zorder=5)
        ax2.text(2.30, 1260, "(b)", color="white", fontsize=11, fontweight="bold", zorder=6)
        ax2.set_xlim(1.2, 2.4)
        ax2.set_ylim(400, 1400)
        ax2.set_xticks([1.2, 1.5, 1.8, 2.1, 2.4])
        ax2.set_yticks([400, 600, 800, 1000, 1200, 1400])
        ax2.set_xlabel(r"$\varepsilon_{\mathrm{dd}}$")
        ax2.set_ylabel(r"$N$")
        c2 = fig.colorbar(m2, ax=ax2, pad=0.03, fraction=0.045)
        c2.set_ticks([0.10, 0.15, 0.20, 0.25])
        c2.set_label(r"$\sigma_\rho\;(\mu\mathrm{m})$", fontsize=9)

        p3 = BENCH_DIR / "repro_2002_fig3.pdf"
        ng.plotting.savepdf(fig, p3)
        plt.close(fig)
        pdf_to_webp(p3, ASSETS_DIR / "repro_2002_fig3.webp")

        # ------------------------------------------------------------------
        # Fig. 4: 162Dy Critical Atom Number (matched to dy162.pdf)
        # ------------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(5.6, 4.1))
        ax.plot(
            EXP_FIG4_AS, EXP_FIG4_N, "^", color="black", markersize=6.8, linestyle="none",
            label=r"$^{162}\mathrm{Dy},\;a_{\mathrm{bg}}=140(7)\,a_B$", zorder=4,
        )
        ax.plot(
            data["dy162_as_gst"], data["dy162_Nc_gst"], "-", color="#D95319", linewidth=2.2,
            label=r"GST, $a_{\mathrm{dd}}=129\,a_B$", zorder=3,
        )
        # Plot first-principles eGPE E=0 self-bound and mu<0 metastable bounds
        ax.plot(
            data["dy162_as_egpe"], data["dy162_Nc_egpe_E0"], "--", color="#0033FF", linewidth=2.0,
            label=r"eGPE ($E=0$), $a_{\mathrm{dd}}=131\,a_B$", zorder=2,
        )
        ax.plot(
            data["dy162_as_egpe"], data["dy162_Nc_egpe_mu"], ":", color="#0077CC", linewidth=1.6,
            label=r"eGPE ($\mu=0$), $a_{\mathrm{dd}}=131\,a_B$", zorder=2,
        )
        ax.set_xlim(80, 110)
        ax.set_ylim(0, 12000)
        ax.set_xticks([80, 90, 100, 110])
        ax.set_yticks([0, 2000, 4000, 6000, 8000, 10000, 12000])
        ax.set_xlabel(r"$a_s$ (units of $a_B$)")
        ax.set_ylabel(r"$N$")
        ax.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#666666", fontsize=8.5)
        p4 = BENCH_DIR / "repro_2002_fig4.pdf"
        ng.plotting.savepdf(fig, p4)
        plt.close(fig)
        pdf_to_webp(p4, ASSETS_DIR / "repro_2002_fig4.webp")

        # ------------------------------------------------------------------
        # Fig. 5: Contour plot of NPSMs (matched to squmodes.pdf)
        # ------------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(6.2, 3.1))
        nmax = max(int(np.max(pd_npsm)), 10)
        levels = np.arange(1, nmax + 2) - 0.5
        cf = ax.contourf(pd_eps, pd_N, pd_npsm, levels=levels, cmap="jet")
        ax.contour(pd_eps, pd_N, pd_npsm, levels=levels, colors="black", linewidths=0.65)
        ax.set_xlim(1.2, 2.4)
        ax.set_ylim(400, 1400)
        ax.set_xticks([1.2, 1.5, 1.8, 2.1, 2.4])
        ax.set_yticks([400, 600, 800, 1000, 1200, 1400])
        ax.set_xlabel(r"$\varepsilon_{\mathrm{dd}}$")
        ax.set_ylabel(r"$N$")
        c5 = fig.colorbar(cf, ax=ax, pad=0.025, fraction=0.045)
        ticks5 = [t for t in [1, 4, 8, 12, 16] if t <= nmax + 1]
        if nmax not in ticks5:
            ticks5.append(nmax)
        c5.set_ticks(sorted(set(ticks5)))
        c5.set_label("NPSMs", fontsize=9)
        p5 = BENCH_DIR / "repro_2002_fig5.pdf"
        ng.plotting.savepdf(fig, p5)
        plt.close(fig)
        pdf_to_webp(p5, ASSETS_DIR / "repro_2002_fig5.webp")

        # ------------------------------------------------------------------
        # Fig. 6: Density profiles at N=700 (matched to wave.pdf)
        # ------------------------------------------------------------------
        fig, axs = plt.subplots(2, 2, figsize=(6.2, 5.3), layout="constrained")
        styles = [
            ("-", "#0072BD", "2.08"),
            ("--", "#D95319", "1.92"),
            ("-.", "#EDB120", "1.67"),
            (":", "#7E2F8E", "1.33"),
        ]
        r_ev = data["fig6_r"]
        z_ev = data["fig6_z"]

        for idx, (ls, col, lbl) in enumerate(styles):
            axs[0, 0].plot(r_ev, data["fig6_nc_r"][idx] / 1e22, linestyle=ls, color=col, linewidth=1.7, label=lbl)
            axs[0, 1].plot(z_ev, data["fig6_nc_z"][idx] / 1e22, linestyle=ls, color=col, linewidth=1.7)
            axs[1, 0].plot(r_ev, data["fig6_ns_r"][idx] / 1e21, linestyle=ls, color=col, linewidth=1.7)
            axs[1, 1].plot(z_ev, data["fig6_ns_z"][idx] / 1e21, linestyle=ls, color=col, linewidth=1.7)

        axs[0, 0].set_xlim(0.0, 0.2)
        axs[0, 0].set_ylim(0.0, 5.0)
        axs[0, 0].set_xticks([0.0, 0.05, 0.1, 0.15, 0.2])
        axs[0, 0].set_xlabel(r"$\rho\;(\mu\mathrm{m})$")
        axs[0, 0].set_ylabel(r"$n_c(\rho, 0)\;(\mathrm{m}^{-3})$")
        axs[0, 0].text(0.002, 5.18, r"$\times 10^{22}$", fontsize=8.5)
        axs[0, 0].text(0.172, 4.35, "(a)", fontsize=10.5)
        axs[0, 0].legend(loc="center right", bbox_to_anchor=(0.95, 0.52), frameon=False, fontsize=9)

        axs[0, 1].set_xlim(0.0, 2.0)
        axs[0, 1].set_ylim(0.0, 5.0)
        axs[0, 1].set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
        axs[0, 1].set_xlabel(r"$z\;(\mu\mathrm{m})$")
        axs[0, 1].set_ylabel(r"$n_c(0, z)\;(\mathrm{m}^{-3})$")
        axs[0, 1].text(0.02, 5.18, r"$\times 10^{22}$", fontsize=8.5)
        axs[0, 1].text(1.72, 4.35, "(b)", fontsize=10.5)

        axs[1, 0].set_xlim(0.0, 0.4)
        axs[1, 0].set_ylim(0.0, 5.0)
        axs[1, 0].set_xticks([0.0, 0.1, 0.2, 0.3, 0.4])
        axs[1, 0].set_xlabel(r"$\rho\;(\mu\mathrm{m})$")
        axs[1, 0].set_ylabel(r"$n_s(\rho, 0)\;(\mathrm{m}^{-3})$")
        axs[1, 0].text(0.004, 5.18, r"$\times 10^{21}$", fontsize=8.5)
        axs[1, 0].text(0.345, 4.35, "(c)", fontsize=10.5)

        axs[1, 1].set_xlim(0.0, 3.0)
        axs[1, 1].set_ylim(0.0, 5.0)
        axs[1, 1].set_xticks([0.0, 1.0, 2.0, 3.0])
        axs[1, 1].set_xlabel(r"$z\;(\mu\mathrm{m})$")
        axs[1, 1].set_ylabel(r"$n_s(0, z)\;(\mathrm{m}^{-3})$")
        axs[1, 1].text(0.03, 5.18, r"$\times 10^{21}$", fontsize=8.5)
        axs[1, 1].text(2.60, 4.35, "(d)", fontsize=10.5)

        p6 = BENCH_DIR / "repro_2002_fig6.pdf"
        ng.plotting.savepdf(fig, p6)
        plt.close(fig)
        pdf_to_webp(p6, ASSETS_DIR / "repro_2002_fig6.webp")

    plot_s = time.perf_counter() - t_plot
    print(f"Plotted and exported all 6 reproduced PDF+WebP figures in {plot_s:.1f}s")
    return plot_s


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce all 6 figures of arXiv:2002.11298.")
    parser.add_argument("--plot-only", action="store_true", help="Skip compute and re-plot from the cached NetCDF file.")
    args = parser.parse_args()

    with jax.enable_x64():
        if args.plot_only and CACHE_PATH.exists():
            data = read_arrays(CACHE_PATH, as_dict=True)
            compute_s = float(data["compute_s"])
            print(f"Loaded cached dataset from {CACHE_PATH} (recorded compute_s={compute_s:.1f}s)")
        else:
            data = compute_all_datasets()
            compute_s = float(data["compute_s"])

        render_original_webps()
        plot_s = plot_all_figures(data)

    timing = {
        "compute_s": round(compute_s, 2),
        "plot_s": round(plot_s, 2),
        "total_s": round(compute_s + plot_s, 2),
    }
    META_PATH.write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
    print(f"Done! Timing summary: {timing}")


if __name__ == "__main__":
    main()
