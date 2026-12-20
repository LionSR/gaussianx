"""Reproduce Shi, He, Liu & Zhang (arXiv:2308.06700, NJP 25, 093049, 2023).

Computes all 6 numerical figures (Figs. 1–6) for the 1D and 2D attractive and
particle–hole-dual repulsive Fermi–Hubbard models. Figures distinguish local results and published references.

- Stage 1 (Fig. 1): Two-body binding energy from Eq. (23) (2D uses a 256 by 256 mesh) vs.
  fixed-density FGS on 1D L = 20, 40, 60 and 2D L = 4, 6, 8, 10 (with zoom insets
  and real-space Riemannian cross-checks).
- Stage 2 (Figs. 2–3): 1D spin-balanced ground-state energy per site, systematic
  error, and double occupancy for rho = 1/4, 1/2 across L = 20, 40, 60 vs. exact
  finite-L Lieb–Wu Bethe ansatz.
- Stage 3 (Figs. 4–5): 2D spin-balanced ground-state energy per site and double
  occupancy for rho = 1/4, 1/2 across L = 4, 6, 8, 10, with the double occupancy
  against published projector Monte Carlo values, plus Fig. 5(c) L = 10 sweep over rho = 0.05..0.40
  against the published Gaussian values. The L = 10 error
  uses the energy curves of Fig. 4(a,b), independently of Fig. 4(c,d).
- Stage 4 (Fig. 6): Spin-imbalanced attractive Hubbard model (rho_dn = 1 - rho_up)
  in 1D (L = 40, 60) and 2D (L = 10) via partial particle–hole duality, comparing
  spin-mixed and collinear orbitals in the repulsive frame with exact 1D Bethe energies.

Usage:
  python benchmarks/hubbard_fgs/reproduce_2308_06700.py            # run missing stages + plot
  python benchmarks/hubbard_fgs/reproduce_2308_06700.py --force    # recompute all stages
  python benchmarks/hubbard_fgs/reproduce_2308_06700.py --plot-only
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib.gridspec import GridSpec
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from gaussianx import plotting
from gaussianx.models import hubbard_fgs as hf
from gaussianx.experiment import write_rows

if __package__:
    from .compare_2308_06700 import compare, error_vs_publication, load_stage, published, save_stage
else:
    from compare_2308_06700 import compare, error_vs_publication, load_stage, published, save_stage

OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = OUT_DIR / "data_2308"
PDF_DIR = OUT_DIR / "figs_2308"
WEB_DIR = OUT_DIR.parents[1] / "docs" / "assets" / "benchmarks" / "shi_2023_hubbard_fgs"

U_INT_GRID = np.arange(-12, 1, dtype=np.float64)

# ---------------------------------------------------------------------------
# Stage 1: Two-body binding energy (Fig. 1)
# ---------------------------------------------------------------------------


def compute_stage1_two_body(force: bool = False) -> dict[str, np.ndarray]:
    cache = DATA_DIR / "stage1_two_body.nc"
    if not force and (cache.exists() or cache.with_suffix(".npz").exists()):
        return load_stage(cache)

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
    save_stage(cache, out)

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
    write_rows(
        OUT_DIR / "2308_06700_fig1_two_body.csv",
        rows,
        ["U", "Eb_1D_exact", "Eb_1D_L20", "Eb_1D_L40", "Eb_1D_L60", "Eb_2D_mesh256", "Eb_2D_L4", "Eb_2D_L6", "Eb_2D_L8", "Eb_2D_L10"],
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
# Stage 2: 1D balanced energy, double occupancy, exact finite-L BA (Figs. 2-3)
# ---------------------------------------------------------------------------


def compute_stage2_1d(force: bool = False) -> dict[str, np.ndarray]:
    cache = DATA_DIR / "stage2_1d.nc"
    if not force and (cache.exists() or cache.with_suffix(".npz").exists()):
        return load_stage(cache)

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

    dt = time.perf_counter() - t0
    out["wall_s"] = np.array([dt])
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    save_stage(cache, out)

    write_rows(
        OUT_DIR / "2308_06700_fig2_3_1d.csv",
        csv_rows,
        ["rho", "L", "U", "E_GS_per_site", "E_BA_per_site", "rel_err_pct", "d_GS", "d_BA", "Cp_GS"],
    )
    print(
        f"[Stage 2] 1D FGS + exact BA done in {dt:.2f}s | "
        f"max err L=60 rho=1/4: {100*out['err_qtr_L60'].max():.2f}%, "
        f"rho=1/2: {100*out['err_half_L60'].max():.2f}%",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Stage 3: 2D balanced energy, double occupancy, and the scan in filling (Figs. 4-5)
# ---------------------------------------------------------------------------


def compute_stage3_2d(force: bool = False) -> dict[str, np.ndarray]:
    cache = DATA_DIR / "stage3_2d.nc"
    if not force and (cache.exists() or cache.with_suffix(".npz").exists()):
        return load_stage(cache)

    t0 = time.perf_counter()
    out: dict[str, np.ndarray] = {"U": U_INT_GRID}
    csv_rows: list[list[object]] = []

    paper = published()
    with jax.enable_x64():
        for rho, rkey, rtag in [(0.25, "0.25", "qtr"), (0.50, "0.50", "half")]:
            for L in (4, 6, 8, 10):
                e_gs = np.zeros_like(U_INT_GRID)
                d_gs = np.zeros_like(U_INT_GRID)
                for idx, u in enumerate(U_INT_GRID):
                    res = hf.solve_balanced_hubbard_fgs((L, L), rho=rho, U=float(u), method="bcs")
                    e_gs[idx] = float(res.observables.energy_per_site)
                    d_gs[idx] = float(res.observables.double_occupancy)
                u_ref, d_qmc, _ = paper["5a" if rho == 0.25 else "5b", "QMC", L, rho]
                np.testing.assert_array_equal(u_ref, U_INT_GRID)

                out[f"e_gs_{rtag}_L{L}"] = e_gs
                out[f"d_gs_{rtag}_L{L}"] = d_gs
                out[f"d_qmc_{rtag}_L{L}"] = d_qmc
                for idx, u in enumerate(U_INT_GRID):
                    csv_rows.append([
                        rkey, L, f"{u:.1f}",
                        f"{e_gs[idx]:.6f}", f"{d_gs[idx]:.6f}", f"{d_qmc[idx]:.6f}",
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
    save_stage(cache, out)

    write_rows(
        OUT_DIR / "2308_06700_fig4_5_2d.csv",
        csv_rows,
        ["rho", "L", "U", "E_GS_per_site", "d_GS", "d_QMC_ref"],
        lineterminator="\n",
    )
    print(
        f"[Stage 3] 2D Gaussian and QMC comparison done in {dt:.2f}s",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Stage 4: Spin-imbalanced attractive & repulsive particle-hole dual (Fig. 6)
# ---------------------------------------------------------------------------


def compute_stage4_imbalanced(force: bool = False) -> dict[str, np.ndarray]:
    cache = DATA_DIR / "stage4_imbalanced.nc"
    if not force and (cache.exists() or cache.with_suffix(".npz").exists()):
        return load_stage(cache)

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
                f"  [1D Imbalanced] rho_up={tag} (L={L}): U=-12 Gaussian={e_fflo[0]:.4f} "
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
    save_stage(cache, out)

    write_rows(
        OUT_DIR / "2308_06700_fig6_imbalanced.csv",
        csv_rows,
        ["dim", "L", "N_up", "N_dn", "U", "E_mixed_per_site", "E_collinear_per_site", "E_BA_per_site", "err_mixed_pct", "err_col_pct"],
    )
    print(f"[Stage 4] Spin-imbalanced 1D & 2D + repulsive d_tilde done in {dt:.2f}s", flush=True)
    return out


# ---------------------------------------------------------------------------
# Plotting: Figs. 1–6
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
            color="#C71585", ls="--", marker="o", ms=4.5, mfc="none", mew=1.0, label=r"$256^2$ grid",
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

        plotting.savefig(fig, PDF_DIR / "repro_2308_fig1.pdf", webp=WEB_DIR / "repro_2308_fig1.webp", close=True)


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

        plotting.savefig(fig, PDF_DIR / "repro_2308_fig2.pdf", webp=WEB_DIR / "repro_2308_fig2.webp", close=True)


def plot_fig3(s2: dict[str, np.ndarray]) -> None:
    U = s2["U"]
    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.3))

        styles = [
            (20, "#D62728", "o"),
            (40, "#1F5AA6", "+"),
            (60, "#181818", "s"),
        ]
        for col, (rtag, title, ylim, plbl, _) in enumerate([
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
            ax.set_title(title, loc="center", fontsize=10.5)
            ax.set_xlabel(r"$U/t$")
            ax.set_xlim(-12.0, 0.0)
            ax.set_ylim(*ylim)
            ax.text(0.93, 0.87, plbl, transform=ax.transAxes, ha="right", fontsize=9.5)
            if col == 0:
                ax.set_ylabel(r"$d$")
            ax.legend(loc="lower left", frameon=False, fontsize=7.6)

        plotting.savefig(fig, PDF_DIR / "repro_2308_fig3.pdf", webp=WEB_DIR / "repro_2308_fig3.webp", close=True)


def plot_fig4(s3: dict[str, np.ndarray]) -> None:
    """Compare the two measured energies before consulting the error panels."""
    u = s3["U"]
    paper = published()
    colors = ("#B6482D", "#22815F", "#2B68A2", "#2B2C32")
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(7.8, 5.2), sharex=True, layout="constrained")
        for j, (tag, rho, title) in enumerate((
            ("qtr", 0.25, r"$\rho = 1/4$"),
            ("half", 0.5, r"$\rho = 1/2$"),
        )):
            energy, error = axes[:, j]
            grid, qmc, uncertainty = paper["4a" if j == 0 else "4b", "QMC", 10, rho]
            np.testing.assert_array_equal(u, grid)
            e = s3[f"e_gs_{tag}_L10"]
            energy.plot(u, e, c="#1C5678", label="Gaussian, this work", lw=1.6)
            energy.plot(u, qmc, ls="none", marker="o", ms=4, c="#B6482D", mfc="white",
                        label="QMC, published")
            energy.set_title(title + r", $L=10$", fontsize=10)
            energy.text(.04, .92, "(" + "ab"[j] + ")", transform=energy.transAxes,
                        ha="left", va="top")
            for L, color in zip((4, 6, 8, 10), colors, strict=True):
                x, y, _ = paper["4c" if j == 0 else "4d", "error", L, rho]
                error.plot(x, 100*y, c=color, ls="--", lw=1.15, label=f"$L={L}$")
            ratio, _ = error_vs_publication(e, qmc, uncertainty)
            error.plot(u, 100*ratio, ls="none", marker="o", ms=4, mec=colors[-1],
                       mfc="white", mew=1, label="$L=10$, this work")
            error.text(.04, .92, "(" + "cd"[j] + ")", transform=error.transAxes,
                       ha="left", va="top")
            error.set(xlabel="$U/t$", xlim=(-12.25, .25), xticks=np.arange(-12, 1, 2), ylim=(-.12, 4.12))
            error.set_yticks(range(5))
            energy.set_ylabel(r"$E/(L^2 t)$")
            error.set_ylabel("Relative error (%)")
            energy.legend(loc="lower right", frameon=False, fontsize=8)
        handles, labels = axes[1, 0].get_legend_handles_labels()
        fig.legend(handles, ["Published " + label for label in labels[:4]] + labels[4:],
                   frameon=False, ncol=5, fontsize=7.6, columnspacing=1.3, loc="outside lower center")
        plotting.savefig(fig, PDF_DIR / "repro_2308_fig4.pdf",
                         webp=WEB_DIR / "repro_2308_fig4.webp", close=True)


def plot_fig5(s3: dict[str, np.ndarray]) -> None:
    paper=published()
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
            ax_a.plot(U, s3[f"d_gs_qtr_L{L}"], color=clr, ls="--", lw=1.25, label=f"$L={L}$, Gaussian")
            ax_a.plot(U, s3[f"d_qmc_qtr_L{L}"], color=clr, ls="none", marker=mk, ms=4.0, mfc="none", mew=0.95)
            ax_b.plot(U, s3[f"d_gs_half_L{L}"], color=clr, ls="--", lw=1.25)
            ax_b.plot(U, s3[f"d_qmc_half_L{L}"], color=clr, ls="none", marker=mk, ms=4.0, mfc="none", mew=0.95, label=f"$L={L}$, published QMC")

        ax_a.set_xlim(-12.24, 0.24)
        ax_a.set_ylim(0.0, 0.25)
        ax_a.set_yticks([0.1, 0.2])
        ax_a.set_ylabel(r"$d$")
        ax_a.tick_params(labelbottom=False)
        ax_a.text(0.95, 0.84, r"(a) $\rho = 1/4$", transform=ax_a.transAxes, ha="right", fontsize=9.5)
        ax_a.legend(loc="lower left", frameon=False, fontsize=7.4)

        ax_b.set_xlim(-12.24, 0.24)
        ax_b.set_ylim(0.20, 0.50)
        ax_b.set_yticks([0.2, 0.3, 0.4, 0.5])
        ax_b.set_xlabel(r"$U/t$")
        ax_b.set_ylabel(r"$d$")
        ax_b.text(0.95, 0.84, r"(b) $\rho = 1/2$", transform=ax_b.transAxes, ha="right", fontsize=9.5)
        ax_b.legend(loc="lower left", frameon=False, fontsize=7.4)

        # Panel (c): L=10, rho = 0.05..0.40 with U = -inf squares, U = -12..-2 dots, U = 0 circles, crosses at the published Gaussian values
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
            ax_c.plot([x_inf], [rho_c], color=clr, ls="none", marker="s", mfc="white", ms=4.5)
            ax_c.plot([0.0], [rho_c * rho_c], color=clr, ls="none", marker="o", mfc="white", ms=5.0)
            u_pub, d_pub, _ = paper["5c","FGS",10,round(float(rho_c),2)]
            np.testing.assert_array_equal(u_5c,u_pub)
            ax_c.plot(u_pub,d_pub,color=clr,ls="none",marker="+",ms=5.5,mew=1.2)

        ax_c.plot([], [], ":", c="#333333", marker=".", label="Gaussian")
        ax_c.plot([], [], "+", c="#333333", label="Published Gaussian")
        ax_c.plot([], [], "s", c="#333333", mfc="none", ms=4, label=r"$d=\rho$ limit")
        ax_c.plot([], [], "o", c="#333333", mfc="none", ms=4, label=r"$d=\rho^2$, $U=0$")
        ax_c.legend(loc="upper left", bbox_to_anchor=(0.66, 1.015),
                    frameon=False, handlelength=1.5, fontsize=7.6)
        ax_c.set_xlim(-14.5, 0.45)
        ax_c.set_ylim(-0.01, 0.41)
        ax_c.set_xticks([-14.0, -12.0, -10.0, -8.0, -6.0, -4.0, -2.0, 0.0])
        ax_c.set_xticklabels([r"$-\infty$", "-12", "-10", "-8", "-6", "-4", "-2", "0"])
        ax_c.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
        ax_c.set_xlabel(r"$U/t$")
        ax_c.set_ylabel(r"$d$")
        ax_c.text(0.96, 0.77, "(c)", transform=ax_c.transAxes, ha="right", fontsize=10.0)
        # Visual break marker between -inf and -12
        ax_c.text(-13.0, -0.01, "//", ha="center", va="center", fontsize=8.5, color="#333333")

        plotting.savefig(fig, PDF_DIR / "repro_2308_fig5.pdf", webp=WEB_DIR / "repro_2308_fig5.webp", close=True)


def plot_fig6(s4: dict[str, np.ndarray]) -> None:
    U = s4["U"]
    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.6))

        # (a) 1D imbalanced energy per site (solid = spin-mixed FGS, dotted = exact BA)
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
        ax.plot([], [], color="#181818", ls="-", lw=1.35, label="Gaussian")
        ax.plot([], [], color="#181818", ls=":", lw=1.45, label="Exact (BA)")
        ax.set_title("1D", loc="center", fontsize=10.5)
        ax.set_ylabel(r"$E/L$")
        ax.set_xlim(-12.0, 0.0)
        ax.set_ylim(-7.0, 0.0)
        ax.text(0.05, 0.87, "(a)", transform=ax.transAxes, fontsize=9.5)
        ax.legend(loc="lower right", frameon=True, framealpha=0.9, edgecolor="#CCCCCC", fontsize=7.8)

        # (b) 1D systematic error vs exact BA: solid-dot = spin-mixed FGS, dashed-open = collinear stripe FGS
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
        ax.plot([], [], color="#666666", ls="--", lw=0.95, alpha=0.7, label="Collinear")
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
            ncol=2,
            columnspacing=0.7,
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

        # (d) 2D repulsive half-filled double occupancy d_tilde and the published Gaussian curve
        ax = axes[1, 1]
        ax.plot(
            s4["u_rep_6d"], s4["d_rep_half_6d"],
            color="#181818", ls=":", marker=".", ms=4.5, lw=1.25, label="GS (L=10)",
        )
        pub_u, pub_d, _=published()["6d","FGS",10,0.5]
        np.testing.assert_array_equal(pub_u,s4["u_rep_6d"])
        ax.plot(pub_u,pub_d,color="#0072BD",ls="none",marker="+",ms=5.4,label="Published Gaussian")
        ax.set_xlim(0.0, 13.0)
        ax.set_ylim(0.0, 0.40)
        ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
        ax.set_xlabel(r"$\tilde{U}/t$")
        ax.set_ylabel(r"$\tilde{d}$")
        ax.text(0.05, 0.87, "(d)", transform=ax.transAxes, fontsize=9.5)
        ax.legend(loc="upper right", frameon=False, fontsize=7.2)

        plotting.savefig(fig, PDF_DIR / "repro_2308_fig6.pdf", webp=WEB_DIR / "repro_2308_fig6.webp", close=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Shi et al. (arXiv:2308.06700) Figs. 1-6.")
    parser.add_argument("--force", action="store_true", help="Recompute all cached stages.")
    parser.add_argument("--plot-only", action="store_true", help="Skip computation and re-render all plots from cache.")
    args = parser.parse_args()

    t_all = time.perf_counter()
    if args.plot_only:
        s1 = load_stage(DATA_DIR / "stage1_two_body.nc")
        s2 = load_stage(DATA_DIR / "stage2_1d.nc")
        s3 = load_stage(DATA_DIR / "stage3_2d.nc")
        s4 = load_stage(DATA_DIR / "stage4_imbalanced.nc")
    else:
        s1 = compute_stage1_two_body(force=args.force)
        s2 = compute_stage2_1d(force=args.force)
        s3 = compute_stage3_2d(force=args.force)
        s4 = compute_stage4_imbalanced(force=args.force)

    compare(s1, s2, s3, s4)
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
        "stage3_wall_s": float(s3["wall_s"][0]),
        "stage4_wall_s": float(s4["wall_s"][0]),
    }
    if not args.plot_only:
        (DATA_DIR / "timing_summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print(f"[Done] Rendered Figs. 1-6 in {dt_plot:.2f}s | Total wall time: {dt_all:.2f}s", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
