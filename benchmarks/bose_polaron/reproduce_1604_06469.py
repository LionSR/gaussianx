"""Reproduce Shchadilova, Schmidt, Grusdt & Demler (PRL 117, 113002 (2016), arXiv:1604.06469).

Generates all four published figures 1-to-1 (Figs. 1, 2, 3 [Figure4VersionA], and
Fig. S1 [FigureSuppCom]) together with CSV summaries and WebP gallery assets:
- Fig. 1: RF absorption spectrum heatmap A(omega) vs 1/(a_IB n^{1/3}) in [-4, 6]
  with saddle-point polaron branches (green), 1/2/3-phonon bound states (red dashed),
  and vacuum two-body dimer binding energy (gray dash-dot) at a_BB n^{1/3} = 0.05, Lambda = 20.
- Fig. 2: Fixed-coupling RF spectral cuts at 1/(a_IB n^{1/3}) in {-2, 0, 2.5, 4.5}.
- Fig. 3 (Figure4VersionA): Real-time phonon number N_ph(t) at 1/(a_IB n^{1/3}) in {-2, -1, 4}
  comparing time-dependent coherent state (gold solid) vs single-excitation Chevy (red dashed).
- Fig. S1 (FigureSuppCom): Ideal-BEC (a_BB = 0, Lambda = 20) 3-way comparison of
  (a) single-particle excitation (NSCT/Chevy), (b) self-consistent T-matrix (SCT),
  and (c) time-dependent coherent-state approach.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from gaussianx import plotting
from gaussianx.models.bose_polaron import quench_dynamics as qd

OUT_DIR = Path(__file__).resolve().parent
ASSETS_DIR = OUT_DIR.parents[1] / "docs" / "assets" / "benchmarks" / "shchadilova_2016_bose_polaron_dynamics"


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _save_pdf_and_webp(fig: plt.Figure, stem: str, *, dpi: int = 220) -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    fig.patch.set_facecolor("white")
    for ax in fig.axes:
        ax.set_facecolor("white")
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_tmp = OUT_DIR / f".{stem}.tmp.png"
    webp_path = ASSETS_DIR / f"{stem}.webp"
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    fig.savefig(png_tmp, dpi=dpi, bbox_inches="tight", facecolor="white")
    with Image.open(png_tmp) as im:
        im.convert("RGB").save(webp_path, format="WEBP", quality=90, method=6)
    png_tmp.unlink()
    plt.close(fig)


def _warm_cmap():
    """Custom white -> gold -> orange -> crimson -> indigo heatmap matching Shchadilova Figs. 1 & S1."""
    return mpl.colors.LinearSegmentedColormap.from_list(
        "shchadilova_rf",
        ["#ffffff", "#fff3cc", "#fbd063", "#ef8a2e", "#b52b1e", "#4b134f", "#14082b"],
        N=256,
    )


def _compute_overlay_curves(model: qd.BosePolaronQuenchModel, inv_a_grid: np.ndarray):
    """Compute green polaron branch, red dashed 1/2/3-phonon bound states, and gray dimer curve."""
    a0_inv = model.a0_inv()
    e_pol = np.asarray(model.polaron_energy(jnp.asarray(inv_a_grid)), dtype=np.float64)
    # Break the line across the pole at a0_inv so matplotlib doesn't draw a vertical jump
    e_pol_masked = np.where(np.abs(inv_a_grid - a0_inv) < 0.08, np.nan, e_pol)
    b1 = np.full_like(inv_a_grid, np.nan)
    b2 = np.full_like(inv_a_grid, np.nan)
    b3 = np.full_like(inv_a_grid, np.nan)
    for i, inv_a in enumerate(inv_a_grid):
        if inv_a <= a0_inv + 0.08:
            continue
        de = model.bound_state_binding_energy(float(inv_a))
        if not math.isnan(de):
            ep = e_pol[i]
            b1[i] = ep + de
            b2[i] = ep + 2.0 * de
            b3[i] = ep + 3.0 * de
    dimer = np.where(inv_a_grid >= 0.0, -(inv_a_grid**2), np.nan)
    return e_pol_masked, (b1, b2, b3), dimer


# ---------------------------------------------------------------------------
# Figures 1 & 2: Interacting BEC (a_BB = 0.05, Lambda = 20) RF heatmap & cuts
# ---------------------------------------------------------------------------


def make_figs_1_and_2() -> None:
    print("Computing Figs. 1 & 2 (interacting BEC RF heatmap and spectral cuts)...", flush=True)
    model = qd.BosePolaronQuenchModel.build(a_bb=0.05, cutoff=20.0, n_k=160)
    inv_a_grid = np.linspace(-4.0, 6.0, 161)
    w_map = jnp.linspace(-20.0, 20.0, 401)

    quench_jit = jax.jit(lambda x: qd.coherent_quench(model, x, t_max=10.0, n_steps=2000))
    spec_map = np.zeros((len(inv_a_grid), len(w_map)), dtype=np.float64)
    summary_rows: list[dict] = []
    for i, inv_a in enumerate(inv_a_grid):
        traj = quench_jit(float(inv_a))
        # Normalized A(omega) / (2 pi) so int d(omega) A(omega) = 1 (matching Fig. 2 y-scale)
        A = np.asarray(qd.rf_spectrum_from_overlap(traj.times, traj.overlap, w_map, eta=0.35)) / (2.0 * math.pi)
        spec_map[i] = np.maximum(A, 0.0)
        if i % 12 == 0:
            de = model.bound_state_binding_energy(float(inv_a))
            summary_rows.append(
                {
                    "inv_a_ib": round(float(inv_a), 4),
                    "E_pol": round(float(model.polaron_energy(float(inv_a))), 4),
                    "dE_bound": "" if math.isnan(de) else round(de, 4),
                    "peak_omega": round(float(w_map[int(np.argmax(A))]), 3),
                    "peak_A": round(float(np.max(A)), 4),
                    "energy_drift": f"{float(traj.energy_drift):.2e}",
                }
            )
    _write_csv(OUT_DIR / "fig1_1604_spectrum_summary.csv", summary_rows)

    e_pol, (b1, b2, b3), dimer = _compute_overlay_curves(model, inv_a_grid)

    # --- Fig. 1 ---
    with plotting.style():
        fig, ax = plt.subplots(figsize=(6.8, 4.6))
        vmax = float(np.percentile(spec_map, 99.0))
        ax.imshow(
            spec_map.T,
            origin="lower",
            aspect="auto",
            extent=[inv_a_grid[0], inv_a_grid[-1], float(w_map[0]), float(w_map[-1])],
            cmap=_warm_cmap(),
            norm=mpl.colors.PowerNorm(gamma=0.65, vmin=0.0, vmax=max(vmax, 0.25)),
            interpolation="bilinear",
        )
        ax.plot(inv_a_grid, e_pol, color="#1b8a2f", lw=1.6, label=r"$E_{\mathrm{pol}}$ (Eq. 5)")
        for j, bj in enumerate((b1, b2, b3)):
            ax.plot(
                inv_a_grid,
                bj,
                color="#d32f2f",
                ls="--",
                lw=1.2,
                label="1, 2, 3-phonon bound states" if j == 0 else None,
            )
        ax.plot(inv_a_grid, dimer, color="#7a7a7a", ls="-.", lw=1.1, label=r"Dimer $-1/a_{\mathrm{IB}}^2$")
        ax.set_xlim(-4.0, 6.0)
        ax.set_ylim(-20.0, 20.0)
        ax.set_xlabel(r"$1 / (a_{\mathrm{IB}}\, n^{1/3})$")
        ax.set_ylabel(r"$\omega\, n^{-2/3}$")
        ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.85, edgecolor="none", fontsize=8.2)
        _save_pdf_and_webp(fig, "repro_1604_fig1_spectrum_map")

    # --- Fig. 2: 4 fixed-coupling cuts ---
    w_cut = jnp.linspace(-30.0, 20.0, 1001)
    cut_specs = [
        ("(a)", -2.0, 0.80, 0.25),
        ("(b)", 0.0, 0.10, 0.25),
        ("(c)", 2.5, 0.20, 0.28),
        ("(d)", 4.5, 0.80, 0.25),
    ]
    cut_rows: list[dict] = []
    with plotting.style():
        fig, axes = plt.subplots(4, 1, figsize=(6.2, 6.8), sharex=True)
        for ax, (label, inv_a, ymax, eta_cut) in zip(axes, cut_specs, strict=True):
            traj = qd.coherent_quench(model, inv_a, t_max=16.0, n_steps=4000)
            A = np.asarray(qd.rf_spectrum_from_overlap(traj.times, traj.overlap, w_cut, eta=eta_cut)) / (
                2.0 * math.pi
            )
            A = np.maximum(A, 0.0)
            w_np = np.asarray(w_cut)
            ax.fill_between(w_np, 0.0, A, color="#f2dc79", alpha=0.72)
            ax.plot(w_np, A, color="#7a3e00", lw=1.2)
            ax.set_xlim(-30.0, 20.0)
            ax.set_ylim(0.0, ymax)
            ax.set_ylabel(r"$A(\omega)$")
            ax.text(0.025, 0.80, label, transform=ax.transAxes, fontweight="bold", fontsize=11)
            ax.text(
                0.97,
                0.80,
                rf"$1/(a_{{\mathrm{{IB}}}}\,n^{{1/3}}) = {inv_a:g}$",
                transform=ax.transAxes,
                ha="right",
                fontsize=9.5,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#666666", lw=0.75),
            )
            # Record top peak
            pk_idx = int(np.argmax(A))
            cut_rows.append(
                {
                    "panel": label,
                    "inv_a_ib": inv_a,
                    "eta": eta_cut,
                    "peak_omega": round(float(w_np[pk_idx]), 3),
                    "peak_A": round(float(A[pk_idx]), 4),
                    "sum_rule": round(float(np.trapezoid(A, w_np)), 4),
                }
            )
        axes[-1].set_xlabel(r"$\omega\, n^{-2/3}$")
        _save_pdf_and_webp(fig, "repro_1604_fig2_spectral_cuts")
    _write_csv(OUT_DIR / "fig2_1604_cuts_summary.csv", cut_rows)


# ---------------------------------------------------------------------------
# Figure 3 (Figure4VersionA): Phonon number N_ph(t) coherent vs Chevy
# ---------------------------------------------------------------------------


def make_fig3_phonon_number() -> None:
    print("Computing Fig. 3 (phonon number dynamics N_ph(t) coherent vs Chevy)...", flush=True)
    model = qd.BosePolaronQuenchModel.build(a_bb=0.05, cutoff=20.0, n_k=240)
    panels = [
        ("(a)", -2.0, (0.0, 1.65)),
        ("(b)", -1.0, (0.0, 4.6)),
        ("(c)", 4.0, (0.0, 2.85)),
    ]
    rows: list[dict] = []
    with plotting.style():
        fig, axes = plt.subplots(3, 1, figsize=(6.5, 5.4), sharex=True)
        for ax, (label, inv_a, ylim) in zip(axes, panels, strict=True):
            coh = qd.coherent_quench(model, inv_a, t_max=5.0, n_steps=2000)
            chv = qd.chevy_quench(model, inv_a, coh.times)
            t = np.asarray(coh.times)
            n_coh = np.asarray(coh.phonon_number)
            n_chv = np.asarray(chv.phonon_number)
            ax.plot(t, n_coh, color="#d4a017", lw=1.7, label="Coherent state (Eq. 4)")
            ax.plot(t, n_chv, color="#d32f2f", ls="--", lw=1.45, label="Single-excitation Chevy (Eq. 9)")
            ax.set_xlim(0.0, 5.0)
            ax.set_ylim(*ylim)
            ax.text(0.03, 0.80, label, transform=ax.transAxes, fontweight="bold", fontsize=11)
            ax.text(
                0.97,
                0.80,
                rf"$1/(a_{{\mathrm{{IB}}}}\,n^{{1/3}}) = {inv_a:g}$",
                transform=ax.transAxes,
                ha="right",
                fontsize=9.5,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#666666", lw=0.75),
            )
            if label == "(a)":
                ax.legend(loc="center right", frameon=False, fontsize=8.8, bbox_to_anchor=(0.98, 0.50))
            rows.append(
                {
                    "panel": label,
                    "inv_a_ib": inv_a,
                    "coh_t5": round(float(n_coh[-1]), 4),
                    "coh_max": round(float(np.max(n_coh)), 4),
                    "chv_t5": round(float(n_chv[-1]), 4),
                    "chv_max": round(float(np.max(n_chv)), 4),
                    "coh_energy_drift": f"{float(coh.energy_drift):.2e}",
                }
            )
        axes[1].set_ylabel(r"Phonon number $N_{\mathrm{ph}}(t)$")
        axes[-1].set_xlabel(r"$t\, n^{2/3}$")
        _save_pdf_and_webp(fig, "repro_1604_fig3_phonon_number")
    _write_csv(OUT_DIR / "fig3_1604_phonon_number.csv", rows)


# ---------------------------------------------------------------------------
# Figure S1 (FigureSuppCom): Ideal BEC (a_BB = 0) NSCT vs SCT vs Coherent
# ---------------------------------------------------------------------------


def make_figS1_comparison() -> None:
    print("Computing Fig. S1 (ideal BEC a_BB=0 comparison: Chevy vs SCT vs Coherent)...", flush=True)
    ideal = qd.BosePolaronQuenchModel.build(a_bb=0.0, cutoff=20.0, n_k=160)
    inv_a_grid = np.linspace(-4.0, 6.0, 141)
    w_map = jnp.linspace(-20.0, 20.0, 361)
    w_sct = jnp.linspace(-32.0, 32.0, 401)

    quench_jit = jax.jit(lambda x: qd.coherent_quench(ideal, x, t_max=10.0, n_steps=2000))
    chevy_jit = jax.jit(lambda x: qd.chevy_rf_spectrum(ideal, x, w_map, eta=0.45))
    sct_jit = jax.jit(
        lambda x: qd.sct_rf_spectrum_ideal_bec(x, w_sct, cutoff=20.0, eta=0.55, n_k=80, n_iters=36, mix=0.40)
    )

    spec_chv = np.zeros((len(inv_a_grid), len(w_map)), dtype=np.float64)
    spec_sct = np.zeros((len(inv_a_grid), len(w_map)), dtype=np.float64)
    spec_coh = np.zeros((len(inv_a_grid), len(w_map)), dtype=np.float64)

    w_sct_np = np.asarray(w_sct)
    w_map_np = np.asarray(w_map)
    for i, inv_a in enumerate(inv_a_grid):
        ia = float(inv_a)
        spec_chv[i] = np.maximum(np.asarray(chevy_jit(ia)) / (2.0 * math.pi), 0.0)
        a_sct = np.maximum(np.asarray(sct_jit(ia)) / (2.0 * math.pi), 0.0)
        spec_sct[i] = np.interp(w_map_np, w_sct_np, a_sct)
        traj = quench_jit(ia)
        spec_coh[i] = np.maximum(
            np.asarray(qd.rf_spectrum_from_overlap(traj.times, traj.overlap, w_map, eta=0.40)) / (2.0 * math.pi),
            0.0,
        )

    e_pol, (b1, b2, b3), dimer = _compute_overlay_curves(ideal, inv_a_grid)

    with plotting.style():
        fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.8), sharey=True)
        panels = [
            ("(a)", "Single-particle excitation (Chevy)", spec_chv, False),
            ("(b)", "Self-consistent T-matrix (SCT)", spec_sct, False),
            ("(c)", "Coherent-state approach", spec_coh, True),
        ]
        for ax, (label, title, data, show_bound) in zip(axes, panels, strict=True):
            vmax = float(np.percentile(data, 99.0))
            ax.imshow(
                data.T,
                origin="lower",
                aspect="auto",
                extent=[inv_a_grid[0], inv_a_grid[-1], float(w_map[0]), float(w_map[-1])],
                cmap=_warm_cmap(),
                norm=mpl.colors.PowerNorm(gamma=0.65, vmin=0.0, vmax=max(vmax, 0.22)),
                interpolation="bilinear",
            )
            ax.plot(inv_a_grid, e_pol, color="#1b8a2f", lw=1.4)
            ax.plot(inv_a_grid, dimer, color="#7a7a7a", ls="-.", lw=1.0)
            if show_bound:
                for bj in (b1, b2, b3):
                    ax.plot(inv_a_grid, bj, color="#d32f2f", ls="--", lw=1.05)
            ax.set_xlim(-4.0, 6.0)
            ax.set_ylim(-20.0, 20.0)
            ax.set_xlabel(r"$1 / (a_{\mathrm{IB}}\, n^{1/3})$")
            ax.set_title(f"{label} {title}", fontsize=9.8)
        axes[0].set_ylabel(r"$\omega\, n^{-2/3}$")
        _save_pdf_and_webp(fig, "repro_1604_figS1_method_comparison")


def main() -> None:
    jax.config.update("jax_enable_x64", True)
    make_figs_1_and_2()
    make_fig3_phonon_number()
    make_figS1_comparison()
    print(f"All 4 Shchadilova (1604.06469) figures saved to {OUT_DIR} and {ASSETS_DIR}", flush=True)


if __name__ == "__main__":
    main()
