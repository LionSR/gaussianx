"""Generate two benchmark gallery WebP figures for Ashida et al.

Reads the saved CSV datasets ``fig3_scaling.csv`` and ``fig4_validation.csv`` under
``benchmarks/boson_kondo/`` and writes ``repro_1905_09615_fig4_zeeman.webp`` and
``repro_fig4_validation_and_ground.webp`` to
``docs/assets/benchmarks/ashida_2019_boson_kondo/``.

Usage (from repository root):
    PYTHONPATH=src:. JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/boson_kondo/plot_gallery_figures.py
"""

from __future__ import annotations

import math
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from gaussianx import plotting
from gaussianx.models import boson_kondo as bk
from gaussianx.experiment import read_rows

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent.parent
ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "benchmarks" / "ashida_2019_boson_kondo"

INK = plotting.INK
BLUE = plotting.BLUE
RUST = plotting.RUST
GRAY = plotting.GRAY
TEAL = "#1F8A70"


def render_fig4_zeeman(rows3: list[dict[str, str]]) -> None:
    """Render 1905.09615 Fig. 4 from the Zeeman traces in ``fig3_scaling.csv``."""
    with plotting.style():
        # ------------------------------------------------------------------
        # 1905.09615 Fig. 4: 2x1 Zeeman spectra m_z~(delta_omega) & dynamics m_z(t)
        # ------------------------------------------------------------------
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.5, 6.8))
        traces = {}
        for hz_lbl in ("-62", "+0", "+62"):
            sub = [r for r in rows3 if r["kind"] == f"zeeman_trace_{hz_lbl}"]
            traces[hz_lbl] = (
                np.array([float(r["x"]) for r in sub]),
                np.array([float(r["y"]) for r in sub]),
            )

        with jax.enable_x64():
            om_grid = jnp.linspace(200.0, 520.0, 1281)
            specs = {}
            for hz_lbl, (tx, mz) in traces.items():
                sp = np.asarray(
                    bk.magnetization_spectrum(jnp.asarray(tx), jnp.asarray(mz), om_grid, subtract_mean=True, hann=True)
                )
                specs[hz_lbl] = sp
            om_np = np.asarray(om_grid)
            om0 = float(om_np[int(np.argmax(specs["+0"]))])

        z_styles = [
            ("+62", BLUE, "--", r"$h_z = +62\,\mathrm{kHz}$", -62.0),
            ("+0", TEAL, "-", r"$h_z = 0\,\mathrm{kHz}$", 0.0),
            ("-62", "#22A06B", "-.", r"$h_z = -62\,\mathrm{kHz}$", +62.0),
        ]
        # Normalize spectra cleanly by global maximum for legible comparison
        sp_max = max(float(np.max(v)) for v in specs.values())
        for hz_lbl, col, ls, lbl, bare_shift in z_styles:
            d_om = om_np - om0
            sp_n = specs[hz_lbl] / max(sp_max, 1e-12)
            ax1.plot(d_om, sp_n, color=col, ls=ls, lw=1.5, label=lbl)
            ax1.fill_between(d_om, 0.0, sp_n, color=col, alpha=0.14)
            ax1.axvline(bare_shift, color=col, ls=":", lw=1.0, alpha=0.7)
        ax1.set_xlim(-130.0, 130.0)
        ax1.set_ylim(0.0, 1.16)
        ax1.set_xlabel(r"$\delta\omega = \omega - \omega_0\;[\mathrm{kHz}]$")
        ax1.set_ylabel(r"$\tilde{m}_z(\omega)$ (norm.)")
        ax1.set_title(r"(a) Spin Fourier spectra ($\rho = 6\times 10^{11}\,\mathrm{cm}^{-3}$, $\lambda = 566\,\mathrm{kHz}$)")
        ax1.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

        for hz_lbl, col, ls, lbl, _ in reversed(z_styles):
            tx, mz = traces[hz_lbl]
            ax2.plot(tx, mz, color=col, ls=ls, lw=1.25, label=lbl)
        ax2.set_xlim(0.0, 0.25)
        ax2.set_ylim(0.64, 1.05)
        ax2.set_xlabel(r"$t\;[\mathrm{ms}]$")
        ax2.set_ylabel(r"$m_z(t)$")
        ax2.set_title(r"(b) Real-time Rydberg electron spin dynamics")
        ax2.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.94, edgecolor="none")
        plotting.savefig(fig, webp=ASSETS_DIR / "repro_1905_09615_fig4_zeeman.webp", vector=False, close=True)


def render_fig4_validation(rows4: list[dict[str, str]]) -> None:
    """Re-render standalone exact N_b=2 Fock ED validation & App. A ground state cleanly."""
    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9))

        # (a) N_b = 2 real-time TDVP vs exact Fock ED
        ax = axes[0]
        sub_rt = [r for r in rows4 if r["panel"] == "rt_ed"]
        tx = np.array([float(r["x"]) for r in sub_rt])
        mz_v = np.array([float(r["y_var"]) for r in sub_rt])
        mz_e = np.array([float(r["y_ed"]) for r in sub_rt])
        S_v = np.array([float(r["y2_var"]) for r in sub_rt])
        S_e = np.array([float(r["y2_ed"]) for r in sub_rt])
        E_dr = float(np.max(np.array([float(r["extra"]) for r in sub_rt])))
        exp_e = int(math.floor(math.log10(max(E_dr, 1e-30))))
        mant_e = E_dr / (10.0**exp_e)

        ax.plot(tx, mz_e, color=INK, lw=1.65, label=r"$m_z(t)$ exact Fock ED")
        ax.plot(tx, mz_v, color=BLUE, ls="--", lw=1.35, label=r"$m_z(t)$ Gaussian TDVP")
        ax.plot(tx, S_e, color=GRAY, lw=1.45, label=r"$|S(t)|$ exact Fock ED")
        ax.plot(tx, S_v, color=RUST, ls=":", lw=1.45, label=r"$|S(t)|$ BosonKet")
        ax.set_xlim(0.0, 12.0)
        ax.set_ylim(0.26, 1.04)
        ax.set_xlabel(r"Dimensionless time $t$")
        ax.set_ylabel(r"$m_z(t),\;|S(t)|$")
        ax.set_title(r"(a) Exact $N_b = 2$ Fock ED vs. Gaussian TDVP")
        ax.legend(loc="lower left", fontsize=7.4, ncol=2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
        ax.text(
            11.8,
            0.99,
            rf"$\max|\Delta E(t)| = {mant_e:.1f}\times 10^{{{exp_e}}}$",
            ha="right",
            va="top",
            fontsize=7.8,
            color=INK,
            bbox=dict(facecolor="white", alpha=0.90, edgecolor="none", pad=1.4),
        )

        # (b) Imaginary-time ground-state energy & magnetization across h_z & anisotropy
        ax = axes[1]
        sub_gs = [r for r in rows4 if r["panel"] == "gs_ite"]
        aniso_specs = [
            ("aniso_0.0000", GRAY, ":", r"$g^\perp / g^\parallel = 0$"),
            ("aniso_1.0000", RUST, "--", r"$g^\perp / g^\parallel = 1$"),
            ("aniso_1.4142", BLUE, "-", r"$g^\perp / g^\parallel = \sqrt{2}$"),
        ]
        for ser, col, ls, lbl in aniso_specs:
            s_rows = [r for r in sub_gs if r["series"] == ser]
            hz_g = np.array([float(r["x"]) for r in s_rows])
            Ev = np.array([float(r["y_var"]) for r in s_rows])
            Ee = np.array([float(r["y_ed"]) for r in s_rows])
            ax.plot(hz_g, Ev, color=col, ls=ls, lw=1.45, label=lbl + " (ITE)")
            ax.plot(hz_g, Ee, "o", color=col, ms=3.5, mfc="none", mew=0.9)
        ax.set_xlim(-1.05, 1.45)
        ax.set_ylim(-0.62, 0.56)
        ax.set_xlabel(r"Zeeman field $h_z$")
        ax.set_ylabel(r"Ground-state energy $E_{\mathrm{GS}}$ (circles: ED)")
        ax.set_title(r"(b) App. A imaginary-time ground state (two-sector ITE)")
        ax.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")

        ax_mz = inset_axes(
            ax,
            width="41%",
            height="37%",
            loc="upper left",
            bbox_to_anchor=(0.10, 0.0, 0.90, 0.99),
            bbox_transform=ax.transAxes,
            borderpad=0.45,
        )
        ax_mz.patch.set_alpha(0.95)
        for ser, col, ls, _ in aniso_specs:
            s_rows = [r for r in sub_gs if r["series"] == ser]
            hz_g = np.array([float(r["x"]) for r in s_rows])
            mzv = np.array([float(r["y2_var"]) for r in s_rows])
            mze = np.array([float(r["y2_ed"]) for r in s_rows])
            ax_mz.plot(hz_g, mzv, color=col, ls=ls, lw=1.15)
            ax_mz.plot(hz_g, mze, "o", color=col, ms=2.5, mfc="none", mew=0.7)
        ax_mz.set_xlabel(r"$h_z$", fontsize=6.8, labelpad=1)
        ax_mz.set_ylabel(r"$\langle\sigma_e^z\rangle_{\mathrm{GS}}$", fontsize=6.8, labelpad=1)
        ax_mz.set_ylim(-1.18, 1.18)
        ax_mz.tick_params(labelsize=6.3)

        plotting.savefig(fig, webp=ASSETS_DIR / "repro_fig4_validation_and_ground.webp", vector=False, close=True)


def main() -> None:
    t0 = time.perf_counter()
    rows3 = read_rows(BENCH_DIR / "fig3_scaling.csv")
    rows4 = read_rows(BENCH_DIR / "fig4_validation.csv")

    print("[1/2] Rendering arXiv:1905.09615 Fig. 4...")
    render_fig4_zeeman(rows3)
    print("[2/2] Rendering standalone exact N_b = 2 Fock ED validation & ground state...")
    render_fig4_validation(rows4)
    print(f"Done: rendered 2 Boson-Kondo WebP figures in {time.perf_counter() - t0:.1f} s.")


if __name__ == "__main__":
    main()
