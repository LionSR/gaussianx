"""Generate 1-to-1 gallery figures for the Boutin–Bauer quantum impurity benchmarks.

Reads the saved CSV tables in ``benchmarks/lcgs_impurity/`` (``siam_convergence.csv``,
``siam_entropy.csv``, ``two_channel_kondo.csv``, ``ed_verification.csv``,
``hpc_summary.csv``), computes the lightweight (~6.7 s) L=16 screening cloud inset
``Sigma(x)``, and writes spacious WebP figures to ``docs/assets/benchmarks/lcgs/``.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
import tempfile

import jax
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np

from benchmarks.lcgs_impurity.run_boutin_bauer import (
    _siam_expand_state,
    _siam_seed_state,
    build_siam_hamiltonian,
)
from docs.scripts.render_figure import render_figure_to_webp
from gaussianx import plotting
from gaussianx.minimizers import minimize_gaussian_sum
from gaussianx.operator import contraction

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "benchmarks" / "lcgs"


def _save_webp(fig: plt.Figure, name: str) -> Path:
    dst = ASSETS_DIR / name
    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / f"{Path(name).stem}.pdf"
        plotting.savepdf(fig, pdf_path)
        plt.close(fig)
        render_figure_to_webp(pdf_path, dst, dpi=220, max_width=1400)
    return dst


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _compute_l16_screening_cloud() -> tuple[np.ndarray, np.ndarray]:
    """Run L=16 U/Gamma=5 Boutin-Bauer M=1..8 (~6.7 s CPU) for the Sigma(x) inset."""
    with jax.enable_x64():
        H_siam, t_mat, _, _ = build_siam_hamiltonian(L=16, U=1.0, u_over_gamma=5.0, t=1.0)
        st = None
        sigs: dict[int, np.ndarray] = {}
        for M in (1, 2, 4, 8):
            init_s = (
                _siam_seed_state(t_mat, M, seed=42)
                if st is None
                else _siam_expand_state(st, M, seed=42 + 13 * M, scale=0.35)
            )
            sol = jax.jit(
                lambda s: minimize_gaussian_sum(
                    H_siam, s, strategy="boutin_bauer", max_steps=200, tol=1e-9, lr=0.3
                )
            )(init_s)
            st = sol.x
            if M in (1, 8):
                C_r = np.asarray(contraction.spin_spin_correlations(st, source_site=0), dtype=np.float64)
                sigs[M] = np.concatenate(([1.0], 1.0 + np.cumsum(C_r[1:]) / C_r[0]))
    return sigs[1], sigs[8]


def plot_2105_fig1_siam_var() -> None:
    """2x1 portrait figure matching arXiv:2105.01088 Fig. 1 (variance vs M & E vs variance)."""
    sc = _read_csv(HERE / "siam_convergence.csv")
    hpc = _read_csv(HERE / "hpc_summary.csv")
    sig1, sig8 = _compute_l16_screening_cloud()

    bb16 = sorted(
        [r for r in sc if r["task.method"] == "boutin_bauer"],
        key=lambda r: int(r["task.M"]),
    )
    fv16 = sorted(
        [r for r in sc if r["task.method"] == "greedy_fed_varpro"],
        key=lambda r: int(r["task.M"]),
    )
    hpc_60_5 = sorted(
        [r for r in hpc if r["model"] == "siam" and int(r["size"]) == 60 and r["param"] == "U/G=5.0"],
        key=lambda r: int(r["M"]),
    )
    hpc_60_10 = sorted(
        [r for r in hpc if r["model"] == "siam" and int(r["size"]) == 60 and r["param"] == "U/G=10.0"],
        key=lambda r: int(r["M"]),
    )
    hpc_100_5 = sorted(
        [r for r in hpc if r["model"] == "siam" and int(r["size"]) == 100 and r["param"] == "U/G=5.0"],
        key=lambda r: int(r["M"]),
    )

    with plotting.style():
        fig, axes = plt.subplots(2, 1, figsize=(6.2, 6.4))
        fig.get_layout_engine().set(w_pad=0.12, h_pad=0.14, hspace=0.10)
        ax_a, ax_b = axes

        ax_a.plot(
            [int(r["task.M"]) for r in bb16],
            [float(r["var_total"]) for r in bb16],
            "o-",
            color=plotting.BLUE,
            lw=1.55,
            ms=5.0,
            label=r"Boutin–Bauer ($L=16,\,U/\Gamma=5$)",
        )
        ax_a.plot(
            [int(r["task.M"]) for r in fv16],
            [float(r["var_total"]) for r in fv16],
            "s--",
            color=plotting.RUST,
            lw=1.35,
            ms=4.5,
            label=r"Greedy FED + VarPro ($L=16,\,U/\Gamma=5$)",
        )
        ax_a.plot(
            [int(r["M"]) for r in hpc_60_5],
            [float(r["var_total"]) for r in hpc_60_5],
            "^-",
            color=plotting.TEAL,
            lw=1.35,
            ms=4.8,
            label=r"Boutin–Bauer ($L=60,\,U/\Gamma=5$)",
        )
        ax_a.plot(
            [int(r["M"]) for r in hpc_60_10],
            [float(r["var_total"]) for r in hpc_60_10],
            "D-",
            color=plotting.GOLD,
            lw=1.25,
            ms=4.4,
            label=r"Boutin–Bauer ($L=60,\,U/\Gamma=10$)",
        )
        ax_a.plot(
            [int(r["M"]) for r in hpc_100_5],
            [float(r["var_total"]) for r in hpc_100_5],
            "v-",
            color=plotting.PLUM,
            lw=1.35,
            ms=4.8,
            label=r"Boutin–Bauer ($L=100,\,U/\Gamma=5$)",
        )

        # Inset: integrated Kondo screening cloud Sigma(x) -> 0 at L=16
        ax_in = inset_axes(ax_a, width="38%", height="37%", loc="upper right", borderpad=0.9)
        ax_in.set_facecolor("white")
        xs = np.arange(16)
        ax_in.plot(xs, sig1, color=plotting.GRAY, ls="--", lw=1.05, label=r"$M=1$")
        ax_in.plot(xs, sig8, color=plotting.BLUE, ls="-", lw=1.35, label=r"$M=8$")
        ax_in.axhline(0.0, color=plotting.INK, ls=":", lw=0.7)
        ax_in.set_xticks([0, 5, 10, 15])
        ax_in.set_yticks([0.0, 0.5, 1.0])
        ax_in.set_xlabel(r"$x$", fontsize=7.0, labelpad=1)
        ax_in.set_ylabel(r"$\Sigma(x)$", fontsize=7.0, labelpad=1)
        ax_in.tick_params(labelsize=6.5)
        ax_in.set_ylim(-0.08, 1.08)
        ax_in.legend(loc="upper right", fontsize=6.5, handlelength=1.2)

        ax_a.set_xscale("log", base=2)
        ax_a.set_yscale("log")
        ax_a.set_xticks([1, 2, 4, 8, 16])
        ax_a.set_xticklabels(["1", "2", "4", "8", "16"])
        ax_a.set_xlim(0.92, 18.5)
        ax_a.set_ylim(2.5e-6, 0.25)
        ax_a.set_xlabel(r"Gaussian rank $M$")
        ax_a.set_ylabel(r"Hamiltonian variance $\delta_H^2$")
        ax_a.set_title(r"(a) SIAM variance convergence & screening cloud ($U = t = 1$)")
        ax_a.legend(loc="lower left", fontsize=7.2, handlelength=1.45)

        # Panel (b): Linear energy vs variance extrapolation (M >= 2 for L=16; M >= 4 for L=60)
        extrap_specs = [
            (
                "L=16, U/G=5",
                [float(r["var_total"]) for r in bb16[1:]],
                [float(r["E_total"]) for r in bb16[1:]],
                plotting.BLUE,
                "o",
                r"$L=16,\ U/\Gamma=5$ ($M=2,4,8$)",
            ),
            (
                "L=60, U/G=5",
                [float(r["var_total"]) for r in hpc_60_5[1:]],
                [float(r["E_total"]) for r in hpc_60_5[1:]],
                plotting.TEAL,
                "^",
                r"$L=60,\ U/\Gamma=5$ ($M=4,8,16$)",
            ),
            (
                "L=60, U/G=10",
                [float(r["var_total"]) for r in hpc_60_10[1:]],
                [float(r["E_total"]) for r in hpc_60_10[1:]],
                plotting.GOLD,
                "D",
                r"$L=60,\ U/\Gamma=10$ ($M=4,8,16$)",
            ),
        ]
        for _, vs, es, color, marker, label in extrap_specs:
            vs_arr = np.array(vs)
            es_arr = np.array(es)
            slope, intercept = np.polyfit(vs_arr, es_arr, 1)
            xs_line = np.linspace(0.0, vs_arr.max() * 1.08, 60)
            ax_b.plot(xs_line * 1e4, (slope * xs_line) * 1e4, "--", color=color, lw=1.15, alpha=0.85)
            ax_b.plot(
                vs_arr * 1e4,
                (es_arr - intercept) * 1e4,
                marker,
                color=color,
                ms=5.5,
                label=label,
            )

        ax_b.set_xlim(0.0, 11.8)
        ax_b.set_ylim(-0.2, 10.6)
        ax_b.set_xlabel(r"Hamiltonian variance $\delta_H^2 \times 10^4$")
        ax_b.set_ylabel(r"$(E_M - E^*_{\mathrm{extrap}}) \times 10^4$")
        ax_b.set_title(r"(b) Linear energy-versus-variance extrapolation ($E_M \to E^*$)")
        ax_b.legend(loc="upper left", fontsize=7.6)

        _save_webp(fig, "repro_2105_fig1_siam_var.webp")


def plot_2105_fig5_renyi2() -> None:
    """2x1 portrait figure matching arXiv:2105.01088 Fig. 5 (raw S2 oscillations & S_imp)."""
    ent = _read_csv(HERE / "siam_entropy.csv")
    hpc = _read_csv(HERE / "hpc_summary.csv")

    with plotting.style():
        fig, axes = plt.subplots(2, 1, figsize=(6.0, 6.4))
        fig.get_layout_engine().set(w_pad=0.12, h_pad=0.14, hspace=0.10)
        ax_a, ax_b = axes

        # Panel (a): Raw Rényi-2 entropy S2(l) with vs without impurity at U/Gamma=10, L=16
        sub10 = sorted(
            [r for r in ent if math.isclose(float(r["u_over_gamma"]), 10.0) and int(r["l"]) >= 1],
            key=lambda r: int(r["l"]),
        )
        ls_raw = np.array([int(r["l"]) for r in sub10])
        s2_imp = np.array([float(r["S2_imp"]) for r in sub10])
        s2_free = np.array([float(r["S2_free"]) for r in sub10])
        ax_a.plot(
            ls_raw,
            s2_imp,
            "o-",
            color=plotting.BLUE,
            lw=1.35,
            ms=4.8,
            label=r"$S_2^{\mathrm{SIAM}}(l)$ ($U/\Gamma = 10,\,M=8$)",
        )
        ax_a.plot(
            ls_raw,
            s2_free,
            "x--",
            color=plotting.RUST,
            lw=1.2,
            ms=5.2,
            label=r"$S_2^{(0)}(l)$ (free bath)",
        )
        ax_a.set_xlim(0.6, 14.4)
        ax_a.set_ylim(0.32, 1.72)
        ax_a.set_xlabel(r"Bath cut length $l$ (sites)")
        ax_a.set_ylabel(r"Raw Rényi-2 entropy $S_2(l)$ (nats)")
        ax_a.set_title(r"(a) Raw Rényi-2 entropy with even–odd oscillations ($L = 16$)")
        ax_a.legend(loc="lower center", ncol=2, fontsize=7.6, columnspacing=1.0)

        # Panel (b): Uniform-filtered impurity Rényi-2 entropy S_imp(l)
        ent_palette = {5.0: (plotting.BLUE, "o"), 10.0: (plotting.TEAL, "s"), 20.0: (plotting.RUST, "^")}
        for ug in (5.0, 10.0, 20.0):
            color, marker = ent_palette[ug]
            sub = sorted(
                [r for r in ent if math.isclose(float(r["u_over_gamma"]), ug) and int(r["l"]) >= 1],
                key=lambda r: int(r["l"]),
            )
            ax_b.plot(
                [int(r["l"]) for r in sub],
                [float(r["S_imp_U"]) for r in sub],
                color=color,
                marker=marker,
                lw=1.45,
                ms=4.6,
                label=rf"$U/\Gamma = {ug:g}$ ($L=16,\,M=8$)",
            )

        # Mark L=60 GPU M=16 values at l=1 from hpc_summary.csv
        for param_str, ug, color in [("U/G=5.0", 5.0, plotting.BLUE), ("U/G=10.0", 10.0, plotting.TEAL)]:
            row_h = next(
                (
                    r
                    for r in hpc
                    if r["model"] == "siam"
                    and int(r["size"]) == 60
                    and r["param"] == param_str
                    and r["S_imp_l1"] != ""
                ),
                None,
            )
            if row_h is not None:
                ax_b.plot(
                    [1.0],
                    [float(row_h["S_imp_l1"])],
                    "*",
                    color=color,
                    mec=plotting.INK,
                    mew=0.6,
                    ms=8.5,
                    zorder=6,
                    label=rf"$L=60,\,M=16$ ($U/\Gamma={ug:g},\,l=1$)",
                )

        ax_b.axhline(math.log(2.0), color=plotting.INK, ls="--", lw=1.05, label=r"$\ln 2$ (Kondo singlet)")
        ax_b.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.8)
        ax_b.set_xlim(0.6, 14.4)
        ax_b.set_ylim(-0.07, 0.78)
        ax_b.set_xlabel(r"Bath cut length $l$ (sites)")
        ax_b.set_ylabel(r"Impurity entropy $S_{\mathrm{imp}}(l)$ (nats)")
        ax_b.set_title(r"(b) Uniform impurity Rényi-2 entropy across $U/\Gamma$")
        ax_b.legend(loc="upper right", bbox_to_anchor=(0.99, 0.87), fontsize=7.2)

        ax_r = ax_b.twinx()
        ax_r.spines["top"].set_visible(False)
        ax_r.spines["right"].set_visible(True)
        ax_r.spines["right"].set_color(plotting.GRAY)
        ax_r.spines["right"].set_linewidth(0.55)
        ax_r.set_ylim(-0.07 / math.log(2.0), 0.78 / math.log(2.0))
        ax_r.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax_r.set_ylabel(r"$S_{\mathrm{imp}}(l) / \ln 2$", color=plotting.INK)

        _save_webp(fig, "repro_2105_fig5_renyi2.webp")


def plot_2105_fig6_2ck() -> None:
    """1x2 figure matching arXiv:2105.01088 Fig. 6 (2CK K_U(r) sign change + GPU bath scaling)."""
    kondo = _read_csv(HERE / "two_channel_kondo.csv")
    hpc = _read_csv(HERE / "hpc_summary.csv")

    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.1))
        fig.get_layout_engine().set(w_pad=0.14, h_pad=0.10, wspace=0.08)
        ax_a, ax_b = axes

        g_styles = {
            0.25: (plotting.BLUE, "o", "-"),
            0.50: (plotting.TEAL, "s", "-"),
            0.70: (plotting.GOLD, "D", "--"),
            1.00: (plotting.RUST, "^", "-"),
            1.50: (plotting.PLUM, "v", "-"),
        }
        gs_all = [0.25, 0.50, 0.70, 1.00, 1.50]
        ku_r3_16 = []
        for gv in gs_all:
            color, marker, ls = g_styles[gv]
            sub = sorted(
                [r for r in kondo if math.isclose(float(r["g"]), gv) and int(r["r"]) >= 3],
                key=lambda r: int(r["r"]),
            )
            rv = [int(r["r"]) for r in sub]
            ku = [float(r["K_U"]) for r in sub]
            ku_r3_16.append(ku[0])
            tag = r" ($\approx g^*$)" if math.isclose(gv, 0.70) else ""
            ax_a.plot(
                rv,
                ku,
                color=color,
                marker=marker,
                ls=ls,
                lw=1.45,
                ms=4.8,
                label=rf"$g = {gv:g}${tag}",
            )

        ax_a.axhline(0.0, color=plotting.INK, ls=":", lw=0.9)
        ax_a.set_yscale("symlog", linthresh=0.01)
        ax_a.axhspan(-0.01, 0.01, color=plotting.GRAY, alpha=0.11, zorder=0)
        ax_a.set_ylim(-0.075, 0.38)
        ax_a.set_xticks([3, 4, 5, 6, 7])
        ax_a.set_xlabel(r"Distance from impurity $r$")
        ax_a.set_ylabel(r"Uniform spin correlation $K_U(r)$")
        ax_a.set_title(r"(a) 2CK sign reversal ($2L = 16,\,M = 12$)")
        ax_a.legend(loc="upper right", fontsize=7.3, ncol=2, columnspacing=0.8)
        ax_a.text(3.05, 0.09, r"Weak ($g < g^*$): $K_U > 0$", fontsize=7.4, color=plotting.BLUE)
        ax_a.text(3.05, -0.056, r"Strong ($g > g^*$): $K_U < 0$", fontsize=7.4, color=plotting.PLUM)

        # Panel (b): Bath-size scaling of K_U(r=3) vs g for 2L=16, 60, 100
        ax_b.axhline(0.0, color=plotting.INK, ls=":", lw=0.9)
        ax_b.axvline(0.70, color=plotting.GRAY, ls="--", lw=0.85, alpha=0.8)
        ax_b.plot(
            gs_all,
            ku_r3_16,
            "o-",
            color=plotting.BLUE,
            lw=1.4,
            ms=5.0,
            label=r"$2L = 16$ ($M = 12$)",
        )
        for sz, color, marker in [(60, plotting.TEAL, "s"), (100, plotting.RUST, "^")]:
            sub_h = [r for r in hpc if r["model"] == "2ck" and int(r["size"]) == sz]
            g_h = [float(r["param"].split("=")[1]) for r in sub_h]
            ku_h = [float(r["K_U_r3"]) for r in sub_h]
            order = np.argsort(g_h)
            ax_b.plot(
                np.array(g_h)[order],
                np.array(ku_h)[order],
                f"{marker}-",
                color=color,
                lw=1.45,
                ms=5.0,
                label=rf"$2L = {sz}$ ($M = 24$, GPU)",
            )
        ax_b.text(0.73, 0.036, r"$g^* \approx 0.70$", fontsize=8.0, color=plotting.INK)
        ax_b.set_xlim(0.18, 1.58)
        ax_b.set_ylim(-0.032, 0.052)
        ax_b.set_xlabel(r"Dimensionless Kondo coupling $g = J / (4t)$")
        ax_b.set_ylabel(r"Uniform spin correlation $K_U(r = 3)$")
        ax_b.set_title(r"(b) Fixed-point scaling across bath size")
        ax_b.legend(loc="upper right", fontsize=7.8)

        _save_webp(fig, "repro_2105_fig6_2ck.webp")


def plot_2105_ed_verification() -> None:
    """Standalone 1x2 validation figure: exact 6-site Fock-ED error in energy and correlations."""
    ed = _read_csv(HERE / "ed_verification.csv")
    siam_ed = sorted([r for r in ed if r["task.model"] == "siam"], key=lambda r: int(r["task.M"]))
    kondo_ed = sorted([r for r in ed if r["task.model"] == "2ck"], key=lambda r: int(r["task.M"]))

    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8))
        fig.get_layout_engine().set(w_pad=0.14, h_pad=0.10, wspace=0.08)
        ax_a, ax_b = axes

        ax_a.plot(
            [int(r["task.M"]) for r in siam_ed],
            [float(r["abs_err"]) for r in siam_ed],
            "o-",
            color=plotting.BLUE,
            lw=1.55,
            ms=5.2,
            label=r"SIAM ($L=6,\ U=2,\ t'=0.6$)",
        )
        ax_a.plot(
            [int(r["task.M"]) for r in kondo_ed],
            [float(r["abs_err"]) for r in kondo_ed],
            "s-",
            color=plotting.RUST,
            lw=1.55,
            ms=5.0,
            label=r"2CK ($2L=6,\ t=0.5,\ J=1.0$)",
        )
        ax_a.set_yscale("log")
        ax_a.set_xticks([1, 2, 4, 8, 12, 16])
        ax_a.set_xlabel(r"Gaussian rank $M$")
        ax_a.set_ylabel(r"Energy error $E_M - E_{\mathrm{ED}}$")
        ax_a.set_title(r"(a) Ground-state energy vs. exact Fock ED ($\dim = 400$)")
        ax_a.legend(loc="upper right", fontsize=7.8)

        ax_b.plot(
            [int(r["task.M"]) for r in siam_ed],
            [float(r["max_C_err"]) for r in siam_ed],
            "o-",
            color=plotting.BLUE,
            lw=1.55,
            ms=5.2,
            label=r"SIAM ($L=6$)",
        )
        ax_b.plot(
            [int(r["task.M"]) for r in kondo_ed],
            [float(r["max_C_err"]) for r in kondo_ed],
            "s-",
            color=plotting.RUST,
            lw=1.55,
            ms=5.0,
            label=r"2CK ($2L=6$)",
        )
        ax_b.set_yscale("log")
        ax_b.set_xticks([1, 2, 4, 8, 12, 16])
        ax_b.set_xlabel(r"Gaussian rank $M$")
        ax_b.set_ylabel(r"Max correlation error $\max_r |C_M(r) - C_{\mathrm{ED}}(r)|$")
        ax_b.set_title(r"(b) Spin–spin correlations vs. exact Fock ED")
        ax_b.legend(loc="upper right", fontsize=7.8)

        _save_webp(fig, "repro_2105_ed_verification.webp")


def main() -> None:
    plot_2105_fig1_siam_var()
    plot_2105_fig5_renyi2()
    plot_2105_fig6_2ck()
    plot_2105_ed_verification()
    print(f"Generated 4 impurity LCGS gallery figures in {ASSETS_DIR}")


if __name__ == "__main__":
    main()
