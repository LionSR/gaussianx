"""Generate clean 1-to-1 gallery WebP figures for NGSMPS (arXiv:2607.08176) from saved CSVs.

Reads:
  - benchmarks/ngsmps/exact_check_2x4.csv
  - benchmarks/ngsmps/cylinder_2x6_crossover.csv
  - benchmarks/ngsmps/bond_convergence_2x6.csv

Writes (under docs/assets/benchmarks/wang_2020_ngsed/):
  - repro_2607_fig9_benchmark.webp   (2607.08176 Fig. 9: 2x4 exact cross-check & 2x6 bond convergence)
  - repro_2607_fig3_cylinder.webp    (2607.08176 Fig. 3: 2x6 cylinder AFM-CDW crossover & dressing)
"""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from docs.scripts.render_figure import render_figure_to_webp
from gaussianx import plotting

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "benchmarks" / "wang_2020_ngsed"


def _load_csv(path: Path, str_cols: set[str] | None = None) -> list[dict]:
    str_cols = str_cols or set()
    rows: list[dict] = []
    with path.open("r", newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append({k: (v if k in str_cols else float(v)) for k, v in row.items()})
    return rows


def _save_webp(fig: plt.Figure, dst: Path) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        pdf_path = Path(tmpdir) / f"{dst.stem}.pdf"
        plotting.savepdf(fig, pdf_path)
        plt.close(fig)
        render_figure_to_webp(pdf_path, dst, dpi=220, max_width=1400)


def plot_2607_fig9(exact_rows: list[dict], conv_rows: list[dict]) -> None:
    """arXiv:2607.08176 Fig. 9 — 2x4 exact NGSED vs NGSMPS cross-check & 2x6 chi convergence."""
    with plotting.style():
        fig, (ax_a, ax_b, ax_c) = plt.subplots(3, 1, figsize=(5.8, 7.8))

        lams = np.array([r["lam"] for r in exact_rows])

        # (a) 2x4 exact observables cross-check: N(pi,pi), S(pi,pi), n_d (analog of Fig. 9a-b)
        (l1,) = ax_a.plot(lams, [r["N_pi_ed"] for r in exact_rows], "-", color=plotting.RUST, lw=1.3, label=r"$N(\pi,\pi)$ ED")
        ax_a.plot(lams, [r["N_pi_mps"] for r in exact_rows], "o", color=plotting.RUST, mfc="white", ms=4.8, mew=1.1)
        (l2,) = ax_a.plot(lams, [r["S_pi_ed"] for r in exact_rows], "-", color=plotting.BLUE, lw=1.3, label=r"$S(\pi,\pi)$ ED")
        ax_a.plot(lams, [r["S_pi_mps"] for r in exact_rows], "s", color=plotting.BLUE, mfc="white", ms=4.5, mew=1.1)
        ax_a.set_xlabel(r"$\lambda = g^2 / (t \omega_0)$")
        ax_a.set_ylabel(r"Staggered structure factor")
        ax_a.set_title(r"(a) $2\times 4$ observables: Exact NGSED (lines) vs. NGSMPS $\chi=192$ (open)")

        ax_a2 = ax_a.twinx()
        ax_a2.spines["top"].set_visible(False)
        ax_a2.spines["right"].set_visible(True)
        ax_a2.spines["right"].set_color(plotting.TEAL)
        (l3,) = ax_a2.plot(lams, [r["n_d_ed"] for r in exact_rows], "--", color=plotting.TEAL, lw=1.2, label=r"$n_d$ (right)")
        ax_a2.plot(lams, [r["n_d_mps"] for r in exact_rows], "^", color=plotting.TEAL, mfc="white", ms=4.6, mew=1.1)
        ax_a2.set_ylabel(r"Double occupancy $n_d$", color=plotting.TEAL)
        ax_a2.tick_params(axis="y", colors=plotting.TEAL, labelsize=8)
        ax_a2.set_ylim(0.08, 0.48)
        ax_a.legend(handles=[l1, l2, l3], loc="upper left", fontsize=7.5)

        # (b) 2x4 exact energy cross-check with clean upper-right residual inset
        e_ed = np.array([r["E_per_site_ed"] for r in exact_rows])
        e_mps = np.array([r["E_per_site_mps"] for r in exact_rows])
        de = np.maximum(np.array([r["abs_dE_per_site"] for r in exact_rows]), 1e-13)
        ax_b.plot(lams, e_ed, "-", color=plotting.INK, lw=1.35, label=r"Exact NGSED ($D = 4{,}900$)")
        ax_b.plot(lams, e_mps, "o", color=plotting.BLUE, mfc="white", ms=5.0, mew=1.2, label=r"NGSMPS ($\chi = 192$)")
        ax_b.set_xlabel(r"$\lambda = g^2 / (t \omega_0)$")
        ax_b.set_ylabel(r"$E / N$ [$t$]")
        ax_b.set_title(r"(b) $2\times 4$ exact energy cross-check ($U=3t,\; \omega_0=2t$)")
        ax_b.legend(loc="lower left", fontsize=7.6)

        ax_in = ax_b.inset_axes([0.56, 0.54, 0.41, 0.40])
        ax_in.set_facecolor("white")
        ax_in.semilogy(lams, de, "s-", color=plotting.RUST, ms=3.2, lw=1.0)
        ax_in.set_ylabel(r"$|\Delta E|/N$", fontsize=7.2, labelpad=1.5)
        ax_in.set_xlabel(r"$\lambda$", fontsize=7.2, labelpad=1.0)
        ax_in.tick_params(labelsize=6.8)
        ax_in.set_ylim(1e-13, 1e-6)
        ax_in.set_yticks([1e-12, 1e-9, 1e-6])

        # (c) 2x6 bond-dimension convergence vs static full Lang-Firsov
        for lam_val, color, marker, label in (
            (0.8, plotting.BLUE, "o", r"NGSMPS AFM ($\lambda = 0.8$)"),
            (2.4, plotting.RUST, "s", r"NGSMPS CDW ($\lambda = 2.4$)"),
        ):
            sub = [r for r in conv_rows if r["ansatz"] == "ngsmps" and abs(r["lam"] - lam_val) < 1e-9]
            sub.sort(key=lambda r: int(r["max_bond"]))
            chis = np.array([int(r["max_bond"]) for r in sub])
            es = np.array([r["E_per_site"] for r in sub])
            errs = np.maximum(es[:-1] - es[-1], 1e-10)
            ax_c.semilogy(chis[:-1], errs, f"{marker}-", color=color, ms=4.4, lw=1.3, label=label)

            sub_lf = [r for r in conv_rows if r["ansatz"] == "full_lf" and abs(r["lam"] - lam_val) < 1e-9]
            if sub_lf:
                gap = max(sub_lf[-1]["E_per_site"] - es[-1], 1e-10)
                ax_c.axhline(gap, color=color, ls=":", lw=1.15, label=rf"Static LF gap ($\lambda = {lam_val:.1f}$)")

        ax_c.set_xlabel(r"MPS bond dimension $\chi$")
        ax_c.set_ylabel(r"$(E(\chi) - E(\chi_{\max})) / N$ [$t$]")
        ax_c.set_ylim(4e-7, 2.5)
        ax_c.set_title(r"(c) $2\times 6$ bond-dimension convergence ($\chi_{\max} = 96$)")
        ax_c.legend(
            loc="upper right",
            bbox_to_anchor=(1.0, 0.85),
            ncol=2,
            columnspacing=0.9,
            handlelength=1.4,
            fontsize=6.8,
            frameon=False,
        )

        _save_webp(fig, ASSETS_DIR / "repro_2607_fig9_benchmark.webp")


def plot_2607_fig3(cross_rows: list[dict]) -> None:
    """arXiv:2607.08176 Fig. 3 — Beyond-ED 2x6 cylinder AFM-CDW crossover & dressing."""
    with plotting.style():
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(9.0, 4.1))

        lams = np.array([r["lam"] for r in cross_rows])
        n_pi = np.array([r["N_pi"] for r in cross_rows])
        s_pi = np.array([r["S_pi"] for r in cross_rows])
        n_d = np.array([r["n_d"] for r in cross_rows])

        # (a) Beyond-ED 2x6 cylinder crossover
        l0 = ax_l.axvline(1.5, color=plotting.GRAY, ls="--", lw=0.95, label=r"$\lambda = U/(2t) = 1.5$")
        (l1,) = ax_l.plot(lams, n_pi, "o-", color=plotting.RUST, ms=4.3, lw=1.3, label=r"$N(\pi,\pi)$ (CDW)")
        (l2,) = ax_l.plot(lams, s_pi, "s-", color=plotting.BLUE, ms=4.1, lw=1.3, label=r"$S(\pi,\pi)$ (AFM)")
        ax_l.set_xlabel(r"$\lambda = g^2 / (t \omega_0)$")
        ax_l.set_ylabel(r"Staggered structure factor")
        ax_l.set_title(r"(a) $2\times 6$ cylinder crossover ($N=12,\; D=8.5\times 10^5$)")

        ax_l2 = ax_l.twinx()
        ax_l2.spines["top"].set_visible(False)
        ax_l2.spines["right"].set_visible(True)
        ax_l2.spines["right"].set_color(plotting.TEAL)
        (l3,) = ax_l2.plot(lams, n_d, "^:", color=plotting.TEAL, ms=4.0, lw=1.2, label=r"$n_d$ (right axis)")
        ax_l2.set_ylabel(r"Double occupancy $n_d$", color=plotting.TEAL)
        ax_l2.tick_params(axis="y", colors=plotting.TEAL, labelsize=8)
        ax_l2.set_ylim(0.0, 0.56)
        ax_l.legend(handles=[l0, l1, l2, l3], loc="upper left", fontsize=7.5)

        # (b) Real-space polaron cloud & bandwidth renormalization
        nz = lams > 0.0
        w_bulk = np.array([r["w_bulk_ratio"] for r in cross_rows])[nz]
        w_edge = np.array([r["w_edge_ratio"] for r in cross_rows])[nz]
        t_eff = np.array([r["t_eff_ratio"] for r in cross_rows])
        n_ph = np.array([r["n_ph"] for r in cross_rows])

        ax_r.axvline(1.5, color=plotting.GRAY, ls="--", lw=0.95)
        (c1,) = ax_r.plot(
            lams[nz], w_bulk, "o-", color=plotting.BLUE, ms=4.1, lw=1.3,
            label=r"$\langle W_{ii}\rangle_{\mathrm{bulk}}/(g/\omega_0)$",
        )
        (c2,) = ax_r.plot(
            lams[nz], w_edge, "d--", color=plotting.PLUM, ms=4.0, lw=1.3,
            label=r"$\langle W_{ii}\rangle_{\mathrm{edge}}/(g/\omega_0)$",
        )
        (c3,) = ax_r.plot(
            lams, t_eff, "s-", color=plotting.RUST, ms=4.0, lw=1.3,
            label=r"$\langle t_{\mathrm{eff}}\rangle / t$",
        )
        ax_r.set_xlabel(r"$\lambda = g^2 / (t \omega_0)$")
        ax_r.set_ylabel(r"Dressing / renormalization ratio")
        ax_r.set_ylim(-0.04, 1.28)
        ax_r.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax_r.set_title(r"(b) Inhomogeneous polaron cloud & bandwidth ($2\times 6$)")

        ax_r2 = ax_r.twinx()
        ax_r2.spines["top"].set_visible(False)
        ax_r2.spines["right"].set_visible(True)
        ax_r2.spines["right"].set_color(plotting.GOLD)
        (c4,) = ax_r2.plot(lams, n_ph, "v:", color=plotting.GOLD, ms=4.0, lw=1.2, label=r"$n_{\mathrm{ph}}$ (right axis)")
        ax_r2.set_ylabel(r"Phonon density $n_{\mathrm{ph}}$", color=plotting.GOLD)
        ax_r2.tick_params(axis="y", colors=plotting.GOLD, labelsize=8)
        ax_r2.set_ylim(-0.1, 3.0)
        ax_r.legend(handles=[c1, c2, c3, c4], loc="upper left", ncol=2, fontsize=6.9, columnspacing=0.8)

        _save_webp(fig, ASSETS_DIR / "repro_2607_fig3_cylinder.webp")


def main() -> None:
    exact_rows = _load_csv(BENCH_DIR / "exact_check_2x4.csv")
    cross_rows = _load_csv(BENCH_DIR / "cylinder_2x6_crossover.csv")
    conv_rows = _load_csv(BENCH_DIR / "bond_convergence_2x6.csv", str_cols={"ansatz"})

    plot_2607_fig9(exact_rows, conv_rows)
    plot_2607_fig3(cross_rows)
    print(f"Rendered 2 NGSMPS gallery figures to {ASSETS_DIR}")


if __name__ == "__main__":
    main()
