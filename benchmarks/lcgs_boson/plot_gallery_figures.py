"""Generate 1-to-1 gallery figures for the bosonic multi-Gaussian AD-TDVP benchmarks.

Reads the saved CSV trajectories in ``benchmarks/lcgs_boson/``
(``kerr_trajectories.csv``, ``bose_hubbard_trajectories.csv``, ``summary.csv``),
evaluates the exact phase-space Wigner function of the ``M = 6`` Kerr cat state at
``t = T_rev / 2`` (~7.8 s CPU), and writes spacious WebP figures to
``docs/assets/benchmarks/lcgs/`` (preserving ``repro_fig1_boson_tdvp.webp`` intact
for external README/index hero references).
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
import tempfile

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from benchmarks.lcgs_boson.run_boson_tdvp import KerrRevival, _seed_kerr
from docs.scripts.render_figure import render_figure_to_webp
import gaussianx as ng
from gaussianx import plotting
from gaussianx.operator import BoseHubbard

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


def _format_de(dE_max: float) -> str:
    exp_e = int(math.floor(math.log10(max(dE_max, 1e-16))))
    mant_e = dE_max / (10.0**exp_e)
    return rf"$|\Delta E|\!\leq\!{mant_e:.1f}\!\times\!10^{{{exp_e}}}$"


def _compute_kerr_cat_wigner() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evolve M=6 coherent Kerr state to t = T_rev / 2 (~7.8 s) and evaluate exact W(q, p)."""
    with jax.enable_x64():
        model = KerrRevival()
        H = BoseHubbard(jnp.array([[model.omega]]), jnp.array([model.K]))
        init = _seed_kerr(model, 6)
        n_steps = int(round((2.0 * math.pi) / 0.002))
        dt_exact = (2.0 * math.pi) / n_steps
        final_state = ng.driver.RealTime(H, init, dt=dt_exact, integrator="gl4").run(n_steps)
        coeffs = np.asarray(final_state.coeffs, dtype=np.complex128)
        dR = np.asarray(final_state.branches.Delta_R, dtype=np.float64)
        alphas = 0.5 * (dR[:, 0] + 1j * dR[:, 1])

    qs = np.linspace(-3.8, 3.8, 161)
    ps = np.linspace(-3.8, 3.8, 161)
    Q, P = np.meshgrid(qs, ps)
    beta = (Q + 1j * P) / math.sqrt(2.0)
    W = np.zeros_like(Q)
    for a in range(len(alphas)):
        for b in range(len(alphas)):
            aa, ab = alphas[a], alphas[b]
            expo = (
                -2.0 * np.abs(beta) ** 2
                + 2.0 * beta * np.conj(ab)
                + 2.0 * np.conj(beta) * aa
                - np.conj(ab) * aa
                - 0.5 * abs(aa) ** 2
                - 0.5 * abs(ab) ** 2
            )
            W += np.real(np.conj(coeffs[b]) * coeffs[a] * np.exp(expo)) / math.pi
    return qs, ps, W


def plot_2103_kerr_cat_revival() -> None:
    """1x3 figure: Kerr <x(t)>, infidelity 1 - F(t), and t = T_rev/2 2-cat Wigner function."""
    traj = _read_csv(HERE / "kerr_trajectories.csv")
    summ = _read_csv(HERE / "summary.csv")
    de_map = {
        int(r["n_branches"]): float(r["energy_drift"])
        for r in summ
        if r["model_name"] == "KerrRevival"
    }

    t_k = np.array([float(r["t"]) for r in traj])
    tau_k = t_k / (4.0 * math.pi)
    x_ed = np.array([float(r["x_ed"]) for r in traj])
    qs, ps, W = _compute_kerr_cat_wigner()

    colors = {1: plotting.GRAY, 4: plotting.GOLD, 6: plotting.RUST, 8: plotting.BLUE}
    lss = {1: "--", 4: "-", 6: "-", 8: "-"}

    with plotting.style():
        fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.55), gridspec_kw={"width_ratios": [1.08, 1.08, 1.04]})
        fig.get_layout_engine().set(w_pad=0.14, h_pad=0.10, wspace=0.07)
        ax_x, ax_f, ax_w = axes

        ax_x.axvline(0.5, color=plotting.GRAY, ls=":", lw=0.75, alpha=0.7)
        ax_x.axvline(1.0, color=plotting.GRAY, ls=":", lw=0.75, alpha=0.7)
        ax_x.plot(tau_k, x_ed, color=plotting.INK, lw=1.7, label="Fock ED", zorder=5)
        for M in (1, 4, 6, 8):
            ax_x.plot(
                tau_k,
                np.array([float(r[f"x_M{M}_coh"]) for r in traj]),
                color=colors[M],
                ls=lss[M],
                lw=1.05 if M == 1 else 1.3,
                alpha=0.82 if M == 1 else 0.95,
                label=rf"$M={M}$",
                zorder=4 if M >= 6 else 3,
            )
        ax_x.text(0.515, 2.75, "2-cat", fontsize=7.6, color=plotting.GRAY, va="center")
        ax_x.text(0.985, 2.75, "revival", fontsize=7.6, color=plotting.GRAY, ha="right", va="center")
        ax_x.set_xlim(0.0, 1.03)
        ax_x.set_ylim(-3.25, 3.05)
        ax_x.set_xlabel(r"$t / T_{\mathrm{rev}}$ ($T_{\mathrm{rev}} = 2\pi / K$)")
        ax_x.set_ylabel(r"$\langle \hat{x}(t) \rangle$")
        ax_x.set_title(r"(a) Kerr collapse & revival ($\alpha_0 = 1.2$)")
        ax_x.legend(
            loc="lower center",
            ncol=5,
            fontsize=6.7,
            columnspacing=0.52,
            handlelength=1.1,
            handletextpad=0.28,
        )

        ax_f.axvline(0.5, color=plotting.GRAY, ls=":", lw=0.75, alpha=0.7)
        for M in (1, 4, 6, 8):
            fid = np.array([float(r[f"fid_M{M}_coh"]) for r in traj])
            infid = np.maximum(1.0 - fid, 1.0e-15)
            ax_f.semilogy(
                tau_k,
                infid,
                color=colors[M],
                ls=lss[M],
                lw=1.3,
                label=rf"$M={M}$ ({_format_de(de_map[M])})",
            )
        ax_f.set_xlim(0.0, 1.03)
        ax_f.set_ylim(2.0e-7, 3.0)
        ax_f.set_xlabel(r"$t / T_{\mathrm{rev}}$")
        ax_f.set_ylabel(r"Infidelity $1 - |\langle \Psi_{\mathrm{ED}} | \Psi \rangle|^2$")
        ax_f.set_title(r"(b) State infidelity & GL4 energy bound")
        ax_f.legend(loc="lower right", fontsize=7.1, handlelength=1.4)

        sc = plotting.signed_colors()
        vmax = float(max(abs(W.min()), abs(W.max())))
        im = ax_w.imshow(
            W,
            origin="lower",
            extent=[qs[0], qs[-1], ps[0], ps[-1]],
            cmap=sc["cmap"],
            vmin=-vmax,
            vmax=vmax,
            aspect="equal",
            interpolation="bilinear",
        )
        cbar = fig.colorbar(im, ax=ax_w, fraction=0.046, pad=0.04)
        cbar.set_label(r"$W(q, p)$", fontsize=8.0)
        cbar.ax.tick_params(labelsize=7.2)
        ax_w.set_xlim(-3.8, 3.8)
        ax_w.set_ylim(-3.8, 3.8)
        ax_w.set_xticks([-3, 0, 3])
        ax_w.set_yticks([-3, 0, 3])
        ax_w.set_xlabel(r"$q$ (units of $\sqrt{\hbar}$)")
        ax_w.set_ylabel(r"$p$ (units of $\sqrt{\hbar}$)")
        ax_w.set_title(r"(c) $M=6$ cat Wigner at $t = T_{\mathrm{rev}}/2$")

        _save_webp(fig, "repro_2103_kerr_cat_revival.webp")


def plot_2507_bh_dimer_tdvp() -> None:
    """1x2 figure: Bose–Hubbard dimer imbalance and state fidelity vs exact 2-mode Fock ED."""
    traj = _read_csv(HERE / "bose_hubbard_trajectories.csv")
    summ = _read_csv(HERE / "summary.csv")
    de_map = {
        (int(r["n_branches"]), r["ansatz"]): float(r["energy_drift"])
        for r in summ
        if r["model_name"] == "BoseHubbardDimer"
    }

    t_b = np.array([float(r["t"]) for r in traj])
    z_ed = np.array([float(r["imbalance_ed"]) for r in traj])

    bh_specs = [
        (1, "coh", "coherent", plotting.GRAY, "--", r"$M=1$"),
        (4, "coh", "coherent", plotting.GOLD, "-", r"$M=4$"),
        (8, "coh", "coherent", plotting.BLUE, "-", r"$M=8$"),
        (4, "sq", "squeezed", plotting.TEAL, "-.", r"$M=4$ sq."),
    ]

    with plotting.style():
        fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))
        fig.get_layout_engine().set(w_pad=0.14, h_pad=0.10, wspace=0.08)
        ax_z, ax_f = axes

        ax_z.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.7, alpha=0.7)
        ax_z.plot(t_b, z_ed, color=plotting.INK, lw=1.7, label="Fock ED", zorder=5)
        for M, tag, _, color, ls, lbl in bh_specs:
            ax_z.plot(
                t_b,
                np.array([float(r[f"imbalance_M{M}_{tag}"]) for r in traj]),
                color=color,
                ls=ls,
                lw=1.05 if M == 1 else 1.35,
                alpha=0.82 if M == 1 else 0.95,
                label=lbl,
                zorder=4 if (M >= 8 or tag == "sq") else 3,
            )
        ax_z.set_xlim(0.0, float(t_b[-1]))
        ax_z.set_ylim(-2.12, 1.72)
        ax_z.set_xlabel(r"Time $J t$")
        ax_z.set_ylabel(r"Imbalance $\langle \hat{n}_0 - \hat{n}_1 \rangle$")
        ax_z.set_title(r"(a) Bose–Hubbard dimer ($J = 1,\,U = 0.8$)")
        ax_z.legend(
            loc="lower center",
            ncol=5,
            fontsize=7.3,
            columnspacing=0.7,
            handlelength=1.25,
            handletextpad=0.35,
        )

        for M, tag, ansatz, color, ls, lbl in bh_specs:
            ax_f.plot(
                t_b,
                np.array([float(r[f"fid_M{M}_{tag}"]) for r in traj]),
                color=color,
                ls=ls,
                lw=1.35,
                label=rf"{lbl} ({_format_de(de_map[(M, ansatz)])})",
            )
        ax_f.set_xlim(0.0, float(t_b[-1]))
        ax_f.set_ylim(0.0, 1.06)
        ax_f.set_xlabel(r"Time $J t$")
        ax_f.set_ylabel(r"Fidelity $|\langle \Psi_{\mathrm{ED}}(t) | \Psi(t) \rangle|^2$")
        ax_f.set_title(r"(b) Bose–Hubbard fidelity vs. Fock ED ($n_{\max} = 12$)")
        ax_f.legend(loc="center right", bbox_to_anchor=(0.98, 0.44), fontsize=7.4, handlelength=1.5)

        _save_webp(fig, "repro_2507_bh_dimer_tdvp.webp")


def main() -> None:
    plot_2103_kerr_cat_revival()
    plot_2507_bh_dimer_tdvp()
    print(f"Generated 2 bosonic LCGS gallery figures in {ASSETS_DIR}")


if __name__ == "__main__":
    main()
