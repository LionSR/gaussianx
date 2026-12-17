"""Fig. 1: Exact-phonon Fock ED validation, NGSED convergence (1910.01792 Fig. 2), and pure Holstein crossover (Fig. 3).

Outputs:
  - benchmarks/ngsed/fig1_holstein.csv
  - benchmarks/ngsed/fig1_validation_and_holstein.pdf
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import time

import jax
import numpy as np

from gaussianx import plotting
from gaussianx.models.ngsed import (
    PeriodicLattice,
    exact_hubbard_holstein_ed,
    ngsed_observables,
    solve_ngsed_ground,
)

OUT_DIR = Path(__file__).resolve().parent


def _build_lattice(name: str) -> PeriodicLattice:
    if name == "tilted_8":
        return PeriodicLattice.tilted_8()
    if name == "tilted_10":
        return PeriodicLattice.tilted_10()
    if name == "square_2x2":
        return PeriodicLattice.square(2, 2)
    if name == "square_4x4":
        return PeriodicLattice.square(4, 4)
    raise ValueError(f"Unknown lattice {name!r}.")


def compute_all(primary_name: str = "tilted_8", *, include_10site: bool = True) -> dict[str, list[dict]]:
    t_start = time.perf_counter()
    rows: list[dict] = []

    # ------------------------------------------------------------------
    # Panel (a): Exact coupled electron-phonon Fock ED vs NGSED on 2-site & 2x2
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    dimer = PeriodicLattice.dimer()
    lat4 = PeriodicLattice.square(2, 2)

    lam_ed_grid = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    for omega in (0.5, 1.0, 5.0):
        # 2-site dimer (exact Fock ED with n_ph_max = 32 -> machine-converged even at ω=0.5, λ=3)
        for lam in lam_ed_grid:
            g = math.sqrt(lam * omega)
            U_val = 2.0
            ed = exact_hubbard_holstein_ed(dimer, 1, 1, U=U_val, omega=omega, g=g, n_ph_max=32)
            st = solve_ngsed_ground(dimer, 1, 1, U=U_val, omega=omega, g=g)
            obs = ngsed_observables(dimer, st, U=U_val, omega=omega, g=g)
            rows.append(
                {
                    "panel": "a_ed_dimer",
                    "lattice": "dimer_2",
                    "N": 2,
                    "u": U_val,
                    "omega": omega,
                    "lambda": lam,
                    "iter": 0,
                    "E_per_site": float(obs["E_per_site"]),
                    "E_ed_per_site": float(ed["E_per_site"]),
                    "dE_iter": 0.0,
                    "N_pi": float(obs["N_pi"]),
                    "N_pi_ed": float(ed["N_pi"]),
                    "S_pi": float(obs["S_pi"]),
                    "P_s": float(obs["P_s"]),
                    "P_s_ed": float(ed["P_s"]),
                    "P_d": 0.0,
                    "P_d_ed": 0.0,
                }
            )

        # 4-site 2x2 square (exact 3-coupled-mode Fock ED with total cutoff n_ph_max = 9)
        lam_4_grid = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0] if omega >= 1.0 else [0.0, 0.5, 1.0, 1.5, 2.0]
        for lam in lam_4_grid:
            g = math.sqrt(lam * omega)
            U_val = 2.0
            nph = 10 if omega <= 1.0 else 8
            ed4 = exact_hubbard_holstein_ed(lat4, 2, 2, U=U_val, omega=omega, g=g, n_ph_max=nph)
            st4 = solve_ngsed_ground(lat4, 2, 2, U=U_val, omega=omega, g=g)
            obs4 = ngsed_observables(lat4, st4, U=U_val, omega=omega, g=g)
            rows.append(
                {
                    "panel": "a_ed_2x2",
                    "lattice": "square_2x2",
                    "N": 4,
                    "u": U_val,
                    "omega": omega,
                    "lambda": lam,
                    "iter": 0,
                    "E_per_site": float(obs4["E_per_site"]),
                    "E_ed_per_site": float(ed4["E_per_site"]),
                    "dE_iter": 0.0,
                    "N_pi": float(obs4["N_pi"]),
                    "N_pi_ed": float(ed4["N_pi"]),
                    "S_pi": float(obs4["S_pi"]),
                    "P_s": float(obs4["P_s"]),
                    "P_s_ed": float(ed4["P_s"]),
                    "P_d": float(obs4["P_d"]),
                    "P_d_ed": float(ed4["P_d"]),
                }
            )
    print(f"[fig1] Panel (a) exact-phonon ED vs NGSED done in {time.perf_counter() - t0:.2f}s")

    # ------------------------------------------------------------------
    # Panel (b): Convergence vs iteration on 8-site tilted cluster (1910.01792 Fig. 2)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    lat_main = _build_lattice(primary_name)
    N_main = lat_main.n_sites
    n_half = N_main // 2
    lam_conv, om_conv = 2.0, 5.0
    g_conv = math.sqrt(lam_conv * om_conv)

    for u_val in (0.0, 5.0, 10.0):
        st_c, hist_c = solve_ngsed_ground(
            lat_main,
            n_half,
            n_half,
            U=u_val,
            omega=om_conv,
            g=g_conv,
            init_lam_frac=0.5,
            multi_start=False,
            max_iter=50,
            tol=1e-13,
            return_history=True,
        )
        e_star = hist_c[-1]
        for k, e_k in enumerate(hist_c):
            rows.append(
                {
                    "panel": "b_convergence",
                    "lattice": primary_name,
                    "N": N_main,
                    "u": u_val,
                    "omega": om_conv,
                    "lambda": lam_conv,
                    "iter": k + 1,
                    "E_per_site": e_k / N_main,
                    "E_ed_per_site": e_star / N_main,
                    "dE_iter": max((e_k - e_star) / N_main, 1e-15),
                    "N_pi": 0.0,
                    "N_pi_ed": 0.0,
                    "S_pi": 0.0,
                    "P_s": 0.0,
                    "P_s_ed": 0.0,
                    "P_d": 0.0,
                    "P_d_ed": 0.0,
                }
            )
    print(f"[fig1] Panel (b) convergence ({primary_name}) done in {time.perf_counter() - t0:.2f}s")

    # ------------------------------------------------------------------
    # Panels (c)–(d): Pure Holstein (u = 0) E/N and N(π,π) vs λ across ω (1910.01792 Fig. 3)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    lam_hol = np.linspace(0.5, 4.5, 17)
    omegas_hol = [0.2, 0.5, 1.0, 5.0, float("inf")]

    for om in omegas_hol:
        prev_st = None
        for lam in lam_hol:
            lam_f = float(lam)
            if math.isinf(om):
                # Exact anti-adiabatic limit ω -> ∞: attractive Hubbard U_eff = -2 λ, E_shift = -λ N_e
                st = solve_ngsed_ground(
                    lat_main, n_half, n_half, U=-2.0 * lam_f, omega=1.0, g=0.0, init_state=prev_st
                )
                obs = ngsed_observables(lat_main, st, U=-2.0 * lam_f, omega=1.0, g=0.0)
                e_site = float(obs["E_per_site"]) - lam_f * (2.0 * n_half / N_main)
            else:
                g_val = math.sqrt(lam_f * om)
                # Use multi-start at weak/intermediate coupling, then adiabatic warm continuation
                # once deep in the CDW regime (where t_eff -> 0 at ω=0.2t makes uniform-λ doublon
                # states 70-fold degenerate to O(t_eff^2/λ) < 1e-16).
                if prev_st is None or (lam_f <= 2.5 and om >= 0.5):
                    st = solve_ngsed_ground(
                        lat_main,
                        n_half,
                        n_half,
                        U=0.0,
                        omega=om,
                        g=g_val,
                        multi_start=True,
                    )
                else:
                    st = solve_ngsed_ground(
                        lat_main,
                        n_half,
                        n_half,
                        U=0.0,
                        omega=om,
                        g=g_val,
                        init_state=prev_st,
                    )
                obs = ngsed_observables(lat_main, st, U=0.0, omega=om, g=g_val)
                e_site = float(obs["E_per_site"])
            prev_st = st
            rows.append(
                {
                    "panel": "cd_holstein_main",
                    "lattice": primary_name,
                    "N": N_main,
                    "u": 0.0,
                    "omega": -1.0 if math.isinf(om) else om,
                    "lambda": lam_f,
                    "iter": 0,
                    "E_per_site": e_site,
                    "E_ed_per_site": 0.0,
                    "dE_iter": 0.0,
                    "N_pi": float(obs["N_pi"]),
                    "N_pi_ed": 0.0,
                    "S_pi": float(obs["S_pi"]),
                    "P_s": float(obs["P_s"]),
                    "P_s_ed": 0.0,
                    "P_d": float(obs["P_d"]),
                    "P_d_ed": 0.0,
                }
            )
    print(f"[fig1] Panels (c-d) pure Holstein ({primary_name}) done in {time.perf_counter() - t0:.2f}s")

    # 10-site tilted finite-size check (closed shell at half-filling, D = 63,504)
    if include_10site and primary_name == "tilted_8":
        t0 = time.perf_counter()
        lat10 = PeriodicLattice.tilted_10()
        lam_10 = [0.5, 1.5, 2.5, 3.5, 4.5]
        for om in (1.0, 5.0):
            for lam_f in lam_10:
                g_val = math.sqrt(lam_f * om)
                st10 = solve_ngsed_ground(
                    lat10, 5, 5, U=0.0, omega=om, g=g_val, lanczos_m=32, multi_start=True
                )
                obs10 = ngsed_observables(lat10, st10, U=0.0, omega=om, g=g_val)
                rows.append(
                    {
                        "panel": "cd_holstein_10site",
                        "lattice": "tilted_10",
                        "N": 10,
                        "u": 0.0,
                        "omega": om,
                        "lambda": lam_f,
                        "iter": 0,
                        "E_per_site": float(obs10["E_per_site"]),
                        "E_ed_per_site": 0.0,
                        "dE_iter": 0.0,
                        "N_pi": float(obs10["N_pi"]),
                        "N_pi_ed": 0.0,
                        "S_pi": float(obs10["S_pi"]),
                        "P_s": float(obs10["P_s"]),
                        "P_s_ed": 0.0,
                        "P_d": float(obs10["P_d"]),
                        "P_d_ed": 0.0,
                    }
                )
        print(f"[fig1] 10-site finite-size check done in {time.perf_counter() - t0:.2f}s")

    print(f"[fig1] Total compute wall time: {time.perf_counter() - t_start:.2f}s")
    return {"rows": rows}


def save_csv(rows: list[dict], path: Path) -> None:
    fieldnames = [
        "panel",
        "lattice",
        "N",
        "u",
        "omega",
        "lambda",
        "iter",
        "E_per_site",
        "E_ed_per_site",
        "dE_iter",
        "N_pi",
        "N_pi_ed",
        "S_pi",
        "P_s",
        "P_s_ed",
        "P_d",
        "P_d_ed",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_csv(path: Path) -> list[dict]:
    rows = []
    with path.open("r", newline="") as f:
        for row in csv.DictReader(f):
            parsed = {}
            for k, v in row.items():
                if k in ("panel", "lattice"):
                    parsed[k] = v
                elif k in ("N", "iter"):
                    parsed[k] = int(v)
                else:
                    parsed[k] = float(v)
            rows.append(parsed)
    return rows


def plot_figure(rows: list[dict], out_pdf: Path) -> None:
    import matplotlib.pyplot as plt

    with plotting.style():
        fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.2))
        ax_a, ax_b, ax_c, ax_d = axes.ravel()

        # Colors
        pal_om = {
            0.2: "#7C3AED",
            0.5: plotting.RUST,
            1.0: "#D97706",
            5.0: plotting.BLUE,
            -1.0: plotting.INK,
        }

        # --- Panel (a): Exact Fock ED vs NGSED on 2×2 (main) + dressed P_s, P_d inset ---
        for om, lbl in [(0.5, r"$\omega=0.5t$"), (1.0, r"$\omega=t$"), (5.0, r"$\omega=5t$")]:
            sub4 = [r for r in rows if r["panel"] == "a_ed_2x2" and abs(r["omega"] - om) < 1e-9]
            lams = [r["lambda"] for r in sub4]
            e_ng = [r["E_per_site"] for r in sub4]
            e_ed = [r["E_ed_per_site"] for r in sub4]
            col = pal_om[om]
            ax_a.plot(lams, e_ng, "-", color=col, label=f"NGSED {lbl}")
            ax_a.plot(lams, e_ed, "o", color=col, mfc="white", ms=4.2, mew=1.0, label=f"ED {lbl}")

        ax_a.set_xlabel(r"$\lambda = g^2 / (t \omega)$")
        ax_a.set_ylabel(r"Ground energy $E / (N t)$")
        ax_a.set_title(r"(a) Exact Fock ED vs. NGSED ($2\times 2$, $u=2$)")
        ax_a.legend(ncol=2, loc="lower left", fontsize=7.0, columnspacing=0.9, handlelength=1.4)

        # Inset: dressed P_s and P_d agreement on 2x2 at ω = 5t
        ins = ax_a.inset_axes([0.55, 0.59, 0.42, 0.36])
        sub_hi = [r for r in rows if r["panel"] == "a_ed_2x2" and abs(r["omega"] - 5.0) < 1e-9]
        l_hi = [r["lambda"] for r in sub_hi]
        ins.plot(l_hi, [r["P_s"] for r in sub_hi], "-", color=plotting.BLUE, lw=1.0, label=r"$P_s$")
        ins.plot(l_hi, [r["P_s_ed"] for r in sub_hi], "o", color=plotting.BLUE, mfc="white", ms=3.0)
        ins.plot(l_hi, [r["P_d"] for r in sub_hi], "-", color=plotting.RUST, lw=1.0, label=r"$P_d$")
        ins.plot(l_hi, [r["P_d_ed"] for r in sub_hi], "s", color=plotting.RUST, mfc="white", ms=3.0)
        ins.set_title(r"Dressed pairing ($\omega=5t$)", fontsize=7.0, loc="left", pad=2)
        ins.tick_params(labelsize=6.5)
        ins.set_xlabel(r"$\lambda$", fontsize=6.5, labelpad=1)
        ins.legend(fontsize=6.5, loc="upper left", handlelength=1.1)

        # --- Panel (b): Variational convergence vs iteration (1910.01792 Fig. 2) ---
        u_styles = [
            (0.0, plotting.RUST, "o", r"$u = 0$ (CDW)"),
            (5.0, "#D97706", "s", r"$u = 5$ (crossover)"),
            (10.0, plotting.BLUE, "^", r"$u = 10$ (AFM)"),
        ]
        for u_val, col, mk, lbl in u_styles:
            sub = [r for r in rows if r["panel"] == "b_convergence" and abs(r["u"] - u_val) < 1e-9]
            ks = [r["iter"] for r in sub if r["dE_iter"] > 1e-14]
            des = [r["dE_iter"] for r in sub if r["dE_iter"] > 1e-14]
            if ks:
                ax_b.semilogy(ks, des, f"-{mk}", color=col, ms=3.2, label=lbl)
        ax_b.set_xlabel("NGSED outer iteration $k$")
        ax_b.set_ylabel(r"$(E^{(k)} - E^*) / (N t)$")
        ax_b.set_title(r"(b) Monotone convergence ($8$-site tilted, $\lambda=2, \omega=5t$)")
        ax_b.set_ylim(1e-13, 1.0)
        ax_b.legend(loc="upper right")

        # --- Panels (c) & (d): Pure Holstein E/N and N(π,π) vs λ across ω (1910.01792 Fig. 3) ---
        om_labels = [
            (0.2, r"$\omega = 0.2t$", "-"),
            (0.5, r"$\omega = 0.5t$", "-"),
            (1.0, r"$\omega = t$", "-"),
            (5.0, r"$\omega = 5t$", "-"),
            (-1.0, r"$\omega = \infty$ (attr. Hubbard)", "--"),
        ]
        for om, lbl, ls in om_labels:
            sub = [r for r in rows if r["panel"] == "cd_holstein_main" and abs(r["omega"] - om) < 1e-9]
            lams = [r["lambda"] for r in sub]
            col = pal_om[om]
            ax_c.plot(lams, [r["E_per_site"] for r in sub], ls, color=col, label=lbl)
            ax_d.plot(lams, [r["N_pi"] for r in sub], ls, color=col, label=lbl)

        # Overlay 10-site finite-size check markers
        sub10_1 = [r for r in rows if r["panel"] == "cd_holstein_10site" and abs(r["omega"] - 1.0) < 1e-9]
        sub10_5 = [r for r in rows if r["panel"] == "cd_holstein_10site" and abs(r["omega"] - 5.0) < 1e-9]
        if sub10_1:
            ax_c.plot(
                [r["lambda"] for r in sub10_1],
                [r["E_per_site"] for r in sub10_1],
                "o",
                color=pal_om[1.0],
                mfc="white",
                ms=4.3,
                mew=1.0,
                label=r"10-site ($\omega=t, 5t$)",
            )
            ax_d.plot(
                [r["lambda"] for r in sub10_1],
                [r["N_pi"] / (10.0 / 8.0) for r in sub10_1],  # wait: plot raw N(π,π)/N or raw N(π,π)?
                "o",
                color=pal_om[1.0],
                mfc="white",
                ms=4.3,
                mew=1.0,
            )
        if sub10_5:
            ax_c.plot(
                [r["lambda"] for r in sub10_5],
                [r["E_per_site"] for r in sub10_5],
                "s",
                color=pal_om[5.0],
                mfc="white",
                ms=4.3,
                mew=1.0,
            )
            ax_d.plot(
                [r["lambda"] for r in sub10_5],
                [r["N_pi"] / (10.0 / 8.0) for r in sub10_5],
                "s",
                color=pal_om[5.0],
                mfc="white",
                ms=4.3,
                mew=1.0,
            )

        # Wait: plot intensive N(π,π)/N in panel (d) OR raw N(π,π) consistently!
        # Let's plot intensive N(π,π)/N on a clean [0, 1] order-parameter scale so 8-site and 10-site
        # are directly comparable with ZERO rescaling tricks!
        ax_d.cla()
        for om, lbl, ls in om_labels:
            sub = [r for r in rows if r["panel"] == "cd_holstein_main" and abs(r["omega"] - om) < 1e-9]
            lams = [r["lambda"] for r in sub]
            col = pal_om[om]
            ax_d.plot(lams, [r["N_pi"] / r["N"] for r in sub], ls, color=col, label=lbl)
        if sub10_1:
            ax_d.plot(
                [r["lambda"] for r in sub10_1],
                [r["N_pi"] / r["N"] for r in sub10_1],
                "o",
                color=pal_om[1.0],
                mfc="white",
                ms=4.3,
                mew=1.0,
                label=r"10-site ($\omega=t$)",
            )
        if sub10_5:
            ax_d.plot(
                [r["lambda"] for r in sub10_5],
                [r["N_pi"] / r["N"] for r in sub10_5],
                "s",
                color=pal_om[5.0],
                mfc="white",
                ms=4.3,
                mew=1.0,
                label=r"10-site ($\omega=5t$)",
            )

        ax_c.set_xlabel(r"$\lambda = g^2 / (t \omega)$")
        ax_c.set_ylabel(r"Ground energy $E / (N t)$")
        ax_c.set_title(r"(c) Pure Holstein ($u=0$): energy vs. $\lambda$ ($8$- & $10$-site)")
        ax_c.legend(loc="lower left", fontsize=7.2)

        ax_d.set_xlabel(r"$\lambda = g^2 / (t \omega)$")
        ax_d.set_ylabel(r"CDW order parameter $N(\pi,\pi) / N$")
        ax_d.set_title(r"(d) Adiabatic-to-antiadiabatic CDW crossover ($u=0$)")
        ax_d.set_ylim(-0.03, 1.05)
        ax_d.legend(loc="lower right", fontsize=7.0, ncol=2, columnspacing=0.8)

        plotting.savepdf(fig, out_pdf)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="NGSED Fig. 1 validation & pure Holstein benchmark.")
    parser.add_argument("--lattice", default="tilted_8", choices=["tilted_8", "tilted_10", "square_2x2", "square_4x4"])
    parser.add_argument("--no-10site", action="store_true")
    parser.add_argument("--only-plot", action="store_true")
    args = parser.parse_args()

    csv_path = OUT_DIR / "fig1_holstein.csv"
    pdf_path = OUT_DIR / "fig1_validation_and_holstein.pdf"

    with jax.enable_x64():
        if args.only_plot:
            rows = load_csv(csv_path)
        else:
            data = compute_all(args.lattice, include_10site=not args.no_10site)
            rows = data["rows"]
            save_csv(rows, csv_path)
        plot_figure(rows, pdf_path)

    # Print quantitative summary for verification
    for tag in ("a_ed_dimer", "a_ed_2x2"):
        sub = [r for r in rows if r["panel"] == tag]
        errs = [abs(r["E_per_site"] - r["E_ed_per_site"]) / max(abs(r["E_ed_per_site"]), 1e-12) for r in sub]
        viols = [r["E_ed_per_site"] - r["E_per_site"] for r in sub]
        print(f"[fig1] {tag}: max rel energy err = {max(errs):.4%}, max variational violation = {max(viols):.2e}")
    print(f"[fig1] Saved {csv_path} and {pdf_path}")


if __name__ == "__main__":
    main()
