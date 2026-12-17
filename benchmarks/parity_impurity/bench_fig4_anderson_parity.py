"""Benchmark Fig. 4: Pure Anderson impurity model via AndersonParity (1904.00932 Figs. 3 & 4).

Reproduces:
  - 1904.00932 Fig. 3: SU(2)-symmetric impurity–lead spin correlations C_{x,y,z}(j) at
    eps_d = -0.5, t_0 = 1 in:
      (a) Kondo regime (U=1.0, Gamma=0.16)
      (b) Kondo regime (U=1.0, Gamma=0.04)
      (c) Double-occupancy regime (U=0.25, Gamma=0.04)
      (d) Double-occupancy regime (U=0.05, Gamma=0.04)
  - 1904.00932 Fig. 4: Impurity spectral function A(omega) = -Im G_R(omega) / pi
    showing the 3-peak Kondo resonance + Hubbard sidebands at (U=1.0, Gamma=0.04)
    vs single resonance peak at (U=0.05, Gamma=0.04).

Convention note:
  In equilibrium with two identical leads (1904.00932 Eqs. 2–3, mu_L = mu_R = 0),
  the impurity couples exclusively to the even channel with V_eff = sqrt(2 Gamma),
  and the spin correlation with one physical lead equals C_alpha(j) = 0.5 * C_alpha^{even}(j).

Outputs:
  - benchmarks/parity_impurity/fig4_anderson_parity.csv
  - benchmarks/parity_impurity/fig4_anderson_parity.pdf
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import time

import jax
import matplotlib.pyplot as plt
import numpy as np

from gaussianx import plotting
from gaussianx.models import kondo_parity as kp

OUT_DIR = Path(__file__).resolve().parent
CSV_PATH = OUT_DIR / "fig4_anderson_parity.csv"
PDF_PATH = OUT_DIR / "fig4_anderson_parity.pdf"


def run_calculations(N_bath: int = 61) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    t_start = time.perf_counter()

    # Odd N_bath (exact spin-singlet parity sector gamma = (-1)^{(N_bath-1)/2})
    gamma = 1.0 if ((N_bath - 1) // 2) % 2 == 0 else -1.0
    eps_d = -0.5

    cases = [
        ("kondo_a", "Kondo (U=1, Gamma=0.16)", 1.00, 0.16, 0.0, False),
        ("kondo_b", "Kondo (U=1, Gamma=0.04)", 1.00, 0.04, 0.0, True),
        ("docc_c", "Double-occ (U=0.25, Gamma=0.04)", 0.25, 0.04, 1.0, False),
        ("docc_d", "Double-occ (U=0.05, Gamma=0.04)", 0.05, 0.04, 1.0, True),
    ]

    omega_grid = np.linspace(-3.5, 3.5, 701)
    singlet_state_a = None

    for key, desc, U, Gamma, f_occ, do_spec in cases:
        t0 = time.perf_counter()
        V = math.sqrt(Gamma)
        H = kp.anderson_chain(
            N_bath, eps_d=eps_d, U=U, V=V, t_0=1.0, gamma=gamma, two_leads=True
        )
        if key == "kondo_b" and singlet_state_a is not None:
            # Adiabatically continue the SU(2)-symmetric Kondo singlet across 4 smooth steps
            # Gamma = 0.16 -> 0.12 -> 0.09 -> 0.065 -> 0.05 -> 0.04 so large-bath N_bath = 201
            # stays strictly on the m_z = 0 Kondo singlet branch rather than slipping into the
            # magnetic minimum.
            cur_state = singlet_state_a
            for gamma_mid in (0.12, 0.09, 0.065, 0.05):
                H_mid = kp.anderson_chain(
                    N_bath, eps_d=eps_d, U=U, V=math.sqrt(gamma_mid), t_0=1.0, gamma=gamma, two_leads=True
                )
                cur_state = kp.solve_parity_ground(
                    H_mid, cur_state, dt=0.05, tol=1e-8, max_steps=600
                ).state
            res = kp.solve_parity_ground(H, cur_state, dt=0.05, tol=1e-8, max_steps=600)
        else:
            seed = kp.anderson_seed(H.h_bath, f_occ=f_occ, gamma=gamma, mix_eps=0.03)
            res = kp.solve_parity_ground(H, seed, dt=0.05, tol=1e-8, max_steps=800)
            if key == "kondo_a":
                singlet_state_a = res.state
        nd = float(H.impurity_occupancy(res.state))
        mz = float(H.impurity_mz(res.state))
        sc = H.spin_correlations(res.state)
        # Single-lead correlation C_alpha(j) = 0.5 * C_alpha^{even}(j)
        cx = 0.5 * np.asarray(sc.chi_x)
        cy = 0.5 * np.asarray(sc.chi_y)
        cz = 0.5 * np.asarray(sc.chi_z)
        su2_diff = float(np.max(np.abs(cx - cy)))
        print(
            f"[Anderson {key:7s}] ({time.perf_counter()-t0:.1f}s) {desc}: "
            f"n_d={nd:.4f}, mz={mz:+.2e}, C(0)=({cx[0]:+.5f}, {cy[0]:+.5f}, {cz[0]:+.5f}), "
            f"max|Cx-Cy|={su2_diff:.2e}, steps={res.steps}, res={res.residual:.2e}"
        )
        for j in range(N_bath):
            rows.append(
                {
                    "panel": "corr",
                    "case": key,
                    "N_bath": N_bath,
                    "U": U,
                    "Gamma": Gamma,
                    "eps_d": eps_d,
                    "site": j + 1,  # 1-based site index matching 1904 Fig. 3
                    "omega": math.nan,
                    "C_x": float(cx[j]),
                    "C_y": float(cy[j]),
                    "C_z": float(cz[j]),
                    "A_omega": math.nan,
                    "n_d": nd,
                    "m_z": mz,
                    "residual": res.residual,
                }
            )

        if do_spec:
            ts = time.perf_counter()
            # Use delta = 0.015 (matching 1904.00932 Fig. 4 delta = 0.01 while smoothing finite-size N=61 ripples!)
            Aw = np.asarray(
                H.spectral_function(
                    res.state, omega_grid, delta=0.015, t_max=300.0, n_t=3000
                )
            )
            norm = float(np.trapezoid(Aw, omega_grid))
            a_zero = float(np.interp(0.0, omega_grid, Aw))
            w_peak = float(omega_grid[int(np.argmax(Aw))])
            print(
                f"   [Spectrum {key}] ({time.perf_counter()-ts:.1f}s) "
                f"int A(w)dw={norm:.4f}, A(0)={a_zero:.3f}, max A={float(np.max(Aw)):.3f} at w={w_peak:+.3f}"
            )
            for wv, av in zip(omega_grid, Aw):
                rows.append(
                    {
                        "panel": "spec",
                        "case": key,
                        "N_bath": N_bath,
                        "U": U,
                        "Gamma": Gamma,
                        "eps_d": eps_d,
                        "site": -1,
                        "omega": float(wv),
                        "C_x": math.nan,
                        "C_y": math.nan,
                        "C_z": math.nan,
                        "A_omega": float(av),
                        "n_d": nd,
                        "m_z": mz,
                        "residual": res.residual,
                    }
                )

    print(f"Total Fig. 4 compute time: {time.perf_counter() - t_start:.1f}s")
    return rows


def save_csv(rows: list[dict[str, object]]) -> None:
    fieldnames = [
        "panel",
        "case",
        "N_bath",
        "U",
        "Gamma",
        "eps_d",
        "site",
        "omega",
        "C_x",
        "C_y",
        "C_z",
        "A_omega",
        "n_d",
        "m_z",
        "residual",
    ]
    with CSV_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_csv() -> list[dict[str, str]]:
    with CSV_PATH.open("r", newline="") as f:
        return list(csv.DictReader(f))


def plot_figure(rows: list[dict[str, object]]) -> None:
    with plotting.style():
        fig = plt.figure(figsize=(10.6, 4.7), layout="constrained")
        gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 1.15])

        corr_panels = [
            (0, 0, "kondo_a", r"(a) Kondo: $U=1,\,\Gamma=0.16$"),
            (0, 1, "kondo_b", r"(b) Kondo: $U=1,\,\Gamma=0.04$"),
            (1, 0, "docc_c", r"(c) Double-occ: $U=0.25,\,\Gamma=0.04$"),
            (1, 1, "docc_d", r"(d) Double-occ: $U=0.05,\,\Gamma=0.04$"),
        ]
        for r_i, c_i, key, title in corr_panels:
            ax = fig.add_subplot(gs[r_i, c_i])
            sub = [r for r in rows if r["panel"] == "corr" and r["case"] == key]
            sites = np.array([int(float(r["site"])) for r in sub])
            cx = np.array([float(r["C_x"]) for r in sub])
            cy = np.array([float(r["C_y"]) for r in sub])
            cz = np.array([float(r["C_z"]) for r in sub])
            nd = float(sub[0]["n_d"])
            scale = 1e3 if key.startswith("docc") else 1.0
            mask = sites <= 40

            ax.axhline(0.0, color=plotting.GRAY, lw=0.6, ls=":")
            ax.plot(sites[mask], cx[mask] * scale, "-", color=plotting.BLUE, lw=1.1, label=r"$C_x$")
            ax.plot(
                sites[mask],
                cy[mask] * scale,
                "o",
                color=plotting.INK,
                ms=3.0,
                mfc="none",
                mew=0.8,
                label=r"$C_y$",
            )
            ax.plot(sites[mask], cz[mask] * scale, "+", color=plotting.RUST, ms=3.5, mew=0.9, label=r"$C_z$")
            ax.set_title(title, fontsize=9)
            ax.set_xlim(0.5, 40.5)
            if r_i == 1:
                ax.set_xlabel("lattice site $j$")
            ax.set_ylabel(r"$C_\alpha(j)\;[\times 10^{-3}]$" if scale > 1 else r"$C_\alpha(j)$")
            ax.text(
                0.56,
                0.20,
                rf"$\langle n_d\rangle = {nd:.2f}$",
                transform=ax.transAxes,
                fontsize=7.5,
                color=plotting.GRAY,
            )
            if r_i == 0 and c_i == 0:
                ax.legend(loc="lower right", fontsize=7.2, ncol=3, handletextpad=0.2, columnspacing=0.6)

        # Right column: Spectral functions (e) Kondo 3-peak & (f) Double-occ 1-peak
        spec_panels = [
            (0, "kondo_b", r"(e) Spectral $\mathcal{A}(\omega)$: Kondo ($U=1$)", plotting.BLUE),
            (1, "docc_d", r"(f) Spectral $\mathcal{A}(\omega)$: Double-occ ($U=0.05$)", plotting.RUST),
        ]
        for r_i, key, title, col in spec_panels:
            ax = fig.add_subplot(gs[r_i, 2])
            sub = [r for r in rows if r["panel"] == "spec" and r["case"] == key]
            w = np.array([float(r["omega"]) for r in sub])
            aw = np.array([float(r["A_omega"]) for r in sub])
            ax.plot(w, aw, "-", color=col, lw=1.15)
            ax.fill_between(w, 0.0, np.maximum(aw, 0.0), color=col, alpha=0.14)
            ax.axvline(0.0, color=plotting.GRAY, lw=0.6, ls="--")
            if key == "kondo_b":
                ax.axvline(-0.5, color=plotting.GRAY, lw=0.6, ls=":")
                ax.axvline(+0.5, color=plotting.GRAY, lw=0.6, ls=":")
            else:
                ax.axvline(-0.5, color=plotting.GRAY, lw=0.6, ls=":")
            ax.set_title(title, fontsize=9)
            ax.set_ylabel(r"$\mathcal{A}(\omega)$")
            ax.set_xlim(-3.2, 3.2)
            ax.set_ylim(0.0, None)
            if r_i == 1:
                ax.set_xlabel(r"frequency $\omega\;[t_0]$")

        plotting.savepdf(fig, PDF_PATH)
        plt.close(fig)


def main() -> None:
    global OUT_DIR, CSV_PATH, PDF_PATH
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--N-bath", type=int, default=61, help="Odd bath length (61 local, 201 cluster).")
    parser.add_argument("--outdir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    OUT_DIR = Path(args.outdir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CSV_PATH = OUT_DIR / "fig4_anderson_parity.csv"
    PDF_PATH = OUT_DIR / "fig4_anderson_parity.pdf"
    if args.plot_only:
        rows = load_csv()
    else:
        with jax.enable_x64():
            rows = run_calculations(N_bath=args.N_bath)
        save_csv(rows)
    plot_figure(rows)
    print(f"Saved {CSV_PATH} and {PDF_PATH}")


if __name__ == "__main__":
    main()
