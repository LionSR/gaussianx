"""Benchmark Fig. 3: Kondo impurity in an attractive Fermi–Hubbard SC bath (2501.05562).

Flagship demonstration of `SpinParityDecoupling(mode="global_sc")` and `ParityKondoHamiltonian`:
  - (a) 1D attractive Fermi–Hubbard SC chain (N=51, half-filling mu=-U/2):
        subgap energy (E_s - E_d) / Delta vs J for U in {1.6, 2.0, 2.4, 3.2}
        and inset critical coupling J_c(U) (2501.05562 Fig. 1d & inset).
  - (b) Spatial SC pairing profile Delta_j = U <c_{j,dn} c_{j,up}> and spin correlation chi_j
        at U=2.0 (N=71) in doublet (J=1.6, Sigma_chi ~ -0.045) vs singlet (J=3.2, Sigma_chi = -3/4,
        self-consistent global pi-phase shift Delta_{j<0} > 0, Delta_0 = 0, Delta_{j>0} < 0)
        (2501.05562 Fig. 2a).
  - (c) Two-lead SC Kondo (L_lead=30, N=60, U=2.0): variational selection of the dual
        pi-junction in the doublet (J=0.6) vs 0-junction in the singlet (J=1.2),
        with inset chi_j vs |j| (2501.05562 Fig. 5b).

Outputs:
  - benchmarks/parity_impurity/fig3_sc_kondo_ysr.csv
  - benchmarks/parity_impurity/fig3_sc_kondo_ysr.pdf
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import math
from pathlib import Path
import time

import jax
import matplotlib.pyplot as plt
import numpy as np

from gaussianx import plotting, solvers
from gaussianx.models import kondo_parity as kp
from gaussianx.observable import spectra
from gaussianx.experiment import read_rows, write_rows

OUT_DIR = Path(__file__).resolve().parent
CSV_PATH = OUT_DIR / "fig3_sc_kondo_ysr.csv"
PDF_PATH = OUT_DIR / "fig3_sc_kondo_ysr.pdf"


def _bulk_gap(delta_profile: np.ndarray, center: int) -> float:
    """Extract bulk SC gap Delta far from the impurity and open boundaries."""
    q = max(2, center // 2)
    return float(np.mean(np.abs(delta_profile[q - 2 : q + 3])))


def run_calculations(
    N_scan: int = 61, N_prof: int = 71, L_lead: int = 30
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    t_start = time.perf_counter()

    # ------------------------------------------------------------------
    # Panel (a): 1D SC-Kondo YSR subgap scan (E_s - E_d) / Delta vs J
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    center = N_scan // 2
    U_list = [1.6, 2.0, 2.4, 3.2]
    J_grid = [0.4, 0.8, 1.2, 1.6, 1.8, 2.0, 2.2, 2.5, 2.8, 3.2, 4.0]

    for U in U_list:
        tu = time.perf_counter()
        H0 = kp.sc_kondo_chain(N_scan, U, J=0.0)
        d_seed, s_seed = kp.bcs_parity_seeds(
            H0.h_bath, U, center, pi_shift_even=False, pi_shift_odd=True
        )
        # Bulk SC gap Delta(U) from J=0 converged BCS ground state:
        res_bulk = kp.solve_parity_ground(H0, d_seed, dt=0.05, tol=1e-6, max_steps=4000).checked()
        Delta_bulk = _bulk_gap(np.asarray(H0.pairing_profile(res_bulk.value)), center)

        prev_d = res_bulk.value
        prev_s = s_seed
        J_vals, dE_norm_vals = [], []
        for J in J_grid:
            H = kp.sc_kondo_chain(N_scan, U, J)
            rd = kp.solve_parity_ground(H, prev_d, dt=0.04, tol=1e-6, max_steps=4000).checked()
            rs = kp.solve_parity_ground(H, prev_s, dt=0.04, tol=1e-6, max_steps=4000).checked()
            prev_d, prev_s = rd.value, rs.value

            Ed = float(H.energy(rd.value))
            Es = float(H.energy(rs.value))
            Pd = float(H.bath_parity(rd.value))
            Ps = float(H.bath_parity(rs.value))
            assert Pd > 0.99 and Ps < -0.99, f"Parity violated: Pd={Pd}, Ps={Ps}"
            dE_norm = (Es - Ed) / Delta_bulk
            J_vals.append(J)
            dE_norm_vals.append(dE_norm)
            rows.append(
                {
                    "panel": "ysr_scan",
                    "N": N_scan,
                    "U": U,
                    "J": J,
                    "sector": "both",
                    "site": 0,
                    "Delta_bulk": Delta_bulk,
                    "E_d": Ed,
                    "E_s": Es,
                    "dE_over_Delta": dE_norm,
                    "J_c": math.nan,
                    "Delta_j": math.nan,
                    "chi_j": math.nan,
                    "sum_chi": math.nan,
                    "S2": math.nan,
                    "bath_N": float(H.bath_number(rs.value)),
                    "parity": Ps,
                }
            )
        J_c = spectra.first_downward_zero(np.array(J_vals), np.array(dE_norm_vals))
        # Record J_c summary row
        rows.append(
            {
                "panel": "phase_boundary",
                "N": N_scan,
                "U": U,
                "J": J_c,
                "sector": "boundary",
                "site": 0,
                "Delta_bulk": Delta_bulk,
                "E_d": math.nan,
                "E_s": math.nan,
                "dE_over_Delta": 0.0,
                "J_c": J_c,
                "Delta_j": math.nan,
                "chi_j": math.nan,
                "sum_chi": math.nan,
                "S2": math.nan,
                "bath_N": float(N_scan),
                "parity": 0.0,
            }
        )
        print(
            f"[YSR U={U:.1f}] ({time.perf_counter()-tu:.1f}s) Delta_bulk={Delta_bulk:.4f}, J_c={J_c:.3f}, "
            f"(Es-Ed)/Delta at J=0.4..4.0 = [{dE_norm_vals[0]:+.3f}, ..., {dE_norm_vals[-1]:+.3f}]"
        )
    print(f"--> Panel (a) YSR scan done in {time.perf_counter() - t0:.1f}s")

    # ------------------------------------------------------------------
    # Panel (b): 1D spatial Delta_j & chi_j at U=2.0 (N=71)
    # ------------------------------------------------------------------
    t1 = time.perf_counter()
    c_prof = N_prof // 2
    U_p = 2.0
    for sector, J_val, pi_odd in [("doublet", 1.6, False), ("singlet", 3.2, True)]:
        H = kp.sc_kondo_chain(N_prof, U_p, J_val)
        d_seed, s_seed = kp.bcs_parity_seeds(
            H.h_bath, U_p, c_prof, pi_shift_even=False, pi_shift_odd=True
        )
        seed = d_seed if sector == "doublet" else s_seed
        res = kp.solve_parity_ground(H, seed, dt=0.04, tol=1e-6, max_steps=4000).checked()
        Delta_j = np.asarray(H.pairing_profile(res.value)).real
        # Ensure canonical sign Delta_{j<0} > 0 for clear comparison with 2501 Fig. 2a
        if Delta_j[c_prof - 5] < 0.0:
            Delta_j = -Delta_j
        sc = H.spin_correlations(res.value)
        chi_j = np.asarray(sc.chi).real
        s2_val = float(H.total_spin_squared(res.value))
        n_val = float(H.bath_number(res.value))
        p_val = float(H.bath_parity(res.value))
        print(
            f"[1D profile {sector:7s} U={U_p} J={J_val}] E={float(H.energy(res.value)):.5f}, "
            f"P={p_val:+.3f}, S2={s2_val:.4f}, sum_chi={float(sc.sum_chi):+.5f}, "
            f"Delta(-5)={Delta_j[c_prof-5]:+.4f}, Delta(0)={Delta_j[c_prof]:+.4f}, Delta(+5)={Delta_j[c_prof+5]:+.4f} "
            f"(steps={res.steps}, res={res.residual:.2e})"
        )
        for rel in range(-12, 13):
            idx = c_prof + rel
            rows.append(
                {
                    "panel": "profile_1d",
                    "N": N_prof,
                    "U": U_p,
                    "J": J_val,
                    "sector": sector,
                    "site": rel,
                    "Delta_bulk": _bulk_gap(Delta_j, c_prof),
                    "E_d": float(H.energy(res.value)) if sector == "doublet" else math.nan,
                    "E_s": float(H.energy(res.value)) if sector == "singlet" else math.nan,
                    "dE_over_Delta": math.nan,
                    "J_c": math.nan,
                    "Delta_j": float(Delta_j[idx]),
                    "chi_j": float(chi_j[idx]),
                    "sum_chi": float(sc.sum_chi),
                    "S2": s2_val,
                    "bath_N": n_val,
                    "parity": p_val,
                }
            )
    print(f"--> Panel (b) 1D profile done in {time.perf_counter() - t1:.1f}s")

    # ------------------------------------------------------------------
    # Panel (c): Two-lead SC Kondo (L_lead=30, N=60, U=2.0) — 2501 Fig. 5b
    # Compare BOTH 0-junction and pi-junction candidates in each sector!
    # ------------------------------------------------------------------
    t2 = time.perf_counter()
    N_2l = 2 * L_lead
    U_2l = 2.0
    imp_pair = (L_lead - 1, L_lead)

    for sector, J_val in [("doublet", 0.6), ("singlet", 1.2)]:
        H = kp.sc_kondo_two_leads(L_lead, U_2l, J_val)
        d0, s0 = kp.bcs_parity_seeds(
            H.h_bath, U_2l, imp_pair, pi_shift_even=False, pi_shift_odd=False, split_index=L_lead
        )
        dpi, spi = kp.bcs_parity_seeds(
            H.h_bath, U_2l, imp_pair, pi_shift_even=True, pi_shift_odd=True, split_index=L_lead
        )
        cands = [("0-junc", d0), ("pi-junc", dpi)] if sector == "doublet" else [("0-junc", s0), ("pi-junc", spi)]
        found = {}
        for jtag, sd in cands:
            res = kp.solve_parity_ground(H, sd, dt=0.04, tol=1e-8, max_steps=4000).checked()
            # Rank by H.energy as before: the two singlet seeds reach the same energy up to roundoff,
            # so ranking by the minimizer's own objective could swap the winner.
            found[jtag] = replace(res, objective=float(H.energy(res.value)))
        best_res = solvers.lowest(found.values())
        best_tag = next(jtag for jtag, res in found.items() if res is best_res)
        energies_junc = {jtag: res.objective for jtag, res in found.items()}

        Delta_j = np.asarray(H.pairing_profile(best_res.value)).real
        if Delta_j[L_lead - 5] < 0.0:
            Delta_j = -Delta_j
        # At half filling the attractive bath has an eta-pseudospin symmetry: pairing rotates into a staggered
        # charge density at no energy cost, so in the singlet the 0- and pi-junction seeds converge to the same
        # energy with different Delta_j. The amplitude sqrt(Delta_j^2 + (U/2)^2 (n_j - 1)^2) is invariant.
        n_dn, n_up = H.local_densities(best_res.value)
        n_j = np.asarray(n_dn + n_up)
        amp_j = np.sqrt(np.abs(np.asarray(H.pairing_profile(best_res.value))) ** 2 + (0.5 * U_2l * (n_j - 1.0)) ** 2)
        sc = H.spin_correlations(best_res.value)
        chi_j = np.asarray(sc.chi).real
        s2_val = float(H.total_spin_squared(best_res.value))
        n_val = float(H.bath_number(best_res.value))
        p_val = float(H.bath_parity(best_res.value))
        print(
            f"[2-lead {sector:7s} U={U_2l} J={J_val}] winner={best_tag} "
            f"(E_0={energies_junc['0-junc']:.6f}, E_pi={energies_junc['pi-junc']:.6f}, "
            f"dE={energies_junc['pi-junc']-energies_junc['0-junc']:+.6f}), "
            f"P={p_val:+.3f}, S2={s2_val:.4f}, sum_chi={float(sc.sum_chi):+.5f}, "
            f"Delta(-1)={Delta_j[L_lead-1]:+.4f}, Delta(+1)={Delta_j[L_lead]:+.4f}"
        )
        # Record physical sites j = -10..-1 (indices L_lead-10 .. L_lead-1) and j = +1..+10 (L_lead .. L_lead+9)
        for rel in list(range(-10, 0)) + list(range(1, 11)):
            idx = L_lead + rel if rel < 0 else L_lead + rel - 1
            rows.append(
                {
                    "panel": "two_lead",
                    "N": N_2l,
                    "U": U_2l,
                    "J": J_val,
                    "sector": sector,
                    "site": rel,
                    "Delta_bulk": float(np.mean(np.abs(Delta_j[L_lead - 12 : L_lead - 7]))),
                    "E_d": energies_junc["0-junc"],
                    "E_s": energies_junc["pi-junc"],
                    "dE_over_Delta": energies_junc["pi-junc"] - energies_junc["0-junc"],
                    "J_c": math.nan,
                    "Delta_j": float(Delta_j[idx]),
                    "Delta_amp": float(amp_j[idx]),
                    "chi_j": float(chi_j[idx]),
                    "sum_chi": float(sc.sum_chi),
                    "S2": s2_val,
                    "bath_N": n_val,
                    "parity": p_val,
                }
            )
    print(f"--> Panel (c) two-lead done in {time.perf_counter() - t2:.1f}s")
    print(f"Total Fig. 3 compute time: {time.perf_counter() - t_start:.1f}s")
    return rows


FIELDNAMES = [
    "panel",
    "N",
    "U",
    "J",
    "sector",
    "site",
    "Delta_bulk",
    "E_d",
    "E_s",
    "dE_over_Delta",
    "J_c",
    "Delta_j",
    "Delta_amp",
    "chi_j",
    "sum_chi",
    "S2",
    "bath_N",
    "parity",
]


def plot_figure(rows: list[dict[str, object]]) -> None:
    ysr = [r for r in rows if r["panel"] == "ysr_scan"]
    bnd = [r for r in rows if r["panel"] == "phase_boundary"]
    prof = [r for r in rows if r["panel"] == "profile_1d"]
    twol = [r for r in rows if r["panel"] == "two_lead"]

    with plotting.style():
        fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.55))

        # Panel (a): (E_s - E_d) / Delta vs J and J_c(U) inset
        ax = axes[0]
        ax.axhline(0.0, color=plotting.GRAY, ls="--", lw=0.8)
        u_vals = sorted({float(r["U"]) for r in ysr})
        colors_u = ["#6BAED6", "#3182BD", "#176597", "#08306B"]
        for idx, uv in enumerate(u_vals):
            sub = [r for r in ysr if abs(float(r["U"]) - uv) < 1e-9]
            js = np.array([float(r["J"]) for r in sub])
            de = np.array([float(r["dE_over_Delta"]) for r in sub])
            ax.plot(
                js,
                de,
                "-o",
                color=colors_u[idx % len(colors_u)],
                ms=3.0,
                mfc="none",
                lw=1.2,
                label=rf"$U={uv:.1f}$",
            )
        ax.set_xlabel(r"$J$")
        ax.set_ylabel(r"$(E_s - E_d) / \Delta$")
        ax.set_title(r"(a) 1D YSR transition (Wei et al. Fig. 1d)")
        ax.set_xlim(0.2, 4.15)
        ax.set_ylim(-1.02, 0.95)
        ax.legend(loc="lower left", fontsize=7.3)

        ax_in = ax.inset_axes([0.56, 0.56, 0.41, 0.39])
        u_b = np.array([float(r["U"]) for r in bnd])
        jc_b = np.array([float(r["J_c"]) for r in bnd])
        ax_in.plot(u_b, jc_b, "-o", color=plotting.BLUE, ms=3.0, lw=1.1)
        # Published 2501 anchors for reference
        ax_in.plot([1.6, 2.0, 2.4, 3.2], [1.80, 1.90, 2.15, 2.73], "x", color=plotting.RUST, ms=4.0, mew=0.9, label="2501")
        ax_in.set_xlabel(r"$U$", fontsize=7, labelpad=1)
        ax_in.set_ylabel(r"$J_c$", fontsize=7, labelpad=1)
        ax_in.tick_params(labelsize=6.5)
        ax_in.legend(loc="upper left", fontsize=6.2, handletextpad=0.2)

        # Panel (b): 1D spatial pairing Delta_j and chi_j inset (U=2.0)
        ax = axes[1]
        ax.axvline(0, color=plotting.GRAY, ls="--", lw=0.8)
        ax.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.6)
        for sec, col, mk, lbl in [
            ("doublet", plotting.BLUE, "o", r"Doublet ($J=1.6$)"),
            ("singlet", plotting.RUST, "x", r"Singlet ($J=3.2$, $\pi$-shift)"),
        ]:
            sub = sorted([r for r in prof if r["sector"] == sec], key=lambda r: int(float(r["site"])))
            sites = np.array([int(float(r["site"])) for r in sub])
            dj = np.array([float(r["Delta_j"]) for r in sub])
            mask = (sites >= -9) & (sites <= 9)
            ax.plot(
                sites[mask],
                dj[mask],
                f"-{mk}",
                color=col,
                ms=3.6,
                mfc="none" if mk == "o" else col,
                lw=1.1,
                label=lbl,
            )
        ax.set_xlabel(r"site $j$")
        ax.set_ylabel(r"$\Delta_j = U\langle c_{j\downarrow} c_{j\uparrow}\rangle$")
        ax.set_title(r"(b) 1D pairing & $\pi$-shift ($U=2.0$)")
        ax.set_xlim(-9.5, 9.5)
        ax.set_ylim(-0.48, 0.48)
        ax.legend(loc="upper right", fontsize=7.0)

        ax_in2 = ax.inset_axes([0.13, 0.14, 0.35, 0.33])
        ax_in2.set_facecolor("white")
        for sec, col, mk in [("doublet", plotting.BLUE, "o"), ("singlet", plotting.RUST, "x")]:
            sub = sorted([r for r in prof if r["sector"] == sec and int(float(r["site"])) >= 0], key=lambda r: int(float(r["site"])))
            sites = np.array([int(float(r["site"])) for r in sub])
            cj = np.array([float(r["chi_j"]) for r in sub])
            ax_in2.plot(sites[:11], cj[:11], f"-{mk}", color=col, ms=2.6, mfc="none" if mk == "o" else col, lw=0.9)
        ax_in2.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.5)
        ax_in2.set_xlabel(r"$|j|$", fontsize=7, labelpad=1)
        ax_in2.set_ylabel(r"$\chi_j$", fontsize=7, labelpad=1)
        ax_in2.tick_params(labelsize=6.5)

        # Panel (c): Two-lead dual pi/0 junction (U=2.0)
        ax = axes[2]
        ax.axvline(0, color=plotting.GRAY, ls="--", lw=0.8)
        ax.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.6)
        for sec, col, mk, lbl, key in [
            ("doublet", plotting.BLUE, "o", r"Doublet ($J=0.6$, $\pi$-junc), $\Delta_j$", "Delta_j"),
            ("singlet", plotting.RUST, "x", r"Singlet ($J=1.2$), $\sqrt{\Delta_j^2 + (U/2)^2 (n_j-1)^2}$", "Delta_amp"),
        ]:
            sub = sorted([r for r in twol if r["sector"] == sec], key=lambda r: int(float(r["site"])))
            sites = np.array([int(float(r["site"])) for r in sub])
            dj = np.array([float(r[key]) for r in sub])
            ax.plot(
                sites,
                dj,
                f"-{mk}",
                color=col,
                ms=3.6,
                mfc="none" if mk == "o" else col,
                lw=1.1,
                label=lbl,
            )
        ax.set_xlabel(r"site $j$")
        ax.set_ylabel(r"$\Delta_j$")
        ax.set_title(r"(c) Two-lead dual junction (Wei et al. Fig. 5b)")
        ax.set_xlim(-10.5, 10.5)
        ax.set_ylim(-0.52, 0.52)
        ax.legend(loc="lower left", fontsize=7.0)

        ax_in3 = ax.inset_axes([0.13, 0.27, 0.34, 0.30])
        ax_in3.set_facecolor("white")
        for sec, col, mk in [("doublet", plotting.BLUE, "o"), ("singlet", plotting.RUST, "x")]:
            sub = sorted([r for r in twol if r["sector"] == sec and int(float(r["site"])) >= 1], key=lambda r: int(float(r["site"])))
            sites = np.array([int(float(r["site"])) for r in sub])
            cj = np.array([float(r["chi_j"]) for r in sub])
            ax_in3.plot(sites, cj, f"-{mk}", color=col, ms=2.6, mfc="none" if mk == "o" else col, lw=0.9)
        ax_in3.axhline(0.0, color=plotting.GRAY, ls=":", lw=0.5)
        ax_in3.set_xlabel(r"$|j|$", fontsize=7, labelpad=1)
        ax_in3.set_ylabel(r"$\chi_j$", fontsize=7, labelpad=1)
        ax_in3.tick_params(labelsize=6.5)

        plotting.savepdf(fig, PDF_PATH)
        plt.close(fig)


def main() -> None:
    global OUT_DIR, CSV_PATH, PDF_PATH
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--N-scan", type=int, default=61)
    parser.add_argument("--N-prof", type=int, default=71)
    parser.add_argument("--L-lead", type=int, default=30)
    parser.add_argument("--outdir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    OUT_DIR = Path(args.outdir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CSV_PATH = OUT_DIR / "fig3_sc_kondo_ysr.csv"
    PDF_PATH = OUT_DIR / "fig3_sc_kondo_ysr.pdf"
    if args.plot_only:
        rows = read_rows(CSV_PATH)
    else:
        with jax.enable_x64():
            rows = run_calculations(N_scan=args.N_scan, N_prof=args.N_prof, L_lead=args.L_lead)
        write_rows(CSV_PATH, rows, FIELDNAMES)
    plot_figure(rows)
    print(f"Saved {CSV_PATH} and {PDF_PATH}")


if __name__ == "__main__":
    main()
