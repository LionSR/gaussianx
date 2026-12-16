"""Benchmark Fig. 1: 1D anisotropic Kondo QPT, Kondo cloud scaling, and Bethe Ansatz magnetization.

Reproduces:
  - 1802.03861 Fig. 3 (QPT scan j_perp=0.5, j_par in [-1, 1]: E_var - E_f and m = <s^z_imp> vs Yosida)
  - 1801.05825 Fig. 2 & 1802.03861 Fig. 2 (Kondo screening cloud chi_l, sum rule -3/4, xi_K ~ exp(1/j),
    and universal scaling collapse |chi_l| xi_K vs l / xi_K with l^-1 -> l^-2 crossover)
  - 1802.03861 Fig. 5 (zero-T magnetization m(h_z / T_K) for j = 0.35, 0.45 vs exact Bethe Ansatz Eq. 48)

Outputs:
  - benchmarks/parity_impurity/fig1_kondo_qpt.csv
  - benchmarks/parity_impurity/fig1_kondo_qpt_and_bethe.pdf
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from flowngs import plotting
from flowngs.models import kondo_parity as kp

OUT_DIR = Path(__file__).resolve().parent
CSV_PATH = OUT_DIR / "fig1_kondo_qpt.csv"
PDF_PATH = OUT_DIR / "fig1_kondo_qpt_and_bethe.pdf"


def yosida_anisotropic_energy_and_m(
    h_bath: np.ndarray, J_perp: float, J_par: float
) -> tuple[float, float]:
    """Exact Yosida single-particle variational ansatz (1802.03861 Eqs. 43–45)."""
    evals, evecs = np.linalg.eigh(0.5 * (h_bath + h_bath.T))
    N_s = h_bath.shape[0]
    n_F = N_s // 2  # zero-energy Fermi level mode index (even L => odd N_s)
    # Modes n >= n_F (above and at Fermi level, matching half-filled + 1 particle sector):
    eps_pos = evals[n_F:]
    psi0 = evecs[0, n_F:]
    if -J_par <= J_perp:
        J_eff = 2.0 * J_perp + J_par
        m_y = 0.0
    else:
        J_eff = -J_par
        m_y = 0.5
    H_y = np.diag(eps_pos) - 0.25 * J_eff * np.outer(psi0, psi0)
    e_min = float(np.linalg.eigvalsh(H_y)[0])
    return e_min, m_y


def extract_kondo_length(chi_folded: np.ndarray, f: float = 0.05) -> float:
    """Extract xi_K(f) from integrated even-site AF correlations (1801.05825 Fig. 2 caption).

    Sigma_AF(l) = sum_{|m|=0,2,4,...<=l} chi_m = chi_folded[0] + sum_{m=2,4,...<=l} chi_folded[m]
    (since chi_unfolded[+m] + chi_unfolded[-m] == chi_folded[m]).
    Finds xi_K where 1 - Sigma_AF(xi_K) / Sigma_AF(L) = f via linear interpolation on even sites.
    """
    even_sites = np.arange(0, len(chi_folded), 2, dtype=np.float64)
    cum = np.cumsum(chi_folded[0::2])
    total = cum[-1]
    frac_rem = 1.0 - cum / total
    if frac_rem[0] <= f:
        return 0.0
    idx = int(np.searchsorted(-frac_rem, -f))
    if idx <= 0:
        return float(even_sites[0])
    if idx >= len(even_sites):
        return float(even_sites[-1])
    # Linear interpolation between even_sites[idx-1] and even_sites[idx]:
    y0, y1 = frac_rem[idx - 1], frac_rem[idx]
    x0, x1 = even_sites[idx - 1], even_sites[idx]
    if abs(y1 - y0) < 1e-15:
        return float(x0)
    return float(x0 + (f - y0) / (y1 - y0) * (x1 - x0))


def run_calculations(
    *, L_qpt: int = 80, L_cloud: int = 100, L_ba: int = 80
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    t_start = time.perf_counter()

    # ------------------------------------------------------------------
    # Panel (a): Anisotropic Kondo QPT scan (1802.03861 Fig. 3)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    # N_sites = L_qpt + 1 (unfolded 2*L_qpt + 1 sites)
    j_perp = 0.5
    J_perp = 2.0 * math.pi * j_perp
    H_ref = kp.folded_kondo_chain(L_qpt, J_perp, 0.0)
    h_np = np.asarray(H_ref.h_bath)
    evals_h = np.linalg.eigvalsh(h_np)
    E_free = float(2.0 * np.sum(evals_h[evals_h < -1e-12]))

    j_par_grid = np.concatenate(
        [
            np.linspace(-1.0, -0.6, 5),
            np.linspace(-0.55, -0.1, 10),
            np.linspace(0.0, 1.0, 11),
        ]
    )
    seed_fm, sx = kp.kondo_singlet_seed(H_ref.h_bath, theta=0.05 * math.pi)
    seed_afm, _ = kp.kondo_singlet_seed(H_ref.h_bath, theta=0.24 * math.pi)

    prev_state = None
    for j_par in j_par_grid:
        J_par = 2.0 * math.pi * float(j_par)
        H = kp.folded_kondo_chain(L_qpt, J_perp, J_par, sigma_x_imp=sx)
        # Adaptive safe RK4 step for large |J|:
        dt_step = 0.04 if max(abs(J_perp), abs(J_par)) > 4.0 else 0.06
        candidates = []
        if prev_state is not None:
            candidates.append(prev_state)
        if j_par <= -0.1:
            candidates.append(seed_fm)
        if j_par >= -0.6:
            candidates.append(seed_afm)

        best_res = None
        best_E = math.inf
        for cand in candidates:
            res = kp.solve_parity_ground(
                H, cand, dt=dt_step, tol=1e-7, max_steps=800
            )
            e_val = float(H.energy(res.state))
            if e_val < best_E:
                best_E = e_val
                best_res = res

        prev_state = best_res.state
        m_val = abs(float(H.impurity_sz(best_res.state)))
        sc = H.spin_correlations(best_res.state)
        e_yos, m_yos = yosida_anisotropic_energy_and_m(h_np, J_perp, J_par)
        rows.append(
            {
                "panel": "qpt",
                "L": L_qpt,
                "j_perp": j_perp,
                "j_par": float(j_par),
                "site": -1,
                "h_over_tk": math.nan,
                "E_rel": best_E - E_free,
                "E_yosida": e_yos,
                "m": m_val,
                "m_yosida": m_yos,
                "chi_l": math.nan,
                "sum_chi": float(sc.sum_chi),
                "xi_K": math.nan,
                "T_K": math.nan,
                "m_BA": math.nan,
                "residual": best_res.residual,
                "steps": best_res.steps,
            }
        )
        print(
            f"[QPT] j_par={j_par:+.2f}: E-Ef={best_E - E_free:+.5f} (Yos={e_yos:+.5f}), "
            f"m={m_val:.5f}, sum_chi={float(sc.sum_chi):+.4f}, steps={best_res.steps}, res={best_res.residual:.2e}"
        )
    print(f"--> Panel (a) QPT done in {time.perf_counter() - t0:.1f}s")

    # ------------------------------------------------------------------
    # Panel (b): Kondo cloud scaling & sum rule (1801 Fig. 2, 1802 Fig. 2)
    # ------------------------------------------------------------------
    t1 = time.perf_counter()
    j_cloud_list = [0.30, 0.35, 0.40, 0.45, 0.50]
    H_c0 = kp.folded_kondo_chain(L_cloud, 1.0, 1.0)
    seed_cloud, sx_c = kp.kondo_singlet_seed(H_c0.h_bath, theta=0.25 * math.pi)
    prev_c = seed_cloud
    for j_val in reversed(j_cloud_list):
        J_val = 2.0 * math.pi * j_val
        H = kp.folded_kondo_chain(L_cloud, J_val, J_val, sigma_x_imp=sx_c)
        res = kp.solve_parity_ground(
            H, prev_c, dt=0.06, tol=1e-7, max_steps=1200
        )
        prev_c = res.state
        sc = H.spin_correlations(res.state)
        chi_folded = np.asarray(sc.chi)
        chi_phys = np.asarray(kp.unfold_spin_correlations(sc.chi))
        xi_k = extract_kondo_length(chi_folded, f=0.05)
        xi_k_08 = extract_kondo_length(chi_folded, f=0.08)
        sum_chi = float(sc.sum_chi)
        print(
            f"[Cloud] j={j_val:.2f}: sum_chi={sum_chi:+.6f} (err={abs(sum_chi + 0.75)/0.75*100:.3f}%), "
            f"xi_K(0.05)={xi_k:.3f}, xi_K(0.08)={xi_k_08:.3f}, steps={res.steps}, res={res.residual:.2e}"
        )
        for site in range(0, L_cloud + 1):
            rows.append(
                {
                    "panel": "cloud",
                    "L": L_cloud,
                    "j_perp": j_val,
                    "j_par": j_val,
                    "site": site,
                    "h_over_tk": math.nan,
                    "E_rel": math.nan,
                    "E_yosida": math.nan,
                    "m": abs(float(H.impurity_sz(res.state))),
                    "m_yosida": math.nan,
                    "chi_l": float(chi_phys[site]),
                    "sum_chi": sum_chi,
                    "xi_K": xi_k,
                    "T_K": xi_k_08,  # store f=0.08 xi_K in spare column for audit
                    "m_BA": math.nan,
                    "residual": res.residual,
                    "steps": res.steps,
                }
            )
    print(f"--> Panel (b) Cloud done in {time.perf_counter() - t1:.1f}s")

    # ------------------------------------------------------------------
    # Panel (c): Zero-T magnetization vs Bethe Ansatz (1802 Fig. 5)
    # ------------------------------------------------------------------
    t2 = time.perf_counter()
    H_b0 = kp.folded_kondo_chain(L_ba, 1.0, 1.0)
    seed_ba, sx_ba = kp.kondo_singlet_seed(H_b0.h_bath, theta=0.25 * math.pi)
    x_grid = np.array([0.0, 0.1, 0.25, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 1.8, 2.1, 2.5, 3.0])

    for j_val in [0.35, 0.45]:
        J_val = 2.0 * math.pi * j_val
        # 1. Zero-field ground state:
        H0 = kp.folded_kondo_chain(L_ba, J_val, J_val, hz=0.0, sigma_x_imp=sx_ba)
        res0 = kp.solve_parity_ground(
            H0, seed_ba, dt=0.06, tol=1e-8, max_steps=1000
        )
        # 2. Extract T_K from zero-field susceptibility chi = dm/dh_z|_{0} = 1/(4 T_K):
        dh = 0.005
        H_dh = kp.folded_kondo_chain(L_ba, J_val, J_val, hz=dh, sigma_x_imp=sx_ba)
        res_dh = kp.solve_parity_ground(
            H_dh, res0.state, dt=0.06, tol=1e-8, max_steps=600
        )
        m_dh = float(H_dh.impurity_sz(res_dh.state))
        m_0 = float(H0.impurity_sz(res0.state))
        chi_0 = (m_dh - m_0) / dh
        T_K = 1.0 / (4.0 * chi_0)
        print(f"[Bethe] j={j_val:.2f}: chi_0={chi_0:.6f} -> T_K={T_K:.6f} t_h")

        prev_h = res0.state
        for x in x_grid:
            hz = float(x * T_K)
            if x == 0.0:
                res_h = res0
                m_h = m_0
            else:
                H_h = kp.folded_kondo_chain(L_ba, J_val, J_val, hz=hz, sigma_x_imp=sx_ba)
                res_h = kp.solve_parity_ground(
                    H_h, prev_h, dt=0.05, tol=1e-8, max_steps=600
                )
                prev_h = res_h.state
                m_h = float(H_h.impurity_sz(res_h.state))
            m_ba = float(kp.bethe_ansatz_magnetization(x))
            rows.append(
                {
                    "panel": "bethe",
                    "L": L_ba,
                    "j_perp": j_val,
                    "j_par": j_val,
                    "site": -1,
                    "h_over_tk": float(x),
                    "E_rel": math.nan,
                    "E_yosida": math.nan,
                    "m": m_h,
                    "m_yosida": math.nan,
                    "chi_l": math.nan,
                    "sum_chi": math.nan,
                    "xi_K": math.nan,
                    "T_K": T_K,
                    "m_BA": m_ba,
                    "residual": res_h.residual,
                    "steps": res_h.steps,
                }
            )
            print(f"   j={j_val:.2f}, h_z/T_K={x:4.2f}: m_NGS={m_h:.5f}, m_BA={m_ba:.5f}, steps={res_h.steps}")
    print(f"--> Panel (c) Bethe done in {time.perf_counter() - t2:.1f}s")
    print(f"Total Fig. 1 compute time: {time.perf_counter() - t_start:.1f}s")
    return rows


def save_csv(rows: list[dict[str, object]]) -> None:
    fieldnames = [
        "panel",
        "L",
        "j_perp",
        "j_par",
        "site",
        "h_over_tk",
        "E_rel",
        "E_yosida",
        "m",
        "m_yosida",
        "chi_l",
        "sum_chi",
        "xi_K",
        "T_K",
        "m_BA",
        "residual",
        "steps",
    ]
    with CSV_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_csv() -> list[dict[str, str]]:
    with CSV_PATH.open("r", newline="") as f:
        return list(csv.DictReader(f))


def plot_figure(rows: list[dict[str, object]]) -> None:
    qpt = [r for r in rows if r["panel"] == "qpt"]
    cloud = [r for r in rows if r["panel"] == "cloud"]
    bethe = [r for r in rows if r["panel"] == "bethe"]

    with plotting.style():
        fig = plt.figure(figsize=(10.4, 3.85))
        gs = fig.add_gridspec(2, 3, width_ratios=[1.1, 1.15, 1.05], height_ratios=[1.0, 1.0], wspace=0.32, hspace=0.14)

        # Panel (a) top & bottom: E_var - E_f and m = <s^z_imp> across QPT
        ax_e = fig.add_subplot(gs[0, 0])
        ax_m = fig.add_subplot(gs[1, 0], sharex=ax_e)
        jp = np.array([float(r["j_par"]) for r in qpt])
        er = np.array([float(r["E_rel"]) for r in qpt])
        ey = np.array([float(r["E_yosida"]) for r in qpt])
        mv = np.array([float(r["m"]) for r in qpt])
        my = np.array([float(r["m_yosida"]) for r in qpt])

        ax_e.axvline(-0.5, color=plotting.GRAY, ls=":", lw=0.8)
        ax_e.plot(jp, ey, ":", color=plotting.GRAY, lw=1.15, label="Yosida")
        ax_e.plot(jp, er, "-o", color=plotting.BLUE, ms=2.8, lw=1.25, label="NGS")
        ax_e.set_ylabel(r"$E_{\mathrm{var}} - E_f\;[t_{\mathrm{h}}]$")
        ax_e.set_title(r"(a) Anisotropic Kondo QPT ($j_\perp = 0.5$)")
        ax_e.legend(loc="lower left", fontsize=7.5)
        plt.setp(ax_e.get_xticklabels(), visible=False)

        ax_m.axvline(-0.5, color=plotting.GRAY, ls=":", lw=0.8)
        ax_m.plot(jp, my, ":", color=plotting.GRAY, lw=1.15)
        ax_m.plot(jp, mv, "-o", color=plotting.RUST, ms=2.8, lw=1.25)
        ax_m.set_xlabel(r"$j_\parallel$")
        ax_m.set_ylabel(r"$m = \langle s_{\mathrm{imp}}^z\rangle$")
        ax_m.set_ylim(-0.03, 0.54)
        ax_m.text(-0.96, 0.12, "FM", fontsize=8, color=plotting.GRAY)
        ax_m.text(0.45, 0.12, "AFM", fontsize=8, color=plotting.GRAY)

        # Panel (b): Kondo cloud universal scaling collapse |chi_l| xi_K vs l / xi_K
        ax_c = fig.add_subplot(gs[:, 1])
        j_vals = sorted({float(r["j_perp"]) for r in cloud})
        palette = ["#176597", "#2B8CBE", "#4B9B79", "#D97B29", "#B54D22"]
        markers = ["o", "s", "^", "v", "D"]
        xi_summary = []
        for idx, jv in enumerate(j_vals):
            sub = [r for r in cloud if abs(float(r["j_perp"]) - jv) < 1e-9]
            sites = np.array([int(float(r["site"])) for r in sub])
            chi = np.array([float(r["chi_l"]) for r in sub])
            xi_k = float(sub[0]["xi_K"])
            xi_summary.append((1.0 / jv, xi_k, float(sub[0]["sum_chi"])))
            L_val = int(float(sub[0]["L"]))
            mask = (sites >= 2) & (sites <= int(0.75 * L_val)) & (sites % 2 == 0) & (np.abs(chi) > 1e-9)
            x_sc = sites[mask] / xi_k
            y_sc = np.abs(chi[mask]) * xi_k
            keep = (x_sc >= 0.08) & (x_sc <= 6.0)
            ax_c.loglog(
                x_sc[keep],
                y_sc[keep],
                markers[idx % len(markers)],
                color=palette[idx % len(palette)],
                ms=3.0,
                mfc="none",
                mew=0.85,
                label=rf"$j={jv:.2f}$",
            )

        # Reference slopes l^{-1} and l^{-2}
        x1 = np.array([0.09, 0.22])
        ax_c.loglog(x1, 0.44 * x1 ** (-1.0), "--", color=plotting.INK, lw=0.9)
        ax_c.text(0.11, 3.8, r"$\propto l^{-1}$", fontsize=8)
        x2 = np.array([1.1, 4.5])
        ax_c.loglog(x2, 0.16 * x2 ** (-2.0), "--", color=plotting.INK, lw=0.9)
        ax_c.text(2.2, 0.05, r"$\propto l^{-2}$", fontsize=8)

        ax_c.set_xlabel(r"$l / \xi_K$")
        ax_c.set_ylabel(r"$|\chi_l|\,\xi_K$")
        ax_c.set_title(r"(b) Kondo cloud collapse ($\Sigma_\chi = -3/4$)")
        ax_c.set_xlim(0.07, 6.5)
        ax_c.set_ylim(2e-3, 12.0)
        ax_c.legend(loc="lower left", fontsize=7.5, ncol=2, handletextpad=0.3, columnspacing=0.7)

        # Inset in (b): log(xi_K) vs 1/j showing exponential scaling xi_K ~ exp(1/j)
        ax_in = ax_c.inset_axes([0.60, 0.57, 0.37, 0.38])
        inv_j = np.array([p[0] for p in xi_summary])
        xi_arr = np.array([p[1] for p in xi_summary])
        ax_in.semilogy(inv_j, xi_arr, "o", color=plotting.BLUE, ms=3.2)
        # Fit slope
        coeff = np.polyfit(inv_j, np.log(xi_arr), 1)
        x_fit = np.linspace(inv_j.min() - 0.1, inv_j.max() + 0.1, 40)
        ax_in.semilogy(x_fit, np.exp(np.polyval(coeff, x_fit)), "--", color=plotting.RUST, lw=0.9)
        ax_in.set_xlabel(r"$1/j$", fontsize=7, labelpad=1)
        ax_in.set_ylabel(r"$\xi_K$", fontsize=7, labelpad=1)
        ax_in.tick_params(labelsize=6.5)
        ax_in.text(
            0.08,
            0.78,
            rf"$e^{{{coeff[0]:.2f}/j}}$",
            transform=ax_in.transAxes,
            fontsize=7,
            color=plotting.RUST,
        )

        # Panel (c): Zero-T magnetization m(h_z / T_K) vs exact Bethe Ansatz
        ax_b = fig.add_subplot(gs[:, 2])
        x_dense = np.linspace(0.0, 3.0, 200)
        ax_b.plot(
            x_dense,
            kp.bethe_ansatz_magnetization(x_dense),
            "--",
            color=plotting.INK,
            lw=1.25,
            label="Bethe Ansatz",
        )
        ba_styles = [(0.35, plotting.BLUE, "o"), (0.45, plotting.RUST, "^")]
        for jv, col, mk in ba_styles:
            sub = [r for r in bethe if abs(float(r["j_perp"]) - jv) < 1e-9]
            xs = np.array([float(r["h_over_tk"]) for r in sub])
            ms = np.array([float(r["m"]) for r in sub])
            tk = float(sub[0]["T_K"])
            ax_b.plot(
                xs,
                ms,
                f"-{mk}",
                color=col,
                ms=3.3,
                lw=1.15,
                label=rf"$j={jv:.2f}$ ($T_K={tk:.2f}$)",
            )
        ax_b.set_xlabel(r"$h_z / T_K$")
        ax_b.set_ylabel(r"$m = \langle s_{\mathrm{imp}}^z\rangle$")
        ax_b.set_title(r"(c) Zero-$T$ magnetization vs Bethe Ansatz")
        ax_b.set_xlim(0.0, 3.05)
        ax_b.set_ylim(0.0, 0.45)
        ax_b.legend(loc="lower right", fontsize=7.5)

        plotting.savepdf(fig, PDF_PATH)
        plt.close(fig)


def main() -> None:
    global OUT_DIR, CSV_PATH, PDF_PATH
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--L-qpt", type=int, default=80, help="Folded chain L for QPT (unfolded 2L+1; paper: 200).")
    parser.add_argument("--L-cloud", type=int, default=100, help="Folded chain L for Kondo cloud (paper: 200).")
    parser.add_argument("--L-ba", type=int, default=80, help="Folded chain L for Bethe Ansatz check (paper: 200).")
    parser.add_argument("--outdir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    OUT_DIR = Path(args.outdir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CSV_PATH = OUT_DIR / "fig1_kondo_qpt.csv"
    PDF_PATH = OUT_DIR / "fig1_kondo_qpt_and_bethe.pdf"
    if args.plot_only:
        rows = load_csv()
    else:
        with jax.enable_x64():
            rows = run_calculations(L_qpt=args.L_qpt, L_cloud=args.L_cloud, L_ba=args.L_ba)
        save_csv(rows)
    plot_figure(rows)
    print(f"Saved {CSV_PATH} and {PDF_PATH}")


if __name__ == "__main__":
    main()
